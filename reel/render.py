"""Makes the reel: the speaker on white, the drawings under them, the captions.

One pass: ffmpeg hands over the meeting's frames, each is composed here, and a
second ffmpeg encodes them. Raises on any trouble; the caller then makes the
older Shorts look instead.
"""

from __future__ import annotations

import itertools
import math
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import wave
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from core import proc
from core.errors import RenderAssertError, is_fatal
from core.logging import get_logger
from core.models import ShortClip, Word
from core.timeline import AUDIO_RATE, rate_str, samples_at_frame, to_frame
from reel import draw, speaker
from reel.model import Board, Storyboard
from reel.space import THEMES, space_of
from slice import layout as layout_mod
from slice.align import sure_words
from slice.captions import Cue, srt_text, timed_words
from slice.endcard import render_end_card
from slice.ffmpeg_wrapper import ffmpeg_bin, gain_to_target, measure_lufs
from slice.profile import (
    AUDIO_ARGS,
    BASE_ARGS,
    MediaInfo,
    assert_duration,
    assert_frames,
    shorts_video_args,
)

logger = get_logger(__name__)

W, H = draw.W, draw.H
LOOK_EVERY_S = 4.0  # how often the camera boxes are looked up
LOOK_FINE_S = 0.35  # ...and how closely a change of layout is tracked down
MIN_TURN_S = 0.8  # a shorter interjection doesn't move the picture to someone else
MAX_SLOWNESS = 45.0  # give up when a second of reel takes longer than this to make
CLOSE_ENOUGH = 3.0  # a camera box enlarged more than this is not enlarged further at a cut
WINDOW_S = 10.0  # reel_max_cuts_per_10s counts in here
FOLLOW_S = 1.2  # how slowly the picture follows the head
JOINED = 1.5  # two short captions as one may be this much longer: still two rows of the picture
FEW_WORDS, FEW_CHARS, FEW_JOINED_CHARS = 3, 18, 24  # the style "few_words": one row
SHORTEST_S = 0.7  # a caption is on the screen at least this long
KEPT_PAUSE_S = 0.2  # what slice.pipeline.kept_spans leaves of a pause
PAUSE_MARGIN_S = 0.1
SHORT_BY = 3  # the last frames of a file that may be missing
HIDDEN = 0.55  # the cut-out found less than this much of the person it usually finds


# ------------------------------------------------------------------ time


@dataclass
class Timeline:
    """The kept source frame ranges, joined."""

    spans: list[tuple[int, int]]
    fps: Fraction

    @property
    def frames(self) -> int:
        return sum(e - s for s, e in self.spans)

    @property
    def seconds(self) -> float:
        return float(Fraction(self.frames) / self.fps)

    def out(self, src_s: float) -> float:
        """Source second -> reel second (a moment that was cut: where the next kept one starts)."""
        done = 0.0
        for s, e in self.spans:
            a, b = float(Fraction(s) / self.fps), float(Fraction(e) / self.fps)
            if src_s < b:
                return done + max(0.0, src_s - a)
            done += b - a
        return done


    def part(self, src_s: float) -> int | None:
        """Which sentence-length part (pauses inside it don't count) a source second is in; None = it was cut."""
        n = 0
        for i, (s, e) in enumerate(self.spans):
            if i and s - self.spans[i - 1][1] > 2 * self.fps:
                n += 1
            if s <= src_s * self.fps < e:
                return n
        return None

    def source(self, out_s: float) -> float:
        """Reel second -> source second."""
        for s, e in self.spans:
            length = float(Fraction(e - s) / self.fps)
            if out_s < length:
                return float(Fraction(s) / self.fps) + out_s
            out_s -= length
        return float(Fraction(self.spans[-1][1] - 1) / self.fps)


def join(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(e, out[-1][1]))
        else:
            out.append((s, e))
    return out


def timeline(board: Storyboard, audio_flac: Path, media: MediaInfo, silences, look, words: list[Word] = (), *,
             word_times: dict | None = None, private=(), most_s: float = math.inf) -> Timeline:
    """What the reel keeps, with its pauses shortened and no more cuts than the owner wants (`words`,
    `word_times`, `private` and `most_s`: see fewer_cuts)."""
    from slice.pipeline import _pause_spans  # late: that module imports this one

    spans: list[tuple[int, int]] = []
    quiet = list(silences.ranges) if silences is not None else []
    for a, b in board.keep:
        s = min(max(0, to_frame(a, media.fps)), media.total_frames - 1)
        e = min(max(s + 1, to_frame(b, media.fps)), media.total_frames)
        piece = [(s, e)]
        if look.trim_pauses:
            try:
                piece = _pause_spans(audio_flac, a, b, s, e, media.fps, silences, look.max_pause_s)
            except Exception as exc:  # a pause left in is fine
                if is_fatal(exc):
                    raise
                logger.warning("reel: pauses left in (%s: %s)", type(exc).__name__, exc)
        quiet += [(float(x[1] / media.fps), float(y[0] / media.fps)) for x, y in itertools.pairwise(piece)]
        spans += piece
    return Timeline(fewer_cuts(join(spans), media.fps, look.max_cuts_per_10s, words, word_times=word_times, quiet=quiet,
                               private=private, most_s=most_s), media.fps)


def fewer_cuts(spans: list[tuple[int, int]], fps: Fraction, most: int, words: list[Word] = (), *,
               word_times: dict | None = None, quiet=(), private=(), most_s: float = math.inf,
               longest_pause_s: float | None = None) -> list[tuple[int, int]]:
    """The spans with at most `most` cuts in any 10 seconds: above that the shortest pieces that
    were cut out are put back. Never one that holds something private, that makes the reel longer
    than `most_s`, or with a pause in it so long that the checks would call it a fault
    (`longest_pause_s`); then a cut more than wanted stays. `words` are whole lines, `word_times` the
    times of the words in them (slice.align). `quiet`: the measured pauses; a word whose time is only
    a guess may lie in one."""
    if longest_pause_s is None:
        from publish.settings import current as publishing

        longest_pause_s = publishing().check_gap_s - PAUSE_MARGIN_S
    spans, rate = list(spans), float(fps)
    said = [(s, e) for _, _, s, e in timed_words(words, word_times, spans[0][0] / rate, spans[-1][1] / rate)
            if not any(x < (s + e) / 2 < y for x, y in quiet)] if len(spans) > 1 else []

    def longest_pause(a: float, b: float) -> float:
        """The longest time without a word when the piece a-b is back. Half of what a shortened pause
        keeps stands on each side of the cut."""
        longest, last = 0.0, a - KEPT_PAUSE_S / 2
        for s, e in said:
            if s < b and a < e:
                longest, last = max(longest, s - last), max(last, min(e, b))
        return max(longest, b + KEPT_PAUSE_S / 2 - last)

    def may_go_back(k: int) -> bool:
        a, b = spans[k][1] / rate, spans[k + 1][0] / rate
        length = sum(e - s for s, e in spans) / rate
        if length + b - a > most_s or any(x < b and a < y for x, y in private):
            return False
        return longest_pause(a, b) <= longest_pause_s + 1e-6

    k = 0
    while k + most < len(spans) - 1:
        # the cuts k ... k + most, the first after span k
        apart = sum(e - s for s, e in spans[k + 1: k + most + 1]) / rate
        able = [i for i in range(k, k + most + 1) if may_go_back(i)] if apart < WINDOW_S else []
        if not able:
            k += 1
            continue
        i = min(able, key=lambda i: spans[i + 1][0] - spans[i][1])
        spans[i: i + 2] = [(spans[i][0], spans[i + 1][1])]
        k = max(0, i - most)
    return spans


# ------------------------------------------------------------------ sound


def sound(tl: Timeline, audio_flac: Path, dest: Path, tail_samples: int) -> np.ndarray:
    """The kept speech as one wav, each cut faded over 10 ms, then silence for the end card.
    Returns how loud it is, 50 times a second, 0..1 (for the drawn voice)."""
    first = samples_at_frame(tl.spans[0][0], tl.fps)
    last = samples_at_frame(tl.spans[-1][1], tl.fps)
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{first / AUDIO_RATE:.6f}", "-t",
         f"{(last - first) / AUDIO_RATE + 0.5:.6f}", "-i", str(audio_flac), "-vn", "-ac", "2", "-ar", str(AUDIO_RATE),
         "-f", "s16le", "-"], check=True, capture_output=True, timeout=300).stdout
    pcm = np.frombuffer(raw[: len(raw) // 4 * 4], "<i2").reshape(-1, 2)
    fade = np.linspace(0, 1, AUDIO_RATE // 100, dtype=np.float32)[:, None]
    parts = []
    for s, e in tl.spans:
        a, b = samples_at_frame(s, tl.fps) - first, samples_at_frame(e, tl.fps) - first
        x = np.zeros((b - a, 2), np.float32)
        got = pcm[a:b]
        x[: len(got)] = got
        n = min(len(fade), len(x) // 2)
        x[:n] *= fade[:n]
        x[len(x) - n:] *= fade[:n][::-1]
        parts.append(x)
    speech = np.concatenate(parts)
    with wave.open(str(dest), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(AUDIO_RATE)
        w.writeframes(np.clip(speech, -32768, 32767).astype("<i2").tobytes())
        w.writeframes(b"\0" * 4 * tail_samples)
    step = AUDIO_RATE // 50
    mono = speech[: len(speech) // step * step].mean(axis=1).reshape(-1, step)
    rms = np.sqrt((mono ** 2).mean(axis=1) + 1.0)
    return np.clip(rms / max(1.0, float(np.percentile(rms, 95))), 0, 1)


# ------------------------------------------------------------------ who is on screen


def turns(words: list[Word], start: float, end: float) -> list[tuple[float, float, str]]:
    """(from, to, speaker) over [start, end], without the short interjections."""
    out: list[list] = []
    for w in sorted(words, key=lambda w: w.start):
        if w.end <= start or w.start >= end:
            continue
        if out and out[-1][2] == w.speaker:
            out[-1][1] = max(out[-1][1], w.end)
        else:
            out.append([w.start, w.end, w.speaker])
    kept: list[list] = []
    for t in out:
        if kept and (t[1] - t[0] < MIN_TURN_S or t[2] == kept[-1][2]):
            kept[-1][1] = max(kept[-1][1], t[1])
        else:
            kept.append(t)
    return [(a, b, who) for a, b, who in kept]


@dataclass
class _Seen:
    t: float
    tiles: dict[str, speaker.Tile | None]


@dataclass
class Cast:
    """Where each speaker's camera is, through the reel."""

    turns: list[tuple[float, float, str]]
    seen: list[_Seen] = field(default_factory=list)
    facts: dict[tuple[str, speaker.Tile], tuple[float, float]] = field(default_factory=dict)  # -> (centre, share)

    def who(self, t: float) -> str | None:
        current = None
        for a, _b, name in self.turns:
            if a > t + 0.05 and current is not None:
                break
            current = name
        return current

    def shot(self, t: float) -> tuple[str, speaker.Tile] | None:
        name = self.who(t)
        near = min(self.seen, key=lambda s: abs(s.t - t), default=None)
        if name is None or near is None:
            return None
        tile = near.tiles.get(name)
        if tile is None:  # a name misread once, between two looks that agree
            before = next((s.tiles.get(name) for s in reversed(self.seen) if s.t < near.t), None)
            after = next((s.tiles.get(name) for s in self.seen if s.t > near.t), None)
            tile = before if before is not None and before == after else None
        return (name, tile) if tile is not None else None

    def visible(self, t: float) -> bool:
        """The person is really to be seen then: their box is there and their camera is on."""
        shot = self.shot(t)
        return shot is not None and shot in self.facts and self.facts[shot][1] >= speaker.ABSENT


def grab(source: Path, t: float, media: MediaInfo) -> np.ndarray | None:
    """One frame of the meeting (BGR)."""
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{max(0.0, t):.3f}", "-i", str(source), "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], check=False, capture_output=True, timeout=120).stdout
    size = media.width * media.height * 3
    return np.frombuffer(raw[:size], np.uint8).reshape(media.height, media.width, 3) if len(raw) >= size else None


def _close(a: speaker.Tile | None, b: speaker.Tile | None) -> bool:
    if a is None or b is None:
        return a is b
    return max(abs(a.x - b.x), abs(a.y - b.y), abs(a.w - b.w), abs(a.h - b.h)) <= 6


def cast(source: Path, media: MediaInfo, words: list[Word], tl: Timeline, cutter: speaker.Cutter,
         min_w: int = speaker.MIN_BOX_W) -> Cast:
    edges = [(float(Fraction(s) / tl.fps), float(Fraction(e) / tl.fps)) for s, e in tl.spans]
    out = Cast(turns(words, edges[0][0], edges[-1][1]))
    names = sorted({who for _, _, who in out.turns})
    known = sorted({w.speaker for w in words})

    def look(t: float) -> _Seen:
        frame = grab(source, t, media)
        if frame is None:
            return _Seen(t, {})
        labels = speaker.read_labels(frame)
        seen = _Seen(t, {n: speaker.find_tile(labels, n, known, media.width, media.height, min_w) for n in names})
        for n, tile in seen.tiles.items():
            if tile is None:
                continue
            tile = speaker.picture(frame, tile)
            # the same box a few pixels out is the same box: one crop, so the picture doesn't twitch
            tile = seen.tiles[n] = next((k[1] for k in out.facts if k[0] == n and _close(k[1], tile)), tile)
            if (n, tile) not in out.facts:
                cutter.reset()
                box = frame[tile.y: tile.y + tile.cut, tile.x: tile.x + tile.w]
                for _ in range(3):
                    alpha = cutter(box)
                out.facts[(n, tile)] = (speaker.centre(alpha), float((alpha > 0.5).mean()))
        return seen

    def refine(a: _Seen, b: _Seen) -> None:
        """Track down the moment the boxes moved (someone joined, a screen was shared)."""
        who = out.who((a.t + b.t) / 2)
        old, new = a.tiles.get(who), b.tiles.get(who)
        if b.t - a.t <= LOOK_FINE_S or old is None or new is None or old == new:
            return
        mid = look((a.t + b.t) / 2)
        out.seen.append(mid)
        refine(a, mid)
        refine(mid, b)

    # evenly over the kept time, not per cut: each look costs a second or two
    count = max(2, math.ceil(tl.seconds / LOOK_EVERY_S))
    marks = [tl.source(tl.seconds * (k + 0.5) / count) for k in range(count)]
    here = [look(t) for t in marks]
    out.seen += here
    for x, y in itertools.pairwise(here):
        if y.t - x.t <= 3 * LOOK_EVERY_S:
            refine(x, y)
    out.seen.sort(key=lambda s: s.t)
    return out


# ------------------------------------------------------------------ captions


@dataclass(frozen=True)
class _Said:
    """One word that was kept (reel seconds)."""

    start: float
    end: float
    text: str
    sure: bool


def _kept_words(words: list[Word], tl: Timeline, word_times: dict | None, least: float) -> list[list[_Said]]:
    """The words of the reel, clause by clause: up to a comma or a full stop, never across a cut."""
    lo = float(Fraction(tl.spans[0][0]) / tl.fps)
    hi = float(Fraction(tl.spans[-1][1]) / tl.fps)
    clauses: list[list[_Said]] = [[]]
    before, line, sure = None, None, iter(())
    for item, text, start, end in timed_words(words, word_times, lo, hi):
        if item is not line:
            line, sure = item, iter(sure_words(word_times, item, least))
        known, middle = next(sure, False), (start + end) / 2
        part = tl.part(middle) if lo <= middle < hi else None
        if part is None:
            continue
        if before is not None and part != before and clauses[-1]:
            clauses.append([])
        before = part
        a = tl.out(max(start, lo))
        clauses[-1].append(_Said(a, max(a + 0.04, min(tl.seconds, tl.out(min(end, hi)))), text, known))
        if text.rstrip("\"')").endswith((",", ".", "?", "!", ";", ":", "…")):
            clauses.append([])
    return [c for c in clauses if c]


def _text(group: list[_Said]) -> str:
    return " ".join(w.text for w in group)


def _long_enough(groups: list[list[_Said]], limit, least: float) -> list[list[_Said]]:
    """The captions, none of them on the screen for less than `least` seconds: a shorter one joins the one
    beside it, or takes some of its words when both would be too long as one. `limit`: the most
    characters a group may have."""
    groups = [list(g) for g in groups]

    def lasts(k: int) -> float:
        end = groups[k][-1].end
        if k + 1 < len(groups):
            after = groups[k + 1][0].start
            return after - groups[k][0].start if after - end < 0.6 else end + 0.2 - groups[k][0].start
        return end - groups[k][0].start

    k = 0
    while k < len(groups):
        beside = [n for n in (k - 1, k) if 0 <= n < len(groups) - 1 and groups[n + 1][0].start - groups[n][-1].end < 0.5]
        if lasts(k) >= least or not beside:
            k += 1
            continue
        n = min(beside, key=lambda n: len(_text(groups[n])) + len(_text(groups[n + 1])))
        both = groups[n] + groups[n + 1]
        if len(_text(both)) <= limit(both):
            groups[n: n + 2] = [both]
            k = n
            continue
        ways = [(min(both[i].start - both[0].start, both[-1].end - both[i].start), i) for i in range(1, len(both))
                if len(_text(both[:i])) <= limit(both[:i]) and len(_text(both[i:])) <= limit(both[i:])]
        if ways and max(ways)[0] > lasts(k):
            i = max(ways)[1]
            groups[n: n + 2] = [both[:i], both[i:]]
        k = max(k, n) + 1
    return groups


def phrases(words: list[Word], tl: Timeline, word_times: dict, *, style: str = "phrase", chars: int = 34) -> list[Cue]:
    """Captions (reel seconds) that break where the speaker does, at commas and full stops, and evenly
    in between. Only words that were kept, and never across a cut. A caption knows the time of each of its
    words when all of them were measured well; without that every `style` is a plain phrase there."""
    from publish.settings import current as publishing
    from slice.pipeline import readable_cues  # late: that module imports this one

    cfg = publishing()

    def few(group: list[_Said]) -> bool:
        return style == "few_words" and all(w.sure for w in group)

    def limit(group: list[_Said]) -> int:
        return FEW_JOINED_CHARS if few(group) else round(chars * JOINED)

    out: list[list[_Said]] = []
    for clause in _kept_words(words, tl, word_times, cfg.reel_cut_min_confidence):
        # a clause is one caption, or several even ones; short ones join up
        short, most = few(clause), FEW_CHARS if few(clause) else chars
        rows = max(1, math.ceil(len(_text(clause)) / most), math.ceil(len(clause) / FEW_WORDS) if short else 1)
        size = math.ceil(len(clause) / rows)
        for i in range(0, len(clause), size):
            part = clause[i: i + size]
            near = bool(out) and part[0].start - out[-1][-1].end < 0.5
            if (near and not short and not few(out[-1]) and len(_text([*out[-1], *part])) <= most
                    and not out[-1][-1].text.endswith((".", "?", "!"))):
                out[-1] += part
            else:
                out.append(part)
    out = _long_enough(out, limit, max(SHORTEST_S, cfg.check_caption_min_s))
    cues = []
    for i, part in enumerate(out):
        last = part[-1].end
        if i + 1 < len(out):
            last = out[i + 1][0].start if out[i + 1][0].start - last < 0.6 else last + 0.2
        timed = tuple(Cue(w.start, w.end, w.text) for w in part) if all(w.sure for w in part) else ()
        cues.append(Cue(part[0].start, max(last, part[0].start + 0.1), _text(part), timed))
    return readable_cues(cues, tl.seconds, FEW_JOINED_CHARS if style == "few_words" else round(chars * JOINED))


# ------------------------------------------------------------------ the frames


def frames_of(source: Path, span: tuple[int, int], media: MediaInfo) -> Iterator[np.ndarray]:
    """The meeting's frames in a range, one by one (BGR). Only at the very end of the file the
    last one may repeat (SHORT_BY frames: its length is rounded). A source that stops
    decoding anywhere else is an error with ffmpeg's own words, not a frozen picture."""
    s, e = span
    size = media.width * media.height * 3
    with tempfile.TemporaryFile() as err:  # not a pipe: nobody reads it while the frames come
        proc = subprocess.Popen(
            [ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{float(Fraction(s) / media.fps):.6f}", "-i", str(source),
             "-map", "0:v:0", "-vf", f"fps={rate_str(media.fps)}", "-frames:v", str(e - s), "-f", "rawvideo", "-pix_fmt",
             "bgr24", "-"], stdout=subprocess.PIPE, stderr=err, bufsize=size)
        last = None
        try:
            for i in range(e - s):
                raw = proc.stdout.read(size) if proc.stdout else b""
                if len(raw) == size:
                    last = np.frombuffer(raw, np.uint8).reshape(media.height, media.width, 3)
                elif last is None or e - s - i > SHORT_BY or e < media.total_frames - SHORT_BY:
                    proc.wait(timeout=30)
                    err.seek(0)
                    said = " ".join(err.read().decode("utf-8", "replace").split())[-300:]
                    at = float(Fraction(s + i) / media.fps)
                    raise RenderAssertError(f"the meeting's video stops at {at:.1f}s: {said or 'no more pictures'}")
                yield last
        finally:
            proc.kill()
            proc.wait()


def _paste(buf: np.ndarray, img: np.ndarray, alpha: np.ndarray | None, x: int, y: int, bottom: int) -> None:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(bottom, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    src = img[y0 - y: y1 - y, x0 - x: x1 - x, ::-1]
    dst = buf[y0:y1, x0:x1, :3]
    if alpha is None:
        dst[:] = src
    else:
        a = alpha[y0 - y: y1 - y, x0 - x: x1 - x, None]
        dst[:] = (src * a + dst * (1 - a)).astype(np.uint8)


class _Composer:
    def __init__(self, board: Storyboard, tl: Timeline, cues, people: Cast, cutter: speaker.Cutter, level, panel, look):
        self.board, self.tl, self.cues, self.people, self.cutter = board, tl, cues, people, cutter
        self.look, self.space = look, space_of(look)
        self.light, self.dark = THEMES[look.colours]
        self.level, self.panel = level, panel
        self.boards = self._usable(board.boards)
        self.starts = [tl.out(b.start) for b in self.boards]
        if self.starts:
            self.starts[0] = 0.0
        self.last_key: object = None
        self.last_s = 0.0
        self.head: tuple[float, float] | None = None  # where the head is in the camera box, followed slowly
        self.close = False  # the larger of the two sizes: it changes at every cut inside one person's talk
        self.room = 0.0  # 1 = the real picture, not the cut-out

    def _usable(self, boards: list[Board]) -> list[Board]:
        """A "screen" board needs a shared screen to show."""
        out = [b for b in boards if b.kind != "screen" or self.panel is not None]
        if out and out[0] is not boards[0]:
            out[0].full = False
        return out

    def _at(self, t: float):
        """(board, when it started) at reel time t."""
        now = None
        for b, s in zip(self.boards, self.starts, strict=True):
            if s <= t + 1e-6:
                now = (b, s)
        return now

    def _speaker(self, buf, c, frame, src_s: float, t: float) -> None:
        desk = self.space.desk
        shot = self.people.shot(src_s)
        if not self.people.visible(src_s):
            self.last_key = None
            draw.waveform(c, self.level, t, desk * 0.55, self.light.ink, desk * 0.45)
        else:
            (_, tile), (mid, share) = shot, self.people.facts[shot]
            if shot != self.last_key:  # someone else
                self.cutter.reset()
                self.last_key, self.head, self.room, self.close = shot, None, 0.0, False
            elif src_s - self.last_s > 1.5 / float(self.tl.fps):  # a cut
                self.close = not self.close
                if src_s - self.last_s > 0.5:
                    self.cutter.reset()
                    self.head, self.room = None, 0.0
            self.last_s = src_s
            box = frame[tile.y: tile.y + tile.cut, tile.x: tile.x + tile.w]
            alpha = None if share > speaker.EVERYWHERE else self.cutter(box)
            x, y = mid, speaker.HEAD_AT
            if alpha is not None:
                here = speaker.head(alpha)
                step = 1.0 if self.head is None else 1 - math.exp(-1 / (FOLLOW_S * float(self.tl.fps)))
                last = self.head or here
                x, y = self.head = (last[0] + (here[0] - last[0]) * step, last[1] + (here[1] - last[1]) * step)
                # something held up to the camera hides the person from the cut-out: show the real picture
                lost = float((alpha > 0.5).mean()) < HIDDEN * share
                self.room = max(0.0, min(1.0, self.room + (0.2 if lost else -0.06)))
            scale = max(W / tile.w, desk / tile.cut)
            left = max(0.0, min(tile.w * scale - W, x * tile.w * scale - W / 2))
            down = 0.0
            if self.close and scale <= CLOSE_ENOUGH:  # larger round the head, which stays where it is
                more = scale * (self.look.cut_zoom_pct / 100 - 1)
                left, down = left + x * tile.w * more, (1 - y) * tile.cut * more
                scale += more
            buf[:desk, :, :3] = speaker.on_white(box, alpha, W, desk, scale, left, self.room, down)[:, :, ::-1]
        c.drawLine(0, desk, W, desk, draw.paint(self.light.ink, 8))

    def _screen(self, buf, c, frame, place) -> None:
        x, y, w, h = self.panel
        part = frame[y: y + h, x: x + w]
        left, top, right, bottom = place
        k = min((right - left) / w, (bottom - top) / h)
        size = (max(2, round(w * k)), max(2, round(h * k)))
        img = cv2.resize(part, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        x0, y0 = round((left + right - size[0]) / 2), round(top)
        _paste(buf, img, None, x0, y0, H)
        c.drawRect(draw.skia.Rect.MakeXYWH(x0, y0, *size), draw.paint(self.light.ink, 6))

    def __call__(self, frame: np.ndarray, src_s: float, t: float) -> np.ndarray:
        buf = np.full((H, W, 4), 255, np.uint8)
        surface, c = draw.canvas_on(buf)
        now = self._at(t)
        b, start = now if now else (None, 0.0)
        cue = next((q for q in self.cues if q.start <= t < q.end), None)
        space, look = self.space, self.look
        said = {"size": look.reel_caption_px, "width": space.caption_width, "style": look.caption_style}
        if b is not None and b.full:
            k = draw.smooth(t, start, 0.2)
            if k < 1:
                self._speaker(buf, c, frame, src_s, t)
                c.drawPaint(draw.paint(self.dark.paper, alpha=k))
            else:
                self.last_key = None
                c.clear(self.dark.paper)
            draw.board(c, b, t, start, self.tl.out, space.full_box, self.dark)
            if b.kind != "quote" and cue is not None:
                draw.caption(c, cue, t, space.full_caption_y, self.dark, **said)
        else:
            self._speaker(buf, c, frame, src_s, t)
            quote = b is not None and b.kind == "quote"
            head, head_start = self._heading(t, start if b is not None else None)
            if cue is not None:
                draw.caption(c, cue, t, space.caption_y, self.light, **said)
            if head and not quote:
                draw.heading(c, head, space, t, head_start, self.light)
            # a drawing keeps its place for as long as it is there, also when its heading comes later
            first, last = start == 0.0, b is not None and b is self.boards[-1]
            texts = [*([self.board.hook] if first else []), *([self.board.takeaway] if last and look.takeaway_s else [])]
            place = space.drawings(0 if quote else max((draw.heading_rows(x, space) for x in texts), default=0))
            if b is not None and b.kind == "screen":
                self._screen(buf, c, frame, place)
            elif b is not None:
                draw.board(c, b, t, start, self.tl.out, place, self.light)
        del surface
        return buf

    def _heading(self, t: float, board_start: float | None) -> tuple[str, float]:
        """The words over the drawings at reel time t, and since when: the hook at first, the last line at the end."""
        ends, takes = self.tl.seconds, self.look.takeaway_s
        if self.board.takeaway and takes and t >= ends - takes:
            return self.board.takeaway, ends - takes
        if self.board.hook and not board_start and t < self.hook_ends():
            return self.board.hook, -1.0
        return "", 0.0

    def hook_ends(self) -> float:
        return max(3.0, self._first_ends())

    def _first_ends(self) -> float:
        return self.starts[1] if len(self.starts) > 1 else self.tl.seconds


def seen_share(people: Cast, tl: Timeline, step_s: float = 0.5) -> float:
    """The share of the reel, 0 to 1, in which its speaker is to be seen."""
    count = max(1, round(tl.seconds / step_s))
    return statistics.fmean(people.visible(tl.source(tl.seconds * (k + 0.5) / count)) for k in range(count))


# ------------------------------------------------------------------ all of it


def render_reel(
    source: Path,
    audio_flac: Path,
    clip: ShortClip,
    media: MediaInfo,
    words: list[Word],
    out_path: Path,
    srt_path: Path,
    work_dir: Path,
    *,
    storyboard: Storyboard,
    look,
    width: int = W,
    height: int = H,
    silences=None,
    card_title: str = "",
    card_picture: Path | None = None,
    word_times: dict | None = None,
    private=(),
    most_s: float = math.inf,
):
    """One reel, published to `out_path` (its captions to `srt_path`). Returns a ShortResult. `private`:
    stretches of the recording nothing may be put back from, `most_s`: the longest the speech may get
    (see fewer_cuts)."""
    from slice.pipeline import (  # late: that module imports this one
        AAC_TOLERANCE_S,
        ShortResult,
        _joins,
    )

    if (width, height) != (W, H):
        raise ValueError("a reel is 1080 x 1920")
    began = time.monotonic()
    if look.hook_seconds <= 0:  # the owner wants to go straight into the talk
        storyboard = replace(storyboard, hook="")
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        fps = media.fps
        tl = timeline(storyboard, audio_flac, media, silences, look, words, word_times=word_times, private=private,
                      most_s=most_s)
        card_frames = max(1, round(look.end_card_seconds * float(fps))) if look.end_card and look.end_card_seconds else 0
        card = None
        if card_frames:
            png = render_end_card(work_dir / "end_card.png", card_title or clip.title, (W, H), card_picture,
                                  headline=look.card_headline, cue=look.card_line, brand=look.brand, safe=space_of(look).safe)
            card = cv2.cvtColor(cv2.resize(cv2.imread(str(png)), (W, H)), cv2.COLOR_BGR2RGBA)
        total = tl.frames + card_frames
        samples = sum(samples_at_frame(e, fps) - samples_at_frame(s, fps) for s, e in tl.spans)
        tail = samples_at_frame(card_frames, fps) if card_frames else 0
        wav = work_dir / "speech.wav"
        loud = sound(tl, audio_flac, wav, tail)
        gain = gain_to_target(measure_lufs(wav), look.target_lufs) if look.loudness else None

        cues = phrases(words, tl, word_times or {}, style=look.caption_style, chars=look.reel_caption_chars)
        srt_tmp = work_dir / "captions.srt"
        srt_tmp.write_text(srt_text(cues), encoding="utf-8")

        cutter = speaker.Cutter()
        try:
            people = cast(source, media, words, tl, cutter, look.min_face_px)
        except Exception as exc:
            if is_fatal(exc):
                raise
            logger.exception("reel %s: the speaker could not be found; their voice is drawn instead", clip.index)
            people = Cast([])
        panel = None
        if any(b.kind == "screen" for b in storyboard.boards):
            panel = _shared_screen(source, tl, media)
        compose = _Composer(storyboard, tl, cues, people, cutter,
                            lambda t: float(loud[min(len(loud) - 1, max(0, int(t * 50)))]) if len(loud) else 0.0, panel, look)
        found = time.monotonic() - began

        tmp, log = work_dir / "reel.mp4", work_dir / "encode.log"
        sound_filter = ["highpass=f=70"]
        if gain is not None:
            sound_filter += [f"volume={gain:.2f}dB", "alimiter=limit=0.85:level=false"]
        cmd = [ffmpeg_bin(), *BASE_ARGS, "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", rate_str(fps),
               "-i", "pipe:0", "-i", str(wav), "-map", "0:v:0", "-map", "1:a:0",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-af", ",".join(sound_filter),
               *shorts_video_args(fps, True), *AUDIO_ARGS, "-frames:v", str(total), "-movflags", "+faststart",
               str(tmp)]
        # ffmpeg's own args turn its input off (-nostdin): here the pictures come in that way
        cmd = [x for x in cmd if x != "-nostdin"]
        limit = began + MAX_SLOWNESS * max(10.0, tl.seconds)
        alive = proc.poll_hook()  # tells the job it is still going, and stops it when the owner cancels
        with log.open("wb") as err:
            enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err)
            try:
                n = 0
                for s, e in tl.spans:
                    for i, frame in enumerate(frames_of(source, (s, e), media)):
                        enc.stdin.write(compose(frame, float(Fraction(s + i) / fps), float(Fraction(n) / fps)).data)
                        n += 1
                        if alive and n % 250 == 0:
                            alive()
                        if time.monotonic() > limit:
                            raise RenderAssertError("the reel took too long to make")
                for _ in range(card_frames):
                    enc.stdin.write(card.data)
                enc.stdin.close()
                code = enc.wait(timeout=600)
            except BaseException:
                enc.kill()
                enc.wait()
                raise
        if code != 0:
            raise RenderAssertError(f"the reel could not be encoded: {log.read_text(errors='replace')[-300:]}")

        header = assert_frames(tmp, total, f"reel {clip.index}")
        want = (samples + tail) / AUDIO_RATE
        if header.audio_duration is None or abs(header.audio_duration - want) > AAC_TOLERANCE_S:
            raise RenderAssertError(f"reel {clip.index} audio is {header.audio_duration}s, expected {want:.3f}s")
        assert_duration(header, total, fps, f"reel {clip.index}", AAC_TOLERANCE_S)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        srt_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, out_path)
        os.replace(srt_tmp, srt_path)
        on_camera = seen_share(people, tl)
        logger.info("reel %s: %.1fs from %d parts, %d boards, on camera %.0f%%, gain_db=%s, %.0fs to find the speaker, "
                    "%.0fs in all", clip.index, tl.seconds, len(tl.spans), len(compose.boards), 100 * on_camera, gain,
                    found, time.monotonic() - began)
        return ShortResult(
            clip, out_path, srt_path, total, float(Fraction(total) / fps), len(cues), header, [], style="reel",
            layout_kind="reel", layout_metrics={"on_camera": round(on_camera, 2), "boards": len(compose.boards),
                            "screen": any(b.kind == "screen" for b in compose.boards)},
            gain_db=gain, hook_text=storyboard.hook, look=look.as_dict(), analysis_s=round(found, 2),
            trimmed_s=round(max(0.0, clip.end - clip.start - tl.seconds), 3),
            speech_s=tl.seconds if card_frames else None, said=" ".join(q.text for q in cues), cues=cues,
            joins=_joins(tl.spans, fps), boards=[b.kind for b in compose.boards],
            drawings=[(b.kind, round(at, 3)) for b, at in zip(compose.boards, compose.starts, strict=True)],
            hook_s=min(compose.hook_ends(), tl.seconds) if storyboard.hook else 0.0)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _shared_screen(source: Path, tl: Timeline, media: MediaInfo):
    """The shared screen's box in the source, or None when nothing is shared."""
    try:
        a, b = float(Fraction(tl.spans[0][0]) / tl.fps), float(Fraction(tl.spans[-1][1]) / tl.fps)
        gray = layout_mod.sample_frames(source, a, b, src_size=(media.width, media.height))
        found = layout_mod.analyse(gray, media.width, media.height, None)
        return found.panel if found.kind == "screen" else None
    except Exception as exc:  # the reel is fine without it
        if is_fatal(exc):
            raise
        logger.warning("reel: shared screen not found (%s: %s)", type(exc).__name__, exc)
        return None
