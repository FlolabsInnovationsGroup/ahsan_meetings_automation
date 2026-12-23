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
from dataclasses import dataclass, field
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
from slice import layout as layout_mod
from slice.captions import Cue, caption_cues, srt_text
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
DESK = 700  # the speaker stands behind a line drawn here
CAPTION_Y, HEADING_Y = DESK + 100, DESK + 245
BOX_TOP, BOX_TOP_PLAIN = DESK + 325, DESK + 215  # with and without a heading line
FULL_CAPTION_Y = 1425

LOOK_EVERY_S = 4.0  # how often the camera boxes are looked up
LOOK_FINE_S = 0.35  # ...and how closely a change of layout is tracked down
MIN_TURN_S = 0.8  # a shorter interjection doesn't move the picture to someone else
MAX_SLOWNESS = 45.0  # give up when a second of reel takes longer than this to make
TAKEAWAY_S = 2.4
FOLLOW_S = 1.2  # how slowly the picture follows the head
CAPTION_CHARS = 34
JOINED_CHARS = 52  # two short captions as one: still two rows of the picture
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


def timeline(board: Storyboard, audio_flac: Path, media: MediaInfo, silences, look) -> Timeline:
    from slice.pipeline import _pause_spans  # late: that module imports this one

    spans: list[tuple[int, int]] = []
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
        spans += piece
    return Timeline(join(spans), media.fps)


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


def phrases(words: list[Word], tl: Timeline, word_times: dict) -> list[Cue]:
    """Captions (reel seconds) that break where the speaker does, at commas and full stops, and evenly
    in between. Only words that were kept, and never across a cut."""
    lo = float(Fraction(tl.spans[0][0]) / tl.fps)
    hi = float(Fraction(tl.spans[-1][1]) / tl.fps)
    clauses: list[list[Cue]] = [[]]
    before = None
    for w in caption_cues(words, lo, hi, max_words=1, max_chars=200, bridge_s=0.0, word_times=word_times):
        part = tl.part((w.start + w.end) / 2 + lo)
        if part is None:
            continue
        if before is not None and part != before and clauses[-1]:
            clauses.append([])
        before = part
        a = tl.out(w.start + lo)
        w = Cue(a, max(a + 0.04, min(tl.seconds, tl.out(w.end + lo))), w.text)
        clauses[-1].append(w)
        if w.text.rstrip("\"')").endswith((",", ".", "?", "!", ";", ":", "…")):
            clauses.append([])
    out: list[list[Cue]] = []
    for clause in filter(None, clauses):  # a clause is one caption, or several even ones; short ones join up
        rows = max(1, math.ceil(len(" ".join(w.text for w in clause)) / CAPTION_CHARS))
        size = math.ceil(len(clause) / rows)
        for i in range(0, len(clause), size):
            part = clause[i: i + size]
            joined = " ".join(w.text for w in [*(out[-1] if out else []), *part])
            near = bool(out) and part[0].start - out[-1][-1].end < 0.5
            if near and len(joined) <= CAPTION_CHARS and not out[-1][-1].text.endswith((".", "?", "!")):
                out[-1] += part
            else:
                out.append(part)
    cues = []
    for i, part in enumerate(out):
        last = part[-1].end
        if i + 1 < len(out):
            last = out[i + 1][0].start if out[i + 1][0].start - last < 0.6 else last + 0.2
        cues.append(Cue(part[0].start, max(last, part[0].start + 0.1), " ".join(w.text for w in part)))
    from slice.pipeline import readable_cues  # late: that module imports this one

    return readable_cues(cues, tl.seconds, JOINED_CHARS)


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
    def __init__(self, board: Storyboard, tl: Timeline, cues, people: Cast, cutter: speaker.Cutter, level, panel):
        self.board, self.tl, self.cues, self.people, self.cutter = board, tl, cues, people, cutter
        self.level, self.panel = level, panel
        self.boards = self._usable(board.boards)
        self.starts = [tl.out(b.start) for b in self.boards]
        if self.starts:
            self.starts[0] = 0.0
        self.last_key: object = None
        self.last_s = 0.0
        self.mid: float | None = None  # where the head is, followed slowly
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
        shot = self.people.shot(src_s)
        if not self.people.visible(src_s):
            self.last_key = None
            draw.waveform(c, self.level, t, DESK * 0.55)
        else:
            (_, tile), (mid, share) = shot, self.people.facts[shot]
            if shot != self.last_key or abs(src_s - self.last_s) > 0.5:  # someone else, or a cut
                self.cutter.reset()
                self.last_key, self.mid, self.room = shot, None, 0.0
            self.last_s = src_s
            box = frame[tile.y: tile.y + tile.cut, tile.x: tile.x + tile.w]
            alpha = None if share > speaker.EVERYWHERE else self.cutter(box)
            if alpha is not None:
                here = speaker.centre(alpha)
                step = 1.0 if self.mid is None else 1 - math.exp(-1 / (FOLLOW_S * float(self.tl.fps)))
                mid = self.mid = here if self.mid is None else self.mid + (here - self.mid) * step
                # something held up to the camera hides the person from the cut-out: show the real picture
                lost = float((alpha > 0.5).mean()) < HIDDEN * share
                self.room = max(0.0, min(1.0, self.room + (0.2 if lost else -0.06)))
            scale = max(W / tile.w, DESK / tile.cut)
            left = max(0.0, min(tile.w * scale - W, mid * tile.w * scale - W / 2))
            buf[:DESK, :, :3] = speaker.on_white(box, alpha, W, DESK, scale, left, self.room)[:, :, ::-1]
        c.drawLine(0, DESK, W, DESK, draw.paint(draw.INK, 8))

    def _screen(self, buf, c, frame, top: float) -> None:
        x, y, w, h = self.panel
        part = frame[y: y + h, x: x + w]
        k = min((W - 60) / w, (draw.BOTTOM - top) / h)
        size = (max(2, round(w * k)), max(2, round(h * k)))
        img = cv2.resize(part, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        x0, y0 = (W - size[0]) // 2, round(top)
        _paste(buf, img, None, x0, y0, H)
        c.drawRect(draw.skia.Rect.MakeXYWH(x0, y0, *size), draw.paint(draw.INK, 6))

    def __call__(self, frame: np.ndarray, src_s: float, t: float) -> np.ndarray:
        buf = np.full((H, W, 4), 255, np.uint8)
        surface, c = draw.canvas_on(buf)
        now = self._at(t)
        b, start = now if now else (None, 0.0)
        cue = next((q.text for q in self.cues if q.start <= t < q.end), "")
        if b is not None and b.full:
            k = draw.smooth(t, start, 0.2)
            if k < 1:
                self._speaker(buf, c, frame, src_s, t)
                c.drawPaint(draw.paint(draw.NAVY, alpha=k))
            else:
                self.last_key = None
                c.clear(draw.NAVY)
            draw.board(c, b, t, start, self.tl.out, draw.FULL_BOX, dark=True)
            if b.kind != "quote":
                draw.caption(c, cue, FULL_CAPTION_Y, draw.IVORY)
        else:
            self._speaker(buf, c, frame, src_s, t)
            end = self.tl.seconds
            head, head_start = "", 0.0
            if self.board.takeaway and t >= end - TAKEAWAY_S:
                head, head_start = self.board.takeaway, end - TAKEAWAY_S
            elif self.board.hook and (b is None or start == 0.0) and t < max(3.0, self._first_ends()):
                head, head_start = self.board.hook, -1.0
            draw.caption(c, cue, CAPTION_Y)
            if head and not (b is not None and b.kind == "quote"):
                draw.heading(c, head, HEADING_Y, t, head_start)
            top = BOX_TOP if b is not None and (start == 0.0 or b is self.boards[-1]) else BOX_TOP_PLAIN
            if b is not None and b.kind == "screen":
                self._screen(buf, c, frame, top)
            elif b is not None:
                draw.board(c, b, t, start, self.tl.out, (draw.LEFT, top, draw.RIGHT, draw.BOTTOM))
        del surface
        return buf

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
):
    """One reel, published to `out_path` (its captions to `srt_path`). Returns a ShortResult."""
    from slice.pipeline import (  # late: that module imports this one
        AAC_TOLERANCE_S,
        ShortResult,
        _joins,
    )

    if (width, height) != (W, H):
        raise ValueError("a reel is 1080 x 1920")
    began = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        fps = media.fps
        tl = timeline(storyboard, audio_flac, media, silences, look)
        card_frames = max(1, round(look.end_card_seconds * float(fps))) if look.end_card and look.end_card_seconds else 0
        card = None
        if card_frames:
            png = render_end_card(work_dir / "end_card.png", card_title or clip.title, (W, H), card_picture,
                                  headline=look.card_headline, line=look.card_line)
            card = cv2.cvtColor(cv2.resize(cv2.imread(str(png)), (W, H)), cv2.COLOR_BGR2RGBA)
        total = tl.frames + card_frames
        samples = sum(samples_at_frame(e, fps) - samples_at_frame(s, fps) for s, e in tl.spans)
        tail = samples_at_frame(card_frames, fps) if card_frames else 0
        wav = work_dir / "speech.wav"
        loud = sound(tl, audio_flac, wav, tail)
        gain = gain_to_target(measure_lufs(wav), look.target_lufs) if look.loudness else None

        cues = phrases(words, tl, word_times or {})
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
                            lambda t: float(loud[min(len(loud) - 1, max(0, int(t * 50)))]) if len(loud) else 0.0, panel)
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
            joins=_joins(tl.spans, fps), boards=[b.kind for b in compose.boards])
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
