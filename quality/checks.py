"""Looks at a finished video the way a person would before posting it.

One ffmpeg pass per file: a black picture, a picture that does not move, loudness and
peaks, the first frame, and the sound itself, which is then searched here for stretches
where nobody speaks and for cuts in the middle of a word. The full video is long, so
only its key frames are looked at (one in about ten seconds).

What is normal in a recording is not a fault of ours: in a long video a black, still or
silent stretch only counts as one when the recording is not black, still or silent
there. The limits are the owner's (the check_* settings).
"""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import numpy as np

from core.errors import is_fatal
from core.logging import get_logger
from core.models import RenderManifest
from core.proc import run_checked
from core.timeline import parse_rate
from slice.captions import Cue
from slice.ffmpeg_wrapper import ffmpeg_bin
from slice.profile import StreamHeader, ffmpeg_timeout, probe_header
from slice.silence import _db, silent_runs

from .report import Report

logger = get_logger(__name__)

# Black is black: a dark slide or a gallery of switched-off cameras (dark grey, with names) is not.
BLACK_PIXEL, BLACK_SHARE = 0.03, 0.995
STILL_NOISE = "-60dB"
FIRST_W, FIRST_H = 270, 480  # the first frame is looked at this small
BLANK_SHARE = 0.006  # less of the first frame than this differs from the rest: it is empty
BLANK_STEP = 24
STILL_STEP = 1.0  # two pictures of the recording differ more than this on average: something moved
RATE = 16000
DEAD_DB = -60.0  # quieter is no sound at all, whatever the recording is like
SPLIT_NEAR_S, SPLIT_SKIP_S = 0.04, 0.01  # listen this close to a cut, but not to its short fade
SPLIT_UNDER_DB = 6.0  # a cut with this close to normal speech on both sides is in a word
LENGTH_SLACK_S = 0.25
EDGE_S = 0.1  # a silence that comes this close to the start or the end of the speech reaches it
LONGEST_SHORT_S = 180.0  # YouTube's limit for a Short
MOST_LOOKS = 6  # how many stretches of a long video are compared with the recording

_BLACK = re.compile(r"black_start:\s*([\d.]+)\s+black_end:\s*([\d.]+)")
_STILL_FROM = re.compile(r"freeze_start:\s*([\d.]+)")
_STILL_TO = re.compile(r"freeze_end:\s*([\d.]+)")
_LUFS = re.compile(r"^\s*I:\s*(-?\d+(?:\.\d+)?|-?inf)\s*LUFS", re.MULTILINE | re.IGNORECASE)
_PEAK = re.compile(r"^\s*Peak:\s*(-?\d+(?:\.\d+)?|-?inf)\s*dBFS", re.MULTILINE | re.IGNORECASE)


@dataclass
class Source:
    """The recording behind a long video, for telling a fault of ours from the way it was recorded."""

    path: Path
    # (the source frames each part shows, where that part starts in the video)
    parts: list[tuple[RenderManifest, float]]
    quiet: object | None = None  # edl/quiet.Quiet, the recording's loudness

    def time(self, at_s: float) -> float | None:
        """Where second `at_s` of the video is in the recording; None in an intro, a card..."""
        for manifest, offset_s in self.parts:
            fps = float(parse_rate(manifest.fps))
            frame = (at_s - offset_s) * fps
            for p in manifest.pieces:
                if 0 <= frame - p.out_start_frame < p.src_end_frame - p.src_start_frame:
                    return (p.src_start_frame + frame - p.out_start_frame) / fps
        return None

    def _picture(self, at_s: float) -> np.ndarray | None:
        at = self.time(at_s)
        return None if at is None else still(self.path, at)

    def is_black(self, start: float, end: float) -> bool | None:
        picture = self._picture((start + end) / 2)
        return None if picture is None else bool(np.mean(picture <= 16 + 255 * BLACK_PIXEL) >= BLACK_SHARE)

    def is_still(self, start: float, end: float) -> bool | None:
        one, two = self._picture(start + 0.2), self._picture(end - 0.2)
        if one is None or two is None:
            return None
        return float(np.mean(np.abs(one.astype(float) - two))) <= STILL_STEP

    def is_silent(self, start: float, end: float) -> bool | None:
        a, b = self.time(start + 0.1), self.time(end - 0.1)
        level = self.quiet.level(a, b) if self.quiet is not None and a is not None and b is not None and b > a else None
        whole = np.percentile(self.quiet.levels, 90) if level is not None else 0.0
        return None if level is None else bool(level < whole - 18)


@dataclass
class Expect:
    """What the finished file should be."""

    seconds: float
    size: tuple[int, int] | None = None
    longest_s: float | None = None
    cards: list[tuple[float, float]] = field(default_factory=list)  # intro, title card, end card: black or still by design
    first_frame: bool = True
    captions: list[Cue] = field(default_factory=list)
    joins: list[float] = field(default_factory=list)  # where two pieces of speech meet
    target_lufs: float | None = None  # None: the sound was not levelled
    loudness_lu: float = 1.0  # how far off that it may be
    silence_db: float | None = None  # quieter than this nobody speaks (None: could not be told)
    gaps_are_faults: bool = True  # pauses were shortened, so a long silence between two words is one of ours
    gap_s: float = 0.0  # pauses up to this are left in by choice
    source: Source | None = None


@dataclass
class _Measured:
    header: StreamHeader
    black: list[tuple[float, float]] = field(default_factory=list)
    still: list[tuple[float, float]] = field(default_factory=list)
    lufs: float | None = None
    peak_db: float | None = None
    first: np.ndarray | None = None
    pcm: np.ndarray | None = None


def check_short(path: Path, want: Expect, cfg, work_dir: Path) -> Report:
    """A Short or a topic cut: every frame and all of the sound."""
    return _checked(path, work_dir, lambda work: _look(path, work, want, black_s=cfg.check_black_s,
                                                      frozen_s=cfg.check_frozen_s), want, cfg, cfg.check_black_s)


def check_full(path: Path, want: Expect, cfg, work_dir: Path) -> Report:
    """The full video: its key frames, its loudness and what kind of file it is."""
    return _checked(path, work_dir, lambda work: _look(path, work, want, black_s=cfg.check_full_black_s), want, cfg,
                    cfg.check_full_black_s)


def _checked(path: Path, work_dir: Path, look: Callable[[Path], _Measured], want: Expect, cfg, black_s: float) -> Report:
    """The report; one with a `problem` when the video could not be checked. Only what must
    stop the job (cancelled, disk full...) is raised."""
    if not Path(path).is_file():
        return Report(problem="the file is not there")
    try:
        work_dir.mkdir(parents=True, exist_ok=True)
        return _judge(look(work_dir), want, cfg, black_s)
    except Exception as exc:
        if is_fatal(exc):
            raise
        logger.exception("%s could not be checked", path)
        return Report(problem=f"the check itself failed ({type(exc).__name__})")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# ------------------------------------------------------------------ measuring


def _look(path: Path, work: Path, want: Expect, *, black_s: float, frozen_s: float | None = None) -> _Measured:
    """One pass over the file. Without `frozen_s` only the key frames are decoded, and the
    sound is measured but not kept."""
    header = probe_header(path)
    whole = frozen_s is not None
    if header.video_frames is None or not header.width:
        return _Measured(header)
    first, pcm = work / "first.gray", work / "sound.raw"
    look = f"blackdetect=d={black_s:g}:pix_th={BLACK_PIXEL}:pic_th={BLACK_SHARE}"
    graph = [f"[0:v]{look}[v]"]
    outputs = ["-map", "[v]"]
    if whole:
        graph = ["[0:v]split=2[a][b]", f"[a]{look},freezedetect=n={STILL_NOISE}:d={frozen_s:g}[v]",
                 f"[b]select='eq(n,0)',scale={FIRST_W}:{FIRST_H},format=gray[one]"]
    if header.audio_codec:
        graph.append("[0:a]ebur128=peak=true:framelog=quiet[s]")
        outputs += ["-map", "[s]"]
    cmd = [ffmpeg_bin(), "-hide_banner", "-nostdin", "-nostats", "-loglevel", "info", "-y",
           *([] if whole else ["-skip_frame", "nokey"]), "-i", str(path), "-filter_complex", ";".join(graph), *outputs,
           "-fps_mode", "passthrough", "-f", "null", "-"]
    if whole:
        cmd += ["-map", "[one]", "-frames:v", "1", "-f", "rawvideo", str(first)]
        if header.audio_codec:
            cmd += ["-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", "-f", "s16le", str(pcm)]
    log = run_checked(cmd, timeout=ffmpeg_timeout(want.seconds)).stderr or ""
    starts, ends = ([float(x) for x in rx.findall(log)] for rx in (_STILL_FROM, _STILL_TO))
    end = header.video_duration or want.seconds
    out = _Measured(header, black=[(float(a), float(b)) for a, b in _BLACK.findall(log)],
                    still=[(a, ends[i] if i < len(ends) else end) for i, a in enumerate(starts)],
                    lufs=_last(_LUFS, log), peak_db=_last(_PEAK, log))
    if whole:
        picture = np.fromfile(first, np.uint8) if first.is_file() else np.zeros(0, np.uint8)
        out.first = picture if len(picture) == FIRST_W * FIRST_H else None
        out.pcm = np.fromfile(pcm, "<i2") if pcm.is_file() else None
    return out


def _last(rx: re.Pattern, log: str) -> float | None:
    found = [x for x in rx.findall(log) if "inf" not in x.lower()]
    return float(found[-1]) if found else None


def still(path: Path, at_s: float) -> np.ndarray | None:
    """One frame, small and grey; None when there is none."""
    raw = subprocess.run([ffmpeg_bin(), "-v", "error", "-nostdin", "-ss", f"{max(0.0, at_s):.3f}", "-i", str(path),
                          "-frames:v", "1", "-vf", "scale=320:180,format=gray", "-f", "rawvideo", "-"], check=False,
                         capture_output=True, timeout=120).stdout
    return np.frombuffer(raw, np.uint8) if len(raw) == 320 * 180 else None


def _levels(pcm: np.ndarray, window_s: float) -> np.ndarray:
    size = round(RATE * window_s)
    windows = pcm[: len(pcm) // size * size].reshape(-1, size)
    step = max(1, RATE * 60 // size)  # a minute at a time: a topic cut is long, the server is small
    return np.concatenate([_db(windows[i: i + step]) for i in range(0, len(windows), step)] or [np.zeros(0)])


# ------------------------------------------------------------------ judging


def _outside(spans: list[tuple[float, float]], cards: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The spans without the parts that lie in a card."""
    left = list(spans)
    for a, b in cards:
        left = [piece for s, e in left for piece in ((s, min(e, a)), (max(s, b), e)) if piece[1] - piece[0] > 1e-3]
    return left


def _secs(value: float) -> str:
    return f"{value:.1f} s" if value < 10 else f"{value:.0f} s"


def _judge(m: _Measured, want: Expect, cfg, black_s: float) -> Report:
    report = Report()
    _file(report, m.header, want)
    _picture(report, m, want, cfg, black_s)
    _sound(report, m, want, cfg)
    _captions(report, want.captions, cfg)
    return report


def _file(report: Report, h: StreamHeader, want: Expect) -> None:
    report.measured |= {"width": h.width, "height": h.height, "duration_s": h.video_duration}
    if h.video_frames is None or not h.width:
        report.add("file", "the file holds no picture", fault=True)
        return
    if want.size is not None and (h.width, h.height) != want.size:
        report.add("file", f"the picture is {h.width}x{h.height}, not {want.size[0]}x{want.size[1]}", fault=True)
    if h.video_codec not in (None, "h264") or h.audio_codec not in (None, "aac"):
        report.add("file", f"the file is {h.video_codec} with {h.audio_codec} sound, not H.264 with AAC", fault=True)
    if h.video_duration is not None and abs(h.video_duration - want.seconds) > LENGTH_SLACK_S:
        report.add("file", f"it lasts {_secs(h.video_duration)} instead of {_secs(want.seconds)}", fault=True)
    if want.longest_s is not None and (h.video_duration or 0.0) > want.longest_s:
        report.add("file", f"it lasts {_secs(h.video_duration)}, more than the {want.longest_s:g} s a Short may have", fault=True)


def _picture(report: Report, m: _Measured, want: Expect, cfg, black_s: float) -> None:
    looks = 0
    for start, end in sorted(_outside(m.black, want.cards), key=lambda s: s[0] - s[1]):
        if end - start <= black_s:
            continue
        looks += 1
        if want.source is not None and looks > MOST_LOOKS:
            break  # the longest ones were compared: enough to know whose fault it is
        recorded = want.source.is_black(start, end) if want.source is not None else None
        if recorded:
            report.add("black", f"the recording itself is black for {_secs(end - start)}", at_s=start, value=end - start)
        else:
            report.add("black", f"the picture is black for {_secs(end - start)}", fault=True, at_s=start, value=end - start)
    if want.first_frame and m.first is not None:
        middle = float(np.median(m.first))
        shown = float(np.mean(np.abs(m.first.astype(float) - middle) > BLANK_STEP))
        report.measured["first_frame_pct"] = round(100 * shown, 1)
        if shown < BLANK_SHARE:
            report.add("first_frame", "the first frame is empty", fault=True)
    looks = 0
    for start, end in sorted(_outside(m.still, want.cards), key=lambda s: s[0] - s[1]):
        if end - start <= cfg.check_frozen_s or any(s < end and start < e for s, e in m.black):
            continue
        looks += 1
        if want.source is not None and (looks > MOST_LOOKS or want.source.is_still(start, end) is not False):
            continue  # a slide that is only being talked about
        report.add("frozen", f"the picture does not move for {_secs(end - start)}", at_s=start, value=end - start)


def _sound(report: Report, m: _Measured, want: Expect, cfg) -> None:
    report.measured |= {"lufs": m.lufs, "peak_db": m.peak_db}
    if not m.header.audio_codec or m.lufs is None or m.lufs <= -69.9:
        report.add("sound", "there is no sound", fault=True)
        return
    if want.target_lufs is not None and abs(m.lufs - want.target_lufs) > want.loudness_lu:
        how = "quieter" if m.lufs < want.target_lufs else "louder"
        report.add("loudness", f"it is {abs(m.lufs - want.target_lufs):.1f} LU {how} than it should be", value=m.lufs)
    if want.target_lufs is not None and m.peak_db is not None and m.peak_db > cfg.check_peak_db:
        report.add("peak", f"its loudest peak is {m.peak_db:.1f} dB (the limit is {cfg.check_peak_db:g})", value=m.peak_db)
    if m.pcm is None:
        return
    levels = _levels(m.pcm, 0.05)
    limit = max(cfg.check_gap_s, want.gap_s)
    silent = want.silence_db if want.silence_db is not None else DEAD_DB
    runs = _outside(silent_runs(levels, silent, limit), want.cards)
    # a quiet start or end is no broken video: the picture is there, and nobody was cut off
    over = min([a for a, b in want.cards if b >= want.seconds - LENGTH_SLACK_S], default=len(levels) * 0.05)
    report.measured["longest_gap_s"] = round(max((e - s for s, e in runs), default=0.0), 2)
    for looks, (start, end) in enumerate(sorted(runs, key=lambda s: s[0] - s[1])):
        if end - start <= limit or looks >= MOST_LOOKS:
            break
        recorded = want.source.is_silent(start, end) if want.source is not None else None
        inside = start > EDGE_S and end < over - EDGE_S
        fault = recorded is False if want.source is not None else want.gaps_are_faults and inside
        report.add("gap", f"{'the sound is missing' if recorded is False else 'nobody speaks'} for {_secs(end - start)}",
                   fault=fault, at_s=start, value=end - start)
    _split_words(report, m.pcm, want.joins, silent, cfg)


def _split_words(report: Report, pcm: np.ndarray, joins: list[float], silent_db: float, cfg) -> None:
    """Cuts with speech right up to them on both sides: half a word before or after."""
    fine = _levels(pcm, 0.01)
    spoken = fine[fine > silent_db]
    if not joins or not len(spoken):
        return
    loud = float(np.median(spoken)) - SPLIT_UNDER_DB

    def level(a: float, b: float) -> float:
        piece = pcm[max(0, round(a * RATE)): max(0, round(b * RATE))]
        return float(_db(piece.reshape(1, -1))[0]) if len(piece) else -120.0

    split = [t for t in joins if level(t - SPLIT_NEAR_S, t - SPLIT_SKIP_S) > loud
             and level(t + SPLIT_SKIP_S, t + SPLIT_NEAR_S) > loud]
    report.measured |= {"cuts": len(joins), "cuts_in_a_word": len(split)}
    if split and 100 * len(split) / len(joins) > cfg.check_split_words_pct:
        note = "the cut goes" if len(joins) == 1 else f"{len(split)} of {len(joins)} cuts go"
        report.add("split", f"{note} through a word", at_s=split[0], value=len(split))


def _captions(report: Report, cues: list[Cue], cfg) -> None:
    if not cues:
        return
    over = [a for a, b in itertools.pairwise(cues) if b.start < a.end - 1e-3]
    if over:
        report.add("captions", "two captions are on the screen at once", at_s=over[0].end, value=len(over))
    quick = [c for c in cues if c.end - c.start < cfg.check_caption_min_s - 1e-3
             or len(c.text) > cfg.check_caption_cps * (c.end - c.start) + 1e-3]
    report.measured |= {"captions": len(cues), "captions_too_quick": len(quick)}
    if 100 * len(quick) / len(cues) > cfg.check_caption_pct:
        report.add("captions", f"{len(quick)} of {len(cues)} captions are gone too quickly to be read", value=len(quick))


# ------------------------------------------------------------------ helpers for the callers


def joins_of(manifest: RenderManifest, offset_s: float = 0.0) -> list[float]:
    """Where the pieces of a rendered part meet, in seconds of the video it is in."""
    fps = parse_rate(manifest.fps)
    return [offset_s + float(Fraction(p.out_start_frame) / fps) for p in manifest.pieces[1:]]
