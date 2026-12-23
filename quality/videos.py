"""The checks for each kind of video a job makes: what is expected of it, and what a
fault leads to by the owner's choice. The results go to the job's quality.json."""

from __future__ import annotations

import time
from fractions import Fraction
from pathlib import Path

from core.logging import get_logger
from slice.pipeline import MAX_SHORT_SPANS, ShortResult

from . import report as reports
from .checks import LONGEST_SHORT_S, Expect, Source, check_full, check_short, joins_of
from .report import Report

logger = get_logger(__name__)

PAUSE_SLACK_S = 0.2


def _silence_db(silences, gain_db: float | None) -> float | None:
    """Below this level nobody speaks in the finished video; None when the job could not
    tell a pause from a quiet talker."""
    if silences is None or silences.threshold_db is None or (silences.note and not silences.ranges):
        return None
    return silences.threshold_db + (gain_db or 0.0)


def _done(job_dir: Path, name: str, found: Report, began: float) -> Report:
    found.measured["seconds_to_check"] = round(time.monotonic() - began, 1)
    reports.save(job_dir, name, found.as_dict())
    logger.info("checks: %s: %s%s", name, found.state or "not checked", "".join(f"; {n}" for n in found.notes()))
    return found


def decided(job_dir: Path, name: str, found: Report, state: str) -> None:
    """What became of the video goes into quality.json too: "hold" when it waits for a
    person, "dropped" when it was thrown away."""
    if found.problem != reports.OFF:
        reports.save(job_dir, name, {**found.as_dict(), "state": state or "unchecked"})


def short(result: ShortResult, look, silences, cfg, job_dir: Path, name: str, size: tuple[int, int]) -> Report:
    began = time.monotonic()
    silence_db = _silence_db(silences, result.gain_db)
    trimmed = result.style in ("new", "reel") and look.trim_pauses and silence_db is not None
    return _done(job_dir, name, check_short(result.path, Expect(
        seconds=result.duration_s, size=size, longest_s=LONGEST_SHORT_S,
        cards=[(result.speech_s, result.duration_s)] if result.speech_s is not None else [],
        captions=result.cues, joins=result.joins,
        target_lufs=look.target_lufs if result.gain_db is not None else None, loudness_lu=cfg.check_loudness_lu,
        silence_db=silence_db,
        # only where pauses were shortened (with too many cuts in one Short the shortest stay in on purpose)
        gaps_are_faults=trimmed and len(result.joins) + 1 < MAX_SHORT_SPANS,
        gap_s=look.max_pause_s + PAUSE_SLACK_S if trimmed else 0.0,
    ), cfg, job_dir / "tmp" / "check"), began)


def full(out, inp, look, cfg) -> Report:
    """The final video. `out` is outputs.RenderOutputs, `inp` outputs.RenderInputs."""
    began = time.monotonic()
    end = out.final_duration_s
    parts = [(out.cleaned, out.final_offset_s)]
    if out.highlights is not None:
        parts.append((out.highlights, out.opening_at_s))
    cards = [(out.intro_at_s, out.intro_at_s + out.intro_s), (out.final_offset_s - out.card_s, out.final_offset_s), (end - out.outro_s, end)]
    return _done(inp.job_dir, "final.mp4", check_full(out.final_path, Expect(
        seconds=float(Fraction(out.final_frames) / inp.media.fps), size=(inp.media.even_width, inp.media.even_height),
        cards=[(a, b) for a, b in cards if b > a], first_frame=False,
        target_lufs=look.target_lufs if out.loudness_gain_db is not None else None,
        loudness_lu=cfg.check_loudness_long_lu, source=Source(inp.source, parts, inp.quiet),
    ), cfg, inp.job_dir / "tmp" / "check"), began)


def topic(cut, inp, silences, gain_db: float | None, target_lufs: float, cfg, name: str) -> Report:
    """A topic cut. `cut` is outputs.TopicRender."""
    began = time.monotonic()
    body_at = cut.open_s + cut.card_s
    parts = [(cut.body, body_at)] if cut.body is not None else []
    joins = joins_of(cut.body, body_at) if cut.body is not None else []
    if cut.opening is not None and cut.open_s:
        parts.append((cut.opening, 0.0))
    return _done(inp.job_dir, name, check_short(cut.path, Expect(
        seconds=cut.duration_s, size=(inp.media.even_width, inp.media.even_height),
        cards=[(a, b) for a, b in ((cut.open_s, body_at), (cut.duration_s - cut.outro_s, cut.duration_s)) if b > a],
        joins=joins, target_lufs=target_lufs if gain_db is not None else None, loudness_lu=cfg.check_loudness_long_lu,
        silence_db=_silence_db(silences, gain_db), source=Source(inp.source, parts, inp.quiet),
    ), cfg, inp.job_dir / "tmp" / "check"), began)


def long_state(found: Report, cfg) -> str:
    """What a full or topic video's checks mean: "" (not checked), "pass", "warn" or "hold"."""
    return "hold" if found.failed and cfg.check_failed_long == "hold" else found.state
