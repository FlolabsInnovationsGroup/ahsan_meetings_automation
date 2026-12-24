"""What is where in a finished video, in seconds of the file itself: intro, opening, title card, the talk
with its chapters and cuts, and for a Short the words on its first frames, its drawings and its closing
card. Only we know this. It is written down when the video is made, because the job's files are deleted
soon after, and is laid beside YouTube's viewing curve later (analytics/retention.py).

A part is {kind, start_s, end_s, label}; a cut is a moment, so it starts and ends at the same second."""

from __future__ import annotations

import itertools
from fractions import Fraction

from core.timeline import parse_rate

MOST_CUTS = 40  # of a long video only the longest: the curve has one point for every hundredth of it
LABEL = 80


def _part(kind: str, start: float, end: float, label: str | None = None) -> dict:
    return {"kind": kind, "start_s": round(start, 2), "end_s": round(end, 2), "label": " ".join((label or "").split())[:LABEL] or None}


def _cuts(manifest, offset: float) -> list[dict]:
    """Where something of the meeting was taken out, and how much."""
    if manifest is None:
        return []
    fps = parse_rate(manifest.fps)
    found = []
    for before, piece in itertools.pairwise(manifest.pieces):
        gone = float(Fraction(piece.src_start_frame - before.src_end_frame) / fps)
        found.append((gone, offset + float(Fraction(piece.out_start_frame) / fps)))
    longest = sorted(found, reverse=True)[:MOST_CUTS]
    return [_part("cut", at, at, f"{gone:.0f} seconds left out" if gone >= 1.5 else None) for gone, at in longest if gone > 0]


def _chapters(chapters, offset: float, end: float) -> list[dict]:
    """`chapters`: [(second in the talk, title)]."""
    starts = sorted((offset + at, title) for at, title in chapters)
    return [_part("chapter", at, starts[n + 1][0] if n + 1 < len(starts) else end, title)
            for n, (at, title) in enumerate(starts) if at < end]


def _sorted(parts: list[dict]) -> list[dict]:
    return sorted((p for p in parts if p["end_s"] > p["start_s"] or p["kind"] == "cut"), key=lambda p: (p["start_s"], -p["end_s"]))


def of_full(out, chapters) -> list[dict]:
    """`out`: outputs.RenderOutputs. `chapters`: core.models.Chapter, on the timeline of the cleaned meeting."""
    body, end = out.final_offset_s, out.final_duration_s - out.outro_s
    opening = 0.0
    if out.highlights is not None:
        opening = float(Fraction(out.highlights.expected_frames) / parse_rate(out.highlights.fps))
    return _sorted([
        _part("intro", out.intro_at_s, out.intro_at_s + out.intro_s),
        _part("opening", out.opening_at_s, out.opening_at_s + opening,
              "The best moment" if out.opening == "best_moment" else "Highlights"),
        _part("card", body - out.card_s, body), _part("body", body, end),
        *_chapters([(c.start, c.title) for c in chapters], body, end), *_cuts(out.cleaned, body),
        _part("end_card", end, out.final_duration_s, "Outro")])


def of_topic(result, chapters: list[dict]) -> list[dict]:
    """`result`: outputs.TopicRender. `chapters`: [{t, title}] from the start of the topic itself."""
    body = result.open_s + result.card_s
    end = body + result.body_s
    return _sorted([
        _part("opening", 0.0, result.open_s), _part("card", result.open_s, body), _part("body", body, end),
        *_chapters([(c["t"], c["title"]) for c in chapters], body, end), *_cuts(result.body, body),
        _part("end_card", end, end + result.outro_s, "Outro")])


def of_short(result) -> list[dict]:
    """`result`: slice.pipeline.ShortResult."""
    end = result.speech_s if result.speech_s is not None else result.duration_s
    drawings = [*result.drawings, ("", end)]
    return _sorted([
        _part("hook_card", 0.0, min(result.hook_s, end), result.hook_text), _part("body", 0.0, end),
        *(_part("drawing", at, drawings[n + 1][1], kind) for n, (kind, at) in enumerate(result.drawings)),
        *(_part("cut", at, at) for at in result.joins), _part("end_card", end, result.duration_s)])
