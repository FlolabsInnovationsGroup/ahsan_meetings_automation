"""YouTube chapters (plan D10).

1. `generate_chapters`: the LLM picks the sentence that introduces each topic
   from the CLEANED transcript (numbered lines, the cleaned time once a minute).
   Sentence-level picks put a chapter exactly where the new topic starts; the
   first version used ~50 s blocks and started 5 of 12 chapters 20-40 s early.
2. `finalize_chapters`: map them onto the final video — shift by what plays
   before the meeting (intro, highlights reel, title card); with a reel,
   prepend "00:00 Highlights"; without one, the first topic starts at 00:00
   — then drop entries that would break YouTube's rules and validate what is
   left.
3. `format_chapters`: the text to paste into the video description.

YouTube only turns a description into chapters when: the first timestamp is
00:00, there are at least 3, each is at least 10 s long, they ascend, and the
description stays under 5000 bytes. Titles must not contain < or >.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from core import ai_notes
from core.logging import get_logger
from core.models import Chapter, Word

from .gemini_client import Caller, DecisionError, make_caller
from .prompts import MEETING_SYSTEM, chapters_prompt, meeting_block
from .reuse import Once, Shared

logger = get_logger(__name__)

MIN_CHAPTERS = 3
MIN_CHAPTER_S = 10.0
MAX_DESCRIPTION_BYTES = 5000
TITLE_LIMIT = 60
LINE_TEXT_LIMIT = 220  # characters of each sentence sent (topic changes show early)
MAX_CHAPTER_S = 600.0  # "no chapter longer than about 10 minutes"
LONG_CHAPTER_FACTOR = 2.5
MIN_TOPIC_S = 45.0  # shorter "chapters" are usually a mis-numbered line


@dataclass
class ChapterResult:
    chapters: list[Chapter]
    ok: bool
    problems: list[str] = field(default_factory=list)
    # the transcript as it was just sent, when the next question may read it from the cache
    ready: str = ""


def chapter_count_range(duration_s: float) -> tuple[int, int]:
    """About one chapter per 4-8 minutes, between 3 and 15."""
    hi = max(MIN_CHAPTERS, min(15, math.ceil(duration_s / 240)))
    lo = max(MIN_CHAPTERS, min(hi, math.floor(duration_s / 480)))
    return lo, hi


def clean_title(title: str) -> str:
    text = re.sub(r"[<>\r\n\t]+", " ", str(title or ""))
    # strip only a real leading timestamp, list number or bullet — never the
    # start of a title like "3D viewer demo"
    text = re.sub(r"^\s*(?:(?:\d{1,2}:)?\d{1,2}:\d{2}\s*[-–—:|•]?\s*|(?:\d+[.)]|[-–—•|])\s+)", "", text)
    text = re.sub(r"\s{2,}", " ", text).strip().strip('"').strip()
    if len(text) > TITLE_LIMIT:
        text = text[: TITLE_LIMIT - 1].rstrip() + "…"
    return text


def _clock(seconds: float, hours: bool = False) -> str:
    total = max(0, math.floor(seconds + 1e-6))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h or hours:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def chapter_lines(clean_words: list[Word]) -> str:
    """One line a sentence, with its number. The time stands on a line of its own, and only when
    another minute has begun: at every sentence it was an eighth of all that was sent."""
    lines, minute = [], -1
    for i, w in enumerate(clean_words):
        if int(w.start // 60) > minute:
            minute = int(w.start // 60)
            lines.append(f"({_clock(w.start)})")
        lines.append(f"{i} {w.word[:LINE_TEXT_LIMIT]}")
    return "\n".join(lines)


def generate_chapters(
    clean_words: list[Word], duration_s: float, *, caller: Caller | None = None, notes: str = "",
    share: bool = False, persist_path: Path | None = None,
) -> ChapterResult:
    """Topic chapters on the cleaned timeline. One retry with the problems
    spelled out; never raises for bad output (chapters are optional). `share`:
    another question about this transcript follows at once, so it is kept ready
    for it. Good chapters are saved at `persist_path` with a fingerprint of all
    that was asked: a re-render with the same cuts asks nothing."""
    if duration_s < (MIN_CHAPTERS + 1) * MIN_CHAPTER_S or len(clean_words) < MIN_CHAPTERS:
        return ChapterResult([], False, ["video too short for chapters"])
    lo, hi = chapter_count_range(duration_s)
    max_min = max(3, round(max(MAX_CHAPTER_S, 0.15 * duration_s) / 60))
    caller = caller or make_caller()
    rules = chapters_prompt(lo, hi, int(MIN_CHAPTER_S), max_min)
    transcript = meeting_block(chapter_lines(clean_words))
    fingerprint = hashlib.sha256("\0".join(
        [str(getattr(caller, "model", "")), MEETING_SYSTEM, rules, transcript, ai_notes.digest(notes)]).encode()).hexdigest()
    if saved := _load_saved(persist_path, fingerprint):
        logger.info("reusing %d saved chapters from %s", len(saved), persist_path)
        return ChapterResult(saved, True)
    ready = transcript if share else ""
    note = ""
    problems: list[str] = []
    for attempt in range(2):
        question = ai_notes.with_notes(f"{rules}\n\n{note}" if note else rules, notes)
        try:
            response = caller.generate(Once(MEETING_SYSTEM), Shared(transcript, question) if share
                                       else f"{transcript}\n\n{question}")
            chapters = _to_chapters(parse_chapter_lines(response.text), clean_words)
            if any(ai_notes.leaks(c.title, notes) for c in chapters):
                raise ValueError("a chapter title repeats the owner's notes")
        except (ValueError, TypeError, AttributeError, KeyError, DecisionError) as exc:
            problems = [f"unusable answer: {exc}"]
            note = 'Your previous answer was not in the form "<line number>|<title>", one per line. Try again.'
            continue
        _, problems = finalize_chapters(chapters, final_duration_s=duration_s, reel_s=0.0)
        long_ones = _too_long(chapters, duration_s)
        if not problems and (not long_ones or attempt == 1):  # long chapters are a quality issue, not invalid
            _save(persist_path, fingerprint, chapters)
            return ChapterResult(chapters, True, ready=ready)
        problems = problems + long_ones
        note = "Your previous chapters were rejected: " + "; ".join(problems) + ". Fix these and answer again."
        logger.warning("chapters rejected (%s), retrying once", "; ".join(problems))
    return ChapterResult([], False, problems, ready)


def _load_saved(path: Path | None, fingerprint: str) -> list[Chapter]:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path is not None else {}
        return [Chapter.model_validate(c) for c in data["chapters"]] if data.get("fingerprint") == fingerprint else []
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def _save(path: Path | None, fingerprint: str, chapters: list[Chapter]) -> None:
    if path is None:
        return
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fingerprint": fingerprint, "chapters": [c.model_dump() for c in chapters]},
                                  ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        logger.warning("the chapters could not be saved: %s", exc)


def _too_long(chapters: list[Chapter], duration_s: float) -> list[str]:
    """Quality problems worth one retry: a chapter far longer than the rest
    (several topics lumped together), or one too short to be a topic (usually
    a mis-numbered line). Not invalid — the retry's answer is used either way."""
    if len(chapters) < 2:
        return []
    bounds = [c.start for c in chapters] + [duration_s]
    lengths = [b - a for a, b in itertools.pairwise(bounds)]
    limit = max(MAX_CHAPTER_S, LONG_CHAPTER_FACTOR * statistics.median(lengths))
    problems = [
        f"the chapter '{c.title}' at {_clock(c.start)} runs {length / 60:.0f} minutes — split it where the "
        "topic, team or item changes"
        for c, length in zip(chapters, lengths, strict=True) if length > limit
    ]
    problems += [
        f"the chapter '{c.title}' at {_clock(c.start)} lasts only {length:.0f} seconds — start each chapter at "
        "the line where its topic really begins"
        for c, length in zip(chapters, lengths, strict=True) if length < MIN_TOPIC_S
    ]
    return problems


_CHAPTER_LINE = re.compile(r"^\[?(\d+)(?:\s+[\d:]+)?\]?\s*\|\s*(.+)$")


def parse_chapter_lines(raw: str) -> list[dict]:
    """'<line number>|<title>' lines; other lines are ignored."""
    items = []
    for line in (raw or "").splitlines():
        m = _CHAPTER_LINE.match(line.strip())
        if m:
            items.append({"i": int(m.group(1)), "t": m.group(2).strip()})
    if not items:
        raise ValueError("no chapter lines in the answer")
    return items


def _to_chapters(items, clean_words: list[Word]) -> list[Chapter]:
    if not isinstance(items, list):
        raise TypeError("no chapters list")
    seen: set[int] = set()
    chapters = []
    for item in items:
        i = int(item["i"])
        if not 0 <= i < len(clean_words) or i in seen:
            continue
        title = clean_title(item.get("t", ""))
        if not title:
            continue
        seen.add(i)
        chapters.append(Chapter(start=float(clean_words[i].start), title=title))
    chapters.sort(key=lambda c: c.start)
    return chapters


def finalize_chapters(
    chapters: list[Chapter], *, final_duration_s: float, reel_s: float = 0.0, intro_s: float = 0.0
) -> tuple[list[tuple[int, str]], list[str]]:
    """Place chapters on the final video and validate. Returns (entries as
    (whole seconds, title), problems); entries is empty whenever problems is
    not — an invalid list must not be published, YouTube would ignore it.

    final.mp4 = intro_s + reel_s (highlights reel + title card) + the
    cleaned meeting + outro. The intro (a few seconds) is never a chapter of
    its own (YouTube needs 10 s): it is part of the first one — "Highlights"
    when there is a reel, else the first topic, forced to 00:00. The outro
    only lengthens the last chapter (`final_duration_s` includes it)."""
    meeting_at = intro_s + reel_s
    body = [(c.start + meeting_at, clean_title(c.title)) for c in sorted(chapters, key=lambda c: c.start)]
    body = [(t, title) for t, title in body if title]
    if reel_s > 0:
        # the first topic starts where the meeting starts, else "Highlights"
        # would also cover the opening of the meeting
        if body:
            body[0] = (meeting_at, body[0][1])
        entries = [(0.0, "Highlights")] + body
    else:
        entries = body
        if entries:
            entries[0] = (0.0, entries[0][1])
    kept: list[tuple[int, str]] = []
    for t, title in entries:
        sec = math.floor(t + 1e-6)
        if kept and sec - kept[-1][0] < MIN_CHAPTER_S:
            continue  # too close to the previous chapter: keep the earlier one
        if kept and sec > final_duration_s - MIN_CHAPTER_S:
            continue  # the last chapter must be at least 10 s long
        kept.append((sec, title))
    problems = validate_chapter_entries(kept, final_duration_s)
    return (kept if not problems else []), problems


def validate_chapter_entries(entries: list[tuple[int, str]], final_duration_s: float) -> list[str]:
    problems = []
    if len(entries) < MIN_CHAPTERS:
        problems.append(f"only {len(entries)} chapters, YouTube needs at least {MIN_CHAPTERS}")
    if entries and entries[0][0] != 0:
        problems.append("the first chapter must start at 00:00")
    for (a, _), (b, _) in itertools.pairwise(entries):
        if b - a < MIN_CHAPTER_S:
            problems.append(f"chapters at {a}s and {b}s are less than {MIN_CHAPTER_S:.0f}s apart")
            break
    if entries and final_duration_s - entries[-1][0] < MIN_CHAPTER_S:
        problems.append("the last chapter is shorter than 10 s")
    for _, title in entries:
        if not title or len(title) > TITLE_LIMIT or "<" in title or ">" in title:
            problems.append(f"invalid title {title!r}")
            break
    if entries and len(format_chapters(entries, final_duration_s).encode("utf-8")) > MAX_DESCRIPTION_BYTES:
        problems.append("chapter list is longer than 5000 bytes")
    return problems


def format_chapters(entries: list[tuple[int, str]], final_duration_s: float) -> str:
    """'00:00 Title' lines; H:MM:SS once past an hour."""
    return "\n".join(f"{_clock(t)} {title}" for t, title in entries) + ("\n" if entries else "")
