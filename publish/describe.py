"""The words and the times that go with each upload (pure: no network, no ffmpeg).

A short is a clip of the SOURCE recording. Where it plays in the full video
is worked out through the render manifest of the cleaned meeting, the same
table the transcript remap uses: final.mp4 = intro + highlights reel + title
card + the cleaned meeting + outro, and the cleaned meeting starts at
job.final_offset_s.

YouTube's rules for what is written here: a title has at most 100 characters
and a description at most 5000 bytes, and neither may contain < or >.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from fractions import Fraction
from pathlib import Path

from core import said
from core.config import get_settings
from core.logging import get_logger
from core.models import JobRecord, RenderManifest
from core.naming import _strip_dates, date_in_text, meeting_date
from core.timeline import fmt_clock, parse_rate
from publish import settings as pub_settings

logger = get_logger(__name__)

TITLE_LIMIT = 100  # characters
DESCRIPTION_LIMIT = 5000  # bytes
# A clip counts as playing in a kept piece of the meeting from this much on.
MIN_OVERLAP_S = 1.0

_ANGLE = re.compile(r"[<>]")
_SHORT_FILE = re.compile(r"shorts/short_(\d+)\.mp4")
_TOPIC_FILE = re.compile(r"topic/topic_(\d+)\.mp4")


@dataclass(frozen=True)
class ShortInfo:
    index: int
    file: str  # its name in job.artifacts and in the zip: shorts/short_01.mp4
    title: str
    hook: str
    source_start: float
    source_end: float
    # whole seconds into the full video where the clip first plays, None when
    # none of it is in the cleaned meeting (a short may use material the
    # cleanup cut)
    at_s: int | None
    # what is said in the clip, when the render recorded it ("" when not): used
    # to check that a title really is about the clip
    text: str = ""
    # how the Short was drawn ('classic' for rows from before the new look), the
    # layout it used and whether the on-screen topic line was shown
    style: str = "classic"
    layout: str = ""
    screen_hook_shown: bool = False
    length_type: str = "standard"
    # why a person has to look at it before it is posted ("" = no need), from the
    # checks of the render
    held: str = ""


@dataclass(frozen=True)
class TopicInfo:
    """One topic cut (topic/topic_NN.mp4) from the render manifest's "topics" rows."""

    index: int
    file: str  # its name in job.artifacts and in the zip: topic/topic_01.mp4
    title: str
    hook: str
    screen_hook: str
    source_start: float
    source_end: float
    cleaned_start: float | None  # seconds on the cleaned meeting's timeline
    cleaned_end: float | None
    duration_s: float  # the topic itself (without the cold open and the card)
    open_s: float  # the cold open's length (0 = none)
    card_s: float  # the title card's length
    # the cut's own chapters: (seconds from the start of the topic itself, title)
    chapters: tuple[tuple[float, str], ...] = ()
    best_score: float = 0.0
    stands_alone: bool = False
    category: str = ""
    thumb_src_s: float | None = None
    # the words said in the cut, all of them, to check that a title is about it
    text: str = ""
    # whole seconds into the full video where the cut's topic first plays (None = unknown)
    at_s: int | None = None
    held: str = ""  # as ShortInfo.held


# ------------------------------------------------------------------ checks


def one_line(text: str, limit: int = TITLE_LIMIT) -> str:
    """One line without < or >, at most `limit` characters."""
    text = " ".join(_ANGLE.sub(" ", str(text or "")).split())
    if len(text) > limit:
        text = text[: limit - 1].rstrip() + "…"
    return text


def title_problem(title: str) -> str | None:
    if not title.strip():
        return "the title is empty"
    if _ANGLE.search(title):
        return "a title can't contain < or >"
    if len(title) > TITLE_LIMIT:
        return f"a title has at most {TITLE_LIMIT} characters"
    return None


def description_problem(description: str) -> str | None:
    if _ANGLE.search(description):
        return "a description can't contain < or >"
    if len(description.encode("utf-8")) > DESCRIPTION_LIMIT:
        return f"a description has at most {DESCRIPTION_LIMIT} bytes"
    return None


# ----------------------------------------------------------- where it plays


def clip_position(manifest: RenderManifest, start: float, end: float, offset_s: float) -> int | None:
    """Whole seconds into final.mp4 where the source stretch [start, end] first
    plays, or None when none of it was kept.

    `manifest` is the cleaned meeting's: each piece maps source frames
    [src_start, src_end) to output frames from out_start, and the cleaned
    meeting starts `offset_s` into final.mp4 (intro + reel + title card). The
    clip's start is used when it was kept; when it was cut, the first kept
    stretch of the clip is (at least MIN_OVERLAP_S of it, so a sliver at a
    cut doesn't count)."""
    fps = parse_rate(manifest.fps)
    for piece in manifest.pieces:
        piece_start = float(Fraction(piece.src_start_frame) / fps)
        piece_end = float(Fraction(piece.src_end_frame) / fps)
        lo, hi = max(piece_start, start), min(piece_end, end)
        if hi - lo >= MIN_OVERLAP_S:
            out_start = float(Fraction(piece.out_start_frame) / fps)
            return math.floor(offset_s + out_start + (lo - piece_start) + 1e-6)
    return None


def load_shorts(job: JobRecord) -> list[ShortInfo]:
    """The job's rendered shorts, from manifest.json (which stays on the server
    when the individual files are removed after zipping), each with the time
    it plays in the full video. Empty for a job without shorts."""
    job_dir = get_settings().jobs_dir / job.job_id
    manifest = _read_json(job_dir / "manifest.json")
    rows = manifest.get("shorts") if isinstance(manifest, dict) else None
    if not isinstance(rows, list):
        return []
    render = _render_manifest(job)
    shorts = []
    for row in rows:
        try:
            match = _SHORT_FILE.fullmatch(str(row["file"]))
            if match is None:
                continue
            artifact = job.artifacts.get(row["file"])
            if artifact is not None and artifact.status != "ok":
                continue
            start, end = float(row["source_start"]), float(row["source_end"])
            at_s = clip_position(render, start, end, job.final_offset_s) if render is not None else None
            text = str(row.get("text") or "")
            shorts.append(ShortInfo(int(match[1]), row["file"], _said_title(row, text),
                                    str(row.get("hook") or ""), start, end, at_s, text,
                                    str(row.get("style") or "classic"), str(row.get("layout") or ""),
                                    bool(row.get("screen_hook_shown")),
                                    str(row.get("length_type") or "standard"),
                                    _held_because(row)))
        except (KeyError, TypeError, ValueError):
            logger.warning("job %s: skipping an unreadable shorts row in manifest.json: %r", job.job_id, row)
    return sorted(shorts, key=lambda s: s.index)


def _held_because(row: dict) -> str:
    if row.get("quality_state") != "hold":
        return ""
    notes = "; ".join(str(n) for n in row.get("quality_notes") or []) or "a check failed"
    return f"{notes}, so it is held for a person: look at it, then publish it by hand."


def rendered_shorts(job: JobRecord) -> set[int]:
    """The number of every short the job rendered: from its artifacts (the
    record of what was delivered) as well as manifest.json, so a manifest row
    that can't be read never makes a short look like it does not exist."""
    found = {short.index for short in load_shorts(job)}
    for name, artifact in job.artifacts.items():
        match = _SHORT_FILE.fullmatch(name)
        if match is not None and artifact.status == "ok":
            found.add(int(match[1]))
    return found


def _number(value, default: float | None = 0.0) -> float | None:
    try:
        found = float(value)
    except (TypeError, ValueError):
        return default
    return found if math.isfinite(found) else default


def _chapter_pairs(rows) -> tuple[tuple[float, str], ...]:
    """The cut's chapters as (seconds, title), in time order, from rows written as
    {"t": 12, "title": "..."}, [12, "..."] or {"start": 12, "title": "..."}."""
    found: list[tuple[float, str]] = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict):
            at = next((_number(row[k], None) for k in ("t", "time", "start", "at_s", "start_s") if k in row), None)
            title = row.get("title")
        elif isinstance(row, (list, tuple)) and len(row) == 2:
            at, title = _number(row[0], None), row[1]
        else:
            continue
        title = one_line(title or "") if isinstance(title, str) else ""
        if at is not None and title:
            found.append((max(0.0, at), title))
    return tuple(sorted(found, key=lambda c: c[0]))


def load_topics(job: JobRecord) -> list[TopicInfo]:
    """The job's rendered topic cuts, from manifest.json (which stays on the
    server when the individual files are removed), each with the time its topic
    first plays in the full video. A row whose artifact did not come out ok is
    skipped. Empty for a job without topic cuts."""
    manifest = _read_json(get_settings().jobs_dir / job.job_id / "manifest.json")
    rows = manifest.get("topics") if isinstance(manifest, dict) else None
    if not isinstance(rows, list):
        return []
    render = _render_manifest(job)
    found = []
    for row in rows:
        try:
            match = _TOPIC_FILE.fullmatch(str(row["file"]))
            if match is None:
                continue
            artifact = job.artifacts.get(row["file"])
            if artifact is not None and artifact.status != "ok":
                continue
            start, end = float(row["source_start"]), float(row["source_end"])
            cleaned_start = _number(row.get("cleaned_start"), None)
            if cleaned_start is not None:
                at_s = math.floor(job.final_offset_s + cleaned_start + 1e-6)
            else:
                at_s = clip_position(render, start, end, job.final_offset_s) if render is not None else None
            thumb = _number(row.get("thumb_src_s"), None)
            found.append(TopicInfo(
                int(match[1]), row["file"], str(row.get("title") or ""), str(row.get("hook") or ""),
                str(row.get("screen_hook") or ""), start, end, cleaned_start,
                _number(row.get("cleaned_end"), None), _number(row.get("duration_s")) or 0.0,
                _number(row.get("open_s")) or 0.0, _number(row.get("card_s")) or 0.0,
                _chapter_pairs(row.get("chapters")), _number(row.get("best_score")) or 0.0,
                bool(row.get("stands_alone")), str(row.get("category") or ""), thumb,
                str(row.get("text") or ""), at_s, _held_because(row)))
        except (KeyError, TypeError, ValueError):
            logger.warning("job %s: skipping an unreadable topics row in manifest.json: %r", job.job_id, row)
    return sorted(found, key=lambda t: t.index)


def rendered_topics(job: JobRecord) -> set[int]:
    """The number of every topic cut the job rendered (manifest rows and ok artifacts)."""
    found = {topic.index for topic in load_topics(job)}
    for name, artifact in job.artifacts.items():
        match = _TOPIC_FILE.fullmatch(name)
        if match is not None and artifact.status == "ok":
            found.add(int(match[1]))
    return found


def _render_manifest(job: JobRecord) -> RenderManifest | None:
    if not job.render_manifest_path:
        return None
    try:
        return RenderManifest.model_validate_json(Path(job.render_manifest_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("job %s: no usable render manifest, so no timestamps for the shorts", job.job_id)
        return None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# ------------------------------------------------------------------- words


def _topic(job: JobRecord) -> str:
    return one_line(job.title or "", 200)


def _title_meeting_date(job: JobRecord) -> str:
    """The meeting's name, with the day when the name has none."""
    topic = one_line(job.title or "", TITLE_LIMIT)
    if not topic:
        return one_line(f"Meeting {meeting_date(job)}")
    if date_in_text(topic) is None:
        day = meeting_date(job)
        return f"{one_line(topic, TITLE_LIMIT - len(day) - 3)} — {day}"
    return topic


def _chapters_text(job: JobRecord) -> str:
    """The chapter lines for the full video (empty when it has none)."""
    if job.chapters_path and Path(job.chapters_path).is_file():
        return Path(job.chapters_path).read_text(encoding="utf-8").strip()
    # chapters.txt is removed with the other files after zipping; its
    # entries are kept in chapters.json
    data = _read_json(get_settings().jobs_dir / job.job_id / "chapters.json")
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return ""
    try:
        return "\n".join(f"{fmt_clock(e['t'])} {one_line(e['title'])}" for e in entries)
    except (KeyError, TypeError, ValueError):
        return ""


# Room kept free for the shorts list that run.py appends (a heading and about
# four lines of "• title — link", each up to ~150 bytes).
SHORTS_ROOM = 800
_FILLER = {"meeting", "meetings", "weekly", "team", "sync", "call", "standup", "update", "updates"}
_STOP = {
    "this", "that", "with", "from", "have", "what", "when", "your", "about", "into", "than", "then", "them",
    "they", "their", "there", "these", "those", "were", "will", "would", "could", "should", "which", "while",
    "where", "does", "more", "most", "some", "only", "just", "also", "been", "being", "over", "after",
    "before", "here", "make", "makes", "made", "like", "very", "much", "many", "need", "needs", "how",
}
_LEADING_TIME = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s*")
_ANY_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?!\d)")
_CLOCK_TIME = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?!\d)(?:\s*[ap]\.?m\b\.?)?|\b\d{1,2}\s*[ap]m\b", re.IGNORECASE)
_CHAPTER_LINE = re.compile(r"^\s*\d{1,2}:\d{2}(?::\d{2})?\s+(.+?)\s*$")


def series_of(title: str) -> str:
    """The team or series in a Zoom meeting name: "IoT Team Meeting (2026-11-04)"
    -> "IoT". Dates, filler words (meeting, weekly, team ...) and stray
    punctuation go; the other words stay as written. "" when nothing is left."""
    text = _CLOCK_TIME.sub(" ", _strip_dates(unicodedata.normalize("NFKC", title or "")))
    words = []
    for raw in text.split():
        word = raw.strip(" \t\"'()[]{}<>|,;:.!?/\\-–—_*&+=~`@#$%^")
        if word and any(c.isalnum() for c in word) and word.lower() not in _FILLER:
            words.append(word)
    return " ".join(_ANGLE.sub(" ", " ".join(words)).split())


def _registry_row(job: JobRecord):
    """The team registry row of the job's meeting (its Zoom topic first, then its
    title), or None when there is none or the registry can't be read."""
    try:
        from publish import series  # here: series imports this module

        info = getattr(job, "zoom_meeting", None)
        for topic in ((info.get("topic") if isinstance(info, dict) else None), job.title):
            if topic:
                row = series.lookup(topic)
                if row is not None:
                    return row
    except Exception:  # a naming nicety must never stop a publish
        logger.warning("could not read the team list for job %s", getattr(job, "job_id", "?"), exc_info=True)
    return None


def _registry_name(job: JobRecord) -> str:
    """The team's own name from the registry (without the company's name before it), or ""."""
    row = _registry_row(job)
    name = one_line(row.label, 60) if row is not None and row.label else ""
    return _without_brand(name) or name


def _without_brand(name: str, brand: str | None = None) -> str:
    brand = pub_settings.current().brand_name if brand is None else brand
    return name[len(brand):].strip() if brand and name.lower().startswith(brand.lower()) else name


def _old_series_label(job: JobRecord, brand: str | None = None) -> str:
    brand = pub_settings.current().brand_name if brand is None else brand
    return f"{brand} {_without_brand(series_of(job.title or ''), brand)}".strip()


def series_label(job: JobRecord, brand: str | None = None) -> str:
    """"<Company> <Team>": the team's name in the registry, else the meeting's series; just
    the company when the meeting has none, and "" when that has no name either (brand_name)."""
    brand = pub_settings.current().brand_name if brand is None else brand
    name = _registry_name(job)
    return f"{brand} {name}".strip() if name and name.lower() != brand.lower() else _old_series_label(job, brand)


def _and_label(moment: str, label: str) -> str:
    return f"{moment} | {label}" if label else moment


def _filled(line: str, **values: str) -> str:
    """One of the owner's lines of a description with its braces filled in. A value that is not known goes with
    the word or comma before it: "of {day}", ", {day}", ": {topic}"."""
    line = _no_times(line)
    for name, value in values.items():
        here = f"{{{name}}}"
        line = line.replace(here, value) if value else re.sub(rf"(?:\s*[,:]|\s+(?:of|on))?\s*{re.escape(here)}", "", line)
    return line.strip()


def _day_of(job: JobRecord) -> str:
    try:
        d = date.fromisoformat(meeting_date(job))
        return f"{d.day} {d:%B %Y}"
    except ValueError:
        return ""


def _series_tag(job: JobRecord) -> str:
    """"Multi-modal perception" -> "#MultiModalPerception", for a team without hashtags of its own;
    "" when empty or the company's name."""
    words = re.findall(r"[^\W_]+", series_of(job.title or ""))
    tag = "".join(w[0].upper() + w[1:] for w in words)[:30]
    return f"#{tag}" if tag and tag.lower() != pub_settings.current().brand_name.lower() else ""


def _own_hashtags(job: JobRecord) -> list[str]:
    """The team's own hashtags from the Teams page (at most 2)."""
    row = _registry_row(job)
    return [t for t in (row.hashtags if row is not None else None) or [] if _valid_hashtag(t)][:2]


def _main_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[^\W\d_]{4,}", text.lower()) if w not in _STOP}


_ANY_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _grounded(title: str, text: str) -> bool:
    """With the clip's own text at hand, a title counts only when at least half
    of its main words are said in the clip and every number and name it states
    was said too (core/said.py); without text the re-rank title is trusted."""
    if not text.strip():
        return True
    if said.unsaid(title, text):
        return False
    words = _main_words(title)
    if not words:
        return True
    spoken = _main_words(text)
    stems = {w[:5] for w in spoken}
    return sum(1 for w in words if w in spoken or w[:5] in stems) * 2 >= len(words)


def _said_title(row: dict, text: str) -> str:
    """A Short's title from its manifest row. One that states a number or a name
    nobody said in it gives way to the on-screen hook (the clip's own words), and
    without a usable one to "" (the Short then waits for a person)."""
    for title in (str(row.get("title") or ""), str(row.get("screen_hook") or "")):
        if title.strip() and not (text.strip() and said.unsaid(title, text)):
            return title
    return ""


def _kept_text(job: JobRecord) -> str:
    """What is said in the full video, "" when no transcript is left."""
    from publish import longdesc

    return longdesc.meeting_text(job, 10_000_000)


_GENERIC_SPEAKER = re.compile(r"(?:speaker|spk|guest|unknown|participant)\W*\d*|\d+", re.IGNORECASE)


def _speaker_names(job: JobRecord) -> set[str]:
    """The name parts (3 letters or more, lower-cased) of the people who spoke in
    the meeting, from the transcript the job kept. Empty when there is no
    transcript left or its speakers are only labels like "SPEAKER_01"."""
    data = _read_json(get_settings().jobs_dir / job.job_id / "segments.json")
    if not isinstance(data, list):
        return set()
    names: set[str] = set()
    for row in data:
        label = str(row.get("speaker") or "").strip() if isinstance(row, dict) else ""
        if not label or _GENERIC_SPEAKER.fullmatch(label) or label in names:
            continue
        names.add(label)
    parts = set()
    for label in names:
        parts.update(w.lower() for w in re.findall(r"[^\W\d_]{3,}", label))
    return parts


# Chapter titles that say nothing about the subject.
_GENERIC_CHAPTER = re.compile(
    r"^(?:(?:the\s+)?(?:intro(?:duction)?s?|welcome|opening|kick-?off|agenda|wrap(?:-?up)?|closing|outro|"
    r"q\s*&\s*a|questions|next steps|action items|misc(?:ellaneous)?|other|updates?|status(?: updates?)?|"
    r"round-?robin|team updates?|recap|summary|break|housekeeping)\b|.*\b(?:team|weekly) (?:updates?|sync)$)",
    re.IGNORECASE)


def _norm_moment(text: str) -> str:
    """A title's moment part, for comparing titles across formats."""
    return " ".join(one_line(text or "").lower().split())


def _chapter_fallback(titles: list[str], names: set[str], room: int, exclude: set[str] | None = None,
                      text: str = "") -> str:
    """The first chapter title that can stand as a video title: about a subject
    (not "Intro" or "Team updates"), at least three words, no person's name and
    nothing from the never-post list, and not one of `exclude` (lower-cased
    titles another video of the meeting already has). With `text` (what is said in
    the video) every number and name in it was said there. "" when there is none."""
    if room < 15:
        return ""
    try:
        from autopilot import never_post

        listed = never_post.entries()
    except Exception:  # noqa: BLE001 - a title fallback must not stop a publish
        listed = None
    for raw in titles:
        title = one_line(raw or "", room)
        if (len(title.split()) < 3 or _GENERIC_CHAPTER.match(title) or _names_someone(title, names)
                or _norm_moment(title) in (exclude or ()) or _leaks(title)
                or (text.strip() and said.unsaid(title, text))
                or listed is None or never_post_match(title, listed)):
            continue
        return title
    return ""


def never_post_match(text: str, listed: list[str]) -> bool:
    from autopilot import never_post

    return never_post.match_words(text, listed) is not None


def _names_someone(title: str, names: set[str]) -> bool:
    """Whether a title names one of `names`: a capitalised word that is a part of
    a speaker's name ("Ahsan explains the cache")."""
    return any(w[0].isupper() and w.lower() in names for w in re.findall(r"[^\W\d_]{3,}", title))


def _best_moment(job: JobRecord) -> tuple[str, str]:
    title, why, _ = _best_moment_full(job)
    return title, why


def best_moment_range(job: JobRecord) -> tuple[float, float] | None:
    """(source_start, source_end) of the same moment the title is taken from
    (what _best_moment picks), or None when there is none."""
    return _best_moment_full(job)[2]


def _best_moment_full(job: JobRecord) -> tuple[str, str, tuple[float, float] | None]:
    """(title, why) of the moment the full video is best known for: the first
    short that passes the grounding check, else the top highlight of the reel
    (both stay in manifest.json after the files are removed), plus its source range.
    ("", "", None) if none."""
    # a short title that failed the check must not come back through the reel, when
    # its rows keep no clip text to check against (manifests of older versions)
    # A title never names a person: one that does is passed over like one that
    # fails the check (the speakers are known only when the job kept them).
    names = _speaker_names(job)
    rejected: set[str] = set()
    for short in load_shorts(job):
        title = one_line(short.title)
        if title and _grounded(title, short.text) and not _names_someone(title, names):
            return title, one_line(_LEADING_TIME.sub("", short.hook), 200), (short.source_start, short.source_end)
        if title:
            rejected.add(title.lower())
    data = _read_json(get_settings().jobs_dir / job.job_id / "manifest.json")
    rows = data.get("highlights") if isinstance(data, dict) else None
    if isinstance(rows, list):
        for row in rows:
            title = one_line(row.get("title") or "") if isinstance(row, dict) else ""
            text = str(row.get("text") or "") if isinstance(row, dict) else ""
            if title and (_grounded(title, text) if text else not rejected) and not _names_someone(title, names):
                try:
                    return title, "", (float(row["source_start"]), float(row["source_end"]))
                except (KeyError, TypeError, ValueError):
                    return title, "", None
    return "", "", None


def _short_titles(job: JobRecord) -> set[str]:
    return {_norm_moment(s.title) for s in load_shorts(job) if s.title}


def _taken_titles(job: JobRecord) -> set[str]:
    """The moments this meeting's Shorts and topic cuts already carry as titles."""
    return _short_titles(job) | {_norm_moment(t.title) for t in load_topics(job) if t.title}


def _full_moment(job: JobRecord, room: int = TITLE_LIMIT) -> str:
    """The moment part of the full video's title, never one that a Short or a
    topic cut of this meeting carries: the next highlight of the reel that no
    Short took, else a chapter title about a real subject. Each is checked
    against what is said in that highlight, or in the video. "" when none is left."""
    taken = _taken_titles(job)
    names = _speaker_names(job)
    kept = _kept_text(job)
    data = _read_json(get_settings().jobs_dir / job.job_id / "manifest.json")
    rows = data.get("highlights") if isinstance(data, dict) else None
    if isinstance(rows, list):
        for row in rows:
            title = one_line(row.get("title") or "") if isinstance(row, dict) else ""
            if (title and _norm_moment(title) not in taken and not _names_someone(title, names)
                    and not _leaks(title) and _grounded(title, str(row.get("text") or "") or kept)):
                return title
    chapter = _chapter_fallback(_chapter_entries(job), names, room, taken, kept)
    if chapter:
        return chapter
    # every good moment went to a Short or a cut: "Full meeting: <the best one>"
    # still says what it is about, and is not the Short's own title
    best, _ = _best_moment(job)
    if (best and len(best.split()) >= 3 and not _GENERIC_CHAPTER.match(best) and not _leaks(best)
            and room >= len("Full meeting: ") + 15):
        return f"Full meeting: {one_line(best, room - len('Full meeting: '))}"
    return ""


def _posted_titles() -> set[str]:
    try:
        # imported here because the ledger sits beside this package
        from ledger.uploads import get_ledger
        return {u.title.strip().lower() for u in get_ledger().posted() if u.title}
    except Exception:  # a title check must never stop a publish
        logger.warning("could not read the posted list to check for a repeated title", exc_info=True)
        return set()


def _title_candidates(job: JobRecord, label: str | None = None) -> list[str]:
    """The topic-first title this meeting gets: "<moment> | FloLabs <Series> — <day>".
    The moment differs from every Short and topic title of the meeting. The day
    is always there; only the moment is shortened to fit TITLE_LIMIT."""
    label = series_label(job) if label is None else label
    room = TITLE_LIMIT - len(label) - 3
    day = meeting_date(job)
    room -= len(day) + 3  # " — <day>"
    if room < 15:
        return []
    # never the title of one of this meeting's Shorts or topic cuts; when no
    # other moment is left the caller falls back to "<meeting> — <day>"
    moment = _full_moment(job, room)
    if not moment:
        return []
    return [f"{_and_label(one_line(moment, room), label)} — {day}"]


def _full_cfg(job: JobRecord) -> pub_settings.Publishing:
    """The settings for this full video: it may be in a test of titles."""
    from . import experiments

    return experiments.cfg_of(job.job_id, "full", 0)


def title_variants(job: JobRecord) -> set[str]:
    """Every title the full video of this job may carry, lower-cased, ignoring
    what is already posted. The autopilot's duplicate check compares these, so
    a repeat can't hide behind a changed team name."""
    if _full_cfg(job).title_style != "topic_first":
        return {_title_meeting_date(job).lower()}
    # both the team-list name and the old name taken from the meeting's title,
    # so renaming a team can't dodge the duplicate-title hold; nor can another company name
    brands = {pub_settings.current().brand_name, pub_settings.DEFAULTS.brand_name}
    found = {t.lower() for brand in brands for label in (series_label(job, brand), _old_series_label(job, brand))
             for t in _title_candidates(job, label)}
    return found | {_title_meeting_date(job).lower()}


def full_title(job: JobRecord) -> str:
    """The full video's title: "<a moment no Short or topic has> | FloLabs <Series> — <day>" (topic_first),
    or the meeting's name and day (meeting_date)."""
    if _full_cfg(job).title_style != "topic_first":
        return _title_meeting_date(job)
    candidates = _title_candidates(job)
    if candidates:
        posted = _posted_titles()
        for title in candidates:
            if title.lower() not in posted:
                return title
    return _title_meeting_date(job)


def _chapter_entries(job: JobRecord) -> list[str]:
    """Chapter titles in order (from chapters.json, else the chapter text)."""
    data = _read_json(get_settings().jobs_dir / job.job_id / "chapters.json")
    entries = data.get("entries") if isinstance(data, dict) else None
    try:
        if isinstance(entries, list):
            return [one_line(e["title"]) for e in entries]
    except (KeyError, TypeError):
        pass
    found = (_CHAPTER_LINE.match(line) for line in _chapters_text(job).splitlines())
    return [one_line(m[1]) for m in found if m]


_HASHTAG_SHAPE = re.compile(r"#[A-Za-z0-9]{1,29}")
_NAME_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*")
_SENTENCE_BREAK = re.compile(r"[.!?:;|\n]\s*|\s[—–-]\s")
_EDGE_PUNCT = ".,;:!?()[]{}\"'“”‘’*_"
_ORDINAL = re.compile(r"\d+(?:st|nd|rd|th)", re.IGNORECASE)
_NOT_NAMES = said.NOT_NAMES
# Plain capitalised words are taken only when they are a known tool, never for the capital alone.
_KNOWN_TOOLS = said.KNOWN_TOOLS
# Words that finish a known tool's name ("Raspberry Pi", "Claude Code"): kept together with it.
_NAME_PARTNERS = {"pi", "code", "compose", "studio", "desktop", "assistant", "pico", "nano", "orin"}
# Short CamelCase words that are real names; any other ("IoC") is a fragment, taken only said in capitals.
_SHORT_CAMEL = {"iot", "ios", "ipad", "imac", "tvos", "ipfs"}
_NOT_ACRONYMS = said.NOT_ACRONYMS


def _ground_set(text: str) -> tuple[set[str], str]:
    low = text.lower()
    return set(re.findall(r"[a-z0-9]+", low)), re.sub(r"[^a-z0-9]", "", low)


def _said(word: str, tokens: set[str], compact: str) -> bool:
    """Whether a name is spoken in the clip: as a word, as a close stem of one, or
    (for names with digits, "ESP 32") with the spaces taken out."""
    low = word.lower()
    if " " in low:  # a name of several words: every part has to be said
        return all(_said(part, tokens, compact) for part in low.split())
    if low in tokens:
        return True
    if len(low) >= 5 and low.isalpha() and low[:5] in {t[:5] for t in tokens if len(t) >= 5}:
        return True
    return any(c.isdigit() for c in low) and low in compact


def _name_like(word: str) -> str | None:
    """Why a word looks like a name or a tool ("digit", "camel", "acronym", "tool"), or None.
    A plain capitalised word ("Sarah", "Battery") never counts on its capital
    alone: it has to be on the known-tools list."""
    if not _NAME_WORD.fullmatch(word) or len(word) > 29:
        return None
    if re.fullmatch(r"[A-Za-z]+\d+[A-Za-z0-9]*", word) and not _ORDINAL.fullmatch(word):
        return "digit" if len(word) >= 3 else None
    if re.search(r"[a-z][A-Z]", word):
        return "camel" if len(word) >= 5 or word.lower() in _SHORT_CAMEL else None
    if re.fullmatch(r"[A-Z]{2,6}", word):
        return None if word.lower() in _NOT_ACRONYMS else "acronym"
    if re.fullmatch(r"[A-Z][a-z]{2,}", word) and word.lower() in _KNOWN_TOOLS:
        return "tool"
    return None


def _names_in(text: str) -> list[str]:
    """The words of `text` that look like tools: a digit inside ("ESP32"),
    CamelCase ("FloBrain", "IoT"), a 2-6 letter all-caps acronym ("MQTT") or a
    known tool ("Redis"). Other capitalised words are never taken (they may be
    people or Title Case)."""
    found: list[str] = []
    for sentence in _SENTENCE_BREAK.split(text):
        words = [raw.strip(_EDGE_PUNCT) for raw in sentence.split()]
        skip = False
        for i, word in enumerate(words):
            if skip:  # the second word of a name already taken ("Pi")
                skip = False
                continue
            kind = _name_like(word)
            if kind is None or word.lower() in _NOT_NAMES:
                continue
            nxt = words[i + 1] if i + 1 < len(words) else ""
            if kind == "tool" and nxt[:1].isupper() and nxt.lower() in _NAME_PARTNERS:
                word, skip = f"{word} {nxt}", True  # "Raspberry Pi" stays one name
            found.append(word)
    return found


def _named_words(job: JobRecord, kind: str, index: int | None = None, limit: int = 10) -> list[str]:
    """The names and tools actually said in a video, as written ("ESP32", "Redis"),
    in the order of its title, hook and chapter titles. A word has to be said in
    the clip's own text (when the render kept it), never names a person who spoke,
    and is never a never-post word. A video's own chapter titles are trusted."""
    try:
        from autopilot import never_post  # here: this module is imported early

        texts: list[tuple[str, bool]] = []  # (text, to be checked against what was said)
        spoken = ""
        if kind == "full":
            title, why = _best_moment(job)
            texts = [(title, True), (why, True)]
            spoken = " . ".join([s.text for s in load_shorts(job)] + [t.text for t in load_topics(job)])
            chapters = _chapter_entries(job)[1:]
        elif kind == "topic":
            info = next((t for t in load_topics(job) if t.index == index), None)
            if info is None:
                return []
            texts, spoken = [(info.title, True), (info.hook, True), (info.screen_hook, True)], info.text
            chapters = [c[1] for c in info.chapters[1:]]
        else:
            info = next((s for s in load_shorts(job) if s.index == index), None)
            if info is None:
                return []
            texts, spoken, chapters = [(info.title, True), (info.hook, True)], info.text, []
        texts += [(c, False) for c in chapters]
        tokens, compact = _ground_set(spoken)
        people = _speaker_names(job)
        found: list[str] = []
        for text, check in texts:
            for word in _names_in(_ANGLE.sub(" ", text or "")):
                low = word.lower()
                if low in {w.lower() for w in found} or low in people or low == "shorts":
                    continue
                if check and spoken.strip() and not _said(word, tokens, compact):
                    continue
                if never_post.match_words(word) is not None:
                    continue
                found.append(word)
        return found[:limit]
    except Exception:  # a hashtag nicety must never stop a publish
        logger.warning("could not find the names in job %s's words", getattr(job, "job_id", "?"), exc_info=True)
        return []


def _team_words(job: JobRecord) -> tuple[set[str], str]:
    name = _team_name(job).lower()
    return set(re.findall(r"[^\W_]+", name.replace("-", ""))) | set(re.findall(r"[^\W_]+", name)), name


def _field_pairs(job: JobRecord) -> tuple[tuple[str, str], ...]:
    """The hashtags (with the plain words of each) of the field the team's name points to, from the
    owner's lines (field_hashtags): robotics -> #Robotics #Engineering ... The line "*" is for a team
    no other line fits, unless it has hashtags of its own."""
    words, name = _team_words(job)
    others: tuple[str, ...] = ()
    for keywords, tags in pub_settings.field_rules(pub_settings.current().field_hashtags):
        for kw in keywords:
            if kw == "*":
                others = tags
            elif kw in words or (" " in kw and kw in name) or (len(kw) >= 5 and any(w.startswith(kw) for w in words)):
                return tuple((t, _plain(t)) for t in tags)
    return () if _own_hashtags(job) else tuple((t, _plain(t)) for t in others)


def _plain(tag: str) -> str:
    """#ComputerVision -> Computer Vision; #IoT stays IoT."""
    return re.sub(r"(?<=[a-z])(?=[A-Z][a-z])", " ", tag.lstrip("#"))


def _valid_hashtag(tag: str) -> bool:
    return _HASHTAG_SHAPE.fullmatch(tag) is not None and any(c.isalpha() for c in tag) and tag.lower() != "#shorts"


def _hashtags(job: JobRecord, extra: str | list[str] | tuple[str, ...] = ()) -> str:
    """Up to the owner's hashtags_max hashtags, space-separated, topic first: the
    `extra` tools and topics said in the video (each "#Name"), the team's own tags,
    those of its field, and the company's (brand_hashtag) always last. Each is letters and digits
    only, at most 30 characters, never #shorts, and appears once (any case).
    YouTube shows the first three above the title and ignores ALL of them when
    a video has more than 60."""
    cfg = pub_settings.current()
    limit, last = cfg.hashtags_max, cfg.brand_hashtag
    if limit <= 0:
        return ""
    if isinstance(extra, str):
        extra = extra.split()
    tags: list[str] = []
    seen: set[str] = {last.lower(), f"#{cfg.brand_name}".lower()}
    own = _own_hashtags(job)
    for tag in (*extra, *own, *(h for h, _ in _field_pairs(job)), *([] if own else [_series_tag(job)])):
        if tag and _valid_hashtag(tag) and tag.lower() not in seen:
            seen.add(tag.lower())
            tags.append(tag)
    return " ".join([*tags[:limit - 1], last] if last else tags[:limit])


def named_hashtags(job: JobRecord, kind: str, index: int | None = None) -> list[str]:
    """"#Redis", "#ESP32" ... the names said in a full video (kind "full"), a topic
    cut ("topic") or a Short ("short", with its number)."""
    return [f"#{w.replace(' ', '')}" for w in _named_words(job, kind, index)]


def search_tags(job: JobRecord, kind: str = "full", index: int | None = None, limit: int = 11) -> list[str]:
    """The hidden search tags (snippet.tags) beside the upload's own marker, as
    plain words, topic first: the names said in the video, the team's field and
    the team, then the company's name last. At most `limit`, no repeats
    (any case), none with a never-post word."""
    try:
        from autopilot import never_post

        found: list[str] = []
        brand = pub_settings.current().brand_name
        words = [*_named_words(job, kind, index), *(plain for _, plain in _field_pairs(job)), _team_name(job)]
        for word in words:
            word = one_line(word, 100)
            if (word and word.lower() not in {t.lower() for t in found} and word.lower() not in ("shorts", brand.lower())
                    and never_post.match_words(word) is None):
                found.append(word)
        return [*found[:max(limit - 1, 0)], brand][:limit] if brand else found[:limit]
    except Exception:  # a tag nicety must never stop a publish
        logger.warning("could not build search tags for job %s", getattr(job, "job_id", "?"), exc_info=True)
        return []


# What stays inside the company: money, credentials and who may get into what.
# "token costs" or "tokens" as AI usage is fine; only credential-like tokens count.
_LEAK = re.compile(
    r"[$€£]|\busd\b|\bdollars?\b|\bbudgets?\b|\bsalar(?:y|ies)\b|\binvoices?\b|\bcredits?\b"
    r"|\bpass(?:words?|codes?)\b|\bsecrets?\b|\bcredentials?\b"
    r"|\b(?:api|access|auth|private|ssh|login|bearer)\s+(?:keys?|tokens?)\b"
    r"|\b(?:keys?|tokens?)\s+(?:leak\w*|expir\w*|rotat\w*)"
    r"|\baccess\s+(?:to|rights|control|requests?|permissions?)\b|\baccount\s+access\b"
    r"|\b(?:give|gave|giving|grant|granted|granting|get|got|need|needs)\s+(?:\w+\s+)?access\b|\bpermissions?\b"
    r"|\b\d[\d,.]*\s?(?:usd|dollars?|rupees|pkr|eur|euros?|gbp)\b",
    re.IGNORECASE)


def _leaks(text: str) -> bool:
    """Whether a line of a public description would give away money amounts,
    API keys, passwords or who has access to what, or holds one of the owner's
    private words (decide/privacy.py)."""
    from decide import privacy

    return _LEAK.search(text or "") is not None or privacy.named(text)


def _redacted_chapters(text: str) -> str:
    """The chapter lines with every chapter whose title leaks internals dropped
    (the timestamps of the others stay). A leaking first chapter is renamed, not
    dropped: the list must start at 0:00. When fewer than 3 chapters remain after
    a drop the list is left out."""
    lines = [line for line in text.splitlines() if line.strip()]
    kept: list[str] = []
    changed = False
    for n, line in enumerate(lines):
        m = _CHAPTER_LINE.match(line)
        if m and _leaks(m[1]):
            changed = True
            if n == 0:
                kept.append(line[:m.start(1)] + "Introduction")
            continue
        kept.append(line)
    if not changed:
        return text
    return "\n".join(kept) if len(kept) >= 3 else ""


def _no_times(text: str) -> str:
    """YouTube reads any m:ss in the description as a timestamp, and the chapter
    list only works when the first one is 0:00, so "9:30" becomes "9.30"."""
    return _ANY_TIME.sub(lambda m: m[0].replace(":", "."), text)


def _summary_lines(job: JobRecord) -> list[str]:
    """The lines above the chapters. None starts with a time, which would break
    YouTube's chapter list."""
    lines, cfg = [], pub_settings.current()
    _, why = _best_moment(job)
    if why and not _leaks(why):
        lines.append(_no_times(why))
    titles = [_no_times(t) for t in _chapter_entries(job)[1:] if t and not _leaks(t)]
    if titles and cfg.desc_also:
        lines.append(one_line(f"{_filled(cfg.desc_also)} {', '.join(titles[:3])}", 250))
    series, brand = _team_name(job), cfg.brand_line
    where = _filled(cfg.desc_meeting, team=series, day=_day_of(job)) if series else ""
    if where or brand:
        lines.append(f"{where} {brand}".strip())
    return lines


def _ai_body(job: JobRecord, kind: str, index: int | None, title: str, text: str, chapters: list[str],
             **more) -> str:
    """The AI-written body of a description (publish/longdesc.py), "" when the
    ai_descriptions setting is off or it could not be made: the template
    summary is used then."""
    try:
        from publish import longdesc

        return longdesc.body_for(job, kind=kind, index=index, title=title, team=_team_name(job), text=text,
                                 chapters=chapters, meeting=job.title or "", **more)
    except Exception:  # a nicety must never stop a publish
        logger.warning("long description failed for job %s", getattr(job, "job_id", "?"), exc_info=True)
        return ""


def full_body(job: JobRecord, ready: str = "") -> str:
    """The AI body of the full video. Its title is not part of the question: the video gets
    another one once it is posted (full_title), and the same words would be paid for again.
    The moments the title is taken from are. `ready`: the transcript, just sent for the
    chapters (decide/chapters.py)."""
    from publish import longdesc

    return _ai_body(job, "full", None, "", longdesc.meeting_text(job, longdesc.LIMITS["full"][2]),
                    _chapter_entries(job), ready=ready, moments=_moments_shown(job))


def _moments_shown(job: JobRecord, most: int = 5) -> list[str]:
    """The titles of the best moments in the highlights reel, best first."""
    data = _read_json(get_settings().jobs_dir / job.job_id / "selection.json")
    rows = data.get("moments") if isinstance(data, dict) else None
    rows = [r for r in rows if isinstance(r, dict) and r.get("in_highlights")] if isinstance(rows, list) else []
    rows.sort(key=lambda r: -float(r.get("score") or 0))
    titles = [one_line(str(r.get("title") or "")) for r in rows]
    return [t for t in dict.fromkeys(titles) if t and not _leaks(t)][:most]


def _shrink(body: str, fits) -> str:
    """The longest start of `body`, in whole lines (never a heading without its
    bullets), for which fits(text) is true; "" when none."""
    lines = body.splitlines()
    while lines:
        lines.pop()
        while lines and (not lines[-1] or (lines[-1].endswith(":") and not lines[-1].startswith("- "))):
            lines.pop()
        if lines and fits("\n".join(lines)):
            return "\n".join(lines)
    return ""


def full_description(job: JobRecord) -> str:
    """What a viewer and a search engine read about the full video: (topic_first)
    a short summary, then the chapters, then links and hashtags. The chapters
    are never cut; extras give way so the text, plus the shorts list run.py
    adds later, stays within YouTube's 5000 bytes."""
    cfg = _full_cfg(job)
    chapters = _redacted_chapters(_chapters_text(job))
    summary = "\n".join(_summary_lines(job)) if cfg.title_style == "topic_first" else ""
    tags = _hashtags(job, named_hashtags(job, "full")) if cfg.hashtags else ""
    links = cfg.links_text.strip()
    ai = full_body(job) if cfg.ai_descriptions else ""

    def build(summary_text: str, links_text: str) -> str:
        return "\n\n".join(p for p in (summary_text, chapters, links_text, tags) if p)

    budget = DESCRIPTION_LIMIT - SHORTS_ROOM
    if ai:  # the AI body gives way first, whole lines at a time; chapters are never cut
        summary = ai
        if len(build(summary, links).encode("utf-8")) > budget:
            summary = _shrink(ai, lambda t: len(build(t, links).encode("utf-8")) <= budget)
    text = build(summary, links)
    if len(text.encode("utf-8")) > budget and links:  # links go first: keep as many whole lines as fit
        kept: list[str] = []
        for line in links.splitlines():
            if len(build(summary, "\n".join([*kept, line])).encode("utf-8")) > budget:
                break
            kept.append(line)
        text = build(summary, "\n".join(kept))
    if len(text.encode("utf-8")) > budget and summary:
        text = build("", "")
    if len(text.encode("utf-8")) > budget and tags:  # the chapters are never cut: hashtags give way last
        for keep in range(len(tags.split()) - 1, 0, -1):
            last = [cfg.brand_hashtag] if cfg.brand_hashtag else []  # topic tags give way first, the company's stays last
            tags = " ".join([*tags.split()[:keep - len(last)], *last])
            text = build("", "")
            if len(text.encode("utf-8")) <= budget:
                break
    return text


def _team_name(job: JobRecord) -> str:
    return _registry_name(job) or series_of(job.title or "")


NO_TITLE_HELD = "no title passed the checks, so it is held for a person: publish it by hand with a title."


def _topic_moment(info: TopicInfo, job: JobRecord) -> str | None:
    """The moment a topic cut's title is made of, or None when only the meeting's
    generic name is left. It must be about the cut's own words (_grounded: half its
    main words and every number it states were said), must not name a person, and
    must differ from every Short title and from the full video's moment."""
    room = TITLE_LIMIT - len(series_label(job)) - 3
    names = _speaker_names(job)
    avoid = _short_titles(job) | {_norm_moment(_full_moment(job, room))}
    avoid.discard("")
    first_chapter = info.chapters[0][1] if info.chapters else ""
    for text in (info.title, first_chapter):
        title = one_line(text, room)
        if (title and room >= 15 and _grounded(title, info.text) and not _names_someone(title, names)
                and _norm_moment(title) not in avoid):
            return title
    # a title that tells a viewer nothing ("<meeting> — topic 1") gets no clicks:
    # the cut's own chapter titles (written from what was said) come next
    return _chapter_fallback([t for _, t in info.chapters], names, room, avoid, info.text) or None


def topic_held(info: TopicInfo, job: JobRecord) -> str | None:
    """Why a topic cut is not posted by itself: a check wants a person to look at it, or
    only the generic fallback title is left. None when nothing is in the way."""
    return info.held or (None if _topic_moment(info, job) else NO_TITLE_HELD)


def topic_title(info: TopicInfo, job: JobRecord) -> str:
    """The topic cut's title: "<the cut's moment> | FloLabs <Team>", with the day
    added when that title is already on the channel (or is the full video's).
    Never the title of a Short or of the full video's moment. When no moment
    passes, the generic "<meeting> — topic N" (the cut is then held for a person,
    see topic_held)."""
    label = series_label(job)
    room = TITLE_LIMIT - len(label) - 3
    moment = _topic_moment(info, job)
    if moment is None:
        return one_line(f"{_topic(job) or 'Meeting'} — topic {info.index}")
    posted = _posted_titles() | {full_title(job).lower()}
    plain = _and_label(moment, label)
    if plain.lower() not in posted:
        return plain
    day = meeting_date(job)
    return _and_label(f"{one_line(moment, room - len(day) - 3)} ({day})", label)


def topic_chapters(info: TopicInfo) -> list[tuple[int, str]]:
    """The cut's chapters as they play in the cut's file: shifted by the cold
    open and the card, "00:00" first (the open and the card belong to the first
    chapter), as the full video's list is. [] when they don't make a valid list
    (at least 3, 10 s apart, the last 10 s long, no < or >)."""
    from decide.chapters import (
        validate_chapter_entries,  # here: keeps this module light to import
    )

    if len(info.chapters) < 3:
        return []
    shift = info.open_s + info.card_s
    entries: list[tuple[int, str]] = []
    for n, (t, title) in enumerate(info.chapters):
        entries.append((0 if n == 0 else math.floor(t + shift + 1e-6), title))
    total = shift + info.duration_s
    if validate_chapter_entries(entries, total):
        return []
    return entries


def topic_description(info: TopicInfo, job: JobRecord, full_url: str | None = None,
                      full_at_s: int | None = None) -> str:
    """What a viewer reads under a topic cut: the hook, where it comes from, the
    link to the full meeting at the moment the topic starts (when the full video
    is on the channel), the cut's own chapters (when they are valid), the owner's
    links and a few hashtags (never #shorts). No line but a chapter starts with
    a time. At most 5000 bytes: the chapters are never cut, extras give way."""
    cfg = pub_settings.current()
    hook = "" if _leaks(info.hook) else _no_times(one_line(info.hook, 300))
    where = _filled(cfg.desc_from_meeting, team=_team_name(job), day=_day_of(job))
    rest = [line for line in (where, cfg.brand_line) if line]
    if full_url and cfg.desc_full_meeting:
        at = full_at_s if full_at_s is not None else info.at_s
        rest.append(f"{_filled(cfg.desc_full_meeting)} {full_url}?t={at}" if at else f"{_filled(cfg.desc_full_meeting)} {full_url}")
    ai = ""
    if cfg.ai_descriptions:
        # not topic_title: that one gets the day added once the cut itself is posted
        ai = _ai_body(job, "topic", info.index, _topic_moment(info, job) or one_line(info.title), info.text,
                      [t for _, t in topic_chapters(info)])
    chapters = _redacted_chapters("\n".join(f"{fmt_clock(t)} {title}" for t, title in topic_chapters(info)))
    tags = _hashtags(job, named_hashtags(job, "topic", info.index)) if cfg.hashtags else ""
    links = cfg.links_text.strip()

    def build(links_text: str, body: str = "") -> str:
        intro = "\n\n".join(p for p in (hook, body, "\n".join(rest)) if p)
        return "\n\n".join(p for p in (intro, chapters, links_text, tags) if p)

    if ai and len(build(links, ai).encode("utf-8")) > DESCRIPTION_LIMIT:
        ai = _shrink(ai, lambda t: len(build(links, t).encode("utf-8")) <= DESCRIPTION_LIMIT)
    text = build(links, ai)
    if len(text.encode("utf-8")) > DESCRIPTION_LIMIT and links:
        kept: list[str] = []
        for line in links.splitlines():
            if len(build("\n".join([*kept, line]), ai).encode("utf-8")) > DESCRIPTION_LIMIT:
                break
            kept.append(line)
        text = build("\n".join(kept), ai)
    return text


def short_title(info: ShortInfo, job: JobRecord) -> str:
    return one_line(info.title) or one_line(f"{_topic(job) or 'Meeting'} — clip {info.index}")


def short_held(info: ShortInfo, job: JobRecord) -> str | None:
    """Why a Short is not posted by itself: a check wants a person to look at it,
    or it has no title of its own, only the generic "<meeting> — clip N". None
    when nothing is in the way."""
    return info.held or (None if one_line(info.title) else NO_TITLE_HELD)


def short_description(info: ShortInfo, job: JobRecord, full_url: str | None = None,
                      cut_url: str | None = None, cut_at_s: int | None = None) -> str:
    """The hook, then where the clip comes from. `full_url` (the full video's
    link, when it is already on the channel) adds a link to that moment; links
    don't work in a Short's description, so it is a nicety. `cut_url` (the topic
    cut's link, when the Short's clip lies inside the cut and the owner's
    shorts_link_target is "topic": see short_cut_position) is linked in its
    place, at `cut_at_s` into the cut."""
    if cut_url:
        return _short_description_cut(info, job, cut_url, cut_at_s)
    lines: list[str] = []
    hook = "" if _leaks(info.hook) else one_line(info.hook, 300)
    if hook:
        lines += [hook, ""]
    lines += [*_short_body_lines(info, job), *_from_full(job)]
    if info.at_s is not None:
        if starts := pub_settings.current().desc_clip_starts:
            lines.append(_filled(starts, time=fmt_clock(info.at_s)))
        if full_url:
            lines.append(f"{full_url}?t={info.at_s}")
    elif full_url:
        lines.append(full_url)
    if pub_settings.current().hashtags:
        tags = _hashtags(job, named_hashtags(job, "short", info.index))
        if tags:
            lines += ["", tags]
    return "\n".join(lines)


def _from_full(job: JobRecord) -> list[str]:
    """"From the full meeting: IoT Team Meeting (2026-11-04)", or [] when the owner took that line out."""
    line, topic = pub_settings.current().desc_from_full, _topic(job)
    if not line:
        return []
    day = "" if date_in_text(topic) is not None else f" ({meeting_date(job)})"
    return [_filled(line, topic=f"{topic}{day}") if topic else _filled(line, topic="") + day]


def _short_body_lines(info: ShortInfo, job: JobRecord) -> list[str]:
    """The AI body of a Short's description and a blank line, or []."""
    if not pub_settings.current().ai_descriptions:
        return []
    body = _ai_body(job, "short", info.index, short_title(info, job), info.text, [])
    return [body, ""] if body else []


def _short_description_cut(info: ShortInfo, job: JobRecord, cut_url: str, cut_at_s: int | None) -> str:
    lines: list[str] = []
    hook = "" if _leaks(info.hook) else one_line(info.hook, 300)
    if hook:
        lines += [hook, ""]
    lines += [*_short_body_lines(info, job), *_from_full(job)]
    if whole := pub_settings.current().desc_whole_topic:
        lines.append(_filled(whole))
    lines.append(f"{cut_url}?t={cut_at_s}" if cut_at_s else cut_url)
    if pub_settings.current().hashtags:
        tags = _hashtags(job, named_hashtags(job, "short", info.index))
        if tags:
            lines += ["", tags]
    return "\n".join(lines)


def short_cut_position(short: ShortInfo, cut: TopicInfo, job: JobRecord) -> int | None:
    """Whole seconds into the topic cut where the Short's clip first plays, or
    None when the clip is not inside the cut (its source stretch, or where it
    plays in the cleaned meeting, falls outside the cut's)."""
    if short.at_s is None or cut.cleaned_start is None or cut.cleaned_end is None:
        return None
    if short.source_start < cut.source_start - 1.0 or short.source_end > cut.source_end + 1.0:
        return None
    cleaned_at = short.at_s - job.final_offset_s
    if not (cut.cleaned_start - 1.0 <= cleaned_at < cut.cleaned_end):
        return None
    return max(0, math.floor(cut.open_s + cut.card_s + max(0.0, cleaned_at - cut.cleaned_start) + 1e-6))


def _shorts_heading() -> str:
    return _filled(pub_settings.current().desc_shorts_heading)


def shorts_block(shorts: list[tuple[int, str, str]]) -> str:
    """The "Shorts from this meeting" list, one line per (index, title, url)."""
    return "\n".join([_shorts_heading(), *(_block_line(title, url) for _, title, url in shorts)])


def with_shorts_block(description: str, shorts: list[tuple[int, str, str]]) -> tuple[str, list[int]]:
    """`description` followed by the shorts list — as many shorts as fit in
    YouTube's 5000 bytes. Returns the text and the indexes that made it in.
    The list's lines don't start with a timestamp, so YouTube can't mistake
    them for chapters."""
    base = description.rstrip()
    lines = [_block_line(title, url) for _, title, url in shorts]
    for count in range(len(lines), 0, -1):
        text = (base + "\n\n" if base else "") + "\n".join([_shorts_heading(), *lines[:count]])
        if len(text.encode("utf-8")) <= DESCRIPTION_LIMIT:
            return text, [index for index, _, _ in shorts[:count]]
    return base, []


def _block_line(title: str, url: str) -> str:
    return f"• {one_line(title)} — {url}"
