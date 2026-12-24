"""One Short made again with a few things changed, without editing the meeting again.

A person says what is wrong (the words on the first frame, the last line, the title, where it
starts or ends, the drawings, the look) and only that Short is rendered again, from the plan the
job saved (reel_plans.json). No AI is asked. The new one has to pass the same checks as every
other Short (quality/); until then the old one stays where it is, and when anything goes wrong it
stays for good.

This works while the job's files are on the server. The recording itself is often deleted right
after the edit; then it is fetched from Zoom once more. A Short that is on YouTube already stays
there as it is: YouTube cannot swap a video. The other programs get the new one.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

from archive import allowed, db
from archive import keep as archive_keep
from archive.rule import NEVER_POST, TEAM_OFF
from core import said
from core.config import get_settings
from core.errors import JobCancelled
from core.logging import get_logger
from core.models import ArtifactInfo, JobRecord, JobStatus, Segment, ShortClip, Word
from core.registry import SETTINGS
from ledger import audit
from publish import media
from publish import settings as publishing

logger = get_logger(__name__)

LOOKS = ("reel", "new", "classic")
LOOK_LABELS = {value: label.split(" (")[0] for value, label in SETTINGS["shorts_style"].choices if value in LOOKS}
DRAWINGS = ("keep", "none")
AROUND_S = 60.0  # how much before and after the reel is shown to choose the ends from
PAD_BEFORE_S, PAD_AFTER_S = 0.25, 0.35  # around the first and the last sentence, as far as there is room
NO_SUCH = "There is no such reel."


class CantFix(ValueError):
    """Why this reel can't be changed like that, in words for a person."""


@dataclass(frozen=True)
class Wish:
    """What to change; None leaves it as it is."""

    hook: str | None = None
    takeaway: str | None = None
    title: str | None = None
    start_sentence: int | None = None
    end_sentence: int | None = None
    drawings: str | None = None
    look: str | None = None

    @property
    def empty(self) -> bool:
        return all(v is None for v in self.__dict__.values()) or self == Wish(drawings="keep")


@dataclass(frozen=True)
class _Reel:
    """What there is to work with."""

    row: dict
    meeting: dict
    job: JobRecord
    clip: ShortClip
    style: str
    plan: dict | None
    words: list[Word]  # without the private ones
    sentences: list[Segment]
    private: list[tuple[float, float]]


@dataclass(frozen=True)
class Fix:
    """A change that can be made: everything was checked that can be checked without rendering."""

    reel_id: str
    clip: ShortClip
    style: str
    wish: Wish
    changes: tuple[str, ...]
    on_youtube: bool
    always: tuple[tuple[float, float], ...] = field(default=())  # new stretches, see storyboard.between


# ------------------------------------------------------------------ what is there


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _rows(reel_id: str) -> tuple[dict, dict]:
    archive_keep.catch_up()
    with db.connect() as con:
        row = db.get(con, "reel", reel_id)
        meeting = db.get(con, "meeting", row["job_id"]) if row else None
    if row is None or meeting is None:
        raise CantFix(NO_SUCH)
    verdict = allowed(meeting["topic"], meeting["meeting_id"], meeting["team_key"], title=meeting["title"])
    if verdict.reason in (NEVER_POST, TEAM_OFF):
        raise CantFix(NO_SUCH)  # not even that there is one
    return row, meeting


def _gone(meeting: dict) -> CantFix:
    try:
        until = datetime.fromisoformat(meeting["files_gone_at"]).astimezone(publishing.team_zone())
    except (TypeError, ValueError):
        return CantFix("The files of this meeting are no longer on the server, so its reel can't be changed any more.")
    return CantFix(f"The files of this meeting were on the server until {until.day} {until:%b %Y, %H:%M}. Its reel can't be "
                   "changed any more.")


def _private(folder: Path, job: JobRecord) -> list[tuple[float, float]]:
    """The stretches nothing may be made from: cut, still to be answered, or called private since."""
    from decide import privacy
    from ledger.uploads import source_of

    lines = privacy.overview(folder, source_of(job))["lines"]
    spans = [(line["start"], line["end"]) for line in lines
             if line["answer"] == "private" or (line["answer"] is None and line.get("action") in ("cut", "hold"))]
    return privacy.widened(spans, publishing.current().privacy_margin_s)


def _load(reel_id: str) -> _Reel:
    from api.jobs import job_store
    from decide import privacy
    from deliver import PLANS_FILE

    row, meeting = _rows(reel_id)
    if row["withdrawn_at"]:
        raise CantFix("This reel was withdrawn and is not used any more.")
    job = job_store.get(row["job_id"])
    folder = get_settings().jobs_dir / row["job_id"]
    words, sentences = _json(folder / "transcript.json"), _json(folder / "segments.json")
    if job is None or job.files_deleted or not words or not sentences:
        raise _gone(meeting)
    if job.status != JobStatus.DONE:
        raise CantFix("This meeting is being edited right now. Try again when it is done.")
    if job.youtube_busy:
        raise CantFix("Videos of this meeting are being uploaded right now. Try again when that is done.")
    if not Path(job.source_path or "-").is_file() and not job.zoom_meeting_uuid:
        raise CantFix("The recording of this meeting is no longer on the server, and it can't be fetched again.")
    plans = _json(folder / PLANS_FILE)
    entry = next((e for e in plans if e.get("index") == row["idx"]), None) if isinstance(plans, list) else None
    if entry is None:
        raise CantFix("This reel was made before a single reel could be changed. Edit the meeting again instead.")
    private = _private(folder, job)
    return _Reel(row, meeting, job, ShortClip.model_validate(entry["clip"]), entry["style"], entry.get("plan"),
                 privacy.public_words([Word.model_validate(w) for w in words], private),
                 [Segment.model_validate(s) for s in sentences], private)


def _kept(reel: _Reel) -> list[tuple[float, float]]:
    return [(a, b) for a, b in reel.plan["keep"]] if reel.plan else [(reel.clip.start, reel.clip.end)]


def _share(s: Segment, spans) -> float:
    return sum(max(0.0, min(s.end, b) - max(s.start, a)) for a, b in spans)


def _in(s: Segment, spans) -> bool:
    return _share(s, spans) > (s.end - s.start) / 2


def read(reel_id: str) -> dict:
    """The reel as it is, with the sentences around it, numbered, to choose its start and end from."""
    reel = _load(reel_id)
    kept = _kept(reel)
    around = [(n, s) for n, s in enumerate(reel.sentences, 1)
              if s.end > reel.clip.start - AROUND_S and s.start < reel.clip.end + AROUND_S
              and not _share(s, reel.private)]
    return {"reel_id": reel_id, "title": reel.clip.title, "look": reel.style,
            "looks": [{"value": v, "label": LOOK_LABELS[v]} for v in LOOKS],
            "hook": reel.plan["hook"] if reel.plan else reel.row["hook"] or "",
            "takeaway": reel.plan["takeaway"] if reel.plan else "", "drawings": len(reel.plan["boards"]) if reel.plan else 0,
            "seconds": reel.row["duration_s"], "on_youtube": _on_youtube(reel),
            "sentences": [{"n": n, "in_reel": _in(s, kept), "text": " ".join(s.text.split())} for n, s in around]}


def _on_youtube(reel: _Reel) -> bool:
    from ledger.uploads import get_ledger, short_item

    found = get_ledger().get(short_item(reel.job, reel.row["idx"]).key)
    return found is not None and found.state in ("published", "uploading", "unsure")


# ------------------------------------------------------------------ may it be made


def _words_ok(what: str, text: str, reel: _Reel, spoken: said.Spoken, chars: int, count: int | None) -> str:
    """The text for the picture or the title, or CantFix: never something nobody said, a person's
    name or an address, and never cut without saying so."""
    from publish.describe import _grounded
    from reel.storyboard import _people, _text

    text = " ".join(text.split())
    if not text:
        return ""
    if len(text) > chars or (count and len(text.split()) > count):
        raise CantFix(f"{what} is too long: at most {f'{count} words and ' if count else ''}{chars} characters.")
    if missing := said.unsaid(text, spoken, ordinary=said.lower_case(w.word for w in reel.words)):
        raise CantFix(f'Nobody says "{missing}" in this reel, so it can\'t stand in {what[0].lower()}{what[1:]}.')
    if not _grounded(text, spoken.text):  # the rule of every title: half of its main words were said
        raise CantFix(f'Nobody says anything like "{text}" in this reel, so it can\'t stand in {what[0].lower()}{what[1:]}.')
    shown = _text(text, chars, count or 100, _people(w.speaker for w in reel.words), sentence=True)
    if shown.strip(" ,;:-") != text.strip(" ,;:-"):
        raise CantFix(f"{what} can't hold a person's name, a link, an address or a phone number.")
    return text


def _limits(clip: ShortClip, style: str) -> tuple[float, float]:
    from slice.pipeline import REEL_MIN_S

    cfg, settings = publishing.current(), publishing.effective()
    card = cfg.shorts_end_card_seconds if cfg.shorts_end_card and style != "classic" else 0.0
    most = cfg.shorts_long_max_seconds if clip.length_type == "long" and style != "reel" else settings.shorts_max_s
    least = min(settings.shorts_min_s, REEL_MIN_S)  # what the AI may pick is stricter than what a person may
    return least, max(least, most - card)


def _window(reel: _Reel, wish: Wish) -> tuple[ShortClip, tuple[tuple[float, float], ...], list[tuple[float, float]]]:
    """(the clip with its new ends, the new stretches, everything that is left in it)."""
    clip, kept = reel.clip, _kept(reel)
    if wish.start_sentence is None and wish.end_sentence is None:
        return clip, (), kept
    inside = [n for n, s in enumerate(reel.sentences, 1) if _in(s, kept)]
    first = wish.start_sentence or (inside[0] if inside else None)
    last = wish.end_sentence or (inside[-1] if inside else None)
    if first is None or last is None or not 1 <= first <= last <= len(reel.sentences):
        raise CantFix("Those sentences don't fit: the first must come before the last, and both must be in the meeting.")

    def span(n: int) -> tuple[float, float]:
        s = reel.sentences[n - 1]
        before = reel.sentences[n - 2].end if n > 1 else 0.0
        after = reel.sentences[n].start if n < len(reel.sentences) else s.end + PAD_AFTER_S
        return min(s.start, max(before, s.start - PAD_BEFORE_S)), max(s.end, min(after, s.end + PAD_AFTER_S))

    start = clip.start if wish.start_sentence is None else span(first)[0]
    end = clip.end if wish.end_sentence is None else span(last)[1]
    always = [span(n) for n in (wish.start_sentence, wish.end_sentence) if n is not None]
    if start < kept[0][0]:
        always.append((start, kept[0][0]))
    if end > kept[-1][1]:
        always.append((kept[-1][1], end))
    clip = clip.model_copy(update={"start": round(start, 3), "end": round(end, 3)})
    from decide import privacy

    left = privacy.merged([(max(a, start), min(b, end)) for a, b in (*kept, *always) if a < end and start < b])
    return clip, tuple(always), left


def plan(reel_id: str, wish: Wish) -> Fix:
    """What would be made. Raises CantFix with the reason when it can't be."""
    if wish.empty:
        raise CantFix("Say what to change: the hook, the last line, the title, where it starts or ends, the drawings or the look.")
    reel = _load(reel_id)
    with publishing.for_job(get_settings().jobs_dir / reel.job.job_id):
        return _plan(reel, wish)


def _plan(reel: _Reel, wish: Wish) -> Fix:
    from reel.storyboard import HOOK_CHARS, HOOK_WORDS, TAKEAWAY_CHARS, TAKEAWAY_WORDS

    style = wish.look or reel.style
    if style not in LOOKS or wish.drawings not in (None, *DRAWINGS):
        raise CantFix(f"The look can be {', '.join(LOOKS)}, and the drawings can be kept or left out.")
    if style != "reel" and (wish.takeaway or wish.drawings):
        raise CantFix("Only the reel look has a last line and drawings.")
    if style == "classic" and wish.hook:
        raise CantFix("The classic look has no words on the first frame.")
    if style == "new" and wish.hook == "":
        raise CantFix("The new look always opens with some words. Say others, or choose the reel look.")
    clip, always, left = _window(reel, wish)
    if any(a < end and start < b for a, b in reel.private for start, end in left):
        raise CantFix("Something private is said there, so it can't be in a reel.")
    seconds, (least, most) = sum(b - a for a, b in left), _limits(clip, style)
    if always and not least <= seconds <= most:
        raise CantFix(f"That would be {seconds:.0f} seconds long. A reel has {least:.0f} to {most:.0f}.")
    spoken = said.Spoken(" ".join(w.word for w in reel.words if any(a - 0.5 <= (w.start + w.end) / 2 < b + 0.5 for a, b in left)))
    changes = []
    if wish.hook is not None:
        hook = _words_ok("The hook", wish.hook, reel, spoken, HOOK_CHARS, HOOK_WORDS)
        wish = replace(wish, hook=hook)
        changes.append(f'the first frame says "{hook}"' if hook else "there are no words on the first frame")
    if wish.takeaway is not None:
        takeaway = _words_ok("The last line", wish.takeaway, reel, spoken, TAKEAWAY_CHARS, TAKEAWAY_WORDS)
        wish = replace(wish, takeaway=takeaway)
        changes.append(f'the last line is "{takeaway}"' if takeaway else "there is no last line")
    if wish.title is not None:
        title = _words_ok("The title", wish.title, reel, spoken, 100, None)
        if not title or "<" in title or ">" in title:
            raise CantFix("The title can't be empty or hold < or >.")
        wish = replace(wish, title=title)
        changes.append(f'the title is "{title}"')
    if always:
        changes.append(f"it runs for about {seconds:.0f} seconds")
        if wish.start_sentence is not None:
            changes.append(f'it starts with "{_short(reel.sentences[wish.start_sentence - 1].text)}"')
        if wish.end_sentence is not None:
            changes.append(f'it ends with "{_short(reel.sentences[wish.end_sentence - 1].text)}"')
    if wish.drawings == "none":
        changes.append("it has no drawings")
    if style != reel.style:
        changes.append(f"it gets the {style} look")
    return Fix(reel.row["reel_id"], clip, style, wish, tuple(changes), _on_youtube(reel), always)


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 60 else text[:57].rstrip() + "..."


# ------------------------------------------------------------------ making it


def _storyboard(reel: _Reel, fix: Fix, clip: ShortClip, words, word_times):
    """The saved plan with the changes in it."""
    from reel.model import Storyboard
    from reel.storyboard import _tokens, between, spoken_hook

    if reel.plan is not None:
        board = Storyboard.from_dict(reel.plan)
        if fix.always:
            board = between(board, clip, _tokens(clip, words, word_times), list(fix.always))
    else:
        keep = (clip.start, clip.end)
        text = " ".join(w.word for w in words if keep[0] <= (w.start + w.end) / 2 < keep[1])
        board = Storyboard([keep], hook=spoken_hook(clip, said.Spoken(text)))
    return replace(board, boards=[] if fix.wish.drawings == "none" else board.boards,
                   hook=board.hook if fix.wish.hook is None else fix.wish.hook,
                   takeaway=board.takeaway if fix.wish.takeaway is None else fix.wish.takeaway)


def _source(job: JobRecord, check: Callable[[], None]) -> Path:
    """The recording: the one that is here, else fetched from Zoom again (the job's own record is not touched)."""
    if job.source_path and Path(job.source_path).is_file():
        return Path(job.source_path)
    from pipeline import _fetch_zoom_recording

    copy = job.model_copy(deep=True)
    _fetch_zoom_recording(copy, lambda _job: check())
    return Path(copy.source_path)


def _at_quiet_ends(clip: ShortClip, was: ShortClip, folder: Path, source: Path, duration: float, most_s: float) -> ShortClip:
    """An end that was moved goes to the quietest spot beside it, like every other cut."""
    from edl.quiet import Quiet
    from pipeline import LEVELS_FILE, measured_levels
    from pipeline import _at_quiet_ends as moved

    cfg = publishing.current()
    if clip == was or cfg.cut_search_s <= 0:
        return clip
    levels = measured_levels(source, folder / LEVELS_FILE, duration)
    at = moved(clip, Quiet(levels, cfg.cut_search_s, cfg.cut_lead_in_s), duration, most_s) if len(levels) else clip
    return at.model_copy(update={k: getattr(clip, k) for k in ("start", "end") if getattr(clip, k) == getattr(was, k)})


def make(fix: Fix, check: Callable[[], None] = lambda: None) -> None:
    """Render the Short again and put it in the place of the old one. Raises when it can't be
    made or a check finds a fault; the old one is then untouched."""
    from core import memory

    reel = _load(fix.reel_id)
    folder = get_settings().jobs_dir / reel.job.job_id
    work = folder / "tmp"
    had_source = bool(reel.job.source_path) and Path(reel.job.source_path).is_file()
    source = None
    shutil.rmtree(work, ignore_errors=True)
    try:
        source = _source(reel.job, check)
        with publishing.for_job(folder):
            result, found = _render(reel, fix, folder, work, source)
            check()
            _swap(reel, result, found, folder)
            _in_its_test(reel, fix, result)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        memory.release_models()
        if source is not None and not had_source and get_settings().delete_source_when_done:
            source.unlink(missing_ok=True)
            source.with_suffix(".vtt").unlink(missing_ok=True)


def _render(reel: _Reel, fix: Fix, folder: Path, work: Path, source: Path):
    """(the ShortResult in the work folder, what the checks found)."""
    from outputs import _card_picture, _judged, _low_camera
    from publish import experiments
    from quality import videos as checks
    from quality.report import OFF, Report
    from slice.ffmpeg_wrapper import extract_audio_flac
    from slice.fonts import find_font
    from slice.pipeline import load_job_silences, render_short_clip
    from slice.profile import probe_media


    settings, cfg = publishing.effective(), publishing.current()
    # a reel that is in a test keeps its side
    look = publishing.looks(experiments.cfg_of(reel.job.job_id, "short", reel.row["idx"])).shorts
    recording = probe_media(source)
    work.mkdir(parents=True, exist_ok=True)
    flac = work / "audio.flac"
    extract_audio_flac(source, flac, recording.audio_channels, recording.duration)
    clip = _at_quiet_ends(fix.clip, reel.clip, folder, source, recording.video_duration, _limits(fix.clip, fix.style)[1])
    clip = clip.model_copy(update={
        **({"title": fix.wish.title} if fix.wish.title is not None else {}),
        **({"screen_hook": fix.wish.hook} if fix.wish.hook is not None else {})})
    silences = load_job_silences(folder)
    name = media.short_member(clip.index)
    size = (settings.shorts_width, settings.shorts_height)
    out = work / name
    result = render_short_clip(
        source, flac, clip, recording, reel.words, out, out.with_suffix(".srt"), work / "render", find_font(),
        width=size[0], height=size[1], burn_captions=settings.shorts_burn_captions, style=fix.style, look=look,
        recording_type=(reel.job.zoom_meeting or {}).get("recording_type"), job_id=reel.job.job_id, index=clip.index,
        silences=silences, card_title=reel.job.title,
        card_picture=_card_picture(folder, source, clip, work) if look.end_card else None, private=reel.private,
        reel_plan=lambda c, words, times, _most: _storyboard(reel, fix, c, words, times))
    if result.style != fix.style:
        raise CantFix(f"it could not be made in the {fix.style} look ({result.fell_back or 'a technical fault'})")
    found = checks.short(result, look, silences, cfg, work, name, size) if cfg.checks_on else Report(problem=OFF)
    if found.failed:
        raise CantFix(f"a check found a fault in the new one: {found.faults()}")
    _low_camera(result, cfg)
    _judged(result, found, cfg)
    return result, found


def _in_its_test(reel: _Reel, fix: Fix, result) -> None:
    """A person who chooses another value for this one reel than its side has takes it out of its test."""
    from publish import experiments

    at = (reel.job.job_id, "short", reel.row["idx"])
    side = experiments.side_of(*at)
    if side is None:
        return
    moved = side.key == "reel_opening" and fix.clip.start != reel.clip.start
    if moved or experiments.no_difference(side, result):
        experiments.leave(*at, "a person changed it")


def _swap(reel: _Reel, result, found, folder: Path) -> None:
    """The new Short takes the old one's place: its files, what the job's lists say of it, the zip and the shelf."""
    from api.jobs import job_store
    from publish.run import PUBLISH_LOCK
    from quality import videos as checks

    index = reel.row["idx"]
    name = media.short_member(index)
    with PUBLISH_LOCK:  # nothing of the job may start to go up meanwhile
        job = job_store.get(reel.job.job_id)
        if job is None or job.files_deleted or job.status != JobStatus.DONE:
            raise CantFix("the files of the meeting went away meanwhile")
        if job.youtube_busy:
            raise CantFix("videos of the meeting are being uploaded right now; try again when that is done")
        files = {name: result.path, name.replace(".mp4", ".srt"): result.srt_path}
        if result.clean_path:
            files[f"shorts/{result.clean_path.name}"] = result.clean_path
        (folder / "shorts").mkdir(exist_ok=True)
        for member, made in files.items():
            os.replace(made, folder / member)
        result.path, result.srt_path = folder / name, folder / name.replace(".mp4", ".srt")
        _write_lists(job, folder, name, result)
        checks.decided(folder, name, found, result.quality_state)
        job_store.update(job)
    _into_zip(job, folder, [*files, "manifest.json", "shorts/shorts.json"])
    from . import shelf

    archive_keep.keep(job)
    shelf.fill_from(job)


def _write_lists(job: JobRecord, folder: Path, name: str, result) -> None:
    """manifest.json (from which titles, texts and the archive are made), shorts.json, the plan for the
    next change, the picture for the thumbnail, and the job's own record."""
    from bundle.package import fill_file_info, write_manifest
    from deliver import (
        PLANS_FILE,
        short_thumbnail_row,
        shorts_json_row,
        shorts_manifest_rows,
    )
    from publish import thumbframes as tf

    clip = result.clip
    manifest = _json(folder / "manifest.json") or {}
    rows = [r for r in manifest.get("shorts") or [] if isinstance(r, dict)]
    before = next((r for r in rows if r.get("file") == name), {})
    [row] = shorts_manifest_rows([(name, clip.start, clip.end, clip.title, clip.hook)], [clip], [], [result],
                                 {clip.moment_id: before.get("own_score")})
    if not result.said:
        row["text"] = _said_between(folder, job, clip)
    manifest["shorts"] = [row if r.get("file") == name else r for r in rows]
    thumbs = _json(folder / tf.THUMBS_DIR / tf.THUMBS_FILE)
    if isinstance(thumbs, list) and any(r.get("video") == tf.VIDEO_SHORT and r.get("index") == clip.index for r in thumbs):
        try:
            new = short_thumbnail_row(folder, result, clip.index, clip.start, clip.end, publishing.current(), tf)
            thumbs = [new if r.get("video") == tf.VIDEO_SHORT and r.get("index") == clip.index else r for r in thumbs]
            _write(folder / tf.THUMBS_DIR / tf.THUMBS_FILE, thumbs)
        except Exception:
            logger.exception("the thumbnail picture of %s could not be made again; the old one stays", name)
    plans = _json(folder / PLANS_FILE) or []
    entry = {"index": clip.index, "clip": clip.model_dump(), "style": result.style, "plan": result.plan}
    _write(folder / PLANS_FILE, [entry if e.get("index") == clip.index else e for e in plans])
    listed = _json(folder / "shorts" / "shorts.json") or [{"file": name}]
    _write(folder / "shorts" / "shorts.json", [shorts_json_row(name, result) if r.get("file") == name else r for r in listed])
    fresh = {name: ArtifactInfo(path=name, duration_s=result.duration_s),
             name.replace(".mp4", ".srt"): ArtifactInfo(path=name.replace(".mp4", ".srt"), kind="text")}
    fill_file_info(folder, fresh)
    job.artifacts.update(fresh)
    manifest.setdefault("artifacts", {}).update({n: a.model_dump(exclude={"on_disk"}) for n, a in fresh.items()})
    write_manifest(folder / "manifest.json", manifest)


def _said_between(folder: Path, job: JobRecord, clip: ShortClip) -> str:
    from decide import privacy
    from deliver import clip_text

    words = [Word.model_validate(w) for w in _json(folder / "transcript.json") or []]
    return clip_text(privacy.public_words(words, _private(folder, job)), clip.start, clip.end)


def _write(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _into_zip(job: JobRecord, folder: Path, members: list[str]) -> None:
    """The zip a person downloads holds the new one too, when there is room to write it again."""
    from api.jobs import job_store
    from bundle.package import replace_in_bundle, sha256_file

    bundle = Path(job.bundle_path) if job.bundle_path else None
    if bundle is None or not bundle.is_file():
        return
    room = bundle.stat().st_size + get_settings().min_free_disk_bytes
    if shutil.disk_usage(folder).free < room:
        logger.warning("job %s: no room to write its zip again; it still holds the earlier Short", job.job_id)
        return
    try:
        replace_in_bundle(bundle, {m: folder / m for m in members if (folder / m).is_file()})
        job.bundle_bytes, job.bundle_sha256 = bundle.stat().st_size, sha256_file(bundle)
        now = job_store.get(job.job_id)
        now.bundle_bytes, now.bundle_sha256 = job.bundle_bytes, job.bundle_sha256
        job_store.update(now)
    except Exception:
        logger.exception("job %s: its zip could not be written again; it still holds the earlier Short", job.job_id)


def run(fix: Fix, check: Callable[[], None] = lambda: None) -> bool:
    """make() on the job queue: how it ended goes on the list "What changed". Never raises."""
    try:
        make(fix, check)
    except Exception as exc:
        why = (str(exc) if isinstance(exc, CantFix) else "it was stopped" if isinstance(exc, JobCancelled)
               else "something went wrong while it was rendered")
        logger.exception("%s could not be made again", fix.reel_id)
        audit.write(audit.APP, "reel_failed", key=fix.reel_id, private=True,
                    text=f"A reel could not be made again: {why.rstrip('.')}. The one there was stays")
        return False
    audit.write(audit.APP, "reel_fixed", key=fix.reel_id, text="A reel was made again and took the place of the old one",
                private=True)
    return True
