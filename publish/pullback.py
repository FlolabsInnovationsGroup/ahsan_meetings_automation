"""Take back what must not be on the channel: every video the app posted whose
meeting is now on the never-post list, is a personal meeting room, or belongs to
a team set to Never is made private, scheduled ones too.

A pass of its own, every few minutes (the server's sweep loop), whatever the
publishing settings say: it does not depend on "Spread videos out", and it may
use the quota kept in reserve. A video that can't be made private right now
(YouTube not connected, a permission missing, the quota gone, YouTube refusing)
stays on record as an open problem, shown on the page, and is tried again until
it is private, no longer on the list, or gone.

State: storage_dir/state/pull_back.json. "open" = what could not be done yet,
"done" = made private by the app; a video a person makes public again after that
is left alone, as long as its meeting stays on the list.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

from core.config import get_settings
from core.logging import get_logger
from ledger import files
from ledger.uploads import Upload, get_ledger

from . import optional, quota, schedule, youtube

logger = get_logger(__name__)

FILE = "pull_back.json"
# How far back it looks at what the app posted. Older videos are listed by the
# channel check, for a person.
WINDOW = timedelta(days=30)
UNITS = 51  # videos.list (1) + videos.update (50)
# after a call that failed: 5 minutes, then 10, 20 ... at most this
MAX_WAIT = timedelta(hours=1)
FIRST_WAIT = timedelta(minutes=5)

NOT_CONNECTED = "No YouTube channel is connected. Connect it, or make the video private in YouTube Studio."
NO_PERMISSION = ("The app may not change videos on the channel. Reconnect YouTube and allow it, or make the video "
                 "private in YouTube Studio.")

_running = threading.Lock()
_file_lock = threading.Lock()
# held around every change of a video's visibility, so a video being taken back is
# never given a new time to go public at the same moment (publish/repack.py)
EDIT_LOCK = threading.Lock()


# ------------------------------------------------------------------ which videos


def why_private(upload: Upload, listed: list[str] | None = None) -> str | None:
    """Why this video's meeting must not be on the channel, or None. Looks at
    everything known about the meeting: what the upload list kept (Zoom's name
    and ID), the job while it is there, and the autopilot's record."""
    from autopilot import never_post
    from autopilot.store import store
    from publish import series

    names: list[tuple[str | None, str | None]] = [(upload.topic, upload.meeting_id), (upload.meeting, upload.meeting_id)]
    job = _job(upload.job_id)
    if job is not None:
        info = job.zoom_meeting if isinstance(job.zoom_meeting, dict) else {}
        zoom_id = info.get("meeting_id") or info.get("id")
        names = [(info.get("topic"), zoom_id), (job.title, zoom_id), *names]
    if upload.source.startswith("zoom:"):
        followed = store.find(upload.source.removeprefix("zoom:"))
        if followed is not None:
            names.append((followed.topic, followed.meeting_id))
    for topic, zoom_id in names:
        why = never_post.match(topic, zoom_id, listed)
        if why is not None:
            return why
    for topic, zoom_id in names:  # the first name with a team in it decides, as when it was posted
        if series.series_key(topic):
            if series.tier_of(topic, zoom_id) != "never":
                return None
            row = series.lookup(topic)
            return f'its team "{row.label if row else topic}" is set to never in the Teams list'
    return None


def _job(job_id: str):
    from core.models import JobRecord

    path = get_settings().jobs_dir / (job_id or "-") / "job.json"
    try:
        return JobRecord.model_validate_json(path.read_text(encoding="utf-8")) if job_id and path.is_file() else None
    except (OSError, ValueError):  # unreadable: what the upload list kept is used
        return None


def _parse(raw: str | None) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(raw) if raw else None
    except ValueError:
        return None
    return stamp.replace(tzinfo=UTC) if stamp is not None and stamp.tzinfo is None else stamp


# ------------------------------------------------------------------ the record


def _read() -> dict:
    data = files.read_json(files.state_dir() / FILE, {})
    data = data if isinstance(data, dict) else {}
    return {name: dict(data[name]) if isinstance(data.get(name), dict) else {} for name in ("open", "done")}


def _write(before: dict, after: dict) -> None:
    if after != before:
        files.write_json(files.state_dir() / FILE, after)


def open_problems() -> list[dict]:
    """The videos that should be private and could not be made so yet, oldest first."""
    rows = [{"video_id": vid, **row} for vid, row in _read()["open"].items() if isinstance(row, dict)]
    return sorted(rows, key=lambda row: row.get("since") or "")


def taken_back() -> set[str]:
    """The ids of the videos the app made private, or still has to."""
    record = _read()
    return {*record["done"], *record["open"]}


def seen_on_channel(private: set[str], found: set[str] | None) -> None:
    """What a scan of the channel (publish/channel_check.py) saw: a problem is
    settled when the video is private with no time to go public, or is gone
    (`found` = every video there is, None when the scan was not complete)."""
    with _file_lock:
        before = _read()
        after = {"open": dict(before["open"]), "done": dict(before["done"])}
        for vid in before["open"]:
            if vid in private or (found is not None and vid not in found):
                del after["open"][vid]
                after["done"][vid] = files.now_iso()
        _write(before, after)


# ------------------------------------------------------------------ the pass


def run(now: datetime | None = None) -> dict:
    """One pass. Returns {"made_private": n, "open": n}. Never raises."""
    if not _running.acquire(blocking=False):
        return {"made_private": 0, "open": len(open_problems())}
    try:
        return _pass(now or datetime.now(UTC))
    except Exception:  # the next pass tries again
        logger.exception("taking back never-post videos failed")
        return {"made_private": 0, "open": len(open_problems())}
    finally:
        _running.release()


def _wanted(now: datetime, still_open: dict) -> dict[str, tuple[Upload, str]]:
    """video id -> (upload, why) of everything that must be private."""
    from autopilot import never_post

    listed = never_post.entries()
    answers: dict[tuple, str | None] = {}  # the videos of one meeting share the answer
    wanted = {}
    for upload in get_ledger().posted():
        if not upload.video_id:
            continue
        posted_at = _parse(upload.posted_at)
        if posted_at is not None and posted_at < now - WINDOW and upload.video_id not in still_open:
            continue
        meeting = (upload.source, upload.job_id, upload.meeting, upload.topic, upload.meeting_id)
        if meeting not in answers:
            answers[meeting] = why_private(upload, listed)
        if answers[meeting] is not None:
            wanted[upload.video_id] = (upload, answers[meeting])
    return wanted


def _pass(now: datetime) -> dict:
    record = _read()
    wanted = _wanted(now, record["open"])
    todo = {vid: found for vid, found in wanted.items() if vid not in record["done"]}
    changed: dict[str, dict | None] = {}  # video id -> its open problem, None once it is private
    made = 0
    stopped = _cannot_edit() if todo else None
    wait_all = None
    for vid, (upload, why) in todo.items():
        row = record["open"].get(vid) if isinstance(record["open"].get(vid), dict) else {}
        problem = {"title": upload.title, "meeting": upload.meeting, "url": upload.url, "why": why,
                   "since": row.get("since") or now.isoformat(timespec="seconds"), "tries": row.get("tries", 0)}
        if stopped is not None:
            next_try = wait_all.isoformat(timespec="seconds") if wait_all is not None else None
            changed[vid] = {**problem, "reason": stopped, "next_try_at": next_try}
            continue
        next_try = _parse(row.get("next_try_at"))
        if next_try is not None and next_try > now:
            continue
        with EDIT_LOCK:
            outcome = optional.call("edit", UNITS, lambda v=vid: _make_private(v), essential=True)
        if outcome.status == optional.DONE or (outcome.status == optional.SKIPPED and outcome.reason == optional.GONE):
            changed[vid] = None
            schedule.release(upload.key, now=now)
            if outcome.status == optional.DONE and outcome.value:
                made += 1
                logger.warning("made %s (%s) private: %s", vid, upload.key, why)
            continue
        tries = problem["tries"] + 1
        wait = now + min(FIRST_WAIT * 2 ** min(tries - 1, 10), MAX_WAIT)
        reason = outcome.reason or "YouTube did not accept the change."
        logger.error("%s (%s) should be private and could not be changed: %s", vid, upload.key, reason)
        changed[vid] = {**problem, "tries": tries, "reason": reason, "next_try_at": wait.isoformat(timespec="seconds")}
        if outcome.status in (optional.STOP_ALL, optional.NEEDS_RECONNECT):
            stopped, wait_all = reason, wait  # the others would fail the same way
    with _file_lock:  # a channel scan may have settled some meanwhile
        before = _read()
        after = {"open": {v: r for v, r in before["open"].items() if v in wanted},
                 # taken off the list: forgotten, so putting the meeting back on it takes the video back again
                 "done": {v: at for v, at in before["done"].items() if v in wanted}}
        for vid, problem in changed.items():
            if problem is None:
                after["open"].pop(vid, None)
                after["done"][vid] = files.now_iso()
            elif vid not in after["done"]:
                after["open"][vid] = problem
        _write(before, after)
    return {"made_private": made, "open": len(after["open"])}


def _cannot_edit() -> str | None:
    """Why no video can be changed now, known without asking YouTube; None when it can be tried."""
    granted = youtube.granted_scopes()  # empty when no channel is connected
    if not granted:
        return NOT_CONNECTED
    if youtube.FEATURE_SCOPES["edit"] not in granted:
        return NO_PERMISSION
    until = quota.today()["exhausted_until"]
    if until:
        return f"YouTube's daily quota is used up; tried again after {schedule.team_time_text(datetime.fromisoformat(until))}."
    return None


def _make_private(video_id: str) -> bool:
    from . import youtube_extra

    return youtube_extra.make_private(video_id)
