"""Take back what must not be on the channel: every video the app posted whose
meeting is now on the never-post list, is a personal meeting room, or belongs to
a team set to Never is made private, scheduled ones too.

A pass of its own, every few minutes (the server's sweep loop), whatever the
publishing settings say: it does not depend on "Spread videos out", and it may
use the quota kept in reserve. A video that can't be made private right now
(YouTube not connected, a permission missing, the quota gone, YouTube refusing,
or not showing a video it was just sent) stays on record as an open problem,
shown on the page, and is tried again until it is private, no longer on the
list, or gone. A video older than the setting "pull_back_days" is not changed:
it is an open problem a person settles in YouTube Studio.

An upload of such a meeting that was cut off is settled here as well: YouTube may
have had the whole file already, and there is no next try that would ask (every
upload looks at the never-post list first). A finished one goes on the posted
list and is taken back in the same pass; one that is partly there is closed.

State: storage_dir/state/pull_back.json. "open" = what could not be done yet,
"done" = settled (private or gone); a video a person makes public again after
that is left alone, as long as its meeting stays on the list, however long ago
that was. "made" = what the app itself made private, kept for the page.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

from core.config import get_settings
from core.logging import get_logger
from ledger import files
from ledger.uploads import Upload, get_ledger

from . import optional, quota, schedule, youtube
from . import settings as publishing

logger = get_logger(__name__)

FILE = "pull_back.json"
# YouTube can take a while to show a video it was just sent: until the video is
# this old, "there is no such video" is tried again instead of believed.
SHOWS_WITHIN = timedelta(hours=24)
UNITS = 51  # videos.list (1) + videos.update (50)
# after a call that failed: 5 minutes, then 10, 20 ... at most this
MAX_WAIT = timedelta(hours=1)
FIRST_WAIT = timedelta(minutes=5)

NOT_CONNECTED = "No YouTube channel is connected. Connect it, or make the video private in YouTube Studio."
NO_PERMISSION = ("The app may not change videos on the channel. Reconnect YouTube and allow it, or make the video "
                 "private in YouTube Studio.")
NOT_SHOWN_YET = "YouTube does not show this video yet; tried again until it does."
TOO_OLD = ('It was posted more than {days} days ago, further back than the app changes videos. Make it private in '
           'YouTube Studio, or raise "Take down videos posted in the last (days)" under Publishing (0 = no limit).')

CUT_OFF = ("Its upload was cut off, YouTube no longer knows the link, and the video isn't among the channel's latest. Look in "
           "YouTube Studio, then tell the app under Posted whether it is there; the app keeps looking too.")
CLOSED = "Cut off, and closed by the app because its meeting must not be on the channel: nothing of it is on YouTube."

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
            tier = series.tier_of(topic, zoom_id)
            if tier == "never":
                said = "is set to never in the Teams list"
            elif tier == "unknown" and series.was_never(topic):  # the list was lost or can't be read
                said = "was set to never in the Teams list, and no other choice has been made since"
            else:
                return None
            row = series.lookup(topic)
            return f'its team "{row.label if row else topic}" {said}'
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
    record = {name: dict(data[name]) if isinstance(data.get(name), dict) else {} for name in ("open", "done", "cut_off")}
    made = data.get("made") if isinstance(data.get("made"), list) else []
    record["made"] = [row for row in made if isinstance(row, dict)]
    return record


def _write(before: dict, after: dict) -> None:
    if after != before:
        files.write_json(files.state_dir() / FILE, after)


def open_problems() -> list[dict]:
    """The videos that should be private and could not be made so yet, oldest first. One without
    a `video_id` is a cut-off upload that may have become a video."""
    record = _read()
    rows = [{"video_id": vid, **row} for vid, row in record["open"].items() if isinstance(row, dict)]
    rows += [{"video_id": None, "key": key, **row} for key, row in record["cut_off"].items() if isinstance(row, dict)]
    return sorted(rows, key=lambda row: row.get("since") or "")


def taken_down() -> list[dict]:
    """The videos the app made private (title, meeting, why, when, link), newest first."""
    return _read()["made"][::-1]


def taken_back() -> set[str]:
    """The ids of the videos the app made private, or still has to."""
    record = _read()
    return {*record["done"], *record["open"]}


def seen_on_channel(private: set[str], found: set[str] | None) -> None:
    """What a scan of the channel (publish/channel_check.py) saw: a problem is
    settled when the video is private with no time to go public, or is gone
    (`found` = every video there is, None when the scan was not complete). A
    video YouTube did not show yet is not gone while it is new."""
    now = datetime.now(UTC)
    with _file_lock:
        before = _read()
        after = {**before, "open": dict(before["open"]), "done": dict(before["done"])}
        for vid, row in before["open"].items():
            new = isinstance(row, dict) and row.get("not_shown") and _new(row.get("posted_at") or row.get("since"), now)
            if vid in private or (found is not None and vid not in found and not new):
                del after["open"][vid]
                after["done"][vid] = files.now_iso()
        _write(before, after)


def _new(posted: str | None, now: datetime) -> bool:
    stamp = _parse(posted)
    return stamp is not None and now - stamp < SHOWS_WITHIN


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


def _wanted() -> tuple[dict[str, tuple[Upload, str]], set[str]]:
    """(video id -> (upload, why) of everything that must be private, the ids
    of the videos whose meeting may be on the channel). Looks at every video the
    app posted, whatever its age: what was decided about one is only forgotten
    when its meeting is allowed again."""
    from autopilot import never_post

    listed = never_post.entries()
    answers: dict[tuple, str | None] = {}  # the videos of one meeting share the answer
    wanted, allowed = {}, set()
    for upload in get_ledger().posted():
        if not upload.video_id:
            continue
        meeting = (upload.source, upload.job_id, upload.meeting, upload.topic, upload.meeting_id)
        if meeting not in answers:
            answers[meeting] = why_private(upload, listed)
        if answers[meeting] is not None:
            wanted[upload.video_id] = (upload, answers[meeting])
        else:
            allowed.add(upload.video_id)
    return wanted, allowed - set(wanted)


def _wait(tries: int) -> timedelta:
    return min(FIRST_WAIT * 2 ** min(tries - 1, 10), MAX_WAIT)


def _cut_off(record: dict, now: datetime) -> dict[str, dict]:
    """Settle the cut-off uploads of meetings that must not be on the channel. Returns what is
    left: the key -> its open problem."""
    from autopilot import never_post

    listed, left = never_post.entries(), {}
    for upload in get_ledger().needing_check():
        why = why_private(upload, listed)
        if why is None:
            continue
        row = record["cut_off"].get(upload.key) if isinstance(record["cut_off"].get(upload.key), dict) else {}
        next_try = _parse(row.get("next_try_at"))
        if next_try is not None and next_try > now:
            left[upload.key] = row
            continue
        outcome = optional.call("upload", 0, lambda u=upload: _settle(u), essential=True)
        if outcome.status == optional.DONE and outcome.value:
            continue
        tries = row.get("tries", 0) + 1
        since = row.get("since") or now.isoformat(timespec="seconds")
        # not found: YouTube may only be slow to show it; after a day once a day is enough
        wait = _wait(tries) if outcome.status != optional.DONE or _new(upload.updated_at or since, now) else SHOWS_WITHIN
        reason = CUT_OFF if outcome.status == optional.DONE else outcome.reason or "YouTube could not be asked about it."
        logger.error("the cut-off upload %s must not be on the channel and is not settled: %s", upload.key, reason)
        left[upload.key] = {"title": upload.title, "meeting": upload.meeting, "url": None, "why": why, "since": since,
                            "tries": tries, "reason": reason, "next_try_at": (now + wait).isoformat(timespec="seconds")}
    return left


def _settle(upload: Upload) -> bool:
    """Ask YouTube where a cut-off upload stands. True: it is on the posted list now, or it can never
    become a video, or somebody else just settled or started it. False: nobody can tell."""
    from autopilot import never_post

    ledger = get_ledger()
    if not ledger.hold(upload.key):
        return True
    try:
        if why_private(upload, never_post.entries()) is None:  # allowed again since the pass began
            return True
        where, value = "gone", None
        if upload.session_uri:  # without a size: the file may have been made again since, with another one
            where, value = youtube.session_status(upload.session_uri, "*")
        if where == "partial":
            youtube.close_session(upload.session_uri)
            ledger.resolve(upload.key, on_youtube=False, why=CLOSED, held=True)
            logger.warning("closed the cut-off upload %s: its meeting must not be on the channel", upload.key)
            return True
        found = value if where == "done" else youtube.find_by_marker(upload.marker)
        if not found:
            return False
        logger.warning("the cut-off upload %s is on the channel after all: %s", upload.key, found)
        ledger.published(upload.key, str(found))
        return True
    finally:
        ledger.end(upload.key)


def _pass(now: datetime) -> dict:
    from publish import series

    series.remember_never()
    record = _read()
    try:
        cut_off = _cut_off(record, now)
    except Exception:  # the videos that are on the channel for certain come first
        logger.exception("the cut-off uploads could not be looked at")
        cut_off = record["cut_off"]
    wanted, allowed = _wanted()
    days = publishing.current().pull_back_days
    oldest = now - timedelta(days=days) if days else None  # None: no limit
    todo = {vid: found for vid, found in wanted.items() if vid not in record["done"]}
    changed: dict[str, dict | None] = {}  # video id -> its open problem, None once it is settled
    made: list[dict] = []
    stopped = _cannot_edit() if todo else None
    wait_all = None
    for vid, (upload, why) in todo.items():
        row = record["open"].get(vid) if isinstance(record["open"].get(vid), dict) else {}
        problem = {"title": upload.title, "meeting": upload.meeting, "url": upload.url, "why": why,
                   "since": row.get("since") or now.isoformat(timespec="seconds"), "tries": row.get("tries", 0),
                   "posted_at": upload.posted_at}
        posted_at = _parse(upload.posted_at)
        # a change that was tried and failed is tried for as long as it takes; only
        # what was already too old when first seen is left to a person
        if oldest is not None and posted_at is not None and posted_at < oldest and (not row or row.get("too_old")):
            changed[vid] = {**problem, "reason": TOO_OLD.format(days=days), "next_try_at": None, "too_old": True}
            continue
        if stopped is not None:
            next_try = wait_all.isoformat(timespec="seconds") if wait_all is not None else None
            changed[vid] = {**problem, "reason": stopped, "next_try_at": next_try}
            continue
        next_try = _parse(row.get("next_try_at"))
        if next_try is not None and next_try > now:
            continue
        with EDIT_LOCK:
            outcome = optional.call("edit", UNITS, lambda v=vid: _make_private(v), essential=True)
        # no such video: an answer without one, or "not found" (a DONE with a reason is "already there")
        not_shown = ((outcome.status == optional.DONE and outcome.value is None and not outcome.reason)
                     or (outcome.status == optional.SKIPPED and outcome.reason == optional.GONE))
        # a new video that is not shown yet may still turn up; an old one is gone
        settled = not _new(upload.posted_at or problem["since"], now) if not_shown else outcome.status == optional.DONE
        if settled:
            changed[vid] = None
            schedule.release(upload.key, now=now)
            if outcome.value:
                made.append({"video_id": vid, "title": upload.title, "meeting": upload.meeting, "url": upload.url,
                             "why": why, "at": files.now_iso()})
                logger.warning("made %s (%s) private: %s", vid, upload.key, why)
                _not_public(vid)
            continue
        tries = problem["tries"] + 1
        wait = now + _wait(tries)
        reason = NOT_SHOWN_YET if not_shown else outcome.reason or "YouTube did not accept the change."
        logger.error("%s (%s) should be private and could not be changed: %s", vid, upload.key, reason)
        changed[vid] = {**problem, "tries": tries, "reason": reason, "next_try_at": wait.isoformat(timespec="seconds")}
        if not_shown:
            changed[vid]["not_shown"] = True
        if outcome.status in (optional.STOP_ALL, optional.NEEDS_RECONNECT):
            stopped, wait_all = reason, wait  # the others would fail the same way
    with _file_lock:  # a channel scan may have settled some meanwhile
        before = _read()
        after = {"open": {v: r for v, r in before["open"].items() if v in wanted},
                 # allowed again: forgotten, so putting the meeting back on the list takes the video back again
                 "done": {v: at for v, at in before["done"].items() if v not in allowed},
                 "made": before["made"] + made, "cut_off": cut_off}
        for vid, problem in changed.items():
            if problem is None:
                after["open"].pop(vid, None)
                after["done"][vid] = files.now_iso()
            elif vid not in after["done"]:
                after["open"][vid] = problem
        _write(before, after)
    return {"made_private": len(made), "open": len(after["open"]) + len(cut_off)}


def _not_public(video_id: str) -> None:
    try:
        from archive import watch

        watch.seen({video_id: "private"})
    except Exception:
        logger.exception("the archive could not be told that %s is private now", video_id)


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


def _make_private(video_id: str) -> bool | None:
    from . import youtube_extra

    return youtube_extra.make_private(video_id)
