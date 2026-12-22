"""The meetings the autopilot follows, and its own few settings, in
storage_dir/state/autopilot.json (rewritten atomically when something changed
and copied to the backup folder, see ledger/files.py).

The file is read row by row. A row or field this version can't read is set
aside in autopilot.damaged.json, and the rest (the switch, every other
meeting) carries on; it comes back by itself once it can be read again.
Finished meetings older than `autopilot_history_days` move to
autopilot.history.jsonl, so the file does not grow for ever.

A meeting goes:
  waiting_recording  Zoom is still making the video
  waiting_transcript the video is ready; Zoom's transcript isn't, and the
                     wait (AUTOPILOT_TRANSCRIPT_WAIT_HOURS after the
                     recording ended) isn't over
  ready              to be processed when the server is free (with Zoom's
                     transcript, or with WhisperX once the wait is over)
  processing         its job runs (or one a person started)
  posting            the job is done; its videos go up
  posted             the full video and its shorts are on the channel
  needs_attention    something a person has to look at (the panel says what)
  skipped            a person said no, it is on the never-post list, no one
                     speaks in it, or the recording was deleted in Zoom (gone
                     from its recordings list, not just one "not found" answer)
Nothing ever moves a meeting back from "posted".
"""

from __future__ import annotations

import json
import shutil
import threading
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.logging import get_logger
from ledger import files

logger = get_logger(__name__)

FILE = "autopilot.json"
# rows and fields this version can't read, as they were
DAMAGED_FILE = "autopilot.damaged.json"
# finished meetings that left the list
HISTORY_FILE = "autopilot.history.jsonl"

MeetingState = Literal[
    "waiting_recording", "waiting_transcript", "ready", "processing", "posting", "posted",
    "needs_attention", "skipped",
]
# a person can't skip a meeting whose job or uploads are running
ACTIVE = ("processing", "posting")
# nothing more happens to these by themselves
FINISHED = ("posted", "skipped")


class Meeting(BaseModel):
    uuid: str
    host_email: str = ""
    topic: str = ""
    # Zoom's meeting ID: the same for every session of a repeating meeting
    meeting_id: str | None = None
    start_time: str | None = None
    recording_end: str | None = None
    # seconds of video Zoom recorded in this session (from its file list)
    recorded_s: float | None = None
    # the other sessions of the same meeting that this one's job downloads and
    # joins into one recording (engine._group_sessions)
    extra_uuids: list[str] = Field(default_factory=list)
    state: MeetingState = "waiting_recording"
    # "zoom" (its own transcript) or "whisperx" (we transcribe), once known
    transcript: str | None = None
    # when the wait for Zoom's transcript ends
    deadline_at: str | None = None
    job_id: str | None = None
    # a person pressed Process before the autopilot did: it posts that job
    by_hand: bool = False
    # processing runs started (the first one included) and posting rounds
    attempts: int = 0
    post_attempts: int = 0
    # the last posting round stopped for the whole channel or the network, not
    # for this meeting (those rounds are counted apart, see engine._another_round)
    post_wide: bool = False
    # its job was cut off by a restart this many times (the first few use up no attempt)
    interruptions: int = 0
    # not before this time (a retry's wait)
    next_try_at: str | None = None
    error: str | None = None
    # when Zoom first answered "not found" about it (cleared once Zoom finds
    # it again): a day of that and a person decides
    not_found_since: str | None = None
    first_seen_at: str = ""
    updated_at: str = ""
    posted_at: str | None = None
    # a person pressed "Post it after all": the next posting round skips the
    # hold rules (length, already on the channel) once; never the never-post list
    hold_cleared: bool = False
    # the meeting's team (publish/series.py key), and whether it waits for a
    # person to say whether this team's meetings may be posted
    series_key: str | None = None
    series_hold: bool = False
    # a person let this one meeting through although its name has no team in it
    series_cleared: bool = False
    # the owner's note for the AI about this meeting (core/ai_notes.py)
    notes: str = ""
    # the autopilot waits for notes until this time before it starts the meeting
    # (publish setting notes_hold_hours); notes_hold_done = the wait was set once
    notes_hold_until: str | None = None
    notes_hold_done: bool = False


class ScheduledMeeting(BaseModel):
    email: str
    topic: str = ""
    end_at: str
    # a check ran after it ended
    checked: bool = False


class State(BaseModel):
    # the side panel's on/off switch (off until someone turns it on)
    enabled: bool = False
    # meetings recorded before this are never posted by the autopilot
    start_after: str | None = None
    paused: bool = False
    last_check_at: str | None = None
    last_check_error: str | None = None
    schedule: list[ScheduledMeeting] = Field(default_factory=list)
    schedule_checked_at: str | None = None
    schedule_error: str | None = None
    # the last check that listed every watched account without an error
    last_ok_check_at: str | None = None
    # the app last started with the autopilot off: the start moves to the
    # day it is switched on again
    switched_off: bool = False
    # meetings Zoom's webhook told us about, to look at in the next check,
    # and those Zoom couldn't be asked about then (looked at in later checks)
    nudges: list[str] = Field(default_factory=list)
    nudges_later: list[str] = Field(default_factory=list)
    meetings: dict[str, Meeting] = Field(default_factory=dict)


def _read_state(data: Any) -> tuple[State, dict]:
    """The state in `data`, and what of it can't be read:
    {"meetings": {uuid: row}, "fields": {name: value}} (empty when all is well)."""
    if not isinstance(data, dict):
        return State(), {"fields": {"(the whole file)": data}}
    try:
        return State.model_validate(data), {}
    except ValueError:
        pass
    values: dict[str, Any] = {}
    fields: dict[str, Any] = {}
    rows: dict[str, Any] = {}
    for name, value in data.items():
        if name == "meetings" and isinstance(value, dict):
            good = {}
            for uuid, row in value.items():
                try:
                    good[uuid] = Meeting.model_validate(row)
                except ValueError as exc:
                    logger.error("autopilot.json: the meeting %s can't be read and is set aside: %s", uuid, exc)
                    rows[uuid] = row
            values[name] = good
        elif name == "schedule" and isinstance(value, list):
            values[name] = [found for found in map(_scheduled, value) if found is not None]
        elif name in State.model_fields:
            try:
                values[name] = getattr(State.model_validate({name: value}), name)
            except ValueError as exc:
                logger.error("autopilot.json: %s can't be read and is set aside: %s", name, exc)
                fields[name] = value
    return State(**values), {**({"meetings": rows} if rows else {}), **({"fields": fields} if fields else {})}


def _scheduled(raw: Any) -> ScheduledMeeting | None:
    try:
        return ScheduledMeeting.model_validate(raw)
    except ValueError:  # the next look at Zoom's schedule makes the list again
        return None


class Store:
    """The state in memory, saved when a change was made. Callers change it only
    inside `with store.editing() as state:`, and do nothing slow in there (no
    AI, Zoom or YouTube call): everyone else waits for that lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._state: State | None = None
        self._folder = None
        # the state as it is on the disk (None: write it whatever it holds)
        self._saved: dict | None = None
        self._aside: set[str] = set()
        self._history: dict[str, dict] | None = None

    def _ensure(self) -> State:
        folder = files.state_dir().resolve()
        if self._state is None or self._folder != folder:
            if self._folder != folder:
                self._history = None
            self._state, changed = self._load(folder)
            self._saved = None if changed else self._state.model_dump(mode="json")
            self._folder = folder
        return self._state

    def _load(self, folder) -> tuple[State, bool]:
        """(the state, whether it differs from what the file holds)."""
        path = folder / FILE
        data = files.read_json(path, None)
        if data is None:
            if path.exists():  # neither the file nor its backup is JSON
                kept = path.with_name(f"autopilot.unreadable-{datetime.now(UTC):%Y%m%d-%H%M%S}.json")
                shutil.copyfile(path, kept)
                logger.error("autopilot.json can't be read; kept as %s, starting from an empty list", kept.name)
            state, bad = State(), {}
        else:
            state, bad = _read_state(data)
        aside = files.read_json(folder / DAMAGED_FILE, {})
        aside = aside if isinstance(aside, dict) else {}
        old_rows = aside.get("meetings") if isinstance(aside.get("meetings"), dict) else {}
        rows = {**old_rows, **bad.get("meetings", {})}
        back = [uuid for uuid in old_rows if uuid not in bad.get("meetings", {}) and self._restore(state, uuid, old_rows[uuid])]
        for uuid in back:
            del rows[uuid]
        if bad or back:
            try:
                files.write_json(folder / DAMAGED_FILE, {
                    "meetings": rows, "fields": {**(aside.get("fields") or {}), **bad.get("fields", {})}})
            except OSError as exc:  # a full disk must not stop the rest from being read
                logger.error("could not write %s: %s", DAMAGED_FILE, exc)
        self._aside = set(rows)
        return state, bool(bad or back)

    @staticmethod
    def _restore(state: State, uuid: str, row: Any) -> bool:
        """A row set aside earlier that this version can read again."""
        try:
            meeting = Meeting.model_validate(row)
        except ValueError:
            return False
        state.meetings.setdefault(uuid, meeting)
        return True

    def read(self) -> State:
        with self._lock:
            return self._ensure().model_copy(deep=True)

    def glance(self) -> tuple[bool, str | None]:
        """(the autopilot's switch, when Zoom last answered for every account),
        without waiting for anyone (GET /health must answer while the store is
        locked)."""
        state = self._state
        if state is not None and self._folder == files.state_dir().resolve():
            return state.enabled, state.last_ok_check_at
        try:
            data = json.loads((files.state_dir() / FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False, None
        if not isinstance(data, dict):
            return False, None
        checked = data.get("last_ok_check_at")
        return data.get("enabled") is True, checked if isinstance(checked, str) else None

    def enabled_now(self) -> bool:
        """The switch alone, the same way."""
        return self.glance()[0]

    def set_aside(self) -> set[str]:
        """The meetings whose row can't be read (never taken for new ones)."""
        with self._lock:
            self._ensure()
            return set(self._aside)

    def editing(self):
        return _Editing(self)

    def _save(self) -> None:
        data = self._ensure().model_dump(mode="json")
        if data == self._saved:
            return
        files.write_json(files.state_dir() / FILE, data)
        self._saved = data

    # ------------------------------------------------------------- finished meetings
    def _archived(self) -> dict[str, dict]:
        with self._lock:
            self._ensure()  # notices a changed folder
            if self._history is None:
                self._history = {line["meeting"]["uuid"]: line["meeting"]
                                 for line in files.read_jsonl(files.state_dir() / HISTORY_FILE)
                                 if isinstance(line.get("meeting"), dict) and line["meeting"].get("uuid")}
            return self._history

    def is_archived(self, uuid: str) -> bool:
        return uuid in self._archived()

    def find(self, uuid: str) -> Meeting | None:
        """A meeting on the list, or one that moved to the history."""
        with self._lock:
            found = self._ensure().meetings.get(uuid)
            if found is not None:
                return found.model_copy(deep=True)
            row = self._archived().get(uuid)
        try:
            return Meeting.model_validate(row) if row else None
        except ValueError:
            return None

    def finished(self) -> list[Meeting]:
        """Every posted or skipped meeting there ever was, on the list or in the
        history, newest first."""
        with self._lock:
            found = {uuid: m.model_copy(deep=True) for uuid, m in self._ensure().meetings.items() if m.state in FINISHED}
            old = [row for uuid, row in self._archived().items() if uuid not in self._ensure().meetings]
        for row in old:
            try:
                meeting = Meeting.model_validate(row)
            except ValueError:
                continue
            found[meeting.uuid] = meeting
        return sorted(found.values(), key=lambda m: (m.start_time or m.first_seen_at, m.uuid), reverse=True)

    def archive_finished(self, now: datetime, days: int) -> int:
        """Move the meetings that were finished more than `days` days ago to the
        history. The history line is written first, so a crash in between only
        writes it twice."""
        cutoff = now - timedelta(days=days)
        with self.editing() as state:
            old = [m for m in state.meetings.values() if m.state in FINISHED and _last_touched(m) < cutoff]
            for m in old:
                row = m.model_dump(mode="json")
                files.append_jsonl(files.state_dir() / HISTORY_FILE, {"at": files.now_iso(), "meeting": row})
                self._archived()[m.uuid] = row
                del state.meetings[m.uuid]
        if old:
            logger.info("autopilot: %d meeting(s) finished over %d days ago moved to the history", len(old), days)
        return len(old)


def _last_touched(m: Meeting) -> datetime:
    """The latest time something happened to it; an unknown time counts as now."""
    times = []
    for raw in (m.updated_at, m.posted_at, m.start_time, m.first_seen_at):
        try:
            stamp = datetime.fromisoformat(raw) if raw else None
        except ValueError:
            stamp = None
        if stamp is not None:
            times.append(stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC))
    return max(times, default=datetime.now(UTC))


class _Editing:
    def __init__(self, store: Store) -> None:
        self.store = store

    def __enter__(self) -> State:
        self.store._lock.acquire()
        try:
            return self.store._ensure()
        except BaseException:
            self.store._lock.release()  # __exit__ won't run: never keep the lock
            raise

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if exc_type is None:
                self.store._save()
            else:  # drop half-made changes: read the file again next time
                self.store._state = None
        finally:
            self.store._lock.release()


store = Store()
