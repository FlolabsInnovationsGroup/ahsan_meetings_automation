"""One step of the autopilot's work. loop.py runs it every minute, and right
away when Zoom's webhook calls.

A step, in order:
1. follow the jobs it started: a finished one moves to posting, a failed one
   is tried again later (3 times by default) or waits for a person;
2. post what finished: the shorts, then the full video, all through the
   ledger (ledger/uploads.py), so nothing goes up twice;
3. while no job runs (never during one, the owner's rule): look for new
   recordings when a check is due (every AUTOPILOT_CHECK_MINUTES, after a
   webhook call, after a scheduled meeting ended, or when a meeting's wait
   for Zoom's transcript is over), and refresh Zoom's meeting schedule;
4. start the oldest meeting that is ready, unless a job is running.

Everything it decides is saved (autopilot.json) before it acts, so a restart
carries on where it stopped. Zoom, the job queue, the AI and anything else
that takes time are only ever asked outside the store's lock.

One bad meeting never stops the others: an error while a meeting is looked at,
started or posted is written on that meeting, which is tried again later, and
the step carries on with the next one.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

from core.config import get_settings
from core.errors import PipelineError
from core.logging import get_logger
from core.models import JobRecord, JobStatus
from costs import budget
from ingest import zoom
from ledger import files
from ledger import uploads as ledger_uploads
from ledger.uploads import get_ledger
from publish import run as publish_run
from publish import youtube

from . import carry_over, emails, never_post
from .store import Meeting, ScheduledMeeting, Store
from .store import store as default_store

logger = get_logger(__name__)

# Zoom down or busy while starting a job: not the meeting's fault, no attempt used
SUBMIT_TRY_AGAIN = timedelta(minutes=10)
# a job a restart cut off starts again at once, and the first few times it uses up
# no attempt (more often than that, the job itself may be what stops the server)
FREE_INTERRUPTIONS = 3
# posting stopped for the whole channel (quota, sign-in) or because the network
# is down: try again hourly, a day long
ACCOUNT_RETRY = timedelta(hours=1)
ACCOUNT_ROUNDS = 24
# posting failed for this meeting only: 3 more rounds, 30 min apart
POST_RETRY = timedelta(minutes=30)
POST_ROUNDS = 3
SCHEDULE_EVERY = timedelta(hours=6)
# look for the recording this long after a scheduled meeting ends
AFTER_SCHEDULED_END = timedelta(minutes=15)
# Zoom never finished the video
RECORDING_GIVE_UP = timedelta(hours=48)
# each check lists recordings from this long before the last check that worked
LOOKBACK = timedelta(days=1)
# webhook meetings Zoom couldn't be asked about, kept for the next checks
MAX_NUDGES_LATER = 50
# Zoom keeps answering "not found" about a recording its own list still
# shows: after this long a person looks (Retry or Skip)
NOT_FOUND_GIVE_UP = timedelta(hours=24)
# what the old rule saved when it skipped a meeting on a single "not found"
# from Zoom (live recordings were dropped): such meetings are looked at again
OLD_GONE_ERROR = "The recording was deleted in Zoom."
# a meeting on the never-post list leaves any of these for "skipped"
NOT_FINAL = ("waiting_recording", "waiting_transcript", "ready", "processing", "posting", "needs_attention")
# Zoom sometimes records one meeting as several sessions (UUIDs): sessions of
# one meeting ID and host that start within this of each other are one meeting
SESSION_GAP = timedelta(hours=4)
# a joined meeting starts this long after its latest session ended (Zoom may restart it again)
SESSION_SETTLE = timedelta(minutes=30)
# a session this short with no speech transcript, next to a real one, is an empty room
EMPTY_SESSION_MAX_S = 20 * 60
# sessions of a meeting that is already being processed or done are never regrouped
SESSION_STARTED = ("processing", "posting", "posted", "needs_attention")
# written by deploy/auto-update.sh while it waits to restart the app
DEPLOY_FLAG = ".deploying"
DEPLOY_FLAG_MAX_AGE = timedelta(hours=2)


@dataclass
class Hooks:
    """What the autopilot needs from the API process (api/main.py)."""

    worker_busy: Callable[[], bool]
    # start a job for the meeting (uuid, transcribe-with-WhisperX, and the
    # other Zoom sessions it joins when there are any); its id, or None when
    # the server is busy
    submit: Callable[..., str | None]
    # a live job someone (or the autopilot) already started for the meeting
    find_job: Callable[[str], JobRecord | None]
    get_job: Callable[[str], JobRecord | None]
    update_job: Callable[[JobRecord], None]
    # take a job out of the way (cancelled, files deleted) so a new one can be made
    # for its meeting: "Edit again with these notes"
    retire_job: Callable[[str], None] | None = None
    # start a failed job again from what it saved (its download, transcript and
    # AI picks): "started", "busy", or "gone" when there is nothing to carry on from
    continue_job: Callable[[str], str] | None = None
    # whether continue_job could carry this one on
    can_continue: Callable[[JobRecord], bool] | None = None
    # make a finished job's videos again from what it saved: "started", "busy" or "gone"
    render_again: Callable[[str], str] | None = None


def iso(stamp: datetime) -> str:
    return stamp.astimezone(UTC).isoformat(timespec="seconds")


def _long(minutes: float) -> str:
    """92.4 -> '1 h 32 min', 45 -> '45 min'."""
    whole = round(minutes)
    return f"{whole // 60} h {whole % 60} min" if whole >= 60 else f"{whole} min"


def parse(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        stamp = datetime.fromisoformat(raw.replace("Z", "+00:00"))  # noqa: FURB162
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def _due(next_try_at: str | None, now: datetime) -> bool:
    stamp = parse(next_try_at)
    return stamp is None or stamp <= now


def _zoom_id(value: object) -> str | None:
    return str(value) if value else None


ERROR_LIMIT = 2000  # characters kept of a meeting's explanation


def explain(m: Meeting, headline: str, *, why: str = "", done: str = "", todo: str = "") -> str:
    """A full explanation for the page: the short headline first (what the list
    shows), then which meeting, why, what the app did and what to do now."""
    parts = [headline.rstrip(".") + "."]
    meeting = f'Meeting: "{m.topic or "(no title)"}"'
    if m.start_time:
        meeting += f", recorded {m.start_time[:16].replace('T', ' ')} UTC"
    if m.meeting_id:
        meeting += f", Zoom meeting ID {m.meeting_id}"
    if m.host_email:
        meeting += f", from the Zoom account {m.host_email}"
    parts.append(meeting + ".")
    for label, text in (("Why", why), ("What the app did", done), ("What to do", todo)):
        if text:
            parts.append(f"{label}: {text.rstrip('.')}.")
    return "\n".join(parts)[:ERROR_LIMIT]


def _stop_if_listed(m: Meeting, now: datetime, listed: list[str]) -> bool:
    """Skip a meeting on the never-post list, saying why. Its job, if one is
    running, may finish, but nothing of it is posted."""
    why = never_post.match(m.topic, m.meeting_id, listed)
    if why is None:
        return False
    logger.warning("autopilot: %r (%s) will not be posted: %s", m.topic, m.uuid, why)
    m.state, m.next_try_at, m.not_found_since = "skipped", None, None
    m.error = explain(m, f"Never posted: {why}",
                      why=f"{why}; never-post meetings are internal and must not reach the channel",
                      done="nothing was downloaded, cut or uploaded from it",
                      todo="nothing, unless it is a real team meeting: then take the matching entry off the never-post "
                           "list (a Zoom personal meeting room can't be taken off) and press Retry")
    m.updated_at = iso(now)
    return True


def _series_verdict(m: Meeting, tier: str, now: datetime) -> bool:
    """Apply a team's tier to a meeting that has not gone up yet: never and
    skipped archive teams stop it, a new team under allow_list waits for a
    person. True = stopped here. Never-post is always checked before this."""
    from publish import series
    from publish import settings as publishing

    cfg = publishing.current()
    row = series.lookup_key(m.series_key or "")
    label = (row.label if row else "") or m.topic or "this team"
    if tier == "never":
        logger.warning("autopilot: %r (%s) is a never-tier team: not posted", m.topic, m.uuid)
        m.state, m.next_try_at, m.not_found_since = "skipped", None, None
        m.error = explain(m, f'Never posted: the team "{label}" is set to never in the Teams list',
                          why=f'the Teams list says "{label}" never goes on the channel',
                          done="nothing was downloaded, cut or uploaded",
                          todo=f'nothing; to post this team from now on, set "{label}" to public in the Teams panel')
        m.series_hold = False
    elif tier == "archive" and cfg.series_archive_privacy == "skip":
        m.state, m.next_try_at, m.not_found_since = "skipped", None, None
        m.error = explain(m, f'Not posted: "{label}" is an archive team',
                          why="archive teams are skipped under the current Publishing setting",
                          done="nothing was uploaded",
                          todo=f'set "{label}" to public in the Teams panel to post it, or change the archive setting')
        m.series_hold = False
    elif tier == "unknown" and cfg.series_mode == "allow_list" and not (m.series_cleared and not m.series_key):
        # a name with no team left in it (e.g. "Weekly Team Sync") is unknown too; a person who
        # pressed "Post it after all" on it (series_cleared) has decided that one meeting
        logger.info("autopilot: %r (%s) is held: %s", m.topic, m.uuid, "a new team" if m.series_key else "no team in its name")
        m.state, m.next_try_at, m.series_hold = "needs_attention", None, True
        if m.series_key:
            m.error = explain(
                m, f'Held for a person: "{label}" is a new team',
                why=f'"{label}" is not in the Teams list yet, and only approved teams go on the channel '
                    "(a new team could be a private or internal meeting)",
                done="nothing was downloaded, cut or uploaded; it waits for you",
                todo=f'if "{label}" is a real team whose meetings should be public, press "Post this series"; if it is '
                     "private (a 1-to-1, a client call, a personal room), press Skip and set the team to never in the "
                     "Teams panel so it is never asked again")
        else:
            m.error = explain(
                m, "Held for a person: this meeting's name has no team in it",
                why='the title names no team (for example "Weekly Sync"), so the app can\'t tell whether it is public',
                done="nothing was downloaded, cut or uploaded; it waits for you",
                todo='press "Post it after all" if it is a team meeting that should go up, otherwise Skip; renaming the '
                     "Zoom meeting to include the team name avoids this next time")
    else:
        return False
    m.updated_at = iso(now)
    return True


def _series_gate(m: Meeting, now: datetime) -> bool:
    """The team check, right after the never-post list and before any file is
    looked at or any CPU is spent. True = stop here."""
    from publish import series

    series.seed_once()
    key = series.series_key(m.topic)
    if m.series_key != (key or None):
        series.note_seen(m.topic)  # once per team name a meeting shows, not once per check
    m.series_key = key or None
    return _series_verdict(m, series.tier_of(m.topic, m.meeting_id), now)


def _row_key(m: Meeting) -> str | None:
    """The team row a meeting belongs to now (names may have been merged)."""
    from publish import series

    row = series.lookup(m.topic)
    return row.key if row else m.series_key


def _look_again_at_old_gone(state, now: datetime) -> None:
    """Meetings the old rule skipped as deleted on a single "not found" from
    Zoom (their recordings were there) are looked at again in the next check,
    like a person pressing "Post it after all" (owner, 2026-11-04). Nothing
    goes up twice: the ledger knows what is on the channel, and a job someone
    started by hand is the one that gets posted."""
    for m in state.meetings.values():
        if m.state == "skipped" and m.error == OLD_GONE_ERROR:
            logger.info("autopilot: looking again at %r (%s), skipped by the old not-found rule", m.topic, m.uuid)
            m.state, m.error, m.next_try_at, m.not_found_since = "waiting_recording", None, None, None
            m.updated_at = iso(now)
            if m.uuid not in state.nudges:
                state.nudges.append(m.uuid)


class Engine:
    def __init__(
        self,
        hooks: Hooks,
        *,
        store: Store = default_store,
        zoom_client=None,
        clock: Callable[[], datetime] | None = None,
        run_in_background: Callable[[Callable[[], None]], None] | None = None,
    ) -> None:
        self.hooks = hooks
        self.store = store
        self._zoom = zoom_client
        self.clock = clock or (lambda: datetime.now(UTC))
        # posting runs in a thread of its own (an upload takes minutes); tests run it inline
        self._background = run_in_background or _thread
        self._posting: set[str] = set()
        self._posting_lock = threading.Lock()
        # meetings handed over to post and not finished: uuid -> (name, day). Another copy of
        # the same meeting must see these before its own upload shows up in the ledger.
        self._claims: dict[str, tuple[str, str | None]] = {}
        # the hold check and the claim on a meeting name happen together
        self._hold_lock = threading.Lock()
        # one step at a time (the loop's minute and a webhook wake-up can meet)
        self._step_lock = threading.Lock()

    def zoom(self):
        return self._zoom if self._zoom is not None else zoom.get_client()

    # ------------------------------------------------------------- the step
    def step(self) -> None:
        settings = get_settings()
        if not self.enabled():
            return
        with self._step_lock:
            now = self.clock()
            self._archive_finished(now)
            with self.store.editing() as state:
                # AUTOPILOT_START_AFTER always wins; without it the start is the
                # day it was switched on, again after every time it was off
                if settings.autopilot_start_after.strip() or state.start_after is None or state.switched_off:
                    state.start_after = iso(_first_day(now))
                state.switched_off = False
                _look_again_at_old_gone(state, now)
                # before the pause below: the list holds the moment it is saved or deployed
                self._drop_never_post(state, now)
            if self.store.read().paused:
                return
            self._part(self._follow_jobs, now)
            if held_back():
                return
            self._part(self._drop_unwatched, now)
            self._part(self._start_posting, now)
            if self.hooks.worker_busy():
                return  # no Zoom checks and no new job while one runs
            self._part(self._check_zoom_if_due, now)
            self._part(self._refresh_schedule, now)
            self._start_next(now)

    @staticmethod
    def _part(part: Callable[[datetime], None], now: datetime) -> None:
        """One part of the step; when it goes wrong the parts after it still run."""
        try:
            part(now)
        except Exception:
            logger.exception("autopilot: %s failed; the rest of the step carries on", part.__name__.strip("_"))

    def _archive_finished(self, now: datetime) -> None:
        from publish import settings as publishing

        try:
            self.store.archive_finished(now, publishing.current().autopilot_history_days)
        except Exception:  # housekeeping: the next step tries again
            logger.exception("autopilot: finished meetings could not be moved to the history")

    def _check_zoom_if_due(self, now: datetime) -> None:
        if not self._check_due(now):
            return
        try:
            self._check_zoom(now)
        except Exception as exc:
            logger.exception("autopilot: the look at Zoom failed")
            with self.store.editing() as state:  # in the next regular check, not every minute
                state.nudges_later = list(dict.fromkeys([*state.nudges_later, *state.nudges]))[-MAX_NUDGES_LATER:]
                state.nudges, state.last_check_at = [], iso(now)
                state.last_check_error = f"The look at Zoom failed: {exc}"[:500]

    def enabled(self) -> bool:
        return self.store.read().enabled

    def enabled_now(self) -> bool:
        """The same without waiting for the store (GET /health)."""
        return self.store.enabled_now()

    def set_enabled(self, on: bool) -> None:
        """The side panel's switch. Switched on again later, it starts from
        that day: meetings recorded while it was off are never posted by it."""
        with self.store.editing() as state:
            if state.enabled != on and not on:
                state.switched_off = True
            state.enabled = on

    def _drop_unwatched(self, now: datetime) -> None:
        """A meeting of an account no longer ticked "autopilot" (or removed
        from the list) is not started; what is already under way finishes."""
        watched = set(emails.autopilot_emails())
        with self.store.editing() as state:
            for m in state.meetings.values():
                if (m.state in ("waiting_recording", "waiting_transcript", "ready")
                        and m.host_email and m.host_email not in watched):
                    m.state, m.error, m.updated_at = "skipped", "Its Zoom account is no longer on autopilot.", iso(now)

    def _drop_never_post(self, state, now: datetime) -> None:
        """Meetings on the never-post list leave the queue, whatever stage they
        are at. An upload already running can't be called back: its meeting is
        looked at again when that round ends, so nothing more follows it."""
        listed = never_post.entries()
        for m in state.meetings.values():
            if m.state in NOT_FINAL and m.uuid not in self._posting:
                _stop_if_listed(m, now, listed)

    def _drop_never_series(self, state, now: datetime, fresh: list[str]) -> None:
        """Brand-new meetings of a never-tier team are skipped before Zoom is
        asked about them, so nobody is asked about them either."""
        from publish import series

        for uuid in fresh:
            m = state.meetings.get(uuid)
            if m is None or m.state not in ("waiting_recording", "waiting_transcript"):
                continue
            if series.tier_of(m.topic, m.meeting_id) == "never":
                m.series_key = series.series_key(m.topic) or None
                _series_verdict(m, "never", now)

    def nudge(self, uuid: str) -> None:
        """Zoom's webhook says this meeting's recording (or transcript) is
        ready: look at it in the next check, which is due at once."""
        with self.store.editing() as state:
            if uuid not in state.nudges:
                state.nudges.append(uuid)

    # ------------------------------------------------------------- 1. jobs
    def _follow_jobs(self, now: datetime) -> None:
        processing = [m for m in self.store.read().meetings.values() if m.state == "processing"]
        for seen in processing:
            try:
                job = self.hooks.get_job(seen.job_id) if seen.job_id else None
                carry_on = job is not None and self._can_continue(job)
                with self.store.editing() as state:
                    m = state.meetings.get(seen.uuid)
                    if m is not None and m.state == "processing" and m.job_id == seen.job_id:
                        self._follow_job(m, job, carry_on, now)
                        if m.state != "processing":
                            m.updated_at = iso(now)
            except Exception:
                logger.exception("autopilot: the job of meeting %s could not be followed", seen.uuid)

    def _follow_job(self, m: Meeting, job: JobRecord | None, carry_on: bool, now: datetime) -> None:
        """What the end of its job means for a meeting (nothing while it runs).
        `carry_on`: a failed job can be started again from what it saved."""
        if job is None:
            self._failed(m, now, "Its job was removed before it finished.")
        elif job.status == JobStatus.DONE:
            m.state, m.post_attempts, m.next_try_at, m.error = "posting", 0, None, None
            m.post_wide, m.interruptions = False, 0
        elif job.status == JobStatus.SKIPPED_DESYNC:
            m.state, m.error = "needs_attention", job.error or "The recording's sound and picture are out of sync."
        elif job.status == JobStatus.SKIPPED_EMPTY:
            # no one speaks in it: never posted, never retried (kept on the server)
            m.state, m.error = "skipped", job.error or "No meeting in it: nothing to post."
        elif job.status == JobStatus.CANCELLED and _stopped_by_all(job.error):
            # a person pressed Stop everything (e.g. before an update): not a
            # failure; it starts again from the start once the autopilot resumes
            _ready_again(m, now)
        elif job.status in (JobStatus.FAILED, JobStatus.CANCELLED):
            keep = job.job_id if carry_on else None
            if job.error_code == "interrupted" and m.interruptions < FREE_INTERRUPTIONS:
                self._interrupted(m, now, keep)
            else:
                self._failed(m, now, job.error or f"The job ended: {job.status.value}.", keep)
        elif job.status == JobStatus.DECIDED:
            # stopped at the AI's picks for someone to review: no result to post
            self._failed(m, now, "Its job stopped at the AI's picks (Render now was never pressed).")

    def _can_continue(self, job: JobRecord) -> bool:
        if self.hooks.can_continue is None or job.status not in (JobStatus.FAILED, JobStatus.CANCELLED):
            return False
        try:
            return self.hooks.can_continue(job)
        except Exception:
            logger.exception("autopilot: could not tell what job %s saved; its meeting starts afresh", job.job_id)
            return False

    def _interrupted(self, m: Meeting, now: datetime, keep_job: str | None) -> None:
        """A restart (an update) cut its job off: not the meeting's fault. It
        carries on at once and uses up no attempt."""
        m.interruptions += 1
        m.attempts = max(0, m.attempts - 1)
        m.state, m.job_id, m.by_hand, m.next_try_at = "ready", keep_job, False, None
        m.error = explain(m, "A restart of the server cut its job off",
                          done="it carries on from what was already done" if keep_job else "it starts again",
                          todo="nothing")

    def _failed(self, m: Meeting, now: datetime, error: str, keep_job: str | None = None) -> None:
        """Process it again after a wait, or (out of retries) wait for a person.
        `keep_job`: the next try carries that job on instead of starting afresh."""
        from publish import settings as publishing

        m.job_id, m.by_hand = keep_job, False
        cfg = publishing.current()
        retries, waits = cfg.autopilot_max_retries, cfg.autopilot_retry_minutes
        if m.attempts <= retries:
            wait = timedelta(minutes=waits[min(max(m.attempts - 1, 0), len(waits) - 1)])
            m.state, m.next_try_at = "ready", iso(now + wait)
            how = "carries on from what was already done" if keep_job else "tries again"
            m.error = explain(m, error, why=error,
                              done=f"attempt {m.attempts} of {retries + 1} failed; the autopilot {how} at "
                                   f"{iso(now + wait)[:16].replace('T', ' ')} UTC",
                              todo="nothing yet; if it keeps failing, open its job's log for the full error")
        else:
            m.state = "needs_attention"
            m.error = explain(m, error, why=error,
                              done=f"all {retries + 1} attempts failed, so the autopilot stopped trying",
                              todo="open its job's log for the full error; press Retry once the cause is fixed, or Skip")

    # ------------------------------------------------------------- 2. posting
    def _start_posting(self, now: datetime) -> None:
        if held_back():  # looked at again here: a step can take a while
            return
        for m in self.store.read().meetings.values():
            if m.state == "posting" and _due(m.next_try_at, now):
                self._post(m.uuid, m.job_id)

    def _post(self, uuid: str, job_id: str | None) -> None:
        from publish import settings as publishing

        with self._posting_lock:
            if uuid in self._posting:
                return
            self._posting.add(uuid)
        handed_over = marked = False
        job = None
        try:
            job = self.hooks.get_job(job_id) if job_id else None
            if self._never_post_this(uuid, job):
                return
            stopped, tier = self._series_check(uuid, job)
            if stopped:
                return
            if job is None:
                self._finish(uuid, None, None)
                return
            with self._hold_lock:
                if self._hold_for_person(uuid, job):
                    return
                with self._posting_lock:
                    self._claims[uuid] = ((job.title or "").strip().casefold(), job.meeting_date)
            with publish_run.PUBLISH_LOCK:
                if job.youtube_busy:
                    return  # a person is publishing it right now; look again next step
                if tier == "archive":  # archive teams: the full video only, unlisted
                    plan = publish_run.plan_everything(job, "unlisted", by="autopilot", kinds={"full"})
                else:
                    plan = publish_run.plan_everything(job, publishing.current().autopilot_privacy, by="autopilot")
                if plan is None:
                    self._finish(uuid, job, None)
                    return
                marked = True  # from here on the waiting uploads are this round's
                publish_run.prepare(job, plan)
                self.hooks.update_job(job)
            handed_over = True
            self._background(lambda: self._post_and_finish(uuid, job, plan))
        except Exception as exc:  # one meeting must never stop the autopilot
            logger.exception("autopilot: posting meeting %s could not start", uuid)
            if not handed_over:
                self._post_crashed(uuid, job, exc, release=marked)
        finally:
            if not handed_over:
                with self._posting_lock:
                    self._posting.discard(uuid)
                    self._claims.pop(uuid, None)

    def _post_crashed(self, uuid: str, job: JobRecord | None, exc: Exception, *, release: bool) -> None:
        """A posting round that broke off before or after the uploads counts as a
        round like any other: the page says why, and after the last one a person
        looks. `release`: this round had marked uploads as waiting and they are
        let go, so a later round or the Publish button can start them; without it
        a waiting or running upload is a person's and is left alone. Never
        raises."""
        reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        try:
            if release and job is not None:
                with publish_run.PUBLISH_LOCK:
                    if publish_run.release_waiting(job, f"Not uploaded: {reason[:300]}"):
                        self.hooks.update_job(job)
        except Exception:
            logger.exception("autopilot: the waiting uploads of meeting %s could not be let go", uuid)
        try:
            with self.store.editing() as state:
                m = state.meetings.get(uuid)
                if m is None or m.state != "posting":
                    return
                now = self.clock()
                self._another_round(m, now, f"Posting could not be done: {reason}", wide=youtube.is_network_error(exc))
                m.updated_at = iso(now)
        except Exception:
            logger.exception("autopilot: the failed round of meeting %s could not be written down", uuid)

    @staticmethod
    def _another_round(m: Meeting, now: datetime, error: str, *, wide: bool) -> None:
        """Post what is left in a later round, or (after the last one) wait for a
        person. `wide`: the whole channel or the network was in the way, which
        gets a day of hourly rounds; those rounds never count against the few a
        meeting gets for its own trouble."""
        if m.post_wide and not wide:
            m.post_attempts = 0
        m.post_wide = wide
        m.post_attempts += 1
        rounds, wait = (ACCOUNT_ROUNDS, ACCOUNT_RETRY) if wide else (POST_ROUNDS, POST_RETRY)
        m.error = error[:ERROR_LIMIT]
        if m.post_attempts >= rounds:
            m.state, m.hold_cleared, m.next_try_at = "needs_attention", False, None
        else:
            m.next_try_at = iso(now + wait)

    def _never_post_this(self, uuid: str, job: JobRecord | None) -> bool:
        """The last look before anything goes up, also at what the job knows
        of the meeting (the title and ID it was cut under)."""
        info = (job.zoom_meeting if job is not None else None) or {}
        why = never_post.match(info.get("topic") or (job.title if job is not None else None), info.get("meeting_id"))
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None:
                return why is not None
            why = why or never_post.match(m.topic, m.meeting_id)
            if why is None:
                return False
            logger.warning("autopilot: not posting %r (%s): %s", m.topic, uuid, why)
            m.state, m.next_try_at = "skipped", None
            m.error = explain(m, f"Never posted: {why}", why=f"{why}, found in the last check right before upload",
                              done=("nothing more of it is uploaded, and what is on YouTube or was cut off on the way there is "
                                    "taken back" if already_on_youtube(f"zoom:{uuid}")
                                    else "it was processed, but none of its videos were uploaded")
                              + "; its files stay on the server until the retention hours are up",
                              todo="nothing, unless it is a real team meeting: then take the entry off the never-post "
                                   "list and press Retry")
            m.updated_at = iso(self.clock())
            return True

    def _series_check(self, uuid: str, job: JobRecord | None) -> tuple[bool, str]:
        """The team's tier looked at again right before posting (it may have
        changed since the meeting was processed): (stopped, tier)."""
        from publish import series

        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None:
                tier = series.tier_for_job(job) if job is not None else "unknown"
                return tier == "never", tier
            m.series_key = series.series_key(m.topic) or m.series_key
            tier = series.tier_of(m.topic, m.meeting_id)
            if tier == "unknown" and not series.series_key(m.topic) and job is not None:
                tier = series.tier_for_job(job)
            return _series_verdict(m, tier, self.clock()), tier

    def _hold_for_person(self, uuid: str, job: JobRecord) -> bool:
        """Odd meetings wait for a person instead of going up: a final video
        far longer or shorter than usual, one of which nothing or next to nothing
        was kept, or one whose title is already on the channel. A person's "Post it after all" skips this once. Only the
        autopilot calls it, so publishing by hand is never held."""
        from publish import describe
        from publish import settings as publishing

        still_private = publish_run.private_stop(job)
        if still_private is not None:  # before everything else: no "Post it after all" gets past a person's own answer
            self._hold_private(uuid, still_private)
            return True
        seen = self.store.read().meetings.get(uuid)
        if seen is None or seen.hold_cleared:
            # hold_cleared stays set until _finish: a round that goes only partly (quota, one failed
            # upload) comes back here and must not hold what a person already let through
            return False
        # reads the job's files: never while the store is locked
        why = self._hold_reason(uuid, job, publishing.current(), describe)
        if why is None:
            return False
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None or m.state != "posting":
                return True  # changed meanwhile: whatever it is now, nothing is posted in this round
            logger.warning("autopilot: holding %r (%s): %s", m.topic, uuid, why)
            m.state, m.next_try_at = "needs_attention", None
            m.error = explain(m, f"Held for a person: {why}",
                              why=f"{why}; unusual meetings wait so a mistake doesn't go on the channel",
                              done="the videos are made but nothing was uploaded",
                              todo=("open its job and answer each line under Private lines; then press \"Post it after all\", "
                                    "or make the videos again without the private ones") if job.private_open else
                              'check the job\'s videos; press "Post it after all" if they should go up, otherwise Skip')
            m.updated_at = iso(self.clock())
            return True

    def _hold_private(self, uuid: str, why: str) -> None:
        """A line the person called private is still in the videos: they wait for a new render."""
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None or m.state != "posting":
                return
            logger.warning("autopilot: holding %r (%s): a line marked private is still in its videos", m.topic, uuid)
            m.state, m.next_try_at, m.hold_cleared = "needs_attention", None, False
            m.error = explain(m, "Held for a person: lines you marked as private are still in the videos",
                              why="the videos were made before you answered",
                              done="nothing more of it is uploaded" if already_on_youtube(f"zoom:{uuid}")
                              else "the videos are made but nothing was uploaded", todo=why)
            m.updated_at = iso(self.clock())

    def _hold_reason(self, uuid: str, job: JobRecord, cfg, describe) -> str | None:
        if job.private_open:
            lines = "a line" if job.private_open == 1 else f"{job.private_open} lines"
            return f"{lines} of what is said may be private"
        if job.quality_state == "hold":
            return f"a check of the final video found a fault: {'; '.join(job.quality_notes) or 'see its job'}"
        if job.nothing_kept and cfg.hold_nothing_kept:
            return "the AI kept nothing of this meeting, so the video is the whole recording"
        # nothing kept = the video is the whole recording: the share says nothing about it
        if not job.nothing_kept and job.removed_pct is not None and 0 < cfg.hold_over_removed_pct < job.removed_pct:
            return (f"{job.removed_pct:.0f}% of what was said was cut out "
                    f"(more than {cfg.hold_over_removed_pct:g}%)")
        info = job.artifacts.get("final.mp4")
        seconds = info.duration_s if info is not None else None
        if seconds:  # unknown length: this rule is skipped, never guessed
            minutes = seconds / 60
            if cfg.hold_over_minutes and minutes > cfg.hold_over_minutes:
                return f"the final video is {_long(minutes)} long (over {cfg.hold_over_minutes:g} min)"
            if cfg.hold_under_minutes and minutes < cfg.hold_under_minutes:
                return f"the final video is {_long(minutes)} long (under {cfg.hold_under_minutes:g} min)"
        # every title this meeting's full video could get, so the day-adding dodge in
        # full_title can't hide a repeat
        titles = describe.title_variants(job) | {describe.full_title(job).lower()}
        name = (job.title or "").strip().casefold()
        mine = ledger_uploads.source_of(job)  # this meeting's own earlier uploads are not duplicates
        with self._posting_lock:  # another copy of this meeting already handed over to post
            if name and any(other != uuid and claim == (name, job.meeting_date)
                            for other, claim in self._claims.items()):
                return "a full video with the same title is already on the channel"
        ledger = get_ledger()  # on the channel, or cut off / unsure and possibly there
        for up in ledger.posted() + ledger.needing_check():
            if up.kind != "full" or up.source == mine:
                continue
            # the same meeting name and day also counts: the topic-first title never repeats
            # itself, so a title match alone would miss a meeting recorded twice
            same_meeting = bool(name) and up.meeting.strip().casefold() == name and up.meeting_date == job.meeting_date
            if up.title.lower() in titles or same_meeting:
                return "a full video with the same title is already on the channel"
        return None

    def _post_and_finish(self, uuid: str, job: JobRecord, plan) -> None:
        ran = False  # the uploads are over: nothing waiting is this round's any more
        try:
            stopped = publish_run.publish_job(job, self.hooks.update_job, plan)
            ran = True
            self._finish(uuid, job, stopped)
        except Exception as exc:
            logger.exception("autopilot: posting meeting %s failed", uuid)
            self._post_crashed(uuid, job, exc, release=not ran)
        finally:
            with self._posting_lock:
                self._posting.discard(uuid)
                self._claims.pop(uuid, None)

    def _finish(self, uuid: str, job: JobRecord | None, stopped: str | None) -> None:
        """After a posting round: posted, waiting for a person, or try again."""
        now = self.clock()
        if job is None:
            source_state = get_ledger().meeting_state(f"zoom:{uuid}")
            verdict = "done" if source_state == "posted" else "missing"
        else:
            verdict = publish_run.posting_verdict(job)
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None:
                return
            m.updated_at = iso(now)
            if verdict == "left" and job is not None and job.youtube_status == "published":
                from publish import series

                if series.tier_of(m.topic, m.meeting_id) == "archive":
                    verdict = "done"  # archive teams get the full video only: no Shorts are left to post
            if verdict == "done":
                m.state, m.error, m.posted_at, m.next_try_at = "posted", None, iso(now), None
                m.hold_cleared = False
            elif verdict == "check":
                m.state, m.hold_cleared = "needs_attention", False
                m.error = "A video's upload was cut off and needs a check on YouTube (see the posted list)."
            elif verdict == "missing":
                m.state, m.hold_cleared = "needs_attention", False
                m.error = "Some videos can't be posted: their files are no longer on the server."
            else:
                self._another_round(m, now, stopped or (_job_upload_error(job) if job else None)
                                    or "Some videos did not go up.", wide=bool(stopped))

    # ------------------------------------------------------------- 3. checks
    def _check_due(self, now: datetime) -> bool:
        from publish import settings as publishing

        state = self.store.read()
        if state.nudges:
            return True
        last = parse(state.last_check_at)
        if last is None or now - last >= timedelta(minutes=publishing.current().autopilot_check_minutes):
            return True
        if any(not s.checked and parse(s.end_at) + AFTER_SCHEDULED_END <= now for s in state.schedule):
            return True
        return any(m.state == "waiting_transcript" and _due(m.deadline_at, now) for m in state.meetings.values())

    def _check_zoom(self, now: datetime) -> None:
        from publish import series

        series.seed_once()  # before the new meetings are stored, so a new team is not seeded as known
        state = self.store.read()
        start_after = parse(state.start_after) or _first_day(now)
        watched = emails.autopilot_emails()
        client = self.zoom()
        errors: list[str] = []

        aside = self.store.set_aside()  # followed already, though their row can't be read now
        found: dict[str, tuple[str, dict]] = {}
        # from a day before the last check that listed every account (so a
        # pause or a Zoom outage of any length misses nothing), never before
        # the start; Zoom's from/to are UTC days
        last_ok = parse(state.last_ok_check_at)
        first = max(start_after, (last_ok - LOOKBACK) if last_ok else start_after).astimezone(UTC).date()
        listed_all = True
        for email in watched:
            try:
                for row in client.list_recordings(email, first, now.astimezone(UTC).date()):
                    if row.get("uuid"):
                        found.setdefault(row["uuid"], (email, row))
            except Exception as exc:  # noqa: BLE001 — one account's trouble must not stop the others
                errors.append(f"{email}: {exc}")
                listed_all = False
        fresh: list[str] = []
        with self.store.editing() as state:
            for uuid, (email, row) in found.items():
                known = state.meetings.get(uuid)
                if known is not None:
                    known.meeting_id = known.meeting_id or _zoom_id(row.get("meeting_id"))
                    continue
                start = parse(row.get("start_time"))
                if start is None or start < start_after or uuid in aside or self.store.is_archived(uuid):
                    continue
                state.meetings[uuid] = Meeting(
                    uuid=uuid, host_email=email, topic=(row.get("topic") or "").strip(),
                    meeting_id=_zoom_id(row.get("meeting_id")),
                    start_time=row.get("start_time"), first_seen_at=iso(now), updated_at=iso(now),
                )
                fresh.append(uuid)
            # a listed meeting is never even asked about, so nothing is spent on it
            self._drop_never_post(state, now)
            self._drop_never_series(state, now, fresh)
            to_look = [m.uuid for m in state.meetings.values()
                       if m.state in ("waiting_recording", "waiting_transcript")]
            to_look += [u for u in [*state.nudges, *state.nudges_later] if u not in to_look]
            nudged = set(state.nudges) | set(state.nudges_later)

        looked_at: set[str] = set()
        for uuid in to_look:
            try:
                meeting = client.get_meeting(uuid)
            except PipelineError as exc:
                if exc.code == "zoom_not_found":
                    # the recordings list proves a deletion only when it was read in full
                    self._not_found(uuid, now, exc, set(found) if listed_all else None, first)
                    looked_at.add(uuid)
                else:
                    errors.append(f"{uuid}: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{uuid}: {exc}")
                continue
            looked_at.add(uuid)
            if uuid in aside or self.store.is_archived(uuid):
                continue
            try:
                with self.store.editing() as state:
                    self._evaluate(state, uuid, meeting, now, watched, start_after)
            except Exception as exc:  # an answer from Zoom we can't make sense of: only this meeting waits
                logger.exception("autopilot: could not look at meeting %s", uuid)
                errors.append(f"{uuid}: {exc}")
                self._look_failed(uuid, now, exc)

        with self.store.editing() as state:
            # a webhook's meeting Zoom couldn't be asked about is looked at again
            # in the next regular check (not at once: no loop on a broken call)
            failed = [u for u in [*state.nudges, *state.nudges_later] if u in nudged and u not in looked_at]
            state.nudges = [u for u in state.nudges if u not in nudged]
            state.nudges_later = list(dict.fromkeys(failed))[-MAX_NUDGES_LATER:]
            state.last_check_at = iso(now)
            if listed_all:
                state.last_ok_check_at = iso(now)
            state.last_check_error = "; ".join(errors)[:500] or None
            for scheduled in state.schedule:
                if parse(scheduled.end_at) + AFTER_SCHEDULED_END <= now:
                    scheduled.checked = True

    def _look_failed(self, uuid: str, now: datetime, exc: Exception) -> None:
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None or m.state not in ("waiting_recording", "waiting_transcript"):
                return
            start = parse(m.start_time)
            if start is not None and now - start > RECORDING_GIVE_UP:
                m.state = "needs_attention"
                m.error = f"Zoom's answer about this meeting can't be used ({exc}). Look at it in Zoom, then press Retry or Skip."[:500]
            else:
                m.error = f"Zoom's answer about this meeting could not be used ({exc}); the autopilot looks again soon."[:500]
            m.updated_at = iso(now)

    def _not_found(self, uuid: str, now: datetime, exc: PipelineError, listed: set[str] | None,
                   listed_from: date | None) -> None:
        """Zoom answered "not found" about the meeting's recording. It says
        that for a while about recordings that are there (being processed, or
        a bad moment on Zoom's side), so one answer never drops a meeting
        (owner, 2026-11-04). It counts as deleted only when it was "not found"
        in an earlier check too and Zoom's recordings list, read in full in
        this check, no longer has it either (`listed`: the list's meetings,
        None when it wasn't read in full). Otherwise it is looked at again,
        and after NOT_FOUND_GIVE_UP of "not found" a person decides."""
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None or m.state not in ("waiting_recording", "waiting_transcript", "ready"):
                return
            start = parse(m.start_time)
            off_the_list = (listed is not None and uuid not in listed and start is not None
                            and listed_from is not None and start.astimezone(UTC).date() >= listed_from)
            since = parse(m.not_found_since)
            logger.warning("autopilot: Zoom says the recording of %r (%s) is not found%s: %s", m.topic, uuid,
                           ", and its recordings list no longer has it" if off_the_list else "", exc)
            m.updated_at = iso(now)
            if off_the_list and since is not None:
                m.state, m.not_found_since = "skipped", None
                m.error = f"The recording was deleted in Zoom: Zoom's recordings list no longer has it ({exc})."[:500]
                return
            if since is None:
                m.not_found_since, since = iso(now), now
            if now - since >= NOT_FOUND_GIVE_UP:
                hours = int(NOT_FOUND_GIVE_UP.total_seconds() // 3600)
                m.state = "needs_attention"
                m.error = (f"Zoom has said the recording is not found for {hours} hours ({exc}). "
                           "Look for it in Zoom, then press Retry or Skip.")[:500]
                return
            m.error = f"Zoom said the recording is not found ({exc}); the autopilot looks again soon."[:500]
            if m.state == "ready":
                m.next_try_at = iso(now + SUBMIT_TRY_AGAIN)

    def _evaluate(self, state, uuid: str, meeting: dict, now: datetime, watched: list[str],
                  start_after: datetime) -> None:
        from publish import settings as publishing

        m = state.meetings.get(uuid)
        if m is None:  # known only from the webhook: is it one of ours?
            host = (meeting.get("host_email") or "").strip().lower()
            start = parse(meeting.get("start_time"))
            if host not in watched or start is None or start < start_after:
                return
            m = state.meetings[uuid] = Meeting(
                uuid=uuid, host_email=host, topic=(meeting.get("topic") or "").strip(),
                start_time=meeting.get("start_time"), first_seen_at=iso(now),
            )
        if m.not_found_since is not None:  # Zoom found it again
            m.not_found_since, m.error = None, None
        if m.state not in ("waiting_recording", "waiting_transcript"):
            return
        m.updated_at = iso(now)
        m.topic = (meeting.get("topic") or m.topic).strip()
        m.meeting_id = _zoom_id(meeting.get("id")) or m.meeting_id
        if _stop_if_listed(m, now, never_post.entries()):  # new from the webhook, or renamed in Zoom
            return
        if _series_gate(m, now):  # a never or new team stops here, before any CPU is spent
            return
        choice = zoom.choose_files(meeting)
        end = _recording_end(meeting, choice)
        m.recording_end = iso(end) if end else m.recording_end
        m.recorded_s = zoom.recorded_seconds(meeting, choice) or m.recorded_s
        if not choice.parts or not choice.recording_ready:
            if end is not None and now - end > RECORDING_GIVE_UP:
                m.state = "needs_attention"
                m.error = ("The recording has no video file." if not choice.parts
                           else "Zoom never finished making the video.")
            else:
                m.state = "waiting_recording"
            return
        deadline = (end or now) + timedelta(hours=publishing.current().autopilot_transcript_wait_hours)
        m.deadline_at = iso(deadline)
        if choice.has_transcript:
            m.state, m.transcript, m.next_try_at = "ready", "zoom", None
            _wait_for_notes(m, now)
        elif now >= deadline:
            m.state, m.transcript, m.next_try_at = "ready", "whisperx", None
            _wait_for_notes(m, now)
        else:
            m.state = "waiting_transcript"

    # ------------------------------------------------------------- schedule
    def _refresh_schedule(self, now: datetime) -> None:
        state = self.store.read()
        last = parse(state.schedule_checked_at)
        if last is not None and now - last < SCHEDULE_EVERY:
            return
        client = self.zoom()
        entries: list[ScheduledMeeting] = []
        errors: list[str] = []
        for email in emails.autopilot_emails():
            try:
                upcoming = client.list_upcoming_meetings(email)
            except PipelineError as exc:
                if exc.code == "zoom_auth":
                    errors.append(f"the Zoom app needs the {zoom.SCHEDULE_SCOPE} permission to read schedules")
                    break
                errors.append(f"{email}: {exc}")
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{email}: {exc}")
                continue
            for meeting in upcoming:
                start = parse(meeting.get("start_time"))
                if start is None:
                    continue  # a recurring meeting with no fixed time
                end = start + timedelta(minutes=float(meeting.get("duration") or 60))
                if now - timedelta(hours=1) < end < now + timedelta(days=7):
                    entries.append(ScheduledMeeting(email=email, topic=(meeting.get("topic") or "").strip(),
                                                    end_at=iso(end)))
        with self.store.editing() as state:
            checked = {(s.email, s.end_at) for s in state.schedule if s.checked}
            for entry in entries:
                entry.checked = (entry.email, entry.end_at) in checked
            state.schedule = sorted(entries, key=lambda s: s.end_at)
            state.schedule_checked_at = iso(now)
            state.schedule_error = "; ".join(errors)[:300] or None

    # ------------------------------------------------------------- 4. start
    def _group_sessions(self, now: datetime) -> set[str]:
        """Zoom made several recording sessions (UUIDs) of one meeting (same
        meeting ID and host, starting within SESSION_GAP of each other). The
        meeting is judged and posted as a whole:
        - an empty session (at most EMPTY_SESSION_MAX_S, no speech transcript)
          next to a longer one or one with a transcript is skipped;
        - two or more real sessions are joined into the first one's job, once
          every session's recording is processed and SESSION_SETTLE has passed
          since the last one ended;
        - sessions of a meeting already processing or posted are never joined.
        Returns the sessions that must wait for their group."""
        held: set[str] = set()
        with self.store.editing() as state:
            for cluster in _session_clusters(state.meetings.values()):
                started = [m for m in cluster if m.state in SESSION_STARTED]
                open_ = [m for m in cluster if m.state in ("waiting_recording", "waiting_transcript", "ready")]
                if not open_ or len(cluster) < 2:
                    continue
                real = [m for m in open_ if not _empty_session(m, cluster)]
                for m in open_:
                    if m not in real:
                        self._skip_empty(m, cluster, real, now)
                if started or len(real) < 2:
                    continue
                last_end = max((e for e in (parse(m.recording_end) for m in cluster) if e), default=None)
                if (any(m.state in ("waiting_recording", "waiting_transcript") for m in real)
                        or last_end is None or now < last_end + SESSION_SETTLE):
                    held.update(m.uuid for m in real)
                    continue
                real.sort(key=lambda m: parse(m.start_time))
                lead = next((m for m in real if m.extra_uuids), real[0])
                for m in real:
                    if m is lead:
                        continue
                    joined = [m.uuid, *m.extra_uuids]
                    lead.extra_uuids = [*lead.extra_uuids, *[u for u in joined if u not in lead.extra_uuids]]
                    lead.job_id = None  # a failed job kept to carry on has not got this session
                    m.extra_uuids = []
                    m.state, m.updated_at = "skipped", iso(now)
                    m.error = explain(
                        m, f"Joined into the session at {_clock(lead.start_time)} UTC",
                        why=f"Zoom recorded this meeting in {len(cluster)} sessions; the app posts them as one recording",
                        done=f"nothing downloaded from this session on its own; the job of the session at "
                             f"{_clock(lead.start_time)} UTC downloads it and joins it in time order",
                        todo="nothing")
        return held

    def _skip_empty(self, m: Meeting, cluster: list[Meeting], real: list[Meeting], now: datetime) -> None:
        main = min(real or [o for o in cluster if o is not m], key=lambda o: parse(o.start_time))
        m.state, m.updated_at = "skipped", iso(now)
        m.error = explain(
            m, "Empty session of a meeting that is posted from another session",
            why=f"Zoom recorded this meeting in {len(cluster)} sessions; this one ({_clock(m.start_time)}-"
                f"{_clock(m.recording_end)} UTC, {_long((m.recorded_s or 0) / 60)}) has no speech transcript, "
                f"the real meeting is the session at {_clock(main.start_time)} UTC",
            done="nothing downloaded", todo="nothing")

    def _start_next(self, now: datetime) -> None:
        try:
            held = self._group_sessions(now)
        except Exception:  # only meetings that may belong together wait; the others start
            logger.exception("autopilot: the sessions of a meeting could not be grouped")
            held = _maybe_sessions(self.store.read().meetings.values())
        ready = sorted((m for m in self.store.read().meetings.values()
                        if m.state == "ready" and m.uuid not in held and _due(m.next_try_at, now)),
                       key=lambda m: m.start_time or "")
        for m in ready:
            try:
                # a person's own job (Process) ends the wait for notes
                if _notes_hold(m, now) and self.hooks.find_job(m.uuid) is None:
                    continue
                self._start(m, now)
                return
            except Exception as exc:  # whatever is wrong with it, the next meeting gets its turn
                logger.exception("autopilot: meeting %s could not be started", m.uuid)
                self._start_failed(m.uuid, now, exc)

    def _start_failed(self, uuid: str, now: datetime, exc: Exception) -> None:
        """An error that is not Zoom's, before a job was made: it counts as an attempt."""
        reason = str(exc).strip().splitlines()[0][:500] if str(exc).strip() else type(exc).__name__
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None or m.state != "ready":
                return
            m.attempts += 1
            self._failed(m, now, f"Its job could not be started: {reason}", m.job_id)
            m.updated_at = iso(now)

    def _start(self, m: Meeting, now: datetime) -> None:
        """Start (or carry on, or adopt) the job of one ready meeting."""
        if _nothing_left_to_post(m.uuid):
            with self.store.editing() as state:
                current = state.meetings[m.uuid]
                if current.state == "ready":
                    current.state, current.posted_at, current.error = "posted", iso(now), None
                    current.updated_at = iso(now)
            return
        job = self.hooks.find_job(m.uuid)
        if job is not None:  # someone already processes it: post that job's result
            with self.store.editing() as state:
                current = state.meetings[m.uuid]
                if current.state != "ready":
                    return  # a person skipped it meanwhile
                current.state, current.job_id, current.by_hand = "processing", job.job_id, True
                current.updated_at = iso(now)
            return
        if self.hooks.worker_busy() or held_back():
            return
        why = budget.new_work()
        if why is not None:
            self._wait_for_budget(why)
            return
        carried_on = self._carry_on(m)
        if carried_on == "busy":
            return
        if carried_on == "started":
            job_id = m.job_id
        else:
            try:
                asr = m.transcript == "whisperx"
                job_id = (self.hooks.submit(m.uuid, asr, list(m.extra_uuids)) if m.extra_uuids
                          else self.hooks.submit(m.uuid, asr))
            except PipelineError as exc:
                if exc.code == "zoom_not_found":
                    self._not_found(m.uuid, now, exc, None, None)  # no list here: never a deletion
                    return
                with self.store.editing() as state:
                    current = state.meetings[m.uuid]
                    current.error, current.next_try_at = str(exc)[:500], iso(now + SUBMIT_TRY_AGAIN)
                return
            if job_id is None:
                return  # busy after all: next step
        with self.store.editing() as state:
            current = state.meetings[m.uuid]
            if current.state != "ready":
                # a person skipped it while the job was being started: the job
                # runs, but a skipped meeting is never posted
                logger.warning("autopilot: %r was skipped while job %s started; nothing will be posted",
                               m.topic, job_id)
                return
            current.state, current.job_id, current.by_hand = "processing", job_id, False
            current.attempts += 1
            current.error, current.next_try_at, current.updated_at = None, None, iso(now)
            current.not_found_since = None
        logger.info("autopilot: %s job %s for %r (%s transcript)", "carried on" if carried_on == "started" else "started",
                    job_id, m.topic, m.transcript)

    def _wait_for_budget(self, why: dict) -> None:
        """The AI limit of the day or month is reached: every meeting that is ready
        says so. They start by themselves once there is room again."""
        with self.store.editing() as state:
            for m in state.meetings.values():
                if m.state != "ready" or (m.error or "").startswith(BUDGET_WAIT) or _notes_hold(m, self.clock()):
                    continue
                m.error = explain(m, BUDGET_WAIT, why=why["text"], done="nothing is edited yet, and nothing is lost",
                                  todo="nothing, or raise the limit under Publishing")
                m.updated_at = iso(self.clock())

    def _carry_on(self, m: Meeting) -> str:
        """Start the meeting's own failed job again from what it saved:
        "started", "busy", or "gone" (then a new job is made)."""
        if not m.job_id or self.hooks.continue_job is None:
            return "gone"
        job = self.hooks.get_job(m.job_id)
        if job is None or not self._can_continue(job):
            return "gone"
        return self.hooks.continue_job(m.job_id)

    # ------------------------------------------------------------- a person's say
    def retry(self, uuid: str) -> Meeting:
        """Try a meeting again now: post what is left, or process it again."""
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None:
                raise KeyError(uuid)
            why = never_post.match(m.topic, m.meeting_id)
            if why is not None:
                raise ValueError(f"This meeting can't be posted: {why}. Take it off the list first.")
            was_series_hold = m.series_hold
            if m.series_hold:
                from publish import series
                from publish import settings as publishing

                if (series.tier_of(m.topic, m.meeting_id) == "unknown"
                        and publishing.current().series_mode == "allow_list"):
                    if m.series_key:
                        raise ValueError("Decide the team first: Post this series from now on, or Skip.")
                    # no team in the name: a team can't be allowed, so the person's "Post it after
                    # all" is the decision for this one meeting
                    m.series_cleared = True
                m.series_hold = False  # the team was decided meanwhile
            if m.state in ("processing", "posted") or uuid in self._posting:
                raise ValueError(f"This meeting is {m.state.replace('_', ' ')}; there is nothing to retry.")
            job = self.hooks.get_job(m.job_id) if m.job_id else None
            if job is not None and job.status == JobStatus.DONE and (still := publish_run.private_stop(job)) is not None:
                raise ValueError(still)
            was_held = (m.error or "").startswith("Held for a person") and not was_series_hold
            m.hold_cleared = False  # a fresh render has not been seen by a person yet
            m.notes_hold_until, m.notes_hold_done = None, True  # a person starting it ends the wait for notes
            if job is not None and job.status == JobStatus.DONE and not job.files_deleted:
                m.state, m.post_attempts = "posting", 0
                # a person said go on a held video: its hold rules are skipped until it is posted
                m.hold_cleared = was_held
            elif m.recording_end is None or m.state == "skipped" or m.transcript is None:
                m.state = "waiting_recording"  # looked at again in the next check, which is due now
                if uuid not in state.nudges:
                    state.nudges.append(uuid)
            else:
                m.state, m.attempts, m.interruptions = "ready", 0, 0
                if job is None or not self._can_continue(job):
                    m.job_id = None  # nothing saved to carry on from: a new job
                m.transcript = m.transcript or "zoom"
            m.next_try_at, m.error, m.not_found_since = None, None, None
            return m.model_copy()

    def edit_again(self, uuid: str) -> Meeting:
        """"Edit again with these notes": the meeting's job is thrown away and the
        meeting is processed once more, with the notes as they are now. Only while
        nothing of it is on YouTube (a second run could not post over it, and would
        only cost an edit nobody uses): refused otherwise."""
        with self._posting_lock:  # nobody may start posting it while its job goes
            if uuid in self._posting:
                raise ValueError("This meeting is posting; it can be edited again once it has been edited and before "
                                 "it is posted.")
            self._posting.add(uuid)
        try:
            with self.store.editing() as state:
                m = state.meetings.get(uuid)
                if m is None:
                    raise KeyError(uuid)
                self._may_edit_again(m)
                old_job = m.job_id
            if already_on_youtube(f"zoom:{uuid}"):
                raise ValueError("Its videos are already on YouTube, so it can't be edited again here (a second edit "
                                 "would not replace them). Change them in YouTube Studio.")
            if old_job and self.hooks.retire_job is not None:
                self.hooks.retire_job(old_job)  # deletes gigabytes: never while the store is locked
            with self.store.editing() as state:
                m = state.meetings[uuid]
                self._may_edit_again(m)
                m.state, m.job_id, m.by_hand, m.attempts, m.post_attempts = "ready", None, False, 0, 0
                m.interruptions, m.post_wide = 0, False
                m.next_try_at, m.not_found_since, m.hold_cleared = None, None, False
                m.notes_hold_until, m.notes_hold_done = None, True
                m.transcript = m.transcript or "zoom"
                m.error = explain(m, "Editing again with the current notes",
                                  done="the earlier edit was thrown away; none of its videos had gone up",
                                  todo="nothing: it starts again as soon as the server is free")
                m.updated_at = iso(self.clock())
                return m.model_copy()
        finally:
            with self._posting_lock:
                self._posting.discard(uuid)

    def render_again(self, uuid: str) -> Meeting:
        """Make the videos of an edited meeting again from what its job saved (the
        transcript and the AI's judgment, so next to nothing is paid twice), with a
        person's answers about private lines. Refused like edit_again."""
        with self._posting_lock:
            if uuid in self._posting:
                raise ValueError("This meeting is posting right now.")
            self._posting.add(uuid)
        try:
            with self.store.editing() as state:
                m = state.meetings.get(uuid)
                if m is None:
                    raise KeyError(uuid)
                why = never_post.match(m.topic, m.meeting_id)
                if why is not None:
                    raise ValueError(f"This meeting can't be posted: {why}. Take it off the list first.")
                if m.state != "skipped":  # skipped: nothing was left of it, and an answer may change that
                    self._may_edit_again(m)
                job_id = m.job_id
            if already_on_youtube(f"zoom:{uuid}"):
                raise ValueError("Its videos are already on YouTube; a new edit would not replace them. "
                                 "Change them in YouTube Studio.")
            how = self.hooks.render_again(job_id) if job_id and self.hooks.render_again is not None else "gone"
            if how == "busy":
                raise ValueError("The server is busy with another meeting. Try again when it is done.")
            if how == "gone":
                raise ValueError("The files of this meeting are no longer on the server. Press Edit again instead.")
            with self.store.editing() as state:
                m = state.meetings[uuid]
                m.state, m.job_id, m.by_hand, m.post_attempts, m.post_wide = "processing", job_id, False, 0, False
                m.next_try_at, m.error, m.hold_cleared = None, None, False
                m.updated_at = iso(self.clock())
                return m.model_copy()
        finally:
            with self._posting_lock:
                self._posting.discard(uuid)

    @staticmethod
    def _may_edit_again(m: Meeting) -> None:
        if m.state not in ("ready", "needs_attention", "posting", "posted"):
            raise ValueError(f"This meeting is {m.state.replace('_', ' ')}; it can be edited again once it has been edited "
                             "and before it is posted.")

    def skip(self, uuid: str) -> Meeting:
        with self.store.editing() as state:
            m = state.meetings.get(uuid)
            if m is None:
                raise KeyError(uuid)
            if m.state in ("processing", "posting", "posted") or uuid in self._posting:
                raise ValueError(f"This meeting is {m.state.replace('_', ' ')} and can't be skipped now.")
            m.state, m.error, m.series_hold, m.series_cleared = "skipped", "Skipped by a person.", False, False
            m.updated_at = iso(self.clock())
            return m.model_copy()

    def before_skip(self, uuids: list[str]) -> dict[str, dict]:
        """What skipping these meetings would change on them, for put_back()."""
        meetings = self.store.read().meetings
        return {u: {f: getattr(meetings[u], f) for f in _SKIP_FIELDS} for u in uuids if u in meetings}

    def put_back(self, before: dict[str, dict], strict: bool = True) -> None:
        """Take a Skip back: the meetings are on the list again as before_skip() saw them. One
        that is not skipped any more, that left the list or that is on the never-post list now
        stays as it is, and with `strict` ValueError says so."""
        with self.store.editing() as state:
            for uuid, was in before.items():
                m = state.meetings.get(uuid)
                why = never_post.match(m.topic, m.meeting_id) if m is not None else None
                problem = ("The autopilot doesn't follow this meeting any more." if m is None
                           else "This meeting is not skipped any more." if m.state != "skipped"
                           else f"This meeting can't be posted: {why}." if why is not None else "")
                if problem and strict:
                    raise ValueError(problem)
                if problem:
                    continue
                for name in _SKIP_FIELDS:
                    if name in was:
                        setattr(m, name, was[name])
                m.updated_at = iso(self.clock())

    def allow_series(self, key: str, tier: str = "public") -> list[Meeting]:
        """Post this team from now on, public or (tier "archive") unlisted: its
        held meetings carry on (the same way as Retry). The tier is saved before
        any meeting is released, so none can go up under another one. A skipped
        meeting is never brought back."""
        from publish import series

        if tier not in ("public", "archive"):
            raise ValueError("A team's meetings go up as public or archive.")
        row = series.set_row(key, tier=tier)
        released: list[Meeting] = []
        with self.store.editing() as state:
            for m in state.meetings.values():
                if not m.series_hold or _row_key(m) != row.key:
                    continue
                m.series_hold = False
                job = self.hooks.get_job(m.job_id) if m.job_id else None
                if job is not None and job.status == JobStatus.DONE and not job.files_deleted:
                    m.state, m.post_attempts = "posting", 0
                else:
                    m.state = "waiting_recording"  # looked at again in the next check, which is due now
                    if m.uuid not in state.nudges:
                        state.nudges.append(m.uuid)
                m.next_try_at, m.error, m.not_found_since = None, None, None
                m.updated_at = iso(self.clock())
                released.append(m.model_copy())
        return released

    def never_series(self, key: str) -> list[Meeting]:
        """Never post this team: its held meetings are skipped."""
        from publish import series

        row = series.set_row(key, tier="never")
        stopped: list[Meeting] = []
        with self.store.editing() as state:
            for m in state.meetings.values():
                if m.series_hold and _row_key(m) == row.key:
                    m.series_key = row.key
                    _series_verdict(m, "never", self.clock())
                    stopped.append(m.model_copy())
        return stopped

    def after_check(self, job_id: str, source: str = "") -> None:
        """A person settled an upload in the posted list: the meeting it held
        up (the one of that job, or of that meeting under another job) posts
        what is left (or finds it all posted)."""
        with self.store.editing() as state:
            for m in state.meetings.values():
                if (m.state == "needs_attention" and m.job_id
                        and (m.job_id == job_id or f"zoom:{m.uuid}" == source)):
                    m.state, m.post_attempts, m.next_try_at, m.error = "posting", 0, None, None

    def set_paused(self, paused: bool) -> None:
        with self.store.editing() as state:
            state.paused = paused
            if not paused:
                # resuming after Stop everything: what it stopped starts again, also
                # meetings an older version left waiting with that job's error
                now = self.clock()
                for m in state.meetings.values():
                    if m.state in ("ready", "needs_attention") and _stopped_by_all(m.error) and not m.series_hold:
                        _ready_again(m, now)


# ------------------------------------------------------------------ helpers

# what a person's Skip, or a team set to Never, changes on a meeting
_SKIP_FIELDS = ("state", "error", "next_try_at", "not_found_since", "series_hold", "series_cleared", "series_key")
# the headline of a meeting that waits for room in the AI budget (costs/budget.py)
BUDGET_WAIT = "Waiting: the AI budget is used up"
# How api/main.py's Stop everything words a job it cancelled, and the headline
# a meeting it stopped carries.
_STOPPED_BY_ALL = ("Cancelled by Stop everything", "Stopped by Stop everything")


def _clock(raw: str | None) -> str:
    stamp = parse(raw)
    return stamp.astimezone(UTC).strftime("%H:%M") if stamp else "?"


def _maybe_sessions(meetings) -> set[str]:
    """Open meetings that share a Zoom meeting ID with another one: they may be
    sessions of one meeting (or just a repeating one)."""
    by_id: dict[str, list[str]] = {}
    for m in meetings:
        if m.meeting_id and m.state in ("waiting_recording", "waiting_transcript", "ready"):
            by_id.setdefault(m.meeting_id, []).append(m.uuid)
    return {uuid for group in by_id.values() if len(group) > 1 for uuid in group}


def _session_clusters(meetings) -> list[list[Meeting]]:
    """Meetings that are sessions of one Zoom meeting (same meeting ID and
    host, each starting within SESSION_GAP of another), in time order. A
    skipped session (a person's, never-post, empty or joined) is not counted."""
    by_key: dict[tuple[str, str], list[Meeting]] = {}
    for m in meetings:
        if m.meeting_id and m.host_email and m.state != "skipped" and parse(m.start_time):
            by_key.setdefault((m.meeting_id, m.host_email.lower()), []).append(m)
    clusters: list[list[Meeting]] = []
    for group in by_key.values():
        group.sort(key=lambda m: parse(m.start_time))
        current = [group[0]]
        for m in group[1:]:
            if parse(m.start_time) - parse(current[-1].start_time) <= SESSION_GAP:
                current.append(m)
            else:
                clusters.append(current)
                current = [m]
        clusters.append(current)
    return clusters


def _empty_session(m: Meeting, cluster: list[Meeting]) -> bool:
    """A short session without a speech transcript, while another session of
    the meeting has a transcript or is longer. The transcript counts as not
    coming once the wait for it is over, or once Zoom made one for a session
    that ended after this one (it processes sessions in order)."""
    if m.recorded_s is None or m.recorded_s > EMPTY_SESSION_MAX_S or m.transcript == "zoom":
        return False
    if m.state not in ("waiting_transcript", "ready"):
        return False
    end = parse(m.recording_end)
    others = [o for o in cluster if o is not m]
    if m.state != "ready" and not any(o.transcript == "zoom" and end and (parse(o.recording_end) or end) > end
                                      for o in others):
        return False
    return any(o.transcript == "zoom" or (o.recorded_s or 0) > m.recorded_s for o in others)


def _wait_for_notes(m: Meeting, now: datetime) -> None:
    """A meeting that just became ready waits `notes_hold_hours` for the owner's
    notes (once: a retry or a later failure is not held again)."""
    from publish import settings as publishing

    if m.notes_hold_done:
        return
    m.notes_hold_done = True
    hours = publishing.current().notes_hold_hours
    if hours <= 0:
        return
    until = now + timedelta(hours=hours)
    m.notes_hold_until = iso(until)
    m.error = explain(m, f"Waiting for notes until {until.astimezone(UTC).strftime('%H:%M')} UTC",
                      why="the owner can add notes for the AI before it is edited",
                      done="nothing is edited yet",
                      todo='add notes, or press "Start now" to edit it at once')


def _notes_hold(m: Meeting, now: datetime) -> bool:
    until = parse(m.notes_hold_until)
    return until is not None and until > now


def already_on_youtube(source: str) -> bool:
    """Any video of this meeting is on the channel, or on its way (or possibly there)."""
    return any(u.state in ("published", "unsure", "interrupted", "uploading") for u in get_ledger().for_source(source))


def _stopped_by_all(error: str | None) -> bool:
    return bool(error) and any(marker in error for marker in _STOPPED_BY_ALL)


def _ready_again(m: Meeting, now: datetime) -> None:
    """A meeting whose job Stop everything cancelled: back to ready, from the
    start, without counting it as a failed attempt."""
    m.state, m.job_id, m.next_try_at, m.by_hand = "ready", None, None, False
    m.attempts, m.interruptions = max(0, m.attempts - 1), 0
    m.error = explain(m, "Stopped by Stop everything",
                      done="its job was cancelled before anything of it was posted",
                      todo="nothing: it starts again from the beginning when the autopilot is resumed")
    m.updated_at = iso(now)


def _first_day(now: datetime) -> datetime:
    """The start of the autopilot: AUTOPILOT_START_AFTER, else the start of
    today in the team's time zone (the day it was switched on)."""
    from publish import settings as publishing

    settings, zone = get_settings(), publishing.team_zone()
    if settings.autopilot_start_after:
        try:
            day = date.fromisoformat(settings.autopilot_start_after.strip())
            return datetime.combine(day, time.min, zone)
        except ValueError:
            logger.error("AUTOPILOT_START_AFTER=%r is not a date like 2026-11-01; using today",
                         settings.autopilot_start_after)
    return datetime.combine(now.astimezone(zone).date(), time.min, zone)


def deploying() -> bool:
    """deploy/auto-update.sh is waiting to restart the app (it writes this
    file first and removes it when done; an old one is ignored)."""
    flag = files.state_dir() / DEPLOY_FLAG
    try:
        return datetime.now(UTC).timestamp() - flag.stat().st_mtime < DEPLOY_FLAG_MAX_AGE.total_seconds()
    except OSError:
        return False


def held_back() -> bool:
    """Start and post nothing now: an update is about to restart the app, or the last one
    left this server without the IDs of the meetings that must never be posted."""
    return deploying() or carry_over.waiting()


def _nothing_left_to_post(uuid: str) -> bool:
    """The meeting's full video is on the channel and its shorts already
    come from some run: a new run could post nothing."""
    mine = get_ledger().for_source(f"zoom:{uuid}")
    full = any(u.kind == "full" and u.state == "published" for u in mine)
    shorts = any(u.kind == "short" and u.state in ("published", "unsure", "interrupted", "uploading") for u in mine)
    return full and shorts


def _recording_end(meeting: dict, choice: zoom.Choice) -> datetime | None:
    ends = [parse(p.video.get("recording_end")) for p in choice.parts]
    ends = [e for e in ends if e is not None]
    if ends:
        return max(ends)
    start = parse(meeting.get("start_time"))
    return start + timedelta(minutes=float(meeting.get("duration") or 0)) if start else None


def _job_upload_error(job: JobRecord) -> str | None:
    errors = [job.youtube_error] + [s.error for s in job.youtube_shorts.values()]
    return next((e for e in errors if e), None)


def _thread(fn: Callable[[], None]) -> None:
    threading.Thread(target=fn, name="autopilot-post", daemon=True).start()
