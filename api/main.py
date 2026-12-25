import hashlib
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache, partial
from pathlib import Path
from typing import Literal
from urllib.parse import quote

from fastapi import (
    BackgroundTasks,
    Body,
    FastAPI,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from pydantic import BaseModel, Field

import buddy.routes as buddy_routes
import costs
import publish
from archive import keep as archive_keep
from archive import ratings as reel_ratings
from archive import upkeep as archive_upkeep
from autopilot import carry_over, never_post
from autopilot import emails as zoom_emails
from autopilot import loop as autopilot_loop
from autopilot import notes as ai_notes_store
from autopilot import webhook as zoom_webhook
from autopilot.engine import Engine, Hooks, already_on_youtube
from autopilot.engine import parse as parse_stamp
from autopilot.store import store as autopilot_store
from buddy import chatbot as buddy_chat
from buddy import console as buddy_console
from buddy import runtime as buddy_runtime
from buddy.errors import BuddyError
from core import disk
from core.ai_notes import clean as ai_notes_text
from core.config import get_settings
from core.errors import PipelineError
from core.logging import configure_logging, get_logger
from core.models import (
    TERMINAL_STATUSES,
    JobOptions,
    JobRecord,
    JobStatus,
    YoutubePrivacy,
)
from core.naming import FINAL_KEY, download_stem
from core.proc import run_checked
from core.version import PIPELINE_VERSION
from costs import budget
from decide import privacy as private_lines
from ingest import zoom
from ingest.store import store_transcript, store_video, title_from_filename
from ledger import audit, prefs
from ledger import uploads as ledger_uploads
from ledger.audit import Who
from ledger.uploads import get_ledger
from pipeline import run_pipeline, run_youtube_pipeline, run_zoom_pipeline
from publish import run as publish_run
from publish import youtube
from reels import fix as reel_fix
from reels import shelf as reel_shelf
from transcribe import glossary

from . import changes, external, notify
from . import health as server_health
from .auth import ApiKeyMiddleware, auth_enabled
from .jobs import is_valid_job_id, job_store
from .queue import (
    JobQueue,
    QueueFull,
    delete_job_files,
    is_protected,
    reconcile_on_startup,
)

configure_logging()
logger = get_logger(__name__)

job_queue = JobQueue(job_store)
BUSY_RETRY_AFTER_S = 60


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not auth_enabled():
        logger.warning("HC_API_TOKEN is empty: the API is open (fine locally, never on a public host)")
    carry_over.run()  # first of all: what must never be posted is part of it
    _fill_archive()  # before anything is cleaned up: it reads the job folders
    reconcile_on_startup(job_store, prefs.retention_hours(), keep=_kept_jobs())
    # videos published before the posted list existed go on it, so nothing
    # posted then can be posted again
    imported = publish_run.import_published_jobs(_safe_get_job(job_id) for job_id in job_store.list_ids())
    if imported:
        logger.info("posted list: added %d video(s) published before it existed", imported)
    threading.Thread(target=_backfill_costs, name="cost-backfill", daemon=True).start()
    buddy_runtime.start_background()  # the buddy hub: best-effort, logged, never blocks startup
    autopilot_loop.start(autopilot_engine)  # it does nothing until switched on in the side panel
    _sweep_stop.clear()
    archive_upkeep.start()
    threading.Thread(target=_sweep_loop, name="retention", daemon=True).start()
    yield
    autopilot_loop.stop()
    buddy_runtime.stop_background()
    _sweep_stop.set()
    archive_upkeep.stop()


# No /docs, /redoc or /openapi.json: they map every route for anyone who can
# reach the host, and nothing uses them (n8n and the web UI call fixed routes).
app = FastAPI(
    title="Meeting Crosstalk Remover / Highlight Cutter",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.add_middleware(ApiKeyMiddleware)
app.add_middleware(buddy_routes.InternalOnly)  # added last = runs first: /buddy/* never answers via Caddy
app.include_router(buddy_routes.router)  # /buddy/*: call-token auth of its own, internal network only
app.include_router(external.docs_router)  # the guide needs no key
app.include_router(external.router)
app.include_router(external.admin_router)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_STARTED_AT = time.monotonic()


@lru_cache
def _ffmpeg_version() -> str | None:
    try:
        out = run_checked([get_settings().ffmpeg_bin, "-hide_banner", "-version"], timeout=15).stdout
    except Exception:  # noqa: BLE001 — health must answer even when ffmpeg is missing
        return None
    first = out.splitlines()[0] if out else ""
    return first.removeprefix("ffmpeg version ").split(" ")[0] or None


class YoutubeJobRequest(BaseModel):
    url: str
    options: JobOptions = JobOptions()


class ZoomJobRequest(BaseModel):
    # the meeting INSTANCE uuid from the recordings list or Zoom's webhook
    meeting_uuid: str
    options: JobOptions = JobOptions()


class PublishShortRequest(BaseModel):
    index: int = Field(ge=1, le=99)  # 1 = shorts/short_01.mp4
    # left out = the suggested title / description (GET /jobs/{id}/publish)
    title: str | None = Field(default=None, max_length=100)
    description: str | None = None


class PublishTopicRequest(BaseModel):
    index: int = Field(ge=1, le=99)  # 1 = topic/topic_01.mp4
    # left out = the suggested title / description (GET /jobs/{id}/publish)
    title: str | None = Field(default=None, max_length=100)
    description: str | None = None


class PublishRequest(BaseModel):
    """What to put on the channel. Leave `title` out to post only shorts. A
    title or description left out is the suggested one. The shorts go up first,
    then the full video, whose description then lists the shorts (a public
    upload on the release plan goes the other way round: full video first)."""

    # YouTube's own limits: 100 characters for titles, 5000 bytes for descriptions
    # (checked in publish/describe.py).
    title: str | None = Field(default=None, max_length=100)
    description: str | None = None
    privacy: YoutubePrivacy = "private"
    # Remove the files from the server right away once the full video and
    # every short are on the channel (never earlier, never after a failure).
    # Off by default: they wait for the side panel's retention hours.
    delete_after: bool = False
    shorts: list[PublishShortRequest] = Field(default_factory=list, max_length=20)
    # Topic cuts (topic/topic_NN.mp4): a topic of the meeting as its own video.
    topics: list[PublishTopicRequest] = Field(default_factory=list, max_length=3)
    # A public video normally goes up private and goes public in its own slot of
    # the release plan (publish/schedule.py); true = public at once instead.
    right_away: bool = False


# Serialises "is anything uploading?" with starting an upload, and deleting a
# job's files with both, so two clicks (or a click and the autopilot) can't
# start the same upload twice.
_publish_lock = publish_run.PUBLISH_LOCK


# The recordings picker lists at most this many days per request (every 30
# days is one more Zoom call).
ZOOM_MAX_LIST_DAYS = 366
# Serialises "is this meeting already a job?" with creating the job, so two
# identical POST /jobs/zoom calls (an n8n retry) can't both create one.
_zoom_submit_lock = threading.Lock()


def _error_response(
    status_code: int, error_code: str, message: str, retryable: bool = False, retry_after_s: int | None = None
) -> JSONResponse:
    """Same top-level shape as the busy answer, with the message in `detail`
    where the other error answers keep theirs."""
    return JSONResponse(
        status_code=status_code,
        headers={"Retry-After": str(retry_after_s)} if retry_after_s else None,
        content={"error_code": error_code, "retryable": retryable, "retry_after_s": retry_after_s,
                 "detail": message},
    )


def _zoom_error(exc: PipelineError) -> JSONResponse:
    """Zoom not set up here -> 400; unknown host/meeting -> 404; Zoom refused
    our credentials or failed -> 502."""
    if isinstance(exc, zoom.ZoomNotConfigured):
        status_code = 400
    elif exc.code == "zoom_not_found":
        status_code = 404
    else:
        status_code = 502
    return _error_response(status_code, exc.code, str(exc), exc.retryable, exc.retry_after_s)


def _busy_response() -> JSONResponse:
    return JSONResponse(
        status_code=503,
        headers={"Retry-After": str(BUSY_RETRY_AFTER_S)},
        content={
            "error_code": "busy",
            "retryable": True,
            "retry_after_s": BUSY_RETRY_AFTER_S,
            "running_job_id": job_queue.running_job_id,
            "queue_depth": job_queue.depth(),
        },
    )


def _over_budget() -> JSONResponse | None:
    """The answer when the AI limit of the day or month is reached: nothing new starts."""
    why = budget.new_work()
    if why is None:
        return None
    wait = max(60, int((datetime.fromisoformat(why["until"]) - datetime.now(UTC)).total_seconds()))
    return _error_response(429, "ai_budget", why["text"], retryable=True, retry_after_s=wait)


def _has_capacity() -> bool:
    max_depth = get_settings().max_queue_depth
    return max_depth <= 0 or job_queue.depth() < max_depth


def _enqueue(job: JobRecord, runner, *args, max_wall_s: float | None = None) -> JSONResponse | JobRecord:
    job_store.create(job)
    try:
        job_queue.submit(job.job_id, partial(runner, job, job_queue.make_updater(job.job_id), *args),
                         max_wall_s=max_wall_s)
    except QueueFull:
        delete_job_files(job_store, job.job_id)
        return _busy_response()
    return job


# ------------------------------------------------------------------ autopilot


def _options_hash(options: JobOptions) -> str:
    # allow_asr is how a job may transcribe, not what it makes: never part of the key;
    # the notes only steer it, so a meeting with other notes is still the same job
    return hashlib.sha256(options.model_dump_json(exclude={"allow_asr", "ai_notes"}).encode()).hexdigest()[:16]


def _safe_get_job(job_id: str) -> JobRecord | None:
    try:
        return job_store.get(job_id)
    except Exception as exc:  # noqa: BLE001 — an unreadable job.json is a missing job here
        logger.warning("can't read job %s: %s", job_id, exc)
        return None


def _is_live(job: JobRecord) -> bool:
    """Running, or done with its files still on the server: a job whose
    result can still be posted. A decide_only job stopped at the picks
    (DECIDED) has none until someone presses Render now."""
    return not job.files_deleted and job.status not in (
        JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.SKIPPED_DESYNC, JobStatus.SKIPPED_EMPTY, JobStatus.DECIDED)


def _job_is_live(job_id: str | None) -> bool:
    job = _safe_get_job(job_id) if job_id else None
    return job is not None and _is_live(job)


def _live_zoom_job(meeting_uuid: str) -> JobRecord | None:
    """The newest live job for this Zoom meeting (whatever its options), else None."""
    found = []
    for job_id in job_store.list_ids():
        job = _safe_get_job(job_id)
        if job is not None and job.zoom_meeting_uuid == meeting_uuid and _is_live(job):
            found.append(job)
    return max(found, key=lambda j: _aware(j.created_at) or datetime.min.replace(tzinfo=UTC), default=None)


def _autopilot_submit(meeting_uuid: str, allow_asr: bool, extra_uuids: list[str] | None = None) -> str | None:
    """Start the autopilot's job for a meeting: its id, or None when busy.
    Raises PipelineError when Zoom can't be asked about it."""
    meeting = zoom.get_client().get_meeting(meeting_uuid)
    choice = zoom.choose_files(meeting)
    options = JobOptions(allow_asr=allow_asr, ai_notes=ai_notes_store.for_meeting(meeting.get("topic"), meeting_uuid))
    with _zoom_submit_lock:
        existing = _live_zoom_job(meeting_uuid)
        if existing is not None:
            return existing.job_id
        if not _has_capacity():
            return None
        info = zoom.meeting_info(meeting, choice)
        job = JobRecord(
            job_id=uuid.uuid4().hex,
            status=JobStatus.QUEUED,
            options=options,
            title=" ".join(info["topic"].split())[:120],
            zoom_meeting_uuid=meeting_uuid,
            zoom_options_hash=_options_hash(options),
            zoom_meeting=info,
            zoom_extra_uuids=list(extra_uuids or []),
        )
        created = _enqueue(job, run_zoom_pipeline,
                           max_wall_s=get_settings().asr_job_max_wall_s if allow_asr else None)
    return created.job_id if isinstance(created, JobRecord) else None


def _retire_job(job_id: str) -> None:
    """Take a job out of the way: cancelled (so it is no longer live), then its
    files go (unless protected, then it just stays cancelled)."""
    job = _safe_get_job(job_id)
    if job is None:
        return
    archive_keep.withdraw(job_id, replaced=True)  # its Shorts must not be used next to the new ones
    job.status = JobStatus.CANCELLED
    job.error = "Replaced by a new edit with the current notes."
    job_store.update(job)
    delete_job_files(job_store, job_id)


def _can_continue(job: JobRecord) -> bool:
    """A failed job whose download is still here can carry on: the transcript,
    the AI's picks and the re-rank are read back from its folder, so what was
    paid for is not paid for again. A source that turned out unusable has to be
    downloaded afresh."""
    if job.files_deleted or job.error_code == "source_unsupported":
        return False
    return bool(job.source_path) and Path(job.source_path).is_file()


def _render_again(job_id: str) -> str:
    """Make a finished job's videos again from what it saved: "started", "busy" or "gone"."""
    with _zoom_submit_lock:
        job = _safe_get_job(job_id)
        if (job is None or job.files_deleted or job.status not in (JobStatus.DONE, JobStatus.FAILED, JobStatus.SKIPPED_EMPTY)
                or not (get_settings().jobs_dir / job_id / "segments.json").is_file()):
            return "gone"
        if job.youtube_busy or not _has_capacity():
            return "busy"
        return "started" if _run_again(job) else "busy"


def _continue_job(job_id: str) -> str:
    """Start a failed job again from what it saved: "started", "busy" or "gone"."""
    with _zoom_submit_lock:
        job = _safe_get_job(job_id)
        if job is None or not _can_continue(job):
            return "gone"
        transcribe = job.options.allow_asr and not job.transcript_path
        wall = get_settings().asr_job_max_wall_s if transcribe else None
        return "started" if _run_again(job, max_wall_s=wall) else "busy"


autopilot_engine = Engine(Hooks(
    worker_busy=job_queue.is_busy,
    submit=_autopilot_submit,
    find_job=_live_zoom_job,
    get_job=_safe_get_job,
    update_job=job_store.update,
    retire_job=_retire_job,
    continue_job=_continue_job,
    can_continue=_can_continue,
    render_again=_render_again,
))
autopilot_loop.set_engine(autopilot_engine)


@app.get("/health")
async def health() -> dict:
    """Liveness/readiness probe for n8n (no auth, no job details beyond ids).
    Takes no lock, so it answers whatever the rest of the app is doing."""
    running, depth = job_queue.glance()
    return {
        **server_health.facts(),
        "status": "ok",
        "version": PIPELINE_VERSION,
        "ffmpeg_version": _ffmpeg_version(),
        "busy": depth > 0,
        "running_job_id": running,
        "queue_depth": depth,
        "auth_enabled": auth_enabled(),
        "autopilot_enabled": autopilot_engine.enabled_now(),
        "uptime_s": round(time.monotonic() - _STARTED_AT, 1),
    }


@app.get("/server/state")
def server_state() -> dict:
    """What GET /health says, in words for the page; what needs a person comes first."""
    return {"lines": server_health.lines()}


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return (WEB_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/app", response_class=HTMLResponse)
async def app_page() -> str:
    return (WEB_DIR / "app.html").read_text(encoding="utf-8")


@app.get("/privacy", response_class=HTMLResponse)
async def privacy() -> str:
    """Public privacy policy (linked from the Google OAuth consent screen)."""
    return (WEB_DIR / "privacy.html").read_text(encoding="utf-8")


@app.get("/styles.css")
async def styles() -> FileResponse:
    return FileResponse(WEB_DIR / "styles.css", media_type="text/css")


def _notes_for_new_job(note: str | None = None, topic: str | None = None, uuid: str | None = None) -> str:
    """The notes a new job is made with: the general note while it is in force,
    the team's and the meeting's, then the note typed in the request, if any."""
    base = ai_notes_store.for_meeting(topic, uuid)
    extra = ai_notes_text(note)
    return (base + "\n" + f"This job: {extra}" if base else f"This job: {extra}") if extra else base


@app.post("/jobs", response_model=JobRecord)
def create_job(
    file: UploadFile,
    transcript: UploadFile | None = None,
    decide_only: bool = Form(False),
    transitions: bool | None = Form(None),
    highlights_target_s: float | None = Form(None),
    shorts_count: int | None = Form(None),
    highlights_criteria: str | None = Form(None),
    shorts_criteria: str | None = Form(None),
    title: str | None = Form(None),
    cut_silence: bool | None = Form(None),
    intro_outro: bool | None = Form(None),
    ai_notes: str | None = Form(None),
):
    """Hidden upload path (ops/regression); production jobs come from Zoom.
    `title` (the meeting name on the title card and in the report) defaults
    to the uploaded file's name.

    A plain `def` on purpose: FastAPI runs it in the threadpool, so copying a
    multi-GB upload into the job folder doesn't stall the event loop (and with
    it /health and every job poll) for the whole copy."""
    try:
        options = JobOptions(
            decide_only=decide_only,
            transitions=transitions,
            highlights_target_s=highlights_target_s,
            shorts_count=shorts_count,
            highlights_criteria=(highlights_criteria or "").strip() or None,
            shorts_criteria=(shorts_criteria or "").strip() or None,
            cut_silence=cut_silence,
            intro_outro=intro_outro,
            ai_notes=_notes_for_new_job(ai_notes),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if (refused := _over_budget()) is not None:
        return refused
    if not _has_capacity():
        return _busy_response()
    job_id = uuid.uuid4().hex
    native_transcript_path = None
    try:
        _, path = store_video(file.filename or "upload.mp4", file.file, job_id=job_id)
        if transcript is not None and transcript.filename:
            native_transcript_path = str(store_transcript(transcript.filename, transcript.file, job_id=job_id))
    except Exception as exc:
        # Any failure here (a bad extension, or an OSError such as a full disk
        # halfway through a multi-GB copy) happens after the job folder was
        # created and before a job.json exists, so nothing else would ever
        # find or delete that half-written folder.
        delete_job_files(job_store, job_id)
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raise

    job = JobRecord(
        job_id=job_id,
        status=JobStatus.QUEUED,
        options=options,
        title=" ".join((title or "").split())[:120] or title_from_filename(file.filename or ""),
        source_path=str(path),
        native_transcript_path=native_transcript_path,
    )
    return _enqueue(job, run_pipeline)


@app.post("/jobs/youtube", response_model=JobRecord)
async def create_youtube_job(body: YoutubeJobRequest):
    url = body.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="url is required")
    if (refused := _over_budget()) is not None:
        return refused
    if not _has_capacity():
        return _busy_response()

    job = JobRecord(job_id=uuid.uuid4().hex, status=JobStatus.QUEUED, options=body.options, source_url=url)
    return _enqueue(job, run_youtube_pipeline, url)


@app.get("/zoom/status")
async def zoom_status() -> dict:
    """Whether Zoom credentials are set (never the credentials themselves)."""
    settings = get_settings()
    return {
        "configured": zoom.is_configured(settings),
        # the dropdown's default account (the rest: GET /zoom/emails)
        "host_email": zoom_emails.default_email() or None,
        "require_native_transcript": settings.require_native_transcript,
    }


@app.get("/zoom/recordings")
def list_zoom_recordings(
    host: str | None = None,
    from_date: str | None = Query(None, alias="from"),
    to_date: str | None = Query(None, alias="to"),
):
    """A host's cloud recordings (default: ZOOM_DEFAULT_EMAIL, the last 30
    days), newest first, with what the picker needs to show, whether each one
    can be processed now and whether it is on YouTube already. A plain `def`:
    Zoom calls are blocking HTTP."""
    host_email = (host or zoom_emails.default_email()).strip()
    if not host_email:
        raise HTTPException(status_code=400, detail="no Zoom account yet: add one on the page, or pass ?host=")
    try:
        end = date.fromisoformat(to_date) if to_date else datetime.now(UTC).date()
        start = date.fromisoformat(from_date) if from_date else end - timedelta(days=29)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="from/to must be dates like 2026-09-01") from exc
    if start > end:
        raise HTTPException(status_code=400, detail="'from' is after 'to'")
    if (end - start).days >= ZOOM_MAX_LIST_DAYS:
        raise HTTPException(status_code=400, detail=f"list at most {ZOOM_MAX_LIST_DAYS} days at a time")
    try:
        meetings = zoom.get_client().list_recordings(host_email, start, end)
    except PipelineError as exc:
        return _zoom_error(exc)
    # what the page needs to colour the Process button: on YouTube already
    # ("posted": the full video; "partly": only shorts), and the autopilot's word
    ledger = get_ledger()
    followed = autopilot_store.read().meetings
    listed = never_post.entries()
    for meeting in meetings:
        meeting["posted"] = ledger.meeting_state(f"zoom:{meeting.get('uuid')}")
        meeting["never_post"] = never_post.match(meeting.get("topic"), meeting.get("meeting_id"), listed) is not None
        m = followed.get(meeting.get("uuid") or "")
        meeting["autopilot"] = _STATE_LABELS.get(m.state, m.state) if m is not None else None
        # why it was skipped or stopped, in full (the page shows it in a small scrolling box)
        meeting["autopilot_reason"] = (m.error if m is not None and m.state in ("skipped", "needs_attention")
                                       else None)
    return {"host_email": host_email, "from": start.isoformat(), "to": end.isoformat(), "meetings": meetings}


def _refuse_never_team(meeting: dict) -> None:
    """Process refuses a meeting whose team the owner set to Never in the Teams
    list. A meeting caught by the never-post list is not refused here (it can be
    processed; only posting refuses it)."""
    from publish import series as team_series

    topic = meeting.get("topic")
    row = team_series.lookup(topic)
    if row and row.tier == "never" and never_post.match(topic, meeting.get("id")) is None:
        raise HTTPException(status_code=403, detail="This team is set to Never post, so it is not processed. "
                                                    "Change the team in the Teams list first.")


@app.post("/jobs/zoom")
def create_zoom_job(body: ZoomJobRequest):
    """Process one Zoom meeting instance. 425 while Zoom is still processing
    the recording or its transcript (retry after `retry_after_s`). The same
    meeting with the same options returns the job that already exists, with
    "deduplicated": true, unless that one failed or was cancelled — so an n8n
    retry never processes a meeting twice. Then the usual 503 when busy.

    A plain `def`: the readiness check is a blocking Zoom call."""
    meeting_uuid = body.meeting_uuid.strip()
    if not meeting_uuid:
        raise HTTPException(status_code=400, detail="meeting_uuid is required")
    try:
        meeting = zoom.get_client().get_meeting(meeting_uuid)
    except PipelineError as exc:
        return _zoom_error(exc)
    _refuse_never_team(meeting)
    choice = zoom.choose_files(meeting)
    readiness = zoom.readiness(meeting, choice)
    # "no_transcript" is only a problem when this server can't transcribe itself
    if readiness != "ready" and not (readiness == "no_transcript" and not get_settings().require_native_transcript):
        exc = zoom.not_ready_error(readiness)
        return _error_response(425 if exc.retryable else 422, exc.code, str(exc), exc.retryable, exc.retry_after_s)

    # the page's Process button: the notes in force now (a request that brings its own keeps them)
    if not body.options.ai_notes:
        body.options = body.options.model_copy(update={
            "ai_notes": ai_notes_store.for_meeting(meeting.get("topic"), meeting_uuid)})
    options_hash = _options_hash(body.options)
    with _zoom_submit_lock:
        existing = _find_zoom_job(meeting_uuid, options_hash) or _autopilot_job(meeting_uuid)
        if existing is not None:
            return _zoom_job_response(existing, deduplicated=True)
        if (refused := _over_budget()) is not None:
            return refused
        if not _has_capacity():
            return _busy_response()
        info = zoom.meeting_info(meeting, choice)
        job = JobRecord(
            job_id=uuid.uuid4().hex,
            status=JobStatus.QUEUED,
            options=body.options,
            title=" ".join(info["topic"].split())[:120],
            zoom_meeting_uuid=meeting_uuid,
            zoom_options_hash=options_hash,
            zoom_meeting=info,
        )
        created = _enqueue(job, run_zoom_pipeline)
    if isinstance(created, JSONResponse):
        return created
    return _zoom_job_response(created, deduplicated=False)


def _find_zoom_job(meeting_uuid: str, options_hash: str) -> JobRecord | None:
    for job_id in job_store.list_ids():
        try:
            job = job_store.get(job_id)
        except Exception as exc:  # noqa: BLE001 — one unreadable job.json must not block new jobs
            logger.warning("skipping unreadable job %s in the Zoom dedupe check: %s", job_id, exc)
            continue
        if (job is not None and job.zoom_meeting_uuid == meeting_uuid and job.zoom_options_hash == options_hash
                and job.status not in (JobStatus.FAILED, JobStatus.CANCELLED)):
            return job
    return None


def _autopilot_job(meeting_uuid: str) -> JobRecord | None:
    """The job the autopilot runs or posts for this meeting: pressing Process
    shows that one instead of cutting the meeting a second time."""
    m = autopilot_store.read().meetings.get(meeting_uuid)
    if m is None or m.state not in ("processing", "posting") or not m.job_id:
        return None
    job = _safe_get_job(m.job_id)
    return job if job is not None and _is_live(job) else None


def _zoom_job_response(job: JobRecord, deduplicated: bool) -> JSONResponse:
    return JSONResponse(content={**job.model_dump(mode="json"), "deduplicated": deduplicated})


# ------------------------------------------------------------------ the email list


class EmailRequest(BaseModel):
    email: str = Field(max_length=254)


class EmailAutopilotRequest(BaseModel):
    email: str = Field(max_length=254)
    enabled: bool


@app.get("/zoom/emails")
def get_zoom_emails() -> dict:
    """The Zoom accounts in the dropdown (the default first) and which the
    autopilot watches."""
    return {"emails": zoom_emails.list_emails()}


@app.post("/zoom/emails")
def add_zoom_email(body: EmailRequest, request: Request) -> dict:
    try:
        emails = zoom_emails.add_email(body.email)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    changes.log(changes.who(request), "account", f"Zoom account added: {body.email}", private=True)
    return {"emails": emails}


@app.post("/zoom/emails/remove")
def remove_zoom_email(body: EmailRequest, request: Request) -> dict:
    try:
        emails = zoom_emails.remove_email(body.email)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="That email isn't in the list.") from exc
    changes.log(changes.who(request), "account", f"Zoom account removed: {body.email}", private=True)
    return {"emails": emails}


@app.post("/zoom/emails/autopilot")
def set_zoom_email_autopilot(body: EmailAutopilotRequest, request: Request) -> dict:
    try:
        emails = zoom_emails.set_autopilot(body.email, body.enabled)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="That email isn't in the list.") from exc
    changes.log(changes.who(request), "account",
                f"The autopilot {'watches' if body.enabled else 'no longer watches'} {body.email}", private=True)
    return {"emails": emails}


# ------------------------------------------------------------------ Zoom's webhook


@app.post("/zoom/webhook")
async def zoom_webhook_event(request: Request):
    """Zoom says a recording or its transcript is ready (public: Zoom has no
    key; the signature is checked instead, see autopilot/webhook.py). It only
    wakes the autopilot; the answer goes back at once."""
    # read at most MAX_BODY, whatever Content-Length says (or a chunked body
    # without one): the route is public, so nobody may make it buffer gigabytes
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > zoom_webhook.MAX_BODY:
            return JSONResponse(status_code=413, content={"detail": "too large"})
    body = bytes(body)
    try:
        event = zoom_webhook.verify(body, request.headers.get("x-zm-signature"),
                                    request.headers.get("x-zm-request-timestamp"))
    except zoom_webhook.WebhookRefused as exc:
        logger.warning("Zoom webhook refused: %s", exc)
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})
    if event.get("event") == "endpoint.url_validation":
        return zoom_webhook.url_validation(event)
    meeting_uuid = zoom_webhook.recording_uuid(event)
    if meeting_uuid is not None:
        # it waits for the autopilot's store: never on the event loop
        await run_in_threadpool(autopilot_engine.nudge, meeting_uuid)
        autopilot_loop.wake()
    return {"ok": True}


# ------------------------------------------------------------------ the autopilot panel

_STATE_LABELS = {
    "waiting_recording": "Zoom is making the video",
    "waiting_transcript": "waiting for Zoom's transcript",
    "ready": "ready, waiting for the server",
    "processing": "processing",
    "posting": "posting to YouTube",
    "posted": "posted",
    "needs_attention": "needs attention",
    "skipped": "skipped",
}
_STATE_ORDER = ["needs_attention", "posting", "processing", "ready", "waiting_transcript", "waiting_recording",
                "posted", "skipped"]


class MeetingActionRequest(BaseModel):
    uuid: str = Field(max_length=200)


class ResolveRequest(BaseModel):
    key: str = Field(max_length=500)
    on_youtube: bool
    url: str = Field(default="", max_length=500)


class NeverPostRequest(BaseModel):
    entries: list[str] = Field(max_length=never_post.MAX_ENTRIES)
    # the owner's own entries (never_post.CORE_GROUPS) a person takes off, typed out by them
    typed: list[str] = Field(default_factory=list, max_length=100)


def _open_problems() -> list[dict]:
    """What went wrong and has not been put right: {kind, text, since, url}, in
    plain words for the page. Never raises: one source that can't be read must
    not hide the others."""
    from publish import pullback

    def taken_back():
        for p in pullback.open_problems():
            what = "was left as it is" if p.get("too_old") else "could not be made private yet"
            yield {"kind": "must_be_private", "since": p.get("since"), "url": p.get("url"),
                   "text": f'"{p.get("meeting")}" must not be on the channel ({p.get("why")}), and its video '
                           f'{what}: {p.get("reason")}'}

    def unreadable():
        count = len(autopilot_store.set_aside())
        if count:
            yield {"kind": "unreadable_meetings", "since": None, "url": None,
                   "text": f"{count} meeting(s) of the autopilot's list could not be read. They were set aside "
                           "(state/autopilot.damaged.json) and are left alone; everything else carries on."}

    def refused_events():
        parked = buddy_runtime.parked_events()
        if parked:
            yield {"kind": "refused_events", "since": parked[0]["since"], "url": None,
                   "text": f"The hub refused {len(parked)} message(s) of the Editor; they are kept and offered again "
                           f"when the Editor joins the hub anew. The first reason: {parked[0]['reason']}"}

    def waiting_events():
        late = buddy_runtime.late_events()
        if late or buddy_runtime.stopped():
            yield {"kind": "waiting_events", "since": late[0]["since"] if late else None, "url": None,
                   "text": (f"{len(late)} message(s) of the Editor to the other buddies wait to be sent. " if late else "")
                   + ("The part of the Editor that sends them has stopped: restart the Editor." if buddy_runtime.stopped()
                      else "The Command Center does not take them at the moment; the Editor keeps trying.")}

    def ai_budget():
        why = budget.new_work()
        if why:
            yield {"kind": "ai_budget", "since": None, "url": None, "text": why["text"]}

    def not_carried_over():
        why = carry_over.problem()
        if why:
            # the page puts "The list is complete" beside the first kind
            yield {"kind": "not_carried_over" if carry_over.waiting() else "no_zoom_accounts", "since": None, "url": None, "text": why}

    found = []
    for source in (not_carried_over, taken_back, unreadable, refused_events, waiting_events, ai_budget):
        try:
            found.extend(source())
        except Exception:
            logger.exception("open problems: %s could not be read", source.__name__)
    return found


@app.get("/autopilot")
def get_autopilot() -> dict:
    """The autopilot's switch, its last and next look at Zoom, and the
    meetings it follows (what needs a person first, then what's under way,
    then the latest finished ones)."""
    settings = get_settings()
    state = autopilot_store.read()
    last = parse_stamp(state.last_check_at)
    meetings = sorted(state.meetings.values(), key=lambda m: m.start_time or "", reverse=True)
    meetings.sort(key=lambda m: _STATE_ORDER.index(m.state))
    open_rows = [m for m in meetings if m.state not in ("posted", "skipped")]
    done_rows = [m for m in meetings if m.state in ("posted", "skipped")][:20]
    listed = never_post.entries()
    series_labels = _series_labels(open_rows + done_rows)
    from publish import pullback
    from publish import settings as publishing

    cfg = publishing.current()
    no_shorts = archive_keep.no_short_reasons([f"zoom:{m.uuid}" for m in open_rows + done_rows])
    return {
        "enabled": state.enabled,
        "paused": state.paused,
        "privacy": cfg.autopilot_privacy,
        "wait_hours": cfg.autopilot_transcript_wait_hours,
        "check_minutes": cfg.autopilot_check_minutes,
        "start_after": state.start_after,
        "watching": zoom_emails.autopilot_emails(),
        "webhook": bool(settings.zoom_webhook_secret_token),
        "busy": job_queue.is_busy(),
        "last_check_at": state.last_check_at,
        "last_check_error": state.last_check_error,
        "next_check_at": (last + timedelta(minutes=cfg.autopilot_check_minutes)).isoformat()
        if last else None,
        "schedule": [s.model_dump() for s in state.schedule if not s.checked][:5],
        "schedule_error": state.schedule_error,
        "never_post": listed,
        # entries of it that only a person can take off, by typing them (never_post.CORE_GROUPS)
        "never_post_core": never_post.core_entries(),
        "problems": _open_problems(),
        # what the app itself made private (publish/pullback.py), and how far back it goes (0 = no limit)
        "taken_down": pullback.taken_down(),
        "pull_back_days": cfg.pull_back_days,
        "meetings": [
            {**m.model_dump(), "label": _STATE_LABELS.get(m.state, m.state),
             "job_exists": bool(m.job_id and _safe_get_job(m.job_id)),
             # the page offers no "Post it after all" for these
             "never_post": never_post.match(m.topic, m.meeting_id, listed) is not None,
             # the team it belongs to (what the Teams buttons act on)
             "series_key": m.series_key, "series_label": series_labels.get(m.uuid, ""),
             "series_hold": bool(m.series_hold),
             # why it has no Short, in one sentence
             "no_short": no_shorts.get(f"zoom:{m.uuid}"),
             # "Edit again" is offered while nothing of it is on YouTube
             "can_edit_again": m.state in ("ready", "needs_attention", "posting", "posted") and bool(m.job_id)
             and not already_on_youtube(f"zoom:{m.uuid}"),
             "waiting_for_notes": bool(m.state == "ready" and m.notes_hold_until
                                       and parse_stamp(m.notes_hold_until) > datetime.now(UTC))}
            for m in open_rows + done_rows
        ],
    }


@app.get("/autopilot/history")
def get_autopilot_history(q: str = "", state: str = Query("", pattern="^(posted|skipped)?$"),
                          skip: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)) -> dict:
    """Every meeting that was posted or skipped, newest first, however old, with
    the reason it was skipped and its links. `q`: words to look for in its
    name, its team, its day or the reason; all of them must be there."""
    from publish import series as team_series

    ledger = get_ledger()
    words = q.casefold().split()
    teams: dict[str, str] = {}

    def team_of(m) -> str:
        key = m.series_key or team_series.series_key(m.topic)
        if key not in teams:
            row = team_series.lookup_key(key) if key else None
            teams[key] = row.label if row else ""
        return teams[key]

    found = []
    for m in autopilot_store.finished():
        text = " ".join((m.topic, team_of(m), (m.start_time or "")[:10], m.error or "")).casefold()
        if (not state or m.state == state) and all(word in text for word in words):
            found.append(m)
    shown = found[skip: skip + limit]
    no_shorts = archive_keep.no_short_reasons([f"zoom:{m.uuid}" for m in shown])
    page = [{"uuid": m.uuid, "topic": m.topic, "team": team_of(m), "no_short": no_shorts.get(f"zoom:{m.uuid}"), "start_time": m.start_time, "state": m.state,
             "label": _STATE_LABELS.get(m.state, m.state), "reason": m.error, "posted_at": m.posted_at,
             "videos": [{"kind": u.kind, "index": u.index, "title": u.title, "url": u.url}
                        for u in ledger.for_source(f"zoom:{m.uuid}") if u.state == "published" and u.url]}
            for m in shown]
    return {"meetings": page, "total": len(found), "next": skip + limit if len(found) > skip + limit else None}


@app.post("/autopilot/never-post")
def set_never_post(body: NeverPostRequest, request: Request) -> dict:
    """The side panel's never-post list: words from a meeting's title, or Zoom
    meeting IDs. Applied at the autopilot's next step, also while it is paused.

    The owner's own groups (operations, project management, legal, HR, 1-to-1)
    stay on it: only a person on the page can take one of their entries off, by
    typing it out. Any other program is refused, whatever it sends."""
    try:
        changes.set_never_post(body.entries, changes.who(request), typed=body.typed if changes.from_our_page(request) else ())
    except never_post.CoreEntry as exc:
        return JSONResponse(status_code=409, content={
            "error_code": "core_entries", "detail": str(exc), "entries": exc.entries})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return get_autopilot()


@app.post("/autopilot/never-post/complete")
def never_post_is_complete(request: Request) -> dict:
    """After an update that could not take over the Zoom IDs (autopilot/carry_over.py): a
    person on the page says that the list is complete, and the autopilot goes on."""
    if not changes.from_our_page(request):
        raise HTTPException(status_code=403, detail="Only a person on the page can say that the list is complete.")
    carry_over.confirm()
    changes.log(changes.who(request), "never_post", "Said that the never-post list is complete", private=True)
    autopilot_loop.wake()
    return get_autopilot()


# --- the side panel's "Channel check" (publish/channel_check.py) -------------
_channel_check_lock = threading.Lock()  # one scan at a time, by hand or daily
_channel_check_tried = 0.0  # when the daily run last tried (monotonic), so a failure waits a day too


def _run_channel_check() -> dict:
    from publish import channel_check

    with _channel_check_lock:
        return channel_check.check_channel()


def _channel_check_error(exc: Exception) -> str:
    """The scan only reads the channel, so its errors are not worded as upload
    errors (youtube.friendly_error says "Upload failed")."""
    text = str(exc)
    if "quotaExceeded" in text or "uploadLimitExceeded" in text:
        return "Couldn't read the channel: YouTube's daily limit is reached. Try again tomorrow."
    if "invalid_grant" in text:
        return "The YouTube connection expired or was revoked. Reconnect the channel and check again."
    reason = " ".join(text.split())[:200] or type(exc).__name__
    return f"Couldn't read the channel: {reason}. Try again later."


@app.post("/channel/check")
def run_channel_check() -> dict:
    """Scan the channel now: never-post meetings that are public or scheduled,
    and videos the app didn't upload."""
    try:
        return _run_channel_check()
    except publish.YoutubeNotConnectedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("channel check failed")
        raise HTTPException(status_code=502, detail=_channel_check_error(exc)) from exc


@app.get("/channel/check")
def get_channel_check() -> dict:
    """The last saved scan, or {"checked_at": null}."""
    from publish import channel_check

    return channel_check.last_result()


def _daily_channel_check() -> None:
    """Called from the retention loop: scans in its own thread at most once a
    day while YouTube is connected. Never raises and never holds the loop."""
    global _channel_check_tried
    try:
        from publish import channel_check

        if time.monotonic() - _channel_check_tried < 24 * 3600 and _channel_check_tried:
            return
        if not youtube.youtube_status().get("connected"):
            return
        last = parse_stamp(channel_check.last_result().get("checked_at"))
        if last is not None and datetime.now(UTC) - last < timedelta(hours=24):
            return
        _channel_check_tried = time.monotonic()

        def work() -> None:
            try:
                _run_channel_check()
            except Exception:
                logger.exception("daily channel check failed")

        threading.Thread(target=work, name="channel-check", daemon=True).start()
    except Exception:
        logger.exception("daily channel check could not start")


_views_pull_lock = threading.Lock()
_views_pull_tried = 0.0  # when the daily views pull last started (monotonic)


def _daily_views_pull(sync: bool = False) -> None:
    """Called from the retention loop: pulls the views numbers in its own
    thread at most once a day, only when the choice is on and YouTube is
    connected. A failed pull is stored in the pulls table and waits for the
    next day (never retried in a loop). Never raises."""
    global _views_pull_tried
    try:
        from analytics import db as views_db
        from analytics import pull as views_pull
        from publish import settings as publishing_settings

        connected = bool(youtube.youtube_status().get("connected"))
        views_pull.purge_if_stale(connected)  # the 30-day purge runs even when the pull is off
        if not publishing_settings.current().views_pull:
            return
        if not connected:
            return
        if _views_pull_tried and time.monotonic() - _views_pull_tried < 24 * 3600:
            return
        last = views_db.last_pull()
        stamp = parse_stamp(last["at"]) if last else None
        if stamp is not None and datetime.now(UTC) - stamp < timedelta(hours=20):
            return
        if not _views_pull_lock.acquire(blocking=False):
            return
        _views_pull_tried = time.monotonic()

        def work() -> None:
            try:
                views_pull.pull_stats()
            except Exception:
                logger.exception("daily views pull failed")
            finally:
                _views_pull_lock.release()

        if sync:
            work()
        else:
            threading.Thread(target=work, name="views-pull", daemon=True).start()
    except Exception:
        logger.exception("daily views pull could not start")


# --- the side panel's "Views" report (analytics/report.py) -------------------
VIEWS_PULL_MIN_GAP = timedelta(minutes=10)


@app.get("/views")
def get_views(days: int = 30, by: str = "video") -> dict:
    """Views per video, format or team over the last `days` days (raw sums)."""
    from analytics import report as views_report
    from analytics import yta as views_yta

    try:
        data = views_report.report(days, by)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    data["watch_status"] = views_yta.last_status()
    return data


@app.get("/views/missing")
def get_views_missing() -> dict:
    """Which of YouTube's numbers are missing, and why (analytics/missing.py)."""
    from analytics import missing

    return missing.overview()


@app.get("/tests")
def get_tests() -> dict:
    """The tests of settings (publish/experiments.py), the newest first. They are stopped with the
    console's action `stop_test`."""
    from publish import experiments

    return {"tests": experiments.views()}


@app.get("/views/suggestions")
def get_views_suggestions() -> dict:
    """What does best (analytics/suggest.py). {} (still 200) when the
    'Rankings and suggestions' setting is off. Read-only: changes nothing."""
    from analytics import suggest as views_suggest

    try:
        return views_suggest.suggestions()
    except Exception:
        logger.exception("views suggestions failed")
        return {}


def views_pull_refused() -> tuple[int, str] | None:
    """Why the numbers can't be pulled now: (status, reason), or None."""
    from analytics import db as views_db

    if not youtube.youtube_status().get("connected"):
        return 400, "Connect YouTube first."
    last = views_db.last_pull()
    stamp = parse_stamp(last["at"]) if last else None
    if stamp is not None and datetime.now(UTC) - stamp < VIEWS_PULL_MIN_GAP:
        return 429, "The numbers were pulled a few minutes ago. Try again later."
    return (409, "A pull is already running.") if _views_pull_lock.locked() else None


def pull_views() -> dict | None:
    """Pull the numbers now; None when another pull runs."""
    from analytics import pull as views_pull

    if not _views_pull_lock.acquire(blocking=False):
        return None
    try:
        return views_pull.pull_stats()
    finally:
        _views_pull_lock.release()


@app.post("/views/pull")
def post_views_pull() -> dict:
    """Pull the numbers now. Refused when a pull ran under 10 minutes ago."""
    if refused := views_pull_refused():
        raise HTTPException(status_code=refused[0], detail=refused[1])
    found = pull_views()
    if found is None:
        raise HTTPException(status_code=409, detail="A pull is already running.")
    return found


# --- the settings (core/registry.py says what each one is, publish/settings.py keeps them) ---


@app.get("/publishing/settings")
def get_publishing_settings() -> dict:
    """Every setting as it is now, and the recommended values."""
    from publish import settings as publishing_settings

    return {"settings": publishing_settings.as_dict(),
            "defaults": publishing_settings.as_dict(publishing_settings.defaults()),
            "warning": publishing_settings.capacity_warning()}


@app.get("/settings/registry")
def get_settings_registry() -> dict:
    """Every setting with its name, help, limits, choices, value and last change, in the order
    of the page. The page is drawn from this."""
    from core.registry import GROUPS
    from publish import settings as publishing_settings
    from reel.space import VIEWS

    found = publishing_settings.views()
    return {"groups": GROUPS, "settings": found, "warning": publishing_settings.capacity_warning(),
            "to_decide": sum(s["owner_choice"] and not s["chosen"] for s in found),
            "reel_views": [{"value": value, "label": label} for value, label in VIEWS]}


@app.get("/preview/reel-look")
def preview_reel_look(view: str = "all") -> Response:
    """One picture of a sample reel in the look that is set now, with the part shaded that the apps cover
    (`view`: one of `reel_views` of /settings/registry)."""
    from publish import settings as publishing_settings

    try:
        from reel import preview

        picture = preview.picture(publishing_settings.looks().shorts, view)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="There is no such view.") from exc
    except ImportError as exc:  # a computer without the drawing library
        raise HTTPException(status_code=503, detail="The picture can't be drawn on this computer.") from exc
    return Response(picture, media_type="image/png", headers={"Cache-Control": "private, no-cache"})


_PUBLISHING_BODY = Body(...)
_CONSOLE_BODY = Body(default_factory=dict)


def _ask_first(more: list[str], says: str) -> JSONResponse:
    return JSONResponse(status_code=409, content={
        "error_code": "needs_yes", "needs_yes": more, "detail": f"{says}: " + "; ".join(more) + ". Nothing was saved yet."})


def _refused(exc: ValueError) -> JSONResponse:
    """400 in plain words; `key` is the setting it is about, when it is about one."""
    key = getattr(exc, "key", None)
    return JSONResponse(status_code=400, content={"detail": str(exc)} | ({"key": key} if key else {}))


def _saved_settings() -> dict:
    from publish import settings as publishing_settings

    return {"settings": publishing_settings.as_dict(), "warning": publishing_settings.capacity_warning()}


@app.post("/publishing/settings")
def set_publishing_settings(request: Request, sent: dict = _PUBLISHING_BODY, confirmed: bool = False):
    """Saves these settings whatever they are now (for scripts; the page uses PATCH). A refused
    value answers 400 in plain words and nothing is saved. Raising an AI limit or switching it
    off needs a yes: without ?confirmed=true it answers 409 with what it would change."""
    from publish import settings as publishing_settings

    try:
        more = budget.loosened(publishing_settings.current(), publishing_settings.checked(sent))
        if more and not confirmed:
            return _ask_first(more, "The AI may then cost more")
        publishing_settings.save(sent, changes.who(request))
    except ValueError as exc:
        return _refused(exc)
    after_settings(sent)
    return _saved_settings()


class SettingsPatch(BaseModel):
    """`changes`: only what the person changed; `expected`: the value each of them had on the
    page. When one is no longer true, somebody else changed it and nothing is saved."""

    changes: dict
    expected: dict = Field(default_factory=dict)


@app.patch("/publishing/settings")
def change_publishing_settings(body: SettingsPatch, request: Request, confirmed: bool = False):
    """Saves only what was changed. 409 `changed_meanwhile` when one of them was changed since
    the page was loaded (with who and when, and the settings as they are); 409 `needs_yes` for
    a change that makes something public or may cost more, until ?confirmed=true."""
    from publish import settings as publishing_settings

    try:
        publishing_settings.refuse_stale(body.changes, body.expected)
        more = publishing_settings.needs_yes(body.changes)
        if more and not confirmed:
            return _ask_first(more, "This asks for your yes")
        publishing_settings.save(body.changes, changes.who(request), expected=body.expected)
    except publishing_settings.Stale as exc:
        return JSONResponse(status_code=409, content={
            "error_code": "changed_meanwhile", "detail": str(exc), "keys": exc.keys, **_saved_settings()})
    except ValueError as exc:
        return _refused(exc)
    after_settings(body.changes)
    return _saved_settings()


class KeepRequest(BaseModel):
    keys: list[str] = Field(max_length=200)


@app.post("/settings/keep")
def keep_settings(body: KeepRequest, request: Request) -> dict:
    """"Keep this": the owner looked at these choices and leaves them as they are."""
    from publish import settings as publishing_settings

    try:
        publishing_settings.keep(body.keys, changes.who(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return get_settings_registry()


def after_settings(changed: dict) -> None:
    """What has to happen at once when these were changed."""
    if "job_retention_hours" in changed:
        sweep_old_jobs()
    if any(name.startswith("autopilot_") or name in ("series_mode", "pull_back_days") for name in changed):
        autopilot_loop.wake()


def _log(request: Request, kind: str, text: str, key: str = "") -> None:
    changes.log(changes.who(request), kind, text, key=key, private=True)


@app.get("/audit")
def get_changes(limit: int = Query(30, ge=1, le=100), before: str | None = Query(None, max_length=64),
                q: str = Query("", max_length=200)) -> dict:
    """What people and other programs changed, the newest first."""
    return changes.listing(limit, before, q)


@app.post("/audit/{entry_id}/undo")
def undo_change(entry_id: str, request: Request, confirmed: bool = False):
    """Put back exactly what one change did; 409 with the reason when that can't be done, and 409
    `needs_yes` with what would be true then when it makes something public or may cost more,
    until ?confirmed=true."""
    try:
        text, risk = changes.undo_says(entry_id)
        if risk > 1 and not confirmed:
            return _ask_first([text], "This asks for your yes")
        said = changes.undo(entry_id, changes.who(request))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="There is no such change.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    autopilot_loop.wake()
    return {"detail": said}


_KIND_LABELS = {"full": "Full video", "short": "Short", "topic": "Topic cut"}


@app.get("/publishing/schedule")
def get_release_plan() -> dict:
    """The release plan: the videos booked to go public, soonest first, with
    the time in UTC and in the team's time zone (publish/schedule.py)."""
    from publish import repack, schedule

    return {"pull_forward": repack.last_round(), "upcoming": [
        {"key": b.key, "kind": b.kind, "kind_label": _KIND_LABELS.get(b.kind, b.kind), "source": b.source,
         "notify": b.notify,
         "at": b.at.astimezone(UTC).isoformat(timespec="seconds"), "at_team": schedule.team_time_text(b.at),
         "meeting": b.meeting or _meeting_name_for(b.source)}
        for b in schedule.upcoming()
    ]}


@app.get("/publishing/quota")
def get_youtube_quota() -> dict:
    """Today's YouTube quota as the app counts it (publish/quota.py): units
    used, what is left, the reserve kept for uploads, and when it resets."""
    from publish import quota

    return {**quota.today(), "remaining": quota.remaining()}


@app.get("/publishing/extras")
def get_follow_ups() -> dict:
    """Thumbnails, caption tracks and playlist adds that run after an upload,
    one plain line per video (publish/extras.py)."""
    from publish import extras, playlists

    return {"videos": extras.tasks_for_page(), "playlist_backfill": playlists.backfill_status()}


@app.post("/publishing/extras/{task_id}/retry")
def retry_follow_up(task_id: str) -> dict:
    """Puts a skipped or given-up follow-up back in the queue, due now."""
    from publish import extras

    if not extras.retry(task_id):
        raise HTTPException(status_code=404, detail="No such follow-up")
    return {"ok": True}


def _meeting_name_for(source: str) -> str:
    """The meeting's name for a booking, from the posted list or the ledger."""
    for upload in get_ledger().for_source(source):
        if upload.meeting:
            return upload.meeting
    return ""


@app.post("/autopilot/on")
def turn_autopilot_on(request: Request) -> dict:
    """The side panel's switch: from now on new meetings of the ticked
    accounts are processed and posted publicly."""
    changes.set_enabled(True, changes.who(request))
    return get_autopilot()


@app.post("/autopilot/off")
def turn_autopilot_off(request: Request) -> dict:
    """Stops starting anything; what is under way finishes. Switched on
    again, it starts from that day."""
    changes.set_enabled(False, changes.who(request))
    return get_autopilot()


@app.post("/autopilot/pause")
def pause_autopilot(request: Request) -> dict:
    changes.set_paused(True, changes.who(request))
    return get_autopilot()


@app.post("/autopilot/resume")
def resume_autopilot(request: Request) -> dict:
    changes.set_paused(False, changes.who(request))
    return get_autopilot()


@app.post("/autopilot/meetings/retry")
def retry_autopilot_meeting(body: MeetingActionRequest, request: Request) -> dict:
    try:
        changes.retry_meeting(body.uuid, changes.who(request))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="The autopilot doesn't follow that meeting.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return get_autopilot()


@app.post("/autopilot/meetings/skip")
def skip_autopilot_meeting(body: MeetingActionRequest, request: Request) -> dict:
    try:
        changes.skip_meeting(body.uuid, changes.who(request))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="The autopilot doesn't follow that meeting.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return get_autopilot()


# ------------------------------------------------------------------ notes for the AI


class GeneralNoteRequest(BaseModel):
    text: str = Field(max_length=ai_notes_store.ai_notes.MAX_CHARS * 2)
    days: int | None = None


class TeamNoteRequest(BaseModel):
    key: str = Field(max_length=200)
    text: str = Field(max_length=ai_notes_store.ai_notes.MAX_CHARS * 2)


class MeetingNoteRequest(BaseModel):
    uuid: str = Field(max_length=200)
    text: str = Field(max_length=ai_notes_store.ai_notes.MAX_CHARS * 2)


@app.get("/ai-notes")
def get_ai_notes() -> dict:
    """The general note (text, until when, active or expired) and the hold."""
    from publish import settings as publishing

    return {"general": ai_notes_store.general(), "max_chars": ai_notes_store.ai_notes.MAX_CHARS,
            "hold_hours": publishing.current().notes_hold_hours,
            "buddy_notes": ai_notes_store.buddy_list()}


@app.post("/ai-notes/general")
def save_general_note(body: GeneralNoteRequest, request: Request) -> dict:
    """Save the general note for `days` days (1 to 100); an empty text clears it.
    Never starts anything."""
    try:
        return {"general": changes.set_general_note(body.text, body.days, changes.who(request))}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ai-notes/team")
def save_team_note(body: TeamNoteRequest, request: Request) -> dict:
    try:
        return {"key": body.key, "text": changes.set_team_note(body.key, body.text, changes.who(request))}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="There is no such team in the list.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/ai-notes/meeting")
def save_meeting_note(body: MeetingNoteRequest, request: Request) -> dict:
    try:
        return {"uuid": body.uuid, "text": changes.set_meeting_note(body.uuid, body.text, changes.who(request))}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="The autopilot doesn't follow that meeting.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/ai-notes/buddy/{note_id}")
def delete_buddy_note(note_id: str, request: Request) -> dict:
    """Remove a note another buddy left."""
    if not changes.delete_buddy_note(note_id, changes.who(request)):
        raise HTTPException(status_code=404, detail="There is no such note.")
    return {"buddy_notes": ai_notes_store.buddy_list()}


# ------------------------------------------------------------------ the owner's rating of the reels


class RatingRequest(BaseModel):
    """"good", "bad" with a reason, or null to take it back."""

    rating: Literal["good", "bad"] | None = None
    reason: str | None = Field(default=None, max_length=40)


@app.get("/reels/ratings")
def get_reel_ratings(job_id: str | None = None) -> dict:
    """The newest reels (or those of one job) with what the owner said of them, and how often the second opinion agreed."""
    return reel_ratings.overview(job_id)


@app.get("/reels/{reel_id}/text")
def get_reel_text(reel_id: str) -> dict:
    """One reel as it is, with the numbered sentences around it: what "Change this reel" starts from."""
    try:
        return reel_fix.read(reel_id)
    except reel_fix.CantFix as exc:
        raise HTTPException(status_code=404 if str(exc) == reel_fix.NO_SUCH else 409, detail=str(exc)) from exc


@app.get("/reels/fix/{fix_id}")
def get_reel_fix(fix_id: str) -> dict:
    """How far a reel is that is being made again (the id comes from the console's `fix_reel`)."""
    found = reel_fix_state(fix_id)
    if found is None:
        raise HTTPException(status_code=404, detail="That is not known any more. How it ended stands under What changed.")
    return found


@app.get("/preview/reel/{reel_id}")
def preview_reel(reel_id: str) -> FileResponse:
    """The reel to look at, in parts as a player asks for them; the Command Center shows it beside a question.
    Behind the page's login like every other file, and never one of a private meeting."""
    path = buddy_console.preview_file(reel_id)
    if path is None:
        raise HTTPException(status_code=404, detail="There is no such reel here.")
    return FileResponse(path, media_type="video/mp4", content_disposition_type="inline", headers={"Cache-Control": "private, no-cache"})


@app.post("/reels/{reel_id}/rating")
def rate_reel(reel_id: str, body: RatingRequest, request: Request, one_job: bool = False) -> dict:
    try:
        reel_ratings.rate(reel_id, body.rating, body.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="There is no such reel.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    said = {"good": "Called a reel good", "bad": "Called a reel not good"}.get(body.rating, "Took the rating of a reel back")
    changes.log(changes.who(request), "rating", said, key=reel_id, private=True)
    return reel_ratings.overview(reel_id.split(":")[0] if one_job else None)


# ------------------------------------------------------------------ the console and the chat, on our own page


def _person(request: Request) -> str:
    return f"user:{changes.who(request).name or 'owner'}"


def _console_answer(request: Request, work: Callable[[], dict]):
    """Only for the page itself: another program comes through the platform's door (buddy/routes.py), where a
    signed token says which person is behind it."""
    if not changes.from_our_page(request):
        return JSONResponse(status_code=403, content={"error_code": "ACCESS_DENIED", "detail": "This is only for the Editor's own page."})
    try:
        return work()
    except BuddyError as exc:
        return JSONResponse(status_code=exc.status, content={"error_code": exc.code, "detail": exc.message})


@app.get("/overview")
def get_overview() -> dict:
    """The strip at the top of the page: how things stand, what waits for a person, and what goes out next."""
    return {**buddy_console.overview(), "inbox_count": len(buddy_console.inbox()), "next_out": buddy_console.next_out()}


@app.post("/console/{tool}")
def use_console(tool: str, request: Request, given: dict = _CONSOLE_BODY):
    """The console of the Command Center for our own page: the same tools, the same rules, the same two steps
    (`preview`, then the yes with its token). `tool`: overview, settings, set_setting, actions, run, inbox, activity, numbers."""
    from buddy.kit.console import Who as Person

    who = Person(_person(request), "page", request.headers.get("x-request-id") or uuid.uuid4().hex)
    return _console_answer(request, lambda: buddy_console.console().call(f"console_{tool}", given, who))


class ChatRequest(BaseModel):
    message: str = Field(max_length=5000)


class ChatClick(BaseModel):
    card: str = Field(max_length=64)
    choice: Literal["yes", "no", "undo"]


PAGE_CHAT = "page"  # one conversation a person on the page


@app.get("/chat")
def get_chat(request: Request) -> dict:
    """The last messages of this person, and the questions that still wait for a yes."""
    from publish import settings as publishing

    return {"enabled": publishing.current().chat_enabled, **buddy_chat.history(_person(request), PAGE_CHAT)}


@app.post("/chat")
def post_chat(body: ChatRequest, request: Request):
    return _console_answer(request, lambda: buddy_chat.chat().say(
        body.message, person=_person(request), chat=PAGE_CHAT, request_id=request.headers.get("x-request-id") or uuid.uuid4().hex).as_dict())


@app.post("/chat/click")
def click_chat(body: ChatClick, request: Request):
    """A button of a question or of something that was done: yes, no or undo."""
    return _console_answer(request, lambda: buddy_chat.chat().click(
        body.card, body.choice, person=_person(request), chat=PAGE_CHAT,
        request_id=request.headers.get("x-request-id") or uuid.uuid4().hex).as_dict())


# ------------------------------------------------------------------ names and terms


class GlossaryRequest(BaseModel):
    heard: str = Field(max_length=glossary.MAX_HEARD * 2)
    write: str = Field(max_length=glossary.MAX_WRITE * 2)
    team: str | None = Field(default=None, max_length=200)
    id: str | None = Field(default=None, max_length=64)


class GlossaryWordRequest(BaseModel):
    word: str = Field(max_length=200)


@app.get("/glossary")
def get_glossary() -> dict:
    """The names and terms the transcripts are corrected with, and the words that
    look like names and are not settled yet."""
    from publish import series

    teams = {row.key: row.label for row in series.rows()}
    return {"entries": [{**e, "team_label": teams.get(e["team"] or "", e["team"])} for e in glossary.entries()],
            "offers": glossary.offers(), "teams": [{"key": k, "label": label} for k, label in sorted(teams.items())]}


@app.post("/glossary")
def save_glossary_entry(body: GlossaryRequest, request: Request) -> dict:
    """Add an entry, or change the one with `id`. Counts from the next meeting on."""
    try:
        glossary.save(body.heard, body.write, body.team or None, body.id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="There is no such entry or team.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    changes.log(changes.who(request), "glossary", f'Names and terms: "{body.heard}" is written "{body.write}"', private=True)
    return get_glossary()


@app.delete("/glossary/{entry_id}")
def delete_glossary_entry(entry_id: str, request: Request) -> dict:
    gone = next((e for e in glossary.entries() if e["id"] == entry_id), None)
    if not glossary.remove(entry_id):
        raise HTTPException(status_code=404, detail="There is no such entry.")
    changes.log(changes.who(request), "glossary", f'Names and terms: "{gone["write"] if gone else ""}" removed', private=True)
    return get_glossary()


@app.post("/glossary/fine")
def settle_glossary_word(body: GlossaryWordRequest, request: Request) -> dict:
    """An offered word is right as it is: never offer it again."""
    if not glossary.is_fine(body.word):
        raise HTTPException(status_code=404, detail="That word is not on the list.")
    changes.log(changes.who(request), "glossary", f'Names and terms: "{body.word}" is right as it is', private=True)
    return get_glossary()


@app.post("/autopilot/meetings/edit-again")
def edit_autopilot_meeting_again(body: MeetingActionRequest, request: Request) -> dict:
    """Edit the meeting once more with the notes as they are now (one new job);
    refused once any of its videos is on YouTube."""
    try:
        changes.edit_meeting_again(body.uuid, changes.who(request))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="The autopilot doesn't follow that meeting.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return get_autopilot()


@app.post("/jobs/{job_id}/edit-again")
def edit_job_again(job_id: str, request: Request) -> dict:
    """The same for a job: a Zoom meeting's job that is not on YouTube is replaced
    by one made with the current notes. A meeting the autopilot follows goes
    through it (so its state follows)."""
    job = _get_job_or_404(job_id)
    meeting_uuid = job.zoom_meeting_uuid
    if not meeting_uuid:
        raise HTTPException(status_code=409, detail="Only a Zoom meeting can be edited again.")
    finished = (JobStatus.DONE, JobStatus.FAILED, JobStatus.CANCELLED, JobStatus.DECIDED, JobStatus.SKIPPED_DESYNC,
                JobStatus.SKIPPED_EMPTY)
    if job_queue.contains(job_id) or job.youtube_busy or job.status not in finished:
        raise HTTPException(status_code=409, detail="This job is still running.")
    by = changes.who(request)
    if meeting_uuid in autopilot_store.read().meetings:
        try:
            changes.edit_meeting_again(meeting_uuid, by)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"ok": True, "autopilot": True}
    if already_on_youtube(f"zoom:{meeting_uuid}"):
        raise HTTPException(status_code=409, detail="Its videos are already on YouTube, so it can't be edited again here.")
    if (refused := _over_budget()) is not None:
        return refused
    changes.log(by, "meeting", "Edit it again", key=meeting_uuid, private=True)
    _retire_job(job_id)
    try:
        new_id = _autopilot_submit(meeting_uuid, job.options.allow_asr)
    except PipelineError as exc:
        return _zoom_error(exc)
    if new_id is None:
        return _busy_response()
    return {"ok": True, "job_id": new_id}


# ------------------------------------------------------------------ private lines


class PrivateAnswer(BaseModel):
    """A person's word about lines of the privacy list: "fine", "private", or null to take it back."""

    lines: list[str] = Field(min_length=1, max_length=1000)
    answer: Literal["fine", "private"] | None = None


def _private_view(job: JobRecord) -> dict:
    found = private_lines.overview(get_settings().jobs_dir / job.job_id, ledger_uploads.source_of(job))
    return {**found, "can_render": not job.files_deleted and job.status in (JobStatus.DONE, JobStatus.SKIPPED_EMPTY)
            and not already_on_youtube(ledger_uploads.source_of(job)),
            # stopped at the AI's picks: the answers count once it is rendered
            "before_render": job.status == JobStatus.DECIDED}


@app.get("/jobs/{job_id}/private")
def get_private_lines(job_id: str) -> dict:
    """What the privacy pass found in this meeting (decide/privacy.py): each line with
    its time, why, what was done with it, and what a person said about it."""
    return _private_view(_get_job_or_404(job_id))


@app.post("/jobs/{job_id}/private")
def answer_private_lines(job_id: str, body: PrivateAnswer, request: Request) -> dict:
    """Keep a person's answers. They count for this meeting, also when it is edited
    again; the videos change only with POST /jobs/{id}/private/apply."""
    job = _get_job_or_404(job_id)
    known = {line.get("id") for line in private_lines.load(get_settings().jobs_dir / job_id)["lines"]}
    if not set(body.lines) <= known:
        raise HTTPException(status_code=404, detail="That line is not on this meeting's list.")
    private_lines.answer(ledger_uploads.source_of(job), body.lines, body.answer)
    said = {"private": "private", "fine": "not private"}.get(body.answer or "", "not decided")
    changes.log(changes.who(request), "private_line", f"{len(body.lines)} line(s) of a meeting: {said}",
                key=ledger_uploads.source_of(job), private=True)
    view = _private_view(job)
    # a line that waits for an answer is never in a Short; one that was let through may be
    in_shorts = sum(line["answer"] == "private" and line.get("action") in ("warn", "keep") for line in view["lines"])
    if job.status == JobStatus.DONE and (job.private_open, job.private_in_shorts) != (view["open"], in_shorts):
        job.private_open, job.private_in_shorts = view["open"], in_shorts
        job_store.update(job)
        try:  # at once: a line marked private leaves the archive too
            archive_keep.keep(job)
        except Exception:
            logger.exception("job %s: the answer is not in the archive yet", job_id)
    return view


@app.post("/jobs/{job_id}/private/apply")
def apply_private_answers(job_id: str, request: Request) -> dict:
    """Make the videos again with the answers: from the saved transcript and judgment,
    so the AI is asked next to nothing. Refused once anything of it is on YouTube."""
    job = _get_job_or_404(job_id)
    if job_queue.contains(job_id) or job.youtube_busy or job.status not in TERMINAL_STATUSES:
        raise HTTPException(status_code=409, detail="This job is still running.")
    by = changes.who(request)
    if job.zoom_meeting_uuid and _followed_job(job):
        try:
            autopilot_engine.render_again(job.zoom_meeting_uuid)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        changes.log(by, "job", "Make the videos of a meeting again with the answers about private lines", key=job_id, private=True)
        return {"ok": True, "job_id": job_id}
    if already_on_youtube(ledger_uploads.source_of(job)):
        raise HTTPException(status_code=409, detail="Its videos are already on YouTube, so they can't be made again here.")
    how = _render_again(job_id)
    if how == "busy":
        return _busy_response()
    if how == "gone":
        raise HTTPException(status_code=409, detail="The files of this meeting are no longer on the server.")
    changes.log(by, "job", "Make the videos of a meeting again with the answers about private lines", key=job_id, private=True)
    return {"ok": True, "job_id": job_id}


def _followed_job(job: JobRecord) -> bool:
    """The autopilot follows this meeting, and with this job."""
    m = autopilot_store.read().meetings.get(job.zoom_meeting_uuid or "")
    return m is not None and m.job_id == job.job_id


# ------------------------------------------------------------------ the teams panel


class SeriesRowChange(BaseModel):
    """One team the page changed. Only the fields that are sent are changed."""

    key: str = Field(max_length=200)
    label: str | None = Field(default=None, max_length=200)
    tier: str | None = Field(default=None, max_length=20)
    hashtags: list[str] | None = Field(default=None, max_length=10)
    playlists: dict[str, str] | None = None


class SeriesChanges(BaseModel):
    rows: list[SeriesRowChange] = Field(max_length=200)


class SeriesKeyRequest(BaseModel):
    key: str = Field(max_length=200)


class SeriesMergeRequest(BaseModel):
    alias: str = Field(max_length=200)
    into: str = Field(max_length=200)


def _series_labels(meetings) -> dict[str, str]:
    """meeting uuid -> the name of its team (the team's own label, else the
    name worked out from the meeting's title)."""
    from publish import series as team_series

    try:
        by_name = {}
        for row in team_series.rows():
            by_name[row.key] = row.label
            for alias in row.aliases:
                by_name.setdefault(alias, row.label)
    except Exception as exc:  # noqa: BLE001 - the panel still works without labels
        logger.warning("team labels unavailable: %s", exc)
        by_name = {}
    out = {}
    for m in meetings:
        key = m.series_key or team_series.series_key(m.topic)
        out[m.uuid] = by_name.get(key) or (team_series._label_of(m.topic) if m.topic else "") or key or ""
    return out


def _series_plain(exc: ValueError) -> str:
    text = str(exc)
    if "never-post always wins" in text:
        return "This team is on the never-post list, so it can't be set to post."
    return text


@app.get("/series")
def get_series() -> dict:
    """The Teams list for the side panel: every team, and the new teams whose
    meetings wait for a person."""
    from publish import series as team_series
    from publish import settings as publishing

    team_series.seed_once()
    held_by_key: dict[str, list[dict]] = {}
    held_label: dict[str, str] = {}
    meetings = [m for m in autopilot_store.read().meetings.values() if m.series_hold]
    meetings.sort(key=lambda m: m.start_time or "")
    labels = _series_labels(meetings)
    for m in meetings:
        row = team_series.lookup(m.topic)
        key = row.key if row else (m.series_key or team_series.series_key(m.topic))
        held_by_key.setdefault(key, []).append({"uuid": m.uuid, "topic": m.topic, "start_time": m.start_time})
        held_label.setdefault(key, labels.get(m.uuid) or key)
    rows = []
    for row in sorted(team_series.rows(), key=lambda r: r.label.lower()):
        rows.append({**asdict(row), "never_post": team_series._never_post_hit(row) is not None,
                     "meetings_waiting": len(held_by_key.get(row.key, []))})
    loaded = team_series._load()
    return {
        "mode": publishing.current().series_mode,
        "seeded": bool(loaded[0]) if isinstance(loaded, tuple) else False,
        "rows": rows,
        "held": [{"key": key, "label": held_label[key], "meetings": found}
                 for key, found in held_by_key.items()],
    }


def _series_known(key: str) -> str:
    from publish import series as team_series

    row = team_series.lookup_key(key)
    if row is None:
        raise HTTPException(status_code=404, detail="There is no such team in the list.")
    return row.key


@app.post("/series")
def save_series(body: SeriesChanges, request: Request) -> dict:
    """Save the teams the page changed (and only those: a stale page can't
    wipe the rest). A bad value answers 400 with a plain message; teams
    listed before it were saved."""
    for change in body.rows:
        sent = change.model_fields_set - {"key"}
        fields: dict = {name: getattr(change, name) for name in sent}
        if "label" in fields and fields["label"] is None:
            del fields["label"]
        if "hashtags" in fields and fields["hashtags"] is None:
            del fields["hashtags"]
        if "playlists" in fields and fields["playlists"] is None:
            del fields["playlists"]
        if not fields:
            continue
        try:
            changes.save_team(change.key, fields, changes.who(request))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_series_plain(exc)) from exc
    autopilot_loop.wake()
    return get_series()


@app.post("/series/allow")
def allow_series(body: SeriesKeyRequest, request: Request) -> dict:
    """Post this team from now on: its held meetings carry on."""
    key = _series_known(body.key)
    try:
        changes.allow_team(key, changes.who(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_series_plain(exc)) from exc
    autopilot_loop.wake()
    return get_series()


@app.post("/series/never")
def never_series(body: SeriesKeyRequest, request: Request) -> dict:
    """Never post this team: its held meetings are skipped."""
    key = _series_known(body.key)
    try:
        changes.never_team(key, changes.who(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_series_plain(exc)) from exc
    return get_series()


@app.post("/series/merge")
def merge_series(body: SeriesMergeRequest, request: Request) -> dict:
    """Two spellings of one team: the first becomes a name of the second."""
    from publish import playlists
    from publish import series as team_series

    src = team_series.lookup_key(body.alias)
    try:
        into = changes.merge_teams(body.alias, body.into, changes.who(request))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=_series_plain(exc)) from exc
    moved = {"queued": 0, "label": into.label, "old_playlists": []}
    if src is not None:
        try:
            moved = playlists.move_team([src.key, *src.aliases], into.key, src.playlists, src.label)
        except Exception as exc:  # noqa: BLE001 - the merge is done; moving videos is best effort
            logger.warning("could not queue the playlist moves for %s: %s", src.key, exc)
    autopilot_loop.wake()
    result = get_series()
    note = ""
    if moved["queued"]:
        n = moved["queued"]
        note = (f"{n} video{'s' if n != 1 else ''} will move to {moved['label'] or into.label}'s "
                "playlists over the next hours.")
        old = moved["old_playlists"]
        if old:
            note += " Once they are gone from it, the old playlist " + ", ".join(
                f"'{o['title']}'" for o in old) + " can be deleted in YouTube Studio."
    result["note"] = note
    result["moved"] = moved["queued"]
    return result


# ------------------------------------------------------------------ the posted list


@app.get("/posted")
def get_posted() -> dict:
    """Every video on the channel, grouped by meeting (newest first), and the
    uploads that wait for a person to check YouTube."""
    groups: dict[str, dict] = {}
    for u in get_ledger().posted():
        group = groups.setdefault(u.source, {
            "source": u.source, "meeting": u.meeting, "meeting_date": u.meeting_date,
            "last_posted_at": u.posted_at, "full": None, "shorts": [], "topics": [],
        })
        entry = {"title": u.title, "url": u.url, "posted_at": u.posted_at, "privacy": u.privacy, "by": u.by,
                 "publish_at": u.publish_at}
        if u.kind == "full":
            group["full"] = entry
        elif u.kind == "topic":
            group["topics"].append({**entry, "topic": u.index})
        else:
            group["shorts"].append({**entry, "short": u.index})
    for group in groups.values():
        group["shorts"].sort(key=lambda s: s["short"] or 0)
        group["topics"].sort(key=lambda t: t["topic"] or 0)
    checks = [
        {"key": u.key, "state": u.state, "meeting": u.meeting, "kind": u.kind, "short": u.index,
         "title": u.title, "job_id": u.job_id, "job_exists": _job_is_live(u.job_id),
         "error": u.error}
        for u in get_ledger().needing_check()
    ]
    from publish import schedule

    return {"meetings": list(groups.values()), "needs_check": checks, "timezone": schedule.team_zone_name()}


def _queue_thumbnail_in_background(upload) -> None:
    def work() -> None:
        try:
            from publish import extras, thumbnail

            if thumbnail.queue_for_posted(upload):
                extras.run_due()
        except Exception:
            logger.exception("thumbnail for the settled upload %s could not be queued", upload.key)

    threading.Thread(target=work, name="thumb-settled", daemon=True).start()


@app.post("/posted/resolve")
def resolve_posted(body: ResolveRequest, request: Request) -> dict:
    """A person looked on YouTube for an upload the app couldn't settle: it
    is there (with its link), or it isn't (then it may be uploaded again)."""
    try:
        upload = get_ledger().resolve(body.key, on_youtube=body.on_youtube, url=body.url)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No such upload.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ledger_uploads.Refused as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    _log(request, "job", f"Said that an upload {'is' if body.on_youtube else 'is not'} on YouTube", key=body.key)
    # the autopilot's meeting that waited for this check carries on posting
    autopilot_engine.after_check(upload.job_id, upload.source)
    autopilot_loop.wake()
    if body.on_youtube:
        _queue_thumbnail_in_background(upload)  # a video settled by hand never had its thumbnail queued
    return get_posted()


@app.post("/jobs/{job_id}/render", response_model=JobRecord)
async def render_decided_job(job_id: str):
    """Render a decide_only job, or re-render one whose render failed or was
    interrupted, with its saved decisions and selection (no new AI calls
    unless the saved ones no longer match).

    Stays `async` with no await between the status check and the submit, so
    two clicks (or a DELETE) can't interleave and queue the job twice."""
    job = _get_job_or_404(job_id)
    if not _can_render(job):
        raise HTTPException(
            status_code=409,
            detail=(
                "only a decided job, or a retryable failed job with saved picks, can be rendered "
                f"(status={job.status.value})"
            ),
        )
    if not _has_capacity():
        return _busy_response()
    if job.status == JobStatus.DECIDED:  # nothing was made yet: the settings of now count
        from publish.settings import forget_job

        forget_job(get_settings().jobs_dir / job_id)
    return job if _run_again(job) else _busy_response()


def _run_again(job: JobRecord, max_wall_s: float | None = None) -> bool:
    """Queue a finished or stopped job once more; it reuses what it saved.
    False when the queue is full (the job is left as it was)."""
    previous = job.model_copy(deep=True)
    job.options = job.options.model_copy(update={"decide_only": False})
    job.status = JobStatus.QUEUED
    # A re-rendered failed job must not look failed while it waits in the queue.
    job.error = job.error_code = job.retry_after_s = None
    job.retryable = False
    # the Zoom/YouTube runners fetch the source again when it was deleted
    # after delivery (delete_source_when_done)
    if job.zoom_meeting_uuid:
        runner, args = run_zoom_pipeline, ()
    elif job.source_url:
        runner, args = run_youtube_pipeline, (job.source_url,)
    else:
        runner, args = run_pipeline, ()
    job_store.update(job)
    try:
        job_queue.submit(job.job_id, partial(runner, job, job_queue.make_updater(job.job_id), *args),
                         max_wall_s=max_wall_s)
    except QueueFull:
        job_store.update(previous)
        return False
    return True


# ------------------------------------------------------------------ server storage

# What "Clear old jobs" may delete: finished jobs. A job stopped at the AI's
# picks (DECIDED) still waits for "Render now", so it stays.
_CLEARABLE = frozenset({JobStatus.DONE, JobStatus.FAILED, JobStatus.SKIPPED_DESYNC, JobStatus.SKIPPED_EMPTY,
                        JobStatus.CANCELLED})


def _clearable_jobs(now: datetime | None = None) -> list[JobRecord]:
    """Finished jobs the side panel's "Clear old jobs" deletes: never one that
    runs or waits in the queue, uploads, has a .keep marker, that the autopilot
    is still working on, or that is kept for a person (_kept_jobs)."""
    keep = _kept_jobs(now)
    return [job for job in _finished_jobs() if not keep(job)]


def _finished_jobs() -> list[JobRecord]:
    found = []
    for job_id in job_store.list_ids():
        job = _safe_get_job(job_id)
        if (job is None or job.status not in (*_CLEARABLE, JobStatus.DECIDED) or job.youtube_busy
                or job_queue.contains(job_id) or is_protected(job_id)):
            continue
        found.append(job)
    return found


def _jobs_in_use() -> set[str]:
    """The jobs the autopilot is working on (a failed one it will carry on too)."""
    return {m.job_id for m in autopilot_store.read().meetings.values()
            if m.state in ("processing", "posting", "ready") and m.job_id}


def _kept_jobs(now: datetime | None = None) -> Callable[[JobRecord], bool]:
    """Which jobs no clean-up may delete: those the autopilot is working on, and
    for `held_keep_days` those that wait for a person (a meeting that needs
    attention, a Short or topic cut kept back for a person, or a job stopped at
    the AI's picks)."""
    from publish import settings as publishing

    now = now or datetime.now(UTC)
    since = now - timedelta(days=publishing.current().held_keep_days)
    in_use = _jobs_in_use()
    waiting = {m.job_id: parse_stamp(m.updated_at) for m in autopilot_store.read().meetings.values()
               if m.state == "needs_attention" and m.job_id}

    def keep(job: JobRecord) -> bool:
        if job.job_id in in_use:
            return True
        for_a_person = (job.job_id in waiting or job.status == JobStatus.DECIDED
                        or (not job.files_deleted and any(
                            s.status == "skipped" for s in (*job.youtube_shorts.values(), *job.youtube_topics.values()))))
        if not for_a_person:
            return False
        times = [t for t in (waiting.get(job.job_id), _aware(job.updated_at or job.created_at)) if t is not None]
        return not times or max(times) > since

    return keep


def _folder_bytes(folder: Path) -> int:
    total = 0
    for path in folder.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except OSError:
            continue
    return total


# ------------------------------------------------------------------ the cost meter


class CostSettingsRequest(BaseModel):
    """The model prices (per 1M tokens); the list sent replaces what is stored."""

    prices: list[dict] | None = None


@app.get("/costs")
def get_costs(days: int = 30) -> dict:
    """What the AI tokens cost over the last `days` days (today is day 1)."""
    try:
        return {**costs.report(days), "budget": budget.status()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/costs/settings")
def get_cost_settings() -> dict:
    """The model prices."""
    return costs.read_config()


@app.post("/costs/settings")
def set_cost_settings(body: CostSettingsRequest, request: Request) -> dict:
    try:
        costs.write_config(prices=body.prices)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    changes.log(changes.who(request), "prices", "The prices of the AI models were changed")
    return costs.read_config()


def _backfill_costs() -> None:
    """At startup, in the background: every job still on disk."""
    try:
        costs.backfill(_safe_get_job(job_id) for job_id in job_store.list_ids())
    except Exception:
        logger.exception("cost meter: backfill failed")


@app.get("/storage")
def get_storage() -> dict:
    """Free disk space on the server, and what "Clear old jobs" would delete."""
    settings = get_settings()
    jobs = _clearable_jobs()
    try:
        free = shutil.disk_usage(settings.storage_dir).free
    except OSError:
        free = None
    return {
        "disk_free_bytes": free,
        "old_jobs": len(jobs),
        "old_jobs_bytes": sum(_folder_bytes(settings.jobs_dir / job.job_id) for job in jobs),
        "retention_hours": prefs.retention_hours(),
        "low_disk_bytes": settings.low_disk_cleanup_bytes,
        "shelf": reel_shelf.summary(),  # the Shorts kept for other programs (reels/shelf.py)
    }


class RetentionRequest(BaseModel):
    hours: float = Field(ge=0, le=prefs.MAX_RETENTION_HOURS)


@app.post("/storage/retention")
def set_retention(body: RetentionRequest, request: Request) -> dict:
    """The side panel's "delete finished jobs after N hours" (0 = never).
    Saved on the server, and applied at once."""
    from publish import settings as publishing_settings

    publishing_settings.save({"job_retention_hours": body.hours}, changes.who(request))
    sweep_old_jobs()
    return get_storage()


@app.post("/storage/clear-jobs")
def clear_old_jobs(request: Request) -> dict:
    """Delete every finished job: its videos, zip, transcripts and record.
    What went to YouTube stays in the posted list (data/state), so nothing
    can be posted twice afterwards."""
    deleted, freed = _delete_jobs(_clearable_jobs())
    logger.info("cleared %d old job(s), %.2f GB", deleted, freed / 1024**3)
    _log(request, "job", f"Cleared {deleted} old job(s) from the server")
    return {"deleted": deleted, "freed_bytes": freed, **get_storage()}


def _delete_jobs(jobs: list[JobRecord]) -> tuple[int, int]:
    """Delete these jobs' folders. Returns (jobs deleted, bytes freed)."""
    settings = get_settings()
    deleted = freed = 0
    # under the publish lock: no upload can start on a job while it goes
    with _publish_lock:
        for job in jobs:
            folder = settings.jobs_dir / job.job_id
            size = _folder_bytes(folder)
            costs.record_job(job)  # the cost meter keeps the usage after the job is gone (never raises)
            delete_job_files(job_store, job.job_id)
            if not folder.exists():
                deleted += 1
                freed += size
    return deleted, freed


# how often the age rule and the low-space rule are checked
RETENTION_SWEEP_EVERY_S = 300.0
_sweep_stop = threading.Event()


# a job folder whose record can't be read is kept at least this long
BROKEN_FOLDER_KEEP = timedelta(days=3)


def _delete_broken_folders(cutoff: datetime) -> None:
    """Folders under jobs/ that are no job any more (no job.json, or one that
    can't be read) and were not touched since `cutoff`: nothing else would ever
    delete them, since every other rule reads the job's record."""
    jobs_dir = get_settings().jobs_dir
    followed = {m.job_id for m in autopilot_store.read().meetings.values() if m.state not in ("posted", "skipped")}
    for folder in jobs_dir.iterdir() if jobs_dir.is_dir() else ():
        job_id = folder.name
        if (not folder.is_dir() or not is_valid_job_id(job_id) or _safe_get_job(job_id) is not None
                or is_protected(job_id) or job_queue.contains(job_id) or job_id in followed):
            continue
        record = folder / "job.json"
        try:
            touched = max(p.stat().st_mtime for p in (folder, record) if p.exists())
        except (OSError, ValueError):
            continue
        if datetime.fromtimestamp(touched, UTC) < cutoff:
            logger.warning("retention: deleting the folder %s, which has no readable job record", job_id)
            delete_job_files(job_store, job_id)


def sweep_old_jobs(now: datetime | None = None) -> int:
    """Delete the finished jobs nobody touched for the chosen hours (the side
    panel's, else JOB_RETENTION_HOURS; 0 = never), with the same care as
    "Clear old jobs" (never one that runs, waits, uploads, has a .keep
    marker or that the autopilot still posts). Returns how many."""
    hours = prefs.retention_hours()
    if hours <= 0:
        return 0
    cutoff = (now or datetime.now(UTC)) - timedelta(hours=hours)
    old = [job for job in _clearable_jobs(now) if (_aware(job.updated_at or job.created_at) or cutoff) < cutoff]
    deleted, freed = _delete_jobs(old)
    _delete_broken_folders(min(cutoff, (now or datetime.now(UTC)) - BROKEN_FOLDER_KEEP))
    if deleted:
        logger.info("retention: deleted %d job(s) untouched for %g h, %.2f GB", deleted, hours, freed / 1024**3)
    return deleted


def free_space_if_low(want: int | None = None) -> int:
    """Below LOW_DISK_CLEANUP_BYTES free (4 GB), or below `want` bytes when a
    job needs that much room to start, delete the oldest finished jobs one by
    one, with the same care, until there is that much again. Jobs that wait for
    a person go only when nothing else is left, the Shorts kept for other
    programs included: a full disk would stop every meeting, not just the one
    that waits. Returns how many were deleted."""
    settings = get_settings()
    want = settings.low_disk_cleanup_bytes if want is None else want
    try:
        free = shutil.disk_usage(settings.storage_dir).free
    except OSError:
        return 0
    if free >= want:
        return 0
    epoch = datetime.min.replace(tzinfo=UTC)
    keep, in_use = _kept_jobs(), _jobs_in_use()
    oldest_first = sorted((job for job in _finished_jobs() if job.job_id not in in_use),
                          key=lambda job: (keep(job), _aware(job.updated_at or job.created_at) or epoch))
    deleted = 0
    for job in oldest_first:
        if keep(job):
            if _shelf_makes_room(want):  # every Short on the shelf goes before these
                break
            logger.warning("low disk: deleting job %s although it waits for a person; nothing else is left", job.job_id)
        count, _ = _delete_jobs([job])
        deleted += count
        try:
            if shutil.disk_usage(settings.storage_dir).free >= want:
                break
        except OSError:
            break
    else:  # no job is left: a meeting that can't start is worse than a Short that is gone
        _shelf_makes_room(want)
    logger.warning("low disk (%.2f GB free, want %.2f GB): deleted %d finished job(s)",
                   free / 1024**3, want / 1024**3, deleted)
    return deleted


def _shelf_makes_room(want: int) -> bool:
    """Take Shorts off the shelf for `want` free bytes. Returns whether there is that much now."""
    try:
        reel_shelf.free(want)
        return shutil.disk_usage(get_settings().storage_dir).free >= want
    except Exception:
        logger.exception("the shelf could not make room")
        return False


# a job short of disk space deletes old finished jobs before giving up
disk.set_cleaner(free_space_if_low)


def _fill_archive() -> None:
    """What the job folders know goes into the archive. Never raises."""
    try:
        archive_keep.catch_up()
    except Exception:
        logger.exception("the archive could not be filled")


def _run_follow_ups() -> None:
    """Runs the follow-up queue in its own thread (a second run while one is
    going returns at once). Never raises and never holds the loop."""
    try:
        from publish import extras

        threading.Thread(target=extras.run_due, name="follow-ups", daemon=True).start()
    except Exception:
        logger.exception("follow-up queue could not start")


def _pull_forward() -> None:
    """Runs publish.repack in its own thread (a round already going makes a
    second one return at once). Never raises and never holds the loop."""
    try:
        from publish import repack

        if carry_over.waiting():  # nothing goes public sooner while the never-post list may lack IDs
            return

        threading.Thread(target=repack.pull_forward, name="pull-forward", daemon=True).start()
    except Exception:
        logger.exception("pulling scheduled videos forward could not start")


def _pull_back() -> None:
    """Runs publish.pullback in its own thread: what must not be on the channel is
    made private, whatever the publishing settings say. Never raises."""
    try:
        from publish import pullback

        threading.Thread(target=pullback.run, name="pull-back", daemon=True).start()
    except Exception:
        logger.exception("taking back never-post videos could not start")


_changes_trimmed = 0.0  # when the list of changes was last trimmed (monotonic)


def _forget_old_changes() -> None:
    """Once a day: lines of "What changed" older than the owner keeps them."""
    global _changes_trimmed
    from publish import settings as publishing

    if _changes_trimmed and time.monotonic() - _changes_trimmed < 24 * 3600:
        return
    _changes_trimmed = time.monotonic()
    try:
        audit.trim(publishing.current().audit_keep_days)
        buddy_chat.forget_old()
    except Exception:
        logger.exception("the list of changes or the chat could not be trimmed")


def _sweep_loop() -> None:
    """Every few minutes while the app runs (startup itself is reconcile_on_startup's)."""
    while not _sweep_stop.wait(RETENTION_SWEEP_EVERY_S):
        _pull_back()  # first, and on its own: nothing below may hold it up (publish/pullback.py)
        try:
            free_space_if_low()
            sweep_old_jobs()
        except Exception:  # the next round tries again
            logger.exception("retention sweep failed")
        _forget_old_changes()
        archive_upkeep.start()  # what was missed, the shelf, what is public or may not be used any more
        _run_follow_ups()  # thumbnails, caption tracks, playlist adds (publish/extras.py)
        _pull_forward()  # scheduled videos into earlier free slots (publish/repack.py)
        _daily_channel_check()  # starts its own thread, at most once a day
        _daily_views_pull()  # likewise (analytics/pull.py)
        try:
            notify.run_due()  # signed push notices to the API keys' notify URLs (api/notify.py)
        except Exception:
            logger.exception("API notices failed")


@app.get("/jobs")
async def list_jobs(limit: int = 50) -> list[dict]:
    """Job history, newest first (ids, status, timestamps, error codes)."""
    jobs = []
    for job_id in job_store.list_ids():
        try:
            job = job_store.get(job_id)
        except Exception as exc:  # noqa: BLE001 — one unreadable job.json must not break the list
            logger.warning("skipping unreadable job %s in GET /jobs: %s", job_id, exc)
            continue
        if job is not None:
            if job.created_at is None:  # legacy job.json without timestamps
                stamp = (get_settings().jobs_dir / job_id / "job.json").stat().st_mtime
                job = job.model_copy(update={"created_at": datetime.fromtimestamp(stamp, UTC)})
            jobs.append(job)
    epoch = datetime.min.replace(tzinfo=UTC)
    jobs.sort(key=lambda j: _aware(j.created_at) or epoch, reverse=True)
    return [
        {
            "job_id": j.job_id,
            "status": j.status.value,
            "created_at": j.created_at,
            "updated_at": j.updated_at,
            "error_code": j.error_code,
            "stale": _is_stale(j),
            # for the side panel's job list (the page shows why it failed, was
            # cancelled or was skipped)
            "error": j.error,
            "title": j.title,
            "meeting_date": j.meeting_date,
            "has_files": _has_files(j),
        }
        for j in jobs[: max(1, limit)]
    ]


def _has_files(job: JobRecord) -> bool:
    """Its final video or zip is still on the server (not deleted after posting)."""
    return any(p and Path(p).is_file() for p in (job.output_video_path, job.bundle_path))


@app.get("/jobs/{job_id}", response_model=JobRecord)
async def get_job(job_id: str) -> JobRecord:
    job = _get_job_or_404(job_id)
    return job.model_copy(update={"stale": _is_stale(job)})


def _team_time(moment: datetime | None = None) -> str:
    """'Nov 3, 11:16 PM' on the team's clock."""
    from publish import settings as publishing_settings

    t = (moment or datetime.now(UTC)).astimezone(publishing_settings.team_zone())
    return f"{t:%b} {t.day}, {t.hour % 12 or 12}:{t:%M} {'AM' if t.hour < 12 else 'PM'}"


def _cancel_job(job: JobRecord, how: str = "with its Cancel button") -> str:
    """Stop one unfinished job, keeping its files: 'cancelling' (running: it
    stops at its next checkpoint, within about half a minute), or
    'cancelled' (it was waiting in the queue, or its record says it runs but
    nothing does: left over from a crash, it would block every deploy).
    Its error says how and when, e.g. "Cancelled by Stop everything on
    Nov 3, 11:16 PM." (shown in the job list and the autopilot's list)."""
    why = f"Cancelled {how} on {_team_time()}"
    outcome = job_queue.cancel(job.job_id, reason=f"{why}.")
    logger.warning("job %s: %s (%s)", job.job_id, why, outcome)
    if outcome == "signalled":
        return "cancelling"
    job.status = JobStatus.CANCELLED
    job.error_code = "cancelled"
    job.retryable = True
    job.error = f"{why}, before it started." if outcome == "dequeued" else f"{why} (it was no longer running)."
    job_store.update(job)
    return "cancelled"


@app.post("/jobs/stop-all")
def stop_all_jobs(request: Request) -> dict:
    """The side panel's "Stop everything", e.g. before an update: pause the
    autopilot (so it starts nothing new) and cancel every unfinished job.
    YouTube uploads are left to finish: one cut off mid-way must be checked
    by hand afterwards."""
    return stop_everything(changes.who(request))


def stop_everything(by: Who) -> dict:
    autopilot_engine.set_paused(True)
    stopped = 0
    for job_id in {*job_queue.pending_ids(), job_queue.running_job_id} - {None}:
        job = _safe_get_job(job_id)
        if job is not None and job.status in TERMINAL_STATUSES:  # one of its reels is being made again
            if job_queue.cancel(job_id, reason="Stopped by Stop everything.") == "dequeued":
                for reel_id in [r for r in _fixing if r.startswith(f"{job_id}:")]:
                    _fixing.pop(reel_id, None)
            stopped += 1
    for job_id in job_store.list_ids():
        job = _safe_get_job(job_id)
        if job is not None and job.status not in TERMINAL_STATUSES:
            _cancel_job(job, how="by Stop everything")
            stopped += 1
    uploading = sum(1 for job_id in job_store.list_ids() if (j := _safe_get_job(job_id)) and j.youtube_busy)
    logger.warning("stop everything: autopilot paused, %d job(s) cancelled, %d upload(s) left running",
                   stopped, uploading)
    changes.log(by, "job", f"Stop everything: the autopilot is paused and {stopped} job(s) were cancelled", private=True)
    return {"stopped": stopped, "uploads_running": uploading}


_fixing: dict[str, str] = {}  # the reels that are made again, waiting or running: reel id -> id of that work
_fixed: dict[str, dict] = {}  # how the last ones ended, for whoever asks for one by its id


def start_reel_fix(change: reel_fix.Fix, by: Who) -> str:
    """Queue one reel to be made again (reels/fix.py). Returns an id for reel_fix_state(). ValueError when that can't start now."""
    job_id = change.reel_id.split(":")[0]
    with _zoom_submit_lock:
        if job_queue.contains(job_id):
            raise ValueError("Something of this meeting is being made right now. Try again when it is done.")
        fix_id = uuid.uuid4().hex

        def work() -> None:
            try:
                done = reel_fix.run(change, check=lambda: job_queue.check(job_id))
                said = next((e.get("text") for e in reversed(audit.entries()) if e.get("key") == change.reel_id
                             and e["kind"] in ("reel_fixed", "reel_failed")), "")
                _fixed[fix_id] = {"reel_id": change.reel_id, "state": "succeeded" if done else "failed", "text": f"{said}."}
            finally:
                _fixing.pop(change.reel_id, None)
                for old in list(_fixed)[:-50]:
                    _fixed.pop(old, None)

        _fixing[change.reel_id] = fix_id  # before it can start, and so before it can end
        try:
            job_queue.submit(job_id, work)
        except QueueFull as exc:
            _fixing.pop(change.reel_id, None)
            raise ValueError("The server has too much to do right now. Try again later.") from exc
    changes.log(by, "reel_fix", "Make one reel again", key=change.reel_id, private=True)
    return fix_id


def reel_fix_state(fix_id: str) -> dict | None:
    """{reel_id, state, text}: queued, running, succeeded or failed, with how it ended in words; None when it is not
    known (any more)."""
    if fix_id in _fixed:
        return _fixed[fix_id]
    reel_id = next((r for r, found in list(_fixing.items()) if found == fix_id), None)
    if reel_id is None:
        return None
    running = job_queue.running_job_id == reel_id.split(":")[0]
    return {"reel_id": reel_id, "state": "running" if running else "queued", "text": ""}


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request) -> dict:
    """Stop one job and keep its files (DELETE /jobs/{id} also deletes them)."""
    job = _get_job_or_404(job_id)
    if job.status in TERMINAL_STATUSES:
        raise HTTPException(status_code=409, detail={"error_code": "finished",
                                                     "message": f"job is already {job.status.value}"})
    result = _cancel_job(job)
    _log(request, "job", "Cancelled a job", key=job_id)
    return {"job_id": job_id, "result": result}


@app.delete("/jobs/{job_id}")
async def delete_job(job_id: str, request: Request, force: bool = False):
    """Queued -> removed and wiped. Running -> 409 unless ?force=true, which
    cancels it at the next checkpoint and wipes it afterwards. Finished ->
    wiped. A job folder containing `.keep` is protected."""
    job = _get_job_or_404(job_id)
    if is_protected(job_id):
        raise HTTPException(status_code=409, detail={"error_code": "protected", "message": "job has a .keep marker"})
    if job.youtube_busy:
        raise HTTPException(
            status_code=409,
            detail={"error_code": "uploading", "message": "job is uploading to YouTube; try again when it has finished"},
        )

    if job.status not in TERMINAL_STATUSES and job_queue.contains(job_id):
        if job_queue.running_job_id == job_id:
            if not force:
                raise HTTPException(
                    status_code=409,
                    detail={"error_code": "running", "message": "job is running; use ?force=true to cancel it"},
                )
            job_queue.cancel(job_id, delete_after=True)
            _log(request, "job", "Cancelled and deleted a job", key=job_id)
            return JSONResponse(status_code=202, content={"job_id": job_id, "cancelling": True})
        job_queue.cancel(job_id)
    await run_in_threadpool(delete_job_files, job_store, job_id)
    _log(request, "job", "Deleted a job", key=job_id)
    archive_keep.withdraw(job_id)  # a person threw it away: Shorts that are not on YouTube are not used elsewhere
    return {"job_id": job_id, "deleted": True}


@app.get("/jobs/{job_id}/log", response_class=PlainTextResponse)
async def get_job_log(job_id: str) -> str:
    _get_job_or_404(job_id)
    path = get_settings().jobs_dir / job_id / "job.log"
    return path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""


@app.get("/jobs/{job_id}/video")
async def get_job_video(job_id: str) -> FileResponse:
    """The final video (intro, highlights reel, title card, cleaned meeting,
    outro), played inline but saved as Final_<Meeting>_<date>_Youtube.mp4."""
    job = _require_done(job_id)
    if not job.output_video_path:
        raise HTTPException(status_code=404, detail="output video not available")
    return _file_or_gone(Path(job.output_video_path), "video/mp4", filename=f"{download_stem(job)}_Youtube.mp4",
                         inline=True)


@app.get("/jobs/{job_id}/bundle")
async def get_job_bundle(job_id: str) -> FileResponse:
    """bundle.zip with every deliverable and manifest.json, downloaded as
    Final_<Meeting>_<date>.zip (Range requests are supported, so a dropped
    download can resume)."""
    job = _require_done(job_id)
    if not job.bundle_path:
        raise HTTPException(status_code=404, detail="bundle not available")
    return _file_or_gone(Path(job.bundle_path), "application/zip", filename=f"{download_stem(job)}.zip")


@app.get("/jobs/{job_id}/artifacts/{name:path}")
async def get_job_artifact(job_id: str, name: str, download: bool = False) -> FileResponse:
    """One deliverable by its name in job.artifacts ("final.mp4",
    "shorts/short_01.mp4", "report.pdf", ...). Only names the job itself
    lists are served, so no other path under the job folder is reachable."""
    job = _require_done(job_id)
    info = job.artifacts.get(name)
    if info is None or info.status != "ok":
        raise HTTPException(status_code=404, detail=f"no artifact {name!r}")
    if not info.on_disk:
        raise HTTPException(status_code=410, detail=f"{name} is only in bundle.zip (individual files were removed)")
    path = get_settings().jobs_dir / job_id / info.path
    if not download:
        filename = None
    elif name == FINAL_KEY:
        # old jobs keep their final.mp4 on disk but download under the new name too
        filename = f"{download_stem(job)}_Youtube.mp4"
    else:
        filename = f"{_slug(job)}_{Path(info.path).name}"
    return _file_or_gone(path, _MEDIA_TYPES.get(Path(info.path).suffix.lower(), "application/octet-stream"),
                         filename=filename)


@app.get("/jobs/{job_id}/edl")
async def get_job_edl(job_id: str) -> FileResponse:
    job = _require_done(job_id, allow_decided=True)
    if not job.edl_path:
        raise HTTPException(status_code=404, detail="EDL not available")
    return FileResponse(job.edl_path, media_type="application/json")


@app.get("/jobs/{job_id}/removed")
async def get_job_removed(job_id: str) -> FileResponse:
    job = _require_done(job_id, allow_decided=True)
    if not job.removed_edl_path:
        raise HTTPException(status_code=404, detail="removed list not available")
    return FileResponse(job.removed_edl_path, media_type="application/json")


@app.get("/jobs/{job_id}/selection")
async def get_job_selection(job_id: str) -> FileResponse:
    """Candidate moments (scores, titles, hooks, source times) and which went
    into the highlights reel and the shorts. Also served for a failed job that
    can be re-rendered, so the UI can show its picks with "Render now" again."""
    job = _get_job_or_404(job_id)
    if job.status != JobStatus.DONE and not _can_render(job):
        raise HTTPException(status_code=409, detail=f"job is not done yet (status={job.status.value})")
    if not job.selection_path:
        raise HTTPException(status_code=404, detail="selection not available")
    return FileResponse(job.selection_path, media_type="application/json")


@app.get("/jobs/{job_id}/chapters", response_class=PlainTextResponse)
async def get_job_chapters(job_id: str) -> str:
    """YouTube chapter lines for the output video (paste into the description)."""
    job = _require_done(job_id)
    if not job.chapters_path or not Path(job.chapters_path).exists():
        raise HTTPException(status_code=404, detail="chapters not available")
    return Path(job.chapters_path).read_text(encoding="utf-8")


@app.get("/jobs/{job_id}/transcript")
async def get_job_transcript(job_id: str, clean: bool = True) -> FileResponse:
    job = _require_done(job_id, allow_decided=True)
    path = job.clean_transcript_path if clean else job.transcript_path
    if not path:
        raise HTTPException(status_code=404, detail="transcript not available")
    return FileResponse(path, media_type="application/json")


# ------------------------------------------------------------------ YouTube

# Statuses whose files may be removed while the record stays (a decided job
# is still waiting for "Render now").
_FILES_REMOVABLE = frozenset({JobStatus.DONE, JobStatus.FAILED, JobStatus.SKIPPED_DESYNC, JobStatus.SKIPPED_EMPTY,
                              JobStatus.CANCELLED})


@app.get("/youtube/status")
async def get_youtube_status() -> dict:
    """Is publishing set up, and to which channel."""
    return youtube.youtube_status()


@app.get("/youtube/connect")
def youtube_connect(return_to: str = "/app") -> RedirectResponse:
    """Send the admin to Google to approve access to the company channel."""
    try:
        url = youtube.start_connect(return_to)
    except publish.YoutubeNotConnectedError as exc:  # not configured
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return RedirectResponse(url, status_code=302)


@app.get("/youtube/callback")
def youtube_callback(state: str = "", code: str = "", error: str = "") -> RedirectResponse:
    """Where Google sends the browser back to (public, see api/auth.py)."""
    if error:
        back = youtube.cancel_connect(state)
        return RedirectResponse(_with_param(back, "youtube_error", error[:200]), status_code=302)
    try:
        return_to = youtube.finish_connect(state, code)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("YouTube sign-in failed")
        message = f"Could not connect the channel: {exc}"[:200]
        return RedirectResponse(_with_param("/app", "youtube_error", message), status_code=302)
    return RedirectResponse(return_to, status_code=302)


@app.post("/youtube/disconnect")
def youtube_disconnect(request: Request) -> dict:
    """Forget the channel. Refused while an upload runs: it would lose its
    credentials half way and take the rest of the run down with it."""
    for job_id in job_store.list_ids():
        try:
            job = job_store.get(job_id)
        except Exception as exc:  # noqa: BLE001 — one unreadable job.json must not block disconnecting
            logger.warning("skipping unreadable job %s while checking for uploads: %s", job_id, exc)
            continue
        if job is not None and job.youtube_busy:
            raise HTTPException(status_code=409, detail="An upload is running. Disconnect when it has finished.")
    youtube.disconnect()
    _log(request, "account", "YouTube was disconnected")
    return youtube.youtube_status()


@app.get("/jobs/{job_id}/publish")
def get_publish_options(job_id: str) -> dict:
    """What the publish panel shows: the channel, and for the full video and
    each short its suggested title and description, the time the short plays
    in the full video, whether its file is still there, and where it stands."""
    return publish.publish_options(_require_done(job_id))


@app.post("/jobs/{job_id}/publish", response_model=JobRecord)
def publish_to_youtube(job_id: str, body: PublishRequest, background_tasks: BackgroundTasks, request: Request) -> JobRecord:
    """Upload shorts, topic cuts, the full video, or any of them (the shorts
    first, so the full video's description can list them; a public upload on
    the release plan goes the other way round, with the topic cut first). Returns
    at once; each upload's state is on the job (`youtube_shorts`,
    `youtube_topics`, `youtube_status`) while it runs."""
    with _publish_lock:
        job = _require_done(job_id)
        try:
            plan = publish.build_plan(
                job,
                title=body.title,
                description=body.description,
                privacy=body.privacy,
                shorts=[(s.index, s.title, s.description) for s in body.shorts],
                delete_after=body.delete_after,
                right_away=body.right_away,
                topics=[(t.index, t.title, t.description) for t in body.topics],
            )
        except publish.PublishRefused as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        publish.prepare(job, plan)
        job_store.update(job)
    _log(request, "job", f"Published a meeting by hand ({body.privacy})", key=job_id)
    background_tasks.add_task(publish.publish_job, job, job_store.update, plan)
    return job


@app.delete("/jobs/{job_id}/files", response_model=JobRecord)
def delete_files(job_id: str, request: Request) -> JobRecord:
    """Remove a finished job's videos, zip and transcripts from the server and
    keep its record, with the YouTube links."""
    with _publish_lock:
        job = _get_job_or_404(job_id)
        if job.status not in _FILES_REMOVABLE:
            raise HTTPException(status_code=409, detail=f"job is not finished (status={job.status.value})")
        if job.youtube_busy:
            raise HTTPException(status_code=409, detail="job is uploading to YouTube")
        if is_protected(job_id):
            raise HTTPException(
                status_code=409, detail={"error_code": "protected", "message": "job has a .keep marker"}
            )
        publish.delete_job_files(job)
        job_store.update(job)
    _log(request, "job", "Removed the files of a job", key=job_id)
    return job


def _with_param(path: str, key: str, value: str) -> str:
    return f"{path}{'&' if '?' in path else '?'}{key}={quote(value)}"


_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".pdf": "application/pdf",
    ".txt": "text/plain; charset=utf-8",
    ".srt": "text/plain; charset=utf-8",
    ".json": "application/json",
    ".zip": "application/zip",
}


def _file_or_gone(path: Path, media_type: str, filename: str | None = None, inline: bool = False) -> FileResponse:
    """A missing file (deleted after bundling on EC2, or by hand) is a clear
    410, not a 500 from inside the response."""
    if not path.is_file():
        raise HTTPException(status_code=410, detail=f"{path.name} is no longer on disk")
    return FileResponse(path, media_type=media_type, filename=filename,
                        content_disposition_type="inline" if inline else "attachment")


def _slug(job: JobRecord) -> str:
    name = "".join(c if c.isalnum() else "_" for c in (job.title or "meeting").lower()).strip("_")
    name = "_".join(filter(None, name.split("_")))[:60] or "meeting"
    return f"{name}_{job.job_id[:8]}"


def _aware(stamp: datetime | None) -> datetime | None:
    if stamp is not None and stamp.tzinfo is None:
        return stamp.replace(tzinfo=UTC)
    return stamp


def _is_stale(job: JobRecord) -> bool:
    if job.status in TERMINAL_STATUSES or job.status == JobStatus.QUEUED:
        return False
    stamp = _aware(job.updated_at)
    if stamp is None:
        return False
    return (datetime.now(UTC) - stamp).total_seconds() > get_settings().stale_after_s


def _get_job_or_404(job_id: str) -> JobRecord:
    """Every /jobs/{job_id} route starts here, so only a plain job id ever
    reaches the filesystem (see api.jobs.is_valid_job_id): "<id>." used to
    let DELETE find a running job under a name the queue didn't know, skip the
    running-job guard and wipe its folder."""
    job = job_store.get(job_id) if is_valid_job_id(job_id) else None
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


def _can_render(job: JobRecord) -> bool:
    """A decided job, or one whose render failed or was interrupted after its
    picks were saved: decisions and selection are on disk, so rendering again
    needs no new AI calls. A non-retryable failure would only fail again."""
    if job.status == JobStatus.DECIDED:
        return True
    return job.status == JobStatus.FAILED and job.retryable and bool(job.selection_path and job.decisions_path)


def _require_done(job_id: str, allow_decided: bool = False) -> JobRecord:
    job = _get_job_or_404(job_id)
    if job.status != JobStatus.DONE and not (allow_decided and job.status == JobStatus.DECIDED):
        raise HTTPException(status_code=409, detail=f"job is not done yet (status={job.status.value})")
    return job
