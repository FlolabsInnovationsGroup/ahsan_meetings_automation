"""Read-only external API, /api/v1/*: finished meetings, their files and their
YouTube links, for another server. Authenticated only by a named key (api/keys.py),
never by the panel's HC_API_TOKEN. A meeting the key may not see is a 404."""

from __future__ import annotations

import base64
import html
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
)
from fastapi.routing import APIRoute
from pydantic import BaseModel

from archive import keep as archive_keep
from core.config import get_settings
from core.logging import get_logger
from core.models import JobRecord
from core.timeline import fmt_clock
from core.version import PIPELINE_VERSION
from ledger.uploads import get_ledger
from publish import describe
from publish import series as team_series

from . import changes, keys, limits
from .jobs import is_valid_job_id, job_store

logger = get_logger(__name__)

API_VERSION = 1
GONE = "files removed by the retention policy; YouTube links are still in /api/v1/meetings/{id}"
MAX_LIMIT = 200


UNAUTHORIZED = {"error_code": "unauthorized", "message": "missing, wrong or revoked API key"}


def _supplied_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key")


def require_key(request: Request) -> dict:
    """The key the gate (V1Route) already checked for this request."""
    rec = getattr(request.state, "key", None)
    if rec is None:
        raise HTTPException(status_code=401, detail=UNAUTHORIZED)
    return rec


class CountedFile(FileResponse):
    """A file answer that counts the bytes really sent (a Range request sends
    less) and tells `on_done` when the download ends, however it ends."""

    def __init__(self, *args, on_done, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._on_done = on_done

    async def __call__(self, scope, receive, send) -> None:
        sent, announced = 0, 0

        async def counting(message) -> None:
            nonlocal sent, announced
            if message["type"] == "http.response.start":
                for k, v in message.get("headers", []):
                    if k.lower() == b"content-length":
                        announced = int(v)
            elif message["type"] == "http.response.body":
                sent += len(message.get("body", b""))
            elif message["type"] == "http.response.pathsend":
                sent += announced
            await send(message)

        try:
            await super().__call__(scope, receive, counting)
        finally:
            self._on_done(sent)


def _error(status: int, code: str, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"detail": {"error_code": code, "message": message}}, status_code=status, headers=headers)


async def _gate(request: Request, inner):
    """Every /api/v1 answer goes through here: the per-IP guess lock, the named
    key, its IP allowlist and rate limits, JSON errors without stack traces,
    X-RateLimit headers, no-store, and the audit line."""
    ip = limits.client_ip(request)
    path = request.url.path
    is_download = "/files/" in path
    rec: dict | None = None
    rate: dict | None = None
    started = False
    try:
        limits.check_ip(ip)
        rec = keys.authenticate(_supplied_key(request))
        if rec is None:
            rate = limits.note_failure(ip)
            resp = _error(401, "unauthorized", UNAUTHORIZED["message"])
        elif not limits.ip_allowed(rec, ip):
            resp = _error(403, "ip_not_allowed", "this key may not be used from this address")
        else:
            request.state.key = rec
            limits.touch(rec, ip)
            if is_download:
                limits.start_download(rec)
                started = True
                rate = limits.window_headers(rec)
            else:
                rate = limits.take_request(rec)
            resp = await _call(request, inner)
    except limits.Limited as exc:
        resp = _error(429, exc.code, exc.message, {"Retry-After": str(exc.retry_after)})
        rate = {**(rate or {"limit": 0}), "remaining": 0, "reset": exc.retry_after}
    if started and not isinstance(resp, CountedFile):
        limits.cancel_download(rec)
    if rate:
        resp.headers["X-RateLimit-Limit"] = str(rate["limit"])
        resp.headers["X-RateLimit-Remaining"] = str(rate["remaining"])
        resp.headers["X-RateLimit-Reset"] = str(rate["reset"])
    resp.headers["X-Content-Type-Options"] = "nosniff"
    if not isinstance(resp, CountedFile):
        resp.headers["Cache-Control"] = "no-store"
        limits.audit(rec, ip, path, resp.status_code, len(getattr(resp, "body", b"") or b""), download=is_download)
    return resp


async def _call(request: Request, inner):
    try:
        return await inner(request)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {"error_code": "error", "message": str(exc.detail)}
        return JSONResponse({"detail": detail}, status_code=exc.status_code, headers=exc.headers)
    except RequestValidationError as exc:
        errors = [{"where": ".".join(str(x) for x in e.get("loc", ())), "message": e.get("msg", "")}
                  for e in exc.errors()]
        return JSONResponse({"detail": {"error_code": "bad_request", "message": "invalid parameters",
                                        "errors": errors}}, status_code=422)
    except Exception:
        logger.exception("external api: unhandled error on %s", request.url.path)
        return _error(500, "internal", "internal error")


class V1Route(APIRoute):
    def get_route_handler(self):
        inner = super().get_route_handler()

        async def handler(request: Request):
            return await _gate(request, inner)

        return handler


Rec = Annotated[dict, Depends(require_key)]
router = APIRouter(prefix="/api/v1", route_class=V1Route)


def _ok(**body: Any) -> dict:
    return {"api_version": API_VERSION, **body}


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail={"error_code": "not_found", "message": "no such meeting"})


# ------------------------------------------------------------------ helpers


def _iso(value) -> str | None:
    return value.isoformat() if value is not None else None


def _gone_job(job_id: str) -> JobRecord | None:
    """A finished meeting whose job folder was cleaned up: what the archive keeps of it, for good."""
    kept = _safe(archive_keep.known, job_id)
    return archive_keep.as_job(kept, kept["videos"]) if kept else None


def _visible_jobs(rec: dict) -> list[JobRecord]:
    out = []
    here = set()
    for job_id in job_store.list_ids():
        try:
            job = job_store.get(job_id)
        except Exception as exc:  # noqa: BLE001 — one unreadable job.json must not break the list
            logger.warning("external api: unreadable job %s: %s", job_id, exc)
            continue
        here.add(job_id)
        if job is not None and keys.can_see(rec, job):
            out.append(job)
    out += [job for job in _safe(archive_keep.gone_jobs, here) or [] if keys.can_see(rec, job)]
    out.sort(key=lambda j: (_iso(j.created_at) or "", j.job_id), reverse=True)
    return out


def _job_for(rec: dict, job_id: str) -> JobRecord:
    job = (job_store.get(job_id) or _gone_job(job_id)) if is_valid_job_id(job_id) else None
    if job is None or not keys.can_see(rec, job):
        raise _not_found()
    return job


def _encode(*parts: str) -> str:
    return base64.urlsafe_b64encode("\x00".join(parts).encode()).decode()


def _decode(cursor: str | None) -> tuple[str, ...] | None:
    if not cursor:
        return None
    try:
        parts = tuple(base64.urlsafe_b64decode(cursor.encode()).decode().split("\x00"))
        if len(parts) != 2:
            raise ValueError("cursor")
        return parts
    except Exception:  # noqa: BLE001
        raise HTTPException(status_code=400, detail={"error_code": "bad_cursor", "message": "bad cursor"}) from None


def _page(items: list, sort_key, limit: int, cursor: str | None) -> tuple[list, str | None]:
    """`items` newest first; sort_key(item) -> (timestamp, id). Keyset paging."""
    after = _decode(cursor)
    if after is not None:
        items = [i for i in items if tuple(sort_key(i)) < after]
    page = items[:limit]
    nxt = _encode(*sort_key(page[-1])) if len(items) > limit and page else None
    return page, nxt


def _since_ok(value: str | None, since: str | None) -> bool:
    return not since or bool(value and value >= since)


def _check_since(since: str | None) -> str | None:
    if not since:
        return None
    if not re.match(r"^\d{4}-\d{2}-\d{2}", since):
        raise HTTPException(status_code=400, detail={"error_code": "bad_since", "message": "since must be ISO"})
    return since


def _team_filter(team: str | None) -> str | None:
    if not team:
        return None
    row = team_series.lookup_key(team)
    return row.key if row else team_series.series_key(team) or team.strip().lower()


def _upload_row(u) -> dict:
    return {"kind": u.kind, "short": u.index, "url": u.url, "video_id": u.video_id, "title": u.title,
            "privacy": u.privacy, "publish_at": u.publish_at, "scheduled": bool(u.publish_at),
            "posted_at": u.posted_at, "meeting_id": u.job_id}


def _posted_rows(job: JobRecord) -> list[dict]:
    rows = [_upload_row(u) for u in get_ledger().posted() if u.job_id == job.job_id and u.url]
    seen = {(r["kind"], r["short"]) for r in rows}

    def add(kind, index, y):
        if y is not None and y.url and (kind, index) not in seen:
            rows.append({"kind": kind, "short": index, "url": y.url, "video_id": y.video_id, "title": y.title,
                         "privacy": "", "publish_at": getattr(y, "publish_at", None),
                         "scheduled": bool(getattr(y, "publish_at", None)), "posted_at": None,
                         "meeting_id": job.job_id})

    if job.youtube_url and ("full", None) not in seen and job.youtube_status == "published":
        rows.append({"kind": "full", "short": None, "url": job.youtube_url, "video_id": job.youtube_video_id,
                     "title": "", "privacy": "", "publish_at": None, "scheduled": False, "posted_at": None,
                     "meeting_id": job.job_id})
    for i, y in job.youtube_shorts.items():
        if y.status == "published":
            add("short", i, y)
    for i, y in job.youtube_topics.items():
        if y.status == "published":
            add("topic", i, y)
    return rows


def youtube_block(job: JobRecord) -> dict:
    rows = _posted_rows(job)
    full = next((r["url"] for r in rows if r["kind"] == "full"), None)
    shorts = sorted((r for r in rows if r["kind"] == "short"), key=lambda r: r["short"] or 0)
    topics = sorted((r for r in rows if r["kind"] == "topic"), key=lambda r: r["short"] or 0)
    return {"full": full,
            "shorts": [{"index": r["short"], "url": r["url"], "title": r["title"]} for r in shorts],
            "topics": [{"index": r["short"], "url": r["url"], "title": r["title"]} for r in topics]}


_KINDS = (
    (re.compile(r"^final\.mp4$"), "full"),
    (re.compile(r"^highlights\.mp4$"), "highlights"),
    (re.compile(r"^shorts/short_\d+\.mp4$"), "short"),
    (re.compile(r"^topic/topic_\d+\.mp4$"), "topic"),
    (re.compile(r"^transcript_clean\.(txt|json)$"), "transcript"),
    (re.compile(r"^chapters\.txt$"), "chapters"),
    (re.compile(r"^thumbnails/[^/]+\.(jpg|jpeg|png)$"), "thumbnail"),
)
_MEDIA = {".mp4": "video/mp4", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
          ".txt": "text/plain; charset=utf-8", ".json": "application/json", ".srt": "text/plain; charset=utf-8"}


def classify(name: str) -> str | None:
    for pattern, kind in _KINDS:
        if pattern.match(name):
            return kind
    return None


def _job_dir(job: JobRecord) -> Path:
    return get_settings().jobs_dir / job.job_id


def _safe_path(job: JobRecord, rel: str) -> Path | None:
    base = _job_dir(job).resolve()
    try:
        path = (base / rel).resolve()
    except (OSError, ValueError):
        return None
    return path if base in path.parents else None


def _download_url(job: JobRecord, name: str) -> str:
    base = (get_settings().public_base_url or "").rstrip("/")
    return f"{base}/api/v1/meetings/{job.job_id}/files/{name}"


def meeting_url(job: JobRecord) -> str:
    base = (get_settings().public_base_url or "").rstrip("/")
    return f"{base}/api/v1/meetings/{job.job_id}"


def file_list(job: JobRecord) -> list[dict]:
    manifest = _read_json(_job_dir(job) / "manifest.json")
    hashes = {}
    names = dict.fromkeys(n for n, i in job.artifacts.items() if i.status == "ok" and classify(n))
    thumbs = _job_dir(job) / "thumbnails"
    if not job.files_deleted and thumbs.is_dir():
        for p in sorted(thumbs.iterdir()):
            if classify(f"thumbnails/{p.name}") and f"thumbnails/{p.name}" not in names:
                names[f"thumbnails/{p.name}"] = None
    if isinstance(manifest, dict):
        for row in manifest.get("artifacts") or []:
            if isinstance(row, dict) and row.get("name"):
                hashes[row["name"]] = row.get("sha256")
    out = []
    for name in names:
        info = job.artifacts.get(name)
        path = _safe_path(job, info.path if info else name)
        there = bool(path and path.is_file() and not job.files_deleted and (info is None or info.on_disk))
        size = info.bytes if info and info.bytes is not None else (path.stat().st_size if there else None)
        out.append({"name": name, "kind": classify(name), "size": size,
                    "duration_s": info.duration_s if info else None,
                    "sha256": (info.sha256 if info else None) or hashes.get(name),
                    "available": there, "url": _download_url(job, name) if there else None})
    return out


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _final_duration(job: JobRecord) -> float | None:
    info = job.artifacts.get("final.mp4")
    return info.duration_s if info else None


def _files_available(job: JobRecord) -> bool:
    if job.files_deleted:
        return False
    info = job.artifacts.get("final.mp4")
    return bool(info and info.on_disk)


def _count(job: JobRecord, pattern: str) -> int:
    return sum(1 for n, i in job.artifacts.items() if re.match(pattern, n) and i.status == "ok")


def _safe(fn, job):
    try:
        return fn(job)
    except Exception:  # noqa: BLE001 — a missing file must not break the answer
        logger.warning("external api: %s failed for %s", getattr(fn, "__name__", fn), getattr(job, "job_id", "the archive"))
        return None


def meeting_summary(job: JobRecord) -> dict:
    return {
        "id": job.job_id,
        "title": job.title,
        "team": {"key": keys.job_team_key(job), "label": _safe(keys.job_team_label, job)},
        "meeting_date": job.meeting_date,
        "duration_s": _final_duration(job),
        "created_at": _iso(job.created_at),
        "updated_at": _iso(job.updated_at),
        "files_available": _files_available(job),
        "counts": {"shorts": _count(job, r"^shorts/short_\d+\.mp4$"),
                   "topics": _count(job, r"^topic/topic_\d+\.mp4$")},
        "youtube": youtube_block(job),
    }


def _chapters(job: JobRecord) -> list[dict]:
    text = _safe(describe._chapters_text, job) or ""
    out = []
    for line in text.splitlines():
        m = re.match(r"^((?:\d+:)?\d{1,2}:\d{2})\s+(.*)$", line.strip())
        if m:
            secs = 0
            for part in m.group(1).split(":"):
                secs = secs * 60 + int(part)
            out.append({"t": secs, "clock": m.group(1), "title": m.group(2)})
    return out


def _index_of(name: str) -> int | None:
    m = re.search(r"_(\d+)\.mp4$", name)
    return int(m.group(1)) if m else None


def _from_the_archive(job: JobRecord, detail: dict) -> dict:
    """meeting_detail() of a job whose files are gone: the words its videos went up with and the
    clips' hooks and times are read from the archive instead of its files."""
    kept = _safe(archive_keep.known, job.job_id)
    if kept is None:
        return detail
    videos = {(v["kind"], v["idx"]): v for v in kept["videos"]}
    reels = {r["idx"]: r for r in kept["reels"]}
    full = videos.get(("full", 0)) or {}
    for clip in detail["shorts"]:
        reel = reels.get(clip["index"]) or {}
        clip.update(title=clip["title"] or reel.get("title"), hook=clip["hook"] or reel.get("hook"),
                    screen_hook=clip["screen_hook"] or reel.get("hook"),
                    clip={"start": reel.get("source_start"), "end": reel.get("source_end")})
    for cut in detail["topics"]:
        cut["hook"] = cut["hook"] or (videos.get(("topic", cut["index"])) or {}).get("hook")
    chapters = [{"t": round(at), "clock": fmt_clock(round(at)), "title": title}
                for at, title in json.loads(kept["chapters"] or "[]")]
    return {**detail, "youtube_title": full.get("title") or detail["youtube_title"],
            "youtube_description": full.get("description"), "chapters": detail["chapters"] or chapters,
            "hooks": [clip["hook"] for clip in detail["shorts"] if clip["hook"]]}


def meeting_detail(job: JobRecord) -> dict:
    d = _job_dir(job)
    manifest = _read_json(d / "manifest.json")
    manifest = manifest if isinstance(manifest, dict) else {}
    short_rows = {Path(r.get("file", "")).name: r for r in (_read_json(d / "shorts" / "shorts.json") or [])
                  if isinstance(r, dict)}
    topic_rows = {Path(r.get("file", "")).name: r for r in manifest.get("topics") or [] if isinstance(r, dict)}
    yt = youtube_block(job)
    yt_short = {s["index"]: s for s in yt["shorts"]}
    yt_topic = {s["index"]: s for s in yt["topics"]}
    shorts, topics = [], []
    for name in job.artifacts:
        if re.match(r"^shorts/short_\d+\.mp4$", name):
            i, row = _index_of(name), short_rows.get(Path(name).name, {})
            shorts.append({"index": i, "file": name, "title": row.get("title") or (yt_short.get(i) or {}).get("title"),
                           "hook": row.get("hook"), "screen_hook": row.get("screen_hook_shown"),
                           "clip": {"start": row.get("source_start"), "end": row.get("source_end")},
                           "duration_s": job.artifacts[name].duration_s or row.get("duration_s"),
                           "length_type": row.get("length_type") or "standard",
                           "youtube_url": (yt_short.get(i) or {}).get("url")})
        elif re.match(r"^topic/topic_\d+\.mp4$", name):
            i, row = _index_of(name), topic_rows.get(Path(name).name, {})
            topics.append({"index": i, "file": name, "title": row.get("title") or (yt_topic.get(i) or {}).get("title"),
                           "hook": row.get("hook"), "duration_s": job.artifacts[name].duration_s or row.get("duration_s"),
                           "youtube_url": (yt_topic.get(i) or {}).get("url")})
    shorts.sort(key=lambda s: s["index"] or 0)
    topics.sort(key=lambda s: s["index"] or 0)
    here = d.is_dir() and not job.files_deleted  # else only its record is left
    detail = {
        **meeting_summary(job),
        "youtube_title": _safe(describe.full_title, job),
        "youtube_description": _safe(describe.full_description, job) if here else None,
        "chapters": _chapters(job),
        "summary": manifest.get("summary"),
        "hooks": [s["hook"] for s in shorts if s.get("hook")],
        "files": file_list(job),
        "shorts": shorts,
        "topics": topics,
        "youtube_videos": _posted_rows(job),
        "files_note": None if _files_available(job) else GONE.replace("{id}", job.job_id),
    }
    return detail if here else _from_the_archive(job, detail)


# ------------------------------------------------------------------ routes


@lru_cache
def _git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, check=False,
                             cwd=Path(__file__).resolve().parent.parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@router.get("/health")
def health(rec: Rec) -> dict:
    return _ok(ok=True, key={"id": rec["id"], "name": rec["name"]}, version=PIPELINE_VERSION, git=_git_sha())


@router.get("/meetings")
def list_meetings(rec: Rec, since: str | None = None, team: str | None = None,
                  limit: int = Query(50, ge=1, le=MAX_LIMIT), cursor: str | None = None) -> dict:
    since, wanted = _check_since(since), _team_filter(team)
    jobs = [j for j in _visible_jobs(rec)
            if _since_ok(_iso(j.created_at), since) and (not wanted or keys.job_team_key(j) == wanted)]
    page, nxt = _page(jobs, lambda j: (_iso(j.created_at) or "", j.job_id), limit, cursor)
    return _ok(meetings=[meeting_summary(j) for j in page], next_cursor=nxt)


@router.get("/meetings/{job_id}")
def get_meeting(job_id: str, rec: Rec) -> dict:
    return _ok(meeting=meeting_detail(_job_for(rec, job_id)))


@router.get("/meetings/{job_id}/files/{name:path}")
def get_file(job_id: str, name: str, rec: Rec, request: Request):
    job = _job_for(rec, job_id)
    if ".." in name.split("/") or name.startswith(("/", "\\")) or "\\" in name or classify(name) is None:
        raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "no such file"})
    info = job.artifacts.get(name)
    path = _safe_path(job, info.path if info else name)
    if job.files_deleted or path is None or not path.is_file():
        if job.files_deleted or info is not None:
            raise HTTPException(status_code=404, detail={"error_code": "files_removed",
                                                         "message": GONE.replace("{id}", job.job_id)})
        raise HTTPException(status_code=404, detail={"error_code": "not_found", "message": "no such file"})
    ip = limits.client_ip(request)

    def done(nbytes: int) -> None:
        limits.finish_download(rec, nbytes)
        limits.audit(rec, ip, request.url.path, 200, nbytes, download=True)

    return CountedFile(path, media_type=_MEDIA.get(path.suffix.lower(), "application/octet-stream"),
                       filename=path.name, content_disposition_type="attachment", on_done=done)


def _srt_time(t: float) -> str:
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


@router.get("/meetings/{job_id}/transcript")
def get_transcript(job_id: str, rec: Rec, format: str = Query("txt", pattern="^(txt|json|srt)$")):
    job = _job_for(rec, job_id)
    d = _job_dir(job)
    json_path, txt_path = d / "transcript_clean.json", d / "transcript_clean.txt"
    gone = HTTPException(status_code=404, detail={
        "error_code": "files_removed" if job.files_deleted else "not_found",
        "message": GONE.replace("{id}", job.job_id) if job.files_deleted else "transcript not available"})
    if job.files_deleted:
        raise gone
    if format == "txt":
        if not txt_path.is_file():
            raise gone
        return PlainTextResponse(txt_path.read_text(encoding="utf-8"))
    data = _read_json(json_path)
    if not isinstance(data, dict):
        raise gone
    if format == "json":
        return _ok(meeting_id=job.job_id, **data)
    lines = [ln for ln in data.get("lines") or [] if isinstance(ln, dict) and "start" in ln]
    blocks = []
    for n, ln in enumerate(lines, 1):
        end = ln.get("end")
        if end is None:
            end = lines[n]["start"] if n < len(lines) else ln["start"] + 3
        who = f"{ln['speaker']}: " if ln.get("speaker") else ""
        blocks.append(f"{n}\n{_srt_time(ln['start'])} --> {_srt_time(max(end, ln['start'] + 0.5))}\n"
                      f"{who}{ln.get('text', '')}\n")
    return PlainTextResponse("\n".join(blocks), media_type="application/x-subrip")


@router.get("/youtube")
def list_youtube(rec: Rec, since: str | None = None, kind: str | None = Query(
        None, pattern="^(full|short|topic)$"), team: str | None = None,
        limit: int = Query(50, ge=1, le=MAX_LIMIT), cursor: str | None = None) -> dict:
    since, wanted = _check_since(since), _team_filter(team)
    cache: dict[str, JobRecord | None] = {}
    rows = []
    for u in get_ledger().posted():
        if not u.url or (kind and u.kind != kind) or not _since_ok(u.posted_at, since):
            continue
        if u.job_id not in cache:
            job = (job_store.get(u.job_id) or _gone_job(u.job_id)) if is_valid_job_id(u.job_id) else None
            cache[u.job_id] = job if job is not None and keys.can_see(rec, job) else None
        job = cache[u.job_id]
        if job is None or (wanted and keys.job_team_key(job) != wanted):
            continue
        rows.append({**_upload_row(u), "meeting_title": job.title,
                     "team": {"key": keys.job_team_key(job), "label": _safe(keys.job_team_label, job)}})
    page, nxt = _page(rows, lambda r: (r["posted_at"] or "", r["video_id"] or r["url"]), limit, cursor)
    return _ok(videos=page, next_cursor=nxt)


# ------------------------------------------------------------------ the guide (public)

docs_router = APIRouter()
GUIDE = Path(__file__).resolve().parent.parent / "docs" / "external-api.md"


def _inline(text: str) -> str:
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+|#[^)\s]*)\)", r'<a href="\2">\1</a>', text)


def render_markdown(md: str) -> str:
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            out.append("<pre><code>" + html.escape("\n".join(block)) + "</code></pre>")
        elif m := re.match(r"^(#{1,4})\s+(.*)$", line):
            n = len(m.group(1))
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s:|-]+\|?$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            i -= 1
            head, body = rows[0], rows[1:]
            out.append("<table><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in head) + "</tr>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</table>")
        elif re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]))
                i += 1
            i -= 1
            out.append("<ul>" + "".join(f"<li>{_inline(t)}</li>" for t in items) + "</ul>")
        elif line.strip():
            para = [line]
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(```|#|\||\s*[-*]\s)", lines[i + 1]):
                i += 1
                para.append(lines[i])
            out.append(f"<p>{_inline(' '.join(para))}</p>")
        i += 1
    return "\n".join(out)


@docs_router.get("/api/v1/docs", response_class=HTMLResponse)
def docs() -> HTMLResponse:
    """The hand-off guide, public (no key): the owner sends this link with a key."""
    try:
        body = render_markdown(GUIDE.read_text(encoding="utf-8"))
    except OSError:
        raise HTTPException(status_code=404, detail="guide not found") from None
    page = ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>Meetings API guide</title>"
            "<style>body{font:16px/1.55 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px;color:#1a1a1a}"
            "pre{background:#f4f4f6;padding:12px;overflow:auto;border-radius:6px}code{font-family:ui-monospace,monospace;"
            "font-size:.92em}table{border-collapse:collapse;display:block;overflow:auto}td,th{border:1px solid #ccc;"
            "padding:4px 8px;text-align:left}@media(prefers-color-scheme:dark){body{background:#16161a;color:#e8e8ea}"
            "pre{background:#23232a}td,th{border-color:#444}a{color:#8ab4ff}}</style></head><body>"
            f"{body}</body></html>")
    return HTMLResponse(page)


# ------------------------------------------------------------------ panel: manage keys (behind HC_API_TOKEN)

admin_router = APIRouter()


class KeyBody(BaseModel):
    name: str = ""
    teams: list[str] = []
    all_teams: bool = False
    include_private: bool = False
    notify_url: str | None = None


class KeyEdit(BaseModel):
    name: str | None = None
    teams: list[str] | None = None
    all_teams: bool | None = None
    include_private: bool | None = None
    notify_url: str | None = None
    clear_notify_url: bool = False
    rate_per_min: float | None = None  # 0 = the default
    downloads_per_hour: float | None = None
    gb_per_day: float | None = None
    ip_allowlist: str | None = None  # comma-separated; empty = any address


def _bad(exc: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


@admin_router.get("/api-keys")
def panel_list_keys() -> dict:
    from . import notify

    last = notify.last_status()
    return {"keys": [{**k, "last_delivery": last.get(k["id"]), "usage": limits.stats(k["id"]),
                      "limits": limits.limits_of(k)} for k in keys.list_keys()],
            "failed_auth_24h": limits.failed_recent(), "guide_url": "/api/v1/docs"}


@admin_router.post("/api-keys")
def panel_create_key(body: KeyBody, request: Request) -> dict:
    try:
        made = keys.create(body.name, body.teams, body.include_private, all_teams=body.all_teams,
                           notify_url=body.notify_url)
    except keys.KeyProblem as exc:
        raise _bad(exc) from None
    changes.log(changes.who(request), "key", "An access key for another program was made", private=True)
    return made


@admin_router.post("/api-keys/{key_id}")
def panel_edit_key(key_id: str, body: KeyEdit, request: Request) -> dict:
    try:
        url = None if body.clear_notify_url else (body.notify_url if body.notify_url is not None else ...)
        rec = keys.update(key_id, name=body.name, teams=body.teams, all_teams=body.all_teams,
                          include_private=body.include_private, notify_url=url, rate_per_min=body.rate_per_min,
                          downloads_per_hour=body.downloads_per_hour, gb_per_day=body.gb_per_day,
                          ip_allowlist=body.ip_allowlist)
    except keys.KeyProblem as exc:
        raise _bad(exc) from None
    if rec is None:
        raise HTTPException(status_code=404, detail="No such key.")
    changes.log(changes.who(request), "key", "An access key was changed", private=True)
    return {"record": rec}


@admin_router.post("/api-keys/{key_id}/revoke")
def panel_revoke_key(key_id: str, request: Request) -> dict:
    if not keys.revoke(key_id):
        raise HTTPException(status_code=404, detail="No such key, or it is already revoked.")
    changes.log(changes.who(request), "key", "An access key was switched off", private=True)
    return {"revoked": True}


@admin_router.post("/api-keys/{key_id}/delete")
def panel_delete_key(key_id: str, request: Request) -> dict:
    """Remove a key from the list for good; an active key stops working at once."""
    if not keys.delete(key_id):
        raise HTTPException(status_code=404, detail="No such key.")
    changes.log(changes.who(request), "key", "An access key was deleted", private=True)
    return {"deleted": True}


@admin_router.post("/api-keys/{key_id}/rotate")
def panel_rotate_key(key_id: str, request: Request) -> dict:
    made = keys.rotate(key_id)
    if made is None:
        raise HTTPException(status_code=404, detail="No such key, or it is already revoked.")
    changes.log(changes.who(request), "key", "An access key was replaced by a new one", private=True)
    return made


@admin_router.post("/api-keys/{key_id}/test")
def panel_test_key(key_id: str) -> dict:
    from . import notify

    try:
        return {"last_delivery": notify.send_test(key_id)}
    except keys.KeyProblem as exc:
        raise _bad(exc) from None
