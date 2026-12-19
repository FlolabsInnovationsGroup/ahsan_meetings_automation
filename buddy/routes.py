"""The buddy's HTTP side, under /buddy. Reached only over the internal network (never through Caddy)."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field

from publish import settings as publishing

from . import reels, signing
from .errors import BuddyError, error_body
from .registration import load_manifest
from .runtime import Runtime, get_runtime

log = logging.getLogger("buddy.routes")


class _BuddyRoute(APIRoute):
    """Answers every failure in the buddy error shape, whatever the app's own handlers do."""

    def get_route_handler(self):
        original = super().get_route_handler()

        async def handler(request: Request):
            rid = request.headers.get("x-request-id") or str(uuid.uuid4())
            request.state.request_id = rid
            try:
                return await original(request)
            except BuddyError as exc:
                return JSONResponse(error_body(exc.code, exc.message, rid), status_code=exc.status)
            except RequestValidationError:
                return JSONResponse(error_body("INVALID_INPUT", "The request body is not valid.", rid),
                                    status_code=400)
            except Exception:
                log.exception("unhandled error")
                return JSONResponse(error_body("INTERNAL_ERROR", "Something went wrong on our side.", rid),
                                    status_code=500)

        return handler


router = APIRouter(prefix="/buddy", route_class=_BuddyRoute)


def rt_of() -> Runtime:
    try:
        return get_runtime()
    except Exception as exc:
        log.exception("buddy runtime unavailable")
        raise BuddyError("UNAVAILABLE", "The buddy side is not available.") from exc


def authed(request: Request) -> dict:
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer ") or not header[7:].strip():
        raise BuddyError("UNAUTHENTICATED", "A call token is required.")
    return rt_of().verifier.verify(header[7:].strip())


Claims = Annotated[dict, Depends(authed)]


class ToolRequest(BaseModel):
    input: dict = Field(default_factory=dict)


@router.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@router.get("/readyz")
def readyz() -> dict:
    rt = rt_of()
    return {"status": "ready", "registered": rt.registered}


@router.get("/.well-known/buddy.json")
def manifest(_claims: Claims) -> dict:
    return load_manifest()


@router.post("/events")
def receive_event(event: dict, _claims: Claims) -> dict:
    return {"status": "ok", "result": {"recorded": False, "note": "the Editor subscribes to nothing"}}


def _envelope(result: dict, request: Request) -> dict:
    return {"status": "ok", "result": result, "cards": [], "evidence": [], "confidence": None,
            "abstain_reason": None, "action_proposals": [],
            "usage": {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0},
            "job": None, "request_id": request.state.request_id}


@router.post("/tools/{name}")
def call_tool(name: str, body: ToolRequest, request: Request, claims: Claims) -> dict:
    if name not in ("list_reels", "get_reel"):
        raise BuddyError("NOT_FOUND", f"There is no tool called {name}.")
    if f"tool:{name}" not in (claims.get("scopes") or []):
        raise BuddyError("ACCESS_DENIED", "This caller is not allowed to do that.")
    args = body.input
    if name == "list_reels":
        since, limit = args.get("since"), args.get("limit")
        if since is not None and not isinstance(since, str):
            raise BuddyError("INVALID_INPUT", "since must be a string.")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100):
            raise BuddyError("INVALID_INPUT", "limit must be a whole number from 1 to 100.")
        return _envelope({"reels": [r.summary() for r in reels.list_reels(since, limit)]}, request)
    reel_id = args.get("reel_id")
    if not isinstance(reel_id, str) or not reel_id:
        raise BuddyError("INVALID_INPUT", "reel_id is required.")
    return _envelope(_reel_detail(reels.find_reel(reel_id)), request)


def _reel_detail(reel: reels.Reel) -> dict:
    rt = rt_of()
    path = reels.short_path(reel.job.job_id, reel.index)
    try:
        size = path.stat().st_size
        sha = reels.sha256_of(path)
    except OSError as exc:
        raise BuddyError("NOT_FOUND", "There is no such reel.") from exc
    base = rt.settings.base_url
    ttl = publishing.current().buddy_link_minutes * 60
    token, expires = signing.sign(rt.file_key, reel.job.job_id, reel.index, "mp4", ttl_s=ttl)
    srt = None
    if reels.short_path(reel.job.job_id, reel.index, "srt").is_file():
        srt = f"{base}/files/{signing.sign(rt.file_key, reel.job.job_id, reel.index, 'srt', ttl_s=ttl)[0]}"
    return {
        **reel.summary(),
        "download_url": f"{base}/files/{token}",
        "download_expires_at": datetime.fromtimestamp(expires, UTC).isoformat().replace("+00:00", "Z"),
        "sha256": sha,
        "size_bytes": size,
        "captions_srt_url": srt,
        "transcript_excerpt": reels.transcript_excerpt(reel),
        "description": reels.description_of(reel),
    }


@router.get("/files/{token}")
def download(token: str):
    """The signature is the only credential. Re-checks the meeting every time (the list can change in 15 min)."""
    rt = rt_of()
    job_id, index, kind = signing.verify(rt.file_key, token)
    reel = reels.find_reel(reels.reel_id_of(job_id, index))  # never-post / unfinished / gone: 404
    path = reels.short_path(reel.job.job_id, reel.index, kind)
    if not path.is_file():
        raise BuddyError("NOT_FOUND", "That file is not on the server any more.")
    media = "video/mp4" if kind == "mp4" else "application/x-subrip"
    return FileResponse(path, media_type=media, filename=f"{reel.reel_id.replace(':', '_')}.{kind}")


# ---- keeps the app from answering /buddy/* when the request came through Caddy ----

PROXY_HEADERS = (b"x-forwarded-for", b"x-forwarded-host", b"x-forwarded-proto", b"forwarded", b"x-real-ip")


class InternalOnly:
    """Pure ASGI middleware: /buddy/* requests that carry a proxy's forwarding headers are refused with 404.

    Caddy adds X-Forwarded-For/Host/Proto to everything it proxies; the hub and the other buddies reach the app
    directly over the flobrain network and send none of them. (Caddy also 404s /buddy/* itself.)
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        buddy_path = scope["type"] in ("http", "websocket") and (scope["path"] == "/buddy" or scope["path"].startswith("/buddy/"))
        if buddy_path and any(name in PROXY_HEADERS for name, _ in scope.get("headers", [])):
            if scope["type"] == "http":
                await JSONResponse({"detail": "Not Found"}, status_code=404)(scope, receive, send)
            else:
                await send({"type": "websocket.close", "code": 1008})
            return
        await self.app(scope, receive, send)


