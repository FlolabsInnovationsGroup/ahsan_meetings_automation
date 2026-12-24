"""The buddy's HTTP side, under /buddy. Reached only over the internal network (never through Caddy)."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, date, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.routing import APIRoute
from pydantic import BaseModel, Field

from api import changes
from archive import keep as archive_keep
from autopilot import notes as ai_notes_store
from ledger.audit import Who
from publish import experiments
from publish import settings as publishing
from reels import shelf

from . import chatbot, outside_settings, outside_tests, reels, repeats, signing, stats
from .console import console
from .errors import BuddyError, error_body
from .paging import CURSOR_MOST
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
    conversation: dict | None = None  # for `chat`: {id, history} of the program that asks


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


def _text(args: dict, name: str, most: int, *, required: bool = False) -> str | None:
    value = args.get(name)
    if value is None and not required:
        return None
    if not isinstance(value, str) or (required and not value.strip()):
        raise BuddyError("INVALID_INPUT", f"{name} is required." if required else f"{name} must be a string.")
    if len(value) > most:
        raise BuddyError("INVALID_INPUT", f"{name} is too long (at most {most} characters).")
    return value


def _paged(args: dict, top: int) -> dict:
    """The inputs every list takes: since, limit and cursor."""
    limit = args.get("limit")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= top):
        raise BuddyError("INVALID_INPUT", f"limit must be a whole number from 1 to {top}.")
    return {"since": _text(args, "since", 64), "limit": limit, "cursor": _text(args, "cursor", CURSOR_MOST)}


def _listed(name: str, found: tuple[list[dict], str | None]) -> dict:
    return {name: found[0], "next_cursor": found[1]}


# ---- the tools: each takes (its input, the call token's claims) and answers with its result ----


def _list_reels(args: dict, _claims: dict) -> dict:
    return _listed("reels", reels.list_reels(**_paged(args, 100), changed_since=_text(args, "changed_since", 64)))


def _get_reel(args: dict, _claims: dict) -> dict:
    variant = args.get("variant", reels.YOUTUBE)
    if variant not in reels.VARIANTS:
        raise BuddyError("INVALID_INPUT", f"variant must be one of {', '.join(reels.VARIANTS)}.")
    row = reels.on_shelf(reels.find_reel(_text(args, "reel_id", 200, required=True)))
    found = reels.detail(row, variant)
    rt = rt_of()
    ttl = publishing.current().buddy_link_minutes * 60

    def link(kind: str) -> tuple[str, float]:
        token, expires = signing.sign(rt.file_key, row["job_id"], row["idx"], kind, ttl_s=ttl)
        return f"{rt.settings.base_url}/files/{token}", expires

    url, expires = link("clean" if variant == reels.CLEAN else "mp4")
    return {**found, "download_url": url,
            "download_expires_at": datetime.fromtimestamp(expires, UTC).isoformat().replace("+00:00", "Z"),
            "captions_srt_url": link("srt")[0] if shelf.path_of(row, "srt") is not None else None}


def _check_reel(args: dict, _claims: dict) -> dict:
    return reels.check_reel(_text(args, "reel_id", 200, required=True))


def _list_video_stats(args: dict, _claims: dict) -> dict:
    return _listed("videos", stats.list_video_stats(**_paged(args, 500), changed_since=_text(args, "changed_since", 64)))


def _get_channel_stats(_args: dict, _claims: dict) -> dict:
    return stats.get_channel_stats()


def _list_meetings(args: dict, _claims: dict) -> dict:
    return _listed("meetings", stats.list_meetings(**_paged(args, 200)))


def _day(args: dict) -> str | None:
    raw = _text(args, "since", 64)
    try:
        return date.fromisoformat(raw).isoformat() if raw else None
    except ValueError as exc:
        raise BuddyError("INVALID_INPUT", "since must be a date such as 2026-12-01.") from exc


def _get_video_days(args: dict, _claims: dict) -> dict:
    ids = args.get("video_ids")
    if not isinstance(ids, list) or not 1 <= len(ids) <= 50 or not all(isinstance(i, str) for i in ids):
        raise BuddyError("INVALID_INPUT", "video_ids must be a list of 1 to 50 video ids.")
    return stats.get_video_days(ids, _day(args))


def _get_video_detail(args: dict, _claims: dict) -> dict:
    return stats.get_video_detail(_text(args, "video_id", 64, required=True))


def _list_search_terms(args: dict, _claims: dict) -> dict:
    page = _paged(args, 100)
    return stats.list_search_terms(_day(args), page["limit"], page["cursor"])


def _caller(claims: dict) -> str:
    """Who calls, from the token: "buddy:growth" -> "growth"."""
    return str(claims.get("sub") or "").removeprefix("buddy:")


def _add_note(args: dict, claims: dict) -> dict:
    if not publishing.current().buddy_accept_notes:
        raise BuddyError("ACCESS_DENIED", "The Editor is not taking notes from other buddies right now.")
    scope, days = args.get("scope"), args.get("days")
    if scope not in ("general", "team"):
        raise BuddyError("INVALID_INPUT", "scope must be general or team.")
    text = _text(args, "text", 1500, required=True)
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= 100:
        raise BuddyError("INVALID_INPUT", "days must be a whole number from 1 to 100.")
    team, source, note_key = _text(args, "team", 200), _text(args, "source", 64), _text(args, "note_key", 64)
    try:
        note = changes.add_buddy_note(Who(_caller(claims), "program"), scope=scope, team=team, text=text, days=days,
                                      source=source or _caller(claims) or None,
                                      keep=publishing.current().buddy_notes_max, caller=_caller(claims), note_key=note_key)
    except ValueError as exc:
        raise BuddyError("INVALID_INPUT", str(exc)) from exc
    return {"note_id": note["note_id"], "expires_at": note["expires_at"], "replaced": note["replaced"]}


def _remove_note(args: dict, claims: dict) -> dict:
    note_id, caller = _text(args, "note_id", 64, required=True), _caller(claims)
    return {"removed": ai_notes_store.made_by(note_id, caller) and changes.delete_buddy_note(note_id, Who(caller, "program"))}


def _list_notes(_args: dict, _claims: dict) -> dict:
    return {"notes": ai_notes_store.buddy_list()}


def _list_settings(args: dict, _claims: dict) -> dict:
    only = args.get("changeable_only", False)
    if not isinstance(only, bool):
        raise BuddyError("INVALID_INPUT", "changeable_only must be true or false.")
    page = _paged(args, 100)
    return _listed("settings", outside_settings.listed(page["limit"], page["cursor"], changeable_only=only))


def _apply_setting(args: dict, claims: dict) -> dict:
    if "value" not in args:
        raise BuddyError("INVALID_INPUT", "value is required.")
    return outside_settings.apply(
        _text(args, "key", 200, required=True), args["value"], caller=_caller(claims),
        reason=_text(args, "reason", 500, required=True), source=_text(args, "source", 64, required=True),
        map_key=_text(args, "map_key", 200), expected={"value": args["expected_old"]} if "expected_old" in args else None)


def _start_experiment(args: dict, claims: dict) -> dict:
    for name in ("experiment_id", "key", "design"):
        _text(args, name, 200, required=True)
    return outside_tests.start(args, caller=_caller(claims), reason=_text(args, "reason", 500, required=True),
                               source=_text(args, "source", 64, required=True))


def _stop_experiment(args: dict, claims: dict) -> dict:
    if "keep" not in args:
        raise BuddyError("INVALID_INPUT", "keep is required (A, B or null).")
    return outside_tests.stop(_text(args, "experiment_id", 64, required=True), args["keep"], caller=_caller(claims),
                              reason=_text(args, "reason", 500, required=True))


TOOLS = {
    "list_reels": _list_reels, "get_reel": _get_reel, "check_reel": _check_reel,
    "list_video_stats": _list_video_stats, "get_channel_stats": _get_channel_stats, "list_meetings": _list_meetings,
    "get_video_days": _get_video_days, "get_video_detail": _get_video_detail, "list_search_terms": _list_search_terms,
    "add_ai_note": _add_note, "remove_ai_note": _remove_note, "list_ai_notes": _list_notes,
    "list_settings": _list_settings, "apply_setting": _apply_setting,
    "start_experiment": _start_experiment, "stop_experiment": _stop_experiment,
    "list_experiments": lambda args, claims: {"experiments": experiments.listed()}, "chat": lambda args, claims: {},
}
CHANGES = ("add_ai_note", "remove_ai_note", "apply_setting", "start_experiment", "stop_experiment")  # done once, however often the same call arrives


@router.get("/jobs/{job_id}")
def job_status(job_id: str, request: Request, claims: Claims) -> dict:
    """How far a reel is that is being made again (the only work a console action starts and leaves running)."""
    from api import main as app

    if claims.get("tool") != "jobs":
        raise BuddyError("ACCESS_DENIED", "This call token is for another tool.")
    found = app.reel_fix_state(job_id)
    if found is None:
        raise BuddyError("NOT_FOUND", "There is no such job, or it ended long ago.")
    over = found["state"] in ("succeeded", "failed")
    view = {"id": job_id, "tool": "fix_reel", "state": found["state"], "progress": 1.0 if over else 0.0, "result": None,
            "error": "The reel could not be made again; the old one stays. The reason stands under What happened."
            if found["state"] == "failed" else None}
    return {**_envelope(view, request), "job": {"id": job_id, "state": found["state"], "poll_after_s": 0 if over else 5}}


@router.post("/tools/{name}")
def call_tool(name: str, body: ToolRequest, request: Request, claims: Claims) -> dict:
    if name.startswith("console_"):  # the kit checks the token, the person, the yes and repeats
        return console().handle(name, body.input, claims, request.state.request_id)
    tool = TOOLS.get(name)
    if tool is None:
        raise BuddyError("NOT_FOUND", f"There is no tool called {name}.")
    if claims.get("tool") != name:
        raise BuddyError("ACCESS_DENIED", "This call token is for another tool.")
    if f"tool:{name}" not in (claims.get("scopes") or []):
        raise BuddyError("ACCESS_DENIED", "This caller is not allowed to do that.")
    if name == "chat":  # answers its own envelope: it may abstain, and says what the model used
        return chatbot.tool(body.input, claims, body.conversation, request.state.request_id)
    if name in CHANGES:
        return _envelope(repeats.once(_caller(claims), name, request.headers.get("x-request-id"), body.input,
                                      lambda: tool(body.input, claims)), request)
    return _envelope(tool(body.input, claims), request)


@router.get("/files/{token}")
def download(token: str):
    """The signature is the only credential. Re-checks the meeting every time (the list can change in 15 min)."""
    rt = rt_of()
    job_id, index, kind = signing.verify(rt.file_key, token)
    row = reels.on_shelf(reels.find_reel(archive_keep.reel_id_of(job_id, index)))  # never-post, withdrawn, gone: 404
    path = shelf.path_of(row, kind)
    if path is None:
        raise BuddyError("NOT_FOUND", "That file is not on the server any more.")
    if kind != "srt":
        shelf.took(row["reel_id"])
    media = "application/x-subrip" if kind == "srt" else "video/mp4"
    name = f"{row['reel_id'].replace(':', '_')}{'.clean' if kind == 'clean' else ''}.{'srt' if kind == 'srt' else 'mp4'}"
    return FileResponse(path, media_type=media, filename=name)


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


