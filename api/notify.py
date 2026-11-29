"""Push notices for the external API: a signed JSON POST to a key's notify_url
when a meeting it may see is ready ("meeting.ready") or its full video is on
YouTube ("meeting.youtube_posted"). Run from the sweep loop (run_due), so a
restart or a downed receiver loses nothing: what was sent, and what still waits
for a retry, is in storage_dir/state/api_notify.json.

Retry: after a failed try wait 1 min, 10 min, 1 h, 6 h; the fifth failure ends
it ("failed"). A delivered notice is never sent again.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import socket
import threading
import time
from urllib.parse import urlparse

import httpx

from core.logging import get_logger
from core.models import JobStatus
from ledger import files
from ledger.uploads import get_ledger

from . import external, keys
from .jobs import job_store

logger = get_logger(__name__)

FILE = "api_notify.json"
BACKOFF_S = (60, 600, 3600, 21600)
TIMEOUT_S = 10.0
EVENT_READY = "meeting.ready"
EVENT_YOUTUBE = "meeting.youtube_posted"

_lock = threading.RLock()


def sign(secret: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()


def _path():
    return files.state_dir() / FILE


def _state() -> dict:
    data = files.read_json(_path(), {})
    data = data if isinstance(data, dict) else {}
    data.setdefault("items", {})
    data.setdefault("last", {})
    return data


def _public_host(url: str) -> None:
    """Refuse an address that is not on the public internet (no calls into our own network)."""
    host = urlparse(url).hostname or ""
    for info in socket.getaddrinfo(host, None):
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ValueError(f"{host} is not a public address")


def _post(url: str, body: bytes, headers: dict) -> tuple[bool, str]:
    """One delivery try. (ok, what happened)."""
    try:
        _public_host(url)
        r = httpx.post(url, content=body, headers=headers, timeout=TIMEOUT_S, follow_redirects=False)
        return (200 <= r.status_code < 300), f"HTTP {r.status_code}"
    except Exception as exc:  # noqa: BLE001 — any failure is a failed try
        return False, str(exc)[:200]


def payload_for(event: str, job) -> dict:
    return {
        "event": event, "api_version": external.API_VERSION, "meeting_id": job.job_id, "title": job.title,
        "team": {"key": keys.job_team_key(job), "label": external._safe(keys.job_team_label, job)},
        "meeting_date": job.meeting_date, "duration_s": external._final_duration(job),
        "links": {"meeting": external.meeting_url(job),
                  "files": {f["name"]: f["url"] for f in external.file_list(job) if f["url"]}},
        "youtube": external.youtube_block(job),
    }


def _send(rec: dict, event: str, payload: dict) -> tuple[bool, str]:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json", "X-HC-Event": event,
               "X-HC-Signature": sign(rec.get("signing_secret", ""), body), "User-Agent": "hc-notify/1"}
    return _post(rec["notify_url"], body, headers)


def _record_last(state: dict, rec: dict, event: str, ok: bool, detail: str, meeting_id: str | None) -> None:
    state["last"][rec["id"]] = {"at": files.now_iso(), "event": event, "ok": ok, "detail": detail,
                                "meeting_id": meeting_id}


def send_test(key_id: str) -> dict:
    rec = keys.get(key_id)
    if rec is None or rec.get("revoked"):
        raise keys.KeyProblem("No such key.")
    if not rec.get("notify_url"):
        raise keys.KeyProblem("This key has no notify URL.")
    ok, detail = _send(rec, "test", {"event": "test", "api_version": external.API_VERSION,
                                     "message": "This is a test notice from the meetings server."})
    with _lock:
        state = _state()
        _record_last(state, rec, "test", ok, detail, None)
        files.write_json(_path(), state)
    return state["last"][rec["id"]]


def last_status() -> dict[str, dict]:
    with _lock:
        return dict(_state()["last"])


def _deliver_due(state: dict, rec: dict, event: str, job, now: float) -> None:
    item_key = f"{rec['id']}|{event}|{job.job_id}"
    item = state["items"].get(item_key)
    if item and (item["status"] != "pending" or item.get("next_at", 0) > now):
        return
    attempts = (item or {}).get("attempts", 0)
    ok, detail = _send(rec, event, payload_for(event, job))
    attempts += 1
    if ok:
        new = {"status": "delivered", "attempts": attempts, "at": files.now_iso()}
    elif attempts > len(BACKOFF_S):
        new = {"status": "failed", "attempts": attempts, "error": detail, "at": files.now_iso()}
    else:
        new = {"status": "pending", "attempts": attempts, "error": detail, "next_at": now + BACKOFF_S[attempts - 1]}
    state["items"][item_key] = new
    _record_last(state, rec, event, ok, detail, job.job_id)
    files.write_json(_path(), state)


def run_due(now: float | None = None) -> int:
    """Send every notice that is due. Returns how many tries were made."""
    now = time.time() if now is None else now
    recs = [k for k in keys.all_records() if k.get("notify_url") and not k.get("revoked")]
    if not recs:
        return 0
    posted = [u for u in get_ledger().posted() if u.kind == "full" and u.url]
    tries = 0
    with _lock:
        state = _state()
        before = json.dumps(state["items"], sort_keys=True)
        for job_id in job_store.list_ids():
            try:
                job = job_store.get(job_id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("notify: unreadable job %s: %s", job_id, exc)
                continue
            if job is None or job.status != JobStatus.DONE:
                continue
            for rec in recs:
                if not keys.can_see(rec, job):
                    continue
                since = rec.get("notify_since") or ""
                if job.updated_at and job.updated_at.isoformat() >= since:
                    _deliver_due(state, rec, EVENT_READY, job, now)
                if any(u.job_id == job.job_id and (u.posted_at or "") >= since for u in posted):
                    _deliver_due(state, rec, EVENT_YOUTUBE, job, now)
        tries = 1 if json.dumps(state["items"], sort_keys=True) != before else 0
    return tries
