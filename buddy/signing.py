"""Short-lived signed download links: /buddy/files/<token>. The token names one file and expires."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from pathlib import Path

from .errors import BuddyError

KINDS = ("mp4", "srt", "clean")  # clean: the version for other apps


def load_or_create_key(directory: Path) -> bytes:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "files.key"
    if path.exists():
        key = path.read_bytes()
        if len(key) >= 32:
            return key
    key = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write(key)
    return key


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def sign(key: bytes, job_id: str, index: int, kind: str, *, ttl_s: int, now: float | None = None) -> tuple[str, float]:
    """(token, expiry epoch)."""
    expires = (time.time() if now is None else now) + ttl_s
    body = _b64(json.dumps({"j": job_id, "i": index, "k": kind, "e": int(expires)},
                           separators=(",", ":")).encode())
    mac = _b64(hmac.new(key, body.encode(), hashlib.sha256).digest())
    return f"{body}.{mac}", float(int(expires))


def verify(key: bytes, token: str, *, now: float | None = None) -> tuple[str, int, str]:
    """(job_id, short index, kind) of a valid, unexpired token; else a 401/403 BuddyError."""
    bad = BuddyError("ACCESS_DENIED", "This download link is not valid.")
    body, dot, mac = token.partition(".")
    if not dot:
        raise bad
    want = _b64(hmac.new(key, body.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(want, mac):
        raise bad
    try:
        data = json.loads(_unb64(body))
        job_id, index, kind, expires = str(data["j"]), int(data["i"]), str(data["k"]), float(data["e"])
    except (ValueError, KeyError, TypeError) as exc:
        raise bad from exc
    if kind not in KINDS:
        raise bad
    if (time.time() if now is None else now) >= expires:
        raise BuddyError("ACCESS_DENIED", "This download link has expired.")
    return job_id, index, kind
