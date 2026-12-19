"""Register this buddy with the hub (manifest, base_url, public key)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import httpx
import yaml

from .config import BuddySettings
from .errors import BuddyError
from .keys import BuddyKeys

log = logging.getLogger("buddy.registration")

MANIFEST_PATH = Path(__file__).resolve().parent / "buddy.yaml"


def load_manifest() -> dict:
    return yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))


def manifest_hash(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def register(settings: BuddySettings, keys: BuddyKeys, transport: httpx.BaseTransport | None = None) -> None:
    """One attempt. Raises BuddyError (NOT_CONFIGURED without the secret, UNAVAILABLE if the hub says no)."""
    if not settings.registration_secret:
        raise BuddyError("NOT_CONFIGURED", "REGISTRATION_SECRET is not set.")
    payload = {"manifest": load_manifest(), "base_url": settings.base_url, "public_jwk": keys.public_jwk}
    try:
        with httpx.Client(base_url=settings.hub_url, transport=transport, timeout=15.0) as http:
            resp = http.post("/hub/api/v2/buddies/", json=payload,
                             headers={"X-Registration-Secret": settings.registration_secret})
    except httpx.HTTPError as exc:
        raise BuddyError("UNAVAILABLE", "The hub is not reachable.") from exc
    if resp.status_code >= 400:  # 201 first time, 200 on a re-register; 409: another buddy owns an interface
        raise BuddyError("UNAVAILABLE", f"The hub refused registration ({resp.status_code}).")
