"""PlatformClient: this buddy talking to the hub (platform token, events, JWKS)."""

from __future__ import annotations

import logging
import threading
import time
import uuid

import httpx
import jwt

from .errors import HTTP_STATUS, BuddyError
from .keys import BuddyKeys
from .kit.config import KitConfig
from .outbox import EventRefused

log = logging.getLogger("buddy.platform")

ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
# the hub's answers about an event itself; 401, 404, 429 and 5xx pass by themselves
REFUSED = ("INVALID_INPUT", "UNSUPPORTED_OPERATION", "ACCESS_DENIED", "CONFLICT")


class PlatformClient:
    def __init__(self, cfg: KitConfig, keys: BuddyKeys, *, transport: httpx.BaseTransport | None = None) -> None:
        self.cfg = cfg  # where the platform is and what it calls itself: moving to another one changes no code
        self.buddy_id = cfg.buddy_id
        self.keys = keys
        self._http = httpx.Client(transport=transport, timeout=20.0)
        self._token: str | None = None
        self._token_exp = 0.0
        self._lock = threading.Lock()

    def client_assertion(self) -> str:
        now = int(time.time())
        claims = {"iss": f"buddy:{self.buddy_id}", "sub": f"buddy:{self.buddy_id}", "aud": self.cfg.audience,
                  "iat": now, "exp": now + 60, "jti": str(uuid.uuid4())}
        return jwt.encode(claims, self.keys.private_pem, algorithm="ES256", headers={"kid": self.keys.kid})

    def token(self) -> str:
        with self._lock:
            if self._token and time.time() < self._token_exp - 30:
                return self._token
            resp = self._send("POST", self.cfg.api("/platform/token"), auth=False, json={
                "client_assertion": self.client_assertion(), "client_assertion_type": ASSERTION_TYPE})
            body = resp.json()
            self._token = body["access_token"]
            self._token_exp = time.time() + float(body.get("expires_in", 600))
            return self._token

    def _send(self, method: str, url: str, *, auth: bool = True, **kw) -> httpx.Response:
        headers = {}
        if auth:
            headers["Authorization"] = f"Bearer {self.token()}"
        try:
            resp = self._http.request(method, url, headers=headers, **kw)
        except httpx.TimeoutException as exc:
            raise BuddyError("TIMEOUT", "The platform did not answer in time.") from exc
        except httpx.HTTPError as exc:
            raise BuddyError("UNAVAILABLE", "The platform is not reachable.") from exc
        if resp.status_code >= 400:
            code = "INVALID_INPUT" if resp.status_code in (400, 413, 422) else "UNAVAILABLE"
            try:
                if resp.json().get("error_code") in HTTP_STATUS:
                    code = resp.json()["error_code"]
            except ValueError:
                pass
            raise BuddyError(code, f"The platform refused the request ({code}, {resp.status_code}).")
        return resp

    def publish_event(self, event: dict) -> None:
        """Raises EventRefused when the hub will not take this event, whatever the time; any other error is
        worth another try."""
        self.token()  # a hub that does not know us refuses here: about us, not about the event
        try:
            self._send("POST", self.cfg.api("/platform/events"), json=event)
        except BuddyError as exc:
            if exc.code in REFUSED:
                raise EventRefused(exc.message) from exc
            raise

    def report_usage(self, usage: dict) -> None:
        """What some AI calls cost. The same `usage_id` twice counts once."""
        self._send("POST", self.cfg.api("/platform/usage"), json=usage)

    def jwks(self) -> dict:
        return self._send("GET", self.cfg.jwks_url, auth=False).json()
