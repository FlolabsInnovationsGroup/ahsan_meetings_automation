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

log = logging.getLogger("buddy.platform")

HUB_AUDIENCE = "flobrain-hub"
ASSERTION_TYPE = "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"
API = "/hub/api/v2"


class PlatformClient:
    def __init__(self, *, hub_url: str, buddy_id: str, keys: BuddyKeys,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.buddy_id = buddy_id
        self.keys = keys
        self._http = httpx.Client(base_url=hub_url.rstrip("/"), transport=transport, timeout=20.0)
        self._token: str | None = None
        self._token_exp = 0.0
        self._lock = threading.Lock()

    def client_assertion(self) -> str:
        now = int(time.time())
        claims = {"iss": f"buddy:{self.buddy_id}", "sub": f"buddy:{self.buddy_id}", "aud": HUB_AUDIENCE,
                  "iat": now, "exp": now + 60, "jti": str(uuid.uuid4())}
        return jwt.encode(claims, self.keys.private_pem, algorithm="ES256", headers={"kid": self.keys.kid})

    def token(self) -> str:
        with self._lock:
            if self._token and time.time() < self._token_exp - 30:
                return self._token
            resp = self._send("POST", f"{API}/platform/token", auth=False, json={
                "client_assertion": self.client_assertion(), "client_assertion_type": ASSERTION_TYPE})
            body = resp.json()
            self._token = body["access_token"]
            self._token_exp = time.time() + float(body.get("expires_in", 600))
            return self._token

    def _send(self, method: str, path: str, *, auth: bool = True, **kw) -> httpx.Response:
        headers = {}
        if auth:
            headers["Authorization"] = f"Bearer {self.token()}"
        try:
            resp = self._http.request(method, path, headers=headers, **kw)
        except httpx.TimeoutException as exc:
            raise BuddyError("TIMEOUT", "The platform did not answer in time.") from exc
        except httpx.HTTPError as exc:
            raise BuddyError("UNAVAILABLE", "The platform is not reachable.") from exc
        if resp.status_code >= 400:
            code = "UNAVAILABLE"
            try:
                if resp.json().get("error_code") in HTTP_STATUS:
                    code = resp.json()["error_code"]
            except ValueError:
                pass
            raise BuddyError(code, f"The platform refused the request ({resp.status_code}).")
        return resp

    def publish_event(self, event: dict) -> None:
        self._send("POST", f"{API}/platform/events", json=event)

    def jwks(self) -> dict:
        return self._send("GET", "/hub/.well-known/jwks.json", auth=False).json()
