"""Call-token verification (hub -> buddy, ES256): hub JWKS, audience, 90 s lifetime, single-use jti."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable

import jwt
from jwt.algorithms import ECAlgorithm

from .errors import BuddyError
from .kit.config import PLATFORM_ISSUER

log = logging.getLogger("buddy.tokens")

MAX_LIFETIME_S = 90
LEEWAY_S = 5


class TokenVerifier:
    def __init__(self, buddy_id: str, jwks_fetch: Callable[[], dict], *, issuer: str = PLATFORM_ISSUER, cache_s: int = 300,
                 refetch_min_s: int = 15) -> None:
        self.issuer = issuer
        self.audience = f"buddy:{buddy_id}"
        self._fetch = jwks_fetch
        self._cache_s = cache_s
        self._refetch_min_s = refetch_min_s
        self._keys: dict[str, object] = {}
        self._fetched_at = 0.0
        self._lock = threading.Lock()
        # jti -> expiry (epoch). A call token lives 90 s, so remembering it for that long is enough.
        # Lost on a restart, which only matters for a token captured and replayed within 90 s of it.
        self._seen: dict[str, float] = {}

    def _refresh(self, force: bool = False) -> None:
        now = time.monotonic()
        age = now - self._fetched_at
        if not force and self._keys and age < self._cache_s:
            return
        if force and self._fetched_at and age < self._refetch_min_s:
            return
        try:
            jwks = self._fetch()
        except Exception as exc:
            log.warning("could not fetch the hub's keys: %s", type(exc).__name__)
            if not self._keys:
                raise BuddyError("UNAVAILABLE", "The platform's keys are not available right now.") from exc
            return
        self._keys = {k["kid"]: ECAlgorithm.from_jwk(json.dumps(k)) for k in jwks.get("keys", []) if "kid" in k}
        self._fetched_at = now

    def _key_for(self, kid: str | None):
        with self._lock:
            self._refresh()
            if kid not in self._keys:
                self._refresh(force=True)  # the hub may have rotated its keys
            return self._keys.get(kid)

    def verify(self, token: str) -> dict:
        try:
            header = jwt.get_unverified_header(token)
            key = self._key_for(header.get("kid"))
            if key is None or header.get("alg") != "ES256":
                raise BuddyError("UNAUTHENTICATED", "The call token is not valid.")
            claims = jwt.decode(token, key, algorithms=["ES256"], audience=self.audience, issuer=self.issuer,
                                leeway=LEEWAY_S, options={"require": ["exp", "jti", "aud", "iss"]})
        except BuddyError:
            raise
        except jwt.PyJWTError as exc:
            raise BuddyError("UNAUTHENTICATED", "The call token is not valid.") from exc
        if claims["exp"] - time.time() > MAX_LIFETIME_S + LEEWAY_S:
            raise BuddyError("UNAUTHENTICATED", "The call token lives too long.")
        self._remember(str(claims["jti"]), float(claims["exp"]))
        return claims

    def _remember(self, jti: str, exp: float) -> None:
        now = time.time()
        with self._lock:
            for old in [j for j, e in self._seen.items() if e < now]:
                del self._seen[old]
            if jti in self._seen:
                raise BuddyError("UNAUTHENTICATED", "The call token was already used.")
            self._seen[jti] = exp + LEEWAY_S
