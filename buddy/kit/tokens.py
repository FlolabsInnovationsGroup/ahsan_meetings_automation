"""Call tokens (platform -> buddy, ES256): who is calling, which tool it is for, used once."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol

import httpx
import jwt
from jwt.algorithms import ECAlgorithm

from .config import KitConfig
from .errors import BuddyError

log = logging.getLogger("kit.tokens")

MAX_LIFETIME_S = 90
LEEWAY_S = 5
MAX_JTI = 128


class Replay(Protocol):
    def claim(self, jti: str, expires_at: datetime) -> bool:
        """Remember this token until `expires_at`. False when it was seen before."""


class MemoryReplay:
    """For a buddy without a database. A restart forgets, which matters only for a token caught and sent again within
    the 90 seconds it lives."""

    def __init__(self) -> None:
        self._seen: dict[str, datetime] = {}
        self._lock = threading.Lock()

    def claim(self, jti: str, expires_at: datetime) -> bool:
        now = datetime.now(UTC)
        with self._lock:
            self._seen = {j: at for j, at in self._seen.items() if at >= now}
            if jti in self._seen:
                return False
            self._seen[jti] = expires_at
            return True


class TokenVerifier:
    def __init__(self, config: KitConfig, replay: Replay, *, fetch: Callable[[], dict] | None = None,
                 cache_s: float = 300, refetch_min_s: float = 15, clock: Callable[[], float] = time.monotonic) -> None:
        self.config = config
        self.replay = replay
        self._fetch = fetch or self._download
        self._cache_s, self._refetch_min_s, self._clock = cache_s, refetch_min_s, clock
        self._keys: dict[str, object] = {}
        self._good_at: float | None = None  # when the keys were last read
        self._tried_at: float | None = None
        self._lock = threading.Lock()

    def _download(self) -> dict:
        answer = httpx.get(self.config.jwks_url, timeout=5.0)
        answer.raise_for_status()
        return answer.json()

    @staticmethod
    def _parse(jwks: dict) -> dict[str, object]:
        keys = {}
        for k in jwks["keys"]:
            try:
                if k["kty"] == "EC" and k["crv"] == "P-256":
                    keys[k["kid"]] = ECAlgorithm.from_jwk(json.dumps(k))
            except (KeyError, TypeError, ValueError, jwt.PyJWTError):
                log.warning("a key of the platform could not be read; the others are used")
        if not keys:
            raise ValueError("no usable key")
        return keys

    def _refresh(self) -> None:
        """Read the keys again. When that fails the ones we have stay good: the platform being away for a while must
        not lock its callers out."""
        now = self._clock()
        if self._keys and self._tried_at is not None and now - self._tried_at < self._refetch_min_s:
            return
        self._tried_at = now
        try:
            self._keys = self._parse(self._fetch())
            self._good_at = now
        except Exception as exc:  # noqa: BLE001 - whatever it is, the keys could not be read
            log.warning("could not read the platform's keys: %s", type(exc).__name__)
            if not self._keys:
                raise BuddyError("UNAVAILABLE", "The platform's keys are not available right now.") from exc

    def _key_for(self, kid: str | None) -> object | None:
        with self._lock:
            if self._good_at is None or self._clock() - self._good_at >= self._cache_s or kid not in self._keys:
                self._refresh()  # also for an unknown key: the platform may have a new one
            return self._keys.get(kid)

    def verify(self, token: str) -> dict:
        """The token's claims. Raises UNAUTHENTICATED for anything that is not a fresh token for us."""
        try:
            header = jwt.get_unverified_header(token)
            kid = header.get("kid")
            if header.get("alg") != "ES256" or not isinstance(kid, str):
                raise BuddyError("UNAUTHENTICATED", "The call token is not valid.")
            key = self._key_for(kid)
            if key is None:
                raise BuddyError("UNAUTHENTICATED", "The call token is not valid.")
            claims = jwt.decode(token, key, algorithms=["ES256"], audience=f"buddy:{self.config.buddy_id}",
                                issuer=self.config.issuer, leeway=LEEWAY_S,
                                options={"require": ["exp", "jti", "aud", "iss", "sub"]})
        except jwt.PyJWTError as exc:
            raise BuddyError("UNAUTHENTICATED", "The call token is not valid.") from exc
        exp = float(claims["exp"])
        if exp - time.time() > MAX_LIFETIME_S + LEEWAY_S:
            raise BuddyError("UNAUTHENTICATED", "The call token lives too long.")
        if not isinstance(claims["jti"], str) or not 0 < len(claims["jti"]) <= MAX_JTI:
            raise BuddyError("UNAUTHENTICATED", "The call token is not valid.")
        expires = datetime.fromtimestamp(exp, UTC) + timedelta(seconds=LEEWAY_S)
        if not self.replay.claim(claims["jti"], expires):
            raise BuddyError("UNAUTHENTICATED", "The call token was already used.")
        return claims


def bearer(authorization: str | None) -> str:
    """The token of an Authorization header."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise BuddyError("UNAUTHENTICATED", "A call token is required.")
    return token.strip()


def require_tool(claims: dict, name: str) -> None:
    """A token is for one tool. Without this check a token for a harmless tool opens every other one."""
    if claims.get("tool") != name:
        raise BuddyError("ACCESS_DENIED", "This call token is for another tool.")


def require_scope(claims: dict, scope: str) -> None:
    scopes = claims.get("scopes")
    if not isinstance(scopes, list) or scope not in scopes:
        raise BuddyError("ACCESS_DENIED", "This caller is not allowed to do that.")


def is_person(claims: dict) -> bool:
    """True when a signed-in person is behind the call. Only then does a "yes" count."""
    return claims.get("actor_type") == "user" and str(claims.get("sub", "")).startswith("user:")
