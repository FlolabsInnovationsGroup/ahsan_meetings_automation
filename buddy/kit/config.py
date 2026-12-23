"""Where the platform is and who we are. Moving to another platform changes these values and no code."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

PLATFORM_URL = "http://hub:8000/hub"
PLATFORM_ISSUER = "flobrain-hub"
PLATFORM_AUDIENCE = "flobrain-hub"


@dataclass(frozen=True)
class KitConfig:
    buddy_id: str
    base_url: str  # where the platform reaches this buddy
    platform_url: str = PLATFORM_URL  # with its path prefix; /api/v2/... is added to it
    issuer: str = PLATFORM_ISSUER  # `iss` of the call tokens we accept
    audience: str = PLATFORM_AUDIENCE  # `aud` of the assertions we sign
    jwks_url: str = ""  # the platform's public keys; empty: /.well-known/jwks.json below platform_url

    def __post_init__(self) -> None:
        for name in ("buddy_id", "base_url", "platform_url", "issuer", "audience"):
            if not getattr(self, name):
                raise ValueError(f"the kit needs {name}")
        object.__setattr__(self, "platform_url", self.platform_url.rstrip("/"))
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        object.__setattr__(self, "jwks_url", self.jwks_url or f"{self.platform_url}/.well-known/jwks.json")

    @classmethod
    def from_env(cls, *, buddy_id: str = "", base_url: str = "", env: Mapping[str, str] | None = None) -> KitConfig:
        """The arguments are the buddy's own defaults; the environment wins. An empty variable counts as not set."""
        env = os.environ if env is None else env
        return cls(
            buddy_id=env.get("BUDDY_ID") or buddy_id,
            base_url=env.get("BUDDY_BASE_URL") or base_url,
            platform_url=env.get("PLATFORM_URL") or PLATFORM_URL,
            issuer=env.get("PLATFORM_ISSUER") or PLATFORM_ISSUER,
            audience=env.get("PLATFORM_AUDIENCE") or PLATFORM_AUDIENCE,
            jwks_url=env.get("PLATFORM_JWKS_URL") or "",
        )

    def api(self, path: str) -> str:
        return f"{self.platform_url}/api/v2{path}"
