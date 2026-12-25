"""Settings of the buddy side, read from the environment (the server's .env has REGISTRATION_SECRET)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from core.config import get_settings

from .kit.config import PLATFORM_AUDIENCE, PLATFORM_ISSUER, KitConfig

BUDDY_ID = "video-editing"


@dataclass(frozen=True)
class BuddySettings:
    data_dir: Path
    hub_url: str = "http://hub:8000"
    base_url: str = "http://app:8000/buddy"
    registration_secret: str = ""
    buddy_id: str = BUDDY_ID
    # The same four variables as in Social and Growth. Empty: the hub of HUB_URL.
    platform_url: str = ""
    platform_issuer: str = PLATFORM_ISSUER
    platform_audience: str = PLATFORM_AUDIENCE
    platform_jwks_url: str = ""

    @property
    def platform(self) -> KitConfig:
        return KitConfig(buddy_id=self.buddy_id, base_url=self.base_url, platform_url=self.platform_url or f"{self.hub_url}/hub",
                         issuer=self.platform_issuer, audience=self.platform_audience, jwks_url=self.platform_jwks_url)

    @property
    def configured(self) -> bool:
        return bool(self.registration_secret)


def load_settings() -> BuddySettings:
    env = os.environ
    return BuddySettings(
        data_dir=get_settings().storage_dir / "buddy",
        hub_url=(env.get("HUB_URL") or "http://hub:8000").rstrip("/"),
        base_url=(env.get("BUDDY_BASE_URL") or "http://app:8000/buddy").rstrip("/"),
        registration_secret=env.get("REGISTRATION_SECRET", ""),
        platform_url=(env.get("PLATFORM_URL") or "").rstrip("/"),
        platform_issuer=env.get("PLATFORM_ISSUER") or PLATFORM_ISSUER,
        platform_audience=env.get("PLATFORM_AUDIENCE") or PLATFORM_AUDIENCE,
        platform_jwks_url=env.get("PLATFORM_JWKS_URL") or "",
    )
