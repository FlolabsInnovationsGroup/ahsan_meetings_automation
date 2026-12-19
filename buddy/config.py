"""Settings of the buddy side, read from the environment (the server's .env has REGISTRATION_SECRET)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from core.config import get_settings

BUDDY_ID = "video-editing"


@dataclass(frozen=True)
class BuddySettings:
    data_dir: Path
    hub_url: str = "http://hub:8000"
    base_url: str = "http://app:8000/buddy"
    registration_secret: str = ""
    buddy_id: str = BUDDY_ID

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
    )
