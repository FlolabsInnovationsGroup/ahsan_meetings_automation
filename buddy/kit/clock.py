"""Time and ids. Everything is stored in UTC."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime


def utcnow() -> datetime:
    return datetime.now(UTC)


def aware(at: datetime | None) -> datetime | None:
    """SQLite hands back datetimes without a zone; they are always UTC."""
    return at.replace(tzinfo=UTC) if at is not None and at.tzinfo is None else at


def new_id() -> str:
    return str(uuid.uuid4())
