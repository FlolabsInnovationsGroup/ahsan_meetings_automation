"""Pages of a list: `cursor` is opaque text that says where the last page ended."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from datetime import UTC, datetime

from .errors import BuddyError

PAGE_MOST = 100  # rows in one answer, once the caller sends a cursor
CURSOR_MOST = 200  # characters


def time_of(value: str | None, name: str) -> datetime | None:
    """An input such as `since`; a time without a zone is read as UTC."""
    if not value:
        return None
    try:
        found = datetime.fromisoformat(value)
    except ValueError as exc:
        raise BuddyError("INVALID_INPUT", f"{name} must be an ISO date and time.") from exc
    return found if found.tzinfo else found.replace(tzinfo=UTC)


def _encode(key: tuple) -> str:
    return base64.urlsafe_b64encode(json.dumps(key, separators=(",", ":")).encode()).decode().rstrip("=")


def _decode(cursor: str) -> tuple:
    try:
        key = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
        if isinstance(key, list) and len(key) == 2 and all(isinstance(part, str) for part in key):
            return tuple(key)
    except ValueError:
        pass
    raise BuddyError("INVALID_INPUT", "cursor is not one this list gave.")


def page[T](rows: list[T], key: Callable[[T], tuple[str, str]], limit: int, cursor: str | None, *,
            newest_first: bool = True) -> tuple[list[T], str | None]:
    """(this page, the cursor of the next one or None). `key(row)` is (time, id), both
    text, and must be different for every row."""
    if cursor is not None:
        limit = min(limit, PAGE_MOST)
    rows = sorted(rows, key=key, reverse=newest_first)
    if cursor:
        after = _decode(cursor)
        rows = [row for row in rows if (key(row) < after if newest_first else key(row) > after)]
    found = rows[:limit]
    return found, _encode(key(found[-1])) if len(rows) > limit and found else None
