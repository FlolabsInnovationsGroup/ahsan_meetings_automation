"""The settings as another program sees them, and the few it may change (media.editing.v1:
list_settings, apply_setting).

Only what core/registry.py marks `outside` AND the owner put on the list `outside_allowed_keys`
can be changed from outside, one setting at a time, always with a reason. Everything else is
refused, whoever asks: who can see a video, teams, privacy, costs, models, the checks."""

from __future__ import annotations

from core.registry import SETTINGS
from ledger import audit
from publish import settings as publishing

from .errors import BuddyError
from .paging import PAGE_MOST


def _may(key: str, cfg: publishing.Publishing) -> bool:
    return SETTINGS[key].outside and key in cfg.outside_allowed_keys


def listed(limit: int | None, cursor: str | None, *, changeable_only: bool = False) -> tuple[list[dict], str | None]:
    """The settings (never the owner's private words). The cursor is the last key of a page."""
    cfg = publishing.current()
    rows = [{
        "key": s["key"], "type": s["type"], "value": s["value"], "default": s["default"], "description": s["help"],
        "label": s["label"], "group": s["group"], "choices": [c["value"] for c in s["choices"]] if s["choices"] else None,
        "min": s["min"], "max": s["max"], "scope": "global", "platform": None, "caller_may_change": _may(s["key"], cfg),
        # a test gives half of the videos another value, so the owner's list counts for it too
        "testable": s["testable"] and _may(s["key"], cfg), "test_values": s["test_values"],
    } for s in publishing.views() if not s["hidden"]]
    if changeable_only:
        rows = [r for r in rows if r["caller_may_change"]]
    if cursor:
        keys = [r["key"] for r in rows]
        if cursor not in keys:
            raise BuddyError("INVALID_INPUT", "That cursor is not known. Start again without one.")
        rows = rows[keys.index(cursor) + 1:]
    size = min(limit or PAGE_MOST, PAGE_MOST) if limit is not None or cursor is not None else len(rows)
    return rows[:size], rows[size - 1]["key"] if len(rows) > size else None


def apply(key: str, value, *, caller: str, reason: str, source: str, map_key: str | None = None,
          expected: dict | None = None) -> dict:
    """Change one setting for another program. `expected`: {"value": what it saw}."""
    setting = SETTINGS.get(key)
    if setting is None or setting.hidden:
        raise BuddyError("NOT_FOUND", "There is no such setting.")
    if not _may(key, publishing.current()):
        raise BuddyError("ACCESS_DENIED", f"The owner has not allowed other programs to change \"{setting.label}\".")
    if map_key is not None:
        raise BuddyError("INVALID_INPUT", "This setting has no entries, so map_key can't be used.")
    before = getattr(publishing.current(), key)
    try:
        after = publishing.save({key: value}, audit.Who(caller or source, "program"),
                                expected={key: expected["value"]} if expected else None, reason=reason)
    except publishing.Stale as exc:
        raise BuddyError("CONFLICT", str(exc)[:300]) from exc
    except ValueError as exc:
        raise BuddyError("INVALID_INPUT", str(exc)[:300]) from exc
    shown = [list(v) if isinstance(v, tuple) else v for v in (before, getattr(after, key))]
    return {"key": key, "old": shown[0], "new": shown[1], "map_key": None}
