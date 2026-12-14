"""The owner's notes for the AI: where each kind is kept, which are in force,
and the combined text a job is made with (core/ai_notes.py formats it).

- general: prefs.json, with the time it expires (the days are only how it is
  entered); an expired one is kept so it can be switched on again;
- team: publish/series.py, on the team's row;
- meeting: autopilot/store.py, on the meeting.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from core import ai_notes
from ledger import prefs

from .store import store as default_store


def _now() -> datetime:
    return datetime.now(UTC)


def _parse(raw) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))  # noqa: FURB162
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def general(now: datetime | None = None) -> dict:
    """{"text", "until", "active", "expired"} for the page."""
    now = now or _now()
    saved = prefs.ai_notes()
    text = ai_notes.clean(saved.get("text"))
    until = _parse(saved.get("until"))
    active = bool(text) and until is not None and until > now
    return {"text": text, "until": until.isoformat(timespec="seconds") if until else None,
            "active": active, "expired": bool(text) and not active}


def set_general(text: object, days: object, now: datetime | None = None) -> dict:
    """Save the general note for `days` days (1 to 100). Empty text clears it.
    Raises ValueError with a plain message."""
    now = now or _now()
    text = ai_notes.check(text)
    if not text:
        prefs.set_ai_notes({})
        return general(now)
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= ai_notes.MAX_DAYS:
        raise ValueError(f"Choose a number of days from 1 to {ai_notes.MAX_DAYS}.")
    prefs.set_ai_notes({"text": text, "until": (now + timedelta(days=days)).isoformat(timespec="seconds")})
    return general(now)


def team_note(topic: str | None) -> str:
    from publish import series

    row = series.lookup(topic)
    return row.notes if row else ""


def set_team(key: str, text: object) -> str:
    from publish import series

    row = series.lookup_key(key)
    if row is None:
        raise KeyError(key)
    return series.set_row(row.key, notes=text).notes


def set_meeting(uuid: str, text: object, store=default_store) -> str:
    text = ai_notes.check(text)
    with store.editing() as state:
        m = state.meetings.get(uuid)
        if m is None:
            raise KeyError(uuid)
        m.notes = text
    return text


def for_meeting(topic: str | None, uuid: str | None = None, store=default_store) -> str:
    """The notes a job for this meeting is made with, as of now."""
    m = store.read().meetings.get(uuid or "")
    return ai_notes.combine(general()["text"] if general()["active"] else "", team_note(topic or (m.topic if m else "")),
                            m.notes if m else "")
