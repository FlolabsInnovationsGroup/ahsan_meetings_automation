"""The owner's notes for the AI: where each kind is kept, which are in force,
and the combined text a job is made with (core/ai_notes.py formats it).

- general: prefs.json, with the time it expires (the days are only how it is
  entered); an expired one is kept so it can be switched on again;
- team: publish/series.py, on the team's row;
- meeting: autopilot/store.py, on the meeting;
- buddy notes: other buddies (Growth) leave notes with a source and an expiry, in prefs.json
  (add_buddy / buddy_list); they are added to the combined text, labelled with their source.
"""

from __future__ import annotations

import uuid as _uuid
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


def _iso(stamp: datetime) -> str:
    return stamp.isoformat(timespec="seconds").replace("+00:00", "Z")


def _public(n: dict) -> dict:
    team = None
    if n.get("scope") == "team":
        from publish import series

        row = series.lookup_key(str(n.get("team") or ""))
        team = row.label if row and row.label else n.get("team")
    return {"note_id": n["note_id"], "scope": n["scope"], "team": team, "text": n["text"],
            "expires_at": n["expires_at"], "source": n.get("source") or None, "note_key": n.get("note_key") or None}


def _live(n: dict, now: datetime) -> bool:
    until = _parse(n.get("expires_at"))
    return bool(n.get("note_id") and n.get("text") and n.get("scope") in ("general", "team")
                and until is not None and until > now)


def buddy_list(now: datetime | None = None) -> list[dict]:
    """The notes other buddies left that are still in force, oldest first."""
    now = now or _now()
    return [_public(n) for n in prefs.buddy_notes() if _live(n, now)]


def add_buddy(scope: str, team: str | None, text: object, days: object, source: str | None,
              keep: int = 20, now: datetime | None = None, caller: str = "", note_key: str | None = None) -> dict:
    """Keep a note from another buddy for `days` days (1 to 100). Raises ValueError with a plain message
    (unknown team, bad days, too long). At most `keep` notes stay; the oldest go first. A note of the same
    `caller` with the same `note_key` is replaced and keeps its id. The answer has `replaced`."""
    now = now or _now()
    if scope not in ("general", "team"):
        raise ValueError("scope must be general or team.")
    text = ai_notes.check(text)
    if not text:
        raise ValueError("The note is empty.")
    if isinstance(days, bool) or not isinstance(days, int) or not 1 <= days <= ai_notes.MAX_DAYS:
        raise ValueError(f"Choose a number of days from 1 to {ai_notes.MAX_DAYS}.")
    key = None
    if scope == "team":
        from publish import series

        row = series.lookup_key(str(team or "")) if team else None
        if row is None:
            raise ValueError("There is no such team in the list.")
        key = row.key
    source = " ".join(str(source or "").replace("<", "").replace(">", "").split())[:64] or "buddy"
    note = {"note_id": _uuid.uuid4().hex[:12], "scope": scope, "team": key, "text": text,
            "expires_at": _iso(now + timedelta(days=days)), "source": source, "added_at": _iso(now),
            "caller": caller, "note_key": note_key or None}
    replaced = []

    def change(saved: list[dict]) -> list[dict]:
        kept = [n for n in saved if _live(n, now)]
        if note_key:
            replaced.extend(n for n in kept if n.get("note_key") == note_key and n.get("caller") == caller)
            kept = [n for n in kept if n not in replaced]
            if replaced:
                note["note_id"] = replaced[-1]["note_id"]
        return [*kept, note][-max(1, keep):]

    prefs.update_buddy_notes(change)
    return {**_public(note), "replaced": bool(replaced)}


def remove_buddy(note_id: str, caller: str) -> bool:
    """A buddy takes back a note of its own; False when there is no such note of that buddy."""
    mine = any(n.get("note_id") == note_id and (n.get("caller") or n.get("source")) == caller
               for n in prefs.buddy_notes())
    return mine and delete_buddy(note_id)


def delete_buddy(note_id: str) -> bool:
    """Remove one stored buddy note; False when there is no such note."""
    found = []

    def change(saved: list[dict]) -> list[dict]:
        found.extend(n for n in saved if n.get("note_id") == note_id)
        return [n for n in saved if n.get("note_id") != note_id]

    prefs.update_buddy_notes(change)
    return bool(found)


def _buddy_lines(topic: str | None, now: datetime) -> str:
    from publish import series
    from publish import settings as publishing

    if not publishing.current().buddy_accept_notes:  # switched off: stored notes stop steering edits too
        return ""
    row = series.lookup(topic)
    lines = []
    for n in prefs.buddy_notes():
        if not _live(n, now):
            continue
        if n["scope"] == "team" and not (row and row.key == n.get("team")):
            continue
        label = "General" if n["scope"] == "general" else "This team"
        lines.append(f"{label} (from {n.get('source') or 'a buddy'}): {ai_notes.clean(n['text'])}")
    return "\n".join(lines)


def for_meeting(topic: str | None, uuid: str | None = None, store=default_store) -> str:
    """The notes a job for this meeting is made with, as of now."""
    m = store.read().meetings.get(uuid or "")
    topic = topic or (m.topic if m else "")
    base = ai_notes.combine(general()["text"] if general()["active"] else "", team_note(topic), m.notes if m else "")
    extra = _buddy_lines(topic, _now())
    return ai_notes.clean_combined(f"{base}\n{extra}" if base and extra else base or extra)


