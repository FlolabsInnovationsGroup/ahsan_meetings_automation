"""Who changed what, and when: one line per change in storage_dir/state/audit.jsonl.

Every route and tool that changes something for a person writes here, with the value before
and after where there is one, so the page can show "What changed" and take a change back
(api/changes.py). Some values never come in: a setting marked `hidden` (the owner's private
words) is logged without them.

An entry: id, at, by, where, kind, key, old, new, text, reason, and where they apply
- undo: what is needed to put it back; for the server only, the page never gets it,
- undoes: the id of the entry this one took back,
- private: it is about a meeting, an account or the never-post list: for the page only,
  never for another program or a model.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, tzinfo

from . import files
from .prefs import RENAMED

FILE = "audit.jsonl"
PEOPLE = ("page", "chat", "hub")


@dataclass(frozen=True)
class Who:
    """Who makes a change: a name when there is one, and where it was made: page, chat, hub
    (the Command Center), program (another program) or app (the app by itself)."""

    name: str = ""
    where: str = "app"

    @property
    def person(self) -> bool:
        return self.where in PEOPLE


APP = Who()


def _path():
    return files.state_dir() / FILE


def write(who: Who, kind: str, *, key: str = "", old=None, new=None, text: str = "", reason: str = "",
          undo: dict | None = None, undoes: str = "", private: bool = False) -> dict:
    entry = {"at": files.now_iso(), "by": who.name[:64], "where": who.where, "kind": kind, "key": key, "old": old, "new": new}
    more = {"text": text, "reason": reason[:500], "undo": undo, "undoes": undoes, "private": private}
    return files.append_jsonl(_path(), {**entry, **{k: v for k, v in more.items() if v}})


def entries() -> list[dict]:
    """Every entry, oldest first."""
    found = files.read_jsonl(_path())
    for e in found:
        if e.get("kind") in ("setting", "choice") and e.get("key") in RENAMED:
            e["key"] = RENAMED[e["key"]]
    return found


def find(entry_id: str) -> dict | None:
    return next((e for e in entries() if e["id"] == entry_id), None)


def undone(found: Iterable[dict]) -> set[str]:
    """The ids of the entries that were taken back."""
    return {e["undoes"] for e in found if e.get("undoes")}


def last_changes() -> dict[str, dict]:
    """The newest change of every setting."""
    return {e["key"]: e for e in entries() if e.get("kind") == "setting"}


def last_change(key: str) -> dict | None:
    return last_changes().get(key)


def by(entry: dict) -> str:
    """"by chat", "on the page (Ann)", "by another program"."""
    name, where = entry.get("by") or "", entry.get("where")
    if where == "program":
        return f"by {name}" if name else "by another program"
    place = {"page": "on the page", "chat": "by chat", "hub": "in the Command Center"}.get(where)
    if place is None:
        return "by the app"
    return f"{place} ({name})" if name else place


def when_and_by(entry: dict, zone: tzinfo, now: datetime | None = None) -> str:
    """"at 14:05 by chat"; on another day "on 22 Dec at 14:05 by chat"."""
    try:
        at = datetime.fromisoformat(entry["at"]).astimezone(zone)
    except (KeyError, ValueError):
        return by(entry)
    today = (now or datetime.now(UTC)).astimezone(zone).date()
    day = "" if at.date() == today else f"on {at.day} {at:%b} "
    return f"{day}at {at:%H:%M} {by(entry)}"


def trim(days: int, now: datetime | None = None) -> int:
    """Forget what is older than this many days. Returns how many entries went."""
    oldest = ((now or datetime.now(UTC)) - timedelta(days=days)).isoformat(timespec="seconds")
    return files.trim_jsonl(_path(), lambda e: str(e.get("at") or "") >= oldest)
