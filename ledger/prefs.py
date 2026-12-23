"""Settings people change on the page, kept with the rest of the server's
state (storage_dir/state/prefs.json, backed up like the posted list) so they
survive restarts and deploys. A setting nobody changed comes from .env."""

from __future__ import annotations

import threading
from collections.abc import Callable

from core.config import get_settings

from . import files

FILE = "prefs.json"
# a year: anything longer is "never" (0)
MAX_RETENTION_HOURS = 24 * 365
# A setting's old name -> its name now. What was saved under the old one, here and in the list
# "What changed", counts for the new one. (A name like *secret* is one whose value the console never gives out.)
RENAMED = {"privacy_secrets": "privacy_logins"}
# two saves at once must not lose one: each rewrites the whole file
_write_lock = threading.Lock()


def _path():
    return files.state_dir() / FILE


def _read() -> dict:
    data = files.read_json(_path(), {})
    return data if isinstance(data, dict) else {}


def renamed(values: dict) -> dict:
    """The same with today's names; what is there under the new name already wins."""
    return {**{RENAMED[k]: v for k, v in values.items() if k in RENAMED}, **{k: v for k, v in values.items() if k not in RENAMED}}


def retention_hours() -> float:
    """Finished jobs nobody touched for this many hours are deleted (0 = never):
    the side panel's choice, else JOB_RETENTION_HOURS."""
    value = _read().get("job_retention_hours")
    if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= MAX_RETENTION_HOURS:
        return float(value)
    return get_settings().job_retention_hours


def set_retention_hours(hours: float) -> None:
    if not 0 <= hours <= MAX_RETENTION_HOURS:
        raise ValueError(f"Choose between 0 (never) and {MAX_RETENTION_HOURS} hours.")
    with _write_lock:
        data = _read()
        data["job_retention_hours"] = hours
        files.write_json(_path(), data)


def never_post() -> list[str] | None:
    """The side panel's never-post list, or None when nobody changed it (the
    built-in list applies, see autopilot/never_post.py). An empty list is a
    choice and is kept; a damaged one counts as unchanged, so nothing that
    must stay private starts going up because of a bad file."""
    value = _read().get("never_post")
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return None


def never_post_taken_off() -> list[str]:
    """The entries of the owner's own groups that a person took off the list by
    typing them out; a damaged value counts as none."""
    value = _read().get("never_post_taken_off")
    return value if isinstance(value, list) and all(isinstance(item, str) for item in value) else []


def never_post_ids() -> list[str]:
    """The Zoom IDs of the owner's groups' own meetings, always in force
    (autopilot/never_post.py core_entries)."""
    value = _read().get("never_post_ids")
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def carried_over() -> bool:
    """What earlier releases had in their code is here (autopilot/carry_over.py)."""
    return bool(_read().get("carried_over"))


def set_carried_over(ids: list[str]) -> None:
    with _write_lock:
        data = _read()
        if ids:
            data["never_post_ids"] = list(dict.fromkeys([*never_post_ids(), *ids]))
        data["carried_over"] = files.now_iso()
        files.write_json(_path(), data)


def set_never_post(entries: list[str], taken_off: Callable[[list[str]], list[str]] | None = None) -> None:
    """Save the list. `taken_off` gets the owner's entries taken off so far and
    returns the new ones (or raises, and nothing is saved), all in one write."""
    with _write_lock:
        off = never_post_taken_off()
        off = taken_off(off) if taken_off is not None else off
        data = _read()
        data["never_post"] = entries
        if off:
            data["never_post_taken_off"] = off
        else:
            data.pop("never_post_taken_off", None)
        files.write_json(_path(), data)


def publishing() -> dict:
    """The settings as saved (publish/settings.py checks each value and fills in the
    defaults); {} when nobody changed any. The hours finished jobs are kept have had a place
    of their own since before the others."""
    data = _read()
    value = data.get("publishing")
    found = renamed(value) if isinstance(value, dict) else {}
    if "job_retention_hours" in data:
        found = {**found, "job_retention_hours": data["job_retention_hours"]}
    return found


def settings_chosen() -> dict[str, str] | None:
    """The settings a person decided on, and when (publish/settings.py chosen_keys); None when
    the file is from before that was written down."""
    value = _read().get("settings_chosen")
    return renamed({k: str(v) for k, v in value.items()}) if isinstance(value, dict) else None


def set_publishing(values: dict, chosen: dict[str, str] | None = None) -> None:
    values = dict(values)
    with _write_lock:
        data = _read()
        if "job_retention_hours" in values:
            data["job_retention_hours"] = values.pop("job_retention_hours")
        else:
            data.pop("job_retention_hours", None)
        data["publishing"] = values
        if chosen is not None:
            data["settings_chosen"] = chosen
        files.write_json(_path(), data)


def ai_notes() -> dict:
    """The general note for the AI: {"text", "until"} (until = an ISO time), or {}."""
    value = _read().get("ai_notes")
    return value if isinstance(value, dict) else {}


def set_ai_notes(value: dict) -> None:
    with _write_lock:
        data = _read()
        data["ai_notes"] = value
        files.write_json(_path(), data)


def buddy_notes() -> list[dict]:
    """The notes other buddies left for the AI (see autopilot/notes.py), as saved."""
    value = _read().get("buddy_notes")
    return [n for n in value if isinstance(n, dict)] if isinstance(value, list) else []


def update_buddy_notes(change) -> list[dict]:
    """Run change(list) -> list under the write lock and save what it returns (a read-modify-write that
    two buddies calling at once cannot lose)."""
    with _write_lock:
        data = _read()
        value = data.get("buddy_notes")
        saved = change([n for n in value if isinstance(n, dict)] if isinstance(value, list) else [])
        data["buddy_notes"] = saved
        files.write_json(_path(), data)
        return saved
