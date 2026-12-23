"""How the app is doing: for programs (GET /health) and, in plain words, for the page
(GET /server/state).

facts() takes no lock and asks nobody, so it answers whatever the rest is doing.
"status" in GET /health stays "ok" as long as the app answers: Docker and a deploy ask
only whether it runs, and what is wrong here is not mended by starting it again.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime

from autopilot import loop as autopilot_loop
from autopilot.store import store as autopilot_store
from core import memory
from core.config import get_settings
from ledger import files, safe_copy
from publish import settings as publishing
from publish import youtube

GB = 1024**3
# A step runs every minute; one that asks Zoom about many meetings takes a few.
STEP_LATE_S = 15 * 60
ZOOM_LATE_S = 24 * 3600


def _parse(stamp) -> datetime | None:
    try:
        found = datetime.fromisoformat(stamp)
    except (TypeError, ValueError):
        return None
    return found if found.tzinfo else found.replace(tzinfo=UTC)


def _age(stamp, now: datetime) -> int | None:
    """Seconds since then."""
    then = stamp if isinstance(stamp, datetime) else _parse(stamp)
    return None if then is None else max(0, round((now - then).total_seconds()))


def _backup() -> dict:
    try:
        data = json.loads((files.state_dir() / safe_copy.NOTE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def facts(now: datetime | None = None) -> dict:
    """Ages in seconds; None = never, or not known."""
    now = now or datetime.now(UTC)
    began, ended = autopilot_loop.last_step()
    enabled, checked_at = autopilot_store.glance()
    kept = _backup()
    try:
        disk = shutil.disk_usage(get_settings().storage_dir)
    except OSError:
        disk = None
    running = began is not None and (ended is None or began > ended)
    return {
        "autopilot_enabled": enabled,
        "autopilot_step_age_s": _age(ended or began, now),
        "autopilot_step_running_s": _age(began, now) if running else None,
        "zoom_ok_age_s": _age(checked_at, now),
        "youtube_link": youtube.link_state(),
        "disk_free_bytes": disk.free if disk else None,
        "disk_total_bytes": disk.total if disk else None,
        # away from this server; a copy on the same disk is no backup
        "backup_age_s": _age(kept.get("away_at"), now),
        "backup_failed_age_s": _age(kept.get("failed_at"), now),
        "state_copy_age_s": _age(kept.get("copied_at"), now),
        "memory_limit_bytes": memory.limit_bytes(),
    }


def _ago(seconds: int) -> str:
    for size, word in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = round(seconds / size)
            return f"{count} {word}{'' if count == 1 else 's'} ago"
    return "just now"


def _stuck(seconds: int) -> str:
    return (f"The autopilot last looked at its list {_ago(seconds)}. It should do that every minute, so it is "
            "probably stuck: the app needs a restart.")


def lines(now: datetime | None = None) -> list[dict]:
    """The same in words: [{"ok": bool, "text": str}], what needs a person first."""
    f = facts(now)
    said: list[tuple[bool, str]] = []

    step, running = f["autopilot_step_age_s"], f["autopilot_step_running_s"]
    if step is None:
        said.append((True, "The autopilot has not looked at its list yet since the app started."))
    elif (running or step) > STEP_LATE_S:
        said.append((False, _stuck(running or step)))
    else:
        said.append((True, f"The autopilot looked at its list {_ago(step)}."))

    zoom = f["zoom_ok_age_s"]
    if zoom is None:
        said.append((not f["autopilot_enabled"], "Zoom has not answered the autopilot yet."))
    else:
        late = f["autopilot_enabled"] and zoom > ZOOM_LATE_S
        said.append((not late, f"Zoom last answered {_ago(zoom)}." + (
            " New meetings are not seen until it does." if late else "")))

    said.append({
        "on": (True, "The YouTube channel is connected."),
        "off": (False, "No YouTube channel is connected: nothing can be posted."),
        "lost": (False, "YouTube refused the saved sign-in: connect the channel again, nothing can be posted until then."),
    }[f["youtube_link"]])

    if f["disk_free_bytes"] is not None:
        low = f["disk_free_bytes"] < get_settings().low_disk_cleanup_bytes
        said.append((not low, f"{f['disk_free_bytes'] / GB:.0f} GB of {f['disk_total_bytes'] / GB:.0f} GB on the disk "
                              "are free." + (" That is little: old jobs are deleted to make room." if low else "")))

    said.append(_backup_line(f))
    said.extend(_memory_lines(f))
    return [{"ok": ok, "text": text} for ok, text in sorted(said, key=lambda line: line[0])]


def _backup_line(f: dict) -> tuple[bool, str]:
    away, failed, most = f["backup_age_s"], f["backup_failed_age_s"], publishing.current().backup_warn_hours
    if failed is not None and (away is None or failed < away):
        last = f"the last good one is from {_ago(away)}" if away is not None else "there is no good one yet"
        return False, f"The backup failed {_ago(failed)} ({_backup().get('reason') or 'no reason given'}); {last}."
    if away is None:
        return most == 0, "No backup has left this server yet."
    late = most > 0 and away > most * 3600
    return not late, f"The last backup left this server {_ago(away)}." + (" That is too long ago." if late else "")


def _memory_lines(f: dict):
    limit = f["memory_limit_bytes"]
    needed = memory.summary()
    if needed["peak_mb"] is not None:
        text = f"The most memory a meeting needed in the last 30 days: {needed['peak_mb'] / 1024:.1f} GB"
        if needed["peak_transcribing_mb"] is not None:
            text += f" ({needed['peak_transcribing_mb'] / 1024:.1f} GB when it was transcribed here)"
        near = limit is not None and needed["peak_mb"] * memory.MB > 0.9 * limit
        text += f". The limit is {limit / GB:.1f} GB." if limit else ". There is no limit."
        yield not near, text + (" That is close." if near else "")
    if needed["per_video_second"] is not None:
        yield True, (f"One minute of a meeting takes about {needed['per_video_second']:.1f} minutes of work "
                     f"(middle of {needed['jobs']} job{'' if needed['jobs'] == 1 else 's'}).")
