"""What a meeting may be called outside the Editor's own page: in the Command Center and to a model.

A meeting that must never be posted has no name there at all; it is only counted. A meeting of a team
nobody has decided about is "a meeting of a new team", except in the one inbox item that asks about
that team, which says `private_title`. Everything the console and the chat say goes through here.
"""

from __future__ import annotations

from archive import allowed, db
from archive.rule import NEVER_POST, OK, TEAM_OFF
from publish import series

NEW_TEAM = "a meeting of a new team"
PRIVATE = "a private meeting"


def reason_of(topic: str | None, meeting_id: object = None, team: str | None = None, title: str | None = None) -> str:
    """ok, undecided, never_post or team_off."""
    return allowed(topic, meeting_id, team, title=title).reason


def never(reason: str) -> bool:
    return reason in (NEVER_POST, TEAM_OFF)


def called(name: str | None, reason: str, day: str | None = None) -> str:
    """The name in a sentence: '"Garden robots" of 2026-12-03', or what is said in its place."""
    if never(reason):
        return PRIVATE
    if reason != OK or not name:
        return NEW_TEAM
    return f'"{" ".join(name.split())}"' + (f" of {day[:10]}" if day else "")


def of_meeting(m) -> tuple[str, str]:
    """(what an autopilot meeting is called, why)."""
    reason = reason_of(m.topic, m.meeting_id, m.series_key)
    return called(m.topic, reason, m.start_time), reason


def of_job(job) -> tuple[str, str]:
    info = job.zoom_meeting if isinstance(job.zoom_meeting, dict) else {}
    reason = reason_of(info.get("topic"), info.get("meeting_id") or info.get("id"), None, job.title)
    return called(job.title or info.get("topic"), reason, job.meeting_date), reason


def of_upload(u) -> tuple[str, str]:
    """(the video's own title, why): for a video on the channel or on its way there."""
    with db.connect() as con:
        kept = db.get(con, "meeting", u.job_id) or {}
    reason = reason_of(u.topic or kept.get("topic"), u.meeting_id or kept.get("meeting_id"), kept.get("team_key"), u.meeting)
    return called(u.title or u.meeting, reason), reason


def team(key: str) -> str | None:
    """A team's name when it may be said: it is decided, and not one that is never posted."""
    row = series.lookup_key(key)
    if row is None or row.tier not in ("public", "archive") or series._never_post_hit(row) is not None:
        return None
    return row.label
