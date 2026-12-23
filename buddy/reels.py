"""The reels the Editor made, for the other buddies: listing them, describing one, handing out its file.

A reel is a Short of a finished meeting. What is known of it comes from the archive and its file from the
shelf, so both are here long after the job's own files are gone. Every answer asks archive.allowed() at that
moment, and nothing of a meeting that must not be posted (or is not decided yet) is ever listed or served.
"""

from __future__ import annotations

import json
import logging

from api.jobs import job_store
from archive import db, keep, watch
from archive.rule import OK, UNDECIDED
from publish import describe, series
from publish import settings as publishing
from reels import shelf

from .errors import BuddyError
from .paging import page, time_of

log = logging.getLogger("buddy.reels")

CLEAN, YOUTUBE = "clean", "youtube"
VARIANTS = (YOUTUBE, CLEAN)
WITHDRAWN, EXPIRED, UNKNOWN = "withdrawn", "expired", "unknown"
_SQL = (
    "SELECT reel.*, meeting.topic, meeting.title AS meeting_title, meeting.meeting_id, meeting.team_key, meeting.team, "
    "meeting.private_in_shorts, video.url, video.publish_at, video.posted_at, video.public, video.description, "
    "video.layout, video.own_score, video.quality_state, video.quality_notes, video.experiment_id, video.arm "
    "FROM reel JOIN meeting ON meeting.job_id=reel.job_id "
    "LEFT JOIN video ON video.job_id=reel.job_id AND video.kind='short' AND video.idx=reel.idx ")


def team_name(team_key: str | None, team: str | None, names: dict | None = None) -> str:
    """The team as it is called now: a new name in the Teams list counts for old meetings too."""
    names = {} if names is None else names
    if team_key and team_key not in names:
        row = series.lookup_key(team_key)
        names[team_key] = row.label if row is not None else ""
    return names.get(team_key or "") or team or ""


def _job(row: dict):
    try:
        return job_store.get(row["job_id"])
    except Exception:  # noqa: BLE001 - an unreadable job.json: the archive and the shelf still answer
        log.warning("job %s: job.json could not be read", row["job_id"])
        return None


def available(row: dict) -> bool:
    """Its file can be handed out: it is on the shelf, or its job still has it."""
    return shelf.path_of(row) is not None or shelf.can_put(row, _job(row))


def state_of(row: dict, known: dict | None = None) -> str:
    """The reason code of the contract: ok, never_post, team_off, undecided, withdrawn or expired."""
    verdict = watch.verdict_of(row, in_public=True, known=known)
    if not verdict.ok:
        return verdict.reason
    if row["withdrawn_at"] and row["withdrawn_reason"] == "owner":
        return WITHDRAWN
    if row["quality_state"] == "hold" and not row["url"]:  # a person has not looked at it yet
        return UNDECIDED
    job = _job(row)
    if (row if job is None else vars(job))["private_in_shorts"]:  # the owner called a line in it private: only a new edit may go out
        return UNDECIDED
    return OK if available(row) else EXPIRED


def _summary(row: dict, names: dict | None = None) -> dict:
    return {
        "reel_id": row["reel_id"],
        "meeting_id": row["meeting_id"] or row["job_id"],
        "team": team_name(row["team_key"], row["team"], names),
        "title": row["title"] or f"Clip {row['idx']}",
        "duration_s": round(row["duration_s"] or 0.0, 2),
        "youtube_url": row["url"],
        "youtube_published_at": db.shown(row["publish_at"] or row["posted_at"]) if row["url"] else None,
        "created_at": db.shown(row["created_at"]),
        "job_id": row["job_id"],
        "width": row["width"],
        "height": row["height"],
        "youtube_public": bool(row["public"]),
        "updated_at": db.shown(row["updated_at"]),
        "hook": row["hook"],
        "style": row["style"],
        "own_score": row["own_score"],
        "quality": {"state": db.shown_quality(row["quality_state"]), "notes": json.loads(row["quality_notes"] or "[]")},
        "experiment_id": row["experiment_id"],
        "arm": row["arm"],
    }


def list_reels(since: str | None = None, limit: int | None = None, *, changed_since: str | None = None,
               cursor: str | None = None) -> tuple[list[dict], str | None]:
    """The reels that can be used now, newest first; with `changed_since` those that changed later than
    that, the oldest change first, so a caller can carry on from the last one it saw."""
    made_after, changed_after = time_of(since, "since"), time_of(changed_since, "changed_since")
    cap = publishing.current().buddy_list_limit if limit is None else limit
    keep.catch_up()
    where, args = "", []
    for column, after in (("created_at", made_after), ("updated_at", changed_after)):
        if after is not None:
            where += f"AND reel.{column} > ? "
            args.append(db.stamp(after))
    with db.connect() as con:
        rows = db.rows(con, f"{_SQL} WHERE 1=1 {where}", *args)
    known: dict = {}
    rows = [row for row in rows if state_of(row, known) == OK]
    by = "created_at" if changed_after is None else "updated_at"
    found, more = page(rows, lambda r: (r[by], r["reel_id"]), cap, cursor, newest_first=changed_after is None)
    names: dict = {}
    watch.offered([row["reel_id"] for row in found if not row["offered"]])
    return [_summary(row, names) for row in found], more


def _find(reel_id: str) -> dict | None:
    keep.catch_up()
    with db.connect() as con:
        rows = db.rows(con, f"{_SQL} WHERE reel.reel_id=?", reel_id)
    return rows[0] if rows else None


def find_reel(reel_id: str) -> dict:
    """The reel, when it can be used and its file is here. Everything else is the same answer, "no such
    reel": why it can't be used is not said here (check_reel does)."""
    row = _find(reel_id)
    if row is None or state_of(row) != OK:
        raise BuddyError("NOT_FOUND", "There is no such reel.")
    return row


def check_reel(reel_id: str) -> dict:
    """May this reel be published now? Never holds a title."""
    row = _find(reel_id)
    reason = state_of(row) if row is not None else UNKNOWN
    allowed = reason in (OK, EXPIRED)
    return {"reel_id": reel_id, "allowed": allowed, "available": reason == OK, "reason_code": reason,
            "youtube_public": allowed and bool(row["public"])}


def on_shelf(row: dict) -> dict:
    """The same reel with its file on the shelf: put there now when the last round has not done so yet."""
    if shelf.path_of(row) is not None:
        return row
    try:
        job = _job(row)
        if job is not None:
            shelf.put(row, job)
    except shelf.NoRoom as exc:
        log.warning("%s: %s", row["reel_id"], exc)
        raise BuddyError("UNAVAILABLE", "The server has no room to hand out this reel right now.") from exc
    found = _find(row["reel_id"])
    if found is None or shelf.path_of(found) is None:
        raise BuddyError("NOT_FOUND", "There is no such reel.")
    return found


def detail(row: dict, variant: str = YOUTUBE) -> dict:
    """get_reel's answer without the links: `row` as on_shelf() gave it."""
    file = {"duration_s": round(row["duration_s"] or 0.0, 2), "sha256": row["sha256"], "size_bytes": row["bytes"]}
    if variant == CLEAN:
        if shelf.path_of(row, CLEAN) is None:
            if row["cut_at_s"] is not None:  # it is tried again in the next round
                raise BuddyError("UNAVAILABLE", "The version of this reel for other apps is not ready yet. Try again in a few minutes.")
            raise BuddyError("UNSUPPORTED_OPERATION",
                             f"There is no version of this reel for other apps: {row['clean_problem'] or shelf.OLD_REEL}.")
        file = {"duration_s": round(row["clean_s"] or row["duration_s"] or 0.0, 2), "sha256": row["clean_sha256"],
                "size_bytes": row["clean_bytes"]}
    return {**_summary(row), **file, "variant": variant, "transcript_excerpt": _excerpt(row["excerpt"]),
            "description": _description(row), "cover_at_s": row["cover_at_s"]}


def _excerpt(text: str | None) -> str | None:
    if not text:
        return None
    cap = publishing.current().buddy_excerpt_chars
    return text if len(text) <= cap else text[: cap - 1].rstrip() + "…"


def _description(row: dict) -> str | None:
    """The YouTube description the Short went up with, once it is on the channel."""
    if row["url"] is None:
        return None
    if row["description"]:
        return row["description"]
    job = _job(row)
    if job is None:
        return None
    try:  # posted before the archive kept the text: written anew as the app would
        info = next(i for i in describe.load_shorts(job) if i.index == row["idx"])
        return describe.short_description(info, job, job.youtube_url if job.youtube_status == "published" else None) or None
    except Exception:  # noqa: BLE001
        log.warning("%s: no description", row["reel_id"])
        return None

