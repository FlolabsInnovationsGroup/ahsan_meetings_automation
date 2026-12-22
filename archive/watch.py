"""Two questions asked every few minutes, and what the other buddies are told.

- Is it public by now? A video is uploaded long before it can be seen (the
  release plan gives it a time). Only when YouTube itself says "public" is it
  marked so, and media.reel.published.v1 is sent for a Short.
- May it still be used? When a Short that was allowed before is not any more,
  media.reel.withdrawn.v1 is sent, once.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from core.logging import get_logger

from . import db
from .rule import NEVER_POST, OK, TEAM_OFF, UNDECIDED, Verdict, allowed

logger = get_logger(__name__)

PUBLISHED, WITHDRAWN = "media.reel.published.v1", "media.reel.withdrawn.v1"
BATCH = 50  # videos.list takes 50 ids for one unit
# how long a video that should be public is looked at in every round; after that once a day
CLOSELY = timedelta(hours=24)
DAILY = timedelta(hours=24)
GIVE_UP = timedelta(days=120)  # it was made private by a person, or deleted

_REELS = ("SELECT reel.*, meeting.topic, meeting.title AS meeting_title, meeting.meeting_id, meeting.team_key, meeting.source, "
          "meeting.replaced_at, video.url, video.video_id, video.publish_at, video.posted_at, video.public "
          "FROM reel JOIN meeting ON meeting.job_id=reel.job_id "
          "LEFT JOIN video ON video.job_id=reel.job_id AND video.kind='short' AND video.idx=reel.idx ")


def verdict_of(row: dict, *, in_public: bool, known: dict | None = None) -> Verdict:
    """allowed() for a row that has the meeting's topic, meeting_title, meeting_id and
    team_key. `known` holds the answers of this round: many rows share a meeting."""
    key = (row["topic"], row["meeting_title"], row["meeting_id"], row["team_key"], in_public)
    if known is not None and key in known:
        return known[key]
    found = allowed(row["topic"], row["meeting_id"], row["team_key"], title=row["meeting_title"], in_public=in_public)
    if known is not None:
        known[key] = found
    return found


# ------------------------------------------------------------------ is it public


def _parse(raw: str | None) -> datetime | None:
    return datetime.fromisoformat(raw) if raw else None


def look_on_youtube(now: datetime | None = None) -> int:
    """Ask YouTube about every video that should be public by now. Returns how many
    turned public. Costs one quota unit for 50 videos, and nothing when none is due."""
    from publish import optional, youtube, youtube_extra

    now = now or datetime.now(UTC)
    with db.connect() as con:
        waiting = db.rows(con, "SELECT * FROM video WHERE public=0 AND video_id IS NOT NULL AND video_id != ''")
    due = [row["video_id"] for row in waiting if _due(row, now)]
    if not due or not youtube.youtube_status().get("connected"):
        return 0
    turned = 0
    for start in range(0, len(due), BATCH):
        batch = due[start: start + BATCH]
        answer = optional.call("public", 1, lambda ids=batch: youtube_extra.privacy_of(ids))
        if answer.status != optional.DONE:
            logger.warning("could not ask YouTube what is public: %s", answer.reason)
            break
        with db.connect() as con:
            con.executemany("UPDATE video SET checked_at=? WHERE video_id=?", [(db.stamp(now), vid) for vid in batch])
        turned += seen(answer.value)
    return turned


def _due(row: dict, now: datetime) -> bool:
    since = _parse(row["publish_at"]) or _parse(row["posted_at"])
    if since is None or since > now or now - since > GIVE_UP:
        return False
    asked = _parse(row["checked_at"])
    return asked is None or asked < since or now - since < CLOSELY or now - asked >= DAILY


def seen(privacy: dict[str, str]) -> int:
    """What YouTube said about these videos (id -> public, unlisted, private), from here
    or from the daily scans. Returns how many turned public."""
    turned, now = 0, db.now_iso()
    with db.connect() as con:
        for row in db.rows(con, "SELECT * FROM video WHERE video_id IS NOT NULL AND video_id != ''"):
            said = privacy.get(row["video_id"])
            if said is None or bool(row["public"]) == (said == "public"):
                continue
            key = (row["job_id"], row["kind"], row["idx"])
            if said == "public":
                turned += 1
                db.put(con, "video", key, public=1, updated_at=now,
                       public_at=row["public_at"] or row["publish_at"] or row["posted_at"] or now)
            else:
                db.put(con, "video", key, public=0, updated_at=now)
            if row["kind"] == "short":
                con.execute("UPDATE reel SET updated_at=? WHERE job_id=? AND idx=?", (now, row["job_id"], row["idx"]))
    return turned


def gone(there: set[str], since: datetime) -> int:
    """A complete scan of the channel, started at `since`, found only the videos `there`: a public
    one of ours that is not among them was deleted on YouTube. Returns how many. Should one be found
    again later, seen() puts it right."""
    lost, before, now = 0, db.stamp(since), db.now_iso()
    with db.connect() as con:
        for row in db.rows(con, "SELECT * FROM video WHERE public=1 AND video_id IS NOT NULL AND video_id != ''"):
            if row["video_id"] in there or max(row["posted_at"] or "", row["updated_at"] or "") >= before:
                continue  # it is there, or it went up (or public) while the scan ran
            lost += 1
            db.put(con, "video", (row["job_id"], row["kind"], row["idx"]), public=0, updated_at=now)
            if row["kind"] == "short":
                con.execute("UPDATE reel SET updated_at=? WHERE job_id=? AND idx=?", (now, row["job_id"], row["idx"]))
    return lost


# ------------------------------------------------------------------ telling the others


def _tell(event: str, data: dict) -> bool:
    from buddy import runtime

    return runtime.queue_event(event, data)


def tell_published() -> int:
    """Send the news about every Short that is public and was not announced yet."""
    known: dict = {}
    told = 0
    with db.connect() as con:
        waiting = db.rows(con, _REELS + "WHERE video.public=1 AND reel.published_told=0 AND reel.withdrawn_at IS NULL")
    for row in waiting:
        if not row["url"] or not verdict_of(row, in_public=True, known=known).ok:
            continue
        at = row["publish_at"] or row["posted_at"]
        if _tell(PUBLISHED, {"reel_id": row["reel_id"], "meeting_id": row["meeting_id"] or row["job_id"],
                             "youtube_url": row["url"], "job_id": row["job_id"], **({"published_at": at} if at else {})}):
            _put(row["reel_id"], published_told=1, offered=1)
            told += 1
    return told


def check_withdrawn() -> int:
    """Look at every Short once more: may it still be used? Returns how many were taken back."""
    known: dict = {}
    taken = 0
    usable = []
    with db.connect() as con:
        reels = db.rows(con, _REELS)
    for row in reels:
        verdict = verdict_of(row, in_public=True, known=known)
        if not verdict.certain:
            continue
        now = db.now_iso()
        if row["withdrawn_at"] is None:
            if verdict.reason == UNDECIDED and not row["undecided"]:
                _put(row["reel_id"], undecided=1)
            elif verdict.reason == OK and row["undecided"]:  # news for a caller that asks what changed
                _put(row["reel_id"], undecided=0, offered=1, updated_at=now)
            elif verdict.reason == OK and not row["offered"]:
                usable.append(row["reel_id"])
            elif verdict.reason in (NEVER_POST, TEAM_OFF):
                _put(row["reel_id"], withdrawn_at=now, withdrawn_reason=verdict.reason, updated_at=now, withdrawn_told=0)
                row |= {"withdrawn_at": now, "withdrawn_reason": verdict.reason, "withdrawn_told": 0}
                taken += 1
        elif verdict.reason == OK and row["withdrawn_reason"] != "owner":  # the owner allows it again
            _put(row["reel_id"], withdrawn_at=None, withdrawn_reason=None, withdrawn_told=0, undecided=0, updated_at=now,
                 offered=1)
            continue
        if (row["withdrawn_at"] and row["offered"] and not row["withdrawn_told"]
                and _tell(WITHDRAWN, {"reel_id": row["reel_id"], "reason_code": row["withdrawn_reason"]})):
            _put(row["reel_id"], withdrawn_told=1)
    offered(usable)
    return taken


def offered(reel_ids: list[str]) -> None:
    """Others may know these from now on, so they must hear when one may not be used any more."""
    with db.connect() as con:
        con.executemany("UPDATE reel SET offered=1 WHERE reel_id=?", [(reel_id,) for reel_id in reel_ids])


def _put(reel_id: str, **fields) -> None:
    with db.connect() as con:
        db.put(con, "reel", (reel_id,), **fields)
