"""What the Editor already knows about its videos and meetings, for the Growth buddy.

Read-only and never calls YouTube: the numbers come from the views database the daily pull fills
(analytics/db.py), everything else from the archive, so a video is still here when its job is long gone.
A video or meeting of a never-post (or not yet decided) team is never listed.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

from analytics import db as views
from analytics import yta
from archive import db, keep, watch
from publish import settings as publishing

from . import reels
from .errors import BuddyError
from .paging import page, time_of

log = logging.getLogger("buddy.stats")

NOT_READ_YET = "The Editor does not read this from YouTube yet."


def _when(text) -> datetime | None:
    found = db.when(text)
    return datetime.fromisoformat(found) if found else None


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _round(value, digits=2):
    return None if value is None else round(float(value), digits)


def _meetings() -> dict[str, dict]:
    """The archived meetings that may be talked about, by job."""
    keep.catch_up()
    with db.connect() as con:
        rows = db.rows(con, "SELECT *, title AS meeting_title FROM meeting WHERE replaced_at IS NULL")
    known: dict = {}
    return {row["job_id"]: row for row in rows if watch.verdict_of(row, in_public=False, known=known).ok}


_WATCHED = (
    "SELECT video_id, SUM(minutes_watched) m, SUM(subs_gained) s, SUM(engaged_views) e, COUNT(*) n, "
    "SUM(CASE WHEN avg_view_duration_s IS NOT NULL AND views > 0 THEN avg_view_duration_s * views END) d, "
    "SUM(CASE WHEN avg_view_duration_s IS NOT NULL AND views > 0 THEN views END) dv, "
    "SUM(CASE WHEN avg_view_pct IS NOT NULL AND views > 0 THEN avg_view_pct * views END) p, "
    "SUM(CASE WHEN avg_view_pct IS NOT NULL AND views > 0 THEN views END) pv FROM yta_daily GROUP BY video_id")
_LATEST = ("SELECT s.* FROM snapshots s JOIN (SELECT video_id, MAX(day) day FROM snapshots GROUP BY video_id) l "
           "ON l.video_id=s.video_id AND l.day=s.day")


def _watch_numbers(row, engaged: bool) -> dict:
    if row is None:
        return dict.fromkeys(("watch_time_min", "subscribers_gained", "avg_view_duration_s", "avg_view_pct",
                              "engaged_views"))
    return {"watch_time_min": _round(row["m"]), "subscribers_gained": row["s"],
            "avg_view_duration_s": _round(row["d"] / row["dv"]) if row["dv"] else None,
            "avg_view_pct": _round(row["p"] / row["pv"]) if row["pv"] else None,
            "engaged_views": row["e"] if engaged else None}


def list_video_stats(since: str | None = None, limit: int | None = None, *, changed_since: str | None = None,
                     cursor: str | None = None) -> tuple[list[dict], str | None]:
    """Our videos that are public by now, newest first; `changed_since` leaves out those YouTube was not
    read for since then."""
    after, read_after = time_of(since, "since"), time_of(changed_since, "changed_since")
    cap = publishing.current().buddy_stats_limit if limit is None else limit
    now = datetime.now(UTC)
    meetings, names = _meetings(), {}
    with db.connect() as con:
        made = {row["video_id"]: row for row in db.rows(con, "SELECT * FROM video WHERE video_id IS NOT NULL")}
        reel_ids = {(row["job_id"], row["idx"]): row["reel_id"] for row in db.rows(con, "SELECT * FROM reel")}
    out: list[tuple[str, dict]] = []
    with views.connect() as con:
        # YouTube may refuse to say which views were engaged; plain views are stored in their place then
        engaged = not con.execute("SELECT 1 FROM meta WHERE key=? AND value!=''", (yta.META_FALLBACK,)).fetchone()
        latest = {row["video_id"]: row for row in con.execute(_LATEST)}
        watched = {row["video_id"]: row for row in con.execute(_WATCHED)}
        rows = [dict(row) for row in con.execute(
            "SELECT * FROM videos WHERE ours=1 AND job_id != '' AND kind IN ('full','topic','short')")]
    for row in rows:
        meeting, snap = meetings.get(row["job_id"]), latest.get(row["video_id"])
        public = _when(row["publish_at"]) or _when(row["published_at"])
        if (meeting is None or public is None or public > now or (after is not None and public <= after)
                or snap is None or snap["views"] is None):  # not public yet, or no count read yet: nothing honest to say
            continue
        read_at = _when(snap["at"]) or now
        if read_after is not None and read_at <= read_after:
            continue
        note = made.get(row["video_id"]) or {}
        reel_id = reel_ids.get((note.get("job_id"), note.get("idx"))) if row["kind"] == "short" else None
        out.append((db.stamp(public), {
            "video_id": row["video_id"], "kind": row["kind"], "job_id": row["job_id"], "reel_id": reel_id,
            "title": row["title"] or note.get("title") or row["video_id"],
            "team": reels.team_name(meeting["team_key"], meeting["team"], names) or row["series_label"] or None,
            "published_at": _iso(public), "duration_s": _round(row["duration_s"] or note.get("duration_s")),
            "views": int(snap["views"]), "likes": snap["likes"], "comments": snap["comments"],
            "impressions": None, "ctr": None, **_watch_numbers(watched.get(row["video_id"]), engaged),
            "updated_at": _iso(read_at), "source_at": _iso(read_at),
            "public": (row["privacy"] == "public") if row["privacy"] else bool(note.get("public")),
            "hook": row["screen_hook"] or note.get("hook"), "title_style": row["title_style"] or note.get("title_style"),
            "short_style": row["short_style"] or note.get("short_style"), "layout": row["layout"] or note.get("layout"),
            "thumb_arm": row["thumb_arm"] or note.get("thumb_arm"), "own_score": note.get("own_score"),
            "on_camera_share": note.get("on_camera_share"), "quality_state": db.shown_quality(note.get("quality_state")),
            "experiment_id": note.get("experiment_id"), "arm": note.get("arm"),
        }))
    found, more = page(out, lambda pair: (pair[0], pair[1]["video_id"]), cap, cursor)
    return [video for _, video in found], more


def get_channel_stats() -> dict:
    """Totals over every video the daily pull knows, and the last N days (a setting) of daily numbers."""
    days = publishing.current().buddy_stats_days
    start = (datetime.now(UTC).date() - timedelta(days=days)).isoformat()
    with views.connect() as con:
        total = con.execute(
            "SELECT COUNT(*) n, SUM(s.views) v FROM videos x JOIN snapshots s ON s.video_id = x.video_id AND "
            "s.day = (SELECT MAX(day) FROM snapshots WHERE video_id = x.video_id)").fetchone()
        daily = [{"date": r["day"], "views": int(r["v"] or 0), "watch_time_min": _round(r["m"]),
                  "subscribers_gained": r["s"]}
                 for r in con.execute("SELECT day, SUM(views) v, SUM(minutes_watched) m, SUM(subs_gained) s "
                                      "FROM yta_daily WHERE day >= ? GROUP BY day ORDER BY day", (start,))]
        if not daily:  # no watch-time data: the day-to-day change of the stored view counts
            daily = [{"date": r["day"], "views": int(r["v"]), "watch_time_min": None, "subscribers_gained": None}
                     for r in con.execute(
                         "SELECT day, SUM(delta) v FROM (SELECT day, views - LAG(views) OVER "
                         "(PARTITION BY video_id ORDER BY day) AS delta FROM snapshots) "
                         "WHERE delta IS NOT NULL AND day >= ? GROUP BY day ORDER BY day", (start,))]
    pull = views.last_pull()
    stamp = _when(pull["at"]) if pull else None
    subscribers = views.get_meta("subscribers")
    return {"subscribers": int(subscribers) if subscribers else None, "views": int(total["v"]) if total["n"] else None,
            "videos": int(total["n"]) if total["n"] else None,
            "updated_at": _iso(stamp or datetime.now(UTC)), "daily": daily,
            # the owner's switch: may ratios and rankings be worked out from YouTube's numbers
            "derived_numbers_allowed": publishing.current().views_rankings,
            "connected_since": db.shown(db.when(views.get_meta("connected_since"))),
            "last_ok_at": db.shown(db.when(views.get_meta("last_ok_pull")))}


def list_meetings(since: str | None = None, limit: int | None = None, *,
                  cursor: str | None = None) -> tuple[list[dict], str | None]:
    """The finished meetings, newest first. Who spoke is only a number, unless the owner shares the names."""
    after = time_of(since, "since")
    cfg = publishing.current()
    rows = []
    for row in _meetings().values():
        day = db.when(row["date"]) or row["created_at"]
        if after is None or day > db.stamp(after):
            rows.append({**row, "day": day})
    found, more = page(rows, lambda r: (r["day"], r["job_id"]), cfg.buddy_list_limit if limit is None else limit, cursor)
    wanted = {row["job_id"] for row in found}
    reel_ids: dict[str, list[str]] = {}
    video_ids: dict[str, list[str]] = {}
    with db.connect() as con:
        for reel in db.rows(con, "SELECT job_id, reel_id FROM reel ORDER BY reel_id"):
            if reel["job_id"] in wanted:
                reel_ids.setdefault(reel["job_id"], []).append(reel["reel_id"])
        for video in db.rows(con, "SELECT job_id, video_id FROM video WHERE video_id != '' ORDER BY "
                                  "CASE kind WHEN 'full' THEN 0 WHEN 'topic' THEN 1 ELSE 2 END, idx"):
            if video["job_id"] in wanted:
                video_ids.setdefault(video["job_id"], []).append(video["video_id"])
    names: dict = {}
    return [{
        "job_id": row["job_id"], "title": row["title"] or row["job_id"],
        "team": reels.team_name(row["team_key"], row["team"], names) or None,
        "date": row["date"] or row["day"][:10], "duration_s": row["duration_s"],
        "topics": json.loads(row["topics"] or "[]")[: cfg.buddy_meeting_topics],
        "speaker_count": row["speaker_count"],
        "speakers": json.loads(row["speakers"] or "[]") if cfg.buddy_share_speaker_names else [],
        "reel_ids": reel_ids.get(row["job_id"], []), "video_ids": video_ids.get(row["job_id"], []),
    } for row in found], more


# ---- what YouTube says about one video in detail: not read yet, and said so ----


def get_video_days() -> dict:
    return {"days": [], "unavailable": {"days": NOT_READ_YET}}


def get_video_detail(video_id: str) -> dict:
    meetings = _meetings()
    with db.connect() as con:
        if not any(row["job_id"] in meetings for row in db.rows(con, "SELECT job_id FROM video WHERE video_id=?", video_id)):
            raise BuddyError("NOT_FOUND", "There is no such video.")
    return {"video_id": video_id, "curve": None, "curve_age_days": None, "traffic": [], "search_terms": [],
            "edit_map": [], "marks": dict.fromkeys(("watched_at_3s", "watched_at_30s", "biggest_loss_at_s")),
            "unavailable": dict.fromkeys(("curve", "traffic", "search_terms", "edit_map", "marks"), NOT_READ_YET)}


def list_search_terms() -> dict:
    return {"terms": [], "as_of": None, "next_cursor": None, "unavailable": {"terms": NOT_READ_YET}}
