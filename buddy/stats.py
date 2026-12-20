"""What the Editor already knows about its videos and meetings, for the Growth buddy.

Read-only and never calls YouTube: the numbers come from the views database the daily pull fills
(analytics/db.py) and the job records. A video or meeting of a never-post (or not yet decided) team,
and of a job that did not finish, is never listed.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime, timedelta

from analytics import db
from api.jobs import job_store
from core.config import get_settings
from core.models import JobRecord, JobStatus
from publish import describe
from publish import settings as publishing

from . import reels
from .errors import BuddyError

log = logging.getLogger("buddy.stats")

KINDS = ("full", "topic", "short")
_UNKNOWN_SPEAKERS = {"", "speaker", "unknown"}


def _when(text) -> datetime | None:
    try:
        stamp = datetime.fromisoformat(str(text).replace("Z", "+00:00"))  # noqa: FURB162
    except (TypeError, ValueError):
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def _since(since: str | None) -> datetime | None:
    if not since:
        return None
    found = _when(since)
    if found is None:
        raise BuddyError("INVALID_INPUT", "since must be an ISO date and time.")
    return found


def _limit(limit: int | None, default: int, top: int) -> int:
    return default if limit is None else max(1, min(int(limit), top))


def _visible_job(job_id: str | None, cache: dict) -> JobRecord | None:
    """The finished job that may be talked about, or None (missing, unfinished, failed, never-post)."""
    if not job_id:
        return None
    if job_id not in cache:
        job = None
        try:
            found = job_store.get(job_id)
            if found is not None and found.status == JobStatus.DONE and not reels.never_posted(found):
                job = found
        except Exception:  # noqa: BLE001 - one unreadable job.json must not hide the rest
            log.warning("job %s: could not be read for the stats", job_id)
        cache[job_id] = job
    return cache[job_id]


def _public_at(row: dict) -> datetime | None:
    """When the video goes (or went) public: the release time when it has one, else the upload time."""
    return _when(row.get("publish_at")) or _when(row.get("published_at"))


def _iso(stamp: datetime) -> str:
    return stamp.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _round(value, digits=2):
    return None if value is None else round(float(value), digits)


def _watch(con, video_id: str) -> dict:
    row = con.execute(
        "SELECT SUM(minutes_watched) m, SUM(subs_gained) s, COUNT(*) n, "
        "SUM(CASE WHEN avg_view_duration_s IS NOT NULL AND views > 0 THEN avg_view_duration_s * views END) d, "
        "SUM(CASE WHEN avg_view_duration_s IS NOT NULL AND views > 0 THEN views END) dv, "
        "SUM(CASE WHEN avg_view_pct IS NOT NULL AND views > 0 THEN avg_view_pct * views END) p, "
        "SUM(CASE WHEN avg_view_pct IS NOT NULL AND views > 0 THEN views END) pv "
        "FROM yta_daily WHERE video_id=?", (video_id,)).fetchone()
    if not row or not row["n"]:
        return {}
    return {"watch_time_min": _round(row["m"]), "subscribers_gained": row["s"],
            "avg_view_duration_s": _round(row["d"] / row["dv"]) if row["dv"] else None,
            "avg_view_pct": _round(row["p"] / row["pv"]) if row["pv"] else None}


def list_video_stats(since: str | None = None, limit: int | None = None) -> list[dict]:
    after = _since(since)
    cap = _limit(limit, publishing.current().buddy_stats_limit, 500)
    now = datetime.now(UTC)
    cache: dict = {}
    out: list[tuple[datetime, dict]] = []
    with db.connect() as con:
        rows = con.execute("SELECT * FROM videos WHERE ours=1 AND job_id IS NOT NULL AND job_id != '' "
                           "AND kind IN ('full','topic','short')").fetchall()
        for raw in rows:
            row = dict(raw)
            public = _public_at(row)
            if public is None or public > now or (after is not None and public <= after):
                continue  # not public yet, or older than asked for
            job = _visible_job(row["job_id"], cache)
            if job is None:
                continue
            snap = con.execute("SELECT * FROM snapshots WHERE video_id=? ORDER BY day DESC LIMIT 1",
                               (row["video_id"],)).fetchone()
            if snap is None or snap["views"] is None:
                continue  # no count read yet: nothing honest to say
            reel_id = None
            if row["kind"] == "short":
                reel_id = next((reels.reel_id_of(job.job_id, i) for i, s in job.youtube_shorts.items()
                                if s.video_id == row["video_id"]), None)
            team = row.get("series_label") or reels._team(job) or None
            out.append((public, {
                "video_id": row["video_id"], "kind": row["kind"], "job_id": job.job_id, "reel_id": reel_id,
                "title": row.get("title") or row["video_id"], "team": team, "published_at": _iso(public),
                "duration_s": _round(row.get("duration_s")), "views": int(snap["views"]),
                "likes": snap["likes"], "comments": snap["comments"],
                "watch_time_min": None, "avg_view_duration_s": None, "avg_view_pct": None,
                "subscribers_gained": None, "impressions": None, "ctr": None,
                "updated_at": snap["at"] if _when(snap["at"]) else _iso(now), **_watch(con, row["video_id"]),
            }))
    out.sort(key=lambda p: p[0], reverse=True)
    return [v for _, v in out[:cap]]


def get_channel_stats() -> dict:
    """Totals over every video the daily pull knows, and the last N days (a setting) of daily numbers."""
    days = publishing.current().buddy_stats_days
    start = (datetime.now(UTC).date() - timedelta(days=days)).isoformat()
    with db.connect() as con:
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
    pull = db.last_pull()
    stamp = _when(pull["at"]) if pull else None
    return {"subscribers": None, "views": int(total["v"]) if total["n"] else None,
            "videos": int(total["n"]) if total["n"] else None,
            "updated_at": _iso(stamp or datetime.now(UTC)), "daily": daily}


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _topics_of(job: JobRecord, cap: int) -> list[str]:
    found: list[str] = [t.title for t in _safe(describe.load_topics, job)]
    chapters = _read_json(get_settings().jobs_dir / job.job_id / "chapters.json")
    for row in (chapters.get("entries") if isinstance(chapters, dict) else None) or []:
        title = row.get("title") if isinstance(row, dict) else None
        if isinstance(title, str) and title.strip().lower() != "highlights":
            found.append(title)
    seen: list[str] = []
    for title in (" ".join(t.split()) for t in found):
        if title and title.lower() not in {s.lower() for s in seen}:
            seen.append(title)
    return seen[:cap]


def _safe(fn, job):
    """fn(job), or an empty list when it fails."""
    try:
        return fn(job)
    except Exception:  # noqa: BLE001
        log.warning("job %s: %s failed", job.job_id, getattr(fn, "__name__", "read"))
        return []


def _speakers_of(job: JobRecord) -> list[str]:
    words = _read_json(get_settings().jobs_dir / job.job_id / "transcript.json")
    names: list[str] = []
    for w in words if isinstance(words, list) else []:
        name = " ".join(str(w.get("speaker") or "").split()) if isinstance(w, dict) else ""
        if name.lower() not in _UNKNOWN_SPEAKERS and name not in names:
            names.append(name)
    return names


def _duration_of(job: JobRecord) -> float | None:
    info = job.zoom_meeting if isinstance(job.zoom_meeting, dict) else {}
    try:
        minutes = float(info.get("duration_min"))
    except (TypeError, ValueError):
        return None
    return round(minutes * 60, 1) if minutes > 0 else None


def list_meetings(since: str | None = None, limit: int | None = None) -> list[dict]:
    after = _since(since)
    cfg = publishing.current()
    cap = _limit(limit, cfg.buddy_list_limit, 200)
    found: list[tuple[datetime, dict]] = []
    for job_id in job_store.list_ids():
        try:
            job = job_store.get(job_id)
        except Exception:  # noqa: BLE001
            log.warning("job %s: job.json could not be read", job_id)
            continue
        if job is None or job.status != JobStatus.DONE or reels.never_posted(job):
            continue
        day = _when(job.meeting_date) or job.created_at
        if day is None:
            continue
        day = day if day.tzinfo else day.replace(tzinfo=UTC)
        if after is not None and day <= after:
            continue
        reel_ids = [reels.reel_id_of(job_id, i) for i in sorted(_safe(describe.rendered_shorts, job))]
        video_ids = [v for v in (
            [job.youtube_video_id]
            + [s.video_id for _, s in sorted(job.youtube_topics.items(), key=lambda p: p[0])]
            + [s.video_id for _, s in sorted(job.youtube_shorts.items(), key=lambda p: p[0])]) if v]
        found.append((day, {
            "job_id": job_id, "title": " ".join(job.title.split()) or job_id, "team": reels._team(job) or None,
            "date": job.meeting_date or day.date().isoformat(), "duration_s": _duration_of(job),
            "topics": _topics_of(job, cfg.buddy_meeting_topics), "speakers": _speakers_of(job),
            "reel_ids": reel_ids, "video_ids": video_ids,
        }))
    found.sort(key=lambda p: p[0], reverse=True)
    return [m for _, m in found[:cap]]
