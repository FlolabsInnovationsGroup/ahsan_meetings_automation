"""At which second viewers leave: YouTube's viewing curve of each of our videos.

One question per video (dimensions=elapsedVideoTimeRatio), 100 points, each the part of the viewers
still watching there (it can be over 1 where people watch again) and how that compares with other
videos of about the same length (0.5 = like most). It is read for the first days of a video's life
(the setting views_retention_days, 3, 7 and 28 days), so that two videos can be compared at the same
age. YouTube gives no curve for a video that hardly anybody watched.

marks() reads a few seconds off the curve, with our own edit (archive/edit_map.py) beside it.
"""

from __future__ import annotations

import itertools
import json
from datetime import UTC, date, datetime, timedelta

from core.logging import get_logger

from . import db, yta

logger = get_logger(__name__)

META_STATUS = "retention_status"
MOST = 60  # videos in one day; the rest follow on the next ones, newest first
TRIES = 3  # a curve that came back empty is asked for again, this often in all...
AGAIN = timedelta(days=3)  # ...and not sooner than this


def public_day(video: dict) -> date | None:
    """The day (Pacific) the video went public, None while it has not."""
    from publish import quota

    planned = video["publish_at"] if video["privacy"] != "public" else None
    try:
        at = datetime.fromisoformat(str(planned or video["published_at"]).replace("Z", "+00:00"))  # noqa: FURB162
    except ValueError:
        return None
    at = at if at.tzinfo else at.replace(tzinfo=UTC)
    return date.fromisoformat(quota.day_of(at)) if at <= datetime.now(UTC) else None


def _due(ages: list[int]) -> list[tuple[str, int, str, str]]:
    """(video, age, first day, last day) of the curves to read now: the oldest age each video has reached."""
    newest = date.fromisoformat(yta.newest_day())
    now, out = datetime.now(UTC), []
    with db.connect() as con:
        videos = [dict(r) for r in con.execute("SELECT * FROM videos WHERE ours=1 AND privacy IN ('public', 'unlisted')")]
        had = {(r["video_id"], r["age_days"]): dict(r) for r in con.execute("SELECT * FROM retention")}
    for video in videos:
        since = public_day(video)
        reached = [a for a in ages if since is not None and since + timedelta(days=a) <= newest]
        if not reached:
            continue
        age = max(reached)
        before = had.get((video["video_id"], age))
        if before is not None and (before["points"] != "[]" or before["tries"] >= TRIES
                                   or now - datetime.fromisoformat(before["at"]) < AGAIN):
            continue
        out.append((since, (video["video_id"], age, since.isoformat(), (since + timedelta(days=age)).isoformat())))
    return [row for _, row in sorted(out, reverse=True)][:MOST]


def pull(service=None) -> dict:
    """Read the curves that are due. Never raises; returns {ok, ran, status, videos}."""
    result = {"ok": False, "ran": False, "status": "", "videos": 0}

    def finish(status: str) -> dict:
        return yta._finish(result, status, META_STATUS)

    try:
        from publish import settings as publishing_settings
        from publish import youtube

        ages = list(publishing_settings.current().views_retention_days)
        if not any(ages):
            return finish("The viewing curves are switched off")
        if not youtube.has_scope(yta.SCOPE):
            return finish(yta.RECONNECT)
        due = _due([a for a in ages if a])
        result["ran"] = True
        service = service or (yta._build_service() if due else None)

        def ask_one(item: tuple) -> list[list]:
            video, _, start, end = item
            return yta.ask(service, start, end, "audienceWatchRatio,relativeRetentionPerformance",
                           "elapsedVideoTimeRatio", filters=f"video=={video}")

        def answered(item: tuple, rows: list[list]) -> None:
            video, age, _, end = item
            points = sorted([float(r[0]), float(r[1]), yta._number(r[2]) if len(r) > 2 else None] for r in rows
                            if len(r) > 1 and yta._number(r[0]) is not None and yta._number(r[1]) is not None)
            with db.connect() as con:
                con.execute("INSERT INTO retention (video_id, age_days, points, to_day, at) VALUES (?,?,?,?,?) "
                            "ON CONFLICT (video_id, age_days) DO UPDATE SET points=excluded.points, to_day=excluded.to_day, "
                            "at=excluded.at, tries=tries+1", (video, age, json.dumps(points), end, db.now_iso()))
            result["videos"] += bool(rows)

        try:
            yta.one_by_one(due, ask_one, answered, lambda item: answered(item, []))
        except yta.Stop as stop:
            return finish(f"The viewing curves stopped: {stop}")
        result["ok"] = True
        return finish(f"{result['videos']} viewing curve{'' if result['videos'] == 1 else 's'} read")
    except Exception as exc:
        logger.exception("views: the viewing curves could not be read")
        return finish(f"The viewing curves failed: {type(exc).__name__}: {str(exc)[:150]}")


# ------------------------------------------------------------------ reading them


def curve_of(con, video_id: str) -> tuple[list, int | None, bool]:
    """(the points of the oldest age that has any, that age, whether YouTube was asked at all)."""
    rows = con.execute("SELECT * FROM retention WHERE video_id=? ORDER BY age_days DESC", (video_id,)).fetchall()
    for row in rows:
        if points := json.loads(row["points"]):
            return points, row["age_days"], True
    return [], None, bool(rows)


END_SHARE = 0.97  # without a closing card: here everybody leaves


def _at(points: list, share: float) -> float:
    """The part still watching at this part of the video, on the straight line between two points."""
    before = max((p for p in points if p[0] <= share), default=points[0])
    after = min((p for p in points if p[0] >= share), default=before)
    wide = after[0] - before[0]
    return before[1] + ((share - before[0]) / wide if wide > 0 else 0) * (after[1] - before[1])


def marks(points: list, duration_s: float | None, edit_map: list[dict]) -> dict:
    """Who is still there after 3 and after 30 seconds, and the second where most people left. None where
    the curve can't say: a point of it is a hundredth of the video, a whole minute in a long meeting.
    Leaving at the closing card, or at the very end without one, is no loss."""
    out: dict = dict.fromkeys(("watched_at_3s", "watched_at_30s", "biggest_loss_at_s"))
    if len(points) < 2 or not duration_s:
        return out
    step = duration_s * (points[-1][0] - points[0][0]) / (len(points) - 1)
    for name, second in (("watched_at_3s", 3.0), ("watched_at_30s", 30.0)):
        if step <= second < duration_s:
            out[name] = round(_at(points, second / duration_s), 3)
    over = min([part["start_s"] for part in edit_map if part["kind"] == "end_card"], default=duration_s * END_SHARE)
    falls = [(a[1] - b[1], -b[0]) for a, b in itertools.pairwise(points) if b[0] * duration_s < over]
    if falls and max(falls)[0] > 0:
        out["biggest_loss_at_s"] = round(-max(falls)[1] * duration_s, 1)
    return out
