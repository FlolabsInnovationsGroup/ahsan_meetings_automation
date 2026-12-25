"""Watch time, engaged views, and where viewers came from, from the YouTube
Analytics API (after the reconnect that adds the yt-analytics.readonly permission).

pull_daily: one query per day, youtubeAnalytics.reports.query for that single day
with dimensions=video, sort=-views, maxResults=200 (the documented "top videos"
report, which allows these metrics). A full answer means that there may be more:
the videos that are missing in it are then asked for by their ids. Each run covers
5 Pacific days ending 2 days back and replaces those days' rows, because YouTube
fills and corrects late days. After a break it goes on from the last good day.

pull_where: the ways that led to our videos, the words people had searched for,
and the channel's day by subscribed or not and by format.

Fails soft: no permission, the API not enabled in the Cloud project, a quota
stop or any other error gives a status line and never an exception. If
YouTube rejects engagedViews, the query is repeated with plain views and
engaged views are stored as views.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

from core.logging import get_logger

from . import db

logger = get_logger(__name__)

KIND = "analytics"
DAYS = 5          # days re-read each run, ending LAG_DAYS back (Pacific time)
LAG_DAYS = 2
META_FALLBACK = "yta_plain_views"
CATCH_UP_DAYS = 60  # after a longer break the days before that stay empty
MAX_RESULTS = 200
UNITS = 1
WHERE_FIRST_DAYS = 90  # how far back the ways to our videos are read the first time
WHERE_IDS = 100  # videos in one question
TERMS_DAYS = 28  # the words people searched for are read over this many days, or YouTube hides the rare ones
TERMS_MOST = 25  # what YouTube gives for one video
TERMS_VIDEOS = 40  # asked about in one day; the longest unasked first
TERMS_KEPT_DAYS = 30
SEARCH = "YT_SEARCH"
SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"
FALLBACK_METRICS = ("views,estimatedMinutesWatched,averageViewDuration,averageViewPercentage,subscribersGained,"
                    "likes,comments")
METRICS = f"engagedViews,{FALLBACK_METRICS}"
META_STATUS = "yta_status"
META_LAST = "yta_last_day"  # the newest day that was stored whole
META_WHERE_STATUS, META_WHERE_LAST = "where_status", "where_last_day"
NOT_ENABLED = ("The YouTube Analytics API is not turned on in the Google Cloud project. "
               "Turn it on there; watch time is skipped until then.")
RECONNECT = "Reconnect to turn on view analytics"


def _build_service():
    from googleapiclient.discovery import build

    from publish import youtube

    return build("youtubeAnalytics", "v2", credentials=youtube._load_credentials(), cache_discovery=False)


def _number(value, cast=float):
    try:
        return cast(value)
    except (TypeError, ValueError):
        return None


def last_status(meta: str = META_STATUS) -> str:
    """The status line of the last watch-time pull ('' when none ran)."""
    try:
        text = db.get_meta(meta) or ""
        what, failed, _ = text.partition(" failed: ")  # the error's own name is for the log
        return f"{what} went wrong. It is tried again tomorrow." if failed else text
    except Exception:  # noqa: BLE001
        return ""


def _finish(result: dict, status: str, meta: str = META_STATUS) -> dict:
    result["status"] = status
    try:
        db.set_meta(meta, status)
    except Exception:
        logger.exception("views: could not store the watch-time status")
    return result


def _days(day_from: str, day_to: str) -> list[str]:
    a, b = date.fromisoformat(day_from), date.fromisoformat(day_to)
    return [(a + timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]


def _first_day(day_to: str, meta: str, usual_days: int, stored: str | None = None) -> str:
    """Where a run begins that ends on `day_to`: some days are read again, and after a break
    everything since the last good day is read too. `stored`: the newest day of a database from
    before that was written down."""
    end = date.fromisoformat(day_to)
    begin = end - timedelta(days=usual_days - 1)
    last = db.get_meta(meta) or stored
    if last:
        again = date.fromisoformat(last) - timedelta(days=DAYS - 2)
        begin = max(min(end - timedelta(days=DAYS - 1), again), end - timedelta(days=CATCH_UP_DAYS - 1))
    return begin.isoformat()


def _stored(meta: str, day: str) -> None:
    if day > (db.get_meta(meta) or ""):
        db.set_meta(meta, day)


def _rows(answer, fallback: bool) -> list[tuple]:
    out = []
    for row in (answer or {}).get("rows") or []:
        if not isinstance(row, list | tuple) or len(row) < 6:
            continue
        if fallback:
            video, views, minutes, dur, pct, subs, *more = row
            engaged = views
        else:
            if len(row) < 7:
                continue
            video, engaged, views, minutes, dur, pct, subs, *more = row
        likes, comments = (*more, None, None)[:2]
        out.append((str(video), _number(engaged, int), _number(views, int), _number(minutes),
                    _number(dur), _number(pct), _number(subs, int), _number(likes, int), _number(comments, int)))
    return out


def pull_daily(day_from: str | None = None, day_to: str | None = None, service=None) -> dict:
    """Fetch the watch-time numbers for each day from day_from to day_to
    (default: the last DAYS days, and after a break every day since the last good one)
    and replace those days' rows.
    Never raises; returns {ok, ran, status, calls, units, rows}."""
    result = {"ok": False, "ran": False, "status": "", "calls": 0, "units": 0, "rows": 0}
    try:
        from publish import optional, quota, youtube
        from publish import settings as publishing_settings

        if not publishing_settings.current().views_watch_time:
            return _finish(result, "Watch time is switched off")
        if not youtube.has_scope(SCOPE):
            return _finish(result, RECONNECT)
        # YouTube Analytics is keyed to Pacific days and fills in about 2 days late
        day_to = day_to or (date.fromisoformat(quota.day_of()) - timedelta(days=LAG_DAYS)).isoformat()
        with db.connect() as con:
            stored = con.execute("SELECT MAX(day) d FROM yta_daily").fetchone()["d"]
        day_from = day_from or _first_day(day_to, META_LAST, DAYS, stored)
        days = _days(day_from, day_to)
        if service is None:
            service = _build_service()
        with db.connect() as con:
            known = {r["video_id"] for r in con.execute("SELECT video_id FROM videos").fetchall()}
        remembered = False
        try:
            remembered = db.get_meta(META_FALLBACK) == "1"
        except Exception:
            logger.exception("views: could not read the plain-views fallback flag")
        metrics_now, fallback, stored, error = [FALLBACK_METRICS if remembered else METRICS], remembered, 0, ""
        result["ran"] = True
        for day in days:
            def query(d=day, ids=None):
                only = {"filters": f"video=={','.join(ids)}"} if ids else {}
                return service.reports().query(
                    ids="channel==MINE", startDate=d, endDate=d, metrics=metrics_now[0], dimensions="video",
                    sort="-views", maxResults=MAX_RESULTS, **only).execute()

            outcome = optional.call(KIND, UNITS, query, forbidden_reason=NOT_ENABLED)
            if outcome.status == optional.DONE:
                result["calls"] += 1
            if outcome.status == optional.SKIPPED and not fallback and outcome.reason != NOT_ENABLED:
                # a generic "query not supported" 400 names no metric, so retry plain whatever the message
                metrics_now[0], fallback = FALLBACK_METRICS, True
                outcome = optional.call(KIND, UNITS, query, forbidden_reason=NOT_ENABLED)
                if outcome.status == optional.DONE:
                    result["calls"] += 1
                    try:
                        db.set_meta(META_FALLBACK, "1")
                    except Exception:
                        logger.exception("views: could not remember the plain-views fallback")
            if outcome.status != optional.DONE:
                error = RECONNECT if outcome.status == optional.NEEDS_RECONNECT else (outcome.reason or outcome.status)
                break
            rows = _rows(outcome.value, fallback)
            if len(rows) >= MAX_RESULTS:  # the quietest videos of the day are not in it
                left = sorted(known - {r[0] for r in rows})
                for k in range(0, len(left), MAX_RESULTS):
                    outcome = optional.call(KIND, UNITS, lambda q=query, ids=left[k:k + MAX_RESULTS]: q(ids=ids),
                                            forbidden_reason=NOT_ENABLED)
                    if outcome.status != optional.DONE:
                        break
                    result["calls"] += 1
                    rows += _rows(outcome.value, fallback)
                if outcome.status != optional.DONE:  # half a day is not stored: it is read again next time
                    error = RECONNECT if outcome.status == optional.NEEDS_RECONNECT else (outcome.reason or outcome.status)
                    break
            rows = [r for r in rows if r[0] in known]
            with db.connect() as con:
                con.execute("DELETE FROM yta_daily WHERE day=?", (day,))
                con.executemany(
                    "INSERT OR REPLACE INTO yta_daily (video_id, day, engaged_views, views, minutes_watched, "
                    "avg_view_duration_s, avg_view_pct, subs_gained, likes, comments) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    [(r[0], day, *r[1:]) for r in rows])
            _stored(META_LAST, day)
            stored += len(rows)
        result["units"] = result["calls"] * UNITS
        result["rows"] = stored
        result["ok"] = not error
        try:
            db.add_pull(kind=KIND, calls=result["calls"], units=result["units"], videos=stored,
                        ok=result["ok"], error=error)
        except Exception:
            logger.exception("views: could not write the watch-time pulls row")
        if error:
            return _finish(result, f"Watch time stopped: {error}")
        note = " (engaged views are plain views: YouTube refused that number)" if fallback else ""
        return _finish(result, f"Watch time updated for {len(days)} day{'s' if len(days) != 1 else ''}{note}")
    except Exception as exc:
        logger.exception("views: watch-time pull failed")
        return _finish(result, f"Watch time failed: {type(exc).__name__}: {str(exc)[:150]}")


# ------------------------------------------------------------------ where they came from


class Stop(Exception):
    """A question that YouTube did not answer; nothing more is asked in this run."""


class Refused(Stop):
    """YouTube refused this very question (a 400 or 404): one about another video may still be answered."""


MOST_REFUSED = 5  # this many in a row without one answer: it is not about the videos


def one_by_one(items: list, ask_one: Callable, answered: Callable, refused: Callable) -> int:
    """Asks about each item. One that YouTube refuses does not keep the others from being read; it is
    noted (`refused`) only when another one was answered, so that a refusal of everything uses up no
    tries. Raises Stop when nothing was answered. Returns how many were."""
    count, waiting, last = 0, [], None
    for item in items:
        try:
            found = ask_one(item)
        except Refused as stop:
            logger.warning("views: YouTube refused one video: %s", stop)
            waiting, last = [*waiting, item], stop
            if not count and len(waiting) >= MOST_REFUSED:
                raise
            continue
        answered(item, found)
        count += 1
    if last is not None and not count:
        raise last
    for item in waiting:
        refused(item)
    return count


def ask(service, start: str, end: str, metrics: str, dimensions: str, **more) -> list[list]:
    """The rows of one Analytics report. Raises Stop with the reason when there is no answer."""
    from publish import optional

    outcome = optional.call(KIND, UNITS, lambda: service.reports().query(
        ids="channel==MINE", startDate=start, endDate=end, metrics=metrics, dimensions=dimensions, **more).execute(),
        forbidden_reason=NOT_ENABLED)
    if outcome.status != optional.DONE:
        raise (Refused if outcome.this_one else Stop)(
            RECONNECT if outcome.status == optional.NEEDS_RECONNECT else (outcome.reason or outcome.status))
    return [row for row in (outcome.value or {}).get("rows") or [] if isinstance(row, list | tuple)]


def newest_day() -> str:
    """The newest day (Pacific) that YouTube has numbers for."""
    from publish import quota

    return (date.fromisoformat(quota.day_of()) - timedelta(days=LAG_DAYS)).isoformat()


def our_videos(con) -> list[str]:
    return [r["video_id"] for r in con.execute("SELECT video_id FROM videos WHERE ours=1 ORDER BY video_id")]


def _traffic(service, start: str, end: str, videos: list[str]) -> int:
    """Views by the way that led to the video, for each video and day."""
    count = 0
    for k in range(0, len(videos), WHERE_IDS):
        ids = videos[k:k + WHERE_IDS]
        # YouTube names the video in the answer only when it was asked about several
        one = len(ids) == 1
        found = ask(service, start, end, "views", "day,insightTrafficSourceType" if one else "video,day,insightTrafficSourceType",
                    filters=f"video=={','.join(ids)}")
        rows = [(video, day, source, _number(views, int)) for video, day, source, views in
                ([ids[0], *row] if one else row for row in found) if video in ids]
        with db.connect() as con:
            con.execute(f"DELETE FROM traffic_daily WHERE day BETWEEN ? AND ? AND video_id IN ({','.join('?' * len(ids))})",
                        (start, end, *ids))
            con.executemany("INSERT OR REPLACE INTO traffic_daily (video_id, day, source, views) VALUES (?,?,?,?)", rows)
        count += len(rows)
    return count


def _splits(service, start: str, end: str) -> None:
    """The channel's days, by subscribed or not and by format. YouTube may refuse one of them: then the
    other numbers still come."""
    for split, dimension, metrics in (
            ("subscribed", "subscribedStatus", "engagedViews,views,estimatedMinutesWatched"),
            ("format", "creatorContentType", "engagedViews,views,estimatedMinutesWatched,subscribersGained")):
        try:
            found = ask(service, start, end, metrics, f"day,{dimension}")
        except Stop as stop:
            logger.warning("views: the days by %s were not read: %s", split, stop)
            continue
        with db.connect() as con:
            con.execute("DELETE FROM split_daily WHERE split=? AND day BETWEEN ? AND ?", (split, start, end))
            con.executemany(
                "INSERT OR REPLACE INTO split_daily (day, split, name, engaged_views, views, minutes_watched, subs_gained) "
                "VALUES (?,?,?,?,?,?,?)",
                [(r[0], split, str(r[1]), _number(r[2], int), _number(r[3], int), _number(r[4]),
                  _number(r[5], int) if len(r) > 5 else None) for r in found if len(r) >= 5])


def _terms(service, end: str) -> None:
    """The words people had searched for, for the videos that were found by a search lately."""
    start = (date.fromisoformat(end) - timedelta(days=TERMS_DAYS - 1)).isoformat()
    now = datetime.now(UTC)
    with db.connect() as con:
        # YouTube's words may not be kept longer without reading them again
        con.execute("DELETE FROM search_terms WHERE at < ?",
                    ((now - timedelta(days=TERMS_KEPT_DAYS)).isoformat(timespec="seconds"),))
        videos = [r["video_id"] for r in con.execute(
            "SELECT t.video_id, (SELECT MAX(at) FROM search_terms s WHERE s.video_id=t.video_id) asked FROM traffic_daily t "
            "WHERE t.source=? AND t.day>=? GROUP BY t.video_id HAVING SUM(t.views)>0 ORDER BY asked, SUM(t.views) DESC LIMIT ?",
            (SEARCH, start, TERMS_VIDEOS))]

    def ask_one(video: str) -> list[list]:
        return ask(service, start, end, "views", "insightTrafficSourceDetail", sort="-views", maxResults=TERMS_MOST,
                   filters=f"video=={video};insightTrafficSourceType=={SEARCH}")

    asked = "INSERT OR REPLACE INTO search_terms (video_id, term, views, from_day, to_day, at) VALUES (?,?,?,?,?,?)"

    def answered(video: str, found: list[list]) -> None:
        terms = {" ".join(str(r[0]).split())[:200]: _number(r[1], int) for r in found if len(r) >= 2}
        with db.connect() as con:
            con.execute("DELETE FROM search_terms WHERE video_id=?", (video,))
            con.executemany(asked, [(video, term, views, start, end, db.now_iso()) for term, views in [("", 0), *terms.items()]
                                    if views is not None and (term or not views)])

    def refused(video: str) -> None:  # its turn comes again after the others
        with db.connect() as con:
            con.execute(asked, (video, "", 0, start, end, db.now_iso()))

    one_by_one(videos, ask_one, answered, refused)


def pull_where(service=None) -> dict:
    """The ways that led to our videos, the words people searched for, and the channel's day by
    subscribed or not and by format. Never raises; returns {ok, ran, status}."""
    result = {"ok": False, "ran": False, "status": ""}
    try:
        from publish import settings as publishing_settings
        from publish import youtube

        if not publishing_settings.current().views_search_terms:
            return _finish(result, "Where viewers come from is switched off", META_WHERE_STATUS)
        if not youtube.has_scope(SCOPE):
            return _finish(result, RECONNECT, META_WHERE_STATUS)
        end = newest_day()
        start = _first_day(end, META_WHERE_LAST, WHERE_FIRST_DAYS)
        with db.connect() as con:
            videos = our_videos(con)
        if not videos:
            return _finish(result, "No video of ours is known yet", META_WHERE_STATUS)
        service = service or _build_service()
        result["ran"] = True
        try:
            _traffic(service, start, end, videos)
            _stored(META_WHERE_LAST, end)
            _splits(service, start, end)
            _terms(service, end)
        except Stop as stop:
            return _finish(result, f"Where viewers come from stopped: {stop}", META_WHERE_STATUS)
        result["ok"] = True
        return _finish(result, "Where viewers come from updated", META_WHERE_STATUS)
    except Exception as exc:
        logger.exception("views: where viewers come from could not be read")
        return _finish(result, f"Where viewers come from failed: {type(exc).__name__}: {str(exc)[:150]}", META_WHERE_STATUS)
