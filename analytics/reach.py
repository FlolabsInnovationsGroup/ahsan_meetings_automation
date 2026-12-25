"""How often our videos were shown, and how often that was clicked, from YouTube's bulk reports.

Only the Reporting API has these numbers. A report has to be ordered once (a job); from then on YouTube
writes one CSV file for every Pacific day, the first within about two days, with the 30 days before as
well. Files are kept there for 60 days. When YouTube corrects a day it writes a new file for it: that
one replaces what was stored, and an older file never replaces a newer one.

The click rate is stored as YouTube defines it, clicks divided by times shown (0 to 1). Should its files
hold percent instead, one rate over 1 shows that, and from then on every file is read like that, also the
days that are stored already.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from urllib.parse import urlsplit

from core.logging import get_logger

from . import db, yta

logger = get_logger(__name__)

META_STATUS, META_SEEN, META_PERCENT = "reach_status", "reach_seen:", "reach_in_percent"
NOT_ENABLED = ("The YouTube Reporting API is not turned on in the Google Cloud project. "
               "Turn it on there; how often videos were shown is skipped until then.")
MOST_FILES = 200  # in one run; what is left follows the next day
MOST_PAGES = 10
JOB_NAME = "FloLabs Editor"


def _build_service():
    from googleapiclient.discovery import build

    from publish import youtube

    return build("youtubereporting", "v1", credentials=youtube._load_credentials(), cache_discovery=False)


def _call(fn: Callable):
    from publish import optional

    outcome = optional.call(yta.KIND, 0, fn, forbidden_reason=NOT_ENABLED)  # no units of the daily quota
    if outcome.status != optional.DONE:
        raise yta.Stop(yta.RECONNECT if outcome.status == optional.NEEDS_RECONNECT else (outcome.reason or outcome.status))
    return outcome.value


def _fetch(service, url: str) -> str:
    """The text of one file. The key of the channel goes along, so only to Google."""
    where = urlsplit(url)
    if where.scheme != "https" or not (where.hostname or "").endswith(".googleapis.com"):
        raise ValueError("the file is not at Google")
    answer, content = service._http.request(url)
    if int(answer.status) >= 400:
        from googleapiclient.errors import HttpError

        raise HttpError(answer, content)
    return content.decode("utf-8-sig")


# ------------------------------------------------------------------ what is in the files


def _day(text: str) -> str:
    text = text.strip()
    return date.fromisoformat(f"{text[:4]}-{text[4:6]}-{text[6:8]}" if len(text) == 8 else text[:10]).isoformat()


def _added(rows: list[dict], key: Callable, count: str, part: str, scale: int) -> dict:
    """{key: (how many, the part of them)}: the rows of one key together."""
    out: dict = {}
    for row in rows:
        n, share = yta._number(row.get(count), int), yta._number(row.get(part))
        if n is None:
            continue
        had, clicked = out.get(key(row), (0, 0.0))
        out[key(row)] = (had + n, clicked + n * (share or 0.0) / scale)
    return {k: (n, clicked / n if n else None) for k, (n, clicked) in out.items()}


_SHOWN, _RATE = "video_thumbnail_impressions", "video_thumbnail_impressions_ctr"


def _scale(con, rows: list[dict]) -> int:
    """100 when this channel's files hold the click rate in percent. Decided once for all days: on a quiet day
    no video is over 1 percent, and the day alone would look like fractions."""
    if con.execute("SELECT 1 FROM meta WHERE key=?", (META_PERCENT,)).fetchone():
        return 100
    if not any((yta._number(r.get(_RATE)) or 0) > 1 for r in rows):
        return 1
    con.execute("UPDATE reach_daily SET ctr=ctr/100.0")  # what came before was percent as well
    con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", (META_PERCENT, db.now_iso()))
    return 100


def _basic(con, day: str, rows: list[dict]) -> None:
    scale = _scale(con, rows)
    con.execute("DELETE FROM reach_daily WHERE day=? AND source=''", (day,))
    con.executemany("INSERT INTO reach_daily (video_id, day, source, impressions, ctr) VALUES (?,?,'',?,?)", [
        (video, day, n, rate) for video, (n, rate) in _added(rows, lambda r: r["video_id"], _SHOWN, _RATE, scale).items()])


def _by_place(con, day: str, rows: list[dict]) -> None:
    scale = _scale(con, rows)
    con.execute("DELETE FROM reach_daily WHERE day=? AND source!=''", (day,))
    con.executemany("INSERT INTO reach_daily (video_id, day, source, impressions, ctr) VALUES (?,?,?,?,?)", [
        (video, day, source, n, rate) for (video, source), (n, rate) in _added(
            rows, lambda r: (r["video_id"], r.get("traffic_source_type") or "unknown"), _SHOWN, _RATE, scale).items()])


def _end_screens(con, day: str, rows: list[dict]) -> None:
    con.execute("DELETE FROM end_screens WHERE day=?", (day,))
    found: dict[str, list[int]] = {}
    for row in rows:
        both = found.setdefault(row["video_id"], [0, 0])
        for i, name in enumerate(("end_screen_element_impressions", "end_screen_element_clicks")):
            both[i] += yta._number(row.get(name), int) or 0
    con.executemany("INSERT INTO end_screens (video_id, day, shown, clicks) VALUES (?,?,?,?)",
                    [(video, day, *both) for video, both in found.items()])


REPORTS = {"channel_reach_basic_a1": _basic, "channel_reach_combined_a1": _by_place,
           "channel_end_screens_a2": _end_screens}


def _store(report: str, file: dict, text: str) -> bool:
    """Put one file in the place of what its day had. False: a newer file of that day is there already."""
    rows = [r for r in csv.DictReader(io.StringIO(text)) if r.get("video_id")]
    day = _day(rows[0]["date"]) if rows and rows[0].get("date") else _start_day(file["startTime"])
    with db.connect() as con:
        before = con.execute("SELECT * FROM report_files WHERE report=? AND day=?", (report, day)).fetchone()
        if before is not None and _time(before["created_at"]) >= _time(file["createTime"]):
            return False
        known = {r["video_id"] for r in con.execute("SELECT video_id FROM videos")}
        REPORTS[report](con, day, [r for r in rows if r["video_id"] in known])
        con.execute("INSERT OR REPLACE INTO report_files (report, day, file_id, created_at) VALUES (?,?,?,?)",
                    (report, day, str(file.get("id") or ""), file["createTime"]))
    return True


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))  # noqa: FURB162


def _start_day(start: str) -> str:
    """The Pacific day a file is about, when it has no rows to say so."""
    from publish import quota

    return quota.day_of(_time(start))


# ------------------------------------------------------------------ the daily run


def _jobs(service) -> dict[str, str]:
    """{report: the id of its job}. What was not ordered yet is ordered now."""
    found, page = [], None
    for _ in range(MOST_PAGES):
        more = {"pageToken": page} if page else {}
        answer = _call(lambda more=more: service.jobs().list(**more).execute()) or {}
        found += answer.get("jobs") or []
        page = answer.get("nextPageToken")
        if not page:
            break
    jobs = {job["reportTypeId"]: job for job in reversed(found) if job.get("reportTypeId") in REPORTS and not job.get("expireTime")}
    for report in REPORTS:
        if report not in jobs:
            jobs[report] = _call(lambda r=report: service.jobs().create(body={"reportTypeId": r, "name": JOB_NAME}).execute())
            logger.info("views: YouTube writes the report %s from now on", report)
    return {report: job["id"] for report, job in jobs.items()}


def _files(service, report: str, job: str) -> list[dict]:
    """The files of this report since the last one that was stored, oldest first."""
    seen, found, page = db.get_meta(META_SEEN + report), [], None
    since = {"createdAfter": (_time(seen) - timedelta(seconds=1)).astimezone(UTC).isoformat().replace("+00:00", "Z")} if seen else {}
    for _ in range(MOST_PAGES):
        more = {**since, **({"pageToken": page} if page else {})}
        answer = _call(lambda more=more: service.jobs().reports().list(jobId=job, **more).execute()) or {}
        found += answer.get("reports") or []
        page = answer.get("nextPageToken")
        if not page:
            break
    with db.connect() as con:
        stored = {r["file_id"] for r in con.execute("SELECT file_id FROM report_files WHERE report=?", (report,))}
    return sorted((f for f in found if f.get("downloadUrl") and f.get("createTime") and f.get("startTime") and f.get("id") not in stored),
                  key=lambda f: _time(f["createTime"]))


def pull(service=None) -> dict:
    """Order the reports once and store the new files. Never raises; returns {ok, ran, status, files}."""
    result = {"ok": False, "ran": False, "status": "", "files": 0}

    def finish(status: str) -> dict:
        return yta._finish(result, status, META_STATUS)

    try:
        from publish import settings as publishing_settings
        from publish import youtube

        if not publishing_settings.current().views_reach:
            return finish("How often videos were shown is switched off")
        if not youtube.has_scope(yta.SCOPE):
            return finish(yta.RECONNECT)
        service = service or _build_service()
        result["ran"] = True
        try:
            for report, job in _jobs(service).items():
                for file in _files(service, report, job):
                    if result["files"] >= MOST_FILES:
                        break
                    text = _call(lambda f=file: _fetch(service, f["downloadUrl"]))
                    result["files"] += _store(report, file, text)
                    db.set_meta(META_SEEN + report, file["createTime"])
        except yta.Stop as stop:
            return finish(f"How often videos were shown stopped: {stop}")
        result["ok"] = True
        return finish(f"{result['files']} new file{'' if result['files'] == 1 else 's'} about how often videos were shown")
    except Exception as exc:
        logger.exception("views: how often videos were shown could not be read")
        return finish(f"How often videos were shown failed: {type(exc).__name__}: {str(exc)[:150]}")


def shown(con, after: str = "", until: str = "9999") -> dict[str, dict]:
    """{video: {impressions, ctr in percent, since}} over all stored days, or those after `after` up to `until`."""
    return {r["video_id"]: {"impressions": r["n"], "ctr": round(100 * r["c"] / r["n"], 2) if r["n"] and r["c"] is not None else None,
                            "since": r["first"]}
            for r in con.execute("SELECT video_id, SUM(impressions) n, SUM(impressions*ctr) c, MIN(day) first FROM reach_daily "
                                 "WHERE source='' AND day > ? AND day <= ? GROUP BY video_id", (after, until))}


def first_day(con) -> str | None:
    """The first day for which YouTube told how often videos were shown."""
    return con.execute("SELECT MIN(day) d FROM report_files WHERE report='channel_reach_basic_a1'").fetchone()["d"]
