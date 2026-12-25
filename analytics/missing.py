"""Which of YouTube's numbers are missing, and why, in plain words: for the page, and for the programs
that ask for them (buddy/stats.py)."""

from __future__ import annotations

from . import db, reach, retention, yta

RECONNECT = "The YouTube connection may not read these numbers. Reconnect YouTube and leave every box ticked."
NOT_CONNECTED = "YouTube is not connected."
FROM_THAT_DAY = "YouTube counts them from the day they are switched on, and gives the 30 days before."
WENT_WRONG = "The last look at YouTube went wrong. It is tried again tomorrow."
NEXT_LOOK = "They come with the next daily look at YouTube."

# what -> (its name on the page, its switch, where its status is kept)
WHAT = {
    "days": ("Watch time and engaged views", "views_watch_time", yta.META_STATUS),
    "impressions": ("How often videos were shown and clicked", "views_reach", reach.META_STATUS),
    "traffic": ("Where viewers come from", "views_search_terms", yta.META_WHERE_STATUS),
    "search_terms": ("What people searched for", "views_search_terms", yta.META_WHERE_STATUS),
    "curve": ("At which second people leave", "views_retention_days", retention.META_STATUS),
}
_THERE = {
    "days": "SELECT 1 FROM yta_daily LIMIT 1", "impressions": "SELECT 1 FROM report_files LIMIT 1",
    "traffic": "SELECT 1 FROM traffic_daily LIMIT 1", "search_terms": "SELECT 1 FROM search_terms WHERE term!='' LIMIT 1",
    "curve": "SELECT 1 FROM retention WHERE points!='[]' LIMIT 1",
}


def why() -> dict[str, str]:
    """{what: why there is none of it}, only for what is not there at all or does not come any more."""
    from core.registry import SETTINGS
    from publish import settings as publishing
    from publish import youtube

    cfg = publishing.current()
    connected, allowed = bool(youtube.youtube_status().get("connected")), youtube.has_scope(yta.SCOPE)
    out = {}
    with db.connect() as con:
        there = {what for what, sql in _THERE.items() if con.execute(sql).fetchone()}
        status = {what: (con.execute("SELECT value FROM meta WHERE key=?", (row[2],)).fetchone() or [""])[0]
                  for what, row in WHAT.items()}
    for what, (_, switch, _) in WHAT.items():
        if not connected:
            out[what] = NOT_CONNECTED
        elif not cfg.views_pull:
            out[what] = f"The daily look at YouTube is switched off (setting \"{SETTINGS['views_pull'].label}\")."
        elif not _on(getattr(cfg, switch)):
            out[what] = f"This is switched off (setting \"{SETTINGS[switch].label}\")."
        elif not allowed:
            out[what] = RECONNECT if what != "impressions" else f"{RECONNECT} {FROM_THAT_DAY}"
        elif " failed: " in status[what]:  # an error of the program: its name is in the log
            out[what] = WENT_WRONG
        elif " stopped: " in status[what]:
            out[what] = f"The last look at YouTube did not get them: {status[what].split(': ', 1)[1].rstrip('.')}."
        elif what not in there:
            out[what] = _NOT_YET[what] if status[what] else NEXT_LOOK
    return out


def _on(value) -> bool:
    return any(value) if isinstance(value, tuple) else bool(value)


_NOT_YET = {
    "days": "YouTube has no numbers for these days yet. They come two to three days late.",
    "impressions": "YouTube starts to write these reports on the day they are switched on. The first one comes within two days.",
    "traffic": "YouTube has not told yet where viewers came from. That takes two to three days.",
    "search_terms": "Nobody came from a YouTube search lately, or too few for YouTube to tell the words.",
    "curve": "No video is old enough yet, or too few people watched for YouTube to tell.",
}


def overview() -> dict:
    """For the page: what is missing and why, and since when impressions are counted."""
    found = why()
    with db.connect() as con:
        since = reach.first_day(con)
    together: dict[str, list[str]] = {}  # the same reason is said once
    for what, text in found.items():
        together.setdefault(text, []).append(WHAT[what][0])
    return {"missing": [{"what": what, "why": text} for text, what in together.items()],
            "reconnect": any(text.startswith(RECONNECT) for text in found.values()), "shown_since": since}
