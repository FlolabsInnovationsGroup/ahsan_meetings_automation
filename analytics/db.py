"""The views database: storage_dir/state/views.sqlite.

Same pattern as costs/db.py: WAL, a short connection per call, one lock.
Job files are deleted after a day or so, so what a video was (team, Short
style, title style, hook, thumbnail arm) is stored here when it is uploaded.
What comes from YouTube's API must not be kept for long without a refresh:
purge_all() deletes it (pull.purge_if_stale calls it) and leaves only what we
wrote down ourselves about our own videos.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from core.config import get_settings

KINDS = ("full", "short", "topic", "other")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    ours INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT 'other',
    source TEXT, job_id TEXT, meeting TEXT, series_key TEXT, series_label TEXT, category TEXT,
    title TEXT, title_style TEXT, short_style TEXT, layout TEXT, thumb_arm TEXT,
    stands_alone REAL, screen_hook TEXT,
    published_at TEXT, publish_at TEXT, privacy TEXT, duration_s REAL,
    first_seen TEXT NOT NULL, updated_at TEXT NOT NULL,
    missing_count INTEGER NOT NULL DEFAULT 0,
    experiment_id TEXT, arm TEXT
);
CREATE TABLE IF NOT EXISTS snapshots (
    video_id TEXT NOT NULL, day TEXT NOT NULL, at TEXT NOT NULL,
    views INTEGER, likes INTEGER, comments INTEGER,
    PRIMARY KEY (video_id, day)
);
CREATE TABLE IF NOT EXISTS yta_daily (
    video_id TEXT NOT NULL, day TEXT NOT NULL,
    engaged_views INTEGER, views INTEGER, minutes_watched REAL,
    avg_view_duration_s REAL, avg_view_pct REAL, subs_gained INTEGER,
    likes INTEGER, comments INTEGER,
    PRIMARY KEY (video_id, day)
);
-- how often a video's picture was shown, and the part of those that were clicked (0 to 1). source '' is
-- all of them, else YouTube's number of the place where it was shown (analytics/reach.py)
CREATE TABLE IF NOT EXISTS reach_daily (
    video_id TEXT NOT NULL, day TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',
    impressions INTEGER, ctr REAL,
    PRIMARY KEY (video_id, day, source)
);
CREATE TABLE IF NOT EXISTS end_screens (
    video_id TEXT NOT NULL, day TEXT NOT NULL, shown INTEGER, clicks INTEGER,
    PRIMARY KEY (video_id, day)
);
-- which of YouTube's files a day was taken from, so that an older one never replaces a newer one
CREATE TABLE IF NOT EXISTS report_files (
    report TEXT NOT NULL, day TEXT NOT NULL, file_id TEXT NOT NULL, created_at TEXT NOT NULL,
    PRIMARY KEY (report, day)
);
CREATE TABLE IF NOT EXISTS traffic_daily (
    video_id TEXT NOT NULL, day TEXT NOT NULL, source TEXT NOT NULL, views INTEGER,
    PRIMARY KEY (video_id, day, source)
);
-- what people had typed in YouTube's search before they came, over the days from_day to to_day. A row
-- with an empty term only says when the video was last asked about
CREATE TABLE IF NOT EXISTS search_terms (
    video_id TEXT NOT NULL, term TEXT NOT NULL, views INTEGER NOT NULL,
    from_day TEXT NOT NULL, to_day TEXT NOT NULL, at TEXT NOT NULL,
    PRIMARY KEY (video_id, term)
);
-- the viewing curve of a video's first age_days days: JSON [[part of the video, watching, against others]]
CREATE TABLE IF NOT EXISTS retention (
    video_id TEXT NOT NULL, age_days INTEGER NOT NULL, points TEXT NOT NULL, to_day TEXT NOT NULL,
    at TEXT NOT NULL, tries INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (video_id, age_days)
);
-- the whole channel's day, split by "subscribed" (or not) and by "format"
CREATE TABLE IF NOT EXISTS split_daily (
    day TEXT NOT NULL, split TEXT NOT NULL, name TEXT NOT NULL,
    engaged_views INTEGER, views INTEGER, minutes_watched REAL, subs_gained INTEGER,
    PRIMARY KEY (day, split, name)
);
CREATE TABLE IF NOT EXISTS pulls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL, kind TEXT NOT NULL, calls INTEGER NOT NULL DEFAULT 0,
    units INTEGER NOT NULL DEFAULT 0, videos INTEGER NOT NULL DEFAULT 0,
    ok INTEGER NOT NULL DEFAULT 0, error TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

_VIDEO_COLUMNS = (
    "ours", "kind", "source", "job_id", "meeting", "series_key", "series_label", "category", "title",
    "title_style", "short_style", "layout", "thumb_arm", "stands_alone", "screen_hook", "published_at",
    "publish_at", "privacy", "duration_s", "missing_count", "experiment_id", "arm",
)
# columns a database from before them gets when it is opened
_ADDED = {"videos": ("experiment_id TEXT", "arm TEXT"), "yta_daily": ("likes INTEGER", "comments INTEGER")}
# YouTube's numbers of one video, and of the channel
_OF_A_VIDEO = ("snapshots", "yta_daily", "reach_daily", "end_screens", "traffic_daily", "search_terms", "retention")
_OF_THE_CHANNEL = ("split_daily", "report_files", "meta")
# what YouTube says of a video in its own row; everything else there is ours
_YOUTUBES = ("title", "published_at", "publish_at", "privacy", "duration_s")

_lock = threading.RLock()
_ready: set[Path] = set()


def db_path() -> Path:
    return get_settings().storage_dir / "state" / "views.sqlite"


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@contextmanager
def connect():
    """A short connection with the tables in place; commits on success."""
    path = db_path()
    with _lock:
        if path not in _ready:
            path.parent.mkdir(parents=True, exist_ok=True)
            con = sqlite3.connect(path, timeout=30)
            try:
                con.execute("PRAGMA journal_mode=WAL")
                con.executescript(_SCHEMA)
                for table, columns in _ADDED.items():
                    have = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
                    for column in columns:
                        if column.split()[0] not in have:
                            con.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
                con.commit()
            finally:
                con.close()
            _ready.add(path)
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA busy_timeout=30000")
        yield con
        con.commit()
    except BaseException:
        con.rollback()
        raise
    finally:
        con.close()


def upsert_video(con: sqlite3.Connection, video_id: str, *, only_missing: bool = False, **fields) -> None:
    """Add the video or update the named columns. Fields that are None are left
    alone. With only_missing, a column that already has a value (a kind other
    than 'other', ours=1) is kept: the ledger fills gaps, it never overwrites
    what the API or the upload recorded."""
    unknown = set(fields) - set(_VIDEO_COLUMNS)
    if unknown:
        raise ValueError(f"unknown video column(s): {sorted(unknown)}")
    stamp = now_iso()
    con.execute("INSERT OR IGNORE INTO videos (video_id, first_seen, updated_at) VALUES (?,?,?)",
                (video_id, stamp, stamp))
    sets, args = ["updated_at=?"], [stamp]
    for col, value in fields.items():
        if value is None:
            continue
        if only_missing:
            if col == "missing_count":
                continue
            if col == "kind":
                empty = "kind IS NULL OR kind='other'"
            elif col == "ours":
                empty = "ours IS NULL OR ours=0"
            else:
                empty = f"{col} IS NULL OR {col}=''"
            sets.append(f"{col}=CASE WHEN {empty} THEN ? ELSE {col} END")
        else:
            sets.append(f"{col}=?")
        args.append(value)
    con.execute(f"UPDATE videos SET {', '.join(sets)} WHERE video_id=?", (*args, video_id))


def get_video(video_id: str) -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM videos WHERE video_id=?", (video_id,)).fetchone()
        return dict(row) if row else None


def upsert_snapshot(con: sqlite3.Connection, video_id: str, day: str, views, likes, comments) -> None:
    con.execute("INSERT OR REPLACE INTO snapshots (video_id, day, at, views, likes, comments) VALUES (?,?,?,?,?,?)",
                (video_id, day, now_iso(), views, likes, comments))


def delete_video(con: sqlite3.Connection, video_id: str) -> None:
    for table in ("videos", *_OF_A_VIDEO):
        con.execute(f"DELETE FROM {table} WHERE video_id=?", (video_id,))


def purge_all() -> None:
    """Delete everything that came from YouTube (the API data policy). Of our own videos stays what we
    knew without it: the team, the look, the hook, the title style, the side of a test."""
    with connect() as con:
        for table in (*_OF_A_VIDEO, *_OF_THE_CHANNEL):
            con.execute(f"DELETE FROM {table}")
        con.execute("DELETE FROM videos WHERE ours=0")
        con.execute(f"UPDATE videos SET {', '.join(f'{name}=NULL' for name in _YOUTUBES)}, missing_count=0")


def get_meta(key: str) -> str | None:
    with connect() as con:
        row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None


def set_meta(key: str, value: str) -> None:
    with connect() as con:
        con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", (key, value))


def add_pull(*, kind: str, calls: int, units: int, videos: int, ok: bool, error: str = "") -> None:
    with connect() as con:
        con.execute("INSERT INTO pulls (at, kind, calls, units, videos, ok, error) VALUES (?,?,?,?,?,?,?)",
                    (now_iso(), kind, calls, units, videos, 1 if ok else 0, error[:300]))


def first_pull() -> str | None:
    """When the first pull that worked ran."""
    with connect() as con:
        return con.execute("SELECT MIN(at) at FROM pulls WHERE ok=1").fetchone()["at"]


def last_pull() -> dict | None:
    with connect() as con:
        row = con.execute("SELECT * FROM pulls ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None
