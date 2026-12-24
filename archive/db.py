"""The archive's database: storage_dir/state/archive.sqlite.

Same pattern as analytics/db.py: WAL, a short connection per call, one lock
for the first use. Tables only ever gain columns. A copy is made every day in
state-backup/; a file that can't be opened is set aside and the copy used.

- meeting: one row per finished job.
- reel: one row per Short: what it is and where its files are on the shelf.
- experiment, experiment_item: the tests of settings, and the side each video has.
- video: one row per video of a job (full, topic cut or Short): how it was made
  (these are our own notes, not YouTube's numbers) and where it is on YouTube.
"""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from core.logging import get_logger
from ledger import files

logger = get_logger(__name__)

FILE = "archive.sqlite"
_TABLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "meeting": ("PRIMARY KEY (job_id)", (
        "job_id TEXT NOT NULL",
        "source TEXT",  # "zoom:<uuid>" or "job:<id>", as in the upload list
        "title TEXT", "topic TEXT", "meeting_id TEXT",  # topic and meeting_id are Zoom's
        "team_key TEXT", "team TEXT",
        "date TEXT", "duration_s REAL", "final_s REAL",
        "topics TEXT",  # JSON list
        "no_short_reason TEXT",  # why it has no Short, in one sentence (a normal result)
        "speaker_count INTEGER",
        "speakers TEXT",  # JSON list, only while the owner shares names
        "chapters TEXT",  # JSON [[seconds, title]]
        "files TEXT",  # JSON {name: {bytes, duration_s, sha256}} of what was made
        "created_at TEXT", "finished_at TEXT", "updated_at TEXT",
        "seen TEXT",  # the state of job.json this row was made from
        "replaced_at TEXT",  # the meeting was edited again: this edit is thrown away
        "files_gone_at TEXT",  # when the job's files were deleted (a reel can be changed only until then)
        "text_left_out INTEGER NOT NULL DEFAULT 0",  # a private meeting: nothing that was said in it is kept
        # as in job.json: lines that wait for the owner's word, and lines the owner called private that are in the videos
        "private_open INTEGER NOT NULL DEFAULT 0", "private_in_shorts INTEGER NOT NULL DEFAULT 0",
    )),
    "reel": ("PRIMARY KEY (reel_id)", (
        "reel_id TEXT NOT NULL", "job_id TEXT NOT NULL", "idx INTEGER NOT NULL",
        "title TEXT", "hook TEXT", "style TEXT", "duration_s REAL", "width INTEGER", "height INTEGER",
        "source_start REAL", "source_end REAL", "excerpt TEXT", "cover_at_s REAL",
        "created_at TEXT", "updated_at TEXT",
        # the shelf (paths from storage/reels)
        "source_stamp TEXT",  # which rendering of the Short is on the shelf
        "file TEXT", "bytes INTEGER", "sha256 TEXT", "srt_file TEXT",
        "clean_file TEXT", "clean_bytes INTEGER", "clean_sha256 TEXT", "clean_s REAL", "clean_problem TEXT",
        "cut_at_s REAL", "cut_tries INTEGER NOT NULL DEFAULT 0",  # where the clean version is still to be cut
        "shelved_at TEXT", "taken_at TEXT",  # taken: another program downloaded it
        "off_shelf_at TEXT",  # its time was up, or the shelf was full
        # may it be used
        "offered INTEGER NOT NULL DEFAULT 0",  # it was allowed at some time, so others may know it
        "undecided INTEGER NOT NULL DEFAULT 0",  # its team was not decided when it was last looked at
        "withdrawn_at TEXT", "withdrawn_reason TEXT",
        "withdrawn_told INTEGER NOT NULL DEFAULT 0", "published_told INTEGER NOT NULL DEFAULT 0",
        # what the owner thinks of it (archive/ratings.py): "good" or "bad", and why it is bad
        "rating TEXT", "rating_reason TEXT", "rated_at TEXT",
    )),
    "video": ("PRIMARY KEY (job_id, kind, idx)", (
        "job_id TEXT NOT NULL", "kind TEXT NOT NULL", "idx INTEGER NOT NULL",  # idx 0 for the full video
        "title TEXT", "description TEXT", "hook TEXT", "title_style TEXT", "short_style TEXT", "layout TEXT",
        "thumb_arm TEXT", "own_score REAL", "on_camera_share REAL", "duration_s REAL",
        # "warn" or "hold" (a person has to look first) from the checks of the render, and why (JSON list)
        "quality_state TEXT", "quality_notes TEXT", "experiment_id TEXT", "arm TEXT",
        # how it was made, to learn from later: what the critic gave (JSON: state, percent, marks, stops), the first
        # line that is said, the drawings (JSON list), the look and why it is not the chosen one, what the checks
        # measured (JSON), the versions of the prompts (JSON), and seconds of work per second of video
        "critic TEXT", "first_line TEXT", "boards TEXT", "look TEXT", "fell_back TEXT", "checks TEXT",
        "prompt_versions TEXT", "render_s_per_s REAL",
        "edit_map TEXT",  # what is where in it (JSON, archive/edit_map.py)
        "video_id TEXT", "url TEXT", "publish_at TEXT", "posted_at TEXT", "privacy TEXT",
        "public INTEGER NOT NULL DEFAULT 0", "public_at TEXT", "checked_at TEXT",
        "updated_at TEXT",
    )),
    # one setting with two values, tested on every other video (publish/experiments.py)
    "experiment": ("PRIMARY KEY (id)", (
        "id TEXT NOT NULL", "setting TEXT NOT NULL", "arms TEXT NOT NULL",  # JSON {"A": value, "B": value}
        "design TEXT", "platforms TEXT", "format TEXT", "seed TEXT", "max_items INTEGER", "ends_at TEXT",
        "caller TEXT", "source TEXT", "reason TEXT",
        "state TEXT",  # running, stopped, full, ended
        "started_at TEXT", "stopped_at TEXT", "stopped_by TEXT", "stopped_reason TEXT", "kept TEXT",
    )),
    # the side each video has: a video is in one test at most
    "experiment_item": ("PRIMARY KEY (job_id, kind, idx)", (
        "job_id TEXT NOT NULL", "kind TEXT NOT NULL", "idx INTEGER NOT NULL", "experiment_id TEXT NOT NULL",
        "arm TEXT NOT NULL", "value TEXT NOT NULL", "at TEXT NOT NULL",
        "applied INTEGER NOT NULL DEFAULT 1", "why TEXT",  # 0: it does not count in the test, and why
    )),
    "meta": ("PRIMARY KEY (key)", ("key TEXT NOT NULL", "value TEXT NOT NULL")),
}
_INDEXES = ("CREATE INDEX IF NOT EXISTS reel_job ON reel(job_id)",
            "CREATE INDEX IF NOT EXISTS video_id ON video(video_id)",
            "CREATE INDEX IF NOT EXISTS item_test ON experiment_item(experiment_id)")
_KEYS = {"meeting": ("job_id",), "reel": ("reel_id",), "video": ("job_id", "kind", "idx"), "experiment": ("id",),
         "experiment_item": ("job_id", "kind", "idx")}

_lock = threading.RLock()
_ready: set[Path] = set()


def db_path() -> Path:
    return files.state_dir() / FILE


def now_iso() -> str:
    """Now, in one fixed form, so that times can be compared as text."""
    return stamp(datetime.now(UTC))


def stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def shown_quality(state: str | None) -> str:
    """The state as other programs know it: they have no "hold", which only says that we wait for a person."""
    return "warn" if state == "hold" else state or "unchecked"


def when(raw: datetime | str | None) -> str | None:
    """A time from anywhere in that same form; None when it is no time."""
    if isinstance(raw, str):
        try:
            raw = datetime.fromisoformat(raw.replace("Z", "+00:00"))  # noqa: FURB162
        except ValueError:
            return None
    if not isinstance(raw, datetime):
        return None
    return stamp(raw if raw.tzinfo else raw.replace(tzinfo=UTC))


def shown(kept: str | None) -> str | None:
    """The same time as other programs get it: 2026-12-01T10:00:00Z."""
    return kept.replace(".000000", "").replace("+00:00", "Z") if kept else None


def _prepare(path: Path) -> None:
    con = sqlite3.connect(path, timeout=30)
    try:
        con.execute("PRAGMA journal_mode=WAL")
        for table, (key, columns) in _TABLES.items():
            con.execute(f"CREATE TABLE IF NOT EXISTS {table} ({', '.join(columns)}, {key})")
            have = {row[1] for row in con.execute(f"PRAGMA table_info({table})")}
            for column in columns:
                if column.split()[0] not in have:
                    con.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
        for index in _INDEXES:
            con.execute(index)
        con.commit()
    finally:
        con.close()


def _open_first(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = files.backup_dir() / FILE
    if not path.exists() and backup.is_file():
        logger.error("%s is missing; the daily copy is used", path)
        _copy(backup, path)
    try:
        _prepare(path)
    except sqlite3.OperationalError:
        raise  # locked, or the disk is full: the file itself may be fine
    except sqlite3.DatabaseError as exc:
        aside = path.with_name(f"archive.damaged-{datetime.now(UTC):%Y%m%d-%H%M%S}.sqlite")
        os.replace(path, aside)
        for leftover in ("-wal", "-shm"):
            path.with_name(path.name + leftover).unlink(missing_ok=True)
        logger.error("%s can't be read (%s); kept as %s", path, exc, aside.name)
        if backup.is_file():
            _copy(backup, path)
        _prepare(path)


@contextmanager
def connect():
    """A short connection with the tables in place; commits on success."""
    path = db_path()
    with _lock:
        if path not in _ready:
            _open_first(path)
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


def _copy(source: Path, dest: Path) -> None:
    """A consistent copy of a database, replaced in one step."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.unlink(missing_ok=True)
    src, out = sqlite3.connect(source, timeout=30), sqlite3.connect(tmp)
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()
    os.replace(tmp, dest)


def back_up() -> None:
    with connect():
        pass  # the file and its tables are there
    _copy(db_path(), files.backup_dir() / FILE)


# ------------------------------------------------------------------ rows


def get(con: sqlite3.Connection, table: str, *key) -> dict | None:
    where = " AND ".join(f"{name}=?" for name in _KEYS[table])
    row = con.execute(f"SELECT * FROM {table} WHERE {where}", key).fetchone()
    return dict(row) if row else None


def save(con: sqlite3.Connection, table: str, key: tuple, **fields) -> bool:
    """Add the row or change the named columns. A None is left alone: what was
    known stays known. Returns whether anything changed."""
    old = get(con, table, *key)
    if old is None:
        new = {**dict(zip(_KEYS[table], key, strict=True)), **{k: v for k, v in fields.items() if v is not None}}
        con.execute(f"INSERT INTO {table} ({', '.join(new)}) VALUES ({', '.join('?' * len(new))})", (*new.values(),))
        return True
    changes = {name: value for name, value in fields.items() if value is not None and old[name] != value}
    put(con, table, key, **changes)
    return bool(changes)


def put(con: sqlite3.Connection, table: str, key: tuple, **fields) -> None:
    """Set exactly these columns, None included."""
    if not fields:
        return
    where = " AND ".join(f"{name}=?" for name in _KEYS[table])
    con.execute(f"UPDATE {table} SET {', '.join(f'{name}=?' for name in fields)} WHERE {where}",
                (*fields.values(), *key))


def rows(con: sqlite3.Connection, sql: str, *args) -> list[dict]:
    return [dict(row) for row in con.execute(sql, args)]


def get_meta(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", (key, value))
