"""A copy of every database in storage_dir/state that is whole, whoever is writing:

    python -m ledger.safe_copy FOLDER

The databases (costs, views, archive) are SQLite files in WAL mode. Copied as plain
files in the middle of a write they can come out broken; SQLite's own backup call gives
the state between two writes, and the writers carry on meanwhile. FOLDER is made when
it is missing and gets one file per database, under the same name; it can't be the state
folder itself (the copies would replace the files the app has open).

Ends with 0 only when every database was copied and each copy opened again. The backup
scripts call this (deploy/backup-state.sh, and the hub's); so it needs nothing but
Python itself, and can also be run as a file on the server when the app is down.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
from datetime import UTC, datetime
from pathlib import Path

# storage_dir/state: when the memory was last copied (here), when a backup last left the
# server and why one failed (deploy/backup-state.sh). GET /health reads it.
NOTE_FILE = "backup.json"
WAIT_S = 60  # for a writer that holds the file


def state_dir() -> Path:
    folder = os.environ.get("STORAGE_DIR")
    if not folder:
        from core.config import get_settings

        folder = str(get_settings().storage_dir)
    return Path(folder) / "state"


def copy_one(source: Path, target: Path) -> None:
    """One database, complete, replaced in one step; raises when that can't be done."""
    tmp = target.with_name(target.name + ".tmp")
    tmp.unlink(missing_ok=True)
    try:
        if ".damaged-" in source.name:  # set aside because it can't be read (archive/db.py): kept as it is
            shutil.copyfile(source, tmp)
        else:
            # mode=rw: a file that is gone must be an error, not a new, empty database
            src = sqlite3.connect(f"{source.resolve().as_uri()}?mode=rw", uri=True, timeout=WAIT_S)
            out = sqlite3.connect(tmp)
            try:
                src.backup(out)
                out.execute("PRAGMA journal_mode=DELETE")  # one file, without -wal beside it
                found = out.execute("PRAGMA quick_check(1)").fetchone()[0]
                if found != "ok":
                    raise sqlite3.DatabaseError(found)
            finally:
                out.close()
                src.close()
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def copy_all(target: Path, state: Path | None = None) -> tuple[list[str], dict[str, str]]:
    """(the databases copied, {the ones that weren't: why})."""
    state = state_dir() if state is None else state
    if state.exists() and target.exists() and target.samefile(state):
        raise ValueError("the copy must go to another folder")
    target.mkdir(parents=True, exist_ok=True)
    copied, failed = [], {}
    for source in sorted(state.glob("*.sqlite")):
        try:
            copy_one(source, target / source.name)
            copied.append(source.name)
        except (sqlite3.Error, OSError) as exc:
            failed[source.name] = f"{type(exc).__name__}: {exc}"
    return copied, failed


def note(state: Path | None = None, **changes: str | None) -> None:
    """Write down how the backup goes. A note that can't be written stops no backup."""
    path = (state_dir() if state is None else state) / NOTE_FILE
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        kept = {}
    kept = {**(kept if isinstance(kept, dict) else {}), **changes}
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps({k: v for k, v in kept.items() if v is not None}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        print(f"could not write {path.name}: {exc}", file=sys.stderr)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def main(args: list[str]) -> int:
    if args[:1] == ["--away"] and len(args) == 1:
        note(away_at=now(), failed_at=None, reason=None)
        return 0
    if args[:1] == ["--failed"] and len(args) == 2:
        note(failed_at=now(), reason=args[1][:200])
        return 0
    if len(args) != 1 or args[0].startswith("-"):
        print("usage: python -m ledger.safe_copy FOLDER   (or --away, or --failed REASON)", file=sys.stderr)
        return 2
    try:
        copied, failed = copy_all(Path(args[0]))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    for name, why in failed.items():
        print(f"NOT copied: {name} ({why})", file=sys.stderr)
    print(f"{len(copied)} database(s) copied" + (f", {len(failed)} not" if failed else ""))
    if not failed:
        note(copied_at=now())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
