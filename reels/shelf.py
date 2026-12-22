"""The shelf: storage/reels/<job>/short_NN.mp4, its captions (.srt) and its clean
version (short_NN.clean.mp4), copied there when the job is done.

A job's folder goes a day or so after its videos went up, but another program
may want the Short weeks later. A Short stays `reel_keep_days` days, and the
whole shelf no bigger than `reel_shelf_gb`: above it, the oldest ones another
program already took go first. What each file is (size, hash, length) is worked
out once and kept in the archive (archive/db.py, table reel).
"""

from __future__ import annotations

import hashlib
import shutil
import threading
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import BinaryIO

from archive import allowed, db
from archive.rule import NEVER_POST, TEAM_OFF
from core.config import get_settings
from core.errors import RenderAssertError
from core.logging import get_logger
from core.models import JobRecord
from publish import media

logger = get_logger(__name__)

CHUNK = 1 << 20
KINDS = {"mp4": "file", "srt": "srt_file", "clean": "clean_file"}  # what a link names -> its column
OLD_REEL = "this Short was made before other apps got their own version"
BROKEN_CUT = "the closing card could not be cut off"
MOST_CUTS = 10  # a cut that failed for a passing reason (a busy server) is tried this often, once a round
NOT_CLEAN = {"clean_file": None, "clean_bytes": None, "clean_sha256": None, "clean_s": None}
_lock = threading.RLock()


class NoRoom(OSError):
    """The disk is too full to put another Short on the shelf."""


def root() -> Path:
    return get_settings().storage_dir / "reels"


def path_of(reel: dict, kind: str = "mp4") -> Path | None:
    """The file on the shelf, or None when it is not there."""
    name = reel.get(KINDS[kind])
    path = root() / name if name else None
    return path if path is not None and path.is_file() else None


# ------------------------------------------------------------------ putting there


@contextmanager
def _open(job: JobRecord, member: str) -> Iterator[BinaryIO | None]:
    """A file of the job, from its folder or straight out of its zip; None when gone."""
    path = get_settings().jobs_dir / job.job_id / member
    if path.is_file():
        with path.open("rb") as fh:
            yield fh
        return
    bundle = Path(job.bundle_path) if job.bundle_path else None
    if bundle is None or not bundle.is_file():
        yield None
        return
    with zipfile.ZipFile(bundle) as zf:
        if member not in zf.namelist():
            yield None
            return
        with zf.open(member) as fh:
            yield fh


def _copy(source: BinaryIO, dest: Path) -> tuple[int, str]:
    """(bytes, sha256) of the copy, which appears whole or not at all."""
    digest, size = hashlib.sha256(), 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        with tmp.open("wb") as out:
            while block := source.read(CHUNK):
                digest.update(block)
                size += len(block)
                out.write(block)
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return size, digest.hexdigest()


def _hash(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _stamp(job: JobRecord, index: int) -> str | None:
    """Which rendering of the Short the job holds; None when its file is gone."""
    member = media.short_member(index)
    if job.files_deleted or member not in media.available(job, [member]):
        return None
    artifact = job.artifacts.get(member)
    if artifact is not None and artifact.sha256:
        return artifact.sha256
    try:
        found = (get_settings().jobs_dir / job.job_id / member).stat()
    except OSError:
        return "in the zip"
    return f"{found.st_mtime_ns}:{found.st_size}"


def can_put(reel: dict, job: JobRecord | None) -> bool:
    """The Short is not on the shelf, but its job still has it."""
    stamp = _stamp(job, reel["idx"]) if job is not None else None
    return stamp is not None and not (reel["off_shelf_at"] and reel["source_stamp"] == stamp)


def fill() -> int:
    """Put every Short on the shelf that belongs there and is not on it yet."""
    from api.jobs import job_store

    _cut_again()
    return sum(fill_from(job) for job in map(job_store.get, job_store.list_ids()) if job is not None)


def fill_from(job: JobRecord) -> int:
    """The same for one job. Returns how many were put there. One that fails is
    logged and tried again in the next round."""
    with db.connect() as con:
        reels = db.rows(con, "SELECT * FROM reel WHERE withdrawn_at IS NULL AND job_id=?", job.job_id)
    put_there = 0
    for reel in reels:
        try:
            if can_put(reel, job):
                put_there += put(reel, job)
        except NoRoom as exc:
            logger.warning("the shelf: %s", exc)
            break
        except Exception:
            logger.exception("%s could not be put on the shelf", reel["reel_id"])
    return put_there


def put(reel: dict, job: JobRecord) -> bool:
    """Copy one Short to the shelf unless this very rendering is there. A meeting that
    must never be posted is left out. Raises when it can't be copied."""
    index = reel["idx"]
    stamp = _stamp(job, index)
    if stamp is None:
        return False
    with _lock:
        with db.connect() as con:
            reel = db.get(con, "reel", reel["reel_id"]) or reel
            meeting = db.get(con, "meeting", reel["job_id"]) or {}
        if reel["source_stamp"] == stamp and path_of(reel) is not None:
            return False
        verdict = allowed(meeting.get("topic"), meeting.get("meeting_id"), meeting.get("team_key"),
                          title=meeting.get("title"))
        if verdict.reason in (NEVER_POST, TEAM_OFF):
            return False
        _room_for(job, index)
        name = f"{job.job_id}/short_{index:02d}"
        with _open(job, media.short_member(index)) as source:
            if source is None:
                return False
            size, sha = _copy(source, root() / f"{name}.mp4")
        with _open(job, f"shorts/short_{index:02d}.srt") as source:
            srt = f"{name}.srt" if source is not None else None
            if source is not None:
                _copy(source, root() / srt)
        found = {"file": f"{name}.mp4", "bytes": size, "sha256": sha, "srt_file": srt, "source_stamp": stamp,
                 "cut_at_s": None, "cut_tries": 0, **_measure(root() / f"{name}.mp4"), **_clean(job, index, name)}
        if found["clean_file"] == found["file"]:
            found |= {"clean_bytes": size, "clean_sha256": sha, "clean_s": found.get("duration_s") or reel["duration_s"]}
        now = db.now_iso()
        with db.connect() as con:
            db.put(con, "reel", (reel["reel_id"],), **found, shelved_at=now, off_shelf_at=None, taken_at=None, updated_at=now)
    return True


def _room_for(job: JobRecord, index: int) -> None:
    artifact = job.artifacts.get(media.short_member(index))
    _room(2 * ((artifact.bytes if artifact else None) or 0))  # the Short and its clean version


def _room(size: int) -> None:
    root().mkdir(parents=True, exist_ok=True)
    needed = size + get_settings().min_free_disk_bytes  # what a new job needs to start stays free
    free = shutil.disk_usage(root()).free
    if free < needed:
        raise NoRoom(f"only {free / 1024**3:.1f} GB free, {needed / 1024**3:.1f} GB needed for another Short")


def _measure(path: Path) -> dict:
    """Width, height and length, or nothing for a file that can't be read."""
    from slice.profile import probe_header

    try:
        found = probe_header(path)
    except Exception as exc:  # noqa: BLE001 - the file itself is as it was made
        logger.warning("%s could not be measured: %s", path.name, exc)
        return {}
    known = {"width": found.width, "height": found.height,
             "duration_s": round(found.video_duration, 3) if found.video_duration else None}
    return {name: value for name, value in known.items() if value}


def _clean(job: JobRecord, index: int, name: str) -> dict:
    """The clean version's columns: made here, or why there is none."""
    from slice.pipeline import clean_name

    row, look, warned = _rendered(job, index)
    dest = root() / f"{name}.clean.mp4"
    if row.get("clean_file"):  # rendered again without the end line
        with _open(job, f"shorts/{clean_name(Path(media.short_member(index))).name}") as source:
            if source is None:
                return {**NOT_CLEAN, "clean_problem": "the version without the end line is gone"}
            size, sha = _copy(source, dest)
        length = _measure(dest).get("duration_s")
        return {"clean_file": f"{name}.clean.mp4", "clean_bytes": size, "clean_sha256": sha, "clean_s": length,
                "clean_problem": None}
    if row.get("clean_problem"):
        return {**NOT_CLEAN, "clean_problem": row["clean_problem"]}
    speech_s = row.get("speech_s")
    if "speech_s" not in row:  # made before the render said where the speech ends
        speech_s = _speech_before(row, look, warned, root() / f"{name}.mp4")
        if speech_s is False:
            return {**NOT_CLEAN, "clean_problem": OLD_REEL}
    if speech_s is None:  # no card and no line: the Short is clean as it is
        dest.unlink(missing_ok=True)
        return {**NOT_CLEAN, "clean_file": f"{name}.mp4", "clean_problem": None}
    return _cut(name, speech_s, 1)


def _cut(name: str, speech_s: float, tries: int) -> dict:
    """The clean version's columns, cut from the Short on the shelf. `cut_at_s` stays set
    while it is worth another try: only a wrong file, or too many tries, is final."""
    from . import clean

    whole, dest = root() / f"{name}.mp4", root() / f"{name}.clean.mp4"
    tmp = whole.with_name(f"{whole.stem}.cut.mp4")
    try:
        length = clean.cut_card(whole, tmp, float(speech_s))
        tmp.replace(dest)
        return {"clean_file": f"{name}.clean.mp4", "clean_bytes": dest.stat().st_size, "clean_sha256": _hash(dest),
                "clean_s": round(length, 3), "clean_problem": None, "cut_at_s": None, "cut_tries": tries}
    except Exception as exc:  # noqa: BLE001 - the Short itself is fine
        again = not isinstance(exc, RenderAssertError) and tries < MOST_CUTS
        logger.warning("no clean version of %s%s: %s", name, " yet" if again else "", exc)
        return {**NOT_CLEAN, "clean_problem": BROKEN_CUT, "cut_at_s": speech_s if again else None, "cut_tries": tries}
    finally:
        tmp.unlink(missing_ok=True)


def _cut_again() -> None:
    """The clean versions that could not be made for a passing reason. The Short on the
    shelf is all it takes, so this works after its job is gone, too."""
    with db.connect() as con:
        waiting = db.rows(con, "SELECT reel_id FROM reel WHERE file IS NOT NULL AND cut_at_s IS NOT NULL "
                               "AND withdrawn_at IS NULL")
    for reel_id in (row["reel_id"] for row in waiting):
        with _lock:
            with db.connect() as con:
                reel = db.get(con, "reel", reel_id)
            if reel is None or reel["cut_at_s"] is None or path_of(reel) is None:
                continue
            try:
                _room(reel["bytes"] or 0)
            except NoRoom as exc:
                logger.warning("the shelf: %s", exc)
                return
            found = _cut(reel["file"].removesuffix(".mp4"), reel["cut_at_s"], reel["cut_tries"] + 1)
            with db.connect() as con:
                db.put(con, "reel", (reel_id,), **found, **({"updated_at": db.now_iso()} if found["clean_file"] else {}))


def _rendered(job: JobRecord, index: int) -> tuple[dict, dict, bool]:
    """(the Short's row in manifest.json, the look the job was rendered with, whether its card failed)."""
    from publish import describe

    manifest = describe._read_json(get_settings().jobs_dir / job.job_id / "manifest.json")
    manifest = manifest if isinstance(manifest, dict) else {}
    row = next((r for r in manifest.get("shorts") or [] if isinstance(r, dict)
                and r.get("file") == media.short_member(index)), {})
    look = (manifest.get("render_look") or {}).get("shorts") if isinstance(manifest.get("render_look"), dict) else None
    warned = any(str(w).startswith(f"short {index}: end card failed") for w in job.warnings)
    return row, look if isinstance(look, dict) else {}, warned


def _speech_before(row: dict, look: dict, card_failed: bool, path: Path) -> float | None | bool:
    """Where the speech of an older Short ends, worked out from its look: seconds,
    None when it has no card and no line, False when it can't be known."""
    from slice.profile import probe_header

    style = row.get("style")
    if style == "classic":
        return None
    if style not in ("new", "reel") or not look or card_failed:
        return False
    if not look.get("end_card") or not look.get("end_card_seconds"):
        return False if style == "new" and str(look.get("end_line") or "").strip() else None
    try:
        header = probe_header(path)
        top, _, bottom = (header.fps or "").partition("/")
        rate = float(top) / float(bottom or 1)
        card = max(1, round(float(look["end_card_seconds"]) * rate))
        return (header.video_frames - card) / rate
    except Exception:  # noqa: BLE001 - not a readable video
        return False


# ------------------------------------------------------------------ taking away


def took(reel_id: str) -> None:
    """Another program downloaded it: it is among the first to go when the shelf is full."""
    with db.connect() as con:
        db.put(con, "reel", (reel_id,), taken_at=db.now_iso())


def _drop(reel: dict) -> int:
    """Take one Short off the shelf. Returns the bytes freed."""
    freed = 0
    for name in {reel[column] for column in KINDS.values() if reel[column]}:
        path = root() / name
        try:
            size = path.stat().st_size
            path.unlink()
            freed += size
        except FileNotFoundError:
            continue
        except OSError as exc:  # being downloaded (Windows): the next round tries again
            logger.warning("%s could not be taken off the shelf: %s", name, exc)
            return freed
    now = db.now_iso()
    with db.connect() as con:
        db.put(con, "reel", (reel["reel_id"],), file=None, srt_file=None, clean_file=None, off_shelf_at=now, updated_at=now)
    try:
        (root() / reel["job_id"]).rmdir()  # only when it is empty
    except OSError:
        pass
    return freed


def _on_shelf() -> list[dict]:
    """What is on the shelf, first to go first: what must not be used any more, then
    what another program has taken, then the rest; the oldest first each time."""
    with db.connect() as con:
        reels = db.rows(con, "SELECT * FROM reel WHERE file IS NOT NULL")
    return sorted(reels, key=lambda r: (r["withdrawn_at"] is None, r["taken_at"] is None, r["shelved_at"] or ""))


def _size(reel: dict) -> int:
    clean = (reel["clean_bytes"] or 0) if reel["clean_file"] != reel["file"] else 0
    return (reel["bytes"] or 0) + clean


def tidy(now: datetime | None = None) -> int:
    """Take off what is over its time, then what is too much. Returns how many went."""
    from publish import settings as publishing

    cfg = publishing.current()
    now = now or datetime.now(UTC)
    oldest = db.stamp(now - timedelta(days=cfg.reel_keep_days))
    with _lock:
        kept, gone = [], 0
        for reel in _on_shelf():
            if (reel["shelved_at"] or "") < oldest:
                _drop(reel)
                gone += 1
            else:
                kept.append(reel)
        total, most = sum(map(_size, kept)), cfg.reel_shelf_gb * 1024**3
        for reel in kept:
            if total <= most:
                break
            total -= _size(reel)
            _drop(reel)
            gone += 1
        _sweep_strays(now)
    if gone:
        logger.info("the shelf: %d Short(s) taken off", gone)
    return gone


def _sweep_strays(now: datetime) -> None:
    """Files a crash left behind: no Short of the archive names them."""
    with db.connect() as con:
        named = {row[column] for row in db.rows(con, "SELECT file, srt_file, clean_file FROM reel")
                 for column in KINDS.values() if row[column]}
    for path in root().glob("*/*") if root().is_dir() else ():
        try:
            touched = datetime.fromtimestamp(path.stat().st_mtime, UTC)
            if path.relative_to(root()).as_posix() not in named and now - touched > timedelta(days=1):
                path.unlink()
        except OSError:
            continue


def free(want: int) -> None:
    """The disk is almost full: take Shorts off until `want` bytes are free, those that may
    not be used or that another program already has first."""
    with _lock:
        for reel in _on_shelf():
            if shutil.disk_usage(get_settings().storage_dir).free >= want:
                return
            logger.warning("low disk: %s is taken off the shelf", reel["reel_id"])
            _drop(reel)


def summary() -> dict:
    """For the page: how many Shorts there are and what they take."""
    reels = _on_shelf()
    return {"reels": len(reels), "bytes": sum(map(_size, reels))}
