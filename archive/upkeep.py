"""The archive's round, every few minutes (the server's sweep loop) and once when
the app starts. Each part stands alone: one that fails is logged and tried again
in the next round, and the others carry on."""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta

from core.logging import get_logger

from . import db, keep, watch

logger = get_logger(__name__)

BACKED_UP = "backed_up_at"
BACKUP_EVERY = timedelta(hours=24)
_running = threading.Lock()
_stop = threading.Event()


def start() -> None:
    """One round in a thread of its own."""
    _stop.clear()
    threading.Thread(target=run, name="archive", daemon=True).start()


def stop(wait_s: float = 10.0) -> None:
    """The app stops: start no further part, and let the one that runs finish."""
    _stop.set()
    if _running.acquire(timeout=wait_s):
        _running.release()


def run() -> None:
    """One round; a second call while one is going returns at once. Never raises."""
    from reels import shelf

    if not _running.acquire(blocking=False):
        return
    from publish import experiments

    try:
        for part in (keep.private_text, keep.catch_up, keep.follow_uploads, _names, watch.check_withdrawn, shelf.fill, shelf.tidy,
                     watch.look_on_youtube, watch.tell_published, experiments.tidy, _back_up):
            if _stop.is_set():
                return
            try:
                part()
            except Exception:
                logger.exception("the archive's round: %s failed", part.__name__)
    finally:
        _running.release()


def _names() -> None:
    from publish import settings as publishing

    if publishing.current().buddy_share_speaker_names:
        keep.names_from_jobs()
    else:
        keep.forget_names()


def _back_up() -> None:
    now = datetime.now(UTC)
    with db.connect() as con:
        last = db.get_meta(con, BACKED_UP)
    if last is not None and now - datetime.fromisoformat(last) < BACKUP_EVERY:
        return
    db.back_up()
    with db.connect() as con:
        db.set_meta(con, BACKED_UP, db.stamp(now))
