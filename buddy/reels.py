"""The reels the Editor made: listing them and describing one, read from the job folders.

A reel is shorts/short_NN.mp4 of a finished (done) job, its details in manifest.json and job.json, and (when
it went up) the YouTube record on the job and in the uploads ledger. Nothing from a never-post meeting is ever
listed or served, and nothing from a job that did not finish.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from api.jobs import is_valid_job_id, job_store
from autopilot import never_post
from core.config import get_settings
from core.models import JobRecord, JobStatus
from ledger import uploads as ledger_uploads
from publish import describe, series
from publish import settings as publishing

from .errors import BuddyError

log = logging.getLogger("buddy.reels")

REEL_ID = re.compile(r"([0-9a-zA-Z_-]{1,64}):short_(\d{2,3})")


def reel_id_of(job_id: str, index: int) -> str:
    return f"{job_id}:short_{index:02d}"


def parse_reel_id(reel_id: str) -> tuple[str, int]:
    m = REEL_ID.fullmatch(reel_id or "")
    if m is None or not is_valid_job_id(m[1]):
        raise BuddyError("NOT_FOUND", "There is no such reel.")
    return m[1], int(m[2])


def never_posted(job: JobRecord) -> bool:
    """True when the job's meeting must not go out: never-post list, a team set to never, or (when the
    Publishing setting is the allow list, as in the Editor's own autopilot) a team not decided yet."""
    try:
        if never_post.match_job(job) is not None:
            return True
        tier = series.tier_for_job(job)
        if tier == "never":
            return True
        return tier == "unknown" and publishing.current().series_mode == "allow_list"
    except Exception:
        log.exception("never-post check failed for job %s: treating it as never-post", job.job_id)
        return True


def short_path(job_id: str, index: int, ext: str = "mp4") -> Path:
    return get_settings().jobs_dir / job_id / "shorts" / f"short_{index:02d}.{ext}"


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


def _meeting_id(job: JobRecord) -> str:
    info = job.zoom_meeting if isinstance(job.zoom_meeting, dict) else {}
    found = info.get("meeting_id") or info.get("id")
    return str(found) if found else job.job_id


def _team(job: JobRecord) -> str:
    info = job.zoom_meeting if isinstance(job.zoom_meeting, dict) else {}
    for topic in (info.get("topic"), job.title):
        if not topic:
            continue
        row = series.lookup(topic)
        if row is not None and row.label:
            return row.label
        found = describe.series_of(topic)
        if found:
            return found
    return ""


@dataclass
class Reel:
    job: JobRecord
    index: int
    title: str
    duration_s: float
    created_at: float  # epoch of the file
    youtube_url: str | None
    youtube_published_at: str | None
    source_start: float | None
    source_end: float | None
    text: str

    @property
    def reel_id(self) -> str:
        return reel_id_of(self.job.job_id, self.index)

    def summary(self) -> dict:
        return {
            "reel_id": self.reel_id,
            "meeting_id": _meeting_id(self.job),
            "team": _team(self.job),
            "title": self.title,
            "duration_s": round(self.duration_s, 2),
            "youtube_url": self.youtube_url,
            "youtube_published_at": self.youtube_published_at,
            "created_at": _iso(self.created_at),
        }


def _published(job: JobRecord, index: int) -> tuple[str | None, str | None]:
    """(url, published_at) of the Short on the channel; (None, None) when it is not there."""
    state = job.youtube_shorts.get(index)
    if state is None or state.status != "published" or not state.url:
        return None, None
    at = state.publish_at  # a scheduled Short goes public then
    try:
        up = ledger_uploads.get_ledger().get(ledger_uploads.short_item(job, index).key)
        at = at or (up.posted_at if up is not None else None)
    except Exception:  # noqa: BLE001 - the time is a nicety
        log.warning("job %s short %s: no posted time in the ledger", job.job_id, index)
    return state.url, at


def _reels_of(job: JobRecord) -> list[Reel]:
    """The reels of one job that can be handed out (file on disk). Empty for a job that must not be."""
    if job.status != JobStatus.DONE or job.files_deleted or never_posted(job):
        return []
    try:
        infos = {i.index: i for i in describe.load_shorts(job)}
        indexes = describe.rendered_shorts(job)
    except Exception:
        log.exception("job %s: its shorts could not be read", job.job_id)
        return []
    out = []
    for index in sorted(indexes):
        path = short_path(job.job_id, index)
        try:
            mtime = path.stat().st_mtime
        except OSError:
            continue  # the file is gone (retention): nothing to hand out
        info = infos.get(index)
        state = job.youtube_shorts.get(index)
        title = (info.title if info else "") or (state.title if state else "") or f"Clip {index}"
        artifact = job.artifacts.get(f"shorts/short_{index:02d}.mp4")
        duration = (artifact.duration_s if artifact and artifact.duration_s else None)
        if duration is None and info is not None:
            duration = info.source_end - info.source_start
        url, at = _published(job, index)
        out.append(Reel(job, index, " ".join(title.split()), float(duration or 0.0), mtime, url, at,
                        info.source_start if info else None, info.source_end if info else None,
                        info.text if info else ""))
    return out


def _parse_since(since: str | None) -> float | None:
    if not since:
        return None
    try:
        dt = datetime.fromisoformat(since)
    except ValueError as exc:
        raise BuddyError("INVALID_INPUT", "since must be an ISO date and time.") from exc
    return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp()


def list_reels(since: str | None = None, limit: int | None = None) -> list[Reel]:
    after = _parse_since(since)
    cap = publishing.current().buddy_list_limit if limit is None else max(1, min(int(limit), 100))
    found: list[Reel] = []
    for job_id in job_store.list_ids():
        try:
            job = job_store.get(job_id)
        except Exception:  # noqa: BLE001 - one unreadable job.json must not hide the rest
            log.warning("job %s: job.json could not be read", job_id)
            continue
        if job is None:
            continue
        found += [r for r in _reels_of(job) if after is None or r.created_at > after]
    found.sort(key=lambda r: r.created_at, reverse=True)
    return found[:cap]


def find_reel(reel_id: str) -> Reel:
    job_id, index = parse_reel_id(reel_id)
    job = job_store.get(job_id)
    if job is None:
        raise BuddyError("NOT_FOUND", "There is no such reel.")
    for reel in _reels_of(job):  # a never-post or unfinished job gives nothing: the same answer as "missing"
        if reel.index == index:
            return reel
    raise BuddyError("NOT_FOUND", "There is no such reel.")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def transcript_excerpt(reel: Reel) -> str | None:
    """The words spoken inside the reel's source time range (max 1500 chars)."""
    text = ""
    if reel.source_start is not None and reel.source_end is not None:
        try:
            path = get_settings().jobs_dir / reel.job.job_id / "transcript.json"
            words = json.loads(path.read_text(encoding="utf-8"))
            text = " ".join(
                str(w["word"]).strip() for w in words
                if reel.source_start - 0.05 <= float(w["start"]) and float(w["end"]) <= reel.source_end + 0.05
            )
        except (OSError, ValueError, KeyError, TypeError):
            text = ""
    text = " ".join((text or reel.text or "").split())
    if not text:
        return None
    cap = publishing.current().buddy_excerpt_chars
    return text if len(text) <= cap else text[: cap - 1].rstrip() + "…"


def description_of(reel: Reel) -> str | None:
    """The YouTube description the Short went up with (as the app writes it), only once it is on the channel."""
    if reel.youtube_url is None:
        return None
    try:
        info = next(i for i in describe.load_shorts(reel.job) if i.index == reel.index)
        full = reel.job.youtube_url if reel.job.youtube_status == "published" else None
        return describe.short_description(info, reel.job, full) or None
    except Exception:  # noqa: BLE001
        log.warning("job %s short %s: no description", reel.job.job_id, reel.index)
        return None
