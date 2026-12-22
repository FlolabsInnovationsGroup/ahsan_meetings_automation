"""How much memory and time the jobs need, and giving memory back.

This server is shared, so the Editor's limit (EDITOR_MEM_LIMIT, docker-compose.yml) has
to be set from what its meetings really need. While a job runs its memory is looked at
every few seconds: what all processes of the container hold (ffmpeg and the
transcription included, the disk cache not) plus what was moved to swap. The most, and
the work per second of video, stay on the job and, because jobs are deleted, in
storage_dir/state/measured.jsonl.
"""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from statistics import median

from core.logging import get_logger

logger = get_logger(__name__)

FILE = "measured.jsonl"
CGROUP = Path("/sys/fs/cgroup")  # the container's own (version 2)
EVERY_S = 2.0
MB = 1024 * 1024
# modules that keep a model between two Shorts; only the ones already loaded are asked
_KEEPERS = ("slice.align", "reel.speaker")


def release_models() -> None:
    """Let go of the models of the Shorts, and hand the memory back to the system."""
    for name in _KEEPERS:
        module = sys.modules.get(name)
        if module is not None:
            module.release()
    gc.collect()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass  # another C library: it gives memory back when it likes


def used_bytes(cgroup: Path = CGROUP) -> int | None:
    """What the container's processes hold now, or None where that can't be read."""
    try:
        stat = dict(line.split() for line in (cgroup / "memory.stat").read_text().splitlines())
        held = int(stat["anon"]) + int(stat.get("shmem", 0))
    except (OSError, ValueError, KeyError):
        return None
    try:
        held += int((cgroup / "memory.swap.current").read_text())
    except (OSError, ValueError):
        pass  # no swap here
    return held


def limit_bytes(cgroup: Path = CGROUP) -> int | None:
    """The container's memory limit; None when it has none."""
    try:
        return int((cgroup / "memory.max").read_text())
    except (OSError, ValueError):  # "max" = no limit
        return None


class Meter:
    """Watches the memory between start() and stop()."""

    def __init__(self, read=used_bytes, every_s: float = EVERY_S) -> None:
        self._read, self._every_s = read, every_s
        self._stop = threading.Event()
        self._peak: int | None = None
        self._thread: threading.Thread | None = None

    def look(self) -> None:
        now = self._read()
        if now is not None:
            self._peak = max(now, self._peak or 0)

    @property
    def peak_mb(self) -> int | None:
        return None if self._peak is None else round(self._peak / MB)

    def start(self) -> Meter:
        self.look()
        if self._peak is not None:  # nothing to read here: no thread
            self._thread = threading.Thread(target=self._run, name="memory-meter", daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self._every_s):
            self.look()

    def stop(self) -> None:
        self._stop.set()
        self.look()


def per_video_second(work_s: float | None, video_s: float | None) -> float | None:
    return round(work_s / video_s, 2) if work_s and video_s else None


def record(job) -> None:
    """Keep what a finished run needed; the job itself is deleted after a day or so."""
    from ledger import files

    if job.peak_memory_mb is None and not job.work_s:
        return
    try:
        files.append_jsonl(files.state_dir() / FILE, {
            "at": files.now_iso(), "job": job.job_id, "status": job.status.value,
            "peak_memory_mb": job.peak_memory_mb, "work_s": job.work_s, "video_s": job.video_s,
            "transcribed": job.transcript_source == "asr"})
    except OSError as exc:
        logger.warning("could not write down what job %s needed: %s", job.job_id, exc)


def summary(days: int = 30) -> dict:
    """{jobs, peak_mb, peak_transcribing_mb, per_video_second} of the last `days`; None = nothing measured."""
    from ledger import files

    since = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    rows = [r for r in files.read_jsonl(files.state_dir() / FILE) if str(r.get("at", "")) >= since]
    peaks = [(r["peak_memory_mb"], bool(r.get("transcribed"))) for r in rows if isinstance(r.get("peak_memory_mb"), int)]
    speeds = [s for r in rows if r.get("status") == "done"
              if (s := per_video_second(r.get("work_s"), r.get("video_s"))) is not None]
    return {"jobs": len(rows), "peak_mb": max((p for p, _ in peaks), default=None),
            "peak_transcribing_mb": max((p for p, own in peaks if own), default=None),
            "per_video_second": round(median(speeds), 2) if speeds else None}
