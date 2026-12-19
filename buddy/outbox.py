"""A small file-backed outbox: one JSON file per event in the data dir, sent with retries.

Survives restarts. Backoff is the contract's: 30 s, 2 min, 10 min, 30 min, 2 h, 6 h, then every 6 h.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger("buddy.outbox")

BACKOFF_S = [30, 120, 600, 1800, 7200, 21600]


class Outbox:
    def __init__(self, directory: Path, buddy_id: str) -> None:
        self.dir = directory
        self.buddy_id = buddy_id
        self._lock = threading.Lock()

    def add(self, type: str, data: dict, *, trace_id: str | None = None) -> str:
        """Queue an event. Never raises into the caller's work: a failure to write is logged and returns ''."""
        event_id = str(uuid.uuid4())
        event = {"id": event_id, "type": type, "source": self.buddy_id, "org": "flolabs", "subject_id": None,
                 "time": datetime.now(UTC).isoformat(), "trace_id": trace_id, "data": data}
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._write(self.dir / f"{event_id}.json", {"event": event, "attempts": 0, "next_try_at": 0.0,
                                                          "error": None})
        except OSError:
            log.exception("could not queue event %s", type)
            return ""
        return event_id

    @staticmethod
    def _write(path: Path, entry: dict) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry), encoding="utf-8")
        os.replace(tmp, path)

    def pending(self) -> list[dict]:
        out = []
        for path in sorted(self.dir.glob("*.json")) if self.dir.is_dir() else []:
            try:
                out.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                log.warning("unreadable outbox file %s", path.name)
        return out

    def pump(self, send: Callable[[dict], None], *, now: float | None = None, limit: int = 20) -> int:
        """Send what is due. `send` raises on failure. Returns how many went out."""
        now = time.time() if now is None else now
        sent = 0
        with self._lock:
            paths = sorted(self.dir.glob("*.json")) if self.dir.is_dir() else []
            for path in paths[:limit]:
                try:
                    entry = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    log.warning("unreadable outbox file %s", path.name)
                    continue
                if entry.get("next_try_at", 0) > now:
                    continue
                try:
                    send(entry["event"])
                except Exception as exc:  # noqa: BLE001 - any failure means try later
                    entry["attempts"] = entry.get("attempts", 0) + 1
                    entry["next_try_at"] = now + BACKOFF_S[min(entry["attempts"] - 1, len(BACKOFF_S) - 1)]
                    entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
                    log.warning("event %s attempt %s failed: %s", entry["event"]["type"], entry["attempts"],
                                type(exc).__name__)
                    self._write(path, entry)
                    continue
                path.unlink(missing_ok=True)
                sent += 1
        return sent
