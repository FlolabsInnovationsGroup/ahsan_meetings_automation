"""A small file-backed outbox: one JSON file per event in the data dir, sent with retries.

Survives restarts. Backoff is the contract's: 30 s, 2 min, 10 min, 30 min, 2 h, 6 h, then every 6 h.
What is due goes out oldest first, so events that keep failing never hold up the others. An event the hub
refuses for what it is (EventRefused) is parked: kept in parked/, shown, and offered again by unpark().
"""

from __future__ import annotations

import itertools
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


class EventRefused(Exception):
    """The hub understood the event and will not take it: sending it again changes nothing."""


class Outbox:
    def __init__(self, directory: Path, buddy_id: str) -> None:
        self.dir = directory
        self.parked_dir = directory / "parked"
        self.buddy_id = buddy_id
        self._lock = threading.Lock()
        self._count = itertools.count()  # tells events of the same moment apart

    def add(self, type: str, data: dict, *, trace_id: str | None = None) -> str:
        """Queue an event. Never raises into the caller's work: a failure to write is logged and returns ''."""
        event_id = str(uuid.uuid4())
        event = {"id": event_id, "type": type, "source": self.buddy_id, "org": "flolabs", "subject_id": None,
                 "time": datetime.now(UTC).isoformat(), "trace_id": trace_id, "data": data}
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._write(self.dir / f"{event_id}.json", {"event": event, "n": next(self._count), "attempts": 0,
                                                          "next_try_at": 0.0,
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

    def _read(self, directory: Path) -> list[tuple[Path, dict]]:
        """The entries of a folder, oldest event first. A file that holds no event is moved aside."""
        out = []
        for path in directory.glob("*.json") if directory.is_dir() else []:
            try:
                entry = json.loads(path.read_text(encoding="utf-8"))
                entry["event"]["type"]
            except OSError:
                log.warning("could not open outbox file %s", path.name)
                continue
            except (ValueError, KeyError, TypeError):
                log.error("the outbox file %s holds no event; moved aside", path.name)
                try:
                    self.parked_dir.mkdir(parents=True, exist_ok=True)
                    os.replace(path, self.parked_dir / f"{path.name}.unreadable")
                except OSError:
                    log.warning("could not move %s aside", path.name)
                continue
            out.append((path, entry))
        return sorted(out, key=lambda item: (str(item[1]["event"].get("time") or ""), item[1].get("n", 0)))

    def pending(self) -> list[dict]:
        return [entry for _, entry in self._read(self.dir)]

    def parked(self) -> list[dict]:
        """The refused events, oldest first."""
        return [entry for _, entry in self._read(self.parked_dir)]

    def unpark(self) -> int:
        """Offer every parked event again (the Editor joined the hub anew, which may now know the event)."""
        with self._lock:
            entries = self._read(self.parked_dir)
            for path, entry in entries:
                self._write(self.dir / path.name, {**entry, "next_try_at": 0.0})
                path.unlink(missing_ok=True)
        return len(entries)

    def pump(self, send: Callable[[dict], None], *, now: float | None = None, limit: int = 20) -> int:
        """Send what is due. `send` raises on failure. Returns how many went out."""
        now = time.time() if now is None else now
        sent = 0
        with self._lock:
            due = [item for item in self._read(self.dir) if item[1].get("next_try_at", 0) <= now]
            for path, entry in due[:limit]:
                try:
                    send(entry["event"])
                except EventRefused as exc:
                    log.error("the hub refused the event %s; it is parked: %s", entry["event"]["type"], exc)
                    self.parked_dir.mkdir(parents=True, exist_ok=True)
                    self._write(self.parked_dir / path.name, {
                        **entry, "attempts": entry.get("attempts", 0) + 1, "error": str(exc)[:300],
                        "parked_at": datetime.now(UTC).isoformat(timespec="seconds")})
                    path.unlink(missing_ok=True)
                    continue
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
