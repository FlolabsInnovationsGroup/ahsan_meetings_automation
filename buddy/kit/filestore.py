"""The small stores for a program without a database: one JSON file each, written whole or not at all. Without a path
they live in memory and a restart forgets them.

For one process: the lock is a thread's.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from .chat_store import Card, Message
from .clock import new_id, utcnow
from .errors import BuddyError
from .keys import write_private
from .safety import digest

log = logging.getLogger("kit.filestore")

KEEP_ANSWERS = timedelta(hours=24)
MESSAGES_A_CHAT, OLDEST_GO = 200, 48  # many at once, and whole dozens: chat.STEP counts from the beginning


def _text(at: datetime | None) -> str | None:
    """Always UTC, so that two of them compare as text."""
    return at.astimezone(UTC).isoformat(timespec="microseconds") if at is not None else None


class JsonFile:
    def __init__(self, path: Path | str | None, empty: Any) -> None:
        self.path = Path(path) if path else None
        self._empty = json.dumps(empty)
        self._lock = threading.RLock()
        self._data = self._read()

    def _read(self) -> Any:
        if self.path is not None and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, type(json.loads(self._empty))):
                    return data
                raise ValueError("another shape")
            except (OSError, ValueError):
                log.error("%s could not be read; it is put aside and a new one started", self.path.name)
                try:
                    self.path.replace(self.path.with_name(self.path.name + ".damaged"))
                except OSError:
                    log.exception("could not put it aside")
        return json.loads(self._empty)

    @contextmanager
    def change(self) -> Iterator[Any]:
        """Change what is yielded; it is on disk when the block ends. An error in the block, or while writing, changes
        nothing."""
        with self._lock:
            draft = json.loads(json.dumps(self._data))
            yield draft
            if self.path is not None:
                write_private(self.path, json.dumps(draft, ensure_ascii=False).encode())
            self._data = draft

    @contextmanager
    def look(self) -> Iterator[Any]:
        with self._lock:
            yield self._data


class FileReplay:
    """Used tokens and used yeses that a restart must not forget."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._file = JsonFile(path, {})

    def claim(self, jti: str, expires_at: datetime) -> bool:
        with self._file.change() as seen:
            now = _text(utcnow())
            for old in [j for j, at in seen.items() if at < now]:
                del seen[old]
            if jti in seen:
                return False
            seen[jti] = _text(expires_at)
            return True


class FileRepeats:
    """The same request twice gets the first answer, for 24 hours. The part of `idempotency.Idempotency` that a console
    uses."""

    def __init__(self, path: Path | str | None = None, *, clock=utcnow) -> None:
        self._file = JsonFile(path, {})
        self._clock = clock
        self._working: dict[str, tuple[str, str, str]] = {}  # only in memory: work does not outlive the process
        self._lock = threading.Lock()

    def begin(self, *, caller: str, tool: str, request_id: str, input: object) -> tuple[dict | None, str | None]:
        """(kept answer, None), or (None, claim) when the work is ours to do."""
        key, asked = "\n".join((caller, tool, request_id)), digest(input)
        with self._lock:
            with self._file.look() as kept:
                row = kept.get(key)
                if row is not None and row["at"] >= _text(self._clock() - KEEP_ANSWERS):
                    if row["asked"] != asked:
                        raise BuddyError("CONFLICT", "This request id was already used for something else.")
                    return json.loads(json.dumps(row["answer"])), None
            if any(k == key for k, _, _ in self._working.values()):
                raise BuddyError("UNAVAILABLE", "This request is still being worked on. Ask again in a moment.")
            claim = new_id()
            self._working[claim] = (key, asked, _text(self._clock()))
            return None, claim

    def finish(self, claim: str, answer: dict) -> None:
        with self._lock:
            key, asked, at = self._working[claim]
            with self._file.change() as kept:
                oldest = _text(self._clock() - KEEP_ANSWERS)
                for old in [k for k, row in kept.items() if row["at"] < oldest]:
                    del kept[old]
                kept[key] = {"at": at, "asked": asked, "answer": answer}
            del self._working[claim]

    def release(self, claim: str) -> None:
        with self._lock:
            self._working.pop(claim, None)


class FileChatStore:
    """`forget(before)` is the clean-up; call it once a day with the keep time from the settings."""

    def __init__(self, path: Path | str | None = None) -> None:
        self._file = JsonFile(path, {"messages": {}, "cards": {}})

    # ---- messages
    @staticmethod
    def _chat(chat: str, person: str) -> str:
        return f"{person}\n{chat}"

    def add_message(self, chat: str, person: str, message: Message, now: datetime) -> None:
        with self._file.change() as data:
            rows = data["messages"].setdefault(self._chat(chat, person), [])
            rows.append(asdict(message) | {"at": _text(now)})
            if len(rows) > MESSAGES_A_CHAT:
                del rows[:OLDEST_GO]

    def last_messages(self, chat: str, person: str, count: int) -> list[Message]:
        with self._file.look() as data:
            rows = data["messages"].get(self._chat(chat, person), [])
            return [Message(r["role"], r["text"], r["note"], r["card_id"], datetime.fromisoformat(r["at"]))
                    for r in (rows[-count:] if count > 0 else [])]

    def count_messages(self, chat: str, person: str) -> int:
        with self._file.look() as data:
            return len(data["messages"].get(self._chat(chat, person), []))

    # ---- cards
    @staticmethod
    def _card(row: dict) -> Card:
        times = {k: datetime.fromisoformat(row[k]) if row[k] else None for k in ("created_at", "expires_at", "changed_at")}
        return Card(**(json.loads(json.dumps(row)) | times))

    def add_card(self, card: Card) -> None:
        with self._file.change() as data:
            data["cards"][card.id] = asdict(card) | {
                k: _text(getattr(card, k)) for k in ("created_at", "expires_at", "changed_at")}

    def card(self, id: str) -> Card | None:
        with self._file.look() as data:
            row = data["cards"].get(id)
            return self._card(row) if row else None

    def open_cards(self, chat: str, person: str, now: datetime) -> list[Card]:
        with self._file.look() as data:
            rows = [r for r in data["cards"].values()
                    if (r["chat"], r["person"], r["kind"], r["state"]) == (chat, person, "yes", "open")
                    and r["expires_at"] >= _text(now)]
            return [self._card(r) for r in sorted(rows, key=lambda r: r["created_at"])]

    def show(self, id: str, shown: str) -> None:
        with self._file.change() as data:
            if id in data["cards"]:
                data["cards"][id]["shown"] = shown

    def take(self, id: str) -> bool:
        with self._file.change() as data:
            row = data["cards"].get(id)
            if row is None or row["state"] != "open":
                return False
            row["state"] = "running"
            return True

    def close(self, id: str, state: str, changes: int, now: datetime) -> None:
        with self._file.change() as data:
            row = data["cards"].get(id)
            if row is not None:
                row["state"] = state
                if changes:
                    row["changes"] += changes
                    row["changed_at"] = _text(now)

    def count_changes(self, person: str, since: datetime) -> int:
        with self._file.look() as data:
            return sum(r["changes"] for r in data["cards"].values()
                       if r["person"] == person and r["changed_at"] and r["changed_at"] >= _text(since))

    def forget(self, before: datetime) -> None:
        old = _text(before)
        with self._file.change() as data:
            for chat, rows in list(data["messages"].items()):
                data["messages"][chat] = [r for r in rows if r["at"] >= old]
                if not data["messages"][chat]:
                    del data["messages"][chat]
            data["cards"] = {id: r for id, r in data["cards"].items() if r["created_at"] >= old}
