"""A call that changes something may arrive twice: the answer got lost on the way, and the caller asks again
with the same X-Request-Id. The first answer is kept for 24 hours and given again; nothing is done twice."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from ledger import files

from .errors import BuddyError

FILE = "buddy_repeats.json"
KEPT = timedelta(hours=24)
_lock = threading.Lock()  # also while the work runs: a repeat that overtakes it waits for its answer


def _path():
    return files.state_dir() / FILE


def once(caller: str, tool: str, request_id: str | None, given: dict, work: Callable[[], dict]) -> dict:
    """work()'s answer, or the one this very call got before. The same id with another input is a mistake of
    the caller (CONFLICT). A call without an id is just done; one that failed may be tried again."""
    if not request_id:
        return work()
    key = f"{caller}\n{tool}\n{request_id}"
    asked = hashlib.sha256(json.dumps(given, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    now = datetime.now(UTC)
    with _lock:
        saved = files.read_json(_path(), {})
        kept = {name: row for name, row in (saved.items() if isinstance(saved, dict) else ())
                if isinstance(row, dict) and str(row.get("at")) > (now - KEPT).isoformat()}
        before = kept.get(key)
        if before is not None:
            if before["asked"] != asked:
                raise BuddyError("CONFLICT", "This request id was used before for something else.")
            return before["answer"]
        answer = work()
        kept[key] = {"at": now.isoformat(), "asked": asked, "answer": answer}
        files.write_json(_path(), kept)
        return answer
