"""Tells the hub what the Editor's AI cost: each bit of use once.

The cost meter (costs/db.py) has one row per job and per extra call, and a job's row
grows when the job is run again. For every row the table `reported` keeps how much of
it the hub has had. What is new goes out as one report with an id of its own, written
down before it is sent: when the answer gets lost the very same report goes out
again, and the hub counts an id once.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Callable

from costs import db

from .errors import BuddyError

log = logging.getLogger("buddy.usage")

PER_ROUND = 100
_COUNTS = ("calls", "input_tokens", "output_tokens", "usd")


def _purpose(key: str) -> str:
    """"ai:reel:<job>:1" -> "reel"; a job's own row ("ai:<job>") is the editing."""
    parts = key.split(":")
    return parts[1] if len(parts) > 2 else "editing"


def _next_report(con, row) -> dict | None:
    """The report for one row of the meter: the one still waiting, or what is new."""
    if row["waiting"]:
        return json.loads(row["waiting"])
    new = {name: (row[name] or 0) - (row[f"had_{name}"] or 0) for name in _COUNTS}
    if new["calls"] <= 0 or row["usd"] is None:  # nothing new, or no price yet: it waits for one
        return None
    report = {"usage_id": str(uuid.uuid4()), "model": row["model"] or "unknown",
              "input_tokens": max(0, new["input_tokens"]), "output_tokens": max(0, new["output_tokens"]),
              "cost_usd": round(max(0.0, new["usd"]), 6), "purpose": _purpose(row["key"]),
              "item_ref": row["job_id"] or None,
              "had": {name: row[name] or 0 for name in _COUNTS}}
    con.execute("INSERT INTO reported (key, waiting) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET waiting=excluded.waiting",
                (row["key"], json.dumps(report)))
    return report


def send_new(send: Callable[[dict], None]) -> int:
    """Send what the hub has not had. `send` raises BuddyError on failure; then the
    rest waits for the next round. Returns how many reports went out."""
    with db.connect() as con:
        rows = con.execute(
            "SELECT e.key, e.job_id, e.model, e.calls, e.input_tokens, e.output_tokens, e.usd, r.waiting, "
            "r.calls AS had_calls, r.input_tokens AS had_input_tokens, r.output_tokens AS had_output_tokens, "
            "r.usd AS had_usd FROM events e LEFT JOIN reported r ON r.key = e.key "
            "WHERE e.kind='ai' AND (r.waiting IS NOT NULL OR (e.usd IS NOT NULL AND e.calls > COALESCE(r.calls, 0))) "
            "ORDER BY e.id LIMIT ?",  # without a price a row waits, and must not stand in the way of the others
            (PER_ROUND,)).fetchall()
        due = [(row["key"], report) for row in rows if (report := _next_report(con, row)) is not None]
    sent = 0
    for key, report in due:
        try:
            send({k: v for k, v in report.items() if k != "had"})
        except BuddyError as exc:
            log.info("AI use not reported yet: %s", exc.message)
            break
        with db.connect() as con:
            con.execute("UPDATE reported SET calls=?, input_tokens=?, output_tokens=?, usd=?, waiting=NULL WHERE key=?",
                        (*(report["had"][name] for name in _COUNTS), key))
        sent += 1
    return sent
