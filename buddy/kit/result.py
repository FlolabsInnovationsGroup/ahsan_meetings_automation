"""The result envelope (always HTTP 200), its cards and its evidence. Only the platform's fixed types, so that every page
can draw every answer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .errors import BuddyError

QUALITIES = ("verified", "user_entered", "unverified")
CHART_KINDS = ("line", "bar", "scatter")
MAX_ROWS = 50


def _envelope(status: str, request_id: str | None, usage: dict | None = None, **fields: Any) -> dict:
    return {
        "status": status, "result": None, "cards": [], "evidence": [], "confidence": None, "abstain_reason": None,
        "action_proposals": [], "job": None, "request_id": request_id,
        "usage": {"model_calls": 0, "input_tokens": 0, "output_tokens": 0, "latency_ms": 0} | (usage or {}),
    } | fields


def ok(result: dict, *, cards: list[dict] | None = None, evidence: list[dict] | None = None,
       confidence: dict | None = None, usage: dict | None = None, request_id: str | None = None) -> dict:
    if not isinstance(result, dict):
        raise TypeError("a result is a JSON object")  # the platform refuses anything else
    return _envelope("ok", request_id, usage, result=result, cards=cards or [], evidence=evidence or [],
                     confidence=confidence)


def abstain(reason: str, *, usage: dict | None = None, request_id: str | None = None) -> dict:
    return _envelope("abstained", request_id, usage, abstain_reason=reason)


def needs_input(schema: dict, submit_tool: str, *, request_id: str | None = None) -> dict:
    return _envelope("needs_input", request_id, cards=[form(schema, submit_tool)])


def job(id: str, state: str = "queued", poll_after_s: int = 5, *, request_id: str | None = None) -> dict:
    return _envelope("job", request_id, job={"id": id, "state": state, "poll_after_s": poll_after_s})


def find_tool[T](tools: Mapping[str, T], name: str) -> T:
    if name not in tools:
        raise BuddyError("UNSUPPORTED_OPERATION", "There is no such tool.")
    return tools[name]


# ---- cards
def metric(label: str, value: float | str | None, unit: str | None = None, delta: float | None = None) -> dict:
    return {"type": "metric", "label": label, "value": value, "unit": unit, "delta": delta}


def table(columns: list[str], rows: list[list]) -> dict:
    """At most 50 rows; say in the text beside it when there are more."""
    return {"type": "table", "columns": columns, "rows": rows[:MAX_ROWS]}


def chart(kind: str, x_label: str, y_label: str, series: dict[str, list]) -> dict:
    """`series`: {name: [(x, y), ...]}."""
    if kind not in CHART_KINDS:
        raise ValueError(f"unknown chart kind {kind}")
    return {"type": "chart", "kind": kind, "x_label": x_label, "y_label": y_label,
            "series": [{"name": name, "points": [[x, y] for x, y in points]} for name, points in series.items()]}


def report(markdown: str) -> dict:
    return {"type": "report", "markdown": markdown}


def file(name: str, media_type: str, uri: str) -> dict:
    return {"type": "file", "name": name, "media_type": media_type, "uri": uri}


def form(schema: dict, submit_tool: str) -> dict:
    return {"type": "form", "schema": schema, "submit_tool": submit_tool}


def evidence(buddy_id: str, kind: str, id: str, label: str, quality: str = "verified") -> dict:
    """`verified`: measured or checked. `user_entered`: a person said so. `unverified`: anything else."""
    if quality not in QUALITIES:
        raise ValueError(f"unknown evidence quality {quality}")
    return {"ref": f"buddy://{buddy_id}/{kind}/{id}", "label": label, "quality": quality}
