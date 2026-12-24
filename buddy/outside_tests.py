"""Tests of settings that another program runs (media.editing.v1: start_experiment, stop_experiment,
list_experiments). What a test is, and what it does to a video, stands in publish/experiments.py."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from publish import experiments

from . import outside_settings
from .errors import BuddyError


def _answer(work: Callable[[], dict]) -> dict:
    try:
        return work()
    except experiments.No as exc:
        raise BuddyError(exc.code, str(exc)[:300]) from exc


def start(args: dict, *, caller: str, reason: str, source: str) -> dict:
    """`args`: the input of the contract, whose texts were checked already."""
    arms = args.get("arms")
    if not isinstance(arms, list) or len(arms) != 2 or not all(isinstance(a, dict) and "value" in a for a in arms) \
            or [a.get("arm") for a in arms] != ["A", "B"]:
        raise BuddyError("INVALID_INPUT", "arms must be the two sides A and B, each with a value.")
    platforms = args.get("platforms")
    if not isinstance(platforms, list) or not all(isinstance(p, str) for p in platforms):
        raise BuddyError("INVALID_INPUT", "platforms must be a list of names.")
    for name, low, high in (("seed", None, None), ("max_items", 2, 200)):
        value = args.get(name)
        if isinstance(value, bool) or not isinstance(value, int) or (low is not None and not low <= value <= high):
            raise BuddyError("INVALID_INPUT", f"{name} must be a whole number{f' from {low} to {high}' if high else ''}.")
    try:
        ends_at = datetime.fromisoformat(args.get("ends_at"))
    except (TypeError, ValueError) as exc:
        raise BuddyError("INVALID_INPUT", "ends_at must be an ISO date and time.") from exc
    if args.get("format") not in (None, *experiments.VIDEOS):
        raise BuddyError("INVALID_INPUT", f"format must be one of {', '.join(experiments.VIDEOS)}.")
    return _answer(lambda: experiments.start(
        id=args["experiment_id"], key=args["key"], arms={a["arm"]: a["value"] for a in arms}, design=args.get("design"),
        platforms=platforms, format=args.get("format"), seed=args["seed"], max_items=args["max_items"], ends_at=ends_at,
        reason=reason, source=source, caller=caller))


def stop(experiment_id: str, keep: str | None, *, caller: str, reason: str) -> dict:
    if keep not in (None, *experiments.ARMS):
        raise BuddyError("INVALID_INPUT", "keep must be A, B or null.")
    return _answer(lambda: experiments.stop(
        experiment_id, keep=keep, reason=reason, caller=caller,
        make=lambda key, value, source: outside_settings.apply(key, value, caller=caller, reason=reason, source=source)))
