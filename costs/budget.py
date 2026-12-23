"""What the AI may cost, and what happens near a limit.

Three limits, all the owner's (publish/settings.py): one meeting, one day, one month
(the team's own clock). Each has a switch; switched off there is no limit. Nothing is
capped in code beside them.

Near a limit the extras stop first, in this order: the critic, the designed thumbnail
cards and translations, the long descriptions. At the daily or monthly limit no new
meeting starts and the page says why; a meeting that is being edited is always
finished. What was spent comes from the cost meter (costs/db.py), plus what the
running job has used and the meter does not know yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from core.logging import get_logger

from . import db

logger = get_logger(__name__)

# the first one stops first
EXTRAS = (("critic",), ("card", "translation"), ("description",))
EXTRA_LABELS = {"critic": "the second opinion on reels", "card": "designed thumbnail cards",
                "translation": "translations", "description": "long descriptions"}
SCOPES = ("meeting", "daily", "monthly")
_WORDS = {"meeting": "for one meeting", "daily": "for today", "monthly": "for this month"}
SETTING_LABELS = {"meeting": "AI limit per meeting", "daily": "AI limit per day", "monthly": "AI limit per month"}
# every limit in dollars there is, by the start of its two settings (<start>_on, <start>_usd); the chat has its own share
CAPS = {**{f"ai_{scope}_cap": label for scope, label in SETTING_LABELS.items()},
        "chat_daily_cap": "Chat: limit per day", "chat_monthly_cap": "Chat: limit per month"}
CAP_KEYS = frozenset(f"{cap}_{part}" for cap in CAPS for part in ("on", "usd"))


@dataclass
class Live:
    """What a running job has used so far (its job record is newer than the meter)."""

    job_id: str
    usage: dict
    model: str


def limits() -> dict[str, float | None]:
    """Dollars per scope, None = no limit."""
    from publish.settings import current

    cfg = current()
    return {s: getattr(cfg, f"ai_{s}_cap_usd") if getattr(cfg, f"ai_{s}_cap_on") else None for s in SCOPES}


def spent(job_id: str | None = None, live: Live | None = None) -> dict[str, float]:
    """Dollars spent per scope. A model without a price counts as nothing: status()
    names it."""
    day = db.local_day()
    with db.connect() as con:
        def total(where: str, *values) -> float:
            skip = f"ai:{live.job_id}" if live else ""
            return float(con.execute(f"SELECT COALESCE(SUM(usd), 0) FROM events WHERE kind='ai' AND key<>? AND {where}",
                                     (skip, *values)).fetchone()[0])

        running = 0.0
        if live is not None:
            used = live.usage or {}
            running = db.usd_for(
                db.load_prices(con), live.model, calls=int(used.get("calls") or 0),
                input_tokens=int(used.get("prompt_tokens") or 0), output_tokens=int(used.get("output_tokens") or 0),
                cache_read=int(used.get("cache_read_tokens") or 0),
                cache_write=int(used.get("cache_write_tokens") or 0)) or 0.0
        job_id = job_id or (live.job_id if live else None)
        return {"meeting": total("job_id=?", job_id) + running if job_id else 0.0,
                "daily": total("day=?", day) + running,
                "monthly": total("substr(day, 1, 7)=?", day[:7]) + running}


def _step(extra: str) -> int:
    return next(i for i, group in enumerate(EXTRAS) if extra in group)


def allows(extra: str, job_id: str | None = None, live: Live | None = None) -> bool:
    """Whether this extra may still be paid for. An error in the meter never stops one."""
    from publish.settings import current

    try:
        caps = limits()
        if all(cap is None for cap in caps.values()):
            return True
        near = current().ai_near_cap_pct / 100
        share = near + (1 - near) * _step(extra) / len(EXTRAS)  # 70%: the critic at 70, cards at 80, descriptions at 90
        used = spent(job_id, live)
        for scope, cap in caps.items():
            if cap is not None and used[scope] >= share * cap:
                logger.info("AI budget: no %s, $%.2f of the $%.2f %s is used", extra, used[scope], cap, _WORDS[scope])
                return False
    except Exception:
        logger.exception("AI budget: could not be checked")
    return True


def _next_start(scope: str) -> datetime:
    """When the day or month begins anew, on the team's clock."""
    today = date.fromisoformat(db.local_day())
    if scope == "daily":
        first = today + timedelta(days=1)
    else:
        first = (today.replace(day=1) + timedelta(days=32)).replace(day=1)
    return datetime.combine(first, time.min, db.local_zone())


def new_work() -> dict | None:
    """Why no new meeting may start now: {"text", "until" (ISO), "scope"}, or None."""
    try:
        caps, used = limits(), spent()
    except Exception:
        logger.exception("AI budget: could not be checked")
        return None
    for scope in ("monthly", "daily"):  # the longer wait first
        cap = caps[scope]
        if cap is not None and used[scope] >= cap:
            until = _next_start(scope)
            when = "midnight" if scope == "daily" else f"{until:%B} 1"
            return {"scope": scope, "until": until.isoformat(timespec="seconds"),
                    "text": f"The AI budget {_WORDS[scope]} is used up (${used[scope]:.2f} of ${cap:.2f}). New meetings wait "
                            f'until {when}, or until you raise "{SETTING_LABELS[scope]}" or switch it off (Publishing, '
                            "What the AI may cost)."}
    return None


def status() -> dict:
    """The limits beside what was spent, for the page: per scope {limit (None = no
    limit), spent, state: ok | near | reached | off}, the extras that are stopped now,
    the sentence to show, and the models whose cost is not known."""
    from publish.settings import current

    caps, used = limits(), spent()
    near = current().ai_near_cap_pct / 100
    rows = {}
    for scope in ("daily", "monthly"):
        cap = caps[scope]
        state = ("off" if cap is None else "reached" if used[scope] >= cap
                 else "near" if used[scope] >= near * cap else "ok")
        rows[scope] = {"label": SETTING_LABELS[scope], "limit_usd": cap, "spent_usd": round(used[scope], 4), "state": state}
    stopped = [EXTRA_LABELS[extra] for group in EXTRAS for extra in group if not allows(extra)]
    waiting = new_work()
    text = waiting["text"] if waiting else ""
    if not text and stopped:
        text = f"Close to the AI limit: {', '.join(stopped)} {'is' if stopped == [EXTRA_LABELS['critic']] else 'are'} left out until it starts anew."
    with db.connect() as con:
        unknown = [r["model"] or "(unknown model)" for r in con.execute(
            "SELECT DISTINCT model FROM events WHERE kind='ai' AND calls>0 AND usd IS NULL AND substr(day, 1, 7)=?",
            (db.local_day()[:7],))]
    return {**rows, "meeting": {"label": SETTING_LABELS["meeting"], "limit_usd": caps["meeting"]},
            "stopped": stopped, "waiting": bool(waiting), "until": waiting["until"] if waiting else None, "text": text,
            "not_counted": unknown}


def loosened(before, after) -> list[str]:
    """In plain words, which limits these new settings raise or switch off (a person
    has to say yes to that; lowering needs no yes)."""
    found = []
    for cap, name in CAPS.items():
        old = getattr(before, f"{cap}_usd") if getattr(before, f"{cap}_on") else None
        new = getattr(after, f"{cap}_usd") if getattr(after, f"{cap}_on") else None
        if old is not None and new is None:
            found.append(f"{name}: no limit any more (it was ${old:.2f})")
        elif old is not None and new > old:
            found.append(f"{name}: ${new:.2f} instead of ${old:.2f}")
    return found
