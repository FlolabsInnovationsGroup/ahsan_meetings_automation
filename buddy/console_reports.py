"""The reports of the console: what was made, what goes out next, the videos, how good they are, and what
the AI cost. Counts and YouTube's own raw numbers only; nothing is worked out from YouTube's numbers here."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime, timedelta

import costs
from archive import db, ratings
from archive import keep as archive_keep
from costs import budget
from costs import db as cost_db
from publish import experiments, schedule

from . import names, stats
from .kit.console import Report
from .kit.result import chart, metric, table
from .usage import _purpose

DAYS = 28
KINDS = {"full": "Full video", "topic": "Topic video", "short": "Reel"}
PURPOSES = {"editing": "Editing the meetings", "reel": "Planning the reels", "critic": "The second opinion", "chat": "The chat",
            "translate": "Translations", "description": "Descriptions", "thumbnail": "Thumbnail cards", "chapters": "Chapters"}


def _s(n: int, one: str) -> str:
    return f"{n} {one}{'' if n == 1 else 's'}"


def _answer(title: str, sentence: str, days: int | None, cards: list[dict], enough: bool, note: str | None = None) -> dict:
    return {"title": title, "sentence": sentence, "period": f"the last {_s(days, 'day')}" if days else "from now on",
            "as_of": datetime.now(UTC).isoformat(timespec="seconds"), "cards": cards, "enough_data": enough, "note": note}


def _meetings(days: int) -> tuple[list[dict], int]:
    """(the meetings edited in that time that may be named or counted here, how many more are private)."""
    archive_keep.catch_up()
    since = db.stamp(datetime.now(UTC) - timedelta(days=days))
    with db.connect() as con:
        rows = db.rows(con, "SELECT * FROM meeting WHERE replaced_at IS NULL AND finished_at >= ? ORDER BY finished_at DESC", since)
    out = []
    for row in rows:
        reason = names.reason_of(row["topic"], row["meeting_id"], row["team_key"], row["title"])
        if not names.never(reason):
            out.append({**row, "name": names.called(row["title"], reason).strip('"'), "reason": reason})
    return out, len(rows) - len(out)


def _videos_of(rows: list[dict]) -> list[dict]:
    mine = {row["job_id"]: row for row in rows}
    with db.connect() as con:
        found = db.rows(con, "SELECT * FROM video")
    return [{**v, "meeting_row": mine[v["job_id"]]} for v in found if v["job_id"] in mine]


def _private(count: int) -> str | None:
    return f"{_s(count, 'private meeting')} not counted here." if count else None


def made(days: int | None, _platform: str | None) -> dict:
    days = days or DAYS
    rows, hidden = _meetings(days)
    count = Counter((v["job_id"], v["kind"]) for v in _videos_of(rows))
    total = {kind: sum(n for (_, k), n in count.items() if k == kind) for kind in KINDS}
    why = Counter(r["no_short_reason"] for r in rows if r["no_short_reason"])
    cards = [metric("Meetings edited", len(rows)), metric("Reels", total["short"]), metric("Topic videos", total["topic"]),
             table(["Meeting", "Day", "Reels", "Topic videos", "Why no reel"], [
                 [r["name"], r["date"] or r["finished_at"][:10], count[r["job_id"], "short"], count[r["job_id"], "topic"],
                  r["no_short_reason"] or ""] for r in rows])]
    if why:
        cards.append(table(["Why there was no reel", "Meetings"], [[text, n] for text, n in why.most_common()]))
    return _answer("What was made", f"{_s(len(rows), 'meeting')} edited, with {_s(total['short'], 'reel')} and "
                                    f"{_s(total['topic'], 'topic video')}.", days, cards, bool(rows), _private(hidden))


def upcoming(_days: int | None, _platform: str | None) -> dict:
    from ledger.uploads import get_ledger

    rows, hidden = [], 0
    for b in schedule.upcoming():
        u = get_ledger().get(b.key)
        name, reason = names.of_upload(u) if u is not None else (names.called(b.meeting, r := names.reason_of(b.meeting)), r)
        if names.never(reason):
            hidden += 1
            continue
        rows.append([schedule.team_time_text(b.at), KINDS.get(b.kind, b.kind), name.strip('"')])
    text = f"{_s(len(rows), 'video')} {'goes' if len(rows) == 1 else 'go'} public next, the first on {rows[0][0]}." if rows else \
        "No video is waiting to go public."
    return _answer("What goes out next", text, None, [table(["When", "What", "Title"], rows)] if rows else [], bool(rows), _private(hidden))


def videos(days: int | None, _platform: str | None) -> dict:
    days = days or DAYS
    found, _ = stats.list_video_stats(since=(datetime.now(UTC) - timedelta(days=days)).isoformat(), limit=500)
    views = sum(v["views"] for v in found)
    text = f"{_s(len(found), 'video')} went public and {'has' if len(found) == 1 else 'have'} {views:,} views together." if found else \
        "No video with a view count went public in this time."
    return _answer("The videos on YouTube", text, days, [
        metric("Videos", len(found)), metric("Views", views),
        table(["Title", "What", "Public since", "Views", "Likes", "Link"], [
            [v["title"], KINDS.get(v["kind"], v["kind"]), v["published_at"][:10], v["views"], v["likes"],
             f"https://youtu.be/{v['video_id']}"] for v in found])] if found else [], bool(found),
        "Views as YouTube gave them at the last daily look.")


def quality(days: int | None, _platform: str | None) -> dict:
    days = days or DAYS
    rows, hidden = _meetings(days)
    seen = [v for v in _videos_of(rows) if v["quality_state"]]
    state = Counter(v["quality_state"] for v in seen)
    noted = []
    for v in seen:
        if v["quality_state"] in ("warn", "hold"):
            notes = json.loads(v["quality_notes"] or "[]")
            row = v["meeting_row"]
            noted.append([names.called(v["title"] or row["name"], row["reason"]).strip('"'), KINDS.get(v["kind"], v["kind"]),
                          "waits for a person" if v["quality_state"] == "hold" else "posted with a note", "; ".join(map(str, notes))])
    rated = ratings.overview()
    cards = [metric("Checked", len(seen)), metric("Without a fault", state["pass"]), metric("With a note", state["warn"]),
             metric("Held for a person", state["hold"]), metric("Reels you called good", rated["good"]), metric("Reels you rated", rated["rated"])]
    if noted:
        cards.append(table(["Video", "What", "What happened", "What was found"], noted))
    return _answer("How good the videos are", f"{state['pass']} of {_s(len(seen), 'checked video')} had no fault." if seen else
                   "No video was checked in this time.", days, cards, bool(seen), _private(hidden))


def tests(_days: int | None, _platform: str | None) -> dict:
    """Which settings are tried with two values, and how many videos each side has. Who does better is
    judged by the program that started the test."""
    found = experiments.views()
    running = sum(t["running"] for t in found)
    text = f"{_s(running, 'test')} {'runs' if running == 1 else 'run'} now." if running else "No test runs now."
    return _answer("The tests of settings", text, None, [table(["What", "Videos", "Side A", "Side B", "State", "Until", "Started by"], [
        [t["what"], t["videos"], *(f"{s['value']} ({s['count']})" for s in t["sides"]), t["state"], t["until"], t["by"]]
        for t in found])] if found else [], bool(found))


def _limit(scope: dict) -> float | str:
    """A limit of $0 is one too: then nothing may be spent."""
    return "no limit" if scope["limit_usd"] is None else scope["limit_usd"]


def ai_cost(days: int | None, _platform: str | None) -> dict:
    days = days or DAYS
    found, money = costs.report(days), budget.status()
    jobs: Counter = Counter()
    for purpose, usd in _by_purpose(found["range"]["start"]):
        jobs[PURPOSES.get(purpose, purpose.capitalize())] += usd
    spent, per_meeting = found["totals"]["ai_usd"], found["meetings"]["avg_usd"]
    cards = [metric("Spent", spent, "$"), metric("For one meeting", per_meeting, "$"),
             metric("This month", money["monthly"]["spent_usd"], "$"), metric("Limit per month", _limit(money["monthly"]), "$"),
             table(["For what", "Dollars"], [[name, round(usd, 4)] for name, usd in jobs.most_common()]),
             chart("bar", "Day", "Dollars", {"AI cost": [(row["day"], row["usd"]) for row in found["per_day"]]})]
    note = f"No price is known for {', '.join(found['unpriced_models'])}, so its cost is missing." if found["unpriced_models"] else None
    return _answer("What the AI cost", f"The AI cost ${spent:.2f}" + (f", about ${per_meeting:.2f} a meeting." if per_meeting else "."), days,
                   cards, found["totals"]["calls"] > 0, note)


def _by_purpose(first_day: str) -> list[tuple[str, float]]:
    with cost_db.connect() as con:
        return [(_purpose(r["key"]), r["usd"]) for r in con.execute(
            "SELECT key, usd FROM events WHERE kind='ai' AND usd IS NOT NULL AND day >= ?", (first_day,))]


def spending(days: int) -> dict:
    """For the chat's question about costs: what for, and against which limits. Never whose meeting."""
    money, jobs = budget.status(), Counter()
    since = (datetime.fromisoformat(cost_db.local_day()) - timedelta(days=days - 1)).date().isoformat()
    for purpose, usd in _by_purpose(since):
        jobs[PURPOSES.get(purpose, purpose)] += usd
    chat = Counter({k: v for k, v in jobs.items() if k == PURPOSES["chat"]})
    now = [f"{name} ${money[scope]['spent_usd']:.2f}" + ("" if (limit := money[scope]["limit_usd"]) is None else f" of ${limit:.2f}")
           for name, scope in (("This month", "monthly"), ("today", "daily"))]
    return {"sentence": f"{', '.join(now)}. In the last {_s(days, 'day')} the AI cost ${sum(jobs.values()):.2f}.",
            "days": days, "dollars": round(sum(jobs.values()), 2), "for": {k: round(v, 3) for k, v in jobs.most_common()},
            "of_that_chat": round(sum(chat.values()), 3),
            "limits": {name: {"spent": money[scope]["spent_usd"], "limit": _limit(money[scope])}
                       for name, scope in (("today", "daily"), ("this month", "monthly"))}}


def reports() -> list[Report]:
    return [
        Report("made", "What was made", "The meetings that were edited, their reels, and why some have none.", made, ("days",)),
        Report("upcoming", "What goes out next", "The videos that wait for their time, soonest first.", upcoming),
        Report("videos", "The videos on YouTube", "The videos that went public, with their views.", videos, ("days",)),
        Report("quality", "How good the videos are", "What the checks found, and how you rated the reels.", quality, ("days",)),
        Report("ai_cost", "What the AI cost", "Dollars by day and by what they were for, against the limits.", ai_cost, ("days",)),
        Report("tests", "The tests of settings", "Settings that are tried with two values, with how many videos each side has.", tests),
    ]
