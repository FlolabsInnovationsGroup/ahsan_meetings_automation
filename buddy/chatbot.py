"""The chat: the shared kit's loop (buddy/kit/chat.py) over the Editor's own console. The page and the
`chat` tool for the Command Center both use it.

What may be changed, and what needs a yes, is said by the console and decided by the kit. Here is only
what the Editor adds: the model it asks, four tools that read what the console does not show, and what
is special about it. Its answers are kept in state/chat.json for `chat_keep_days`.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from archive import db
from archive.rule import OK
from autopilot import notes as ai_notes
from autopilot.store import store as autopilot_store
from core.registry import SETTINGS
from ledger import files
from publish import series
from publish import settings as publishing
from reels import fix

from . import console, console_reports, names
from .chat_model import ChatModel
from .errors import BuddyError
from .kit.chat import Chat, ChatConfig
from .kit.chat_tools import ExtraTool, LocalBackend, Member
from .kit.filestore import FileChatStore, FileRepeats

NAME = "the Editor"
SUMMARY = ("Turns the company's Zoom meetings into videos and reels, puts them on YouTube, and decides what stays private: the autopilot, "
           "teams, notes for the AI, the look of the videos, costs.")
ABOUT = """What is special here:
- Meetings on the never-post list are private. You are never told their names, only how many there are. Say so when somebody asks for one.
- find_meetings and find_reels give the ids that actions need. Everything about one meeting starts there.
- To change one reel: read_reel first. It shows its words with numbered sentences. A hook, last line or title may hold no number and \
no name that nobody says in the reel. Then fix_reel with only what is to change.
- A meeting that is on YouTube cannot be edited again, and a video there cannot be swapped."""
MOST = 20


def _config() -> ChatConfig:
    cfg = publishing.current()
    return ChatConfig(
        enabled=cfg.chat_enabled, daily_cap_usd=cfg.chat_daily_cap_usd if cfg.chat_daily_cap_on else None,
        monthly_cap_usd=cfg.chat_monthly_cap_usd if cfg.chat_monthly_cap_on else None, max_rounds=cfg.chat_max_rounds,
        max_output_tokens=cfg.chat_max_output_tokens, history_turns=cfg.chat_history_turns,
        max_changes_message=cfg.chat_max_changes_message, max_changes_hour=cfg.chat_max_changes_hour,
        confirm_minutes=cfg.chat_confirm_minutes)


# ------------------------------------------------------------------ reading what the console does not show


def _fits(words: str, *texts) -> bool:
    text = " ".join(str(t or "") for t in texts).casefold()
    return all(w in text for w in words.casefold().split())


def _some(name: str, rows: list[dict], hidden: int = 0) -> dict:
    out = {name: rows[:MOST]}
    if len(rows) > MOST:
        out["more"] = f"{len(rows) - MOST} more: use other words"
    if hidden:
        out["private"] = f"{hidden} more are private or of a new team nobody decided about; their names are not shown"
    return out


def _find_meetings(a: dict, _person: str) -> dict:
    state, rows, hidden = autopilot_store.read(), [], 0
    for m in sorted(state.meetings.values(), key=lambda m: m.start_time or "", reverse=True):
        _, reason = names.of_meeting(m)
        if reason != OK:
            hidden += 1
        elif _fits(a.get("words") or "", m.topic, m.start_time, m.state.replace("_", " ")):
            row = {"meeting": m.uuid, "name": m.topic, "day": (m.start_time or "")[:10], "state": m.state.replace("_", " ")}
            rows.append(row | ({"why": (m.error or "").split("\n")[0]} if m.error and m.state != "posted" else {}))
    return _some("meetings", rows, hidden)


def _find_reels(a: dict, _person: str) -> dict:
    with db.connect() as con:
        found = db.rows(con, "SELECT reel.reel_id, reel.title, reel.hook, reel.duration_s, reel.rating, reel.created_at, meeting.title AS "
                             "meeting, meeting.topic, meeting.meeting_id, meeting.team_key, meeting.files_gone_at, video.url FROM reel JOIN "
                             "meeting ON meeting.job_id=reel.job_id LEFT JOIN video ON video.job_id=reel.job_id AND video.kind='short' AND "
                             "video.idx=reel.idx WHERE reel.withdrawn_at IS NULL ORDER BY reel.created_at DESC")
    rows, hidden = [], 0
    for r in found:
        if names.reason_of(r["topic"], r["meeting_id"], r["team_key"], r["meeting"]) != OK:
            hidden += 1
        elif _fits(a.get("words") or "", r["title"], r["hook"], r["meeting"], r["created_at"]):
            row = {"reel_id": r["reel_id"], "title": r["title"], "hook": r["hook"], "meeting": r["meeting"], "made": (r["created_at"] or "")[:10],
                   "seconds": round(r["duration_s"] or 0), "rating": r["rating"], "on_youtube": bool(r["url"]) or None,
                   "can_be_changed": False if r["files_gone_at"] else None}
            rows.append({k: v for k, v in row.items() if v is not None})
    return _some("reels", rows, hidden)


def _read_reel(a: dict, _person: str) -> dict:
    row, meeting = fix._rows(a["reel_id"])
    if names.reason_of(meeting["topic"], meeting["meeting_id"], meeting["team_key"], meeting["title"]) != OK:
        raise BuddyError("ACCESS_DENIED", "Nobody has decided about this team yet, so its words are not read here.")
    out = fix.read(row["reel_id"])
    kept = [s["n"] for s in out["sentences"] if s["in_reel"]]
    lines = [f"{s['n']}{'*' if s['in_reel'] else ''} {s['text']}" for s in out["sentences"]
             if not kept or kept[0] - 4 <= s["n"] <= kept[-1] + 4]
    out.pop("looks")  # fix_reel names them already
    return {**out, "sentences": "\n".join(lines), "how_to_read": "number, * when it is in the reel, the words"}


def _teams_and_notes(a: dict, _person: str) -> dict:
    rows, hidden, general = [], 0, ai_notes.general()
    for row in sorted(series.rows(), key=lambda r: r.label.lower()):
        if names.team(row.key) is None:
            hidden += 1
        elif _fits(a.get("words") or "", row.label, row.tier):
            rows.append({"team": row.key, "name": row.label, "goes_on_youtube": {"public": "yes", "archive": "unlisted"}[row.tier]}
                        | ({"note": row.notes} if row.notes else {}))
    out = _some("teams", rows, hidden)
    if general["active"]:
        out["general_note"] = {"text": general["text"], "until": (general["until"] or "")[:10]}
    if others := ai_notes.buddy_list():
        out["notes_of_other_programs"] = [{"from": n["source"], "text": n["text"][:200]} for n in others[:5]]
    return out


def _asked(run):
    """The reasons of reels/fix.py are for a person, so they are the answer."""
    def work(a: dict, person: str) -> dict:
        try:
            return run(a, person)
        except fix.CantFix as exc:
            raise BuddyError("INVALID_INPUT", str(exc)[:300]) from None

    return work


def _tools() -> list[ExtraTool]:
    words = {"type": "object", "properties": {"words": {"type": "string", "maxLength": 200}}, "required": []}
    return [
        ExtraTool("find_meetings", "Meetings the autopilot follows, newest first, with their id and state. words: of the name, day or state.",
                  _find_meetings, words),
        ExtraTool("find_reels", "Reels, newest first, with their id. words: of the title, hook, meeting or day.", _find_reels, words),
        ExtraTool("read_reel", "One reel: its hook, last line and numbered sentences, with a few before and after it.", _asked(_read_reel),
                  {"type": "object", "properties": {"reel_id": {"type": "string", "maxLength": 200}}, "required": ["reel_id"]}),
        ExtraTool("teams_and_notes", "The teams that are posted, and the notes for the AI. words: of a team's name.", _teams_and_notes, words),
    ]


# ------------------------------------------------------------------ the chat of this server


class _Kept:
    def __init__(self, folder: Path) -> None:
        self.store = FileChatStore(folder / "chat.json")
        self.repeats = FileRepeats(folder / "chat_repeats.json")
        member = Member("video-editing", "Editor", SUMMARY, console.page_url(), ("editor", "video editing"))
        self.chat = Chat(LocalBackend([(member, console.console())], console_reports.spending), ChatModel(), self.store, config=_config, name=NAME,
                         about=ABOUT, extra_tools=_tools(), clock=lambda: datetime.now(publishing.team_zone()), known_names=lambda: list(SETTINGS))


_made: dict[Path, _Kept] = {}
_lock = threading.Lock()


def _kept() -> _Kept:
    folder = files.state_dir().resolve()
    with _lock:
        if folder not in _made:
            folder.mkdir(parents=True, exist_ok=True)
            _made.clear()
            _made[folder] = _Kept(folder)
        return _made[folder]


def chat() -> Chat:
    return _kept().chat


def tool(given: dict, claims: dict, conversation: dict | None, request_id: str) -> dict:
    """The `chat` tool: the envelope. The same request twice gets the first answer and is paid for once."""
    kept = _kept()
    caller = str(claims.get("sub") or "")
    before, claim = kept.repeats.begin(caller=caller, tool="chat", request_id=request_id, input=[given, conversation])
    if claim is None:
        return before or {}
    try:
        answer = kept.chat.tool(given, claims, conversation, request_id)
    except BaseException:
        kept.repeats.release(claim)
        raise
    kept.repeats.finish(claim, answer)
    return answer


def history(person: str, conversation: str) -> dict:
    """What the page shows when it is opened again: the messages, and the questions that still wait."""
    kept = _kept()
    return {"messages": [{"role": m.role, "text": m.text, "note": m.note} for m in kept.store.last_messages(conversation, person, 50)],
            "cards": kept.chat.cards(person=person, chat=conversation)}


def forget_old(now: datetime | None = None) -> None:
    """Once a day: messages older than the owner keeps them."""
    _kept().store.forget((now or datetime.now(UTC)) - timedelta(days=publishing.current().chat_keep_days))
