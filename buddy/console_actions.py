"""What a signed-in person can do to the Editor from the Command Center and the chat.

Each action has a preview, which checks the input and says in plain words what will happen (the
surprise first: "3 waiting meetings go public over the next 2 days"), and a run, which calls the
function the page's own button calls. When a yes is needed is decided by the kit from the risk:
1 makes things quieter or can be taken back, 2 makes something public, costs money or can't be taken
back, 3 is done only on the page.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Callable

from api import changes
from archive import ratings
from archive.rule import OK
from autopilot import never_post
from autopilot import notes as ai_notes
from autopilot.store import store as autopilot_store
from costs import db
from ledger import audit
from ledger.uploads import get_ledger
from publish import experiments, series
from publish import settings as publishing
from reels import fix
from transcribe import glossary

from . import names
from .errors import BuddyError
from .kit.console import Action, Done, Effect, Who

log = logging.getLogger("buddy.console")

TEXT = {"type": "string", "maxLength": 500}
NOTE = {"type": "string", "maxLength": 1500}
WAITS = ("waiting_recording", "waiting_transcript", "ready")


def _schema(*must: str, **fields: dict) -> dict:
    return {"type": "object", "properties": fields, "required": list(must)}


def _by(who: Who) -> audit.Who:
    from .console import by

    return by(who)


def _refused(exc: Exception) -> BuddyError:
    if isinstance(exc, KeyError):
        return BuddyError("NOT_FOUND", "The Editor does not follow that meeting any more.")
    return BuddyError("CONFLICT", str(exc)[:300])


def _do(work: Callable[[], object]) -> object:
    try:
        return work()
    except (KeyError, ValueError) as exc:
        raise _refused(exc) from None


def _undo(kind: str, key: str) -> tuple[str, dict] | None:
    """The way back for what was just written on the list "What changed"."""
    found = audit.entries()
    last = next((e for e in reversed(found) if (e.get("kind"), e.get("key")) == (kind, key)), None)
    if last is None or last["id"] not in changes.undoable(found) or only_page_undoes(last):
        return None
    return "undo_change", {"id": last["id"]}


def _is_never(row: series.Row) -> bool:
    return row.tier == "never" or series._never_post_hit(row) is not None


def only_page_undoes(entry: dict) -> bool:
    """Taking this back would post a team again that is never posted now. As with every change of such a team, that is
    done on the page, where its name can be read."""
    if entry["kind"] != "team" or not changes._louder_again(entry):
        return False
    row = series.lookup_key(entry["key"])
    return row is None or _is_never(row)


def _count(n: int, one: str, many: str = "") -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


# ------------------------------------------------------------------ the autopilot


def _starts() -> int:
    """The meetings that go on by themselves when nothing holds the autopilot back."""
    from autopilot.engine import _stopped_by_all

    return sum(not m.series_hold and (m.state in WAITS or (m.state == "needs_attention" and _stopped_by_all(m.error)))
               and not names.never(names.of_meeting(m)[1]) for m in autopilot_store.read().meetings.values())


def _go_public() -> str:
    """How the videos of the autopilot go up, as the end of a sentence."""
    cfg = publishing.current()
    if cfg.autopilot_privacy != "public":
        return f"and its videos go on YouTube as {cfg.autopilot_privacy}"
    if not cfg.scheduled:
        return "and its videos go public as soon as they are uploaded"
    wait = f", {cfg.review_hours:g} hours after the upload at the earliest" if cfg.review_hours else ""
    return f"and its videos go public by themselves{wait}"


def _pause_says(_a: dict, _who: Who) -> Effect:
    state = autopilot_store.read()
    if not state.enabled:
        raise BuddyError("CONFLICT", "The autopilot is switched off already.")
    if state.paused:
        return Effect("It is paused already. Nothing changes.", risk=1)
    waiting = _starts()
    return Effect("The Editor starts nothing new. What is being edited or uploaded now is finished."
                  + (f" {_count(waiting, 'meeting waits', 'meetings wait')} until it goes on." if waiting else ""), state="on")


def _pause(a: dict, who: Who) -> Done:
    if not autopilot_store.read().paused:
        changes.set_paused(True, _by(who), a.get("reason") or "")
    return Done("Paused.", undo=("resume", {}))


def _resume_says(_a: dict, _who: Who) -> Effect:
    state = autopilot_store.read()
    if not state.enabled:
        raise BuddyError("CONFLICT", 'The autopilot is switched off, not paused. "Switch the autopilot on" starts it.')
    if not state.paused:
        return Effect("It is running already. Nothing changes.", risk=1)
    n = _starts()
    if not n:
        return Effect(f"The Editor goes on. No meeting is waiting now; the next one is edited by itself, {_go_public()}.", state=n)
    return Effect(f"The Editor goes on: {_count(n, 'meeting starts', 'meetings start')}, one after the other. Each is edited, "
                  f"{_go_public()}.", state=n)


def _resume(_a: dict, who: Who) -> Done:
    changes.set_paused(False, _by(who))
    return Done("The Editor goes on.", undo=("pause", {}))


def _on_says(_a: dict, _who: Who) -> Effect:
    state = autopilot_store.read()
    if state.enabled:
        return Effect("The autopilot is on already. Nothing changes.", risk=1)
    from autopilot.emails import autopilot_emails

    count = len(autopilot_emails())
    return Effect(f"From now on every new meeting of {_count(count, 'Zoom account')} is edited by itself, {_go_public()}."
                  + (" It is paused as well, so it starts only when you let it go on." if state.paused else ""))


def _off_says(_a: dict, _who: Who) -> Effect:
    return Effect("New meetings are not edited any more. What is under way is finished. Meetings recorded while it is off are never "
                  "posted by themselves later.")


def _switch(on: bool) -> Callable[[dict, Who], Done]:
    def run(_a: dict, who: Who) -> Done:
        changes.set_enabled(on, _by(who))
        return Done(f"The autopilot is {'on' if on else 'off'}.", undo=("autopilot_off" if on else "autopilot_on", {}))

    return run


def _stop_says(_a: dict, _who: Who) -> Effect:
    from api import main as app

    n = len({*app.job_queue.pending_ids(), app.job_queue.running_job_id} - {None})
    return Effect(f"The autopilot is paused and {_count(n, 'job is', 'jobs are')} stopped. The work done on them so far is mostly lost and "
                  "is paid for again when they start anew. An upload that runs is finished.", state=n)


def _stop(_a: dict, who: Who) -> Done:
    from api import main as app

    found = app.stop_everything(_by(who))
    return Done(f"Stopped {_count(found['stopped'], 'job')} and paused the autopilot.")


# ------------------------------------------------------------------ meetings


def _meeting(a: dict):
    m = autopilot_store.read().meetings.get(a["meeting"])
    name, reason = names.of_meeting(m) if m is not None else ("", "")
    if m is None or names.never(reason):
        raise BuddyError("NOT_FOUND", "There is no such meeting on the Editor's list, or it is a private one.")
    return m, name


def _edit_cost() -> str:
    """What the AI cost for the last meetings, as "about $0.35"; "" when nothing is known."""
    with db.connect() as con:
        rows = [r[0] for r in con.execute("SELECT SUM(usd) FROM events WHERE kind='ai' AND job_id<>'' AND usd IS NOT NULL GROUP BY job_id "
                                          "ORDER BY MAX(id) DESC LIMIT 10")]
    return f"about ${sum(rows) / len(rows):.2f}" if rows else ""


def _retry_says(a: dict, _who: Who) -> Effect:
    m, name = _meeting(a)
    if m.state == "posted":
        raise BuddyError("CONFLICT", "This meeting is on YouTube already.")
    return Effect(f"The Editor tries {name} again now, {_go_public()}.", state=[m.state, m.updated_at])


def _post_says(a: dict, _who: Who) -> Effect:
    m, name = _meeting(a)
    if m.state not in ("needs_attention", "skipped") and not m.series_hold:
        raise BuddyError("CONFLICT", "This meeting is not held back.")
    return Effect(f"The Editor puts {name} on YouTube although it was held back. {_when(1)}", state=[m.state, m.updated_at])


def _retry(a: dict, who: Who) -> Done:
    _, name = _meeting(a)
    _do(lambda: changes.retry_meeting(a["meeting"], _by(who)))
    return Done(f"{name[:1].upper() + name[1:]} goes on now.")


def _again_says(a: dict, _who: Who) -> Effect:
    m, name = _meeting(a)
    cost = _edit_cost()
    return Effect(f"The videos made of {name} are thrown away and it is edited once more with the notes and settings of now"
                  + (f". The AI costs {cost} for that" if cost else "") + f". Then it goes on as usual, {_go_public()}.", state=[m.state, m.job_id])


def _again(a: dict, who: Who) -> Done:
    _, name = _meeting(a)
    _do(lambda: changes.edit_meeting_again(a["meeting"], _by(who)))
    return Done(f"{name[:1].upper() + name[1:]} is edited again as soon as the server is free.")


def _skip_says(a: dict, _who: Who) -> Effect:
    m, name = _meeting(a)
    return Effect(f"{name[:1].upper() + name[1:]} is not edited or posted. You can take that back.", state=m.state)


def _skip(a: dict, who: Who) -> Done:
    _, name = _meeting(a)
    _do(lambda: changes.skip_meeting(a["meeting"], _by(who)))
    return Done(f"Skipped {name}.", undo=_undo("skip", a["meeting"]))


# ------------------------------------------------------------------ teams


def _team(a: dict) -> series.Row:
    """By its key or its name. One that is never posted is not found here: that is changed on the page."""
    asked = " ".join(a["team"].split())
    row = series.lookup_key(asked) or next((r for r in series.rows() if r.label.casefold() == asked.casefold()), None)
    if row is None or _is_never(row):
        raise BuddyError("NOT_FOUND", "No team of that name can be changed here. A team that is never posted is changed only on the "
                                      "Editor's own page.")
    return row


def _named(row: series.Row) -> str:
    return f"the team {row.label}" if names.team(row.key) else "this new team"


def _when(meetings: int, private: str = "public") -> str:
    """When that many meetings go up: "They go public over the next 2 days"."""
    cfg = publishing.current()
    how = private if private != "public" else cfg.autopilot_privacy
    one = meetings == 1
    if how != "public":
        whose = "Its videos go" if one else "Their videos go"
        return f"{whose} up as {how}: only people with the link see them." if how == "unlisted" else f"{whose} up as private."
    if not cfg.scheduled:
        return "It goes public as soon as it is uploaded." if one else "They go public as soon as they are uploaded."
    days = math.ceil(meetings / max(1, cfg.full_per_day))
    after = f", {cfg.review_hours:g} hours after the upload at the earliest" if cfg.review_hours else ""
    if one:
        return f"It goes public in the next free slot{after}."
    return f"They go public {f'over the next {days} days' if days > 1 else 'within the next day'}{after}."


def _public_says(a: dict, _who: Who) -> Effect:
    row = _team(a)
    n = len(changes._held_of(row.key))
    if row.tier == "public" and not n:
        return Effect(f"The meetings of {_named(row)} go public already. Nothing changes.", risk=1)
    start = f"All meetings of {_named(row)} go on YouTube by themselves from now on."
    if not n:
        return Effect(start, state=[row.tier, 0])
    said = _when(n)
    if said.startswith("They go public"):
        return Effect(f"{start} {n} waiting meetings{said.removeprefix('They')}", state=[row.tier, n])
    return Effect(f"{start} {_count(n, 'meeting waits', 'meetings wait')} for this. {said}", state=[row.tier, n])


def _archive_says(a: dict, _who: Who) -> Effect:
    row = _team(a)
    n = len(changes._held_of(row.key))
    how = publishing.current().series_archive_privacy
    return Effect(f"The meetings of {_named(row)} go on YouTube as {how} from now on, so only people with the link see them."
                  + (f" {_count(n, 'meeting waits', 'meetings wait')} for this and {'goes' if n == 1 else 'go'} up that way." if n else ""),
                  state=[row.tier, n])


def _never_says(a: dict, _who: Who) -> Effect:
    row = _team(a)
    n = len(changes._held_of(row.key))
    back = (" Its videos that are public now are made private within the next minutes. It is allowed again only on the Editor's own page."
            if row.tier in ("public", "archive") else "")
    return Effect(f"No meeting of {_named(row)} is posted any more, and other programs get nothing of it."
                  + (f" {_count(n, 'waiting meeting is', 'waiting meetings are')} skipped." if n else "") + back, state=[row.tier, n])


def _set_team(tier: str) -> Callable[[dict, Who], Done]:
    def run(a: dict, who: Who) -> Done:
        row, name = _team(a), _named(_team(a))
        if tier == "never":
            _do(lambda: changes.never_team(row.key, _by(who)))
        else:
            _do(lambda: changes.save_team(row.key, {"tier": tier}, _by(who)))
        from autopilot import loop

        loop.wake()
        said = {"public": "goes on YouTube", "archive": "goes on YouTube unlisted", "never": "is never posted"}[tier]
        return Done(f"{name[:1].upper() + name[1:]} {said} from now on.", undo=_undo("team", row.key))

    return run


# ------------------------------------------------------------------ the never-post list


def _word_says(a: dict, _who: Who) -> Effect:
    word = " ".join(a["word"].split())
    if not word:
        raise BuddyError("INVALID_INPUT", "Say the word or the Zoom meeting ID.")
    listed = never_post.entries()
    if never_post._key(word) in {never_post._key(e) for e in listed}:
        return Effect("That is on the list already. Nothing changes.")
    waiting = sum(never_post.match(m.topic, m.meeting_id, [word]) is not None for m in autopilot_store.read().meetings.values()
                  if m.state not in ("posted", "skipped"))
    public = sum(never_post.match(u.topic or u.meeting, u.meeting_id, [word]) is not None for u in get_ledger().posted())
    return Effect("Meetings with that in their name are never posted from now on, and other programs get nothing of them."
                  + (f" {_count(waiting, 'meeting on the list is', 'meetings on the list are')} skipped." if waiting else "")
                  + (f" {_count(public, 'video on YouTube is', 'videos on YouTube are')} made private." if public else "")
                  + " It can be taken off the list only on the page.",
                  risk=2 if waiting or public else 1, state=[len(listed), waiting, public])


def _add_word(a: dict, who: Who) -> Done:
    word, listed = " ".join(a["word"].split()), never_post.entries()
    if never_post._key(word) not in {never_post._key(e) for e in listed}:
        _do(lambda: changes.set_never_post([*listed, word], _by(who)))
    return Done("It is on the never-post list.")


def _only_on_the_page(_a: dict, _who: Who) -> Effect:
    return Effect("This is done only on the Editor's own page.", risk=3)


# ------------------------------------------------------------------ notes, names and ratings


def _about(a: dict) -> tuple[str, str, str, str]:
    """(whose note, its key, what it is called, its text of now)."""
    scope = a["scope"]
    if scope == "general":
        now = ai_notes.general()
        return scope, "", "The general note for the AI", now["text"] if now["active"] else ""
    if scope == "team":
        if not a.get("team"):
            raise BuddyError("INVALID_INPUT", "Say which team.")
        row = _team({"team": a["team"]})
        return scope, row.key, f"The note for {_named(row)}", row.notes
    if not a.get("meeting"):
        raise BuddyError("INVALID_INPUT", "Say which meeting.")
    m, name = _meeting({"meeting": a["meeting"]})
    return scope, m.uuid, f"The note for {name}", m.notes


def _set_note(a: dict, text: str, who: Who) -> Done:
    scope, key, name, _ = _about(a)
    if scope == "general":
        _do(lambda: changes.set_general_note(text, a.get("days") or (100 if text else None), _by(who)))
    elif scope == "team":
        _do(lambda: changes.set_team_note(key, text, _by(who)))
    else:
        _do(lambda: changes.set_meeting_note(key, text, _by(who)))
    return Done(f"{name} is {'saved' if text else 'gone'}.", undo=_undo("note", f"{scope}:{key}"))


def _note_says(a: dict, _who: Who) -> Effect:
    scope, _, name, before = _about(a)
    text = " ".join(a["text"].split())
    if not text:
        raise BuddyError("INVALID_INPUT", "The note is empty.")
    for_days = f" for {_count(int(a.get('days') or 100), 'day')}" if scope == "general" else ""
    return Effect(f'{name} says{for_days}: "{text[:300]}". It steers how the AI edits from the next meeting on and is never shown in a '
                  "video." + (" It takes the place of the one that is there." if before else ""), state=before)


def _clear_says(a: dict, _who: Who) -> Effect:
    _, _, name, before = _about(a)
    return Effect(f"{name} is taken away." if before else f"{name} is empty already. Nothing changes.", state=before)


def _term_says(a: dict, _who: Who) -> Effect:
    return Effect(f'When a transcript says "{a["heard"]}", the Editor writes "{a["write"]}" from the next meeting on.')


def _term(a: dict, who: Who) -> Done:
    team = _team({"team": a["team"]}).key if a.get("team") else None
    _do(lambda: glossary.save(a["heard"], a["write"], team))
    changes.log(_by(who), "glossary", f'Names and terms: "{a["heard"]}" is written "{a["write"]}"', private=True)
    return Done(f'From now on it is written "{a["write"]}".')


def _reel_named(reel_id: str) -> str:
    try:
        row, meeting = fix._rows(reel_id)
    except fix.CantFix as exc:
        raise BuddyError("NOT_FOUND", str(exc)) from None
    reason = names.reason_of(meeting["topic"], meeting["meeting_id"], meeting["team_key"], meeting["title"])
    return f"the reel {names.called(row['title'], reason)}" if reason == "ok" else "a reel of a new team"


def _rate_says(a: dict, _who: Who) -> Effect:
    if a["rating"] == "bad" and a.get("reason") not in ratings.REASONS:
        raise BuddyError("INVALID_INPUT", f"Say why it is not good: {', '.join(ratings.REASONS.values())}.")
    word = {"good": "good", "bad": "not good"}.get(a["rating"])
    return Effect(f"You call {_reel_named(a['reel_id'])} {word}. The AI looks at your last ratings when it picks the next reels." if word
                  else f"Your rating of {_reel_named(a['reel_id'])} is taken back.")


def _rate(a: dict, who: Who) -> Done:
    rating = None if a["rating"] == "none" else a["rating"]
    _do(lambda: ratings.rate(a["reel_id"], rating, a.get("reason")))
    said = {"good": "Called a reel good", "bad": "Called a reel not good"}.get(rating, "Took the rating of a reel back")
    changes.log(_by(who), "rating", said, key=a["reel_id"], private=True)
    return Done("Noted.")


# ------------------------------------------------------------------ one reel again


def _wish(a: dict) -> fix.Wish:
    return fix.Wish(**{k: v for k, v in a.items() if k != "reel_id" and v is not None})


def _fix_plan(a: dict, who: Who) -> fix.Fix:
    """What would be made. Its sentences and its refusals quote the reel, so one of a team nobody decided about is
    changed only on the page."""
    try:
        _, meeting = fix._rows(a["reel_id"])
        if who.where != "page" and names.reason_of(meeting["topic"], meeting["meeting_id"], meeting["team_key"], meeting["title"]) != OK:
            raise BuddyError("ACCESS_DENIED", "Nobody has decided about this team yet. Change its reel on the Editor's own page.")
        return fix.plan(a["reel_id"], _wish(a))
    except fix.CantFix as exc:
        raise BuddyError("NOT_FOUND" if str(exc) == fix.NO_SUCH else "INVALID_INPUT", str(exc)[:300]) from None


def _fix_says(a: dict, who: Who) -> Effect:
    found = _fix_plan(a, who)
    return Effect(f"Only {_reel_named(a['reel_id'])} is made again, without asking the AI: {', '.join(found.changes)}. The old one stays until "
                  "the new one has passed the checks, then the new one takes its place for good."
                  + (" The Short that is on YouTube already stays as it is, because YouTube can't swap a video; other programs get the new "
                     "one." if found.on_youtube else ""), state=[found.on_youtube, list(found.changes)])


def _fix(a: dict, who: Who) -> Done:
    from api import main as app

    found = _fix_plan(a, who)
    fix_id = _do(lambda: app.start_reel_fix(found, _by(who)))
    return Done("Started. It takes a few minutes; how it ended stands under What happened."
                + (" The Short on YouTube stays as it is." if found.on_youtube else ""), job_id=fix_id)


# ------------------------------------------------------------------ YouTube


def _connected() -> None:
    from publish import youtube

    if not youtube.youtube_status().get("connected"):
        raise BuddyError("NOT_CONFIGURED", "No YouTube channel is connected. That is done on the page.")


def _in_background(name: str, work: Callable[[], object]) -> None:
    def run() -> None:
        try:
            work()
        except Exception:
            log.exception("%s failed", name)

    threading.Thread(target=run, name=name, daemon=True).start()


def _views_says(_a: dict, _who: Who) -> Effect:
    from api import main as app

    if refused := app.views_pull_refused():
        raise BuddyError("CONFLICT", refused[1])
    return Effect("The Editor reads the views of its videos from YouTube now instead of tonight.")


def _views(_a: dict, _who: Who) -> Done:
    from api import main as app

    _in_background("views-pull", app.pull_views)
    return Done("Started. The new numbers are there in a minute or two.")


def _channel_says(_a: dict, _who: Who) -> Effect:
    _connected()
    return Effect("The Editor looks through the channel now: whether a private meeting is public, and which videos it did not upload itself.")


def _channel(_a: dict, _who: Who) -> Done:
    from api import main as app

    _in_background("channel-check", app._run_channel_check)
    return Done("Started. What it finds stands on the page in a minute or two.")


# ------------------------------------------------------------------ tests of settings


def _test(a: dict) -> dict:
    """The test that is meant: by its id, by words of what it is about, or the only one that runs."""
    running = [t for t in experiments.views() if t["running"]]
    if not running:
        raise BuddyError("CONFLICT", "No test runs now.")
    words = (a.get("test") or "").casefold().split()
    found = [t for t in running if t["id"] == a.get("test")] or [
        t for t in running if all(w in f"{t['what']} {t['videos']} {' '.join(s['value'] for s in t['sides'])}".casefold() for w in words)]
    if len(found) != 1:
        raise BuddyError("INVALID_INPUT", "Say which test: " + "; ".join(f"{t['what']} ({t['videos']})" for t in found or running) + ".")
    return found[0]


def _test_says(a: dict, _who: Who) -> Effect:
    t = _test(a)
    done = sum(s["count"] for s in t["sides"])
    return Effect(f"The test of \"{t['what']}\" stops after {_count(done, 'video')}. New videos are made as the setting says; those of the "
                  "test stay as they are.", risk=1)


def _stop_test(a: dict, who: Who) -> Done:
    t = _test(a)
    _do(lambda: experiments.stop_by_person(t["id"], _by(who)))
    return Done(f"The test of \"{t['what']}\" is stopped.")


# ------------------------------------------------------------------ taking back


def _change(a: dict) -> dict:
    found = audit.entries()
    entry = next((e for e in found if e["id"] == a["id"]), None)
    if entry is None:
        raise BuddyError("NOT_FOUND", "There is no such change.")
    if entry["id"] not in changes.undoable(found):
        raise BuddyError("CONFLICT", "This can't be taken back any more.")
    return entry


def _back_says(a: dict, _who: Who) -> Effect:
    from .console import _said, page_url

    e = _change(a)
    if only_page_undoes(e):
        return Effect(f"This team is never posted now. That is taken back only on the Editor's own page: {page_url()}", risk=3)
    text, risk = _do(lambda: changes.undo_says(e["id"]))
    if e["kind"] == "setting":
        return Effect(f"{text}.", risk=risk, state=e["new"])
    if e["kind"] == "team":
        louder = risk > 1
        held = len(changes._held_of(e["key"])) + len(e["undo"].get("meetings") or {})
        return Effect(f"Taken back: {_said(e)}." + (f" Its meetings go on YouTube again. {_count(held, 'meeting waits', 'meetings wait')} "
                                                    "for that." if louder else ""), risk=risk, state=e["new"])
    if e["kind"] == "skip":
        return Effect(f"Taken back: {_said(e)}." + (f" It is edited again, {_go_public()}." if risk > 1 else ""), risk=risk)
    return Effect(f"Taken back: {_said(e)}.", risk=1)


def _back(a: dict, who: Who) -> Done:
    from api import main as app

    e = _change(a)
    said = _do(lambda: changes.undo(e["id"], _by(who)))
    if e["kind"] == "setting":
        app.after_settings({e["key"]: e["old"]})
    # its own words may name a team or a meeting
    return Done(said if e["kind"] == "setting" else "Taken back.")


# ------------------------------------------------------------------ all of them

MEETING = _schema("meeting", meeting=TEXT)
TEAM = _schema("team", team=TEXT)
SCOPE = {"type": "string", "enum": ["general", "team", "meeting"]}


def actions() -> list[Action]:
    return [
        Action("pause", "Pause", "Start nothing new. What is being edited or uploaded is finished.", _pause_says, _pause,
               ("stop for now", "hold"), _schema(reason=TEXT), risk=1, undoable=True),
        Action("resume", "Go on", "Let the autopilot go on after a pause.", _resume_says, _resume, ("continue", "unpause", "start again"),
               risk=2, undoable=True),
        Action("autopilot_on", "Switch the autopilot on", "Edit and post every new meeting by itself.", _on_says, _switch(True),
               ("start the autopilot",), risk=2, undoable=True),
        Action("autopilot_off", "Switch the autopilot off", "Edit no new meetings by itself.", _off_says, _switch(False), risk=1,
               undoable=True),
        Action("stop_all", "Stop everything", "Pause the autopilot and stop every job that runs or waits.", _stop_says, _stop,
               ("emergency stop", "cancel all jobs"), risk=2),
        Action("retry_meeting", "Try again", "Try a meeting that failed once more.", _retry_says, _retry, ("retry",), MEETING, "meeting", 2),
        Action("post_after_all", "Post it after all", "Put a meeting on YouTube that was held back for a person.", _post_says, _retry,
               ("let it through", "release"), MEETING, "meeting", 2),
        Action("skip_meeting", "Skip", "Do not edit or post this meeting.", _skip_says, _skip, ("leave it out", "do not post"), MEETING,
               "meeting", 1, True),
        Action("edit_again", "Edit it again", "Throw the videos of a meeting away and edit it once more. Not once it is on YouTube.",
               _again_says, _again, ("redo", "start over"), MEETING, "meeting", 2),
        Action("team_public", "Post this team", "The team's meetings go on YouTube by themselves.", _public_says, _set_team("public"),
               ("allow a team",), TEAM, "team", 2, True),
        Action("team_archive", "Post this team unlisted", "The team's meetings go on YouTube, only for people with the link.", _archive_says,
               _set_team("archive"), ("archive a team",), TEAM, "team", 1, True),
        Action("team_never", "Never post this team", "Nothing of this team goes out any more.", _never_says, _set_team("never"),
               ("block a team",), TEAM, "team", 1, True),
        Action("add_never_word", "Add to the never-post list", "A word in a meeting's name, or a Zoom meeting ID: such meetings are never "
               "posted.", _word_says, _add_word, ("never post", "keep private"), _schema("word", word=TEXT), risk=1),
        Action("remove_never_word", "Take off the never-post list", "Only on the Editor's own page.", _only_on_the_page,
               lambda a, who: Done(""), ("allow private meetings",), _schema(word=TEXT), risk=3),
        Action("add_note", "Leave a note for the AI", "What the AI should look for or leave out, for all meetings (days: how long, at most "
               "100), one team or one meeting.", _note_says, lambda a, who: _set_note(a, a["text"], who), ("instruction", "tell the AI"),
               _schema("scope", "text", scope=SCOPE, text=NOTE, team=TEXT, meeting=TEXT, days={"type": "integer", "minimum": 1, "maximum": 100}),
               risk=1, undoable=True),
        Action("clear_note", "Take a note for the AI away", "The general note, or that of a team or a meeting.", _clear_says,
               lambda a, who: _set_note(a, "", who), ("delete a note",), _schema("scope", scope=SCOPE, team=TEXT, meeting=TEXT), risk=1,
               undoable=True),
        Action("add_term", "Add a name or term", "How a word that the transcripts get wrong is written.", _term_says, _term,
               ("spelling", "glossary"), _schema("heard", "write", heard=TEXT, write=TEXT, team=TEXT), risk=1),
        Action("rate_reel", "Rate a reel", "Good or not good, and why not; the AI learns from it which moments to pick.",
               _rate_says, _rate, ("good reel", "bad reel"),
               _schema("reel_id", "rating", reel_id=TEXT, rating={"type": "string", "enum": ["good", "bad", "none"]},
                       reason={"type": "string", "enum": list(ratings.REASONS)}), "reel", 1),
        Action("fix_reel", "Change one reel", "Make one reel again with another hook (the words on the first frame), last line (takeaway), "
               "title, first or last sentence (their numbers), without drawings, or in another look. Only what is given changes.",
               _fix_says, _fix, ("correct a reel", "new hook", "shorten a reel"), _schema(
                   "reel_id", reel_id=TEXT, hook=TEXT, takeaway=TEXT, title=TEXT,
                   start_sentence={"type": "integer", "minimum": 1}, end_sentence={"type": "integer", "minimum": 1},
                   drawings={"type": "string", "enum": list(fix.DRAWINGS)}, look={"type": "string", "enum": list(fix.LOOKS)}),
               "reel", 2, job=True),
        Action("pull_views", "Read the views now", "Fetch the numbers of the videos from YouTube.", _views_says, _views, ("refresh numbers",),
               risk=1),
        Action("check_channel", "Check the channel", "Look whether a private meeting is public on YouTube.", _channel_says, _channel,
               ("scan the channel",), risk=1),
        Action("stop_test", "Stop a test", "End a running test of a setting (words of what it is about, or nothing when only one runs).",
               _test_says, _stop_test, ("end the experiment", "stop testing"), _schema(test=TEXT), risk=1),
        Action("undo_change", "Take a change back", "Put back what one line of What happened changed.", _back_says, _back, ("undo", "revert"),
               _schema("id", id=TEXT), risk=2),
    ]
