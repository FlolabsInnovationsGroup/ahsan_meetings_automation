"""The console of the Editor: the eight tools with which a signed-in person sees and changes it, in the
Command Center and in the chat. The shared kit (buddy/kit/console.py) decides what may run and when a
yes is needed; here is what there is: the settings, how things stand, what waits, and what happened.
The actions are in console_actions.py, the reports in console_reports.py.

Everything is built on the functions the page's own routes call, so the rules and the list "What
changed" are the same everywhere. No answer names a meeting that must never be posted (names.py).
"""

from __future__ import annotations

import hashlib
import re
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from api import changes, health
from archive import db
from archive.rule import OK
from autopilot.store import store as autopilot_store
from core.config import get_settings
from core.registry import SETTINGS, risk_of, say_change
from costs import budget
from ledger import audit, files
from ledger.uploads import get_ledger
from publish import pullback, series
from publish import settings as publishing

from . import console_actions, console_reports, names
from .errors import BuddyError
from .kit import values
from .kit.console import Asked, Change, Console, Effect, Settings, Who
from .kit.filestore import FileRepeats, FileReplay
from .kit.values import SettingView

ON_THE_PAGE = "Its words are shown only on the Editor's own page."
WHERE = {"console": "hub", "chat": "chat", "page": "page"}


def page_url() -> str:
    return f"{get_settings().public_base_url.rstrip('/')}/app"


def by(who: Who) -> audit.Who:
    """The kit's person as the list "What changed" writes one down."""
    return audit.Who(who.name, WHERE.get(who.where, "hub"))


# ------------------------------------------------------------------ settings


def _view(row: dict) -> SettingView:
    hidden = row["hidden"]
    changed = {**row["changed"], "old": None if hidden else row["changed"]["old"]} if row["changed"] else None
    choices = row["choices"] or row["suggested"]
    return SettingView(
        key=row["key"], label=row["label"], help=f"{row['help']} {ON_THE_PAGE}" if hidden else row["help"], group=row["group"],
        type=row["type"], value=None if hidden else row["value"], default=None if hidden else row["default"],
        choices=tuple((c["value"], c["label"]) for c in choices) if choices else None, min=row["min"], max=row["max"],
        unit=None if row["unit"] == "of 1" else row["unit"], advanced=row["advanced"], aliases=tuple(row["aliases"]),
        risk=row["risk"], testable=row["testable"], changed=changed, owner_choice=row["owner_choice"], chosen=row["chosen"],
        quieter=row["quieter"])


def _reason(exc: ValueError) -> str:
    """The sentence without the setting's name, which the console says itself."""
    return getattr(exc, "why", str(exc)).rstrip(".")


def _clean(view: SettingView, value):
    if view.type in ("bool", "choice", "int", "float") and value is not None:
        # suggested numbers are only an offer: any number in the range is good
        loose = SettingView(**{**view.__dict__, "choices": None}) if view.type in ("int", "float") else view
        value = values.clean(loose, value)
    if value is None:
        raise ValueError("it cannot be empty")
    try:
        found = getattr(publishing.checked({view.key: value}), view.key)
    except ValueError as exc:
        raise ValueError(_reason(exc)) from None
    return list(found) if isinstance(found, tuple) else found


def _surprise(key: str, old, new) -> str:
    """What else happens, when the values alone don't say it."""
    if key == "series_mode" and new == "allow_all":
        held = sum(m.series_hold for m in autopilot_store.read().meetings.values())
        return ("Meetings of a team nobody decided about then go on YouTube without asking"
                + (f"; {held} of them wait now." if held else "."))
    if key == "scheduled" and new is False:
        return "Every video then goes public as soon as it is uploaded."
    if key == "autopilot_privacy" and new == "public":
        return "What the autopilot uploads from now on can be seen by everybody."
    if key == "job_retention_hours" and new and (not old or new < old):
        return "Finished meetings that are older than that are deleted from the server at once."
    if key == "pull_back_days" and new == 0:
        return "There is then no limit to how far back videos of never-post meetings are made private."
    return ""


def _effect(change: Change) -> Effect:
    key, s = change.view.key, SETTINGS[change.view.key]
    before, after = publishing.current(), publishing.checked({key: change.stored})
    looser = budget.loosened(before, after)
    risk = (2 if looser else 1) if key in budget.CAP_KEYS else risk_of(s, getattr(before, key), getattr(after, key))
    warning = publishing.capacity_warning(after)
    more = [_surprise(key, change.old, change.new), warning if warning != publishing.capacity_warning(before) else ""]
    return Effect(" ".join(filter(None, [f"{(looser or [say_change(s, change.old, change.new)])[0]}.", *more])), risk=risk)


def _save(change: Change, who: Who) -> datetime:
    from api import main as app

    key = change.view.key
    try:
        publishing.save({key: change.stored}, by(who), expected={key: change.old}, reason=who.reason or "")
    except publishing.Stale as exc:
        raise BuddyError("CONFLICT", str(exc)[:300]) from exc
    except ValueError as exc:
        raise BuddyError("INVALID_INPUT", str(exc)[:300]) from exc
    app.after_settings({key: change.stored})
    return datetime.now(UTC) + timedelta(days=publishing.current().audit_keep_days)


def settings() -> Settings:
    return Settings(views=lambda: [_view(row) for row in publishing.views()], save=_save, clean=_clean, effect=_effect)


# ------------------------------------------------------------------ how things stand


def _id(text: str) -> str:
    """The same for the same warning, also when a number in it moved on."""
    return hashlib.sha256(re.sub(r"\d+", "", text).encode()).hexdigest()[:16]


# where a person puts it right, for each kind of api/main.py _open_problems()
_WHERE_TO_LOOK = {
    "ai_budget": 'Raise a limit in the settings under "What the AI may cost", or wait until it starts anew.',
    "no_zoom_accounts": 'Add them under "From Zoom" on the Editor\'s page.',
    "refused_events": 'Look under "The server" on the Editor\'s page.',
    "waiting_events": "Look whether the Command Center runs; the Editor keeps trying. Restart the Editor if it goes on.",
    "unreadable_meetings": 'Look under "The server" on the Editor\'s page.',
}


def _warning(severity: str, text: str, fix: str) -> dict:
    return {"id": _id(text), "severity": severity, "text": text, "fix_text": fix, "link": page_url()}


def _warnings() -> list[dict]:
    from api import main as app
    from autopilot import carry_over

    found = []
    if carry_over.waiting():
        found.append(_warning("urgent", "The list of meetings that must never be posted may not be complete, so nothing is posted.",
                              'Look at the list on the page and press "The list is complete".'))
    for problem in app._open_problems():
        if problem["kind"] == "must_be_private":  # its text names the meeting
            continue
        if problem["kind"] != "not_carried_over":
            found.append(_warning("warning", problem["text"], _WHERE_TO_LOOK.get(problem["kind"], "Open the Editor's page.")))
    if count := len(pullback.open_problems()):
        found.append(_warning("urgent", f"{count} video{'s' if count != 1 else ''} of private meetings could not be made private yet.",
                              "Look at them in YouTube Studio, then let the channel be checked again."))
    for line in health.lines():
        if not line["ok"]:
            urgent = "YouTube" in line["text"] or "stuck" in line["text"]
            found.append(_warning("urgent" if urgent else "warning", line["text"], 'Look under "The server" on the Editor\'s page.'))
    money = budget.status()
    if money["text"] and not money["waiting"]:  # when it is used up it stands among the open problems
        found.append(_warning("info", money["text"], 'The limits are in the settings under "What the AI may cost".'))
    if text := publishing.capacity_warning():
        found.append(_warning("info", text, "Change it in the settings."))
    order = ("urgent", "warning", "info")
    return sorted({w["id"]: w for w in found}.values(), key=lambda w: order.index(w["severity"]))[:50]


STAGES = {"downloading": "downloading the recording", "waiting_transcript": "waiting for the transcript",
          "transcribing": "writing down what is said", "deciding": "choosing what to keep", "building_edl": "choosing what to keep"}


def _busy_with() -> str | None:
    from api import main as app

    running, _ = app.job_queue.glance()
    job = app._safe_get_job(running) if running else None
    if job is not None:
        name = names.of_job(job)[0]
        if job.status in app.TERMINAL_STATUSES:
            return f"Making one reel of {name} again."
        return f"Editing {name}: {STAGES.get(job.status.value, 'making the videos')}."
    posting = [m for m in autopilot_store.read().meetings.values() if m.state == "posting"]
    return f"Putting {names.of_meeting(posting[0])[0]} on YouTube." if posting else None


def _last_done() -> dict | None:
    done = [m for m in autopilot_store.finished() if m.state == "posted" and m.posted_at and not names.never(names.of_meeting(m)[1])]
    if not done:
        return None
    last = max(done, key=lambda m: m.posted_at)
    return {"at": _time(last.posted_at), "text": f"Put {names.of_meeting(last)[0]} on YouTube."}


def _paused() -> dict | None:
    entry = next((e for e in reversed(audit.entries()) if e.get("kind") in ("autopilot", "job") and "paused" in (e.get("text") or "")), None)
    if entry is None:
        return None
    return {"by": entry.get("by") or audit.by(entry), "at": _time(entry["at"]),
            "reason": entry.get("reason") or ("Stop everything" if entry["kind"] == "job" else "")}


def _time(raw) -> str | None:
    found = db.when(raw)
    return datetime.fromisoformat(found).isoformat() if found else None


def private_count() -> int:
    """Meetings that must never be posted, among those the autopilot has on its list: only how many."""
    return sum(names.never(names.of_meeting(m)[1]) for m in autopilot_store.read().meetings.values())


def overview() -> dict:
    from core.version import PIPELINE_VERSION
    from ingest import zoom
    from publish import youtube

    from .registration import load_manifest

    state, warnings = autopilot_store.read(), _warnings()
    waiting = sum(m.state in ("ready", "waiting_recording", "waiting_transcript") for m in state.meetings.values())
    if not state.enabled:
        kind, text = "off", "The autopilot is switched off: new meetings are not edited by themselves."
    elif state.paused:
        kind, text = "paused", "Paused. Nothing new is started; what is being edited or uploaded is finished."
    elif any(w["severity"] == "urgent" for w in warnings):
        kind, text = "problem", "Something needs you before everything can go on."
    else:
        kind = "running"
        text = f"Working normally. {waiting} meeting{'s' if waiting != 1 else ''} wait{'' if waiting != 1 else 's'} to be edited."
    money, tube = budget.status(), youtube.youtube_status()
    lost = youtube.link_state() == "lost"
    return {
        "state": kind, "state_text": text, "busy_with": _busy_with(), "last_done": _last_done(),
        "paused": _paused() if kind == "paused" else None, "warnings": warnings,
        "cost": {"month_usd": money["monthly"]["spent_usd"], "day_usd": money["daily"]["spent_usd"],
                 "limit_usd": money["monthly"]["limit_usd"], "day_limit_usd": money["daily"]["limit_usd"]},
        "connections": [
            {"platform": "youtube", "connected": tube["connected"] and not lost, "account_name": tube["channel_title"],
             "expires_at": None, "needs_person": lost or not tube["connected"], "link": page_url()},
            {"platform": "zoom", "connected": zoom.is_configured(), "account_name": None, "expires_at": None,
             "needs_person": not zoom.is_configured(), "link": page_url()}],
        "private_count": private_count(), "page_url": page_url(),
        "version": f"{load_manifest()['version']} ({PIPELINE_VERSION})"}


def next_out() -> dict | None:
    """The next video that goes public by itself, for the strip on our own page: {at, text}."""
    from publish import schedule

    for booking in schedule.upcoming():
        found = get_ledger().get(booking.key)
        name, reason = names.of_upload(found) if found is not None else (names.called(booking.meeting, names.reason_of(booking.meeting)), "")
        if not names.never(reason) and name != names.PRIVATE:
            return {"at": booking.at.astimezone(UTC).isoformat(), "text": f"{name}, {schedule.team_time_text(booking.at)}"}
    return None


# ------------------------------------------------------------------ what waits for a person


def _choice(label: str, action: str, style: str = "plain", **given) -> dict:
    return {"label": label, "action": action, "input": given, "style": style}


def _why(m) -> str:
    """The short reason and what to do, without the line that holds the meeting's name, number and account."""
    lines = [line for line in (m.error or "").splitlines() if line and not line.startswith("Meeting: ")]
    return " ".join(lines) or "The autopilot needs a decision."


def _reel_preview(job_id: str | None) -> dict:
    """The first reel of the meeting, to look at in the inbox."""
    if job_id:
        with db.connect() as con:
            found = db.rows(con, "SELECT reel_id FROM reel WHERE job_id=? AND withdrawn_at IS NULL ORDER BY idx", job_id)
        for row in found:
            if preview_file(row["reel_id"]) is not None:
                return {"type": "video", "video_url": f"{page_url().removesuffix('/app')}/preview/reel/{row['reel_id']}"}
    return {"type": "none"}


def preview_file(reel_id: str) -> Path | None:
    """The file of a reel for a person to look at; None when there is none, or it must not leave the page."""
    from reels import shelf

    with db.connect() as con:
        row = db.get(con, "reel", reel_id)
        meeting = db.get(con, "meeting", row["job_id"]) if row else None
    if row is None or meeting is None or names.never(
            names.reason_of(meeting["topic"], meeting["meeting_id"], meeting["team_key"], meeting["title"])):
        return None
    beside = get_settings().jobs_dir / row["job_id"] / "shorts" / f"short_{row['idx']:02d}.mp4"
    return shelf.path_of(row) or (beside if beside.is_file() else None)


def _item(kind: str, about: str, title: str, why: str, otherwise: str, choices: list[dict], *, private: bool = False,
          version: str = "", deadline: str | None = None, preview: dict | None = None, platform: str | None = None) -> dict:
    return {"id": f"{kind}:{about}", "kind": kind, "group_key": kind, "title": title, "why": why, "if_nothing_text": otherwise,
            "deadline": deadline, "platform": platform, "risk": 2, "private_title": private,
            "preview": preview or {"type": "none"}, "version": version or _id(why), "choices": choices}


def _teams_to_decide(meetings: list) -> list[dict]:
    held: dict[str, list] = {}
    for m in meetings:
        row = series.lookup(m.topic) if series.series_key(m.topic) else series.lookup_key(m.series_key or "")
        held.setdefault(row.key if row else "", []).append(m)
    out = []
    for key, found in held.items():
        if key:
            count = len(found)
            out.append(_item(
                "team_undecided", key, series.lookup_key(key).label,
                f"{count} meeting{'s' if count != 1 else ''} of this team wait{'s' if count == 1 else ''}. Nobody has said yet whether its "
                "videos may go on YouTube.",
                "They keep waiting. Nothing of them is posted.",
                [_choice("Public", "team_public", "good", team=key), _choice("Archive (unlisted)", "team_archive", team=key),
                 _choice("Never post it", "team_never", team=key)],
                private=True, version=_id(",".join(sorted(m.uuid for m in found)))))
            continue
        out += [_item("team_undecided", m.uuid, m.topic or "A meeting without a name",
                      "Its name says no team, so nobody could decide whether it may go on YouTube.",
                      "It keeps waiting. Nothing of it is posted.",
                      [_choice("Post this one", "post_after_all", "good", meeting=m.uuid), _choice("Skip", "skip_meeting", meeting=m.uuid)],
                      private=True, version=m.updated_at) for m in found]
    return out


def inbox() -> list[dict]:
    """What waits for a person, the most pressing first. A meeting that must never be posted is not in it."""
    keep_for = timedelta(days=publishing.current().held_keep_days)
    out = []
    for p in pullback.open_problems():
        cut = p["video_id"] is None  # an upload that was cut off: it may have become a video
        ref = hashlib.sha256(str(p.get("key")).encode()).hexdigest()[:16] if cut else p["video_id"]
        out.append(_item("pull_back_failed", ref, "A cut-off upload that must be private may be on the channel" if cut
                         else "A video that must be private is still on the channel",
                         "It belongs to a meeting that must never be posted, and " + (
                             "YouTube could not tell the Editor yet whether it arrived." if cut
                             else "YouTube did not let the Editor make it private yet."),
                         "The Editor keeps trying. Make it private in YouTube Studio to be sure.",
                         [_choice("Check the channel again", "check_channel", "main")], platform="youtube",
                         version=str(p.get("since") or "")))
    undecided = []
    for m in sorted(autopilot_store.read().meetings.values(), key=lambda m: m.updated_at, reverse=True):
        name, reason = names.of_meeting(m)
        if names.never(reason) or m.state == "skipped":
            continue
        if m.series_hold:
            undecided.append(m)
            continue
        if m.state != "needs_attention":
            continue
        held = (m.error or "").startswith("Held for a person")
        private = reason != OK
        updated = db.when(m.updated_at)
        until = (datetime.fromisoformat(updated) + keep_for).isoformat() if updated and m.job_id else None
        choices = [_choice("Post it after all", "post_after_all", "good", meeting=m.uuid) if held
                   else _choice("Try again", "retry_meeting", "main", meeting=m.uuid)]
        if m.job_id:
            choices.append(_choice("Edit it again", "edit_again", meeting=m.uuid))
        choices.append(_choice("Skip", "skip_meeting", meeting=m.uuid))
        out.append(_item(
            "meeting_held" if held else "meeting_failed", m.uuid, (m.topic or name) if private else name.strip('"').replace('" of ', ", "),
            _why(m), "It stays off YouTube." + (f" Its files are deleted after {publishing.current().held_keep_days:g} days." if until else ""),
            choices, private=private, version=m.updated_at, deadline=until, preview=_reel_preview(m.job_id)))
    return [*out, *_teams_to_decide(undecided)]


# ------------------------------------------------------------------ what happened

_BY = {"page": "person", "hub": "person", "chat": "chat", "program": "buddy"}
# lines whose own words say nothing about whose meeting it was
_PLAIN = ("autopilot", "job", "rating", "private_line", "reel_fix", "reel_fixed", "reel_failed", "test_started", "test_stopped")
_ABOUT = {"note": "A note for the AI was changed", "buddy_note": "A note of another program was changed",
          "team": "A team was decided about or changed", "team_merge": "Two spellings of a team became one",
          "never_post": "The list of what must never be posted was changed", "glossary": "The names and terms were changed"}


def _said(e: dict) -> str:
    """A line of "What changed" as it may leave the page."""
    kind, key = e["kind"], e.get("key") or ""
    if kind in ("setting", "choice") or (kind in _PLAIN and e.get("text")):
        return changes._words(e)
    if kind == "meeting":
        return f"{_meeting_of(key)}: {e.get('text')}"
    if kind == "skip":
        return f"{'Skipped' if e.get('new') == 'skipped' else 'No longer skipped'}: {_meeting_of(key)}"
    if kind == "team" and names.team(key):
        return changes._words(e)
    return _ABOUT.get(kind, "Something was changed on the Editor's page")


def _meeting_of(uuid: str) -> str:
    m = autopilot_store.find(uuid)
    return names.of_meeting(m)[0].strip('"').replace('" of ', ", ") if m is not None else "A meeting"


def _entry(id: str, at, text: str, kind: str, by: str = "self", **more) -> dict | None:
    at = _time(at)
    return {"id": id, "at": at, "text": text[:1].upper() + text[1:], "kind": kind, "by": by, "by_name": None, "platform": None,
            "link": None, "detail": None, "undo": None, **more} if at else None


def _changes() -> list[dict | None]:
    found = audit.entries()
    can = changes.undoable(found)
    can = {e["id"] for e in found if e["id"] in can and not console_actions.only_page_undoes(e)}
    return [_entry(e["id"], e["at"], _said(e), "failed" if e["kind"] == "reel_failed" else "work" if e["kind"] == "reel_fixed" else "change",
                   _BY.get(e.get("where"), "self"), by_name=e.get("by") or None, detail=e.get("reason") or None,
                   undo={"action": "undo_change", "input": {"id": e["id"]}} if e["id"] in can else None) for e in found]


KINDS = {"full": "The full video", "short": "The Short", "topic": "The topic video"}


def _uploads() -> list[dict | None]:
    out, now = [], db.now_iso()
    with db.connect() as con:
        seen = {row["video_id"] for row in db.rows(con, "SELECT video_id FROM video WHERE public=1")}
    for u in get_ledger().posted():
        name, reason = names.of_upload(u)
        if names.never(reason):
            continue
        public_at = db.when(u.publish_at)
        public = u.privacy == "public" or u.video_id in seen
        text = (f"{KINDS.get(u.kind, 'A video')} {name} " + (
            "was uploaded and goes public later" if public_at and public_at > now else "went public on YouTube" if public
            else f"was uploaded to YouTube ({u.privacy or 'not public'})"))
        at = public_at if public_at and public_at <= now else u.posted_at
        out.append(_entry(f"video:{u.key}", at, text, "public", platform="youtube", link=u.url))
    return out


def _work() -> list[dict | None]:
    out = []
    with db.connect() as con:
        rows = db.rows(con, "SELECT meeting.*, (SELECT COUNT(*) FROM reel WHERE reel.job_id=meeting.job_id) AS reels FROM meeting "
                            "WHERE replaced_at IS NULL AND finished_at IS NOT NULL")
    for row in rows:
        reason = names.reason_of(row["topic"], row["meeting_id"], row["team_key"], row["title"])
        if names.never(reason):
            continue
        reels = row["reels"]
        out.append(_entry(f"job:{row['job_id']}", row["finished_at"],
                          f"{names.called(row['title'], reason, row['date'])} was edited: {reels or 'no'} reel{'s' if reels != 1 else ''}.",
                          "work", detail=row["no_short_reason"]))
    for m in autopilot_store.read().meetings.values():
        name, reason = names.of_meeting(m)
        if m.state == "needs_attention" and not names.never(reason) and not m.series_hold:
            out.append(_entry(f"stopped:{m.uuid}:{m.updated_at}", m.updated_at, f"{name} needs a person.", "failed",
                              detail=_why(m) if reason == OK else None))
    return out


def activity(asked: Asked) -> list[dict]:
    since = asked.since.astimezone(UTC).isoformat() if asked.since else ""
    rows = [e for e in (*_changes(), *_uploads(), *_work()) if e and datetime.fromisoformat(e["at"]).astimezone(UTC).isoformat() >= since
            and asked.platform in (None, e["platform"]) and asked.kind in (None, e["kind"])]
    rows.sort(key=lambda e: datetime.fromisoformat(e["at"]))  # of two in the same second the later line stays the later one
    rows.reverse()
    return rows[asked.skip:asked.skip + asked.take]


# ------------------------------------------------------------------ the console itself

_made: dict[Path, Console] = {}
_lock = threading.Lock()


def build(folder: Path) -> Console:
    return Console(settings(), console_actions.actions(), overview, inbox, activity, console_reports.reports(),
                   get_settings().storage_dir / "buddy" / "console.key", page_url=page_url(), used=FileReplay(folder / "console_used.json"),
                   repeats=FileRepeats(folder / "console_repeats.json"), never=("private_words",))


def console() -> Console:
    """The one of this server (a test has a folder of its own, and so a console of its own)."""
    folder = files.state_dir().resolve()
    with _lock:
        if folder not in _made:
            folder.mkdir(parents=True, exist_ok=True)
            _made.clear()
            _made[folder] = build(folder)
        return _made[folder]
