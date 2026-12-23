"""What people and other programs change by hand, each change written down (ledger/audit.py),
the list "What changed", and taking a change back.

The routes, the chat and the hub all come through here, so nothing changes without a line in
the list. Settings write their own line (publish/settings.py save). Teams, notes and skipped
meetings can be put back as they were, and only while nobody changed them again since."""

from __future__ import annotations

import base64
import binascii
from dataclasses import asdict
from datetime import datetime
from urllib.parse import urlsplit

from fastapi import Request

from autopilot import loop as autopilot_loop
from autopilot import never_post
from autopilot import notes as ai_notes
from autopilot.store import store as autopilot_store
from core.registry import SETTINGS, say, say_change
from ledger import audit, prefs
from publish import series
from publish import settings as publishing

TIERS = {"public": "Public", "archive": "Archive", "never": "Never", None: "not decided yet"}
_TEAM_FIELDS = ("label", "tier", "hashtags", "playlists")
_TEAM_WORDS = {"label": "name", "tier": "goes on YouTube as", "hashtags": "hashtags", "playlists": "playlists"}


# ------------------------------------------------------------------ who


def from_our_page(request: Request) -> bool:
    """The call comes from this app's own page in a browser: a browser names the
    page's address in Origin with every change, and a script or another program
    has no reason to."""
    origin = urlsplit(request.headers.get("origin") or "").netloc
    return bool(origin) and origin == request.headers.get("host", "")


def who(request: Request) -> audit.Who:
    """Who makes this change, for the list: the name typed at the front door (checked there,
    see deploy/Caddyfile), and whether it was the page or another program."""
    name = ""
    scheme, _, given = (request.headers.get("authorization") or "").partition(" ")
    if scheme.lower() == "basic":
        try:
            name = base64.b64decode(given, validate=True).decode("utf-8").partition(":")[0]
        except (binascii.Error, UnicodeDecodeError):
            name = ""
        name = "".join(c for c in name if c.isprintable())[:64].strip()
    return audit.Who(name, "page" if from_our_page(request) else "program")


def log(by: audit.Who, kind: str, text: str, *, key: str = "", private: bool = False) -> None:
    """A change that can't be taken back here, in one sentence."""
    audit.write(by, kind, key=key, text=text, private=private)


# ------------------------------------------------------------------ notes for the AI


def set_general_note(text: str, days: int | None, by: audit.Who) -> dict:
    before = prefs.ai_notes()
    result = ai_notes.set_general(text, days)
    _note(by, "general", "", before, prefs.ai_notes())
    return result


def set_team_note(key: str, text: str, by: audit.Who) -> str:
    row = series.lookup_key(key)
    before = row.notes if row else ""
    result = ai_notes.set_team(key, text)
    _note(by, "team", row.key if row else key, before, result)
    return result


def set_meeting_note(uuid: str, text: str, by: audit.Who) -> str:
    m = autopilot_store.read().meetings.get(uuid)
    before = m.notes if m else ""
    result = ai_notes.set_meeting(uuid, text)
    _note(by, "meeting", uuid, before, result)
    return result


def _note(by: audit.Who, of: str, key: str, before, after) -> None:
    if before != after:
        audit.write(by, "note", key=f"{of}:{key}", old=before, new=after, undo={"of": of, "key": key}, private=True)


def _raw_buddy_note(note_id: str) -> dict | None:
    return next((n for n in prefs.buddy_notes() if n.get("note_id") == note_id), None)


def add_buddy_note(by: audit.Who, **fields) -> dict:
    """A note of another program (autopilot/notes.py add_buddy)."""
    before = {n.get("note_id"): n for n in prefs.buddy_notes()}
    note = ai_notes.add_buddy(**fields)
    _buddy_note(by, note["note_id"], before.get(note["note_id"]))
    return note


def delete_buddy_note(note_id: str, by: audit.Who) -> bool:
    before = _raw_buddy_note(note_id)
    if not ai_notes.delete_buddy(note_id):
        return False
    _buddy_note(by, note_id, before)
    return True


def _buddy_note(by: audit.Who, note_id: str, before: dict | None) -> None:
    after = _raw_buddy_note(note_id)
    audit.write(by, "buddy_note", key=note_id, old=(before or {}).get("text", ""), new=(after or {}).get("text", ""),
                undo={"note": before}, private=True)


# ------------------------------------------------------------------ meetings


def _engine():
    engine = autopilot_loop.engine()
    if engine is None:
        raise ValueError("The autopilot is not ready yet. Try again in a moment.")
    return engine


def set_paused(paused: bool, by: audit.Who, reason: str = "") -> None:
    _engine().set_paused(paused)
    audit.write(by, "autopilot", text=f"The autopilot was {'paused' if paused else 'resumed'}", reason=reason)
    if not paused:
        autopilot_loop.wake()


def set_enabled(on: bool, by: audit.Who) -> None:
    _engine().set_enabled(on)
    log(by, "autopilot", f"The autopilot was switched {'on' if on else 'off'}")
    if on:
        autopilot_loop.wake()


def retry_meeting(uuid: str, by: audit.Who) -> None:
    """Try a meeting again, or post one that was held after all."""
    _engine().retry(uuid)
    log(by, "meeting", "Try again, or post it after all", key=uuid, private=True)
    autopilot_loop.wake()


def edit_meeting_again(uuid: str, by: audit.Who) -> None:
    _engine().edit_again(uuid)
    log(by, "meeting", "Edit it again", key=uuid, private=True)
    autopilot_loop.wake()


def set_never_post(entries: list[str], by: audit.Who, typed=()) -> None:
    """Save the never-post list. `typed`: see never_post.set_entries."""
    before = never_post.entries()
    never_post.set_entries(entries, typed=typed)
    if said := never_post_says(before, never_post.entries()):
        log(by, "never_post", said, private=True)
    autopilot_loop.wake()


def skip_meeting(uuid: str, by: audit.Who) -> None:
    before = _engine().before_skip([uuid])
    _engine().skip(uuid)
    audit.write(by, "skip", key=uuid, old=(before.get(uuid) or {}).get("state"), new="skipped",
                undo={"meetings": before}, private=True)


# ------------------------------------------------------------------ teams


def _team(key: str) -> dict | None:
    row = series.lookup_key(key)
    return {k: v for k, v in asdict(row).items() if k in (*_TEAM_FIELDS, "key")} if row else None


def _held_of(key: str) -> list[str]:
    """The meetings that wait until somebody decides about this team."""
    row = series.lookup_key(key)
    names = {row.key, *row.aliases} if row else {key}
    found = []
    for m in _engine().store.read().meetings.values():
        known = series.lookup(m.topic)
        if m.series_hold and ((known.key if known else m.series_key) in names or m.series_key in names):
            found.append(m.uuid)
    return found


def _settle_held(key: str) -> None:
    """A team's tier was set from its card (or two spellings merged): the
    meetings held for it carry on or stop to match, as with the Waiting buttons.
    Never skips them; Public or Archive releases them (and Archive stays Archive).
    A team with no tier yet leaves them waiting."""
    row = series.lookup_key(key)
    if row is None or not row.tier:
        return
    if row.tier == "never":
        _engine().never_series(row.key)
    elif row.tier in ("public", "archive"):
        _engine().allow_series(row.key, tier=row.tier)


def _change_team(key: str, by: audit.Who, work) -> None:
    before = _team(key)
    held = _engine().before_skip(_held_of(key))
    work()
    after = _team(key)
    if after is None:
        return
    # a team that was not on the list yet: taking this back leaves it there, not decided
    old = before or {**after, "tier": None}
    changed = [f for f in _TEAM_FIELDS if old[f] != after[f]]
    if not changed:
        return
    meetings = _engine().store.read().meetings
    skipped = {u: was for u, was in held.items() if u in meetings and meetings[u].state == "skipped"}
    audit.write(by, "team", key=after["key"], old={f: old[f] for f in changed}, new={f: after[f] for f in changed},
                undo={"meetings": skipped}, private=True)


def save_team(key: str, fields: dict, by: audit.Who) -> None:
    def work() -> None:
        series.set_row(key, **fields)
        if fields.get("tier"):
            _settle_held(key)

    _change_team(key, by, work)


def allow_team(key: str, by: audit.Who) -> None:
    _change_team(key, by, lambda: _engine().allow_series(key))


def never_team(key: str, by: audit.Who) -> None:
    _change_team(key, by, lambda: _engine().never_series(key))


def merge_teams(alias: str, into: str, by: audit.Who):
    """Two spellings of one team become one. Can't be taken back: the first one's row is gone."""
    src = series.lookup_key(alias)
    row = series.merge(alias, into)
    _settle_held(row.key)
    log(by, "team_merge", f'"{src.label if src else alias}" is another name of the team "{row.label}" now', key=row.key, private=True)
    return row


# ------------------------------------------------------------------ taking back


def _entry_to_undo(entry_id: str) -> dict:
    found = audit.entries()
    entry = next((e for e in found if e["id"] == entry_id), None)
    if entry is None:
        raise KeyError(entry_id)
    if entry_id in audit.undone(found):
        raise ValueError("This was taken back already.")
    if entry.get("kind") not in _UNDO or "undo" not in entry:
        raise ValueError("This can't be taken back here.")
    return entry


def undo(entry_id: str, by: audit.Who) -> str:
    """Put back what one line of the list changed; returns what is true now, in words.
    KeyError: there is no such line. ValueError: it can't be taken back, and why."""
    entry = _entry_to_undo(entry_id)
    return _UNDO[entry["kind"]](entry, by)


def undo_says(entry_id: str) -> tuple[str, int]:
    """What undo() would make true, in words, and its risk: from 2 on a person has to say yes,
    as for the same change made by hand. Raises like undo()."""
    entry = _entry_to_undo(entry_id)
    if entry["kind"] == "setting":
        return publishing.undo_says(entry)
    return _words({**entry, "old": entry.get("new"), "new": entry.get("old")}), 2 if _louder_again(entry) else 1


def _louder_again(entry: dict) -> bool:
    """Taking this back puts meetings on YouTube that stay off it now."""
    if entry["kind"] == "skip":
        return entry.get("new") == "skipped"
    if entry["kind"] != "team" or "tier" not in entry["old"]:
        return False
    then, now = entry["old"]["tier"], entry["new"]["tier"]
    if then is None:  # not decided: posted only when every team posts
        return now != "public" and publishing.current().series_mode == "allow_all"
    return then != "never" and now != "public"


def _undo_setting(entry: dict, by: audit.Who) -> str:
    after = publishing.undo(entry, by)
    s = SETTINGS[entry["key"]]
    return f"Taken back. {s.label}: {say(s, getattr(after, s.key))}."


_AGAIN = "It was changed again since, so this can't be taken back."


def _undo_note(entry: dict, by: audit.Who) -> str:
    of, key = entry["undo"]["of"], entry["undo"]["key"]
    old, new = entry["old"], entry["new"]
    if of == "general":
        if prefs.ai_notes() != new:
            raise ValueError(_AGAIN)
        prefs.set_ai_notes(old)
        words = "The general note"
    elif of == "team":
        row = series.lookup_key(key)
        if row is None:
            raise ValueError("This team is not on the list any more.")
        if row.notes != new:
            raise ValueError(_AGAIN)
        ai_notes.set_team(key, old)
        words = f"The note for {row.label}"
    else:
        m = autopilot_store.read().meetings.get(key)
        if m is None:
            raise ValueError("The autopilot doesn't follow this meeting any more.")
        if m.notes != new:
            raise ValueError(_AGAIN)
        ai_notes.set_meeting(key, old)
        words = "The note for this meeting"
    _taken_back(entry, by)
    return f"{words} is as it was before."


def _undo_buddy_note(entry: dict, by: audit.Who) -> str:
    note_id, before = entry["key"], entry["undo"]["note"]
    now = _raw_buddy_note(note_id)
    if (now or {}).get("text", "") != entry["new"]:
        raise ValueError(_AGAIN)
    prefs.update_buddy_notes(lambda saved: [n for n in saved if n.get("note_id") != note_id] + ([before] if before else []))
    audit.write(by, "buddy_note", key=note_id, old=entry["new"], new=entry["old"], undoes=entry["id"], undo={"note": now}, private=True)
    return "The note is back." if before else "The note is gone."


def _undo_skip(entry: dict, by: audit.Who) -> str:
    before = entry["undo"]["meetings"]
    if not before:
        raise ValueError("What this meeting was before is not known.")
    _engine().put_back(before)
    audit.write(by, "skip", key=entry["key"], old="skipped", new=entry["old"], undoes=entry["id"], private=True)
    return "The meeting is back on the list, as it was before."


def _undo_team(entry: dict, by: audit.Who) -> str:
    key, old, new = entry["key"], entry["old"], entry["new"]
    now = _team(key)
    if now is None:
        raise ValueError("This team is not on the list any more.")
    if any(now[f] != new[f] for f in new):
        raise ValueError(_AGAIN)
    try:
        series.set_row(key, **old)
    except ValueError as exc:
        if "never-post" in str(exc):
            raise ValueError("This team is on the never-post list now, so it can't be set to post.") from exc
        raise
    if "tier" in old:
        _engine().put_back(entry["undo"].get("meetings") or {}, strict=False)
        _settle_held(key)
    _taken_back(entry, by, undo={"meetings": {}})
    text = f"The team {_team(key)['label']} is as it was before."
    if new.get("tier") == "never":
        text += " Videos of it that were made private in the meantime stay private; make them public in YouTube Studio."
    return text


def _taken_back(entry: dict, by: audit.Who, undo: dict | None = None) -> None:
    """The line for an undo. It has the same shape, so it can be taken back too."""
    audit.write(by, entry["kind"], key=entry["key"], old=entry["new"], new=entry["old"], undoes=entry["id"],
                undo=undo or entry["undo"], private=bool(entry.get("private")))


_UNDO = {"setting": _undo_setting, "note": _undo_note, "buddy_note": _undo_buddy_note, "skip": _undo_skip, "team": _undo_team}


# ------------------------------------------------------------------ the list


def _meeting_name(uuid: str) -> str:
    m = autopilot_store.find(uuid)
    return m.topic if m is not None and m.topic else "a meeting"


def _words(e: dict) -> str:
    """One line of the list, in plain words."""
    kind, key, old, new = e["kind"], e.get("key") or "", e.get("old"), e.get("new")
    if kind in ("setting", "choice"):
        s = SETTINGS.get(key)
        if s is None:
            return "A setting that does not exist any more"
        return f"Kept as it is: {s.label}, {say(s, new)}" if kind == "choice" else say_change(s, old, new)
    if kind == "team":
        row = series.lookup_key(key)
        parts = [f"{_TEAM_WORDS[f]} {TIERS.get(new[f], new[f])} instead of {TIERS.get(old[f], old[f])}" if f == "tier"
                 else f"{_TEAM_WORDS[f]} changed" for f in new]
        return f"Team {row.label if row else key}: {', '.join(parts)}"
    if kind == "note":
        of, _, about = key.partition(":")
        if of == "general":
            return "General note for the AI"
        row = series.lookup_key(about) if of == "team" else None
        return f"Note for the AI: {(row.label if row else about) if of == 'team' else _meeting_name(about)}"
    if kind == "buddy_note":
        return "Note of another program"
    if kind == "skip":
        return f"{'Skipped' if new == 'skipped' else 'No longer skipped'}: {_meeting_name(key)}"
    return e.get("text") or kind


def _shown(value) -> str:
    if isinstance(value, dict):  # the general note: its text and until when
        value = value.get("text") or ""
    return value if isinstance(value, str) else ""


def undoable(found: list[dict]) -> set[str]:
    """The ids of the lines that can be taken back now: the newest one about its thing, not taken back yet."""
    gone = audit.undone(found)
    newest = {(e.get("kind"), e.get("key")): e for e in found}
    return {e["id"] for (kind, key), e in newest.items() if kind in _UNDO and "undo" in e and e["id"] not in gone
            and not (kind == "setting" and key in SETTINGS and SETTINGS[key].hidden)}


def listing(limit: int = 30, before: str | None = None, q: str = "") -> dict:
    """The newest changes first, for the page. `before`: the id of the last one shown. A `private`
    line names a meeting, an account or a team: it stays on the page."""
    found = audit.entries()
    gone, can = audit.undone(found), undoable(found)
    zone, words = publishing.team_zone(), q.casefold().split()
    rows, more, skipping = [], False, before is not None
    for e in reversed(found):
        if skipping:
            skipping = e["id"] != before
            continue
        text, by = _words(e), audit.by(e)
        if words and not all(w in f"{text} {by} {e.get('reason', '')}".casefold() for w in words):
            continue
        if len(rows) == limit:
            more = True
            break
        note = e["kind"] in ("note", "buddy_note")
        rows.append({
            "id": e["id"], "at": e["at"], "when": _clock(e["at"], zone), "by": by, "kind": e["kind"], "text": text,
            "before": _shown(e.get("old")) if note else None, "after": _shown(e.get("new")) if note else None,
            "reason": e.get("reason") or None, "undone": e["id"] in gone, "undo_of": e.get("undoes") or None,
            "can_undo": e["id"] in can, "private": bool(e.get("private")),
        })
    return {"changes": rows, "next": rows[-1]["id"] if more and rows else None}


def _clock(at: str, zone) -> str:
    try:
        moment = datetime.fromisoformat(at).astimezone(zone)
    except ValueError:
        return at
    return f"{moment.day} {moment:%b %Y, %H:%M}"


def never_post_says(before: list[str], after: list[str]) -> str:
    """What a save of the never-post list changed, in one sentence; "" = nothing."""
    added = [e for e in after if e not in before]
    removed = [e for e in before if e not in after]
    parts = [f"added {', '.join(added)}" if added else "", f"taken off {', '.join(removed)}" if removed else ""]
    return "Never-post list: " + "; ".join(p for p in parts if p) if added or removed else ""

