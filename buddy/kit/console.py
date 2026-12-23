"""The console: the eight tools with which a signed-in person sees and changes a buddy, and the one place that decides
whether something may run.

A buddy gives its settings, its actions and four functions; `Console.handle` does the rest for a call from the platform,
`Console.call` for the buddy's own chat. Two steps guard every change of risk 2: a preview says in the buddy's own words what
will happen and gives a signed token, and only the same person's yes with that token, within ten minutes, once, and while
nothing changed, runs it.
"""

from __future__ import annotations

import logging
import re
import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from . import result
from .clock import aware, new_id, utcnow
from .errors import BuddyError
from .filestore import FileRepeats
from .keys import read_private, write_private
from .safety import check_state, digest, is_secret_name, same, sign_state
from .schema import first_error, unknown_words
from .tokens import MemoryReplay, Replay, is_person, require_scope, require_tool
from .values import QUIETER, TYPES, SettingView, clean, full_name, is_quieter, on_or_off, say, say_change

log = logging.getLogger("kit.console")

SCOPE = "console:manage"
PURPOSE = "console"
PAGE_ROWS = 50
TEXT, CAPTION, LINK = 500, 5000, 2000

_S = {"type": "string", "maxLength": TEXT}
_CURSOR = {"type": "string", "maxLength": 200}
_LIMIT = {"type": "integer", "minimum": 1, "maximum": PAGE_ROWS}
_YES = {"type": "object", "required": ["state_token", "confirmed_by", "confirmed_at"], "properties": {
    "state_token": {"type": "string", "maxLength": 2000}, "confirmed_by": _S,
    "confirmed_at": {"type": "string", "format": "date-time"}}}


def _input(required: Sequence[str] = (), **properties: dict) -> dict:
    return {"type": "object", "required": list(required), "properties": properties}


# The inputs of the console contract, version 1. A test in the hub holds them against the contract's own file.
INPUTS: dict[str, dict] = {
    "console_overview": _input(),
    "console_settings": _input(q=_S, group=_S, platform=_S, changed_only={"type": "boolean"},
                               keys={"type": "array", "items": _S}, cursor=_CURSOR, limit=_LIMIT),
    "console_set_setting": _input(["key", "value", "expected_old", "preview"], key=_S, value={}, map_key=_S,
                                  expected_old={}, preview={"type": "boolean"}, confirmation=_YES, reason=_S),
    "console_actions": _input(q=_S, target_kind=_S),
    "console_run": _input(["action", "input", "preview"], action=_S, input={"type": "object"},
                          preview={"type": "boolean"}, confirmation=_YES),
    "console_inbox": _input(kind=_S, platform=_S, cursor=_CURSOR, limit=_LIMIT),
    "console_activity": _input(since={"type": "string", "format": "date-time"}, platform=_S, kind=_S, cursor=_CURSOR,
                               limit=_LIMIT),
    "console_numbers": _input(report=_S, days={"type": "integer", "minimum": 1, "maximum": 365}, platform=_S),
}
CHANGING = ("console_set_setting", "console_run")


# ---- what a buddy gives
@dataclass(frozen=True)
class Who:
    """The person a change is made for: what the buddy's audit log needs."""

    id: str  # user:<login>
    where: str = "console"  # console: through the platform. chat: the buddy's own chat. page: the buddy's own page
    request_id: str = ""
    reason: str | None = None

    @property
    def name(self) -> str:
        return self.id.removeprefix("user:")


@dataclass(frozen=True)
class Effect:
    """What will happen, for a preview. `text` names the surprises and holds no ticking clock ("in 5 minutes"): a yes is
    for exactly this text. `state`: whatever else must still be the same when the yes comes (a version, a state, a time).
    `risk`: for this very input, when it differs from the usual one."""

    text: str
    state: Any = None
    risk: int | None = None


@dataclass(frozen=True)
class Done:
    """What happened. `undo`: the action and the input that take it back. `job_id`: it goes on by itself."""

    text: str
    undo: tuple[str, dict] | None = None
    job_id: str | None = None


@dataclass(frozen=True)
class Action:
    """`preview(input, who)` checks the input and changes nothing. `run(input, who)` does it. Both may raise BuddyError
    with a reason that is safe to show."""

    id: str
    label: str
    help: str
    preview: Callable[[dict, Who], Effect]
    run: Callable[[dict, Who], Done]
    aliases: tuple[str, ...] = ()
    input_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    target_kind: str | None = None
    risk: int | None = None  # none given means 2
    undoable: bool = False
    job: bool = False

    @property
    def level(self) -> int:
        return 2 if self.risk is None else self.risk

    def public(self) -> dict:
        return {"id": self.id, "label": self.label, "help": self.help, "aliases": list(self.aliases),
                "input_schema": self.input_schema, "target_kind": self.target_kind, "risk": self.level,
                "undoable": self.undoable, "job": self.job}


@dataclass(frozen=True)
class Change:
    """One setting to save. `stored` is the whole new value; for an on/off list `map_key` names the one entry that
    changes from `old` to `new`."""

    view: SettingView
    old: Any
    new: Any
    stored: Any
    map_key: str | None = None


@dataclass(frozen=True)
class Settings:
    """`views()`: every setting with its value of now. `save(change, who)` stores and logs it, marks an owner's choice as
    chosen, and may answer until when it can be undone. `clean(view, value)`: the buddy's own check instead of the kit's
    (ValueError with a plain reason). `effect(change)`: what this change will do, when that says more than the values; None
    leaves it to the kit."""

    views: Callable[[], Sequence[SettingView]]
    save: Callable[[Change, Who], datetime | None]
    clean: Callable[[SettingView, Any], Any] | None = None
    effect: Callable[[Change], Effect | None] | None = None


@dataclass(frozen=True)
class Report:
    """`run(days, platform)`: {title, sentence, period, as_of, cards, enough_data, note}. `days` is None when not said."""

    id: str
    label: str
    help: str
    run: Callable[[int | None, str | None], dict]
    params: tuple[str, ...] = ()


@dataclass(frozen=True)
class Asked:
    """What part of the activity is wanted: newest first, `take` entries after the first `skip`."""

    since: datetime | None
    platform: str | None
    kind: str | None
    skip: int
    take: int


class Repeats(Protocol):
    """`idempotency.Idempotency` or `filestore.FileRepeats`."""

    def begin(self, *, caller: str, tool: str, request_id: str, input: object) -> tuple[dict | None, str | None]: ...

    def finish(self, claim: str, answer: dict) -> None: ...

    def release(self, claim: str) -> None: ...


# ---- helpers
def cut(text: Any, length: int = TEXT) -> str:
    text = str(text)
    return text if len(text) <= length else text[:length - 3].rstrip() + "..."


_AS_IS = {"value", "default", "old", "new", "input", "input_schema", "rows", "points", "id", "version", "key",
          "state_token", "next_cursor", "at", "deadline", "expires_at", "as_of", "undo_until", "job_id"}
_LINKS = {"link", "page_url", "video_url", "poster_url"}


def _fit(value: Any, name: str = "", inside: str = "") -> Any:
    """Every text no longer than the contract allows. Values and inputs stay as they are."""
    if name in _AS_IS:
        return value
    if isinstance(value, str):
        if name in _LINKS:
            return value if len(value) <= LINK else None
        return cut(value, CAPTION if inside == "preview" else TEXT)
    if isinstance(value, Mapping):
        return {k: _fit(v, k, name) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_fit(v, name, inside) for v in value]
    return value


def page(rows: Sequence, input: Mapping) -> tuple[list, str | None]:
    """The rows of one page and the cursor of the next. The cursor is only text to a caller."""
    start = _start(input)
    end = start + int(input.get("limit", PAGE_ROWS))  # 10.0 is a whole number too
    return list(rows[start:end]), str(end) if end < len(rows) else None


def _start(input: Mapping) -> int:
    cursor = input.get("cursor") or "0"
    if not (cursor.isascii() and cursor.isdigit() and len(cursor) <= 9):
        raise BuddyError("INVALID_INPUT", "That cursor is not one of ours.")
    return int(cursor)


_EMPTY_WORDS = {"a", "an", "and", "are", "change", "do", "for", "how", "in", "is", "it", "my", "of", "on", "our", "set",
                "setting", "settings", "that", "the", "this", "to", "we", "what", "which"}


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", re.sub(r"[_./-]", " ", text.lower()))


def search[T](rows: Sequence[T], q: str, texts: Callable[[T], Sequence[tuple[str, int]]]) -> list[T]:
    """The rows that fit the words of `q`, best first. `texts` gives a row's texts with their weight. Rows with every word
    come alone; when there is none, those with the most words."""
    every = _words(q)
    words = [w for w in every if w not in _EMPTY_WORDS] or every
    if not words:
        return list(rows)
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]
    whole = " ".join(every)
    scored = []
    for i, row in enumerate(rows):
        fields = [(" ".join(_words(text)), weight) for text, weight in texts(row)]
        best = [max((weight for text, weight in fields if w in text), default=0) for w in words]
        exact = max((weight for text, weight in fields if text == whole), default=0)
        scored.append((sum(1 for b in best if b), 10 * exact + sum(best), -i, row))
    most = max((s[0] for s in scored), default=0)
    if not most:
        return []
    return [row for hit, _, _, row in sorted(scored, key=lambda s: s[:3], reverse=True) if hit == most]


def _setting_texts(view: SettingView) -> list[tuple[str, int]]:
    return [(view.label, 5), (view.key, 4), *((a, 5) for a in view.aliases), (view.platform or "", 3), (view.group, 2),
            (view.help, 1), *((label, 1) for _, label in view.choices or ())]


def _action_texts(action: Action) -> list[tuple[str, int]]:
    return [(action.label, 5), (action.id, 4), *((a, 5) for a in action.aliases), (action.target_kind or "", 2),
            (action.help, 1)]


def _load_key(path: Path) -> bytes:
    """The key of the state tokens. Kept in a file, so that a restart between question and yes loses nothing."""
    path = Path(path)
    if not path.exists():
        write_private(path, (new_id() + new_id()).replace("-", "").encode())
    key = read_private(path).strip()
    if len(key) < 32:
        raise ValueError(f"the key file {path.name} is damaged; delete it and a new one is made")
    return key


# ---- the console
class Console:
    """`overview()`: the answer of console_overview; the kit adds `inbox_count` and `page_url` when they are missing.
    `inbox()`: every item that waits for a person. `activity(asked)`: entries, newest first. `page_url`: the buddy's own
    page, where risk 3 is done. `used`: where spent yeses are kept (`replay.TableReplay` or `filestore.FileReplay`).
    `repeats`: where answers are kept for 24 hours. `never`: more names of settings that only the own page may change."""

    def __init__(self, settings: Settings, actions: Sequence[Action], overview: Callable[[], dict],
                 inbox: Callable[[], Sequence[dict]], activity: Callable[[Asked], Sequence[dict]],
                 numbers: Sequence[Report], key_file: Path, clock: Callable[[], datetime] = utcnow, *, page_url: str,
                 used: Replay | None = None, repeats: Repeats | None = None, never: Sequence[str] = ()) -> None:
        self.settings, self.overview, self.inbox, self.activity = settings, overview, inbox, activity
        self.actions = {a.id: a for a in actions}
        self.reports = {r.id: r for r in numbers}
        self.page_url, self.never = page_url, tuple(never)
        self._key, self._clock = _load_key(key_file), clock
        self._used = used or MemoryReplay()
        self._repeats = repeats or FileRepeats(clock=clock)
        self._locks: weakref.WeakValueDictionary[str, Any] = weakref.WeakValueDictionary()
        self._guard = threading.Lock()
        if len(self.actions) != len(actions) or len(self.reports) != len(numbers):
            raise ValueError("two actions or two reports have the same id")
        if len(actions) > PAGE_ROWS:
            raise ValueError(f"at most {PAGE_ROWS} actions")
        for a in actions:
            if unknown := unknown_words(a.input_schema):
                raise ValueError(f"the input of {a.id} uses what the kit does not check: {'; '.join(unknown)}")
            if a.risk not in (None, 0, 1, 2, 3):
                raise ValueError(f"{a.id} has no such risk: {a.risk}")

    # ---- the two doors
    def handle(self, tool: str, input: Any, claims: Mapping, request_id: str | None) -> dict:
        """A call from the platform. `claims`: of a token that `TokenVerifier` accepted. Answers the envelope."""
        claims = dict(claims)
        require_tool(claims, tool)
        require_scope(claims, f"tool:{tool}")
        require_scope(claims, SCOPE)
        if not is_person(claims) or claims.get("purpose") != PURPOSE:
            raise BuddyError("ACCESS_DENIED", "Console tools are only for a signed-in person.")
        if tool not in INPUTS:
            raise BuddyError("UNSUPPORTED_OPERATION", "There is no such tool.")
        request_id = request_id or claims.get("request_id") or ""
        out = self.call(tool, input, Who(str(claims["sub"]), "console", request_id))
        envelope = result.ok(out, request_id=request_id or None)
        if out.get("job_id"):
            envelope |= {"status": "job", "job": {"id": out["job_id"], "state": "queued", "poll_after_s": 5}}
        return envelope

    def call(self, tool: str, input: Any, who: Who) -> dict:
        """The result of a tool for a person who is known to be one. Used by the buddy's own chat; the rules are the
        same."""
        if tool not in INPUTS:
            raise BuddyError("UNSUPPORTED_OPERATION", "There is no such tool.")
        if wrong := first_error(INPUTS[tool], input):
            raise BuddyError("INVALID_INPUT", cut(f"{wrong[0].upper()}{wrong[1:]}.", 300))
        work = getattr(self, f"_{tool.removeprefix('console_')}")
        if tool not in CHANGING or input["preview"]:
            return work(input, who)
        if not who.request_id:
            raise BuddyError("INVALID_INPUT", "A change needs a request id.")
        kept, claim = self._repeats.begin(caller=who.id, tool=tool, request_id=who.request_id, input=input)
        if claim is None:
            return kept or {}
        try:
            out = work(input, who)
        except BaseException:
            self._repeats.release(claim)
            raise
        self._repeats.finish(claim, out)
        return out

    # ---- reads
    def _overview(self, input: Mapping, who: Who) -> dict:
        out = dict(self.overview())
        out.setdefault("page_url", self.page_url)
        if "inbox_count" not in out:
            out["inbox_count"] = len(self.inbox())
        return _fit(out)

    def _settings(self, input: Mapping, who: Who) -> dict:
        rows = [v for v in self.settings.views()
                if input.get("group") in (None, "", v.group) and input.get("platform") in (None, "", v.platform)
                and (not input.get("changed_only") or v.changed) and (not input.get("keys") or v.key in input["keys"])]
        rows = search(rows, input.get("q") or "", _setting_texts)
        some, cursor = page(rows, input)
        return {"settings": [_fit(v.public(self.never)) for v in some], "total": len(rows), "next_cursor": cursor}

    def _actions(self, input: Mapping, who: Who) -> dict:
        rows = [a for a in self.actions.values() if input.get("target_kind") in (None, "", a.target_kind)]
        return {"actions": [_fit(a.public()) for a in search(rows, input.get("q") or "", _action_texts)]}

    def _inbox(self, input: Mapping, who: Who) -> dict:
        rows = [i for i in self.inbox()
                if input.get("kind") in (None, "", i["kind"]) and input.get("platform") in (None, "", i["platform"])]
        some, cursor = page(rows, input)
        return {"items": _fit(some), "total": len(rows), "next_cursor": cursor}

    def _activity(self, input: Mapping, who: Who) -> dict:
        since = input.get("since")
        skip, take = _start(input), int(input.get("limit", PAGE_ROWS))
        rows = list(self.activity(Asked(datetime.fromisoformat(since.replace("Z", "+00:00")) if since else None,
                                        input.get("platform") or None, input.get("kind") or None, skip, take + 1)))
        return {"entries": _fit(rows[:take]), "next_cursor": str(skip + take) if len(rows) > take else None}

    def _numbers(self, input: Mapping, who: Who) -> dict:
        if not input.get("report"):
            return {"reports": [_fit({"id": r.id, "label": r.label, "help": r.help, "params": list(r.params)})
                                for r in self.reports.values()]}
        report = self.reports.get(input["report"])
        if report is None:
            raise BuddyError("NOT_FOUND", "There is no such report.")
        days = input.get("days")
        out = dict(report.run(None if days is None else int(days), input.get("platform") or None))
        left, cards = 0, []
        for card in out["cards"]:
            if card.get("type") == "table" and len(card["rows"]) > PAGE_ROWS:
                left += len(card["rows"]) - PAGE_ROWS
                card = dict(card) | {"rows": list(card["rows"][:PAGE_ROWS])}
            cards.append(card)
        note = out.get("note")
        if left:
            note = f"{cut(note, TEXT - 40)} {left} more" if note else f"{left} more"
        return _fit(out | {"cards": cards, "note": note})

    # ---- changes
    def _lock(self, name: str) -> Any:
        """One change of the same thing at a time. Another thing does not wait: a pause must not stand behind a slow
        post."""
        with self._guard:
            lock = self._locks.get(name)
            if lock is None:
                lock = self._locks[name] = threading.Lock()
            return lock

    def _token(self, tool: str, bound: Any, state: Any, who: Who) -> str:
        return sign_state(self._key, tool=tool, input=bound, state=state, person=who.id, now=self._clock())

    def _allow(self, tool: str, risk: int, input: Mapping, bound: Any, state: Any, who: Who) -> None:
        """The rule. Returns when this change may run now."""
        if risk >= 3:
            raise BuddyError("ACCESS_DENIED", cut(f"This is done only on its own page: {self.page_url}", 300))
        yes = input.get("confirmation")
        if yes is not None:
            check_state(self._key, yes["state_token"], tool=tool, input=bound, state=state, person=who.id,
                        now=self._clock(), used=self._used)
        elif risk >= 2:
            raise BuddyError("ACCESS_DENIED", "This needs a yes first.")

    def _change_of(self, input: Mapping) -> Change:
        view = next((v for v in self.settings.views() if v.key == input["key"]), None)
        if view is None:
            raise BuddyError("NOT_FOUND", "There is no such setting.")
        map_key, value = input.get("map_key"), input["value"]
        if (map_key is None) == (view.type == "bool_map"):
            raise BuddyError("INVALID_INPUT", "An on/off list is changed one entry at a time, with map_key."
                             if map_key is None else f"{view.label} has no entries.")
        old = view.value if map_key is None else (view.value or {}).get(map_key)
        try:
            if map_key is not None:
                value = on_or_off(value)
                stored = {**(view.value or {}), map_key: value}
            else:
                stored = value
            stored = (self.settings.clean or clean)(view, stored)
            new = stored if map_key is None else stored[map_key]
        except ValueError as exc:
            raise BuddyError("INVALID_INPUT", cut(f"{view.label}: {exc}.", 300)) from None
        return Change(view, old, new, stored, map_key)

    def _effect_of(self, change: Change) -> Effect:
        view = change.view
        name = full_name(view.label, view.platform, change.map_key)
        level = view.level(self.never)
        if level >= 3:
            return Effect(f"{name} is changed only on its own page: {self.page_url}", risk=3)
        one = replace(view, choices=None, type="bool") if change.map_key is not None else view
        if same(change.old, change.new):
            return Effect(f"{name} stays as it is: {say(one, change.new)}.", risk=min(level, 1))
        told = self.settings.effect(change) if self.settings.effect else None
        text = told.text if told else f"{name}: {say_change(one, change.old, change.new)}."
        if told and told.risk is not None:
            level = told.risk
        elif is_quieter(view, change.old, change.new):
            level = min(level, 1)
        return Effect(text, told.state if told else None, level)

    def _set_setting(self, input: Mapping, who: Who) -> dict:
        if input.get("reason"):
            who = replace(who, reason=input["reason"])
        with self._lock(f"setting {input['key']}"):
            change = self._change_of(input)
            view, effect = change.view, self._effect_of(change)
            secret = is_secret_name(view.key)
            if effect.risk < 3 and not same(input["expected_old"], change.old):
                raise BuddyError("CONFLICT", cut(f"{full_name(view.label, view.platform, change.map_key)} is now "
                                             f"{say(view, change.old)}.", 300))
            out = {"key": view.key, "old": None if secret else change.old, "new": None if secret else change.new,
                   "effect_text": cut(effect.text), "risk": effect.risk, "state_token": None, "saved": False,
                   "undo_until": None}
            bound = {"key": view.key, "map_key": change.map_key, "value": change.new, "expected_old": change.old}
            state = [change.old, effect.state, effect.text, effect.risk]
            if input["preview"]:
                if effect.risk < 3:
                    out["state_token"] = self._token("console_set_setting", bound, state, who)
                return out
            self._allow("console_set_setting", effect.risk, input, bound, state, who)
            until = None
            if view.owner_choice or not same(change.old, change.new):  # keeping an owner's choice is choosing it
                until = self.settings.save(change, who)
            return out | {"saved": True, "undo_until": aware(until).isoformat() if until else None}

    def _run(self, input: Mapping, who: Who) -> dict:
        action, given = self.actions.get(input["action"]), dict(input["input"])
        if action is None:
            raise BuddyError("NOT_FOUND", "There is no such action.")
        if wrong := first_error(action.input_schema, given):
            raise BuddyError("INVALID_INPUT", cut(f"{action.label}: {wrong}.", 300))
        out = {"effect_text": "", "risk": 3, "state_token": None, "done": False, "result_text": None, "undo": None,
               "job_id": None}
        bound = {"action": action.id, "input": given}
        if action.level >= 3:
            if input["preview"]:
                return out | {"effect_text": cut(f"{action.label} is done only on its own page: {self.page_url}")}
            self._allow("console_run", 3, input, bound, None, who)
        with self._lock(f"action {digest(bound)}"):
            effect = action.preview(dict(given), who)
            risk = action.level if effect.risk is None else effect.risk
            out |= {"effect_text": cut(effect.text), "risk": risk}
            state = [effect.state, effect.text, risk]
            if input["preview"]:
                if risk < 3:
                    out["state_token"] = self._token("console_run", bound, state, who)
                return out
            self._allow("console_run", risk, input, bound, state, who)
            done = action.run(dict(given), who)
        undo = {"action": done.undo[0], "input": done.undo[1]} if done.undo else None
        return out | {"done": done.job_id is None, "result_text": cut(done.text), "undo": undo, "job_id": done.job_id}

    # ---- for a buddy's own tests
    def problems(self) -> list[str]:
        """What a person would miss, in plain sentences: a setting or an action without a label, a help text or a risk.
        A buddy's test asserts that this is empty."""
        out = []
        for v in self.settings.views():
            out += [f"setting {v.key}: no {name}" for name in ("label", "help", "group") if not getattr(v, name)]
            if v.risk is None:
                out.append(f"setting {v.key}: no risk")
            elif v.risk not in (1, 2, 3):
                out.append(f"setting {v.key}: no such risk")
            if v.type not in TYPES and self.settings.clean is None:
                out.append(f"setting {v.key}: the kit does not know the type {v.type}")
            if v.type == "choice" and not v.choices:
                out.append(f"setting {v.key}: a choice without choices")
            if v.quieter not in (None, *QUIETER):
                out.append(f"setting {v.key}: quieter can be {', '.join(QUIETER)}")
        for a in self.actions.values():
            out += [f"action {a.id}: no {name}" for name in ("label", "help") if not getattr(a, name)]
            if a.risk is None:
                out.append(f"action {a.id}: no risk")
        return out
