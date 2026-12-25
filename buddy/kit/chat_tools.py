"""The nine tools of the chat: what the model may ask for, over one console or several. Reading tools live here; a change
goes through `chat.Chat`, which decides about the yes."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any, Protocol

from .console import PAGE_ROWS, Console, Who
from .errors import BuddyError

MAX_ROWS = 50
ROWS_TOLD = 20  # of any list in a tool's answer; the rest is only counted
FEW = 5  # up to so many rows come with everything that is known about them, more only with what tells them apart
MAX_CHARS = 6000  # about 2,000 tokens of JSON
MAX_VALUE = 4000  # characters of one setting that is a list: so much is always shown whole, and only that is changed here
POINTS_TOLD = 60  # of all the lines in a report's charts together; one line has at least 8 of them, at most a month of days
LONG_TEXT, SHORT_TEXT = 1500, 250
PRIVATE_TITLE = "a new team's meeting (open Needs you to see it)"


@dataclass(frozen=True)
class Member:
    """A buddy the chat can work with. `summary`: one line for the model, what it does. `words`: other names a person
    uses for it. `can_pause`: it works by itself, so "pause everything" means it too."""

    id: str
    name: str
    summary: str = ""
    page_url: str = ""
    words: tuple[str, ...] = ()
    can_pause: bool = True


class Backend(Protocol):
    def members(self) -> Sequence[Member]: ...

    def call(self, member: str, tool: str, input: dict, who: Who) -> dict:
        """The result of a console tool of that buddy. BuddyError with the buddy's own reason when it says no,
        UNAVAILABLE or TIMEOUT when it does not answer."""

    def costs(self, days: int) -> dict: ...


class LocalBackend:
    """The consoles of this very program: one for a buddy."""

    def __init__(self, consoles: Mapping[Member, Console] | Sequence[tuple[Member, Console]],
                 costs: Callable[[int], dict]) -> None:
        self._all = dict(consoles)
        self._consoles = {m.id: c for m, c in self._all.items()}
        self._costs = costs

    def members(self) -> list[Member]:
        return list(self._all)

    def call(self, member: str, tool: str, input: dict, who: Who) -> dict:
        return self._consoles[member].call(tool, input, who)

    def costs(self, days: int) -> dict:
        return self._costs(days)


@dataclass(frozen=True)
class ExtraTool:
    """One more reading tool of a buddy. `run(input, person)` changes nothing."""

    name: str
    description: str
    run: Callable[[dict, str], dict]
    input_schema: dict


# ---- what the model is offered
def definitions(members: Sequence[Member], extra: Sequence[ExtraTool] = ()) -> list[dict]:
    """In a fixed order, so that the prompt cache holds."""
    which = {"buddy": {"type": "string", "enum": [m.id for m in members]}} if len(members) > 1 else {}
    text = {"type": "string", "maxLength": 500}

    def tool(name: str, description: str, must: Sequence[str] = (), **fields: dict) -> dict:
        needs = [*(["buddy"] if which and "buddy" in must else []), *(m for m in must if m != "buddy")]
        return {"name": name, "description": description,
                "input_schema": {"type": "object", "properties": {**which, **fields}, "required": needs}}

    out = [
        tool("overview", "How things stand: running or paused, what it does now, warnings, logins, cost this month, how "
             "many things wait for the person."),
        tool("find_settings", "Find settings by ordinary words. Gives the key, what it does, the value of now and what "
             "it can be (choices: [value, what it means]; a long list has only the values, so ask for the one that is "
             "meant). to_decide: only the choices the owner has not made yet. changed_only: only those that are not "
             "at their starting value.", query=text, platform=text, to_decide={"type": "boolean"},
             changed_only={"type": "boolean"}),
        tool("change_setting", "Change one setting. For a list of names with on and off, give map_key: the one name to "
             "change. value null: empty, where the setting allows that.", ["buddy", "key", "value"], key=text, value={},
             map_key=text, reason=text),
        tool("find_actions", "Find something that can be done, by ordinary words. Gives the id and the input it needs "
             "(a field with ? may be left out).", query=text),
        tool("run_action", "Do something: an id from find_actions with its input.", ["buddy", "action"], action=text,
             input={"type": "object"}),
        tool("inbox", "What waits for the person, with the actions that answer each item. A long list has only the "
             "beginning of each text (narrow it with kind or platform), and there `input` goes with any of `actions`.",
             kind=text, platform=text),
        tool("activity", "What happened, newest first. since: a time with its offset, like 2027-01-04T00:00:00+00:00.",
             since={"type": "string", "format": "date-time"}, platform=text),
        tool("numbers", "Reports with numbers. Without `report`: the list of reports.", ["buddy"], report=text,
             days={"type": "integer", "minimum": 1, "maximum": 365}, platform=text),
        {"name": "costs", "description": "What the AI cost, against the limits.",
         "input_schema": {"type": "object", "properties": {"days": {"type": "integer", "minimum": 1, "maximum": 365}},
                          "required": []}},
    ]
    names = {t["name"] for t in out}
    for e in extra:
        if e.name in names:
            raise ValueError(f"the tool {e.name} exists already")
        names.add(e.name)
        out.append({"name": e.name, "description": e.description, "input_schema": e.input_schema})
    return out


# ---- the size of a result
def _text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _size(value: Any) -> int:
    return len(_text(value))


def _strings(value: Any, longest: int) -> Any:
    if isinstance(value, str):
        return value if len(value) <= longest else value[:longest - 3] + "..."
    if isinstance(value, Mapping):
        return {str(k): _strings(v, longest) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_strings(v, longest) for v in value]
    return value


def _lists(value: Any, name: str = "") -> list[tuple[list, str]]:
    """Every list that may lose rows, and what it is called. A table loses whole rows, never one of its cells, and what a
    row holds is not cut either: a setting whose value is a list would be sent back without its last entries."""
    if isinstance(value, list):
        cards = [part for part in value if isinstance(part, dict) and "type" in part]  # of a report
        return [(value, name), *(x for part in cards for x in _lists(part, name))]
    if not isinstance(value, dict):
        return []
    if "columns" in value and isinstance(value.get("rows"), list):
        return [(value["rows"], "rows" if "type" in value else name)]  # a card of a report, or one of ours
    return [x for key, part in value.items() for x in _lists(part, key)]


def _table(rows: list) -> Any:
    """More than a few rows of one kind as a small table: the names stand there once, and so does what is the same in
    every row. What only few rows have stays with its name, in a last cell."""
    if len(rows) <= FEW or not all(isinstance(r, dict) for r in rows):
        return rows
    names = dict.fromkeys(name for r in rows for name in r)
    same = {n: rows[0][n] for n in names if all(n in r and _text(r[n]) == _text(rows[0][n]) for r in rows)}
    often = [n for n in names if n not in same and sum(n in r for r in rows) * 2 >= len(rows)]
    seldom = [n for n in names if n not in same and n not in often]
    cells = [[*(r.get(n) for n in often), *([{n: r[n] for n in seldom if n in r}] if any(n in r for n in seldom) else [])]
             for r in rows]
    out = ({"same_in_every_row": same} if same else {}) | {"columns": [*often, *(["also"] if seldom else [])], "rows": cells}
    return out if _size(out) < _size(rows) else rows


def _fewer_points(report: dict) -> None:
    """The long lines of its charts by points that are evenly spread, the highest and the lowest among them. It says so:
    the days between are not days without a number."""
    cards = report["cards"] if isinstance(report.get("cards"), list) else []
    lines = [line for card in cards if isinstance(card, dict) and card.get("type") == "chart" for line in card["series"]]
    most = min(31, max(8, POINTS_TOLD // max(1, len(lines))))
    for line in lines:
        points = line["points"]
        if len(points) <= most:
            continue
        told = {round(n * (len(points) - 1) / (most - 3)) for n in range(most - 2)}
        known = [(y, n) for n, (_, y) in enumerate(points) if isinstance(y, int | float)]
        told |= {max(known)[1], min(known)[1]} if known else set()
        line["points"] = [points[n] for n in sorted(told)]
        report["lines"] = (f"At most {most} points of each, evenly spread, the highest and the lowest among them. One "
                           "platform or fewer days show more.")


def fit(value: dict, *, total: Mapping[str, int | None] | None = None, max_rows: int = MAX_ROWS,
        max_chars: int = MAX_CHARS) -> str:
    """A result as text for the model: at most `max_rows` rows a list and about 2,000 tokens. A list of more than a few
    rows is told as a table, a long line of a chart by fewer points. Whole rows are left out, never half of one, and the text
    ends with how many: "12 more settings: narrow the search". `total`: how many there are in all; None when there are more
    and nobody counted them."""
    value = _strings(json.loads(json.dumps(value, default=str)), LONG_TEXT)
    _fewer_points(value)
    left: dict[str, int] = {}

    def drop(rows: list, name: str, keep: int) -> None:
        left[name] = left.get(name, 0) + len(rows) - keep
        del rows[keep:]

    for name, count in (total or {}).items():
        if count is not None and count > len(value.get(name, [])):
            left[name] = count - len(value[name])
    for rows, name in _lists(value):
        if len(rows) > max_rows:
            drop(rows, name, max_rows)
    value = {name: _table(part) if isinstance(part, list) and name != "cards" else part for name, part in value.items()}
    longest = LONG_TEXT
    while (size := _size(value)) > max_chars:
        rows, name = max(((r, n) for r, n in _lists(value) if len(r) > 1), key=lambda x: _size(x[0]), default=(None, ""))
        if rows is not None and _size(rows) > size / 3:
            keep = max(1, min(len(rows) - 1, int(len(rows) * max_chars / size)))
            drop(rows, name, keep)
        elif longest > 40:
            longest = max(40, longest // 2)
            value = _strings(value, longest)
        elif rows is not None:
            drop(rows, name, max(1, len(rows) // 2))
        else:
            return json.dumps(value, ensure_ascii=False, default=str)[:max_chars] + "\n(cut: ask for less at once)"
    text = _text(value)
    uncounted = [name for name, count in (total or {}).items() if count is None]
    more = [f"{'' if name in uncounted else f'{n} '}more {re.sub('[_-]', ' ', name) or 'rows'}"
            for name, n in (dict.fromkeys(uncounted, 1) | left).items() if n > 0]
    return text + (f"\n{', '.join(more)}: narrow the search" if more else "")


# ---- the reading tools
def _short(row: Mapping, *names: str) -> dict:
    """Only these fields, and only when they say something."""
    return {n: row[n] for n in names if row.get(n) is not None and row[n] not in ("", [], {})}


def _setting(row: Mapping) -> dict:
    out = {"key": row["key"], "label": row["label"], "help": row["help"], "value": row["value"],
           **_short(row, "platform", "min", "max", "unit")}
    if row["choices"]:
        out["choices"] = [[c["value"], c["label"]] for c in row["choices"]]
    if row["value"] != row["default"]:
        out["starting_value"] = row["default"]
    if row["type"] == "bool_map":
        out["change_with"] = "map_key"
    if row.get("owner_choice") and not row.get("chosen"):
        out["decided"] = False
    return out


def too_long(value: Any) -> bool:
    """A setting that is a list of so many entries that a model may not have seen all of them."""
    return isinstance(value, list) and _size(value) > MAX_VALUE


def _setting_in_a_list(row: Mapping) -> dict:
    """Enough to say what it is about and to pick one."""
    out = {k: v for k, v in row.items() if k not in ("min", "max", "unit")}
    out["help"] = re.split(r"(?<=[.!?])\s", row["help"], maxsplit=1)[0]
    for name in ("value", "starting_value"):
        if isinstance(out.get(name), list) and len(out[name]) > FEW:
            out[name] = f"{len(out[name])} entries, look for this setting alone to see them"
    if "choices" in row:
        out["choices"] = [value for value, _ in row["choices"]]
    return out


def _needs(schema: Mapping) -> Any:
    """What an action's input holds, in a few words: {"id": "string", "at?": "date-time"}. A nested one stays as it is."""
    fields, must = schema.get("properties") or {}, schema.get("required") or ()
    if any(not isinstance(f, Mapping) or f.get("type") in ("object", "array") or not (f.get("type") or f.get("enum"))
           for f in fields.values()):
        return schema

    def said(f: Mapping) -> str:
        kind = " | ".join(map(str, f["enum"])) if f.get("enum") else f.get("format") or f["type"]
        limits = [f"{word} {f[name]}" for word, name in (("from", "minimum"), ("to", "maximum")) if name in f]
        kind = " ".join([" or ".join(kind) if isinstance(kind, list) else kind, *limits])
        return f"{kind}: {f['description']}" if f.get("description") else kind

    return {name if name in must else f"{name}?": said(f) for name, f in fields.items()}


def _item(row: Mapping) -> dict:
    """An item of the inbox. A private title, and everything else that may give it away, does not reach a model."""
    if row["private_title"]:
        return {"kind": row["kind"], "title": PRIVATE_TITLE}
    choices = [{"label": c["label"], "action": c["action"], "input": c["input"]} for c in row["choices"]]
    preview = row.get("preview") or {}
    return {**_short(row, "id", "kind", "title", "why", "if_nothing_text", "deadline", "platform"),
            **_short(preview, "text", "before", "after"), "choices": choices}


def _item_in_a_list(row: Mapping) -> dict:
    """The beginning of each text; and buttons that all send the same are told by their actions and that one input."""
    out = {k: _strings(v, SHORT_TEXT) if k in ("why", "text", "before", "after") else v for k, v in row.items()}
    choices = out.get("choices") or []
    if len({_text(c["input"]) for c in choices}) == 1:
        del out["choices"]
        out |= {"actions": [c["action"] for c in choices], "input": choices[0]["input"]}
    return out


def every_setting(backend: Backend, member: str, input: dict, who: Who) -> list[dict]:
    """All pages."""
    rows, cursor = [], None
    while True:
        out = backend.call(member, "console_settings", {**input, "limit": PAGE_ROWS, **({"cursor": cursor} if cursor else {})},
                           who)
        rows += out["settings"]
        cursor = out["next_cursor"]
        if not cursor or not out["settings"]:
            return rows


def _plain(value: Any) -> str:
    """How a value is compared: 7, 7.0, "7" and " 7 " are one, and so are "Team-1" and "team-1"."""
    return " ".join(str(int(value) if isinstance(value, float) and value.is_integer() else value).split()).casefold()


def _scalars(value: Any) -> set[str]:
    """Every text and number in a value, however deep, the names of its fields included."""
    if isinstance(value, Mapping):
        return {_plain(k) for k in value}.union(*map(_scalars, value.values()))
    if isinstance(value, list | tuple | set | frozenset):
        return set().union(*map(_scalars, value))
    return set() if value is None or isinstance(value, bool) else {_plain(value)} - {""}


@dataclass(frozen=True)
class Private:
    """The items of one buddy whose title is private. `names`: their ids, titles and what their buttons send."""

    names: frozenset[str]
    titles: frozenset[str]

    def asked(self, input: Any) -> bool:
        """Whether this input is about one of them."""
        return bool(_scalars(input) & self.names)

    def told(self, text: str) -> bool:
        """Whether one of the titles is in this text."""
        text = _plain(text)
        return any(t in text for t in self.titles)

    def hide(self, text: str) -> str:
        """The text with our words where such a title was."""
        for title in sorted(self.titles, key=len, reverse=True):
            text = re.sub(r"\s+".join(map(re.escape, title.split())), PRIVATE_TITLE, text, flags=re.I)
        return PRIVATE_TITLE if self.told(text) else text  # written in a way that the search did not find


def private_names(backend: Backend, member: str, who: Who) -> Private:
    """What a buddy says about these may not be stored or sent on."""
    names, titles, cursor = set(), set(), None
    while True:
        out = backend.call(member, "console_inbox", {"limit": PAGE_ROWS, **({"cursor": cursor} if cursor else {})}, who)
        for item in out["items"]:
            if item["private_title"]:
                titles |= _scalars(item["title"])
                names |= _scalars([item["id"], item["title"]]).union(
                    *(_scalars(list(c["input"].values())) for c in item["choices"]))
        cursor = out["next_cursor"]
        if not cursor or not out["items"]:
            return Private(frozenset(names), frozenset(titles))


class Reader:
    """Answers a reading tool as text. With several buddies each row says whose it is, and one that does not answer is
    named instead of failing the rest."""

    def __init__(self, backend: Backend, who: Who) -> None:
        self.backend, self.who = backend, who
        self.all = {m.id: m for m in backend.members()}

    def _ask(self, a: Mapping, tool: str, input: dict, use: Callable[[dict], dict]) -> dict[str, dict]:
        """{buddy: use(result)}. With one buddy asked, its error is the answer."""
        wanted = [a["buddy"]] if a.get("buddy") else list(self.all)
        out: dict[str, dict] = {}
        for id in wanted:
            try:
                out[id] = use(self.backend.call(id, tool, dict(input), self.who))
            except BuddyError as exc:
                if len(wanted) == 1:
                    raise
                out[id] = {"error": exc.message}
        return out

    def _rows(self, found: dict[str, dict], name: str, in_a_list: Callable[[dict], dict] | None = None) -> str:
        """`in_a_list`: how a row is told when there are more than a few. Of several buddies one row in turn: a long list
        loses its end, and one after the other that would be all of the last ones."""
        lists, total, silent = [], 0, {}
        for id, part in found.items():
            if "error" in part:
                silent[self.all[id].name] = part["error"]
                continue
            lists.append([({"buddy": id} if len(self.all) > 1 else {}) | r for r in part["rows"]])
            count = part.get("total", len(part["rows"]))
            total = None if count is None or total is None else total + count
        rows = [r for turn in zip_longest(*lists) for r in turn if r is not None]
        if in_a_list and len(rows) > FEW:
            rows = [in_a_list(r) for r in rows]
        out: dict = {name: rows}
        if silent:
            out = {"no_answer_from": silent, name: rows}
        return fit(out, total={name: total}, max_rows=ROWS_TOLD)

    def overview(self, a: Mapping) -> str:
        def use(out: dict) -> dict:
            return {**_short(out, "state", "state_text", "busy_with", "last_done", "paused", "cost", "page_url"),
                    "waiting_for_you": out["inbox_count"], "kept_private": out.get("private_count", 0),
                    "warnings": [_short(w, "severity", "text", "fix_text", "link") for w in out["warnings"]],
                    "logins": [_short(c, "platform", "account_name", "expires_at") | {
                        "connected": c["connected"], "needs_person": c["needs_person"]} for c in out["connections"]]}

        found = self._ask(a, "console_overview", {}, use)
        return fit({self.all[id].name: part for id, part in found.items()})

    def find_settings(self, a: Mapping) -> str:
        input = {"q": a.get("query") or "", "platform": a.get("platform") or "", "limit": MAX_ROWS}
        if a.get("changed_only"):
            input["changed_only"] = True
        if not a.get("to_decide"):
            return self._rows(self._ask(a, "console_settings", input, lambda out: {
                "rows": [_setting(s) for s in out["settings"]], "total": out["total"]}), "settings", _setting_in_a_list)
        found: dict[str, dict] = {}
        for id in [a["buddy"]] if a.get("buddy") else list(self.all):
            try:
                every = every_setting(self.backend, id, input, self.who)
                found[id] = {"rows": [_setting(s) for s in every if s.get("owner_choice") and not s.get("chosen")]}
            except BuddyError as exc:
                found[id] = {"error": exc.message}
        return self._rows(found, "settings", _setting_in_a_list)

    def find_actions(self, a: Mapping) -> str:
        return self._rows(self._ask(a, "console_actions", {"q": a.get("query") or ""}, lambda out: {"rows": [
            {"id": x["id"], "label": x["label"], "help": x["help"], "input": _needs(x["input_schema"])}
            for x in out["actions"]]}), "actions")

    def inbox(self, a: Mapping) -> str:
        input = {"kind": a.get("kind") or "", "platform": a.get("platform") or "", "limit": MAX_ROWS}
        return self._rows(self._ask(a, "console_inbox", input, lambda out: {
            "rows": [_item(i) for i in out["items"]], "total": out["total"]}), "items", _item_in_a_list)

    def activity(self, a: Mapping) -> str:
        input = {"platform": a.get("platform") or "", "limit": MAX_ROWS} | ({"since": a["since"]} if a.get("since") else {})
        return self._rows(self._ask(a, "console_activity", input, lambda out: {
            "rows": [_short(e, "at", "text", "kind", "by", "by_name", "platform", "link", "detail")
                     for e in out["entries"]],
            "total": None if out["next_cursor"] else len(out["entries"])}), "entries")

    def numbers(self, a: Mapping) -> str:
        input = {k: a[k] for k in ("report", "days", "platform") if a.get(k)}
        return fit(self.backend.call(a.get("buddy") or next(iter(self.all)), "console_numbers", input, self.who),
                   max_rows=ROWS_TOLD)

    def costs(self, a: Mapping) -> str:
        return fit(self.backend.costs(int(a.get("days") or 30)), max_rows=ROWS_TOLD)
