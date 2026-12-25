"""The chat: one loop for a buddy's own page, for the `chat` tool, and for the platform over all buddies.

The model finds things and proposes; this code decides. A yes is read here and nowhere else, from the person's own message
or click. A change of risk 1 runs and can be undone, one of risk 2 becomes a card in the buddy's own words, one of risk 3
only a link.
"""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from . import prices, result
from .chat_store import Card, ChatStore, Message
from .chat_tools import (
    ROWS_TOLD,
    Backend,
    ExtraTool,
    Member,
    Private,
    Reader,
    definitions,
    every_setting,
    fit,
    private_names,
    too_long,
)
from .clock import utcnow
from .console import Who
from .errors import BuddyError
from .safety import canonical, looks_secret, wrap_data
from .schema import first_error
from .tokens import is_person
from .values import SettingView, full_name, platform_name
from .values import say as in_words

log = logging.getLogger("kit.chat")

MAX_MESSAGE = 4000
UNDO_FOR = timedelta(hours=24)
STEP = 6  # messages: so long the beginning of what the model reads again stays the same (Chat.say)
PAUSE, AFTER_A_PAUSE = timedelta(hours=1), 4  # after so long, only so many of the messages before it are read again
YES = {"yes", "yes please", "confirm", "do it", "go ahead"}
NO = {"no", "no thanks", "no thank you", "cancel", "never mind", "nevermind", "don't", "dont", "do not"}
# Words that also mean "I see". They never count as a yes; the card is shown again.
HALF_YES = {"ok", "okay", "k", "kk", "y", "yep", "yeah", "yup", "sure", "fine", "alright", "all right", "good", "great"}
# The other side may have done it although no good answer came.
UNSURE = {"TIMEOUT", "UNAVAILABLE", "UPSTREAM_INVALID", "INTERNAL_ERROR"}
SECRET = ("I don't take passwords, keys or tokens in the chat. I did not keep your message and did not send it on. Please "
          "enter it on the page.")
NO_MODEL = "The AI is not set up, so I can only answer yes, no, pause, status and help. The pages work for everything."
SWITCHED_OFF = "The chat is switched off. You can switch it on in the settings. The pages work for everything."
TOLD_PRIVATE = ("A new team's meeting has that name, and I don't take it here. I did not keep the name and did not send it on. "
                "Please open Needs you and decide it there.")
BROKE = "Something went wrong. It may or may not have happened."
PRIVATE = "a new team's meeting. Open Needs you to see which one"
_FILLER = re.compile(r"^(?:please )+|(?: (?:please|right now|for now|now))+$")
_PAUSE = re.compile(r"pause(?: (?:it|(?P<what>.+)))?")
_ALL = {"everything", "all", "it all", "all of them", "all of it", "everybody", "everyone"}
_WHAT_IS = re.compile(r"\bwhat'?s\b")  # as most people type it
_STATUS = re.compile(r"(?:what is )?(?:the )?status(?: report)?(?: of (?:the )?(?P<of>.+))?|(?P<whose>.+?)(?:'s)? status")
_GOING_ON = {"what is going on", "how do things stand"}
_WAITS = {"what waits for me", "what is waiting for me", "what needs me", "what do you need from me"}
_DECIDE = {"what do i still have to decide", "what do i have to decide", "what is left to decide"}
_COST = {"what did the ai cost", "what did the ai cost this month", "what does the ai cost"}
_HAPPENED = {f"{what} {when}".strip(): days for what in ("what happened", "what has happened", "what is new")
             for when, days in (("since yesterday", 1), ("today", 0), ("", 1)) if when or what == "what is new"}
_FIRST = {"failed": 0, "public": 1, "change": 2}  # of what happened; the work of every day comes last
LISTED = 10  # things of one buddy in an answer that code gives; the rest is counted
_HELP = {"help", "help me", "what can you do", "what can i ask", "what can i say"}
EXAMPLES = ("What waits for me?", "What happened since yesterday?", "What do I still have to decide?", "What did the AI cost?")
HELP = ("Ask in your own words, or say what should change. What could do harm waits for your yes. For example:\n"
        + "\n".join(f"- {x}" for x in EXAMPLES) + '\n"Pause", "status" and "help" work at any time, also without the AI.')
_LINK = re.compile(r"https?://[^\s<>\"')\]]+", re.I)
_AT = "[%a %d %b %Y, %H:%M %z] "
WRITTEN_AT = re.compile(r"\[\w{3} \d\d \w{3} \d{4}, \d\d:\d\d [+-]\d{4}\] ")  # so a person's message begins for the model


# ---- what the chat needs
@dataclass(frozen=True)
class Turn:
    """One answer of the model. `content`: its blocks, unchanged, thinking included."""

    content: list[dict]
    stop_reason: str | None = None
    input_tokens: int = 0  # all of the prompt, cached or not
    output_tokens: int = 0
    cost_usd: float = 0.0


class Model(Protocol):
    """The program's one module that calls a model. It records and reports the use of every call."""

    def configured(self) -> bool: ...

    def converse(self, system: list[dict], messages: list[dict], tools: list[dict], *, max_output_tokens: int,
                 request_id: str) -> Turn:
        """BuddyError when there is no answer. `chat_request(model, ...)` is the body of the request."""

    def spent_usd(self, since: datetime) -> float:
        """What the chat (not the program's other work) cost since then."""


def request_options(model: str) -> dict:
    """What a chat request needs beside model, system, messages, tools and max_tokens: little thinking, because thinking
    counts as output and an answer has only a few hundred tokens."""
    if model.startswith("claude-haiku-4-5"):
        return {}
    options: dict = {"output_config": {"effort": "low"}}
    if model.startswith("claude-sonnet-5-5"):
        options["thinking"] = {"type": "between_tools"}
    return options


def answer_limit(model: str, tokens: int) -> int:
    """`max_tokens` for an answer of so many tokens. What a model thinks before it answers counts against the same limit, and
    an answer that is cut off is paid for and no use: so one that thinks gets room for it."""
    options = request_options(model)
    return tokens + (2000 if options and "thinking" not in options else 0)


def chat_request(model: str, system: list[dict], messages: list[dict], tools: list[dict], *, max_output_tokens: int) -> dict:
    """The whole body of a chat request. Two things are kept ready by the provider for some minutes, and cost a twentieth
    when they are read again: the tools with the rules (`system` carries that mark), and the conversation as far as it
    goes, which the next step of an answer and the person's next message send again (the mark here goes to the last
    block). It holds only as long as nothing before it changes by a single byte."""
    return {"model": model, "max_tokens": answer_limit(model, max_output_tokens), "system": system, "messages": messages,
            "tools": tools, "cache_control": {"type": "ephemeral"}, **request_options(model)}


def read_turn(model: str, answer: Mapping) -> Turn:
    """A Messages API answer as a Turn, with its price."""
    try:
        used = answer["usage"]
        fresh, out = int(used["input_tokens"]), int(used["output_tokens"])
        read, written = int(used.get("cache_read_input_tokens") or 0), int(used.get("cache_creation_input_tokens") or 0)
        content = answer["content"]
        if not isinstance(content, list):
            raise TypeError
    except (KeyError, TypeError, ValueError):
        raise BuddyError("UPSTREAM_INVALID", "The model's answer was not understood.") from None
    cost = prices.cost_usd(model, input_tokens=fresh, output_tokens=out, cache_read_tokens=read, cache_write_tokens=written)
    return Turn(content, answer.get("stop_reason"), fresh + read + written, out, cost)


@dataclass(frozen=True)
class ChatConfig:
    """The stored settings of the chat, read before each message. A cap of None is switched off."""

    enabled: bool = True
    daily_cap_usd: float | None = 1.0
    monthly_cap_usd: float | None = 10.0
    max_rounds: int = 6
    max_output_tokens: int = 700
    history_turns: int = 12
    max_changes_message: int = 5
    max_changes_hour: int = 30
    confirm_minutes: int = 10

    @classmethod
    def from_values(cls, values: Mapping[str, Any]) -> ChatConfig:
        """From stored settings named `chat_<field>`. A missing one keeps the starting value; an empty cap is no cap."""
        return cls(**{f.name: values[f"chat_{f.name}"] for f in fields(cls) if f"chat_{f.name}" in values})


def chat_settings(values: Mapping[str, Any] | None = None, *, model: str = "claude-sonnet-5-5", daily_cap_usd: float = 1.0,
                  monthly_cap_usd: float = 10.0) -> list[SettingView]:
    """The chat's settings, ready for a program's own list. `values`: the stored ones; the arguments are the starting
    values."""
    def one(key: str, kind: str, default: Any, label: str, help: str, **more: Any) -> SettingView:
        value = default if values is None or key not in values else values[key]
        return SettingView(key=key, label=label, help=help, group="Chat", type=kind, value=value, default=default,
                           **{"risk": 1, "advanced": True} | more)

    cap = {"unit": "$", "min": 0, "max": 10_000, "advanced": False, "risk": 2, "quieter": "lower", "none_label": "no limit",
           "owner_choice": True}
    return [
        one("chat_enabled", "bool", True, "Chat", "On: you can ask questions and change things in words. Off: only the "
            "pages work.", advanced=False, aliases=("chatbot", "assistant")),
        one("chat_model", "choice", model, "Chat: model", "The AI model that answers. A cheaper one is usually enough to "
            "look things up and for simple changes; a dearer one understands long requests better and uses up the limit sooner.", choices=tuple((c["value"], c["label"]) for c in prices.choices()), risk=2,
            advanced=False, owner_choice=True, aliases=("which AI",)),
        one("chat_daily_cap_usd", "float", daily_cap_usd, "Chat: limit per day", "The most the chat may cost in one day. "
            "At the limit it stops until tomorrow; everything else goes on.", aliases=("daily budget", "daily cap"), **cap),
        one("chat_monthly_cap_usd", "float", monthly_cap_usd, "Chat: limit per month", "The most the chat may cost in one "
            "month. At the limit it stops until the next month; everything else goes on.",
            aliases=("monthly budget", "monthly cap", "spending limit"), **cap),
        one("chat_max_rounds", "int", 6, "Chat: steps per question", "How often the AI may look something up before it "
            "has to answer.", min=1, max=12),
        one("chat_max_output_tokens", "int", 700, "Chat: length of an answer", "The longest answer in one step. 700 is "
            "about 500 words.", min=200, max=4000, unit="tokens"),
        one("chat_history_turns", "int", 12, "Chat: messages it remembers", "How many of the last messages the AI reads "
            f"again. After a pause of an hour only the last {AFTER_A_PAUSE}. More costs more.", min=0, max=50, unit="messages"),
        one("chat_max_changes_message", "int", 5, "Chat: changes per message", "The most changes one message may make. "
            "Pausing is never limited.", min=1, max=50, quieter="lower", risk=2),
        one("chat_max_changes_hour", "int", 30, "Chat: changes per hour", "The most changes the chat may make for one "
            "person in an hour. Pausing is never limited.", min=1, max=500, quieter="lower", risk=2),
        one("chat_confirm_minutes", "int", 10, "Chat: how long a question waits", "After this time a yes no longer counts "
            "and you have to ask again.", min=1, max=10, unit="minutes"),
        one("chat_keep_days", "int", 90, "Chat: how long messages are kept", "Older messages are deleted.", min=1, max=3650,
            unit="days"),
    ]


@dataclass
class Answer:
    """What the page shows. `text`: the words. `card`: {id, steps, yes, no, expires_at}, the buttons of a question that
    waits. `done`: [{text, undo}], `undo` the id of the card that takes it back. `choices`: [{label, say}], buttons that
    send `say` as the person's next message. `links`: [{label, url}]."""

    text: str = ""
    card: dict | None = None
    done: list[dict] = field(default_factory=list)
    choices: list[dict] = field(default_factory=list)
    links: list[dict] = field(default_factory=list)
    configured: bool = True
    capped: bool = False
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    note: str = ""  # card, results and links as plain text, without private titles

    @property
    def plain(self) -> str:
        """All of it as one text, for a program that shows only text."""
        return "\n\n".join(part for part in (self.text, self.note) if part)

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("text", "card", "done", "choices", "links", "configured", "capped")}


# ---- one message
@dataclass
class _Run:
    who: Who
    chat: str
    config: ChatConfig
    now: datetime
    message: str = ""
    may_change: bool = True
    keep: bool = True
    earlier: list[str] = field(default_factory=list)  # what the person wrote before, newest first
    answer: Answer = field(default_factory=Answer)
    steps: list[dict] = field(default_factory=list)  # they wait for a yes
    notes: list[str] = field(default_factory=list)
    left_out: int = 0
    changes: int = 0
    seen: str = ""  # everything the tools said: links may come from here
    private: dict[str, Private | None] = field(default_factory=dict)
    tools: dict[str, dict] = field(default_factory=dict)  # by name, as the model was offered them


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace(",", " ").replace("\u2019", "'")).strip().rstrip(".!").strip().lower()


def _digest(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text).strip().encode()).hexdigest()


def _sentence(text: str) -> str:
    text = text.strip()
    return text if not text or text[-1] in ".!?:" or _LINK.fullmatch(text.split()[-1]) else f"{text}."


def _of_now(history: list[Message], now: datetime) -> list[Message]:
    """What belongs to this conversation: the messages since the last long pause, and the end of the one before it."""
    times = [*(m.at for m in history), now]
    for n in range(len(history), 0, -1):
        if times[n] and times[n - 1] and times[n] - times[n - 1] > PAUSE:
            return history[max(0, n - AFTER_A_PAUSE):]
    return history


def _now_is(row: Mapping) -> str:
    """The value of a setting in words, from what its console gave."""
    view = SettingView(row["key"], row["label"], "", "", row["type"], row["value"], None, unit=row.get("unit"),
                       choices=tuple((c["value"], c["label"]) for c in row["choices"] or ()), none_label="no limit")
    return in_words(view, row["value"])


def _listing(head: str, lines: list[str], count: int) -> str:
    more = [f"- and {count - LISTED} more"] if count > LISTED else []
    return "\n".join([head, *(f"- {line}" for line in lines[:LISTED]), *more])


def _says(text: str, words: set[str]) -> bool:
    return any(re.search(rf"(?<!\w){re.escape(w.lower())}(?!\w)", text.lower()) for w in words if w)


class Chat:
    """`config()` gives the stored settings. `clock()` gives the time in the owner's zone: the day and the month of the
    caps begin there. `about`: lines for the model that only this program knows. `always_ask()`: actions that wait for a
    yes although they could run at once, also a pause that was typed."""

    def __init__(self, backend: Backend, model: Model, store: ChatStore, *, config: Callable[[], ChatConfig], name: str,
                 about: str = "", extra_tools: Sequence[ExtraTool] = (), clock: Callable[[], datetime] = utcnow,
                 known_names: Callable[[], Sequence[str]] = tuple, always_ask: Callable[[], Sequence[str]] = tuple) -> None:
        self.backend, self.model, self.store = backend, model, store
        self.config, self.name, self.about = config, name, about
        self.extra = {t.name: t for t in extra_tools}
        self.clock, self.known_names, self.always_ask = clock, known_names, always_ask
        raw = (Path(__file__).parent / "prompts" / "chat.md").read_text(encoding="utf-8")
        head, self._prompt = raw.split("\n", 1)
        self.prompt_version = int(head.removeprefix("version:"))
        definitions(self.backend.members(), extra_tools)  # raises now when two tools have one name

    # ================================================================ the doors
    def say(self, message: str, *, person: str, chat: str, request_id: str) -> Answer:
        """A message on the page. `person`: user:<login>, the signed-in person. `chat`: the id of this conversation."""
        run = self._start(message, person, chat, request_id)
        if run is None:
            return self._refuse_secret()
        count = run.config.history_turns
        # A few more than `count`, so that the first of them changes only now and then: one that goes with every
        # message would make all that follows it new to the provider.
        more = max(0, self.store.count_messages(chat, person) - count) % STEP if count else 0
        history = self.store.last_messages(chat, person, max(count + more, 1))
        shown = history[-1].card_id if history and history[-1].role == "assistant" else None
        return self._answer(run, _of_now(history, run.now) if count else [], shown)

    def click(self, card_id: str, choice: str, *, person: str, chat: str, request_id: str) -> Answer:
        """A button of a card: `yes`, `no` or `undo`."""
        card = self.store.card(card_id)
        if card is None or (card.person, card.chat) != (person, chat):
            raise BuddyError("NOT_FOUND", "There is no such question.")
        if choice not in ("yes", "no", "undo") or (card.kind == "undo") != (choice == "undo") or card.kind == "done":
            raise BuddyError("INVALID_INPUT", "That is not one of its buttons.")
        run = _Run(Who(person, "chat", request_id), chat, self.config(), self.clock(),
                   message={"yes": "Yes", "no": "No", "undo": "Undo"}[choice])
        if choice == "undo":
            return self._undo(run, card)
        return self._yes(run, card) if choice == "yes" else self._no(run, card)

    def tool(self, input: Mapping, claims: Mapping, conversation: Mapping | None, request_id: str) -> dict:
        """The `chat` tool: another program asks. Its own history is used and no message is stored. A yes counts, and
        anything can be changed, only when a person is behind the call. Answers the envelope."""
        message = input.get("message") if isinstance(input, Mapping) else None
        if not isinstance(message, str) or not message.strip():
            raise BuddyError("INVALID_INPUT", "A message is needed.")
        claims, conversation = dict(claims), conversation or {}
        actor = str(claims.get("sub") or "")
        run = self._start(message, actor, f"tool:{conversation.get('id') or actor}"[:200], request_id)
        if run is None:
            return result.ok({"text": self._refuse_secret().plain}, request_id=request_id)
        run.keep, run.may_change = False, is_person(claims)
        history = []
        for m in conversation.get("history") or []:
            text = m.get("text") if isinstance(m, Mapping) else None
            if isinstance(text, str) and text.strip() and m.get("role") in ("user", "assistant"):
                hidden = looks_secret(text, self.known_names())
                history.append(Message(m["role"], "(left out: it looked like a secret)" if hidden else text))
        shown = None
        if history and history[-1].role == "assistant" and run.may_change:
            seen = _digest(history[-1].text)
            shown = next((c.id for c in self.store.open_cards(run.chat, actor, run.now) if c.shown == seen), None)
        count = run.config.history_turns
        answer = self._answer(run, history[-count:] if count else [], shown)
        if not answer.configured or (answer.capped and not answer.done and not answer.card):
            return result.abstain(answer.plain, request_id=request_id)
        return result.ok({"text": answer.plain}, request_id=request_id, usage={
            "model_calls": answer.model_calls, "input_tokens": answer.input_tokens, "output_tokens": answer.output_tokens})

    # ================================================================ before the model
    def _start(self, message: str, person: str, chat: str, request_id: str) -> _Run | None:
        """None when the message holds a secret: then it is not stored and not sent anywhere."""
        if not message.strip():
            raise BuddyError("INVALID_INPUT", "A message is needed.")
        if looks_secret(message, self.known_names()):
            return None
        if len(message) > MAX_MESSAGE:
            raise BuddyError("INVALID_INPUT", f"That message is too long (at most {MAX_MESSAGE} characters).")
        if not request_id:
            raise BuddyError("INVALID_INPUT", "A message needs a request id.")
        return _Run(Who(person, "chat", request_id), chat, self.config(), self.clock(), message=message.strip())

    def _pages(self) -> list[dict]:
        return [{"label": m.name, "url": m.page_url} for m in self.backend.members() if m.page_url]

    def _refuse_secret(self) -> Answer:
        links = self._pages()
        return Answer(text=SECRET, links=links, note="\n".join(f"{x['label']}: {x['url']}" for x in links))

    def _answer(self, run: _Run, history: list[Message], shown: str | None) -> Answer:
        word = _norm(run.message)
        if run.may_change:
            if (answer := self._by_word(run, word, shown)) is not None:
                return answer
            if (answer := self._pause(run, word)) is not None:
                return answer
        if named := self._hide_private(run, history):
            run.answer.links = [{"label": m.name, "url": m.page_url} for m in named if m.page_url]
            return self._finish(run, TOLD_PRIVATE)
        run.earlier = [m.text for m in reversed(history) if m.role == "user"]
        if not run.config.enabled:
            run.answer.configured = False
            return self._finish(run, SWITCHED_OFF)
        if (answer := self._without_the_model(run, _WHAT_IS.sub("what is", _FILLER.sub("", word.rstrip(" ?"))))) is not None:
            return answer
        if not self.model.configured():
            run.answer.configured = False
            return self._finish(run, NO_MODEL)
        return self._finish(run, self._loop(run, history))

    def _hide_private(self, run: _Run, history: list[Message]) -> list[Member]:
        """Private titles are taken out of what the person wrote and of what was said before. Answers whose meeting this
        message names. A buddy that does not say what is private does not stop the chat about the others."""
        named = []
        for member in self.backend.members():
            if (private := self._private(run, member.id)) is None:
                continue
            if private.told(run.message):
                named.append(member)
                run.message = private.hide(run.message)
            history[:] = [replace(m, text=private.hide(m.text), note=private.hide(m.note)) for m in history]
        return named

    def _by_word(self, run: _Run, word: str, shown: str | None) -> Answer | None:
        """Yes and no, answered by code. None: the message is for the model, which cannot say yes to anything."""
        if word not in YES | NO | HALF_YES:
            return None
        cards = self.store.open_cards(run.chat, run.who.id, run.now)
        only = cards[0] if len(cards) == 1 and cards[0].id == shown else None
        if word in NO:
            return self._no(run, only) if only else None
        if word in HALF_YES:
            if only is None:
                return None
            run.answer.card = self._shown(only)
            return self._finish(run, 'Nothing has happened yet. Press the button, or write "yes".', again=only)
        if only:
            return self._yes(run, only)
        if cards:
            why = "More than one question is open" if len(cards) > 1 else "That question is not the last thing I showed you"
            return self._finish(run, f"I did nothing. {why}. Please press the button on the one you mean.")
        old = self.store.card(shown) if shown else None
        if old is not None and old.kind == "yes" and old.state == "open":
            return self._finish(run, "That question is too old, so I did nothing. Please ask me again.")
        return None

    def _pause(self, run: _Run, word: str) -> Answer | None:
        """Pausing works without the model: also at the cost limit, and when the AI does not answer."""
        found = _PAUSE.fullmatch(_FILLER.sub("", word))
        if found is None:
            return None
        members = [m for m in self.backend.members() if m.can_pause]
        what = (found["what"] or "").removeprefix("the ")
        if what and what not in _ALL:
            members = [m for m in members if what in {m.id.lower(), m.name.lower(), *(w.lower() for w in m.words)}]
            if not members:
                return None
        elif not what and len(members) > 1:
            run.answer.choices = [{"label": m.name, "say": f"Pause {m.name}"} for m in members] + [
                {"label": "All of them", "say": "Pause everything"}]
            return self._finish(run, "Which one shall I pause?")
        lines = []
        for m in members:
            try:
                out = self._change(run, m, "console_run", {"action": "pause", "input": {}}, "Pause")
                lines.append(None if "done" in out else f"{m.name}: {out.get('error') or 'this needs your yes.'}")
            except BuddyError as exc:
                if exc.code == "NOT_FOUND" and len(members) == 1:
                    return None
                lines.append(f"{m.name} did not answer, so I do not know if it is paused. I will not try again by myself."
                             if exc.code in UNSURE else f"{m.name}: {exc.message}")
            except Exception:  # noqa: BLE001 - one broken buddy must not keep the others running
                log.exception("the pause of %s failed", m.id)
                lines.append(f"{m.name}: something went wrong, so I do not know if it is paused.")
        said = [line for line in lines if line]
        return self._finish(run, "\n".join(said) if said else "Paused." if len(members) == 1 else "All paused.")

    def _without_the_model(self, run: _Run, word: str) -> Answer | None:
        """How things stand, what one can ask, and the questions that the pages offer themselves: said by code, so they cost
        nothing and also work at the limit. Any other words are for the model."""
        if word in _HELP:
            run.answer.choices = [{"label": x, "say": x} for x in (*EXAMPLES, "Status")]
            return self._finish(run, HELP)
        if word in _COST:
            said = self.backend.costs(30).get("sentence")
            return self._finish(run, said, told=True) if said else None
        members, tell = list(self.backend.members()), {
            **dict.fromkeys(_WAITS, self._waiting), **dict.fromkeys(_DECIDE, self._undecided),
            **dict.fromkeys(_GOING_ON, self._status),
            **{asked: partial(self._happened, days) for asked, days in _HAPPENED.items()}}.get(word)
        if tell is None:
            found = _STATUS.fullmatch(word)
            what = found and (found["of"] or found["whose"] or "").removeprefix("the ")
            members = [m for m in members if not what or what in _ALL or what in {
                m.id.lower(), m.name.lower(), *(w.lower() for w in m.words)}]
            if found is None or not members:
                return None
            tell = self._status
        return self._finish(run, "\n".join(self._named({"buddy": m.id}, self._told_by(run, m, tell)) for m in members), told=True)

    def _told_by(self, run: _Run, member: Member, tell: Callable[[_Run, Member], str]) -> str:
        """These words are kept, so no private title is among them, whichever buddy tells about it."""
        try:
            text = tell(run, member)
            for private in [self._private(run, m.id) for m in self.backend.members()]:
                text = private.hide(text) if private else text
            return text
        except BuddyError as exc:
            return _sentence(exc.message)
        except Exception:  # noqa: BLE001 - one broken buddy must not hide the others
            log.exception("%s could not be asked how it is", member.id)
            return "Something went wrong, so I do not know how it is."

    def _status(self, run: _Run, member: Member) -> str:
        now = self.backend.call(member.id, "console_overview", {}, run.who)
        waiting, warnings = now["inbox_count"], now["warnings"]
        said = [_sentence(now["state_text"]), *(_sentence(w["text"]) for w in warnings[:3])]
        if len(warnings) > 3:
            said.append(f"{len(warnings) - 3} more warnings are on its page.")
        if waiting:
            said.append("1 thing waits for you." if waiting == 1 else f"{waiting} things wait for you.")
        return " ".join(said)

    def _waiting(self, run: _Run, member: Member) -> str:
        out = self.backend.call(member.id, "console_inbox", {"limit": LISTED}, run.who)
        if not out["items"]:
            return "Nothing waits for you."
        if member.page_url:
            run.answer.links.append({"label": member.name, "url": member.page_url})
        n = out["total"]
        return _listing("1 thing waits for you." if n == 1 else f"{n} things wait for you.", [
            f"{PRIVATE}." if i["private_title"] else f"{full_name(i['title'], i.get('platform'))}: {_sentence(i['why'])}"
            for i in out["items"]], n)

    def _happened(self, days: int, run: _Run, member: Member) -> str:
        """What failed first, then what went out. A line that comes again and again is told once."""
        since = (run.now - timedelta(days=days)).replace(hour=0, minute=0, second=0, microsecond=0)
        rows, cursor = [], None
        while len(rows) < 250:
            out = self.backend.call(member.id, "console_activity", {
                "since": since.isoformat(), **({"cursor": cursor} if cursor else {})}, run.who)
            rows += out["entries"]
            if not (cursor := out["next_cursor"]):
                break
        when = "since yesterday" if days else "today"
        if not rows:
            return f"Nothing happened {when}."
        times, newest = Counter(e["text"] for e in rows), {e["text"]: e for e in reversed(rows)}
        lines = [f"{_sentence(e['text'])} ({f'{times[text]} times' if times[text] > 1 else self._at(run, e['at'])})"
                 for text, e in sorted(newest.items(), key=lambda x: (_FIRST.get(x[1]["kind"], 3), rows.index(x[1])))]
        if len(lines) > LISTED and member.page_url:
            run.answer.links.append({"label": member.name, "url": member.page_url})
        many = "1 thing" if len(rows) == 1 else f"{'More than ' if cursor else ''}{len(rows)} things"
        return _listing(f"{many} happened {when}.", lines, len(lines))

    @staticmethod
    def _at(run: _Run, at: str) -> str:
        """In the owner's zone: "Tue 09:05"."""
        return datetime.fromisoformat(at).astimezone(run.now.tzinfo).strftime("%a %H:%M")

    def _undecided(self, run: _Run, member: Member) -> str:
        rows = [s for s in every_setting(self.backend, member.id, {}, run.who) if s.get("owner_choice") and not s.get("chosen")]
        if not rows:
            return "Nothing is left to decide."
        return _listing("1 choice is open." if len(rows) == 1 else f"{len(rows)} choices are open.", [
            f"{full_name(s['label'], s['platform'])}: {_now_is(s)}." for s in rows], len(rows))

    # ================================================================ the loop
    def _capped(self, config: ChatConfig, now: datetime) -> str | None:
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        for cap, since, name, until in (
                (config.monthly_cap_usd, day.replace(day=1), "Chat: limit per month", "the next month"),
                (config.daily_cap_usd, day, "Chat: limit per day", "tomorrow")):
            if cap is not None and self.model.spent_usd(since) >= cap:
                return (f"The chat has used up its limit of ${cap:.2f}, so I stop until {until}. You can change it in the "
                        f'setting "{name}". The pages work as before, and "pause" still works here.')
        return None

    def _system(self, run: _Run) -> list[dict]:
        """The rules, the same for every message. They are kept ready together with the tools, which stand before them.
        What a program says about itself is data like all its other words: it may be a program that anybody registered."""
        lines = "\n".join(f"- {m.id} ({m.name}): {m.summary}".rstrip(": ") for m in self.backend.members())
        rules = self._prompt.strip().replace("{name}", self.name).replace("{about}", self.about).replace("{buddies}", wrap_data(lines))
        return [{"type": "text", "text": rules, "cache_control": {"type": "ephemeral"}}] + ([] if run.may_change else [
            {"type": "text", "text": "No signed-in person is behind this message: you can only read. Changes are made on "
                                     "the page."}])

    @staticmethod
    def _told(run: _Run, m: Message) -> dict:
        """A message as the model reads it, in the same words each time it is sent again. So the time stands here, at what
        the person wrote, and not in the rules: there it would make the whole conversation new with every message."""
        text = f"{m.text}\n{wrap_data(m.note)}".strip() if m.note else m.text
        if m.role == "user" and m.at is not None:
            text = m.at.astimezone(run.now.tzinfo).strftime(_AT) + text
        return {"role": m.role, "content": text}

    def _loop(self, run: _Run, history: list[Message]) -> str:
        """The model asks for tools, we run them, until it answers in words. Returns those words."""
        messages = [self._told(run, m) for m in history if m.text or m.note]
        while messages and messages[0]["role"] != "user":
            messages.pop(0)
        messages.append(self._told(run, Message("user", run.message, at=run.now)))
        system, tools = self._system(run), definitions(self.backend.members(), list(self.extra.values()))
        run.tools = {t["name"]: t for t in tools}
        reader, out = Reader(self.backend, run.who), run.answer
        for n in range(max(1, run.config.max_rounds)):
            if capped := self._capped(run.config, run.now):
                out.capped = True
                return capped
            try:
                turn = self.model.converse(system, messages, tools, max_output_tokens=run.config.max_output_tokens,
                                           request_id=str(uuid.uuid5(uuid.NAMESPACE_OID, f"{run.who.request_id}:{n}")))
            except BuddyError as exc:
                return f"I could not use the AI just now: {_sentence(exc.message)}"
            out.model_calls += 1
            out.input_tokens += turn.input_tokens
            out.output_tokens += turn.output_tokens
            out.cost_usd += turn.cost_usd
            text = "".join(b.get("text", "") for b in turn.content if b.get("type") == "text").strip()
            uses = [b for b in turn.content if b.get("type") == "tool_use"]
            if turn.stop_reason == "max_tokens":  # a tool call may be cut in half: none of them runs
                return f"{text} (My answer was cut short.)" if text else "That got too long. Please ask for less at once."
            if turn.stop_reason == "refusal":
                return text or "I can't help with that."
            if not uses or turn.stop_reason not in (None, "tool_use"):
                return text
            if question := self._which(run, uses):
                return question
            steps, results, only_cards = len(run.steps), [], True
            for use in uses:
                said, bad, on_card = self._use(run, reader, str(use.get("name", "")), use.get("input"))
                only_cards = only_cards and on_card
                run.seen += said
                results.append({"type": "tool_result", "tool_use_id": use["id"], "content": wrap_data(said)}
                               | ({"is_error": True} if bad else {}))
            if len(run.steps) > steps and only_cards and "?" not in run.message:
                return ""  # the card says it all; another round would only cost
            messages.append({"role": "assistant", "content": turn.content})
            messages.append({"role": "user", "content": results})
        return f"I stopped after {run.config.max_rounds} steps. Please ask for a smaller part."

    def _use(self, run: _Run, reader: Reader, name: str, given: Any) -> tuple[str, bool, bool]:
        """(result, whether it is an error, whether it went on the card)."""
        name = name if name in run.tools else name.lower()
        given = given if given is not None else {}
        if name not in run.tools:
            return f"There is no tool {name[:60]}.", True, False
        if wrong := first_error(run.tools[name]["input_schema"], given):
            return f"The input does not fit: {wrong}.", True, False
        try:
            if name in self.extra:
                return fit(self.extra[name].run(given, run.who.id), max_rows=ROWS_TOLD), False, False
            if name not in ("change_setting", "run_action"):
                return getattr(reader, name)(given), False, False
            member = self._member(given)
            if name == "change_setting":
                out = self._change_setting(run, member, given)
            else:
                out = self._change(run, member, "console_run",
                                   {"action": given["action"], "input": given.get("input") or {}}, None)
            return canonical(out), "error" in out, "waiting_for_yes" in out
        except BuddyError as exc:
            said = exc.message
            if exc.code in UNSURE and name in ("change_setting", "run_action"):
                said = f"{said} It may or may not have happened."
            return canonical({"error": said}), True, False
        except Exception:  # noqa: BLE001 - one broken answer must not end the conversation
            log.exception("the chat tool %s failed", name)
            return canonical({"error": BROKE if name in ("change_setting", "run_action") else "That did not work."}), True, False

    def _member(self, given: Mapping) -> Member:
        members = {m.id: m for m in self.backend.members()}
        return members[given["buddy"]] if len(members) > 1 else next(iter(members.values()))

    # ================================================================ which one?
    def _which(self, run: _Run, uses: list[dict]) -> str | None:
        """The same name exists twice and the person did not say which: ask, whatever the model chose. Nothing of this
        round runs then."""
        members, targets = list(self.backend.members()), []
        for use in uses:
            given = use.get("input")
            if use.get("name") not in ("change_setting", "run_action") or not isinstance(given, Mapping):
                continue
            member = next((m for m in members if m.id == given.get("buddy")), members[0] if len(members) == 1 else None)
            thing = given.get("key" if use["name"] == "change_setting" else "action")
            if member and isinstance(thing, str):
                targets.append((use["name"], member, thing))
        if not run.may_change:
            return None
        taken = {(kind, m.id, thing) for kind, m, thing in targets}
        for kind, member, thing in targets:
            same = self._namesakes(run, members, kind, member, thing)
            others = [c for c in same if (kind, c[0].id, c[1]) not in taken]
            if not others:
                continue
            mine = next(c for c in same if (c[0].id, c[1]) == (member.id, thing))
            shared = set.intersection(*(c[3] for c in same))
            for text in (run.message, *run.earlier[:3]):
                named = [c for c in same if _says(text, c[3] - shared)]
                if named:
                    break
            chosen = [c for c in same if c not in others]
            if mine in named and all(c in chosen for c in named):
                continue
            asked = named if len(named) > 1 else same
            run.answer.choices = [{"label": c[2], "say": f"{c[2]}: {run.message}"} for c in asked]
            if len(chosen) > 1:  # "all of them" left some out: perhaps these were meant
                some = ", ".join(c[2] for c in chosen)
                run.answer.choices.append({"label": some, "say": f"{some}: {run.message}"})
            run.answer.choices.append({"label": "All of them", "say": f"All of them: {run.message}"})
            return f"{mine[4]} exists more than once. Which one do you mean: {', '.join(c[2] for c in asked)}?"
        return None

    def _namesakes(self, run: _Run, members: list[Member], kind: str, member: Member, thing: str) -> list[tuple]:
        """[(buddy, key or id, how to name it, the words a person uses for it, label)] of everything with this name."""
        try:
            if kind == "run_action":
                found = [(m, a["id"], None, a["label"]) for m in members
                         for a in self._look(run, m, "console_actions", {"q": thing}, "actions") if a["id"] == thing]
            else:
                rows = self.backend.call(member.id, "console_settings", {"keys": [thing]}, run.who)["settings"]
                if not rows:
                    return []
                label = rows[0]["label"]
                found = [(m, s["key"], s["platform"], s["label"]) for m in members
                         for s in self._look(run, m, "console_settings", {"q": label, "limit": 50}, "settings")
                         if s["label"].lower() == label.lower() or s["key"] == thing]
        except BuddyError:
            return []  # the change itself will say what is wrong
        if not any((m.id, key) == (member.id, thing) for m, key, _, _ in found):
            return []
        several = len({m.id for m, *_ in found}) > 1
        # Two names in one place cannot be told apart by asking where; the one that was chosen stands for both.
        out, places = [], {(m.id, platform) for m, key, platform, _ in found if (m.id, key) == (member.id, thing)}
        for m, key, platform, label in found:
            if (m.id, key) != (member.id, thing):
                if (m.id, platform) in places:
                    continue
                places.add((m.id, platform))
            name = platform_name(platform) or (m.name if several else "In general")
            if platform and several and len({x[0].id for x in found if x[2] == platform}) > 1:
                name = f"{m.name}, {name}"
            out.append((m, key, name, {m.id, m.name, *m.words, name, *([platform] if platform else [])}, label))
        return out

    def _look(self, run: _Run, member: Member, tool: str, input: dict, name: str) -> list[dict]:
        try:
            return self.backend.call(member.id, tool, input, run.who)[name]
        except BuddyError:  # it does not answer; it cannot be changed either
            return []

    # ================================================================ changes
    def _change_setting(self, run: _Run, member: Member, given: Mapping) -> dict:
        rows = self.backend.call(member.id, "console_settings", {"keys": [given["key"]]}, run.who)["settings"]
        if not rows:
            return {"error": "There is no such setting. Look it up with find_settings."}
        row, map_key = rows[0], given.get("map_key")
        old = row["value"]
        if row["type"] == "bool_map":
            names = list(old or {})
            map_key = next((n for n in names if n.lower() == (map_key or "").strip().lower()), None)
            if map_key is None:
                some = ", ".join(names[:30]) + (f" and {len(names) - 30} more" if len(names) > 30 else "")
                return {"error": f"Name one entry with map_key. There are: {some or 'none yet'}."}
            old = old[map_key]
        if too_long(old):
            return {"error": "This list is too long for the chat: entries nobody has read here would be lost. It is changed on the page."}
        input = {"key": row["key"], "value": given["value"], "expected_old": old, "reason": "Asked in the chat"}
        if given.get("reason"):
            input["reason"] = f"Asked in the chat: {given['reason']}"[:500]
        if map_key is not None:
            input["map_key"] = map_key
        return self._change(run, member, "console_set_setting", input, full_name(row["label"], row["platform"], map_key))

    def _private(self, run: _Run, buddy: str) -> Private | None:
        """The private items of a buddy, read once a message, before anything is changed: afterwards an item may be gone
        from the inbox. None: they could not be read, and then everything is private."""
        if buddy not in run.private:
            try:
                run.private[buddy] = private_names(self.backend, buddy, run.who)
            except Exception as exc:  # noqa: BLE001 - whatever went wrong, nobody knows what is private
                log.warning("the inbox of %s could not be read: %s", buddy, type(exc).__name__)
                run.private[buddy] = None
        return run.private[buddy]

    def _tells(self, run: _Run, buddy: str, text: str) -> bool:
        """Whether these words of a buddy may not be stored or sent to a model."""
        private = self._private(run, buddy)
        return private is None or private.told(text)

    def _change(self, run: _Run, member: Member, tool: str, input: dict, label: str | None,
                private: bool = False) -> dict:
        """One change: preview it, then run it, put it on the card, or give the link. The result is for the model."""
        if not run.may_change:
            return {"error": "Only a signed-in person can change something. It is done on the page."}
        quiet = input.get("action") == "pause"
        if not quiet:
            if run.changes >= run.config.max_changes_message:
                run.left_out += 1
                return {"error": f"Left out: one message makes at most {run.config.max_changes_message} changes."}
            made = self.store.count_changes(run.who.id, run.now - timedelta(hours=1)) + len(run.steps)
            if made >= run.config.max_changes_hour:
                return {"error": f"The chat makes at most {run.config.max_changes_hour} changes an hour. The page has no "
                                 "such limit."}
        if not quiet:  # a pause does not wait for the inbox: only our own words about it are kept
            items = self._private(run, member.id)
            private = private or items is None or ("action" in input and items.asked(input.get("input")))
        try:
            told = self.backend.call(member.id, tool, {**input, "preview": True}, run.who)
            risk, effect = told.get("risk", 2), _sentence(told["effect_text"])
            if risk < 2 and input.get("action") in self.always_ask():
                risk = 2
            private = private or ((not quiet or risk >= 2) and self._tells(run, member.id, effect))
            if risk >= 3:
                if member.page_url and all(x["url"] != member.page_url for x in run.answer.links):
                    run.answer.links.append({"label": member.name, "url": member.page_url})
                run.notes.append(self._named({"buddy": member.id}, PRIVATE if private else effect))
                return {"only_on_its_page": PRIVATE if private else effect, "link": member.page_url}
            step = {"buddy": member.id, "tool": tool, "input": input, "label": label or self._label(run, member, input),
                    "text": None if private else effect, "risk": risk, "state_token": told["state_token"]}
            if risk >= 2:
                same = [i for i, s in enumerate(run.steps) if self._target(s) == self._target(step)]
                if same:  # the model corrected itself
                    run.steps[same[0]] = step | {"shown": effect}
                else:
                    run.steps.append(step | {"shown": effect})
                    run.changes += 1
                return {"waiting_for_yes": PRIVATE if private else effect}
            id = uuid.uuid5(uuid.NAMESPACE_OID, canonical([run.who.request_id, member.id, tool, input]))
            out = self.backend.call(member.id, tool, {**input, "preview": False}, self._as(run, str(id)))
        except BuddyError as exc:
            if private or (quiet and exc.code in UNSURE) or self._tells(run, member.id, exc.message):
                raise BuddyError(exc.code, "It did not answer as it should." if exc.code in UNSURE else
                                 "It was refused. The reason is on the page, under Needs you.") from None
            raise
        run.changes += 0 if quiet else 1
        said = self._did(run, step | {"shown": effect}, out, count=not quiet)
        return {"done": said} | ({"undo": "the person has a button for it"} if run.answer.done[-1]["undo"] else {})

    @staticmethod
    def _target(step: Mapping) -> str:
        input = step["input"]
        return canonical([step["buddy"], step["tool"], [input["key"], input.get("map_key")] if "key" in input else input])

    @staticmethod
    def _as(run: _Run, request_id: str) -> Who:
        return Who(run.who.id, run.who.where, request_id)

    def _label(self, run: _Run, member: Member, input: Mapping) -> str:
        rows = self._look(run, member, "console_actions", {"q": input["action"]}, "actions")
        return next((a["label"] for a in rows if a["id"] == input["action"]), str(input["action"]))

    def _named(self, step: Mapping, text: str) -> str:
        """With several buddies every line says whose it is."""
        members = {m.id: m.name for m in self.backend.members()}
        return f"{members.get(step['buddy'], step['buddy'])}: {text}" if len(members) > 1 else text

    def _did(self, run: _Run, step: Mapping, out: Mapping, *, count: bool = True) -> str:
        """Note a change that happened, with its undo. Returns the words that may be stored and sent to a model."""
        private = step["text"] is None
        if step["tool"] == "console_run":
            text = _sentence(out.get("result_text") or step["shown"])
            if out.get("job_id"):
                text = f"Started. {text}" if not text.lower().startswith("started") else text
            undo = {"tool": "console_run", "input": {"action": out["undo"]["action"], "input": out["undo"]["input"]},
                    "label": f"Undo: {step['label']}"} if out.get("undo") else None
        else:
            text = step["shown"]
            old, new = out["old"], out["new"]
            undo = {"tool": "console_set_setting", "label": f"Undo: {step['label']}", "input": {
                k: v for k, v in (step["input"] | {"value": old, "expected_old": new}).items() if k != "reason"}
                    } if canonical(old) != canonical(new) else None
        if step["input"].get("action") == "pause":
            kept = "Paused."
        else:
            private = private or self._tells(run, step["buddy"], text)
            kept = "Done." if private else text
        card = Card(run.chat, run.who.id, "undo" if undo else "done", run.now, run.now + UNDO_FOR,
                    steps=[undo | {"buddy": step["buddy"], "private": private}] if undo else [],
                    state="open" if undo else "done", changes=1 if count else 0, changed_at=run.now)
        self.store.add_card(card)
        run.answer.done.append({"text": self._named(step, text), "undo": card.id if undo else None})
        run.notes.append(f"Done: {self._named(step, kept)}")
        return kept

    # ================================================================ the yes, the no, the undo
    def _yes(self, run: _Run, card: Card) -> Answer:
        if card.expires_at < run.now:
            return self._finish(run, "That question is too old, so I did nothing. Please ask me again.")
        changes = sum(1 for s in card.steps if s["input"].get("action") != "pause")
        if card.state == "open" and changes:
            made = self.store.count_changes(run.who.id, run.now - timedelta(hours=1))
            if made + changes > run.config.max_changes_hour:
                run.answer.card = self._shown(card)
                return self._finish(run, f"I did nothing yet: the chat makes at most {run.config.max_changes_hour} changes an "
                                    'hour. You can change that in the setting "Chat: changes per hour". The page has no such '
                                    "limit.", again=card)
        if not self.store.take(card.id):
            return self._finish(run, "That was already answered.")
        shown, kept, made, failed = [], [], 0, False
        many = len(card.steps) > 1
        for i, step in enumerate(card.steps, 1):
            number = f"{i}. " if many else ""
            private = step["text"] is None
            what = self._named(step, (step["text"] or step["label"]).rstrip("."))
            if failed:
                shown.append(f"{number}Not done: {what}.")
                kept.append(shown[-1])
                continue
            self._private(run, step["buddy"])
            yes = {"state_token": step["state_token"], "confirmed_by": run.who.id, "confirmed_at": run.now.isoformat()}
            try:
                out = self.backend.call(step["buddy"], step["tool"], {**step["input"], "preview": False, "confirmation": yes},
                                        self._as(run, str(uuid.uuid5(uuid.NAMESPACE_OID, f"{card.id}:{i}"))))
            except Exception as exc:  # noqa: BLE001 - whatever went wrong, the card must be closed and the rest stopped
                failed = True
                if not isinstance(exc, BuddyError):
                    log.exception("a confirmed change failed")
                    exc = BuddyError("INTERNAL_ERROR", "Something went wrong.")
                why = _sentence(exc.message)
                if exc.code in UNSURE:
                    why += " It may or may not have happened: look at its page before you try again."
                line = f"{number}{'Not sure' if exc.code in UNSURE else 'Not done'}: {what}."
                shown.append(f"{line} {why}")
                kept.append(line if private or self._tells(run, step["buddy"], exc.message) else shown[-1])
                continue
            made += 1
            said = self._did(run, step | {"shown": step["text"] or "Done."}, out, count=False)
            shown.append(f"{number}{run.answer.done[-1]['text']}")
            kept.append(f"{number}{self._named(step, said)}")
        run.notes.clear()  # the lines below say the same, in order
        self.store.close(card.id, "failed" if failed else "done", made, run.now)
        head = ("I stopped at the first one that failed." if failed else "All done.") if many else "" if failed else "Done."
        return self._finish(run, "\n".join(filter(None, [head, *shown])), kept="\n".join(filter(None, [head, *kept])))

    def _no(self, run: _Run, card: Card) -> Answer:
        if not self.store.take(card.id):
            return self._finish(run, "That was already answered.")
        self.store.close(card.id, "cancelled", 0, run.now)
        return self._finish(run, "Okay, I did not do it.")

    def _undo(self, run: _Run, card: Card) -> Answer:
        """Taking something back is a change like any other: when it makes something public again, it asks."""
        if card.expires_at < run.now or not self.store.take(card.id):
            return self._finish(run, "That can no longer be taken back here.")
        step = card.steps[0]
        member = next((m for m in self.backend.members() if m.id == step["buddy"]), None)
        try:
            if member is None:
                raise BuddyError("NOT_FOUND", "It is not there any more.")
            out = self._change(run, member, step["tool"], step["input"], step["label"], bool(step["private"]))
        except BuddyError as exc:
            self.store.close(card.id, "failed", 0, run.now)
            unsure = " It may or may not have happened." if exc.code in UNSURE else ""
            return self._finish(run, f"I could not take it back: {_sentence(exc.message)}{unsure}")
        except Exception:  # noqa: BLE001 - the card must not stay half answered
            log.exception("an undo failed")
            self.store.close(card.id, "failed", 0, run.now)
            return self._finish(run, BROKE)
        if "error" in out:
            self.store.close(card.id, "open", 0, run.now)
            return self._finish(run, out["error"])
        # Until the yes comes nothing is taken back, so the button stays good.
        self.store.close(card.id, "open" if "waiting_for_yes" in out else "done", 0, run.now)
        return self._finish(run, "Taken back." if "done" in out else "")

    # ================================================================ the answer
    def _shown(self, card: Card, steps: Sequence[Mapping] | None = None) -> dict:
        """What the page draws. Only the first time is a private title in it; it is not stored."""
        steps = steps or card.steps
        many = len(steps) > 1
        return {"id": card.id, "expires_at": card.expires_at.isoformat(), "no": "No",
                "yes": f"Yes, do all {len(steps)}" if many else
                       steps[0]["label"] if steps[0]["tool"] == "console_run" else "Yes, change it",
                "steps": [{"label": s["label"], "text": self._named(s, s.get("shown") or s["text"] or f"{PRIVATE}.")}
                          for s in steps]}

    def cards(self, *, person: str, chat: str) -> list[dict]:
        """The questions that still wait, for a page that is opened again."""
        return [self._shown(c) for c in self.store.open_cards(chat, person, self.clock())]

    def _links_only_from_us(self, run: _Run, text: str) -> str:
        """The model may name a link only when a tool or the person gave it."""
        ours = [m.page_url for m in self.backend.members() if m.page_url]

        def keep(found: re.Match) -> str:
            url = found[0].rstrip(".,;:!?")
            known = url in run.seen or url in run.message or any(
                url == o or url.startswith(o.rstrip("/") + "/") for o in ours)
            return found[0] if known else "(link left out)" + found[0][len(url):]

        return _LINK.sub(keep, text)

    def _finish(self, run: _Run, text: str, *, kept: str | None = None, again: Card | None = None, told: bool = False) -> Answer:
        """Make the card, say it in plain words, and store the two messages. `kept`: the text to store when the shown one
        holds something private. `again`: a card that is shown once more. `told`: our code put the text together from what
        the buddies say. Titles are in it, so it is stored as a note: the model reads it as data, not as its own words."""
        out, card = run.answer, again
        if run.steps:
            minutes = min(max(run.config.confirm_minutes, 1), 10)
            card = Card(run.chat, run.who.id, "yes", run.now, run.now + timedelta(minutes=minutes),
                        steps=[{k: v for k, v in s.items() if k != "shown"} for s in run.steps])
            self.store.add_card(card)
            out.card = self._shown(card, run.steps)
        out.text = self._links_only_from_us(run, text) if out.model_calls else text
        notes = list(run.notes)
        if card is not None:
            lines = [self._named(s, s["text"] or f"{PRIVATE}.") for s in card.steps]
            notes.append(f"This needs your yes: {lines[0]}" if len(lines) == 1 else "\n".join(
                [f"These {len(lines)} need your yes:", *(f"{i}. {line}" for i, line in enumerate(lines, 1))]))
        if run.left_out:
            more = (f"{run.left_out} more left out: one message makes at most {run.config.max_changes_message} changes. "
                    "Ask again for the rest.")
            notes.append(more)
            out.text = f"{out.text}\n{more}".strip()
        notes += [f"{x['label']}: {x['url']}" for x in out.links if not any(x["url"] in n for n in notes)]
        if card is not None:
            notes.append('Write "yes" to do it, or "no".')
        if not (out.text or notes):
            out.text = "I have no answer to that. Please ask in other words."
        out.note = "\n".join(notes)
        if card is not None:
            self.store.show(card.id, _digest(out.plain))
        if run.keep:
            self.store.add_message(run.chat, run.who.id, Message("user", run.message), run.now)
            said, note = ("", out.plain) if told else (out.text if kept is None else kept, out.note)
            self.store.add_message(run.chat, run.who.id, Message("assistant", said, note, card.id if card else None), run.now)
        elif kept is not None:
            out.text = kept  # another program stores what it gets
        return out
