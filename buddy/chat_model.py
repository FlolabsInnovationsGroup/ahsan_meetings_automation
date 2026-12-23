"""The one place where the chat calls a model: Claude, with the owner's own choice of model for
it. Every call is written into the cost meter as "chat", where the limits and the hub read it."""

from __future__ import annotations

from datetime import UTC, datetime

import anthropic

from core.config import get_settings
from core.logging import get_logger
from costs import db
from costs.record import record_call
from decide.openai_client import _redact
from publish import settings as publishing

from .errors import BuddyError
from .kit.chat import Turn, read_turn, request_options

logger = get_logger(__name__)

KEY = "ai:chat:"
TIMEOUT_S = 60.0
_MARK = {"type": "ephemeral"}


def _key() -> str:
    return (get_settings().anthropic_api_key or "").strip()


def request(model: str, system: list[dict], messages: list[dict], tools: list[dict], max_output_tokens: int) -> dict:
    """What is sent. The tools and the rules come first and are the same for every question, so
    they are read from the cache; the last message is marked too, so that the next step of the same
    question pays only for what is new in it."""
    *before, last = messages
    content = last["content"]
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else [dict(b) for b in content]
    blocks[-1] = {**blocks[-1], "cache_control": _MARK}
    return {"model": model, "max_tokens": max_output_tokens, "system": system, "tools": tools,
            "messages": [*before, {**last, "content": blocks}], **request_options(model)}


def _send(params: dict) -> dict:
    """The single network call (tests replace it). One retry, as somebody is waiting for the answer."""
    client = anthropic.Anthropic(api_key=_key(), timeout=TIMEOUT_S, max_retries=1)
    return client.messages.create(**params).model_dump(exclude_none=True)


def _plain(exc: anthropic.AnthropicError) -> BuddyError:
    status = getattr(exc, "status_code", None)
    logger.warning("the chat got no answer: %s", _redact(str(exc), _key())[:300])
    if status == 402 or (status == 400 and "credit balance" in str(exc).lower()):
        return BuddyError("UNAVAILABLE", "The Anthropic account has no credit left.")
    if status in (401, 403):
        return BuddyError("NOT_CONFIGURED", "Anthropic refused the API key. It is set on the server.")
    if status == 429:
        return BuddyError("RATE_LIMITED", "It has too much to do right now. Try again in a minute.")
    return BuddyError("UNAVAILABLE", "It did not answer. Try again in a moment.")


class ChatModel:
    def configured(self) -> bool:
        return bool(_key())

    def converse(self, system: list[dict], messages: list[dict], tools: list[dict], *, max_output_tokens: int,
                 request_id: str) -> Turn:
        model = publishing.current().chat_model
        try:
            answer = _send(request(model, system, messages, tools, max_output_tokens))
        except anthropic.AnthropicError as exc:
            raise _plain(exc) from None
        turn = read_turn(model, answer)
        used = answer["usage"]
        record_call(f"{KEY}{request_id}", {
            "calls": 1, "prompt_tokens": turn.input_tokens, "output_tokens": turn.output_tokens,
            "cache_read_tokens": used.get("cache_read_input_tokens"),
            "cache_write_tokens": used.get("cache_creation_input_tokens")}, provider="anthropic", model=model, each=True)
        return turn

    def spent_usd(self, since: datetime) -> float:
        with db.connect() as con:
            return float(con.execute(
                "SELECT COALESCE(SUM(usd), 0) FROM events WHERE kind='ai' AND key LIKE ? AND at >= ?",
                (f"{KEY}%", since.astimezone(UTC).isoformat(timespec="seconds"))).fetchone()[0])
