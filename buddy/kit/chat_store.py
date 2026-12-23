"""What a chat keeps: its messages, and the cards that wait for a person's yes. The port, without a database.

Two versions: `chat_table.TableChatStore` (SQLAlchemy) and `filestore.FileChatStore` (a file, or only memory).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from .clock import new_id


@dataclass
class Message:
    role: str  # user | assistant
    text: str
    note: str = ""  # what our own code added below the model's words (a card, a result): data for the model
    card_id: str | None = None  # the card this message showed
    at: datetime | None = None  # when it was written, as the store says


@dataclass
class Card:
    """`yes`: waits for a yes. `undo`: offers to take a change back. `done`: a change that cannot be taken back, kept
    for the count of changes an hour."""

    chat: str
    person: str
    kind: str
    created_at: datetime
    expires_at: datetime
    steps: list[dict] = field(default_factory=list)
    id: str = field(default_factory=new_id)
    state: str = "open"  # open -> running -> done | failed; or cancelled
    shown: str | None = None  # the digest of the last answer that showed it
    changes: int = 0  # how many changes were made with it
    changed_at: datetime | None = None


class ChatStore(Protocol):
    def add_message(self, chat: str, person: str, message: Message, now: datetime) -> None: ...

    def last_messages(self, chat: str, person: str, count: int) -> list[Message]:
        """The newest `count`, oldest first."""

    def count_messages(self, chat: str, person: str) -> int: ...

    def add_card(self, card: Card) -> None: ...

    def card(self, id: str) -> Card | None: ...

    def open_cards(self, chat: str, person: str, now: datetime) -> list[Card]:
        """Cards of the kind `yes` that still wait and are not too old, oldest first."""

    def show(self, id: str, shown: str) -> None: ...

    def take(self, id: str) -> bool:
        """open -> running, for one caller only. False when somebody else was first."""

    def close(self, id: str, state: str, changes: int, now: datetime) -> None: ...

    def count_changes(self, person: str, since: datetime) -> int: ...
