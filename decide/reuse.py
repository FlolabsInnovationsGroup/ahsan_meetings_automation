"""What the next question repeats, for Claude's prompt cache.

Keeping a text ready costs a quarter more once; reading it again within five minutes
costs a twentieth. So a mark only pays where another call follows at once. The system
prompt is marked unless a step says that it asks only `Once`; a question that begins
like another one (`Shared`) has its beginning marked too. decide/anthropic_client.py
sets the marks. For every other provider, and for a stand-in in a test, both are
ordinary strings.
"""

from __future__ import annotations

from typing import Self


class Once(str):
    """A system prompt that no other call of the next minutes sends again."""

    __slots__ = ()


class Shared(str):
    """A question that begins with `start`, word for word like another call of the
    next minutes on the same model. What is asked comes after it."""

    __slots__ = ("start",)

    def __new__(cls, start: str, rest: str) -> Self:
        text = super().__new__(cls, f"{start}\n\n{rest}")
        text.start = start
        return text

    @property
    def rest(self) -> str:
        return self[len(self.start) + 2:]
