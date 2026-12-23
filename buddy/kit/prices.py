"""What a model call costs: the one price table. A model that is not in it cannot be chosen, because its cost could not
be counted against a limit.

US dollars per million tokens, Anthropic's own API, as published in December 2026. `cache_write` is the 5 minute cache,
`cache_write_1h` the one hour cache. Some models ask more for a long prompt: `long` holds that second price list and
`long_over` the prompt size (fresh, cached and written tokens together) from which it counts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    label: str
    input: float
    output: float
    cache_read: float
    cache_write: float
    cache_write_1h: float
    long_over: int | None = None
    long: Price | None = None


PRICES: dict[str, Price] = {
    "claude-haiku-4-5": Price("Claude Haiku 4.5", 1.0, 5.0, 0.10, 1.25, 2.0),
    "claude-haiku-5-5": Price("Claude Haiku 5.5", 0.10, 0.50, 0.01, 0.125, 0.20, long_over=100_000,
                              long=Price("Claude Haiku 5.5", 0.50, 2.50, 0.05, 0.625, 1.0)),
    "claude-sonnet-5": Price("Claude Sonnet 5", 2.0, 10.0, 0.20, 2.5, 4.0),
    "claude-sonnet-5-5": Price("Claude Sonnet 5.5", 2.0, 10.0, 0.10, 2.5, 4.0),
    "claude-sonnet-5-6": Price("Claude Sonnet 5.6", 2.0, 10.0, 0.10, 2.5, 4.0),
    "claude-opus-5": Price("Claude Opus 5", 5.0, 25.0, 0.50, 6.25, 10.0),
    "claude-opus-5-5": Price("Claude Opus 5.5", 4.0, 20.0, 0.20, 5.0, 8.0),
    "claude-opus-5-6": Price("Claude Opus 5.6", 4.0, 20.0, 0.20, 5.0, 8.0),
}


class UnknownModel(ValueError):
    """No price is known for this model."""


def price_of(model: str) -> Price:
    """The provider may answer with a dated name (claude-haiku-4-5-20251001): the date is left out. Nothing else is
    guessed, so a newer model never gets an older one's price."""
    found = PRICES.get(re.sub(r"-20\d{6}$", "", model or ""))
    if found is None:
        raise UnknownModel(f"No price is known for the model {model!r}.")
    return found


def cost_usd(model: str, *, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0,
             cache_write_tokens: int = 0, cache_write_1h_tokens: int = 0) -> float:
    """Dollars for one call. The four input counts are separate, as the provider reports them: `input_tokens` holds only
    what was neither read from nor written to the cache."""
    p = price_of(model)
    prompt = input_tokens + cache_read_tokens + cache_write_tokens + cache_write_1h_tokens
    if p.long and p.long_over is not None and prompt > p.long_over:
        p = p.long
    return round((input_tokens * p.input + cache_read_tokens * p.cache_read + cache_write_tokens * p.cache_write
                  + cache_write_1h_tokens * p.cache_write_1h + output_tokens * p.output) / 1e6, 8)


def choices() -> list[dict]:
    """The models a person may choose, cheapest first, as the choices of a setting."""
    return [{"value": model, "label": f"{p.label} (${p.input:g} in, ${p.output:g} out per million tokens)"}
            for model, p in sorted(PRICES.items(), key=lambda item: item[1].output)]
