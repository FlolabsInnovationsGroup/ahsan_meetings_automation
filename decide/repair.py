"""Deterministic clean-up of the AI's keep/remove decisions.

Caption-derived "sentences" are sometimes cut by the 40-word / 20-second cap
or a cue boundary, so the tail of a kept sentence ("…done with for the" /
"legal.") can arrive as its own short segment. If the model removes that tail,
the cleaned video cuts a sentence in half — the most audible defect in the
review of the real 98-minute meeting (7 cases). This pass puts such fragments
back, without any extra AI call. A tail of any length goes back when it runs on
to the end of the sentence.
"""

from __future__ import annotations

import re

from core.models import SegmentJudgment

_SENTENCE_END = re.compile(r"[.!?][\"')\]]*$")
MAX_FRAGMENT_S = 3.5
MAX_FRAGMENT_WORDS = 5
MAX_JOIN_GAP_S = 1.0
MAX_TAIL_S = 20.0  # a sentence that still isn't over after this much more is speech without full stops


def _is_fragment(j: SegmentJudgment) -> bool:
    return (j.end - j.start) <= MAX_FRAGMENT_S or len(j.text.split()) <= MAX_FRAGMENT_WORDS


def _private(j: SegmentJudgment) -> bool:
    return j.private == "cut"  # never put back (decide/privacy.py)


def _ends_sentence(text: str) -> bool:
    return bool(_SENTENCE_END.search(text.strip()))


def _tail(out: list[SegmentJudgment], i: int) -> list[int]:
    """The removed segments after the kept segment i, up to the one that ends its
    sentence: same speaker, no pause between them, at most MAX_TAIL_S in all. []
    when the sentence is already complete, goes on in a kept segment, or never ends."""
    found: list[int] = []
    prev = out[i]
    while not _ends_sentence(prev.text):
        k = i + len(found) + 1
        if (k >= len(out) or out[k].decision != "remove" or _private(out[k]) or out[k].speaker != prev.speaker
                or out[k].start - prev.end > MAX_JOIN_GAP_S or out[k].end - out[i].end > MAX_TAIL_S):
            return []
        found.append(k)
        prev = out[k]
    return found


def repair_fragments(judgments: list[SegmentJudgment]) -> tuple[list[SegmentJudgment], int]:
    """Keep a removed segment that (a) finishes a kept sentence by the same
    speaker: a short one, or all of them up to the sentence's end; or (b) a short
    one that starts a kept sentence by the same speaker that continues in
    lowercase. Returns (judgments, number repaired)."""
    out = list(judgments)
    repaired = 0

    def keep(k: int) -> None:
        nonlocal repaired
        out[k] = out[k].model_copy(update={"decision": "keep", "removal_category": "none",
                                           "reason": "completes a kept sentence"})
        repaired += 1

    for i in range(len(out)):
        if out[i].decision == "keep":
            for k in _tail(out, i):
                keep(k)
    for i, j in enumerate(out):
        if j.decision != "remove" or _private(j) or not _is_fragment(j):
            continue
        prev = out[i - 1] if i > 0 else None
        nxt = out[i + 1] if i + 1 < len(out) else None
        tail_of_prev = (
            prev is not None and prev.decision == "keep" and prev.speaker == j.speaker
            and not _ends_sentence(prev.text) and j.start - prev.end <= MAX_JOIN_GAP_S
        )
        head_of_next = (
            nxt is not None and nxt.decision == "keep" and nxt.speaker == j.speaker
            and not _ends_sentence(j.text) and nxt.text[:1].islower() and nxt.start - j.end <= MAX_JOIN_GAP_S
        )
        if tail_of_prev or head_of_next:
            keep(i)
    return out, repaired
