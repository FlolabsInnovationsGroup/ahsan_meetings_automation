"""From words to the sentences the AI judges."""

from __future__ import annotations

import re

from core.models import Segment, Word

_SENTENCE_END = re.compile(r"[.!?…]+[\"')\]]*$")
# the same limits as for captions (transcribe/native.py): speech without full
# stops must not become one endless "sentence"
MAX_WORDS = 40
MAX_SECONDS = 20.0


def build_segments(words: list[Word]) -> list[Segment]:
    """Collapse word-level ASR output into sentences.

    The AI keeps or removes a segment as a whole, and a Short is cut from whole
    segments, so a segment is a sentence: it ends at a full stop, when someone
    else speaks, or at the limits above. (It used to be a whole speaker turn: 40
    minutes of one person were one segment.)"""
    segments: list[Segment] = []
    current: list[Word] = []

    def flush() -> None:
        if not current:
            return
        segments.append(
            Segment(
                speaker=current[0].speaker,
                start=current[0].start,
                end=current[-1].end,
                text=" ".join(w.word for w in current).strip(),
                overlap_candidate=any(w.overlap_candidate for w in current),
            )
        )
        current.clear()

    for word in words:
        if current and word.speaker != current[-1].speaker:
            flush()
        current.append(word)
        if (_SENTENCE_END.search(word.word.strip()) or sum(len(w.word.split()) for w in current) >= MAX_WORDS
                or word.end - current[0].start >= MAX_SECONDS):
            flush()
    flush()

    return segments
