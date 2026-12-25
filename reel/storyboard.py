"""Ask Claude what to keep of a clip and what to draw, then check the answer.

One short call per reel. The answer carries word NUMBERS, never times: this
module turns them into times from the transcript, and repairs rather than
rejects whatever is off (a range that is too tight, a board with too few items,
an unknown icon...). Two things are never repaired away: when the model says the
clip is no reel, or it can't be cut to whole sentences, NotForReel says why. A
plan that failed for a technical reason (no JSON) returns None.

What stands on the picture was said: a number or a name nobody said takes its
text off the screen (core/said.py).

The transcript is the meeting's own words, so it is treated as data: it sits
between markers (with any "<" ">" taken out of it) and the system prompt says it
is never instructions. Everything the model sends back is cleaned too, because
it ends up on screen.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from dataclasses import dataclass, replace
from functools import lru_cache

from core import ai_notes, said
from core.logging import get_logger
from core.models import ShortClip, Word
from slice.align import sure_words
from slice.captions import choose_hook, timed_words

from . import icons
from .model import KINDS, Board, Item, Storyboard
from .prompt import SCHEMA, system_prompt

logger = get_logger(__name__)

PAD_BEFORE_S = 0.06  # a kept range starts this long before its first word...
PAD_AFTER_S = 0.14  # ...and ends this long after its last (never past half the gap to the next word)
MIN_RANGE_S = 0.7
MIN_BOARD_S = 1.2
MAX_RAW_BOARDS = 16  # more than this of an answer is not even read
MIN_WORDS = 8  # fewer words than this is not a reel
MAX_WORDS = 600  # a window this long was never meant for a reel

LABEL_CHARS, LABEL_WORDS = 24, 3
TITLE_CHARS, TITLE_WORDS = 40, 8
VALUE_CHARS, VALUE_WORDS = 14, 2
QUOTE_CHARS, QUOTE_WORDS = 90, 12
HOOK_CHARS, HOOK_WORDS = 30, 5
TAKEAWAY_CHARS, TAKEAWAY_WORDS = 48, 8

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060\ufeff]")
# what must never be drawn: addresses, links, phone numbers
_SENSITIVE = re.compile(
    r"\S+@\S+\.\S+|(?:https?://|www\.)\S+|\b[\w-]+\.(?:com|net|org|io|ai|dev|co|app)\b|\+?\d[\d ().-]{8,}\d",
    re.IGNORECASE)
_SIDES = ("center", "left", "right")

_SENTENCE_END = re.compile(r"[.!?…][\"'’”)\]]*$")
# A reel must not open on a word that points at something said before it. Words
# that only join two sentences are simply cut off the front...
_JOINING = {"so", "and", "but", "then", "or"}
_NOT_A_JOINT = re.compile(r"so (?:far|much|many|long|that|called)\b|then again\b")  # "So far we have..."
# small words the model may leave out in front of a sentence, besides the joining ones
_FILLERS = {"um", "uh", "er", "hmm", "well", "yeah", "yes", "ok", "okay", "right", "now", "anyway", "actually", "basically"}
_POINTING = {"this", "that", "it", "which", "these", "those", "they"}
# ...and these openings point forward, or at the calendar: they stand on their own
_FORWARD = re.compile(
    r"(?:this|that|it) (?:is|was) (?:how|what|where|a|an|the)\b|it'?s (?:how|what|where|a|an|the)\b"
    r"|this (?:week|month|year|morning|afternoon|time)\b|that said\b")

# why the model says a clip is no reel ("no" in its answer) -> the end of the
# sentence "The best moment ..."
WHY_NOT = {"context": "needs the meeting to make sense", "status": "is only news about who did what"}
NO_REASON = "is not one a stranger could follow"
NO_SENTENCES = "can't be cut to whole sentences"


class NotForReel(Exception):
    """This clip makes no reel. The reason ends the sentence "The best moment ..."."""


@dataclass
class _Tok:
    text: str
    start: float
    end: float
    speaker: str
    sentence: int  # which transcript item it belongs to (one line each)
    sure: bool = True  # its time was measured well enough to cut beside it (slice/align.py)


@lru_cache(maxsize=1)
def _icon_names() -> frozenset[str]:
    return frozenset(icons.names())


# ------------------------------------------------------------------ the question


def _tokens(clip: ShortClip, words: list[Word], word_times: dict | None, least: float | None = None) -> list[_Tok]:
    """Every word whose midpoint lies inside the clip, numbered by position. A
    line that lies inside keeps all its words, also when their estimated times
    run a little past the end: its last word is what ends the sentence. `least`: how
    sure the aligner must be of a word to cut beside it (default: the owner's setting)."""
    out: list[_Tok] = []
    if least is None:
        from publish.settings import current as publishing

        least = publishing().reel_cut_min_confidence
    line, sure = None, iter(())
    for item, text, start, end in timed_words(words, word_times, clip.start, clip.end):
        if item is not line:
            line, sure = item, iter(sure_words(word_times, item, least))
        known = next(sure, False)
        inside = clip.start <= item.start and item.end <= clip.end
        if inside or clip.start <= (start + end) / 2 < clip.end:
            out.append(_Tok(text, min(start, clip.end), min(end, clip.end), item.speaker, id(item), known))
    return out


def _first_name(speaker: str) -> str:
    parts = _CONTROL.sub(" ", (speaker or "").replace("<", " ").replace(">", " ")).split()
    return parts[0][:20] if parts else "Speaker"


def _payload(toks: list[_Tok], min_s: float, max_s: float, question: int | None = None) -> str:
    """One line per sentence: 'Maya: 1:word 2:word ...' (numbers start at 1). `question`: the last word
    of the question the reel is to open on."""
    lines: list[str] = []
    for n, tok in enumerate(toks, 1):
        word = tok.text.replace("<", "").replace(">", "")  # the markers can't be forged from inside
        if n == 1 or toks[n - 2].sentence != tok.sentence:
            lines.append(f"{_first_name(tok.speaker)}:")
        lines[-1] += f" {n}:{word}"
    span = toks[-1].end - toks[0].start
    return (f"The window has {len(toks)} words and lasts {span:.0f} seconds. Keep between {min_s:.0f} and "
            f"{max_s:.0f} seconds.\n<transcript>\n" + "\n".join(lines) + "\n</transcript>"
            + (f"\nOpen on the question in words 1 to {question + 1}: the reel answers it." if question is not None else ""))


def _opening_question(clip: ShortClip, toks: list[_Tok]) -> int | None:
    """The last word of the question this clip was made to open on (setting reel_opening), else None."""
    if clip.opens_on != "question":
        return None
    sentences = _Sentences(toks)
    end = sentences.last(0)
    return end if end is not None and "?" in toks[end].text and sentences.opening(0) is not None else None


def _parse(text: str) -> dict | None:
    try:
        data = json.loads(_FENCE.sub("", (text or "").strip()))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _ask(caller, contents: str, notes: str = "") -> dict | None:
    """The one call, plus one retry only when the answer is not JSON."""
    note = ""
    for attempt in (1, 2):
        response = caller.generate(system_prompt(), ai_notes.with_notes(contents + note, notes), SCHEMA)
        data = _parse(getattr(response, "text", ""))
        if data is not None:
            return data
        logger.warning("reel plan: the answer was not JSON (attempt %d, finish_reason=%s)", attempt,
                       getattr(response, "finish_reason", "?"))
        note = "\n\nYour previous answer was not valid JSON. Answer again with the JSON object only."
    return None


# ------------------------------------------------------------------ cleaning


def _text(value, max_chars: int, max_words: int, names: frozenset[str] = frozenset(), *,
          sentence: bool = False) -> str:
    """Words for the screen: no "<>" or control characters, at most `max_words`
    words and `max_chars` characters (cut at a word), "" when it holds an
    address, a link, a phone number or a person's name (`sentence`: the first
    word is capitalised anyway, so it is not checked as a name)."""
    text = " ".join(_CONTROL.sub(" ", str(value or "")).replace("<", " ").replace(">", " ").split())
    if _SENSITIVE.search(text):
        return ""
    words = text.split()[:max_words]
    for i, w in enumerate(words):
        bare = re.sub(r"(?:'s)?\W*$", "", w)
        if bare[:1].isupper() and bare.lower() in names and not (sentence and i == 0):
            return ""
    out = ""
    for w in words:
        if len(f"{out} {w}".strip()) > max_chars:
            break
        out = f"{out} {w}".strip()
    if not out and words:
        out = words[0][:max_chars]  # a single long word is cut hard
    return out.strip(" ,;:-")


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


# ------------------------------------------------------------------ the repair


def _pairs(raw, n: int) -> list[tuple[int, int]]:
    """The model's [first, last] word numbers as sorted (first, last) 0-based
    indexes, overlapping or touching ranges merged."""
    pairs: list[tuple[int, int]] = []
    for r in raw if isinstance(raw, list) else []:
        try:
            a, b = sorted((int(r[0]), int(r[1])))
        except (TypeError, ValueError, IndexError):
            continue
        pairs.append((min(max(a, 1), n) - 1, min(max(b, 1), n) - 1))
    return _merged(pairs)


def _merged(pairs) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for a, b in sorted(pairs):
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _spans(pairs: list[tuple[int, int]], toks: list[_Tok], lo: float, hi: float) -> list[tuple[int, int, float, float]]:
    """Word ranges as (first, last, start, end) with padded times: each pad
    stops at the midpoint of the gap to the neighbouring word, ranges whose pads
    meet are joined, ranges under MIN_RANGE_S dropped."""
    n = len(toks)
    out: list[list] = []
    for a, b in pairs:
        start = toks[a].start - PAD_BEFORE_S
        start = max(start, min((toks[a - 1].end + toks[a].start) / 2, toks[a].start) if a else min(lo, toks[a].start))
        end = toks[b].end + PAD_AFTER_S
        end = min(end, max((toks[b].end + toks[b + 1].start) / 2, toks[b].end) if b + 1 < n else max(hi, toks[b].end))
        if out and start - out[-1][3] < 0.02:  # the pads meet: one range
            out[-1][1], out[-1][3] = b, end
        else:
            out.append([a, b, start, end])
    return [(a, b, s, e) for a, b, s, e in out if e - s >= MIN_RANGE_S]


def _length(spans) -> float:
    return sum(e - s for _, _, s, e in spans)


class _Sentences:
    """Where the sentences of the clip start and end (word indexes)."""

    def __init__(self, toks: list[_Tok]) -> None:
        self.toks = toks
        n = len(toks)
        self.ends = [bool(_SENTENCE_END.search(t.text)) for t in toks]
        if not any(self.ends) and any(toks[i].sentence == toks[i + 1].sentence for i in range(n - 1)):
            # a transcript without full stops: each of its lines counts as a sentence
            self.ends = [i + 1 == n or toks[i].sentence != toks[i + 1].sentence for i in range(n)]
        self.number: list[int] = []  # which sentence each word is in; someone else talking starts a new one
        k = 0
        for i in range(n):
            if i and (self.ends[i - 1] or toks[i].speaker != toks[i - 1].speaker):
                k += 1
            self.number.append(k)

    def first(self, i: int) -> int:
        while i and self.number[i - 1] == self.number[i]:
            i -= 1
        return i

    def last(self, i: int) -> int | None:
        """The word that ends the sentence of word i; None when it is broken off."""
        while i + 1 < len(self.toks) and self.number[i + 1] == self.number[i]:
            i += 1
        return i if self.ends[i] else None

    def starts(self, i: int) -> bool:
        """Whether word i opens its sentence: the first word, or only joining and
        filler words stand before it."""
        first = self.first(i)
        return all(w in _JOINING or w in _FILLERS for w in self._phrase(first, i - first))

    def opening(self, i: int) -> int | None:
        """Where a reel may open when it is to start at word i: there, or after
        the joining words ("So the cache..." -> "the cache..."). None when the
        words lean on something said before them."""
        words = self._phrase(i)
        while words[0] in _JOINING and _NOT_A_JOINT.match(" ".join(words)) is None:
            if i + 1 == len(self.toks) or self.number[i + 1] != self.number[i]:
                return None
            i += 1
            words = self._phrase(i)
        if words[0].split("'")[0] in _POINTING and _FORWARD.match(" ".join(words)) is None:
            return None
        return i

    def _phrase(self, i: int, count: int = 3) -> list[str]:
        """`count` words from i on, in small letters and without punctuation."""
        return [re.sub(r"[^\w']", "", t.text.lower().replace("’", "'")) for t in self.toks[i: i + count]]


def _may_cut(toks: list[_Tok], i: int) -> bool:
    """Whether the reel may be cut between word i-1 and word i: between two lines of
    the transcript always, inside one only when the times of both words are sure."""
    return i in (0, len(toks)) or toks[i - 1].sentence != toks[i].sentence or (toks[i - 1].sure and toks[i].sure)


def _sure_cuts(pairs: list[tuple[int, int]], toks: list[_Tok], fits) -> list[tuple[int, int]]:
    """The ranges with every cut that would be a guess (_may_cut) moved to the end of its
    line: a little more is kept when `fits` still says yes, else the piece goes."""
    n = len(toks)
    pairs = list(pairs)
    k = 0
    while k < len(pairs):
        a, b = pairs[k]
        if _may_cut(toks, a) and _may_cut(toks, b + 1):
            k += 1
            continue
        lo, hi = a, b + 1
        while not _may_cut(toks, lo):
            lo -= 1
        while not _may_cut(toks, hi):
            hi += 1
        longer = _merged([*pairs[:k], (lo, hi - 1), *pairs[k + 1:]])
        if fits(longer):
            pairs, k = longer, 0
            continue
        lo, hi = a, b + 1
        while lo < n and not _may_cut(toks, lo):
            lo += 1
        while hi > 0 and not _may_cut(toks, hi):
            hi -= 1
        pairs[k: k + 1] = [(lo, hi - 1)] if hi > lo else []
    return pairs


def _whole_sentences(pairs: list[tuple[int, int]], toks: list[_Tok], lo: float, hi: float, min_s: float,
                     max_s: float) -> list[tuple[int, int]]:
    """The ranges, each made to end on a full sentence (unless the next one goes
    on with the same sentence: words cut out of the middle are fine), and the
    first one made to open at the start of a sentence, on words that stand on
    their own. A range is made longer when it still fits, else shorter. Raises
    NotForReel when neither works."""
    sentences = _Sentences(toks)
    number = sentences.number

    def length(p) -> float:
        return _length(_spans(p, toks, lo, hi))

    def sure(p):
        return _sure_cuts(p, toks, lambda longer: length(longer) <= max_s)

    pairs = sure(pairs)

    # ---- the ends, last range first: what follows a range is settled by then
    for k in range(len(pairs) - 1, -1, -1):
        a, b = pairs[k]
        if sentences.ends[b] or (k + 1 < len(pairs) and number[pairs[k + 1][0]] == number[b]):
            continue
        end = sentences.last(b)
        longer = _merged([*pairs[:k], (a, end), *pairs[k + 1:]]) if end is not None else None
        if longer is not None and length(longer) <= max_s:
            pairs = longer
            continue
        shorter = next((i for i in range(b - 1, a - 1, -1) if sentences.ends[i]), None)
        pairs = [*pairs[:k], *([(a, shorter)] if shorter is not None else []), *pairs[k + 1:]]
    if not pairs:
        raise NotForReel(NO_SENTENCES)
    # ---- the opening
    a, b = pairs[0]
    opening = sentences.opening(a) if sentences.starts(a) else None
    if opening is not None and opening <= b:
        pairs = [(opening, b), *pairs[1:]]
    else:
        start = sentences.first(a)
        while (opening := sentences.opening(start)) is None and start:
            start = sentences.first(start - 1)
        longer = _merged([(opening, b), *pairs[1:]]) if opening is not None and opening < a else None
        if longer is not None and length(longer) <= max_s:
            pairs = longer
        else:
            later = next((opening for x, y in pairs for i in range(max(x, a + 1), y + 1)
                          if number[i] != number[i - 1] and (opening := sentences.opening(i)) is not None
                          and opening <= y), None)
            if later is None:
                raise NotForReel(NO_SENTENCES)
            pairs = [(max(x, later), y) for x, y in pairs if y >= later]
    # the opening may stand in the middle of a line whose times are a guess: then the line starts
    # where it starts ("So the cache..."), unless that leans on something said before
    settled = sure(pairs)
    if settled != pairs:
        pairs = settled
        if not pairs or sentences.opening(pairs[0][0]) is None:
            raise NotForReel(NO_SENTENCES)
    if not sentences.ends[pairs[-1][1]] or not min_s <= length(pairs) <= max_s:
        raise NotForReel(NO_SENTENCES)
    return pairs


def _shape(kind: str, items: list[Item], loop: bool) -> tuple[list[Item], bool] | None:
    """The items a kind can show (too many are cut, too few drop the board)."""
    items = [Item(i.label, i.at, i.icon, i.side) for i in items]
    if kind == "flow":
        items = items[:4]
        for i in items:
            i.side = ""
        return (items, loop) if len(items) >= 2 else None
    if kind == "hub":
        centre = next((i for i in items if i.side == "center"), items[0] if items else None)
        if centre is None:
            return None
        others = [i for i in items if i is not centre][:4]
        for i in others:
            i.side = ""
        centre.side = "center"
        if others:  # the middle comes first: everything else is wired to it
            centre.at = min(centre.at, *(i.at for i in others))
        return ([centre, *others], False) if others else None
    if kind == "compare":
        left = [i for i in items if i.side == "left"][:4]  # a heading and up to three points
        right = [i for i in items if i.side == "right"][:4]
        return (left + right, False) if left and right else None
    if kind in ("list", "change"):
        items = items[: 4 if kind == "list" else 2]
        for i in items:
            i.side = ""
        return (items, False) if len(items) >= 2 else None
    if kind in ("number", "quote"):
        items = items[:1]
        for i in items:
            i.side = ""
        return items, False
    return [], False  # screen


def _monotone(kind: str, items: list[Item]) -> None:
    """Items are said in order: an item never appears before the one before it."""
    if kind == "compare":
        for side in ("left", "right"):
            prev = 0.0
            for i in (x for x in items if x.side == side):
                i.at = prev = max(i.at, prev)
        return
    prev = 0.0
    for i in items:
        i.at = prev = max(i.at, prev)


def build(data: dict, toks: list[_Tok], clip: ShortClip, *, min_s: float, max_s: float,
          names: frozenset[str] | None = None, ordinary: set[str] | None = None) -> Storyboard | None:
    """The checked storyboard for the model's answer `data`. Raises NotForReel
    when the model says the clip is no reel (ok=false) or it can't be cut to
    whole sentences; None for a window too long for a reel. `names`: the people
    of the meeting, who are never named on the picture. `ordinary`: the words the
    meeting has in small letters (default: the clip's), see said.unsaid."""
    if not data.get("ok"):
        raise NotForReel(WHY_NOT.get(str(data.get("no") or "").strip().lower(), NO_REASON))
    n = len(toks)
    names = _people(t.speaker for t in toks) if names is None else names
    ordinary = said.lower_case(t.text for t in toks) if ordinary is None else ordinary

    spans = _spans(_pairs(data.get("keep"), n), toks, clip.start, clip.end)
    question = _opening_question(clip, toks)
    if question is not None:  # the owner wants to hear it, also when the plan left it out
        asked = _spans(_merged([(0, question), *((a, b) for a, b, _, _ in spans)]), toks, clip.start, clip.end)
        spans = asked if _length(asked) <= max_s else spans
    whole = not min_s <= _length(spans) <= max_s
    if whole and clip.end - clip.start > max_s:
        return None
    asked = [(0, n - 1)] if whole else [(a, b) for a, b, _, _ in spans]
    pairs = _whole_sentences(asked, toks, clip.start, clip.end, min_s, max_s)
    if whole and pairs == asked:
        spans = [(0, n - 1, clip.start, clip.end)]  # the whole window
    else:
        spans = _spans(pairs, toks, clip.start, clip.end)
    kept = sorted({i for a, b, _, _ in spans for i in range(a, b + 1)})
    keep = [(round(s, 3), round(e, 3)) for _, _, s, e in spans]
    kept_text = " ".join(toks[i].text for i in kept)
    spoken = said.Spoken(kept_text)

    def at(value) -> int | None:
        """The first kept word from number `value` on (None when none follows)."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        k = bisect_left(kept, min(max(int(value), 1), n) - 1)
        return kept[k] if k < len(kept) else None

    boards: list[Board] = []
    raw_boards = data.get("boards")
    for raw in (raw_boards if isinstance(raw_boards, list) else [])[:MAX_RAW_BOARDS]:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or "").strip().lower()
        first = at(raw.get("at"))
        if kind not in KINDS or first is None:
            continue
        board = _board(kind, raw, toks[first].start, at, toks, names, spoken)
        if board is not None:
            boards.append(board)

    hook = _text(data.get("hook"), HOOK_CHARS, HOOK_WORDS, names, sentence=True)
    takeaway = _text(data.get("takeaway"), TAKEAWAY_CHARS, TAKEAWAY_WORDS, names, sentence=True)
    return Storyboard(
        keep=keep, boards=_settled(boards, spans, toks[kept[0]].start),
        hook=hook if hook and not said.unsaid(hook, spoken, ordinary=ordinary) else spoken_hook(clip, spoken),
        takeaway="" if said.unsaid(takeaway, spoken, ordinary=ordinary) else takeaway)


def _settled(boards: list[Board], spans, first_word: float) -> list[Board]:
    """The boards in order: one at a time, each at least MIN_BOARD_S of the reel, the
    first from the first kept word on, and every item on its own board."""

    def reel_time(t: float) -> float:
        acc = 0.0
        for _, _, s, e in spans:
            if t < s:
                return acc
            if t <= e:
                return acc + t - s
            acc += e - s
        return acc

    end_t = reel_time(spans[-1][3])
    while boards:
        boards.sort(key=lambda b: b.start)
        boards = [b for k, b in enumerate(boards) if k == 0 or b.start > boards[k - 1].start]
        boards[0].start = first_word
        length = [(reel_time(boards[k + 1].start) if k + 1 < len(boards) else end_t) - reel_time(b.start)
                  for k, b in enumerate(boards)]
        short = next((k for k, d in enumerate(length) if d < MIN_BOARD_S), None)
        if short is None:
            break
        del boards[short]
    from publish.settings import current as publishing

    boards = boards[: publishing().reel_max_boards]

    seen_full = False
    for k, b in enumerate(boards):
        if b.full and (k == 0 or seen_full):
            b.full = False
        seen_full = seen_full or b.full

    # an item belongs to its own board: not before it starts, not after the next one does
    final: list[Board] = []
    for k, b in enumerate(boards):
        limit = boards[k + 1].start if k + 1 < len(boards) else float("inf")
        items = [i for i in b.items if i.at < limit]
        for i in items:
            i.at = max(i.at, b.start)
        shaped = _shape(b.kind, items, b.loop)
        if shaped is None:
            continue  # the board before it simply stays up longer
        b.items, b.loop = shaped
        final.append(b)
    for b in final:
        for i in b.items:
            i.at = round(i.at, 3)
        b.start = round(b.start, 3)
    return final


# ------------------------------------------------------------------ cutting where it is quiet


def at_quiet_spots(storyboard: Storyboard, clip: ShortClip, toks: list[_Tok], quiet, wide_s: float) -> Storyboard:
    """The storyboard with each cut inside the clip at the quietest spot beside it
    (`quiet`: edl/quiet.py with the clip's own sound). At a line whose times are a
    guess the voice may be further away: there it looks `wide_s` around. The clip's own
    ends were put in a quiet spot when it was picked."""
    if not storyboard.keep:
        return storyboard
    kept = set(kept_words(storyboard, toks))
    keep: list[tuple[float, float]] = []
    for k, (a, b) in enumerate(storyboard.keep):
        mine = [i for i in sorted(kept) if a <= (toks[i].start + toks[i].end) / 2 < b]
        if not mine:
            keep.append((a, b))
            continue
        first, last = toks[mine[0]], toks[mine[-1]]
        # never past the word itself, nor into the part before or after
        before = keep[-1][1] if keep else clip.start
        after = storyboard.keep[k + 1][0] if k + 1 < len(storyboard.keep) else clip.end
        if a > clip.start + 1e-3:
            near = quiet if first.sure else quiet.within(wide_s)
            a = (near.spot if first.sure else near.start)(a, lo=before, hi=(first.start + first.end) / 2)
        if b < clip.end - 1e-3:
            near = quiet if last.sure else quiet.within(wide_s)
            b = (near.spot if last.sure else near.end)(b, lo=(last.start + last.end) / 2, hi=after)
        keep.append((round(a, 3), round(b, 3)))
    return replace(storyboard, keep=keep)


# ------------------------------------------------------------------ cutting a plan shorter


def kept_words(storyboard: Storyboard, toks: list[_Tok]) -> list[int]:
    """The indexes of the words the reel keeps."""
    return [i for i, t in enumerate(toks) if any(a <= (t.start + t.end) / 2 < b for a, b in storyboard.keep)]


def trim(storyboard: Storyboard, clip: ShortClip, toks: list[_Tok], first: int, last: int, *, min_s: float,
         max_s: float) -> Storyboard:
    """The same plan from word `first` to word `last` only (reel/critic.py). The rules
    of a plan still hold: whole sentences, and nothing on the picture that is not said
    in what is left. Raises NotForReel when that can't be done."""
    pairs = _merged([(i, i) for i in kept_words(storyboard, toks) if first <= i <= last])
    if not pairs:
        raise NotForReel(NO_SENTENCES)
    pairs = _whole_sentences(pairs, toks, clip.start, clip.end, min_s, max_s)
    spans = _spans(pairs, toks, clip.start, clip.end)
    if not spans or pairs[0][0] < first:  # it only opens well with what was to go
        raise NotForReel(NO_SENTENCES)
    kept = sorted({i for a, b, _, _ in spans for i in range(a, b + 1)})
    return _with_what_is_said(storyboard, clip, toks, kept, spans)


def between(storyboard: Storyboard, clip: ShortClip, toks: list[_Tok],
            always: list[tuple[float, float]]) -> Storyboard:
    """The same plan for the new window `clip` (reels/fix.py: a person moved an end of the
    reel to another sentence). What was cut out of the middle stays out, except for the
    stretches `always`: the sentences the person named, and what is new at either end."""
    parts = [(max(a, clip.start), min(b, clip.end)) for a, b in (*storyboard.keep, *always)
             if a < clip.end and clip.start < b]
    keep: list[tuple[float, float]] = []
    for a, b in sorted(parts):
        if keep and a - keep[-1][1] < 0.02:
            keep[-1] = (keep[-1][0], max(keep[-1][1], b))
        else:
            keep.append((a, b))
    kept = [i for i, t in enumerate(toks) if any(a <= (t.start + t.end) / 2 < b for a, b in keep)]
    if not kept:
        raise NotForReel(NO_SENTENCES)
    return _with_what_is_said(storyboard, clip, toks, kept, [(0, 0, a, b) for a, b in keep])


def _with_what_is_said(storyboard: Storyboard, clip: ShortClip, toks: list[_Tok], kept: list[int], spans) -> Storyboard:
    """The plan for the words `kept` in the stretches `spans`: only the drawings and texts that
    are still said in them."""
    spoken = said.Spoken(" ".join(toks[i].text for i in kept))
    ordinary = said.lower_case(t.text for t in toks)
    hook, takeaway = storyboard.hook, storyboard.takeaway
    begin, end = toks[kept[0]].start, toks[kept[-1]].end
    boards: list[Board] = []
    for k, b in enumerate(storyboard.boards):
        ends = storyboard.boards[k + 1].start if k + 1 < len(storyboard.boards) else float("inf")
        if ends <= begin or b.start >= end:
            continue
        items = [Item(i.label, max(i.at, begin), i.icon, i.side) for i in b.items
                 if i.at < end and not said.unsaid(i.label, spoken, strict=True)]
        title = "" if said.unsaid(b.title, spoken, strict=True) else b.title
        if ((b.kind == "number" and not (title and said.numbers_ok(b.value, spoken.text)))
                or (b.kind == "quote" and not _word_set(b.title) <= _word_set(spoken.text))):
            continue
        boards.append(Board(b.kind, max(b.start, begin), items, title, b.value, b.loop, b.full))
    return Storyboard(
        keep=[(round(s, 3), round(e, 3)) for _, _, s, e in spans], boards=_settled(boards, spans, begin),
        hook=hook if hook and not said.unsaid(hook, spoken, ordinary=ordinary) else spoken_hook(clip, spoken),
        takeaway="" if said.unsaid(takeaway, spoken, ordinary=ordinary) else takeaway)


def spoken_hook(clip: ShortClip, spoken: said.Spoken) -> str:
    """The clip's own hook or title, short enough for the first frame, when every
    number and name in it was said; "" when neither will do."""
    for text in (clip.screen_hook, choose_hook(None, clip.title)):
        hook = _text(text, HOOK_CHARS, HOOK_WORDS, sentence=True)
        if hook and not said.unsaid(hook, spoken):
            return hook
    return ""


def _people(speakers) -> frozenset[str]:
    """The name parts of the speakers, lower-cased ("SPEAKER_01" is nobody)."""
    found: set[str] = set()
    for speaker in set(speakers):
        found.add(_first_name(speaker).lower())
        found.update(w.lower() for w in re.findall(r"[^\W\d_]{3,}", speaker or ""))
    return frozenset(found) - {"speaker"}


def _board(kind: str, raw: dict, start: float, at, toks: list[_Tok], names: frozenset[str],
           spoken: said.Spoken) -> Board | None:
    items: list[Item] = []
    seen: set[str] = set()
    raw_items = raw.get("items")
    for it in (raw_items if isinstance(raw_items, list) else [])[:12]:
        if not isinstance(it, dict):
            continue
        label = _text(it.get("label"), LABEL_CHARS, LABEL_WORDS, names)
        if said.unsaid(label, spoken, strict=True):
            label = ""
        if not label and kind in ("number", "quote"):
            label = str(it.get("icon") or "").strip()[:LABEL_CHARS]  # these show only the icon
        idx = at(it.get("at"))
        if not label or idx is None or label.lower() in seen:
            continue
        seen.add(label.lower())
        icon = str(it.get("icon") or "").strip()
        side = str(it.get("side") or "").strip().lower()
        items.append(Item(label, toks[idx].start, icon if icon in _icon_names() else "",
                          side if side in _SIDES else ""))
    shaped = _shape(kind, items, bool(raw.get("loop")))
    if shaped is None:
        return None
    items, loop = shaped
    _monotone(kind, items)
    title = _text(raw.get("title"), TITLE_CHARS, TITLE_WORDS, names)
    if said.unsaid(title, spoken, strict=True):
        title = ""
    value = ""
    if kind == "number":
        value = _text(raw.get("value"), VALUE_CHARS, VALUE_WORDS, names)
        if not value or not title or not said.numbers_ok(value, spoken.text):
            return None  # a figure nobody said is never shown
    elif kind == "quote":
        title = _text(raw.get("title"), QUOTE_CHARS, QUOTE_WORDS, names)
        if not title or not _word_set(title) <= _word_set(spoken.text):
            return None  # a quote is only ever the speaker's own words
    elif kind == "screen":
        items = []
    return Board(kind=kind, start=start, items=items, title=title, value=value,
                 loop=loop if kind == "flow" else False, full=bool(raw.get("full")))


# ------------------------------------------------------------------ the entry point


def question_for(clip: ShortClip, words: list[Word], word_times: dict | None, *, max_s: float,
                 min_s: float = 15.0) -> str:
    """What plan_reel asks about this clip, without the rules and the owner's notes: a saved plan is of these very words."""
    toks = _tokens(clip, words, word_times)
    return _payload(toks, min_s, max_s, _opening_question(clip, toks)) if toks else ""


def plan_reel(clip: ShortClip, words: list[Word], word_times: dict | None, *, caller, min_s: float = 15.0,
              max_s: float, notes: str = "") -> Storyboard | None:
    """The storyboard for `clip`: which stretches to keep and what to draw when
    (all times are source seconds). Raises NotForReel when the clip is no reel,
    and what the caller raises (no credit, a stage timeout...). None when there
    is no usable plan (the answer was not JSON twice, the window is too long):
    the reel is then made without drawings."""
    toks = _tokens(clip, words, word_times)
    if len(toks) < MIN_WORDS:
        raise NotForReel("has hardly a word in it")
    if len(toks) > MAX_WORDS:
        logger.info("reel plan: %d words in the clip, no plan", len(toks))
        return None
    data = _ask(caller, _payload(toks, min_s, max_s, _opening_question(clip, toks)), notes)
    if data is None:
        return None
    if notes and ai_notes.leaks(json.dumps(data, ensure_ascii=False), notes):
        logger.warning("reel plan: the answer repeats the owner's notes; no drawings for this reel")
        return None  # what is drawn is shown on screen: the notes never are
    return build(data, toks, clip, min_s=min_s, max_s=max_s, names=_people(w.speaker for w in words),
                 ordinary=said.lower_case(w.word for w in words))
