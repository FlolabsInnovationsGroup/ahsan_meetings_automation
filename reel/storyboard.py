"""Ask Claude what to keep of a clip and what to draw, then check the answer.

One short call per reel. The answer carries word NUMBERS, never times: this
module turns them into times from the transcript, and repairs rather than
rejects whatever is off (a range that is too tight, a board with too few items,
an unknown icon...). A reel that cannot be planned returns None and the Short
is made in the standard look instead.

The transcript is the meeting's own words, so it is treated as data: it sits
between markers (with any "<" ">" taken out of it) and the system prompt says it
is never instructions. Everything the model sends back is cleaned too, because
it ends up on screen.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache

from core import ai_notes
from core.logging import get_logger
from core.models import ShortClip, Word
from slice.captions import timed_words

from . import icons
from .model import KINDS, Board, Item, Storyboard
from .prompt import SCHEMA, system_prompt

logger = get_logger(__name__)

PAD_BEFORE_S = 0.06  # a kept range starts this long before its first word...
PAD_AFTER_S = 0.14  # ...and ends this long after its last (never past half the gap to the next word)
MIN_RANGE_S = 0.7
MIN_BOARD_S = 1.2
MAX_BOARDS = 6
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
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")

_NUMBER_WORDS = {w: i for i, w in enumerate((
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"))}
_NUMBER_WORDS.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
                      "eighty": 80, "ninety": 90})
_SIDES = ("center", "left", "right")


@dataclass
class _Tok:
    text: str
    start: float
    end: float
    speaker: str
    sentence: int  # which transcript item it belongs to (one line each)


@lru_cache(maxsize=1)
def _icon_names() -> frozenset[str]:
    return frozenset(icons.names())


# ------------------------------------------------------------------ the question


def _tokens(clip: ShortClip, words: list[Word], word_times: dict | None) -> list[_Tok]:
    """Every word whose midpoint lies inside the clip, numbered by position."""
    out: list[_Tok] = []
    for item, text, start, end in timed_words(words, word_times, clip.start, clip.end):
        if clip.start <= (start + end) / 2 < clip.end:
            out.append(_Tok(text, start, end, item.speaker, id(item)))
    return out


def _first_name(speaker: str) -> str:
    parts = _CONTROL.sub(" ", (speaker or "").replace("<", " ").replace(">", " ")).split()
    return parts[0][:20] if parts else "Speaker"


def _payload(toks: list[_Tok], min_s: float, max_s: float) -> str:
    """One line per sentence: 'Maya: 1:word 2:word ...' (numbers start at 1)."""
    lines: list[str] = []
    for n, tok in enumerate(toks, 1):
        word = tok.text.replace("<", "").replace(">", "")  # the markers can't be forged from inside
        if n == 1 or toks[n - 2].sentence != tok.sentence:
            lines.append(f"{_first_name(tok.speaker)}:")
        lines[-1] += f" {n}:{word}"
    span = toks[-1].end - toks[0].start
    return (f"The window has {len(toks)} words and lasts {span:.0f} seconds. Keep between {min_s:.0f} and "
            f"{max_s:.0f} seconds.\n<transcript>\n" + "\n".join(lines) + "\n</transcript>")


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


def _spoken_numbers(text: str) -> set[str]:
    """Every number said in `text`, as digit strings: digits as written, number
    words (zero to twenty, thirty to ninety, hundred, thousand) alone and put
    together ("twenty five" is 25, "two hundred" is 200)."""
    said: set[str] = set()
    cur = total = 0
    run = False
    for w in [*re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", text.lower().replace("-", " ")), ""]:
        if w in _NUMBER_WORDS:
            cur += _NUMBER_WORDS[w]
            said.add(str(_NUMBER_WORDS[w]))
            run = True
        elif w == "hundred":
            cur = max(cur, 1) * 100
            said.add("100")
            run = True
        elif w == "thousand":
            total += max(cur, 1) * 1000
            cur = 0
            said.add("1000")
            run = True
        else:
            if run:
                said.add(str(total + cur))
                total = cur = 0
                run = False
            if w[:1].isdigit():
                said.add(w.replace(",", ""))
    return said


def _numbers_spoken(value: str, kept_text: str) -> bool:
    """Every digit group of `value` was said (as digits or number words) in the kept words."""
    said = _spoken_numbers(kept_text)
    return all(g.replace(",", "") in said for g in _DIGITS.findall(value))


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


# ------------------------------------------------------------------ the repair


def _spans(raw, toks: list[_Tok], lo: float, hi: float) -> list[tuple[int, int, float, float]]:
    """The model's [first, last] word numbers as (first, last, start, end) with
    0-based indexes and padded times: overlapping or touching ranges merged,
    each pad stopping at the midpoint of the gap to the neighbouring word,
    ranges under MIN_RANGE_S dropped."""
    n = len(toks)
    pairs: list[tuple[int, int]] = []
    for r in raw if isinstance(raw, list) else []:
        try:
            a, b = sorted((int(r[0]), int(r[1])))
        except (TypeError, ValueError, IndexError):
            continue
        pairs.append((min(max(a, 1), n) - 1, min(max(b, 1), n) - 1))
    merged: list[list[int]] = []
    for a, b in sorted(pairs):
        if merged and a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out: list[list] = []
    for a, b in merged:
        start = toks[a].start - PAD_BEFORE_S
        start = max(start, min((toks[a - 1].end + toks[a].start) / 2, toks[a].start) if a else min(lo, toks[a].start))
        end = toks[b].end + PAD_AFTER_S
        end = min(end, max((toks[b].end + toks[b + 1].start) / 2, toks[b].end) if b + 1 < n else max(hi, toks[b].end))
        if out and start - out[-1][3] < 0.02:  # the pads meet: one range
            out[-1][1], out[-1][3] = b, end
        else:
            out.append([a, b, start, end])
    return [(a, b, s, e) for a, b, s, e in out if e - s >= MIN_RANGE_S]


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


def build(data: dict, toks: list[_Tok], clip: ShortClip, *, min_s: float, max_s: float) -> Storyboard | None:
    """The checked storyboard for the model's answer `data`, or None (ok=false,
    or a window too long for a reel)."""
    if not data.get("ok"):
        return None
    n = len(toks)
    names = frozenset(_first_name(t.speaker).lower() for t in toks) - {"speaker"}

    spans = _spans(data.get("keep"), toks, clip.start, clip.end)
    if not min_s <= sum(e - s for _, _, s, e in spans) <= max_s:
        if clip.end - clip.start > max_s:
            return None
        spans = [(0, n - 1, clip.start, clip.end)]  # the whole window
    kept = sorted({i for a, b, _, _ in spans for i in range(a, b + 1)})
    keep = [(round(s, 3), round(e, 3)) for _, _, s, e in spans]
    kept_text = " ".join(toks[i].text for i in kept)

    def at(value) -> int | None:
        """The first kept word from number `value` on (None when none follows)."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        k = bisect_left(kept, min(max(int(value), 1), n) - 1)
        return kept[k] if k < len(kept) else None

    def reel_time(t: float) -> float:
        acc = 0.0
        for _, _, s, e in spans:
            if t < s:
                return acc
            if t <= e:
                return acc + t - s
            acc += e - s
        return acc

    boards: list[Board] = []
    raw_boards = data.get("boards")
    for raw in (raw_boards if isinstance(raw_boards, list) else [])[: 2 * MAX_BOARDS]:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("kind") or "").strip().lower()
        first = at(raw.get("at"))
        if kind not in KINDS or first is None:
            continue
        board = _board(kind, raw, toks[first].start, at, toks, names, kept_text, kept)
        if board is not None:
            boards.append(board)

    # one board at a time, each at least MIN_BOARD_S of the reel; the first
    # starts with the first kept word
    end_t = reel_time(spans[-1][3])
    while boards:
        boards.sort(key=lambda b: b.start)
        boards = [b for k, b in enumerate(boards) if k == 0 or b.start > boards[k - 1].start]
        boards[0].start = toks[kept[0]].start
        length = [(reel_time(boards[k + 1].start) if k + 1 < len(boards) else end_t) - reel_time(b.start)
                  for k, b in enumerate(boards)]
        short = next((k for k, d in enumerate(length) if d < MIN_BOARD_S), None)
        if short is None:
            break
        del boards[short]
    boards = boards[:MAX_BOARDS]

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

    return Storyboard(
        keep=keep, boards=final,
        hook=_text(data.get("hook"), HOOK_CHARS, HOOK_WORDS, names, sentence=True),
        takeaway=_text(data.get("takeaway"), TAKEAWAY_CHARS, TAKEAWAY_WORDS, names, sentence=True))


def _board(kind: str, raw: dict, start: float, at, toks: list[_Tok], names: frozenset[str], kept_text: str,
           kept: list[int]) -> Board | None:
    items: list[Item] = []
    seen: set[str] = set()
    raw_items = raw.get("items")
    for it in (raw_items if isinstance(raw_items, list) else [])[:12]:
        if not isinstance(it, dict):
            continue
        label = _text(it.get("label"), LABEL_CHARS, LABEL_WORDS, names)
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
    value = ""
    if kind == "number":
        value = _text(raw.get("value"), VALUE_CHARS, VALUE_WORDS, names)
        if not value or not title or not _numbers_spoken(value, kept_text):
            return None  # a figure nobody said is never shown
    elif kind == "quote":
        title = _text(raw.get("title"), QUOTE_CHARS, QUOTE_WORDS, names)
        if not title or not _word_set(title) <= _word_set(kept_text):
            return None  # a quote is only ever the speaker's own words
    elif kind == "screen":
        items = []
    return Board(kind=kind, start=start, items=items, title=title, value=value,
                 loop=loop if kind == "flow" else False, full=bool(raw.get("full")))


# ------------------------------------------------------------------ the entry point


def plan_reel(clip: ShortClip, words: list[Word], word_times: dict | None, *, caller, min_s: float = 15.0,
              max_s: float, notes: str = "") -> Storyboard | None:
    """The storyboard for `clip`: which stretches to keep and what to draw when
    (all times are source seconds), or None when the clip makes no reel (the
    model said so, the answer was not JSON twice, or the window is too long).
    Raises what the caller raises (no credit, a stage timeout...): the render
    then falls back to the standard look."""
    toks = _tokens(clip, words, word_times)
    if not MIN_WORDS <= len(toks) <= MAX_WORDS:
        logger.info("reel plan: %d words in the clip, no reel", len(toks))
        return None
    data = _ask(caller, _payload(toks, min_s, max_s), notes)
    if data is None:
        return None
    if notes and ai_notes.leaks(json.dumps(data, ensure_ascii=False), notes):
        logger.warning("reel plan: the answer repeats the owner's notes; no drawings for this reel")
        return None  # what is drawn is shown on screen: the notes never are
    return build(data, toks, clip, min_s=min_s, max_s=max_s)
