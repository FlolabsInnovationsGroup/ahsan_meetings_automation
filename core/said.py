"""Was it said? One check for every short text we draw on a picture or put in a
title: a number or a name in it must be among the words that were spoken.

It only looks at what a text claims by a number or a capital letter. Other words
may be the AI's own ("Stop guessing your cache size"); whether a title is about
the right subject is publish/describe._grounded's question.
"""

from __future__ import annotations

import re
import unicodedata

_UNITS = {w: i for i, w in enumerate((
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"))}
_UNITS.update({"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
               "eighty": 80, "ninety": 90})
_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")
# a number standing on its own ("800", "3.3V", "12 ms"); the digits inside a name
# like "ESP32" are not a number the text states
LONE_NUMBER = re.compile(r"(?<![A-Za-z0-9.,])\d+(?:[.,]\d+)*(?!\d|(?:st|nd|rd|th)\b)", re.IGNORECASE)
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
_NEW_SENTENCE = re.compile(r"[.!?:;…]")
_ENDINGS = ("ing", "ed", "es", "s")

NOT_ACRONYMS = {"ok", "us", "uk", "it", "vs", "pm", "am", "and", "the", "not", "why", "how", "faq", "tbd", "eta", "fyi"}
# capitalised words that are never a name
NOT_NAMES = {
    # little words and question words that start sentences
    "the", "and", "but", "for", "nor", "yet", "our", "your", "his", "her", "its", "their", "she", "they",
    "why", "how", "what", "when", "where", "who", "whom", "whose", "which", "this", "that", "these", "those",
    "there", "here", "then", "than", "with", "from", "into", "onto", "over", "under", "about", "after",
    "before", "while", "because", "since", "also", "just", "only", "still", "next", "last", "first", "second",
    "third", "new", "old", "open", "some", "any", "all", "most", "more", "much", "many", "one", "two", "three",
    "let", "lets", "can", "could", "should", "would", "will", "may", "might", "must", "yes", "not", "now",
    "today", "tomorrow", "yesterday", "tonight", "again", "maybe", "sure", "okay", "please", "thanks",
    # meeting words
    "meeting", "meetings", "team", "weekly", "daily", "sync", "call", "standup", "update", "updates", "highlights",
    "highlight", "summary", "overview", "intro", "introduction", "agenda", "questions", "question", "discussion",
    "review", "plan", "plans", "status", "demo", "goals", "goal", "notes", "topic", "topics", "recap", "welcome",
    "steps", "step", "wrap", "outro", "closing", "action", "items", "item", "progress", "decision", "decisions",
    "short", "shorts", "clip", "video", "part", "session", "sessions", "week", "month", "year",
    # days and months
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "january", "february", "march",
    "april", "june", "july", "august", "september", "october", "november", "december",
    # the brand is a hashtag of its own
    "flolabs", "flomad", "flomadlabs",
}


# ------------------------------------------------------------------ numbers


def numbers_said(text: str) -> set[str]:
    """Every number said in `text`, as digit strings: digits as written, number
    words alone and put together ("twenty five" is 25, "two hundred" is 200,
    "three point three" is 3.3)."""
    said: set[str] = set()
    cur = total = 0
    run = False
    before = ""  # the number just said, for "<number> point <number>"
    point = False
    for w in [*re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", text.lower().replace("-", " ")), ""]:
        if w in _UNITS:
            cur += _UNITS[w]
            said.add(str(_UNITS[w]))
            run = True
            if point:
                said.add(f"{before}.{_UNITS[w]}")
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
                before = str(total + cur)
                said.add(before)
                total = cur = 0
                run = False
                if w == "point":
                    point = True
                    continue
            if w[:1].isdigit():
                said.add(w.replace(",", ""))
        point = False
    return said


def numbers_ok(text: str, spoken: str, *, lone: bool = False) -> bool:
    """Every number in `text` was said, as digits or as words. `lone`: digits
    inside a name ("ESP32") don't count."""
    found = (LONE_NUMBER if lone else _DIGITS).findall(text)
    said = numbers_said(spoken) if found else set()
    return all(n.replace(",", "") in said for n in found)


# ------------------------------------------------------------------ names


def _stem(word: str) -> str:
    for end in _ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= 3:
            word = word[: -len(end)]
            break
    return word.removesuffix("e") if len(word) > 3 else word


class Spoken:
    """The words that were said, ready to be asked about."""

    def __init__(self, text: str) -> None:
        self.text = text
        self._low = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
        words = [w.split("'")[0] for w in _WORD.findall(self._low)]
        self._words = set(words)
        self._initials = "".join(w[0] for w in words if w)
        self._stems = {_stem(w) for w in self._words}
        self._compact = re.sub(r"[\W_]", "", self._low)

    def has(self, word: str) -> bool:
        """Said as it is, in another form ("caches" for "cache"), in pieces ("Flo
        Brain", "ESP 32"), spelled out ("M C P") or in full ("frames per second")."""
        low = unicodedata.normalize("NFKC", word).lower().replace("’", "'").split("'")[0]
        if low in self._words or _stem(low) in self._stems:
            return True
        if _shaped(word) and len(low) >= 3:
            if any(c.isdigit() for c in low) or not word.isupper():
                return low in self._compact
            return low in self._initials
        return False


def _shaped(word: str) -> bool:
    """A word that looks like a name wherever it stands: "ESP32", "FloBrain", "MQTT"."""
    if any(c.isdigit() for c in word):
        return any(c.isupper() for c in word) and re.fullmatch(r"\d+(?:st|nd|rd|th|x|k|m|s|ms|v|w|g|gb|mb|kb)",
                                                               word, re.IGNORECASE) is None
    return bool(re.search(r"[a-z][A-Z]", word)) or (len(word) >= 2 and word.isupper()
                                                    and word.lower() not in NOT_ACRONYMS)


def unsaid(text: str, spoken: str | Spoken, *, strict: bool = False) -> str:
    """The first number or name in `text` that nobody said, "" when there is none.

    A name is a word shaped like one, or one with a capital letter inside a
    sentence. The first word of a sentence has its capital anyway, and in a text
    where every word has one ("How It Works") the capital says nothing: such
    words pass, unless `strict` (labels, which are the speaker's own nouns)."""
    spoken = spoken if isinstance(spoken, Spoken) else Spoken(spoken)
    said = None
    for number in LONE_NUMBER.finditer(text):
        said = numbers_said(spoken.text) if said is None else said
        if number[0].replace(",", "") not in said:
            return number[0]
    words = list(_WORD.finditer(text))
    capital = [w[0][:1].isupper() for w in words]
    long_ones = [up for w, up in zip(words, capital, strict=True) if len(w[0]) >= 4]
    every_word = len(long_ones) >= 2 and all(long_ones)
    for i, w in enumerate(words):
        word = w[0]
        if len(word) < 2 or word.lower() in NOT_NAMES:
            continue
        first = i == 0 or _NEW_SENTENCE.search(text[words[i - 1].end(): w.start()]) is not None
        # "Initech Labs setup": a first word that belongs to a name of two words
        pair = first and capital[i] and i + 1 < len(words) and capital[i + 1] and not every_word
        named = _shaped(word) or (capital[i] and (strict or pair or not (first or every_word)))
        if named and not spoken.has(word):
            return word
    return ""
