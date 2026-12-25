"""Was it said? One check for every short text we draw on a picture or put in a
title: a number or a name in it must be among the words that were spoken.

It only looks at what a text claims by a number or a capital letter. Other words
may be the AI's own ("Stop guessing your cache size"); whether a title is about
the right subject is publish/describe._grounded's question.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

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
# products and tools: a name whatever the words around it look like
KNOWN_TOOLS = {
    "redis", "kafka", "docker", "postgres", "grafana", "nginx", "celery", "pytest", "vite", "kubernetes",
    "python", "rust", "linux", "ubuntu", "arduino", "raspberry", "jetson", "ros", "opencv", "pytorch",
    "tensorflow", "numpy", "pandas", "fastapi", "django", "flask", "react", "vue", "angular", "svelte",
    "mongodb", "sqlite", "mysql", "rabbitmq", "terraform", "ansible", "jenkins", "github", "gitlab",
    "zoom", "youtube", "whisper", "whisperx", "ffmpeg", "unity", "unreal", "blender", "gazebo", "esp",
    "claude", "anthropic", "openai", "chatgpt", "gemini", "ollama", "llama", "cursor", "copilot", "langchain",
}
# little words and plain verbs that get a capital in a title without being a name
_LITTLE = {
    "it", "is", "are", "was", "were", "be", "been", "am", "do", "does", "did", "done", "to", "of", "in", "on", "at", "by",
    "as", "if", "or", "an", "no", "so", "up", "out", "off", "we", "you", "me", "my", "us", "he", "him", "them", "get",
    "gets", "got", "has", "have", "had", "own", "too", "very", "go", "goes", "make", "makes", "made", "stop", "use",
    "works", "work", "really", "never", "always", "every", "without", "between", "through", "back", "down",
}
# words that carry no meaning of their own: their first letters in a row are chance, not a name said in full
_FILLER = _LITTLE | {
    "the", "and", "but", "for", "with", "this", "that", "these", "those", "what", "when", "where", "which", "who", "why", "how",
    "all", "any", "our", "your", "his", "her", "their", "its", "they", "she", "can", "could", "will", "would", "should", "not",
    "then", "than", "there", "here", "just", "like", "also", "well", "now", "yes", "yeah", "okay", "some", "into", "from",
    "about", "because", "saw", "see", "say", "said", "know", "think", "want", "let", "put", "take", "come", "came", "went",
}
# may stand inside a name said in full: "frames per second", "return on investment"
_INNER = {"per", "of", "and", "on", "in", "to", "the", "it", "as", "for", "a"}
# names whose full form begins with a little word
_IN_FULL = {"diy": "do it yourself", "asap": "as soon as possible", "wip": "work in progress", "fyi": "for your information"}


# ------------------------------------------------------------------ numbers


_BIG = {"thousand": 1000, "million": 10**6, "billion": 10**9}
# words that state a figure without being a number: what was said instead counts too
_FIGURES = [(re.compile(rf"\b(?:{word})\b", re.IGNORECASE), re.compile(rf"\b(?:{same})", re.IGNORECASE)) for word, same in (
    ("half|halve[sd]?|halving", r"half|halv|(?:50|fifty) ?(?:%|percent|per cent)"),
    (r"twice|doubl(?:e[sd]?|ing)(?![ -](?:check|click|tap))|twofold", r"twice|doubl|twofold|(?:2|two)[ -]?(?:x\b|times|fold)"),
    ("thrice|tripl(?:e[sd]?|ing)|threefold", r"thrice|tripl|threefold|(?:3|three)[ -]?(?:x\b|times|fold)"),
    ("quadrupl(?:e[sd]?|ing)|fourfold", r"quadrupl|fourfold|(?:4|four)[ -]?(?:x\b|times|fold)"),
    ("tenfold", r"tenfold|(?:10|ten)[ -]?(?:x\b|times|fold)"),
    # "a third of the cost" is a figure; "this quarter the team" and "the third option" are not
    (r"(?:a|one|two)[ -]thirds?|thirds? (?:of|the|less|more|cheaper|faster)", r"third|(?:33|66|67) ?(?:%|percent)"),
    ((r"(?:a|one|three)[ -]quarters?|(?<!this )(?<!last )(?<!next )(?<!per )(?<!each )(?<!every )(?<!first )(?<!second )"
     r"(?<!third )(?<!fourth )quarters? (?:of|the|less|more|cheaper|faster)"),
     r"quarter|(?:25|75|twenty[ -]five|seventy[ -]five) ?(?:%|percent)"),
    (r"(?:a|one|two|three|four)[ -]fifths?|fifths? of", r"fifth|(?:20|twenty) ?(?:%|percent)"),
    (r"(?:a|one)[ -]tenth|tenths? of", r"tenth|(?:10|ten) ?(?:%|percent)"),
    *((rf"{word}[ -]?fold", rf"(?:{number}|{word})[ -]?(?:x\b|times|fold)") for word, number in (
        ("five", 5), ("six", 6), ("seven", 7), ("eight", 8), ("nine", 9), ("twelve", 12), ("fifteen", 15), ("twenty", 20),
        ("fifty", 50), ("hundred", 100))),
    ("dozens?", "dozen"), ("hundreds", "hundreds"), ("thousands", "thousands"), ("millions", "millions"),
    ("billions", "billions"))]


def _numbers(text: str) -> tuple[set[str], list[tuple[str, str]]]:
    """Every number in `text` with the parts of those written as words, and the
    numbers written as words as (value, the word after it)."""
    words = re.findall(r"[a-z]+|\d+(?:[.,]\d+)*", text.lower().replace("-", " "))
    found: set[str] = set()
    whole: list[tuple[str, str]] = []
    i = 0
    while i < len(words):
        if words[i][0].isdigit():
            found.add(words[i].replace(",", ""))
        if words[i] not in _UNITS and words[i] not in _BIG and words[i] != "hundred":
            i += 1
            continue
        total = cur = 0
        tens = False  # "twenty" waits for its "five"; two numbers in a row are otherwise two numbers
        first = i
        for w in words[first:]:
            unit = _UNITS.get(w)
            if unit is not None:
                if i > first and words[i - 1] in _UNITS and not (tens and 0 < unit < 10):
                    break
                cur += unit
                tens = unit >= 20
                found.add(str(unit))
            elif w == "hundred":
                cur = max(cur, 1) * 100
                found.add("100")
            elif w in _BIG:
                total += max(cur, 1) * _BIG[w]
                cur = 0
                found.add(str(_BIG[w]))
            else:
                break
            i += 1
        value = str(total + cur)
        found.add(value)
        if words[i: i + 1] == ["point"] and _UNITS.get("".join(words[i + 1: i + 2]), 10) < 10:
            i += 1
            value += "."
            while i < len(words) and _UNITS.get(words[i], 10) < 10:
                value += str(_UNITS[words[i]])
                found.update((str(_UNITS[words[i]]), value))
                i += 1
        whole.append((value, "".join(words[i: i + 1])))
    return found, whole


def numbers_said(text: str) -> set[str]:
    """Every number said in `text`, as digit strings: digits as written, number
    words alone and put together ("twenty five" is 25, "two hundred" is 200,
    "three point three" is 3.3)."""
    return _numbers(text)[0]


def _unsaid_figure(text: str, spoken: str) -> str:
    """The first figure `text` states in words ("ninety", "ten", "twice") that nobody
    said, "" when there is none. "One" is an everyday word, but not in "one percent"."""
    whole = [value for value, after in _numbers(text)[1] if value != "1" or after in ("percent", "per")]
    if whole:
        known = numbers_said(spoken)
        for value in whole:
            if value not in known:
                return value
    for figure, same in _FIGURES:
        hit = figure.search(text)
        if hit and not same.search(spoken):
            return hit[0]
    return ""


def numbers_ok(text: str, spoken: str) -> bool:
    """`text` states a figure ("40%", "ten times", "half"), and all it states was
    said, as digits or as words."""
    digits = [n.replace(",", "") for n in _DIGITS.findall(text)]
    whole = [value for value, _ in _numbers(text)[1]]
    if not digits and not whole and not any(figure.search(text) for figure, _ in _FIGURES):
        return False
    known = numbers_said(spoken)
    return all(n in known for n in digits + whole) and not _unsaid_figure(text, spoken)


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
        self._row = [w for w in words if w]
        self._stems = {_stem(w) for w in self._words}
        self._compact = re.sub(r"[\W_]", "", self._low)

    def has(self, word: str) -> bool:
        """Said as it is, in another form ("caches" for "cache"), in pieces ("Flo
        Brain", "ESP 32"), spelled out ("M C P") or in full ("frames per second")."""
        low = unicodedata.normalize("NFKC", word).lower().replace("’", "'").split("'")[0]
        if low in self._words or _stem(low) in self._stems:
            return True
        if shaped(word) and len(low) >= 3:
            if any(c.isdigit() for c in low) or not word.isupper():
                return low in self._compact
            return self._in_full(low)
        return False

    def _in_full(self, low: str) -> bool:
        """Its letters were spelled out ("m c p"), or are the first ones of words with a meaning ("frames per
        second"). "As we saw" is no AWS."""
        n = len(low)
        if low in _IN_FULL and f" {_IN_FULL[low]} " in f" {' '.join(self._row)} ":
            return True
        for i in range(len(self._row) - n + 1):
            run = self._row[i: i + n]
            if all(w[0] == c for w, c in zip(run, low, strict=True)) and (all(len(w) == 1 for w in run) or (
                    run[0] not in _INNER and run[-1] not in _INNER
                    and all(w in _INNER or (len(w) >= 3 and w not in _FILLER) for w in run))):
                return True
        return False


def shaped(word: str) -> bool:
    """A word that looks like a name wherever it stands: "ESP32", "FloBrain", "MQTT"."""
    if any(c.isdigit() for c in word):
        return any(c.isupper() for c in word) and re.fullmatch(r"\d+(?:st|nd|rd|th|x|k|m|s|ms|v|w|g|gb|mb|kb)",
                                                               word, re.IGNORECASE) is None
    return bool(re.search(r"[a-z][A-Z]", word)) or (len(word) >= 2 and word.isupper()
                                                    and word.lower() not in NOT_ACRONYMS)


def lower_case(texts: Iterable[str]) -> set[str]:
    """The words written in small letters in `texts`: ordinary words, not names."""
    return {w for text in texts for w in _WORD.findall(text) if w.islower()}


def unsaid(text: str, spoken: str | Spoken, *, strict: bool = False, ordinary: set[str] | None = None) -> str:
    """The first number or name in `text` that nobody said, "" when there is none.

    A name is a word shaped like one, or one with a capital letter inside a
    sentence. The first word of a sentence has its capital anyway, and in a text
    where every word has one ("How It Works") the capital says nothing: such
    words pass, unless `strict` (labels, which are the speaker's own nouns). A
    known tool is a name anywhere. With `ordinary` (small-letter words of the
    meeting) a text where every word has a capital is checked too: a word that is
    neither said nor ordinary may be a name, and in doubt it counts as one."""
    spoken = spoken if isinstance(spoken, Spoken) else Spoken(spoken)
    said = None
    for number in LONE_NUMBER.finditer(text):
        said = numbers_said(spoken.text) if said is None else said
        if number[0].replace(",", "") not in said:
            return number[0]
    figure = _unsaid_figure(text, spoken.text)
    if figure:
        return figure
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
        low = word.lower()
        doubt = every_word and ordinary is not None and low not in ordinary and low not in _LITTLE
        named = shaped(word) or (capital[i] and (strict or pair or doubt or low in KNOWN_TOOLS
                                                 or not (first or every_word)))
        if named and not spoken.has(word):
            return word
    return ""
