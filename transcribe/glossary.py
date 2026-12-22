"""The owner's list of names and terms: "heard as" -> "write as".

Zoom and WhisperX write a name the way it sounds ("post grass"). The list is
applied once, right after a transcript is read, so everything made from it agrees:
captions, titles, drawings, descriptions, the uploaded caption track. No AI: an
entry is found as whole words, in any case, with spaces or hyphens between them.

An entry counts for every meeting or for one team (publish/series.py); the team's
own entry wins. Words of a finished meeting's titles and Shorts that look like names
and that nobody has settled yet are offered on the page as new entries.

Kept in storage_dir/state/glossary.json, never in git: the terms are the company's.
A meeting that was already edited keeps its words; a new entry counts from the next
meeting on.
"""

from __future__ import annotations

import re
import threading
from collections import Counter

from core.logging import get_logger
from core.models import Word
from core.said import NOT_NAMES, shaped
from ledger import files

logger = get_logger(__name__)

FILE = "glossary.json"
MAX_ENTRIES = 500
MAX_HEARD, MAX_WRITE = 200, 60  # characters
MAX_OFFERS, MAX_OFFERS_PER_MEETING = 50, 5
MAX_FINE = 1000

_lock = threading.RLock()
_TOKEN = re.compile(r"[^\W_][\w'’.&+-]*")
_SENTENCE_END = re.compile(r"[.!?…:][\"')\]]*$")


# ------------------------------------------------------------------ the file


def _path():
    return files.state_dir() / FILE


def _read() -> dict:
    data = files.read_json(_path(), {})
    data = data if isinstance(data, dict) else {}

    def rows(name: str, *need: str) -> list[dict]:
        value = data.get(name)
        return [r for r in value if isinstance(r, dict) and all(isinstance(r.get(k), str) and r[k] for k in need)
                ] if isinstance(value, list) else []

    fine = data.get("fine")
    return {"entries": rows("entries", "id", "heard", "write"), "offers": rows("offers", "word"),
            "fine": [w for w in fine if isinstance(w, str)] if isinstance(fine, list) else []}


def _write(data: dict) -> None:
    files.write_json(_path(), data)


def entries() -> list[dict]:
    """Every entry: {id, heard, write, team}; team None = every meeting."""
    return [{"id": r["id"], "heard": r["heard"], "write": r["write"], "team": r.get("team") or None}
            for r in _read()["entries"]]


def offers() -> list[dict]:
    """Words that look like names and are not settled, the most often seen first."""
    found = [{"word": r["word"], "seen": int(r.get("seen") or 1), "example": str(r.get("example") or ""),
              "meeting": str(r.get("meeting") or ""), "team": r.get("team") or None} for r in _read()["offers"]]
    return sorted(found, key=lambda r: -r["seen"])


# ------------------------------------------------------------------ changing it


def _heard(text: str) -> list[str]:
    """The ways it is heard, one or several separated by commas, in one plain form."""
    ways = [" ".join(re.split(r"[\s\-]+", way.strip().lower())).strip() for way in text.split(",")]
    return list(dict.fromkeys(way for way in ways if way))


def save(heard: str, write: str, team: str | None = None, entry_id: str | None = None) -> dict:
    """Add an entry, or change the one with `entry_id`. An entry of the same team
    that is heard the same way is replaced. Raises ValueError with a plain message,
    KeyError for an entry or a team that isn't there."""
    from publish import series

    heard, write = " ".join(str(heard or "").split()), " ".join(str(write or "").split())
    ways = _heard(heard)
    if not ways or not all(len(re.sub(r"\W", "", way)) >= 2 for way in ways):
        raise ValueError("Say how it is heard: at least two letters.")
    if not re.search(r"\w", write):
        raise ValueError("Say how it is written.")
    if len(heard) > MAX_HEARD or len(write) > MAX_WRITE:
        raise ValueError(f"Too long: at most {MAX_HEARD} characters for how it is heard, {MAX_WRITE} for how it is written.")
    if any(c in heard + write for c in "<>"):
        raise ValueError("No < or > signs.")
    key = None
    if team:
        row = series.lookup_key(team)
        if row is None:
            raise KeyError(team)
        key = row.key
    with _lock:
        data = _read()
        if entry_id and not any(r["id"] == entry_id for r in data["entries"]):
            raise KeyError(entry_id)
        entry = {"id": entry_id or files.new_id()[:12], "heard": heard, "write": write, "team": key}
        kept = []
        for r in data["entries"]:
            if r["id"] == entry["id"]:
                continue
            if (r.get("team") or None) == key:  # what is heard the same way now belongs to the new entry
                left = [way for way in _heard(r["heard"]) if way not in ways]
                if not left:
                    continue
                if len(left) < len(_heard(r["heard"])):
                    r = {**r, "heard": ", ".join(left)}
            kept.append(r)
        if len(kept) >= MAX_ENTRIES:
            raise ValueError(f"The list is full ({MAX_ENTRIES} entries): take one off first.")
        data["entries"] = [*kept, entry]
        settled = {*ways, *_heard(write)}
        data["offers"] = [r for r in data["offers"] if not settled & set(_heard(r["word"]))]
        _write(data)
    return entry


def remove(entry_id: str) -> bool:
    with _lock:
        data = _read()
        kept = [r for r in data["entries"] if r["id"] != entry_id]
        if len(kept) == len(data["entries"]):
            return False
        _write({**data, "entries": kept})
        return True


def is_fine(word: str) -> bool:
    """The offered word is right as it is: it is not offered again. False when it was not offered."""
    with _lock:
        data = _read()
        kept = [r for r in data["offers"] if r["word"].lower() != word.strip().lower()]
        if len(kept) == len(data["offers"]):
            return False
        data["fine"] = [*data["fine"], word.strip().lower()][-MAX_FINE:]
        _write({**data, "offers": kept})
        return True


# ------------------------------------------------------------------ applying it


class Fixer:
    """The entries that count for one meeting, ready to be applied."""

    def __init__(self, found: list[dict]) -> None:
        self._write: dict[str, str] = {}
        for entry in sorted(found, key=lambda e: bool(e.get("team"))):  # the team's own entry wins
            for way in _heard(entry["heard"]):
                self._write[way] = entry["write"]
        ways = sorted(self._write, key=len, reverse=True)  # "post grass query" before "post grass"
        self._pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(r"[\s\-]+".join(map(re.escape, way.split())) for way in ways) + r")(?!\w)",
            re.IGNORECASE) if ways else None

    def __bool__(self) -> bool:
        return self._pattern is not None

    def _as(self, found: re.Match) -> str:
        return self._write[_heard(found[0])[0]]

    def text(self, text: str) -> str:
        return self._pattern.sub(self._as, text) if self._pattern else text

    def words(self, words: list[Word]) -> list[Word]:
        """The same for a word list. A name heard as several single words
        (WhisperX) becomes one, over the time they took."""
        if not self._pattern:
            return words
        out: list[Word] = []
        run: list[Word] = []  # single words of one speaker, in a row
        for w in [*words, None]:
            if run and (w is None or w.speaker != run[-1].speaker or len(w.word.split()) != 1):
                out += self._run(run)
                run = []
            if w is not None and len(w.word.split()) == 1:
                run.append(w)
            elif w is not None:
                out.append(w.model_copy(update={"word": self.text(w.word)}))
        return out

    def _run(self, run: list[Word]) -> list[Word]:
        text, starts = "", []
        for w in run:
            starts.append(len(text))
            text += w.word.strip() + " "
        ends = [*(s - 1 for s in starts[1:]), len(text) - 1]
        out, i = [], 0
        for m in self._pattern.finditer(text):
            first = next(k for k in range(len(run)) if ends[k] > m.start())
            last = next(k for k in range(first, len(run)) if ends[k] >= m.end())
            if first < i:
                continue  # two names inside one word: the first one counts
            out += run[i:first]
            out.append(run[first].model_copy(update={
                "word": text[starts[first]: m.start()] + self._as(m) + text[m.end(): ends[last]],
                "end": run[last].end,
                "overlap_candidate": any(w.overlap_candidate for w in run[first: last + 1])}))
            i = last + 1
        return out + run[i:]


def for_topic(topic: str | None) -> Fixer:
    """What counts for a meeting of this name: the general entries and its team's."""
    from publish import series

    row = series.lookup(topic)
    key = row.key if row else None
    return Fixer([e for e in entries() if e["team"] is None or e["team"] == key])


# ------------------------------------------------------------------ offering


def _spoken_names(text: str) -> tuple[dict[str, str], Counter]:
    """(the names in a transcript, each with a few words around it; how often every
    word is said in small letters). A name is a run of words with a capital that
    is not the start of a sentence, or a word shaped like one ("MQTT", "ESP32")."""
    tokens = text.split()
    small = Counter(w.lower() for t in tokens for w in _TOKEN.findall(t) if w[0].islower())
    names: dict[str, str] = {}
    run: list[str] = []

    def done(end: int) -> None:
        """The run ends before token `end`."""
        if run:
            names.setdefault(" ".join(run), " ".join(tokens[max(0, end - len(run) - 4): end + 4])[:120])
            run.clear()

    for i, token in enumerate(tokens):
        found = _TOKEN.search(token)
        word = re.sub(r"['’]s?$", "", found[0].rstrip(".'’-")) if found else ""
        start = i == 0 or _SENTENCE_END.search(tokens[i - 1]) is not None
        named = len(word) > 1 and (shaped(word) or (word[0].isupper() and not start))
        if not named:
            done(i)
            continue
        run.append(word)
        if token.rstrip("\"')").endswith((",", ".", "!", "?", ";", ":")) or len(run) == 3:
            done(i + 1)
    done(len(tokens))
    return names, small


def offer(transcript: str, published: list[str], *, people: set[str], meeting: str = "", team: str | None = None) -> list[str]:
    """Look through what a meeting publishes for names nobody has settled and put
    them on the page. `people`: the name parts (lower case) of those who spoke,
    whose spelling is known. Returns the words that were offered."""
    from publish.describe import _KNOWN_TOOLS

    names, small = _spoken_names(transcript)
    shown = " " + " ".join(re.sub(r"[^\w]+", " ", t.lower()) for t in published) + " "
    with _lock:
        data = _read()
        settled = {w for e in data["entries"] for w in [*_heard(e["heard"]), *_heard(e["write"])]} | set(data["fine"])
        found = []
        for name, example in names.items():
            low = name.lower()
            parts = low.split()
            if (len(low) < 3 or low in settled or f" {' '.join(re.sub(r'[^\w]+', ' ', low).split())} " not in shown
                    or all(p in NOT_NAMES or p in _KNOWN_TOOLS or p in people or small[p] or p in settled for p in parts)
                    or any(p in people for p in parts)):
                continue
            found.append((name, example))
        found = found[:MAX_OFFERS_PER_MEETING]
        if not found:
            return []
        rows = {r["word"].lower(): r for r in data["offers"]}
        for name, example in found:
            before = rows.pop(name.lower(), None)
            rows[name.lower()] = {"word": name, "seen": int((before or {}).get("seen") or 0) + 1, "example": example,
                                  "meeting": meeting, "team": team}
        _write({**data, "offers": list(rows.values())[-MAX_OFFERS:]})
    return [name for name, _ in found]


def offer_from(job, words: list[Word], published: list[str]) -> list[str]:
    """offer() for a finished job. Never raises: a hint must not cost the job."""
    from autopilot import never_post
    from publish import describe, series

    try:
        if never_post.match_job(job) is not None:
            return []
        topic = (job.zoom_meeting or {}).get("topic") or job.title
        row = series.lookup(topic)
        return offer(" ".join(w.word for w in words), [t for t in published if t], people=describe._speaker_names(job),
                     meeting=job.title, team=row.key if row else None)
    except Exception:
        logger.exception("job %s: no names could be offered for the glossary", job.job_id)
        return []
