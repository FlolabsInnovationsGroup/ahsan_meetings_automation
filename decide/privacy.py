"""Private things said aloud: found, and kept out of everything that can go public.

Three sources, no extra AI call: the judging pass marks a line with the code
"conf:<kind>" (decide/prompts.py), rules here find what a pattern can find (money
amounts, keys and passwords, addresses, phone numbers, the owner's own words), and
a line the AI gave no answer for counts as unsure.

A marked line is always taken with the rest of its sentence. What then happens is
the owner's choice (publish/settings.py): `privacy_mode` cut, warn or off, and for a
line that only may be private `privacy_unsure` hold, cut or keep. Three places make
sure a cut line is gone from every output:

- the cut list (edl/builder.py, `never`): these seconds are never put back, not by
  a rule that joins short gaps and not for a sentence's tail;
- the words (public_words): captions, transcripts, titles, descriptions, drawings
  and the excerpt for other programs are made from a word list without them;
- the moments (split_moments, SegmentJudgment.walled): the highlights and Shorts
  are cut from the recording itself, so they stop at such a line.

A person can say "this was fine" or "this is private" for a line of one meeting. The
answers are kept outside the job (state/privacy.json), by meeting, as short hashes:
the text itself is only in the job's own folder and goes with it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from core.logging import get_logger
from core.models import Moment, SegmentJudgment, Word
from ledger import files

logger = get_logger(__name__)

FILE = "privacy.json"  # in the job's folder: the lines; in state/: the answers
CATEGORY = "confidential"  # SegmentJudgment.removal_category of a line that was cut
MAX_JOIN_GAP_S = 1.0
MAX_SENTENCE_S = 20.0  # longer than this without a full stop is speech without full stops
MAX_ANSWERED_MEETINGS = 2000

# kind -> (its setting, what the AI is told, what the page says)
KINDS: dict[str, tuple[str, str, str]] = {
    "client": ("privacy_clients", "a client in trouble, or what a named client said, wants or pays", "about a client"),
    "money": ("privacy_money", "budgets, debts, invoices, prices agreed with somebody", "money"),
    "pay": ("privacy_pay", "what a person earns or asks for", "somebody's pay"),
    "health": ("privacy_health", "somebody's health or private life", "somebody's health or private life"),
    "person": ("privacy_people", "a complaint about a person, or how well somebody works", "a complaint about a person"),
    "secret": ("privacy_secrets", "a password, key, code or login read out", "a password or key"),
    "contact": ("privacy_contacts", "an email or home address, a phone number", "an address or phone number"),
    "asked": ("privacy_asked", "what somebody asks not to share or record", "somebody asked not to share it"),
}
OWN_WORD, UNREAD = "word", "unread"
OTHER = "other"  # private, says the AI, but about none of the KINDS: no switch turns it off
_OTHER_LABELS = {OWN_WORD: "one of your private words", UNREAD: "the AI gave no answer for it", "": "private"}


def label(kind: str) -> str:
    return KINDS[kind][2] if kind in KINDS else _OTHER_LABELS.get(kind, "private")


def kinds_on(cfg) -> list[str]:
    """The kinds the owner wants to be looked for; none when the pass is off."""
    return [] if cfg.privacy_mode == "off" else [k for k, (setting, _, _) in KINDS.items() if getattr(cfg, setting)]


# ------------------------------------------------------------------ the rules

_NUMBER_WORD = (r"(?:a|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
                r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand"
                r"|million|billion|lakh|crore|half|few|couple)")
_CURRENCY = r"(?:dollars?|bucks|euros?|usd|eur|gbp|pkr|inr|aed|sar|rupees?|dirhams?|riyals?|pounds sterling)"
_MONEY = re.compile(
    r"[$€£₹]\s?\d|\b(?:usd|eur|gbp|pkr|inr|aed|rs\.)\s?\d"
    r"|\brs\s(?!(?:232|422|485)\b)\d"  # rupees, not the serial buses
    r"|\b\d{3,}(?:\.\d+)?\s?pounds\b|\b(?:\d+\s?[km]|hundred|thousand|million|billion)\s+pounds\b"  # fewer: a weight
    rf"|\b\d[\d,.]*\s?(?:k|m|bn|thousand|million|billion|hundred|lakh|crore)?\s?{_CURRENCY}\b"
    rf"|\b{_NUMBER_WORD}(?:[\s-]+(?:and\s+|of\s+)?{_NUMBER_WORD})*\s+{_CURRENCY}\b", re.IGNORECASE)
# keys that look like keys wherever they stand
_KEY = re.compile(
    r"\bsk-[\w-]{10,}|\b(?:AKIA|ASIA)[0-9A-Z]{12,}|\bgh[pousr]_\w{16,}|\bxox[abpr]-[\w-]{10,}|\bAIza[\w-]{20,}"
    r"|\beyJ[\w-]{10,}\.[\w-]{10,}|-----BEGIN [A-Z ]*KEY")
# "the password is hunter2"
_SECRET_IS = re.compile(
    r"\b(?:pass(?:word|code|phrase)|pin(?: code)?|(?:api|access|secret|private|license) key|(?:access|api|login|auth) token"
    r"|otp|verification code)\s*(?:is|was|=|:)\s*[\"']?(\S+)", re.IGNORECASE)
_NO_SECRET = frozenset(re.findall(
    r"\w+", "a an the not no in on at to of for from by and or so too very just still now then here there where what when who why how "
    "stored saved kept set reset changed changing sent being been going gone missing expired expiring invalid valid wrong "
    "right correct incorrect weak strong short long required needed optional hashed encrypted hidden shared public private "
    "secret different same new old working broken empty blank null never always already only also used exposed leaked "
    "rotated loaded read passed generated created checked something that this it"))
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|\b[\w.]+ at [\w-]+ dot (?:com|net|org|io|ai|co|dev|edu|pk|uk)\b", re.IGNORECASE)
_PHONE = re.compile(r"(?<![\w.,])\+?\(?\d[\d ().-]{7,}\d(?![\w,])")
_ASKED = re.compile(
    r"\b(?:do not|don't|dont|please don't|never) (?:share|publish|post|record|repeat|tell anyone|mention) (?:this|that|it|any of this)\b"
    r"|\boff the record\b|\b(?:keep|stays?|this is) (?:this |that |it )?(?:just )?between us\b|\bthis (?:is|stays) confidential\b"
    r"|\b(?:cut|edit|take|leave) (?:this|that) (?:part )?out\b|\b(?:stop|pause|turn off) the recording\b"
    r"|\bnot for the recording\b", re.IGNORECASE)


@lru_cache(maxsize=8)
def _own_words(text: str) -> re.Pattern | None:
    ways = [w for w in re.split(r"[,\n]", text or "") if re.search(r"\w", w)]
    if not ways:
        return None
    ways.sort(key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(r"[\s\-]*".join(map(re.escape, re.split(r"[\s\-]+", w.strip()))) for w in ways)
                      + r")(?:['’]?s)?(?!\w)", re.IGNORECASE)


def named(text: str | None) -> bool:
    """The text holds one of the owner's private words, and those are to be kept out."""
    from publish.settings import current

    cfg = current()
    words = _own_words(cfg.private_words) if cfg.privacy_mode == "cut" else None
    return words is not None and words.search(text or "") is not None


def _phone(found: str) -> bool:
    digits = re.sub(r"\D", "", found)
    return 9 <= len(digits) <= 15 and re.fullmatch(r"\d+\.\d+", found.strip()) is None  # not 3.14159265358


def _rules(text: str, cfg, on: set[str]) -> list[tuple[int, int, str, bool]]:
    """(from, to, kind, sure) for everything a pattern finds in `text`."""
    found: list[tuple[int, int, str, bool]] = []
    words = _own_words(cfg.private_words)
    if words is not None:
        found += [(*m.span(), OWN_WORD, True) for m in words.finditer(text)]
    if "money" in on:
        found += [(*m.span(), "money", True) for m in _MONEY.finditer(text)]
    if "secret" in on:
        found += [(*m.span(), "secret", True) for m in _KEY.finditer(text)]
        for m in _SECRET_IS.finditer(text):
            said = m[1].strip("\"'.,;:!?").lower()
            if said and said not in _NO_SECRET:  # a word that is none of the usual ones may be the password itself
                found.append((*m.span(), "secret", any(c.isdigit() or not c.isalnum() for c in said)))
    if "contact" in on:
        found += [(*m.span(), "contact", True) for m in _EMAIL.finditer(text)]
        found += [(*m.span(), "contact", True) for m in _PHONE.finditer(text) if _phone(m[0])]
    if "asked" in on:
        found += [(*m.span(), "asked", True) for m in _ASKED.finditer(text)]
    return found


# ------------------------------------------------------------------ the pass


@dataclass
class _Mark:
    kind: str
    how: str  # "ai", "rule", or "answer" (a person said so)
    sure: bool


@dataclass
class Review:
    judgments: list[SegmentJudgment]
    mode: str = "off"
    lines: list[dict] = field(default_factory=list)

    def count(self, action: str) -> int:
        return sum(line["action"] == action for line in self.lines)

    def spans(self, *actions: str) -> list[tuple[float, float]]:
        return merged([(line["start"], line["end"]) for line in self.lines if line["action"] in actions])


def line_id(text: str) -> str:
    return hashlib.sha256(" ".join(re.findall(r"\w+", text.lower())).encode()).hexdigest()[:16]


def _ends(text: str) -> bool:
    return re.search(r"[.!?…][\"'’”)\]]*$", text.strip()) is not None


def _sentences(judgments: list[SegmentJudgment]) -> list[tuple[list[int], bool]]:
    """Neighbouring lines that are one sentence of one speaker, and whether they
    really are (False: speech without full stops, cut off at MAX_SENTENCE_S)."""
    out: list[tuple[list[int], bool]] = []
    run: list[int] = []
    for i, j in enumerate(judgments):
        if run:
            prev = judgments[run[-1]]
            if _ends(prev.text) or prev.speaker != j.speaker or j.start - prev.end > MAX_JOIN_GAP_S:
                out.append((run, True))
                run = []
            elif j.end - judgments[run[0]].start > MAX_SENTENCE_S:
                out.append((run, False))
                run = []
        run.append(i)
    if run:
        out.append((run, True))
    return out


def review(judgments: list[SegmentJudgment], cfg, answers: dict[str, str] | None = None) -> Review:
    """Mark the private lines and do with them what the settings say. `answers`:
    what a person said about a line of this meeting, line_id -> "fine" or "private"."""
    answers = answers or {}
    looking = cfg.privacy_mode != "off"
    if not looking and "private" not in answers.values():
        return Review([_released(j) for j in judgments])
    on = set(kinds_on(cfg))
    said = [answers.get(line_id(j.text)) for j in judgments]
    marks: dict[int, _Mark] = {}

    def mark(i: int, kind: str, how: str, sure: bool) -> None:
        known = marks.get(i)
        if said[i] != "fine" and (known is None or (sure and not known.sure)):
            marks[i] = _Mark(kind, how, sure)

    from .gemini_client import UNJUDGED

    for i, j in enumerate(judgments if looking else ()):  # switched off: only a person's own answers count
        if j.private_kind in on or j.private_kind == OTHER:
            mark(i, j.private_kind, "ai", j.private_sure)
        elif j.reason == UNJUDGED:
            mark(i, UNREAD, "ai", False)
    sentences = _sentences(judgments)
    for group, _ in sentences if looking else ():
        text, starts = "", []
        for i in group:
            starts.append(len(text))
            text += judgments[i].text.strip() + " "
        ends = [*starts[1:], len(text)]
        for a, b, kind, sure in _rules(text, cfg, on):
            for i, lo, hi in zip(group, starts, ends, strict=True):
                if lo < b and a < hi:
                    mark(i, kind, "rule", sure)
    for i in [i for i, m in marks.items() if m.kind == "asked" and m.sure]:
        for near in (i - 1, i + 1):  # "don't share this": the line before or after is what it is about
            if 0 <= near < len(judgments):
                mark(near, "asked", "rule", False)
    for i, verdict in enumerate(said):
        if verdict == "private":
            marks[i] = _Mark(marks[i].kind if i in marks else judgments[i].private_kind, "answer", True)
    for group, whole in sentences:  # half a private sentence tells the other half
        worst = max((marks[i] for i in group if i in marks), key=lambda m: m.sure, default=None) if whole else None
        for i in group if worst is not None else ():
            mark(i, worst.kind, worst.how, worst.sure)

    out, lines = [], []
    for i, j in enumerate(judgments):
        m = marks.get(i)
        j = _released(j)
        if m is None:
            out.append(j)
            continue
        if cfg.privacy_mode == "warn" and m.how != "answer":
            action = "warn"
        elif m.sure or (cfg.privacy_unsure == "hold" and j.decision == "remove"):
            action = "cut"  # an unsure line the AI cut anyway has nothing to wait for
        else:
            action = cfg.privacy_unsure
        update: dict = {"private": action}
        if action == "cut":
            update |= {"decision": "remove", "removal_category": CATEGORY, "highlight_score": 0,
                       "highlight_category": "none"}
        elif action == "hold":
            update |= {"highlight_score": 0, "highlight_category": "none"}
        out.append(j.model_copy(update=update))
        lines.append({"id": line_id(j.text), "start": round(j.start, 3), "end": round(j.end, 3), "speaker": j.speaker,
                      "text": j.text, "kind": m.kind, "why": label(m.kind), "how": m.how, "sure": m.sure,
                      "action": action})
    return Review(out, cfg.privacy_mode, lines)


def _released(j: SegmentJudgment) -> SegmentJudgment:
    """A line the AI took out only because it is private is an ordinary line until this pass says otherwise."""
    if j.removal_category == CATEGORY:
        return j.model_copy(update={"decision": "keep", "removal_category": "none", "private": ""})
    return j


# ------------------------------------------------------------------ what is made from it


def merged(spans) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def widened(spans, margin_s: float) -> list[tuple[float, float]]:
    return merged([(max(0.0, a - margin_s), b + margin_s) for a, b in spans])


def public_words(words: list[Word], spans) -> list[Word]:
    """The words without those spoken in `spans` (a word counts where its middle is,
    or when most of it is inside)."""
    if not spans:
        return words

    def inside(w: Word) -> bool:
        mid = (w.start + w.end) / 2
        shared = sum(max(0.0, min(w.end, b) - max(w.start, a)) for a, b in spans)
        return any(a <= mid < b for a, b in spans) or shared > (w.end - w.start) / 2

    return [w for w in words if not inside(w)]


def clear_of(start: float, end: float, spans) -> tuple[float, float] | None:
    """[start, end] with its edges moved off the spans; None when one lies in the middle."""
    for a, b in spans:
        if b <= start or a >= end:
            continue
        if a <= start and b >= end:
            return None
        if a <= start:
            start = b
        elif b >= end:
            end = a
        else:
            return None
    return start, end


def split_moments(moments: list[Moment], judgments: list[SegmentJudgment]) -> list[Moment]:
    """Moments that stop at a private line: of one that runs across it, the part with
    its best sentence (else the longest part) is kept."""
    out = []
    for m in moments:
        parts: list[list[int]] = [[]]
        for i in range(m.first_index, m.last_index + 1):
            if judgments[i].walled:
                parts.append([])
            else:
                parts[-1].append(i)
        parts = [p for p in parts if p]
        if not parts:
            continue
        if len(parts) == 1 and len(parts[0]) == m.last_index - m.first_index + 1:
            out.append(m)
            continue
        part = next((p for p in parts if m.peak_index in p),
                    max(parts, key=lambda p: judgments[p[-1]].end - judgments[p[0]].start))
        first, last = part[0], part[-1]
        start, end = judgments[first].start, judgments[last].end
        out.append(m.model_copy(update={
            "first_index": first, "last_index": last, "start": start, "end": end,
            "peak_index": m.peak_index if m.peak_index in part else None,
            "short_start": m.short_start if m.short_start is not None and start <= m.short_start < end else None}))
    return out


# ------------------------------------------------------------------ the job's list


def save(job_dir: Path, found: Review) -> None:
    (job_dir / FILE).write_text(json.dumps({"mode": found.mode, "lines": found.lines}, ensure_ascii=False, indent=1),
                                encoding="utf-8")


def _read(job_dir: Path) -> dict | None:
    try:
        data = json.loads((job_dir / FILE).read_text(encoding="utf-8"))
        return {"mode": str(data["mode"]), "lines": [r for r in data["lines"] if isinstance(r, dict)]}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load(job_dir: Path) -> dict:
    """{"mode", "lines"} of a job; no lines when it has none (an older job)."""
    return _read(job_dir) or {"mode": "off", "lines": []}


def public_rows(job_dir: Path, rows: list) -> list:
    """The rows (dicts with start and end) of a raw transcript that may be used for
    something public."""
    spans = merged([(r["start"], r["end"]) for r in load(job_dir)["lines"] if r.get("action") == "cut"])
    if not spans:
        return rows
    kept = []
    for row in rows:
        try:
            mid = (float(row["start"]) + float(row["end"])) / 2
        except (KeyError, TypeError, ValueError):
            continue  # no time: nobody can say it is not the private one
        if not any(a <= mid < b for a, b in spans):
            kept.append(row)
    return kept


# ------------------------------------------------------------------ a person's answers


def _answers_path() -> Path:
    return files.state_dir() / FILE


def _all_answers() -> dict:
    data = files.read_json(_answers_path(), {})
    return data if isinstance(data, dict) else {}


def answers(source: str) -> dict[str, str]:
    """What was said about the lines of a meeting: line id -> "fine" or "private"."""
    found = _all_answers().get(source)
    return {k: v for k, v in found.items() if v in ("fine", "private")} if isinstance(found, dict) else {}


def answer(source: str, lines: list[str], verdict: str | None) -> None:
    """Keep a person's word about these lines (None takes it back)."""
    if verdict not in ("fine", "private", None):
        raise ValueError("Say whether the line was fine or is private.")
    with files._lock:
        data = _all_answers()
        mine = {**(data.pop(source, None) or {})}
        for line in lines:
            mine.pop(line, None)
            if verdict:
                mine[line] = verdict
        if mine:
            data[source] = mine  # the meeting answered last stands last
        files.write_json(_answers_path(), dict(list(data.items())[-MAX_ANSWERED_MEETINGS:]))


def still_in(job_dir: Path, source: str) -> list[dict]:
    """The lines a person called private that are in the videos of this job all the same:
    they were made before the answer. Nothing of the job may go up while there is one. A
    job without a readable list was made without the pass: then every such answer counts."""
    said = {line for line, verdict in answers(source).items() if verdict == "private"}
    if not said:
        return []
    data = _read(job_dir)
    if data is None:
        return [{"id": line, "action": "keep"} for line in sorted(said)]
    return [line for line in data["lines"] if line.get("id") in said and line.get("action") != "cut"]


def overview(job_dir: Path, source: str) -> dict:
    """What the page shows: the lines with what was answered, how many still wait for
    an answer, and whether an answer needs the videos to be made again."""
    data = load(job_dir)
    said = answers(source)
    lines = [{**line, "answer": said.get(line.get("id"))} for line in data["lines"]]
    return {
        "mode": data["mode"], "lines": lines,
        "open": sum(line.get("action") == "hold" and not line["answer"] for line in lines),
        "changes": sum((line.get("action") == "cut" and line["answer"] == "fine")
                       or (line.get("action") in ("hold", "warn", "keep") and line["answer"] == "private")
                       for line in lines)}
