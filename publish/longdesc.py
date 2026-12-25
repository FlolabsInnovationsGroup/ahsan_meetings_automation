"""The long, detailed body of a YouTube description, written by the app's AI.

ONE call to the configured AI (decide.gemini_client.make_caller, like
publish/thumbdesign.py) is made per video: it gets the video's title, the team,
what was said in that video and its chapter titles, and writes the body: a few
plain sentences on what the video covers, "What we cover" bullets and a short
takeaways list. Nothing it writes goes out as it comes: clean_body() proofreads
it in code (no em dashes, emojis, markdown, links, hashtags or timestamps), drops
every line that gives away money, credentials or access or names a person, and caps the length.

The body of the full video is asked for right after its chapters (deliver.py), because
the AI has just read the whole meeting for them and reads it again from its cache for a
twentieth of the price. When that did not work, the publish panel asks later.

The body is cached per job and video in jobs/<id>/descriptions.json, keyed by a
hash of its inputs, so a retry or a re-upload never calls the AI again (and the
text is the same every time, which the "is this still the suggested text?" checks
in publish/run.py rely on). An answer that is no use is paid for as well, so the same
question is asked again only after a while, and at most MOST_TRIES times (the publish
panel asks for every description each time it is opened). Any failure gives "" and the
caller keeps the short template summary it always had.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import UTC, datetime, timedelta
from pathlib import Path

from core import ai_notes
from core.config import get_settings
from core.logging import get_logger
from costs import budget
from decide import privacy
from decide.prompts import MEETING_SYSTEM
from decide.reuse import Once, Shared

logger = get_logger(__name__)

# One question about a video at a time: the page and other programs ask for the same texts in the same
# second, and whoever comes second reads the answer of the first instead of paying for another one.
_ASKING = tuple(threading.Lock() for _ in range(16))
_WRITING = threading.Lock()  # the texts of one job are in one file
PROMPT_VERSION = "2"
TIMEOUT_S = 150
MOST_TRIES, TRY_AGAIN_AFTER = 3, timedelta(hours=1)  # of the same question, when its answer was no use
LATE = "(no answer in time)"  # paid for all the same, so it counts as an answer that was no use
# kind -> (hard cap of the body in characters, the least a usable body has, transcript characters sent)
LIMITS = {"full": (3500, 600, 60_000), "topic": (2400, 350, 30_000), "short": (800, 120, 6_000)}
# setting ai_desc_length -> kind -> (hard cap, least, bullet points, characters to aim for)
_SIZES = {
    "long": {"full": (*LIMITS["full"][:2], "6 to 12", "2,800 to 3,200"), "topic": (*LIMITS["topic"][:2], "4 to 8", "1,800 to 2,200"),
             "short": (*LIMITS["short"][:2], "2 to 4", "400 to 700")},
    "medium": {"full": (2300, 400, "4 to 8", "1,800 to 2,100"), "topic": (1600, 250, "3 to 6", "1,200 to 1,400"),
               "short": (550, 100, "2 to 3", "300 to 450")},
    "short": {"full": (1200, 200, "3 to 5", "800 to 1,100"), "topic": (850, 150, "2 to 4", "500 to 750"),
              "short": (350, 80, "1 to 2", "200 to 300")},
}


def _cfg():
    from publish import settings as pub_settings

    return pub_settings.current()


def _size(kind: str) -> tuple[int, int, str, str]:
    return _SIZES[_cfg().ai_desc_length][kind]

RULES = (
    "Write the body of the YouTube description of {video}. Answer with plain text "
    "only: no preface, no title, no markdown, no code fence.\n"
    "{manner} Structure: first 2 or 3 plain sentences saying what the video covers and who it is useful for{lists}. "
    "Length: about {target} characters, and never more than {cap} characters.\n"
    "Rules: plain wording, short sentences; no emojis; no buzzwords or hype{buzz}; no clickbait; "
    "no em dashes or en dashes (use commas or full stops); no markdown (no ** and no #); use only facts said in "
    "the meeting, add nothing from outside it. Never write a person's name. Never write money amounts, budgets, "
    "prices, salaries, API keys, passwords, credentials, access or permission details, client names or anything "
    "that sounds internal-only; leave such a point out. No links, no hashtags and no timestamps: the app adds the "
    "chapters, links and hashtags itself. Proofread before you answer: remove any wording that sounds like "
    "generated text."
)
_COVERS = ("; then a line '{heading}' followed by {bullets} bullet points, each on its own line starting with '- ' "
           "(a dash and a space), each one concrete point that was actually said in the meeting")
_TAKEAWAYS = "; then a line '{heading}' followed by 2 to 4 short bullet points that start with '- '"
AS_JSON = "\nThe user message is JSON with the video's kind, title, team, chapter titles and what was said."

_FENCE = re.compile(r"^```[a-z]*\s*|\s*```$")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HASHTAG = re.compile(r"(?<![\w&])#\w+")
_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002300-\U000023FF\U00002B00-\U00002BFF\U0000FE00-\U0000FE0F"
    "\U0000200D\U000020E3\U0001F1E6-\U0001F1FF\U00002190-\U000021FF\U000025A0-\U000025FF]")
_BULLET = re.compile(r"^\s*(?:[-*•●▪–—·]|\d{1,2}[.)])\s+")
_HEADING = re.compile(r"^\s*#{1,6}\s*")
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?(?!\d)")
_PREFACE = re.compile(r"^(?:here(?:'s| is| are)\b|sure\b|certainly\b|description\b|below\b)", re.IGNORECASE)


def _strip_marks(line: str) -> str:
    line = _EMOJI.sub("", line)
    line = _URL.sub("", line)
    line = _HASHTAG.sub("", line)
    line = re.sub(r"\*{1,3}|_{2,}|`+|~~", "", line)
    line = _CLOCK.sub(lambda m: m[0].replace(":", "."), line)
    line = line.replace("<", " ").replace(">", " ")
    line = line.replace("—", ", ").replace("–", "-").replace("―", ", ")
    line = line.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
    line = re.sub(r"\s+,", ",", line)
    line = re.sub(r",\s*,", ",", line)
    line = re.sub(r"\(\s*\)", "", line)
    return re.sub(r"[ \t]+", " ", line).strip()


def clean_body(raw: str, *, kind: str, title: str = "", names: set[str] | None = None, notes: str = "") -> str:
    """The AI's text, proofread and made safe; "" when nothing usable is left."""
    from publish import describe

    cap, least = _size(kind)[:2]
    names = names or set()
    lines: list[str] = []
    for original in _FENCE.sub("", (raw or "").strip()).splitlines():
        bullet = _BULLET.match(original) is not None
        text = _strip_marks(_HEADING.sub("", _BULLET.sub("", original, count=1)) if bullet else _HEADING.sub("", original))
        text = text.lstrip("-*• ").strip() if bullet else text
        if not text or not any(c.isalnum() for c in text):
            lines.append("")
            continue
        if not lines and _PREFACE.match(text) and len(text) < 90:
            continue
        if describe._leaks(text) or describe._names_someone(text, names) or ai_notes.leaks(text, notes):
            continue
        lines.append(f"- {text}" if bullet else text)
    # a heading ("What we cover:") whose bullets were all dropped goes too
    kept: list[str] = []
    for n, line in enumerate(lines):
        if line.endswith(":") and not line.startswith("- "):
            following = next((x for x in lines[n + 1:] if x), "")
            if not following.startswith("- "):
                continue
        kept.append(line)
    out: list[str] = []
    for line in kept:  # one blank line at most, none at the ends
        if line or (out and out[-1]):
            out.append(line)
    while out and not out[-1]:
        out.pop()
    text = fit_lines("\n".join(out), cap)
    if len(text) < least:
        return ""
    return text


def fit_lines(text: str, limit: int, limit_bytes: int | None = None) -> str:
    """`text` cut at a line boundary (whole lines only) to at most `limit`
    characters (and `limit_bytes` UTF-8 bytes when given). A single paragraph that
    is too long is cut after its last whole sentence. A heading left without its
    bullets is dropped."""
    def fits(s: str) -> bool:
        return len(s) <= limit and (limit_bytes is None or len(s.encode("utf-8")) <= limit_bytes)

    if fits(text):
        return text
    lines = text.splitlines()
    while lines and not fits("\n".join(lines)):
        lines.pop()
        while lines and (not lines[-1] or (lines[-1].endswith(":") and not lines[-1].startswith("- "))):
            lines.pop()
    if lines:
        return "\n".join(lines)
    first = text.splitlines()[0] if text else ""
    sentences = re.split(r"(?<=[.!?])\s+", first)
    kept = ""
    for sentence in sentences:
        if not fits((kept + " " + sentence).strip()):
            break
        kept = (kept + " " + sentence).strip()
    return kept


# ------------------------------------------------------------------ inputs

def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _job_id(job) -> str:
    return str(getattr(job, "job_id", None) or getattr(job, "id", "") or "")


def meeting_text(job, limit: int) -> str:
    """Everything said in the full video (the kept transcript, else the raw
    one), spread evenly when it is longer than `limit` characters. From the job's own
    clean_transcript.json, which stays: transcript_clean.json goes once the zip is written
    (SERVE_INDIVIDUAL_ARTIFACTS=false), and with other words at the upload than at the
    render the same description would be asked and paid for again."""
    folder = get_settings().jobs_dir / _job_id(job)
    kept = _read_json(folder / "clean_transcript.json")
    rows = [{"text": r.get("word")} for r in kept if isinstance(r, dict)] if isinstance(kept, list) else []
    clean = None if rows else _read_json(folder / "transcript_clean.json")
    if isinstance(clean, dict) and isinstance(clean.get("lines"), list):
        rows = [r for r in clean["lines"] if isinstance(r, dict) and r.get("section", "meeting") != "highlights"]
    if not rows:
        segs = _read_json(folder / "segments.json")
        rows = privacy.public_rows(folder, [r for r in segs if isinstance(r, dict)]) if isinstance(segs, list) else []
    parts = [str(r.get("text") or "").strip() for r in rows]
    parts = [p for p in parts if p]
    total = sum(len(p) + 1 for p in parts)
    if total > limit:
        step = -(-total // limit)
        parts = parts[::step]
    return " ".join(parts)[:limit]


def _cache_path(job) -> Path:
    return get_settings().jobs_dir / _job_id(job) / "descriptions.json"


def _cache_read(job) -> dict:
    data = _read_json(_cache_path(job))
    return data if isinstance(data, dict) else {}


def _cache_write(job, key: str, entry: dict) -> None:
    try:
        with _WRITING:
            data = _cache_read(job)
            data[key] = entry
            path = _cache_path(job)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
    except OSError as exc:
        logger.warning("long description: could not save the cache (%s)", exc)


def cache_key(kind: str, index: int | None) -> str:
    return "full" if kind == "full" else f"{kind}_{int(index or 0):02d}"


# ---- questions whose answer was no use

def _tried_path(job) -> Path:
    return _cache_path(job).with_name("descriptions_tried.json")


def _may_ask(job, key: str, digest: str) -> bool:
    tried = (_read_json(_tried_path(job)) or {}).get(key) or {}
    if tried.get("hash") != digest:
        return True
    try:
        return (int(tried["tries"]) < MOST_TRIES
                and datetime.now(UTC) >= datetime.fromisoformat(tried["at"]) + TRY_AGAIN_AFTER)
    except (KeyError, TypeError, ValueError):
        return True


def _note_try(job, key: str, digest: str) -> None:
    path = _tried_path(job)
    try:
        with _WRITING:
            data = _read_json(path)
            data = data if isinstance(data, dict) else {}
            old = data.get(key) if isinstance(data.get(key), dict) else {}
            tries = int(old.get("tries") or 0) if old.get("hash") == digest else 0
            data[key] = {"hash": digest, "tries": tries + 1, "at": datetime.now(UTC).isoformat(timespec="seconds")}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data), encoding="utf-8")
    except OSError as exc:
        logger.warning("long description: could not note the try (%s)", exc)


def _hash(kind: str, title: str, team: str, text: str, chapters: list[str], notes: str = "",
          moments: list[str] | None = None) -> str:
    parts = [PROMPT_VERSION, kind, title, team, text, chapters]
    if own := _own_wording():  # only when it is not the usual one, so what was paid for stays
        parts.append({"wording": own})
    if moments:
        parts.append({"moments": moments})
    if notes:  # only with notes, so descriptions made before them stay cached
        parts.append(ai_notes.digest(notes))
    blob = json.dumps(parts, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:20]


def _usage_now(caller) -> dict:
    usage = getattr(caller, "usage", None)
    return dict(usage.as_dict()) if hasattr(usage, "as_dict") else {}


def _usage_since(before: dict, after: dict) -> dict:
    return {k: (after.get(k) or 0) - (before.get(k) or 0)
            for k in ("calls", "prompt_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")}


_WORDING = ("ai_desc_length", "ai_desc_covers", "ai_desc_takeaways", "ai_desc_avoid")


def _own_wording() -> list[str]:
    from publish import settings as pub_settings

    asked, usual = ([getattr(cfg, name) for name in _WORDING] for cfg in (_cfg(), pub_settings.DEFAULTS))
    return asked if asked != usual else []


def _heading(text: str) -> str:
    return f"{text.rstrip(':')}:"  # clean_body knows a heading by its colon


def _rules(kind: str, video: str) -> str:
    cfg, (cap, _, bullets, target) = _cfg(), _size(kind)
    lists = _COVERS.format(heading=_heading(cfg.ai_desc_covers), bullets=bullets) if cfg.ai_desc_covers else ""
    lists += _TAKEAWAYS.format(heading=_heading(cfg.ai_desc_takeaways)) if cfg.ai_desc_takeaways else ""
    words = ", ".join(w for w in (" ".join(w.split()) for w in cfg.ai_desc_avoid.replace("\n", ",").split(",")) if w)
    return RULES.format(video=video, lists=lists, target=target, cap=cap, buzz=f" (for example: {words})" if words else "",
                        manner="Be brief." if cfg.ai_desc_length == "short" else "Be detailed.")


def system_prompt(kind: str) -> str:
    return _rules(kind, "a video of a company's team meeting") + AS_JSON


def _question(kind: str, facts: dict, text: str, notes: str, ready: str) -> tuple[str, str]:
    """(system prompt, question). `ready`: the transcript of the full video, just sent for its chapters."""
    if ready:  # word for word as decide/chapters.py begins
        told = "\n".join(f"{name}: {json.dumps(value, ensure_ascii=False)}" for name, value in facts.items())
        return Once(MEETING_SYSTEM), Shared(ready, ai_notes.with_notes(
            f"{_rules(kind, 'this video, a team meeting of a company')}\n\n{told}", notes))
    payload = json.dumps({"kind": {"full": "full meeting", "topic": "topic cut of a meeting",
                                   "short": "short clip of a meeting"}[kind], **facts, "said": text}, ensure_ascii=False)
    return Once(system_prompt(kind)), ai_notes.with_notes(payload, notes)


def ask(job, *, kind: str, title: str, team: str, text: str, chapters: list[str], meeting: str = "",
        caller=None, timeout_s: float = TIMEOUT_S, notes: str = "", index: int | None = None, ready: str = "",
        moments: list[str] | None = None) -> str:
    """The raw answer of the one AI call: "" when none came (nothing was paid), LATE when
    it took too long. Cost is recorded under "ai:description:<job>:<video>"."""
    try:
        from decide.gemini_client import make_texts_caller

        caller = caller or make_texts_caller()
        facts = {"title": title, "team": team, "best_moments": moments, "chapters": chapters[:40]}
        system, payload = _question(kind, {k: v for k, v in facts.items() if v}, text, notes, ready)
        job_id = _job_id(job)

        def work():
            before = _usage_now(caller)
            try:
                response = caller.generate(system, payload, None)
                return (getattr(response, "text", "") or "").strip()
            finally:
                used = _usage_since(before, _usage_now(caller))
                if used.get("calls"):
                    try:
                        from costs.record import model_of_caller, record_call

                        record_call(f"ai:description:{job_id}:{cache_key(kind, index)}", used, job_id=job_id,
                                    meeting=meeting, each=True,
                                    **model_of_caller(caller))
                    except Exception as exc:  # noqa: BLE001 - the meter must not break a description
                        logger.warning("long description: cost not recorded (%s)", type(exc).__name__)

        pool = ThreadPoolExecutor(max_workers=1)
        try:
            return pool.submit(work).result(timeout=timeout_s)
        finally:
            pool.shutdown(wait=False)
    except FutureTimeout:
        logger.warning("long description: the AI call took longer than %.0fs", timeout_s)
        return LATE
    except Exception as exc:  # noqa: BLE001 - the template summary is used when this fails
        logger.warning("long description: no AI body (%s: %s)", type(exc).__name__, exc)
    return ""


def body_for(job, *, kind: str, index: int | None = None, title: str, team: str, text: str,
             chapters: list[str], meeting: str = "", caller=None, ready: str = "",
             moments: list[str] | None = None) -> str:
    """The cleaned AI body of one video, from the cache when its inputs have not
    changed; "" when the setting is off, there is nothing said to write from, or
    the AI failed (the caller then keeps the template summary; logged). Nothing
    given here may change once the video is posted: it is all part of the question."""
    from publish import describe
    from publish import settings as pub_settings

    if not pub_settings.current().ai_descriptions:
        return ""
    text = " ".join((text or "").split())[:LIMITS[kind][2]]
    if len(text) < 80:
        return ""
    title = " ".join((title or "").split())
    chapters = [c for c in chapters if c and not describe._leaks(c)]
    notes = ai_notes.clean_combined(getattr(getattr(job, "options", None), "ai_notes", ""))
    key, digest = cache_key(kind, index), _hash(kind, title, team, text, chapters, notes, moments)
    with _ASKING[int(digest, 16) % len(_ASKING)]:
        return _body(job, key, digest, kind=kind, index=index, title=title, team=team, text=text, chapters=chapters,
                     meeting=meeting, caller=caller, ready=ready, moments=moments, notes=notes)


def _body(job, key: str, digest: str, *, kind: str, title: str, notes: str, **asked) -> str:
    """The body from the cache, or a new one."""
    from publish import describe

    names = describe._speaker_names(job)
    cached = _cache_read(job).get(key)
    if isinstance(cached, dict) and cached.get("hash") == digest and isinstance(cached.get("body"), str):
        body = clean_body(cached["body"], kind=kind, title=title, names=names, notes=notes)  # re-checked: the lists may have grown
        if body:
            return body
    if not _may_ask(job, key, digest):
        return ""
    if not budget.allows("description", _job_id(job)):
        logger.info("long description: no room in the AI budget; %s of job %s gets the template summary", key, _job_id(job))
        return ""
    raw = ask(job, kind=kind, title=title, notes=notes, **asked)
    body = clean_body(raw, kind=kind, title=title, names=names, notes=notes) if raw else ""
    if not body:
        logger.warning("long description: no usable AI body for %s of job %s; using the template summary",
                       key, _job_id(job))
        if raw:
            _note_try(job, key, digest)
        return ""
    _cache_write(job, key, {"hash": digest, "body": body})
    return body
