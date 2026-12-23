"""What stands between a request and a change: the signed state of a preview, the test for secrets, the mark around text
that is only data, and the names nobody may change through a console or a chat."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from fnmatch import fnmatchcase
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from .errors import BuddyError
from .tokens import Replay

CONFIRM_FOR = timedelta(minutes=10)


# ---- the state token: what a person said yes to
def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_plain(v) for v in (sorted(value, key=str) if isinstance(value, set | frozenset) else value)]
    return int(value) if isinstance(value, float) and value.is_integer() else value


def canonical(value: Any) -> str:
    """One text for one value: 2 and 2.0 are the same, true and 1 are not."""
    return json.dumps(_plain(value), sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False)


def same(a: Any, b: Any) -> bool:
    return canonical(a) == canonical(b)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _mac(key: bytes, *parts: Any) -> str:
    return hmac.new(key, canonical(parts).encode(), hashlib.sha256).hexdigest()


def sign_state(key: bytes, *, tool: str, input: Any, state: Any, person: str, now: datetime,
               valid_for: timedelta = CONFIRM_FOR) -> str:
    """A token that says: this person was shown this change while things stood like this. `state` is anything that must
    still be the same when the yes comes."""
    expires, nonce, seen = int((now + valid_for).timestamp()), secrets.token_hex(12), digest(state)
    return f"{expires}.{nonce}.{seen}.{_mac(key, tool, digest(input), person, expires, nonce, seen)}"


def check_state(key: bytes, token: str, *, tool: str, input: Any, state: Any, person: str, now: datetime,
                used: Replay) -> None:
    """Returns when this is a fresh, unused yes of this person to exactly this change, and nothing changed since.
    Raises ACCESS_DENIED, or CONFLICT when the state is another one now. A token is spent by the attempt."""
    refused = BuddyError("ACCESS_DENIED", "That yes is not valid any more. Ask again.")
    try:
        expires, nonce, seen, mac = str(token).split(".")
        good = _mac(key, tool, digest(input), person, int(expires), nonce, seen)
    except ValueError:
        raise refused from None
    if not hmac.compare_digest(mac.encode(), good.encode()) or now.timestamp() > int(expires):
        raise refused
    if not used.claim(f"yes:{nonce}", datetime.fromtimestamp(int(expires), UTC) + timedelta(minutes=1)):
        raise refused
    if seen != digest(state):
        raise BuddyError("CONFLICT", "Something changed since you were asked. Look again.")


# ---- secrets in a message
_SHAPES = re.compile(
    r"\b(?:sk|pk|rk)[-_][\w-]{16,}|\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_\w{20,}|\bAKIA[0-9A-Z]{16}\b"
    r"|\bAIza[\w-]{30,}|\bxox[abeprs]-[\w-]{10,}|\bya29\.[\w-]{20,}|\bEAA[A-Za-z0-9]{20,}|\bGOCSPX-[\w-]{10,}"
    r"|\beyJ[\w-]{8,}\.[\w-]{8,}\.|-----BEGIN [A-Z ]*PRIVATE KEY")
_NAMED = re.compile(
    r"\b(?P<word>pass(?:word|wd|code|phrase)s?|pwd?|secrets?|tokens?|(?:api|app|access|client|private)[ _-]?(?:key|secret)s?"
    r"|credentials?)\b\s*(?P<sep>(?:(?:is|are|to|was)\b|[:=]|[-=]>)\s*)*[\"'`]?(?P<value>[^\s\"'`]{4,})", re.I)
# "password: ..." - whatever follows is the password, also when it is an ordinary word in the middle of a message.
_PASS_IS = re.compile(
    r"(?<![^\W_])(?:pass(?:word|wd|code|phrase)s?|pwd?)\b\s*(?:(?:is|are|was)\b\s*)?(?:[:=]|[-=]>)\s*[\"'`]?"
    r"(?P<value>[^\s\"'`]+)(?P<rest>[^\n]*)", re.I)
_ASKING = {"are", "can", "could", "do", "does", "how", "is", "should", "what", "when", "where", "which", "who", "why"}
_UUID = re.compile(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", re.I)
_URL = re.compile(r"https?://\S+", re.I)
_LONG = re.compile(r"[A-Za-z0-9+/=_.~-]{20,}")
_SECRET_PARAMETER = re.compile(r"token|key|secret|password|signature|^sig$|^code$", re.I)
_NO_PASSWORD = {"about", "accepted", "again", "already", "also", "always", "anywhere", "asked", "being", "blocked", "changed",
                "correct", "different", "empty", "entered", "expired", "expiring", "gone", "handled", "here", "hidden",
                "incorrect", "invalid", "just", "kept", "known", "lost", "missing", "needed", "never", "only", "probably",
                "protected", "refused", "rejected", "required", "right", "safe", "saved", "shared", "still", "stolen",
                "stored", "that", "there", "unknown", "used", "valid", "what", "where", "working", "wrong"}


def _mixed(piece: str) -> bool:
    """Letters and digits together, or capitals inside a word: what a random string looks like and a word does not."""
    letters = any(c.isalpha() for c in piece)
    return letters and (any(c.isdigit() for c in piece) or (piece[1:] != piece[1:].lower() and piece != piece.upper()))


def _random(run: str) -> bool:
    pieces = re.split(r"[-_./~+=]", run)
    if any(len(p) >= 20 and _mixed(p) for p in pieces):
        return True
    return sum(len(p) for p in pieces if len(p) >= 3 and _mixed(p)) >= 20


def _names_password(text: str) -> bool:
    for found in _PASS_IS.finditer(text):
        value, rest = found["value"], found["rest"].strip()
        word = value.strip(".,;:!?()[]").lower()
        alone = not rest or value[-1] in ".,;!?" or rest[0] in "\"'`"
        if word and not (word in _NO_PASSWORD and alone) and not (word in _ASKING and rest.endswith("?")):
            return True
    return False


def looks_secret(text: str, known: Iterable[str] = ()) -> bool:
    """True when the text seems to hold a key, a token, a password or a long random string. Refusing once too often costs
    a sentence; letting one through puts it in a database and in a model request. `known`: names that are no secret
    although they sound like one (a setting called monthly_token_cap)."""
    text = str(text or "")
    if _SHAPES.search(text):
        return True
    for url in _URL.findall(text):
        parts = urlsplit(url)
        for name, value in parse_qsl(parts.query) + parse_qsl(parts.fragment):
            if _SECRET_PARAMETER.search(name) and len(value) >= 8:
                return True
    text = _UUID.sub(" ", _URL.sub(" ", text))
    names = sorted((k for k in known if k), key=len, reverse=True)
    if names:
        text = re.sub("|".join(map(re.escape, names)), " ", text, flags=re.I)
    if _names_password(text):
        return True
    for found in _NAMED.finditer(text):
        value = found["value"].strip(".,;:!?()[]")
        if len(value) < 4:
            continue
        if _mixed(value) or (len(value) >= 6 and re.search(r"[^\w\s./-]", value)):
            return True
        if found["word"].lower().startswith(("pass", "pw")) and found["sep"]:
            # "the password to LinkedIn, please" names a place; "the password is sunshine, please" does not.
            is_value = found["sep"].strip().lower() != "to" or not text[found.end():].strip(" .,;:!?\"'`)")
            if value.isdigit() or (is_value and value.lower() not in _NO_PASSWORD):
                return True
    return any(_random(run) for run in _LONG.findall(text))


# ---- text that is only data
_GAP = r"[\s\u200b-\u200f\u2060\ufeff]*"
_MARK = re.compile(rf"<{_GAP}/?{_GAP}d{_GAP}a{_GAP}t{_GAP}a\b", re.I)


def wrap_data(text: str) -> str:
    """Text from outside, marked as data for the model. A mark inside it is taken apart, so the text cannot end the block
    early and speak as if it were us."""
    return f"<data>\n{_MARK.sub('(mark removed) ', str(text))}\n</data>"


# ---- names that no console and no chat may change
SECRET_NAMES = ("*secret*", "*password*", "*passwd*", "*credential*", "*api_key*", "*app_key*", "*private_key*",
                "*access_token*", "*refresh_token*", "*_token")
NEVER_CHANGEABLE = (*SECRET_NAMES, "*never_post*", "private_words")


def _matches(name: str, patterns: Iterable[str]) -> bool:
    name = name.lower().replace("-", "_").replace(" ", "_")
    return any(fnmatchcase(name, p.lower()) for p in patterns)


def is_secret_name(name: str) -> bool:
    """A setting of this name holds a secret: its value is never given out."""
    return _matches(name, SECRET_NAMES)


def never_changeable(name: str, more: Iterable[str] = ()) -> bool:
    """Only on its own page, whatever risk was written down for it. `more`: a program's own patterns (* fits any text)."""
    return _matches(name, (*NEVER_CHANGEABLE, *more))
