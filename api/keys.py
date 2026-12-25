"""Named keys for the read-only external API (/api/v1/*).

A key is shown once, when it is made; only its SHA-256 is kept. A key sees the
meetings of its ticked teams (or every team, with all_teams). A meeting on the never-post list, or of a team that isn't
Public, needs include_private. The signing secret for push notices must be kept
as it is (the server signs with it); it is the only secret stored in clear.

State: storage_dir/state/api_keys.json (ledger/files.py, written atomically).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from urllib.parse import urlparse

from autopilot import carry_over, never_post
from core.config import get_settings
from decide import privacy
from ledger import files, uploads
from publish import describe
from publish import series as team_series

FILE = "api_keys.json"
KEY_PREFIX = "hc_"
LAST_USED_EVERY_S = 60.0

_lock = threading.RLock()
_last_touch: dict[str, float] = {}


class KeyProblem(ValueError):
    """A bad request about a key (message is shown in the panel)."""


def _path():
    return files.state_dir() / FILE


def _load() -> list[dict]:
    data = files.read_json(_path(), {"keys": []})
    keys = data.get("keys") if isinstance(data, dict) else None
    return [k for k in keys or [] if isinstance(k, dict) and k.get("id")]


def _save(keys: list[dict]) -> None:
    files.write_json(_path(), {"keys": keys})


def _hash(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def public_view(rec: dict) -> dict:
    """What the panel and the API may show: never the hash or the secret."""
    return {k: rec.get(k) for k in (
        "id", "name", "created_at", "last_used_at", "teams", "all_teams", "include_private",
        "revoked", "notify_url", "rate_per_min", "downloads_per_hour", "gb_per_day")} | {
        "ip_allowlist": rec.get("ip_allowlist") or []} | {"has_secret": bool(rec.get("signing_secret"))}


def check_notify_url(url: str | None) -> str | None:
    if not url:
        return None
    url = url.strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise KeyProblem("The notify URL must start with https://")
    return url


def _canonical_teams(teams: list[str] | None) -> list[str]:
    out: list[str] = []
    for raw in teams or []:
        row = team_series.lookup_key(str(raw))
        key = row.key if row else never_post._words(str(raw))
        if key and key not in out:
            out.append(key)
    return out


def _check_scope(teams: list[str], all_teams: bool) -> None:
    if not teams and not all_teams:
        raise KeyProblem("Pick at least one team, or tick All teams.")


def create(name: str, teams: list[str] | None = None, include_private: bool = False, *,
           all_teams: bool = False,
           notify_url: str | None = None) -> dict:
    """Make a key. Returns {"key": raw (shown once), "signing_secret": (shown
    once), "record": public view}."""
    name = (name or "").strip()
    if not name:
        raise KeyProblem("Give the key a name.")
    canon = _canonical_teams(teams)
    _check_scope(canon, bool(all_teams))
    url = check_notify_url(notify_url)
    raw = KEY_PREFIX + secrets.token_urlsafe(32)
    secret = "whsec_" + secrets.token_urlsafe(24)
    now = files.now_iso()
    rec = {
        "id": files.new_id()[:12], "name": name, "hash": _hash(raw), "created_at": now, "last_used_at": None,
        "teams": canon, "all_teams": bool(all_teams), "include_private": bool(include_private),
        "revoked": False, "notify_url": url, "notify_since": now, "signing_secret": secret,
    }
    with _lock:
        keys = _load()
        keys.append(rec)
        _save(keys)
    return {"key": raw, "signing_secret": secret, "record": public_view(rec)}


def list_keys() -> list[dict]:
    with _lock:
        return [public_view(k) for k in _load()]


def get(key_id: str) -> dict | None:
    """The full record (with the secret): for the notifier only."""
    with _lock:
        return next((k for k in _load() if k["id"] == key_id), None)


def all_records() -> list[dict]:
    with _lock:
        return _load()


def delete(key_id: str) -> bool:
    """Remove a key for good (an active one stops working at once). The audit
    log keeps its past requests."""
    with _lock:
        keys = _load()
        left = [k for k in keys if k["id"] != key_id]
        if len(left) == len(keys):
            return False
        _save(left)
        return True


def revoke(key_id: str) -> bool:
    with _lock:
        keys = _load()
        for k in keys:
            if k["id"] == key_id and not k.get("revoked"):
                k["revoked"] = True
                _save(keys)
                return True
    return False


def update(key_id: str, *, teams: list[str] | None = None, all_teams: bool | None = None,
           include_private: bool | None = None,
           notify_url: str | None = ..., name: str | None = None, rate_per_min: float | None = None,
           downloads_per_hour: float | None = None, gb_per_day: float | None = None,
           ip_allowlist: str | list[str] | None = None) -> dict | None:  # type: ignore[assignment]
    """Change what a key may see or where it is told (the key itself stays)."""
    with _lock:
        keys = _load()
        rec = next((k for k in keys if k["id"] == key_id), None)
        if rec is None:
            return None
        if teams is not None:
            rec["teams"] = _canonical_teams(teams)
        if all_teams is not None:
            rec["all_teams"] = bool(all_teams)
        if include_private is not None:
            rec["include_private"] = bool(include_private)
        if name is not None and name.strip():
            rec["name"] = name.strip()
        _check_scope(rec["teams"], rec["all_teams"])
        # limits: None = leave as it is, 0 = back to the default
        for field, value in (("rate_per_min", rate_per_min), ("downloads_per_hour", downloads_per_hour),
                             ("gb_per_day", gb_per_day)):
            if value is not None:
                if value < 0:
                    raise KeyProblem("Limits can't be negative.")
                rec[field] = (int(value) if field != "gb_per_day" else float(value)) or None
        if ip_allowlist is not None:
            from . import limits

            try:
                rec["ip_allowlist"] = limits.parse_allowlist(ip_allowlist)
            except ValueError:
                raise KeyProblem("The IP allowlist must be IP addresses or CIDR ranges, separated by commas.") from None
        if notify_url is not ...:
            url = check_notify_url(notify_url)
            if url != rec.get("notify_url"):
                rec["notify_since"] = files.now_iso()  # no flood of old meetings to a new address
            rec["notify_url"] = url
        _save(keys)
        return public_view(rec)


def rotate(key_id: str) -> dict | None:
    """Issue a new key with the same name, teams, limits and notify settings
    and revoke the old one, in one write. The raw key is returned once; the
    signing secret stays the same, so a receiver needs no change."""
    with _lock:
        keys = _load()
        old = next((k for k in keys if k["id"] == key_id and not k.get("revoked")), None)
        if old is None:
            return None
        raw = KEY_PREFIX + secrets.token_urlsafe(32)
        new = {**old, "id": files.new_id()[:12], "hash": _hash(raw), "created_at": files.now_iso(),
               "last_used_at": None, "revoked": False}
        old["revoked"] = True
        keys.append(new)
        _save(keys)
        return {"key": raw, "record": public_view(new), "revoked_id": key_id}


def authenticate(raw: str | None) -> dict | None:
    """The key's record for a presented key, else None (unknown or revoked)."""
    if not raw or not raw.startswith(KEY_PREFIX):
        return None
    digest = _hash(raw)
    with _lock:
        keys = _load()
        found = None
        for k in keys:  # compare every hash: no early exit on a match
            if hmac.compare_digest(str(k.get("hash", "")), digest) and not k.get("revoked"):
                found = k
        if found is None:
            return None
        now = time.monotonic()
        if now - _last_touch.get(found["id"], -1e9) >= LAST_USED_EVERY_S:
            _last_touch[found["id"]] = now
            found["last_used_at"] = files.now_iso()
            _save(keys)
        return dict(found)


# ------------------------------------------------------------------ what a key may see


def job_team_key(job) -> str:
    """The team's key as the app resolves it (aliases of a merged team count)."""
    info = getattr(job, "zoom_meeting", None)
    info = info if isinstance(info, dict) else {}
    for topic in (info.get("topic"), getattr(job, "title", None)):
        if team_series.series_key(topic):
            row = team_series.lookup(topic)
            return row.key if row else team_series.series_key(topic)
    return ""


def job_team_label(job) -> str:
    return describe.series_label(job)


def holds_a_private_line(job) -> bool:
    """A line of it waits for the owner's answer, or the owner called one private that these videos still have: the
    same look as before an upload (publish/run.py private_stop)."""
    if getattr(job, "private_open", 0):
        return True
    if getattr(job, "files_deleted", False):  # its titles and words are still in the archive
        return getattr(job, "private_in_shorts", 0) > 0
    return bool(privacy.still_in(get_settings().jobs_dir / job.job_id, uploads.source_of(job)))


def is_private(job) -> bool:
    """On the never-post list, or its team isn't Public (archive, never, new), or a private line is
    still in it. While the list may lack IDs (autopilot/carry_over.py) every meeting counts as private."""
    return (carry_over.waiting() or never_post.match_job(job) is not None or team_series.tier_for_job(job) != "public"
            or holds_a_private_line(job))


def can_see(rec: dict, job) -> bool:
    if job is None or getattr(job.status, "value", job.status) != "done":
        return False
    if is_private(job) and not rec.get("include_private"):
        return False
    if rec.get("all_teams"):
        return True
    team = job_team_key(job)
    return bool(team) and team in (rec.get("teams") or [])
