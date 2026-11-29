"""Rate limits, per-IP key-guessing lock, usage counters and the audit log of
the external API (api/external.py). In-process state: the app runs one uvicorn
worker. Today's counters and the last hour of downloads are rebuilt from the
audit log after a restart, so a restart is no way round a daily cap.

Audit: storage_dir/state/api_audit.jsonl, one line per request, trimmed to the
last 30 days. It holds the key's id and name, never the key or a secret.
"""

from __future__ import annotations

import ipaddress
import json
import math
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime

from core.logging import get_logger
from ledger import files

logger = get_logger(__name__)

DEFAULT_PER_MINUTE = 60
DEFAULT_PER_DAY = 2000
DEFAULT_DOWNLOADS_PER_HOUR = 20
DEFAULT_GB_PER_DAY = 50.0
MAX_CONCURRENT_DOWNLOADS = 2
FAIL_LIMIT = 20
FAIL_WINDOW_S = 600
LOCK_S = 900
AUDIT_FILE = "api_audit.jsonl"
AUDIT_KEEP_S = 30 * 86400
TRIM_EVERY_S = 3600
GB = 1024 ** 3

_lock = threading.RLock()


def _now() -> float:
    return time.time()


class Limited(Exception):
    def __init__(self, message: str, retry_after: float, code: str = "rate_limited") -> None:
        super().__init__(message)
        self.message, self.code = message, code
        self.retry_after = max(1, math.ceil(retry_after))


# ------------------------------------------------------------------ state

_loaded_for: object = None
_buckets: dict[str, list[float]] = {}  # key id -> [tokens, last refill]
_usage: dict[str, dict] = {}
_downloads: dict[str, deque] = defaultdict(deque)  # key id -> start times (last hour)
_active: dict[str, int] = defaultdict(int)
_ip_fails: dict[str, deque] = defaultdict(deque)
_locked: dict[str, float] = {}
_fails_24h: deque = deque()
_last_trim = 0.0


def reset() -> None:
    """Forget everything in memory (tests)."""
    global _loaded_for, _last_trim
    with _lock:
        _loaded_for, _last_trim = None, 0.0
        for d in (_buckets, _usage, _downloads, _active, _ip_fails, _locked):
            d.clear()
        _fails_24h.clear()


def _audit_path():
    return files.state_dir() / AUDIT_FILE


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%d")


def _until_midnight(ts: float) -> float:
    return 86400 - (ts % 86400)


def _fresh_usage(ts: float) -> dict:
    return {"day": _day(ts), "requests": 0, "downloads": 0, "bytes": 0, "last_ip": None, "last_at": None}


def _usage_for(key_id: str, ts: float) -> dict:
    u = _usage.get(key_id)
    if u is None or u["day"] != _day(ts):
        keep = (u or {}).get("last_ip"), (u or {}).get("last_at")
        u = _usage[key_id] = _fresh_usage(ts)
        u["last_ip"], u["last_at"] = keep
    return u


def _read_audit() -> list[dict]:
    out = []
    try:
        raw = _audit_path().read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in raw:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("ts"), (int, float)):
            out.append(row)
    return out


def _ensure_loaded() -> None:
    global _loaded_for
    marker = str(files.state_dir())
    if _loaded_for == marker:
        return
    _loaded_for = marker
    now = _now()
    for row in _read_audit():
        ts, kid = row["ts"], row.get("key")
        if kid:
            u = _usage_for(kid, ts) if _day(ts) == _day(now) else None
            if row.get("ip"):
                keep = _usage.setdefault(kid, _fresh_usage(ts))
                keep["last_ip"], keep["last_at"] = row["ip"], row.get("t")
            if u is not None:
                if row.get("dl"):
                    u["downloads"] += 1
                    u["bytes"] += int(row.get("bytes") or 0)
                else:
                    u["requests"] += 1
            if row.get("dl") and ts > now - 3600 and int(row.get("status") or 0) < 400:
                _downloads[kid].append(ts)
        elif row.get("status") == 401 and ts > now - 86400:
            _fails_24h.append(ts)
            if ts > now - FAIL_WINDOW_S and row.get("ip"):
                _ip_fails[row["ip"]].append(ts)


# ------------------------------------------------------------------ client address


# where our own proxy (Caddy, on this host or the docker network) can be
_PROXY_NETS = [ipaddress.ip_network(n) for n in (
    "127.0.0.0/8", "::1/128", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")]


def client_ip(request) -> str:
    """The caller's address. X-Forwarded-For counts only when the request comes
    from our own proxy (loopback or a private/docker address); Caddy adds the
    real client last."""
    host = request.client.host if request.client else ""
    try:
        peer = ipaddress.ip_address(host)
    except ValueError:
        return host or "unknown"
    if any(peer in net for net in _PROXY_NETS):
        forwarded = request.headers.get("x-forwarded-for", "")
        last = forwarded.split(",")[-1].strip() if forwarded else ""
        try:
            return str(ipaddress.ip_address(last))
        except ValueError:
            return host
    return host


def parse_allowlist(text: str | list[str] | None) -> list[str]:
    items = text if isinstance(text, list) else (text or "").replace("\n", ",").split(",")
    out = []
    for raw in items:
        raw = raw.strip()
        if raw:
            out.append(str(ipaddress.ip_network(raw, strict=False)))
    return out


def ip_allowed(rec: dict, ip: str) -> bool:
    nets = rec.get("ip_allowlist") or []
    if not nets:
        return True
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(addr in ipaddress.ip_network(n, strict=False) for n in nets)


# ------------------------------------------------------------------ failed auth (per IP)


def check_ip(ip: str) -> None:
    with _lock:
        _ensure_loaded()
        until = _locked.get(ip, 0)
        if until > _now():
            raise Limited("too many failed attempts from this address", until - _now(), "too_many_failures")


def note_failure(ip: str) -> dict:
    """Count a bad key from `ip`; lock the address after FAIL_LIMIT in the window."""
    with _lock:
        _ensure_loaded()
        now = _now()
        q = _ip_fails[ip]
        q.append(now)
        while q and q[0] < now - FAIL_WINDOW_S:
            q.popleft()
        _fails_24h.append(now)
        while _fails_24h and _fails_24h[0] < now - 86400:
            _fails_24h.popleft()
        if len(q) >= FAIL_LIMIT:
            _locked[ip] = now + LOCK_S
        return {"limit": FAIL_LIMIT, "remaining": max(0, FAIL_LIMIT - len(q)),
                "reset": math.ceil(q[0] + FAIL_WINDOW_S - now) if q else FAIL_WINDOW_S}


def failed_recent() -> int:
    with _lock:
        _ensure_loaded()
        now = _now()
        return sum(1 for t in _fails_24h if t > now - 86400)


# ------------------------------------------------------------------ per-key limits


def limits_of(rec: dict) -> dict:
    return {"per_minute": rec.get("rate_per_min") or DEFAULT_PER_MINUTE,
            "per_day": DEFAULT_PER_DAY,
            "downloads_per_hour": rec.get("downloads_per_hour") or DEFAULT_DOWNLOADS_PER_HOUR,
            "gb_per_day": rec.get("gb_per_day") or DEFAULT_GB_PER_DAY}


def take_request(rec: dict) -> dict:
    """Spend one JSON request. Raises Limited; returns the X-RateLimit numbers."""
    with _lock:
        _ensure_loaded()
        now, lim, kid = _now(), limits_of(rec), rec["id"]
        u = _usage_for(kid, now)
        if u["requests"] >= lim["per_day"]:
            raise Limited("daily request limit reached", _until_midnight(now), "daily_limit")
        cap = float(lim["per_minute"])
        tokens, last = _buckets.get(kid, [cap, now])
        tokens = min(cap, tokens + (now - last) * cap / 60.0)
        if tokens < 1:
            _buckets[kid] = [tokens, now]
            raise Limited("too many requests per minute", (1 - tokens) * 60.0 / cap)
        tokens -= 1
        _buckets[kid] = [tokens, now]
        u["requests"] += 1
        return {"limit": int(cap), "remaining": int(tokens), "reset": math.ceil((cap - tokens) * 60.0 / cap)}


def window_headers(rec: dict) -> dict:
    """The numbers for a download answer (hourly count)."""
    with _lock:
        now, lim = _now(), limits_of(rec)
        q = _downloads[rec["id"]]
        while q and q[0] <= now - 3600:
            q.popleft()
        return {"limit": lim["downloads_per_hour"], "remaining": max(0, lim["downloads_per_hour"] - len(q)),
                "reset": math.ceil(q[0] + 3600 - now) if q else 3600}


def start_download(rec: dict) -> None:
    with _lock:
        _ensure_loaded()
        now, lim, kid = _now(), limits_of(rec), rec["id"]
        q = _downloads[kid]
        while q and q[0] <= now - 3600:
            q.popleft()
        u = _usage_for(kid, now)
        if _active[kid] >= MAX_CONCURRENT_DOWNLOADS:
            raise Limited("too many downloads at the same time (2 allowed)", 10, "too_many_downloads")
        if len(q) >= lim["downloads_per_hour"]:
            raise Limited("hourly download limit reached", q[0] + 3600 - now, "download_limit")
        if u["bytes"] >= lim["gb_per_day"] * GB:
            raise Limited("daily download volume reached", _until_midnight(now), "volume_limit")
        _active[kid] += 1
        q.append(now)
        u["downloads"] += 1


def finish_download(rec: dict, sent: int) -> None:
    with _lock:
        _active[rec["id"]] = max(0, _active[rec["id"]] - 1)
        _usage_for(rec["id"], _now())["bytes"] += int(sent)


def cancel_download(rec: dict) -> None:
    """The download never started (an error answer): give the slot back."""
    with _lock:
        kid = rec["id"]
        _active[kid] = max(0, _active[kid] - 1)
        if _downloads[kid]:
            _downloads[kid].pop()
        u = _usage_for(kid, _now())
        u["downloads"] = max(0, u["downloads"] - 1)


def touch(rec: dict, ip: str) -> None:
    with _lock:
        u = _usage_for(rec["id"], _now())
        u["last_ip"], u["last_at"] = ip, datetime.fromtimestamp(_now(), UTC).isoformat(timespec="seconds")


def stats(key_id: str) -> dict:
    with _lock:
        _ensure_loaded()
        u = _usage_for(key_id, _now())
        return {"last_ip": u["last_ip"], "requests_today": u["requests"], "downloads_today": u["downloads"],
                "gb_today": round(u["bytes"] / GB, 3)}


# ------------------------------------------------------------------ audit log


def audit(rec: dict | None, ip: str, path: str, status: int, nbytes: int = 0, download: bool = False) -> None:
    global _last_trim
    ts = _now()
    line = {"ts": round(ts, 3), "t": datetime.fromtimestamp(ts, UTC).isoformat(timespec="seconds"),
            "key": rec["id"] if rec else None, "name": rec["name"] if rec else None, "ip": ip,
            "path": path[:300], "status": status, "bytes": int(nbytes)}
    if download:
        line["dl"] = True
    try:
        with _lock:
            _ensure_loaded()
            p = _audit_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(line, ensure_ascii=False, separators=(",", ":")) + "\n")
            if ts - _last_trim > TRIM_EVERY_S:
                _last_trim = ts
                trim(ts)
    except OSError as exc:
        logger.warning("api audit log not written: %s", exc)


def trim(now: float | None = None) -> int:
    """Drop lines older than 30 days. Returns how many were dropped."""
    now = _now() if now is None else now
    with _lock:
        try:
            raw = _audit_path().read_text(encoding="utf-8").splitlines()
        except OSError:
            return 0
        keep = []
        for line in raw:
            try:
                ok = json.loads(line).get("ts", 0) >= now - AUDIT_KEEP_S
            except (ValueError, AttributeError):
                ok = False
            if ok:
                keep.append(line)
        if len(keep) != len(raw):
            tmp = _audit_path().with_suffix(".tmp")
            tmp.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
            tmp.replace(_audit_path())
        return len(raw) - len(keep)
