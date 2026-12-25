"""The buddy's background life: register with the hub, send queued events. Best-effort, logged, never blocking."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import httpx

from publish import settings as publishing

from . import signing, usage
from .config import BuddySettings, load_settings
from .errors import BuddyError
from .keys import BuddyKeys, load_or_create_keys
from .outbox import Outbox
from .platform import PlatformClient
from .registration import register
from .tokens import TokenVerifier

log = logging.getLogger("buddy.runtime")


FALLBACK_WAIT_S = 60.0  # between two passes when even the settings could not be read
LATE_AFTER = timedelta(minutes=15)  # an event that still waits after this is shown on the page


@dataclass
class Runtime:
    settings: BuddySettings
    keys: BuddyKeys
    platform: PlatformClient
    verifier: TokenVerifier
    outbox: Outbox
    file_key: bytes
    hub_transport: httpx.BaseTransport | None = None
    registered: bool = False
    stop: threading.Event = field(default_factory=threading.Event)
    threads: list[threading.Thread] = field(default_factory=list)

    def try_register(self, *, again: bool = False) -> bool:
        """Join the hub. `again`: also when we think we are joined (the hub may have lost its list)."""
        if self.registered and not again:
            return True
        try:
            register(self.settings, self.keys, self.hub_transport)
        except BuddyError as exc:
            level = logging.WARNING if exc.code == "NOT_CONFIGURED" else logging.INFO
            log.log(level, "not registered%s: %s", " any more" if self.registered else " yet", exc.message)
            self.registered = False  # tried again every buddy_register_minutes
            return False
        self.registered = True
        log.info("registered with the hub")
        try:
            self.outbox.unpark()  # the hub knows our event types now: what it refused gets another chance
        except OSError:
            log.exception("parked events could not be offered again")
        return True

    def pump_once(self) -> int:
        try:
            return self.outbox.pump(self.platform.publish_event)
        except Exception:
            log.exception("outbox pass failed")
            return 0

    def report_usage(self) -> int:
        try:
            return usage.send_new(self.platform.report_usage)
        except Exception:
            log.exception("the AI's use could not be reported")
            return 0

    def _loop(self) -> None:
        last_register = last_usage = float("-inf")
        while not self.stop.is_set():
            wait_s = FALLBACK_WAIT_S
            try:
                now = time.monotonic()
                cfg = publishing.current()  # read each pass: a change on the page applies without a restart
                wait_s = cfg.buddy_events_seconds
                wait_minutes = cfg.buddy_rejoin_minutes if self.registered else cfg.buddy_register_minutes
                if self.settings.configured and now - last_register >= wait_minutes * 60:
                    last_register = now
                    self.try_register(again=True)
                self.pump_once()
                if self.registered and now - last_usage >= cfg.buddy_usage_minutes * 60:
                    last_usage = now
                    self.report_usage()
            except Exception:  # a file that cannot be read for a moment must not end this thread for good
                log.exception("a pass of the buddy side failed; the next one tries again")
            self.stop.wait(wait_s)

    def start(self) -> None:
        t = threading.Thread(target=self._loop, name="buddy", daemon=True)
        t.start()
        self.threads.append(t)

    def close(self) -> None:
        self.stop.set()


_runtime: Runtime | None = None
_lock = threading.Lock()


def build_runtime(settings: BuddySettings | None = None, *, hub_transport: httpx.BaseTransport | None = None,
                  jwks_fetch: Callable[[], dict] | None = None) -> Runtime:
    settings = settings or load_settings()
    keys = load_or_create_keys(settings.data_dir)
    platform = PlatformClient(settings.platform, keys, transport=hub_transport)
    return Runtime(settings=settings, keys=keys, platform=platform,
                   verifier=TokenVerifier(settings.buddy_id, jwks_fetch or platform.jwks, issuer=settings.platform.issuer),
                   outbox=Outbox(settings.data_dir / "outbox", settings.buddy_id),
                   file_key=signing.load_or_create_key(settings.data_dir), hub_transport=hub_transport)


def get_runtime() -> Runtime:
    """The process's runtime, made on first use (so the keys appear on first start, in the data dir)."""
    global _runtime
    with _lock:
        if _runtime is None:
            _runtime = build_runtime()
        return _runtime


def set_runtime(rt: Runtime | None) -> None:
    global _runtime
    with _lock:
        _runtime = rt


def start_background() -> None:
    """Called from the app's startup. Any failure is logged and the Editor carries on."""
    try:
        get_runtime().start()
    except Exception:
        log.exception("the buddy side could not start; the Editor works without it")


def stop_background() -> None:
    rt = _runtime
    if rt is not None:
        rt.close()


def parked_events() -> list[dict]:
    """The events the hub refused: [{type, reason, since}], oldest first (for the page)."""
    rt = _runtime
    return [{"type": entry["event"]["type"], "reason": entry.get("error") or "", "since": entry.get("parked_at")}
            for entry in rt.outbox.parked()] if rt is not None else []


def late_events() -> list[dict]:
    """The events that should have left long ago: [{type, since}], oldest first. None without a hub to send them to."""
    rt = _runtime
    if rt is None or not rt.settings.configured:
        return []
    limit = (datetime.now(UTC) - LATE_AFTER).isoformat()
    return [{"type": entry["event"]["type"], "since": entry["event"]["time"]} for entry in rt.outbox.pending()
            if str(entry["event"].get("time") or "") < limit]


def stopped() -> bool:
    """The buddy side was started and its thread is not there any more."""
    rt = _runtime
    return rt is not None and bool(rt.threads) and not rt.stop.is_set() and not any(t.is_alive() for t in rt.threads)


def queue_event(event: str, data: dict) -> bool:
    """Queue news for the other buddies. Never raises; False when it could not be kept."""
    try:
        return bool(get_runtime().outbox.add(event, data))
    except Exception:
        log.exception("could not queue the event %s", event)
        return False
