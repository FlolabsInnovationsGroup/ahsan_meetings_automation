"""The buddy's background life: register with the hub, send queued events. Best-effort, logged, never blocking."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import httpx

from publish import settings as publishing

from . import signing
from .config import BuddySettings, load_settings
from .errors import BuddyError
from .keys import BuddyKeys, load_or_create_keys
from .outbox import Outbox
from .platform import PlatformClient
from .registration import register
from .tokens import TokenVerifier

log = logging.getLogger("buddy.runtime")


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

    def try_register(self) -> bool:
        if self.registered:
            return True
        try:
            register(self.settings, self.keys, self.hub_transport)
        except BuddyError as exc:
            level = logging.WARNING if exc.code == "NOT_CONFIGURED" else logging.INFO
            log.log(level, "not registered yet: %s", exc.message)
            return False
        self.registered = True
        log.info("registered with the hub")
        return True

    def pump_once(self) -> int:
        try:
            return self.outbox.pump(self.platform.publish_event)
        except Exception:
            log.exception("outbox pass failed")
            return 0

    def _loop(self) -> None:
        last_register = float("-inf")
        while not self.stop.is_set():
            now = time.monotonic()
            cfg = publishing.current()  # read each pass: a change on the page applies without a restart
            if (not self.registered and self.settings.configured
                    and now - last_register >= cfg.buddy_register_minutes * 60):
                last_register = now
                try:
                    self.try_register()
                except Exception:
                    log.exception("registration attempt crashed")
            self.pump_once()
            self.stop.wait(cfg.buddy_events_seconds)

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
    platform = PlatformClient(hub_url=settings.hub_url, buddy_id=settings.buddy_id, keys=keys,
                              transport=hub_transport)
    return Runtime(settings=settings, keys=keys, platform=platform,
                   verifier=TokenVerifier(settings.buddy_id, jwks_fetch or platform.jwks),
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


def publish_reel_event(job, index: int) -> None:
    """Queue media.reel.published.v1 for a Short that just went up. Never raises."""
    try:
        from . import reels  # local: reels imports the Editor's modules

        state = job.youtube_shorts.get(index)
        if state is None or not state.url or reels.never_posted(job):
            return
        _, at = reels._published(job, index)
        rt = get_runtime()
        rt.outbox.add("media.reel.published.v1", {
            "reel_id": reels.reel_id_of(job.job_id, index),
            "meeting_id": reels._meeting_id(job),
            "youtube_url": state.url,
            "published_at": at or datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        })
    except Exception:
        log.exception("could not queue the reel-published event")
