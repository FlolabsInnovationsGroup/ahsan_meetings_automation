"""A background loop that no error can end, and the sign of life /readyz looks at."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable

log = logging.getLogger("kit.loop")

FALLBACK_EVERY_S = 60.0


class Heartbeat:
    """`beat()` after work that went well. `age()` is the number of seconds since then (since the start, before the
    first), so a loop that hangs and a loop whose every pass fails both grow old."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._at = clock()
        self.last_error: str | None = None  # the kind of the last pass's error, None when it went well

    def beat(self) -> None:
        self._at = self._clock()

    def age(self) -> float:
        return self._clock() - self._at


def _seconds(every: float | Callable[[], float], last: float) -> float:
    try:
        return max(0.0, float(every() if callable(every) else every))
    except Exception:  # noqa: BLE001 - e.g. the setting could not be read; the last value goes on
        log.exception("could not read how often to run; keeping %s s", last)
        return last


def run_forever(step: Callable[[], object], every: float | Callable[[], float], heartbeat: Heartbeat,
                stop: threading.Event) -> None:
    """step, wait, step, wait ... until `stop` is set. `every` is in seconds, or a function that gives them (read before
    each wait, so a changed setting applies without a restart). A long step may call `heartbeat.beat()` on its way."""
    wait = FALLBACK_EVERY_S
    name = getattr(step, "__qualname__", repr(step))
    while not stop.is_set():
        try:
            step()
        except BaseException as exc:  # noqa: BLE001 - nothing may end this thread, a stray sys.exit() included
            if not isinstance(exc, Exception) and threading.current_thread() is threading.main_thread():
                raise  # Ctrl-C and a stop signal still work where they arrive
            kind = type(exc).__name__
            if heartbeat.last_error == kind:  # the same trouble every few seconds must not fill the disk
                log.warning("%s failed again: %s", name, kind)
            else:
                log.error("%s failed; going on", name, exc_info=exc)
            heartbeat.last_error = kind
        else:
            heartbeat.last_error = None
            heartbeat.beat()
        wait = _seconds(every, wait)
        stop.wait(wait)


def start(name: str, step: Callable[[], object], every: float | Callable[[], float], heartbeat: Heartbeat,
          stop: threading.Event) -> threading.Thread:
    thread = threading.Thread(target=run_forever, args=(step, every, heartbeat, stop), name=name, daemon=True)
    thread.start()
    return thread
