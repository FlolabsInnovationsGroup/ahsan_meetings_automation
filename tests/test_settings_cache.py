"""get_settings() is read by many threads, and forgotten when the environment changes."""

import threading

from core import config
from core.config import get_settings


def test_a_read_that_is_under_way_never_brings_back_the_old_settings(monkeypatch):
    """One thread reads the environment, then it changes and the settings are forgotten: what
    that thread read must not be what everybody gets from now on."""
    reading, go_on = threading.Event(), threading.Event()
    real = config.Settings

    def slow():
        found = real()
        if threading.current_thread().name == "slow reader":
            reading.set()
            go_on.wait(5)
        return found

    monkeypatch.setattr(config, "Settings", slow)
    monkeypatch.setenv("ZOOM_ACCOUNT_ID", "old")
    get_settings.cache_clear()
    reader = threading.Thread(target=get_settings, name="slow reader")
    reader.start()
    assert reading.wait(5)
    monkeypatch.setenv("ZOOM_ACCOUNT_ID", "new")
    threading.Timer(0.2, go_on.set).start()
    get_settings.cache_clear()
    reader.join(5)
    assert get_settings().zoom_account_id == "new"
    assert get_settings() is get_settings()
