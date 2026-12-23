import os
import tempfile
import threading

import pytest

from core.config import get_settings

# Between two tests the environment is the process's own again. A thread that a test
# left behind may read the settings just then: it must find an empty folder, not the
# storage/ folder of this checkout.
os.environ["STORAGE_DIR"] = tempfile.mkdtemp(prefix="highlight-cutter-tests-")


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """Point storage at a per-test temp dir and reset the settings cache.
    Auth and the disk preflight are off unless a test turns them on, so the
    real `.env` can't change test outcomes."""
    # get_settings() puts a real-file FFMPEG_BIN's folder on PATH; restoring
    # PATH after each test keeps a test's fake ffmpeg from shadowing the real
    # one for every test after it.
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    # never spend real tokens from a test: a test that needs a key sets its own
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    for name in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("HC_API_TOKEN", "")
    monkeypatch.setenv("MIN_FREE_DISK_BYTES", "0")
    monkeypatch.setenv("JOB_RETENTION_HOURS", "0")
    for name in ("ZOOM_ACCOUNT_ID", "ZOOM_CLIENT_ID", "ZOOM_CLIENT_SECRET", "ZOOM_HOST_EMAIL"):
        monkeypatch.setenv(name, "")  # never reach the real Zoom account from a test
    monkeypatch.setenv("REQUIRE_NATIVE_TRANSCRIPT", "false")
    # a real YouTube client in .env must not make tests "configured"
    for name in ("YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "PUBLIC_BASE_URL"):
        monkeypatch.setenv(name, "")
    # the autopilot's switch lives in the per-test storage folder, so it is
    # off unless a test turns it on; no webhook calls unless a test says so
    monkeypatch.setenv("AUTOPILOT_START_AFTER", "")
    monkeypatch.setenv("ZOOM_WEBHOOK_SECRET_TOKEN", "")
    monkeypatch.setenv("ZOOM_DEFAULT_EMAIL", "pm@example.com")
    monkeypatch.setenv("ZOOM_EMAILS", '["buddy@example.com"]')
    # the defaults the tests are written against, whatever the shell or .env
    # says (e.g. CHAPTERS_ENABLED=false while running against real jobs)
    # the Zoom IDs of the owner's groups are a server's own setting; `team_ids` gives a test some
    monkeypatch.setenv("NEVER_POST_ZOOM_IDS", "[]")
    monkeypatch.setenv("RELEASE_HISTORY", str(tmp_path / "no-history"))
    monkeypatch.setenv("CHAPTERS_ENABLED", "true")
    monkeypatch.setenv("SILENCE_CUT_ENABLED", "true")
    # the fake transcripts are a few words: tests of the "is there a meeting?"
    # check (decide/content.py) switch it on themselves
    monkeypatch.setenv("CONTENT_CHECK_ENABLED", "false")
    # the owner's real intro_outro/ folder must never reach a test: an empty
    # per-test folder (a test that needs clips puts them there)
    monkeypatch.setenv("INTRO_OUTRO_ENABLED", "true")
    monkeypatch.setenv("INTRO_OUTRO_DIR", str(tmp_path / "intro_outro"))
    monkeypatch.setenv("INTRO_FILE", "")
    monkeypatch.setenv("OUTRO_FILE", "")
    get_settings.cache_clear()
    # the follow-up worker an upload starts must not outlive its test (it would
    # read whatever storage folder the next test, or the real one, points at);
    # tests of that hook put the real starter back
    from publish import run as publish_run

    monkeypatch.setattr(publish_run, "_start_extras_worker", lambda: None)
    # the daily follow-up passes (the thumbnail sweep) run only in the tests that ask for them
    from publish import extras as follow_ups

    monkeypatch.setattr(follow_ups, "_daily", [])
    # a test that started the app as an updated server must not hold back the autopilot of the next one
    from autopilot import carry_over

    monkeypatch.setattr(carry_over, "_failed", False)
    # a test that started and stopped the whole app leaves the archive's rounds switched off
    from archive import upkeep

    upkeep._stop.clear()
    yield
    _wait_for_rounds(upkeep)
    get_settings.cache_clear()


# work the app starts in a thread of its own, which ends by itself
ROUNDS = {"archive", "extras", "extras-wake", "follow-ups", "pull-back", "pull-forward", "channel-check", "views-pull",
          "thumb-settled", "autopilot-post", "cost-backfill"}


def _wait_for_rounds(upkeep) -> None:
    """What a test started must be over before the next one changes the environment: it would
    read that one's settings and write into its storage folder."""
    left = [t for t in threading.enumerate() if t.name in ROUNDS]
    if any(t.name == "archive" for t in left):
        upkeep._stop.set()  # no further part of the round
    for thread in left:
        thread.join(20)
    still = [t.name for t in left if t.is_alive()]
    assert not still, f"the test left work running: {still}"


TEAM_IDS = ["81111100001", "81111100002", "81111100003"]


@pytest.fixture
def team_ids(monkeypatch):
    """This server knows the Zoom IDs of its Operations, Project Management and Legal meetings."""
    monkeypatch.setenv("NEVER_POST_ZOOM_IDS", '["81111100001", "81111100002", "81111100003"]')
    get_settings.cache_clear()
    return TEAM_IDS
