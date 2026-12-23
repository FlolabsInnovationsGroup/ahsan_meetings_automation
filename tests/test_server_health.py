"""GET /health for programs and GET /server/state for the page: how the app is doing, as it is."""

import json
import os
import time
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api import health
from autopilot import loop
from autopilot.store import store
from core import memory
from core.config import get_settings
from ledger import files
from publish import settings as publishing
from publish import youtube

NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(loop, "_began", None)
    monkeypatch.setattr(loop, "_ended", None)
    monkeypatch.setattr(youtube, "_link_lost_at", 0.0)
    return TestClient(api_main.app)


def ago(**kwargs) -> str:
    return (NOW - timedelta(**kwargs)).isoformat()


def note(**fields) -> None:
    files.state_dir().mkdir(parents=True, exist_ok=True)
    (files.state_dir() / "backup.json").write_text(json.dumps(fields))


def connect() -> None:
    path = get_settings().storage_dir / "youtube_token.json"
    path.write_text(json.dumps({"refresh_token": "made-up", "channel_title": "Gadget Lab"}))


def said(ok: bool) -> str:
    return " ".join(line["text"] for line in health.lines(NOW) if line["ok"] is ok)


def test_health_says_how_old_everything_is(client, monkeypatch):
    connect()
    monkeypatch.setattr(loop, "_began", NOW - timedelta(seconds=41))
    monkeypatch.setattr(loop, "_ended", NOW - timedelta(seconds=40))
    with store.editing() as state:
        state.enabled, state.last_ok_check_at = True, ago(minutes=20)
    note(away_at=ago(hours=5), copied_at=ago(hours=5))
    f = health.facts(NOW)
    assert f["autopilot_step_age_s"] == 40 and f["autopilot_step_running_s"] is None
    assert f["zoom_ok_age_s"] == 1200 and f["youtube_link"] == "on" and f["backup_age_s"] == 5 * 3600
    assert 0 < f["disk_free_bytes"] < f["disk_total_bytes"]
    body = client.get("/health").json()
    assert body["status"] == "ok" and body.keys() >= f.keys()
    assert not said(False)
    assert "looked at its list just now" in said(True) and "Zoom last answered 20 minutes ago" in said(True)
    assert "last backup left this server 5 hours ago" in said(True)


def test_what_is_wrong_is_said_first_and_health_still_answers_ok(client, monkeypatch):
    monkeypatch.setattr(loop, "_began", NOW - timedelta(minutes=50))
    monkeypatch.setattr(loop, "_ended", NOW - timedelta(minutes=51))
    with store.editing() as state:
        state.enabled, state.last_ok_check_at = True, ago(days=3)
    note(away_at=ago(days=4), failed_at=ago(hours=2), reason="the copy did not arrive")
    wrong = said(False)
    for words in ("probably stuck", "Zoom last answered 3 days ago", "No YouTube channel is connected",
                  "backup failed 2 hours ago (the copy did not arrive); the last good one is from 4 days ago"):
        assert words in wrong
    oks = [line["ok"] for line in client.get("/server/state").json()["lines"]]
    assert oks == sorted(oks) and client.get("/health").json()["status"] == "ok"


def test_how_old_a_backup_may_be_is_the_owners_choice(client):
    connect()
    note(away_at=ago(hours=40))
    assert "too long ago" in said(False)
    publishing.save({"backup_warn_hours": 48})
    assert "too long ago" not in said(False)
    publishing.save({"backup_warn_hours": 0})
    note()
    assert "No backup" in said(True)


def test_a_sign_in_youtube_refused_is_known_until_someone_connects_again(client):
    connect()
    old = time.time() - 100
    os.utime(get_settings().storage_dir / "youtube_token.json", (old, old))
    assert youtube.link_state() == "on"
    youtube.friendly_error(RuntimeError("invalid_grant: Token has been expired or revoked."))
    assert youtube.link_state() == "lost" and "connect the channel again" in said(False)
    later = time.time() + 5
    os.utime(get_settings().storage_dir / "youtube_token.json", (later, later))
    assert youtube.link_state() == "on"


def test_the_loop_writes_down_its_steps(client, monkeypatch):
    seen = []

    class Engine:
        def step(self):
            seen.append(loop.last_step())
            loop._stop.set()
            raise RuntimeError("a bad step counts too: the loop goes on")

    monkeypatch.setattr(loop, "_engine", Engine())
    monkeypatch.setattr(loop, "STEP_EVERY_S", 0)
    loop._stop.clear()
    loop._run()
    began, ended = loop.last_step()
    assert seen == [(began, None)] and ended >= began


def test_what_the_meetings_needed_is_shown_beside_the_limit(client, monkeypatch):
    stamp = datetime.now(UTC).isoformat()
    for peak, own in ((1400, False), (2150, True)):
        files.append_jsonl(files.state_dir() / memory.FILE, {
            "at": stamp, "status": "done", "peak_memory_mb": peak, "transcribed": own, "work_s": 300, "video_s": 100})
    files.append_jsonl(files.state_dir() / memory.FILE, {"at": "2025-01-01T00:00:00+00:00", "peak_memory_mb": 9999})
    assert "2.1 GB (2.1 GB when it was transcribed here). There is no limit." in said(True)
    assert "One minute of a meeting takes about 3.0 minutes of work" in said(True)
    monkeypatch.setattr(memory, "limit_bytes", lambda: 2300 * memory.MB)
    assert "The limit is 2.2 GB. That is close." in said(False)


def test_the_page_shows_it():
    page = (api_main.WEB_DIR / "app.html").read_text(encoding="utf-8")
    assert 'fetch("/server/state")' in page and 'id="serverBox"' in page and "job.peak_memory_mb" in page
