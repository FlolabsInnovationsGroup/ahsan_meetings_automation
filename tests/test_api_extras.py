"""The page's follow-up routes and the permission fields it reads (EP3):
/youtube/status, /publishing/quota, /publishing/extras and the retry route,
plus a syntax check of the page script. Synthetic data only."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import main as api_main
from publish import youtube

PAGE = Path(__file__).resolve().parent.parent / "web" / "app.html"


@pytest.fixture
def client():
    return TestClient(api_main.app)


def test_status_without_a_token_has_empty_permission_fields(client):
    body = client.get("/youtube/status").json()
    assert body["connected"] is False
    assert body["granted"] == [] and body["missing"] == []


def test_status_with_an_upload_only_token_lists_what_is_missing(client, tmp_path, monkeypatch):
    token = tmp_path / "token.json"
    token.write_text(json.dumps({
        "channel_title": "Test channel",
        "granted_scopes": list(youtube.BASE_SCOPES),
    }), encoding="utf-8")
    monkeypatch.setattr(youtube, "_token_path", lambda: token)
    body = client.get("/youtube/status").json()
    assert body["connected"] is True
    assert "captions" in body["missing"] and "analytics" in body["missing"]
    assert body["granted"] and body["features"]["captions"] is False
    assert body["reconnect_for"]


def test_quota_answers_with_an_empty_state(client):
    body = client.get("/publishing/quota").json()
    assert body["used"] == 0
    assert body["remaining"] == body["daily_units"]
    assert body["reserve_units"] >= 0 and body["resets_at"]


def test_extras_answers_with_an_empty_state(client):
    assert client.get("/publishing/extras").json() == {"videos": [], "playlist_backfill": {"at": None}}


def test_retry_of_an_unknown_follow_up_is_404(client):
    assert client.post("/publishing/extras/no-such-id/retry").status_code == 404


def _script() -> str:
    html = PAGE.read_text(encoding="utf-8")
    return "\n".join(re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL))


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_script_parses(tmp_path):
    js = tmp_path / "page.js"
    js.write_text(_script(), encoding="utf-8")
    done = subprocess.run(["node", "--check", str(js)], check=False, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_the_page_has_no_duplicate_ids():
    html = PAGE.read_text(encoding="utf-8")
    body = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL)
    ids = re.findall(r'\sid="([^"]+)"', body)
    assert len(ids) == len(set(ids)), sorted({i for i in ids if ids.count(i) > 1})


def test_the_page_shows_follow_up_text_only_as_text():
    script = _script()
    start = script.index("function addFollowUpLines")
    block = script[start:start + 1200]
    assert "innerHTML" not in block and "textContent" in script[script.index("function sideEl"):][:200]


# ---- every meeting so far (GET /autopilot/history) ----

def _finished_meetings():
    """30 meetings: 25 on the list, 5 long ago in the history file; every third one was skipped."""
    from datetime import UTC, datetime, timedelta

    from autopilot.store import Meeting, store
    now = datetime.now(UTC)
    with store.editing() as state:
        for n in range(30):
            when = (now - timedelta(days=n if n < 25 else 100 + n)).isoformat(timespec="seconds")
            skipped = n % 3 == 0
            state.meetings[f"u{n}"] = Meeting(
                uuid=f"u{n}", topic=f"{'Robot' if n % 2 else 'Gadget'} Lab Meeting #{n}", start_time=when, updated_at=when,
                posted_at=None if skipped else when, state="skipped" if skipped else "posted",
                error=f"No meeting in it: nothing to post. (case #{n})" if skipped else None)
        state.meetings["open"] = Meeting(uuid="open", topic="Still to come", state="ready")
    assert store.archive_finished(now, 60) == 5


def test_the_history_reaches_beyond_the_newest_20_and_says_why_each_was_skipped(client):
    from ledger.uploads import Item, get_ledger
    _finished_meetings()
    item = Item("zoom:u29|full", "zoom:u29", "full", "j29", "Robot Lab Meeting 29")
    get_ledger().begin(item, title="t", privacy="public", by="autopilot")
    get_ledger().published(item.key, "AbCdEfGhIjK")
    seen, skip = [], 0
    while skip is not None:
        body = client.get(f"/autopilot/history?skip={skip}").json()
        seen += body["meetings"]
        skip = body["next"]
    assert body["total"] == 30 and [m["uuid"] for m in seen] == [f"u{n}" for n in range(30)]
    assert all(m["reason"] for m in seen if m["state"] == "skipped")
    assert seen[29]["videos"] == [{"kind": "full", "index": None, "title": "t", "url": "https://youtu.be/AbCdEfGhIjK"}]


def test_the_history_can_be_searched(client):
    _finished_meetings()

    def ask(**query):
        return [m["uuid"] for m in client.get("/autopilot/history", params={"limit": 100, **query}).json()["meetings"]]
    assert ask(q="robot #27") == ["u27"]  # out of the history file; # = not a day of the month
    assert ask(q="CASE #24") == ["u24"]  # words of the reason
    assert len(ask(state="skipped")) == 10 and len(ask(state="posted")) == 20
    assert ask(q="nothing like this") == []
    assert client.get("/autopilot/history?state=ready").status_code == 422


def test_the_page_has_the_history_and_shows_it_only_as_text():
    html, script = PAGE.read_text(encoding="utf-8"), _script()
    assert 'id="historyInput"' in html and "/autopilot/history" in script
    block = script[script.index("function historyRow"):script.index("let historyWait")]
    assert "innerHTML" not in block and "reasonBox(m.reason)" in block
