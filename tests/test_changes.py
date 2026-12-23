"""The list "What changed" (ledger/audit.py) and taking a change back (api/changes.py)."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from autopilot import never_post
from autopilot import notes as notes_store
from core.config import get_settings
from ledger import audit, files, prefs
from publish import series
from publish import settings as publishing
from tests.test_autopilot import T0, World, _meeting

FROM_PAGE = {"Origin": "http://testserver"}
CHAT = audit.Who("", "chat")


@pytest.fixture
def web():
    return TestClient(api_main.app, headers=FROM_PAGE)


@pytest.fixture
def world(monkeypatch):
    w = World(monkeypatch)
    publishing.save({"series_mode": "allow_list"})
    monkeypatch.setattr(api_main, "autopilot_engine", w.engine)
    monkeypatch.setattr(api_main.autopilot_loop, "_engine", w.engine)
    return w


def _changes(web, **query):
    api_main.autopilot_store._state = None
    return web.get("/audit", params=query).json()["changes"]


def _undo(web, row, yes=True):
    return web.post(f"/audit/{row['id']}/undo" + ("?confirmed=true" if yes else ""))


# ------------------------------------------------------------------ settings


def test_undo_puts_back_exactly_the_old_value(web):
    path = files.state_dir() / prefs.FILE
    publishing.save({"max_per_day": 20, "links_text": "https://flolabs.example"}, CHAT)
    before = json.loads(path.read_text(encoding="utf-8"))
    res = web.patch("/publishing/settings?confirmed=true", json={
        "changes": {"max_per_day": 22, "links_text": "", "critic_mode": "decide", "autopilot_retry_minutes": [5]}, "expected": {}})
    assert res.status_code == 200
    rows = _changes(web)[:4]
    assert {r["text"] for r in rows} == {
        "Videos per day: 22 videos instead of 20 videos",
        'Links added to every full video\'s description: nothing instead of "https://flolabs.example"',
        "A second AI that judges every reel before it is made: Let it decide instead of Advise only",
        "Waits between the tries (minutes): 5 instead of 30, 120, 360"}
    assert all(r["can_undo"] and r["by"] == "on the page" for r in rows)
    for row in rows:
        assert _undo(web, row).status_code == 200, row["text"]
    after = json.loads(path.read_text(encoding="utf-8"))
    assert after == before | {"settings_chosen": {}}  # nothing left of it, also not that it was chosen
    assert publishing.current().autopilot_retry_minutes == (30, 120, 360)


def test_an_undo_can_be_undone_and_nothing_is_undone_twice(web):
    publishing.save({"hashtags_max": 3}, CHAT)
    row = _changes(web)[0]
    assert _undo(web, row).json()["detail"] == "Taken back. Most hashtags per video: 10 hashtags."
    assert _undo(web, row).status_code == 409
    back, first = _changes(web)[:2]
    assert back["undo_of"] == first["id"] and first["undone"] and not first["can_undo"] and back["can_undo"]
    assert _undo(web, back).status_code == 200 and publishing.current().hashtags_max == 3


def test_taking_a_quiet_change_back_asks_for_a_yes_to_what_will_be_true(web):
    publishing.save({"series_mode": "allow_all", "ai_daily_cap_usd": 9}, CHAT)
    publishing.save({"series_mode": "allow_list"}, CHAT)
    publishing.save({"ai_daily_cap_usd": 2}, CHAT)
    cap, mode = _changes(web)[:2]
    for row, words in ((mode, "Teams that post: Every team instead of Only teams on the list"),
                       (cap, "AI limit per day: $9.00 instead of $2.00")):
        res = _undo(web, row, yes=False)
        assert res.status_code == 409 and res.json()["error_code"] == "needs_yes" and res.json()["needs_yes"] == [words]
    cfg = publishing.current()
    assert (cfg.series_mode, cfg.ai_daily_cap_usd) == ("allow_list", 2)
    assert _undo(web, mode).status_code == _undo(web, cap).status_code == 200
    cfg = publishing.current()
    assert (cfg.series_mode, cfg.ai_daily_cap_usd) == ("allow_all", 9)
    for row in _changes(web)[:2]:  # and back to the quiet side without a question
        assert _undo(web, row, yes=False).status_code == 200


def test_taking_never_or_a_skip_back_asks_for_a_yes(web, world):
    _held(world)
    web.post("/autopilot/meetings/skip", json={"uuid": "m1"})
    res = _undo(web, _changes(web)[0], yes=False)
    assert res.json()["needs_yes"] == ["No longer skipped: Garden Robots Meeting"] and world.meeting("m1").state == "skipped"
    series.set_row("garden robots", label="Garden Robots", tier="public")
    web.post("/series/never", json={"key": "garden robots"})
    res = _undo(web, _changes(web)[0], yes=False)
    assert res.json()["needs_yes"] == ["Team Garden Robots: goes on YouTube as Public instead of Never"]
    assert series.lookup_key("garden robots").tier == "never"


def test_a_team_nobody_decided_about_is_loud_only_when_every_team_posts(web, world):
    _held(world)
    web.post("/series/never", json={"key": "garden robots"})
    row = _changes(web)[0]
    publishing.save({"series_mode": "allow_all"})
    assert _undo(web, row, yes=False).json()["error_code"] == "needs_yes"
    publishing.save({"series_mode": "allow_list"})
    assert _undo(web, row, yes=False).status_code == 200


def test_a_value_somebody_changed_again_is_not_undone(web):
    publishing.save({"hashtags_max": 3}, CHAT)
    old = _changes(web)[0]
    publishing.save({"hashtags_max": 4}, audit.Who("ann", "page"))
    assert not _changes(web)[1]["can_undo"]
    res = _undo(web, old)
    assert res.status_code == 409 and "on the page (ann)" in res.json()["detail"]
    assert publishing.current().hashtags_max == 4
    assert web.post("/audit/nothing/undo").status_code == 404


def test_the_private_words_are_never_in_the_list(web):
    web.patch("/publishing/settings", json={"changes": {"private_words": "Acme Rockets"}, "expected": {"private_words": ""}})
    row = _changes(web)[0]
    assert row["text"] == "Your own private words: changed" and not row["can_undo"]
    assert _undo(web, row).status_code == 409 and publishing.current().private_words == "Acme Rockets"
    assert "Acme" not in (files.state_dir() / audit.FILE).read_text(encoding="utf-8")
    # nor in the answer to a page that is behind
    res = web.patch("/publishing/settings", json={"changes": {"private_words": "x1"}, "expected": {"private_words": ""}})
    assert res.status_code == 409 and "Acme" not in res.json()["detail"]


def test_the_hours_jobs_are_kept_are_one_setting_with_two_doors(web, monkeypatch):
    monkeypatch.setenv("JOB_RETENTION_HOURS", "30")
    get_settings.cache_clear()
    web.post("/storage/retention", json={"hours": 48})
    assert publishing.current().job_retention_hours == prefs.retention_hours() == 48
    publishing.save({"job_retention_hours": 72}, CHAT)
    assert web.get("/storage").json()["retention_hours"] == 72
    _undo(web, _changes(web)[0])
    _undo(web, _changes(web, q="finished jobs")[-1])
    assert prefs.retention_hours() == 30


# ------------------------------------------------------------------ notes


def test_undo_of_the_three_notes(web, world):
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2), topic="Garden Robots Meeting")
    series.set_row("garden robots", label="Garden Robots", tier="public")
    world.step()
    web.post("/ai-notes/general", json={"text": "Look for demos", "days": 5})
    until = prefs.ai_notes()["until"]
    web.post("/ai-notes/general", json={"text": "Look for jokes", "days": 9})
    assert web.post("/ai-notes/team", json={"key": "garden robots", "text": "The arm"}).status_code == 200
    api_main.autopilot_store._state = None
    assert web.post("/ai-notes/meeting", json={"uuid": "m1", "text": "Only the end"}).status_code == 200
    meeting, team, general = _changes(web)[:3]
    assert (meeting["text"], meeting["after"]) == ("Note for the AI: Garden Robots Meeting", "Only the end")
    assert team["text"] == "Note for the AI: Garden Robots" and (general["before"], general["after"]) == ("Look for demos", "Look for jokes")
    for row in (meeting, team, general):
        assert _undo(web, row).status_code == 200
    assert api_main.autopilot_store.read().meetings["m1"].notes == "" and series.lookup_key("garden robots").notes == ""
    assert prefs.ai_notes() == {"text": "Look for demos", "until": until}


def test_a_note_of_another_program_can_be_removed_and_come_back(web):
    from api import changes

    note = changes.add_buddy_note(audit.Who("growth", "program"), scope="general", team=None, text="More demos", days=5,
                                  source="growth", caller="growth")
    assert _changes(web)[0]["by"] == "by growth"
    before = prefs.buddy_notes()
    assert web.delete(f"/ai-notes/buddy/{note['note_id']}").json()["buddy_notes"] == []
    assert _undo(web, _changes(web)[0]).json()["detail"] == "The note is back."
    assert prefs.buddy_notes() == before and notes_store.buddy_list()[0]["text"] == "More demos"


# ------------------------------------------------------------------ meetings and teams


def _held(world, uuid="m1", topic="Garden Robots Meeting"):
    world.zoom.meetings[uuid] = _meeting(uuid, T0 - timedelta(hours=2), topic=topic)
    world.step(minutes=31)
    assert world.meeting(uuid).series_hold
    return world.meeting(uuid)


def test_a_skipped_meeting_comes_back_as_it_was(web, world):
    was = _held(world)
    assert web.post("/autopilot/meetings/skip", json={"uuid": "m1"}).status_code == 200
    assert world.meeting("m1").state == "skipped"
    row = _changes(web)[0]
    assert row["text"] == "Skipped: Garden Robots Meeting" and row["can_undo"]
    assert _undo(web, row).status_code == 200
    now = world.meeting("m1")
    assert now.model_copy(update={"updated_at": was.updated_at}) == was
    # its name is not kept in the log itself
    assert "Garden" not in "".join(e.get("text", "") for e in audit.entries())
    assert "undo" not in web.get("/audit").json()["changes"][0]


def test_a_skip_is_not_undone_when_the_meeting_must_not_be_posted_now(web, world):
    _held(world)
    web.post("/autopilot/meetings/skip", json={"uuid": "m1"})
    row = _changes(web)[0]
    never_post.set_entries([*never_post.entries(), "garden robots"])
    res = _undo(web, row)
    assert res.status_code == 409 and "can't be posted" in res.json()["detail"]
    assert world.meeting("m1").state == "skipped" and not any(r["undone"] for r in _changes(web))


def test_undo_of_never_brings_the_team_and_its_meetings_back(web, world):
    was = _held(world)
    _held(world, "m2", "Garden Robots Meeting 2026-11-02")
    web.post("/autopilot/meetings/skip", json={"uuid": "m2"})  # this one a person skipped: it stays skipped
    assert web.post("/series/never", json={"key": "garden robots"}).status_code == 200
    assert world.meeting("m1").state == "skipped" and series.tier_of("Garden Robots Meeting") == "never"
    row = _changes(web)[0]
    assert row["text"] == "Team Garden Robots: goes on YouTube as Never instead of not decided yet"
    answer = _undo(web, row)
    assert answer.status_code == 200 and "stay private" in answer.json()["detail"]
    assert series.lookup_key("garden robots").tier is None
    now = world.meeting("m1")
    assert (now.state, now.series_hold, now.error) == ("needs_attention", True, was.error)
    assert world.meeting("m2").state == "skipped"


def test_undo_of_a_team_card_puts_back_every_field_that_was_changed_and_no_other(web, world):
    series.set_row("garden robots", label="Garden Robots", tier="public", hashtags=["#Garden"])
    web.post("/series", json={"rows": [{"key": "garden robots", "label": "The Garden", "hashtags": []}]})
    series.set_row("garden robots", tier="archive")  # a later change of something else
    assert _undo(web, _changes(web)[0]).status_code == 200
    row = series.lookup_key("garden robots")
    assert (row.label, row.hashtags, row.tier) == ("Garden Robots", ["#Garden"], "archive")


def test_a_team_on_the_never_post_list_is_not_made_public_by_an_undo(web, world):
    series.set_row("garden robots", label="Garden Robots", tier="public")
    web.post("/series/never", json={"key": "garden robots"})
    never_post.set_entries([*never_post.entries(), "garden robots"])
    res = _undo(web, _changes(web)[0])
    assert res.status_code == 409 and "never-post list" in res.json()["detail"]
    assert series.lookup_key("garden robots").tier == "never"


# ------------------------------------------------------------------ the list


def test_every_switch_and_list_a_person_changes_is_written_down(web, world):
    web.post("/autopilot/pause")
    web.post("/autopilot/resume")
    web.post("/autopilot/never-post", json={"entries": [*never_post.entries(), "board"], "typed": []})
    web.post("/zoom/emails", json={"email": "robots@example.com"})
    web.post("/glossary", json={"heard": "flow labs", "write": "FloLabs"})
    web.post("/jobs/stop-all")
    texts = [r["text"] for r in _changes(web)]
    assert texts[:6] == ["Stop everything: the autopilot is paused and 0 job(s) were cancelled",
                         'Names and terms: "flow labs" is written "FloLabs"', "Zoom account added: robots@example.com",
                         "Never-post list: added board", "The autopilot was resumed", "The autopilot was paused"]
    assert not any(r["can_undo"] for r in _changes(web)[:6])
    # E7 must know what may not leave the page
    private = {r["kind"]: r["private"] for r in _changes(web)}
    assert private["never_post"] and private["account"] and private["glossary"] and not private["autopilot"]


def test_every_route_that_changes_something_is_told_who_did_it():
    """A new route that writes must come through api/changes.py (or say here why not)."""
    import inspect

    from api import external

    reads_or_logs_itself = {
        "create_job", "create_youtube_job", "create_zoom_job", "render_decided_job",  # a job is its own record
        "zoom_webhook_event",  # Zoom, signed
        "use_console", "post_chat", "click_chat",  # buddy/console.py writes down the person it is given (tests/test_console.py)
        "run_channel_check", "post_views_pull", "retry_follow_up", "panel_test_key",  # look again, change nothing of the owner's
    }
    missing = []
    for route in (*api_main.app.routes, *external.admin_router.routes):
        endpoint, methods = getattr(route, "endpoint", None), getattr(route, "methods", None) or set()
        if not methods & {"POST", "PUT", "PATCH", "DELETE"} or route.path.startswith("/buddy"):
            continue
        source = inspect.getsource(endpoint)
        if endpoint.__name__ not in reads_or_logs_itself and "changes." not in source and "_log(" not in source:
            missing.append(route.path)
    assert missing == []


def test_the_list_pages_searches_and_forgets(web):
    for n in range(1, 8):
        publishing.save({"hashtags_max": n}, CHAT)
    publishing.save({"max_per_day": 20}, audit.Who("ann", "page"))
    first = web.get("/audit", params={"limit": 3}).json()
    second = web.get("/audit", params={"limit": 100, "before": first["next"]}).json()
    assert len(first["changes"]) == 3 and len(second["changes"]) == 5 and second["next"] is None
    assert [r["text"] for r in _changes(web, q="ANN videos")] == ["Videos per day: 20 videos instead of 24 videos"]
    old = files.state_dir() / audit.FILE
    lines = [json.loads(line) for line in old.read_text(encoding="utf-8").splitlines()]
    lines[0]["at"] = (datetime.now(UTC) - timedelta(days=800)).isoformat(timespec="seconds")
    text = "".join(json.dumps(line) + "\n" for line in lines)
    old.write_text(text, encoding="utf-8")
    (files.backup_dir() / audit.FILE).write_text(text, encoding="utf-8")
    assert audit.trim(730) == 1 and len(audit.entries()) == 7  # and the backup copy does not bring it back


def test_when_and_by_whom_in_words():
    from zoneinfo import ZoneInfo

    entry = {"at": "2026-12-23T09:05:00+00:00", "where": "chat", "by": ""}
    zone = ZoneInfo("Asia/Karachi")
    assert audit.when_and_by(entry, zone, datetime(2026, 12, 23, 18, 0, tzinfo=UTC)) == "at 14:05 by chat"
    assert audit.when_and_by(entry, zone, datetime(2026, 12, 25, 18, 0, tzinfo=UTC)) == "on 23 Dec at 14:05 by chat"
