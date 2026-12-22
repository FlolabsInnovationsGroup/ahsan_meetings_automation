# ruff: noqa: F811  (the fixtures come from test_buddy)
"""The Editor's stats, meetings and notes for the Growth buddy (media.stats.v1, media.editing.v1)."""

import json
from datetime import UTC, datetime, timedelta

from analytics import db
from autopilot import notes as notes_store
from core.config import get_settings
from core.models import JobStatus, YoutubeUpload
from publish import settings as pub_settings
from tests.test_buddy import _call, _job, client, hub, rt  # noqa: F401  (fixtures)

DAY = (datetime.now(UTC) - timedelta(days=3)).date()


def _seed(video_id, job_id, kind="short", *, views=100, days_ago=3, **extra):
    posted = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat(timespec="seconds")
    with db.connect() as con:
        db.upsert_video(con, video_id, ours=1, kind=kind, job_id=job_id, title=f"T {video_id}",
                        published_at=posted, duration_s=40.0, **extra)
        db.upsert_snapshot(con, video_id, DAY.isoformat(), views, 5, 1)
        con.execute("INSERT OR REPLACE INTO yta_daily VALUES (?,?,?,?,?,?,?,?)",
                    (video_id, DAY.isoformat(), views, views, 20.0, 30.0, 60.0, 2))


def _shorts_on_channel(job):
    job.youtube_shorts = {1: YoutubeUpload(status="published", video_id="vs1", url="https://youtu.be/vs1")}
    job.youtube_status, job.youtube_video_id, job.youtube_url = "published", "vfull", "https://youtu.be/vfull"
    from api.main import job_store
    job_store.update(job)


def test_video_stats_shape_mapping_and_watch_numbers(client, hub):
    job = _job("pub-1")
    _shorts_on_channel(job)
    _seed("vs1", "pub-1")
    _seed("vfull", "pub-1", kind="full", views=900)
    got = _call(client, hub, "list_video_stats").json()["result"]["videos"]
    by = {v["video_id"]: v for v in got}
    assert set(by) == {"vs1", "vfull"}
    short = by["vs1"]
    assert short["reel_id"] == "pub-1:short_01" and short["job_id"] == "pub-1" and short["kind"] == "short"
    assert short["views"] == 100 and short["likes"] == 5 and short["comments"] == 1
    assert short["watch_time_min"] == 20.0 and short["avg_view_duration_s"] == 30.0
    assert short["avg_view_pct"] == 60.0 and short["subscribers_gained"] == 2
    assert short["impressions"] is None and short["ctr"] is None and short["duration_s"] == 40.0
    assert by["vfull"]["reel_id"] is None and by["vfull"]["views"] == 900


def test_video_stats_hides_never_post_failed_unknown_and_unread(client, hub):
    _job("pub-ok")
    _job("pub-ops", title="Operations team meeting")
    _job("pub-bad", status=JobStatus.FAILED)
    for vid, job in (("a", "pub-ok"), ("b", "pub-ops"), ("c", "pub-bad"), ("d", "no-such-job")):
        _seed(vid, job)
    with db.connect() as con:  # a video with no count read yet
        db.upsert_video(con, "e", ours=1, kind="short", job_id="pub-ok", title="x",
                        published_at=datetime.now(UTC).isoformat())
    assert [v["video_id"] for v in _call(client, hub, "list_video_stats").json()["result"]["videos"]] == ["a"]


def test_video_stats_since_limit_future_and_bad_input(client, hub):
    _job("pub-ok")
    _seed("old", "pub-ok", days_ago=30)
    _seed("new", "pub-ok", days_ago=1)
    _seed("soon", "pub-ok", days_ago=-2)  # goes public in two days
    since = (datetime.now(UTC) - timedelta(days=5)).isoformat()
    ids = [v["video_id"] for v in _call(client, hub, "list_video_stats", {"since": since}).json()["result"]["videos"]]
    assert ids == ["new"]
    assert len(_call(client, hub, "list_video_stats", {"limit": 1}).json()["result"]["videos"]) == 1
    pub_settings.save({"buddy_stats_limit": 1})
    assert len(_call(client, hub, "list_video_stats").json()["result"]["videos"]) == 1
    for bad in ({"limit": 0}, {"limit": 501}, {"since": 3}, {"since": "yesterday"}):
        assert _call(client, hub, "list_video_stats", bad).status_code == 400


def test_channel_stats_totals_daily_and_the_days_setting(client, hub):
    _job("pub-ok")
    _seed("a", "pub-ok", views=100)
    _seed("b", "pub-ok", views=50, days_ago=40)
    with db.connect() as con:  # a day outside the window
        con.execute("INSERT INTO yta_daily VALUES ('a','2020-01-01',1,9,1.0,1.0,1.0,0)")
    out = _call(client, hub, "get_channel_stats").json()["result"]
    assert out["subscribers"] is None and out["videos"] == 2 and out["views"] == 150
    assert out["daily"] == [{"date": DAY.isoformat(), "views": 150, "watch_time_min": 40.0, "subscribers_gained": 4}]
    pub_settings.save({"buddy_stats_days": 1})
    assert _call(client, hub, "get_channel_stats").json()["result"]["daily"] == []


def test_channel_stats_without_data_and_without_watch_time(client, hub):
    out = _call(client, hub, "get_channel_stats").json()["result"]
    assert out["views"] is None and out["videos"] is None and out["daily"] == []
    with db.connect() as con:
        db.upsert_video(con, "a", ours=1, kind="short", job_id="x")
        for day, views in (((DAY - timedelta(days=1)).isoformat(), 10), (DAY.isoformat(), 25)):
            db.upsert_snapshot(con, "a", day, views, None, None)
    daily = _call(client, hub, "get_channel_stats").json()["result"]["daily"]
    assert daily == [{"date": DAY.isoformat(), "views": 15, "watch_time_min": None, "subscribers_gained": None}]


def test_meetings_topics_speakers_ids_and_the_never_post_filter(client, hub):
    job = _job("pub-1", zoom_meeting={"duration_min": 45})
    _shorts_on_channel(job)
    d = get_settings().jobs_dir / "pub-1"
    (d / "transcript.json").write_text(json.dumps([
        {"word": "hi", "start": 0, "end": 1, "speaker": "Alex"}, {"word": "yo", "start": 1, "end": 2, "speaker": "Sam"},
        {"word": "ok", "start": 2, "end": 3, "speaker": "Alex"}, {"word": "x", "start": 3, "end": 4, "speaker": "SPEAKER"}]))
    _job("pub-ops", title="Operations team meeting")
    _job("pub-bad", status=JobStatus.FAILED)
    got = _call(client, hub, "list_meetings").json()["result"]["meetings"]
    assert [m["job_id"] for m in got] == ["pub-1"]
    m = got[0]
    assert m["speakers"] == [] and m["speaker_count"] == 2 and m["duration_s"] == 2700.0
    assert m["topics"] == ["The plan", "Questions"]  # the "Highlights" opener is not a topic
    assert m["reel_ids"] == ["pub-1:short_01", "pub-1:short_02", "pub-1:short_03"]
    assert m["video_ids"] == ["vfull", "vs1"] and m["date"] == "2026-10-05"
    pub_settings.save({"buddy_meeting_topics": 1})
    assert _call(client, hub, "list_meetings").json()["result"]["meetings"][0]["topics"] == ["The plan"]
    assert _call(client, hub, "list_meetings", {"since": "2026-11-01"}).json()["result"]["meetings"] == []
    assert _call(client, hub, "list_meetings", {"limit": 201}).status_code == 400


# ---- notes ----

def _note(client, hub, **kw):
    body = {"scope": "general", "text": "Focus on pricing.", "days": 7, "source": "growth", **kw}
    return _call(client, hub, "add_ai_note", body)


def test_a_note_keeps_its_source_and_expiry_and_is_listed(client, hub):
    out = _note(client, hub).json()["result"]
    exp = datetime.fromisoformat(out["expires_at"].replace("Z", "+00:00"))  # noqa: FURB162
    assert timedelta(days=6, hours=23) < exp - datetime.now(UTC) < timedelta(days=7, hours=1)
    got = _call(client, hub, "list_ai_notes").json()["result"]["notes"]
    assert got == [{"note_id": out["note_id"], "scope": "general", "team": None, "text": "Focus on pricing.",
                    "expires_at": out["expires_at"], "source": "growth", "note_key": None}]
    combined = notes_store.for_meeting("Anything")  # the AI sees it, labelled with who left it
    assert "General (from growth): Focus on pricing." in combined


def test_the_source_defaults_to_the_caller_and_expired_notes_go(client, hub):
    _note(client, hub, source=None)  # token subject is buddy:social
    assert _call(client, hub, "list_ai_notes").json()["result"]["notes"][0]["source"] == "social"
    later = datetime.now(UTC) + timedelta(days=8)
    assert notes_store.buddy_list(later) == []
    assert notes_store.for_meeting("x") != ""


def test_a_team_note_only_reaches_that_team(client, hub):
    from publish import series
    row = series.set_row("gadget lab", label="Gadget Lab", tier="public")
    out = _note(client, hub, scope="team", team=row.label, text="Keep it short.")
    assert out.status_code == 200
    assert "Keep it short." in notes_store.for_meeting("Gadget Lab Meeting")
    assert "Keep it short." not in notes_store.for_meeting("Something Else Entirely")
    assert _call(client, hub, "list_ai_notes").json()["result"]["notes"][0]["team"] == row.label


def test_note_validation(client, hub):
    for bad in ({"scope": "meeting"}, {"text": ""}, {"text": "x" * 1501}, {"days": 0}, {"days": 101},
                {"days": "7"}, {"scope": "team"}, {"scope": "team", "team": "No Such Team 9"},
                {"source": 5}):
        assert _note(client, hub, **bad).status_code == 400, bad
    assert _call(client, hub, "list_ai_notes").json()["result"]["notes"] == []


def test_the_accept_switch_refuses_notes(client, hub):
    pub_settings.save({"buddy_accept_notes": False})
    r = _note(client, hub)
    assert r.status_code == 403 and r.json()["error_code"] == "ACCESS_DENIED"
    assert _call(client, hub, "list_ai_notes").json()["result"]["notes"] == []
    pub_settings.save({"buddy_accept_notes": True})
    assert _note(client, hub).status_code == 200


def test_the_note_cap_drops_the_oldest(client, hub):
    pub_settings.save({"buddy_notes_max": 2})
    for i in range(3):
        _note(client, hub, text=f"n{i}")
    assert [n["text"] for n in _call(client, hub, "list_ai_notes").json()["result"]["notes"]] == ["n1", "n2"]


def test_the_notes_panel_endpoint_lists_them(client, hub):
    _note(client, hub)
    assert client.get("/ai-notes").json()["buddy_notes"][0]["source"] == "growth"


def test_the_new_tools_need_their_scope(client, hub):
    r = client.post("/buddy/tools/add_ai_note", json={"input": {}}, headers=hub.auth(tool="list_reels"))
    assert r.status_code == 403


def test_the_accept_switch_off_stops_stored_notes_steering_edits(client, hub):
    _note(client, hub, text="Keep it short.")
    assert "Keep it short." in notes_store.for_meeting("Anything")
    pub_settings.save({"buddy_accept_notes": False})
    assert "Keep it short." not in notes_store.for_meeting("Anything")
    pub_settings.save({"buddy_accept_notes": True})
    assert "Keep it short." in notes_store.for_meeting("Anything")


def test_the_owner_can_delete_a_buddy_note(client, hub):
    _note(client, hub, text="Keep it short.")
    note_id = notes_store.buddy_list()[0]["note_id"]
    r = client.delete(f"/ai-notes/buddy/{note_id}")
    assert r.status_code == 200 and r.json()["buddy_notes"] == []
    assert "Keep it short." not in notes_store.for_meeting("Anything")
    assert client.delete(f"/ai-notes/buddy/{note_id}").status_code == 404
