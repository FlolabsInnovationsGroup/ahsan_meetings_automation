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

YTA = "video_id, day, engaged_views, views, minutes_watched, avg_view_duration_s, avg_view_pct, subs_gained"
DAY = (datetime.now(UTC) - timedelta(days=3)).date()


def _seed(video_id, job_id, kind="short", *, views=100, days_ago=3, **extra):
    posted = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat(timespec="seconds")
    with db.connect() as con:
        db.upsert_video(con, video_id, ours=1, kind=kind, job_id=job_id, title=f"T {video_id}",
                        published_at=posted, duration_s=40.0, **extra)
        db.upsert_snapshot(con, video_id, DAY.isoformat(), views, 5, 1)
        con.execute(f"INSERT OR REPLACE INTO yta_daily ({YTA}) VALUES (?,?,?,?,?,?,?,?)",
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
        con.execute(f"INSERT INTO yta_daily ({YTA}) VALUES ('a','2020-01-01',1,9,1.0,1.0,1.0,0)")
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


# ---- a call that arrives twice, notes with a key, taking a note back ----

def test_the_same_call_sent_twice_is_done_once(client, hub):
    body = {"scope": "general", "text": "Focus on pricing.", "days": 7}
    first = _call(client, hub, "add_ai_note", body, request_id="r-1")
    again = _call(client, hub, "add_ai_note", body, request_id="r-1")
    assert again.status_code == 200 and again.json() == first.json()
    assert len(notes_store.buddy_list()) == 1
    other = _call(client, hub, "add_ai_note", {**body, "text": "Focus on people."}, request_id="r-1")
    assert other.status_code == 409 and other.json()["error_code"] == "CONFLICT"
    assert _call(client, hub, "add_ai_note", body, request_id="r-1", sub="buddy:growth").status_code == 200  # another caller
    assert _call(client, hub, "add_ai_note", body, request_id="r-2").status_code == 200
    assert len(notes_store.buddy_list()) == 3
    note_id = first.json()["result"]["note_id"]
    for _ in range(2):  # the repeat says what the first call did, not "there is no such note"
        assert _call(client, hub, "remove_ai_note", {"note_id": note_id}, request_id="r-3").json()["result"]["removed"] is True


def test_a_call_that_failed_may_be_sent_again_and_an_old_answer_is_forgotten(client, hub, monkeypatch):
    from buddy import repeats
    body = {"scope": "general", "text": "Focus on pricing.", "days": 7}
    pub_settings.save({"buddy_accept_notes": False})
    assert _call(client, hub, "add_ai_note", body, request_id="r-1").status_code == 403
    pub_settings.save({"buddy_accept_notes": True})
    assert _call(client, hub, "add_ai_note", body, request_id="r-1").status_code == 200
    monkeypatch.setattr(repeats, "KEPT", timedelta(0))
    assert _call(client, hub, "add_ai_note", {**body, "days": 8}, request_id="r-1").status_code == 200


def test_a_note_with_the_same_key_is_replaced(client, hub):
    def note(text, sub="buddy:growth", key="weekly-focus"):
        return _call(client, hub, "add_ai_note", {"scope": "general", "text": text, "days": 7, "note_key": key},
                     sub=sub).json()["result"]
    first, second = note("One."), note("Two.")
    assert first["replaced"] is False and second["replaced"] is True and second["note_id"] == first["note_id"]
    assert note("Mine.", sub="buddy:social")["replaced"] is False  # another caller's key is another note
    assert note("Three.", key="other")["replaced"] is False
    got = _call(client, hub, "list_ai_notes").json()["result"]["notes"]
    assert [(n["text"], n["note_key"], n["source"]) for n in got] == [
        ("Two.", "weekly-focus", "growth"), ("Mine.", "weekly-focus", "social"), ("Three.", "other", "growth")]
    assert _note(client, hub, note_key="x" * 65).status_code == 400
    assert _note(client, hub, source="x" * 65).status_code == 400


def test_a_buddy_takes_back_only_its_own_notes(client, hub):
    out = _call(client, hub, "add_ai_note", {"scope": "general", "text": "One.", "days": 7, "source": "social"},
                sub="buddy:growth").json()["result"]  # the source is free text; the token says who it was

    def remove(sub):
        return _call(client, hub, "remove_ai_note", {"note_id": out["note_id"]}, sub=sub).json()["result"]["removed"]
    assert remove("buddy:social") is False and len(notes_store.buddy_list()) == 1
    pub_settings.save({"buddy_accept_notes": False})  # taking one back is always allowed
    assert remove("buddy:growth") is True and notes_store.buddy_list() == []
    assert remove("buddy:growth") is False
    assert _call(client, hub, "remove_ai_note", {}).status_code == 400


# ---- the numbers and notes that travel with a video ----

def test_a_video_tells_how_it_was_made(client, hub):
    job = _job("pub-1")
    _shorts_on_channel(job)
    folder = get_settings().jobs_dir / "pub-1"
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["shorts"][0].update(style="reel", layout="reel", own_score=8.4, on_camera=0.75, screen_hook_shown="Made up hook")
    (folder / "manifest.json").write_text(json.dumps(manifest))
    _seed("vs1", "pub-1", title_style="topic_first", thumb_arm="B", privacy="public")
    (video,) = _call(client, hub, "list_video_stats").json()["result"]["videos"]
    assert {k: video[k] for k in ("hook", "title_style", "short_style", "layout", "thumb_arm", "own_score",
                                  "on_camera_share", "engaged_views", "public", "quality_state", "experiment_id", "arm")} == {
        "hook": "Made up hook", "title_style": "topic_first", "short_style": "reel", "layout": "reel", "thumb_arm": "B",
        "own_score": 8.4, "on_camera_share": 0.75, "engaged_views": 100, "public": True, "quality_state": "unchecked",
        "experiment_id": None, "arm": None}
    assert video["source_at"] == video["updated_at"]
    (reel,) = [r for r in _call(client, hub, "list_reels").json()["result"]["reels"] if r["reel_id"] == "pub-1:short_01"]
    assert reel["own_score"] == 8.4 and reel["style"] == "reel" and reel["hook"] == "Made up hook"
    with db.connect() as con:  # YouTube would not say which views were engaged: plain views are no stand-in
        con.execute("INSERT INTO meta (key, value) VALUES ('yta_plain_views', '1')")
    assert _call(client, hub, "list_video_stats").json()["result"]["videos"][0]["engaged_views"] is None


def test_video_stats_changed_since_and_pages(client, hub):
    _job("pub-1")
    for n in range(5):
        _seed(f"v{n}", "pub-1", days_ago=n + 1)
    first = _call(client, hub, "list_video_stats", {"limit": 3}).json()["result"]
    rest = _call(client, hub, "list_video_stats", {"limit": 3, "cursor": first["next_cursor"]}).json()["result"]
    assert [v["video_id"] for v in first["videos"] + rest["videos"]] == ["v0", "v1", "v2", "v3", "v4"]
    assert rest["next_cursor"] is None
    read = (datetime.now(UTC) - timedelta(days=2)).isoformat(timespec="seconds")
    with db.connect() as con:
        con.execute("UPDATE snapshots SET at=? WHERE video_id != 'v3'", (read,))
    since = (datetime.now(UTC) - timedelta(days=1)).isoformat()
    changed = _call(client, hub, "list_video_stats", {"changed_since": since}).json()["result"]["videos"]
    assert [v["video_id"] for v in changed] == ["v3"]


def test_channel_stats_have_the_subscribers_and_how_fresh_they_are(client, hub):
    from analytics import pull
    from tests.test_views_pull import FakeService
    empty = _call(client, hub, "get_channel_stats").json()["result"]
    assert empty["subscribers"] is None and empty["last_ok_at"] is None and empty["connected_since"] is None
    assert empty["derived_numbers_allowed"] is False

    about = {"subscriberCount": "120", "hiddenSubscriberCount": False}

    class Service(FakeService):
        def _channels_list(self, part, mine):
            if part != "statistics":
                return super()._channels_list(part, mine)
            from types import SimpleNamespace
            return SimpleNamespace(execute=lambda: {"items": [{"statistics": about}]})
    pull.purge_if_stale(True)
    assert pull.pull_stats(Service())["ok"]
    out = _call(client, hub, "get_channel_stats").json()["result"]
    assert out["subscribers"] == 120 and out["last_ok_at"] and out["connected_since"]
    about["hiddenSubscriberCount"] = True  # the owner hides the number
    pull.pull_stats(Service())
    assert _call(client, hub, "get_channel_stats").json()["result"]["subscribers"] is None
    pub_settings.save({"views_rankings": True})
    assert _call(client, hub, "get_channel_stats").json()["result"]["derived_numbers_allowed"] is True


def test_the_detail_tools_say_that_there_is_nothing_yet_and_why(client, hub):
    job = _job("pub-1")
    _shorts_on_channel(job)
    days = _call(client, hub, "get_video_days", {"video_ids": ["vs1"], "since": "2026-12-01"}).json()["result"]
    detail = _call(client, hub, "get_video_detail", {"video_id": "vs1"}).json()["result"]
    terms = _call(client, hub, "list_search_terms", {"limit": 10, "cursor": ""}).json()["result"]
    assert days["days"] == [] and detail["curve"] is None and terms["terms"] == []
    assert all(answer["unavailable"] for answer in (days, detail, terms))
    assert _call(client, hub, "get_video_detail", {"video_id": "nobody's"}).status_code == 404
    for tool, bad in (("get_video_days", {}), ("get_video_days", {"video_ids": []}), ("get_video_days", {"video_ids": ["a"] * 51}),
                      ("get_video_days", {"video_ids": ["a"], "since": "yesterday"}), ("list_search_terms", {"limit": 101}),
                      ("get_video_detail", {})):
        assert _call(client, hub, tool, bad).status_code == 400, (tool, bad)


# ---- what YouTube says of one video, and our own edit beside it ----

def _known(video_id, *, days=20):
    """`video_id` is public for so many days, and everything about it was read."""
    from analytics import reach
    now = datetime.now(UTC).isoformat(timespec="seconds")
    points = [[k / 100, 1.0 if k <= 20 else 0.5, 0.6] for k in range(1, 101)]
    with db.connect() as con:
        con.execute("UPDATE videos SET published_at=?, privacy='public', duration_s=40.0 WHERE video_id=?",
                    ((datetime.now(UTC) - timedelta(days=days)).isoformat(), video_id))
        con.execute("INSERT INTO retention (video_id, age_days, points, to_day, at) VALUES (?,7,?,?,?)",
                    (video_id, json.dumps(points), "2026-12-01", now))
        con.executemany("INSERT INTO traffic_daily VALUES (?,?,?,?)", [
            (video_id, "2026-12-01", "SHORTS", 80), (video_id, "2026-12-02", "SHORTS", 10), (video_id, "2026-12-02", "YT_SEARCH", 7)])
        con.executemany("INSERT INTO search_terms VALUES (?,?,?,?,?,?)", [
            (video_id, term, views, "2026-11-10", "2026-12-07", now) for term, views in (("", 0), ("garden robots", 5), ("robot arm", 2))])
        con.executemany("INSERT INTO reach_daily (video_id, day, impressions, ctr) VALUES (?,?,?,?)", [
            (video_id, "2026-12-01", 100, 0.05), (video_id, "2026-12-02", 300, 0.01)])
        con.execute("INSERT OR IGNORE INTO report_files VALUES ('channel_reach_basic_a1', ?, 'f', ?)",
                    ((datetime.now(UTC) - timedelta(days=30)).date().isoformat(), now))
        assert reach.shown(con)


def _with_map(job_id):
    folder = get_settings().jobs_dir / job_id
    manifest = json.loads((folder / "manifest.json").read_text())
    manifest["shorts"][0]["edit_map"] = [
        {"kind": "hook_card", "start_s": 0.0, "end_s": 2.5, "label": "Made up hook"}, {"kind": "body", "start_s": 0.0, "end_s": 36.0, "label": None},
        {"kind": "end_card", "start_s": 36.0, "end_s": 40.0, "label": None}]
    (folder / "manifest.json").write_text(json.dumps(manifest))
    from api.main import job_store
    from archive import keep
    keep.keep(job_store.get(job_id))
    return manifest["shorts"][0]["edit_map"]


def test_the_detail_of_a_video_lays_the_curve_beside_our_edit(client, hub):
    _shorts_on_channel(_job("pub-1"))
    _seed("vs1", "pub-1")
    parts = _with_map("pub-1")
    _known("vs1")
    detail = _call(client, hub, "get_video_detail", {"video_id": "vs1"}).json()["result"]
    assert detail["edit_map"] == parts and len(detail["curve"]) == 100 and detail["curve_age_days"] == 7
    assert detail["curve"][0] == {"at": 0.01, "watch_ratio": 1.0, "relative": 0.6}
    assert detail["marks"] == {"watched_at_3s": 1.0, "watched_at_30s": 0.5, "biggest_loss_at_s": 8.4}
    assert detail["traffic"] == [{"source": "SHORTS", "views": 90}, {"source": "YT_SEARCH", "views": 7}]
    assert detail["search_terms"] == [{"term": "garden robots", "views": 5}, {"term": "robot arm", "views": 2}]
    assert detail["unavailable"] == {}


def test_how_often_a_video_was_shown_and_clicked(client, hub):
    _shorts_on_channel(_job("pub-1"))
    _seed("vs1", "pub-1")
    _known("vs1")
    (video,) = _call(client, hub, "list_video_stats").json()["result"]["videos"]
    assert video["impressions"] == 400 and video["ctr"] == 2.0  # 8 clicks of 400
    with db.connect() as con:  # it was public before YouTube began to count: how often it was shown is not known
        con.execute("UPDATE videos SET published_at='2026-01-01T00:00:00Z'")
    (video,) = _call(client, hub, "list_video_stats").json()["result"]["videos"]
    assert video["impressions"] is None and video["ctr"] == 2.0


def test_the_days_of_a_video(client, hub):
    _shorts_on_channel(_job("pub-1"))
    _job("pub-ops", title="Operations team meeting")
    _seed("vs1", "pub-1")
    _seed("secret", "pub-ops")
    with db.connect() as con:
        con.execute("INSERT INTO yta_daily (video_id, day, views, likes, comments) VALUES ('vs1', '2026-10-01', 4, 2, 1)")
    ask = {"video_ids": ["vs1", "secret", "unknown"]}
    days = _call(client, hub, "get_video_days", ask).json()["result"]["days"]
    assert [(d["video_id"], d["date"]) for d in days] == [("vs1", "2026-10-01"), ("vs1", DAY.isoformat())]
    assert days[0]["likes"] == 2 and days[0]["engaged_views"] is None and days[1]["engaged_views"] == 100 and days[1]["likes"] is None
    later = _call(client, hub, "get_video_days", {**ask, "since": DAY.isoformat()}).json()["result"]["days"]
    assert [d["date"] for d in later] == [DAY.isoformat()]


def test_search_terms_of_private_meetings_stay_here(client, hub):
    job = _job("pub-1")
    _shorts_on_channel(job)
    job.youtube_shorts[2] = YoutubeUpload(status="published", video_id="vs2", url="https://youtu.be/vs2")
    from api.main import job_store
    job_store.update(job)
    ops = _job("pub-ops", title="Operations team meeting")
    ops.youtube_shorts = {1: YoutubeUpload(status="published", video_id="secret", url="https://youtu.be/secret")}
    job_store.update(ops)
    for video, of in (("vs1", "pub-1"), ("vs2", "pub-1"), ("secret", "pub-ops")):
        _seed(video, of)
        _known(video)
    with db.connect() as con:
        con.execute("INSERT INTO search_terms VALUES ('secret', 'operations secret', 99, '2026-11-10', '2026-12-07', '2026-12-08')")
    first = _call(client, hub, "list_search_terms", {"limit": 1}).json()["result"]
    assert first["terms"] == [{"term": "garden robots", "views": 10, "video_ids": ["vs1", "vs2"]}] and first["as_of"]
    rest = _call(client, hub, "list_search_terms", {"limit": 1, "cursor": first["next_cursor"]}).json()["result"]
    assert [t["term"] for t in rest["terms"]] == ["robot arm"] and rest["next_cursor"] is None
    assert _call(client, hub, "list_search_terms", {"since": "2026-12-20"}).json()["result"]["terms"] == []
    assert _call(client, hub, "get_video_detail", {"video_id": "secret"}).status_code == 404


def test_the_manifest_offers_every_tool_of_the_contract(client, hub):
    from buddy.registration import load_manifest
    from buddy.routes import TOOLS
    from tests.contract_check import tools_of
    manifest = load_manifest()
    offered = {t["name"]: t.get("kind") for t in manifest["tools"]}
    assert set(offered) == set(TOOLS)
    assert "chat" in offered and offered.pop("chat") is None  # the platform's own tool, in no interface
    agreed = {name: t["kind"] for i in manifest["provides"] for name, t in tools_of(i).items()}
    assert offered == {name: agreed[name] for name in offered}
    later = {"start_experiment", "stop_experiment", "list_experiments"}
    assert set(agreed) - set(offered) == later
    assert manifest["events"]["publishes"] == ["media.reel.published.v1", "media.reel.withdrawn.v1"]
