"""What must not be on the channel is made private again (publish/pullback.py),
whatever the other settings say, and what could not be done stays an open problem."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from autopilot import never_post
from autopilot.store import Meeting
from autopilot.store import store as autopilot_store
from buddy import console
from core.config import get_settings
from ledger import files, uploads
from ledger.uploads import get_ledger
from publish import channel_check, optional, pullback, quota, repack, schedule, series
from publish import settings as pub_settings
from publish import youtube as yt
from tests.never_post_list import list_only
from tests.test_publish import _finished_job

NOW = datetime.now(UTC)
WANTED_ID = "81234567890"


@pytest.fixture(autouse=True)
def _fresh_store():
    autopilot_store._state = None
    yield
    autopilot_store._state = None


@pytest.fixture
def channel(monkeypatch):
    """A connected channel that may be edited; the videos made private are recorded."""
    monkeypatch.setattr(yt, "granted_scopes", lambda: {yt.BASE_SCOPES[0], yt.FEATURE_SCOPES["edit"]})
    made = []
    monkeypatch.setattr(pullback, "_make_private", lambda vid: made.append(vid) or True)
    return made


def _post(uuid, topic="Gadget Lab Meeting", meeting_id=None, *, title="", video_id=None, kind="full"):
    """A video of a Zoom meeting on the channel."""
    item = uploads.Item(f"zoom:{uuid}|{kind}", f"zoom:{uuid}", kind, f"job-{uuid}", title or topic, topic=topic,
                        meeting_id=meeting_id)
    get_ledger().begin(item, title="Moving the store to Redis", privacy="public", by="autopilot")
    get_ledger().published(item.key, video_id or f"vid-{uuid}")
    get_ledger().end(item.key)
    return item.key


def _again():
    """The server restarted: everything is read from the files."""
    uploads._registry.clear()
    autopilot_store._state = None


def test_it_works_with_spread_videos_out_off_and_with_no_job_folder(channel):
    """Two sessions of one Zoom meeting, both renamed since; the ID is listed later."""
    pub_settings.save({"scheduled": False})
    _post("m1", "Monday catch-up", WANTED_ID)
    _post("m2", "Tuesday catch-up", WANTED_ID)
    _post("ok", "Gadget Lab Meeting", "99999999999")
    assert not (get_settings().jobs_dir / "job-m1").exists()
    assert pullback.run(NOW)["made_private"] == 0
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    _again()
    assert pullback.run(NOW) == {"made_private": 2, "open": 0}
    assert sorted(channel) == ["vid-m1", "vid-m2"]


def test_the_posted_list_keeps_what_zoom_called_the_meeting_and_its_id():
    job = _finished_job()
    job.zoom_meeting_uuid, job.zoom_meeting = "m1", {"topic": "Gadget Lab Meeting", "meeting_id": 81234567890}
    item = uploads.full_item(job)
    get_ledger().begin(item, title="x", privacy="public", by="autopilot")
    get_ledger().published(item.key, "vid-1")
    [line] = files.read_jsonl(files.state_dir() / "posted.jsonl")
    assert line["topic"] == "Gadget Lab Meeting" and line["meeting_id"] == WANTED_ID
    for lost in ("posted.jsonl", "uploads.jsonl"):  # from either file alone
        _again()
        kept = [(folder / lost, (folder / lost).read_bytes()) for folder in (files.state_dir(), files.backup_dir())]
        for path, _ in kept:
            path.unlink()
        assert get_ledger().get(item.key).meeting_id == WANTED_ID
        for path, data in kept:
            path.write_bytes(data)


def test_a_line_posted_before_the_id_was_kept_is_matched_through_the_autopilots_record(channel):
    item = uploads.Item("zoom:m1|full", "zoom:m1", "full", "job-m1", "Monday catch-up")  # no topic, no ID
    get_ledger().begin(item, title="x", privacy="public", by="autopilot")
    get_ledger().published(item.key, "vid-m1")
    long_ago = (NOW - timedelta(days=61)).isoformat()
    with autopilot_store.editing() as state:
        state.meetings["m1"] = Meeting(uuid="m1", topic="Monday catch-up", meeting_id=WANTED_ID, state="posted",
                                       updated_at=long_ago)
    autopilot_store.archive_finished(NOW, 60)  # also once it left the list
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    assert pullback.run(NOW)["made_private"] == 1 and channel == ["vid-m1"]


def test_a_team_set_to_never_is_taken_back_its_shorts_too(channel):
    _post("m1", "Gadget Lab Meeting")
    _post("m1", "Gadget Lab Meeting", kind="short", video_id="vid-short")
    _post("m2", "Widget Crew Meeting")
    series.set_row("gadget lab", tier="never")
    assert pullback.run(NOW)["made_private"] == 2
    assert sorted(channel) == ["vid-m1", "vid-short"]


def test_it_uses_the_quota_kept_in_reserve(channel):
    list_only(["gadget"])
    quota.spend(pub_settings.current().quota_daily_units - 100, "uploads")
    assert not quota.may_spend(pullback.UNITS)  # the extras have to wait
    _post("m1")
    assert pullback.run(NOW)["made_private"] == 1 and channel == ["vid-m1"]


@pytest.mark.parametrize("scopes, words", [
    (set(), "No YouTube channel is connected"),
    ({yt.BASE_SCOPES[0]}, "Reconnect YouTube"),
])
def test_what_cannot_be_done_stays_an_open_problem_until_it_can(channel, monkeypatch, scopes, words):
    real = yt.granted_scopes
    list_only(["gadget"])
    _post("m1")
    monkeypatch.setattr(yt, "granted_scopes", lambda: scopes)
    assert pullback.run(NOW) == {"made_private": 0, "open": 1} and channel == []
    _again()
    [problem] = TestClient(api_main.app).get("/autopilot").json()["problems"]
    assert words in problem["text"] and "gadget" in problem["text"] and problem["url"] == "https://youtu.be/vid-m1"
    written = (files.state_dir() / pullback.FILE).stat().st_mtime_ns
    pullback.run(NOW + timedelta(minutes=5))
    assert (files.state_dir() / pullback.FILE).stat().st_mtime_ns == written  # nothing new: nothing written
    monkeypatch.setattr(yt, "granted_scopes", real)
    assert pullback.run(NOW + timedelta(days=40)) == {"made_private": 1, "open": 0}  # however long it took
    assert TestClient(api_main.app).get("/autopilot").json()["problems"] == []


def test_a_refusal_is_tried_again_less_and_less_often(channel, monkeypatch):
    list_only(["gadget"])
    _post("m1")
    calls = []

    def refuse(vid):
        calls.append(vid)
        raise RuntimeError("the call broke")

    monkeypatch.setattr(pullback, "_make_private", refuse)
    for minutes in range(0, 24 * 60, 5):
        pullback.run(NOW + timedelta(minutes=minutes))
    assert 20 < len(calls) < 35  # about once an hour, not 288 times a day
    [problem] = pullback.open_problems()
    assert "the call broke" in problem["reason"] and problem["since"] == NOW.isoformat(timespec="seconds")


def test_a_quota_stop_ends_the_pass_and_keeps_every_video_as_a_problem(channel, monkeypatch):
    list_only(["gadget"])
    _post("m1")
    _post("m2")
    calls = []

    def stop(feature, units, fn, **kwargs):
        calls.append(kwargs)
        return optional.Outcome(optional.STOP_ALL, reason="YouTube's daily quota is used up")

    monkeypatch.setattr(optional, "call", stop)
    assert pullback.run(NOW) == {"made_private": 0, "open": 2}
    assert calls == [{"essential": True}]


def test_a_video_that_is_gone_is_no_problem(channel, monkeypatch):
    list_only(["gadget"])
    _post("m1")
    monkeypatch.setattr(optional, "call", _gone)
    assert pullback.run(NOW + timedelta(hours=25)) == {"made_private": 0, "open": 0}  # a day after it went up


def test_taken_off_the_list_it_is_no_problem_and_back_on_it_is_taken_back_again(channel):
    list_only(["gadget"])
    _post("m1")
    pullback.run(NOW)
    pullback.run(NOW)
    assert channel == ["vid-m1"]
    list_only(["board"])
    assert pullback.run(NOW) == {"made_private": 0, "open": 0}
    list_only(["gadget"])
    pullback.run(NOW)
    assert channel == ["vid-m1", "vid-m1"]


def test_the_channel_check_settles_what_a_person_made_private(channel, monkeypatch):
    list_only(["gadget"])
    for uuid in ("m1", "m2", "m3", "m4"):
        _post(uuid)
    monkeypatch.setattr(yt, "granted_scopes", set)
    assert pullback.run(NOW)["open"] == 4
    row = {"title": "x", "published_at": None, "duration": 60}
    videos = [{"id": "vid-m1", "privacy": "private", "publish_at": None, **row},
              {"id": "vid-m2", "privacy": "public", "publish_at": None, **row},
              {"id": "vid-m3", "privacy": "private", "publish_at": "2027-01-01T10:00:00Z", **row}]
    monkeypatch.setattr(channel_check, "_videos", lambda service: (videos, False))
    channel_check.check_channel(object())
    assert {p["video_id"] for p in pullback.open_problems()} == {"vid-m2", "vid-m3"}  # m4 was deleted


def test_a_video_listed_while_a_new_time_is_being_set_does_not_get_it(channel, monkeypatch):
    at = NOW + timedelta(days=2)
    key = _post("m1")
    get_ledger().rescheduled(key, schedule.rfc3339(at))
    schedule.keep(schedule.Booking(key, "full", "zoom:m1", at, False, NOW, "Gadget"), now=NOW)
    told = []
    monkeypatch.setattr(repack, "youtube_set", lambda vid, when: told.append(vid) or True)
    real = schedule.hold_earlier

    def listed_meanwhile(*args, **kwargs):
        swap = real(*args, **kwargs)
        list_only(["gadget"])
        return swap

    monkeypatch.setattr(schedule, "hold_earlier", listed_meanwhile)
    assert repack.pull_forward(NOW)["moved"] == 0 and told == []


def test_the_servers_loop_runs_it_even_when_everything_else_fails(monkeypatch):
    ran = []
    monkeypatch.setattr(api_main, "_pull_back", lambda: ran.append(1))
    monkeypatch.setattr(api_main, "sweep_old_jobs", lambda: 1 / 0)
    monkeypatch.setattr(api_main, "free_space_if_low", lambda: None)
    monkeypatch.setattr(api_main.archive_upkeep, "start", lambda: None)
    for name in ("_run_follow_ups", "_pull_forward", "_daily_channel_check", "_daily_views_pull"):
        monkeypatch.setattr(api_main, name, lambda: None)

    class Stop:
        rounds = iter([False, False, True])

        def wait(self, seconds):
            assert seconds == 300
            return next(self.rounds)

    monkeypatch.setattr(api_main, "_sweep_stop", Stop())
    api_main._sweep_loop()
    assert ran == [1, 1]


def test_a_damaged_record_starts_afresh(channel):
    list_only(["gadget"])
    _post("m1")
    files.write_json(files.state_dir() / pullback.FILE, {"open": ["odd"], "done": 3})
    assert pullback.run(NOW)["made_private"] == 1


# ------------------------------------------------------------------ a lost team list


def _lose_the_team_list():
    for folder in (files.state_dir(), files.backup_dir()):
        (folder / series.FILE).unlink(missing_ok=True)
    _again()


def test_a_never_team_stays_undecided_however_long_ago_its_videos_were_taken_back(channel):
    _post("m1", "Gadget Lab Meeting")
    series.set_row("gadget lab", tier="never")
    assert pullback.run(NOW)["made_private"] == 1
    assert pullback.run(NOW + timedelta(days=35)) == {"made_private": 0, "open": 0}
    assert pullback.taken_back() == {"vid-m1"}
    _lose_the_team_list()
    assert series.tier_of("Gadget Lab Meeting") == "unknown"


def test_a_never_team_whose_videos_were_already_old_is_not_public_after_a_loss(channel):
    _post("m1", "Gadget Lab Meeting")
    series.set_row("gadget lab", tier="never")
    pullback.run(NOW + timedelta(days=35))  # too old to be changed by the app
    assert channel == []
    files.write_json(files.state_dir() / pullback.FILE, {})  # even with nothing on record about the video
    _lose_the_team_list()
    assert series.tier_of("Gadget Lab Meeting") == "unknown"
    assert series.lookup("Gadget Lab Meeting").label  # on the page, waiting for a decision


def test_a_video_of_a_never_team_is_still_taken_back_when_the_list_is_lost_first(channel, monkeypatch):
    real = yt.granted_scopes
    _post("m1", "Gadget Lab Meeting")
    series.set_row("gadget lab", tier="never")
    monkeypatch.setattr(yt, "granted_scopes", set)
    assert pullback.run(NOW)["open"] == 1
    _lose_the_team_list()
    monkeypatch.setattr(yt, "granted_scopes", real)
    assert pullback.run(NOW + timedelta(minutes=5)) == {"made_private": 1, "open": 0}
    series.set_row("gadget lab", tier="public")  # the owner's new decision ends it
    assert pullback.run(NOW + timedelta(minutes=10)) == {"made_private": 0, "open": 0}
    _lose_the_team_list()
    assert series.tier_of("Gadget Lab Meeting") == "public"


def test_a_team_list_from_before_the_record_is_remembered_by_the_pass(channel):
    series.set_row("gadget lab", tier="never")
    (files.state_dir() / series.NEVER_FILE).unlink()
    (files.backup_dir() / series.NEVER_FILE).unlink(missing_ok=True)
    pullback.run(NOW)
    _lose_the_team_list()
    assert series.tier_of("Gadget Lab Meeting") == "unknown" and series.lookup("Gadget Lab Meeting") is not None


# ------------------------------------------------------------------ a video YouTube does not show yet


@pytest.fixture
def youtube_videos(monkeypatch):
    """A connected channel behind the real make_private: id -> status, as videos.list gives it."""
    from publish import youtube_extra

    monkeypatch.setattr(yt, "granted_scopes", lambda: {yt.BASE_SCOPES[0], yt.FEATURE_SCOPES["edit"]})
    videos = {}

    class Videos:
        def list(self, part, id):
            found = [{"status": videos[id]}] if id in videos else []
            return SimpleNamespace(execute=lambda: {"items": found})

        def update(self, part, body):
            return SimpleNamespace(execute=lambda: videos[body["id"]].update(body["status"]))

    monkeypatch.setattr(youtube_extra, "_service", lambda: SimpleNamespace(videos=Videos))
    return videos


def _gone(*args, **kwargs):
    return optional.Outcome(optional.SKIPPED, reason=optional.GONE)


@pytest.mark.parametrize("answer", ["nothing", "not found"])
def test_a_video_youtube_does_not_show_yet_is_looked_at_again(youtube_videos, monkeypatch, answer):
    list_only(["gadget"])
    _post("m1")
    real = optional.call
    if answer == "not found":
        monkeypatch.setattr(optional, "call", _gone)
    assert pullback.run(NOW) == {"made_private": 0, "open": 1}
    [problem] = pullback.open_problems()
    assert "does not show this video" in problem["reason"]
    monkeypatch.setattr(optional, "call", real)
    youtube_videos["vid-m1"] = {"privacyStatus": "public"}
    assert pullback.run(NOW + timedelta(minutes=10)) == {"made_private": 1, "open": 0}
    assert youtube_videos["vid-m1"]["privacyStatus"] == "private"


def test_a_video_not_shown_a_day_after_it_went_up_is_gone(youtube_videos):
    list_only(["gadget"])
    _post("m1")
    assert pullback.run(NOW)["open"] == 1
    assert pullback.run(NOW + timedelta(hours=25)) == {"made_private": 0, "open": 0}
    assert pullback.taken_back() == {"vid-m1"}


def test_a_channel_scan_that_does_not_list_a_new_video_yet_settles_nothing(youtube_videos):
    list_only(["gadget"])
    _post("m1")
    pullback.run(NOW)
    pullback.seen_on_channel(set(), set())
    assert [p["video_id"] for p in pullback.open_problems()] == ["vid-m1"]


# ------------------------------------------------------------------ how far back


def test_an_older_video_is_shown_to_the_owner_and_taken_down_once_the_limit_allows(channel):
    list_only(["gadget"])
    _post("m1")
    later = NOW + timedelta(days=31)
    assert pullback.run(later) == {"made_private": 0, "open": 1} and channel == []
    [problem] = TestClient(api_main.app).get("/autopilot").json()["problems"]
    assert "30 days" in problem["text"] and "YouTube Studio" in problem["text"] and problem["url"]
    written = (files.state_dir() / pullback.FILE).stat().st_mtime_ns
    pullback.run(later + timedelta(minutes=5))
    assert (files.state_dir() / pullback.FILE).stat().st_mtime_ns == written and channel == []
    pub_settings.save({"pull_back_days": 60})
    assert pullback.run(later + timedelta(minutes=10)) == {"made_private": 1, "open": 0}
    assert channel == ["vid-m1"]


def test_with_no_limit_a_video_of_any_age_is_taken_down(channel):
    pub_settings.save({"pull_back_days": 0})
    list_only(["gadget"])
    _post("m1")
    assert pullback.run(NOW + timedelta(days=900))["made_private"] == 1
    assert TestClient(api_main.app).get("/autopilot").json()["pull_back_days"] == 0


# ------------------------------------------------------------------ what the page shows


def test_the_videos_the_app_made_private_stay_listed_for_the_owner(channel):
    _post("m1", "Gadget Lab Meeting")
    series.set_row("gadget lab", tier="never")
    pullback.run(NOW)
    series.set_row("gadget lab", tier="public")  # the video stays private
    pullback.run(NOW + timedelta(minutes=5))
    [video] = TestClient(api_main.app).get("/autopilot").json()["taken_down"]
    assert video["title"] == "Moving the store to Redis" and video["url"] == "https://youtu.be/vid-m1"
    assert "never" in video["why"] and video["at"]


# ------------------------------------------------------------------ cut-off uploads


def _cut_off(uuid="m1", topic="Monday catch-up"):
    """The connection went away while YouTube answered the last piece."""
    item = uploads.Item(f"zoom:{uuid}|full", f"zoom:{uuid}", "full", f"job-{uuid}", topic, topic=topic, meeting_id=WANTED_ID)
    get_ledger().begin(item, title="Moving the store to Redis", privacy="public", by="autopilot")
    get_ledger().session_started(item.key, "https://upload.example/link-1")
    get_ledger().stopped(item.key, "network trouble")
    get_ledger().end(item.key)
    return item.key


@pytest.fixture
def link(monkeypatch):
    """What YouTube says about the upload link, and what was asked."""
    said = SimpleNamespace(status=("gone", None), found=None, asked=[], closed=[], searched=[])

    def status(uri, size):
        said.asked.append((uri, size))
        if isinstance(said.status, Exception):
            raise said.status
        return said.status
    monkeypatch.setattr(yt, "session_status", status)
    monkeypatch.setattr(yt, "find_by_marker", lambda marker: said.searched.append(marker) or said.found)
    monkeypatch.setattr(yt, "close_session", said.closed.append)
    return said


def test_a_cut_off_upload_that_had_arrived_is_made_private(channel, link):
    key = _cut_off()
    link.status = ("done", "vid-late")
    assert pullback.run(NOW) == {"made_private": 0, "open": 0}
    assert link.asked == [] and get_ledger().get(key).state == "interrupted"  # the next try of its meeting finishes it
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    assert pullback.run(NOW) == {"made_private": 1, "open": 0}
    assert channel == ["vid-late"] and link.asked == [("https://upload.example/link-1", "*")]
    assert get_ledger().get(key).video_id == "vid-late"
    _again()
    assert pullback.run(NOW + timedelta(hours=1)) == {"made_private": 0, "open": 0} and len(link.asked) == 1


def test_a_cut_off_upload_that_is_partly_there_can_never_finish(channel, link):
    key = _cut_off()
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    link.status = ("partial", 5000)
    assert pullback.run(NOW) == {"made_private": 0, "open": 0}
    assert link.closed == ["https://upload.example/link-1"] and get_ledger().needing_check() == []
    _again()
    assert get_ledger().get(key).error == pullback.CLOSED and get_ledger().get(key).session_uri is None


def test_a_cut_off_upload_nobody_can_find_stays_an_open_problem(channel, link):
    _cut_off()
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    link.status = ConnectionResetError("no line")
    assert pullback.run(NOW)["open"] == 1
    link.status = ("gone", None)
    assert pullback.run(NOW + timedelta(minutes=1))["open"] == 1 and len(link.asked) == 1  # not every pass
    assert pullback.run(NOW + timedelta(minutes=6))["open"] == 1 and len(link.searched) == 1
    [problem] = pullback.open_problems()
    assert problem["video_id"] is None and problem["reason"] == pullback.CUT_OFF
    [shown] = TestClient(api_main.app).get("/autopilot").json()["problems"]
    assert shown["kind"] == "must_be_private" and "YouTube Studio" in shown["text"]
    [waits] = [i for i in console.inbox() if i["kind"] == "pull_back_failed"]
    assert "cut-off upload" in waits["title"] and "Monday catch-up" not in str(waits)
    link.found = "vid-late"  # YouTube was only slow to show it
    assert pullback.run(NOW + timedelta(hours=2)) == {"made_private": 1, "open": 0}
    assert channel == ["vid-late"] and pullback.open_problems() == []


def test_a_meeting_that_is_allowed_again_is_no_open_problem(channel, link):
    _cut_off()
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    assert pullback.run(NOW)["open"] == 1
    never_post.set_entries([*never_post.DEFAULT_ENTRIES])
    assert pullback.run(NOW + timedelta(minutes=1)) == {"made_private": 0, "open": 0}


def test_a_person_who_settles_it_first_is_not_written_over(channel, link, monkeypatch):
    key = _cut_off()
    [upload] = get_ledger().needing_check()
    get_ledger().resolve(key, on_youtube=True, url="https://youtu.be/abcdefghijk")
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    assert pullback._settle(upload) is True and link.asked == []
    assert get_ledger().get(key).video_id == "abcdefghijk" and len(get_ledger().posted()) == 1


def test_nobody_starts_or_settles_it_while_youtube_is_asked(channel, link, monkeypatch):
    key = _cut_off()
    never_post.set_entries([*never_post.DEFAULT_ENTRIES, WANTED_ID])
    refused = []

    def close(uri):
        for act in (lambda: get_ledger().resolve(key, on_youtube=True, url="https://youtu.be/abcdefghijk"), lambda: _cut_off()):
            try:
                act()
            except uploads.InFlight:
                refused.append(uri)
    monkeypatch.setattr(yt, "close_session", close)
    link.status = ("partial", 5000)
    assert pullback.run(NOW)["open"] == 0
    assert len(refused) == 2 and not get_ledger().busy() and get_ledger().get(key).error == pullback.CLOSED


def test_an_upload_that_is_allowed_again_keeps_its_link(channel, link):
    _cut_off()
    [upload] = get_ledger().needing_check()
    assert pullback._settle(upload) is True and link.asked == link.closed == [] and not get_ledger().busy()
