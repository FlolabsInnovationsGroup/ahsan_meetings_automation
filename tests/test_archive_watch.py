# ruff: noqa: F811  (the fixtures come from test_buddy)
""""Published" means that YouTube says public, and "withdrawn" is said once. Fake YouTube only."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from api import keys
from api.jobs import job_store
from api.queue import delete_job_files
from archive import db, keep, upkeep, watch
from core.config import get_settings
from decide import privacy
from ledger import files
from ledger.uploads import get_ledger, source_of
from publish import settings as pub_settings
from publish import youtube_extra
from tests.contract_check import check_event
from tests.never_post_list import list_only
from tests.test_buddy import _call, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_publish import FakeYoutube, _connect_fake_channel, _finished_job

PUBLISHED, WITHDRAWN = "media.reel.published.v1", "media.reel.withdrawn.v1"


class Channel:
    """What YouTube says about each video; counts how often it is asked."""

    def __init__(self, monkeypatch):
        self.said: dict[str, str] = {}
        self.asked: list[list[str]] = []
        self.error: Exception | None = None
        monkeypatch.setattr(youtube_extra, "privacy_of", self)

    def __call__(self, ids):
        self.asked.append(list(ids))
        if self.error:
            raise self.error
        return {vid: self.said[vid] for vid in ids if vid in self.said}


@pytest.fixture
def channel(monkeypatch, rt):
    _connect_fake_channel()
    FakeYoutube(monkeypatch)
    return Channel(monkeypatch)


def _publish(job_id="pub-9", shorts=(1,), **body):
    job = _finished_job(job_id)
    r = TestClient(api_main.app).post(f"/jobs/{job.job_id}/publish",
                                      json={"shorts": [{"index": i} for i in shorts], "privacy": "public", **body})
    assert r.status_code == 200
    return job_store.get(job_id)


def _events(rt, kind):
    found = [e["event"] for e in rt.outbox.pending() if e["event"]["type"] == kind]
    for event in found:
        check_event("media.reels.v1", kind, event["data"])
    return [e["data"] for e in found]


def _later(monkeypatch, hours):
    """Time passes: the archive's rounds read the clock through `watch.datetime`."""
    now = datetime.now(UTC) + timedelta(hours=hours)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now
    monkeypatch.setattr(watch, "datetime", Clock)
    return now


def test_a_scheduled_short_is_news_only_when_youtube_says_public(rt, client, hub, channel, monkeypatch):
    job = _publish()
    video, at = job.youtube_shorts[1].video_id, job.youtube_shorts[1].publish_at
    assert at  # the release plan gave it a time to go public
    channel.said[video] = "private"
    upkeep.run()
    assert channel.asked == [] and _events(rt, PUBLISHED) == []  # its time has not come: nobody is even asked

    now = _later(monkeypatch, 1)
    while now < datetime.fromisoformat(at.replace("Z", "+00:00")):  # noqa: FURB162
        now = _later(monkeypatch, (now - datetime.now(UTC)).total_seconds() / 3600 + 1)
    upkeep.run()  # the time has passed, but YouTube is late
    assert channel.asked == [[video]] and _events(rt, PUBLISHED) == []
    reel = _call(client, hub, "list_reels").json()["result"]["reels"]
    assert {r["youtube_public"] for r in reel} == {False}

    channel.said[video] = "public"
    for _ in range(3):
        upkeep.run()
    (news,) = _events(rt, PUBLISHED)
    assert news["reel_id"] == "pub-9:short_01" and news["youtube_url"] == job.youtube_shorts[1].url
    assert news["job_id"] == "pub-9" and news["published_at"].startswith(at[:19])
    assert channel.asked == [[video]] * 2  # not asked about any more
    said = _call(client, hub, "check_reel", {"reel_id": "pub-9:short_01"}).json()["result"]
    assert said["youtube_public"] is True


def test_the_news_moves_updated_at_so_a_caller_that_missed_it_catches_up(client, hub, rt, channel):
    pub_settings.save({"scheduled": False})
    job = _publish()
    since = max(r["updated_at"] for r in _call(client, hub, "list_reels").json()["result"]["reels"])
    channel.said[job.youtube_shorts[1].video_id] = "public"
    watch.look_on_youtube()
    changed = _call(client, hub, "list_reels", {"changed_since": since}).json()["result"]["reels"]
    assert [(r["reel_id"], r["youtube_public"]) for r in changed] == [("pub-9:short_01", True)]


def test_the_news_goes_out_although_the_job_is_gone(rt, channel):
    pub_settings.save({"scheduled": False})
    job = _publish()
    delete_job_files(job_store, "pub-9")
    channel.said[job.youtube_shorts[1].video_id] = "public"
    upkeep.run()
    assert [e["reel_id"] for e in _events(rt, PUBLISHED)] == ["pub-9:short_01"]


def test_an_unlisted_video_is_no_news_and_is_asked_about_once_a_day(rt, channel, monkeypatch):
    pub_settings.save({"scheduled": False})
    job = _publish(privacy="unlisted")
    channel.said[job.youtube_shorts[1].video_id] = "unlisted"
    for _ in range(3):
        upkeep.run()
    assert len(channel.asked) == 3  # it is new: looked at every round
    _later(monkeypatch, 25)
    for _ in range(3):
        upkeep.run()
    assert len(channel.asked) == 4 and _events(rt, PUBLISHED) == []


def test_youtube_out_of_reach_only_delays_the_news(rt, channel):
    pub_settings.save({"scheduled": False})
    job = _publish()
    channel.error = ConnectionError("no network")
    upkeep.run()
    assert _events(rt, PUBLISHED) == []
    channel.error = None
    channel.said[job.youtube_shorts[1].video_id] = "public"
    upkeep.run()
    assert len(_events(rt, PUBLISHED)) == 1


def test_no_news_about_a_meeting_that_must_not_be_posted(rt, channel):
    pub_settings.save({"scheduled": False})
    job = _publish()
    channel.said[job.youtube_shorts[1].video_id] = "public"
    list_only(["weekly sync"])
    upkeep.run()
    assert _events(rt, PUBLISHED) == []
    list_only(["something else"])  # allowed again: now it may be told
    upkeep.run()
    assert len(_events(rt, PUBLISHED)) == 1


def test_a_reel_taken_back_twice_is_said_twice_and_once_each_time(rt, client, hub, channel):
    _finished_job("pub-9")
    upkeep.run()
    for round_ in (1, 2):
        list_only(["weekly sync"])
        upkeep.run()
        upkeep.run()
        gone = _events(rt, WITHDRAWN)
        assert len(gone) == 3 * round_ and {e["reason_code"] for e in gone} == {"never_post"}
        list_only(["something else"])
        upkeep.run()
        assert len(_call(client, hub, "list_reels").json()["result"]["reels"]) == 3


def test_a_reel_nobody_could_know_is_taken_back_silently(rt, channel):
    pub_settings.save({"series_mode": "allow_list"})
    _finished_job("pub-9")  # its team is not decided yet
    upkeep.run()
    list_only(["weekly sync"])
    upkeep.run()
    assert _events(rt, WITHDRAWN) == []


def test_the_withdrawal_waits_for_a_broken_outbox(rt, channel, monkeypatch):
    _finished_job("pub-9")
    upkeep.run()
    list_only(["weekly sync"])
    real = rt.outbox.add
    monkeypatch.setattr(rt.outbox, "add", lambda *_a, **_k: "")  # the disk is full
    upkeep.run()
    monkeypatch.setattr(rt.outbox, "add", real)
    upkeep.run()
    assert len(_events(rt, WITHDRAWN)) == 3


def test_a_video_made_private_again_is_not_public_any_more(rt, client, hub, channel):
    pub_settings.save({"scheduled": False})
    job = _publish()
    video = job.youtube_shorts[1].video_id
    watch.seen({video: "public"})
    assert _call(client, hub, "check_reel", {"reel_id": "pub-9:short_01"}).json()["result"]["youtube_public"] is True
    watch.seen({video: "private"})  # what the daily channel check saw
    assert _call(client, hub, "check_reel", {"reel_id": "pub-9:short_01"}).json()["result"]["youtube_public"] is False


def test_a_video_deleted_on_youtube_is_not_public_any_more(rt, client, hub, channel):
    from publish import channel_check
    from tests.test_channel_check import FakeService, _video
    pub_settings.save({"scheduled": False})
    ours = _publish().youtube_shorts[1].video_id

    def public():
        return _call(client, hub, "check_reel", {"reel_id": "pub-9:short_01"}).json()["result"]["youtube_public"]

    def scan(*ids):
        channel_check.check_channel(FakeService([_video(vid, "A made up clip") for vid in ids]))

    scan(ours, "x1")
    assert public() is True
    scan()  # an empty answer proves nothing
    assert public() is True
    since = max(r["updated_at"] for r in _call(client, hub, "list_reels").json()["result"]["reels"])
    scan("x1", "x2")
    assert public() is False
    changed = _call(client, hub, "list_reels", {"changed_since": since}).json()["result"]["reels"]
    assert [r["reel_id"] for r in changed] == ["pub-9:short_01"]
    scan(ours, "x1")  # YouTube had only left it out
    assert public() is True


def test_a_scan_says_nothing_about_a_video_that_went_up_while_it_ran_or_past_its_end(rt, client, hub, channel, monkeypatch):
    from publish import channel_check
    pub_settings.save({"scheduled": False})
    started = datetime.now(UTC)
    ours = _publish().youtube_shorts[1].video_id
    watch.seen({ours: "public"})
    assert watch.gone({"x1"}, started) == 0
    other = {"id": "x1", "title": "", "privacy": "public", "publish_at": None}
    monkeypatch.setattr(channel_check, "_videos", lambda _s: ([other], True))
    channel_check.check_channel(object())
    assert _call(client, hub, "check_reel", {"reel_id": "pub-9:short_01"}).json()["result"]["youtube_public"] is True


def test_a_time_moved_on_the_release_plan_is_followed(rt, channel):
    _publish()
    (upload,) = get_ledger().posted()
    get_ledger().rescheduled(upload.key, "2026-01-01T00:00:00Z")
    keep.follow_uploads()
    with db.connect() as con:
        assert db.get(con, "video", "pub-9", "short", 1)["publish_at"].startswith("2026-01-01T00:00:00")


def test_the_description_it_went_up_with_is_kept(rt, client, hub, channel):
    _publish(shorts=(1, 2))
    delete_job_files(job_store, "pub-9")
    reel = _call(client, hub, "get_reel", {"reel_id": "pub-9:short_01"}).json()["result"]
    assert "From the full meeting: Weekly Sync" in reel["description"]
    assert _call(client, hub, "get_reel", {"reel_id": "pub-9:short_03"}).json()["result"]["description"] is None


def test_a_daily_copy_is_made(rt):
    _finished_job("pub-9")
    upkeep.run()
    copy = files.backup_dir() / db.FILE
    made = copy.stat().st_mtime_ns
    upkeep.run()
    assert copy.stat().st_mtime_ns == made  # not every round


def test_a_line_called_private_takes_the_reels_back_until_the_answer_is_taken_back(rt, client, hub, channel):
    pub_settings.save({"scheduled": False})
    job = _publish()
    before = _call(client, hub, "list_reels").json()["result"]["reels"]
    assert before
    since = max(r["updated_at"] for r in before)

    job.private_in_shorts = 1  # "that is private", about a line the settings had let through
    job_store.update(job)
    keep.keep(job)
    for _ in range(3):
        upkeep.run()
    told = _events(rt, WITHDRAWN)
    assert {(e["reel_id"], e["reason_code"]) for e in told} == {(r["reel_id"], "owner") for r in before}
    assert len(told) == len(before)  # each one once
    said = _call(client, hub, "check_reel", {"reel_id": "pub-9:short_01"}).json()["result"]
    assert said["allowed"] is False and said["reason_code"] == "withdrawn"

    job.private_in_shorts = 0  # the answer is taken back
    job_store.update(job)
    keep.keep(job)
    upkeep.run()
    assert _call(client, hub, "check_reel", {"reel_id": "pub-9:short_01"}).json()["result"]["allowed"] is True
    changed = _call(client, hub, "list_reels", {"changed_since": since}).json()["result"]["reels"]
    assert {r["reel_id"] for r in changed} == {r["reel_id"] for r in before}
    assert len(_events(rt, WITHDRAWN)) == len(before)


def test_the_topics_of_a_meeting_wait_for_the_answer_about_a_private_line(rt, client, hub):
    def topics():
        return _call(client, hub, "list_meetings").json()["result"]["meetings"][0]["topics"]

    job = _finished_job("pub-9")
    keep.keep(job)
    assert topics() == ["The plan", "Questions"]
    job.private_open = 1
    keep.keep(job)
    assert topics() == []  # what was written down before went too
    job.private_open = 0
    keep.keep(job)
    assert topics() == ["The plan", "Questions"]
    privacy.answer(source_of(job), ["a-line"], "private")  # and these videos still have it
    keep.keep(job)
    assert topics() == []


@pytest.mark.parametrize("waits", ["private_open", "private_in_shorts"])
def test_a_private_line_of_an_older_meeting_without_files_stays_inside(rt, client, hub, waits):
    """Its chapters were written down before anybody asked about the line, and its files are deleted."""
    def told():
        return _call(client, hub, "list_meetings").json()["result"]["meetings"][0]["topics"]

    job = _finished_job("pub-9")
    keep.keep(job)
    assert told() and keep.known(job.job_id)["chapters"]
    job.files_deleted = True
    setattr(job, waits, 1)
    job_store.update(job)
    assert keys.holds_a_private_line(job) and keys.is_private(job)
    with db.connect() as con:  # as the older code left it
        db.put(con, "meeting", (job.job_id,), **{waits: 1})
    assert told() == []
    keep.keep(job)
    assert told() == [] and not keep.known(job.job_id)["chapters"]


@pytest.mark.parametrize("waits", ["private_open", "private_in_shorts"])
def test_a_private_line_of_a_meeting_whose_job_is_gone_stays_inside(rt, waits):
    """Only the archive knows the meeting any more, and it knows about the line too."""
    job = _finished_job("pub-9")
    keep.keep(job)
    with db.connect() as con:  # as the older code left it: the chapters are still there
        db.put(con, "meeting", (job.job_id,), **{waits: 1})
    gone, = keep.gone_jobs(set())
    assert getattr(gone, waits) == 1 and keys.is_private(gone)
    with db.connect() as con:
        db.put(con, "meeting", (job.job_id,), **{waits: 0})
    gone, = keep.gone_jobs(set())
    assert not keys.holds_a_private_line(gone)


def test_a_held_line_is_not_left_in_the_hook_of_a_video_that_is_not_up(rt):
    """The answer was "private", nothing was made again, and then the files go: the line goes with them."""
    def hooks():
        return {v["kind"]: v["hook"] for v in keep.known("pub-9")["videos"] if v["kind"] != "short"}

    job = _finished_job("pub-9")
    manifest = get_settings().jobs_dir / "pub-9" / "manifest.json"
    rows = json.loads(manifest.read_text())
    manifest.write_text(json.dumps({**rows, "final": {"file": "final.mp4", "screen_hook": "What the kite costs us"}}))
    keep.keep(job)
    assert hooks() == {"full": "What the kite costs us"}
    privacy.answer(source_of(job), ["a-line"], "private")
    keep.before_delete(job)
    assert hooks() == {"full": None}
    privacy.answer(source_of(job), ["a-line"], "fine")
    keep.keep(job)
    assert hooks() == {"full": "What the kite costs us"}
