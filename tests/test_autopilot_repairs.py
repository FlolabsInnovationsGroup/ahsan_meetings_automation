"""The autopilot never gets stuck: one bad meeting, a network outage or a restart
costs a delay, not a stop, and nothing slow runs while its list is locked."""

import threading
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
import pipeline as pipeline_module
from api.queue import reconcile_on_startup
from autopilot.engine import FREE_INTERRUPTIONS, Engine, iso
from autopilot.store import Meeting, Store
from core.config import get_settings
from core.models import JobStatus
from decide import gemini_client
from ledger.uploads import get_ledger
from publish import describe, series
from publish import run as publish_run
from publish import settings as pub_settings
from publish import youtube as yt
from tests.test_autopilot import T0, World, _meeting
from tests.test_decide import _answer
from tests.test_pipeline import (
    _patch_common,
    _zoom_client,
)
from tests.test_pipeline import (
    _zoom_meeting as _pipeline_meeting,
)


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def _ready(world, uuid, hours_ago=2, **kwargs):
    world.zoom.meetings[uuid] = _meeting(uuid, T0 - timedelta(hours=hours_ago), mid=sum(uuid.encode()), **kwargs)


def _done(world, uuid="m1"):
    """A meeting whose job is finished: the next step posts it."""
    _ready(world, uuid)
    world.step()
    return world.finish(world.meeting(uuid).job_id, uuid)


# ------------------------------------------------------------------ one bad meeting


def test_a_meeting_that_cannot_be_started_does_not_stop_the_others(world):
    """The oldest one breaks every time; sixty steps later the next one is long done."""
    _ready(world, "bad", hours_ago=5)
    _ready(world, "good", hours_ago=2)
    real, tried = world.engine.hooks.submit, []

    def submit(uuid, *args):
        if uuid == "bad":
            tried.append(uuid)
            raise OSError("disk trouble")
        return real(uuid, *args)

    world.engine.hooks.submit = submit
    world.step()
    assert world.submitted == [("good", False)]  # in the same step
    for _ in range(60):
        world.step(minutes=1)
    m = world.meeting("bad")
    assert world.meeting("good").state == "processing"
    assert m.state == "ready" and m.attempts == 2 and m.next_try_at is not None
    assert "disk trouble" in m.error and tried == ["bad"] * 2
    for _ in range(3):
        world.step(minutes=6 * 60)
    m = world.meeting("bad")
    assert m.state == "needs_attention" and "disk trouble" in m.error and tried == ["bad"] * 4


def test_an_answer_from_zoom_that_makes_no_sense_stops_only_its_own_meeting(world, monkeypatch):
    _ready(world, "odd", hours_ago=3)
    _ready(world, "good")
    world.zoom.meetings["odd"]["recording_files"] = [{"file_type": "MP4", "recording_start": 5}, "nonsense"]
    world.step()
    assert world.submitted == [("good", False)]
    assert "looks again" in world.meeting("odd").error
    for _ in range(50 * 2):
        world.step(minutes=30)
    assert world.meeting("odd").state == "needs_attention"


def test_a_step_goes_on_when_one_part_of_it_breaks(world, monkeypatch):
    _ready(world, "m1")
    monkeypatch.setattr(world.engine, "_follow_jobs", lambda now: 1 / 0)
    monkeypatch.setattr(world.engine, "_refresh_schedule", lambda now: 1 / 0)
    for name in ("_follow_jobs", "_refresh_schedule"):
        getattr(world.engine, name).__name__ = name
    world.step()
    assert world.submitted == [("m1", False)]


def test_a_look_at_zoom_that_breaks_waits_for_the_next_regular_check(world, monkeypatch):
    looks = []

    def broken(now):
        looks.append(now)
        raise ValueError("bad answer")

    monkeypatch.setattr(world.engine, "_check_zoom", broken)
    world.engine.nudge("m1")
    for _ in range(31):
        world.step(minutes=1)
    state = world.engine.store.read()
    assert len(looks) == 2 and "bad answer" in state.last_check_error and state.nudges_later == ["m1"]


# ------------------------------------------------------------------ posting


def test_a_crash_while_preparing_a_post_is_a_round_with_its_reason(world, monkeypatch):
    _done(world)
    tries = []

    def broken(*args, **kwargs):
        tries.append(1)
        raise RuntimeError("manifest.json holds nonsense")

    monkeypatch.setattr(publish_run, "plan_everything", broken)
    world.step(minutes=1)
    m = world.meeting("m1")
    assert m.state == "posting" and m.post_attempts == 1 and "manifest.json holds nonsense" in m.error
    for _ in range(90):
        world.step(minutes=1)
    m = world.meeting("m1")
    assert m.state == "needs_attention" and len(tries) == 3 and "manifest.json holds nonsense" in m.error


def test_a_crash_after_the_uploads_were_marked_lets_them_go_again(world, monkeypatch):
    job = _done(world)
    real = publish_run.prepare

    def prepare_then_break(job, plan):
        real(job, plan)
        raise RuntimeError("lost the disk")

    monkeypatch.setattr(publish_run, "prepare", prepare_then_break)
    world.step(minutes=1)
    assert not api_main.job_store.get(job.job_id).youtube_busy
    monkeypatch.setattr(publish_run, "prepare", real)
    world.step(minutes=31)
    assert world.meeting("m1").state == "posted" and len(world.channel.videos) == 4


def test_a_crash_in_the_checks_leaves_an_upload_a_person_started_alone(world, monkeypatch):
    job = _done(world)
    job.youtube_status, job.youtube_progress = "uploading", 40  # Publish, by hand

    def broken(*args, **kwargs):
        raise ZeroDivisionError("division by zero")

    monkeypatch.setattr(world.engine, "_hold_for_person", broken)
    world.step(minutes=1)
    m = world.meeting("m1")
    assert m.state == "posting" and m.post_attempts == 1 and "division by zero" in m.error
    assert job.youtube_status == "uploading" and job.youtube_busy and job.youtube_error is None


def test_a_crash_after_the_uploads_ran_leaves_a_later_upload_alone(world, monkeypatch):
    job = _done(world)

    def person_publishes_then_break(uuid, job, stopped):
        job.youtube_status = "uploading"  # a person pressed Publish again meanwhile
        raise RuntimeError("the list could not be saved")

    monkeypatch.setattr(world.engine, "_finish", person_publishes_then_break)
    world.step(minutes=1)
    assert job.youtube_status == "uploading" and job.youtube_busy


@pytest.mark.parametrize("down", [
    lambda: type("ServerNotFoundError", (type("HttpLib2Error", (Exception,), {}),), {})("Unable to find the server"),
    lambda: ConnectionResetError("connection reset"),
    lambda: OSError(101, "Network is unreachable") if __import__("errno").ENETUNREACH == 101
    else OSError(__import__("errno").ENETUNREACH, "Network is unreachable"),
])
def test_a_network_outage_costs_a_delay_not_a_person(world, monkeypatch, down):
    _done(world)
    real = yt.upload_video

    def no_network(*args, **kwargs):
        raise down()

    monkeypatch.setattr(yt, "upload_video", no_network)
    for _ in range(12 * 60):  # half a day without a network
        world.step(minutes=1)
    m = world.meeting("m1")
    assert m.state == "posting" and 10 <= m.post_attempts <= 13 and "could not be reached" in m.error
    monkeypatch.setattr(yt, "upload_video", real)
    for _ in range(61):
        world.step(minutes=1)
    assert world.meeting("m1").state == "posted" and len(world.channel.videos) == 4


def test_after_a_day_without_a_network_a_person_looks(world, monkeypatch):
    _done(world)
    monkeypatch.setattr(yt, "upload_video", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("timed out")))
    for _ in range(25):
        world.step(minutes=60)
    assert world.meeting("m1").state == "needs_attention"


def test_rounds_lost_to_the_network_do_not_count_against_the_meeting(world):
    m = Meeting(uuid="m1", state="posting")
    for _ in range(5):
        Engine._another_round(m, T0, "no network", wide=True)
    Engine._another_round(m, T0, "its own trouble", wide=False)
    assert m.state == "posting" and m.post_attempts == 1


@pytest.mark.parametrize("exc, network", [
    (ConnectionError("x"), True), (TimeoutError("x"), True), (FileNotFoundError(2, "no file"), False),
    (OSError(28, "No space left on device"), False), (RuntimeError("quotaExceeded"), False),
])
def test_only_network_trouble_is_network_trouble(exc, network):
    assert yt.is_network_error(exc) is network


# ------------------------------------------------------------------ nothing slow under the lock


def test_health_answers_while_a_description_takes_five_seconds(world, monkeypatch):
    """The AI writes a description while the meeting is being posted: no one waits for it."""
    monkeypatch.setattr(api_main.autopilot_engine, "store", world.engine.store)
    client = TestClient(api_main.app)
    client.get("/health")  # ffmpeg's version is looked up once
    _done(world)
    started, go_on = threading.Event(), threading.Event()
    real = describe.full_description

    def slow(job):
        started.set()
        go_on.wait(5)
        return real(job)

    monkeypatch.setattr(describe, "full_description", slow)
    step = threading.Thread(target=world.step, kwargs={"minutes": 1})
    step.start()
    try:
        assert started.wait(10)
        before = time.monotonic()
        assert client.get("/health").json()["autopilot_enabled"] is True
        world.engine.nudge("from the webhook")  # needs the store itself
        assert time.monotonic() - before < 1.0
    finally:
        go_on.set()
        step.join(20)
    assert world.meeting("m1").state == "posted"


def test_the_hold_check_asks_the_ai_nothing_and_holds_no_lock(world, monkeypatch):
    job = _done(world)
    monkeypatch.setattr(describe, "full_description", lambda job: pytest.fail("a description was written"))
    seen = []
    real = world.engine._hold_reason

    def watched(*args):
        free = []
        other = threading.Thread(target=lambda: free.append(world.engine.store._lock.acquire(timeout=1)))
        other.start()
        other.join()
        seen.append(free)
        return real(*args)

    monkeypatch.setattr(world.engine, "_hold_reason", watched)
    with world.engine.store.editing() as state:
        state.meetings["m1"].state = "posting"
    assert world.engine._hold_for_person("m1", job) is False and seen == [[True]]


def test_health_takes_no_lock(world, monkeypatch):
    monkeypatch.setattr(api_main.autopilot_engine, "store", world.engine.store)
    client = TestClient(api_main.app)
    client.get("/health")
    held, release = threading.Event(), threading.Event()

    def hold():
        with world.engine.store._lock, api_main.job_queue._cv:
            held.set()
            release.wait(10)

    holder = threading.Thread(target=hold)
    holder.start()
    try:
        assert held.wait(5)
        before = time.monotonic()
        body = client.get("/health").json()
        assert time.monotonic() - before < 1.0 and body["status"] == "ok" and body["autopilot_enabled"] is True
    finally:
        release.set()
        holder.join()


# ------------------------------------------------------------------ carrying on


class _AI:
    """The model behind LazyCaller, counting what it is asked."""

    def __init__(self):
        self.asked = 0

    def start_stage(self, name, max_wall_s):
        pass

    def generate(self, system_prompt, contents, schema=None):
        self.asked += 1
        return SimpleNamespace(text=_answer(contents), candidates=[], usage_metadata=None, finish_reason=None)


@pytest.fixture
def real_jobs(monkeypatch):
    """The autopilot with the server's own hooks, job queue and pipeline; only the
    download, the AI and ffmpeg are fakes."""
    w = World(monkeypatch)
    fail = {"cleaned": RuntimeError("ffmpeg broke")}
    judge = pipeline_module.judge_segments
    _patch_common(monkeypatch, [], [], fail=fail)
    monkeypatch.setattr(pipeline_module, "judge_segments", judge)
    ai = _AI()
    monkeypatch.setattr(gemini_client, "make_caller", lambda: ai)
    meeting = _pipeline_meeting(end=iso(T0 - timedelta(hours=1)))
    meeting.update(host_email="pm@example.com", start_time=iso(T0 - timedelta(hours=2)))
    client = _zoom_client(monkeypatch, meeting)
    w.zoom.meetings["abc=="] = meeting
    w.engine = Engine(api_main.autopilot_engine.hooks, store=Store(), zoom_client=w.zoom, clock=lambda: w.now,
                      run_in_background=lambda fn: fn())
    monkeypatch.setattr(api_main, "autopilot_store", w.engine.store)

    def step(minutes=0):
        w.now += timedelta(minutes=minutes)
        w.engine.step()
        assert api_main.job_queue.wait_idle(20)

    w.step = step
    return SimpleNamespace(world=w, fail=fail, ai=ai, client=client)


def test_a_retry_pays_for_no_second_ai_call_and_no_second_download(real_jobs):
    w = real_jobs.world
    w.step()
    first = w.meeting("abc==")
    job = api_main.job_store.get(first.job_id)
    assert job.status == JobStatus.FAILED and "ffmpeg broke" in job.error
    asked, downloads = real_jobs.ai.asked, list(real_jobs.client.downloads)
    assert asked >= 1 and len(downloads) == 2
    w.step(minutes=1)
    m = w.meeting("abc==")
    assert m.state == "ready" and m.job_id == first.job_id and "carries on" in m.error
    real_jobs.fail.clear()  # whatever was wrong passed
    w.step(minutes=30)
    m = w.meeting("abc==")
    assert m.job_id == first.job_id and m.attempts == 2
    assert api_main.job_store.get(m.job_id).status == JobStatus.DONE
    assert real_jobs.ai.asked == asked and real_jobs.client.downloads == downloads


def test_a_failed_job_with_nothing_saved_starts_afresh(real_jobs, monkeypatch):
    w = real_jobs.world
    w.step()
    first = w.meeting("abc==").job_id
    job = api_main.job_store.get(first)
    (get_settings().jobs_dir / first / "source.mp4").unlink()
    w.step(minutes=1)
    assert w.meeting("abc==").job_id is None
    # and a recording that turned out unusable is downloaded again
    (get_settings().jobs_dir / first / "source.mp4").write_bytes(b"x")
    job.error_code = "source_unsupported"
    assert api_main._can_continue(job) is False


def test_the_kept_job_of_a_waiting_retry_is_not_cleaned_up(real_jobs):
    w = real_jobs.world
    w.step()
    w.step(minutes=1)
    assert w.meeting("abc==").state == "ready"
    assert api_main._clearable_jobs() == [] and api_main._delete_jobs(api_main._clearable_jobs()) == (0, 0)


def test_a_job_cut_off_by_a_restart_uses_up_no_attempt(world):
    _ready(world, "m1")
    world.step()
    first = world.meeting("m1")
    assert first.attempts == 1
    world.restart()  # the job's record says it was running: it is marked interrupted
    world.step(minutes=1)
    m = world.meeting("m1")
    assert m.state == "processing" and m.attempts == 1 and m.interruptions == 1  # started again at once
    assert len(world.submitted) == 2


def test_a_job_that_keeps_stopping_the_server_ends_with_a_person(world):
    _ready(world, "m1")
    world.step()
    for _ in range(FREE_INTERRUPTIONS):
        world.restart()
        world.step(minutes=1)
    assert world.meeting("m1").attempts == 1
    for _ in range(4):
        world.restart()
        world.step(minutes=1)
        world.step(minutes=6 * 60)
    assert world.meeting("m1").state == "needs_attention"


def test_a_persons_retry_carries_the_saved_job_on(real_jobs):
    w = real_jobs.world
    w.step()
    first = w.meeting("abc==").job_id
    with w.engine.store.editing() as state:
        m = state.meetings["abc=="]
        m.state, m.attempts, m.error = "needs_attention", 4, "all attempts failed"
    asked = real_jobs.ai.asked
    real_jobs.fail.clear()
    w.engine.retry("abc==")
    w.step(minutes=1)
    m = w.meeting("abc==")
    assert m.job_id == first and api_main.job_store.get(first).status == JobStatus.DONE and real_jobs.ai.asked == asked


# ------------------------------------------------------------------ teams


def test_a_team_set_to_archive_is_never_public_on_the_way(world, monkeypatch):
    """The step may run at any moment while the tier is being saved."""
    pub_settings.save({"series_mode": "allow_list"})
    _ready(world, "m1", topic="Quiet Group Meeting")
    world.step()
    assert world.meeting("m1").series_hold
    monkeypatch.setattr(api_main, "autopilot_engine", world.engine)
    monkeypatch.setattr(api_main.autopilot_loop, "_engine", world.engine)
    tiers = []
    real = series._save

    def spy(seeded, rows):
        real(seeded, rows)
        if "quiet group" in rows:
            tiers.append(rows["quiet group"].tier)

    monkeypatch.setattr(series, "_save", spy)
    body = {"rows": [{"key": "quiet group", "tier": "archive"}]}
    assert TestClient(api_main.app).post("/series", json=body).status_code == 200
    assert set(tiers) == {"archive"} and not world.meeting("m1").series_hold
    world.step(minutes=1)
    world.finish(world.meeting("m1").job_id, "m1")
    world.step(minutes=1)
    assert [v["privacy"] for v in world.channel.videos.values()] == ["unlisted"]
    assert all(u.privacy == "unlisted" for u in get_ledger().posted())


def test_only_a_restart_that_left_the_job_unfinished_counts_as_one(world):
    """A job that failed by itself before the restart is an ordinary failure."""
    _ready(world, "m1")
    world.step()
    world.fail(world.meeting("m1").job_id)
    reconcile_on_startup(api_main.job_store)
    world.step(minutes=1)
    m = world.meeting("m1")
    assert m.interruptions == 0 and m.next_try_at is not None
