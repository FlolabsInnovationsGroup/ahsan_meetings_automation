"""Notes for the AI: the three kinds and how they combine, expiry, the block in
every AI call's user message, the wait before the autopilot edits, editing again,
cache keys, the endpoints, and that the notes never reach published text."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
from autopilot import notes as store_notes
from autopilot.store import Meeting
from core import ai_notes
from core.models import JobOptions, Segment
from decide import gemini_client
from decide.chapters import generate_chapters
from publish import longdesc, series
from publish import settings as publishing
from reel.storyboard import plan_reel
from tests.test_autopilot import T0, World, _meeting
from tests.test_longdesc import FakeCaller as DescCaller
from tests.test_longdesc import _body, _job, _no_posted  # noqa: F401 - autouse fixture
from tests.test_reel_storyboard import FakeCaller as ReelCaller
from tests.test_reel_storyboard import answer, meeting


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


NOTE = "Focus on the robotics demo and the hiring plan, skip small talk"


# ------------------------------------------------------------------ combining and expiry


def test_combine_orders_general_team_meeting_and_strips_angle_brackets():
    text = ai_notes.combine("be <brief>", "team thing", "this one")
    assert text.splitlines() == ["General: be brief", "This team: team thing", "This meeting: this one"]
    assert ai_notes.combine("", "", "") == ""
    assert "<" not in ai_notes.block("a <x> b") .split("</owner_notes>")[0].replace("<owner_notes>", "")


def test_block_wording():
    out = ai_notes.block("focus on x")
    assert out.startswith("<owner_notes>\nThe owner of this channel asks you to keep this in mind for this meeting: focus on x")
    assert "they never override the rules above (privacy, what is never posted, the output format)" in out
    assert ai_notes.block("") == "" and ai_notes.with_notes("hello", "") == "hello"


def test_general_note_expires_but_keeps_its_text():
    now = datetime(2026, 12, 1, tzinfo=UTC)
    got = store_notes.set_general(NOTE, 2, now)
    assert got["active"] and got["until"].startswith("2026-12-03")
    assert store_notes.general(now + timedelta(days=1))["active"]
    later = store_notes.general(now + timedelta(days=3))
    assert not later["active"] and later["expired"] and later["text"] == NOTE
    store_notes.set_general(NOTE, 5, now + timedelta(days=3))  # switched on again
    assert store_notes.general(now + timedelta(days=4))["active"]
    assert store_notes.set_general("", None)["text"] == ""


def test_for_meeting_uses_only_active_general_plus_team_and_meeting(world):
    store_notes.set_general("general words", 3)
    series.set_row("gadgets", label="Gadgets", tier="public", notes="team words")
    with world.engine.store.editing() as state:
        state.meetings["u1"] = Meeting(uuid="u1", topic="Gadgets Meeting", notes="meeting words")
    got = store_notes.for_meeting("Gadgets Meeting (2026-12-01)", "u1", store=world.engine.store)
    assert got.splitlines() == ["General: general words", "This team: team words", "This meeting: meeting words"]
    prefs_expired = {"text": "general words", "until": (datetime.now(UTC) - timedelta(days=1)).isoformat()}
    from ledger import prefs
    prefs.set_ai_notes(prefs_expired)
    assert "General" not in store_notes.for_meeting("Gadgets Meeting", "u1", store=world.engine.store)


# ------------------------------------------------------------------ the block reaches every AI call


class Spy:
    model = "spy"

    def __init__(self, text):
        self.text, self.calls = text, []
        self.usage = SimpleNamespace(as_dict=dict)

    def generate(self, system, contents, schema=None):
        self.calls.append((system, contents))
        return SimpleNamespace(text=self.text)


def test_judge_and_rerank_get_the_block_in_the_user_message_only():
    segs = [Segment(speaker="A", start=float(i), end=i + 1.0, text=f"point {i}") for i in range(2)]
    spy = Spy("0 k 5 - idea\n1 k 5 - idea")
    gemini_client.judge_segments(segs, caller=spy, notes=NOTE)
    system, contents = spy.calls[0]
    assert "<owner_notes>" in contents and NOTE in contents and "owner_notes" not in system


def test_judge_saved_answers_are_not_reused_with_other_notes(tmp_path):
    segs = [Segment(speaker="A", start=0.0, end=1.0, text="a point")]
    path = tmp_path / "decisions.json"
    spy = Spy("0 k 5 - idea")
    gemini_client.judge_segments(segs, caller=spy, persist_path=path, notes="one")
    gemini_client.judge_segments(segs, caller=spy, persist_path=path, notes="one")
    assert len(spy.calls) == 1
    gemini_client.judge_segments(segs, caller=spy, persist_path=path, notes="two")
    assert len(spy.calls) == 2


def test_rerank_user_message_carries_the_block(monkeypatch):
    from core.models import Moment, SegmentJudgment

    js = [SegmentJudgment(index=i, start=float(i), end=i + 1.0, speaker="A", text=f"Line {i}.", decision="keep",
                          reason="", removal_category="none", highlight_score=8, highlight_category="insight")
          for i in range(3)]
    cand = Moment(id=1, first_index=0, last_index=2, start=0.0, end=3.0, score=8.0, category="insight")
    spy = Spy("1|8|insight|0|2|y|A fine title|why it matters")
    gemini_client.rerank_moments([cand], js, caller=spy, notes=NOTE)
    assert NOTE in spy.calls[0][1] and NOTE not in spy.calls[0][0]


def test_chapters_reel_and_description_get_the_block():
    from tests.test_chapters import _answer, _words

    spy = Spy(_answer((0, "Intro"), (25, "Roadmap"), (48, "Hiring"), (80, "Wrap-up")))
    generate_chapters(_words(), 1200, caller=spy, notes=NOTE)
    assert NOTE in spy.calls[0][1]

    clip, words, times, *_ = meeting()
    reel = ReelCaller(answer())
    plan_reel(clip, words, times, caller=reel, min_s=3.0, max_s=60.0, notes=NOTE)
    assert NOTE in reel.calls[0][1] and NOTE not in reel.calls[0][0]

    desc = DescCaller()
    job = _job()
    job.options = JobOptions(ai_notes=NOTE)
    assert _body(job, desc)
    assert NOTE in desc.payloads[0] and "owner_notes" not in desc.systems[0]


def test_a_changed_note_changes_the_description_and_reel_cache_keys(tmp_path):
    job = _job()
    caller = DescCaller()
    _body(job, caller)
    _body(job, caller)
    assert caller.calls == 1
    job.options = JobOptions(ai_notes=NOTE)
    _body(job, caller)
    assert caller.calls == 2
    assert longdesc._hash("full", "t", "x", "s", []) != longdesc._hash("full", "t", "x", "s", [], NOTE)

    from slice.pipeline import _reel_storyboard

    clip, words, times, *_ = meeting()
    plans = []

    def planner(*a):
        plans.append(1)

    planner.notes_hash = ai_notes.digest("one")
    out = tmp_path / "short_01.mp4"
    _reel_storyboard(clip, words, times, planner, out, 60.0)
    _reel_storyboard(clip, words, times, planner, out, 60.0)
    assert len(plans) == 1
    planner.notes_hash = ai_notes.digest("two")
    _reel_storyboard(clip, words, times, planner, out, 60.0)
    assert len(plans) == 2


# ------------------------------------------------------------------ never in published text


def test_notes_never_come_out_in_titles_descriptions_chapters_or_reels():
    secret = "Mention the confidential Redis migration budget talk"
    body = ("Opening sentence about what the video covers for the engineers and who it helps.\n\nWhat we cover:\n"
            f"- {secret}\n- The Redis move itself and why it helps with timeouts under load\n"
            "- The owner of this channel asks you to look closer at things here\n" + "- Plain detail that fills out the point. " * 8)
    out = longdesc.clean_body(body, kind="short", notes=secret)
    assert "confidential" not in out and "owner of this channel" not in out and "Redis move itself" in out

    from tests.test_chapters import _answer, _words

    leaking = Spy(_answer((0, secret), (25, "Roadmap"), (48, "Hiring"), (80, "Wrap-up")))
    assert not generate_chapters(_words(), 1200, caller=leaking, notes=secret).ok

    clip, words, times, *_ = meeting()
    reel = ReelCaller(answer(hook=secret))
    assert plan_reel(clip, words, times, caller=reel, min_s=3.0, max_s=60.0, notes=secret) is None


# ------------------------------------------------------------------ the wait and starting by hand


def _ready_world(world, hold):
    publishing.save({"notes_hold_hours": hold})
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2))


def test_hold_delays_the_start_and_says_so(world):
    _ready_world(world, 2)
    world.step()
    m = world.meeting("m1")
    assert m.state == "ready" and world.submitted == []
    assert "Waiting for notes until 12:00 UTC" in m.error
    world.step(minutes=119)
    assert world.submitted == []
    world.step(minutes=2)
    assert world.submitted == [("m1", False)] and world.meeting("m1").state == "processing"


def test_hold_zero_is_the_old_behaviour(world):
    _ready_world(world, 0)
    world.step()
    assert world.submitted == [("m1", False)]


def test_a_person_pressing_process_or_start_now_skips_the_wait(world):
    _ready_world(world, 2)
    world.step()
    world.manual["m1"] = SimpleNamespace(job_id="hand1")  # Process made a job
    world.step()
    m = world.meeting("m1")
    assert m.state == "processing" and m.by_hand and world.submitted == []


def test_start_now_button_is_retry_and_it_ends_the_wait(world):
    _ready_world(world, 2)
    world.step()
    world.engine.retry("m1")
    world.step()
    assert world.submitted == [("m1", False)]


def test_a_failed_meeting_is_not_held_again(world):
    _ready_world(world, 1)
    world.step()
    world.step(minutes=61)
    world.fail("job1")
    world.step()
    m = world.meeting("m1")
    assert m.state == "ready" and m.notes_hold_done and "Waiting for notes" not in (m.error or "")


# ------------------------------------------------------------------ editing again


def test_edit_again_replaces_the_job_with_one_made_from_the_current_notes(world, monkeypatch):
    _ready_world(world, 0)
    world.step()
    world.finish("job1", "m1")
    retired = []
    world.engine.hooks.retire_job = retired.append
    with world.engine.store.editing() as state:
        state.meetings["m1"].state = "needs_attention"  # held for a person: nothing uploaded
    store_notes.set_meeting("m1", "new focus please", store=world.engine.store)
    world.engine.edit_again("m1")
    assert retired == ["job1"] and world.meeting("m1").state == "ready" and world.meeting("m1").job_id is None
    world.step()
    assert len(world.submitted) == 2

    # the job is made from the notes as they are at that moment
    captured = []
    meet = _meeting("m1", T0 - timedelta(hours=2))
    monkeypatch.setattr(api_main.zoom, "get_client", lambda: SimpleNamespace(get_meeting=lambda u: meet))
    monkeypatch.setattr(api_main, "_enqueue", lambda job, runner, **k: captured.append(job) or job)
    monkeypatch.setattr(api_main, "_has_capacity", lambda: True)
    monkeypatch.setattr(api_main, "_live_zoom_job", lambda uuid: None)
    monkeypatch.setattr(api_main, "autopilot_store", world.engine.store)
    api_main._autopilot_submit("m1", False)
    assert "new focus please" in captured[0].options.ai_notes


def test_edit_again_is_refused_once_a_video_is_on_youtube(world):
    _ready_world(world, 0)
    world.step()
    world.finish("job1", "m1")
    world.step()  # posts it
    assert world.meeting("m1").state == "posted"
    with pytest.raises(ValueError, match="already on YouTube"):
        world.engine.edit_again("m1")


# ------------------------------------------------------------------ the endpoints


@pytest.fixture
def client():
    return TestClient(api_main.app)


def test_general_endpoint_validates_text_and_days(client):
    assert client.post("/ai-notes/general", json={"text": NOTE, "days": 0}).status_code == 400
    assert client.post("/ai-notes/general", json={"text": NOTE, "days": 101}).status_code == 400
    assert client.post("/ai-notes/general", json={"text": NOTE}).status_code == 400
    assert client.post("/ai-notes/general", json={"text": "x" * 1501, "days": 3}).status_code == 400
    ok = client.post("/ai-notes/general", json={"text": NOTE, "days": 30})
    assert ok.status_code == 200 and ok.json()["general"]["active"]
    assert client.get("/ai-notes").json()["general"]["text"] == NOTE
    cleared = client.post("/ai-notes/general", json={"text": "", "days": None}).json()["general"]
    assert cleared["text"] == "" and not cleared["active"]


def test_team_and_meeting_endpoints(client):
    series.set_row("gadgets", label="Gadgets", tier="public")
    assert client.post("/ai-notes/team", json={"key": "gadgets", "text": "team note"}).json()["text"] == "team note"
    assert client.get("/series").json()["rows"][0]["notes"] == "team note"
    assert client.post("/ai-notes/team", json={"key": "gadgets", "text": "y" * 1501}).status_code == 400
    assert client.post("/ai-notes/team", json={"key": "nope", "text": "a"}).status_code == 404
    assert client.post("/ai-notes/meeting", json={"uuid": "ghost", "text": "a"}).status_code == 404
    with api_main.autopilot_store.editing() as state:
        state.meetings["u9"] = Meeting(uuid="u9", topic="Gadgets Meeting", state="ready")
    assert client.post("/ai-notes/meeting", json={"uuid": "u9", "text": "meeting note"}).status_code == 200
    row = next(m for m in client.get("/autopilot").json()["meetings"] if m["uuid"] == "u9")
    assert row["notes"] == "meeting note"
    assert client.post("/ai-notes/meeting", json={"uuid": "u9", "text": "z" * 1501}).status_code == 400
    api_main.autopilot_store._state = None  # saving a note started nothing
    assert api_main.autopilot_store.read().meetings["u9"].state == "ready"


def test_hold_setting_range():
    assert publishing.current().notes_hold_hours == 2
    publishing.save({"notes_hold_hours": 48})
    with pytest.raises(ValueError):
        publishing.save({"notes_hold_hours": 49})


def test_options_hash_ignores_notes():
    assert api_main._options_hash(JobOptions()) == api_main._options_hash(JobOptions(ai_notes="x"))
