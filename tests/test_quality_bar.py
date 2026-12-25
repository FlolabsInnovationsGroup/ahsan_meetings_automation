"""A real quality bar: a Short is made because it is good, not because it is the
best of a dull meeting, and "no reel this time" is a normal result with a reason.
The whole pipeline runs; only the AI and ffmpeg are fakes."""

import json
from datetime import timedelta
from pathlib import Path

import pytest

import api.main as api_main
import outputs as outputs_module
import pipeline as pipeline_module
from archive import db as archive_db
from core.config import get_settings
from core.models import JobStatus, Moment, SegmentJudgment
from decide.gemini_client import RerankResult
from edl.highlights import calibrate_by_rank, ranked_shorts, select_shorts, why_no_short
from publish import describe
from publish import settings as pub_settings
from publish.run import plan_everything
from reel.storyboard import NotForReel
from slice.pipeline import ShortResult
from tests.test_autopilot import T0, World, _meeting
from tests.test_buddy import _call, _job, client, hub, rt  # noqa: F401  (fixtures)
from tests.test_pipeline import _judgments, _long_media, _make_job, _patch_common
from tests.test_pipeline import _meeting as _transcript

# ------------------------------------------------------------------ the bar


def _lines(n):
    return [SegmentJudgment(index=i, start=10.0 * i, end=10.0 * i + 9, text=f"Line {i}.", decision="keep")
            for i in range(n)]


def _moments(js, raws, **fields):
    """One moment of three lines per raw score, as the re-rank gives them, then ranked."""
    return calibrate_by_rank([
        Moment(id=k, start=js[10 * k].start, end=js[10 * k + 2].end, first_index=10 * k, last_index=10 * k + 2, score=raw,
               category="concept", short_worthy=True, reranked=True, stands_alone=9, **fields)
        for k, raw in enumerate(raws)])


def test_sixty_moments_of_three_give_no_reel():
    js = _lines(600)
    moments = _moments(js, [3] * 60)
    assert max(m.score for m in moments) == 10  # the rank says ten, whatever the meeting
    assert ranked_shorts(moments, js, min_s=20, max_s=60) == ([], [])
    assert why_no_short(moments) == "scored 3 out of 10, and the bar is 7"


def test_two_nines_among_eight_give_two():
    js = _lines(80)
    moments = _moments(js, [4, 9, 5, 3, 9, 6, 2, 5])
    assert [s.moment_id for s in select_shorts(moments, js, min_s=20, max_s=60)] == [1, 4]
    assert all(s.own_score == 9 for s in select_shorts(moments, js, min_s=20, max_s=60))


def test_the_owner_sets_how_strict_the_bar_is():
    js = _lines(80)
    moments = _moments(js, [6, 9, 7.5])
    assert [s.moment_id for s in select_shorts(moments, js)] == [1]
    pub_settings.save({"second_reel_min_own_score": 7, "second_reel_max_gap": 2})
    assert [s.moment_id for s in select_shorts(moments, js)] == [1, 2]
    pub_settings.save({"shorts_min_own_score": 9.5})
    assert select_shorts(moments, js) == []


def test_the_owner_sets_how_well_a_short_must_stand_alone():
    js = _lines(80)
    moments = [m.model_copy(update={"stands_alone": 6.9}) for m in _moments(js, [9.5, 8])]
    assert select_shorts(moments, js) == [] and why_no_short(moments) == "needs the meeting to make sense"
    pub_settings.save({"shorts_min_stands_alone": 6, "second_reel_max_gap": 2})
    assert [s.moment_id for s in select_shorts(moments, js)] == [0]  # the second reel has a mark of its own to reach
    pub_settings.save({"second_reel_min_stands_alone": 6})
    assert [s.moment_id for s in select_shorts(moments, js)] == [0, 1]
    funny = [m.model_copy(update={"category": "funny"}) for m in moments]
    assert select_shorts(funny, js) == []
    pub_settings.save({"shorts_min_stands_alone_other": 0})
    assert [s.moment_id for s in select_shorts(funny, js)] == [0, 1]


def test_the_owner_sets_what_a_long_short_needs():
    js = _lines(20)
    long = Moment(id=0, start=js[0].start, end=js[9].end, first_index=0, last_index=9, score=10, raw_score=8, category="concept",
                  short_worthy=True, reranked=True, stands_alone=7.5)
    pub_settings.save({"shorts_style": "new"})
    assert select_shorts([long], js, long_max_s=180)[0].length_type == "standard"
    pub_settings.save({"shorts_long_min_score": 7})
    assert select_shorts([long], js, long_max_s=180)[0].length_type == "long"


def test_the_reason_names_what_was_missing():
    js = _lines(30)
    assert why_no_short(_moments(js, [9, 8], )) == "can't be cut to a length that starts and ends on whole sentences"
    needs = [m.model_copy(update={"stands_alone": 4}) for m in _moments(js, [9, 8])]
    assert why_no_short(needs) == "needs the meeting to make sense"
    inside = [m.model_copy(update={"short_worthy": False}) for m in _moments(js, [9, 8])]
    assert why_no_short(inside) == "is not one for people outside the team"
    assert why_no_short([]) == ""


# ------------------------------------------------------------------ the pipeline


class Shorts:
    """The Shorts render: turns down the moments (by their title) it is told to."""

    def __init__(self):
        self.asked: list[tuple[str, int]] = []
        self.no: dict[str, str] = {}
        self.plain: list[str] = []
        self.metrics = {"on_camera": 0.9}

    def __call__(self, source, flac, clip, media, words, out_path, srt_path, work_dir, font, *, plain_reason="", **kw):
        self.asked.append((clip.title, clip.index))
        if plain_reason:
            self.plain.append(plain_reason)
        elif clip.title in self.no:
            raise NotForReel(self.no[clip.title])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"short")
        srt_path.write_text("", encoding="utf-8")
        return ShortResult(clip, out_path, srt_path, 25, clip.end - clip.start, 1, style="reel", layout_kind="reel",
                           layout_metrics=dict(self.metrics))


@pytest.fixture
def shorts(monkeypatch):
    _patch_common(monkeypatch, [], [])
    monkeypatch.setattr(pipeline_module, "probe_media", _long_media)
    words, segments = _transcript()
    monkeypatch.setattr(pipeline_module, "load_uploaded_transcript", lambda path, **k: (words, segments))

    def scored(segments, **k):
        js = _judgments(segments)
        for i in (5, 6, 12, 13, 20, 21, 28, 29, 35, 36):
            js[i] = js[i].model_copy(update={"highlight_score": 9, "highlight_category": "concept"})
        return js

    monkeypatch.setattr(pipeline_module, "judge_segments", scored)
    made = Shorts()
    monkeypatch.setattr(outputs_module, "render_short_clip", made)
    return made


def _rerank(monkeypatch, scores):
    monkeypatch.setattr(pipeline_module, "rerank_moments", lambda cands, judgments, **k: RerankResult([
        m.model_copy(update={"short_worthy": True, "title": f"m{m.id}", "reranked": True, "score": scores[m.id],
                             "stands_alone": 9}) for m in cands], True))


def _run(job_id="bar-1"):
    job = _make_job(job_id, native_transcript_path="t.vtt")
    pipeline_module.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE, job.error
    return job


def _manifest(job):
    return json.loads((get_settings().jobs_dir / job.job_id / "manifest.json").read_text(encoding="utf-8"))


def test_a_dull_meeting_gets_no_reel_and_the_reason_is_kept(shorts, monkeypatch):
    _rerank(monkeypatch, [3, 3, 3, 3, 3])
    job = _run()
    assert shorts.asked == [] and not any(name.startswith("shorts/") for name in job.artifacts)
    assert job.no_short_reason == "No reel: the best moment scored 3 out of 10, and the bar is 7."
    assert not any("No reel" in w for w in job.warnings)  # a normal result, not a warning
    assert _manifest(job)["no_short_reason"] == job.no_short_reason
    with archive_db.connect() as con:
        assert archive_db.get(con, "meeting", job.job_id)["no_short_reason"] == job.no_short_reason


def test_the_next_best_moment_takes_the_place_of_one_that_is_no_reel(shorts, monkeypatch):
    pub_settings.save({"shorts_per_meeting": 1})
    _rerank(monkeypatch, [9, 8, 7, 3, 3])
    shorts.no = {"m0": "needs the meeting to make sense"}
    job = _run()
    assert shorts.asked == [("m0", 1), ("m1", 1)]
    (row,) = _manifest(job)["shorts"]
    assert row["file"] == "shorts/short_01.mp4" and row["title"] == "m1" and row["own_score"] == 8
    (refused,) = _manifest(job)["shorts_refused"]
    assert refused["title"] == "m0" and refused["reason"] == "needs the meeting to make sense"
    assert job.no_short_reason == ""


def test_after_three_tries_there_is_no_reel_and_the_page_can_say_why(shorts, monkeypatch):
    _rerank(monkeypatch, [9, 9, 9, 9, 9])
    shorts.no = {f"m{k}": "needs the meeting to make sense" for k in range(5)}
    job = _run()
    assert [title for title, _ in shorts.asked] == ["m0", "m1", "m2"]
    assert job.no_short_reason == "No reel: 3 moments were tried. The best one needs the meeting to make sense."
    pub_settings.save({"reel_max_tries": 1})
    shorts.asked.clear()
    job = _run("bar-2")
    assert len(shorts.asked) == 1
    assert job.no_short_reason == "No reel: the best moment needs the meeting to make sense."


def test_the_owner_can_ask_for_a_plain_reel_instead_of_none(shorts, monkeypatch):
    pub_settings.save({"reel_no_plan": "plain"})
    _rerank(monkeypatch, [9, 8, 3, 3, 3])
    shorts.no = {"m0": "is only news about who did what", "m1": "needs the meeting to make sense"}
    job = _run()
    assert shorts.asked == [("m0", 1), ("m1", 1), ("m0", 1)] and shorts.plain == ["is only news about who did what"]
    assert job.artifacts["shorts/short_01.mp4"].status == "ok" and job.no_short_reason == ""


def test_a_second_reel_is_only_tried_when_it_is_as_strong_as_the_one_that_was_made(shorts, monkeypatch):
    _rerank(monkeypatch, [9.5, 9, 7.5, 7, 3])
    shorts.no = {"m0": "needs the meeting to make sense"}
    _run()
    assert shorts.asked == [("m0", 1), ("m1", 1)]  # 7.5 is no second reel


def test_other_styles_have_no_spares(shorts, monkeypatch):
    pub_settings.save({"shorts_style": "new", "shorts_per_meeting": 2})
    _rerank(monkeypatch, [9, 8, 8, 8, 8])
    _run()
    assert shorts.asked == [("m0", 1), ("m1", 2)]


# ------------------------------------------------------------------ hardly on camera


def test_a_reel_that_hardly_shows_its_speaker_is_marked(shorts, monkeypatch):
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    shorts.metrics = {"on_camera": 0.12}
    job = _run()
    note = "the speaker is to be seen for only 12% of it"
    assert f"short 1: {note}" in job.warnings
    row = _manifest(job)["shorts"][0]
    assert row["quality_state"] == "warn" and row["quality_notes"][0] == note
    assert describe.short_held(describe.load_shorts(job)[0], job) is None  # warned, not held
    for metrics in ({"on_camera": 0.12, "screen": True}, {"on_camera": 0.31}):
        shorts.metrics = metrics
        assert _manifest(_run())["shorts"][0]["quality_state"] is None


def test_the_owner_can_have_such_a_reel_wait_for_a_person(shorts, monkeypatch):
    pub_settings.save({"reel_low_camera": "hold"})
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    shorts.metrics = {"on_camera": 0.0}
    job = _run()
    (info,) = describe.load_shorts(job)
    assert "held for a person" in describe.short_held(info, job)
    api_main.job_store.update(job)
    plan = plan_everything(job, "public", "autopilot")
    assert plan is not None and plan.full is not None and plan.shorts == ()


def test_a_reel_that_waits_for_a_person_is_not_handed_to_the_other_buddies(client, hub):  # noqa: F811
    job = _job("pub-1")
    path = get_settings().jobs_dir / "pub-1" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    row = next(r for r in manifest["shorts"] if r["file"] == "shorts/short_01.mp4")
    row.update(quality_state="hold", quality_notes=["the speaker is to be seen for only 5% of it"])
    path.write_text(json.dumps(manifest), encoding="utf-8")
    api_main.job_store.update(job)
    reels = [r["reel_id"] for r in _call(client, hub, "list_reels").json()["result"]["reels"]]
    assert "pub-1:short_01" not in reels
    got = _call(client, hub, "check_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert got["allowed"] is False and got["reason_code"] == "undecided"
    # marked only: it goes out, and says so
    row["quality_state"] = "warn"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    api_main.job_store.update(job)
    got = _call(client, hub, "get_reel", {"reel_id": "pub-1:short_01"}).json()["result"]
    assert got["quality"] == {"state": "warn", "notes": ["the speaker is to be seen for only 5% of it"]}


# ------------------------------------------------------------------ nothing left


def test_a_meeting_of_which_nothing_was_kept_says_so_and_shows_nothing_off(shorts, monkeypatch):
    monkeypatch.setattr(pipeline_module, "judge_segments", lambda segments, **k: [
        j.model_copy(update={"decision": "remove", "highlight_score": 9, "highlight_category": "concept"})
        for j in _judgments(segments)])
    _rerank(monkeypatch, [9] * 5)
    job = _run()
    assert job.nothing_kept and job.removed_pct == 100
    assert shorts.asked == [] and job.artifacts["highlights.mp4"].status == "skipped"
    assert job.no_short_reason == "No reel: the AI kept nothing of the meeting."


def test_the_share_that_was_cut_counts_speech_not_pauses(shorts, monkeypatch):
    def one_in_four(segments, **k):
        return [j.model_copy(update={"decision": "remove"}) if j.index % 4 == 0 else j for j in _judgments(segments)]

    monkeypatch.setattr(pipeline_module, "judge_segments", one_in_four)
    job = _run()
    assert job.removed_pct == 25 and not job.nothing_kept


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def _cut(world, **fields):
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2), topic="Weekly Sync")
    world.step()
    job = world.finish(world.meeting("m1").job_id, "m1")
    job.title = "Weekly Sync"
    job.artifacts["final.mp4"].duration_s = 45 * 60
    for name, value in fields.items():
        setattr(job, name, value)
    api_main.job_store.update(job)
    world.step(minutes=1)
    return world.meeting("m1")


def test_everything_removed_means_held_not_published(world):
    m = _cut(world, nothing_kept=True, removed_pct=100.0)
    assert m.state == "needs_attention" and world.channel.videos == {}
    assert m.error.startswith("Held for a person: the AI kept nothing of this meeting")
    world.engine.retry("m1")  # "Post it after all"
    world.step(minutes=1)
    assert world.meeting("m1").state == "posted"


def test_hardly_anything_left_is_held_too(world):
    m = _cut(world, removed_pct=91.4)
    assert m.state == "needs_attention" and "91% of what was said was cut out" in m.error


@pytest.mark.parametrize(("change", "fields"), [
    ({}, {"removed_pct": 85.0}),
    ({"hold_over_removed_pct": 0}, {"removed_pct": 99.0}),
    ({"hold_nothing_kept": False}, {"nothing_kept": True, "removed_pct": 100.0}),
])
def test_both_holds_are_the_owners_choice(world, change, fields):
    pub_settings.save(change)
    assert _cut(world, **fields).state == "posted"


def test_the_page_shows_the_reason():
    page = (Path(__file__).resolve().parent.parent / "web" / "app.html").read_text(encoding="utf-8")
    assert "job.no_short_reason" in page and "m.no_short" in page
