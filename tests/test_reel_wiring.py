"""How the reel is wired in: the render with its saved plan and its fallbacks,
the planner the pipeline builds (and what it costs), one or two reels per
meeting, and the settings that move to the new defaults. No network, no ffmpeg."""

import json
import sys
import types
from pathlib import Path

import pytest

import outputs as outputs_module
import pipeline as pipeline_module
import slice.pipeline as sp
from core.config import get_settings
from core.errors import JobCancelled
from core.models import JobRecord, JobStatus, Moment, SegmentJudgment, ShortClip, Word
from costs import db
from decide.gemini_client import LLMUsage
from edl.highlights import second_is_as_strong, select_shorts
from ledger import files
from publish import settings as pub_settings
from reel.model import Board, Item, Storyboard
from reel.storyboard import NotForReel
from tests.test_pipeline import _make_job, _scored_meeting

CLIP = ShortClip(index=1, moment_id=0, start=10.0, end=40.0, score=9, title="A title")
WORDS = [Word(word="Some words are said here.", start=10.5, end=12.0, speaker="A")]
STORYBOARD = Storyboard(keep=[(10.5, 39.0)], boards=[Board(kind="list", start=10.5,
                        items=[Item("a", 11.0), Item("b", 12.0)])], hook="A hook", takeaway="A takeaway")


def result(path, style="new"):
    return sp.ShortResult(CLIP, path, path.with_suffix(".srt"), frames=25, duration_s=1.0, captions=0, style=style)


class Rig:
    """Fakes for everything the render touches: the reel renderer, the new
    look, the classic look, the aligner."""

    def __init__(self, monkeypatch, tmp_path):
        self.plans, self.reels, self.news, self.classics = [], [], [], []
        self.plan_answer = STORYBOARD
        self.reel_error = None
        monkeypatch.setattr(sp, "_aligned_times", lambda *a, **k: {"aligned": []})

        def render_reel(source, flac, clip, media, words, out, srt, work, **kw):
            self.reels.append(kw)
            if self.reel_error:
                raise self.reel_error
            return result(out, "reel")

        module = types.ModuleType("reel.render")
        module.render_reel = render_reel
        monkeypatch.setitem(sys.modules, "reel.render", module)
        monkeypatch.setattr(sp, "_render_short_new", lambda *a, **k: self.news.append(k) or result(a[5]))
        self.out = tmp_path / "shorts" / "short_01.mp4"

    def plan(self, clip, words, word_times, max_s):
        self.plans.append((clip, words, word_times, max_s))
        if isinstance(self.plan_answer, Exception):
            raise self.plan_answer
        return self.plan_answer

    def render(self, *, plan="rig", look="look", clip=CLIP, style="reel", width=1080, height=1920, **kw):
        look = pub_settings.looks().shorts if look == "look" else look
        return sp.render_short_clip(Path("src.mp4"), Path("a.flac"), clip, None, WORDS, self.out,
                                    self.out.with_suffix(".srt"), self.out.parent / "work", None, width=width,
                                    height=height, style=style, look=look, index=clip.index,
                                    reel_plan=self.plan if plan == "rig" else plan, **kw)


@pytest.fixture
def rig(monkeypatch, tmp_path):
    return Rig(monkeypatch, tmp_path)


# ------------------------------------------------------------------ the render


def test_a_reel_is_planned_with_the_aligned_times_and_the_room_the_end_card_leaves(rig):
    got = rig.render()
    assert got.style == "reel" and got.notes == []
    ((clip, words, times, max_s),) = rig.plans
    assert clip is CLIP and words == WORDS and times == {"aligned": []}
    look = pub_settings.looks().shorts
    assert max_s == pytest.approx(get_settings().shorts_max_s - look.end_card_seconds)
    (kw,) = rig.reels
    assert kw["storyboard"] == STORYBOARD and kw["word_times"] == times and kw["look"] == look
    assert (kw["width"], kw["height"]) == (1080, 1920) and rig.news == []


def test_the_plan_is_saved_beside_the_short_and_a_re_render_costs_nothing(rig):
    rig.render()
    saved = json.loads((rig.out.parent / "reel_01.json").read_text(encoding="utf-8"))
    assert Storyboard.from_dict(saved["storyboard"]) == STORYBOARD
    rig.render()
    rig.render()
    assert len(rig.plans) == 1 and len(rig.reels) == 3
    assert rig.reels[2]["storyboard"] == STORYBOARD


def test_a_different_window_or_prompt_plans_again(rig, monkeypatch):
    rig.render()
    rig.render(clip=CLIP.model_copy(update={"end": 41.0}))
    assert len(rig.plans) == 2
    import reel.prompt

    monkeypatch.setattr(reel.prompt, "PROMPT_VERSION", reel.prompt.PROMPT_VERSION + 1)
    rig.render(clip=CLIP.model_copy(update={"end": 41.0}))
    assert len(rig.plans) == 3


def test_a_no_reel_answer_makes_nothing_and_is_saved_too(rig):
    rig.plan_answer = NotForReel("needs the meeting to make sense")
    for _ in range(2):
        with pytest.raises(NotForReel, match="needs the meeting"):
            rig.render()
    assert len(rig.plans) == 1 and rig.reels == [] and rig.news == []


def test_the_plans_of_the_moments_tried_before_stay_saved(rig):
    second = CLIP.model_copy(update={"start": 100.0, "end": 130.0})
    for _ in range(2):  # the first moment is turned down, the second takes its place: also in a re-render
        rig.plan_answer = NotForReel("is only news about who did what")
        with pytest.raises(NotForReel):
            rig.render()
        rig.plan_answer = STORYBOARD
        rig.render(clip=second)
    assert len(rig.plans) == 2 and len(rig.reels) == 2


def test_a_turned_down_clip_can_still_be_made_plain_when_the_owner_wants_that(rig):
    got = rig.render(plain_reason="needs the meeting to make sense")
    assert got.style == "reel" and rig.plans == [] and rig.reels[-1]["storyboard"].boards == []
    assert got.notes == ["reel made without drawings (needs the meeting to make sense)"]


def test_a_damaged_saved_plan_is_planned_again(rig):
    rig.out.parent.mkdir(parents=True)
    (rig.out.parent / "reel_01.json").write_text("{not json", encoding="utf-8")
    assert rig.render().style == "reel" and len(rig.plans) == 1


NOTE = "reel look not possible ({}): standard look used"


@pytest.mark.parametrize("case", ["no_plan", "render_raises"])
def test_a_reel_that_cannot_be_made_lands_on_the_new_look_with_a_note(rig, case):
    kwargs = {}
    if case == "no_plan":
        kwargs["plan"] = None
    else:
        rig.reel_error = ValueError("no speaker found")
    got = rig.render(**kwargs)
    assert len(got.notes) == 1
    assert got.notes[0].startswith("reel look not possible (") and got.notes[0].endswith("): standard look used")
    assert got.style == "new" and len(rig.news) == 1
    if case == "render_raises":
        assert "no speaker found" in got.notes[0]


@pytest.mark.parametrize("case", ["no_storyboard", "plan_raises"])
def test_without_a_plan_it_is_still_a_reel_just_without_drawings(rig, case):
    rig.plan_answer = None if case == "no_storyboard" else RuntimeError("the AI is down")
    got = rig.render()
    assert got.style == "reel" and not rig.news
    plain = rig.reels[-1]["storyboard"]
    assert plain.boards == [] and plain.keep == [(CLIP.start, CLIP.end)] and plain.hook == "A title"
    assert got.notes == [f"reel made without drawings ({'the AI is down' if case == 'plan_raises' else 'the AI gave no usable plan'})"
                         ] or (case == "plan_raises" and "the AI is down" in got.notes[0])


def test_without_look_settings_the_classic_short_is_made(rig, monkeypatch):
    real, classic = sp.render_short_clip, []

    def spy(*a, **kw):
        if kw.get("style") == "classic":
            classic.append(kw)
            return result(a[5])
        return real(*a, **kw)

    monkeypatch.setattr(sp, "render_short_clip", spy)
    got = rig.render(look=None)
    assert len(classic) == 1 and rig.plans == [] and rig.reels == []
    assert got.notes == [NOTE.format("no look settings")]


def test_a_cancel_is_never_softened(rig):
    rig.plan_answer = JobCancelled("cancelled")
    with pytest.raises(JobCancelled):
        rig.render()
    rig.plan_answer = STORYBOARD
    rig.reel_error = JobCancelled("cancelled")
    with pytest.raises(JobCancelled):
        rig.render(clip=CLIP.model_copy(update={"end": 41.0}))
    assert rig.news == []


def test_the_other_styles_never_look_at_the_reel_plan(rig):
    rig.render(style="new")
    assert rig.plans == [] and rig.reels == [] and len(rig.news) == 1


def test_pick_style_accepts_reel():
    assert sp.pick_style("reel", "job", 1) == "reel"


def test_the_pipeline_hands_the_renderer_a_reel_planner(monkeypatch):
    calls, got = [], []
    _scored_meeting(monkeypatch, calls)
    fake = outputs_module.render_short_clip

    def spy(*a, **kw):
        got.append(kw)
        return fake(*a, **kw)

    monkeypatch.setattr(outputs_module, "render_short_clip", spy)
    job = _make_job("job-reel", native_transcript_path="t.vtt")
    pipeline_module.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE, job.error
    assert got and all(k["style"] == "reel" and callable(k["reel_plan"]) for k in got)
    # the storyboard file is never a registered artifact
    assert not any(name.endswith(".json") and "reel_" in name for name in job.artifacts)


# ------------------------------------------------------------------ the planner and its cost


class FakeClaude:
    def __init__(self, model="claude-sonnet-5-5"):
        self.model, self.usage, self.stages = model, LLMUsage(), []

    def start_stage(self, name, max_wall_s):
        self.stages.append((name, max_wall_s))


@pytest.fixture
def fake_plan(monkeypatch):
    """reel.storyboard.plan_reel replaced by a function that 'spends' one call."""
    import reel.storyboard

    seen = []

    def plan_reel(clip, words, word_times, *, caller, min_s=15.0, max_s, notes=""):
        seen.append((caller, max_s))
        caller.usage.calls += 1
        caller.usage.prompt_tokens += 1000
        caller.usage.output_tokens += 200
        return STORYBOARD

    monkeypatch.setattr(reel.storyboard, "plan_reel", plan_reel)
    return seen


def test_the_stage_budget_defaults_to_three_minutes():
    assert get_settings().reels_max_wall_s == 180.0


def test_an_anthropic_job_uses_its_own_caller_and_the_usage_counts_once(monkeypatch, fake_plan):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    get_settings.cache_clear()
    caller, job = FakeClaude(), JobRecord(job_id="j", status=JobStatus.QUEUED, source_path="x.mp4")
    prior = {}
    plan = pipeline_module._reel_planner(job, caller, get_settings(), prior)
    assert plan(CLIP, WORDS, {}, 45.0) is STORYBOARD
    assert fake_plan == [(caller, 45.0)] and caller.stages == [("reels", 180.0)]
    assert job.llm_usage["calls"] == 1 and job.llm_usage["prompt_tokens"] == 1000
    plan(CLIP, WORDS, {}, 45.0)
    assert job.llm_usage["calls"] == 2 and job.llm_usage["output_tokens"] == 400


def test_the_planner_adds_to_what_the_job_already_used(monkeypatch, fake_plan):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    get_settings.cache_clear()
    caller, job = FakeClaude(), JobRecord(job_id="j", status=JobStatus.QUEUED, source_path="x.mp4")
    prior = {"calls": 5, "prompt_tokens": 50_000}  # the decide run's usage
    pipeline_module._reel_planner(job, caller, get_settings(), prior)(CLIP, WORDS, {}, 45.0)
    assert job.llm_usage["calls"] == 6 and job.llm_usage["prompt_tokens"] == 51_000


def test_another_provider_gets_a_sonnet_caller_of_its_own_when_a_key_is_set(monkeypatch):
    from decide.anthropic_client import AnthropicCaller

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    get_settings.cache_clear()
    jobs = FakeClaude("gpt-x")
    own, separate = pipeline_module._reel_caller(jobs, get_settings())
    assert separate is True and isinstance(own, AnthropicCaller) and own.model == "claude-sonnet-5-5"
    assert own.max_output_tokens == get_settings().reels_max_output_tokens
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()
    assert pipeline_module._reel_caller(jobs, get_settings()) == (jobs, False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    get_settings.cache_clear()
    assert pipeline_module._reel_caller(jobs, get_settings()) == (jobs, False)


def test_a_second_model_is_costed_under_its_own_model_not_the_jobs(monkeypatch, fake_plan):
    sonnet = FakeClaude("claude-sonnet-5-5")
    monkeypatch.setattr(pipeline_module, "_reel_caller", lambda caller, settings: (sonnet, True))
    monkeypatch.setattr("decide.gemini_client.llm_model", lambda settings: "gemini-something")
    job = JobRecord(job_id="job9", status=JobStatus.QUEUED, source_path="x.mp4", title="Weekly")
    plan = pipeline_module._reel_planner(job, FakeClaude("gemini-something"), get_settings(), {})
    plan(CLIP, WORDS, {}, 45.0)
    plan(CLIP, WORDS, {}, 45.0)  # planned again (other words in a second render): paid again, so counted again
    assert job.llm_usage == {}  # the job's own usage is not priced at the other model's rate
    assert sonnet.stages == [("reels", 180.0)] * 2
    with db.connect() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM events WHERE job_id='job9' ORDER BY id")]
    assert [r["key"] for r in rows] == ["ai:reel:job9:1", "ai:reel:job9:1#2"] and rows[0]["model"] == "claude-sonnet-5-5" and rows[0]["provider"] == "anthropic"
    assert rows[0]["calls"] == 1 and rows[0]["input_tokens"] == 1000 and rows[0]["usd"] is not None


def test_a_separate_caller_on_the_jobs_own_model_is_counted_in_the_jobs_usage(monkeypatch, fake_plan):
    sonnet = FakeClaude("claude-sonnet-5-5")
    monkeypatch.setattr(pipeline_module, "_reel_caller", lambda caller, settings: (sonnet, True))
    monkeypatch.setattr("decide.gemini_client.llm_model", lambda settings: "claude-sonnet-5-5")
    job, prior = JobRecord(job_id="j", status=JobStatus.QUEUED, source_path="x.mp4"), {"calls": 3}
    pipeline_module._reel_planner(job, FakeClaude(), get_settings(), prior)(CLIP, WORDS, {}, 45.0)
    assert job.llm_usage["calls"] == 4 and prior["calls"] == 4  # a later stage starts from the new total
    with db.connect() as con:
        assert con.execute("SELECT COUNT(*) FROM events WHERE key LIKE 'ai:reel:%'").fetchone()[0] == 0


# ------------------------------------------------------------------ one or two reels


def _j(i, length=9.0):
    start = i * (length + 1.0)
    return SegmentJudgment(index=i, start=start, end=start + length, text=f"s{i}.", decision="keep",
                           removal_category="none", highlight_score=0, highlight_category="none")


def _m(id_, first, score, sa, js):
    return Moment(id=id_, start=js[first].start, end=js[first + 2].end, first_index=first, last_index=first + 2,
                  score=score, category="concept", short_worthy=True, reranked=True, stands_alone=sa)


def _shorts(scores, *, style="reel", per=None, **kw):
    pub_settings.save({"shorts_style": style, **({"shorts_per_meeting": per} if per else {})})
    js = [_j(i) for i in range(120)]
    moments = [_m(k, 10 * k, score, sa, js) for k, (score, sa) in enumerate(scores)]
    return [s.moment_id for s in select_shorts(moments, js, min_s=20, max_s=60, tail_pad_s=0, **kw)]


def test_the_rule_in_one_place():
    first = Moment(id=0, start=0, end=1, first_index=0, last_index=0, score=9, stands_alone=9)
    near = first.model_copy(update={"score": 8.5, "stands_alone": 8})
    assert second_is_as_strong(first, near)
    assert not second_is_as_strong(first, near.model_copy(update={"score": 8.4}), max_gap=0.5)
    assert second_is_as_strong(first, near.model_copy(update={"score": 8.4}))  # the default: at most 1 behind
    assert not second_is_as_strong(first.model_copy(update={"score": 9.5}), near.model_copy(update={"score": 8.4}))
    assert not second_is_as_strong(first, near.model_copy(update={"stands_alone": 7.9}))
    assert not second_is_as_strong(first, near.model_copy(update={"stands_alone": None}))
    low = first.model_copy(update={"score": 7.8, "stands_alone": 9})
    assert not second_is_as_strong(low, low.model_copy(update={"score": 7.7}))  # under 8 whatever the first scored
    unknown = first.model_copy(update={"stands_alone": None})
    assert second_is_as_strong(unknown, near.model_copy(update={"stands_alone": None}))  # no re-rank to judge by


def test_the_default_is_one_reel_and_a_second_only_when_just_as_strong():
    assert pub_settings.DEFAULTS.shorts_per_meeting == 2 and pub_settings.DEFAULTS.shorts_style == "reel"
    assert _shorts([(9, 9), (8.6, 9)]) == [0, 1]
    assert _shorts([(9, 9), (7.9, 9)]) == [0]
    assert _shorts([(9.5, 9), (8.4, 9)]) == [0]
    assert _shorts([(9, 9), (8.8, 7.5)]) == [0]
    assert _shorts([(9, 9)]) == [0]
    assert _shorts([]) == []


def test_a_weak_second_does_not_block_a_strong_third():
    assert _shorts([(9, 9), (8.7, 7), (8.6, 9)], per=3) == [0, 2]


def test_with_a_higher_cap_every_short_after_the_first_must_be_as_strong():
    assert _shorts([(9.4, 9), (8.9, 9), (8.6, 9), (8.2, 9)], per=5) == [0, 1, 2]


def test_other_styles_are_unchanged():
    for style in ("alternate", "new", "classic"):
        assert _shorts([(9, 9), (7.2, 7.5)], style=style, per=2) == [0, 1]


def test_a_reel_is_never_longer_than_the_standard_maximum():
    js = [_j(i) for i in range(60)]
    long_moment = Moment(id=0, start=0, end=js[7].end, first_index=0, last_index=7, score=9, category="concept",
                         short_worthy=True, reranked=True, stands_alone=9)  # 79 s of talk
    pub_settings.save({"shorts_style": "alternate"})
    (long_one,) = select_shorts([long_moment], js, min_s=20, max_s=60, long_max_s=100, tail_pad_s=0)
    assert long_one.length_type == "long"
    pub_settings.save({"shorts_style": "reel"})
    shorts = select_shorts([long_moment], js, min_s=20, max_s=60, long_max_s=100, tail_pad_s=0)
    assert all(s.length_type == "standard" and s.end - s.start <= 60 for s in shorts)


# ------------------------------------------------------------------ settings


def test_saved_style_and_count_move_to_the_new_defaults_once_but_other_release_choices_stay():
    files.write_json(files.state_dir() / "prefs.json", {"publishing": {
        "_rules_version": 6, "shorts_style": "classic", "shorts_per_meeting": 5, "min_gap_hours": 3.0}})
    now = pub_settings.current()
    assert (now.shorts_style, now.shorts_per_meeting) == ("reel", 2)
    assert now.min_gap_hours == 3.0  # saved under the version-3 rules: stays
    pub_settings.save({"shorts_style": "classic", "shorts_per_meeting": 5})  # a choice made now sticks
    again = pub_settings.current()
    assert (again.shorts_style, again.shorts_per_meeting, again.min_gap_hours) == ("classic", 5, 3.0)
    assert pub_settings.RULES_VERSION == 7


def test_the_page_can_choose_reel_and_nothing_else_new():
    assert pub_settings.save({"shorts_style": "reel"}).shorts_style == "reel"
    with pytest.raises(ValueError):
        pub_settings.save({"shorts_style": "bogus"})


def test_two_reels_a_meeting_fit_a_normal_week():
    assert pub_settings.capacity_warning(pub_settings.DEFAULTS) is None
