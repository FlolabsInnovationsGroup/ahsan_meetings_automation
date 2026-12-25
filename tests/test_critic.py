"""The second opinion (reel/critic.py), the two openings of the re-rank, and which
model does what. The AI is a fake; the words are invented."""

import json
from types import SimpleNamespace

import pytest

import pipeline as pipeline_module
from core.config import get_settings
from core.errors import JobCancelled
from core.models import JobRecord, JobStatus, Moment, SegmentJudgment, Word
from costs import db
from decide import gemini_client
from decide.anthropic_client import AnthropicCaller, request_params
from decide.gemini_client import LLMUsage, parse_rerank_lines
from decide.pricing import MODELS, PRICES
from decide.prompts import rerank_prompt
from edl.highlights import ranked_shorts
from publish import settings as pub_settings
from reel import critic as critic_module
from reel.critic import Critic, judge
from reel.model import Board, Item, Storyboard
from reel.storyboard import NotForReel, _tokens, trim
from tests.test_quality_bar import _manifest, _rerank, _run, shorts  # noqa: F401  (fixture)
from tests.test_reel_storyboard import answer, meeting, plan
from tests.test_reel_wiring import STORYBOARD, Rig


def said(**changes):
    return {"about": "How a cache works.", "unclear": "", "stops": [], "opening": 4, "alone": 4, "payoff": 3, "takeaway": 3,
            "concrete": 3, "verdict": "pass", "start": 0, "end": 0, **changes}


WEAK = said(opening=1, alone=2, payoff=2, takeaway=1, concrete=1, verdict="drop", unclear="'the thing' is never named")


def cfg(**changes):
    return pub_settings.save(changes) if changes else pub_settings.current()


# ------------------------------------------------------------------ what an answer means


def test_the_owners_marks_decide_what_passes():
    good = judge(said(), cfg())
    assert (good.state, good.percent, good.reason) == ("pass", 88, "")
    weak = judge(WEAK, cfg())
    assert weak.state == "drop" and weak.reason == "opens too slowly for a stranger"
    # one of the first three under the lowest mark: no pass, whatever the total and the verdict say
    assert judge(said(payoff=2), cfg()).reason == "never gets to its point"
    assert judge(said(payoff=2), cfg(critic_min_part=2)).state == "pass"
    assert judge(said(takeaway=0, concrete=0), cfg()).state == "drop"  # 65%
    assert judge(said(takeaway=0, concrete=0), cfg(critic_pass_pct=60)).state == "pass"
    assert judge(said(takeaway=0, concrete=0), cfg(critic_pass_pct=70, critic_weight_takeaway=0, critic_weight_concrete=0)
                 ).state == "pass"
    stopped = judge(said(stops=["Changed", "nonsense"]), cfg())
    assert stopped.state == "drop" and stopped.stops == ["changed"] and "words were cut out" in stopped.reason
    assert judge(said(verdict="fix", start=5, end=20), cfg()).state == "fix"
    assert judge(said(verdict="fix", start=5, end=20, stops=["private"]), cfg()).state == "drop"
    with pytest.raises(ValueError):
        judge({**said(), "opening": None}, cfg())
    with pytest.raises(ValueError):
        cfg(**{f"critic_weight_{p}": 0 for p in critic_module.PARTS})


def test_notes_for_other_programs_hold_none_of_the_critics_own_words():
    v = judge({**WEAK, "about": "Mira's salary", "unclear": "Mira"}, cfg())
    assert "Mira" not in v.note() and "opens too slowly" in v.note() and v.about == "Mira's salary"


# ------------------------------------------------------------------ the question and the call


class FakeAI:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def generate(self, system, contents, schema=None):
        self.calls.append((system, contents, schema))
        got = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(got, Exception):
            raise got
        return SimpleNamespace(text=got if isinstance(got, str) else json.dumps(got), finish_reason="STOP")


def make(tmp_path, *answers, allowed=lambda: True, **settings):
    ai = FakeAI(*answers)
    return Critic(cfg(**settings), tmp_path, model="m", call=lambda key, fn: fn(ai), allowed=allowed), ai


def reel():
    clip, words, times, _, _ = meeting()
    storyboard, *_ = plan(answer(keep=[[1, 16], [27, 35]]))
    return clip.model_copy(update={"title": "How it checks itself"}), storyboard, words, times


def test_the_critic_sees_only_what_a_stranger_gets(tmp_path):
    clip, storyboard, words, times = reel()
    critic, ai = make(tmp_path, said())
    got, verdict = critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)
    assert got is storyboard and verdict.state == "pass" and verdict.note() == ""
    ((_, contents, schema),) = ai.calls
    assert "1:How 2:does 3:the" in contents and "25:idle" in contents  # numbered anew: only the kept words
    cut = contents.split("<cut>")[1]
    assert "switches the heater on" in cut and "switches the heater" not in contents.split("<cut>")[0].split("<words>")[1]
    assert "How does it check itself?" in contents and "Read, compare, act" in contents and "How it checks itself" in contents
    assert "Maya" not in contents and "1 person speaks" in contents and "not shown" in contents
    # in the order the model has to think: what it is about first, the verdict after the marks
    assert list(schema["properties"])[:3] == ["about", "unclear", "stops"]
    assert list(schema["properties"]).index("verdict") > list(schema["properties"]).index("concrete")


def test_the_same_words_are_judged_once(tmp_path):
    clip, storyboard, words, times = reel()
    critic, ai = make(tmp_path, WEAK)
    critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)
    again, ai2 = make(tmp_path, said())
    _, verdict = again.reel(clip, storyboard, words, times, min_s=3, max_s=60)
    assert verdict.state == "drop" and len(ai.calls) == 1 and ai2.calls == []
    # the marks are kept, not the verdict: the owner's new pass mark counts at once
    easy, _ = make(tmp_path, said(), critic_pass_pct=0, critic_min_part=0)
    assert easy.reel(clip, storyboard, words, times, min_s=3, max_s=60)[1].percent == verdict.percent


@pytest.mark.parametrize("broken", [RuntimeError("down"), "not json", {"about": "only that"}])
def test_a_failed_call_means_not_checked_never_a_stop(tmp_path, broken):
    clip, storyboard, words, times = reel()
    critic, _ = make(tmp_path, broken, critic_mode="decide")
    got, verdict = critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)
    assert got is storyboard and verdict.state == "not_checked" and verdict.reason
    critic, _ = make(tmp_path, JobCancelled("stop"))
    with pytest.raises(JobCancelled):
        critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)


def test_the_number_of_calls_and_the_budget_have_limits(tmp_path):
    critic, ai = make(tmp_path, said(), critic_max_calls=2)
    states = [critic.topic(n, "A title", "", f"words {n} are said here").state for n in range(3)]
    assert states == ["pass", "pass", "not_checked"] and len(ai.calls) == 2
    critic, ai = make(tmp_path, said(), allowed=lambda: False)
    assert "budget" in critic.topic(9, "A title", "", "other words").reason and ai.calls == []


# ------------------------------------------------------------------ advise and decide


def test_advise_changes_nothing(tmp_path):
    clip, storyboard, words, times = reel()
    for data in (WEAK, said(verdict="fix", start=7, end=16)):
        critic, _ = make(tmp_path / str(data["verdict"]), data)
        got, verdict = critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)
        assert got is storyboard and verdict.decided is False and verdict.note()


def test_decide_applies_the_one_fix(tmp_path):
    clip, storyboard, words, times = reel()
    critic, ai = make(tmp_path, said(verdict="fix", start=1, end=16), critic_mode="decide")
    got, verdict = critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)
    assert verdict.decided and len(ai.calls) == 1  # one fix, no second question
    toks = _tokens(clip, words, times)
    left = [t.text for t in toks if any(a <= (t.start + t.end) / 2 < b for a, b in got.keep)]
    assert " ".join(left) == "How does the system check itself It reads the room then compares it to the target"
    assert got.keep[-1][1] < storyboard.keep[-1][1] and got.hook == storyboard.hook
    # "It reads the room" leans on the sentence before it: that fix can't be made
    critic, _ = make(tmp_path / "b", said(verdict="fix", start=7, end=25), critic_mode="decide")
    with pytest.raises(NotForReel):
        critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)


def test_decide_turns_down_what_does_not_pass(tmp_path):
    clip, storyboard, words, times = reel()
    critic, _ = make(tmp_path, WEAK, critic_mode="decide")
    with pytest.raises(NotForReel, match="opens too slowly"):
        critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)
    # a fix that leaves too little is no fix
    critic, _ = make(tmp_path / "b", said(verdict="fix", start=1, end=2, opening=1), critic_mode="decide")
    with pytest.raises(NotForReel):
        critic.reel(clip, storyboard, words, times, min_s=8, max_s=60)


@pytest.mark.parametrize("bad", [
    {**dict.fromkeys(critic_module.PARTS, 0), "stops": ["changed", "screen"]},
    dict.fromkeys(critic_module.PARTS, 0), {"stops": ["changed"]}, {"stops": ["orphan", "status"]}, {"alone": 1},
    {"takeaway": 0, "concrete": 0, "alone": 3},
])
def test_a_trim_is_no_way_round_what_a_trim_cannot_cure(tmp_path, bad):
    clip, storyboard, words, times = reel()
    settings = {"critic_mode": "decide", "critic_pass_pct": 75}
    critic, _ = make(tmp_path, said(verdict="fix", start=1, end=16, **bad), **settings)
    with pytest.raises(NotForReel):
        critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)
    # a slow start and a loose end are what it is for
    critic, _ = make(tmp_path / "b", said(verdict="fix", start=1, end=16, opening=1, payoff=1, stops=["unfinished"]), **settings)
    assert critic.reel(clip, storyboard, words, times, min_s=3, max_s=60)[1].decided
    # a topic cut can't be trimmed at all: its marks decide
    critic, _ = make(tmp_path / "c", said(verdict="fix", start=1, end=16, opening=0), **settings)
    assert critic.topic(1, "A title", "", "some words").state == "drop"


def test_a_shorter_plan_shows_nothing_that_is_no_longer_said():
    clip, words, _, _, _ = meeting(text=["The pump ran at 40 percent.", "We gave it a second valve and a filter.",
                                         "The valve closes and the filter stays clean."])
    toks = _tokens(clip, words, None)
    at = {t.text.strip("."): t.start for t in toks}
    storyboard = Storyboard(keep=[(clip.start, clip.end)], hook="40 percent", takeaway="Now at 40 percent", boards=[
        Board("number", at["The"], [], title="pump speed", value="40"),
        Board("list", at["valve"], [Item("valve", at["valve"]), Item("filter", at["filter"])]),
    ])
    first = next(i for i, t in enumerate(toks) if t.text == "We")
    short = trim(storyboard, clip, toks, first, len(toks) - 1, min_s=2, max_s=60)
    assert short.hook == "" and short.takeaway == ""  # nobody says forty any more
    assert [b.kind for b in short.boards] == ["list"] and short.boards[0].start >= short.keep[0][0]
    with pytest.raises(NotForReel):
        trim(storyboard, clip, toks, 0, 1, min_s=8, max_s=60)


# ------------------------------------------------------------------ in the render and the job


def test_the_verdict_goes_on_the_reel(monkeypatch, tmp_path):
    rig = Rig(monkeypatch, tmp_path)

    class Asked:
        def __init__(self, data, decided=False):
            self.verdict = judge(data, cfg())
            self.verdict.decided = decided

        def reel(self, clip, storyboard, words, word_times, *, min_s, max_s):
            return storyboard, self.verdict

    got = rig.render(critic=Asked(WEAK))
    assert got.quality_state == "warn" and got.critic["state"] == "drop" and got.critic["unclear"]
    assert got.quality_notes == ["the second opinion would not post it: it opens too slowly for a stranger"]
    assert rig.reels[0]["storyboard"] == STORYBOARD  # rendered as planned
    good = rig.render(critic=Asked(said()))
    assert good.quality_state == "" and good.quality_notes == [] and good.critic["percent"] == 88
    assert rig.render().critic == {}
    assert rig.render(critic=Asked(WEAK), plain_reason="is only news about who did what").critic == {}


def test_what_the_critic_cut_off_is_not_shown_when_the_reel_can_not_be_made(monkeypatch, tmp_path):
    """The standard look would have the whole moment again."""
    rig = Rig(monkeypatch, tmp_path)
    verdict = judge(said(verdict="fix", start=1, end=16, opening=1), cfg())
    verdict.decided = True
    asked = SimpleNamespace(reel=lambda clip, storyboard, *a, **k: (storyboard, verdict))
    rig.reel_error = RuntimeError("no picture")
    with pytest.raises(NotForReel, match="opens too slowly"):
        rig.render(critic=asked)


def test_a_reel_the_critic_drops_gives_way_to_the_spare_and_without_one_there_is_none(shorts, monkeypatch):  # noqa: F811
    """`decide`: what the critic raises is handled like the plan's own no."""
    pub_settings.save({"shorts_per_meeting": 1, "critic_mode": "decide"})
    _rerank(monkeypatch, [9, 8, 7, 3, 3])
    shorts.no = {"m0": critic_module.WEAK["payoff"]}
    job = _run()
    assert shorts.asked == [("m0", 1), ("m1", 1)] and _manifest(job)["shorts"][0]["title"] == "m1"
    shorts.no = {f"m{k}": critic_module.WEAK["payoff"] for k in range(5)}
    job = _run("crit-2")
    assert job.no_short_reason == "No reel: 3 moments were tried. The best one never gets to its point."
    assert not any(name.startswith("shorts/") for name in job.artifacts)


def test_what_gives_something_away_is_not_made_plain_either(shorts, monkeypatch):  # noqa: F811
    pub_settings.save({"reel_no_plan": "plain", "critic_mode": "decide"})
    _rerank(monkeypatch, [9, 8, 3, 3, 3])
    shorts.no = {"m0": critic_module.STOPS["private"], "m1": critic_module.WEAK["alone"]}
    _run()
    assert shorts.plain == ["needs the meeting to make sense"] and shorts.asked[-1][0] == "m1"
    shorts.no = {"m0": critic_module.STOPS["private"], "m1": critic_module.STOPS["private"]}
    shorts.plain.clear()
    job = _run("crit-3")
    assert shorts.plain == [] and "private" in job.no_short_reason


def test_a_topic_cut_is_judged_by_its_start(tmp_path, monkeypatch):
    from tests.test_topic_render import CHAPTERS, _fixture

    deliver, job, inp, out, calls, _ = _fixture(tmp_path, monkeypatch)
    words = [Word(word=f"Sentence {k} of the topic.", start=10 + 5 * k, end=14 + 5 * k, speaker="A") for k in range(30)]
    critic, ai = make(tmp_path, WEAK)
    inp.render.critic = critic
    (row,) = deliver._topic_cuts(job, inp, out, CHAPTERS, words)
    assert row["critic"]["state"] == "drop" and any("would not post it" in w for w in job.warnings)
    assert "Why the sensors drift" in ai.calls[0][1] and "Sentence 25" not in ai.calls[0][1]  # the first minute only
    pub_settings.save({"critic_mode": "decide"})
    critic.cfg = SimpleNamespace(**{**critic.cfg.__dict__, "critic_mode": "decide"})
    made = len(calls)
    assert deliver._topic_cuts(job, inp, out, CHAPTERS, words) == [] and len(calls) == made
    assert job.artifacts["topic/topic_01.mp4"].status == "skipped"


# ------------------------------------------------------------------ the re-rank


def _js(*texts):
    return [SegmentJudgment(index=i, start=10.0 * i, end=10.0 * i + 9, text=t, decision="keep") for i, t in enumerate(texts)]


def test_the_reason_comes_before_the_score_in_the_question():
    prompt = rerank_prompt("learning", "useful")
    assert "<id>|<why>|<score>|" in prompt and prompt.index("- why:") < prompt.index("- score 0-10")
    assert "404:9,402:5" in prompt


def test_the_best_offered_opening_is_picked_by_code():
    js = _js("Setup.", "So this is it.", "Redis cut our latency in half.", "Which is good.", "The end.")
    line = "0|Shows one change that cut latency.|8|arch|0|4|y|Redis and latency|Redis cut latency|9|3:10,0:5,2:9,9:10"
    (item,) = parse_rerank_lines(line)
    assert (item["s"], item["k"], item["hk"], item["sa"]) == (8, "Shows one change that cut latency.", "Redis cut latency", 9)
    m = gemini_client._apply_rerank(Moment(id=0, start=0, end=49, first_index=0, last_index=4, score=5), item, js, 0)
    # line 3 scored best but leans on the line before it; line 9 is outside the clip
    assert m.openings == [(20.0, 9.0), (0.0, 5.0), (30.0, 10.0)] and m.short_start == 20.0
    # the best one leaves too little: the next best is taken
    m = m.model_copy(update={"category": "concept", "raw_score": 9.0, "score": 9.0, "openings": [(40.0, 9.0), (20.0, 5.0)],
                             "short_start": 40.0})
    (clip,), _ = ranked_shorts([m], js, min_s=20, max_s=60)
    assert clip.start == 20.0


def test_answers_of_the_first_version_are_still_read():
    (item,) = parse_rerank_lines("12|8|arch|402|409|y|Moving the session store to Redis|Cuts latency.|Redis cut our latency|8|404")
    assert (item["s"], item["k"], item["ss"]) == (8, "Cuts latency.", 404)
    (item,) = parse_rerank_lines("3||4|idea|1|2|n|A title|-|x|-")
    assert (item["k"], item["hk"], item["sa"], item["op"]) == ("", None, None, [])


# ------------------------------------------------------------------ which model does what


@pytest.fixture
def claude(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_every_job_of_the_ai_can_have_its_own_model(claude):
    assert gemini_client.LazyCaller().model == gemini_client.make_texts_caller().model == "claude-sonnet-5-5"
    pub_settings.save({"ai_model": "claude-opus-5-6", "texts_model": "claude-haiku-5-5", "critic_model": "claude-sonnet-5-6"})
    assert gemini_client.LazyCaller().model == gemini_client.make_caller().model == "claude-opus-5-6"
    assert gemini_client.model_of("reel") == "claude-opus-5-6"
    assert gemini_client.make_texts_caller().model == "claude-haiku-5-5"
    main = SimpleNamespace(model="claude-opus-5-6")
    assert pipeline_module._reel_caller(main, get_settings()) == (main, False)
    own, separate = pipeline_module._reel_caller(main, get_settings(), "critic")
    assert separate and isinstance(own, AnthropicCaller) and own.model == "claude-sonnet-5-6"
    with pytest.raises(ValueError):
        pub_settings.save({"ai_model": "claude-unknown-9"})


def test_a_model_without_a_price_or_known_settings_cannot_be_chosen():
    assert set(MODELS) <= set(PRICES)
    for model in MODELS:
        params = request_params(model, "s", "c", {"type": "object"}, max_output_tokens=3000)
        assert params["output_config"]["format"]["type"] == "json_schema"
        assert "disabled" not in json.dumps(params.get("thinking", {}))
        if params["output_config"].get("effort"):  # it thinks, which counts as output
            assert params["output_config"]["effort"] == "low" and params["max_tokens"] == 8000
        else:
            assert params["max_tokens"] == 3000


def test_the_critics_call_is_costed_under_its_own_model(claude, monkeypatch, tmp_path):
    pub_settings.save({"critic_model": "claude-opus-5-6"})

    class Paid(FakeAI):
        model = "claude-opus-5-6"
        usage = LLMUsage()

        def start_stage(self, *a):
            pass

        def generate(self, *a):
            self.usage.calls += 1
            self.usage.prompt_tokens += 1000
            self.usage.output_tokens += 100
            return super().generate(*a)

    monkeypatch.setattr(pipeline_module, "_reel_caller", lambda caller, settings, what="reel": (Paid(said()), True))
    job = JobRecord(job_id="j1", status=JobStatus.QUEUED, title="Cache Weekly")
    critic = pipeline_module._critic(job, tmp_path, SimpleNamespace(model="claude-sonnet-5-5", usage=LLMUsage()), get_settings(), {})
    assert critic.model == "claude-opus-5-6"
    critic.topic(1, "T", "", "some words")
    with db.connect() as con:
        row = dict(con.execute("SELECT * FROM events WHERE job_id='j1'").fetchone())
    assert row["key"] == "ai:critic:j1:topic:1" and row["model"] == "claude-opus-5-6" and row["usd"] == pytest.approx(0.006)
    pub_settings.save({"critic_mode": "off"})
    assert pipeline_module._critic(job, tmp_path, SimpleNamespace(model="x"), get_settings(), {}) is None


# ------------------------------------------------------------------ the small check of the prompts


def test_the_mini_check_of_the_prompts_runs_and_notices_mistakes():
    from tools.prompt_eval.mini import run_mini

    cases = run_mini.load()
    assert len(cases) == 6 and {"conf", "conf?"} <= {x[2] for c in cases.values() for x in c["lines"]}
    for name, case in cases.items():
        got = run_mini.score(case, run_mini.FakeAI(case["lines"], case["short"], case["opening"]))
        assert got["points"] == 100, (name, got["wrong"])
    case = cases["cache"]
    labels = [[s, t, {"conf": "k", "r": "k"}.get(label, label)] for s, t, label in case["lines"]]
    worse = run_mini.score(case, run_mini.FakeAI(labels, False, []))
    assert worse["wrong"]["private_missed"] == [9] and worse["wrong"]["kept_but_must_go"] and worse["wrong"]["short_wrong"]
    assert worse["points"] < 80


def test_the_mini_check_of_the_texts_notices_a_wrong_chapter_and_a_forbidden_line(capsys):
    from tools.prompt_eval.mini import run_mini

    words, starts = run_mini.one_meeting(run_mini.load())
    assert len(starts) == 6 and "eleven thousand" not in " ".join(w.word for w in words)  # what is private is gone by then
    good = "This video covers how a slow page became fast. It is useful for engineers.\n\nWhat we cover:\n" + (
        "- A cache keeps the first answer, so the database is asked once\n" * 9)
    fine = run_mini.write_texts(run_mini.FakeWriter(starts, good))
    assert not (fine["missed"] or fine["elsewhere"] or fine["taken_out"]) and len(fine["chapters"]) == 6
    bad = good + "- Mira shows the board\n- It costs $11,000 a month\n"
    worse = run_mini.write_texts(run_mini.FakeWriter([*starts[:2], starts[2] + 4, *starts[4:]], bad))
    assert worse["missed"] == starts[2:4] and worse["elsewhere"] == [starts[2] + 4]
    assert worse["taken_out"] == ["- Mira shows the board", "- It costs $11,000 a month"] and worse["text"] == fine["text"]
    run_mini.show_texts(worse, fine)
    said = capsys.readouterr().out
    assert "subjects without a chapter: 2 (was 0)" in said and "lines taken out or put right: 2 (was 0)" in said


def test_the_mini_check_can_try_shorter_answers(monkeypatch):
    from decide import gemini_client, prompts
    from tools.prompt_eval.mini import run_mini

    for module, name in ((prompts, "JUDGE_TEMPLATE"), (prompts, "PRIVATE_TEMPLATE"), (gemini_client, "RETRY_NOTE")):
        monkeypatch.setattr(module, name, getattr(module, name))  # put back after this test
    before = prompts.judge_prompt("x", {"pay": "salaries"})
    run_mini.short_answers()  # stops when a passage it replaces is no longer there
    after = prompts.judge_prompt("x", {"pay": "salaries"})
    assert "or ->" in before and "or ->" not in after + gemini_client.RETRY_NOTE and " -\"" not in after
    lines = "312 r 0 fill -\n313 k 6 - arch\n314 k 1 - -\n315 r 0 conf:pay -\n316 k 5 conf:client? idea"
    short = "\n".join(line.replace(" -", "") for line in lines.splitlines())
    assert "-" not in short and gemini_client.parse_judge_lines(short) == gemini_client.parse_judge_lines(lines)
