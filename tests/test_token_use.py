"""What each AI step costs in tokens: the requests as they go out (a stand-in answers), for an
invented meeting of an hour. Tokens are characters divided by 3.5, close enough for a limit.

Three rules are kept here. What two calls in a row share is the same byte for byte and marked
for the cache, and only that. No request grows without somebody noticing. The same question
is not paid for twice."""

import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import anthropic
import httpx2
import pytest

import deliver
import outputs
import pipeline
from core.config import get_settings
from core.models import (
    ArtifactInfo,
    JobRecord,
    JobStatus,
    Moment,
    Segment,
    SegmentJudgment,
    ShortClip,
    Word,
)
from decide import gemini_client
from decide.anthropic_client import AnthropicCaller
from decide.chapters import ChapterResult, generate_chapters
from decide.gemini_client import judge_segments, rerank_moments
from decide.prompts import short_names
from decide.reuse import Once, Shared
from publish import describe, longdesc, thumbdesign, translate
from publish import settings as pub_settings
from reel.critic import Critic
from reel.model import Storyboard
from reel.storyboard import plan_reel
from report.text import clean_lines, write_clean_transcript
from slice.pipeline import _reel_storyboard
from tests.test_pipeline import _fake_media, _make_job, _patch_common
from tests.test_reel_storyboard import meeting as reel_meeting

MODEL = "claude-sonnet-5-5"
LEAST = 512  # tokens a text needs before Claude keeps it ready
SAID = ("So what we saw last week is that the start page asks the database for the same thing again and again.",
        "A cache keeps the first answer, so everybody after that gets it at once.", "What happens when the data changes?",
        "Then we throw that one answer away and ask again, and the page stays fast.", "Okay, thanks.",
        "In our tests the page went from two seconds to a tenth of a second.",
        "The second sensor on the board notices when the first one lies, and then it asks a person.",
        "Can everybody see my screen now?", "The export stopped because the disk was full, so we delete the old files after a week.",
        "I would like to test that with real data next week.", "Right.")


def meeting(n: int = 640) -> list[Segment]:
    """An hour: 640 sentences, about 8,300 words, four speakers."""
    out, at = [], 0.0
    for i in range(n):
        text = SAID[i % len(SAID)]
        out.append(Segment(speaker=("Mira", "Theo", "Ines", "Jonas")[i // 5 % 4], start=at, end=at + 0.4 * len(text.split()), text=text))
        at = round(out[-1].end + 0.3, 2)
    return out


def tokens(body: dict) -> int:
    schema = body.get("output_config", {}).get("format", {})
    return round(len(json.dumps([body["system"], body["messages"], schema], ensure_ascii=False)) / 3.5)


def marked(body: dict) -> list[str]:
    """The texts of a request that are kept ready for the next one, in order."""
    blocks = [*body["system"], *(b for m in body["messages"] if isinstance(m["content"], list) for b in m["content"])]
    return [b["text"] for b in blocks if "cache_control" in b]


def begins(body: dict) -> str:
    """Everything up to the last mark, as the provider compares it with the call before."""
    parts = [json.dumps(body.get("output_config", {}).get("format", {}))]
    kept = parts[:]
    for b in [*body["system"], *body["messages"][0]["content"]] if isinstance(body["messages"][0]["content"], list) else body["system"]:
        parts.append(b["text"])
        if "cache_control" in b:
            kept = parts[:]
    return "\0".join(kept)


class API:
    """The Messages API: `answer(user text)` says what comes back; `bodies` holds what was asked."""

    def __init__(self) -> None:
        self.bodies: list[dict] = []
        self.answer = lambda text: "ok"

    def __call__(self, request) -> httpx2.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        content = body["messages"][0]["content"]
        text = content if isinstance(content, str) else "\n\n".join(b["text"] for b in content)
        return httpx2.Response(200, json={
            "id": "m", "type": "message", "role": "assistant", "model": body["model"], "stop_reason": "end_turn",
            "content": [{"type": "text", "text": self.answer(text)}], "usage": {"input_tokens": 10, "output_tokens": 5}})

    def caller(self) -> AnthropicCaller:
        return AnthropicCaller("sk-ant-none", MODEL, 100_000, http_client=anthropic.DefaultHttpxClient(
            transport=httpx2.MockTransport(self)))


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-none")
    get_settings.cache_clear()
    api = API()
    monkeypatch.setattr(gemini_client, "make_caller", api.caller)
    monkeypatch.setattr(describe, "_posted_titles", set)
    return api


def judged(contents: str) -> str:
    lines = re.findall(r"^\[(\d+)\]", contents.split("JUDGE:", 1)[1].split("CONTEXT", 1)[0], re.MULTILINE)
    return "\n".join(f"{n} k {6 if int(n) % 40 < 6 else 1} - -" for n in lines)


def chaptered(contents: str) -> str:
    lines = [int(n) for n in re.findall(r"^(\d+) ", contents.partition("</transcript>")[0], re.MULTILINE)]
    return "\n".join(f"{n}|Chapter {k} on caching" for k, n in enumerate(lines[:: max(1, len(lines) // 9)][:9]))


def ranked(contents: str) -> str:
    return "\n".join(f"{i}|It explains how a cache works.|7|idea|{a}|{b}|y|How a cache works|the first answer|8|{a}:8"
                     for i, a, b in re.findall(r"^#(\d+) core (\d+)-(\d+)", contents, re.MULTILINE))


BODY = ("This video covers how a slow start page became fast. It is useful for people who run services.\n\nWhat we cover:\n"
        + "- Why the page asked the database for the same thing again and again\n" * 12)


# ------------------------------------------------------------------ the marks


def test_only_what_the_next_call_repeats_is_marked():
    asked = API()
    caller = asked.caller()
    caller.generate("the rules", "a question")
    caller.generate(Once("the rules"), "a question")
    caller.generate(Once("a little"), Shared("the meeting", "a question"))
    every, once, shared = asked.bodies
    assert marked(every) == ["the rules"] and marked(once) == [] and marked(shared) == ["the meeting"]
    assert every["messages"] == once["messages"] and every["system"][0]["text"] == once["system"][0]["text"]
    assert [b["text"] for b in shared["messages"][0]["content"]] == ["the meeting", "a question"]
    assert Shared("the meeting", "a question") == "the meeting\n\na question"  # any other provider sees one text


# ------------------------------------------------------------------ choosing


def test_judging_sends_its_rules_once_and_then_reads_them(api):
    api.answer = judged
    judge_segments(meeting(), caller=api.caller())
    assert len(api.bodies) == 11  # 640 sentences in chunks of 60
    assert len({begins(b) for b in api.bodies}) == 1
    assert LEAST < len(marked(api.bodies[0])[0]) / 3.5 < 2600
    assert max(tokens(b) for b in api.bodies) < 4600


def test_the_owners_notes_are_sent_with_every_chunk_but_paid_for_once(api):
    api.answer = judged
    judge_segments(meeting(180), caller=api.caller(), notes="Look for what we learned about caches. " * 30)
    assert len(api.bodies) == 3 and len({begins(b) for b in api.bodies}) == 1
    assert [t.startswith("<owner_notes>") for t in marked(api.bodies[2])] == [False, True]


def test_the_ai_reads_first_names_only(api):
    """Zoom's display names stand at every change of speaker, and no surname has to leave the server for this."""
    assert short_names(["Maya Lopez", "", "Sam Lee", "Sam Hill", "Dr. Chen", "J Fox", "SPEAKER_01", "Theo", "Maya Lopez"]) == {
        "Maya Lopez": "Maya", "Sam Lee": "Sam Lee", "Sam Hill": "Sam Hill", "Dr. Chen": "Dr. Chen", "J Fox": "J Fox",
        "SPEAKER_01": "SPEAKER_01", "Theo": "Theo"}
    said = [s.model_copy(update={"speaker": "Maya Lopez" if s.speaker == "Mira" else s.speaker}) for s in meeting(180)]
    api.answer = judged
    js = judge_segments(said, caller=api.caller())
    api.answer = lambda text: ""
    rerank_moments(moments(js, 5), js, caller=api.caller())
    sent = json.dumps(api.bodies)
    assert "Maya: " in sent and "Lopez" not in sent
    assert {j.speaker for j in js} == {"Maya Lopez", "Theo", "Ines", "Jonas"}  # what we keep has the whole name


def moments(js, n):
    return [Moment(id=k, start=js[k * 15].start, end=js[k * 15 + 4].end, first_index=k * 15, last_index=k * 15 + 4, score=6.0,
                   category="concept", peak_index=k * 15 + 1) for k in range(n)]


def test_the_rerank_marks_nothing_because_it_asks_once(api):
    js = [SegmentJudgment(index=i, start=s.start, end=s.end, speaker=s.speaker, text=s.text, decision="keep")
          for i, s in enumerate(meeting())]
    api.answer = ranked
    for _ in range(2):
        assert rerank_moments(moments(js, 40), js, caller=api.caller()).ok
    first, second = api.bodies
    assert marked(first) == [] and first["system"] == second["system"]
    assert tokens(first) < 12_500


# ------------------------------------------------------------------ the reels

REEL = {"ok": True, "no": "", "hook": "Why is it slow?", "takeaway": "Keep the first answer", "keep": [[1, 60]], "boards": []}
MARKS = {"about": "A cache.", "unclear": "", "stops": [], "opening": 3, "alone": 3, "payoff": 3, "takeaway": 3, "concrete": 3,
         "verdict": "pass", "start": 0, "end": 0}


def test_a_reel_and_its_second_opinion_stay_small(api, tmp_path):
    words = [Word(word=s.text, start=s.start, end=s.end, speaker=s.speaker) for s in meeting(60)]
    caller = api.caller()
    critic = Critic(pub_settings.current(), tmp_path, model=MODEL, call=lambda key, ask: ask(caller), allowed=lambda: True)
    for n, first in enumerate((0, 12), 1):
        clip = ShortClip(index=n, moment_id=n, start=words[first].start, end=words[first + 9].end, score=8, title="A fast page")
        api.answer = lambda text: json.dumps(REEL)
        storyboard = plan_reel(clip, words, None, caller=caller, max_s=55)
        api.answer = lambda text: json.dumps(MARKS)
        critic.reel(clip, storyboard, words, None, min_s=10, max_s=55)
    plan, opinion, plan2, opinion2 = api.bodies
    assert begins(plan) == begins(plan2) and marked(plan)  # the next best moment is planned at once when one is refused
    assert opinion["system"] == opinion2["system"] and opinion["output_config"] == opinion2["output_config"]
    assert marked(opinion) == []  # a whole render lies between two of them
    assert tokens(plan) < 2500 and tokens(opinion) < 1500


# ------------------------------------------------------------------ the finished video


def clean_words(n=600):
    return [Word(word=s.text, start=s.start, end=s.end, speaker=s.speaker) for s in meeting(n)]


def folder(job_id="t1", said=SAID * 50):
    path = get_settings().jobs_dir / job_id
    path.mkdir(parents=True, exist_ok=True)
    (path / "transcript_clean.json").write_text(json.dumps({"lines": [
        {"text": t, "section": "meeting", "speaker": "Mira", "start": i, "end": i + 1} for i, t in enumerate(said)]}), encoding="utf-8")
    (path / "manifest.json").write_text(json.dumps({"job_id": job_id, "shorts": [], "highlights": [
        {"title": "How a cache makes a page fast", "text": " ".join(SAID), "source_start": 1, "source_end": 9}]}), encoding="utf-8")
    (path / "selection.json").write_text(json.dumps({"moments": [
        {"title": "How a cache makes a page fast", "score": 9.0, "in_highlights": True}, {"title": "Not in the reel", "score": 9.5}]}),
        encoding="utf-8")
    return path


def a_job(job_id="t1", **more) -> JobRecord:
    return JobRecord(job_id=job_id, status=JobStatus.DONE, title="Web team meeting", meeting_date="2026-11-04", **more)


def test_the_long_description_reads_the_meeting_the_chapters_have_just_sent(api, tmp_path):
    folder(), pub_settings.current()
    job, caller, words = a_job(), api.caller(), clean_words()
    assert pipeline._description_follows(job, caller)
    api.answer = lambda text: chaptered(text) if "Write the YouTube chapters" in text else BODY * 2
    found = generate_chapters(words, words[-1].end, caller=caller, share=True, persist_path=tmp_path / "c.json")
    assert describe.full_body(job, found.ready)
    chapters, text = api.bodies
    assert begins(chapters) == begins(text) and "".join(marked(text)) == found.ready
    assert len(found.ready) / 3.5 > 10_000 and tokens(text) - len(found.ready) / 3.5 < 900  # what it reads at the full price
    assert chapters["model"] == text["model"] and tokens(chapters) < 14_500
    question = text["messages"][0]["content"][1]["text"]
    assert "6 to 12" in question and "How a cache makes a page fast" in question and "Not in the reel" not in question
    # and the publish panel finds it made
    assert "What we cover:" in describe.full_description(job) and len(api.bodies) == 2


def test_rejected_chapters_read_the_meeting_again_from_the_cache(api):
    answers = ["0|Only one"]
    api.answer = lambda text: answers.pop() if answers else chaptered(text)
    assert generate_chapters(clean_words(), clean_words()[-1].end, caller=api.caller(), share=True).ok
    first, second = api.bodies
    assert begins(first) == begins(second) and "were rejected" in second["messages"][0]["content"][1]["text"]


def test_the_transcript_is_only_marked_when_the_description_really_follows(api, monkeypatch):
    job, caller = a_job(), api.caller()
    api.answer = chaptered
    generate_chapters(clean_words(), clean_words()[-1].end, caller=caller)
    assert marked(api.bodies[0]) == []
    pub_settings.save({"ai_descriptions": False})
    assert not pipeline._description_follows(job, caller)
    pub_settings.save({"ai_descriptions": True})
    assert not pipeline._description_follows(a_job(zoom_meeting={"topic": "Operations weekly"}), caller)
    assert pipeline._description_follows(job, caller)


def test_the_chapters_are_written_by_the_model_for_the_texts(api, monkeypatch):
    """The long description reads the transcript they have sent, which only the same model can."""
    settings, caller = get_settings(), gemini_client.LazyCaller()
    assert pipeline._texts_caller(caller, settings) == (caller, False)  # as long as nobody chose another one
    assert caller.model == gemini_client.make_texts_caller().model
    pub_settings.save({"texts_model": "claude-haiku-5-5"})
    texts, separate = pipeline._texts_caller(caller, settings)
    assert separate and texts.model == gemini_client.make_texts_caller().model == "claude-haiku-5-5"
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    get_settings.cache_clear()
    caller = gemini_client.LazyCaller()
    assert pipeline._texts_caller(caller, get_settings()) == (caller, False)  # the texts are the other provider's too


def test_deliver_asks_for_the_description_right_after_the_chapters(monkeypatch, tmp_path):
    """The words must be there before the topic cuts are rendered, which takes longer than the cache keeps them."""
    seen = []
    monkeypatch.setattr(describe, "full_body", lambda job, ready: seen.append(ready))
    out = type("Out", (), {"cleaned": type("M", (), {"measured_duration_s": 900.0})(), "final_duration_s": 900.0, "reel_s": 0.0,
                           "intro_s": 0.0, "final_offset_s": 0.0})()
    for ready in ("the transcript", ""):
        found = deliver._chapters(a_job(), tmp_path, lambda words, seconds, r=ready: ChapterResult([], False, ["none"], r), [], out)
        assert found[2] == ready
    source = Path(deliver.__file__).read_text(encoding="utf-8")
    assert source.index("describe.full_body(job, ready)") < source.index("topics = _topic_cuts(")


def test_chapters_of_the_same_cut_are_asked_for_once(api, tmp_path):
    api.answer, saved, words = chaptered, tmp_path / "chapters_asked.json", clean_words()
    end = words[-1].end
    first = generate_chapters(words, end, caller=api.caller(), persist_path=saved)
    again = generate_chapters(words, end, caller=api.caller(), persist_path=saved, share=True)
    assert first.ok and again.chapters == first.chapters and len(api.bodies) == 1
    assert again.ready == ""  # nothing was sent, so nothing lies ready
    generate_chapters(words[:-40], words[-41].end, caller=api.caller(), persist_path=saved)  # another cut
    generate_chapters(words, end, caller=api.caller(), persist_path=saved, notes="Look for robots.")
    assert len(api.bodies) == 3


# ------------------------------------------------------------------ the texts of the uploads


def topic(**more):
    return describe.TopicInfo(**{"index": 1, "file": "topic/topic_01.mp4", "title": "The second sensor on the board", "hook": "It asked again.",
                                 "screen_hook": "", "source_start": 0, "source_end": 600, "cleaned_start": 0, "cleaned_end": 600,
                                 "duration_s": 600, "open_s": 0, "card_s": 0, "at_s": 100, "text": " ".join(SAID * 9), "chapters": (), **more})


def test_a_posted_video_does_not_pay_for_its_description_again(api, monkeypatch):
    """Once a video is up its title is taken, so the next suggestion is another one. The words under it stay."""
    folder()
    job, posted = a_job(), set()
    monkeypatch.setattr(describe, "_posted_titles", lambda: posted)
    api.answer = lambda text: BODY * 2
    words = describe.full_description(job), describe.topic_description(topic(), job)
    titles = describe.full_title(job), describe.topic_title(topic(), job)
    assert len(api.bodies) == 2
    posted |= {t.lower() for t in titles}
    assert describe.full_title(job) != titles[0] and describe.topic_title(topic(), job) != titles[1]
    assert (describe.full_description(job), describe.topic_description(topic(), job)) == words
    assert len(api.bodies) == 2


def test_the_description_made_at_the_render_is_the_one_of_the_upload(api, monkeypatch):
    """On the server only the zip and the job's own records stay, so the transcript for people is gone by then."""
    path, job, words = folder(), a_job(), clean_words(120)
    (path / "clean_transcript.json").write_text(json.dumps([w.model_dump() for w in words]), encoding="utf-8")
    write_clean_transcript(path / "transcript_clean.txt", path / "transcript_clean.json", clean_lines(words, 30.0), meeting="Web",
                           offset_s=30.0, final_duration_s=900.0)
    (path / "segments.json").write_text(json.dumps([s.model_dump() for s in meeting(200)]), encoding="utf-8")  # all that was said
    job.artifacts["transcript_clean.json"] = ArtifactInfo(path="transcript_clean.json", kind="json")
    api.answer = lambda text: BODY * 2
    before = longdesc.meeting_text(job, 10**6)
    assert describe.full_body(job, ready="the transcript as the chapters have sent it") and len(api.bodies) == 1
    monkeypatch.setenv("SERVE_INDIVIDUAL_ARTIFACTS", "false")
    get_settings.cache_clear()
    deliver._cleanup(job, path, path / "none.mp4")
    assert not (path / "transcript_clean.json").exists() and longdesc.meeting_text(job, 10**6) == before
    assert "What we cover:" in describe.full_description(job) and len(api.bodies) == 1


def test_who_asks_in_the_same_moment_reads_the_same_answer(api):
    """The page loads the texts of a job twice when it opens, and other programs look at it too."""
    folder()
    job = a_job()

    def slowly(text):
        time.sleep(0.3)
        return BODY * 2

    api.answer = slowly
    with ThreadPoolExecutor(4) as pool:
        got = list(pool.map(lambda n: describe.topic_description(topic(), job) if n % 2 else describe.full_body(job), range(4)))
    assert len(api.bodies) == 2 and got[0] == got[2] != "" and got[1] == got[3] and "What we cover:" in got[1]
    assert set(json.loads((get_settings().jobs_dir / "t1" / "descriptions.json").read_text(encoding="utf-8"))) == {"full", "topic_01"}


def test_the_plans_of_the_reels_outlive_the_clean_up_too(monkeypatch):
    """"Make the videos again" is for a finished job, and on the server its files are gone by then."""
    path, job, asked = folder(), a_job(), []
    clip = ShortClip(index=1, moment_id=1, start=10, end=40, score=8, title="A fast page")

    def plan(clip, words, times, max_s):
        asked.append(clip.start)
        return Storyboard(keep=[(10.0, 40.0)], boards=[], hook="Why is it slow?", takeaway="Keep the first answer")

    first = _reel_storyboard(clip, [], {}, plan, path / "shorts" / "short_01.mp4", 55)
    (path / "shorts" / "short_01.mp4").write_bytes(b"video")
    (path / "shorts" / "left").mkdir()
    monkeypatch.setenv("SERVE_INDIVIDUAL_ARTIFACTS", "false")
    get_settings.cache_clear()
    deliver._cleanup(job, path, path / "none.mp4")
    assert [p.name for p in (path / "shorts").iterdir()] == ["reel_01.json"]
    assert _reel_storyboard(clip, [], {}, plan, path / "shorts" / "short_01.mp4", 55).as_dict() == first.as_dict() and len(asked) == 1


def test_a_saved_reel_plan_is_of_these_words_and_this_model(tmp_path):
    """The plan stays on the server now. A name put right in the transcript is drawn on the screen, so the plan with
    the old spelling must not come back, and neither must the one of a model the owner has left."""
    clip, words, *_ = reel_meeting()
    asked = []

    def plan(clip, words, word_times, max_s):
        asked.append([w.word for w in words])
        return Storyboard(keep=[(clip.start, clip.end)], boards=[], hook="h")

    def make(said):
        _reel_storyboard(clip, said, {}, plan, tmp_path / "shorts" / "short_01.mp4", 55)
        return len(asked)

    plan.model = "model-one"
    assert [make(words), make(words)] == [1, 1]
    right = [w.model_copy(update={"word": w.word.replace(words[0].word.split()[0], "Corrected")}) for w in words]
    assert [make(right), make(right)] == [2, 2]
    assert make(words) == 2  # the earlier plan is still known
    plan.model = "model-two"
    assert make(words) == 3


@pytest.mark.parametrize("serve", ["true", "false"], ids=["every file stays", "only the zip stays"])
def test_a_meeting_is_asked_about_once(api, monkeypatch, serve):
    """Its whole way, with only the renderers and the API replaced: the render, the texts for the upload, a look at the page after
    it, and the videos made again. The server keeps nothing but the zip and the job's own records."""
    monkeypatch.setenv("SERVE_INDIVIDUAL_ARTIFACTS", serve)
    get_settings.cache_clear()
    said, steps = meeting(), {n: getattr(pipeline, n) for n in ("judge_segments", "rerank_moments", "generate_chapters")}
    words, seconds = [Word(word=s.text, start=s.start, end=s.end, speaker=s.speaker) for s in said], said[-1].end + 1
    _patch_common(monkeypatch, [], [])
    for name, step in steps.items():  # the real ones
        monkeypatch.setattr(pipeline, name, step)
    monkeypatch.setattr(pipeline, "load_uploaded_transcript", lambda path, **k: (words, said))
    monkeypatch.setattr(pipeline, "probe_media", lambda path: replace(
        _fake_media(path), duration=seconds, video_duration=seconds, audio_duration=seconds, total_frames=int(seconds * 25)))
    rendered = outputs.render_short_clip

    def short(source, flac, clip, media, words, out, *rest, reel_plan, critic, **more):
        critic.reel(clip, _reel_storyboard(clip, words, {}, reel_plan, out, 55), words, {}, min_s=10, max_s=55)
        return rendered(source, flac, clip, media, words, out, *rest)

    monkeypatch.setattr(outputs, "render_short_clip", short)

    def shortened(contents):  # some stretches are cut out, as in every meeting: what is left is not what was said
        return re.sub(r"^(\d+) k .*", lambda m: f"{m[1]} r 0 fill -" if 20 <= int(m[1]) % 40 < 28 else m[0], judged(contents), flags=re.MULTILINE)

    kinds = (("first pass", "JUDGE:", shortened), ("ranking", " core ", ranked), ("chapters", "Write the YouTube chapters", chaptered),
             ("description", "Write the body of the YouTube description", lambda text: BODY * 2),
             ("second opinion", "This is a vertical reel.", lambda text: json.dumps(MARKS)), ("plan", "", lambda text: json.dumps(REEL)))
    asked = []

    def answer(text):
        kind, _, says = next(k for k in kinds if k[1] in text)
        asked.append(kind)
        return says(text)

    api.answer = answer
    job = _make_job("once", native_transcript_path="t.vtt", title="Web team meeting", meeting_date="2026-11-04")
    pipeline.run_pipeline(job, lambda j: None)
    reels = asked.count("plan")
    assert job.status == JobStatus.DONE and Counter(asked) == {
        "first pass": 11, "ranking": 1, "plan": reels, "second opinion": reels, "chapters": 1, "description": 1} and reels
    paid, title, text = len(asked), describe.full_title(job), describe.full_description(job)
    monkeypatch.setattr(describe, "_posted_titles", lambda: {title.lower()})
    assert describe.full_title(job) != title and describe.full_description(job) == text
    job.status = JobStatus.QUEUED
    pipeline.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE and "What we cover:" in describe.full_description(job)
    assert asked[paid:] == []


def test_an_answer_that_is_no_use_is_not_paid_for_on_every_look(api, monkeypatch):
    folder()
    job, now = a_job(), [longdesc.datetime.now(longdesc.UTC)]
    monkeypatch.setattr(longdesc, "datetime", type("Clock", (longdesc.datetime,), {"now": classmethod(lambda cls, tz=None: now[0])}))
    api.answer = lambda text: "Too short."
    for _ in range(5):
        assert "team meeting" in describe.full_description(job)
    assert len(api.bodies) == 1
    for _ in range(4):  # later it may go better, but not for ever
        now[0] += longdesc.TRY_AGAIN_AFTER
        describe.full_description(job)
    assert len(api.bodies) == longdesc.MOST_TRIES
    api.answer = lambda text: BODY * 2
    folder(said=SAID * 51)  # other words: another question
    assert "What we cover:" in describe.full_description(job)


def test_an_error_is_no_answer_and_may_be_tried_again(api, monkeypatch):
    folder()
    monkeypatch.setattr(longdesc, "ask", lambda *a, **k: "")
    describe.full_description(a_job())
    monkeypatch.undo()
    assert longdesc._may_ask(a_job(), "full", "any")
    assert not (get_settings().jobs_dir / "t1" / "descriptions_tried.json").exists()


def test_the_texts_have_a_fixed_part_and_a_size(api):
    api.answer = lambda text: BODY * 2
    job = a_job()
    folder()
    for index in (1, 2):
        describe.topic_description(topic(index=index, title=f"Topic number {index}"), job)
    one, two = api.bodies
    assert one["system"] == two["system"] and marked(one) == [] and tokens(one) < 3200
    del api.bodies[:]
    for index in (1, 2):
        describe.short_description(describe.ShortInfo(index, f"shorts/short_0{index}.mp4", f"A fast page {index}", "", 0, 40, 10, " ".join(SAID)), job)
    one, two = api.bodies[:2]
    assert one["system"] == two["system"] and marked(one) == [] and tokens(one) < 900
    del api.bodies[2:]
    card = {"title": "A fast page", "hook": "It asked again.", "team": "Web", "excerpt": " ".join(SAID * 9), "corpus": " ".join(SAID)}
    for title in ("A fast page", "Another page"):
        thumbdesign.ask(job, **{**card, "title": title})
    assert api.bodies[2]["system"] == api.bodies[3]["system"] and tokens(api.bodies[2]) < 1200
    api.answer = lambda text: "{}"
    for title in ("One title", "Two titles"):
        translate.localizations(title, "What it is about.\n0:00 Start", ["de", "es"])
    assert api.bodies[4]["system"] == api.bodies[5]["system"] and tokens(api.bodies[4]) < 700


def test_the_same_card_is_designed_once(api):
    """The daily sweep makes a missing picture anew, day after day."""
    job, card = a_job(), {"title": "A fast page", "hook": "", "team": "Web", "excerpt": " ".join(SAID), "corpus": " ".join(SAID)}
    design = {"template": "diagram", "art": "database", "title_lines": ["Fast page"], "accent_line": 0, "subtitle": "", "palette": "x"}
    api.answer = lambda text: json.dumps(design)
    first = thumbdesign.ask(job, **card)
    assert first["lines"] == ["Fast page"] and thumbdesign.ask(job, **card) == first and len(api.bodies) == 1
    api.answer = lambda text: "no JSON"
    for _ in range(3):
        assert thumbdesign.ask(job, **{**card, "title": "Another"}) is None
    assert len(api.bodies) == 2
