"""Private things said aloud (decide/privacy.py): what is found, what the owner's
settings do with it, and that a cut line is in none of the outputs. The meetings,
names and amounts are invented; the AI and ffmpeg are fakes."""

import json
from datetime import timedelta
from fractions import Fraction

import pytest
from fastapi.testclient import TestClient

import api.main as api_main
import outputs as outputs_module
import pipeline as pipeline_module
from archive import db as archive_db
from autopilot.engine import Hooks
from core.config import get_settings
from core.models import (
    Chapter,
    Decision,
    JobStatus,
    Moment,
    Segment,
    SegmentJudgment,
    ShortClip,
    Word,
)
from decide import gemini_client, privacy
from decide.chapters import ChapterResult
from decide.gemini_client import RerankResult, parse_judge_lines
from decide.prompts import judge_prompt
from decide.repair import repair_fragments
from edl import build_edl
from edl.highlights import ranked_shorts
from publish import caption_track, describe, longdesc
from publish import settings as pub_settings
from slice.pipeline import ShortResult
from tests.test_autopilot import T0, World, _meeting
from tests.test_pipeline import (
    _judgments,
    _long_media,
    _make_job,
    _manifest_for,
    _patch_common,
)


def _lines(*texts, speaker="A", length=4.0, step=5.0):
    return [SegmentJudgment(index=i, start=step * i, end=step * i + length, speaker=speaker, text=text, decision="keep",
                            highlight_score=6, highlight_category="concept") for i, text in enumerate(texts)]


def _review(*texts, answers=None, **settings):
    pub_settings.save(settings)
    return privacy.review(_lines(*texts), pub_settings.current(), answers)


def _actions(*texts, **kw):
    return [j.private for j in _review(*texts, **kw).judgments]


# ------------------------------------------------------------------ what is found


@pytest.mark.parametrize("text", [
    "They pay us $4,500 a month.", "It came to 12 thousand dollars in the end.", "That is five hundred euros too much.",
    "We owe them PKR 90,000.", "Write to mira.stone@example.com about it.", "Reach her on +44 20 7946 0958 tomorrow.",
    "The key is sk-test-abcdef123456 for now.", "The password is Tulip42.", "Please don't share this with anyone.",
    "Rs 500 is what it costs.", "They owe us 5000 pounds.", "It was five thousand pounds in all.", "They want 1,500 pounds.",
    "This is off the record.", "Mail it to mira at example dot com.",
])
def test_the_rules_find_it(text):
    assert _actions("We look at the cache.", text, "And that is why it is fast.")[1] == "cut"


@pytest.mark.parametrize("text", [
    "We store API keys in a vault.", "The password is stored as a hash.", "The access token is expired.",
    "It runs on the RS485 bus at 9600 baud.", "The RS 485 bus is fine.", "Pi is 3.14159265358 or so.", "We saw 1,000,000,000 requests.",
    "The release is planned for 2026-12-22.", "It weighs five pounds.", "Share this screen with the team.",
])
def test_the_rules_leave_ordinary_talk_alone(text):
    assert _actions(text) == [""]


def test_the_owners_own_words_count_in_every_form():
    found = _review("Initech wants it by Friday.", "The blue heron plan is on.", "Heroes are not herons.", "Initech's team called.",
                    private_words="Initech, Blue-Heron")
    assert [j.private for j in found.judgments] == ["cut", "cut", "", "cut"]
    assert found.lines[0]["why"] == "one of your private words"
    assert describe._leaks("Why Initech needs a cache") and not describe._leaks("Why the team needs a cache")
    pub_settings.save({"privacy_mode": "warn"})
    assert not describe._leaks("Why Initech needs a cache")


def test_each_kind_has_its_own_switch():
    assert _actions("That is $900.", privacy_money=False) == [""]
    assert _actions("The password is Tulip42.", privacy_money=False) == ["cut"]
    kinds = privacy.kinds_on(pub_settings.current())
    assert "money" not in kinds and "pay" in kinds
    prompt = judge_prompt("learning", {k: privacy.KINDS[k][1] for k in kinds})
    assert "conf:<kind>" in prompt and "pay = what a person earns" in prompt and "money = " not in prompt
    assert "conf:" not in judge_prompt("learning")  # switched off: the AI is not asked


def test_a_private_sentence_goes_as_a_whole():
    # one sentence over three lines, the amount itself over two of them
    found = _review("We fixed the parser.", "The licence for the tool is about five", "hundred dollars for each of us and",
                    "nobody uses it.", "So we wrote our own.")
    assert [j.private for j in found.judgments] == ["", "cut", "cut", "cut", ""]
    # speech without any full stop: only the lines with the amount in them
    texts = ["and then we went on", "with the parser and", "it was 90 dollars and", "then we looked at", "the tests again and"]
    assert _actions(*texts) == ["", "", "cut", "", ""]


def test_the_ais_mark_is_read_from_its_answer():
    items = parse_judge_lines("1 r 0 conf:pay -\n2 k 5 conf:client? idea\n3 r 0 conf -\n4 k 6 - arch\n5 r 0 fill")
    assert [i["p"] for i in items] == [("pay", True), ("client", False), ("", True), None, None]
    chunk = [(i, Segment(speaker="A", start=i, end=i + 1, text=f"line {i}.")) for i in range(1, 6)]
    js = gemini_client._parse_judgments("1 r 0 conf:pay -\n2 k 5 conf:client? idea\n3 r 0 conf -\n4 k 6 - arch\n5 r 0 fill", chunk)
    assert [(j.private_kind, j.private_sure, j.removal_category) for j in js] == [
        ("pay", True, "confidential"), ("client", False, "none"), ("other", True, "confidential"), ("", True, "none"),
        ("", True, "filler")]
    pub_settings.save({"privacy_unsure": "hold"})
    assert [j.private for j in privacy.review(js, pub_settings.current()).judgments] == ["cut", "hold", "cut", "", ""]


def test_a_private_line_without_a_known_kind_has_no_switch_that_lets_it_through():
    chunk = [(i, Segment(speaker="A", start=i, end=i + 1, text=f"line {i}.")) for i in range(1, 4)]
    js = gemini_client._parse_judgments("1 r 0 conf -\n2 r 0 conf:legal -\n3 r 0 conf:client -", chunk)
    pub_settings.save({"privacy_clients": False})
    found = privacy.review(js, pub_settings.current())
    assert [(j.private, j.decision) for j in found.judgments] == [("cut", "remove"), ("cut", "remove"), ("", "keep")]
    assert [line["why"] for line in found.lines] == ["private", "private"]
    pub_settings.save({"privacy_mode": "off"})
    assert privacy.review(js, pub_settings.current()).lines == []


def test_a_line_the_ai_would_not_answer_is_unsure():
    js = _lines("One.", "Two.", "Three.")
    js[1] = js[1].model_copy(update={"reason": gemini_client.UNJUDGED})
    found = privacy.review(js, pub_settings.current())
    assert [j.private for j in found.judgments] == ["", "hold", ""] and found.lines[0]["why"] == "the AI gave no answer for it"


def test_what_surrounds_do_not_share_this_is_asked_about():
    found = _review("The parser is done.", "He may leave in March.", "Please don't share this.", "Right.", "Next item.")
    assert [j.private for j in found.judgments] == ["", "hold", "cut", "hold", ""]


# ------------------------------------------------------------------ what is done with it


def _unsure(**settings):
    js = _lines("One.", "Two.", "Three.")
    js[1] = js[1].model_copy(update={"private_kind": "client", "private_sure": False})
    pub_settings.save(settings)
    return privacy.review(js, pub_settings.current())


def test_unsure_lines_do_what_the_owner_chose():
    held = _unsure(privacy_unsure="hold").judgments[1]
    assert (held.private, held.decision, held.walled, held.highlight_score) == ("hold", "keep", True, 0)
    cut = _unsure(privacy_unsure="cut").judgments[1]
    assert (cut.private, cut.decision, cut.removal_category) == ("cut", "remove", "confidential")
    kept = _unsure(privacy_unsure="keep").judgments[1]
    assert (kept.private, kept.decision, kept.walled, kept.highlight_score) == ("keep", "keep", False, 6)


def test_warn_only_lists_and_off_does_nothing():
    warned = _review("One.", "It is $900.", privacy_mode="warn")
    assert [(j.private, j.decision) for j in warned.judgments] == [("", "keep"), ("warn", "keep")]
    assert [line["action"] for line in warned.lines] == ["warn"]
    # what the AI took out only because it is private stays in as well
    js = _lines("One.")
    js[0] = js[0].model_copy(update={"decision": "remove", "removal_category": "confidential", "private_kind": "pay"})
    assert privacy.review(js, pub_settings.current()).judgments[0].decision == "keep"
    off = _review("It is $900.", privacy_mode="off")
    assert off.lines == [] and off.judgments[0].private == ""


def test_a_person_has_the_last_word():
    said = {privacy.line_id("It is $900."): "fine", privacy.line_id("Two."): "private"}
    assert _actions("One.", "It is $900.", "Two.", answers=said) == ["", "", "cut"]
    assert _actions("One.", "Two.", answers=said, privacy_mode="warn") == ["", "cut"]
    # also with the pass switched off: nobody looks, but what a person said still counts
    assert _actions("One.", "Two.", "It is $80.", answers=said, privacy_mode="off") == ["", "cut", ""]


def test_a_cut_line_is_never_put_back_to_finish_a_sentence():
    js = _lines("We moved everything to the new", "server for $900.", "It is faster.", step=4.0)
    js[1] = js[1].model_copy(update={"decision": "remove", "removal_category": "filler"})
    assert repair_fragments(js)[1] == 1  # an ordinary tail goes back
    pub_settings.save({"privacy_margin_s": 0})
    js = [j.model_copy(update={"private": "cut"}) if j.index == 1 else j for j in js]
    assert repair_fragments(js)[1] == 0


# ------------------------------------------------------------------ the cut list


def _edl(ranges, never, **kw):
    return build_edl([Decision(start=a, end=b, decision="keep") for a, b in ranges], [], 100.0, fps="25/1", total_frames=2500,
                     never=never, **kw)


def _kept(edl):
    return [(r.start, r.end) for r in edl.ranges]


@pytest.mark.parametrize("fade", [0, 12])
def test_the_never_list_beats_every_rule_that_puts_things_back(fade):
    # a gap of 0.2 s would be joined, a keep of 0.3 s widened, a kept line of somebody else talks over it
    for ranges, never in (
        ([(0, 10), (10.2, 20)], [(10.0, 10.2)]),
        ([(0, 10), (12.0, 12.3), (14, 20)], [(10.0, 12.0), (12.3, 14.0)]),
        ([(0, 20)], [(8.0, 9.0)]),
        ([(0.1, 20)], [(0.0, 0.1)]),
    ):
        edl = _edl(ranges, never, fade_frames=fade)
        for a, b in _kept(edl):
            for s, e in never:
                assert min(b, e) - max(a, s) <= 0.021, (ranges, never, _kept(edl))
    assert len(_kept(_edl([(0, 10), (10.2, 20)], None, fade_frames=fade))) == 1  # without it, the gap is joined


def test_nothing_kept_does_not_bring_a_private_part_back():
    edl = build_edl([Decision(start=0, end=100, decision="remove")], [], 100.0, fps="25/1", total_frames=2500,
                    never=[(40.0, 50.0)])
    assert edl.used_full_video_fallback and _kept(edl) == [(0.0, 40.0), (50.0, 100.0)]


def test_a_moment_and_a_short_stop_at_a_private_line():
    js = _lines(*[f"Line {i} is here." for i in range(20)], length=9.0, step=10.0)
    js[6] = js[6].model_copy(update={"private": "hold"})
    m = Moment(id=0, start=20, end=99, first_index=2, last_index=9, peak_index=3, score=9, raw_score=9, category="concept",
               short_worthy=True, reranked=True, stands_alone=9, short_start=80.0)
    (part,) = privacy.split_moments([m], js)
    assert (part.first_index, part.last_index, part.short_start) == (2, 5, None)
    (clip,), _ = ranked_shorts([part], js, min_s=20, max_s=60)
    assert clip.start >= 20 and clip.end <= js[6].start
    # a short core grows away from the private line, never onto it
    small = part.model_copy(update={"first_index": 7, "last_index": 7, "start": js[7].start, "end": js[7].end, "peak_index": 7})
    (clip,), _ = ranked_shorts([small], js, min_s=20, max_s=60)
    assert clip.start >= js[6].end


def test_two_people_at_once_leave_no_way_round():
    assert privacy.clear_of(10, 20, [(12, 13)]) is None
    assert privacy.clear_of(10, 20, [(5, 11), (19.5, 30)]) == (11, 19.5)
    words = [Word(word=w, start=s, end=s + 1, speaker="A") for w, s in (("a", 0), ("b", 1), ("c", 2))]
    assert [w.word for w in privacy.public_words(words, [(1.0, 2.0)])] == ["a", "c"]


def test_what_is_private_is_not_even_shown_to_the_rerank():
    js = _lines("One.", "It is $900.", "It is also $80.", "Four.")
    js = privacy.review(js, pub_settings.current()).judgments
    m = Moment(id=0, start=0, end=19, first_index=0, last_index=3, score=6)
    text = gemini_client._rerank_contents([m], js, 0)
    assert "$" not in text and text.count(gemini_client.CUT_LINE) == 1


# ------------------------------------------------------------------ the six outputs

PRICE = "They pay four thousand dollars for that every month."
OWN = "And Initech said they would leave us."


@pytest.fixture
def studio(monkeypatch):
    """A whole job of a public team with everything switched on. Records which seconds
    of the recording each video is made of, and every text the AI is given."""
    _patch_common(monkeypatch, [], [])
    monkeypatch.setattr(pipeline_module, "probe_media", _long_media)
    texts = [f"Here is how part {i} of the cache works." for i in range(40)]
    texts[7], texts[21] = PRICE, OWN  # both in the middle of a strong moment
    words = [Word(word=t, start=15.0 * i, end=15.0 * i + 14.8, speaker="Maya") for i, t in enumerate(texts)]
    segments = [Segment(speaker="Maya", start=w.start, end=w.end, text=w.word) for w in words]
    monkeypatch.setattr(pipeline_module, "load_uploaded_transcript", lambda path, **k: (words, segments))
    monkeypatch.setattr(pipeline_module, "judge_segments", lambda segments, **k: _judgments(segments, score=9))

    seen = {"videos": [], "texts": [], "removed": []}

    def rerank(cands, judgments, **k):
        seen["texts"].append(gemini_client._rerank_contents(cands, judgments, 3))
        return RerankResult([
            Moment(id=n, start=judgments[a].start, end=judgments[b].end, first_index=a, last_index=b, peak_index=a + 2,
                   score=9, category="concept", title=f"How part {a + 1} of the cache works", short_worthy=True, reranked=True,
                   stands_alone=9) for n, (a, b) in enumerate([(4, 9), (18, 23), (30, 33)])], True)

    monkeypatch.setattr(pipeline_module, "rerank_moments", rerank)

    def chapters(clean_words, duration, caller=None, notes=""):
        seen["texts"].append(" ".join(w.word for w in clean_words))
        return ChapterResult([Chapter(start=0, title="The cache"), Chapter(start=duration / 2, title="More of the cache")], True, [])

    monkeypatch.setattr(pipeline_module, "generate_chapters", chapters)
    real = outputs_module.render_track

    def track(source, flac, edl, media, work_dir, kind="cleaned", *a, **k):
        seen["videos"].append((kind, [(r.start, r.end) for r in edl.ranges]))
        return real(source, flac, edl, media, work_dir, kind)

    monkeypatch.setattr(outputs_module, "render_track", track)

    def short(source, flac, clip, media, words, out_path, srt_path, work_dir, font, **k):
        seen["videos"].append(("short", [(clip.start, clip.end)]))
        said = [w.word for w in words if clip.start <= (w.start + w.end) / 2 < clip.end]
        seen["texts"] += [w.word for w in words]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"short")
        srt_path.write_text("\n".join(said), encoding="utf-8")
        return ShortResult(clip, out_path, srt_path, 25, clip.end - clip.start, 1, style="reel", layout_kind="reel",
                           layout_metrics={"on_camera": 0.9}, said=" ".join(said))

    monkeypatch.setattr(outputs_module, "render_short_clip", short)

    def removed(source, flac, parts, media, out_path, *a, **k):
        seen["removed"] += [(r.start, r.end) for r in parts if r.tier == "video"]

    monkeypatch.setattr(outputs_module, "render_removed", removed)
    monkeypatch.setattr("publish.series.tier_for_job", lambda job: "public")
    monkeypatch.setattr("deliver._thumbnails", lambda *a, **k: None)
    monkeypatch.setattr("deliver._topic_thumbnails", lambda *a, **k: None)
    monkeypatch.setattr(longdesc, "ask", lambda job, *, text, chapters, **k: seen["texts"].append(f"{text} {chapters}") or "")
    pub_settings.save({"private_words": "Initech", "topic_min_minutes": 2, "topic_max_minutes": 9, "critic_mode": "off"})
    return seen


def _whole_job(job_id="priv-1", **kw):
    job = _make_job(job_id, native_transcript_path="t.vtt", title="Cache Weekly", **kw)
    pipeline_module.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE, job.error
    return job


def _public_texts(job):
    folder = get_settings().jobs_dir / job.job_id
    info = describe.load_shorts(job)
    topics = describe.load_topics(job)
    texts = [caption_track.full_srt(job), describe.full_title(job), describe.full_description(job)]
    texts += [describe.short_title(i, job) + describe.short_description(i, job) for i in info]
    texts += [describe.topic_title(t, job) + describe.topic_description(t, job) for t in topics]
    texts += [p.read_text(encoding="utf-8") for p in folder.rglob("*.srt")]
    for name in ("transcript_clean.txt", "transcript_clean.json", "transcript_removed.txt", "manifest.json", "chapters.txt",
                 "shorts/shorts.json"):
        texts.append((folder / name).read_text(encoding="utf-8"))
    with archive_db.connect() as con:
        rows = archive_db.rows(con, "SELECT excerpt, title, hook FROM reel WHERE job_id=?", job.job_id)
        texts += [json.dumps(dict(r)) for r in rows]
    return texts


def test_a_price_and_an_owner_word_are_in_none_of_the_outputs(studio):
    job = _whole_job()
    private = [(15.0 * 7, 15.0 * 7 + 14.8), (15.0 * 21, 15.0 * 21 + 14.8)]
    kinds = [kind for kind, _ in studio["videos"]]
    assert {"cleaned", "highlights", "topic", "short"} <= set(kinds)  # all of them were made
    assert kinds.count("short") == 2 and job.artifacts["topic/topic_01.mp4"].status == "ok"
    for kind, ranges in studio["videos"]:
        for a, b in ranges:
            for s, e in private:
                assert min(b, e) - max(a, s) <= 0.03, (kind, (a, b))
    assert not any(min(b, e) > max(a, s) for a, b in studio["removed"] for s, e in private)
    for text in [*_public_texts(job), *studio["texts"]]:
        low = text.lower()
        assert "four thousand" not in low and "initech" not in low, text[:400]
    assert studio["texts"] and "part 8 of the cache" in caption_track.full_srt(job)  # its neighbours are there
    assert job.private_cut == 2 and job.private_open == 0
    # the page still says what was cut, and why
    lines = privacy.load(get_settings().jobs_dir / job.job_id)["lines"]
    assert [(line["text"], line["why"], line["action"]) for line in lines] == [
        (PRICE, "money", "cut"), (OWN, "one of your private words", "cut")]


def test_a_new_render_frees_the_shorts_for_other_programs(studio):
    job = _make_job("priv-4", native_transcript_path="t.vtt", title="Cache Weekly", private_in_shorts=1)
    pipeline_module.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE and job.private_in_shorts == 0


def test_without_the_pass_the_same_words_are_everywhere(studio):
    """The proof that the test above looks in the right places."""
    pub_settings.save({"privacy_mode": "off"})
    job = _whole_job()
    everything = " ".join(_public_texts(job)).lower()
    assert "four thousand" in everything and "initech" in everything
    for wanted in ("cleaned", "highlights", "topic", "short"):
        assert any(a < 110 < b for kind, ranges in studio["videos"] if kind == wanted for a, b in ranges), wanted


def test_an_unsure_line_is_in_the_full_video_only_and_waits(studio, monkeypatch):
    def judged(segments, **k):
        js = _judgments(segments, score=9)
        js[19] = js[19].model_copy(update={"private_kind": "person", "private_sure": False})
        return js

    monkeypatch.setattr(pipeline_module, "judge_segments", judged)
    job = _whole_job()
    assert job.private_open == 1 and any("wait for your answer" in w for w in job.warnings)
    inside = {kind for kind, ranges in studio["videos"] for a, b in ranges if a < 15 * 19 + 7 < b}
    assert "cleaned" in inside and not inside & {"highlights", "short"}


def test_a_spare_takes_the_place_of_a_moment_with_something_private_in_the_middle(studio, monkeypatch):
    """Somebody talks over the best moment: its line can't be cut round, so the next best one is made."""
    clips = [ShortClip(index=k, moment_id=n, start=a, end=b, score=9, own_score=9, category="concept", stands_alone=9)
             for n, (k, a, b) in enumerate([(1, 100.0, 130.0), (0, 120.0, 150.0), (0, 200.0, 230.0), (0, 300.0, 330.0)])]
    monkeypatch.setattr(pipeline_module, "ranked_shorts", lambda *a, **k: (clips[:1], clips[1:]))
    monkeypatch.setattr(pipeline_module, "_off_private",
                        lambda found, private, quiet: [c for c in found if not (c.start < 110 < c.end or c.start < 130 < c.end)])
    pub_settings.save({"shorts_per_meeting": 1})
    job = _whole_job()
    assert [r for kind, r in studio["videos"] if kind == "short"] == [[(200.0, 230.0)]]
    assert job.no_short_reason == ""
    monkeypatch.setattr(pipeline_module, "_off_private", lambda found, private, quiet: [])
    assert "private" in _whole_job("priv-3").no_short_reason


def test_everything_private_is_no_meeting_to_post(studio, monkeypatch):
    monkeypatch.setattr(pipeline_module, "judge_segments", lambda segments, **k: [
        j.model_copy(update={"private_kind": "client"}) for j in _judgments(segments)])
    job = _make_job("priv-2", native_transcript_path="t.vtt")
    pipeline_module.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.SKIPPED_EMPTY and "looks private" in job.error and studio["videos"] == []


# ------------------------------------------------------------------ the answers


@pytest.fixture
def world(monkeypatch):
    return World(monkeypatch)


def _held(world, private_open=2):
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2), topic="Weekly Sync")
    world.step()
    job = world.finish(world.meeting("m1").job_id, "m1")
    job.title, job.private_open = "Weekly Sync", private_open
    job.artifacts["final.mp4"].duration_s = 45 * 60
    api_main.job_store.update(job)
    world.step(minutes=1)
    return job, world.meeting("m1")


def test_unsure_holds_the_meeting(world):
    _, m = _held(world)
    assert m.state == "needs_attention" and world.channel.videos == {}
    assert m.error.startswith("Held for a person: 2 lines of what is said may be private")
    assert "Private lines" in m.error
    world.engine.retry("m1")  # "Post it after all"
    world.step(minutes=1)
    assert world.meeting("m1").state == "posted"


def test_nothing_unsure_holds_nothing(world):
    assert _held(world, private_open=0)[1].state == "posted"


def _with_lines(job_id):
    folder = get_settings().jobs_dir / job_id
    pub_settings.save({"privacy_unsure": "hold"})
    js = _lines("One.", "It is $900.", "He is slow.")
    js[2] = js[2].model_copy(update={"private_kind": "person", "private_sure": False})
    privacy.save(folder, privacy.review(js, pub_settings.current()))
    (folder / "segments.json").write_text("[]", encoding="utf-8")


def test_this_was_fine_puts_a_line_back_for_that_meeting(world, monkeypatch):
    job, _ = _held(world, private_open=1)
    _with_lines(job.job_id)
    monkeypatch.setattr(api_main, "autopilot_engine", world.engine)
    monkeypatch.setattr(api_main, "autopilot_store", world.engine.store)
    started = []
    world.engine.hooks = Hooks(**{**world.engine.hooks.__dict__, "render_again": lambda job_id: started.append(job_id) or "started"})
    web = TestClient(api_main.app)
    view = web.get(f"/jobs/{job.job_id}/private").json()
    assert (view["open"], view["changes"], view["can_render"]) == (1, 0, True)
    assert view["before_render"] is False
    price, slow = view["lines"]
    assert price["why"] == "money" and price["action"] == "cut" and slow["action"] == "hold"

    view = web.post(f"/jobs/{job.job_id}/private", json={"lines": [price["id"]], "answer": "fine"}).json()
    assert view["changes"] == 1 and view["lines"][0]["answer"] == "fine"
    view = web.post(f"/jobs/{job.job_id}/private", json={"lines": [slow["id"]], "answer": "private"}).json()
    assert view["open"] == 0 and api_main.job_store.get(job.job_id).private_open == 0
    assert web.post(f"/jobs/{job.job_id}/private", json={"lines": ["nope"], "answer": "fine"}).status_code == 404

    # they count for this meeting's next edit, whatever job makes it, and for no other meeting
    said = privacy.answers("zoom:m1")
    after = privacy.review(_lines("One.", "It is $900.", "He is slow."), pub_settings.current(), said)
    assert [j.private for j in after.judgments] == ["", "", "cut"]
    assert privacy.answers("zoom:m2") == {}
    assert "$900" not in (get_settings().storage_dir / "state" / "privacy.json").read_text(encoding="utf-8")

    assert web.post(f"/jobs/{job.job_id}/private/apply").json()["ok"] is True
    assert started == [job.job_id]
    m = world.meeting("m1")
    assert (m.state, m.job_id, m.error) == ("processing", job.job_id, None)


# ---- a line marked private is still in the videos that were made before


@pytest.fixture
def page(world, monkeypatch):
    monkeypatch.setattr(api_main, "autopilot_engine", world.engine)
    monkeypatch.setattr(api_main, "autopilot_store", world.engine.store)
    return TestClient(api_main.app)


def _finished(world, **settings):
    """The meeting is edited, and the autopilot has not looked at it yet."""
    pub_settings.save({"hold_over_minutes": 0, "hold_under_minutes": 0, **settings})
    world.zoom.meetings["m1"] = _meeting("m1", T0 - timedelta(hours=2), topic="Weekly Sync")
    world.step()
    job = world.finish(world.meeting("m1").job_id, "m1")
    job.title = "Weekly Sync"
    _judged(job)
    return job


def _judged(job):
    """The privacy pass of a render, with the answers there are."""
    js = _lines("One.", "Two.", "He is slow.")
    js[2] = js[2].model_copy(update={"private_kind": "person", "private_sure": False})
    found = privacy.review(js, pub_settings.current(), privacy.answers("zoom:m1"))
    privacy.save(get_settings().jobs_dir / job.job_id, found)
    job.private_open = found.count("hold")
    api_main.job_store.update(job)


def _say(page, job, answer="private"):
    r = page.post(f"/jobs/{job.job_id}/private", json={"lines": [privacy.line_id("He is slow.")], "answer": answer})
    assert r.status_code == 200, r.text
    return r.json()


def _nothing_goes_up(world, page, job):
    for _ in range(3):
        world.step(minutes=70)
        m = world.meeting("m1")
        assert m.state == "needs_attention" and world.channel.videos == {}, m.error
        assert "marked as private" in m.error and "Make the videos again with your answers" in m.error
        with pytest.raises(ValueError, match="Make the videos again"):
            world.engine.retry("m1")
    r = page.post(f"/jobs/{job.job_id}/publish", json={"title": "A title", "privacy": "public"})
    assert r.status_code == 409 and "Make the videos again" in r.json()["detail"]
    assert "Make the videos again" in page.get(f"/jobs/{job.job_id}/publish").json()["private_stop"]


def test_an_answer_before_the_hold_check_keeps_the_old_videos_back(world, page):
    job = _finished(world)
    assert _say(page, job)["open"] == 0
    _nothing_goes_up(world, page, job)
    # only a render without the line lets it go: this one was made with the answer
    world.engine.hooks = Hooks(**{**world.engine.hooks.__dict__, "render_again": lambda job_id: "started"})
    job.status = JobStatus.RENDERING_SHORTS
    assert page.post(f"/jobs/{job.job_id}/private/apply").status_code == 409  # it runs
    job.status = JobStatus.DONE
    assert page.post(f"/jobs/{job.job_id}/private/apply").status_code == 200
    job.status = JobStatus.RENDERING_SHORTS
    world.step(minutes=1)
    assert world.channel.videos == {}
    _judged(job)
    job.status = JobStatus.DONE
    world.step(minutes=1)
    assert world.meeting("m1").state == "posted" and world.channel.videos


def test_post_it_after_all_does_not_get_past_the_answer(world, page):
    job = _finished(world)
    world.step(minutes=1)
    assert "may be private" in world.meeting("m1").error
    world.engine.retry("m1")  # let through, and then answered before it went up
    assert world.meeting("m1").hold_cleared
    _say(page, job)
    _nothing_goes_up(world, page, job)
    _say(page, job, None)  # taken back: the person's say again
    world.engine.retry("m1")
    world.step(minutes=1)
    assert world.meeting("m1").state == "posted"


def test_allowing_the_team_does_not_get_past_the_answer(world, page):
    job = _finished(world)
    pub_settings.save({"series_mode": "allow_list"})
    with world.engine.store.editing() as state:
        m = state.meetings["m1"]
        m.topic = "Robotics Weekly Sync"
    job.title = "Robotics Weekly Sync"
    world.step(minutes=1)
    m = world.meeting("m1")
    assert m.series_hold and m.series_key
    _say(page, job)
    world.engine.allow_series(m.series_key)
    assert world.meeting("m1").state == "posting"
    _nothing_goes_up(world, page, job)


@pytest.mark.parametrize("settings", [{"privacy_mode": "warn"}, {"privacy_unsure": "keep"}])
def test_a_line_that_was_let_through_is_held_once_it_is_marked(world, page, settings):
    job = _finished(world, **settings)
    _say(page, job)
    assert job.private_in_shorts == 1  # and no other program gets a Short of it (buddy/reels.py)
    _nothing_goes_up(world, page, job)


def test_an_answer_while_videos_go_up_stops_the_rest(world, page, monkeypatch):
    _finished(world, privacy_unsure="keep")
    import publish.youtube as yt

    real = yt.upload_video

    def upload(*a, **k):
        got = real(*a, **k)
        privacy.answer("zoom:m1", [privacy.line_id("He is slow.")], "private")
        return got

    monkeypatch.setattr(yt, "upload_video", upload)
    world.step(minutes=1)
    assert len(world.channel.videos) == 1
    world.step(minutes=70)
    m = world.meeting("m1")
    assert len(world.channel.videos) == 1 and m.state == "needs_attention" and "nothing more of it" in m.error


def test_a_job_without_a_list_counts_every_line_marked_private(tmp_path):
    privacy.answer("zoom:m1", ["abc"], "private")
    assert len(privacy.still_in(tmp_path, "zoom:m1")) == 1 and privacy.still_in(tmp_path, "zoom:m2") == []
    privacy.save(tmp_path, privacy.Review([], "cut", []))
    assert privacy.still_in(tmp_path, "zoom:m1") == []


def test_answers_change_nothing_that_is_on_youtube(world, monkeypatch):
    job, _ = _held(world, private_open=0)
    monkeypatch.setattr(api_main, "autopilot_engine", world.engine)
    monkeypatch.setattr(api_main, "autopilot_store", world.engine.store)
    answer = TestClient(api_main.app).post(f"/jobs/{job.job_id}/private/apply")
    assert answer.status_code == 409 and "already on YouTube" in answer.json()["detail"]


def test_the_raw_transcript_is_filtered_where_a_text_falls_back_to_it(world):
    job, _ = _held(world)
    _with_lines(job.job_id)
    folder = get_settings().jobs_dir / job.job_id
    rows = [{"start": 5.0 * i, "end": 5.0 * i + 4, "speaker": "Ann", "text": t}
            for i, t in enumerate(("One.", "It is $900.", "He is slow."))]
    (folder / "segments.json").write_text(json.dumps(rows), encoding="utf-8")
    (folder / "transcript_clean.json").unlink(missing_ok=True)
    assert "900" not in longdesc.meeting_text(job, 10_000) and "One." in longdesc.meeting_text(job, 10_000)
    assert [r["text"] for r in privacy.public_rows(folder, rows)] == ["One.", "He is slow."]


def test_the_manifest_helper_still_fits():
    # guards the fixture above: a track's pieces follow its cut list
    edl = _edl([(0, 10), (20, 30)], [(12, 13)])
    assert [Fraction(p.src_start_frame, 25) for p in _manifest_for(edl).pieces] == [0, 20]
