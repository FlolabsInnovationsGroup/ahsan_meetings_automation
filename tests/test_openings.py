"""How a video starts: the full video on its highlights, its best moment or nothing, with the intro
before or after that; Shorts and topic videos on a claim or on the question that is answered."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import pipeline
from core.config import get_settings
from core.models import (
    Chapter,
    EditDecisionList,
    EDLRange,
    JobOptions,
    JobRecord,
    JobStatus,
    Moment,
    SegmentJudgment,
    Word,
)
from core.registry import SETTINGS
from decide import topics
from decide.chapters import ChapterResult
from decide.prompts import QUESTION_NOTE, rerank_prompt
from deliver import DeliverInputs, deliver
from edl.highlights import opening_lines, ranked_shorts
from outputs import RenderInputs
from publish import settings as publishing
from publish.caption_track import full_srt
from reel.storyboard import plan_reel
from slice.profile import probe_media
from tests import test_reel_storyboard as reel
from tests.test_pipeline import _make_job, _owner_clips, _scored_meeting
from tests.test_topic_select import cfg, moment, plain, segs

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="needs ffmpeg/ffprobe on PATH")
W, H, FPS, SECONDS, BITS = 384, 216, 25, 60, 11


# ------------------------------------------------------------------ the full video, really rendered


def _encode(path: Path, frames, seconds: float, tone: int) -> None:
    out = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-f", "lavfi", "-i", f"sine=frequency={tone}:sample_rate=48000:duration={seconds}", "-c:v", "libx264", "-preset",
         "ultrafast", "-crf", "14", "-g", "50", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc",
         "bt709", "-color_range", "tv", "-c:a", "aac", "-ac", "2", "-shortest", str(path)], stdin=subprocess.PIPE)
    for frame in frames:
        out.stdin.write(frame.tobytes())
    out.stdin.close()
    assert out.wait() == 0


def _numbered(n: int) -> np.ndarray:
    """A picture that says which frame it is: one square for each bit."""
    frame = np.full((H, W), 110, np.uint8)
    for b in range(BITS):
        frame[60:140, 10 + 33 * b: 36 + 33 * b] = 235 if n >> b & 1 else 16
    return frame


@pytest.fixture(scope="module")
def recording(tmp_path_factory):
    folder = tmp_path_factory.mktemp("openings")
    _encode(folder / "meeting.mp4", (_numbered(n) for n in range(SECONDS * FPS)), SECONDS, 440)
    _encode(folder / "intro.mp4", (np.full((H, W), 200, np.uint8) for _ in range(2 * FPS)), 2, 880)
    return folder


def _picture(path: Path, at_s: float) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at_s:.3f}", "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                          "-pix_fmt", "gray", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(H, W)


def _number(path: Path, at_s: float) -> int:
    """Which frame of the recording is shown there."""
    p = _picture(path, max(0.0, at_s - 0.4 / FPS))  # the first frame from there on
    return sum(1 << b for b in range(BITS) if p[80:120, 16 + 33 * b: 30 + 33 * b].mean() > 125)


def _edl(ranges) -> EditDecisionList:
    return EditDecisionList(ranges=[EDLRange(start=a / FPS, end=b / FPS, start_frame=a, end_frame=b) for a, b in ranges],
                            source_duration=float(SECONDS), fps=f"{FPS}/1", fade_frames=0, total_frames=SECONDS * FPS)


CASES = [(o, i) for o, _ in SETTINGS["full_opening"].choices for i in ("first", "after_opening", "off")]


@needs_ffmpeg
@pytest.mark.parametrize(("opening", "intro"), CASES)
def test_chapters_start_at_the_right_frame_with_every_opening(recording, opening, intro):
    publishing.save({"highlights_file_enabled": False, "full_opening": opening, "full_intro": intro})
    job = JobRecord(job_id=f"open-{opening}-{intro}", status=JobStatus.SLICING, title="Garden Robots Meeting")
    folder = get_settings().jobs_dir / job.job_id
    folder.mkdir(parents=True)
    source = recording / "meeting.mp4"
    kept = [(0, 250), (300, 1500)]  # the meeting without its seconds 10 to 12
    words = [Word(word="We start with the soil.", start=0.5, end=2.5, speaker="A"),
             Word(word="The pump is the point.", start=30.5, end=33.0, speaker="B")]
    good = [Moment(id=0, start=20.0, end=26.0, first_index=0, last_index=0, score=8, title="The soil sensor"),
            Moment(id=1, start=30.0, end=46.0, first_index=1, last_index=1, score=9, title="The pump")]
    chapters = [Chapter(start=0.0, title="Soil"), Chapter(start=14.0, title="Pumps"), Chapter(start=32.0, title="Next steps")]
    deliver(job, lambda j: None, DeliverInputs(
        render=RenderInputs(
            job_dir=folder, source=source, media=probe_media(source), edl=_edl(kept), removed=[],
            reel_edl=_edl([(500, 650), (750, 1150)]), shorts=[], words=words, title=job.title,
            intro=None if intro == "off" else recording / "intro.mp4", intro_after=intro == "after_opening",
            opening=opening, opening_edl=_edl([(750, 1150)]), opening_moment=good[1]),
        reel=good, chapter_fn=lambda w, s: ChapterResult(chapters, True)))
    assert job.status == JobStatus.DONE and not job.warnings, (job.error, job.warnings)
    video = folder / "final.mp4"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    final = manifest["final"]

    # every chapter starts on the very frame of the recording it is about
    entries = json.loads((folder / "chapters.json").read_text(encoding="utf-8"))["entries"]
    at = job.final_offset_s
    starts = [0 if opening == "none" else at, at + 14.0, at + 32.0]
    names = [e["title"] for e in entries]
    assert names == (["Soil", "Pumps", "Next steps"] if opening == "none" else ["Highlights", "Soil", "Pumps", "Next steps"])
    assert entries[0]["t"] == 0 and [e["t"] for e in entries[-3:]] == [int(s + 1e-6) for s in starts]
    assert _number(video, at) == 0
    assert _number(video, at + 14.0) == 14 * FPS + 50 and _number(video, at + 32.0) == 32 * FPS + 50

    # the opening and the intro are where the manifest says
    length = {"highlights": 22.0, "best_moment": 16.0, "none": 0.0}[opening]
    clip = 0.0 if intro == "off" else 2.0
    assert (final["opening"], final["highlights_s"], final["intro_s"]) == (opening, length, clip)
    assert final["title_card_s"] == (0 if opening == "none" else pytest.approx(2.0))
    first = opening != "none" and intro != "first"
    assert final["opening_at_s"] == (0.0 if first or opening == "none" else clip)
    assert at == pytest.approx(length + clip + final["title_card_s"])
    assert (job.opening, job.intro_at_s) == (opening, final["intro_at_s"])  # for the page
    if clip:
        assert final["intro_at_s"] == (length if first and intro == "after_opening" else 0.0)
        assert abs(_picture(video, final["intro_at_s"] + 1.0).mean() - 200) < 8
    if opening != "none":
        assert _number(video, final["opening_at_s"]) == (500 if opening == "highlights" else 750)

    # the map of the edit says the same, part by part, and the cut stands at the frame after the gap
    parts = {}
    for part in final["edit_map"]:
        parts.setdefault(part["kind"], []).append((part["start_s"], part["end_s"], part["label"]))
    whole = pytest.approx(final["duration_s"], abs=0.01)
    assert parts["body"] == [(pytest.approx(at, abs=0.01), whole, None)] and "end_card" not in parts
    assert parts["chapter"] == [(pytest.approx(at + a, abs=0.01), pytest.approx(at + b, abs=0.05), title)
                                for a, b, title in ((0, 14, "Soil"), (14, 32, "Pumps"), (32, final["cleaned_s"], "Next steps"))]
    [(cut, _, gone)] = parts["cut"]
    assert gone == "2 seconds left out" and _number(video, cut) == 300
    assert ("intro" in parts) == (clip > 0) and ("opening" in parts) == ("card" in parts) == (opening != "none")
    if opening != "none":
        start = final["opening_at_s"]
        assert parts["opening"] == [(start, start + length, "Highlights" if opening == "highlights" else "The best moment")]

    # what is said in the opening has its time there, in the transcript and in the captions
    lines = json.loads((folder / "transcript_clean.json").read_text(encoding="utf-8"))["lines"]
    pump = final["opening_at_s"] + (6.5 if opening == "highlights" else 0.5)
    said = [(x["section"], x["start"]) for x in lines if "pump" in x["text"]]
    assert said == [*([("highlights", pump)] if opening != "none" else []), ("meeting", at + 28.5)]
    stamps = re.findall(r"(\d\d):(\d\d):(\d\d),(\d+) --> .*\n.*pump", full_srt(job))
    got = [int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000 for h, m, s, ms in stamps]
    assert got == pytest.approx([t for _, t in said], abs=0.02)

    # the good moments are still known, for the title and the thumbnail
    rows = manifest["highlights"]
    assert {r["title"] for r in rows} == {"The soil sensor", "The pump"}
    shown = [r["title"] for r in rows if r["final_at_s"] is not None]
    assert shown == {"highlights": ["The soil sensor", "The pump"], "best_moment": ["The pump"], "none": []}[opening]
    # and the checks of the finished video find nothing: they know where each part comes from
    assert job.quality_state == "pass", job.quality_notes
    text = (folder / "transcript_clean.txt").read_text(encoding="utf-8")
    assert ("BEST MOMENT" in text) == (opening == "best_moment") and ("HIGHLIGHTS REEL" in text) == (opening == "highlights")
    if first and clip:
        assert "and the intro (2s)" in text


def test_the_starting_values_leave_the_video_as_it_was():
    now = publishing.current()
    assert (now.full_opening, now.full_intro, now.reel_opening) == ("highlights", "first", "auto")
    assert SETTINGS["full_opening"].testable and SETTINGS["full_intro"].testable and SETTINGS["reel_opening"].testable
    assert SETTINGS["reel_caption_style"].testable
    assert {"reel_caption_style", "reel_opening", "full_opening", "full_intro"} <= set(now.outside_allowed_keys)


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_the_page_says_what_the_video_opens_with(tmp_path):
    page = (Path(__file__).resolve().parent.parent / "web" / "app.html").read_text(encoding="utf-8")
    js = "".join(re.search(rf"^function {name}\(.*?^}}\n", page, re.DOTALL | re.MULTILINE)[0] for name in ("clock", "finalNote"))
    at = {"final_offset_s": 80, "intro_s": 7}
    said = {
        "Opens with the intro and the highlights reel; the full meeting starts at 01:20.": [at, {**at, "opening": "highlights"}],
        "Opens with the intro and its best moment; the full meeting starts at 01:20.": [{**at, "opening": "best_moment"}],
        "Opens with its best moment and the intro; the full meeting starts at 01:20.":
            [{**at, "opening": "best_moment", "intro_at_s": 20}],
        "Opens with the intro; the full meeting starts at 00:07.": [{"final_offset_s": 7, "intro_s": 7, "opening": "none"}],
        "The cleaned meeting.": [{"opening": "none"}],
        "The cleaned meeting. No highlights reel for this one.": [{}, {"opening": "highlights"}],
    }
    jobs = [job for group in said.values() for job in group]
    script = tmp_path / "note.js"
    script.write_text(f"{js}\nconsole.log(JSON.stringify({json.dumps(jobs)}.map(finalNote)));", encoding="utf-8")
    done = subprocess.run(["node", str(script)], check=True, capture_output=True, text=True, encoding="utf-8")
    assert json.loads(done.stdout) == [note for note, group in said.items() for _ in group]


# ------------------------------------------------------------------ which moment is the best


def _lines(n=60, length=4.0, question=()):
    return [SegmentJudgment(index=i, start=i * length, end=i * length + length - 0.3, speaker="Maya", decision="keep",
                            text=f"Is it line {i}?" if i in question else f"This is line {i}.") for i in range(n)]


def _good(i, first, last, own, lines, **kw):
    return Moment(id=i, start=lines[first].start, end=lines[last].end, first_index=first, last_index=last, score=kw.pop("rank", 9.0),
                  raw_score=own, category=kw.pop("category", "concept"), reranked=True, title=f"Moment {i}", **kw)


def _choose(moments, lines, opts=None, private=None, **settings):
    publishing.save({"full_opening": "best_moment", **settings})
    job = JobRecord(job_id="j", status=JobStatus.SLICING)
    media = SimpleNamespace(fps=Fraction(25), total_frames=round(lines[-1].end * 25))
    edl = SimpleNamespace(ranges=[SimpleNamespace(start=0.0, end=lines[-1].end)])
    found = pipeline._opening(job, publishing.current(), opts or JobOptions(), moments, lines, edl, [], media, 0,
                              lines[-1].end, publishing.effective(), private=private)
    return found, job


def test_the_full_video_opens_on_the_moment_that_was_scored_best():
    lines = _lines()
    moments = [_good(0, 14, 24, 7, lines), _good(1, 30, 42, 9, lines, peak_index=34), _good(2, 45, 55, 9.5, lines, category="funny")]
    found, job = _choose(moments, lines)
    assert found.kind == "best_moment" and found.moment.id == 1 and not job.warnings
    [piece] = found.edl.ranges
    assert 15 <= piece.end - piece.start <= 30 and lines[30].start <= piece.start and piece.end <= lines[42].end + 0.1
    assert piece.start <= lines[34].start and lines[34].start - piece.start <= 15  # the best line comes soon
    short, _ = _choose(moments, lines, full_opening_seconds=15)
    assert short.edl.ranges[0].end - short.edl.ranges[0].start < piece.end - piece.start


def test_a_private_stretch_moves_the_choice_to_the_next_moment():
    lines = _lines()
    moments = [_good(0, 14, 24, 7, lines), _good(1, 30, 42, 9, lines, peak_index=34)]
    found, _ = _choose(moments, lines, private=[(lines[34].start, lines[34].end)])
    assert found.moment.id == 0


def test_without_a_good_moment_the_video_starts_with_the_meeting_and_says_so():
    lines = _lines()
    for moments in ([], [_good(0, 20, 22, 9, lines)], [_good(0, 20, 30, 9, lines, rank=2.0)], [_good(0, 0, 8, 9, lines)]):
        found, job = _choose(moments, lines)
        assert found.kind == "none" and found.edl is None
        assert job.warnings == ["no moment was good and long enough to start the video with; it starts with the meeting"]
    found, job = _choose([_good(0, 20, 30, 9, lines)], lines, opts=JobOptions(highlights_target_s=0))
    assert found.kind == "none" and not job.warnings  # asked for on this one job


@pytest.mark.parametrize(("choices", "order"), [
    ({}, "intro+highlights+card+cleaned+outro"),
    ({"full_intro": "after_opening"}, "highlights+intro+card+cleaned+outro"),
    ({"full_intro": "off"}, "highlights+card+cleaned+outro"),
    ({"full_opening": "best_moment", "full_intro": "after_opening"}, "opening+intro+card+cleaned+outro"),
    ({"full_opening": "none"}, "intro+cleaned+outro"),
])
def test_a_whole_job_is_put_together_as_the_settings_say(monkeypatch, choices, order):
    calls = []
    _scored_meeting(monkeypatch, calls)
    _owner_clips()
    publishing.save({**choices, "highlights_file_enabled": False})
    job = _make_job("job-order", native_transcript_path="t.vtt", title="Weekly sync")
    pipeline.run_pipeline(job, lambda j: None)
    assert job.status == JobStatus.DONE, job.error
    assert not [w for w in job.warnings if "starts with" in w or "highlight" in w or "intro" in w], job.warnings
    folder = get_settings().jobs_dir / job.job_id
    assert (folder / job.artifacts["final.mp4"].path).read_bytes() == b"mp4:" + order.encode()
    # what is not shown is not made either
    assert (("track", "highlights") in calls) == ("highlights" in order)
    assert (("track", "opening") in calls) == ("opening" in order)
    assert (job.intro_s > 0) == ("intro" in order)


# ------------------------------------------------------------------ Shorts and topic videos


def _two_openings(lines):
    """The claim on line 23 scored best, the question on line 21 second."""
    return _good(0, 20, 30, 9, lines, short_worthy=True, stands_alone=9, peak_index=25, short_start=lines[23].start,
                 openings=[(lines[23].start, 9.0), (lines[21].start, 7.0)])


@pytest.mark.parametrize(("opening", "line", "mark"), [("auto", 23, ""), ("claim", 23, ""), ("question", 21, "question")])
def test_a_short_opens_on_the_line_the_owner_wants(opening, line, mark):
    publishing.save({"reel_opening": opening})
    lines = _lines(question={21})
    [clip], _ = ranked_shorts([_two_openings(lines)], lines, min_s=20, max_s=60)
    assert clip.start == lines[line].start and clip.opens_on == mark


def test_without_a_question_among_the_lines_it_is_as_with_auto():
    publishing.save({"reel_opening": "question"})
    lines = _lines()
    [clip], _ = ranked_shorts([_two_openings(lines)], lines, min_s=20, max_s=60)
    assert clip.start == lines[23].start and clip.opens_on == ""
    m = _two_openings(_lines(question={21, 23}))
    assert [q for _, q in opening_lines(m, _lines(question={21, 23}), "claim")] == [True, True]


def test_a_topic_video_opens_on_the_question_too():
    lines = [{**s, "text": "Why is that?" if i == 114 else "So it is."} for i, s in enumerate(segs())]
    m = moment(0, 400, 1000, peak_index=117, short_start=464.0, openings=[(464.0, 9.0), (456.0, 6.0)])
    whole, chapters = plain()
    for opening, at in (("auto", 464.0), ("claim", 464.0), ("question", 456.0)):
        cut = topics.pick_cuts(whole, chapters, [m], cfg(reel_opening=opening), segments=lines)[0]
        assert cut.open_span[0] == at and 15 <= cut.open_span[1] - at <= 40


def test_the_ai_is_only_asked_for_the_question_when_the_owner_wants_it():
    plain_prompt, asking = rerank_prompt("learning", "useful"), rerank_prompt("learning", "useful", True)
    assert QUESTION_NOTE not in plain_prompt and asking.replace(QUESTION_NOTE, "") == plain_prompt
    assert len(QUESTION_NOTE) / 3.5 < 35


def _plan(keep, opens_on, max_s=60.0):
    text = ["How does the system check itself?", "A thermostat reads the room and compares to the target.",
            *(f"{t}." for t in reel.TEXT[2:])]
    clip, words, times, starts, _ = reel.meeting(text=text)
    caller = reel.FakeCaller(reel.answer(keep=keep))
    board = plan_reel(clip.model_copy(update={"opens_on": opens_on}), words, times, caller=caller, min_s=3.0, max_s=max_s)
    return board, caller.calls[0][1], starts


def test_a_reel_keeps_the_question_it_opens_on():
    board, asked, starts = _plan([[7, 35]], "question")
    assert asked.endswith("Open on the question in words 1 to 6: the reel answers it.")
    assert board.keep[0][0] == pytest.approx(starts[1], abs=0.1)
    board, asked, starts = _plan([[7, 35]], "")
    assert "Open on the question" not in asked and board.keep[0][0] == pytest.approx(starts[7], abs=0.1)
    # with no room for it the reel starts where the plan says
    board, _, starts = _plan([[7, 35]], "question", max_s=15.5)
    assert board.keep[0][0] == pytest.approx(starts[7], abs=0.1)
