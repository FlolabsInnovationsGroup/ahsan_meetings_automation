"""No word is cut in half: every cut of the full video, the topic cut and the Shorts lies
where it is quiet (edl/quiet.py), and a word whose time is a guess is not cut beside.
Drawn speech, so where each word lies is known."""

import dataclasses
import random
import shutil
import subprocess
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import deliver
import pipeline as pipeline_module
from core.errors import RenderAssertError
from core.models import Decision, ShortClip, Word
from core.timeline import to_frame
from edl import build_edl
from edl.quiet import Quiet
from publish import settings as pub_settings
from reel import storyboard as board
from reel.model import Storyboard
from reel.storyboard import NotForReel, plan_reel
from slice import align
from slice.silence import _db, fine_levels, measured_levels
from tests.made_up_sound import RATE, save_wav, speech, words_of
from tests.test_reel_storyboard import FakeCaller, answer, meeting

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="needs ffmpeg/ffprobe on PATH")
LINES = 31  # every second one is taken out: 30 cuts
WORDS_A_LINE = 7


@pytest.fixture(scope="module")
def talk(tmp_path_factory):
    """31 lines of drawn speech, and what a transcript says of them: each line's time is off by up to 0.35 s."""
    spoken, t = [], 0.4
    rng = random.Random(7)
    for _ in range(LINES):
        line = [(t + a, t + b) for a, b in words_of(30.0, sentence=100, seed=rng.randrange(999))[:WORDS_A_LINE]]
        spoken.append(line)
        t = line[-1][1] + rng.uniform(0.25, 0.6)
    seconds = round(t + 0.5, 2)
    sound = speech([w for line in spoken for w in line], seconds)
    marks = [0.0] + [(a[-1][1] + b[0][0]) / 2 + rng.uniform(-0.35, 0.35) for a, b in zip(spoken, spoken[1:], strict=False)] + [seconds]  # noqa: RUF007
    lines = [Word(word=f"Line {k} is said here.", start=round(marks[k], 3), end=round(marks[k + 1], 3), speaker="A")
             for k in range(LINES)]
    return SimpleNamespace(spoken=spoken, sound=sound, seconds=seconds, lines=lines,
                           path=save_wav(tmp_path_factory.mktemp("talk") / "talk.wav", sound))


def _split(talk, edges):
    """The edges that lie inside a word (10 ms of its soft edge don't count)."""
    return [t for t in edges if any(a + 0.01 < t < b - 0.01 for line in talk.spoken for a, b in line)]


def _cut(talk, quiet):
    decisions = [Decision(start=w.start, end=w.end, decision="remove" if k % 2 else "keep") for k, w in enumerate(talk.lines)]
    return build_edl(decisions, talk.lines, talk.seconds, fps="25", fade_frames=2, quiet=quiet,
                     total_frames=int(talk.seconds * 25))


@needs_ffmpeg
def test_thirty_cuts_land_in_silence(talk, tmp_path):
    quiet = Quiet(measured_levels(talk.path, tmp_path / "levels.npz", talk.seconds))
    ranges = _cut(talk, quiet).ranges
    edges = [t for r in ranges for t in (r.start, r.end)][1:-1]
    assert len(edges) == 30
    assert _split(talk, edges) == []
    for t in edges:  # and by ear: the 20 ms around the cut are far below the voice
        at = round(t * RATE)
        assert _db((talk.sound[at - 480: at + 480] * 32767).reshape(1, -1))[0] < -45, t
    # the same cuts where the transcript has them: that is what was wrong
    assert len(_split(talk, [t for r in _cut(talk, None).ranges for t in (r.start, r.end)][1:-1])) >= 4


@needs_ffmpeg
def test_a_part_starts_a_little_before_the_voice(talk, tmp_path):
    quiet = Quiet(measured_levels(talk.path, tmp_path / "levels.npz", talk.seconds))
    pause = max(range(1, LINES), key=lambda k: talk.spoken[k][0][0] - talk.spoken[k - 1][-1][1])
    first, before = talk.spoken[pause][0][0], talk.spoken[pause - 1][-1][1]
    assert first - before > 0.4
    assert first - quiet.start(first + 0.1) == pytest.approx(0.12, abs=0.055)  # one window of 50 ms
    assert quiet.end(before - 0.1) - before == pytest.approx(0.12, abs=0.055)


def test_in_a_steady_noise_and_with_the_search_off_a_cut_stays():
    flat = Quiet(np.full(200, -30.0))
    assert (flat.start(5.0), flat.end(5.0), flat.spot(5.0)) == (5.0, 5.0, 5.0)
    levels = np.full(200, -20.0)
    levels[96:99] = -60.0  # 4.80 to 4.95
    quiet = Quiet(levels)
    assert 4.8 <= quiet.end(5.0) <= 4.95 and 4.8 <= quiet.start(5.0) <= 4.95
    assert quiet.within(0.0).end(5.0) == 5.0
    assert quiet.start(5.0, lo=5.0) == 5.0  # never past the border it is given


def test_what_must_go_only_ever_grows():
    levels = np.full(400, -20.0)
    for a in (90, 150):  # quiet inside the private line, right beside its edges
        levels[a: a + 4] = -60.0
    never = [(4.4, 7.8)]
    edl = build_edl([Decision(start=0, end=20, decision="keep")], [], 20.0, fps="25", never=never, quiet=Quiet(levels), total_frames=500)
    for r in edl.ranges:
        assert min(r.end, 7.8) - max(r.start, 4.4) <= 0.021  # half a frame


@needs_ffmpeg
def test_the_ends_of_a_short_lie_in_a_pause_and_never_in_a_private_line(talk, tmp_path):
    quiet = Quiet(measured_levels(talk.path, tmp_path / "levels.npz", talk.seconds))
    clips = [ShortClip(index=1, moment_id=k, start=talk.lines[k].start, end=talk.lines[k + 5].end, score=9) for k in range(1, 20)]
    moved = [pipeline_module._at_quiet_ends(c, quiet, talk.seconds, 60.0) for c in clips]
    assert _split(talk, [t for c in moved for t in (c.start, c.end)]) == []
    assert _split(talk, [t for c in clips for t in (c.start, c.end)])
    held = pipeline_module._at_quiet_ends(clips[0], quiet, talk.seconds, clips[0].end - clips[0].start)
    assert held.end - held.start <= clips[0].end - clips[0].start + 1e-3  # no longer than a Short may be
    private = [(clips[0].start - 1.0, clips[0].start + 0.5)]
    (kept,) = pipeline_module._off_private([moved[0]], private, quiet)
    assert kept.start >= private[0][1]


@needs_ffmpeg
def test_the_ends_of_a_topic_cut_lie_in_a_pause_and_inside_what_was_kept(talk, tmp_path):
    quiet = Quiet(measured_levels(talk.path, tmp_path / "levels.npz", talk.seconds))
    everything = build_edl([Decision(start=0, end=talk.seconds, decision="keep")], [], talk.seconds, fps="25",
                           total_frames=int(talk.seconds * 25))
    render = SimpleNamespace(quiet=quiet, edl=everything)
    cut = SimpleNamespace(src_start_frame=to_frame(talk.lines[4].start, Fraction(25)),
                          src_end_frame=to_frame(talk.lines[15].start, Fraction(25)),
                          open_span=(talk.lines[7].start, talk.lines[9].end))
    asked = [cut.src_start_frame / 25, cut.src_end_frame / 25, *cut.open_span]
    deliver._to_quiet_spots(cut, render)
    ends = [cut.src_start_frame / 25, cut.src_end_frame / 25, *cut.open_span]
    assert _split(talk, ends) == [] and all(abs(a - b) <= 0.45 for a, b in zip(asked, ends, strict=True))
    first = everything.ranges[0]
    edge = SimpleNamespace(src_start_frame=first.start_frame, src_end_frame=first.end_frame, open_span=None)
    deliver._to_quiet_spots(edge, render)  # an end of a kept piece already is a quiet cut
    assert (edge.src_start_frame, edge.src_end_frame) == (first.start_frame, first.end_frame)


# ------------------------------------------------------------------ inside a reel


@needs_ffmpeg
def test_thirty_cuts_between_words_of_a_reel_land_between_them(talk):
    """The aligner is some 60 ms off; the cut moves to the quietest 20 ms beside it."""
    rng = random.Random(3)
    end = talk.spoken[20][-1][1] + 0.1
    items = [Word(word=" ".join(f"w{i}" for i in range(WORDS_A_LINE)), start=line[0][0], end=line[-1][1], speaker="A")
             for line in talk.spoken[:21]]
    times = align.WordTimes()
    for item, line in zip(items, talk.spoken, strict=False):
        off = rng.uniform(-0.06, 0.06)
        times[id(item)] = [(a + off, b + off) for a, b in line]
        times.scores[id(item)] = [0.9] * len(line)
    clip = ShortClip(index=1, moment_id=0, start=0.1, end=end, score=9)
    toks = board._tokens(clip, items, times)
    keep = []
    for k in range(16):  # words 3-5 of each line stay: 15 joins, 30 ends and beginnings
        mine = toks[k * WORDS_A_LINE: (k + 1) * WORDS_A_LINE]
        keep.append((mine[2].start, mine[4].end))
    quiet = Quiet(fine_levels(talk.path, clip.start, clip.end), 0.12, 0.12, 0.005, 0.02, clip.start)
    moved = board.at_quiet_spots(Storyboard(keep=keep), clip, toks, quiet, 0.4)
    edges = [t for part in moved.keep for t in part][1:-1]
    assert len(edges) == 30 and _split(talk, edges) == []
    assert len(_split(talk, [t for part in keep for t in part][1:-1])) >= 5
    assert board.kept_words(moved, toks) == board.kept_words(Storyboard(keep=keep), toks)  # not a word more or less


def test_a_line_that_was_not_aligned_is_only_cut_at_its_ends():
    clip, words, times, *_ = meeting()
    sure = align.WordTimes()
    sure.update({k: v for k, v in times.items() if k != id(words[1])})  # the second line has no times of its own
    sure.scores = {k: [0.9] * len(v) for k, v in sure.items()}
    asked = answer(keep=[[1, 6], [12, 35]], boards=[])  # from the middle of the second line on
    kept = plan_reel(clip, words, sure, caller=FakeCaller(asked), min_s=5, max_s=60)

    def inside(plan):
        return [t for part in plan.keep for t in part if words[1].start + 0.02 < t < words[1].end - 0.02]
    assert inside(kept) == []
    assert inside(plan_reel(clip, words, times, caller=FakeCaller(asked), min_s=5, max_s=60))  # with measured times it may
    # the same with a time the aligner is hardly sure of
    unsure = align.WordTimes()
    unsure.update(times)
    unsure.scores = {k: [0.1 if k == id(words[1]) else 0.9] * len(v) for k, v in times.items()}
    kept = plan_reel(clip, words, unsure, caller=FakeCaller(asked), min_s=5, max_s=60)
    assert inside(kept) == []


def test_the_aligners_confidence_is_kept_and_the_limit_is_a_setting():
    item = Word(word="one two three", start=0.0, end=3.0, speaker="A")
    times = align.WordTimes()
    times[id(item)] = [(0, 1), (1, 2), (2, 3)]
    times.scores[id(item)] = [0.9, 0.2, None]
    assert align.sure_words(times, item, 0.3) == [True, False, False]
    assert align.sure_words(None, item, 0.3) == [True] * 3  # nobody aligned anything: the times are taken as they are
    assert align.sure_words(align.WordTimes(), item, 0.3) == [False] * 3
    clip = ShortClip(index=1, moment_id=0, start=0.0, end=3.0, score=9)
    assert [t.sure for t in board._tokens(clip, [item], times)] == [True, False, False]
    pub_settings.save({"reel_cut_min_confidence": 0.1})
    assert [t.sure for t in board._tokens(clip, [item], times)] == [True, True, False]


def test_the_score_of_the_aligner_is_read(monkeypatch, tmp_path):
    item = Word(word="one two", start=0.0, end=2.0, speaker="A")
    monkeypatch.setattr(align, "_load_audio", lambda *a: None)
    monkeypatch.setattr(align, "_align_backend", lambda *a: [{"words": [
        {"word": "one", "start": 0.1, "end": 0.5, "score": 0.83}, {"word": "two"}]}])
    got = align.align_clip(tmp_path / "a.flac", [item], 0.0, 2.0)
    assert got.scores == {id(item): [0.83, None]}


def test_a_reel_that_can_only_be_cut_inside_a_guess_is_none():
    clip, words, _, _, _ = meeting(text=["So this one line never ends and the good part is somewhere in the middle of it"])
    with pytest.raises(NotForReel):
        plan_reel(clip, words, align.WordTimes(), caller=FakeCaller(answer(keep=[[5, 9]], boards=[])), min_s=1, max_s=5)


# ------------------------------------------------------------------ a source that stops


@needs_ffmpeg
def test_a_recording_that_stops_decoding_is_an_error_in_ffmpegs_words(tmp_path):
    pytest.importorskip("skia")
    from reel.render import SHORT_BY, frames_of
    from slice.profile import probe_media

    whole = tmp_path / "whole.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=25:duration=8", "-f", "lavfi",
                    "-i", "sine=duration=8", "-c:v", "libx264", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-movflags", "+faststart", str(whole)], check=True)
    media = probe_media(whole)
    assert len(list(frames_of(whole, (150, 200), media))) == 50
    # the file's length is a rounded number: the last frames may repeat, no more than that
    longer = dataclasses.replace(media, total_frames=media.total_frames + SHORT_BY)
    assert len(list(frames_of(whole, (150, 200 + SHORT_BY), longer))) == 50 + SHORT_BY
    broken = tmp_path / "broken.mp4"
    data = whole.read_bytes()
    broken.write_bytes(data[: len(data) // 2])
    with pytest.raises(RenderAssertError, match=r"the meeting's video stops at \d+\.\ds: .*\w{4}"):
        list(frames_of(broken, (50, 190), media))


def test_a_caption_stays_long_enough_to_be_read():
    from slice.captions import Cue, readable

    quick = [Cue(0.0, 0.2, "Right."), Cue(0.25, 0.5, "So"), Cue(0.5, 2.0, "we start here"), Cue(4.0, 4.1, "Yes.")]
    out = readable(quick, 6.0)
    assert " ".join(c.text for c in out) == "Right. So we start here Yes."
    assert all(c.end - c.start >= 0.7 - 1e-6 for c in out)
    assert all(a.end <= b.start + 1e-6 for a, b in zip(out, out[1:], strict=False))  # noqa: RUF007
