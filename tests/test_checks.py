"""Every finished video is looked at and listened to (quality/). Made-up pictures and
sounds only: each fault gets the right verdict, and nothing good is called faulty."""

import itertools
import json
import random
import shutil
import subprocess
import threading
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import outputs as outputs_module
from core.config import get_settings
from core.errors import JobCancelled
from core.models import RenderManifest, RenderPiece
from edl.quiet import Quiet
from publish import describe
from publish import settings as pub_settings
from publish.experiments import JobTests
from quality import checks, report, videos
from quality.checks import Expect, Source, check_full, check_short
from slice.captions import Cue
from slice.ffmpeg_wrapper import measure_lufs
from slice.pipeline import ShortResult
from slice.silence import window_levels
from tests.made_up_sound import save_wav, speech, words_of
from tests.test_quality_bar import _manifest, _rerank, _run, shorts  # noqa: F401  (a fixture)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                  reason="needs ffmpeg/ffprobe on PATH")
SIZE = (216, 384)
SILENCE_DB = -40.0
MOVING = "testsrc2=size={w}x{h}:rate={r}"


def film(folder, *, seconds=8.0, words=None, picture=MOVING, extra="", rate="25", size=SIZE, lufs=-14.0, codec=("libx264",),
         sound=True, name="video.mp4", **voice):
    """A finished video: a moving picture (with an `extra` filter over it) and drawn speech at the right loudness."""
    folder.mkdir(parents=True, exist_ok=True)
    words = words_of(seconds) if words is None else words
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-t", str(seconds), "-i",
           picture.format(w=size[0], h=size[1], r=rate)]
    if sound:
        wav = save_wav(folder / "voice.wav", speech(words, seconds, **voice))
        gain = lufs - measure_lufs(wav)
        cmd += ["-i", str(wav), "-af", f"volume={gain:.2f}dB,alimiter=limit=0.8:level=false", "-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
    cmd += [*(["-vf", extra] if extra else []), "-c:v", *codec, "-pix_fmt", "yuv420p", "-preset", "veryfast", "-g", "250",
            str(folder / name)]
    subprocess.run(cmd, check=True)
    return folder / name


def look(path, work, *, seconds=8.0, cfg=None, **want):
    want = {"size": SIZE, "target_lufs": -14.0, "silence_db": SILENCE_DB, "longest_s": 180.0, **want}
    return check_short(path, Expect(seconds=seconds, **want), cfg or pub_settings.current(), work / "check")


def kinds(found):
    return {(f.check, f.fault) for f in found.findings}


# ------------------------------------------------------------------ each fault, and what it is called


@needs_ffmpeg
def test_a_black_second_is_a_fault(tmp_path):
    path = film(tmp_path, extra="drawbox=color=black:t=fill:enable='between(t,3,4)'")
    found = look(path, tmp_path)
    assert kinds(found) == {("black", True)} and found.failed and found.state == "warn"
    assert found.findings[0].at_s == pytest.approx(3.0, abs=0.1) and found.findings[0].value == pytest.approx(1.0, abs=0.1)
    assert found.notes() == ["the picture is black for 1.0 s at 00:03"]
    assert not (tmp_path / "check").exists()  # nothing is left behind


@needs_ffmpeg
def test_a_frozen_part_is_only_a_note(tmp_path):
    path = film(tmp_path, extra="loop=loop=100:size=1:start=50,setpts=N/25/TB")  # the third second stays for 4 s
    found = look(path, tmp_path, seconds=12.0)
    assert ("frozen", False) in kinds(found) and not any(f.fault for f in found.findings if f.check == "frozen")
    (note,) = [f for f in found.findings if f.check == "frozen"]
    assert note.value == pytest.approx(4.0, abs=0.2) and note.at_s == pytest.approx(2.0, abs=0.2)


@needs_ffmpeg
def test_a_silent_gap_is_a_fault_where_pauses_were_shortened_and_a_note_elsewhere(tmp_path):
    words = [w for w in words_of(8.0) if w[1] < 3.0 or w[0] > 5.0]
    path = film(tmp_path, words=words)
    assert kinds(look(path, tmp_path)) == {("gap", True)}
    assert kinds(look(path, tmp_path, gaps_are_faults=False)) == {("gap", False)}
    assert kinds(look(path, tmp_path, gap_s=3.0)) == set()  # the owner leaves pauses this long in
    assert kinds(look(path, tmp_path, cards=[(2.5, 5.5)])) == set()  # a card may be silent


@needs_ffmpeg
def test_a_clipped_word_is_found_and_a_cut_in_a_pause_is_fine(tmp_path):
    words = words_of(8.0)
    path = film(tmp_path, words=words)
    inside = (words[7][0] + words[7][1]) / 2
    between = (words[5][1] + words[6][0]) / 2
    found = look(path, tmp_path, joins=[between, inside])
    assert kinds(found) == {("split", False)}
    assert found.notes()[0].startswith("1 of 2 cuts go through a word at 00:0")
    assert kinds(look(path, tmp_path, joins=[between])) == set()


@needs_ffmpeg
def test_missing_sound_and_an_empty_first_frame_are_faults(tmp_path):
    assert ("sound", True) in kinds(look(film(tmp_path / "a", sound=False), tmp_path))
    mute = film(tmp_path / "b", extra="", rate="25", name="mute.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(mute), "-c:v", "copy", "-af", "volume=0", "-c:a", "aac",
                    str(tmp_path / "b" / "silent.mp4")], check=True)
    assert ("sound", True) in kinds(look(tmp_path / "b" / "silent.mp4", tmp_path))  # a track with nothing on it
    blank = film(tmp_path / "c", extra="drawbox=color=white:t=fill:enable='lt(t,0.3)'")
    assert kinds(look(blank, tmp_path)) == {("first_frame", True)}


@needs_ffmpeg
def test_the_kind_of_file_is_checked(tmp_path):
    path = film(tmp_path)
    assert kinds(look(path, tmp_path, size=(1080, 1920))) == {("file", True)}
    assert kinds(look(path, tmp_path, seconds=10.0)) == {("file", True)}
    assert kinds(look(path, tmp_path, longest_s=5.0)) == {("file", True)}
    other = film(tmp_path / "x", codec=("mpeg4", "-q:v", "5"))
    assert ("file", True) in kinds(look(other, tmp_path))


@needs_ffmpeg
def test_loudness_and_peaks_are_notes_and_the_limits_are_settings(tmp_path):
    path = film(tmp_path, lufs=-19.0)
    found = look(path, tmp_path)
    assert kinds(found) == {("loudness", False)} and "quieter than it should be" in found.notes()[0]
    assert kinds(look(path, tmp_path, loudness_lu=6.0)) == set()
    assert kinds(look(path, tmp_path, target_lufs=None)) == set()  # the owner switched the levelling off
    pub_settings.save({"check_peak_db": -6})
    assert ("peak", False) in kinds(look(film(tmp_path / "loud"), tmp_path))


def test_captions_that_overlap_or_go_too_quickly_are_counted():
    cfg = pub_settings.current()
    good = [Cue(k * 1.0, k * 1.0 + 0.9, "a few words") for k in range(10)]

    def found(cues):
        out = report.Report()
        checks._captions(out, cues, cfg)
        return out
    assert found(good).findings == [] and found([]).findings == []
    over = [Cue(0, 1.5, "one"), *good[1:]]
    assert "at once" in found(over).notes()[0]
    short = [Cue(0, 0.3, "one"), Cue(1, 1.9, "x" * 40), *good[2:]]  # two of ten: too short, too many letters a second
    assert found(short).notes() == ["2 of 10 captions are gone too quickly to be read"]
    assert found([Cue(0, 0.3, "one"), *good[1:]]).findings == []  # one in ten is allowed


def test_a_video_that_cannot_be_checked_is_not_blamed_and_a_cancelled_job_stops(tmp_path, monkeypatch):
    found = look(tmp_path / "gone.mp4", tmp_path)
    assert (found.state, found.failed) == ("", False) and found.as_dict()["state"] == "unchecked"
    (tmp_path / "junk.mp4").write_bytes(b"no video")
    assert look(tmp_path / "junk.mp4", tmp_path).state == ""

    def cancelled(*a, **k):
        raise JobCancelled("stop")
    monkeypatch.setattr(checks, "_look", cancelled)
    with pytest.raises(JobCancelled):
        look(tmp_path / "junk.mp4", tmp_path)


# ------------------------------------------------------------------ no false alarms


def _good(n):
    """One of twenty videos nobody would complain about: other pictures, paces, voices, lengths, frame rates."""
    rng = random.Random(n)
    pictures = ("testsrc2=size={w}x{h}:rate={r}", "mandelbrot=size={w}x{h}:rate={r}:end_scale=0.1",
                "life=size={w}x{h}:rate={r}:mold=10:ratio=0.3:death_color=#222222:life_color=#ddeeff",
                "testsrc=size={w}x{h}:rate={r}")
    extras = ("", "eq=brightness=-0.35", "drawbox=x=0:y=0:w=iw:h=ih/2:color=white:t=fill", "hue=s=0",
              "drawbox=color=0x202020:t=fill:enable='between(t,2,2.4)'")
    return {"seconds": rng.choice([6.0, 8.0, 11.0]), "picture": pictures[n % 4], "extra": extras[n % 5],
            "rate": rng.choice(["25", "30", "30000/1001"]), "pitch": rng.uniform(90, 230), "seed": n,
            "room_db": rng.uniform(-75, -55)}


@needs_ffmpeg
@pytest.mark.parametrize("n", range(20))
def test_twenty_good_videos_pass_without_a_note(tmp_path, n):
    made = _good(n)
    words = words_of(made["seconds"], word=0.24 + 0.01 * (n % 9), gap=0.07 + 0.005 * (n % 8), pause=0.3 + 0.04 * (n % 10), seed=n)
    path = film(tmp_path, words=words, **made)
    joins = [(a[1] + b[0]) / 2 for a, b in list(itertools.pairwise(words))[2::4]]
    cues = [Cue(a, max(b, a + 0.8), "some words here") for a, b in ((w[0], w[1]) for w in words[::4])]
    found = look(path, tmp_path, seconds=made["seconds"], joins=joins, captions=cues)
    assert found.state == "pass", (n, found.notes(), found.measured)


# ------------------------------------------------------------------ the full video


def _long(path, source, seconds=40.0):
    """What check_full is told of a video that shows the recording from its start."""
    piece = RenderManifest(kind="cleaned", fps="25", width=SIZE[0], height=SIZE[1],
                           pieces=[RenderPiece(src_start_frame=0, src_end_frame=round(seconds * 25), out_start_frame=0)])
    quiet = Quiet(window_levels(source, seconds))
    return Expect(seconds=seconds, size=SIZE, first_frame=False, target_lufs=-14.0, loudness_lu=3.0,
                  source=Source(source, [(piece, 0.0)], quiet))


@needs_ffmpeg
def test_black_in_a_full_video_is_a_fault_only_when_the_recording_is_not(tmp_path):
    dark = "drawbox=color=black:t=fill:enable='between(t,10,30)'"
    good, black = film(tmp_path, seconds=40.0, name="good.mp4"), film(tmp_path, seconds=40.0, extra=dark, name="black.mp4")
    cfg = pub_settings.current()
    assert check_full(good, _long(good, good), cfg, tmp_path / "w").state == "pass"
    ours = check_full(black, _long(black, good), cfg, tmp_path / "w")
    assert kinds(ours) == {("black", True)} and videos.long_state(ours, cfg) == "hold"
    theirs = check_full(black, _long(black, black), cfg, tmp_path / "w")
    assert kinds(theirs) == {("black", False)} and videos.long_state(theirs, cfg) == "warn"
    assert "the recording itself" in theirs.notes()[0]
    pub_settings.save({"check_failed_long": "warn"})
    assert videos.long_state(ours, pub_settings.current()) == "warn"


def test_a_recording_with_many_black_stretches_is_still_not_our_fault(monkeypatch):
    """Only the longest few are compared with the recording: the others are not held against the video."""
    source = Source(Path("x"), [])
    monkeypatch.setattr(source, "is_black", lambda a, b: True)
    found = report.Report()
    seen = SimpleNamespace(black=[(20.0 * k, 20.0 * k + 12) for k in range(9)], still=[], first=None)
    checks._picture(found, seen, Expect(seconds=200.0, first_frame=False, source=source), pub_settings.current(), 10.0)
    assert found.findings and not found.failed


@needs_ffmpeg
def test_a_topic_cut_forgives_the_recording_its_pauses_and_still_slides(tmp_path):
    words = [w for w in words_of(16.0) if w[1] < 5 or w[0] > 10]
    still = "loop=loop=150:size=1:start=125,setpts=N/25/TB,trim=duration=16"  # nothing moves for 6 s
    rec = film(tmp_path, seconds=16.0, words=words, extra=still, name="rec.mp4")
    full = film(tmp_path, seconds=16.0, name="full.mp4")
    cfg = pub_settings.current()

    def topic(path, source):
        want = _long(path, source, 16.0)
        want.silence_db = SILENCE_DB
        return check_short(path, want, cfg, tmp_path / "w")
    same = topic(rec, rec)
    assert not same.failed and "frozen" not in {f.check for f in same.findings}
    lost = topic(rec, full)  # the recording moves and speaks there: the fault is ours
    assert {("gap", True), ("frozen", False)} <= kinds(lost)


# ------------------------------------------------------------------ what a fault leads to


class Bench:
    """Stands for the checks: says what is wrong with the first and with the second try."""

    def __init__(self, monkeypatch, *found):
        self.found, self.styles = list(found), []
        monkeypatch.setattr(videos, "short", self._short)
        monkeypatch.setattr(videos, "full", lambda *a: report.Report())
        real = outputs_module.render_short_clip

        def render(*a, style="", **k):
            self.styles.append(style)
            return real(*a, style=style, **k)
        monkeypatch.setattr(outputs_module, "render_short_clip", render)

    def _short(self, *a):
        made = report.Report()
        note = self.found.pop(0)
        if note:
            made.add("black" if "black" in note else "loudness", note, fault="black" in note)
        return made


def test_a_faulty_short_is_made_once_more_in_the_new_look(shorts, monkeypatch):  # noqa: F811
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    bench = Bench(monkeypatch, "the picture is black for 1.0 s", "")
    job = _run()
    assert bench.styles == ["reel", "new"]
    (row,) = _manifest(job)["shorts"]
    assert row["quality_state"] == "pass" and row["fell_back"] == "the picture is black for 1.0 s"
    assert any("made again in the standard look" in w for w in job.warnings)


def test_a_second_fault_drops_the_reel_and_says_so(shorts, monkeypatch):  # noqa: F811
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    Bench(monkeypatch, "the picture is black for 1.0 s", "the picture is black for 2.0 s")
    job = _run()
    folder = get_settings().jobs_dir / job.job_id
    assert _manifest(job)["shorts"] == [] and not list(folder.rglob("short_01.mp4"))
    assert job.artifacts["shorts/short_01.mp4"].status == "failed"
    assert job.no_short_reason == "No Short: it was made twice, and both times the picture is black for 2.0 s."
    assert any("thrown away" in w for w in job.warnings)


@pytest.mark.parametrize(("choice", "state"), [("hold", "hold"), ("warn", "warn")])
def test_the_owner_can_keep_a_faulty_short_back_or_let_it_go(shorts, monkeypatch, choice, state):  # noqa: F811
    pub_settings.save({"check_failed_short": choice})
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    Bench(monkeypatch, "the picture is black for 1.0 s", "the picture is black for 2.0 s")
    job = _run()
    (row,) = _manifest(job)["shorts"]
    assert row["quality_state"] == state and row["quality_notes"] == ["the picture is black for 2.0 s"]
    held = describe.short_held(describe.load_shorts(job)[0], job)
    assert (held is not None) == (choice == "hold")


def test_a_note_does_not_make_a_short_again_and_checks_can_be_switched_off(shorts, monkeypatch):  # noqa: F811
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    bench = Bench(monkeypatch, "it is 2.0 LU quieter than it should be")
    job = _run()
    assert bench.styles == ["reel"] and _manifest(job)["shorts"][0]["quality_state"] == "warn"
    pub_settings.save({"checks_on": False})
    job = _run("bar-2")  # the bench has no answer left: it must not be asked
    assert _manifest(job)["shorts"][0]["quality_state"] is None and job.quality_state == ""


def test_a_fault_of_the_full_video_holds_the_meeting_and_a_note_never_does(shorts, monkeypatch):  # noqa: F811
    from autopilot.engine import Engine

    _rerank(monkeypatch, [3, 3, 3, 3, 3])
    Bench(monkeypatch)
    faulty = report.Report()
    faulty.add("black", "the picture is black for 20 s", fault=True, at_s=60.0)
    note = report.Report()
    note.add("loudness", "it is 4.0 LU quieter than it should be")
    for k, (found, state) in enumerate([(faulty, "hold"), (note, "warn")]):
        monkeypatch.setattr(videos, "full", lambda *a, found=found: found)
        job = _run(f"bar-{k}")
        assert job.quality_state == state and _manifest(job)["final"]["quality_state"] == state
        why = Engine._hold_reason(SimpleNamespace(_posting_lock=threading.Lock(), _claims={}), "u", job, pub_settings.current(), describe)
        assert ("a check of the final video found a fault: the picture is black" in (why or "")) == (state == "hold")


def test_the_results_are_written_beside_the_videos(tmp_path):
    found = report.Report(measured={"lufs": -14.2})
    found.add("peak", "its loudest peak is 0.2 dB", value=0.2)
    report.save(tmp_path, "final.mp4", found.as_dict())
    report.save(tmp_path, "shorts/short_01.mp4", report.Report().as_dict())
    data = json.loads((tmp_path / report.FILE).read_text(encoding="utf-8"))
    assert data["final.mp4"]["state"] == "warn" and data["shorts/short_01.mp4"]["state"] == "pass"
    assert report.worst("", "warn", "pass") == "warn" and report.worst("hold", "warn") == "hold"


@needs_ffmpeg
def test_a_short_is_judged_by_what_the_job_knows_of_it(tmp_path):
    """The expectations are put together from the render's own result: end card, cuts, level."""
    path = film(tmp_path, seconds=8.0, words=[w for w in words_of(8.0) if w[1] < 5.5],
                extra="drawbox=color=white:t=fill:enable='gte(t,6)'")
    clip = SimpleNamespace(index=1)
    result = ShortResult(clip, path, path.with_suffix(".srt"), 200, 8.0, 0, style="reel", gain_db=0.0, speech_s=6.0, joins=[2.0])
    silences = SimpleNamespace(ranges=[(1.0, 2.0)], threshold_db=SILENCE_DB, note="")
    shape = SimpleNamespace(trim_pauses=True, max_pause_s=0.6, target_lufs=-14.0)
    found = videos.short(result, shape, silences, pub_settings.current(), tmp_path, "shorts/short_01.mp4", SIZE)
    assert not found.failed and found.measured["cuts"] == 1
    assert json.loads((tmp_path / "quality.json").read_text())["shorts/short_01.mp4"]["state"] == found.state
    result.speech_s = None  # without a card the silent end is worth a note, never the Short
    found = videos.short(result, shape, silences, pub_settings.current(), tmp_path, "x", SIZE)
    assert ("gap", False) in kinds(found) and not found.failed


@needs_ffmpeg
def test_only_a_pause_between_two_words_is_a_fault(tmp_path):
    late = film(tmp_path, words=[w for w in words_of(8.0) if w[0] > 2.0])
    assert kinds(look(late, tmp_path)) == {("gap", False)}
    early = film(tmp_path / "b", words=[w for w in words_of(8.0) if w[1] < 5.0], extra="drawbox=color=white:t=fill:enable='gte(t,7)'")
    assert kinds(look(early, tmp_path, cards=[(7.0, 8.0)])) == {("gap", False)}  # it ends in the end card


@needs_ffmpeg
@pytest.mark.parametrize("style", ["new", "reel"])
def test_a_short_that_ends_in_a_pause_is_cut_there_and_made_once(tmp_path, monkeypatch, style):
    """The transcript's last line ends 1.1 s after the voice: the end moves, and nothing is thrown away."""
    from core.models import ShortClip, Word
    from slice.fonts import find_font
    from slice.profile import probe_media

    monkeypatch.setenv("SHORTS_WIDTH", "216")
    monkeypatch.setenv("SHORTS_HEIGHT", "384")
    get_settings.cache_clear()
    pub_settings.save({"shorts_style": style, "shorts_end_card": False, "shorts_layout": "fit"})
    spoken = [w for w in words_of(12.0) if w[1] < 6.4]
    source = film(tmp_path, seconds=12.0, words=[*spoken, (10.0, 11.5)], size=(320, 180))
    last = spoken[-1][1]
    lines = [Word(word="First we look at the plan.", start=0.1, end=3.0, speaker="A"),
             Word(word="And then we start the work.", start=3.0, end=last + 1.1, speaker="A")]
    (tmp_path / "silences.json").write_text(json.dumps({"silences": [[last, 10.0]], "threshold_db": SILENCE_DB, "audio_s": 12.0}))
    clip = ShortClip(index=1, moment_id=0, start=0.0, end=last + 1.6, score=9, title="The plan")
    inp = SimpleNamespace(job_dir=tmp_path, source=source, media=probe_media(source), words=lines, title="Demo", recording_type=None,
                          job_id="j", shorts=[clip], spares=[], shorts_most=1, critic=None, reel_plan=None, private=[], tests=JobTests(), openings={})
    out = SimpleNamespace(shorts=[], artifacts={}, warnings=[], refused=[], no_short_reason="")
    styles, real = [], outputs_module.render_short_clip
    monkeypatch.setattr(outputs_module, "render_short_clip", lambda *a, style, **k: styles.append(style) or real(*a, style=style, **k))

    def broke(name, label, exc):
        raise exc
    outputs_module._render_shorts(inp, out, pub_settings.looks().shorts, source, tmp_path / "w", find_font(), broke, None)
    assert styles == [style]
    (made,) = out.shorts  # (without an AI the reel falls back to the new look)
    assert made.duration_s == pytest.approx(last + pub_settings.current().shorts_max_pause_s, abs=0.15) and not made.joins
    assert "gap" not in {f["check"] for f in made.checks["findings"]} and made.clip == clip
    assert made.trimmed_s == pytest.approx(clip.end - made.duration_s, abs=0.05)
    assert " ".join(c.text for c in made.cues) == "First we look at the plan. And then we start the work."


@needs_ffmpeg
@pytest.mark.parametrize("silences", [None, SimpleNamespace(ranges=[], threshold_db=-40.0, note="speech and pauses are alike")])
def test_a_pause_of_the_talk_is_no_fault_when_no_pause_was_shortened(tmp_path, silences):
    """Zoom writes a pause as no sound at all. Where the job can't tell pauses, they stay in: not a reason to drop a reel."""
    path = film(tmp_path, words=[w for w in words_of(8.0) if w[1] < 3.0 or w[0] > 4.6], room_db=-200)
    result = ShortResult(SimpleNamespace(index=1), path, path.with_suffix(".srt"), 200, 8.0, 0, style="reel", gain_db=0.0)
    shape = SimpleNamespace(trim_pauses=True, max_pause_s=0.6, target_lufs=-14.0)
    found = videos.short(result, shape, silences, pub_settings.current(), tmp_path, "x", SIZE)
    assert kinds(found) == {("gap", False)}


def test_where_two_pieces_meet():
    made = RenderManifest(kind="cleaned", fps="25", width=2, height=2, pieces=[
        RenderPiece(src_start_frame=0, src_end_frame=50, out_start_frame=0),
        RenderPiece(src_start_frame=100, src_end_frame=150, out_start_frame=50)])
    assert checks.joins_of(made, 3.0) == [5.0]
    source = Source(Path("x"), [(made, 3.0)])
    assert source.time(5.5) == pytest.approx(float(Fraction(100, 25)) + 0.5) and source.time(1.0) is None


def test_a_long_topic_cut_is_measured_without_much_memory():
    import tracemalloc

    pcm = np.tile(np.arange(-400, 400, dtype="<i2"), 16000 * 60 * 40 // 800)  # forty minutes
    tracemalloc.start()
    levels = checks._levels(pcm, 0.05)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert len(levels) == 40 * 60 * 20 and np.ptp(levels) < 0.1
    assert peak < 60_000_000


@needs_ffmpeg
def test_a_video_that_can_not_be_checked_is_said_so(tmp_path):
    path = tmp_path / "short_01.mp4"
    path.write_bytes(b"this is no video")
    cfg = pub_settings.current()
    found = check_short(path, Expect(seconds=8.0), cfg, tmp_path / "w")
    (note,) = found.notes()
    assert note.startswith("it could not be checked") and found.state == "" and not found.failed
    result = ShortResult(SimpleNamespace(index=1), path, path, 200, 8.0, 0)
    outputs_module._judged(result, found, cfg)
    assert result.quality_notes == [note]  # from here it reaches the job's warnings
    assert report.Report(problem=report.OFF).notes() == []  # the owner knows


@pytest.mark.parametrize(("choice", "state"), [("hold", "hold"), ("warn", "warn"), ("drop", "dropped")])
def test_the_results_say_what_was_decided(shorts, monkeypatch, choice, state):  # noqa: F811
    pub_settings.save({"check_failed_short": choice})
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    Bench(monkeypatch, "the picture is black for 1.0 s", "the picture is black for 2.0 s")
    faulty = report.Report()
    faulty.add("black", "the picture is black for 20 s", fault=True)
    monkeypatch.setattr(videos, "full", lambda *a: faulty)
    job = _run()
    data = json.loads((get_settings().jobs_dir / job.job_id / report.FILE).read_text(encoding="utf-8"))
    assert data["shorts/short_01.mp4"]["state"] == state and data["final.mp4"]["state"] == "hold"


BLACK = ("the picture is black for 1.0 s", "the picture is black for 2.0 s")


def test_the_owner_can_have_the_next_best_moment_tried(shorts, monkeypatch):  # noqa: F811
    pub_settings.save({"check_failed_short": "next"})
    _rerank(monkeypatch, [9, 8, 3, 3, 3])
    Bench(monkeypatch, *BLACK, "")
    job = _run()
    (row,) = _manifest(job)["shorts"]
    assert (row["title"], row["file"], row["quality_state"]) == ("m1", "shorts/short_01.mp4", "pass")
    assert job.artifacts["shorts/short_01.mp4"].status == "ok" and job.no_short_reason == ""
    assert any("thrown away" in w for w in job.warnings)
    assert [r["title"] for r in _manifest(job)["shorts_refused"]] == ["m0"]


def test_the_tries_for_another_moment_end(shorts, monkeypatch):  # noqa: F811
    pub_settings.save({"check_failed_short": "next", "reel_max_tries": 2, "reel_no_plan": "plain"})
    _rerank(monkeypatch, [9, 9, 9, 9, 9])
    Bench(monkeypatch, *BLACK, *BLACK)
    job = _run()  # a faulty one is not made a third time without drawings either
    assert _manifest(job)["shorts"] == [] and not shorts.plain
    assert job.no_short_reason == ("No reel: 2 moments were tried. The best one was made twice, and both times the picture is "
                                   "black for 2.0 s.")


def _with_critic(monkeypatch, **critic):
    real = outputs_module.render_short_clip

    def render(*a, style="", **k):
        result = real(*a, style=style, **k)
        if style == "reel":
            result.critic = {"percent": 80, "reason": "opens too slowly for a stranger", "decided": False, **critic}
        return result
    monkeypatch.setattr(outputs_module, "render_short_clip", render)


def test_the_second_try_does_not_carry_a_verdict_on_other_words(shorts, monkeypatch):  # noqa: F811
    """The new look has the whole moment, also what the reel's plan had cut out."""
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    bench = Bench(monkeypatch, BLACK[0], "")
    _with_critic(monkeypatch, state="pass")
    (row,) = _manifest(_run())["shorts"]
    assert bench.styles == ["reel", "new"] and row["critic"]["state"] == "not_checked"


@pytest.mark.parametrize("choice", ["drop", "hold", "warn"])
def test_what_the_second_opinion_cut_off_does_not_come_back(shorts, monkeypatch, choice):  # noqa: F811
    pub_settings.save({"check_failed_short": choice, "critic_mode": "decide"})
    _rerank(monkeypatch, [9, 3, 3, 3, 3])
    bench = Bench(monkeypatch, BLACK[0])
    _with_critic(monkeypatch, state="fix", decided=True)
    job = _run()
    assert bench.styles == ["reel"]
    if choice == "drop":
        assert _manifest(job)["shorts"] == [] and job.no_short_reason == f"No Short: it was made, and {BLACK[0]}."
    else:
        (row,) = _manifest(job)["shorts"]
        assert (row["quality_state"], row["critic"]["state"]) == (choice, "fix")
