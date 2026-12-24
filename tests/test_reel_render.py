"""The reel, really drawn: a made-up two-camera Zoom grid goes through render_reel with the
real name reader, and through both older looks. The cut-out model is a 14 MB file that only
the server's image and CI have: elsewhere a stand-in cuts the drawn person out by colour."""

import dataclasses
import os
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

if not os.environ.get("REQUIRE_REEL_MODEL"):  # CI sets it: there a missing part fails, it never skips
    for part in ("skia", "cv2", "onnxruntime", "rapidocr_onnxruntime"):
        pytest.importorskip(part)

import cv2

import slice.pipeline as sp
from archive import edit_map
from core.errors import RenderAssertError
from core.models import ShortClip, Word
from publish import settings as pub_settings
from quality import videos
from reel import render, speaker
from reel.model import Board, Item, Storyboard
from reel.space import SAFE, Space
from slice import align
from slice.ffmpeg_wrapper import extract_audio_flac
from slice.fonts import find_font
from slice.profile import probe_header, probe_media
from slice.silence import SilenceMap
from tests.made_up_sound import save_wav, speech, words_of

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
                                reason="needs ffmpeg/ffprobe on PATH")
W, H, FPS, SECONDS = 1280, 720, 25, 16
WALL = (120, 96, 70)  # BGR
SHIRTS = {"Maya Lopez": (40, 40, 200), "Ben Carter": (60, 170, 60)}  # red, green
SAID = ["The cache keeps the last answer for a minute.", "So the second question costs us nothing at all.",
        "This part is about lunch and has to go.", "That is why the page feels so quick now."]


def _grid(path, wav):
    """Two cameras side by side with their names, as Zoom records a gallery."""
    out = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                            "-i", "-", "-i", str(wav), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "160k", str(path)], stdin=subprocess.PIPE)
    w, h, top = W // 2, W // 2 * 9 // 16, (H - W // 2 * 9 // 16) // 2
    for n in range(SECONDS * FPS):
        frame = np.zeros((H, W, 3), np.uint8)
        for k, (name, shirt) in enumerate(SHIRTS.items()):
            box = frame[top: top + h, k * w: (k + 1) * w]
            box[:] = WALL
            x = w // 2 + round(14 * np.sin(n / 9 + k))
            cv2.ellipse(box, (x, h + 40), (150, 170), 0, 0, 360, shirt, -1, cv2.LINE_AA)
            cv2.circle(box, (x, 130), 62, (150, 180, 225), -1, cv2.LINE_AA)
            cv2.ellipse(box, (x, 158), (20, 4 + n % 6), 0, 0, 360, (60, 60, 120), -1, cv2.LINE_AA)
            cv2.rectangle(box, (0, h - 30), (150, h), (26, 26, 26), -1)
            cv2.putText(box, name, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        out.stdin.write(frame.tobytes())
    out.stdin.close()
    assert out.wait() == 0
    return path


class ByColour:
    """Stands in for the cut-out model: the person is what isn't wall."""

    def reset(self):
        pass

    def __call__(self, box):
        far = np.abs(box.astype(int) - WALL).sum(axis=2) > 60
        return cv2.resize(far.astype(np.float32), (speaker.MATTE_W, round(box.shape[0] * speaker.MATTE_W / box.shape[1])))


@pytest.fixture(scope="module")
def zoom(tmp_path_factory):
    folder = tmp_path_factory.mktemp("zoom")
    paced = words_of(60.0, first=0.3, word=0.3, gap=0.07, sentence=9, pause=0.4)
    lines, times, k = [], align.WordTimes(), 0
    for text in SAID:
        n = len(text.split())
        line = Word(word=text, start=paced[k][0], end=paced[k + n - 1][1], speaker="Maya Lopez")
        lines.append(line)
        times[id(line)] = paced[k: k + n]
        times.scores[id(line)] = [0.9] * n
        k += n
    assert lines[-1].end < SECONDS - 0.4
    lines.append(Word(word="Yes.", start=lines[-1].end + 0.1, end=SECONDS - 0.05, speaker="Ben Carter"))  # he is in the meeting, too
    wav = save_wav(folder / "voice.wav", speech(paced[:k], SECONDS, level=0.1))
    source = _grid(folder / "meeting.mp4", wav)
    media = probe_media(source)
    extract_audio_flac(source, folder / "audio.flac", media.audio_channels, media.duration)
    return SimpleNamespace(source=source, flac=folder / "audio.flac", media=media, lines=lines, times=times,
                           clip=ShortClip(index=1, moment_id=0, start=0.1, end=round(lines[3].end + 0.15, 2), score=9,
                                          title="Why the page feels quick", screen_hook="Why it feels so quick"))


def _plan(zoom):
    a, b, _, d = zoom.lines[:4]
    return Storyboard(keep=[(a.start - 0.04, b.end + 0.04), (d.start - 0.04, d.end + 0.04)], hook="Why it feels so quick",
                      takeaway="The page feels quick", boards=[
        Board("list", a.start, [Item("the last answer", a.start + 1), Item("costs nothing", b.start + 1)], title="The cache")])


def _render(zoom, tmp_path, monkeypatch, style, **changes):
    monkeypatch.setattr(sp, "_aligned_times", lambda *a, **k: zoom.times)
    look = dataclasses.replace(pub_settings.looks().shorts, **{"end_card": True, "end_card_seconds": 1.0, **changes})
    result = sp.render_short_clip(
        zoom.source, zoom.flac, zoom.clip, zoom.media, zoom.lines, tmp_path / "short_01.mp4",
        tmp_path / "short_01.srt", tmp_path / "work", find_font(), style=style, look=look, job_id="j", index=1,
        card_title="Cache Weekly", reel_plan=(lambda *a: _plan(zoom)) if style == "reel" else None)
    silences = SilenceMap(ranges=[(0.0, 0.2)], threshold_db=-42.0, audio_s=float(SECONDS))
    return result, videos.short(result, look, silences, pub_settings.current(), tmp_path, "shorts/short_01.mp4", (1080, 1920))


def _frame(path, at):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{at:.3f}", "-i", str(path), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt",
                          "bgr24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(1920, 1080, 3)


def _count(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames",
                          "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True).stdout
    return int(out.strip().strip(","))


@pytest.mark.parametrize(("style", "area"), [("phrase", "strict"), ("phrase_active_word", "strict"), ("few_words", "youtube")])
def test_a_reel_of_a_drawn_meeting(zoom, tmp_path, monkeypatch, style, area):
    monkeypatch.setattr(speaker, "Cutter", ByColour)
    result, found = _render(zoom, tmp_path, monkeypatch, "reel", caption_style=style, safe_area=area)
    space = Space(SAFE[area], 560, 58)
    assert result.style == "reel" and result.fell_back == "" and result.boards == ["list"], result.notes
    # every frame is there: what was kept and one second of card
    kept = round((result.speech_s or 0) * FPS)
    assert _count(result.path) == result.frames == kept + FPS
    a, b, _, d = zoom.lines[:4]
    assert result.speech_s == pytest.approx((b.end - a.start) + (d.end - d.start), abs=0.4)
    assert "lunch" not in result.said and result.said.startswith("The cache keeps") and result.said.endswith("so quick now.")
    # her camera was found by her name, and his was not shown
    assert result.layout_metrics["on_camera"] == 1.0
    top = _frame(result.path, 2.0)[:space.desk].astype(int)
    red, green = (np.abs(top - SHIRTS[n]).sum(axis=2) < 110 for n in SHIRTS)
    assert red.mean() > 0.05 and green.mean() < 0.001
    # the captions: inside the picture, one at a time, never over the card
    assert len(result.cues) >= 4 and result.cues[-1].end <= result.speech_s + 1e-6
    for cue in result.cues:
        frame = _frame(result.path, (cue.start + cue.end) / 2)
        band = frame[round(space.caption_y - space.caption_tall / 2): round(space.caption_y + space.caption_tall / 2)]
        ink = np.flatnonzero((band.max(axis=2) < 110).any(axis=0))
        assert ink.size and ink[0] >= space.safe[0] and ink[-1] <= space.safe[2], (cue, ink[:1], ink[-1:])
        # nothing at all below the line the apps start at, nor under the buttons at the right
        assert (frame[round(space.safe[3]) + 2:] > 245).all() and (frame[space.desk + 6:, round(space.safe[2]) + 2:] > 245).all()
        assert cue.end - cue.start >= 0.7 - 1e-3 and (style != "few_words" or len(cue.words) <= 4)
        # the spoken word is orange, only in the style that has it
        orange = (np.abs(band.astype(int) - (46, 87, 228)).sum(axis=2) < 60).sum()
        assert (orange > 150) == (style == "phrase_active_word"), (cue, orange)
    # the map of the edit: the words on the first frame, the drawing, the cut and the card
    parts = {p["kind"]: (p["start_s"], p["end_s"], p["label"]) for p in edit_map.of_short(result)}
    talk = pytest.approx(result.speech_s, abs=0.01)
    assert parts == {"body": (0.0, talk, None), "drawing": (0.0, talk, "list"), "hook_card": (0.0, talk, "Why it feels so quick"),
                     "cut": (pytest.approx(result.joins[-1], abs=0.01),) * 2 + (None,),
                     "end_card": (talk, pytest.approx(result.duration_s, abs=0.01), None)}
    # the sound: as loud as it was asked to be, and the checks have nothing to say
    assert found.measured["lufs"] == pytest.approx(-14.0, abs=1.0) and found.measured["peak_db"] < -1.0
    assert found.state == "pass", found.notes()
    assert found.measured["cuts"] == len(result.joins) >= 1 and found.measured["cuts_in_a_word"] == 0


@pytest.mark.parametrize("style", ["new", "classic"])
def test_the_older_looks_of_the_same_meeting(zoom, tmp_path, monkeypatch, style):
    result, found = _render(zoom, tmp_path, monkeypatch, style)
    assert result.style == style
    header = probe_header(result.path)
    assert (header.width, header.height, header.video_codec, header.audio_codec) == (1080, 1920, "h264", "aac")
    assert _count(result.path) == result.frames
    want = zoom.clip.end - zoom.clip.start + (1.0 if style == "new" else 0.0)
    assert result.duration_s <= want + 0.05 and (style == "new" or result.duration_s == pytest.approx(want, abs=0.05))
    if style == "new":
        assert found.measured["lufs"] == pytest.approx(-14.0, abs=1.0)
    assert not found.failed and found.state == "pass", found.notes()


def test_without_a_hook_card_the_reel_goes_straight_into_the_talk(zoom, tmp_path, monkeypatch):
    monkeypatch.setattr(speaker, "Cutter", ByColour)
    result, found = _render(zoom, tmp_path, monkeypatch, "reel", hook_seconds=0)
    assert result.style == "reel" and result.hook_text == "" and result.hook_s == 0 and not found.failed
    assert "hook_card" not in {p["kind"] for p in edit_map.of_short(result)}
    new, _ = _render(zoom, tmp_path, monkeypatch, "new", hook_seconds=1.5)
    assert next(p for p in edit_map.of_short(new) if p["kind"] == "hook_card")["end_s"] == 1.5


def test_a_reel_whose_recording_stops_falls_back_and_says_why(zoom, tmp_path, monkeypatch):
    monkeypatch.setattr(speaker, "Cutter", ByColour)

    def stops(*a, **k):
        raise RenderAssertError("the meeting's video stops at 3.0s: Invalid data found")
        yield
    monkeypatch.setattr(render, "frames_of", stops)
    result, _ = _render(zoom, tmp_path, monkeypatch, "reel")
    assert result.style == "new" and "stops at 3.0s" in result.fell_back


def test_the_cut_out_model_runs_when_it_is_installed(zoom, tmp_path, monkeypatch):
    if speaker.model_path() is None:
        if os.environ.get("REQUIRE_REEL_MODEL"):
            pytest.fail("the cut-out model is not installed")
        pytest.skip("the cut-out model is not installed")
    alpha = speaker.Cutter()(np.full((360, 640, 3), 90, np.uint8))
    assert alpha.shape == (288, speaker.MATTE_W) and 0 <= alpha.min() <= alpha.max() <= 1
    result, found = _render(zoom, tmp_path, monkeypatch, "reel")
    assert result.style == "reel" and _count(result.path) == result.frames
    assert not found.failed, found.notes()
