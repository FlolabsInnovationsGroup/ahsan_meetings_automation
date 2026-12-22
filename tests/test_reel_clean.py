"""The version of a Short for other apps: no closing card, no line about our channel. Synthetic source."""

import subprocess

import pytest

from core.errors import RenderAssertError
from reels import clean
from slice.profile import probe_header
from tests.test_end_card import HAVE_FFMPEG, _render, synthetic  # noqa: F401  (a fixture)

pytestmark = pytest.mark.skipif(not HAVE_FFMPEG, reason="needs ffmpeg/ffprobe on PATH")


def _film(path, args, speech="testsrc2=size=216x384:rate={r}:duration={s}", rate="25", speech_s=6.0, card_s=2.0):
    """Moving picture with a tone, then a plain magenta card in silence, encoded like a Short."""
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", speech.format(r=rate, s=speech_s),
         "-f", "lavfi", "-i", f"color=magenta:size=216x384:rate={rate}:duration={card_s}",
         "-f", "lavfi", "-i", f"aevalsrc=exprs='0.3*sin(2*PI*440*t)*lt(t,{speech_s})':s=48000:d={speech_s + card_s}",
         "-filter_complex", "[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]concat=n=2:v=1[v]",
         "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-pix_fmt", "yuv420p", *args, "-c:a", "aac", "-ac", "2",
         str(path)], check=True)


def _reddest_minus_green(path):
    """Per decoded frame, the mean of (red - green): about 0 or less for the test picture, huge for the card."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=1:1:flags=area,format=rgb24",
                          "-f", "rawvideo", "-"], check=True, capture_output=True).stdout
    return [raw[i] - raw[i + 1] for i in range(0, len(raw), 3)]


@pytest.mark.parametrize(("args", "rate"), [
    (["-preset", "medium", "-crf", "20"], "25"),
    (["-preset", "veryfast", "-crf", "24"], "30000/1001"),
    # no new picture at the card: the frames before it are stored after one of its own
    (["-preset", "medium", "-crf", "20", "-x264-params", "scenecut=0:bframes=3:b-adapt=0:keyint=600"], "25"),
    (["-preset", "medium", "-crf", "20", "-x264-params", "scenecut=0:bframes=3:b-adapt=0:keyint=600"], "30"),
])
def test_no_frame_of_the_card_is_left_and_the_length_fits(tmp_path, args, rate):
    _film(tmp_path / "short.mp4", args, rate=rate)
    assert max(_reddest_minus_green(tmp_path / "short.mp4")) > 200  # the card is seen by this check
    length = clean.cut_card(tmp_path / "short.mp4", tmp_path / "clean.mp4", 6.0)
    shown = _reddest_minus_green(tmp_path / "clean.mp4")
    assert max(shown) < 100
    header = probe_header(tmp_path / "clean.mp4")
    assert len(shown) == header.video_frames
    assert header.video_duration == pytest.approx(length, abs=0.01)
    assert 5.8 <= length <= 6.01
    assert header.audio_duration == pytest.approx(6.0, abs=0.2)


def test_a_file_that_ends_elsewhere_is_refused(tmp_path):
    _film(tmp_path / "short.mp4", ["-preset", "ultrafast"], speech_s=2.0, card_s=1.0)
    with pytest.raises(RenderAssertError):
        clean.cut_card(tmp_path / "short.mp4", tmp_path / "clean.mp4", 0.0)
    with pytest.raises(RenderAssertError):  # the card would start after the end of the file
        clean.cut_card(tmp_path / "short.mp4", tmp_path / "clean.mp4", 9.0)


def test_the_render_says_where_the_speech_ends(tmp_path, synthetic):  # noqa: F811
    result = _render(tmp_path, synthetic, end_card=True, end_card_seconds=2.0)
    assert result.speech_s == 6.0 and result.clean_path is None and result.clean_problem == ""
    length = clean.cut_card(result.path, tmp_path / "clean.mp4", result.speech_s)
    assert length == pytest.approx(6.0, abs=0.2)


def test_a_line_over_the_speech_is_left_out_by_a_second_render(tmp_path, synthetic):  # noqa: F811
    result = _render(tmp_path, synthetic, end_card=False, end_line="Full meeting on our channel")
    assert result.speech_s is None
    assert result.clean_path == tmp_path / "s" / "short_01.clean.mp4"
    header = probe_header(result.clean_path)
    assert header.video_frames == 150 and header.audio_duration == pytest.approx(6.0, abs=0.05)

    def last_second(path):
        return subprocess.run(["ffmpeg", "-v", "error", "-ss", "5", "-i", str(path), "-frames:v", "1", "-f", "rawvideo",
                               "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout

    def yellow(raw):  # the line stands on a yellow box
        return sum(raw[i] > 200 and raw[i + 1] > 180 and raw[i + 2] < 60 for i in range(0, len(raw), 3))
    assert yellow(last_second(result.path)) > yellow(last_second(result.clean_path)) + 1000


def test_without_card_and_line_nothing_is_rendered_twice(tmp_path, synthetic):  # noqa: F811
    result = _render(tmp_path, synthetic, end_card=False, end_line="")
    assert result.clean_path is None and result.speech_s is None and result.clean_problem == ""
