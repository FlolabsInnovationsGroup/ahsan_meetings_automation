"""The version of a Short for other apps: without the closing card that sends
people to our YouTube channel.

The card is at the very end, so it is cut off without encoding again. A plain
cut at a time keeps a frame or two of the card, because frames are stored out
of order. So the stored frames are looked at first, and the file ends at the
last point before the card where nothing after it is needed: at most a few
frames (about 0.1 s) before the speech part ends.
"""

from __future__ import annotations

from pathlib import Path

from core.config import get_settings
from core.errors import RenderAssertError
from core.proc import run_checked
from slice.ffmpeg_wrapper import ffmpeg_bin
from slice.profile import BASE_ARGS, probe_header

LENGTH_TOLERANCE_S = 0.2
TIMEOUT_S = 120.0


def _frame_times(path: Path) -> list[float]:
    """When each stored video frame is shown (seconds), in the order they are stored."""
    out = run_checked([get_settings().ffprobe_bin, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time",
                       "-of", "csv=p=0", str(path)], timeout=TIMEOUT_S).stdout
    return [float(line.strip().rstrip(",")) for line in out.splitlines() if line.strip().rstrip(",")]


def cut_card(source: Path, dest: Path, speech_s: float) -> float:
    """Write `source` without everything from `speech_s` on to `dest`. Returns its
    length in seconds; raises when the result is not what it should be."""
    times = _frame_times(source)
    frame_s = 1.0 / _fps(source)
    kept = 0
    for shown_at in times:
        if shown_at > speech_s - frame_s / 2:  # a frame of the card (or later)
            break
        kept += 1
    if not kept:
        raise RenderAssertError("nothing is left before the closing card")
    length = max(times[:kept]) + frame_s
    run_checked([ffmpeg_bin(), *BASE_ARGS, "-i", str(source), "-map", "0:v:0", "-map", "0:a:0?", "-c", "copy",
                 "-frames:v", str(kept), "-t", f"{length:.6f}", "-movflags", "+faststart", str(dest)],
                timeout=TIMEOUT_S)
    made = probe_header(dest)
    if (made.video_frames != kept or made.video_duration is None
            or abs(made.video_duration - speech_s) > LENGTH_TOLERANCE_S
            or (made.audio_duration is not None and abs(made.audio_duration - speech_s) > LENGTH_TOLERANCE_S)):
        raise RenderAssertError(f"the cut file is {made.video_duration}s with {made.video_frames} frames, "
                                f"expected {length:.2f}s with {kept}")
    return length


def _fps(path: Path) -> float:
    top, _, bottom = (probe_header(path).fps or "").partition("/")
    try:
        rate = float(top) / float(bottom or 1)
    except (ValueError, ZeroDivisionError):
        rate = 0.0
    if rate <= 0:
        raise RenderAssertError("the frame rate could not be read")
    return rate
