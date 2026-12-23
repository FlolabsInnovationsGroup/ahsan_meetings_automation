"""One picture of a sample reel in the look that is set now, with what the apps put over it.

Drawn by the same code as every reel (reel/render.py), from an invented plan and a drawn
person, so the owner sees what a change of the look does without waiting for a meeting.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import cv2
import numpy as np

from core.models import Word

from . import render, speaker
from .model import Board, Item, Storyboard
from .space import ALL_APPS, APPS, NO_APP, SAFE, VIEWS, H, W

_FPS = Fraction(25)
_AT_S = 4.0
_SAID = Word(word="A thermostat reads the room and compares it", start=2.6, end=5.4, speaker="Sample")
_TILE = speaker.Tile(0, 0, 960, 540, 500)
_PERSON = (74, 88, 96)  # BGR
_SHADE = np.array((20, 33, 61), np.float32)  # RGB


def _plan() -> Storyboard:
    return Storyboard(keep=[(0.0, 12.0)], hook="How does it check itself?", takeaway="Read, compare, act", boards=[
        Board("flow", 0.0, [Item("reads the room", 1.0, "thermometer"), Item("compares", 3.2, "gauge"),
                            Item("switches heater", 9.0, "heater")])])


class _Outline:
    """The cut-out of the drawn person."""

    def reset(self) -> None:
        pass

    def __call__(self, box: np.ndarray) -> np.ndarray:
        h = round(box.shape[0] * speaker.MATTE_W / box.shape[1])
        return cv2.resize((box.max(axis=2) > 0).astype(np.float32), (speaker.MATTE_W, h))


def _camera() -> np.ndarray:
    frame = np.zeros((_TILE.h, _TILE.w, 3), np.uint8)
    middle = _TILE.w // 2
    cv2.ellipse(frame, (middle, _TILE.h + 60), (235, 260), 0, 0, 360, (150, 112, 62), -1, cv2.LINE_AA)
    cv2.rectangle(frame, (middle - 34, 250), (middle + 34, 330), (150, 178, 214), -1)
    cv2.ellipse(frame, (middle, 190), (84, 104), 0, 0, 360, (168, 196, 232), -1, cv2.LINE_AA)
    cv2.ellipse(frame, (middle, 140), (92, 74), 0, 180, 360, _PERSON, -1, cv2.LINE_AA)
    return frame


def _word_times():
    from slice.align import WordTimes

    words = _SAID.word.split()
    step = (_SAID.end - _SAID.start) / len(words)
    times = WordTimes()
    times[id(_SAID)] = [(_SAID.start + step * i, _SAID.start + step * (i + 1)) for i in range(len(words))]
    return times


@lru_cache(maxsize=16)
def picture(look, view: str = ALL_APPS) -> bytes:
    """A PNG, half the size of a reel. `look`: publish.settings.ShortsLook, `view`: a key of space.VIEWS."""
    if view not in dict(VIEWS):
        raise KeyError(view)
    tl = render.Timeline([(0, 300)], _FPS)
    people = render.Cast([(0.0, 12.0, "Sample")], [render._Seen(_AT_S, {"Sample": _TILE})], {("Sample", _TILE): (0.5, 0.2)})
    cues = render.phrases([_SAID], tl, _word_times(), style=look.caption_style, chars=look.reel_caption_chars)
    compose = render._Composer(_plan(), tl, cues, people, _Outline(), lambda t: 0.0, None, look)
    frame = compose(_camera(), _AT_S, _AT_S)[:, :, :3].copy()
    if view != NO_APP:
        left, top, right, bottom = (round(v) for v in (SAFE["strict"] if view == ALL_APPS else APPS[view][1]))
        covered = np.ones((H, W), bool)
        covered[top:bottom, left:right] = False
        frame[covered] = (frame[covered] * 0.55 + _SHADE * 0.45).astype(np.uint8)
        cv2.rectangle(frame, (left, top), (right, bottom), tuple(int(v) for v in _SHADE), 3)
    small = cv2.resize(frame, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", small[:, :, ::-1])
    if not ok:
        raise RuntimeError("the picture could not be written")
    return png.tobytes()
