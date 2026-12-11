"""The reel's drawings, its sense of who is on screen, and its captions."""

from __future__ import annotations

import itertools
from fractions import Fraction

import numpy as np
import pytest

pytest.importorskip("skia")
pytest.importorskip("cv2")

from core.models import Word
from reel import draw, icons, speaker
from reel.model import KINDS, Board, Item, Storyboard
from reel.render import Cast, Timeline, _Seen, join, phrases, turns

BOX = (draw.LEFT, 950, draw.RIGHT, draw.BOTTOM)


def _board(kind: str) -> Board:
    items = {
        "flow": [Item("One", 0, "pencil"), Item("Two", 1, "brain"), Item("A much longer label", 2)],
        "hub": [Item("Middle", 0, "cpu", "center"), Item("Out", 1, "lightbulb")],
        "compare": [Item("By hand", 0, "hand", "left"), Item("slow", 1, "", "left"), Item("A loop", 1, "", "right")],
        "list": [Item("First", 0), Item("Second", 1)],
        "change": [Item("Old", 0, "hand"), Item("New", 1, "")],
        "number": [],
        "quote": [Item("", 0, "moon")],
    }.get(kind, [])
    return Board(kind, 0.0, items, title="A short title", value="88%" if kind == "number" else "")


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "screen"])
@pytest.mark.parametrize("dark", [False, True])
def test_every_kind_of_board_draws_something_inside_its_box(kind, dark):
    buf = np.full((draw.H, draw.W, 4), 255, np.uint8)
    _s, c = draw.canvas_on(buf)
    if dark:
        c.clear(draw.NAVY)
    before = buf.copy()
    draw.board(c, _board(kind), 2.5, 0.0, lambda t: t, draw.FULL_BOX if dark else BOX, dark)
    changed = (buf != before).any(axis=2)
    assert changed.sum() > 2000
    rows, cols = np.flatnonzero(changed.any(axis=1)), np.flatnonzero(changed.any(axis=0))
    top, bottom = (draw.FULL_BOX[1], draw.FULL_BOX[3]) if dark else (BOX[1], BOX[3])
    assert rows[0] >= top - 60 and rows[-1] <= bottom + 60
    assert cols[0] >= 20 and cols[-1] <= draw.W - 20


def test_a_board_is_never_empty_while_it_waits_for_its_first_word():
    buf = np.full((draw.H, draw.W, 4), 255, np.uint8)
    _s, c = draw.canvas_on(buf)
    late = Board("flow", 0.0, [Item("Later", 9.0, "brain"), Item("Last", 12.0, "rocket")])
    draw.board(c, late, 1.0, 0.0, lambda t: t, BOX)
    assert (buf != 255).any()


def test_every_icon_can_be_drawn():
    for name in icons.names():
        assert draw._strokes(name), name


def test_text_that_is_too_long_shrinks_and_loses_no_words():
    _f, rows = draw.fit("one very long label that cannot possibly fit in here", 60, 300, 1, True)
    assert " ".join(rows) == "one very long label that cannot possibly fit in here"


# ------------------------------------------------------------------ who is on screen


@pytest.mark.parametrize(("label", "name", "same"), [
    ("Bartholomew Finn K...", "Bartholomew Finn Kestrel", True),
    ("AdaLovelace", "Ada Lovelace", True),
    ("kit", "kit", True),
    ("Maya", "Maya", True),
    ("Grace Hopper", "Alan Turing", False),
    ("Maya", "Mateo", False),
    ("x", "Xavier", False),
])
def test_names(label, name, same):
    assert speaker.same_name(label, name) is same


def _labels(boxes, names):
    return [speaker.Label(n, x + 3, y + h - 28, x + 120, y + h - 6) for (x, y, w, h), n in
            zip(boxes, names, strict=True)]


@pytest.mark.parametrize(("size", "count"), [((1920, 1080), 2), ((1920, 1080), 3), ((1920, 1080), 4),
                                             ((1680, 720), 18), ((1920, 1080), 1)])
def test_the_speakers_box_is_found_in_any_grid(size, count):
    w, h = size
    boxes = next(b for b in speaker.grids(w, h) if len(b) == count and (count != 2 or b[0][1] == b[1][1]))
    names = ["Amara", "Bogdan", "Chiyoko", "Dmitri", "Esperanza", "Fitzwilliam", "Guadalupe", "Huang", "Ingrid", "Jomo",
             "Kwabena", "Leticia", "Mstislav", "Nokuthula", "Oyelaran", "Priscilla", "Quincy", "Rutger"][:count]
    labels = _labels(boxes, names)
    for box, name in zip(boxes, names, strict=True):
        got = speaker.find_tile(labels, name, names, w, h)
        assert got is not None
        assert abs(got.x - box[0]) < 4 and abs(got.y - box[1]) < 4 and abs(got.w - box[2]) < 4
        assert got.cut < box[3] - 20  # the name itself stays out of the picture


def test_a_small_camera_over_a_shared_screen():
    labels = [speaker.Label("Maya", 1604, 152, 1640, 172), speaker.Label("You already own a loop", 100, 40, 900, 70)]
    got = speaker.find_tile(labels, "Maya", ["Maya", "John"], 1920, 1080)
    assert got is not None and abs(got.x - 1600) < 8 and got.y == 0 and abs(got.w - 320) < 8


def test_a_speaker_without_a_camera_is_not_found():
    assert speaker.find_tile([speaker.Label("Maya", 3, 500, 60, 530)], "Someone Else", ["Maya"], 1920, 1080) is None


def _word(text, a, b, who="Maya"):
    return Word(word=text, start=a, end=b, speaker=who)


def test_a_short_interjection_does_not_move_the_picture():
    got = turns([_word("a long explanation", 0, 6), _word("okay", 6, 6.4, "John"), _word("goes on", 6.4, 9),
                 _word("and then a real question?", 9, 12, "John")], 0, 12)
    assert [g[2] for g in got] == ["Maya", "John"]


def test_a_name_misread_once_between_two_agreeing_looks_is_ignored():
    tile = speaker.Tile(0, 0, 320, 180, 150)
    people = Cast([(0, 30, "Maya")], [_Seen(1, {"Maya": tile}), _Seen(5, {"Maya": None}), _Seen(9, {"Maya": tile})])
    assert people.shot(5) == ("Maya", tile)
    people.seen[2].tiles["Maya"] = None  # the camera really went off
    assert people.shot(5) is None


# ------------------------------------------------------------------ time and captions


def test_the_timeline_maps_both_ways():
    tl = Timeline([(0, 50), (100, 150)], Fraction(25))
    assert tl.seconds == 4.0
    assert tl.out(1.0) == 1.0 and tl.out(3.0) == 2.0 and tl.out(5.0) == 3.0
    assert tl.source(1.0) == 1.0 and tl.source(3.0) == 5.0
    assert join([(10, 20), (15, 30), (40, 41)]) == [(10, 30), (40, 41)]


def test_captions_only_show_what_was_kept_and_break_at_commas():
    tl = Timeline([(0, 100), (200, 300)], Fraction(25))
    said = [_word("Too cold, you switch it on.", 0, 4), _word("This was cut out.", 4.2, 7.8),
            _word("It repeats all night and you are sleeping.", 8, 12)]
    got = phrases(said, tl, {})
    text = " ".join(c.text for c in got)
    assert "cut out" not in text
    assert text == "Too cold, you switch it on. It repeats all night and you are sleeping."
    assert all(len(c.text) <= 40 for c in got)
    assert all(a.end <= b.start + 1e-6 for a, b in itertools.pairwise(got))
    assert got[-1].end <= tl.seconds + 0.3


def test_a_storyboard_survives_being_saved():
    sb = Storyboard([(1.0, 2.0)], [_board("flow")], "Hook", "End")
    assert Storyboard.from_dict(sb.as_dict()) == sb
