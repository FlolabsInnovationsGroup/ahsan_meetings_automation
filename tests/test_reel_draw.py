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
    ("Grace Hoper", "Grace Hopper", True),  # slips of the reader
    ("B0gdan Ily1n", "Bogdan Ilyin", True),
    ("José Núñez", "Jose Nunez", True),
    ("Bartholomew Finn K", "Bartholomew Finn Kestrel", True),  # the dots were not read
    # two people whose names are alike
    ("Ali Hussain", "Ali Hassan", False),
    ("Ali Hassan", "Ali Hussain", False),
    ("Mana Lindqvist", "Mara Lindqvist", False),
    ("Johanna Berger", "Johannes Berger", False),
    ("Viktor Andes", "Viktor Anders", False),
    ("Maya", "Maya Lopez", False),  # somebody else's whole name
    ("Daniel", "Daniela Ross", False),  # a name inside a longer one
    ("Alina", "Alina-Maria Voss", False),
    ("Daniela R", "Daniela Ross", True),
])
def test_names(label, name, same):
    assert bool(speaker.match(label, name)) is same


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


def _pair():
    return next(b for b in speaker.grids(1920, 1080) if len(b) == 2 and b[0][1] == b[1][1])


def test_the_exact_name_wins_over_one_like_it_wherever_it_stands():
    boxes = _pair()
    for shown in (["Ali Hassan", "Ali Hussain"], ["Ali Hussain", "Ali Hassan"], ["A1i Hassan", "Ali Hassan"]):
        got = speaker.find_tile(_labels(boxes, shown), "Ali Hassan", ["Ali Hassan"], 1920, 1080)
        want = boxes[len(shown) - 1 - shown[::-1].index("Ali Hassan")]
        assert got is not None and abs(got.x - want[0]) < 4
    # only the other one has a camera, and he never says a word: nobody is shown
    assert speaker.find_tile(_labels(boxes, ["Ali Hussain", "Maya"]), "Ali Hassan", ["Ali Hassan", "Maya"], 1920,
                             1080) is None
    assert speaker.find_tile(_labels(boxes, ["Daniel", "Maya"]), "Daniela Ross", ["Daniela Ross", "Maya"], 1920,
                             1080) is None


def test_a_name_that_fits_two_boxes_or_two_people_is_nobodys():
    boxes = _pair()
    twice = _labels(boxes, ["Ali Hassan", "Ali Hassan"])
    assert speaker.find_tile(twice, "Ali Hassan", ["Ali Hassan"], 1920, 1080) is None
    short = _labels(boxes, ["Bartholomew...", "Maya"])
    both = ["Bartholomew Finn", "Bartholomew Kestrel", "Maya"]
    assert speaker.find_tile(short, "Bartholomew Finn", both, 1920, 1080) is None
    assert speaker.find_tile(short, "Bartholomew Finn", ["Bartholomew Finn", "Maya"], 1920, 1080) is not None


def test_a_box_too_small_to_enlarge_is_not_used():
    boxes = next(b for b in speaker.grids(1280, 720) if len(b) == 9)  # 256 pixels wide
    names = ["Maya", "Amara", "Bogdan", "Chiyoko", "Dmitri", "Esperanza", "Guadalupe", "Huang", "Ingrid"]
    labels = _labels(boxes, names)
    assert speaker.find_tile(labels, "Maya", names, 1280, 720, 240) is not None
    assert speaker.find_tile(labels, "Maya", names, 1280, 720, 270) is None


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


def test_a_camera_that_is_off_does_not_count_as_seeing_the_speaker():
    from reel.render import Timeline, seen_share

    on, off = speaker.Tile(0, 0, 320, 180, 150), speaker.Tile(320, 0, 320, 180, 150)
    people = Cast([(0, 10, "Maya"), (10, 40, "John")], [_Seen(5, {"Maya": on, "John": off})],
                  {("Maya", on): (0.5, 0.4), ("John", off): (0.5, 0.01)})
    assert seen_share(people, Timeline([(0, 1000)], Fraction(25))) == pytest.approx(0.25, abs=0.02)
    assert seen_share(Cast([]), Timeline([(0, 1000)], Fraction(25))) == 0
