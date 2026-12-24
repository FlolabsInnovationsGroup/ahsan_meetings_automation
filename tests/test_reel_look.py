"""The look of a reel: nothing stands under an app's buttons, everything can be read, cuts are
hidden and not too many."""

from __future__ import annotations

import itertools
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("skia")
pytest.importorskip("cv2")

from core.models import Word
from core.registry import SETTINGS
from publish import settings as publishing
from reel import draw, render, speaker
from reel.model import KINDS, Board, Item, Storyboard
from reel.space import APPS, SAFE, THEMES, H, Space, W, contrast, space_of
from slice import align
from slice.captions import Cue
from slice.endcard import render_end_card
from tests.made_up_sound import words_of

LONG = ("reads the thermostat", "Internationalization now", "WWWW quality MMMM", "room")  # as long as a label may be
TITLE = "How does the thermostat check itself now"
QUOTE = "You already own a loop and it is hanging on the wall of your own kitchen right there"
FPS = Fraction(25)


def _boards(kind):
    """Every shape of a kind of board, with labels as long as they may be."""
    def items(n, icon, *sides):
        return [Item(label, 0.0, icon, side) for label, side in zip(LONG, [*sides, *[""] * 4], strict=False)][:n]

    for icon in ("brain", ""):
        one = items(1, icon)
        yield from {
            "flow": [*(Board(kind, 0.0, items(n, icon)) for n in (2, 3, 4)),
                             *(Board(kind, 0.0, items(n, icon), title=TITLE, loop=True) for n in (3, 4))],
            "hub": [Board(kind, 0.0, [Item("Internationalization now", 0.0, icon, "center"), *items(n, icon)])
                            for n in (1, 2, 3, 4)],
            "compare": [Board(kind, 0.0, items(n, icon, *["left"] * 4) + items(n, icon, *["right"] * 4))
                                for n in (1, 2, 4)],
            "list": [Board(kind, 0.0, items(n, icon)) for n in (2, 3, 4)],
            "change": [Board(kind, 0.0, items(2, icon))],
            "number": [Board(kind, 0.0, one if icon else [], title=TITLE, value=v) for v in ("88%", "$1,250,000.50")],
            "quote": [Board(kind, 0.0, one if icon else [], title=QUOTE)],
        }[kind]


def _drawn(theme, what):
    """(left, top, right, bottom) of what was drawn on an empty frame, and how many pixels."""
    buf = np.zeros((H, W, 4), np.uint8)
    _s, c = draw.canvas_on(buf)
    c.clear(theme.paper)
    before = buf.copy()
    what(c)
    changed = (buf != before).any(axis=2)
    rows, cols = np.flatnonzero(changed.any(axis=1)), np.flatnonzero(changed.any(axis=0))
    return (cols[0], rows[0], cols[-1] + 1, rows[-1] + 1), int(changed.sum())


def _inside(found, box):
    return found[0] >= box[0] and found[1] >= box[1] and found[2] <= box[2] and found[3] <= box[3]


@pytest.mark.parametrize("area", SAFE)
@pytest.mark.parametrize("kind", [k for k in KINDS if k != "screen"])
def test_every_drawing_stays_in_the_part_no_app_covers(kind, area):
    light, dark = THEMES["flolabs"]
    space, tight = Space(SAFE[area], 560, 58), Space(SAFE[area], 640, 76)
    # under no heading, under one of two rows, with the least room there can be, and on the whole screen
    places = [(space.drawings(), light), (space.drawings(2), light), (tight.drawings(2), light), (space.full_box, dark)]
    for board in _boards(kind):
        for (box, theme), at in itertools.product(places, (0.3, 2.5, 30.0)):
            found, much = _drawn(theme, lambda c: draw.board(c, board, at, 0.0, lambda t: t, box, theme))  # noqa: B023
            assert _inside(found, box) and _inside(found, SAFE[area]), (board, box, found)
            assert much > 2000


def _cue(text, timed=True):
    each = [Cue(0.3 * i, 0.3 * i + 0.28, w) for i, w in enumerate(text.split())]
    return Cue(0.0, each[-1].end, text, tuple(each) if timed else ())


@pytest.mark.parametrize("area", SAFE)
@pytest.mark.parametrize("style", [v for v, _ in SETTINGS["reel_caption_style"].choices])
def test_every_caption_and_heading_stays_there_too(style, area):
    light, dark = THEMES["flolabs"]
    texts = ["Now", "Internationalizations", "WWWWWWWW MMMMMMMM"] if style == "few_words" else [
        "Now", "It repeats all night and you are asleep", "WWWWW MMMMMMM WWWWWWW MMMMMMM WWWWW MMMMMMM WWWWWWW"]
    for desk, size in ((560, 58), (640, 76), (400, 40)):
        space = Space(SAFE[area], desk, size)
        for text in texts:
            for y, theme, floor in ((space.caption_y, light, space.heading_top), (space.full_caption_y, dark, space.safe[3])):
                found, _ = _drawn(theme, lambda c: draw.caption(c, _cue(text), 0.4, y, theme, size=size, style=style,  # noqa: B023
                                                                width=space.caption_width))  # noqa: B023
                assert _inside(found, SAFE[area]) and found[3] <= floor + 2, (text, found, floor)
        for text in ("Short", "WWWWW MMMMMMM WWWWWWW MMMMMMM WWWWW MMMMMMM"):
            found, _ = _drawn(light, lambda c: draw.heading(c, text, space, 5.0, 0.0))  # noqa: B023
            assert found[1] >= space.heading_top - 4 and _inside(found, SAFE[area])
            assert found[3] <= space.drawings(draw.heading_rows(text, space))[1]


def test_the_places_are_the_ones_that_were_decided():
    space = space_of(publishing.looks().shorts)
    assert space.desk == 560 and abs(space.caption_y - 640) < 10
    assert space.drawings()[1::2] == (800, 1248) and SAFE["youtube"][3] == 1440
    # strict is what is free in every one of the five apps
    for _name, box in APPS.values():
        assert _inside(SAFE["strict"], (box[0], box[1], box[2], box[3]))
    assert len(APPS) == 5


@pytest.mark.parametrize("name", [v for v, _ in SETTINGS["reel_colours"].choices])
def test_text_can_be_read_in_every_colour_theme(name):
    assert set(THEMES) == {v for v, _ in SETTINGS["reel_colours"].choices}
    for theme in THEMES[name]:
        for colour in (theme.ink, theme.accent, theme.good, theme.quiet):
            assert contrast(colour, theme.paper) >= 3, hex(colour)
        assert contrast(theme.ink, theme.paper) >= 7 and contrast(theme.on_accent, theme.accent) >= 3
    assert contrast(0xFFFFFFFF, 0xFF000000) == pytest.approx(21)


def test_the_spoken_word_alone_has_the_accent_colour():
    theme = THEMES["flolabs"][0]

    def orange(cue, at, style="phrase_active_word"):
        buf = np.full((H, W, 4), 255, np.uint8)
        _s, c = draw.canvas_on(buf)
        draw.caption(c, cue, at, 640, theme, style=style)
        cols = np.flatnonzero((np.abs(buf[:, :, :3].astype(int) - (0xE4, 0x57, 0x2E)).sum(axis=2) < 20).any(axis=0))
        return (cols[0], cols[-1]) if cols.size else None

    cue = _cue("It repeats today")
    first, second, third = (orange(cue, t) for t in (0.1, 0.4, 0.7))
    assert first[1] < second[0] and second[1] < third[0]
    assert orange(cue, 0.4, "phrase") is None
    assert orange(_cue("It repeats today", timed=False), 0.4) is None  # its times are a guess


@pytest.mark.parametrize("picture", [False, True])
@pytest.mark.parametrize("area", SAFE)
def test_the_end_card_stays_there_too_and_promises_no_link(tmp_path, area, picture):
    from PIL import Image

    pic = tmp_path / "p.jpg"
    Image.new("RGB", (640, 360), (200, 90, 140)).save(pic)
    look = publishing.looks().shorts
    assert look.card_line == "Full meeting on our channel" and "link" not in (look.card_line + look.card_headline).lower()
    def card(**kw):
        path = render_end_card(tmp_path / "c.png", "A long title of a meeting that goes on over two whole rows of text",
                               picture=pic if picture else None, safe=SAFE[area], **kw)
        return np.asarray(Image.open(path).convert("L")).astype(int)

    shown = card(headline=look.card_headline, cue=look.card_line)
    ground = np.asarray(Image.fromarray(shown.astype(np.uint8)).crop((0, 0, 40, H)).resize((W, H))).astype(int)
    rows, cols = (np.flatnonzero((np.abs(shown - ground) > 45).any(axis=a)) for a in (1, 0))
    box = SAFE[area]
    assert rows[0] >= box[1] - 1 and rows[-1] <= box[3] + 1 and cols[0] >= box[0] - 1 and cols[-1] <= box[2] + 1


# ------------------------------------------------------------------ captions


@pytest.mark.parametrize("style", ["phrase", "phrase_active_word", "few_words"])
def test_no_caption_is_gone_in_less_than_seven_tenths_of_a_second(style):
    """At a natural pace, with short sentences and cuts; also the check of the finished video says nothing."""
    text = ("Yes. The cache keeps the last answer for a minute. Right. So the second question costs us nothing at all, no. "
            "It is why the page feels so quick now, and why nobody asks about the old one. Good. Now, look at the "
            "internationalization of the notification settings. Wow.")
    sentences = [s.strip() + "." for s in text.split(".") if s.strip()]
    paced = words_of(60.0, first=0.2, word=0.3, gap=0.06, sentence=9, pause=0.3)
    lines, times, k = [], align.WordTimes(), 0
    for s in sentences:
        n = len(s.split())
        lines.append(Word(word=s, start=paced[k][0], end=paced[k + n - 1][1], speaker="Maya"))
        times[id(lines[-1])], times.scores[id(lines[-1])] = paced[k: k + n], [0.9] * n
        k += n
    end = round(lines[-1].end * 25) + 5
    cut = round(lines[2].start * 25) - 1, round(lines[2].end * 25) + 1
    tl = render.Timeline([(0, cut[0]), (cut[1], end)], FPS)
    cues = render.phrases(lines, tl, times, style=style)
    said = " ".join(s for i, s in enumerate(sentences) if i != 2)
    assert " ".join(c.text for c in cues) == said
    assert all(c.end - c.start >= 0.7 - 1e-3 for c in cues), [(c.text, c.end - c.start) for c in cues]
    assert all(a.end <= b.start + 1e-6 for a, b in itertools.pairwise(cues))
    assert all(" ".join(w.text for w in c.words) == c.text for c in cues)
    longest = render.FEW_JOINED_CHARS if style == "few_words" else 51
    assert all(len(c.text) <= longest for c in cues)
    if style == "few_words":
        assert sum(len(c.words) <= 3 for c in cues) >= 0.8 * len(cues) and len(cues) > 15


def test_where_the_word_times_are_a_guess_every_style_is_a_phrase():
    line = Word(word="It repeats all night and you are sleeping.", start=0.0, end=4.0, speaker="Maya")
    tl = render.Timeline([(0, 100)], FPS)
    plain = render.phrases([line], tl, {})
    assert render.phrases([line], tl, {}, style="few_words") == plain == render.phrases([line], tl, {}, style="phrase_active_word")
    assert all(not c.words for c in plain)
    longer = render.phrases([line], tl, {}, chars=20)
    assert len(longer) > len(plain)


# ------------------------------------------------------------------ cuts


def _cuts(spans):
    done = list(itertools.accumulate(e - s for s, e in spans))[:-1]
    return [d / 25 for d in done]


def _most_in_ten_seconds(spans):
    at = _cuts(spans)
    return max((sum(a <= b < a + 10 for b in at) for a in at), default=0)


def _say(a, b):
    return Word(word="word", start=a, end=b, speaker="Maya")


def test_a_reel_with_too_many_cuts_gets_the_shortest_pieces_back():
    # a cut every second and a half; between them 0.4 to 1.6 seconds were left out, with words in them
    spans, words, at = [], [], 0
    for k in range(12):
        spans.append((at, at + 38))
        gone = 10 + 10 * (k * 5 % 4)
        words.append(_say((at + 38) / 25, (at + 38 + gone) / 25))
        at += 38 + gone
    assert _most_in_ten_seconds(spans) > 5
    for most in (1, 3, 5):
        got = render.fewer_cuts(spans, FPS, most, words)
        assert _most_in_ten_seconds(got) <= most
        assert got[0][0] == 0 and got[-1][1] == spans[-1][1] and all(a[1] < b[0] for a, b in itertools.pairwise(got))
    got = render.fewer_cuts(spans, FPS, 3, words)
    back = {b[0] - a[1] for a, b in itertools.pairwise(spans)} - {b[0] - a[1] for a, b in itertools.pairwise(got)}
    left = [b[0] - a[1] for a, b in itertools.pairwise(got)]
    assert 10 not in left and 40 in left and 40 not in back  # the shortest went first
    assert render.fewer_cuts(spans[:3], FPS, 3, words) == spans[:3]  # few enough: nothing changes


def test_what_is_private_never_comes_back_and_neither_does_a_long_silence():
    spans = [(k * 50, k * 50 + 30) for k in range(6)]  # 0.8 s gone, every 1.2 s
    words = [_say(k * 2 + 1.25, k * 2 + 1.95) for k in range(6)]
    assert len(render.fewer_cuts(spans, FPS, 1, words)) == 2
    hidden = [(1.3, 1.5), (5.3, 5.5)]
    got = render.fewer_cuts(spans, FPS, 1, words, private=hidden)
    assert not any(a < b1 and a1 < b for a, b in hidden for a1, b1 in ((s / 25, e / 25) for s, e in got))
    # no longer than a Short may be
    assert sum(e - s for s, e in render.fewer_cuts(spans, FPS, 1, words, most_s=9.0)) / 25 <= 9.0
    # pauses: a short one may stay in, one the checks would call a fault may not
    assert len(render.fewer_cuts(spans, FPS, 1, [], longest_pause_s=1.1)) == 2
    assert render.fewer_cuts(spans, FPS, 1, [], longest_pause_s=0.9) == spans


def _lines_of_words(*lines):
    """(transcript lines, the time of each of their words) from [(word, start, end), ...] per line."""
    items = [Word(word=" ".join(w for w, _, _ in line), start=line[0][1], end=line[-1][2], speaker="Maya") for line in lines]
    return items, {id(item): [(a, b) for _, a, b in line] for item, line in zip(items, lines, strict=True)}


def _spoken(a, b, step=0.3):
    n = round((b - a) / step)
    return [(f"w{k}", a + k * step, a + (k + 1) * step - 0.05) for k in range(n)]


def _frames(*seconds):
    return [(round(a * 25), round(b * 25)) for a, b in seconds]


def test_a_pause_in_the_middle_of_a_line_stays_out_and_a_spoken_aside_goes_back():
    # one line, 10 to 18, that is silent around its middle; then three asides the plan left out, inside longer lines
    lines, times = _lines_of_words(_spoken(10.0, 13.2) + _spoken(14.8, 18.0), _spoken(18.0, 23.1), _spoken(23.1, 28.2))
    spans = _frames((10.0, 13.28), (14.72, 16.0), (17.2, 18.8), (20.0, 21.6), (22.8, 28.0))
    got = render.fewer_cuts(spans, FPS, 3, lines, word_times=times, longest_pause_s=1.1)
    assert len(got) == 4 and spans[0] == got[0] and got[1][0] == spans[1][0]
    # also when more has to go back than may
    assert render.fewer_cuts(spans, FPS, 0, lines, word_times=times, longest_pause_s=1.1) == [spans[0], (spans[1][0], spans[-1][1])]


def test_one_word_and_two_seconds_of_thinking_stay_out():
    said = [*_spoken(8.0, 12.0), ("Um", 12.0, 12.3), *_spoken(14.0, 26.0)]
    spans = _frames((8.0, 12.0), (14.0, 15.5), (17.9, 19.4), (21.8, 26.0))  # the piece with "Um" is the shortest
    for lines, times in (_lines_of_words(said), _lines_of_words(*([word] for word in said))):  # one line, or one per word
        got = render.fewer_cuts(spans, FPS, 2, lines, word_times=times, longest_pause_s=1.1)
        assert len(got) == 3 and got[0] == spans[0]


def test_a_measured_pause_is_a_pause_also_where_the_word_times_are_a_guess(monkeypatch):
    """A line the aligner could not place has its words spread over the pause in it."""
    from slice import pipeline as slicing
    from slice.silence import SilenceMap

    line = Word(word=" ".join(["word"] * 24), start=10.0, end=18.0, speaker="Maya")
    look = SimpleNamespace(trim_pauses=True, max_pause_s=1.0, max_cuts_per_10s=0)
    media = SimpleNamespace(fps=FPS, total_frames=1000)
    pauses = SilenceMap(ranges=[(13.2, 14.8)])
    kept = render.timeline(Storyboard([(10.0, 16.0), (17.2, 18.0)]), None, media, pauses, look, [line], word_times={}).spans
    assert kept == _frames((10.0, 13.28), (14.72, 18.0))  # the aside is back, the pause is not
    # a pause inside what the plan left out counts as well
    kept = render.timeline(Storyboard([(10.0, 13.0), (15.0, 18.0)]), None, media, pauses, look, [line], word_times={}).spans
    assert kept == _frames((10.0, 13.0), (15.0, 18.0))
    # shorter pauses are measured in the sound itself
    monkeypatch.setattr(slicing, "_pauses", lambda *a: [(13.2, 14.8)])
    kept = render.timeline(Storyboard([(10.0, 18.0)]), None, media, SilenceMap(), look, [line], word_times={}).spans
    assert kept == _frames((10.0, 13.28), (14.72, 18.0))


class _Shape:
    """The cut-out: whoever isn't grey."""

    def reset(self):
        pass

    def __call__(self, box):
        import cv2

        return cv2.resize((box[:, :, 2] > 200).astype(np.float32), (speaker.MATTE_W, speaker.MATTE_W * box.shape[0] // box.shape[1]))


def _speaker_frames(monkeypatch, tile_w, **changes):
    """(width, middle, top of the head) of the speaker before and after each of three cuts."""
    import dataclasses

    tile = speaker.Tile(0, 0, tile_w, tile_w * 9 // 16, tile_w * 9 // 16 - 10)
    frame = np.full((tile_w * 9 // 16, tile_w, 3), 90, np.uint8)
    head = slice(tile_w // 8, tile_w // 4), slice(round(tile_w * 0.45), round(tile_w * 0.6))
    frame[head] = (40, 40, 230)
    frame[tile_w // 4:, round(tile_w * 0.3): round(tile_w * 0.75)] = (40, 40, 230)
    look = dataclasses.replace(publishing.looks().shorts, **changes)
    tl = render.Timeline([(0, 50), (100, 150), (160, 210), (300, 350)], FPS)
    people = render.Cast([(0, 60, "Maya")], [render._Seen(1.0, {"Maya": tile})], {("Maya", tile): (0.52, 0.4)})
    compose = render._Composer(Storyboard([(0, 14)]), tl, [], people, _Shape(), lambda t: 0.0, None, look)
    out, n = [], 0
    for s, e in tl.spans:
        for f in range(s, e):
            got = compose(frame, f / 25, n / 25)[: compose.space.desk]
            n += 1
        red = np.abs(got[:, :, :3].astype(int) - (240, 45, 45)).sum(axis=2) < 90
        top = np.flatnonzero(red.any(axis=1))[0]
        row = np.flatnonzero(red[top + 20])
        out.append((row[-1] - row[0], (row[0] + row[-1]) / 2, top))
    return out


def test_a_cut_inside_one_persons_talk_changes_the_size_and_keeps_the_head_in_place(monkeypatch):
    a, b, c, d = _speaker_frames(monkeypatch, 640)
    assert b[0] / a[0] == pytest.approx(1.08, abs=0.015) and c[0] == pytest.approx(a[0], abs=2) and d[0] == pytest.approx(b[0], abs=2)
    for x in (b, c, d):
        assert abs(x[1] - a[1]) <= 4 and abs(x[2] - a[2]) <= 8
    flat = _speaker_frames(monkeypatch, 640, cut_zoom_pct=100)
    assert len({x[0] for x in flat}) == 1
    small = _speaker_frames(monkeypatch, 320)  # enlarged 3.4 times already
    assert max(x[0] for x in small) - min(x[0] for x in small) <= 1


def test_the_number_of_drawings_is_a_setting():
    from reel.storyboard import _settled

    boards = [Board("list", 2.0 * k, [Item("One", 2.0 * k), Item("Two", 2.0 * k + 1)]) for k in range(8)]
    spans = [(0, 0, 0.0, 20.0)]
    assert len(_settled(list(boards), spans, 0.0)) == 6
    publishing.save({"reel_max_boards": 2})
    assert len(_settled(list(boards), spans, 0.0)) == 2


def test_the_last_line_shows_as_long_as_it_was_asked_to():
    import dataclasses

    look = publishing.looks().shorts
    tl = render.Timeline([(0, 500)], FPS)
    plan = Storyboard([(0, 20)], [], "The hook", "The last line")
    for seconds, first in ((2.4, 17.6), (0.0, None)):
        compose = render._Composer(plan, tl, [], render.Cast([]), SimpleNamespace(reset=lambda: None), lambda t: 0.0, None,
                                   dataclasses.replace(look, takeaway_s=seconds))
        shown = [t / 10 for t in range(200) if compose._heading(t / 10, None)[0] == "The last line"]
        assert (min(shown, default=None) == pytest.approx(first)) if first else not shown
        assert compose._heading(0.0, None)[0] == "The hook"


# ------------------------------------------------------------------ the sample on the page


def test_the_page_shows_a_sample_in_the_look_that_is_set_with_what_each_app_covers():
    import cv2
    from fastapi.testclient import TestClient

    import api.main as api_main

    web = TestClient(api_main.app)
    views = [v["value"] for v in web.get("/settings/registry").json()["reel_views"]]
    assert views == ["all", *APPS, "none"]

    def sample(view):
        answer = web.get("/preview/reel-look", params={"view": view})
        assert answer.status_code == 200 and answer.headers["content-type"] == "image/png"
        return cv2.imdecode(np.frombuffer(answer.content, np.uint8), cv2.IMREAD_COLOR).astype(int)

    plain = sample("none")
    assert plain.shape == (960, 540, 3)
    for view in views[:-1]:
        left, top, right, bottom = (v / 2 for v in (SAFE["strict"] if view == "all" else APPS[view][1]))
        changed = np.abs(sample(view) - plain).sum(axis=2) > 30
        assert changed[int(bottom) + 4:].all() and not changed[int(top) + 4: int(bottom) - 4, int(left) + 4: int(right) - 4].any()
    # what is saved is what is shown
    assert (np.abs(plain - (0x2E, 0x57, 0xE4)).sum(axis=2) < 40).sum() > 500
    publishing.save({"reel_colours": "blue", "reel_caption_style": "few_words"})
    blue = sample("none")
    assert (np.abs(blue - (0x2E, 0x57, 0xE4)).sum(axis=2) < 40).sum() == 0 and (np.abs(blue - (0xD1, 0x6F, 0x1D)).sum(axis=2) < 40).sum() > 500
    assert web.get("/preview/reel-look", params={"view": "../x"}).status_code == 404
    page = api_main.app.url_path_for("preview_reel_look")
    assert page in (render.Path(__file__).resolve().parent.parent / "web" / "app.html").read_text(encoding="utf-8")
