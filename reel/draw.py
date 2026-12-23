"""The drawings of a reel: boards, captions and icons, on one 1080 x 1920 frame.

Everything is line art on white (or light on dark for a "full" board). An item
draws itself on as it is said; the newest one has the accent colour, the earlier
ones are ink. Where things stand and the colours are in reel/space.py. A board fills
the box it is given and never leaves it; in a box that is lower than the board needs,
the whole board gets smaller.
Pure: what is drawn depends only on the time given.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import skia

from reel import icons
from reel.model import Board, Item
from reel.space import HEADING_PX, LINE, THEMES, Box, H, Space, Theme, W

LIGHT, DARK = THEMES["flolabs"]
DRAW_S = 0.45  # an icon draws itself on in this time

_FONTS = Path(__file__).resolve().parent.parent / "assets" / "fonts"


# ------------------------------------------------------------------ basics


@lru_cache(maxsize=2)
def _face(bold: bool) -> skia.Typeface:
    face = skia.Typeface.MakeFromFile(str(_FONTS / ("Montserrat-ExtraBold.ttf" if bold else "Montserrat-SemiBold.ttf")))
    if face is None:
        raise RuntimeError("the reel font is missing")
    return face


@lru_cache(maxsize=64)
def font(size: float, bold: bool = False) -> skia.Font:
    f = skia.Font(_face(bold), size)
    f.setSubpixel(True)
    return f


def smooth(t: float, start: float, length: float) -> float:
    """0 before `start`, 1 after start + length, eased between."""
    if length <= 0:
        return float(t >= start)
    x = max(0.0, min(1.0, (t - start) / length))
    return x * x * (3 - 2 * x)


def paint(color: int = LIGHT.ink, width: float = 0, alpha: float = 1.0, trim: float | None = None) -> skia.Paint:
    """A fill (width 0) or a round-ended stroke; `trim` draws only that share of the line."""
    p = skia.Paint(AntiAlias=True, Color=color)
    p.setAlphaf(max(0.0, min(1.0, alpha)))
    if width:
        p.setStyle(skia.Paint.kStroke_Style)
        p.setStrokeWidth(width)
        p.setStrokeCap(skia.Paint.kRound_Cap)
        p.setStrokeJoin(skia.Paint.kRound_Join)
        if trim is not None and trim < 1:
            p.setPathEffect(skia.TrimPathEffect.Make(0, max(trim, 0.001)))
    return p


def wrap(text: str, f: skia.Font, width: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        longer = f"{cur} {word}".strip()
        if cur and f.measureText(longer) > width:
            lines.append(cur)
            cur = word
        else:
            cur = longer
    return [*lines, cur] if cur else lines


def fit(text: str, size: float, width: float, lines: int, bold: bool, least: float = 26,
        tall: float = math.inf) -> tuple[skia.Font, list[str]]:
    """The biggest font up to `size` at which the text fits in `lines` rows and `tall` pixels."""
    while True:
        f = font(size, bold)
        out = wrap(text, f, width)
        if len(out) <= lines and all(f.measureText(x) <= width for x in out) and len(out) * LINE * size <= tall:
            return f, out
        if size <= least:  # still too long: the rest goes on the last row rather than missing
            return f, [*out[: lines - 1], " ".join(out[lines - 1:])]
        size = max(least, size - 2)


def words(c: skia.Canvas, text: str, x: float, y: float, *, size: float, width: float, color: int = LIGHT.ink, lines: int = 2,
          bold: bool = False, alpha: float = 1.0, align: str = "center", tall: float = math.inf,
          least: float = 26) -> None:
    """Text whose block is centred on y."""
    if not text or alpha <= 0:
        return
    f, rows = fit(text, size, width, lines, bold, least, tall)
    step = f.getSize() * LINE
    top = y - step * (len(rows) - 1) / 2 + f.getSize() * 0.35
    for i, row in enumerate(rows):
        dx = f.measureText(row) / 2 if align == "center" else 0
        c.drawString(row, x - dx, top + i * step, f, paint(color, alpha=alpha))


@lru_cache(maxsize=400)
def _strokes(name: str) -> tuple[skia.Path, ...]:
    out = []
    for d in icons.paths().get(name, ()):
        p = skia.Path()
        for cmd, body in re.findall(r"([MLCZ])([^MLCZ]*)", d):
            v = [float(x) for x in body.split()]
            {"M": p.moveTo, "L": p.lineTo, "C": p.cubicTo, "Z": p.close}[cmd](*v)
        out.append(p)
    return tuple(out)


def icon(c: skia.Canvas, name: str, x: float, y: float, size: float, color: int, shown: float = 1.0,
         alpha: float = 1.0) -> None:
    """The icon centred on (x, y); `shown` 0..1 draws it on."""
    if shown <= 0:
        return
    c.save()
    c.translate(x - size / 2, y - size / 2)
    c.scale(size / 24, size / 24)
    p = paint(color, 1.5, alpha, trim=shown)
    for stroke in _strokes(name):
        c.drawPath(stroke, p)
    c.restore()


def _arrow(c, x0, y0, x1, y1, color, shown: float) -> None:
    if shown <= 0:
        return
    x, y = x0 + (x1 - x0) * shown, y0 + (y1 - y0) * shown
    c.drawLine(x0, y0, x, y, paint(color, 7))
    if shown > 0.85:
        a = math.atan2(y1 - y0, x1 - x0)
        for da in (2.6, -2.6):
            c.drawLine(x, y, x + 22 * math.cos(a + da), y + 22 * math.sin(a + da), paint(color, 7))


# ------------------------------------------------------------------ boards


class _Ctx:
    """One board at one moment: colours, the box to draw in, and when things were said."""

    def __init__(self, c, t: float, start: float, at, box: Box, theme: Theme):
        self.c, self.t, self.start, self._at, self.box = c, t, start, at, box
        self.look = theme

    def when(self, item: Item) -> float:
        return max(self.start, self._at(item.at))

    def shown(self, item: Item, length: float = DRAW_S) -> float:
        return smooth(self.t, self.when(item), length)

    def color(self, item: Item, items: list[Item]) -> int:
        """The accent colour while it is the newest thing said."""
        said = [self.when(i) for i in items if self.when(i) <= self.t]
        return self.look.accent if said and self.when(item) == max(said) and len(items) > 1 else self.look.ink

    def pop(self, item: Item, x: float, y: float):
        k = smooth(self.t, self.when(item), 0.22)
        s = 0.86 + 0.14 * k
        self.c.save()
        self.c.translate(x, y)
        self.c.scale(s, s)
        self.c.translate(-x, -y)


ABOVE = 0.62  # an icon of a node reaches this share of its size above the node's middle


def _under(size: float, label: float, rows: int = 2) -> float:
    """How far a node reaches below its middle: the rest of the icon and the label."""
    return size * 0.5 + rows * LINE * label


def _node(g: _Ctx, item: Item, items: list[Item], x: float, y: float, size: float, width: float,
          label: float = 46) -> None:
    """An icon with its label under it, or a labelled box when there is no icon."""
    k = g.shown(item)
    if k < 1 and item.icon:  # what is still to come, faintly: the drawing has its shape from the start
        icon(g.c, item.icon, x, y - size * 0.12, size, g.look.faint, smooth(g.t, g.start, DRAW_S))
    if k <= 0:
        return
    col = g.color(item, items)
    g.pop(item, x, y)
    if item.icon:
        icon(g.c, item.icon, x, y - size * 0.12, size, col, k)
        f, rows = fit(item.label, label, width, 2, True)  # two rows grow downwards, off the icon
        words(g.c, item.label, x, y + size * 0.5 + f.getSize() * LINE / 2 * len(rows), size=label, width=width, color=col,
              alpha=k, bold=True)
    else:
        h = max(size * 0.62, 2 * LINE * label)
        r = skia.Rect.MakeXYWH(x - width / 2, y - h / 2, width, h)
        g.c.drawRoundRect(r, 22, 22, paint(g.look.paper))
        g.c.drawRoundRect(r, 22, 22, paint(col, 7, trim=k))
        words(g.c, item.label, x, y, size=label - 4, width=width - 40, color=col, alpha=k, bold=True)
    g.c.restore()


def _loop(g: _Ctx, b: Board) -> None:
    items, (x0, y0, x1, y1) = b.items, g.box
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - 150, (y1 - y0) / 2 - 50
    last = max(g.when(i) for i in items)
    g.c.drawArc(skia.Rect.MakeLTRB(cx - rx, cy - ry, cx + rx, cy + ry), -90, 360 * smooth(g.t, g.start, 0.9), False,
                paint(g.look.line, 8))
    if g.t > g.start + 0.9:  # something goes round it
        a = math.radians(-90 + 95 * (g.t - g.start - 0.9))
        g.c.drawCircle(cx + rx * math.cos(a), cy + ry * math.sin(a), 15, paint(g.look.ink))
    three = len(items) == 3  # the title stands between the labels: over the two lower ones, or beside those at the sides
    words(g.c, b.title, cx, cy - (0.25 * ry if three else 0), size=58, width=2 * rx - (300 if three else 340),
          color=g.look.accent, bold=True, lines=3, tall=1.5 * ry - 100 if three else 2 * ry - 110,
          alpha=smooth(g.t, g.start, 0.4))
    for i, it in enumerate(items):
        a = math.radians(-90 + 360 * i / len(items))
        k = g.shown(it)
        if k <= 0:
            continue
        lit = g.t < last + 1.2 and g.color(it, items) == g.look.accent
        col = g.look.accent if lit else g.look.ink
        room = 330 if three or i % 2 == 0 else 250
        f, _ = fit(it.label, 40, room, 1, True, least=20)
        w = f.measureText(it.label) + 52
        x, y = cx + rx * math.cos(a), cy + ry * math.sin(a)
        x = min(max(x, x0 + w / 2 + 4), x1 - w / 2 - 4)
        rect = skia.Rect.MakeXYWH(x - w / 2, y - 42, w, 84)
        g.pop(it, x, y)
        g.c.drawRoundRect(rect, 20, 20, paint(col if lit else g.look.paper, alpha=k))
        g.c.drawRoundRect(rect, 20, 20, paint(col, 6, alpha=k))
        words(g.c, it.label, x, y, size=f.getSize(), width=w, color=g.look.on_accent if lit else col, lines=1, bold=True, alpha=k, least=20)
        g.c.restore()


def _flow(g: _Ctx, b: Board) -> None:
    items, (x0, y0, x1, y1) = b.items, g.box
    n, cy = len(items), (y0 + y1) / 2
    if b.loop and n >= 3:
        _loop(g, b)
        return
    if n == 4:  # two rows, round like a clock
        step, tall = (x1 - x0) / 2, (y1 - y0) / 2
        size, label = (165, 46) if tall >= 300 else (118, 38)
        low = (tall + size * ABOVE - _under(size, label)) / 2  # the node with its label in the middle of its half
        spots = [(x0 + step * (0.5 + cx), y0 + tall * row + low) for cx, row in ((0, 0), (1, 0), (1, 1), (0, 1))]
        for i, (it, (x, y)) in enumerate(zip(items, spots, strict=True)):
            _node(g, it, items, x, y, size, step - 60, label)
            px, py = spots[i - 1]
            if i and py == y:  # across; there is no room for an arrow down past the label
                pictured = bool(it.icon and items[i - 1].icon)
                dx = (125 if pictured else step / 2 - 24) * (1 if x > px else -1)
                up = size * 0.12 if pictured else 0
                _arrow(g.c, px + dx, y - up, x - dx, y - up, g.look.ink, g.shown(it, 0.35))
        return
    step = (x1 - x0) / n
    size = {2: 260, 3: 200}.get(n, 130)
    y = cy + (size * ABOVE - _under(size, 46)) / 2 if any(it.icon for it in items) else cy
    for i, it in enumerate(items):
        x = x0 + step * (i + 0.5)
        _node(g, it, items, x, y, size, step - 46)
        if i:
            gap = size / 2 + 18 if it.icon else (step - 46) / 2 + 6
            up = size * 0.12 if it.icon else 0
            _arrow(g.c, x - step + gap, y - up, x - gap, y - up, g.look.ink, g.shown(it, 0.35))


def _hub(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    mid = next((i for i in b.items if i.side == "center"), b.items[0])
    outer = [i for i in b.items if i is not mid]
    cx, cy, half = (x0 + x1) / 2, (y0 + y1) / 2, (y1 - y0) / 2
    size, label = (140, 46) if half >= 290 else (110, 38)
    high, low = -half + size * ABOVE + 6, half - _under(size, label) - 6  # a node in the upper and in the lower row
    level = (size * ABOVE - _under(size, label)) / 2
    dx = (x1 - x0) / 2 - 140
    spots = {1: [(1, level)], 2: [(-1, level), (1, level)], 3: [(-1, high), (1, high), (1, low)],
             4: [(-1, high), (1, high), (-1, low), (1, low)]}[min(4, max(1, len(outer)))]
    for it, (sx, dy) in zip(outer, spots, strict=False):
        x, y = cx + sx * dx, cy + dy
        k = g.shown(it, 0.35)
        if k > 0:
            g.c.drawLine(cx, cy, cx + (x - cx) * 0.68 * k, cy + (y - cy) * 0.68 * k, paint(g.look.line, 7))
    k = g.shown(mid)
    r = 118
    g.c.drawCircle(cx, cy, r, paint(g.look.paper, alpha=min(1, k * 2)))
    g.c.drawCircle(cx, cy, r, paint(g.look.ink, 8, trim=k))
    if mid.icon:
        icon(g.c, mid.icon, cx, cy, 124, g.look.ink, k)
        words(g.c, mid.label, cx, cy + r + 38, size=40, width=340, color=g.look.ink, lines=1, bold=True, alpha=k)
    else:
        words(g.c, mid.label, cx, cy, size=40, width=2 * r - 30, color=g.look.ink, bold=True, alpha=k, least=20)
    for it, (sx, dy) in zip(outer, spots, strict=False):
        _node(g, it, outer, cx + sx * dx, cy + dy, size, 270, label)


def _compare(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    x0, y0, x1, y1 = x0 + 5, y0 + 5, x1 - 5, y1 - 5  # half the frame's line lies outside it
    gap, width = 28, (x1 - x0 - 28) / 2
    low = y1 - y0 < 560  # the icon stands beside the heading instead of above it
    for side, x, col in (("left", x0, g.look.accent), ("right", x0 + width + gap, g.look.good)):
        items = [i for i in b.items if i.side == side]
        if not items:
            continue
        head, points = items[0], items[1:]
        k = g.shown(head)
        if k <= 0:
            continue
        rect = skia.Rect.MakeLTRB(x, y0, x + width, y1)
        g.c.drawRoundRect(rect, 28, 28, paint(col, 7, trim=k))
        if low:
            aside = 96 if head.icon else 0
            icon(g.c, head.icon, x + 66, y0 + 76, 84, col, k)
            words(g.c, head.label, x + (width + aside) / 2, y0 + 76, size=44, width=width - 50 - aside, color=g.look.ink,
                  bold=True, alpha=k)
            y = y0 + 142
        else:
            y = y0 + 90
            if head.icon:
                icon(g.c, head.icon, x + width / 2, y + 10, 116, col, k)
                y += 134
            words(g.c, head.label, x + width / 2, y, size=46, width=width - 50, color=g.look.ink, bold=True, alpha=k)
            y += 80
        room = (y1 - y - 20) / max(1, len(points))
        for i, p in enumerate(points):
            kp, py = g.shown(p, 0.3), y + min(room, 130) * (i + 0.5)
            g.c.drawCircle(x + 40, py, 9, paint(col, alpha=kp))
            words(g.c, p.label, x + 66, py, size=38, width=width - 92, color=g.look.ink, alpha=kp, align="left", tall=room)


def _list(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    n = len(b.items)
    step = min(170, (y1 - y0) / n)
    top = (y0 + y1) / 2 - step * n / 2
    for i, it in enumerate(b.items):
        y, k = top + step * (i + 0.5), g.shown(it, 0.35)
        frame = smooth(g.t, g.start + 0.1 * i, 0.3)
        g.c.drawRoundRect(skia.Rect.MakeXYWH(x0 + 30, y - 46, 92, 92), 18, 18, paint(g.look.ink, 7, trim=frame))
        if k > 0:
            tick = skia.Path()
            tick.moveTo(x0 + 50, y)
            tick.lineTo(x0 + 72, y + 24)
            tick.lineTo(x0 + 112, y - 34)
            g.c.drawPath(tick, paint(g.look.good, 14, trim=k))
        words(g.c, it.label, x0 + 162, y, size=52, width=x1 - x0 - 190, color=g.look.ink, bold=True, align="left",
              alpha=(0.28 + 0.72 * k) * frame, tall=step)


def _change(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    old, new = b.items[0], b.items[1]
    icons_there = bool(old.icon or new.icon)
    cy, k = (y0 + y1) / 2 - (48 if icons_there else 0), g.shown(new)
    xa, xb = x0 + (x1 - x0) * 0.24, x0 + (x1 - x0) * 0.76
    ka = g.shown(old)
    for it, x, past, col, shown in ((old, xa, k >= 0.5, g.look.ink, ka), (new, xb, False, g.look.accent, k)):
        if shown <= 0:
            continue
        if it.icon:
            icon(g.c, it.icon, x, cy - 40, 200, g.look.line if past else col, shown)
        words(g.c, it.label, x, cy + (155 if it.icon else 0), size=52 if it.icon else 64, width=380 if icons_there else 330,
              color=g.look.quiet if past else col, bold=True, alpha=shown, lines=3)
    aside, up = (150, 40) if icons_there else (178, 0)
    _arrow(g.c, xa + aside, cy - up, xb - aside, cy - up, g.look.ink, g.shown(new, 0.3))


def _number(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    cx, k = (x0 + x1) / 2, smooth(g.t, g.start, 0.3)
    it = b.items[0] if b.items else None
    pictured = bool(it and it.icon)
    cy = (y0 + y1) / 2 + (72 if pictured else -20)
    if pictured:
        icon(g.c, it.icon, cx, cy - 230, 160, g.look.ink, smooth(g.t, g.start, DRAW_S))
    text = b.value
    m = re.fullmatch(r"(\D*)(\d+)(\D*)", text)
    if m:  # count up to it
        n = round(int(m[2]) * smooth(g.t, g.start, 0.8))
        text = f"{m[1]}{n}{m[3]}"
    words(g.c, text, cx, cy - 40, size=210, width=x1 - x0 - 60, color=g.look.accent, lines=1, bold=True, alpha=k)
    words(g.c, b.title or (it.label if it else ""), cx, cy + 130, size=56, width=x1 - x0 - 120, color=g.look.ink, bold=True,
          alpha=k)


def _quote(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    cx = (x0 + x1) / 2
    it = b.items[0] if b.items else None
    if it and it.icon:
        size = min(190, (y1 - y0) * 0.32)
        icon(g.c, it.icon, cx, y0 + size / 2 + 8, size, g.look.accent, g.shown(it))
        y0 += size + 24
    words(g.c, b.title, cx, (y0 + y1) / 2, size=92, width=x1 - x0 - 50, color=g.look.ink, lines=4, bold=True,
          alpha=smooth(g.t, g.start, 0.25), tall=y1 - y0 - 10)


_DRAW = {"flow": _flow, "hub": _hub, "compare": _compare, "list": _list, "change": _change, "number": _number,
         "quote": _quote}


def _needs(b: Board) -> float:
    """The least height a board can be drawn in at its full size."""
    n = len(b.items)
    if b.kind == "flow":
        if b.loop and n >= 3:
            return 400
        return {2: 410, 3: 345}.get(n, 440)
    if b.kind == "compare":
        return 190 + 76 * max((sum(i.side == side for i in b.items) - 1 for side in ("left", "right")), default=0)
    if b.kind == "number":
        return 510 if b.items and b.items[0].icon else 420
    return {"hub": 440 if n > 3 else 350, "list": 108 * n, "change": 470, "quote": 300}.get(b.kind, 0)


def board(c: skia.Canvas, b: Board, t: float, start: float, at, box: Box, theme: Theme = LIGHT) -> None:
    """Draw one board at output time `t`. `at` turns a source time into output time."""
    draw = _DRAW.get(b.kind)
    if draw is None:
        return
    items = [replace(i, label=_capital(i.label)) for i in b.items]
    if items:  # never an empty board: its first item is there from the start
        first = min(items, key=lambda i: i.at)
        first.at = min(first.at, b.start)
    b = replace(b, items=items, title=_capital(b.title))
    x0, y0, x1, y1 = box
    k = min(1.0, (y1 - y0) / max(1.0, _needs(b)))
    c.save()
    if k < 1:  # drawn as large as it needs, and shown smaller
        c.translate(x0, y0)
        c.scale(k, k)
        box = (0.0, 0.0, (x1 - x0) / k, (y1 - y0) / k)
    draw(_Ctx(c, t, start, at, box, theme), b)
    c.restore()


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


# ------------------------------------------------------------------ the rest of the frame


FEW_WORDS = 1.35  # captions of one to three words are this much larger, on one row


def caption(c: skia.Canvas, cue, t: float, y: float, theme: Theme = LIGHT, *, size: float = 58, width: float = 864,
            style: str = "phrase") -> None:
    """One caption (a slice.captions.Cue). A cue without the times of its words is always a plain phrase."""
    timed = cue.words if style != "phrase" else ()
    if timed and style == "few_words":
        words(c, cue.text, W / 2, y, size=size * FEW_WORDS, width=width, color=theme.ink, lines=1, bold=True)
        return
    if not timed:
        words(c, cue.text, W / 2, y, size=size, width=width, color=theme.ink, lines=2, bold=True)
        return
    now = max((i for i, w in enumerate(timed) if w.start <= t + 1e-6), default=0)
    f, rows = fit(cue.text, size, width, 2, True)
    step, i = f.getSize() * LINE, 0
    top = y - step * (len(rows) - 1) / 2 + f.getSize() * 0.35
    for n, row in enumerate(rows):
        x = W / 2 - f.measureText(row) / 2
        for word in row.split():
            c.drawString(word, x, top + n * step, f, paint(theme.accent if i == now else theme.ink))
            x += f.measureText(word + " ")
            i += 1


def heading_rows(text: str, space: Space) -> int:
    return len(fit(text, HEADING_PX, space.safe[2] - space.safe[0] - 20, 2, True)[1]) if text else 0


def heading(c: skia.Canvas, text: str, space: Space, t: float, start: float, theme: Theme = LIGHT) -> None:
    words(c, text, space.middle, space.heading_y(heading_rows(text, space)), size=HEADING_PX,
          width=space.safe[2] - space.safe[0] - 20, color=theme.accent, lines=2, bold=True, alpha=smooth(t, start, 0.25))


def waveform(c: skia.Canvas, level, t: float, y: float, color: int = LIGHT.ink, tall: float = 300) -> None:
    """Who is talking has no camera on: their voice, drawn. `level(t)` is 0..1."""
    n, step = 25, 30
    for i in range(n):
        h = 14 + tall * level(t - abs(i - n // 2) * 0.045) * (1 - 0.6 * abs(i - n // 2) / (n // 2))
        x = W / 2 + (i - n // 2) * step
        c.drawLine(x, y - h / 2, x, y + h / 2, paint(color, 14))


def canvas_on(buf: np.ndarray) -> tuple[skia.Surface, skia.Canvas]:
    """A canvas that draws straight into an RGBA frame (H, W, 4)."""
    s = skia.Surface.MakeRasterDirect(
        skia.ImageInfo.Make(W, H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), buf)
    return s, s.getCanvas()
