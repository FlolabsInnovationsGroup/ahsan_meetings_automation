"""The drawings of a reel: boards, captions and icons, on one 1080 x 1920 frame.

Everything is line art on white (or ivory on navy for a "full" board). An item
draws itself on as it is said; the newest one is orange, the earlier ones ink.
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

W, H = 1080, 1920
INK, ORANGE, BLUE, GREEN, MUTED, WHITE = 0xFF14213D, 0xFFE4572E, 0xFF2374AB, 0xFF2A8F5B, 0xFFB9C0CC, 0xFFFFFFFF
NAVY, IVORY = 0xFF0E1730, 0xFFF5EFE0
# Phones cover the right edge and the bottom with buttons and the title: the
# drawing stays inside this box.
LEFT, RIGHT, BOTTOM = 60, 960, 1540
MID = (LEFT + RIGHT) // 2
FULL_BOX = (70.0, 330.0, 1010.0, 1290.0)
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


def paint(color: int = INK, width: float = 0, alpha: float = 1.0, trim: float | None = None) -> skia.Paint:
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


def fit(text: str, size: float, width: float, lines: int, bold: bool, least: float = 26) -> tuple[skia.Font, list[str]]:
    """The biggest font up to `size` at which the text fits."""
    while True:
        f = font(size, bold)
        out = wrap(text, f, width)
        if len(out) <= lines and all(f.measureText(x) <= width for x in out):
            return f, out
        if size <= least:  # still too long: the rest goes on the last row rather than missing
            return f, [*out[: lines - 1], " ".join(out[lines - 1:])]
        size = max(least, size - 2)


def words(c: skia.Canvas, text: str, x: float, y: float, *, size: float, width: float, color: int = INK, lines: int = 2,
          bold: bool = False, alpha: float = 1.0, align: str = "center") -> None:
    """Text whose block is centred on y."""
    if not text or alpha <= 0:
        return
    f, rows = fit(text, size, width, lines, bold)
    step = f.getSize() * 1.2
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

    def __init__(self, c, t: float, start: float, at, box, dark: bool):
        self.c, self.t, self.start, self._at, self.box = c, t, start, at, box
        self.ink, self.paper = (IVORY, NAVY) if dark else (INK, WHITE)
        self.muted = 0xFF6E7BA0 if dark else MUTED
        self.faint = 0xFF26335A if dark else 0xFFE6EAF0

    def when(self, item: Item) -> float:
        return max(self.start, self._at(item.at))

    def shown(self, item: Item, length: float = DRAW_S) -> float:
        return smooth(self.t, self.when(item), length)

    def color(self, item: Item, items: list[Item]) -> int:
        """Orange while it is the newest thing said."""
        said = [self.when(i) for i in items if self.when(i) <= self.t]
        return ORANGE if said and self.when(item) == max(said) and len(items) > 1 else self.ink

    def pop(self, item: Item, x: float, y: float):
        k = smooth(self.t, self.when(item), 0.22)
        s = 0.86 + 0.14 * k
        self.c.save()
        self.c.translate(x, y)
        self.c.scale(s, s)
        self.c.translate(-x, -y)


def _node(g: _Ctx, item: Item, items: list[Item], x: float, y: float, size: float, width: float) -> None:
    """An icon with its label under it, or a labelled box when there is no icon."""
    k = g.shown(item)
    if k < 1 and item.icon:  # what is still to come, faintly: the drawing has its shape from the start
        icon(g.c, item.icon, x, y - size * 0.12, size, g.faint, smooth(g.t, g.start, DRAW_S))
    if k <= 0:
        return
    col = g.color(item, items)
    g.pop(item, x, y)
    if item.icon:
        icon(g.c, item.icon, x, y - size * 0.12, size, col, k)
        f, rows = fit(item.label, 46, width, 2, True)  # two rows grow downwards, off the icon
        words(g.c, item.label, x, y + size * 0.5 + f.getSize() * 0.6 * len(rows), size=46, width=width, color=col,
              alpha=k, bold=True)
    else:
        h = size * 0.62
        r = skia.Rect.MakeXYWH(x - width / 2, y - h / 2, width, h)
        g.c.drawRoundRect(r, 22, 22, paint(g.paper))
        g.c.drawRoundRect(r, 22, 22, paint(col, 7, trim=k))
        words(g.c, item.label, x, y, size=42, width=width - 40, color=col, alpha=k, bold=True)
    g.c.restore()


def _flow(g: _Ctx, b: Board) -> None:
    items, (x0, y0, x1, y1) = b.items, g.box
    n, cy = len(items), (y0 + y1) / 2
    if b.loop and n >= 3:
        cx, rx, ry = (x0 + x1) / 2, (x1 - x0) / 2 - 150, (y1 - y0) / 2 - 60
        last = max(g.when(i) for i in items)
        g.c.drawArc(skia.Rect.MakeLTRB(cx - rx, cy - ry, cx + rx, cy + ry), -90, 360 * smooth(g.t, g.start, 0.9), False,
                    paint(g.muted, 8))
        if g.t > g.start + 0.9:  # something goes round it
            a = math.radians(-90 + 95 * (g.t - g.start - 0.9))
            g.c.drawCircle(cx + rx * math.cos(a), cy + ry * math.sin(a), 15, paint(g.ink))
        words(g.c, b.title, cx, cy, size=58, width=2 * rx - 300, color=ORANGE, bold=True, lines=3,
              alpha=smooth(g.t, g.start, 0.4))
        for i, it in enumerate(items):
            a = math.radians(-90 + 360 * i / n)
            x, y = cx + rx * math.cos(a), cy + ry * math.sin(a)
            k = g.shown(it)
            if k <= 0:
                continue
            col = ORANGE if g.t < last + 1.2 and g.color(it, items) == ORANGE else g.ink
            f, _ = fit(it.label, 40, 330, 1, True)
            w = f.measureText(it.label) + 52
            rect = skia.Rect.MakeXYWH(x - w / 2, y - 42, w, 84)
            g.pop(it, x, y)
            g.c.drawRoundRect(rect, 20, 20, paint(col if col == ORANGE else g.paper, alpha=k))
            g.c.drawRoundRect(rect, 20, 20, paint(col, 6, alpha=k))
            words(g.c, it.label, x, y, size=40, width=w, color=WHITE if col == ORANGE else g.ink, lines=1, bold=True,
                  alpha=k)
            g.c.restore()
        return
    if n == 4:  # two rows, round like a clock
        step, size = (x1 - x0) / 2, 165
        spots = [(x0 + step * (0.5 + cx), y0 + (y1 - y0) * (0.26 + 0.5 * cy)) for cx, cy in
                 ((0, 0), (1, 0), (1, 1), (0, 1))]
        for i, (it, (x, y)) in enumerate(zip(items, spots, strict=True)):
            _node(g, it, items, x, y, size, step - 60)
            px, py = spots[i - 1]
            if i and py == y:  # across; there is no room for an arrow down past the label
                dx = 125 if x > px else -125
                _arrow(g.c, px + dx, y - size * 0.12, x - dx, y - size * 0.12, g.ink, g.shown(it, 0.35))
        return
    step = (x1 - x0) / n
    size = {2: 260, 3: 200}.get(n, 130)
    for i, it in enumerate(items):
        x = x0 + step * (i + 0.5)
        _node(g, it, items, x, cy, size, step - 46)
        if i:
            gap = size / 2 + 18 if it.icon else (step - 46) / 2 + 6
            _arrow(g.c, x - step + gap, cy - (size * 0.12 if it.icon else 0), x - gap,
                   cy - (size * 0.12 if it.icon else 0), g.ink, g.shown(it, 0.35))


def _hub(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    mid = next((i for i in b.items if i.side == "center"), b.items[0])
    outer = [i for i in b.items if i is not mid]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = (x1 - x0) / 2 - 125, (y1 - y0) / 2 - 95
    spots = {1: [(1, 0)], 2: [(-1, 0), (1, 0)], 3: [(-1, -0.8), (1, -0.8), (1, 0.8)],
             4: [(-1, -0.8), (1, -0.8), (-1, 0.8), (1, 0.8)]}[min(4, max(1, len(outer)))]
    for it, (sx, sy) in zip(outer, spots, strict=False):
        x, y = cx + sx * dx, cy + sy * dy
        k = g.shown(it, 0.35)
        if k > 0:
            g.c.drawLine(cx, cy, cx + (x - cx) * 0.68 * k, cy + (y - cy) * 0.68 * k, paint(g.muted, 7))
    k = g.shown(mid)
    r = 118
    g.c.drawCircle(cx, cy, r, paint(g.paper, alpha=min(1, k * 2)))
    g.c.drawCircle(cx, cy, r, paint(g.ink, 8, trim=k))
    if mid.icon:
        icon(g.c, mid.icon, cx, cy, 124, g.ink, k)
        words(g.c, mid.label, cx, cy + r + 42, size=40, width=420, color=g.ink, lines=1, bold=True, alpha=k)
    else:
        words(g.c, mid.label, cx, cy, size=40, width=2 * r - 40, color=g.ink, bold=True, alpha=k)
    for it, (sx, sy) in zip(outer, spots, strict=False):
        x, y = cx + sx * dx, cy + sy * dy
        _node(g, it, outer, x, y, 140, 260)


def _compare(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    gap, width = 28, (x1 - x0 - 28) / 2
    for side, x, col in (("left", x0, ORANGE), ("right", x0 + width + gap, GREEN)):
        items = [i for i in b.items if i.side == side]
        if not items:
            continue
        head, points = items[0], items[1:]
        k = g.shown(head)
        if k <= 0:
            continue
        rect = skia.Rect.MakeLTRB(x, y0, x + width, y1)
        g.c.drawRoundRect(rect, 28, 28, paint(col, 7, trim=k))
        y = y0 + 90
        if head.icon:
            icon(g.c, head.icon, x + width / 2, y + 10, 116, col, k)
            y += 112
        words(g.c, head.label, x + width / 2, y, size=46, width=width - 50, color=g.ink, bold=True, alpha=k)
        y += 90
        room = (y1 - y - 30) / max(1, len(points))
        for i, p in enumerate(points):
            kp, py = g.shown(p, 0.3), y + min(room, 130) * (i + 0.5)
            g.c.drawCircle(x + 40, py, 9, paint(col, alpha=kp))
            words(g.c, p.label, x + 66, py, size=38, width=width - 92, color=g.ink, alpha=kp, align="left")


def _list(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    n = len(b.items)
    step = min(170, (y1 - y0) / n)
    top = (y0 + y1) / 2 - step * n / 2
    for i, it in enumerate(b.items):
        y, k = top + step * (i + 0.5), g.shown(it, 0.35)
        frame = smooth(g.t, g.start + 0.1 * i, 0.3)
        g.c.drawRoundRect(skia.Rect.MakeXYWH(x0 + 30, y - 46, 92, 92), 18, 18, paint(g.ink, 7, trim=frame))
        if k > 0:
            tick = skia.Path()
            tick.moveTo(x0 + 50, y)
            tick.lineTo(x0 + 72, y + 24)
            tick.lineTo(x0 + 112, y - 34)
            g.c.drawPath(tick, paint(GREEN, 14, trim=k))
        words(g.c, it.label, x0 + 162, y, size=52, width=x1 - x0 - 190, color=g.ink, bold=True, align="left",
              alpha=(0.28 + 0.72 * k) * frame)


def _change(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    old, new = b.items[0], b.items[1]
    cy, k = (y0 + y1) / 2, g.shown(new)
    xa, xb = x0 + (x1 - x0) * 0.24, x0 + (x1 - x0) * 0.76
    ka = g.shown(old)
    for it, x, col, alpha, shown in ((old, xa, g.ink if k < 0.5 else g.muted, 1.0, ka), (new, xb, ORANGE, 1.0, k)):
        if shown <= 0:
            continue
        if it.icon:
            icon(g.c, it.icon, x, cy - 40, 220, col, shown, alpha)
        words(g.c, it.label, x, cy + (130 if it.icon else 0), size=52 if it.icon else 64, width=380, color=col,
              bold=True, alpha=alpha * shown, lines=3)
    _arrow(g.c, xa + 150, cy - 40, xb - 150, cy - 40, g.ink, g.shown(new, 0.3))


def _number(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    cx, cy, k = (x0 + x1) / 2, (y0 + y1) / 2, smooth(g.t, g.start, 0.3)
    it = b.items[0] if b.items else None
    if it and it.icon:
        icon(g.c, it.icon, cx, cy - 190, 170, g.ink, smooth(g.t, g.start, DRAW_S))
        cy += 40
    text = b.value
    m = re.fullmatch(r"(\D*)(\d+)(\D*)", text)
    if m:  # count up to it
        n = round(int(m[2]) * smooth(g.t, g.start, 0.8))
        text = f"{m[1]}{n}{m[3]}"
    words(g.c, text, cx, cy - 20, size=210, width=x1 - x0 - 60, color=ORANGE, lines=1, bold=True, alpha=k)
    words(g.c, b.title or (it.label if it else ""), cx, cy + 150, size=56, width=x1 - x0 - 120, color=g.ink, bold=True,
          alpha=k)


def _quote(g: _Ctx, b: Board) -> None:
    (x0, y0, x1, y1) = g.box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    it = b.items[0] if b.items else None
    if it and it.icon:
        icon(g.c, it.icon, cx, y0 + 130, 190, ORANGE, g.shown(it))
        cy += 110
    words(g.c, b.title, cx, cy, size=92, width=x1 - x0 - 50, color=g.ink, lines=4, bold=True,
          alpha=smooth(g.t, g.start, 0.25))


_DRAW = {"flow": _flow, "hub": _hub, "compare": _compare, "list": _list, "change": _change, "number": _number,
         "quote": _quote}


def board(c: skia.Canvas, b: Board, t: float, start: float, at, box, dark: bool = False) -> None:
    """Draw one board at output time `t`. `at` turns a source time into output time."""
    draw = _DRAW.get(b.kind)
    if draw is None:
        return
    items = [replace(i, label=_capital(i.label)) for i in b.items]
    if items:  # never an empty board: its first item is there from the start
        first = min(items, key=lambda i: i.at)
        first.at = min(first.at, b.start)
    draw(_Ctx(c, t, start, at, box, dark), replace(b, items=items, title=_capital(b.title)))


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


# ------------------------------------------------------------------ the rest of the frame


def caption(c: skia.Canvas, text: str, y: float, color: int = INK, size: float = 58) -> None:
    words(c, text, W / 2, y, size=size, width=W - 170, color=color, lines=2, bold=True)


def heading(c: skia.Canvas, text: str, y: float, t: float, start: float) -> None:
    words(c, text, MID, y, size=54, width=RIGHT - LEFT - 20, color=ORANGE, lines=2, bold=True,
          alpha=smooth(t, start, 0.25))


def waveform(c: skia.Canvas, level, t: float, y: float, color: int = INK) -> None:
    """Who is talking has no camera on: their voice, drawn. `level(t)` is 0..1."""
    n, step = 25, 30
    for i in range(n):
        h = 14 + 300 * level(t - abs(i - n // 2) * 0.045) * (1 - 0.6 * abs(i - n // 2) / (n // 2))
        x = W / 2 + (i - n // 2) * step
        c.drawLine(x, y - h / 2, x, y + h / 2, paint(color, 14))


def canvas_on(buf: np.ndarray) -> tuple[skia.Surface, skia.Canvas]:
    """A canvas that draws straight into an RGBA frame (H, W, 4)."""
    s = skia.Surface.MakeRasterDirect(
        skia.ImageInfo.Make(W, H, skia.kRGBA_8888_ColorType, skia.kPremul_AlphaType), buf)
    return s, s.getCanvas()
