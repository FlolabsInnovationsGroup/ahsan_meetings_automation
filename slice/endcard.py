"""The closing card of a new-style Short: "Watch the full meeting" (the setting
end_card_headline) on the
FloLabs navy/teal/yellow look, the meeting's title, optionally a picture of the
meeting as a video tile with a play icon, and an arrow pointing down to the last
line. One PNG, drawn at 1080x1920 design pixels and scaled; everything on it lies in
the part of the picture the apps leave free (reel/space.py)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from publish import thumbart as art
from reel.space import SAFE, Box

CARD_SECONDS = 4.5
HEADLINE = "Watch the full meeting"
CUE = "Full meeting on our channel"
_W, _H = 1080, 1920


def _wrap(text: str, size: float, max_w: float, max_lines: int, bold: bool = True) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if cur and art.text_width(trial, size, bold) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    if len(lines) > max_lines:
        kept = lines[:max_lines]
        kept[-1] = kept[-1].rstrip(" .,:;") + "…"
        return kept
    return lines


def _picture(path: Path | None) -> Image.Image | None:
    if path is None:
        return None
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except (OSError, ValueError):
        return None


def render_end_card(dest: Path, title: str, size: tuple[int, int] = (_W, _H), picture: Path | None = None, *,
                    headline: str = HEADLINE, cue: str = CUE, brand: str = "FloLabs",
                    safe: Box = SAFE["strict"]) -> Path:
    """Draw the card to `dest` (a PNG of `size`), all of it inside `safe` (of 1080 x 1920).
    Text only when `picture` is missing or unreadable; no `cue` = nothing under the arrow.
    Words the font can't draw give way to the usual ones."""
    w, h = size
    pic = _picture(picture)
    kind, stops, _accent = art.PALETTES["navy"]
    base = art.gradient((_W, _H), kind, stops)
    c = art.Canvas((_W, _H), base)

    title = (title or "").strip()
    if not art.renderable(title):
        title = ""
    headline = headline.strip() if headline.strip() and art.renderable(headline) else HEADLINE
    cue = cue.strip() if not cue.strip() or art.renderable(cue) else CUE
    head = _wrap(headline, 112, 900, 2)
    tlines = _wrap(title, 52, 900, 2, bold=False) if title else []

    head_h = len(head) * 130 + 12
    title_h = len(tlines) * 66 + (40 if tlines else 0)
    tile_h = 506 + 70 if pic is not None else 0
    block = 60 + head_h + title_h + tile_h + 200 + 70  # the bar on top, ..., the arrow and its line, the name
    left, top, right, bottom = safe
    k = min(1.0, (bottom - top) / block, (right - left) / 910)  # as large as there is room for
    with c.at((left + right) / 2 - _W / 2 * k, top + (bottom - top - block * k) / 2, k):
        y = 60
        c.rect(_W / 2 - 60, y - 60, _W / 2 + 60, y - 48, fill=art.rgb(art.YELLOW), r=6)
        for n, line in enumerate(head):
            col = art.rgb(art.YELLOW) if n == len(head) - 1 else art.rgb(art.WHITE)
            c.text(_W / 2, y + 100 + n * 130, line, art.heavy(112 * k), col, anchor="ms")
        y += head_h
        if tlines:
            y += 40
            for n, line in enumerate(tlines):
                c.text(_W / 2, y + 48 + n * 66, line, art.regular(52 * k), art.rgb(art.GREY), anchor="ms")
            y += len(tlines) * 66
        if pic is not None:
            y += 70
            tw, th = 900, 506
            x0 = (_W - tw) / 2
            tile = art.cover(pic, (round(c.s(tw)), round(c.s(th))), 0.3)
            mask = Image.new("L", tile.size, 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, tile.width - 1, tile.height - 1], radius=c.s(28), fill=255)
            c.img.paste(tile, (round(c.x(x0)), round(c.y(y))), mask)
            c.rect(x0, y, x0 + tw, y + th, outline=art.rgb(art.TEAL), width=6, r=28)
            cx, cy = _W / 2, y + th / 2
            c.circle(cx, cy, 70, fill=art.rgb(art.NAVY, 0.78))
            c.circle(cx, cy, 70, outline=art.rgb(art.WHITE), width=5)
            c.poly([(cx - 20, cy - 34), (cx - 20, cy + 34), (cx + 38, cy)], fill=art.rgb(art.YELLOW))
            y += th
        # the arrow, pointing down at the last line
        y += 70
        ax = _W / 2
        c.line([(ax, y), (ax, y + 50)], art.rgb(art.YELLOW), 14)
        c.poly([(ax - 40, y + 34), (ax + 40, y + 34), (ax, y + 86)], fill=art.rgb(art.YELLOW))
        if cue:
            c.text(_W / 2, y + 144, _wrap(cue, 44, 880, 1)[0], art.heavy(44 * k), art.rgb(art.WHITE), anchor="ms")
        if brand and art.renderable(brand):
            c.text(_W / 2, y + 190, brand, art.heavy(30 * k), art.rgb(art.WHITE, 0.6), anchor="ms")

    img = c.finish()
    if (w, h) != (_W, _H):
        img = img.resize((w, h), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "PNG")
    return dest
