"""Where things stand in a reel, and in which colours.

Five apps show the same file, and each lays its own buttons, name and text over it. The
box of the setting `reel_safe_area` is what all of them leave free ("strict"), or what
YouTube leaves free ("youtube"). Nothing that has to be read lies outside it; the upper
part of the speaker's own picture may.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

W, H = 1080, 1920
Box = tuple[float, float, float, float]  # left, top, right, bottom

# What the apps' own rules for adverts keep free, on a 1080 x 1920 frame. Ordinary posts
# carry a little less, so inside these numbers is safe.
SAFE: dict[str, Box] = {"strict": (65, 269, 972, 1248), "youtube": (60, 192, 972, 1440)}

# The same per app, for the preview. TikTok's text grows with the caption and LinkedIn says
# nothing about it, so both get the strictest box.
APPS: dict[str, tuple[str, Box]] = {
    "youtube": ("YouTube Shorts", (0, 192, 972, 1440)),
    "instagram": ("Instagram", (65, 269, 1015, 1248)),
    "facebook": ("Facebook", (65, 269, 1015, 1248)),
    "tiktok": ("TikTok", (65, 269, 972, 1248)),
    "linkedin": ("LinkedIn", (65, 269, 972, 1248)),
}

ALL_APPS, NO_APP = "all", "none"
VIEWS: tuple[tuple[str, str], ...] = ((ALL_APPS, "All five apps"), *((key, name) for key, (name, _) in APPS.items()),
                                      (NO_APP, "Nothing over it"))

GAP = 14  # between the desk and the captions
LINE = 1.2  # the height of a row of text, times its size
UNDER_CAPTION = 87  # from the captions to the drawings
UNDER_HEADING = 16
HEADING_PX = 54


@dataclass(frozen=True)
class Theme:
    ink: int
    accent: int  # the newest thing that was said, the hook, the last line
    good: int  # the other side of a comparison, a tick
    paper: int
    quiet: int  # a word that no longer counts
    line: int  # lines nobody reads
    faint: int  # what is still to come
    on_accent: int = 0xFFFFFFFF


_LIGHT = Theme(ink=0xFF14213D, accent=0xFFE4572E, good=0xFF2A8F5B, paper=0xFFFFFFFF, quiet=0xFF6B7688, line=0xFFB9C0CC,
               faint=0xFFE6EAF0)
_DARK = Theme(ink=0xFFF5EFE0, accent=0xFFE4572E, good=0xFF2A8F5B, paper=0xFF0E1730, quiet=0xFF97A3C4, line=0xFF6E7BA0,
              faint=0xFF26335A)

# setting reel_colours -> (on white, on the whole-screen board)
THEMES: dict[str, tuple[Theme, Theme]] = {
    "flolabs": (_LIGHT, _DARK),
    "blue": (replace(_LIGHT, ink=0xFF10243E, accent=0xFF1D6FD1, good=0xFF0F8A7E),
             replace(_DARK, accent=0xFF5EA8FF, good=0xFF46CDBE, paper=0xFF0B1B33, on_accent=0xFF0B1B33)),
    "green": (replace(_LIGHT, ink=0xFF12302A, accent=0xFF12805C, good=0xFF2F6FB7),
              replace(_DARK, accent=0xFF45CF9C, good=0xFF79B4F2, paper=0xFF0C2420, on_accent=0xFF0C2420)),
    "plum": (replace(_LIGHT, ink=0xFF2B1A3D, accent=0xFFB0308A, good=0xFF2A7F8F),
             replace(_DARK, accent=0xFFF07ACB, good=0xFF5CC7DB, paper=0xFF1E1230, on_accent=0xFF1E1230)),
}


def contrast(a: int, b: int) -> float:
    """How well two colours can be told apart, 1 to 21 (WCAG; large text needs 3)."""
    def light(colour: int) -> float:
        parts = [(colour >> shift & 255) / 255 for shift in (16, 8, 0)]
        r, g, b = (p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4 for p in parts)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    hi, lo = sorted((light(a), light(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


@dataclass(frozen=True)
class Space:
    """The places in the frame for one look."""

    safe: Box
    desk: int  # the speaker stands behind a line drawn here
    caption_px: float

    @property
    def middle(self) -> float:
        return (self.safe[0] + self.safe[2]) / 2

    @property
    def caption_width(self) -> float:
        """Captions stand in the middle of the frame, like the speaker."""
        return 2 * min(W / 2 - self.safe[0], self.safe[2] - W / 2)

    @property
    def caption_tall(self) -> float:
        return 2 * LINE * self.caption_px

    @property
    def caption_y(self) -> float:
        return self.desk + GAP + self.caption_tall / 2

    @property
    def heading_top(self) -> float:
        return self.desk + 2 * GAP + self.caption_tall

    def heading_y(self, rows: int) -> float:
        return self.heading_top + rows * LINE * HEADING_PX / 2

    def drawings(self, heading_rows: int = 0) -> Box:
        """The box of the drawings, under a heading of that many rows."""
        top = self.desk + GAP + self.caption_tall + UNDER_CAPTION
        under = self.heading_top + heading_rows * LINE * HEADING_PX + UNDER_HEADING
        return (self.safe[0], round(max(top, under) if heading_rows else top), self.safe[2], self.safe[3])

    @property
    def full_caption_y(self) -> float:
        return self.safe[3] - self.caption_tall / 2 - GAP

    @property
    def full_box(self) -> Box:
        """The box of a board that has the whole screen, above its captions."""
        return (self.safe[0], self.safe[1] + 10, self.safe[2], self.full_caption_y - self.caption_tall / 2 - 40)


def space_of(look) -> Space:
    return Space(SAFE[look.safe_area], look.speaker_height, look.reel_caption_px)
