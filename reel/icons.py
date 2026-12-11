"""The line icons the boards are drawn with (Lucide, ISC licence: assets/reel/)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

_FILE = Path(__file__).resolve().parent.parent / "assets" / "reel" / "icons.json"


@lru_cache(maxsize=1)
def paths() -> dict[str, list[str]]:
    """name -> its strokes, as SVG path data on a 24 x 24 grid."""
    return json.loads(_FILE.read_text(encoding="utf-8"))


def names() -> list[str]:
    return sorted(paths())
