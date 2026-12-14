"""Who is talking, and where they are in the picture.

A Zoom recording is a grid of cameras (or a shared screen with small ones).
Nothing in the file says which box is whose, but every box carries its owner's
name in its bottom left corner, and the transcript says who is talking: read the
names, work out the grid, take the box. Then the person is cut out of it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.logging import get_logger

logger = get_logger(__name__)

# Robust Video Matting, mobile size: downloaded into the image by the Dockerfile
MODEL_NAME = "rvm_mobilenetv3_fp32.onnx"
MODEL_DIRS = ("/opt/models", str(Path.home() / ".cache" / "highlight-cutter"))
MATTE_W = 512  # the camera box is shrunk to this before cutting out: plenty, the edge is refined at full size
THREADS = max(1, min(4, os.cpu_count() or 2))

MAX_COLS = MAX_ROWS = 7
LABEL_MATCH = 0.78  # how alike a name on screen and one in the transcript must be
ABSENT = 0.03  # less of the box than this is a person: the camera is off
EVERYWHERE = 0.88  # more than this: the cut-out saw no edge, show the box as it is


@dataclass(frozen=True)
class Label:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True)
class Tile:
    """One person's camera box in source pixels. `cut` is the height usable above the name."""

    x: int
    y: int
    w: int
    h: int
    cut: int


# ------------------------------------------------------------------ names


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def same_name(label: str, speaker: str) -> bool:
    """Zoom shortens long names ("Bartholomew Finn K...") and the reader drops spaces."""
    cut = label.rstrip().endswith(("...", "…"))
    a, b = _plain(label), _plain(speaker)
    if len(a) < 2 or len(b) < 2:
        return False
    if a == b or (cut and len(a) >= 4 and b.startswith(a)) or (min(len(a), len(b)) >= 5 and b.startswith(a)):
        return True
    return min(len(a), len(b)) >= 4 and SequenceMatcher(None, a, b).ratio() >= LABEL_MATCH


@lru_cache(maxsize=1)
def _reader():
    from rapidocr_onnxruntime import RapidOCR  # heavy: only when a reel is made

    return RapidOCR(intra_op_num_threads=THREADS)


def read_labels(frame: np.ndarray) -> list[Label]:
    """The text in the frame that could be a name on a camera: small, one line.
    Finding text is quick and reading it is not, so a page of slide text is left unread."""
    reader = _reader()
    boxes, _ = reader.text_det(frame)
    if boxes is None:
        return []
    h, w = frame.shape[:2]
    spots = _corners(w, h)
    out, crops = [], []
    for box in boxes:
        x0, y0 = (int(max(0, v)) for v in np.floor(box.min(axis=0)))
        x1, y1 = (int(v) for v in np.ceil(box.max(axis=0)))
        tall = y1 - y0
        if 0.01 * h <= tall <= 0.05 * h and x1 - x0 < w / 3 and any(
                -4 <= x0 - x <= 28 and -6 <= y - y1 <= 0.04 * h for x, y in spots):
            out.append((x0, y0, x1, y1))
            crops.append(frame[y0:y1, x0:x1])
    if not crops:
        return []
    texts, _ = reader.text_rec(crops)
    return [Label(text.strip(), *box) for box, (text, score) in zip(out, texts, strict=True)
            if float(score) >= 0.5 and text.strip()]


@lru_cache(maxsize=4)
def _corners(width: int, height: int) -> tuple[tuple[float, float], ...]:
    """The bottom left corner of every camera box Zoom could draw."""
    spots = {(round(x), round(y + h)) for boxes in grids(width, height) for x, y, w, h in boxes}
    spots |= {(round(width - w), round(w * 9 / 16)) for w in range(width // 12, width // 2, 8)}  # over a shared screen
    return tuple(spots)


# ------------------------------------------------------------------ the grid


def grids(width: int, height: int):
    """Every way Zoom can lay out cameras: equal 16:9 boxes, the block centred,
    a part-full last row centred too. Yields lists of (x, y, w, h)."""
    for cols in range(1, MAX_COLS + 1):
        for rows in range(1, MAX_ROWS + 1):
            w = min(width / cols, height / rows * 16 / 9)
            h = w * 9 / 16
            if w < width / 12:
                continue
            top = (height - rows * h) / 2
            for last in range(1, cols + 1):
                boxes = []
                for r in range(rows):
                    k = last if r == rows - 1 else cols
                    left = (width - k * w) / 2
                    boxes += [(left + c * w, top + r * h, w, h) for c in range(k)]
                yield boxes


def _sits_in(label: Label, box) -> bool:
    """Is this text where Zoom writes the name: the bottom left corner of the box?"""
    x, y, w, h = box
    return -4 <= label.x0 - x <= 0.05 * w + 12 and -6 <= y + h - label.y1 <= 0.07 * h + 12


def find_tile(labels: list[Label], speaker: str, known: list[str], width: int, height: int) -> Tile | None:
    """The speaker's camera box, or None when it isn't on screen."""
    mine = [lb for lb in labels if same_name(lb.text, speaker)]
    if not mine:
        return None
    names = {i for i, lb in enumerate(labels) if any(same_name(lb.text, n) for n in known)}
    best, best_score = None, 0.0
    for boxes in grids(width, height):
        hit = [next((i for i, lb in enumerate(labels) if _sits_in(lb, b)), None) for b in boxes]
        my_box = next((b for b, i in zip(boxes, hit, strict=True) if i is not None and labels[i] in mine), None)
        if my_box is None:
            continue
        score = sum(1.0 if i in names else 0.6 if i is not None else -0.45 for i in hit)
        if score > best_score:
            best, best_score = my_box, score
    if best is None:
        # a small camera over a shared screen: 16:9, in a corner of the frame
        for lb in mine:
            for x1 in (float(width),):
                w = x1 - lb.x0 + 6
                h = w * 9 / 16
                y0 = lb.y1 + 8 - h
                if width / 12 <= w <= width / 2.5 and abs(y0) < 0.05 * height:
                    best = (lb.x0 - 4, 0.0, w, h)
    if best is None:
        return None
    x, y, w, h = (round(v) for v in best)
    x, y = max(0, x), max(0, y)
    w, h = min(w, width - x), min(h, height - y)
    name = min((lb for lb in mine if x - 8 <= lb.x0 <= x + w and y <= lb.y1 <= y + h + 12), key=lambda lb: lb.y0,
               default=None)
    cut = int(min(h, name.y0 - y - 3)) if name else int(h * 0.9)
    return Tile(x, y, w, h, max(int(h * 0.6), cut)) if w >= 100 and h >= 60 else None


def picture(frame: np.ndarray, tile: Tile) -> Tile:
    """The camera's own picture inside its box: Zoom puts black bars round a camera that is narrower
    (or wider) than the box, and enlarging the bars would only make the person small."""
    box = frame[tile.y: tile.y + tile.h, tile.x: tile.x + tile.w]
    lit = box.max(axis=2) > 24
    cols = np.flatnonzero(lit.mean(axis=0) > 0.25)
    rows = np.flatnonzero(lit[:, cols[0]: cols[-1] + 1].mean(axis=1) > 0.25) if cols.size else cols
    if cols.size < tile.w * 0.4 or rows.size < tile.h * 0.4:
        return tile  # mostly dark: a camera that is off, or a dark room; leave the box as it is
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    if x0 < 4 and x1 > tile.w - 4 and y0 < 4 and y1 > tile.h - 4:
        return tile
    return Tile(tile.x + x0, tile.y + y0, x1 - x0, y1 - y0, max(8, min(y1, tile.cut) - y0))


# ------------------------------------------------------------------ cutting out


def model_path() -> Path | None:
    for folder in (os.environ.get("REEL_MODEL_DIR", ""), *MODEL_DIRS):
        path = Path(folder) / MODEL_NAME if folder else None
        try:
            if path is not None and path.is_file() and os.access(path, os.R_OK):
                return path
        except OSError as exc:  # a folder we may not look into: say so, and look in the next one
            logger.warning("reel: cut-out model at %s can't be read: %s", path, exc)
    return None


class Cutter:
    """Cuts the person out of consecutive camera frames (it remembers the last one, so edges don't flicker)."""

    def __init__(self) -> None:
        import onnxruntime as ort

        path = model_path()
        if path is None:
            raise RuntimeError("the cut-out model is not installed")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = THREADS
        opts.inter_op_num_threads = 1
        self._net = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._mem = [np.zeros((1, 1, 1, 1), np.float32)] * 4

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """BGR camera box -> how much of each pixel is the person, 0..1, at MATTE_W wide."""
        h = max(2, round(frame.shape[0] * MATTE_W / frame.shape[1] / 2) * 2)
        small = cv2.resize(frame, (MATTE_W, h), interpolation=cv2.INTER_AREA if frame.shape[1] > MATTE_W
                           else cv2.INTER_CUBIC)
        x = small[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[None] / 255
        _, alpha, *self._mem = self._net.run(None, {
            "src": x, "r1i": self._mem[0], "r2i": self._mem[1], "r3i": self._mem[2], "r4i": self._mem[3],
            "downsample_ratio": np.array([1.0], np.float32)})
        return alpha[0, 0]


def centre(alpha: np.ndarray) -> float:
    """Where the head is across the box, 0..1 (the upper part of the person)."""
    rows = np.flatnonzero((alpha > 0.5).any(axis=1))
    if rows.size == 0:
        return 0.5
    top = rows[0]
    band = alpha[top: top + max(8, (alpha.shape[0] - top) // 2)] > 0.5
    cols = np.nonzero(band)[1]
    return float(np.median(cols) / alpha.shape[1]) if cols.size else 0.5


_LIFT = np.array([round(255 * (i / 255) ** (1 / 1.09)) for i in range(256)], np.uint8)


def on_white(box: np.ndarray, alpha: np.ndarray | None, width: int, height: int, scale: float, left: float,
             room: float = 0.0) -> np.ndarray:
    """What the reel shows: `width` x `height` pixels of the camera box enlarged by `scale`, starting `left`
    pixels into it, with everything but the person white. A touch sharper and lighter than the camera was;
    the edge is a hair tighter, so no background shows round it. `room` 0..1 lets the real room show."""
    move = np.float32([[scale, 0, -left], [0, scale, height - box.shape[0] * scale]])
    soft = cv2.GaussianBlur(box, (0, 0), 1.2)
    box = cv2.LUT(cv2.addWeighted(box, 1.4, soft, -0.4, 0), _LIFT)
    big = cv2.warpAffine(box, move, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(255, 255, 255))
    if alpha is None:
        return big
    k = alpha.shape[1] / box.shape[1]  # the cut-out is smaller than the box
    a = cv2.warpAffine(np.clip((cv2.erode(alpha, np.ones((2, 2), np.uint8)) - 0.12) / 0.8, 0, 1),
                       np.float32([[scale / k, 0, -left], [0, scale / k, height - alpha.shape[0] * scale / k]]),
                       (width, height), flags=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(a, (0, 0), 1.1)
    if room > 0:
        a = np.maximum(a, np.float32(room))
    return cv2.blendLinear(big, np.full_like(big, 255), a, 1 - a)
