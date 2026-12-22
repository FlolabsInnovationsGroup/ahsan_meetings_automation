"""Where a cut can be made without splitting a word.

The times in a transcript are estimates (a caption's sentence starts and ends some
tenths of a second away from the voice), so a cut made exactly there clips a first or
last word, or leaves a syllable of a removed line in. `Quiet` knows how loud the
recording is, window by window (slice/silence.py measures it), and moves a cut to the
quietest spot close by: the pause between two words or two people.

A kept part starts `lead_in_s` before the voice and ends as long after it, so that a
soft first sound or the tail of a word stays whole. Where nothing near is quieter than
the rest (one steady noise), the cut stays where it was.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

SILENT_DB = -80.0  # nobody hears a difference below this
SAME_PAUSE_DB = 6.0  # a window this little louder than the quietest one is the same pause
FLAT_DB = 3.0  # less difference than this in the whole search: there is nothing to choose
FAR_DB_PER_S = 10.0  # of two spots about as quiet the nearer one wins
_EPS = 1e-6


@dataclass
class Quiet:
    levels: np.ndarray  # dBFS of each window
    search_s: float = 0.4  # how far a cut may move, each way
    lead_in_s: float = 0.12
    step_s: float = 0.05  # from the start of one window to the start of the next
    window_s: float = 0.05
    start_s: float = 0.0  # where the first window starts

    def within(self, search_s: float) -> Quiet:
        return replace(self, search_s=search_s)

    def level(self, start: float, end: float) -> float | None:
        """The middle level of [start, end], None outside the recording."""
        first = max(0, math.floor((start - self.start_s) / self.step_s + _EPS))
        found = self.levels[first: max(first + 1, math.ceil((end - self.start_s) / self.step_s - _EPS))]
        return float(np.median(found)) if len(found) else None

    def start(self, t: float, lo: float = -math.inf, hi: float = math.inf) -> float:
        """Where a kept part that is to start at `t` starts best, inside [lo, hi]."""
        pause = self._pause(t, lo, hi)
        if pause is None:
            return t
        begins, ends, middle, _, voice_after = pause
        if ends - begins < self.lead_in_s:
            return middle
        return ends - self.lead_in_s if voice_after else min(max(t, begins), ends - self.lead_in_s)

    def end(self, t: float, lo: float = -math.inf, hi: float = math.inf) -> float:
        """The same for the end of a kept part."""
        pause = self._pause(t, lo, hi)
        if pause is None:
            return t
        begins, ends, middle, voice_before, _ = pause
        if ends - begins < self.lead_in_s:
            return middle
        return begins + self.lead_in_s if voice_before else max(min(t, ends), begins + self.lead_in_s)

    def spot(self, t: float, lo: float = -math.inf, hi: float = math.inf) -> float:
        """The middle of the quietest window near `t`."""
        pause = self._pause(t, lo, hi)
        return t if pause is None else pause[2]

    def _pause(self, t: float, lo: float, hi: float) -> tuple[float, float, float, bool, bool] | None:
        """(start, end, the middle of its quietest window, is there a voice before it, and
        after it) of the pause a cut near `t` belongs in. None: leave the cut alone."""
        lo, hi = max(lo, t - self.search_s, self.start_s), min(hi, t + self.search_s)
        first = max(0, math.ceil((lo - self.start_s) / self.step_s - _EPS))
        last = min(len(self.levels) - 1, math.floor((hi - self.window_s - self.start_s) / self.step_s + _EPS))
        if self.search_s <= 0 or last < first:
            return None
        near = np.maximum(self.levels[first: last + 1].astype(np.float64), SILENT_DB)
        if float(near.max() - near.min()) < FLAT_DB:
            return None
        middles = self.start_s + (first + np.arange(len(near))) * self.step_s + self.window_s / 2
        k = int(np.argmin(near + FAR_DB_PER_S * np.abs(middles - t)))
        a = b = k
        while a > 0 and near[a - 1] <= near[k] + SAME_PAUSE_DB:
            a -= 1
        while b < len(near) - 1 and near[b + 1] <= near[k] + SAME_PAUSE_DB:
            b += 1
        return (float(middles[a] - self.window_s / 2), float(middles[b] + self.window_s / 2), float(middles[k]),
                a > 0, b < len(near) - 1)
