"""The yellow centre line of a small street.

Most residential streets have none, but many have one where they meet a bigger road or run round
a bend. Painted, it shines in the laser's light and is yellow in the photo; a crack or a seam is
neither, a patch's edge is no narrow line. Both have to show it, for `LONG_M` and more."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter1d, uniform_filter1d

from driftmaps.geometry.photo_road import _shift, _viterbi

ROW_M, COL_M = 0.5, 0.1
ACROSS = np.arange(-30, 31) * COL_M
WIDE_M = 2.4  # the line lies this near the street's middle
BRIGHT, YELLOW = 0.07, 0.016  # how far it stands out from the asphalt on both its sides
BOTH = 1.0  # ... and how much of that light and colour together, on average
SMOOTH_M, LONG_M, GAP_M = 4.0, 8.0, 20.0  # (a line between two pieces of it goes on)


def _stands_out(a: np.ndarray) -> np.ndarray:
    """(N, M) how far a stripe of 0.3 m is above the higher of the ground 0.6 m to both sides."""
    a = uniform_filter1d(a, 3, axis=1, mode="nearest")
    k = int(round(0.6 / COL_M))
    return a - np.maximum(_shift(a, k), _shift(a, -k))


def centre_line(light: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`light` (N, M), `rgb` (N, M, 3; 0-255) every `ROW_M` along the street and every `COL_M`
    across it, from right to left, M odd, NaN where nothing is known. The line's offset (N,)
    from the middle, + to the left, and where it is painted (N,)."""
    n, m = light.shape
    off = (np.arange(m) - m // 2) * COL_M
    known = np.isfinite(light)
    if n * ROW_M < LONG_M or known.mean() < 0.5:
        return np.zeros(n), np.zeros(n, bool)
    f = np.nan_to_num(rgb) / 255.0
    base = max(float(np.nanmedian(light)), 1e-3)
    bright = _stands_out(np.where(known, light, base) / base)
    yellow = _stands_out(0.5 * (f[..., 0] + f[..., 1]) - f[..., 2])
    along = int(SMOOTH_M / ROW_M)
    bright, yellow = (uniform_filter1d(v, along, axis=0, mode="nearest") for v in (bright, yellow))
    score = np.clip(bright / BRIGHT, -0.5, 2.0) + np.clip(yellow / YELLOW, -0.5, 2.0)
    score[:, np.abs(off) > WIDE_M] = -2.0
    path = _viterbi(-score, 1, 0.3)
    at = np.arange(n), path
    there = (bright[at] > 0.6 * BRIGHT) & (yellow[at] > 0.6 * YELLOW) & (score[at] > 2 * BOTH)
    gap, long = (np.ones(int(v / ROW_M), bool) for v in (GAP_M, LONG_M))
    there = binary_opening(there, long)
    there = binary_closing(np.pad(there, len(gap)), gap)[len(gap) : -len(gap)]
    return gaussian_filter1d(off[path], 3.0 / ROW_M, mode="nearest"), there
