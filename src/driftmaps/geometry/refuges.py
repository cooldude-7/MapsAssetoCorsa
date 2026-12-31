"""The small islands in the middle of a street: a refuge at a crossing, a short concrete median.

OSM only says that a street is split for a few dozen metres (`geo.splits` closes such splits); the
aerial photo shows what stands there. Along the middle line each cross section is read for a strip
that is no asphalt: paler (concrete) or green, `WIDE_M` wide, with asphalt on both sides. A yellow
line or hatching is paint, not an island. Where the strip goes on for at least `SEEN_M` it is
one island of an even width, with round ends. Without a photo there is an island only where the
halves were drawn so far apart (`APART_M`) that one fits between two lanes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely
from scipy.ndimage import binary_closing, label, median_filter, uniform_filter1d

__all__ = ["islands_of", "read_island"]

STEP_M = 0.5
COL_M = 0.1
REACH_M = 5.0  # the cross section, each side
SIDE_M = 2.4  # the island's middle is this near the street's
WIDE_M = (0.8, 3.6)  # ... at one cross section
BUILT_M = (1.3, 3.0)  # ... on the whole: less is the pavement between two yellow lines
PALER = 1.14  # than the asphalt beside it
GREEN = 0.04  # (summer or spring grass and shrubs)
YELLOW = 0.12  # warmer than the asphalt by this much: paint
LEAST_M = 5.0
SEEN_M = 7.5  # ... in the photo, whose smoothing draws a car out to 7 m
GAP_M = 4.0  # a shadow or a crossing path across an island
APART_M = 6.8
LANES_M = 5.0  # what two lanes' middles are apart without an island, at least


def read_island(rgbn: np.ndarray) -> list[tuple[int, int, float, float]]:
    """(first, last station, middle, width) of the islands in a street's cross sections
    `rgbn` (N, M, 3 or 4), `STEP_M` x `COL_M`, the street's middle in the middle column."""
    px = np.asarray(rgbn, float)
    n, m = px.shape[:2]
    off = (np.arange(m) - 0.5 * (m - 1)) * COL_M
    lum = px[..., :3].mean(axis=2)
    warm = (px[..., 0] - px[..., 2]) / np.maximum(lum, 1.0)
    green = (px[..., 1] - np.maximum(px[..., 0], px[..., 2])) / np.maximum(lum, 1.0)
    lum, warm, green = (uniform_filter1d(uniform_filter1d(a, 7, axis=0), 3, axis=1)
                        for a in (lum, warm, green))  # fmt: skip
    beside = np.abs(off) > 2.2
    road = np.nanmedian(np.where(beside, lum, np.nan), axis=1)
    road = median_filter(road, min(41, n | 1), mode="nearest")[:, None]
    tint = np.nanmedian(np.where(beside, warm, np.nan), axis=1)
    tint = median_filter(tint, min(41, n | 1), mode="nearest")[:, None]
    solid = (lum > PALER * road) & (warm < tint + YELLOW) | (green > GREEN)
    mid, wide = np.full(n, np.nan), np.zeros(n)
    for i in range(n):
        runs, k = label(solid[i])
        for j in range(1, k + 1):
            c = np.flatnonzero(runs == j)
            w, at = len(c) * COL_M, float(off[c].mean())
            if WIDE_M[0] <= w <= WIDE_M[1] and abs(at) <= SIDE_M and w > wide[i]:
                mid[i], wide[i] = at, w
    seen = median_filter((wide > 0).astype(np.uint8), 9, mode="nearest") > 0
    k = int(GAP_M / STEP_M)
    seen = binary_closing(np.pad(seen, k), np.ones(k + 1))[k:-k]
    out = []
    runs, k = label(seen)
    for j in range(1, k + 1):
        c = np.flatnonzero(runs == j)
        real = c[wide[c] > 0]
        if len(c) * STEP_M < SEEN_M or len(real) < 0.7 * len(c):
            continue
        at = float(np.median(mid[real]))
        if np.mean(np.abs(mid[real] - at) < 0.7) < 0.75:  # (a car, a shadow's edge)
            continue
        if np.median(wide[real]) >= BUILT_M[0]:
            out.append((int(c[0]), int(c[-1]), at, float(np.median(wide[real]))))
    return out


def islands_of(splits: Sequence, projection, ground=None) -> list[shapely.Polygon]:
    """The islands (AC XZ) that stand where the `splits` (`splits.ClosedSplit`) were."""
    out = []
    for sp in splits:
        xy = np.asarray(projection.to_xy(sp.lonlat))
        line = shapely.LineString(xy * [1.0, -1.0])
        if line.length < LEAST_M:
            continue
        s = np.arange(0.0, line.length, STEP_M)
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
        left = np.stack([t[:, 1], -t[:, 0]], axis=1)
        px = None
        if ground is not None:
            off = np.arange(-REACH_M, REACH_M + 0.5 * COL_M, COL_M)
            at = p[:, None, :] + off[None, :, None] * left[:, None, :]
            px = ground.sample_at(at.reshape(-1, 2), 0.15).reshape(len(s), len(off), -1)
        if px is not None and np.isfinite(px[..., :3]).all(axis=2).mean() > 0.95:
            found = read_island(np.nan_to_num(px))
        else:
            far = np.interp(s, np.linspace(0.0, line.length, len(sp.apart)), sp.apart)
            k = np.flatnonzero(far >= APART_M)
            found = []
            if len(k) * STEP_M >= LEAST_M:
                found = [(int(k[0]), int(k[-1]), 0.0, float(np.median(far[k])) - LANES_M)]
        for a, b, at, wide in found:
            wide = float(np.clip(wide, *BUILT_M))
            trim = int(round(0.5 * wide / STEP_M))
            q = (p + at * left)[a + trim : b - trim + 1]
            if len(q) >= 2:
                out.append(shapely.LineString(q).simplify(0.05).buffer(0.5 * wide, quad_segs=4))
    return out
