"""The inside corner of a street that turns at an intersection.

A route that turns left or right at an intersection has a centreline that bends within a few
metres, much tighter than the road is wide. Holding the inside edge to the bend's radius
(`road.road_columns`) makes the curb bulge out into the intersection; what is built there is a
corner: both edges run on until they meet, and a curb radius rounds them off. Every column
(asphalt edge, gutter, curb, boulevard, sidewalk) turns about the same point, so they never
cross.
"""

from __future__ import annotations

import numpy as np

CORNER_RADIUS_M = 6.0  # curb radius where two streets meet (the asphalt's edge)
OVER_M = 1.0  # the bend's radius holds the edge back by more than this: a corner
TURN_MIN = np.radians(50.0)
TURN_MAX = np.radians(135.0)
BESIDE = 6  # stations from the bend where the street is straight again
REACH = 40  # stations either way in which the two edges must meet


def round_corners(
    raw: np.ndarray, full: np.ndarray, off: np.ndarray, held: np.ndarray, half: np.ndarray
) -> np.ndarray:
    """`raw` (N, 3), one column held to the bend's radius (offsets `held`), with the inside of
    each street corner taken from `full`, the same column at its own offset `off`."""
    over = np.abs(off) - np.abs(held)
    if over.max(initial=0.0) <= OVER_M:
        return raw
    out = raw.copy()
    tight = np.flatnonzero(over > OVER_M)
    for run in np.split(tight, np.flatnonzero(np.diff(tight) > 5) + 1):
        _corner(out, full, off, half, int(run[0]), int(run[-1]))
    return out


def _corner(out, full, off, half, a: int, b: int) -> None:
    lo, hi = max(a - REACH, 0), min(b + REACH, len(full) - 1)
    hit = _crossing(full[lo : hi + 1, [0, 2]])
    if hit is not None:
        i, j, u, v = hit
        i, j = lo + i, lo + j  # the edges meet between stations i, i + 1 and j, j + 1
        p = 0.5 * (full[i] * (1 - u) + full[i + 1] * u + full[j] * (1 - v) + full[j + 1] * v)
        d0, d1 = _heading(full, p, i, -1), _heading(full, p, j + 1, 1)
    else:  # a bend just wide enough for this column: where its two straights would meet
        i, j = max(a - BESIDE, lo + 6), min(b + BESIDE, hi - 6)
        if i >= j:
            return
        d0, d1 = _heading(full, full[i], i, -1), _heading(full, full[j], j, 1)
        den = d0[0] * d1[1] - d0[1] * d1[0]
        if abs(den) < 0.3:
            return
        w = (full[j] - full[i])[[0, 2]]
        far = (w[0] * d1[1] - w[1] * d1[0]) / den
        p = 0.5 * (full[i] + full[j])
        p[[0, 2]] = full[i, [0, 2]] + far * d0
        near = np.hypot(*(full[i : j + 1] - p)[:, [0, 2]].T)
        i = j = i + int(np.argmin(near))
    turn = float(np.arccos(np.clip(d0 @ d1, -1.0, 1.0)))
    if not TURN_MIN <= turn <= TURN_MAX:
        return
    rho = float(np.mean(half[[i, j + 1]])) + CORNER_RADIUS_M - float(np.mean(np.abs(off[[i, j]])))
    reach = max(rho, 0.0) * np.tan(turn / 2)
    while i > lo and np.hypot(*(full[i] - p)[[0, 2]]) < reach:
        i -= 1
    j += hit is not None
    while j < hi and np.hypot(*(full[j] - p)[[0, 2]]) < reach:
        j += 1
    out[lo : i + 1], out[j : hi + 1] = _own(out, full, lo, i, a), _own(out, full, j, hi, b)
    if i == j:
        return
    t = np.linspace(0.0, 1.0, j - i + 1)[:, None]
    if rho <= 0.0:
        out[i + 1 : j] = p
        return
    k = 4 / 3 * np.tan(turn / 4) / np.tan(turn / 2)  # a circle's arc as a Bezier curve
    c0, c1 = full[i] + k * (p - full[i]), full[j] + k * (p - full[j])
    arc = (1 - t) ** 3 * full[i] + 3 * (1 - t) ** 2 * t * c0 + 3 * (1 - t) * t**2 * c1
    out[i : j + 1] = arc + t**3 * full[j]


def _own(out, full, a: int, b: int, bend: int) -> np.ndarray:
    """Stations a..b: at their own offset beside this bend, unchanged further away."""
    near = np.abs(np.arange(a, b + 1) - bend) <= REACH
    return np.where(near[:, None], full[a : b + 1], out[a : b + 1])


def _heading(full: np.ndarray, p: np.ndarray, i: int, step: int) -> np.ndarray:
    """Direction of travel (x, z) along the edge some metres before / after the corner `p`."""
    k = int(np.clip(i + 6 * step, 0, len(full) - 1))
    d = (full[k] - p)[[0, 2]] * step
    return d / max(float(np.hypot(*d)), 1e-9)


def _crossing(xz: np.ndarray) -> tuple[int, int, float, float] | None:
    """The widest loop of a polyline (N, 2): segments i < j that cross, and where (0..1)."""
    p, d = xz[:-1], np.diff(xz, axis=0)
    r = p[None, :, :] - p[:, None, :]
    den = d[:, None, 0] * d[None, :, 1] - d[:, None, 1] * d[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (r[..., 0] * d[None, :, 1] - r[..., 1] * d[None, :, 0]) / den
        v = (r[..., 0] * d[:, None, 1] - r[..., 1] * d[:, None, 0]) / den
    ok = (np.abs(den) > 1e-12) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    i, j = np.nonzero(np.triu(ok, 2))
    if not len(i):
        return None
    k = int(np.argmax(j - i))
    return int(i[k]), int(j[k]), float(u[i[k], j[k]]), float(v[i[k], j[k]])
