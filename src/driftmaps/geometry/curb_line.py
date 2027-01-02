"""Curbs as they are laid: straights and arcs, one after the other.

What the laser scan and the photo show of a curb is noisy, point by point. A real one is set out
with a string and a radius: along it the curvature stays the same for long and changes in few
places. The curve found here does that and lies as near as it can to what was seen."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import binary_dilation, binary_opening, gaussian_filter1d, median_filter
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

STIFF = 0.8  # what one change of the curvature by 1/m costs, against (metres off)^2 * metres
STIFF_STREET = 4.0  # ... along a street, whose edges hardly bend
SHARP = 8.0  # and more, for a sudden one: a corner has a radius
ROUNDS, LEAST, NOISE_M = 25, 1e-3, 0.12
PULL, OFF_M, OFF_LONG_M = 1.6, 0.35, 2.5
SOFT_LONG_M = 7.0  # ... and for so long where it is no curb, but where the grass begins
STREET_STEP_M = 1.0
END_HOLD = 1e4
UNSEEN = 0.02  # what the map says of a street nobody has seen, against what was seen
UNSEEN_BETWEEN = 0.0005  # ... and between two places where it was seen
FITS_M, FITS_LEAST = 0.5, 0.2  # an edge this near where it should be; of a street with both
FITS_LONG_M = 25.0
FITS_ROUNDS = 8  # (from where both are seen it goes on a piece further each time)
WIDTH_SLOPE = 1.5  # what a metre of change of the width costs, against (metres off)^2 * metres
WIDTH_BEND = 0.5
WIDTH_LEAST = 1e-3
BAND = 3
BEND_M, BEND_RADIUS_M = 12.0, 50.0  # a street's tight bend, which is wider than the street
BEND_LEAST_M, BEND_SMOOTH_M = 6.0, 3.0
BEND_MORE_M, BEND_MORE_LEAST_M = 4.0, 0.35


def _third(n: int, closed: bool) -> csc_matrix:
    """(M, N): third differences of N points; row k belongs between points k and k + 1."""
    rows = np.arange(n) if closed else np.arange(n - 3)
    shift = -1 if closed else 0
    return sum(
        csc_matrix((np.full(len(rows), c), (rows, (rows + k + shift) % n)), shape=(len(rows), n))
        for k, c in enumerate((-1.0, 3.0, -3.0, 1.0))
    )


def as_laid(
    want: np.ndarray, weight: np.ndarray, line: np.ndarray, normal: np.ndarray, step: float, *,
    home: np.ndarray | None = None, hold: np.ndarray | None = None, stiff: float = STIFF,
    closed: bool = True, pulls: int = 0,
) -> np.ndarray:  # fmt: skip
    """The moves (N,) of the points of a `line` (N, 2), `step` metres apart, along its
    `normal`s that bring it to `want` (NaN: nothing seen; `weight` 0-1) as a curb is laid.
    `home`, `hold` (N,): where it belongs without a reason to move, and how strongly.
    `pulls`: so many more rounds in which it is drawn to where it misses what was seen."""
    n = len(want)
    if n < 8:
        return np.zeros(n)
    have = np.isfinite(want)
    y, w = np.where(have, want, 0.0), np.where(have, weight, 0.0) * step
    home = np.zeros(n) if home is None else home
    hold = np.full(n, 1e-3 if hold is None else 0.0) if hold is None else hold * step
    d3 = _third(n, closed) / step**2  # (the change of the curvature, 1/m)
    first = -1 if closed else 0
    rows = np.arange(d3.shape[0])
    move, few, trust = np.zeros(n), np.full(d3.shape[0], 1.0), np.ones(n)
    for k in range(ROUNDS + pulls):
        q = line + normal * move[:, None]
        t = q[(rows + first + 3) % n] - q[(rows + first) % n]
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        a = diags(t[:, 1]) @ d3 @ diags(normal[:, 0]) - diags(t[:, 0]) @ d3 @ diags(normal[:, 1])
        b = t[:, 1] * (d3 @ line[:, 0]) - t[:, 0] * (d3 @ line[:, 1])
        bend = stiff * a.T @ diags(few)
        main = (diags(w * trust + hold + 1e-9) + bend @ a).tocsc()
        side = w * trust * y + hold * home - bend @ b
        if closed:
            move = spsolve(main, side)
        else:
            band = np.zeros((BAND + 1, n))
            for d in range(BAND + 1):
                band[BAND - d, d:] = main.diagonal(d)
            move = solveh_banded(band, side)
        few = 1.0 / np.maximum(np.abs(a @ move + b), LEAST) + SHARP
        trust = 1.0 / np.maximum(np.abs(move - y) / NOISE_M, 1.0)
        if k >= ROUNDS - 1:  # what is off for metres on end is the curb, not noise
            off = np.abs(move - y)
            far = _long(off * (w > 0.5 * step), step, closed)
            far |= _long(off * (w > 0.4 * step), step, closed, SOFT_LONG_M)
            w = w * np.where(far, PULL, 1.0)
    return move


def _long(off: np.ndarray, step: float, closed: bool, long_m: float = OFF_LONG_M) -> np.ndarray:
    """(N,) where the line stays further than `OFF_M` from what was seen for `long_m`."""
    size = max(int(long_m / step), 2)
    return binary_opening(np.concatenate([off] * 3 if closed else [off]) > OFF_M, np.ones(size))[
        len(off) * closed : len(off) * (1 + closed)]  # fmt: skip


def steady_width(seen: np.ndarray, weight: np.ndarray, step: float) -> np.ndarray:
    """The width (N,) of a street from what was `seen` of it every `step` metres: the same for
    long, and where the street does get wider or narrower one straight taper from the one width
    to the other. A short pinch or bulge is the reading's, not the street's."""
    n = len(seen)
    if n < 4:
        return np.full(n, float(np.average(seen, weights=weight + 1e-9)))
    out = np.full(n, float(np.median(seen[weight >= np.quantile(weight, 0.5)])))
    w = weight * step
    trust, slope, bend = np.ones(n), np.ones(n - 1), np.ones(n - 2)
    for _ in range(3 * ROUNDS):
        band = np.zeros((3, n))
        g = WIDTH_SLOPE * slope / step**2 * step
        band[2, :-1] += g
        band[2, 1:] += g
        band[1, 1:] -= g
        h = WIDTH_BEND * bend / step**2
        for k, c in ((0, 1.0), (1, 4.0), (2, 1.0)):
            band[2, k : n - 2 + k] += c * h
        band[1, 1:-1] -= 2.0 * h
        band[1, 2:] -= 2.0 * h
        band[0, 2:] += h
        band[2] += w * trust + 1e-9
        out = solveh_banded(band, w * trust * seen)
        d = np.diff(out) / step
        slope = 1.0 / np.maximum(np.abs(d), WIDTH_LEAST)
        bend = 1.0 / np.maximum(np.abs(np.diff(d)), WIDTH_LEAST)
        trust = 1.0 / np.maximum(np.abs(out - seen) / NOISE_M, 1.0)
    return out


def wider_in_bends(
    width: np.ndarray, seen: np.ndarray, sure: np.ndarray, turned: np.ndarray, step: float
) -> np.ndarray:
    """The steady `width` (N,) of a street, and in its tight bends as much more as both curbs
    were `seen` (N,) apart there (`sure`: 1 where they were). `turned` (N,): its direction."""
    n, k = len(width), int(BEND_M / step)
    if n < 2 * k:
        return width
    turned = np.unwrap(turned)
    i = np.arange(n)
    a, b = np.maximum(i - k // 2, 0), np.minimum(i + k // 2, n - 1)
    bend = np.abs(turned[b] - turned[a]) / np.maximum((b - a) * step, step) > 1.0 / BEND_RADIUS_M
    if not bend.any():
        return width
    out = width.copy()
    near = binary_dilation(bend, iterations=k // 2)
    edge = np.flatnonzero(np.diff(np.r_[0, near.astype(int), 0]))
    for a, b in edge.reshape(-1, 2):
        know = np.flatnonzero(sure[a:b] >= 1.0)
        if len(know) * step < BEND_LEAST_M:
            continue
        more = median_filter((seen - width)[a:b][know], int(BEND_LEAST_M / step) | 1,
                             mode="nearest")  # fmt: skip
        full = np.zeros(n)
        full[a:b] = np.interp(np.arange(b - a), know, np.clip(more, 0.0, BEND_MORE_M))
        full = gaussian_filter1d(np.where(near, full, 0.0), BEND_SMOOTH_M / step)
        if full.max() > BEND_MORE_LEAST_M:
            out += full
    return out


def middle_of(
    xz: np.ndarray, left: np.ndarray, s: np.ndarray, width: np.ndarray,
    edge_left: np.ndarray, edge_right: np.ndarray, fixed: np.ndarray,
    ends: tuple[bool, bool] = (True, True),
) -> np.ndarray:  # fmt: skip
    """How far the middle line `xz` (N, 2) of a street has to move to the left at its stations
    `s` so that a street of `width` (N,) lies between its edges as seen (distances to the left
    and to the right, NaN: not seen; one of them is enough), as a smooth line. Where `fixed` it
    stays, and at those of its `ends` that are to; past the others the street goes straight on."""
    total = float(s[-1] - s[0])
    n = int(round(total / STREET_STEP_M)) + 1
    if n < 12:
        return np.zeros(len(s))
    by_left, by_right = edge_left - 0.5 * width, 0.5 * width - edge_right
    r = np.linspace(s[0], s[-1], n)
    p, lf = (np.stack([np.interp(r, s, v[:, k]) for k in (0, 1)], axis=1) for v in (xz, left))
    lf /= np.maximum(np.hypot(*lf.T), 1e-9)[:, None]
    stay = np.interp(r, s, np.asarray(fixed, float)) > 0.0
    stay[:2] |= ends[0]
    stay[-2:] |= ends[1]

    def lay(want: np.ndarray) -> np.ndarray:
        know = np.isfinite(want)
        seen = np.interp(r, s, know.astype(float)) > 0.99
        to = np.interp(r, s, np.where(know, want, 0.0))
        first, last = np.flatnonzero(seen)[[0, -1]] if seen.any() else (n, 0)
        gap = ((np.arange(n) > first) | (not ends[0])) & ((np.arange(n) < last) | (not ends[1]))
        weight = np.where(seen, 1.0, np.where(gap, UNSEEN_BETWEEN, UNSEEN))
        return np.interp(s, r, as_laid(to, weight, p, lf, total / (n - 1),
                                       hold=END_HOLD * stay, stiff=STIFF_STREET,
                                       closed=False))  # fmt: skip

    with np.errstate(invalid="ignore"):
        fits = np.abs(by_left - by_right) < 2.0 * FITS_M
    want = np.where(fits, 0.5 * (by_left + by_right), np.nan)
    if fits.mean() < FITS_LEAST:  # a street with one side in sight
        want = np.where(np.isfinite(by_left), by_left, by_right)
        both = np.isfinite(by_left) & np.isfinite(by_right)
        return lay(np.where(both, 0.5 * (by_left + by_right), want))
    # Where the edges are wider or narrower apart than the street is, or only one is seen, that
    # may be the curve of a corner: the one counts that goes on from where both fit.
    long = np.ones(max(int(FITS_LONG_M * (len(s) - 1) / total), 1))
    alone = [np.zeros(len(s), bool) for _ in range(2)]  # where only this side is known
    for k in range(FITS_ROUNDS):
        near, before = lay(want), np.isfinite(want).sum()
        for by, mine in zip((by_left, by_right), alone, strict=True):
            with np.errstate(invalid="ignore"):
                more = np.isnan(want) & (np.abs(by - near) < FITS_M)
            if k:  # (only long pieces: step by step it would follow a corner's curve as well)
                more &= binary_opening(more | mine, long)
            mine |= more
            want = np.where(more, by, want)
        if np.isfinite(want).sum() == before:
            return near
    return lay(want)
