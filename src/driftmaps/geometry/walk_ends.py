"""Where the bars of a painted crosswalk end: right before the curb. Under a tree the laser scan
has hardly any ground and the photo no edge, but the white bars are seen through its branches.

An end is sure where pale ground follows the last bar. Under a tree it is dark there: then two
crosswalks that end at one corner have to agree (`short_of`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

CELL_M = 0.1
DEEP_M = 1.1  # this far to both sides of the crosswalk's middle line
BESIDE_M = 3.0  # looked at past the street's own width
PERIOD_M = 1.7  # no longer from one bar to the next
BARS_LEAST_M = 4.0
PALE_BEYOND = 0.25  # of what the bars stand out by: the sidewalk behind the curb does too


def of_arm(arm, look: Callable[[np.ndarray], np.ndarray]) -> list[tuple[float, float, bool]]:
    """The ends of the crosswalk on an `intersections.Arm`, if its bars are seen: x, z, and whether
    it is sure."""
    if arm.photo in ("none", "map") or arm.crosswalk != "ladder" or arm.crosswalk_t is None:
        return []
    side = np.array([-arm.axis[1], arm.axis[0]])
    a = np.arange(arm.span[0] - BESIDE_M, arm.span[1] + BESIDE_M, CELL_M)
    lean, at = arm.lean
    deep = np.arange(-DEEP_M, DEEP_M + 0.5 * CELL_M, CELL_M)
    middle = arm.origin + side * a[:, None] + arm.axis * (arm.crosswalk_t
                                                          + lean * (a - at))[:, None]  # fmt: skip
    px = np.asarray(look((middle[None] + arm.axis * deep[:, None, None]).reshape(-1, 2)), float)
    lum = px[:, :3].mean(axis=1).reshape(len(deep), len(a))
    if np.isfinite(lum).mean() < 0.95:
        return []
    ends = bar_ends(np.nanmedian(lum, axis=0))
    return [(*middle[k].tolist(), sure) for k, sure in ends]


def bar_ends(v: np.ndarray) -> list[tuple[int, bool]]:
    """The first and the last column of the bars in the brightness `v` along a crosswalk (every
    `CELL_M`), and whether the sidewalk is seen behind them; none where there are no bars."""
    n = int(PERIOD_M / CELL_M) | 1
    v = uniform_filter1d(np.nan_to_num(v), 2)
    low, high = minimum_filter1d(v, n), maximum_filter1d(v, n)
    mid = slice(len(v) // 4, 3 * len(v) // 4)
    stands = float(np.median((high - low)[mid]))  # the bars over the asphalt between them
    asphalt = float(np.median(low[mid]))
    if stands < 0.08 * max(asphalt, 1.0):
        return []
    bar = (v - low > 0.5 * stands) & (v > asphalt + 0.5 * stands)
    k = np.flatnonzero(bar)
    # (the run through the middle: a pale wall far beside it is no bar)
    runs = np.split(k, np.flatnonzero(np.diff(k) > n) + 1)
    run = max(runs, key=len, default=k)
    if len(run) < 2 or (run[-1] - run[0]) * CELL_M < BARS_LEAST_M:
        return []
    out = []
    for end, way in ((run[0], -1), (run[-1], 1)):
        beyond = end + way * np.arange(4, 15)
        beyond = beyond[(beyond >= 0) & (beyond < len(v))]
        pale = len(beyond) > 8 and np.median(v[beyond]) > asphalt + PALE_BEYOND * stands
        out.append((int(end), bool(pale)))
    return out


def of(arms: Sequence, look) -> np.ndarray:
    """(K, 3) the ends at the `arms`: x, z and 1 where it is sure."""
    got = [e for arm in arms for e in of_arm(arm, look)]
    return np.array(got, float).reshape(-1, 3)


SHORT_M = 1.5  # an edge this far behind the last bar is not the curb
GAP_M = 0.4  # from the last bar to the asphalt's end
TOUCH_M, APART_M = 0.6, 12.0  # an end is this near a point's normal; two at one corner
EASE_M = 4.0  # as far beside an end nothing behind it counts


def short_of(ends: np.ndarray, p: np.ndarray, normal: np.ndarray, want: np.ndarray, step_m: float,
             reach_m: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """For the closed outline `p` (N, 2), outward `normal`, every `step_m`, with its edge found
    `want` metres out: (where the crosswalks' `ends` say that it is, NaN where they say nothing;
    which points beside those read something behind it)."""
    n = len(p)
    at, none = np.full(n, np.nan), np.zeros(n, bool)
    found = []
    for x, z, sure in np.asarray(ends, float).reshape(-1, 3):
        d = np.array([x, z]) - p
        out = (d * normal).sum(axis=1)
        across = np.abs(d[:, 0] * normal[:, 1] - d[:, 1] * normal[:, 0])
        ok = (across < TOUCH_M) & (out < TOUCH_M) & (out > -reach_m)
        if ok.any():
            j = int(np.argmin(np.where(ok, np.abs(out), np.inf)))
            if want[j] - (out[j] + GAP_M) > SHORT_M:
                found.append((j, float(out[j]) + GAP_M, bool(sure)))
    near = lambda a, b: min((a - b) % n, (b - a) % n) * step_m  # noqa: E731
    kept = [f for f in found if f[2] or any(g is not f and near(f[0], g[0]) < APART_M
                                            for g in found)]  # fmt: skip
    k = np.arange(n)
    for j, out, _ in kept:
        gap = np.minimum((k - j) % n, (j - k) % n) * step_m
        at[gap <= TOUCH_M] = out
        none |= (gap < EASE_M) & (want > out + 0.5 * SHORT_M)
    for a, one, _ in kept:  # all along between two ends at one corner
        for b, two, _ in kept:
            if a != b and ((b - a) % n) * step_m < APART_M:
                span = (k - a) % n
                here = span <= (b - a) % n
                line = one + (two - one) * span / max((b - a) % n, 1)
                none |= here & (want > line + 0.5 * SHORT_M)
    return at, none & np.isnan(at)
