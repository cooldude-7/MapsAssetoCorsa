"""Fences, garden walls and hedges measured in the lidar point cloud.

The 2023 GTA survey leaves everything that is not ground, building or water in class 1. Seen from
above, a fence is the one thing there that is thin (points within `band_m` of one line), long, and
of the same height all along: 0.9 to 2.8 m. A hedge is as straight but thicker; cars, bushes and
branches fail one of the three.

1. Every point 0.5 to 3 m above the ground looks for the direction in which most of its neighbours
   of about its own height within `reach_m` lie (a histogram of the bearings), then counts them on
   and beside that line. A rail or the top of a board returns about one point per metre, all at
   one height: no branch does that.
2. Points on such lines that continue each other are chained, and every chain becomes a polyline
   through its points' middles.
3. The top is a high percentile of the highest points per 2 m; chains that are too short, too
   sparse, too thick or of uneven height are dropped.

Heights are metres above the lidar ground; positions AC XZ.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["FenceLine", "FenceScan", "find_fences"]


@dataclass(frozen=True)
class FenceScan:
    """The limits of `find_fences` (metres); checked against street photos of Halton."""

    min_h: float = 0.5
    max_h: float = 3.0
    reach_m: float = 9.0
    level_m: float = 0.3  # neighbours this much higher or lower count
    band_m: float = 0.3
    # Points beside the line count against it. One side may be full (a hedge or a row of trees
    # behind the fence), not both.
    beside_m: float = 1.0
    least_on: int = 8
    beside_share: tuple[float, float] = (0.35, 1.5)  # emptier side, both; of those on the line
    crowd: int = 14  # more neighbours than this within 1 m at its height: the inside of a bush
    bins: int = 72
    cover_m: float = 4.0  # metres of the line with points on them, both ways together
    min_len_m: float = 6.0
    join_m: float = 4.5
    top_h: tuple[float, float] = (0.95, 2.6)
    over_share: float = 0.3  # of the line under branches: more is the edge of a crown
    thin_m: float = 0.17  # spread across: a thicker line is a hedge
    hedge_m: float = 0.45
    top_spread_m: float = 0.38
    per_m: float = 0.7  # points per metre


@dataclass
class FenceLine:
    xz: np.ndarray  # (K, 2)
    top: float
    points: int
    per_m: float  # points per metre: a solid fence returns more than wire
    spread: float  # standard deviation across the line
    even: float  # spread of the top along the line

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.xz, axis=0).T).sum())


def _directions(p: np.ndarray, part: np.ndarray, i: np.ndarray, j: np.ndarray, o: FenceScan):
    """Per point of `part` (neighbours: `part[i]`, `j`): the bearing (radians, mod pi) most
    neighbours lie on, how many lie on and beside that line, and how far along it they reach on
    both sides."""
    n = len(part)
    d = p[j] - p[part[i]]
    dist = np.hypot(d[:, 0], d[:, 1])
    ang = np.arctan2(d[:, 1], d[:, 0]) % math.pi
    far = dist > 1.0
    k = np.minimum((ang * o.bins / math.pi).astype(np.int64), o.bins - 1)
    hist = np.bincount(i[far] * o.bins + k[far], minlength=n * o.bins).reshape(n, o.bins)
    best = (hist + np.roll(hist, 1, axis=1)).argmax(axis=1)  # two neighbouring bins
    th = best * math.pi / o.bins  # the edge between them
    for _ in range(2):  # sharpen on the points near the line
        u = np.stack([np.cos(th), np.sin(th)], axis=1)
        off = d[:, 0] * -u[i, 1] + d[:, 1] * u[i, 0]
        along = (d * u[i]).sum(axis=1)
        near = np.abs(off) < 1.6 * o.band_m
        sxy = np.bincount(i[near], weights=(along * off)[near], minlength=n)
        sxx = np.bincount(i[near], weights=(along * along)[near], minlength=n)
        th = th + np.where(sxx > 1.0, sxy / np.maximum(sxx, 1e-9), 0.0)
    u = np.stack([np.cos(th), np.sin(th)], axis=1)
    off = d[:, 0] * -u[i, 1] + d[:, 1] * u[i, 0]
    along = (d * u[i]).sum(axis=1)
    on = np.abs(off) < o.band_m
    beside = (np.abs(off) >= 1.5 * o.band_m) & (np.abs(off) < o.beside_m)
    n_on = np.bincount(i[on], minlength=n)
    one = np.bincount(i[beside & (off > 0)], minlength=n)
    both = np.bincount(i[beside], minlength=n)
    # Metres along the line with a point on them (0.5 m steps).
    step = np.floor(along / 0.5).astype(np.int64) + 64
    seen = np.unique(i[on] * 128 + step[on])
    cover = np.bincount(seen // 128, minlength=n) * 0.5
    return th % math.pi, n_on, np.minimum(one, both - one), both, cover


def _polyline(p: np.ndarray, u: np.ndarray, o: FenceScan) -> np.ndarray:
    """A chain's middle line: medians every 2 m along it, simplified."""
    s = (p - p.mean(axis=0)) @ u
    order = np.argsort(s)
    p, s = p[order], s[order]
    edges = np.arange(s[0], s[-1] + 2.0, 2.0)
    k = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, None)
    mids = [np.median(p[k == b], axis=0) for b in np.unique(k)]
    line = np.array([mids[0], *mids, mids[-1]]) if len(mids) > 1 else p[[0, -1]]
    if len(mids) > 1:  # out to the chain's ends, along its end pieces
        for end, inner, q in ((0, 2, p[0]), (-1, -3, p[-1])):
            v = line[end] - line[inner]
            v = v / max(float(np.hypot(*v)), 1e-9)
            line[end] = line[end] + v * max(0.0, float((q - line[end]) @ v))
    import shapely

    return shapely.get_coordinates(shapely.LineString(line).simplify(0.2))


def _curve_order(p: np.ndarray, u: np.ndarray) -> bool:
    """True if the chain never doubles back along `u` (else it is cut in two)."""
    s = (p - p.mean(axis=0)) @ u
    v = (p - p.mean(axis=0)) @ np.array([-u[1], u[0]])
    k = np.floor(s / 2.0).astype(np.int64)
    k -= k.min()
    n = np.bincount(k)
    mean = np.bincount(k, weights=v) / np.maximum(n, 1)
    sd = np.sqrt(np.maximum(np.bincount(k, weights=v * v) / np.maximum(n, 1) - mean**2, 0))
    return bool(np.median(sd[n > 1]) < 0.6) if (n > 1).any() else True


def find_fences(xz: np.ndarray, h: np.ndarray, o: FenceScan | None = None) -> list[FenceLine]:
    """Fence lines in the unclassified points `xz` (N, 2), `h` (N,) metres above the ground."""
    o = o or FenceScan()
    xz, h = np.asarray(xz, np.float64), np.asarray(h, np.float64)
    m = (h > 1.3) & (h < 15.0)
    high = (cKDTree(xz[m]), h[m]) if m.any() else None
    m = (h > o.min_h) & (h < o.max_h)
    p, h = xz[m], h[m]
    if high is not None and len(p):  # inside a crown or right under one
        d, k = high[0].query(p, k=6, distance_upper_bound=0.5, workers=-1)
        above = np.append(high[1], 0.0)[k] > h[:, None] + 1.0
        p, h = p[~above.any(axis=1)], h[~above.any(axis=1)]
    if len(p) < o.least_on:
        return []
    # Dense clumps (a bush, a van) are thinned: one point per 0.25 m square and 0.5 m of height.
    key = np.floor(np.column_stack([p / 0.25, h / 0.5])).astype(np.int64)
    _, first = np.unique(key, axis=0, return_index=True)
    first.sort()
    p, h = p[first], h[first]
    flat = np.column_stack([p, h * (o.reach_m / o.level_m)])
    tree = cKDTree(flat)
    loose = tree.query_ball_point(flat, 1.0, return_length=True, workers=-1) <= o.crowd
    p, h, flat = p[loose], h[loose], flat[loose]
    if len(p) < o.least_on:
        return []
    order = np.lexsort(np.floor(p / 100.0).T)
    p, h, flat = p[order], h[order], flat[order]
    tree = cKDTree(flat)
    th, good = np.zeros(len(p)), np.zeros(len(p), bool)
    for part in np.array_split(np.arange(len(p)), max(1, len(p) // 20_000)):
        near = cKDTree(flat[part]).sparse_distance_matrix(tree, o.reach_m,
                                                          output_type="ndarray")  # fmt: skip
        near = near[near["v"] > 0.0]
        got = _directions(p, part, near["i"].astype(np.int64), near["j"].astype(np.int64), o)
        th[part], on, side, beside, cover = got
        good[part] = (
            (on >= o.least_on) & (cover >= o.cover_m)
            & (side <= o.beside_share[0] * on) & (beside <= o.beside_share[1] * on)
        )  # fmt: skip
    idx = np.flatnonzero(good)
    if not len(idx):
        return []
    out: list[FenceLine] = []
    pairs = cKDTree(p[idx]).query_pairs(o.join_m, output_type="ndarray")
    pairs = idx[pairs] if len(pairs) else np.zeros((0, 2), np.int64)
    to = np.full(len(p), -1)
    to[idx] = np.arange(len(idx))
    a, b = pairs[:, 0], pairs[:, 1]
    d = p[b] - p[a]
    dth = np.abs((th[a] - th[b] + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
    ua = np.stack([np.cos(th[a]), np.sin(th[a])], axis=1)
    ub = np.stack([np.cos(th[b]), np.sin(th[b])], axis=1)
    off = np.maximum(np.abs(d[:, 0] * -ua[:, 1] + d[:, 1] * ua[:, 0]),
                     np.abs(d[:, 0] * -ub[:, 1] + d[:, 1] * ub[:, 0]))  # fmt: skip
    link = (dth < math.radians(12)) & (off < 1.1 * o.band_m)
    g = coo_matrix((np.ones(int(link.sum())), (to[a[link]], to[b[link]])), (len(idx),) * 2)
    _, lab = connected_components(g, directed=False)
    order = np.argsort(lab, kind="stable")
    cuts = np.flatnonzero(np.diff(lab[order])) + 1
    for part in np.split(order, cuts):
        if len(part) < o.least_on:
            continue
        k = idx[part]
        out += _chain(p[k], h[k], high, o)
    return out


def _chain(q: np.ndarray, qh: np.ndarray, high, o: FenceScan, depth: int = 0) -> list[FenceLine]:
    c = q - q.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    u = v[:, 1]
    s = c @ u
    if s.max() - s.min() < o.min_len_m or len(q) < o.least_on:
        return []
    if depth < 4 and not _curve_order(q, u):  # round a corner: each half on its own
        half = s > np.median(s)
        return [f for part in (half, ~half) for f in _chain(q[part], qh[part], high, o, depth + 1)]
    line = _polyline(q, u, o)
    f = FenceLine(line, 0.0, len(q), 0.0, 0.0, 0.0)
    if f.length < o.min_len_m:
        return []
    # Across: distance of every point from the middle line.
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.clip(((q[:, None] - a) * ab).sum(2) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
    dist = np.sqrt((((a + t[..., None] * ab) - q[:, None]) ** 2).sum(2)).min(axis=1)
    f.spread = float(np.sqrt(np.mean(np.sort(dist)[: max(1, int(0.9 * len(dist)))] ** 2)))
    kb = np.floor((s - s.min()) / 2.0).astype(np.int64)
    top = np.full(kb.max() + 1, -np.inf)
    np.maximum.at(top, kb, qh)
    top = top[np.isfinite(top)]
    f.top = float(np.percentile(top, 60))
    f.even = float(np.median(np.abs(top - np.median(top))) * 1.48)
    f.per_m = len(q) / f.length
    if not o.top_h[0] <= f.top <= o.top_h[1] or f.per_m < o.per_m or f.spread > o.hedge_m:
        return []
    if f.even > o.top_spread_m or _overhung(line, f.top, high) > o.over_share:
        return []
    return [f]


def _overhung(line: np.ndarray, top: float, high) -> float:
    """The share of a line with points straight above its top."""
    if high is None:
        return 0.0
    import shapely

    at = shapely.get_coordinates(shapely.segmentize(shapely.LineString(line), 1.0))
    tree, h = high
    return float(np.mean([bool(len(k) and (h[k] > top + 0.4).any())
                          for k in tree.query_ball_point(at, 0.45)]))  # fmt: skip
