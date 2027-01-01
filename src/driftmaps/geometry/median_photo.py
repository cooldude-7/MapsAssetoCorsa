"""The real median of a divided road, followed in the aerial photo.

OSM only says where the two carriageways run. Between them lies a narrow raised island, and at
signals a left-turn lane beside it: what a driver sees is an unbroken strip of concrete or
planting with straight edges, not "whatever is left between two lines". `follow` reads the photo
unrolled along the middle of a pair of carriageways (one row a metre, `+` = left) and finds the
two edges of that strip together, as the pair of smooth lines with the most concrete, grass or
mulch between them and the most asphalt outside (dynamic programming over both edges at once).
Rows without a median (an opening for a side street, the junction itself) stay empty."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d, median_filter, minimum_filter1d, uniform_filter1d
from scipy.signal import correlate

__all__ = ["COL_M", "MARGIN_M", "MedianRead", "follow", "left_arrows", "line_beside", "offsets"]

COL_M = 0.2
MARGIN_M = 3.0  # the median may lie this far under a carriageway as OSM and its width have it
NODE_ROWS = 2  # one node every 2 rows (m)
SLOPE_COLS = 2  # an edge moves at most this many columns per node: 0.4 m in 2 m (tapers)
BEND_COST = 0.12  # per column moved
END_COST = 5.0  # m2: a median starts or ends only where the photo is clear about it
WIDTH_MIN_M = 0.8
LINE_M = 1.0  # brighter and narrower than this is a painted line
# Half way from this road's asphalt to its concrete (luminance 0-1): least, most.
CONCRETE_STEP = (0.06, 0.11)
BRIGHT_PCT = 90.0  # the concrete's brightness: this percentile of the ground between the roads
ALONG_ROWS = 9  # cars, shadows and poles are shorter than this
KIND_ROWS = 25
SHORT_M = 8.0
RIDGE_M = 0.4
LINE_SHIFT_M = 0.8  # a line is looked for this far beside where the map has it
LINE_SEEN = 0.02  # mean height of a painted line in the photo (luminance 0-1), least
ASPHALT_MIN = 0.75  # fewer lanes that look like asphalt: a building site, or another road


@dataclass
class MedianRead:
    """Per row: the edges `left` > `right` (metres left of the middle, NaN without a median) and
    whether its top is `planted` (grass, mulch) rather than concrete."""

    left: np.ndarray
    right: np.ndarray
    planted: np.ndarray
    off: np.ndarray  # (M,) the columns of `ridge`
    ridge: np.ndarray  # (N, M) how much brighter than the ground beside it: painted lines
    asphalt: float = 1.0  # share of the lanes beside it that look like asphalt


def offsets(reach: float) -> np.ndarray:
    n = int(np.ceil(reach / COL_M))
    return np.arange(n, -n - 1, -1) * COL_M


def _classes(px: np.ndarray, off: np.ndarray, half_gap: np.ndarray):
    """(median ground 0-1, planted 0-1), (N, M), of the photo's (N, M, 4) RGB + near infrared."""
    px = px / 255.0
    rgb = px[..., :3]
    lum = rgb @ np.array([0.30, 0.59, 0.11])
    ndvi = (px[..., 3] - px[..., 0]) / (px[..., 3] + px[..., 0] + 1e-3)
    sat = (rgb.max(axis=2) - rgb.min(axis=2)) / (rgb.max(axis=2) + 1e-3)
    lane = (np.abs(off)[None, :] > half_gap[:, None] + 0.5) & (
        np.abs(off)[None, :] < half_gap[:, None] + 6.0
    )
    road = np.where(lane & (sat < 0.2), lum, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = np.nanmedian(road, axis=1)
    base = np.where(np.isfinite(base), base, np.nanmedian(base))
    base = median_filter(base, 41, mode="nearest")[:, None]
    lum = median_filter(lum, (ALONG_ROWS, 1), mode="nearest")
    ndvi = median_filter(ndvi, (ALONG_ROWS, 1), mode="nearest")
    sat = median_filter(sat, (ALONG_ROWS, 1), mode="nearest")
    planted = np.clip(np.maximum((ndvi - 0.03) / 0.12, (sat - 0.14) / 0.12), 0.0, 1.0)
    # Paint is thin: a bright line narrower than LINE_M goes with its surroundings, but not the
    # curb of a planted median.
    k = int(round(LINE_M / COL_M))
    low = minimum_filter1d(np.where(planted > 0.3, 1.0, lum), k, axis=1)
    wide = np.minimum(-minimum_filter1d(-low, k, axis=1), lum)
    between = np.abs(off)[None, :] < half_gap[:, None] + 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inner = np.where(between & (planted < 0.5), wide, np.nan)
        top = np.nanpercentile(inner, BRIGHT_PCT, axis=1)
    top = np.where(np.isfinite(top), top, base[:, 0])
    top = median_filter(top, 41, mode="nearest")[:, None]
    step = np.clip((top - base) / 2.0, *CONCRETE_STEP)
    concrete = np.clip((wide - base) / (2 * step), 0.0, 1.0)
    return np.maximum(concrete, planted), planted


def follow(px: np.ndarray, off: np.ndarray, gap: np.ndarray) -> MedianRead:
    """The median in the unrolled photo `px` (N, M, 4), columns `off` (M,) metres left of the
    middle, between asphalt edges mapped `gap` (N,) metres apart."""
    n = len(px)
    seen = np.isfinite(px).all(axis=2).mean(axis=1) > 0.9
    none = np.full(n, np.nan)
    blank = MedianRead(none, none.copy(), np.zeros(n, bool), off, np.zeros(px.shape[:2]))
    if n < 2 * SHORT_M or seen.mean() < 0.5:
        return blank
    half = np.maximum(gap, 0.0) / 2.0
    ground, planted = _classes(np.nan_to_num(px), off, half)
    lum = np.nan_to_num(px[..., :3]) @ np.array([0.30, 0.59, 0.11]) / 255.0
    k = int(round(RIDGE_M / COL_M))
    side = np.pad(lum, ((0, 0), (k, k)), mode="edge")
    blank.ridge = lum - np.maximum(side[:, : -2 * k], side[:, 2 * k :])
    beside = np.abs(np.abs(off)[None, :] - half[:, None] - 3.0) < 1.5
    blank.asphalt = float((ground[beside] < 0.5).mean()) if beside.any() else 0.0
    score = (ground - 0.5) * 2.0 * COL_M
    outside = np.abs(off)[None, :] > half[:, None] + MARGIN_M
    score[outside] = -1.0
    score[~seen] = 0.0
    node = np.arange(0, n, NODE_ROWS)
    sm = uniform_filter1d(score, NODE_ROWS + 1, axis=0)[node] * NODE_ROWS
    cum = np.concatenate([np.zeros((len(node), 1)), np.cumsum(sm, axis=1)], axis=1)
    m = len(off)
    least = int(round(WIDTH_MIN_M / COL_M))
    i, j = np.meshgrid(np.arange(m), np.arange(m), indexing="ij")
    ok = j - i + 1 >= least  # columns i..j, from the left edge to the right one
    best = np.full((m, m), -np.inf)
    empty = 0.0
    back = np.zeros((len(node), m, m), np.int8)  # 0: started here; else 1 + the move
    fell = np.full(len(node), -1, np.int64)  # the state a median ended in, -1: none before
    moves = [(a, b) for a in range(-SLOPE_COLS, SLOPE_COLS + 1)
             for b in range(-SLOPE_COLS, SLOPE_COLS + 1)]  # fmt: skip
    moves.sort(key=lambda v: abs(v[0]) + abs(v[1]))
    for r in range(len(node)):
        gain = np.where(ok, cum[r][None, 1:] - cum[r][:-1, None], -np.inf)
        new = np.full((m, m), empty - END_COST)
        for q, (a, b) in enumerate(moves):
            cost = BEND_COST * (abs(a) + abs(b))
            src = np.full((m, m), -np.inf)
            src[max(a, 0) : m + min(a, 0), max(b, 0) : m + min(b, 0)] = best[
                max(-a, 0) : m + min(-a, 0), max(-b, 0) : m + min(-b, 0)
            ]
            src -= cost
            better = src > new
            new = np.where(better, src, new)
            back[r][better] = q + 1
        top = int(np.argmax(best))
        if best.flat[top] - END_COST > empty:
            empty, fell[r] = float(best.flat[top]) - END_COST, top
        best = new + gain
    left = np.full(len(node), np.nan)
    right = left.copy()
    r = len(node) - 1
    state = int(np.argmax(best)) if best.max() > empty else -1
    while r >= 0:
        if state < 0:  # no median at this node
            state = int(fell[r])
            r -= 1
            continue
        a, b = divmod(state, m)
        left[r], right[r] = off[a] + COL_M / 2, off[b] - COL_M / 2
        q = back[r][a, b]
        if q == 0:
            state = -1
            state, r = (int(fell[r]), r - 1)
            continue
        da, db = moves[q - 1]
        state = (a - da) * m + (b - db)
        r -= 1
    row = np.arange(n)
    out = []
    for v in (left, right):
        have = np.isfinite(v)
        if not have.any():
            return blank
        w = np.interp(row, node[have], v[have])
        near = np.interp(row, node, have.astype(float)) >= 0.5
        out.append(np.where(near, w, np.nan))
    left, right = out
    top = np.zeros(n)
    for k in np.flatnonzero(np.isfinite(left)):
        q = (off < left[k] - 0.35) & (off > right[k] + 0.35)
        top[k] = planted[k, q].mean() if q.any() else 0.0
    top = median_filter(uniform_filter1d(top, 3, mode="nearest"), KIND_ROWS, mode="nearest")
    for a, b in _runs(np.isfinite(left)):
        if b - a < SHORT_M:
            left[a:b] = right[a:b] = np.nan
            continue
        for v in (left, right):
            v[a:b] = gaussian_filter1d(v[a:b], 3.0, mode="nearest")
    return MedianRead(
        left, right, (top > 0.4) & np.isfinite(left), off, blank.ridge, blank.asphalt
    )


def line_beside(read: MedianRead, at: np.ndarray, i0: int, i1: int):
    """(offsets, solid) of the painted line that runs along the offsets `at` in rows i0..i1 (both
    included): `at` itself moved to where the photo shows it, and per row whether it is solid
    (True) or dashed; `solid` None when no line can be seen."""
    rows = np.arange(i0, i1 + 1)
    best, move = -np.inf, 0.0
    for d in np.arange(-LINE_SHIFT_M, LINE_SHIFT_M + 1e-6, COL_M / 2):
        h = _ridge_at(read, rows, at[rows] + d)
        mean = float(np.clip(h, -0.02, 0.12).mean()) - 0.004 * abs(d)
        if mean > best:
            best, move = mean, float(d)
    if best < LINE_SEEN:
        return at[rows], None
    there = np.maximum.reduce([_ridge_at(read, rows, at[rows] + move + e) for e in (-0.2, 0, 0.2)])
    share = uniform_filter1d((there > 0.025).astype(float), 15, mode="nearest")
    return at[rows] + move, median_filter(share, 15, mode="nearest") > 0.62


ARROW_CELL_M = 0.1
ARROW_AHEAD_M = np.arange(-0.8, 3.4, ARROW_CELL_M)  # from its tail
ARROW_LEFT_M = np.arange(-1.0, 2.0, ARROW_CELL_M)  # of its shaft
# A painted left-turn arrow as the photo shows it: the shaft, the bend, the head.
ARROW_SHAPE = (
    ((0.0, -0.15), (1.2, -0.15), (1.2, 0.15), (0.0, 0.15)),
    ((0.9, -0.2), (1.6, -0.2), (2.1, 0.2), (2.1, 0.6), (1.2, 0.5)),
    ((2.6, 0.75), (1.5, 1.35), (1.0, 0.45), (1.8, 0.2)),
)
ARROW_MID_M = (1.3, 0.6)  # its middle, from its tail and its shaft
ARROW_SIDE_M = 0.6  # it is painted in the middle of its lane, give or take this
ARROW_ALIKE = 0.72  # correlation of the photo with the shape, least
ARROW_PAINT = 0.05  # how much brighter than the asphalt (luminance 0-1), least
ARROW_SHAFT = ((0.1, 1.0), 0.35)  # this part of its shaft: so bright, as a share of its paint
ARROW_GAP_M = 8.0


def left_arrows(look, path: np.ndarray, ahead: float) -> list[int]:
    """The rows of `path` ((N, 2) points a metre apart along a lane's middle, driven towards
    higher rows if `ahead` > 0) at which the photo shows the middle of a left-turn arrow.
    `look`: brightness (0-1, NaN where not photographed) of the ground at (K, 2) points."""
    return [int(round(r)) for r, _ in left_arrows_at(look, path, ahead)]


def left_arrows_at(look, path: np.ndarray, ahead: float) -> list[tuple[float, float]]:
    """`left_arrows` as (row, metres its shaft is to the left of the path, as driven)."""
    if len(path) < 6:
        return []
    way = path if ahead > 0 else path[::-1]
    t = np.gradient(way, axis=0)
    t = t / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    s = np.arange(0.0, len(way) - 1.0, ARROW_CELL_M)
    side = np.arange(-ARROW_SIDE_M - 1.6, ARROW_SIDE_M + 1.4 + 1e-6, ARROW_CELL_M)
    row = np.arange(len(way))
    mid, on = (np.stack([np.interp(s, row, v[:, k]) for k in (0, 1)], axis=1) for v in (way, t))
    left = np.stack([on[:, 1], -on[:, 0]], axis=1)
    lum = look((mid[:, None] + left[:, None] * side[None, :, None]).reshape(-1, 2))
    lum = np.asarray(lum, float).reshape(len(s), len(side))
    known = np.isfinite(lum)
    if known.mean() < 0.5:
        return []
    lum = np.where(known, lum, np.median(lum[known]))
    shape = np.zeros((len(ARROW_AHEAD_M), len(ARROW_LEFT_M)))
    a, b = np.meshgrid(ARROW_AHEAD_M, ARROW_LEFT_M, indexing="ij")
    for part in ARROW_SHAPE:
        shape = np.maximum(shape, shapely.contains_xy(shapely.Polygon(part), a, b))
    shape = gaussian_filter1d(gaussian_filter1d(shape, 1.0, axis=0), 1.0, axis=1)
    if len(lum) < len(shape):
        return []
    n = shape.size
    flat = shape - shape.mean()
    mean = correlate(lum, np.ones_like(shape), mode="valid") / n
    var = correlate(lum**2, np.ones_like(shape), mode="valid") / n - mean**2
    cov = correlate(lum, flat, mode="valid") / n
    alike = cov / np.sqrt(np.maximum(var, 1e-9) * (flat**2).mean())
    paint = cov / (flat**2).mean()
    # A car is as big and as bright, but has no thin shaft with asphalt on both sides.
    (a0, a1), share = ARROW_SHAFT
    along = (ARROW_AHEAD_M > a0) & (ARROW_AHEAD_M < a1)
    bar = np.zeros_like(shape)
    on = np.abs(ARROW_LEFT_M) < 0.11
    off = (np.abs(ARROW_LEFT_M) > 0.45) & (np.abs(ARROW_LEFT_M) < 0.75)
    bar[np.ix_(along, on)] = 1.0 / (along.sum() * on.sum())
    bar[np.ix_(along, off)] = -1.0 / (along.sum() * off.sum())
    shaft = correlate(lum, bar, mode="valid")
    alike = np.where((paint > ARROW_PAINT) & (shaft > share * paint), alike, 0.0)
    across = side[0] - ARROW_LEFT_M[0] + alike.argmax(axis=1) * ARROW_CELL_M
    alike = alike.max(axis=1)
    out: list[float] = []
    off: list[float] = []
    for k in np.argsort(-alike):
        at = float(s[k] - ARROW_AHEAD_M[0] + ARROW_MID_M[0])
        if alike[k] < ARROW_ALIKE:
            break
        if all(abs(at - q) > ARROW_GAP_M for q in out):
            out.append(at)
            off.append(float(across[k]))
    return sorted((r if ahead > 0 else len(path) - 1 - r, c) for r, c in zip(out, off, strict=True))


def _ridge_at(read: MedianRead, rows: np.ndarray, at: np.ndarray) -> np.ndarray:
    c = np.clip((read.off[0] - at) / COL_M, 0, len(read.off) - 1.001)
    k = c.astype(int)
    f = c - k
    return read.ridge[rows, k] * (1 - f) + read.ridge[rows, k + 1] * f


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], np.asarray(mask, np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(), strict=True))
