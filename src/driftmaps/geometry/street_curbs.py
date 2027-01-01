"""The curbs along a street from the laser scan (`curb_scan`).

Between the corners a street has a curb on either side, broken only by driveways. The scan is
unrolled along the street's line; on each side the curb is the step up that goes on along the
street, found as one path (`best_path`), so that a driveway or a car leaves a gap and
not a bay. Where the ground in front of a step is grass (it shines back far brighter than
asphalt) the step is a bank or a garden wall, not a curb."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import binary_opening, gaussian_filter1d, label, uniform_filter1d

from driftmaps.geometry.curb_scan import CurbScan, Patch, curbness, steps
from driftmaps.geometry.outline_photo import behind_curb, best_path, curb_of_road

ROW_M = 0.5
ACROSS_M = 0.15
REACH_M = 6.0  # a curb is this near where the edge is expected
LEAST_M = 1.2  # ... and this far from the street's line
AVERAGE_M = 4.5
PIECE_M = 80.0
SIDE_M = 20.0  # what is read beside the line
CURB_SURE = 0.2
PASSED = 1.5
HOME_COST = 0.01  # per metre from where the edge is expected
RUN_M = 4.0  # a shorter piece of curb is a step of something else
GRASS_IN = (1.7, 0.6)  # the ground looked at, metres inside the step
GRASS = 1.10  # brighter than the street's middle by this factor (curbs: 0.9-1.08) ...
GRASS_GREEN = 0.15  # ... and greener in the photo than this (NDVI; streets 0.04-0.11)
GRASS_ALONE = 1.16  # ... or without a photo so much brighter
ROAD_LIGHT = 1.15  # asphalt: up to so much brighter than most of it
ASIDE_M, ASIDE_ROW_M = 12.0, 2.0  # a street this far beside its line on the map is still found ...
ASIDE_OFF, ASIDE_LONG_M = 0.6, 15.0  # ... where the line has less asphalt under it for so long ...
ASIDE_ON = 0.8  # ... and the place beside it so much
LAWN_LIGHT, LAWN_GREEN = (1.12, 1.35), (0.05, 0.16)  # from asphalt to grass: how much brighter
# than the street's middle in the scan, how much greener in the photo
LAWN_ALONE = (1.15, 1.35)  # ... without the photo saying the same: new asphalt is darker too
LAWN_LUSH, GRASS_LUSH = (0.08, 0.2), 0.24
LAWN_ROAD_M = 12.0
LAWN_M = (2.2, 7.0)  # a street's edge is this far from its line
LAWN_BESIDE_M = 0.9  # looked at on either side of the edge
LAWN_SURE = 0.42
CURBLESS, LAWN_LEAST = 0.45, 0.12  # shares of a side with a curb, with a lawn's edge
LAWN_CURB_M = 0.45
# What is built out into a street: so long, looked for so far inside the curb beside it, and so
# much brighter than the road.
OUT_LONG_M, OUT_LEAST_M, OUT_M, OUT_LIGHT = (4.0, 24.0), 2.5, 1.2, 1.25
FACE_M = 0.33  # gutter, between the asphalt and the curb's face


Green = Callable[[np.ndarray], np.ndarray]


@dataclass
class Curbs:
    """Per row: the curb's face, metres from the line to its left and right (> 0), NaN where
    none was seen."""

    left: np.ndarray
    right: np.ndarray
    lawns: tuple[np.ndarray, np.ndarray] | None = None  # which of them are a lawn's edge (left,
    # right)


def _average(a: np.ndarray) -> np.ndarray:
    return uniform_filter1d(a, int(AVERAGE_M / ROW_M), axis=0, mode="nearest")


def read_side(
    patch: Patch, p: np.ndarray, normal: np.ndarray, want: np.ndarray, green: Green | None = None
) -> np.ndarray:
    """How far (N,) the curb is from `p` (N, 2; every `ROW_M`) along `normal`; it is looked for
    round `want` (N,). NaN: no curb there. `green`: the photo's NDVI at points."""
    across = np.arange(-REACH_M, REACH_M + 0.5 * ACROSS_M, ACROSS_M)
    rise = steps(patch.heights, p + normal * want[:, None], normal, across, _average)
    far = want[:, None] + across
    curb = np.where(far > LEAST_M, curb_of_road(rise), 0.0)
    over = np.where(far > LEAST_M, behind_curb(np.where(far > LEAST_M, rise, 0.0)), 0.0)
    score = curb - PASSED * over - HOME_COST * np.abs(across) - 2.0 * (far <= LEAST_M)
    n = len(p)
    # (there and back: `best_path` runs round a ring)
    path = best_path(np.concatenate([score, score[::-1]]))[:n]
    near = np.clip(path[:, None] + [-1, 0, 1], 0, len(across) - 1)
    seen = curbness(rise)[np.arange(n)[:, None], near].max(axis=1) > CURB_SURE
    out = far[np.arange(n), path]
    inside = np.arange(-GRASS_IN[0], -GRASS_IN[1] + 0.01, 0.2)
    at = p[:, None] + normal[:, None] * (out[:, None] + inside)[..., None]
    mid = patch.lights(p[:, None] + normal[:, None] * np.linspace(-1.0, 1.0, 7)[None, :, None])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (rows without a point: NaN is right)
        front = _average(np.nan_to_num(np.nanmean(patch.lights(at), axis=1)))
        front /= np.nanmedian(mid)
        grass = front > GRASS_ALONE
        if green is not None:
            leaf = np.nanmean(green(at.reshape(-1, 2)).reshape(at.shape[:2]), axis=1)
            leaf = np.where(np.isfinite(leaf), leaf, 1.0)
            grass = (front > GRASS) & (_average(leaf) > GRASS_GREEN)
            grass |= _average(leaf) > GRASS_LUSH
    seen &= ~grass
    run = np.ones(int(RUN_M / ROW_M), bool)
    seen = binary_opening(seen, run)
    return np.where(seen, out, np.nan)


def read_lawn(
    patch: Patch, p: np.ndarray, normal: np.ndarray, green: Green | None,
    light: tuple[float, float] | None = None, most_m: float | None = None,
) -> np.ndarray:  # fmt: skip
    """How far (N,) the asphalt goes from `p` along `normal` to where the grass begins, which
    shines back brighter in the scan and is green in the photo; NaN: no such edge there.
    `most_m`: a wide road's edge is up to so far away."""
    n = len(p)
    most_m = most_m or LAWN_M[1]
    off = np.arange(0.0, most_m + LAWN_BESIDE_M + 0.01, ACROSS_M)
    at = p[:, None] + normal[:, None] * off[None, :, None]
    middle = p[:, None] + normal[:, None] * np.linspace(-1.0, 1.0, 7)[None, :, None]
    ramp = lambda v, lim: np.clip((v - lim[0]) / (lim[1] - lim[0]), 0.0, 1.0)  # noqa: E731
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        asphalt = patch.lights(middle)
        road = np.full((n, 1), np.nanmedian(asphalt))
        if light is not None:  # an intersection's asphalt is of several ages: that right there
            here = np.nanmean(asphalt, axis=1)
            size = int(LAWN_ROAD_M / ROW_M)
            many = uniform_filter1d(np.isfinite(here).astype(float), size, mode="nearest")
            here = uniform_filter1d(np.nan_to_num(here), size, mode="nearest") / many
            road = np.where(many > 0.2, here, road[:, 0])[:, None]
        lawn = [ramp(patch.lights(at) / road, light or LAWN_LIGHT)]
        if green is not None:
            leaf = green(at.reshape(-1, 2)).reshape(at.shape[:2])
            road = np.nanmedian(green(middle.reshape(-1, 2)))
            lawn.append(ramp(leaf - road, LAWN_GREEN))
            lush = ramp(leaf - road, LAWN_LUSH)
            lush = _average(np.nan_to_num(lush))  # (below trees the laser is too dim to tell)
        there = [np.isfinite(v) for v in lawn]
        many = _average(sum(t.astype(float) for t in there))
        lawn = _average(sum(np.nan_to_num(v) for v in lawn)) / many
        if green is not None:
            lawn = np.fmax(lawn, lush)
    lawn = np.where(many > 0.25 * len(there), lawn, 0.5)  # (0: asphalt, 1: grass)
    k = int(LAWN_BESIDE_M / ACROSS_M)
    total = np.concatenate([np.zeros((n, 1)), np.cumsum(lawn, axis=1)], axis=1)
    mean = (total[:, k:] - total[:, :-k]) / k  # of the k cells from a column on
    edge = np.full(lawn.shape, -1.0)
    edge[:, k : k + mean.shape[1] - k] = mean[:, k:] - mean[:, :-k]
    # (grass anywhere nearer to the middle: then this is not its first edge)
    worst = np.maximum.accumulate(np.pad(mean, ((0, 0), (k, 0)))[:, : lawn.shape[1]], axis=1)
    edge -= 0.5 * np.clip(worst - 0.3, 0.0, 1.0)
    edge[:, (off < LAWN_M[0]) | (off > most_m)] = -1.0
    path = best_path(np.concatenate([edge, edge[::-1]]))[:n]
    seen = binary_opening(edge[np.arange(n), path] > LAWN_SURE, np.ones(int(RUN_M / ROW_M), bool))
    return np.where(seen, off[path], np.nan)


def read_lawns(scan: CurbScan, p: np.ndarray, left: np.ndarray, green: Green | None,
               most_m: float) -> list[np.ndarray]:  # fmt: skip
    """Per side of a road (left, right) how far (N,) its asphalt goes to the grass
    (`read_lawn`), which has to be green: a parking lane may be as bright."""
    if green is None:
        return [np.full(len(p), np.nan), np.full(len(p), np.nan)]
    n = len(p)
    out = [np.full(n, np.nan), np.full(n, np.nan)]
    size, lap = int(PIECE_M / ROW_M), int(12.0 / ROW_M)
    for a in range(0, n, size):
        b = min(a + size, n)
        c = slice(max(a - lap, 0), min(b + lap, n))
        if c.stop - c.start <= 2 * lap:
            continue
        lo, hi = p[c].min(axis=0), p[c].max(axis=0)
        patch = scan.patch(0.5 * (lo + hi), 0.5 * float((hi - lo).max()) + SIDE_M, beside(p[c]))
        if patch is not None:
            for v, sign in zip(out, (1.0, -1.0), strict=True):
                got = read_lawn(patch, p[c], sign * left[c], green, most_m=most_m)
                v[a:b] = got[a - c.start : b - c.start]
    for v, sign in zip(out, (1.0, -1.0), strict=True):
        at = np.nan_to_num(v)[:, None] + np.linspace(0.4, 1.9, 6)
        leaf = green((p[:, None] + sign * left[:, None] * at[..., None]).reshape(-1, 2))
        leaf = _average(np.nan_to_num(leaf).reshape(at.shape).mean(axis=1))
        v[leaf <= GRASS_GREEN] = np.nan
    return out


def _or_lawn(curb: np.ndarray, lawn: np.ndarray) -> np.ndarray:
    """A side with hardly any `curb` ends at its `lawn`. What looks like a curb there is the bank
    of a ditch, unless it goes on along the grass. (Where there is a curb, both agree.)"""
    on = np.isfinite(lawn)
    if np.isfinite(curb).mean() >= CURBLESS or on.mean() < LAWN_LEAST:
        return curb
    rows = np.arange(len(curb))
    with np.errstate(invalid="ignore"):
        same = np.abs(curb - np.interp(rows, rows[on], lawn[on])) < LAWN_CURB_M
    return np.where(on, lawn + FACE_M, np.where(same, curb, np.nan))


def beside(line: np.ndarray) -> shapely.Geometry:
    """The ground that `read_curbs` needs along a street's `line` (N, 2)."""
    return shapely.LineString(line).simplify(0.5).buffer(SIDE_M, quad_segs=2)


def lights_along(scan: CurbScan, p: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(N, K) the laser's light at the places `at` (N, K, 2) across a street's line `p` (N, 2);
    NaN where nothing was scanned. In pieces: a square round a whole route fills the memory."""
    out = np.full(at.shape[:2], np.nan)
    if not len(p):
        return out
    way = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    piece = (way // PIECE_M).astype(int)
    reach = float(np.hypot(*(at - p[:, None]).reshape(-1, 2).T).max()) + 1.0
    for k in np.unique(piece):
        rows = np.flatnonzero(piece == k)
        a, size = rows[0], len(rows)
        q = at[a : a + size].reshape(-1, 2)
        lo, hi = q.min(axis=0), q.max(axis=0)
        near = shapely.LineString(p[rows]) if size > 1 else shapely.Point(p[a])
        patch = scan.patch(0.5 * (lo + hi), 0.5 * float((hi - lo).max()) + 1.0,
                           near.buffer(reach, quad_segs=2))  # fmt: skip
        if patch is not None:
            out[a : a + size] = patch.lights(q).reshape(-1, at.shape[1])
    return out


def built_out(scan: CurbScan, p: np.ndarray, out: np.ndarray, curb: np.ndarray) -> np.ndarray:
    """Points (M, 2) on what stands in the road where its `curb` (N,) along `out` is not seen for
    a few metres: a corner or a bay's end built out in a curve too short for `read_side`."""
    seen = np.isfinite(curb)
    if seen.sum() < 2:
        return np.zeros((0, 2))
    rows = np.arange(len(p))
    edge = np.interp(rows, rows[seen], curb[seen])
    runs, count = label(~seen)
    gap = np.zeros(len(p), bool)
    for k in range(1, count + 1):
        g = np.flatnonzero(runs == k)
        inside = g[0] > 0 and g[-1] < len(p) - 1
        gap[g] = inside and OUT_LONG_M[0] <= len(g) * ROW_M <= OUT_LONG_M[1]
    if not gap.any():
        return np.zeros((0, 2))
    at = np.stack([edge - OUT_M - 0.3, edge - OUT_M, edge - OUT_M + 0.3], axis=1)
    at = np.concatenate([at, np.tile(np.linspace(-1.0, 1.0, 5), (len(p), 1))], axis=1)[gap]
    light = lights_along(scan, p[gap], p[gap][:, None] + out[gap][:, None] * at[..., None])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (rows without a point: no)
        pale = np.nanmean(light[:, :3], axis=1) / np.nanmedian(light[:, 3:]) > OUT_LIGHT
    found = np.zeros(len(p), bool)
    found[np.flatnonzero(gap)[pale]] = True
    found = binary_opening(found, np.ones(int(OUT_LEAST_M / ROW_M), bool))
    return (p + out * (edge - OUT_M)[:, None])[found]


def on_asphalt(scan: CurbScan, p: np.ndarray, left: np.ndarray, half: np.ndarray,
               off: np.ndarray, green: Green | None = None) -> np.ndarray:  # fmt: skip
    """The share (N, K) of a street's width 2 * `half` that is no lawn, were it `off[k]` metres
    to the `left` of `p` (N, 2); NaN: nobody looked there."""
    reach = float(np.abs(off).max() + half.max())
    fine = np.arange(-reach, reach + 0.25, 0.5)
    at = p[:, None] + left[:, None] * fine[None, :, None]
    light = lights_along(scan, p, at)
    know = np.isfinite(light)
    leaf = np.zeros(light.shape)
    if green is not None:
        leaf = green(at.reshape(-1, 2)).reshape(light.shape)
        know &= np.isfinite(leaf)
    if know.mean() < 0.2:
        return np.full((len(p), len(off)), np.nan)
    # What is not green is mostly asphalt; without a photo the darkest of it all.
    bare = light[know & (leaf < GRASS_GREEN)] if green is not None else light[know]
    dark = np.nanquantile(bare, 0.5 if green is not None else 0.12) if len(bare) else 1.0
    road = know & (light < ROAD_LIGHT * dark) & (leaf < GRASS_GREEN)
    sums, many = (np.pad(np.cumsum(v, axis=1), ((0, 0), (1, 0))) for v in (road, know))
    out = np.full((len(p), len(off)), np.nan)
    for k, o in enumerate(off):
        a = np.searchsorted(fine, o - half)
        b = np.searchsorted(fine, o + half, "right")
        i = np.arange(len(p))
        n = many[i, b] - many[i, a]
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, k] = np.where(n > 0.4 * (b - a), (sums[i, b] - sums[i, a]) / n, np.nan)
    return out


def beside_the_map(scan: CurbScan, p: np.ndarray, left: np.ndarray, half: np.ndarray,
                   green: Green | None = None) -> np.ndarray | None:  # fmt: skip
    """How far (N,) to the `left` of its line on the map (`p`, every `ROW_M`) a street really
    lies, where the map has it on the lawns beside; None: it lies about right, or nowhere."""
    step = int(round(ASIDE_ROW_M / ROW_M))
    if len(p) < 8 * step:
        return None
    rows = np.arange(0, len(p), step)
    off = np.arange(-ASIDE_M, ASIDE_M + 0.25, 0.5)
    share = on_asphalt(scan, p[rows], left[rows], half[rows], off, green)
    now = share[:, len(off) // 2]
    if np.isfinite(now).mean() < 0.4 or np.nanmean(now < ASIDE_OFF) * len(p) * ROW_M < ASIDE_LONG_M:
        return None
    score = np.nan_to_num(share, nan=0.5) - 0.01 * np.abs(off)
    path = best_path(np.concatenate([score, score[::-1]]), 2, 0.1)[: len(rows)]
    there = share[np.arange(len(rows)), path]
    if np.nanmean(there) < ASIDE_ON or np.nanmean(there) < np.nanmean(now) + 0.25:
        return None
    return np.interp(np.arange(len(p)), rows, gaussian_filter1d(off[path], 3.0, mode="nearest"))


def read_curbs(scan: CurbScan, p: np.ndarray, left: np.ndarray, want_l: np.ndarray,
               want_r: np.ndarray, green: Green | None = None,
               lawns: bool = False) -> Curbs:  # fmt: skip
    """The curbs of a street with the points `p` (N, 2) every `ROW_M` and unit vectors `left`;
    `want_l`, `want_r` (N,): where they are expected. `lawns`: on
    a side with hardly any curb, where the grass begins."""
    n = len(p)
    out, lawn = (Curbs(np.full(n, np.nan), np.full(n, np.nan)) for _ in range(2))
    size = int(PIECE_M / ROW_M)
    lap = int(12.0 / ROW_M)
    for a in range(0, n, size):
        b = min(a + size, n)
        if n - b < size // 3:
            b = n
        c = slice(max(a - lap, 0), min(b + lap, n))
        lo, hi = p[c].min(axis=0), p[c].max(axis=0)
        if c.stop - c.start <= 8:
            break
        patch = scan.patch(0.5 * (lo + hi), 0.5 * float((hi - lo).max()) + SIDE_M, beside(p[c]))
        if patch is not None:
            keep = slice(a - c.start, b - c.start)
            out.left[a:b] = read_side(patch, p[c], left[c], want_l[c], green)[keep]
            out.right[a:b] = read_side(patch, p[c], -left[c], want_r[c], green)[keep]
            if lawns:
                lawn.left[a:b] = read_lawn(patch, p[c], left[c], green)[keep]
                lawn.right[a:b] = read_lawn(patch, p[c], -left[c], green)[keep]
        if b == n:
            break
    if lawns:
        both = [_or_lawn(c, g) for c, g in ((out.left, lawn.left), (out.right, lawn.right))]
        out = Curbs(*both, lawns=(both[0] != out.left, both[1] != out.right))
    return out
