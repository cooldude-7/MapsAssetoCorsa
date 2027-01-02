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
from scipy.ndimage import (
    binary_opening,
    gaussian_filter1d,
    grey_opening,
    label,
    uniform_filter1d,
)

from driftmaps.geometry.curb_scan import CurbScan, Patch, curbness, steps
from driftmaps.geometry.outline_photo import (
    banked,
    behind_curb,
    best_path,
    curb_of_road,
    over_ditch,
)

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
ROOF_M, ROOF_IN_M = 6.5, 1.0  # no ground over such a width: a roof; no lane runs further under it
LAWN_LIGHT, LAWN_GREEN = (1.12, 1.35), (0.05, 0.16)  # from asphalt to grass: how much brighter
# than the street's middle in the scan, how much greener in the photo
LAWN_ALONE = (1.15, 1.35)  # ... without the photo saying the same: new asphalt is darker too
LAWN_LUSH, GRASS_LUSH = (0.08, 0.2), 0.24
LAWN_ROAD_M = 12.0
LAWN_M = (2.2, 7.0)  # a street's edge is this far from its line
DITCH_FALL_M, DITCH_BEFORE_M = 0.10, 0.6  # no road falls so much over half a metre
LAWN_BESIDE_M = 0.9  # looked at on either side of the edge
LAWN_SURE = 0.42
STRIPE_M = 0.6
CURBLESS, LAWN_LEAST = 0.45, 0.12  # shares of a side with a curb, with a lawn's edge
LAWN_CURB_M = 0.45
# What is built out into a street: so long, looked for so far inside the curb beside it, and so
# much brighter than the road.
OUT_LONG_M, OUT_LEAST_M, OUT_M, OUT_LIGHT = (4.0, 24.0), 2.5, 1.2, 1.25
PALE, PALE_M, PALE_RUN_M = (0.06, 0.16), (1.2, 6.5), 6.0  # concrete level with the asphalt: so
# much brighter, so far from the line, at least so long
PALE_WIDE_M, PALE_FLAT = 0.3, 0.05  # ... and so wide; the asphalt before it is that even
PALE_WALK, PALE_WALK_M = 1.15, 1.1  # a walk's concrete, as bright; a gutter is narrower
PALE_WALK_MOST_M = 3.0  # ... and no walk so wide: cars park on that (walks: 1.2-2.4 m)
PALE_ON = 0.4  # a painted line has asphalt behind it for more than the rest of its length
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
    curb = np.where(far > LEAST_M, curb_of_road(rise, ACROSS_M), 0.0)
    over = np.where(far > LEAST_M, behind_curb(np.where(far > LEAST_M, rise, 0.0)), 0.0)
    score = curb - PASSED * over - HOME_COST * np.abs(across) - 2.0 * (far <= LEAST_M)
    n = len(p)
    # (there and back: `best_path` runs round a ring)
    path = best_path(np.concatenate([score, score[::-1]]))[:n]
    near = np.clip(path[:, None] + [-1, 0, 1], 0, len(across) - 1)
    step = curbness(rise + banked(rise, ACROSS_M)) * (1.0 - over_ditch(rise, ACROSS_M))
    seen = step[np.arange(n)[:, None], near].max(axis=1) > CURB_SURE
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
        beside = patch.lights(at)
        # (a painted line is as bright, but thin: there is asphalt again behind it)
        unline = grey_opening(np.nan_to_num(beside, nan=np.inf), (1, int(STRIPE_M / ACROSS_M)))
        beside = np.where(np.isfinite(beside), unline, np.nan)
        lawn = [ramp(beside / road, light or LAWN_LIGHT)]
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


def before_a_ditch(patch: Patch, p: np.ndarray, normal: np.ndarray, lawn: np.ndarray) -> np.ndarray:
    """`lawn` (N,), a road's edge along `normal` from `p`, no farther out than where the ground
    falls into a ditch: the stones in it are as grey as asphalt, and the grass begins behind."""
    off = np.arange(LEAST_M, LAWN_M[1] + 0.01, ACROSS_M)
    fall = -steps(patch.heights, p, normal, off, _average)
    with np.errstate(invalid="ignore"):
        before = np.where(off[None] < (lawn - DITCH_BEFORE_M)[:, None], fall, 0.0)
    deep = before.max(axis=1) > DITCH_FALL_M
    deep = binary_opening(deep, np.ones(int(RUN_M / ROW_M), bool))
    half = before >= 0.5 * before.max(axis=1, keepdims=True)
    # (from its steepest place back towards the road, as long as it falls half as steeply)
    upto = np.arange(len(off))[None] <= before.argmax(axis=1)[:, None]
    flat = np.where(upto & ~half, np.arange(len(off))[None], -1).max(axis=1)
    edge = off[np.minimum(flat + 1, len(off) - 1)]
    return np.where(deep, np.minimum(edge, lawn), lawn)


def read_pale(
    patch: Patch, p: np.ndarray, normal: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """How far (N,) the asphalt goes from `p` along `normal` to the concrete of a curb that is
    level with it (dropped for driveways all along), which shines back brighter in the scan;
    NaN: no such edge there. And whether (N,) what begins there is as bright as concrete, not
    only asphalt of another age."""
    n = len(p)
    wide, flat = int(round(PALE_WIDE_M / ACROSS_M)), int(round(0.6 / ACROSS_M))
    off = np.arange(0.0, PALE_M[1] + 1.0, ACROSS_M)
    light = patch.lights(p[:, None] + normal[:, None] * off[None, :, None])
    know = np.isfinite(light)
    many = _average(know.astype(float))
    middle = light[:, off < PALE_M[0]]
    if not np.isfinite(middle).any():
        return np.full(n, np.nan), np.zeros(n, bool)
    v = _average(np.where(know, light, 0.0)) / np.maximum(many, 1e-6)
    v = np.where(many > 0.3, v / max(float(np.nanmedian(middle)), 1e-3), np.nan)
    score = np.full(v.shape, -1.0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in range(flat, v.shape[1] - wide - 1):  # (one cell of each is the edge itself)
            inside = np.nanmean(v[:, k - flat : k], axis=1)
            rise = np.nanmin(v[:, k + 1 : k + 1 + wide], axis=1) - inside
            even = np.abs(inside - 1.0) < PALE_FLAT
            got = np.clip((rise - PALE[0]) / (PALE[1] - PALE[0]), 0.0, 1.0)
            score[:, k] = np.where(even & np.isfinite(rise), got, 0.0)
    score[:, (off < PALE_M[0]) | (off > PALE_M[1])] = -1.0
    path = best_path(np.concatenate([score, score[::-1]]))[:n]
    seen = score[np.arange(n), path] > 0.4
    seen = binary_opening(seen, np.ones(int(PALE_RUN_M / ROW_M), bool))
    beyond = np.clip(path[:, None] + np.arange(4, 10), 0, len(off) - 1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        behind = np.nanmedian(np.take_along_axis(v, beyond, axis=1), axis=1)
        pale, concrete = behind > 1.0 + PALE[0], behind > PALE_WALK
    runs, count = label(seen)
    for k in range(1, count + 1):
        if pale[runs == k].mean() < PALE_ON:
            seen[runs == k] = False
        concrete[runs == k] = concrete[runs == k].mean() > 0.5
    return np.where(seen, off[path], np.nan), concrete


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


def _or_pale(edge: np.ndarray, pale: np.ndarray, concrete: np.ndarray) -> np.ndarray:
    """The level concrete (`read_pale`) where a side has no other `edge` for `PALE_RUN_M`, or one
    only behind it: a walk level with the asphalt, and what rises at its far side. (Concrete
    wider than any walk before a curb is a parking lane, and the curb the street's.)"""
    with np.errstate(invalid="ignore"):
        walk = (edge > pale + PALE_WALK_M) & (edge < pale + PALE_WALK_MOST_M)
        gap = np.isfinite(pale) & (np.isnan(edge) | (concrete & walk))
    gap = binary_opening(gap, np.ones(int(PALE_RUN_M / ROW_M), bool))
    return np.where(gap, pale + FACE_M, edge)


def beside(line: np.ndarray) -> shapely.Geometry:
    """The ground that `read_curbs` needs along a street's `line` (N, 2)."""
    return shapely.LineString(line).simplify(0.5).buffer(SIDE_M, quad_segs=2)


def lights_along(scan: CurbScan, p: np.ndarray, at: np.ndarray) -> np.ndarray:
    """(N, K) the laser's light at the places `at` (N, K, 2) across a street's line `p` (N, 2);
    NaN where nothing was scanned."""
    return _along(scan, p, at, lambda patch, q: patch.lights(q))


def heights_along(scan: CurbScan, p: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The same of the ground's height."""
    return _along(scan, p, at, lambda patch, q: patch.heights(q))


def _along(scan: CurbScan, p: np.ndarray, at: np.ndarray, of) -> np.ndarray:
    # (In pieces: a square round a whole route fills the memory.)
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
            out[a : a + size] = of(patch, q).reshape(-1, at.shape[1])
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
    roof = _roofs(light, 0.5)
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
    with np.errstate(invalid="ignore"):
        road = know & (light < ROAD_LIGHT * dark) & (leaf < GRASS_GREEN)
    know |= roof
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


def _roofs(light: np.ndarray, step: float) -> np.ndarray:
    """Which cells of `light` (N, K; every `step` metres across) lie under a building: cars and
    trees leave smaller holes in the scan."""
    return binary_opening(np.isnan(light), np.ones((3, int(ROOF_M / step))))


def _under_a_roof(scan: CurbScan, p: np.ndarray, left: np.ndarray, half: np.ndarray) -> np.ndarray:
    """(N,) where a street of this `half` width on the line `p` would run into a building."""
    off = np.arange(-half.max() - ROOF_M, half.max() + ROOF_M + 0.25, 0.5)
    light = lights_along(scan, p, p[:, None] + left[:, None] * off[None, :, None])
    return (_roofs(light, 0.5) & (np.abs(off) < half[:, None] - ROOF_IN_M)).any(axis=1)


def beside_the_map(scan: CurbScan, p: np.ndarray, left: np.ndarray, half: np.ndarray,
                   green: Green | None = None) -> np.ndarray | None:  # fmt: skip
    """How far (N,) to the `left` of its line on the map (`p`, every `ROW_M`) a street really
    lies, where the map has it on the lawns beside or in a building's wall; None: it lies about
    right, or nowhere."""
    step = int(round(ASIDE_ROW_M / ROW_M))
    if len(p) < 8 * step:
        return None
    rows = np.arange(0, len(p), step)
    off = np.arange(-ASIDE_M, ASIDE_M + 0.25, 0.5)
    share = on_asphalt(scan, p[rows], left[rows], half[rows], off, green)
    now = share[:, len(off) // 2]
    roof = _under_a_roof(scan, p[rows], left[rows], half[rows])
    bad = (now < ASIDE_OFF) | roof
    if np.isfinite(now).mean() < 0.4 or bad.mean() * len(p) * ROW_M < ASIDE_LONG_M:
        return None
    score = np.nan_to_num(share, nan=0.5) - 0.01 * np.abs(off)
    path = best_path(np.concatenate([score, score[::-1]]), 2, 0.1)[: len(rows)]
    there = share[np.arange(len(rows)), path]
    if roof.sum() * ASIDE_ROW_M >= ASIDE_LONG_M:  # (elsewhere it may lie right)
        better = np.nanmean(there[roof]) > np.nanmean(now[roof]) + 0.1
    else:
        better = np.nanmean(there) > ASIDE_ON and np.nanmean(there) > np.nanmean(now) + 0.25
    if not better:
        return None
    return np.interp(np.arange(len(p)), rows, gaussian_filter1d(off[path], 3.0, mode="nearest"))


def read_curbs(scan: CurbScan, p: np.ndarray, left: np.ndarray, want_l: np.ndarray,
               want_r: np.ndarray, green: Green | None = None,
               lawns: bool = False) -> Curbs:  # fmt: skip
    """The curbs of a street with the points `p` (N, 2) every `ROW_M` and unit vectors `left`;
    `want_l`, `want_r` (N,): where they are expected. `lawns`: on a side with hardly any curb,
    where the grass begins, and where there is neither, the concrete level with the asphalt."""
    n = len(p)
    out, lawn, pale = (Curbs(np.full(n, np.nan), np.full(n, np.nan)) for _ in range(3))
    walk = np.zeros((2, n), bool)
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
                for side, way in ((lawn.left, left[c]), (lawn.right, -left[c])):
                    got = read_lawn(patch, p[c], way, green)
                    side[a:b] = before_a_ditch(patch, p[c], way, got)[keep]
                for side, sure, way in ((pale.left, walk[0], left[c]),
                                        (pale.right, walk[1], -left[c])):  # fmt: skip
                    side[a:b], sure[a:b] = (v[keep] for v in read_pale(patch, p[c], way))
        if b == n:
            break
    if lawns:
        both = [_or_lawn(c, g) for c, g in ((out.left, lawn.left), (out.right, lawn.right))]
        of_lawn = (both[0] != out.left, both[1] != out.right)
        both = [_or_pale(*v) for v in zip(both, (pale.left, pale.right), walk, strict=True)]
        out = Curbs(*both, lawns=of_lawn)
    return out
