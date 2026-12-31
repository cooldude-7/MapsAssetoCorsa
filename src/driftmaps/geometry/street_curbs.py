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
from scipy.ndimage import binary_opening, uniform_filter1d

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
FACE_M = 0.33  # gutter, between the asphalt and the curb's face


Green = Callable[[np.ndarray], np.ndarray]


@dataclass
class Curbs:
    """Per row: the curb's face, metres from the line to its left and right (> 0), NaN where
    none was seen."""

    left: np.ndarray
    right: np.ndarray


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
    seen &= ~grass
    run = np.ones(int(RUN_M / ROW_M), bool)
    seen = binary_opening(seen, run)
    return np.where(seen, out, np.nan)


def beside(line: np.ndarray) -> shapely.Geometry:
    """The ground that `read_curbs` needs along a street's `line` (N, 2)."""
    return shapely.LineString(line).simplify(0.5).buffer(SIDE_M, quad_segs=2)


def read_curbs(scan: CurbScan, p: np.ndarray, left: np.ndarray, want_l: np.ndarray,
               want_r: np.ndarray, green: Green | None = None) -> Curbs:  # fmt: skip
    """The curbs of a street with the points `p` (N, 2) every `ROW_M` and unit vectors `left`;
    `want_l`, `want_r` (N,): where they are expected."""
    n = len(p)
    out = Curbs(np.full(n, np.nan), np.full(n, np.nan))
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
        if b == n:
            break
    return out
