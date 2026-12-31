"""Curbs from the laser scan.

At full density the survey has 15-35 points per square metre: a curb, 15 cm high, stands out as
a step in the ground, also under trees, in the shade and behind parked cars (which the survey
has classed away). The photo knows colours; this knows where the road ends."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, map_coordinates

from driftmaps.parallel import pool

log = logging.getLogger(__name__)

CELL_M = 0.15
SMOOTH = 1.1  # cells
AHEAD = 4  # junctions read at the same time
LEVEL = 9  # of the point cloud's octree: everything
GROUND = 2
BRIDGE = 17
POINTS_LEAST = 5.0  # per square metre, or a curb cannot be told
NEAR_M, FAR_M = 0.12, 0.5  # the ground is compared this far on either side of a place
STEP_NONE_M, STEP_SURE_M = 0.035, 0.09


@dataclass
class Patch:
    """The ground on a grid of `CELL_M` from the corner `origin`: `height` in metres, NaN where
    the scan has none (a building, a car), and `light`, how brightly it shines back (0-1)."""

    origin: np.ndarray
    height: np.ndarray
    light: np.ndarray

    def _at(self, grid: np.ndarray, xz: np.ndarray) -> np.ndarray:
        ij = (np.asarray(xz, float) - self.origin) / CELL_M - 0.5
        got = map_coordinates(grid, [ij[..., 1], ij[..., 0]], order=1, cval=np.nan)
        return got

    def heights(self, xz: np.ndarray) -> np.ndarray:
        return self._at(self.height, xz)

    def lights(self, xz: np.ndarray) -> np.ndarray:
        return self._at(self.light, xz)


def grid(xz: np.ndarray, y: np.ndarray, light: np.ndarray, centre, half_m: float) -> Patch | None:
    """The ground points `xz` (N, 2) with heights and brightness as a `Patch`."""
    origin = np.asarray(centre, float) - half_m
    n = int(np.ceil(2 * half_m / CELL_M))
    ij = np.floor((xz - origin) / CELL_M).astype(int)
    ok = ((ij >= 0) & (ij < n)).all(axis=1)
    if ok.sum() < POINTS_LEAST * (2 * half_m) ** 2 * 0.5:
        return None
    flat, base = ij[ok, 1] * n + ij[ok, 0], float(np.median(y[ok]))
    count = np.bincount(flat, minlength=n * n).reshape(n, n).astype(float)
    weight = gaussian_filter(count, SMOOTH)
    out = []
    for v in (y[ok] - base, light[ok].astype(float) / 65535.0):
        total = gaussian_filter(np.bincount(flat, v, n * n).reshape(n, n), SMOOTH)
        out.append(np.where(weight > 0.02, total / np.maximum(weight, 1e-6), np.nan))
    return Patch(origin, out[0] + base, out[1])


class CurbScan:
    """The scan round places, read when asked for (`reader`: a `geo.lidar.LidarReader`)."""

    def __init__(self, reader) -> None:
        self.reader = reader
        self.failed = ""

    def patch(self, centre, half_m: float) -> Patch | None:
        """None where there is no scan, or not enough of it."""
        from driftmaps.geo.lidar import LidarError, LidarNoCoverage

        centre = np.asarray(centre, float)
        if self.failed:
            return None
        try:
            p = self.reader.points([(shapely.box(*(centre - half_m), *(centre + half_m)), LEVEL)])
        except LidarNoCoverage:
            return None
        except (LidarError, OSError, ValueError, RuntimeError, MemoryError) as e:
            self.failed = str(e)[:160]
            log.info("no laser scan for the curbs: %s", self.failed)
            return None
        ground = np.isin(p.cls, (GROUND, BRIDGE))
        if len(p.intensity) != len(p.y) or not ground.any():
            return None
        return grid(p.xz[ground], p.y[ground], p.intensity[ground], centre, half_m)

    def patches(self, places: Sequence[tuple[np.ndarray, float]]) -> Iterator[Patch | None]:
        """`patch` of each (centre, half width), in order; the next few are read meanwhile."""
        with pool(AHEAD) as ex:
            waiting = deque()
            for at in places:
                waiting.append(ex.submit(self.patch, *at))
                if len(waiting) > AHEAD:
                    yield waiting.popleft().result()
            while waiting:
                yield waiting.popleft().result()


def steps(
    heights: Callable[[np.ndarray], np.ndarray], p: np.ndarray, normal: np.ndarray,
    across: np.ndarray, average: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:  # fmt: skip
    """(N, K) in metres: how much higher the ground is just outside the place `across[k]` along
    `normal[i]` from `p[i]` than just inside it. `average` smooths profiles along the curb."""
    d = across[1] - across[0]
    far = np.arange(across[0] - FAR_M - d, across[-1] + FAR_M + 1.5 * d, d)
    h = heights(p[:, None] + normal[:, None] * far[None, :, None])
    known = np.isfinite(h)
    # Relative to each profile's own level, so that a road's slope does not smear the average.
    some = known.any(axis=1)
    level = np.zeros((len(h), 1))
    level[some, 0] = np.nanmedian(h[some], axis=1)
    h = np.where(known, h - level, 0.0)
    w = average(known.astype(float))
    h = average(h) / np.maximum(w, 1e-6)
    cum, cnt = (np.pad(np.cumsum(v, axis=1), ((0, 0), (1, 0))) for v in (h * (w > 0.3), w > 0.3))
    at = np.round((across - far[0]) / d).astype(int)
    n0, n1 = int(round(NEAR_M / d)), int(round(FAR_M / d))
    lo = (cum[:, at - n0 + 1] - cum[:, at - n1], cnt[:, at - n0 + 1] - cnt[:, at - n1])
    hi = (cum[:, at + n1 + 1] - cum[:, at + n0], cnt[:, at + n1 + 1] - cnt[:, at + n0])
    both = (lo[1] > 0) & (hi[1] > 0)
    return np.where(both, hi[0] / np.maximum(hi[1], 1) - lo[0] / np.maximum(lo[1], 1), 0.0)


def curbness(step: np.ndarray) -> np.ndarray:
    """0 (none) to 1 (a curb) for heights of `steps`; only its sharpest place in a profile."""
    v = np.clip((step - STEP_NONE_M) / (STEP_SURE_M - STEP_NONE_M), 0.0, 1.0)
    side = np.pad(step, ((0, 0), (1, 1)), constant_values=-np.inf)
    return v * ((step >= side[:, :-2]) & (step > side[:, 2:]))
