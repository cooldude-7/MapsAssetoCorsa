"""Laser-scan detail: roofs, trees and near ground from the lidar point clouds
(`geo.lidar`), on top of the HRDEM-based scenery (fail soft: without points nothing changes).

**What is read** (`load_lidar`): the octree to level `levels` (about 3.4 points/m2 in the
2023 survey, 1.4 in 2018) within `corridor_m` of the route's centreline, and to level
`near_levels` (about 10 / 5 points/m2) within `near_m`: the buildings and trees people see,
and the ground of the road's ditches and berms.

**Products** (`LidarScene`, AC XZ, 1 m cells keyed by a global integer id, sparse):

- ground: the mean of class 2 (ground) per cell; `ground_at(xz)` interpolates the 4 nearest
  cells within 5 m (inverse distance), NaN farther (under a big roof, outside the data);
- vegetation tops: the highest vegetation point per cell. Vegetation is classes 3/4/5 and,
  in a survey that classifies buildings (class 6 present in the tile, the 2023 GTA survey),
  class 1 too: there it holds trees, hedges, poles, wires and cars, never roofs. A survey
  without class 6 (Halton 2018) leaves roofs in class 1, so its tiles give no vegetation:
  the HRDEM canopy stays in charge there;
- roof points: class 6, and class 1 points 1.5 m above the ground in tiles without class 6.

**Roofs** (`fit_roof`, `roof_fit_fn` for `buildings.place_buildings(roof_fit=...)`): the roof
points inside the footprint eroded by 0.6 m, heights above the median lidar ground just
outside it, in the frame of the footprint's minimum rotated rectangle (u along the long
axis, v across; half sizes hl, hw). Four models, each a robust least-squares fit (three
rounds, points off by more than max(0.4 m, 3 MADs) left out):

- flat: h = e;
- gable, ridge along the long axis: h = r - k |v|; along the short axis: h = r - k |u|;
- hip (ridge along the long axis): h = e + k min(hw - |v|, hl - |u|).

The score is the RMS of the best 85 % of the residuals. A roof is flat when the flat score
is at most `flat_score_m` (0.25 m) and no slope explains 30 % of it, or when no
pitched model is valid and the flat score is at most `flat_max_score_m`. A pitched roof needs
a rise of `min_rise_m` to `max_rise_m`, a pitch of 8-60 degrees (a ridge across the long
axis only when the footprint is at most 1.5 times as long as wide: a longer one is a row of
front gables, which no single roof draws) and a score 8 % under the flat
score (`pitch_gain`; Oakville's hip roofs with cross gables score about 0.45 m against 0.7 m
flat); a hip must beat the better gable by 10 % (`hip_gain`). The best model is kept when its
score is at most `max_score_m` (complex houses are approximated by the closest of the three
shapes the mesh can draw); fewer than `min_points` points, under `min_coverage` of the
eroded footprint's 1 m cells seen, a ground that cannot be had or a bad score: `None`, and
the building keeps the current rules (municipal, HRDEM DSM, tags, defaults). Eave = the
model's height at the footprint's walls (gable: at +-hw, or +-hl across), ridge = eave + rise.

**Trees** (`canopy_fn`, `crown_fn` for `vegetation.place_trees`): the canopy height model is
vegetation tops minus `ground_at`, an empty cell filled with the mean of its non-empty
neighbours when at least 5 of the 8 are (a hole, not an edge; a lone pole never grows), 0
where the survey saw the cell and no vegetation stands (no tree on a roof, a car or a
lawn), NaN outside the classified coverage, where `canopy_fn` asks the HRDEM canopy. The
existing tree-top search, clearance rules (never on the road, bridges, buildings) and budgets
apply unchanged. Crown radius: along 8 rays from each tree top (0.5 m steps to 6.5 m), the
distance where the canopy falls under half the top height or climbs into a taller crown;
the median of the rays, NaN where the top is outside the vegetation data (`crown_fn`; the
nearest-neighbour rule applies there).

**Ground** (`ground_fn`): near terrain points (the 2 m lattice within `ground_band_m` of the
road edge) take the lidar ground plus the median datum offset to the DEM (measured once,
on the terrain's first batch of points), faded back to the DEM over `ground_blend_m`; a point
only moves where at least one lidar ground cell lies within 1.5 m (no interpolation across a
gap) and never by more than `ground_max_shift_m`. The road itself, its cut/fill batters and
the bridge logic (`geometry.terrain`) still clamp these heights afterwards, so the road
surface and decks never move. Measured on the test routes (2023 survey against HRDEM): p95
shift 4-5 cm, 20-52 of 74,000-100,000 near points moved more than 30 cm.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.buildings import ROOF_FLAT, ROOF_GABLED, ROOF_HIPPED
from driftmaps.geometry.lidar_signals import REACH_M, SignalArms

if TYPE_CHECKING:
    from pathlib import Path

    from driftmaps.geo.lidar import LidarPoints, LidarReader
    from driftmaps.geo.project import LocalProjection
    from driftmaps.geometry.curb_scan import CurbScan
    from driftmaps.geometry.road import RoadModel

__all__ = [
    "LIDAR_HEIGHT_SOURCE",
    "LidarDetail",
    "LidarOptions",
    "LidarScene",
    "RoofFit",
    "canopy_fn",
    "crown_fn",
    "fit_roof",
    "ground_fn",
    "load_lidar",
    "open_lidar",
    "roof_fit_fn",
]

log = logging.getLogger(__name__)

LIDAR_HEIGHT_SOURCE = "lidar_pc"  # Building.height_source of a roof fitted to the points
GROUND, BUILDING, BRIDGE, WATER = 2, 6, 17, 9
NOISE = (7, 18)
VEGETATION = (3, 4, 5)
_OFF, _M = 1 << 20, 1 << 21  # global cell ids: (ix + _OFF) * _M + (iz + _OFF)


@dataclass(frozen=True)
class LidarOptions:
    """Lidar detail switches and reach (module docstring)."""

    on: bool = True
    corridor_m: float = 160.0  # buildings and the near tree band (from the centreline + width)
    near_m: float = 45.0  # deeper octree level this close to the centreline
    levels: int = 2
    near_levels: int = 3
    buildings: bool = True
    trees: bool = True
    street_objects: bool = True  # poles, wires, lamps, small trees (geometry.lidar_objects)
    ground: bool = True
    ground_band_m: float = 30.0
    ground_blend_m: float = 10.0
    ground_max_shift_m: float = 3.0
    # Roof fit
    erode_m: float = 0.6
    min_points: int = 12
    min_density: float = 0.25  # points per m2 of the eroded footprint
    min_coverage: float = 0.45
    min_rise_m: float = 0.6
    max_rise_m: float = 9.0
    max_across_aspect: float = 1.5  # a ridge across the long axis only on a squarish footprint
    max_score_m: float = 0.8  # a pitched model off by more (trimmed RMS): unclear
    flat_score_m: float = 0.25  # a flat roof this even is flat
    flat_max_score_m: float = 0.35  # and never flat when rougher
    pitch_gain: float = 0.92  # a pitched model must beat the flat one by 8 %...
    hip_gain: float = 0.9  # ...and a hip the better gable by 10 %


def _ids(ix: np.ndarray, iz: np.ndarray) -> np.ndarray:
    return (ix.astype(np.int64) + _OFF) * _M + (iz.astype(np.int64) + _OFF)


def _cell_ids(xz: np.ndarray, cell: float = 1.0) -> np.ndarray:
    return _ids(np.floor(xz[:, 0] / cell), np.floor(xz[:, 1] / cell))


def _reduce(ids: np.ndarray, vals: np.ndarray, how: str) -> tuple[np.ndarray, np.ndarray]:
    """(sorted unique ids, per-id mean or max of vals)."""
    if len(ids) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    u, inv = np.unique(ids, return_inverse=True)
    if how == "mean":
        out = np.bincount(inv, weights=vals, minlength=len(u)) / np.bincount(inv, minlength=len(u))
    else:
        out = np.full(len(u), -np.inf)
        np.maximum.at(out, inv, vals)
    return u, out.astype(np.float32)


def _lookup(keys: np.ndarray, vals: np.ndarray, q: np.ndarray) -> np.ndarray:
    if len(keys) == 0:
        return np.full(len(q), np.nan)
    i = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
    return np.where(keys[i] == q, vals[i], np.nan)


@dataclass
class LidarScene:
    """The gridded lidar products of one build (module docstring)."""

    g_id: np.ndarray  # ground cells (sorted ids) and their mean height
    g_y: np.ndarray
    v_id: np.ndarray  # vegetation tops (classified tiles only)
    v_y: np.ndarray
    cov_id: np.ndarray  # 4 m cells a classified tile saw (any class)
    r_xz: np.ndarray  # roof points, sorted by their 4 m cell
    r_y: np.ndarray
    r_cid: np.ndarray
    points: int = 0
    tiles: list[str] = field(default_factory=list)
    years: list[int] = field(default_factory=list)
    stats: dict[str, object] = field(default_factory=dict)
    # Hook (geometry.lidar_objects): the unclassified points (class 1) themselves, until
    # `LidarDetail.street_objects` has read the poles, wires, lamps and small trees from them.
    loose: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list, repr=False)
    # Points per 4 m cell (any class), for `density`.
    n_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64), repr=False)
    n: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64), repr=False)
    _g_tree: cKDTree | None = field(default=None, repr=False)

    @classmethod
    def from_points(cls, pts: LidarPoints) -> LidarScene:
        """Grid the points (several tiles: `pts.tile` indexes `pts.tiles`)."""
        parts = []
        for k in range(max(len(pts.tiles), 1)):
            m = pts.tile == k
            if len(pts.tiles) == 0:
                m = np.ones(len(pts), bool)
            parts.append(
                dataclasses.replace(
                    pts,
                    xz=pts.xz[m],
                    y=pts.y[m],
                    cls=pts.cls[m],
                    tile=np.zeros(int(m.sum()), np.int16),
                    tiles=pts.tiles[k : k + 1],
                    tile_classes=pts.tile_classes[k : k + 1],
                )
            )
        return cls.from_tiles(parts)

    @classmethod
    def from_tiles(cls, tiles: Iterable[LidarPoints]) -> LidarScene:
        """Grid the points of each tile in turn (one tile's points in memory at a time)."""
        g_parts, v_parts, cov, roofs, names, years, n = [], [], [], [], [], set(), 0
        loose: list[tuple[np.ndarray, np.ndarray]] = []
        counts: list[tuple[np.ndarray, np.ndarray]] = []
        for pts in tiles:
            n += len(pts)
            names += [t.name for t in pts.tiles]
            years |= {t.year for t in pts.tiles}
            classified = any(BUILDING in s for s in pts.tile_classes)
            keep = ~np.isin(pts.cls, NOISE)
            xz, y, c = pts.xz[keep], pts.y[keep].astype(np.float64), pts.cls[keep]
            counts.append(np.unique(_cell_ids(xz, 4.0), return_counts=True))
            gm = c == GROUND
            gid = _cell_ids(xz[gm])
            u, inv = np.unique(gid, return_inverse=True)
            g_parts.append(
                (
                    u,
                    np.bincount(inv, weights=y[gm], minlength=len(u)),
                    np.bincount(inv, minlength=len(u)).astype(np.float64),
                )
            )
            veg = np.isin(c, VEGETATION) | ((c == 1) if classified else np.zeros(len(c), bool))
            v_parts.append(_reduce(_cell_ids(xz[veg]), y[veg], "max"))
            if classified:
                cov.append(np.unique(_cell_ids(xz, 4.0)))
                loose.append((xz[c == 1], y[c == 1].astype(np.float32)))
                roof = c == BUILDING
            else:  # roofs are in class 1 here: the points well off this tile's ground
                local = cls(u, (g_parts[-1][1] / np.maximum(g_parts[-1][2], 1)).astype(
                    np.float32), *(np.zeros(0),) * 3, np.zeros((0, 2)), np.zeros(0),
                    np.zeros(0, np.int64))  # fmt: skip
                roof = c == BUILDING
                one = np.flatnonzero(c == 1)
                if len(one):
                    g = local.ground_at(xz[one])
                    roof[one[np.isfinite(g) & (y[one] - g > 1.5)]] = True
            roofs.append((xz[roof], y[roof]))
        if g_parts:
            gid = np.concatenate([p[0] for p in g_parts])
            u, inv = np.unique(gid, return_inverse=True)
            sums = np.bincount(inv, weights=np.concatenate([p[1] for p in g_parts]))
            cnts = np.bincount(inv, weights=np.concatenate([p[2] for p in g_parts]))
            g_id, g_y = u, (sums / np.maximum(cnts, 1)).astype(np.float32)
            v_id, v_y = _reduce(np.concatenate([p[0] for p in v_parts]),
                                np.concatenate([p[1] for p in v_parts]), "max")  # fmt: skip
        else:
            g_id, g_y, v_id, v_y = (np.zeros(0, np.int64), np.zeros(0, np.float32)) * 2
        rxz = np.concatenate([r[0] for r in roofs]) if roofs else np.zeros((0, 2))
        ry = np.concatenate([r[1] for r in roofs]) if roofs else np.zeros(0)
        cid = _cell_ids(rxz, 4.0)
        order = np.argsort(cid, kind="stable")
        cov_id = np.unique(np.concatenate(cov)) if cov else np.zeros(0, np.int64)
        n_id, at = np.unique(np.concatenate([i for i, _ in counts] or [cov_id[:0]]),
                             return_inverse=True)  # fmt: skip
        per_cell = np.bincount(at, np.concatenate([k for _, k in counts] or [np.zeros(0)]))
        return cls(g_id, g_y, v_id, v_y, cov_id, rxz[order], ry[order], cid[order], points=n,
                   tiles=names, years=sorted(years), loose=loose,
                   n_id=n_id, n=per_cell)  # fmt: skip

    def density(self, centre: np.ndarray, radius: float) -> float:
        """Points per m2 (any class) round an XZ point."""
        g = np.arange(-math.floor(radius / 4.0), math.floor(radius / 4.0) + 1) * 4.0
        q = np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)
        q = q[np.hypot(q[:, 0], q[:, 1]) <= radius] + np.asarray(centre, np.float64)
        return float(np.nan_to_num(_lookup(self.n_id, self.n, _cell_ids(q, 4.0))).mean()) / 16.0

    # -- Ground -------------------------------------------------------------------------------

    def _ground_tree(self) -> cKDTree | None:
        if self._g_tree is None and len(self.g_id):
            ix = self.g_id // _M - _OFF
            iz = self.g_id % _M - _OFF
            self._g_tree = cKDTree(np.stack([ix + 0.5, iz + 0.5], axis=1))
        return self._g_tree

    def ground_at(self, xz: np.ndarray, radius: float = 5.0) -> np.ndarray:
        """Lidar ground height (survey datum) under XZ points; NaN with no ground cell within
        `radius`."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        tree = self._ground_tree()
        if tree is None or len(xz) == 0:
            return np.full(len(xz), np.nan)
        d, i = tree.query(xz, k=4, distance_upper_bound=radius)
        ok = np.isfinite(d)
        w = np.where(ok, 1.0 / np.maximum(d, 0.3) ** 2, 0.0)
        y = np.where(ok, self.g_y[np.minimum(i, len(self.g_y) - 1)], 0.0)
        sw = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(sw > 0, (w * y).sum(axis=1) / sw, np.nan)

    def ground_near(self, xz: np.ndarray, radius: float = 1.5) -> np.ndarray:
        """True where a lidar ground cell centre lies within `radius`."""
        tree = self._ground_tree()
        if tree is None or len(xz) == 0:
            return np.zeros(len(xz), bool)
        d, _ = tree.query(np.asarray(xz, np.float64).reshape(-1, 2), distance_upper_bound=radius)
        return np.isfinite(d)

    # -- Vegetation ---------------------------------------------------------------------------

    def chm(self, xz: np.ndarray) -> np.ndarray:
        """Vegetation height above the lidar ground: 0 where the classified survey saw the cell
        and no vegetation, NaN outside it (module docstring)."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        ix, iz = np.floor(xz[:, 0]), np.floor(xz[:, 1])
        top = _lookup(self.v_id, self.v_y, _ids(ix, iz))
        empty = np.isnan(top)
        if empty.any():
            s = np.zeros(int(empty.sum()))
            n = np.zeros(int(empty.sum()))
            for dx in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == 0 and dz == 0:
                        continue
                    v = _lookup(self.v_id, self.v_y, _ids(ix[empty] + dx, iz[empty] + dz))
                    ok = np.isfinite(v)
                    s[ok] += v[ok]
                    n[ok] += 1
            fill = np.where(n >= 5, s / np.maximum(n, 1), np.nan)
            top[empty] = fill
        g = self.ground_at(xz)
        h = np.clip(top - g, 0.0, None)
        covered = np.isin(_cell_ids(xz, 4.0), self.cov_id)
        out = np.where(covered, 0.0, np.nan)
        ok = covered & np.isfinite(h)
        out[ok] = h[ok]
        return out

    def crowns(self, xz: np.ndarray, height: np.ndarray) -> np.ndarray:
        """Crown radius (m) of trees topped at XZ points (module docstring); NaN outside the
        vegetation data."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        height = np.asarray(height, np.float64).reshape(-1)
        out = np.full(len(xz), np.nan)
        if len(xz) == 0:
            return out
        inside = np.isin(_cell_ids(xz, 4.0), self.cov_id)
        if not inside.any():
            return out
        a = np.radians(np.arange(8) * 45.0)
        rays = np.stack([np.cos(a), np.sin(a)], axis=1)
        steps = np.arange(1, 14) * 0.5
        p = xz[inside][:, None, None, :] + rays[None, :, None, :] * steps[None, None, :, None]
        prof = self.chm(p.reshape(-1, 2)).reshape(-1, 8, len(steps))
        h = height[inside][:, None, None]
        stop = ~np.isfinite(prof) | (prof < np.maximum(0.5 * h, 1.5)) | (prof > h + 0.5)
        first = np.where(stop.any(axis=2), stop.argmax(axis=2), len(steps))
        r = np.where(first > 0, steps[np.maximum(first - 1, 0)], 0.25)
        out[inside] = np.median(r, axis=1)
        return out

    # -- Roofs --------------------------------------------------------------------------------

    def roof_points(self, poly: shapely.Geometry) -> tuple[np.ndarray, np.ndarray]:
        """Roof points (XZ, Y) inside `poly`."""
        if len(self.r_cid) == 0 or poly.is_empty:
            return np.zeros((0, 2)), np.zeros(0)
        x0, z0, x1, z1 = poly.bounds
        ix = np.arange(math.floor(x0 / 4.0), math.floor(x1 / 4.0) + 1)
        iz = np.arange(math.floor(z0 / 4.0), math.floor(z1 / 4.0) + 1)
        gx, gz = np.meshgrid(ix, iz, indexing="ij")
        q = np.sort(_ids(gx.ravel(), gz.ravel()))
        lo = np.searchsorted(self.r_cid, q, side="left")
        hi = np.searchsorted(self.r_cid, q, side="right")
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi, strict=True) if b > a]
                             or [np.zeros(0, np.int64)])  # fmt: skip
        if len(idx) == 0:
            return np.zeros((0, 2)), np.zeros(0)
        xz, y = self.r_xz[idx], self.r_y[idx]
        m = shapely.contains_xy(poly, xz[:, 0], xz[:, 1])
        return xz[m], y[m]


@dataclass(frozen=True)
class RoofFit:
    """A roof measured from the points: `shape` (flat / gabled / hipped), `across` when the
    ridge runs along the footprint's SHORT axis, eave height and rise above the ground."""

    shape: str
    eave_h: float
    rise: float
    across: bool = False
    score_m: float = 0.0
    points: int = 0


def _robust(a: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, float]:
    """Robust least squares h ~ a @ x: (x, trimmed RMS of the best 85 % residuals)."""
    w = np.ones(len(h), bool)
    x = np.zeros(a.shape[1])
    for _ in range(3):
        if w.sum() < a.shape[1] + 2:
            break
        x, *_ = np.linalg.lstsq(a[w], h[w], rcond=None)
        res = h - a @ x
        mad = 1.4826 * float(np.median(np.abs(res[w] - np.median(res[w]))))
        w = np.abs(res) <= max(0.4, 3.0 * mad)
    res = np.sort(np.abs(h - a @ x))
    k = max(1, int(math.ceil(0.85 * len(res))))
    return x, float(np.sqrt(np.mean(res[:k] ** 2)))


def fit_roof(
    xz: np.ndarray,
    h: np.ndarray,
    frame: tuple[np.ndarray, np.ndarray, np.ndarray, float, float],
    area_m2: float,
    o: LidarOptions | None = None,
    stats: dict[str, int] | None = None,
) -> RoofFit | None:
    """Fit the roof models to points `xz` with heights `h` above the ground (module
    docstring). `frame` = (centre, long axis, short axis, half length, half width) of the
    footprint's minimum rotated rectangle; `area_m2` the eroded footprint the points come
    from. None when the points are too few or no model fits clearly."""
    o = o or LidarOptions()
    st = stats if stats is not None else {}

    def why(reason: str) -> None:
        st[reason] = st.get(reason, 0) + 1

    centre, la, sa, hl, hw = frame
    keep = h > 1.0
    xz, h = xz[keep], h[keep]
    if len(h) < max(o.min_points, o.min_density * area_m2):
        why("few_points")
        return None
    cells = len(np.unique(_cell_ids(xz)))
    if cells < o.min_coverage * area_m2:
        why("low_coverage")
        return None
    d = xz - centre
    u, v = d @ la, d @ sa
    one = np.ones(len(h))
    fits: dict[str, tuple[np.ndarray, float]] = {
        "flat": _robust(one[:, None], h),
        "gable": _robust(np.stack([one, -np.abs(v)], 1), h),
        "gable_x": _robust(np.stack([one, -np.abs(u)], 1), h),
    }
    if hl >= hw >= 2.5:
        fits["hip"] = _robust(np.stack([one, np.minimum(hw - np.abs(v), hl - np.abs(u))], 1), h)
    flat_x, flat_s = fits["flat"]

    def pitched(name: str) -> tuple[float, float, float] | None:
        """(score, eave, rise) of a valid pitched fit."""
        if name not in fits:
            return None
        x, s = fits[name]
        k = float(x[1])
        half = hl if name == "gable_x" else hw
        if name == "hip":
            eave, rise = float(x[0]), k * hw
        else:
            rise = k * half
            eave = float(x[0]) - rise
        pitch = math.degrees(math.atan(max(k, 0.0)))
        if rise < o.min_rise_m or rise > o.max_rise_m or not 8.0 <= pitch <= 60.0:
            return None
        if name == "gable_x" and hl > o.max_across_aspect * hw:
            return None  # a long row "gabled across" is a row of front gables: not one roof
        return s, eave, rise

    cand = {n: p for n in ("gable", "gable_x", "hip") if (p := pitched(n)) is not None}
    best = None
    if cand:
        gname = min((n for n in cand if n != "hip"), key=lambda n: cand[n][0], default=None)
        best = gname
        if "hip" in cand and (gname is None or cand["hip"][0] < o.hip_gain * cand[gname][0]):
            best = "hip"
    flat_clear = flat_s <= o.flat_score_m and (best is None or cand[best][0] > 0.7 * flat_s)
    if best is not None and not flat_clear and cand[best][0] >= o.pitch_gain * flat_s:
        best = None  # the slopes explain nothing the flat roof does not
    if best is None or flat_clear:
        if flat_s > o.flat_max_score_m:
            why("unclear")
            return None
        eave = float(flat_x[0])
        if eave < 1.8:
            why("low")
            return None
        return RoofFit(ROOF_FLAT, eave, 0.0, False, flat_s, len(h))
    s, eave, rise = cand[best]
    if s > o.max_score_m:
        why("unclear")
        return None
    if eave < 1.8:
        why("low")
        return None
    shape = ROOF_HIPPED if best == "hip" else ROOF_GABLED
    return RoofFit(shape, eave, rise, best == "gable_x", s, len(h))


def roof_fit_fn(scene: LidarScene, o: LidarOptions | None = None, stats: dict | None = None):
    """A `place_buildings(roof_fit=...)` callback: (footprint, XZ polygon, frame) -> RoofFit or
    None. `stats` collects the counts by outcome."""
    o = o or LidarOptions()
    st = stats if stats is not None else {}

    def fit(fp, poly: shapely.Polygon, frame) -> RoofFit | None:
        inner = poly.buffer(-o.erode_m)
        if inner.is_empty or inner.area < 0.4 * poly.area:
            inner = poly
        xz, y = scene.roof_points(inner)
        ring = poly.buffer(1.5).exterior
        n = max(8, int(ring.length))
        ring_xz = shapely.get_coordinates(
            shapely.line_interpolate_point(ring, np.linspace(0.0, 1.0, n, endpoint=False),
                                           normalized=True))  # fmt: skip
        g = scene.ground_at(ring_xz, radius=3.0)
        g = g[np.isfinite(g)]
        if len(g) < 3:
            st["no_ground"] = st.get("no_ground", 0) + 1
            return None
        got = fit_roof(xz, y - float(np.median(g)), frame, float(inner.area), o, st)
        if got is not None:
            st[got.shape + ("_across" if got.across else "")] = (
                st.get(got.shape + ("_across" if got.across else ""), 0) + 1)  # fmt: skip
        return got

    def heights(area: shapely.Geometry) -> np.ndarray:  # Hook: geometry.house_shapes
        """The roof points' heights above the lidar ground around `area`."""
        xz, y = scene.roof_points(area)
        c = shapely.get_coordinates(area.buffer(4.0).simplify(1.0))
        g = scene.ground_at(c, radius=4.0)
        g = g[np.isfinite(g)]
        return y - float(np.median(g)) if len(g) and len(y) else np.zeros(0)

    fit.heights = heights
    return fit


def canopy_fn(scene: LidarScene, fallback: Callable[[np.ndarray], np.ndarray] | None):
    """A tree `CanopyFn`: the lidar vegetation CHM, the `fallback` (HRDEM) where it has none.
    Keeps the fallback's `attributions`."""

    class _Canopy:
        def __call__(self, xz: np.ndarray) -> np.ndarray:
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            out = scene.chm(xz)
            gap = np.isnan(out)
            if gap.any() and fallback is not None:
                out[gap] = np.asarray(fallback(xz[gap]), np.float64).reshape(-1)
            self.lidar_cells += int((~gap).sum())
            return out

        lidar_cells = 0

        @property
        def attributions(self) -> list[str]:
            return list(getattr(fallback, "attributions", None) or [])

    return _Canopy()


def crown_fn(scene: LidarScene) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    return scene.crowns


def ground_fn(
    scene: LidarScene,
    dem_fn: Callable[[np.ndarray, bool], np.ndarray],
    edge_distance: Callable[[np.ndarray], np.ndarray],
    o: LidarOptions | None = None,
    stats: dict | None = None,
) -> Callable[[np.ndarray, bool], np.ndarray]:
    """A terrain `height_fn(xz, far)`: the DEM, with the lidar ground near the road (module
    docstring). `edge_distance(xz)` is the distance beyond the road's footprint edge."""
    o = o or LidarOptions()
    st = stats if stats is not None else {}
    reach = o.ground_band_m + o.ground_blend_m

    def fn(xz: np.ndarray, far: bool) -> np.ndarray:
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        z = np.asarray(dem_fn(xz, far), np.float64)
        if far or len(xz) == 0:
            return z
        d = edge_distance(xz)
        near = np.flatnonzero((d <= reach) & np.isfinite(z))
        if len(near) == 0:
            return z
        hit = scene.ground_near(xz[near])
        near = near[hit]
        g = scene.ground_at(xz[near], radius=2.0)
        ok = np.isfinite(g)
        near, g = near[ok], g[ok]
        if "datum_offset_m" not in st:  # once, from the first call with enough points
            if len(near) < 50:
                return z
            st["datum_offset_m"] = float(np.median(z[near] - g))
        if len(near) == 0:
            return z
        offset = float(st["datum_offset_m"])
        shift = np.clip(g + offset - z[near], -o.ground_max_shift_m, o.ground_max_shift_m)
        w = np.clip((reach - d[near]) / max(o.ground_blend_m, 1e-6), 0.0, 1.0)
        z = z.copy()
        z[near] += w * shift
        moved = np.abs(w * shift)
        st["points"] = int(st.get("points", 0)) + len(near)
        st["moved_over_30cm"] = int(st.get("moved_over_30cm", 0)) + int((moved > 0.3).sum())
        st["max_shift_m"] = round(max(float(st.get("max_shift_m", 0.0)), float(moved.max())), 2)
        st["p95_shift_m"] = round(float(np.percentile(moved, 95)), 2)
        return z

    return fn


def _areas(model: RoadModel, o: LidarOptions) -> list[tuple[shapely.Geometry, int]]:
    line = shapely.LineString(model.centre[:, [0, 2]])
    half = float(np.max(model.outer)) if len(model.outer) else 6.0
    far = line.buffer(half + o.corridor_m, quad_segs=4)
    near = line.buffer(half + o.near_m, quad_segs=4)
    return [(far.simplify(2.0), o.levels), (near.simplify(1.0), o.near_levels)]


def load_lidar(
    model: RoadModel,
    projection: LocalProjection,
    cache_dir: Path | None,
    o: LidarOptions | None = None,
    *,
    offline: bool = False,
    reader: LidarReader | None = None,
) -> LidarScene:
    """Read the corridor's points and grid them. Raises `geo.lidar.LidarError` (no coverage,
    offline, server down)."""
    import time

    from driftmaps.geo.lidar import LidarReader

    o = o or LidarOptions()
    t0 = time.perf_counter()
    rd = reader or LidarReader(projection, cache_dir, offline=offline)
    scene = LidarScene.from_tiles(rd.iter_tiles(_areas(model, o)))
    t1 = time.perf_counter()
    scene.stats = {
        "tiles": len(scene.tiles),
        "surveys": scene.years,
        "points": scene.points,
        "requests": rd.requests,
        "cached": rd.cached,
        "downloaded_mb": round(rd.bytes / 1e6, 1),
        "seconds": round(t1 - t0, 1),
        "ground_cells": len(scene.g_id),
        "vegetation_cells": len(scene.v_id),
        "roof_points": len(scene.r_y),
    }
    return scene


class LidarDetail:
    """What a build uses from the lidar (`open_lidar`): hooks for the terrain, buildings and
    trees, and the stats for the summary."""

    def __init__(self, scene: LidarScene, o: LidarOptions) -> None:
        self.scene, self.o = scene, o
        self.roof_stats: dict[str, int] = {}
        self.ground_stats: dict[str, object] = {}
        self.canopy = None
        self._objects = None  # `street_objects`
        self.seen_cars = None  # geometry.parked_cars.SeenCars, filled by `street_objects`
        self._centre: cKDTree | None = None  # the route's centreline (`dense`)

    def terrain_fn(self, dem_fn, model: RoadModel):
        """The terrain `height_fn` with the lidar ground near the road (`ground_fn`)."""
        if not self.o.ground:
            return dem_fn
        centre = model.centre[:, [0, 2]]
        tree = cKDTree(centre)
        outer = np.asarray(model.outer, np.float64)

        def edge_distance(xz: np.ndarray) -> np.ndarray:
            d, i = tree.query(xz)
            return d - outer[i]

        return ground_fn(self.scene, dem_fn, edge_distance, self.o, self.ground_stats)

    def signal_arms(self) -> SignalArms | None:
        """The traffic light arms in the points (before `street_objects` lets them go)."""
        return SignalArms.from_scene(self.scene)

    def roof_fit(self):
        return roof_fit_fn(self.scene, self.o, self.roof_stats) if self.o.buildings else None

    def street_objects(self, roads: np.ndarray):
        """Hook: poles, wires, lamps and small crowns beside the roads (`roads` (K, 2) centre
        points), from `geometry.lidar_objects`; takes the wires, poles and lamps out of the
        vegetation tops. None without unclassified points or with trees and poles off."""
        from driftmaps.geometry.lidar_objects import objects_from_scene

        if self.scene.loose:  # hook: where the survey saw parked cars
            from driftmaps.geometry.parked_cars import SeenCars

            self.seen_cars = SeenCars.from_scene(self.scene, roads)
        if self._objects is None and self.o.street_objects:
            self._objects = objects_from_scene(self.scene, roads)
        self.scene.loose = []
        return self._objects

    def covered(self, xz: np.ndarray) -> np.ndarray:
        """True where the classified survey saw the place and its points were read."""
        if self._objects is None:
            return np.zeros(len(xz), bool)
        ids, have = _cell_ids(np.asarray(xz, np.float64), 4.0), self.scene.cov_id  # sorted
        if not len(have):
            return np.zeros(len(ids), bool)
        return have[np.minimum(np.searchsorted(have, ids), len(have) - 1)] == ids

    def dense(self, xz: np.ndarray) -> np.ndarray:
        """True within the deeper octree level's reach of the route (`near_m`), where a post or
        a lamp head always has several points."""
        xz = np.asarray(xz, np.float64)
        if self._centre is None:
            return np.zeros(len(xz), bool)
        return self.covered(xz) & (self._centre.query(xz)[0] < self.o.near_m - 8.0)

    def tree_canopy(self, fallback):
        if not self.o.trees or len(self.scene.v_id) == 0:
            return fallback
        self.canopy = canopy_fn(self.scene, fallback)
        return self.canopy

    def crowns(self):
        return crown_fn(self.scene) if self.o.trees and len(self.scene.v_id) else None

    def stats(self, buildings=(), trees=None) -> dict[str, object]:
        out = dict(self.scene.stats)
        fitted = [b for b in buildings if b.height_source == LIDAR_HEIGHT_SOURCE]
        kinds: dict[str, int] = {}
        for b in fitted:
            k = b.roof.shape
            if b.roof.shape == ROOF_GABLED and b.roof.half_length < b.roof.half_width:
                k += "_across"
            kinds[k] = kinds.get(k, 0) + 1
        out["roofs"] = {"fitted": len(fitted), "of": len(buildings), "shapes": kinds,
                        "not_fitted": {k: v for k, v in sorted(self.roof_stats.items())
                                       if k in ("few_points", "low_coverage", "unclear", "low",
                                                "no_ground")}}  # fmt: skip
        if trees is not None and len(trees) and self.canopy is not None:
            out["trees_in_lidar"] = int(np.isin(_cell_ids(trees.xz, 4.0), self.scene.cov_id).sum())
        if self.ground_stats:
            out["ground"] = dict(self.ground_stats)
        return out


def junction_lights(
    xz: np.ndarray, projection: LocalProjection, cache_dir: Path | None,
    o: LidarOptions | None = None, *, offline: bool = False, reader: LidarReader | None = None,
) -> SignalArms | None:  # fmt: skip
    """Only the points round the junctions `xz` (K, 2), for their traffic lights; None when they
    cannot be had (`open_lidar` says why)."""
    from driftmaps.geo.lidar import LidarError, LidarReader

    o = o or LidarOptions()
    if not o.on or not len(xz):
        return None
    round_them = shapely.union_all(shapely.buffer(shapely.points(xz), REACH_M + 2.0, quad_segs=4))
    try:
        rd = reader or LidarReader(projection, cache_dir, offline=offline)
        scene = LidarScene.from_tiles(rd.iter_tiles([(round_them, o.near_levels)]))
    except (LidarError, OSError, ValueError, RuntimeError, MemoryError) as e:
        log.info("no laser scan for the traffic lights: %s", e)
        return None
    return SignalArms.from_scene(scene)


def open_curbs(
    projection: LocalProjection, cache_dir: Path | None, o: LidarOptions | None = None,
    *, offline: bool = False, reader: LidarReader | None = None,
) -> CurbScan | None:  # fmt: skip
    """The scan for the curbs (`curb_scan`), read junction by junction; None: switched off."""
    from driftmaps.geo.lidar import LidarReader
    from driftmaps.geometry import curb_scan

    if not (o or LidarOptions()).on:
        return None
    return curb_scan.CurbScan(reader or LidarReader(projection, cache_dir, offline=offline))


def open_lidar(
    model: RoadModel,
    projection: LocalProjection,
    cache_dir: Path | None,
    o: LidarOptions | None = None,
    *,
    offline: bool = False,
    reader: LidarReader | None = None,
) -> LidarDetail | None:
    """The build's lidar detail, or None: switched off, no coverage (silently), or the data
    cannot be had (with a warning; the build keeps its HRDEM heights and trees)."""
    import warnings

    from driftmaps.geo.lidar import LidarBlocked, LidarError, LidarNoCoverage

    o = o or LidarOptions()
    if not o.on:
        return None
    try:
        scene = load_lidar(model, projection, cache_dir, o, offline=offline, reader=reader)
    except (LidarNoCoverage, LidarBlocked):  # outside the surveys; tests without a network
        return None
    except (LidarError, OSError, ValueError, RuntimeError, MemoryError) as e:
        warnings.warn(f"lidar point clouds unavailable ({str(e)[:160]}); buildings and trees "
                      "keep the elevation-model heights", stacklevel=2)  # fmt: skip
        return None
    detail = LidarDetail(scene, o)
    detail._centre = cKDTree(model.centre[:, [0, 2]])
    return detail
