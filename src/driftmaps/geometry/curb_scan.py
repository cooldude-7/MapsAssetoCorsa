"""Curbs from the laser scan.

At full density the survey has 15-35 points per square metre: a curb, 15 cm high, stands out as
a step in the ground, also under trees, in the shade and behind parked cars (which the survey
has classed away). The photo knows colours; this knows where the road ends."""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_opening,
    find_objects,
    gaussian_filter,
    label,
    map_coordinates,
    maximum_filter,
    median_filter,
    minimum_filter,
)
from scipy.signal import savgol_filter

from driftmaps.parallel import pool

log = logging.getLogger(__name__)

CELL_M = 0.15
SMOOTH = 1.1  # cells
AHEAD = 4  # junctions read at the same time
BLOCK = 200  # cells: 30 m
GROUP = 5  # blocks each way that are read in one go
LEVEL = 9  # of the point cloud's octree: everything
GROUND = 2
BRIDGE = 17
POINTS_LEAST = 5.0  # per square metre, or a curb cannot be told
NEAR_M, FAR_M = 0.12, 0.5  # the ground is compared this far on either side of a place
CAR_M2, CAR_FOOT_M = 2.0, 0.45  # a hole in the ground as big as a car, and what is round it
HOLE_M2, HOLE_BESIDE_M = (0.15, 15.0), 0.6  # a hole on an island, and how near it is to it
HOLE_ROUNDS, HOLE_NEXT_M = 3, 1.2  # ... and how near one in line with a long island
HOLE_ROUND_M2, ROUND_IN, ROUND = 120.0, 0.8, 0.8  # the trees in the middle of a round island
HOLE_WIDE_M, HOLE_IN = 1.2, 0.6  # narrower than any car; or with so much of it in a median
# An island's end that slopes down: so much longer than wide, up to so far, and over the lanes.
IN_LINE = 0.97  # the cosine between two directions that are the same
NOSE_LONG, NOSE_MOST_M, NOSE_LEAST_M, NOSE_BLUR_M = 2.0, 6.0, 0.6, 0.3
NOSE_UP_M, NOSE_PALE = 0.015, 0.04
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

    def cells(self) -> tuple[np.ndarray, np.ndarray]:
        """The x and z of the grid's cells, as `np.meshgrid` gives them."""
        n, m = self.height.shape
        x, z = (o + (np.arange(k) + 0.5) * CELL_M for o, k in zip(self.origin, (m, n), strict=True))
        return tuple(np.meshgrid(x, z))

    def heights(self, xz: np.ndarray) -> np.ndarray:
        return self._at(self.height, xz)

    def lights(self, xz: np.ndarray) -> np.ndarray:
        return self._at(self.light, xz)


def grid(xz: np.ndarray, y: np.ndarray, light: np.ndarray, centre, half_m: float) -> Patch | None:
    """The ground points `xz` (N, 2) with heights and brightness as a `Patch`."""
    origin = np.asarray(centre, float) - half_m
    n = int(np.ceil(2 * half_m / CELL_M))
    return _patch(origin, *_sums(xz, y, light, origin, n), (2 * half_m) ** 2)


def _sums(xz, y, light, origin, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per cell of an `n` x `n` grid from `origin`: how many points, their mean height and
    brightness (0 where there is none)."""
    ij = np.floor((xz - origin) / CELL_M).astype(int)
    ok = ((ij >= 0) & (ij < n)).all(axis=1)
    flat = ij[ok, 1] * n + ij[ok, 0]
    count = np.bincount(flat, minlength=n * n)
    many = np.maximum(count, 1)
    h, b = (np.bincount(flat, v[ok].astype(float), n * n) / many for v in (y, light))
    return (np.minimum(count, 255).astype(np.uint8).reshape(n, n),
            h.astype(np.float32).reshape(n, n), b.astype(np.uint16).reshape(n, n))  # fmt: skip


def _patch(origin, count, height, light, area: float) -> Patch | None:
    if count.sum() < POINTS_LEAST * area * 0.5:
        return None
    base = float(np.median(height[count > 0]))
    weight = gaussian_filter(count.astype(float), SMOOTH)
    # The ground at the foot of a parked car reads as a step: it goes with the car.
    runs, _ = label(weight <= 0.02)
    size = np.bincount(runs.ravel())
    size[0] = 0
    hole = binary_dilation((size > CAR_M2 / CELL_M**2)[runs], iterations=round(CAR_FOOT_M / CELL_M))
    weight = np.where(hole, 0.0, weight)
    out = []
    for v in (np.where(count > 0, height - base, 0.0), light / 65535.0):
        total = gaussian_filter(v * count, SMOOTH)
        out.append(np.where(weight > 0.02, total / np.maximum(weight, 1e-6), np.nan))
    return Patch(np.asarray(origin, float), out[0] + base, out[1])


class CurbScan:
    """The scan round places, read when asked for (`reader`: a `geo.lidar.LidarReader`). It is
    kept as blocks of `BLOCK` x `BLOCK` cells, so what a street has read its corners do not."""

    def __init__(self, reader) -> None:
        self.reader = reader
        self.failed = ""
        self.blocks: dict[tuple[int, int], tuple | None] = {}
        self._lock = threading.Lock()

    def load(self, area: shapely.Geometry) -> None:
        """Reads the blocks that meet `area` and are not there yet, side by side."""
        keys = [k for k in _blocks_of(area) if k not in self.blocks]
        groups: dict[tuple[int, int], list] = {}
        for k in keys:
            groups.setdefault((k[0] // GROUP, k[1] // GROUP), []).append(k)
        if len(groups) == 1:
            self._read(keys)
        elif groups:
            with pool(AHEAD) as ex:
                list(ex.map(self._read, groups.values()))

    def _read(self, keys: list[tuple[int, int]]) -> None:
        from driftmaps.geo.lidar import LidarError, LidarNoCoverage

        with self._lock:
            keys = [k for k in keys if k not in self.blocks]
        if not keys or self.failed:
            return
        size = BLOCK * CELL_M
        boxes = [shapely.box(i * size, j * size, (i + 1) * size, (j + 1) * size) for i, j in keys]
        got: dict[tuple[int, int], tuple | None] = dict.fromkeys(keys)
        try:
            p = self.reader.points([(shapely.union_all(boxes), LEVEL)])
            ground = np.isin(p.cls, (GROUND, BRIDGE))
            if len(p.intensity) == len(p.y) and ground.any():
                xz, y, light = p.xz[ground], p.y[ground], p.intensity[ground]
                at = np.floor(xz / size).astype(int)
                for k in keys:
                    here = (at == k).all(axis=1)
                    if here.any():
                        got[k] = _sums(xz[here], y[here], light[here], np.array(k) * size, BLOCK)
        except LidarNoCoverage:
            pass
        except (LidarError, OSError, ValueError, RuntimeError, MemoryError) as e:
            self.failed = str(e)[:160]
            log.info("no laser scan for the curbs: %s", self.failed)
            return
        with self._lock:
            self.blocks.update(got)

    def patch(self, centre, half_m: float, along: shapely.Geometry | None = None) -> Patch | None:
        """None where there is no scan, or not enough of it. `along`: only this part of the
        square is needed."""
        centre = np.asarray(centre, float)
        lo = np.floor((centre - half_m) / CELL_M).astype(int)
        n = int(np.ceil(2 * half_m / CELL_M))
        area = shapely.box(*(lo * CELL_M), *((lo + n) * CELL_M))
        need = area if along is None else along
        self.load(need)
        cells = 0
        out = np.zeros((n, n), np.uint8), np.zeros((n, n), np.float32), np.zeros((n, n), np.uint16)
        for k in _blocks_of(area):
            block = self.blocks.get(k)
            if block is None:
                continue
            at = np.array(k) * BLOCK - lo  # the block's first cell in the patch
            a, b = np.maximum(at, 0), np.minimum(at + BLOCK, n)
            if (b <= a).any():
                continue
            cells += int(np.prod(b - a))
            to = slice(a[1], b[1]), slice(a[0], b[0])
            of = slice(a[1] - at[1], b[1] - at[1]), slice(a[0] - at[0], b[0] - at[0])
            for whole, part in zip(out, block, strict=True):
                whole[to] = part[of]
        return _patch(lo * CELL_M, *out, max(cells * CELL_M**2, 0.3 * need.area))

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


def _blocks_of(area: shapely.Geometry) -> list[tuple[int, int]]:
    size = BLOCK * CELL_M
    x0, z0, x1, z1 = area.bounds
    i, j = (np.arange(int(np.floor(a / size)), int(np.floor(b / size - 1e-9)) + 1)
            for a, b in ((x0, x1), (z0, z1)))  # fmt: skip
    i, j = (v.ravel() for v in np.meshgrid(i, j))
    meet = shapely.intersects(area, shapely.box(i * size, j * size, (i + 1) * size, (j + 1) * size))
    return list(zip(i[meet].tolist(), j[meet].tolist(), strict=True))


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


ROAD_SMOOTH_M = (3.0, 6.0)
NEAR_ROAD_M = 1.2
CURB_SLOPE = 0.16  # no road is that steep over half a metre
RIM_M = 0.45  # across an island's edge the ground ...
RIM_STEP_M = 0.075  # ... rises by this much ...
LONG_M, LONG_STEP_M = 15.0, 0.05  # a median: nothing on a road is this long and has two low steps
RING_M, RINGED_MOST_M2 = 1.5, 400.0  # ground with a curb all round: the road beyond, its size
RIM_SHARE = 0.6  # ... along this much of it
DISHED_M, DISH_WIDE_M = 0.035, 1.8  # the middle of a low median, between its curbs
RAISED_M = 0.055  # above the road beside it: something with a curb round it
ISLAND_LEAST_M2 = 2.5
CUT_M = 0.9  # two islands end to end and nearer than this are one
ISLAND_THIN_M = 0.5
ISLAND_FOOT_M = 0.15  # the outline found is this far inside the curb's foot
HULL_SHARE = 0.62
ROUND_M, ROUND_LEAST_M, ROUND_LOST_M = 0.5, 0.1, 0.5
SIDES_LONG_M, SIDES_SMOOTH_M = 14.0, 12.0  # a median's sides are lines fitted over so much
FREE_SHARE = 0.6  # as much of an island lies in the road; land goes on beside it
LAND_M = 0.10
BESIDE_M = 1.3
EDGE_M = 0.45  # what is raised this near the road's own edge belongs to the edge


def raised(patch: Patch, paved: shapely.Geometry) -> tuple[np.ndarray, np.ndarray]:
    """(height over the road surface, on the patch's grid; which cells lie in `paved`)."""
    h = patch.height
    inside = shapely.contains_xy(paved, *patch.cells()) & np.isfinite(h)
    level = float(np.median(h[inside])) if inside.any() else 0.0
    f = np.where(np.isfinite(h), h - level, 0.0)
    dz, dx = np.gradient(f, CELL_M)
    steep = binary_dilation(np.hypot(dx, dz) > CURB_SLOPE, iterations=2)
    ringed = _ringed(f, inside & ~steep)
    flat = inside & ~steep & ~ringed
    road, over = flat, np.zeros(h.shape)
    for _ in range(3):
        over = f - _surface(f, road)
        road = flat & (over < RAISED_M)
    # A road is domed: near by it is known best, once what stands on it is left out.
    solid = _blobs(inside & _high(over) & (_rim(over, inside) > 0.0))
    solid = binary_dilation(solid, iterations=2)
    over = f - _surface(f, flat & ~solid, NEAR_ROAD_M)
    return np.where(np.isfinite(h), over, np.nan), inside


def _ringed(f: np.ndarray, flat: np.ndarray) -> np.ndarray:
    """The cells of `flat` ground with a curb all round them and the road lower outside it."""
    runs, _ = label(flat)
    out, n = np.zeros(f.shape, bool), int(round(RING_M / CELL_M))
    for j, box in enumerate(find_objects(runs), start=1):
        mine = runs[box] == j
        if not ISLAND_LEAST_M2 / 4 < mine.sum() * CELL_M**2 < RINGED_MOST_M2:
            continue
        wide = tuple(slice(max(b.start - n, 0), b.stop + n) for b in box)
        mine, a = runs[wide] == j, f[wide]
        beside = binary_dilation(mine, iterations=n) & flat[wide] & ~mine
        if beside.sum() < 0.5 * mine.sum() ** 0.5:
            continue
        # Each of its cells against the road straight beside it: the street may climb.
        near = gaussian_filter(beside.astype(float), 0.5 * n)
        level = gaussian_filter(np.where(beside, a, 0.0), 0.5 * n) / np.maximum(near, 1e-9)
        edge = mine & (near > 0.05)
        if edge.any() and np.mean((a - level)[edge] > RAISED_M) > RIM_SHARE:
            out[wide] |= mine
    return out


def _surface(f: np.ndarray, road: np.ndarray, *first: float) -> np.ndarray:
    """The heights `f` of the `road` cells, smoothed and carried on over the others."""
    out, have = np.zeros(f.shape), np.zeros(f.shape, bool)
    for size in (*first, *ROAD_SMOOTH_M):
        w = gaussian_filter(road.astype(float), size / CELL_M)
        here = ~have & (w > 0.05)
        out[here] = (gaussian_filter(np.where(road, f, 0.0), size / CELL_M) / (w + 1e-9))[here]
        have |= here
    return out


def _high(over: np.ndarray) -> np.ndarray:
    """Which cells stand above the road: by a curb, or beside one and still up."""
    high = np.nan_to_num(over) > RAISED_M
    if not high.any():
        return high
    up = np.nan_to_num(over) > DISHED_M
    near = binary_dilation(high, iterations=int(round(DISH_WIDE_M / CELL_M)))
    grown = binary_dilation(high, mask=near & up, iterations=-1) | high
    n = 3  # (without the noise's holes; then inwards only: outside is the curb's foot)
    grown = binary_closing(np.pad(grown, n), iterations=n)[n:-n, n:-n]
    return high | binary_erosion(grown, iterations=2)


def _blobs(high: np.ndarray) -> np.ndarray:
    thin = int(round(0.5 * ISLAND_THIN_M / CELL_M))
    return binary_opening(binary_closing(high, iterations=2), iterations=thin)


def _rim(over: np.ndarray, inside: np.ndarray) -> np.ndarray:
    """1 for the cells of every raised blob that has a curb round most of it, else 0. Where it
    is cut off by the end of what is looked at (`inside`), it has none to show."""
    v = np.nan_to_num(over)
    runs, _ = label(_blobs(_high(v)))
    out = np.zeros(over.shape)
    n = int(round(RIM_M / CELL_M))
    cut = binary_dilation(~inside, iterations=n)
    for j, box in enumerate(find_objects(runs), start=1):
        wide = tuple(slice(max(b.start - 2 * n, 0), b.stop + 2 * n) for b in box)
        blob, a = runs[wide] == j, v[wide]
        size = 2 * n + 1
        low = minimum_filter(np.where(blob, np.inf, a), size)
        edge = blob & ~binary_erosion(blob) & ~cut[wide]
        inner = maximum_filter(np.where(blob, a, -np.inf), size)
        up = (inner - low)[edge]
        up = up[np.isfinite(up)]
        long = max(b.stop - b.start for b in box) * CELL_M > LONG_M
        if len(up) and np.mean(up > (LONG_STEP_M if long else RIM_STEP_M)) > RIM_SHARE:
            out[wide][blob] = 1.0
    return out


def standing(
    patch: Patch, paved: shapely.Geometry, disc: shapely.Geometry | None = None
) -> tuple[list[shapely.Polygon], list[shapely.Polygon]]:
    """The islands and medians standing in `paved`, a road's whole surface up to its outer
    curbs: outlines along the foot of their curbs. And the land beside the road that `paved`
    covers by mistake: as high as an island, but it goes on outside. `disc`: `paved` is cut off
    there, and a median that goes on beyond it is none the less one."""
    over, _ = raised(patch, paved)
    core = shapely.contains_xy(paved.buffer(-EDGE_M), *patch.cells())
    near = np.ones(core.shape, bool)
    if disc is not None:
        near = shapely.contains_xy(disc.buffer(-EDGE_M), *patch.cells())
    over = np.nan_to_num(over)
    high = _blobs(core & _high(over))
    high &= _rim(np.where(high, over, 0.0), core) > 0
    whole, _ = label(near & (binary_dilation(core & high) | (~core & (over > RAISED_M))))
    much = np.bincount(whole.ravel())
    inner = np.bincount(whole[core], minlength=len(much))
    runs, _ = label(high)
    out, land = [], []
    for j, box in enumerate(find_objects(runs), start=1):
        mine = runs[box] == j
        if mine.sum() * CELL_M**2 < ISLAND_LEAST_M2:
            continue
        to = out
        at = whole[box][mine]
        k = int(np.bincount(at[at > 0]).argmax()) if at.any() else 0
        if k and inner[k] < FREE_SHARE * much[k]:
            if np.median(over[box][mine]) < LAND_M:  # a side street over a lowered curb
                continue
            to = land
        i0, j0 = box[0].start, box[1].start
        mask = binary_fill_holes(np.pad(runs[box] == j, 2)).astype(float)
        for ring in _outlines(gaussian_filter(mask, 1.2)):
            q = patch.origin + (ring + (j0 - 2 + 0.5, i0 - 2 + 0.5)) * CELL_M
            poly = shapely.make_valid(shapely.Polygon(q))
            to += [tidy(p) for p in shapely.get_parts(poly)
                   if p.geom_type == "Polygon" and p.area > ISLAND_LEAST_M2]  # fmt: skip
    return _in_one(out), land


def _in_one(islands: list[shapely.Polygon]) -> list[shapely.Polygon]:
    """The `islands` with those joined that a sign's foot or a worn spot has cut in two: end to
    end and closer than any way through (`CUT_M`)."""
    out = list(islands)
    k = 0
    while k < len(out):
        for j in range(k + 1, len(out)):
            a, b = out[k], out[j]
            if not a.dwithin(b, CUT_M):
                continue
            whole = a.union(b).buffer(CUT_M).buffer(-CUT_M)
            if whole.geom_type != "Polygon":
                continue
            lean = whole.area < a.area + b.area + CUT_M * max(_width(a), _width(b))
            if lean and _long(whole) > max(_long(a), _long(b)) + 1.0:
                out[k] = tidy(shapely.Polygon(whole.exterior).buffer(-ISLAND_FOOT_M))
                del out[j]
                break
        else:
            k += 1
    return out


def roundness(p: shapely.Polygon) -> float:
    """1 for a circle, 0.79 for a square, next to nothing for a median."""
    return 4.0 * np.pi * p.area / max(p.length, 1e-9) ** 2


def with_holes(
    patch: Patch, islands: list[shapely.Polygon], medians: shapely.Geometry
) -> list[shapely.Polygon]:
    """The `islands` with the holes that the scan has in them and at their ends: a signal's foot
    or a sign on the nose. Such a hole is thinner than a car, or lies in one of the `medians`, or
    a round island goes round it: the trees in its middle."""
    if not islands:
        return islands
    runs, _ = label(~np.isfinite(patch.height))
    x, z = patch.cells()
    holes, islands = [], list(islands)
    hulls = [q.convex_hull for q in islands]
    for q in hulls:
        shapely.prepare(q)
    for j, box in enumerate(find_objects(runs), start=1):
        mask = runs[box] == j
        if HOLE_M2[0] < mask.sum() * CELL_M**2 < HOLE_M2[1]:
            at = np.stack([x[box][mask], z[box][mask]], axis=1)
            at = shapely.box(*(at - CELL_M / 2).T, *(at + CELL_M / 2).T)
            holes.append(shapely.union_all(at))
        elif mask.sum() * CELL_M**2 < HOLE_ROUND_M2:
            at = np.stack([x[box][mask], z[box][mask]], axis=1)
            for k, hull in enumerate(hulls):  # (round it, all that can be seen stands)
                if (shapely.contains_xy(hull, at).mean() > ROUND_IN and roundness(hull) > ROUND
                        and islands[k].area > 0.3 * hull.area):  # fmt: skip
                    islands[k] = tidy(hull)
    out, grown = list(islands), set()
    for _ in range(HOLE_ROUNDS):  # (behind one post on a nose stands the next)
        tree = shapely.STRtree(out)
        more: dict[int, list] = {}
        rest = []
        for hole in holes:
            k = int(tree.nearest(hole.centroid))
            inside = hole.intersection(medians).area if not medians.is_empty else 0.0
            narrow = hole.area < HOLE_WIDE_M * _long(hole)
            wide = _as_wide(hole, out[k])
            if out[k].dwithin(hole, HOLE_BESIDE_M):
                if narrow or inside > HOLE_IN * hole.area:
                    more.setdefault(k, []).append(wide)
            elif wide is not hole and out[k].dwithin(hole, HOLE_NEXT_M):
                on = shapely.union_all([out[k], wide]).buffer(HOLE_NEXT_M).buffer(-HOLE_NEXT_M)
                more.setdefault(k, []).append(on)
            else:
                rest.append(hole)
        for k, found in more.items():
            size = HOLE_BESIDE_M
            whole = shapely.union_all([out[k], *found]).buffer(size).buffer(-size)
            whole = max(shapely.get_parts(whole), key=lambda g: g.area)
            out[k] = shapely.Polygon(whole.exterior)
            grown.add(k)
        if not more or not rest:
            break
        holes = rest
    out = [tidy(p.buffer(-ISLAND_FOOT_M)) if k in grown else p for k, p in enumerate(out)]
    return _in_one(out) if grown else out  # (what stood on it had cut it in two)


def _as_wide(hole: shapely.Geometry, island: shapely.Polygon) -> shapely.Geometry:
    """A narrow `hole` in line with a long `island`, as wide as that: what hides a median from
    the laser stands in the middle of it, and its curbs run on beside."""
    along, long, _ = _axes(island)
    wide = _width(island)
    if long < NOSE_LONG * wide:
        return hole
    way, far, thin = _axes(hole)
    at = np.asarray(hole.centroid.coords[0]) - np.asarray(island.centroid.coords[0])
    aside = abs(float(at[0] * along[1] - at[1] * along[0]))
    if far < NOSE_LONG * thin or abs(float(way @ along)) < IN_LINE or aside > wide:
        return hole
    middle = np.asarray(hole.centroid.coords[0])
    ends = np.stack([middle - 0.5 * far * way, middle + 0.5 * far * way])
    return hole.union(shapely.LineString(ends).buffer(0.5 * wide, cap_style="flat"))


def with_noses(
    patch: Patch, islands: list[shapely.Polygon], road: shapely.Geometry
) -> list[shapely.Polygon]:
    """The long `islands` with their ends that slope down to the `road`: pale concrete that
    still rises a little between darker lanes. (Paint is as pale, but flat.)"""
    return [_nosed(patch, p, road) for p in islands]


def _nosed(patch: Patch, p: shapely.Polygon, road: shapely.Geometry) -> shapely.Polygon:
    along, long, wide = _axes(p)
    if long < NOSE_LONG * wide:
        return p
    across = np.array([-along[1], along[0]])
    s = np.arange(0.0, NOSE_MOST_M, CELL_M)
    parts = [p]
    for way in (along, -along):
        q = np.asarray(p.exterior.coords)
        tip = float((q @ way).max())
        near = q[q @ way > tip - max(2.0, wide)]
        lo, hi = float((near @ across).min()), float((near @ across).max())
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        rows = (tip + s)[:, None] * way + mid * across

        def mean(grid, a: float, b: float, rows=rows) -> np.ndarray:
            d = np.linspace(a, b, 7)
            return patch._at(grid, rows[:, None] + d[None, :, None] * across).mean(axis=1)

        side = [(-half - 1.2, -half - 0.6), (half + 0.6, half + 1.2)]
        inner = (-0.6 * half, 0.6 * half)
        up = mean(patch.height, *inner) - np.mean([mean(patch.height, *o) for o in side], axis=0)
        pale = mean(patch.light, *inner) - np.max([mean(patch.light, *o) for o in side], axis=0)
        on = (up > NOSE_UP_M) & (pale > NOSE_PALE) & shapely.contains_xy(road, *rows.T)
        n = len(on) if on.all() else int(np.argmin(on))
        more = n * CELL_M - NOSE_BLUR_M
        if n == len(on) or more < NOSE_LEAST_M:  # (what never ends is something else)
            continue
        parts.append(shapely.Polygon([
            way * a + across * b for a, b in (
                (tip - 1.0, lo), (tip - 1.0, hi), (tip + more, hi), (tip + more, lo))
        ]))  # fmt: skip
    if len(parts) == 1:
        return p
    out = shapely.union_all(parts).buffer(0.2).buffer(-0.2)
    return shapely.Polygon(_rounded(out, min(ROUND_M, 0.45 * wide)).exterior)


def _rounded(p: shapely.Geometry, size: float) -> shapely.Polygon:
    """The shape `p` with round corners of `size`, or smaller ones where it is too narrow for
    them in places: all of it has to be there still."""
    while True:
        out = p.buffer(-size).buffer(size, quad_segs=6)
        out = max(shapely.get_parts(out), key=lambda g: g.area, default=p)
        if size < ROUND_LEAST_M or (not out.is_empty and _long(out) > _long(p) - ROUND_LOST_M):
            return out if not out.is_empty else p
        size *= 0.75


def _axes(p: shapely.Geometry) -> tuple[np.ndarray, float, float]:
    """The direction in which `p` is longest, its length and its width."""
    box = np.asarray(shapely.oriented_envelope(p).exterior.coords)
    a, b = sorted((box[1] - box[0], box[2] - box[1]), key=lambda v: -np.hypot(*v))
    long = float(np.hypot(*a))
    return a / long, long, float(np.hypot(*b))


def _long(p: shapely.Geometry) -> float:
    box = np.asarray(shapely.oriented_envelope(p).exterior.coords)
    return float(np.hypot(*np.diff(box[:3], axis=0).T).max())


def tidy(island: shapely.Polygon) -> shapely.Polygon:
    """An island as it is cast: straight or evenly bent sides and round corners. (The scan's
    outline is worn where the curb is lowered for a crosswalk.)"""
    grown = island.buffer(ISLAND_FOOT_M)
    if (sides := _long_sides(grown)) is not None:
        return sides
    hull = grown.convex_hull
    if grown.area < HULL_SHARE * hull.area:  # a long one in a bend
        hull = grown.buffer(1.5).buffer(-1.5).simplify(0.15)
    out = _rounded(hull, min(ROUND_M, 0.45 * _width(hull)))
    return shapely.Polygon(out.exterior).simplify(0.03) if not out.is_empty else hull


def _long_sides(p: shapely.Polygon) -> shapely.Polygon | None:
    """A long median with each side where most of it lies: a hull round 60 m of it goes by the
    noise that sticks out farthest. None: not long, or too bent for one axis."""
    box = np.asarray(shapely.oriented_envelope(p).exterior.coords)
    a, b = box[1] - box[0], box[2] - box[1]
    if np.hypot(*a) < np.hypot(*b):
        a, b = b, a
    long, wide = float(np.hypot(*a)), float(np.hypot(*b))
    if long < SIDES_LONG_M or long < 5.0 * wide:
        return None
    along = a / long
    across = np.array([-along[1], along[0]])
    q = np.asarray(p.exterior.coords) - box.mean(axis=0)
    t0, t1 = float((q @ along).min()), float((q @ along).max())
    t = np.arange(t0 + 0.25, t1, 0.5)
    mid = box.mean(axis=0) + t[:, None] * along
    rays = shapely.linestrings(np.stack([mid - wide * across, mid + wide * across], axis=1))
    parts = shapely.intersection(rays, p)
    if shapely.is_empty(parts).any():
        return None
    lo_hi = shapely.bounds(shapely.transform(parts, lambda v: np.stack(
        [(v - box.mean(axis=0)) @ across, np.zeros(len(v))], axis=1)))[:, [0, 2]]
    n = min(int(SIDES_SMOOTH_M / 0.5) | 1, 2 * ((len(t) - 1) // 2) - 1)
    side = [savgol_filter(median_filter(v, min(n, 9), mode="nearest"), n, 1) for v in lo_hi.T]
    ring = [mid + v[:, None] * across for v in side]
    out = shapely.Polygon(np.concatenate([ring[0], ring[1][::-1]])).buffer(0)
    out = _rounded(out, min(ROUND_M, 0.45 * _width(out)))
    return shapely.Polygon(out.exterior).simplify(0.03) if not out.is_empty else None


def _width(p: shapely.Polygon) -> float:
    """Of a long shape: its area over its length."""
    long = max(shapely.length(shapely.oriented_envelope(p)) / 2.0 - 1.0, 1.0)
    return p.area / long


# Marching squares: by which corners of a cell are in (1 up left, 2 up right, 4 down right,
# 8 down left), the sides (0 top, 1 right, 2 bottom, 3 left) that the outline joins.
_JOINS = {1: ((3, 0),), 2: ((0, 1),), 3: ((3, 1),), 4: ((1, 2),), 5: ((3, 0), (1, 2)),
          6: ((0, 2),), 7: ((3, 2),), 8: ((2, 3),), 9: ((2, 0),), 10: ((0, 1), (2, 3)),
          11: ((2, 1),), 12: ((1, 3),), 13: ((1, 0),), 14: ((0, 3),)}  # fmt: skip


def _outlines(a: np.ndarray, level: float = 0.5) -> list[np.ndarray]:
    """Closed (column, row) curves round where `a` is over `level`; its border is not."""
    on = a > level
    case = on[:-1, :-1] + 2 * on[:-1, 1:] + 4 * on[1:, 1:] + 8 * on[1:, :-1]

    def side(i, j, k):
        """The grid edge (a key both cells know it by) and where the outline crosses it."""
        r0, c0, r1, c1 = {0: (i, j, i, j + 1), 1: (i, j + 1, i + 1, j + 1),
                          2: (i + 1, j, i + 1, j + 1), 3: (i, j, i + 1, j)}[k]  # fmt: skip
        t = (level - a[r0, c0]) / (a[r1, c1] - a[r0, c0])
        return (r0, c0, r1), (c0 + t * (c1 - c0), r0 + t * (r1 - r0))

    where, after = {}, {}
    for i, j in zip(*np.nonzero((case > 0) & (case < 15)), strict=True):
        for k0, k1 in _JOINS[int(case[i, j])]:
            (e0, p0), (e1, p1) = side(i, j, k0), side(i, j, k1)
            where[e0], where[e1], after[e0] = p0, p1, e1
    out = []
    while after:
        first, at = after.popitem()
        ring = [where[first]]
        while at != first and at in after:
            ring.append(where[at])
            at = after.pop(at)
        if len(ring) > 8:
            out.append(np.array([*ring, ring[0]]))
    return out
