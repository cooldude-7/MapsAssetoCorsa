"""The ground under and beside the water of a `water.WaterPlan`, the water's surface and its
shores.

**Ground** (`WaterGround`, used by `terrain.build_terrain`): extra terrain points along every
shore, so that the ground meets the water where the map has the shore, and a bed that lies
below the surface everywhere (`BED_M` at the shore, deeper outwards), however coarse the
elevation data. Land beside water is never below its surface. The fill beside a road on the
ground stays, so a street along or across the water stands on a bank or a causeway.

**Surface** (`water_surface`): the bodies' polygons at their own level (a river's falls along
it), out to the horizon for a lake, cut out under roads on the ground but not under bridges.

**Shores**: every few metres of shore has a kind, from the map where it says (`natural=beach`,
quays, dykes and breakwaters, marinas), else from the aerial photo just behind the shore, else
from the kind of water; an edge that is dead straight and sharp in the photo is a wall whatever
the map calls it (`_quay_edge`):
- `rock`: armour stone, the usual shore of the Great Lakes in towns: a rubble slope and loose
  boulders near the route;
- `wall`: a concrete harbour wall, its top level with the ground behind it;
- `sand`: a beach that goes on under water at a gentle slope;
- `bank`: grass down to a narrow muddy edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

from driftmaps.geometry import place_photo as photo
from driftmaps.geometry.primitives import MeshData
from driftmaps.geometry.water import SEEN_M, SHORE_PHOTO_M, SHORE_RES_M, WaterPlan

__all__ = ["Shore", "WaterGround", "boulders", "shore_strip", "wall_mesh", "water_surface"]

OPEN = ("lake", "harbour")
KINDS = ("bank", "rock", "sand", "wall")
BED_M = 0.35  # the bed this far below the surface just off the shore
STEEP = {"bank": 0.3, "rock": 0.6, "sand": 0.07, "wall": 0.3}  # and falling at this slope
DEEPEST_M = {"lake": 7.0, "harbour": 4.0, "pond": 2.0, "river": 2.5, "creek": 0.5}
QUAY_ROUGH_M, QUAY_STEP = 0.3, 70.0  # an edge this straight and this sharp is built
WALL_DEEP_M = 1.6
WALL_TOP_M = (0.6, 2.4)  # a harbour wall's top, above the water
FREEBOARD_M = 0.12  # land beside water is at least this far above it
LAND_M = 40.0  # ... within this distance (everywhere beside a lake)
CAUSEWAY_M = 12.0  # the road's own fill keeps water this far away
STEPS = ((60.0, 2.0), (250.0, 3.5), (600.0, 9.0), (SEEN_M, 24.0))  # (route distance, spacing)
MOUTH_CLEAR_M = 1.0
SHORE_CLEAR_M = 1.5  # no other ground point this near the shore
OVERLAP_M = 0.6  # the surface goes on this far into the shore
MOUTH_M = 60.0  # a river takes on its lake's colour over this distance


def _coords(geom) -> list[np.ndarray]:
    return [np.asarray(g.coords) for g in shapely.get_parts(shapely.get_parts(geom))
            if g.geom_type in ("LineString", "LinearRing") and len(g.coords) >= 2]  # fmt: skip


@dataclass
class Shore:
    """Points along the shores: `xz` (N, 2), unit normals towards the water, the level there,
    the kind (index into `KINDS`), the distance to the route, the body's number, and `run`: the
    line each belongs to (points of one run follow each other)."""

    xz: np.ndarray
    into: np.ndarray
    level: np.ndarray
    kind: np.ndarray
    route: np.ndarray
    body: np.ndarray
    run: np.ndarray
    step: np.ndarray

    def __len__(self) -> int:
        return len(self.xz)


def _empty_shore() -> Shore:
    z = np.zeros(0)
    i = np.zeros(0, int)
    return Shore(np.zeros((0, 2)), np.zeros((0, 2)), z, i, z, i, i, z)


def trace_shores(plan: WaterPlan, route: shapely.Geometry, aerial=None) -> Shore:
    """Points along the shore of all the water within `SEEN_M` of the route, with their kinds."""
    if not len(plan) or plan.polygon.is_empty:
        return _empty_shore()
    line = shapely.boundary(plan.polygon)
    parts, runs, steps, dists = [], [], [], []
    done = None
    n_run = 0
    for reach, step in STEPS:
        zone = route.buffer(reach, quad_segs=4)
        ring = zone if done is None else zone.difference(done)
        done = zone
        got = shapely.line_merge(shapely.intersection(line, ring))
        for c in _coords(got):
            ls = shapely.LineString(c)
            n = max(1, int(round(ls.length / step)))
            p = shapely.get_coordinates(
                shapely.line_interpolate_point(ls, (np.arange(n) + 0.5) / n * ls.length))
            t = shapely.get_coordinates(shapely.line_interpolate_point(
                ls, np.minimum((np.arange(n) + 0.5) / n * ls.length + 0.4, ls.length)))
            b = shapely.get_coordinates(shapely.line_interpolate_point(
                ls, np.maximum((np.arange(n) + 0.5) / n * ls.length - 0.4, 0.0)))
            d = t - b
            d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
            nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
            parts.append((p, nrm))
            runs.append(np.full(n, n_run))
            steps.append(np.full(n, min(step, ls.length)))
            n_run += 1
    if not parts:
        return _empty_shore()
    xz = np.concatenate([p for p, _ in parts])
    nrm = np.concatenate([n for _, n in parts])
    run, step = np.concatenate(runs), np.concatenate(steps)
    right = plan.contains(xz + 0.25 * nrm)
    left = plan.contains(xz - 0.25 * nrm)
    ok = right != left
    xz, nrm, run, step, right = xz[ok], nrm[ok], run[ok], step[ok], right[ok]
    into = np.where(right[:, None], nrm, -nrm)
    dists = shapely.distance(route, shapely.points(xz))
    body = np.zeros(len(xz), int)
    level = np.zeros(len(xz))
    best = np.full(len(xz), np.inf)
    pts = shapely.points(xz + 0.25 * into)
    for k, b in enumerate(plan.bodies):
        d = shapely.distance(b.polygon, pts)
        mine = d < best
        body[mine], best[mine] = k, d[mine]
    for k in np.unique(body):
        sel = body == k
        level[sel] = plan.bodies[k].height(xz[sel])
    shore = Shore(xz, into, level, np.zeros(len(xz), int), dists, body, run, step)
    shore.kind = _kinds(plan, shore, aerial)
    return shore


def _kinds(plan: WaterPlan, s: Shore, aerial) -> np.ndarray:
    bank, rock, sand, wall = range(4)
    kinds = np.array([b.kind for b in plan.bodies])[s.body]
    out = np.where(np.isin(kinds, ("lake",)), rock, bank)
    out[kinds == "harbour"] = wall
    pts = shapely.points(s.xz)
    quay = np.zeros(len(s), bool)
    if aerial is not None:
        seen = _photo_kind(s, aerial)
        lake = np.isin(kinds, ("lake", "harbour"))
        big = lake | (kinds == "river")
        # (Smooth pavement-grey down to the water with no edge to it is a shingle beach.)
        out = np.where(lake & np.isin(seen, (sand, wall)), sand, out)
        out = np.where((seen == bank) & (kinds != "harbour"), bank, out)
        out = np.where(big & (seen == rock), rock, out)
        out = _steady(out, s.run)
        quay = big & _quay_edge(s, aerial)
        out[quay] = wall
    # What the map says goes first; the last rule wins.
    rules = (
        (lambda t: t.get("leisure") == "marina", 10.0, wall, ("bank", "rock")),
        (lambda t: t.get("man_made") in ("breakwater", "groyne", "dyke"), 7.0, rock, "no quay"),
        (lambda t: t.get("man_made") == "quay", 6.0, wall, None),
        (lambda t: t.get("natural") in ("beach", "sand", "shingle"), 12.0, sand, None),
    )
    for test, reach, kind, only in rules:
        near = [g for t, g in plan.shores if test(t)]
        if not near:
            continue
        hit = shapely.dwithin(shapely.union_all(near), pts, reach) & (kinds != "creek")
        if only == "no quay":  # (piers and wharves are often mapped as breakwaters or dykes)
            hit &= ~quay
        elif only is not None:
            hit &= np.isin(out, [KINDS.index(k) for k in only]) & (s.route < 600.0)
        out[hit] = kind
    return out


def _photo_kind(s: Shore, aerial) -> np.ndarray:
    """What the photo shows 1 to 6 m behind each shore point (-1: no answer)."""
    bank, rock, sand, wall = range(4)
    out = np.full(len(s), -1)
    near = np.flatnonzero(s.route < SHORE_PHOTO_M)
    if not len(near):
        return out
    cell = np.floor(s.xz[near] / 100.0).astype(int)
    for c in np.unique(cell, axis=0):
        k = near[(cell == c).all(axis=1)]
        p = photo.patch(aerial, shapely.box(*(c * 100.0), *(c * 100.0 + 100.0)), 8.0, SHORE_RES_M)
        if p is None:
            continue
        q = s.xz[k][:, None, :] - np.arange(1.0, 6.01, 0.5)[None, :, None] * s.into[k][:, None, :]
        col = np.clip(((q[..., 0] - p.x0) / p.res).astype(int), 0, p.px.shape[1] - 1)
        row = np.clip(((q[..., 1] - p.z0) / p.res).astype(int), 0, p.px.shape[0] - 1)
        px = p.px[row, col]
        cls = photo.classes(px)
        lum = px[..., :3].mean(axis=2)
        veg = cls["veg"].mean(axis=1)
        pave = (cls["pave"] & (lum > 90)).mean(axis=1)
        warm = ((px[..., 0] > px[..., 2] * 1.25) & (lum > 125) & ~cls["veg"]).mean(axis=1)
        rough = px[..., :3].mean(axis=2).std(axis=1)
        got = np.full(len(k), -1)
        got[pave > 0.4] = rock
        got[(pave > 0.75) & (rough < 14.0)] = wall  # or shingle: `_quay_edge` says which
        got[veg > 0.5] = bank
        got[(warm > 0.7) & (rough < 16.0)] = sand
        out[k] = got
    return out


def _quay_edge(s: Shore, aerial) -> np.ndarray:
    """Where the photo shows a built edge: within 5 m either side along the shore the land's
    edge keeps to one line (`QUAY_ROUGH_M`), and it is a sharp step in infrared, which water
    swallows. Armour stone and beaches are ragged, or fade into the water; grass is no wall."""
    out = np.zeros(len(s), bool)
    near = np.flatnonzero(s.route < SHORE_PHOTO_M)
    if not len(near):
        return out
    along, across = np.arange(-5.0, 5.01, 0.5), np.arange(-4.0, 4.01, 0.25)
    into, k = s.into[near], 3
    tang = np.stack([-into[:, 1], into[:, 0]], axis=1)
    q = (s.xz[near][:, None, None] + tang[:, None, None] * along[None, :, None, None]
         + into[:, None, None] * across[None, None, :, None])  # fmt: skip
    try:
        px = np.asarray(aerial.sample_at(q.reshape(-1, 2), 0.25), np.float32)
    except Exception:  # noqa: BLE001 - any photo failure means "no photo"
        return out
    px = np.nan_to_num(px).reshape(*q.shape[:3], 4)
    c = np.cumsum(px[..., 3], axis=2)
    c = np.concatenate([np.zeros_like(c[..., :1]), c], axis=2)
    step = (2 * c[..., k:-k] - c[..., : -2 * k] - c[..., 2 * k :]) / k  # land less water
    at = np.argmax(step, axis=2)
    edge, high = at * 0.25, np.median(step.max(axis=2), axis=1)
    a, b = np.median(edge[:, :7], axis=1), np.median(edge[:, -7:], axis=1)
    line = a[:, None] + (b - a)[:, None] * ((along + 3.5) / 7.0)[None, :]
    rough = np.percentile(np.abs(edge - line), 75, axis=1)
    behind = np.clip(at[..., None] + np.arange(3), 0, len(across) - 1)  # the last 0.75 m of land
    land = np.take_along_axis(px, behind[..., None], axis=2).mean(axis=2)
    green = (land[..., 3] - land[..., 0]) / (land[..., 3] + land[..., 0] + 1.0)
    out[near] = (rough < QUAY_ROUGH_M) & (high > QUAY_STEP) & (np.median(green, axis=1) < 0.25)
    # Corners, steps and moored boats between two such stretches belong to them.
    for r in np.unique(s.run[near]):
        m = np.flatnonzero(s.run == r)
        v = ndimage.binary_opening(out[m], np.ones(3, bool))
        out[m] = ndimage.binary_closing(np.pad(v, 7), np.ones(7, bool))[7:-7]
    return out


def _steady(kind: np.ndarray, run: np.ndarray, half: int = 4) -> np.ndarray:
    """The commonest kind among the `half` points either side along the same shore."""
    votes = np.zeros((len(KINDS), len(kind)))
    votes[kind, np.arange(len(kind))] = 1.0
    out = votes.copy()
    for k in range(1, half + 1):
        same = run[k:] == run[:-k]
        out[:, k:] += votes[:, :-k] * same
        out[:, :-k] += votes[:, k:] * same
    return (out + 0.5 * votes).argmax(axis=0)


@dataclass
class WaterGround:
    """The terrain's side of the water. `build_terrain` calls `begin` with the ground the roads
    cover, `add_points` before it triangulates and `shape` on the clamped heights."""

    plan: WaterPlan
    route: shapely.Geometry  # the route (or the streets) as a line
    aerial: object | None = None
    shore: Shore = field(default_factory=_empty_shore)
    dry: shapely.Geometry = field(default_factory=shapely.Polygon)  # roads on the ground

    def __post_init__(self) -> None:
        self.shore = trace_shores(self.plan, self.route, self.aerial)

    def begin(self, dry: shapely.Geometry) -> None:
        self.dry = dry
        shapely.prepare(self.dry)

    def rings(self, height) -> tuple[np.ndarray, np.ndarray]:
        """The extra terrain points: (XZ (K, 2), heights (K,)). `height(xz)`: the bare ground."""
        s = self.shore
        if not len(s):
            return np.zeros((0, 2)), np.zeros(0)
        bank, rock, sand, wall = (s.kind == k for k in range(4))
        lev, one = s.level, np.ones(len(s))
        narrow = np.array([b.kind == "creek" for b in self.plan.bodies])[s.body]
        off_in = np.select([wall, sand, rock], [0.2, 4.0, 1.2], 0.9) * np.where(narrow, 0.6, 1.0)
        off_out = np.select([wall, sand, rock], [0.2, 4.0, 2.4], 1.2) * one
        back = s.xz - np.where(wall, 2.0, off_out)[:, None] * s.into
        land = height(back)
        land = np.where(np.isfinite(land), land, lev + 0.6)
        top = np.maximum(land, lev + FREEBOARD_M)
        top = np.where(wall, np.clip(land, lev + WALL_TOP_M[0], lev + WALL_TOP_M[1]), top)
        top = np.where(rock, np.maximum(top, lev + 0.8), top)
        self.wall_top = top
        bed = lev - np.select([wall, sand, rock], [WALL_DEEP_M, 0.25, 0.9], BED_M)
        xz = [s.xz - off_out[:, None] * s.into, s.xz + off_in[:, None] * s.into, s.xz[~wall]]
        y = [top, bed, lev[~wall]]
        want = [np.zeros(len(s), bool), np.ones(len(s), bool)]
        for k in (0, 1):  # not across a narrow spit or creek
            ok = self.plan.contains(xz[k]) == want[k]
            xz[k], y[k] = xz[k][ok], y[k][ok]
        return np.concatenate(xz), np.concatenate(y)

    def add_points(self, pts, fdist, is_edge, heights, height):
        """`terrain.terrain_points`' arrays with the shore points in (their heights set), and
        without the grid points too close to them."""
        xz, y = self.rings(height)
        ok = np.isfinite(y)
        if not self.dry.is_empty:
            ok &= ~shapely.dwithin(self.dry, shapely.points(xz), MOUTH_CLEAR_M)
        xz, y = xz[ok], y[ok]
        if len(xz):  # one point of any two that all but touch
            _, first = np.unique(np.round(xz / 0.35), axis=0, return_index=True)
            first = np.sort(first)
            xz, y = xz[first], y[first]
        if not len(xz):
            return pts, fdist, is_edge, heights
        tree = cKDTree(xz)
        d, _ = tree.query(pts, distance_upper_bound=SHORE_CLEAR_M)
        # Nor on the line between two of them, or where a river meets its lake: on the very
        # edge of a water it counts as land and would be a peak in it.
        lines = shapely.union_all([shapely.boundary(b.polygon) for b in self.plan.bodies])
        shapely.prepare(lines)
        on = shapely.dwithin(lines, shapely.points(pts), SHORE_CLEAR_M)
        keep = is_edge | ~(np.isfinite(d) | on)
        d, i = cKDTree(pts).query(xz)
        free = ~(is_edge[i] & (d < 0.5))
        xz, y = xz[free], y[free]
        _, i = cKDTree(pts).query(xz)
        return (np.concatenate([pts[keep], xz]), np.concatenate([fdist[keep], fdist[i]]),
                np.concatenate([is_edge[keep], np.zeros(len(xz), bool)]),
                np.concatenate([heights[keep], y]))  # fmt: skip

    def shape(self, xz: np.ndarray, y: np.ndarray, low: np.ndarray, set_y: np.ndarray,
              ) -> np.ndarray:  # fmt: skip
        """Terrain heights with the bed under the water and the land above it. `y`: the heights
        as clamped to the roads' banks, `low`: the lowest those allow (the roads' fill),
        `set_y`: heights already known (the shore points; NaN elsewhere)."""
        if not len(self.plan):
            return y
        y = y.copy()
        given = np.isfinite(set_y)
        y[given] = set_y[given]
        pts = shapely.points(xz)
        inside = self.plan.contains(xz)
        s = self.shore
        tree = cKDTree(s.xz) if len(s) else None
        for b in self.plan.bodies:
            x0, z0, x1, z1 = b.polygon.bounds
            k = np.flatnonzero(inside & ~given & (xz[:, 0] >= x0) & (xz[:, 0] <= x1)
                               & (xz[:, 1] >= z0) & (xz[:, 1] <= z1))  # fmt: skip
            if not len(k):
                continue
            shapely.prepare(b.polygon)
            k = k[shapely.intersects_xy(b.polygon, xz[k, 0], xz[k, 1])]
            if not len(k):
                continue
            d = np.full(len(k), 30.0)
            slope = np.full(len(k), 0.3)
            if tree is not None:
                d, i = tree.query(xz[k])
                slope = np.array([STEEP[n] for n in KINDS])[s.kind[i]]
            deep = np.minimum(BED_M + slope * d, DEEPEST_M[b.kind])
            # (never held up by a high bottom in the elevation data, nor raised to fill a hole)
            y[k] = b.height(xz[k]) - deep
        if tree is not None:
            k = np.flatnonzero(~inside & ~given)
            d, i = tree.query(xz[k])
            lake = np.array([b.kind == "lake" for b in self.plan.bodies])[s.body[i]]
            near = (d < LAND_M) | lake
            rise = FREEBOARD_M + 0.01 * np.minimum(d, 60.0)
            y[k[near]] = np.maximum(y[k[near]], (s.level[i] + rise)[near])
        if not self.dry.is_empty:  # a road's own fill
            near = np.flatnonzero(shapely.dwithin(self.dry, pts, CAUSEWAY_M))
            y[near] = np.maximum(y[near], low[near])
        return y


# --------------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------------


def _triangles(polys: list) -> np.ndarray:
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(np.array(polys, object)))
    tris = tris[(shapely.get_type_id(tris) == 3) & (shapely.area(tris) > 1e-4)]
    return shapely.get_coordinates(shapely.get_exterior_ring(tris)).reshape(-1, 4, 2)[:, :3]


def _sheet(tri_xz: np.ndarray, height, tile_m: float) -> MeshData | None:
    if not len(tri_xz):
        return None
    key = np.round(tri_xz.reshape(-1, 2) / 1e-3).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    xz = tri_xz.reshape(-1, 2)[first]
    tri = inv.reshape(-1, 3)
    d1, d2 = xz[tri[:, 1]] - xz[tri[:, 0]], xz[tri[:, 2]] - xz[tri[:, 0]]
    ny = d1[:, 1] * d2[:, 0] - d1[:, 0] * d2[:, 1]
    tri = np.where((ny < 0)[:, None], tri[:, [0, 2, 1]], tri)
    pos = np.stack([xz[:, 0], height(xz), xz[:, 1]], axis=1)
    # (textures repeat: small numbers, or a far sheet's ripples crawl)
    uv = (xz - np.floor(xz.mean(axis=0) / tile_m) * tile_m) / tile_m
    n = np.tile([0.0, 1.0, 0.0], (len(xz), 1))
    return MeshData(pos, n, uv, np.tile([1.0, 0.0, 0.0], (len(xz), 1)), tri.reshape(-1))


def _cells(geom: shapely.Geometry, size: float) -> list[shapely.Geometry]:
    """`geom` cut into squares of `size` metres."""
    x0, z0, x1, z1 = geom.bounds
    ix = np.arange(math.floor(x0 / size), math.floor(x1 / size) + 1)
    iz = np.arange(math.floor(z0 / size), math.floor(z1 / size) + 1)
    gx, gz = (a.ravel() for a in np.meshgrid(ix, iz))
    boxes = shapely.box(gx * size, gz * size, (gx + 1) * size, (gz + 1) * size)
    shapely.prepare(geom)
    boxes = boxes[shapely.intersects(geom, boxes)]
    return [p for g in shapely.intersection(boxes, geom) for p in shapely.get_parts(g)
            if p.geom_type == "Polygon" and p.area > 0.01]  # fmt: skip


def _mouth(poly: shapely.Geometry, lake: shapely.Geometry, height, tile_m: float):
    """(the sheet of `poly` within `MOUTH_M` of `lake`, the rest of `poly`)."""
    lake = lake.intersection(shapely.box(*poly.bounds).buffer(2 * MOUTH_M))
    near = lake.buffer(MOUTH_M, quad_segs=8)
    part = [p for p in shapely.get_parts(poly.intersection(near)) if p.geom_type == "Polygon"]
    if not part:
        return None, poly
    m = _sheet(_triangles([c for p in part for c in _cells(p, 8.0)]), height, tile_m)
    if m is None:
        return None, poly
    xz = m.positions[:, [0, 2]]
    shapely.prepare(lake)
    d = shapely.distance(lake, shapely.points(xz))
    away = np.linalg.lstsq(np.c_[xz - xz.mean(axis=0), np.ones(len(xz))], d, rcond=None)[0][:2]
    away = away / max(float(np.hypot(*away)), 1e-9)
    along = (xz - xz.mean(axis=0)) @ np.array([-away[1], away[0]])
    m.uvs = np.stack([along / tile_m, np.clip(d / MOUTH_M, 0.0, 1.0)], 1)
    return m, poly.difference(near)


def water_surface(
    ground: WaterGround, open_tile_m: float, tile_m: float
) -> list[tuple[str, MeshData]]:
    """The water's sheets: (body kind, mesh), cut under the roads on the ground. The texture
    repeats every `open_tile_m` metres on lakes and harbours, `tile_m` on the rest. The last
    `MOUTH_M` of what flows into a lake or harbour are a sheet of the kind "mouth", its texture's
    V going from 0 at the lake to 1 (the lake's colour to the river's)."""
    near = ground.route.buffer(SEEN_M + 100.0, quad_segs=2)
    dry = ground.dry.buffer(0.3) if not ground.dry.is_empty else ground.dry
    out, taken = [], shapely.Polygon()
    wide = [b.polygon for b in ground.plan.bodies if b.kind in OPEN]
    for b in ground.plan.bodies:
        far = b.polygon.difference(near) if not near.contains(b.polygon) else shapely.Polygon()
        poly = b.polygon.intersection(near).buffer(OVERLAP_M, quad_segs=1)
        poly = poly.difference(shapely.union(taken, dry))
        taken = shapely.union(taken, poly)
        falls = b.heights is not None and float(np.ptp(b.heights)) > 0.05
        if b.kind not in OPEN and not poly.is_empty:
            into = [w for w in wide if w.distance(b.polygon) < 2 * OVERLAP_M]
            if into:
                m, poly = _mouth(poly, shapely.union_all(into), b.height, open_tile_m)
                if m is not None:
                    out.append(("mouth", m))
        groups: dict[tuple, list] = {}
        if not poly.is_empty:
            for p in _cells(poly, 12.0 if falls else 125.0):
                c = p.representative_point()
                groups.setdefault((0, math.floor(c.x / 250), math.floor(c.y / 250)), []).append(p)
        if not far.is_empty:
            for p in _cells(far, 2000.0):
                c = p.representative_point()
                groups.setdefault((1, math.floor(c.x / 4000), math.floor(c.y / 4000)),
                                  []).append(p)  # fmt: skip
        for key in sorted(groups):
            m = _sheet(_triangles(groups[key]), b.height,
                       open_tile_m if b.kind in OPEN else tile_m)  # fmt: skip
            if m is not None:
                out.append((b.kind, m))
    return out


def shore_strip(s: Shore, kind: str, plan: WaterPlan, landward: float, seaward: float,
                reach: float) -> shapely.Geometry:  # fmt: skip
    """The ground along the shores of one kind within `reach` of the route."""
    k = np.flatnonzero((s.kind == KINDS.index(kind)) & (s.route < reach))
    if not len(k):
        return shapely.Polygon()
    dots = shapely.buffer(shapely.points(s.xz[k]), 0.6 * s.step[k] + 0.4)
    line = shapely.boundary(plan.polygon).intersection(shapely.union_all(dots))
    land = line.buffer(landward, cap_style="flat").difference(plan.polygon)
    wet = line.buffer(seaward, cap_style="flat").intersection(plan.polygon)
    return shapely.union(land, wet)


def wall_mesh(s: Shore, top: np.ndarray, reach: float, uv: tuple[float, float],
              dry: shapely.Geometry) -> MeshData | None:  # fmt: skip
    """The concrete harbour walls: a face towards the water and a coping `CAP_M` wide."""
    wall = (s.kind == KINDS.index("wall")) & (s.route < reach)
    if not dry.is_empty:
        wall &= ~shapely.dwithin(dry, shapely.points(s.xz), 1.0)
    a = np.flatnonzero(wall[:-1] & wall[1:] & (s.run[:-1] == s.run[1:])
                       & (np.linalg.norm(s.xz[1:] - s.xz[:-1], axis=1) < 2.5 * s.step[:-1]))
    if not len(a):
        return None
    b = a + 1
    face, cap, rise = 0.25, 0.7, 0.12
    pos, nrm = [], []

    def at(i, off, y):
        q = s.xz[i] + off * s.into[i]
        return np.stack([q[:, 0], y, q[:, 1]], axis=1)

    t0, t1 = top[a] + rise, top[b] + rise
    low0, low1 = s.level[a] - WALL_DEEP_M, s.level[b] - WALL_DEEP_M
    out3 = np.stack([s.into[:, 0], np.zeros(len(s)), s.into[:, 1]], axis=1)
    up = np.tile([0.0, 1.0, 0.0], (len(a), 1))
    faces = (
        ((at(a, face, t0), at(b, face, t1), at(b, face, low1), at(a, face, low0)), out3[a]),
        ((at(a, face, t0), at(b, face, t1), at(b, -cap, t1), at(a, -cap, t0)), up),
        ((at(a, -cap, t0), at(b, -cap, t1), at(b, -cap, t1 - 0.6), at(a, -cap, t0 - 0.6)),
         -out3[a]),
    )  # fmt: skip
    idx, base = [], 0
    for quad, n in faces:
        q = np.stack(quad, axis=1)  # (K, 4, 3)
        g = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        turn = np.einsum("ij,ij->i", g, n) < 0
        q[turn] = q[turn][:, ::-1]
        pos.append(q.reshape(-1, 3))
        nrm.append(np.repeat(n, 4, axis=0))
        idx.append((base + 4 * np.arange(len(q))[:, None] + [0, 1, 2, 0, 2, 3]).ravel())
        base += 4 * len(q)
    p = np.concatenate(pos)
    return MeshData(p, np.concatenate(nrm), np.tile(uv, (len(p), 1)), np.zeros_like(p),
                    np.concatenate(idx))  # fmt: skip


_ICO_T = (1 + math.sqrt(5)) / 2
_ICO = np.array([(-1, _ICO_T, 0), (1, _ICO_T, 0), (-1, -_ICO_T, 0), (1, -_ICO_T, 0),
                 (0, -1, _ICO_T), (0, 1, _ICO_T), (0, -1, -_ICO_T), (0, 1, -_ICO_T),
                 (_ICO_T, 0, -1), (_ICO_T, 0, 1), (-_ICO_T, 0, -1), (-_ICO_T, 0, 1)])  # fmt: skip
_ICO = _ICO / np.linalg.norm(_ICO[0])
_ICO_F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9),
                   (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
                   (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
                   (8, 6, 7), (9, 8, 1)])  # fmt: skip
ROWS = ((1.6, 0.55), (0.5, 0.6), (-0.7, 0.5))  # (metres behind the shore, usual radius)
MAX_BOULDERS = 6000


def boulders(ground: WaterGround, height, reach: float, seed: int = 7) -> list[MeshData]:
    """Loose armour stones on the rock shores near the route. `height(xz)`: the final ground."""
    s = ground.shore
    k = np.flatnonzero((s.kind == KINDS.index("rock")) & (s.route < reach))
    if not len(k):
        return []
    rng = np.random.default_rng(seed)
    along = np.stack([-s.into[:, 1], s.into[:, 0]], axis=1)
    c, r, lev = [], [], []
    for back, size in ROWS:
        per = np.maximum(1, np.round(s.step[k] / (1.9 * size)).astype(int))
        i = np.repeat(k, per)
        j = np.concatenate([np.arange(n) for n in per])
        u = ((j + 0.5) / np.repeat(per, per) - 0.5) * s.step[i] + rng.uniform(-0.2, 0.2, len(i))
        b = back + rng.uniform(-0.45, 0.45, len(i))
        c.append(s.xz[i] - b[:, None] * s.into[i] + u[:, None] * along[i])
        r.append(size * rng.uniform(0.65, 1.35, len(i)))
        lev.append(s.level[i])
    c, r, lev = np.concatenate(c), np.concatenate(r), np.concatenate(lev)
    y = height(c)
    ok = np.isfinite(y)
    if not ground.dry.is_empty:
        ok &= ~shapely.dwithin(ground.dry, shapely.points(c), 2.0)
    c, r, y, lev = c[ok], r[ok], np.maximum(y, lev - 0.3)[ok], lev[ok]
    if len(c) > MAX_BOULDERS:
        near = np.argsort(shapely.distance(ground.route, shapely.points(c)))[:MAX_BOULDERS]
        c, r, y = c[near], r[near], y[near]
    out = []
    cell = np.floor(c / 60.0).astype(int)
    for g in np.unique(cell, axis=0):
        m = np.flatnonzero((cell == g).all(axis=1))
        n = len(m)
        v = _ICO[None] * rng.uniform(0.75, 1.2, (n, 12, 1))  # (n, 12, 3) knobbly
        v = v * rng.uniform([0.8, 0.55, 0.8], [1.3, 0.85, 1.3], (n, 3))[:, None, :]
        a = rng.uniform(0, 2 * math.pi, n)
        ca, sa = np.cos(a)[:, None], np.sin(a)[:, None]
        x, z = v[..., 0] * ca - v[..., 2] * sa, v[..., 0] * sa + v[..., 2] * ca
        p = np.stack([x, v[..., 1], z], axis=2) * r[m][:, None, None]
        nrm = p / np.linalg.norm(p, axis=2, keepdims=True)
        p = p + np.stack([c[m, 0], y[m] + 0.12 * r[m], c[m, 1]], axis=1)[:, None, :]
        uv = np.stack([(x + v[..., 1]) * 0.07, (z - v[..., 1]) * 0.07], axis=2)  # one stone's
        uv = uv + rng.uniform(0, 1, (n, 1, 2))
        idx = (_ICO_F[None] + 12 * np.arange(n)[:, None, None]).reshape(-1)
        out.append(MeshData(p.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2),
                            np.zeros((12 * n, 3)), idx))  # fmt: skip
    return out


