"""Corridor terrain around the road: multi-resolution points, cut/fill, one triangulation.

Design (PLAN §5.2 "Terrain", §5.3; docs/research/geo.md §2.5, §3.4, §3.5):

- **Points.** Regular grids in rings by distance from the road footprint (default 2 m cells to
  25 m, 5 m to 150 m, 12 m to 500 m, 30 m to 1.5 km), plus the road's outer shoulder edges
  (exactly the shoulder mesh's edge vertices) and the two end caps (none on a closed loop).
  Grid points within `edge_clearance_m` of the footprint are dropped, so the first terrain
  triangles join the shoulder edge exactly: no crack and no step.
- **One Delaunay triangulation** of all points (scipy/Qhull), so rings of different density
  are stitched without T-junction cracks. Triangles whose centroid or any edge midpoint lies
  inside the road footprint are removed (the road hole), as are triangles with edges longer
  than `max_edge_m` (concave hull spans).
- **Cut/fill** (geo.md §2.5): each grid point's DEM height is clamped between batter planes
  from every nearby road station: `z_edge - fill_slope * d` <= h <= `z_edge + cut_slope * d`,
  with d the distance beyond the footprint edge, widened quadratically beyond `batter_free_m`
  so the clamp fades out with distance. Taking the max/min over all nearby stations handles
  hairpins: legs share one terrain, and where two legs disagree (stacked switchbacks) the
  midpoint is used. Bridge stations put no hole in the terrain, never pull terrain up (no fill
  under a deck: where the nearest station is on a bridge, the approaches' fill batters do not
  apply either) and push it at least `bridge_clearance_m` below the deck, so under a bridge
  the real (lidar) ground shows wherever it lies lower: the creek valley, not a dug pit.
- **Deck safety net:** `clamp_heights` lowers terrain points to a ceiling (e.g.
  `geometry.bridges.deck_ceiling`) and recomputes normals and materials, so no terrain can
  rise into a bridge deck whatever the DEM says.
- **Materials by slope:** near triangles steeper than `dirt_slope_deg` are dirt/rock, the rest
  grass. Near terrain (within `near_m` of the road) is physical (`1GRASS_t###`, `1DIRT_t###`);
  far terrain is visual only.

Works in the AC horizontal plane (X = east, Z = south); heights are AC Y.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree

from driftmaps.geometry.clip import local_parts
from driftmaps.geometry.primitives import MeshData, compute_tangents
from driftmaps.geometry.road import RoadModel, footprint_polygon
from driftmaps.geometry.seams import terrain_patches

__all__ = [
    "Terrain",
    "TerrainExtra",
    "TerrainOptions",
    "build_terrain",
    "clamp_heights",
    "drop_above",
    "terrain_points",
]

DECK_END_M = 6.0  # no cut ground on a bridge deck this close to its end
DECK_SIDE_M = 1.0  # ... nor under its parapets, this far beyond the road
HOLE_GRID_M = 1e-5
ON_ROAD_M2 = 0.003  # a terrain triangle covers no more of the road than this
SLIT_M = 0.03  # no ground between two pavements that are nearer together

HeightFn = Callable[[np.ndarray, bool], np.ndarray]


@dataclass(frozen=True)
class TerrainOptions:
    # (outer distance from the footprint edge, grid cell) per ring, inner to outer. ASSUMED
    # (geo.md §3.4 suggests 1-2 m to 30 m, 4 m to 100 m, 10 m to 300 m, 30 m to 2 km).
    rings: tuple[tuple[float, float], ...] = (
        (25.0, 2.0),
        (150.0, 5.0),
        (500.0, 12.0),
        (1500.0, 30.0),
    )
    near_m: float = 150.0  # physical terrain within this distance of the footprint edge
    edge_clearance_m: float = 1.2
    cut_slope: float = 1.2  # rise/run of cut batters above the road (50 deg; ASSUMED)
    fill_slope: float = 0.6  # rise/run of fill batters below the road (31 deg; ASSUMED)
    batter_free_m: float = 20.0
    batter_widen: float = 0.05  # 1/m: quadratic widening of the batter bounds beyond free_m
    influence_m: float = 120.0
    # Terrain under a bridge deck stays this far below the road surface: the deck
    # (geometry.bridges, 1.0 m) + 0.3 m air + the cut batter over the 0.35 m railing overhang
    # (1.2 x 0.35), so the slab and its fascias never touch the ground. The real ground shows
    # wherever it lies lower (it was 3.0 m, which dug a pit under every bridge end).
    bridge_clearance_m: float = 1.8
    dirt_slope_deg: float = 35.0
    max_edge_m: float = 100.0
    station_step: int = 2  # use every n-th station for the cut/fill bounds

    @property
    def far_m(self) -> float:
        return self.rings[-1][0]


@dataclass
class Terrain:
    """The triangulated terrain. `points` (M, 2) XZ, `heights` (M,) Y, `triangles` (T, 3)
    kept triangles, then the patches along the road's edge (`seams.terrain_patches`), `near`
    (T,) physical, `dirt` (T,) steep."""

    points: np.ndarray
    heights: np.ndarray
    triangles: np.ndarray
    near: np.ndarray
    dirt: np.ndarray
    normals: np.ndarray
    is_edge: np.ndarray
    delaunay: Delaunay = field(repr=False)
    kept: np.ndarray = field(repr=False)  # (all Delaunay simplices,) bool

    @property
    def positions(self) -> np.ndarray:
        return np.stack([self.points[:, 0], self.heights, self.points[:, 1]], axis=1)

    def height_at(self, xz: np.ndarray) -> np.ndarray:
        """Terrain height under XZ points (NaN outside the kept triangles)."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        simplex = self.delaunay.find_simplex(xz)
        out = np.full(len(xz), np.nan)
        ok = simplex >= 0
        ok[ok] = self.kept[simplex[ok]]
        if not ok.any():
            return out
        t = self.delaunay.transform[simplex[ok]]
        b = np.einsum("ijk,ik->ij", t[:, :2], xz[ok] - t[:, 2])
        bary = np.concatenate([b, 1 - b.sum(axis=1, keepdims=True)], axis=1)
        verts = self.delaunay.simplices[simplex[ok]]
        out[ok] = (bary * self.heights[verts]).sum(axis=1)
        return out

    def mesh(self, select: np.ndarray, uv_tile_m: float = 8.0) -> MeshData | None:
        """The selected triangles as one mesh (planar UVs: u = X / tile, v = Z / tile, which
        is not mirrored seen from above with north up)."""
        tris = self.triangles[select]
        if len(tris) == 0:
            return None
        used = np.unique(tris)
        pos = self.positions[used]
        uvs = np.stack([pos[:, 0], pos[:, 2]], axis=1) / uv_tile_m
        data = MeshData(
            pos, self.normals[used], uvs, np.zeros_like(pos), np.searchsorted(used, tris)
        )
        return compute_tangents(data)


def _grid_in_band(
    tree: cKDTree,
    outer: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    r_min: float,
    r_max: float,
    cell: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Grid points (aligned to multiples of `cell`) whose footprint distance is in
    [r_min, r_max). Blocks of 64 cells far from the road are skipped before the fine query."""
    block = 64 * cell
    bx = np.arange(math.floor((lo[0] - r_max) / block), math.ceil((hi[0] + r_max) / block))
    bz = np.arange(math.floor((lo[1] - r_max) / block), math.ceil((hi[1] + r_max) / block))
    gx, gz = np.meshgrid(bx, bz, indexing="ij")
    centres = (np.stack([gx.ravel(), gz.ravel()], axis=1) + 0.5) * block
    d, i = tree.query(centres)
    fd = d - outer[i]
    half_diag = block * math.sqrt(0.5)
    wanted = (fd < r_max + half_diag) & (fd > r_min - half_diag - outer.max())
    pts = []
    k = np.arange(64)
    for c in centres[wanted]:
        x0, z0 = c - block / 2
        xx, zz = np.meshgrid(x0 + k * cell, z0 + k * cell, indexing="ij")
        pts.append(np.stack([xx.ravel(), zz.ravel()], axis=1))
    if not pts:
        return np.zeros((0, 2)), np.zeros(0)
    p = np.concatenate(pts)
    p = np.round(p / cell) * cell
    d, i = tree.query(p)
    fd = d - outer[i]
    keep = (fd >= r_min) & (fd < r_max)
    return p[keep], fd[keep]


@dataclass
class TerrainExtra:
    """More holes in the terrain beyond the route's own (the road network: side roads,
    junction mouths, roundabouts, see `geometry.network`).

    `footprint`: the area the network's meshes cover; `edge_points` (K, 3): the vertices on
    the outer boundary of those meshes, with their heights (the terrain joins them exactly);
    `stations` (S, 3) / `outer` (S,): more centreline points for the cut/fill batters;
    `hidden` (N - 1,): route segments whose ribbon the network replaces (no route hole or
    edge points there); grid cells are `fine_cell_m` within `fine_m` of the footprint."""

    footprint: shapely.Geometry
    edge_points: np.ndarray
    stations: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    outer: np.ndarray = field(default_factory=lambda: np.zeros(0))
    hidden: np.ndarray | None = None
    fine_m: float = 8.0
    fine_cell_m: float = 2.0
    ring_m: float = 0.6  # extra points this far outside the network near the route ...
    ring_reach_m: float = 8.0  # ... where they are within this of the route's footprint
    ring_zone: shapely.Geometry | None = None  # ... and inside this (free roam)


def _route_segments(model: RoadModel, extra: TerrainExtra | None) -> np.ndarray:
    """(N - 1,) segments that are part of the route's own hole (on the ground, not hidden)."""
    ground = ~model.bridge
    seg = ground[:-1] & ground[1:]
    if extra is not None and extra.hidden is not None:
        seg &= ~np.asarray(extra.hidden, bool)
    return seg


def terrain_points(
    model: RoadModel,
    left_outer: np.ndarray,
    right_outer: np.ndarray,
    options: TerrainOptions,
    extra: TerrainExtra | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(points (M, 2) XZ, footprint distance (M,), is_edge (M,), edge heights (M,) NaN for
    grid points). Edge points are the outer shoulder edges (minus points inside another part
    of the road) and the two end caps; bridge stations get no edge points. `extra` adds the
    network's holes and edge points, and a finer grid around them."""
    xz = model.centre[:, [0, 2]]
    ground = ~model.bridge
    lo, hi = xz.min(axis=0), xz.max(axis=0)
    seg_ground = _route_segments(model, extra)
    # Stations that get route edge points: on the ground and not inside a hidden stretch.
    holed = ground.copy()
    if extra is not None and extra.hidden is not None and len(model) > 1:
        h = np.asarray(extra.hidden, bool)
        inside = np.concatenate([h[:1], h[:-1] & h[1:], h[-1:]])
        holed &= ~inside

    # Rings by distance to the whole road (so the fine ring also runs under bridge decks);
    # the clearance around the road hole only applies to ground stations.
    tree = cKDTree(xz)
    grids, dists = [], []
    r_min = -np.inf
    for r_max, cell in options.rings:
        p, fd = _grid_in_band(tree, model.outer, lo, hi, r_min, r_max, cell)
        grids.append(p)
        dists.append(fd)
        r_min = r_max
    if ground.any():
        ground_tree = cKDTree(xz[ground])
        for k, p in enumerate(grids):
            d, i = ground_tree.query(p)
            ok = d - model.outer[ground][i] >= options.edge_clearance_m
            grids[k], dists[k] = p[ok], np.maximum(dists[k][ok], 0.0)
    extra_foot = extra.footprint if extra is not None else None
    if extra_foot is not None and not extra_foot.is_empty:
        grids, dists = _network_grid(grids, dists, tree, model, extra, options)

    # Edge points: outer shoulder edges of ground stations, plus the end caps.
    foot = footprint_polygon(left_outer, right_outer, seg_ground)
    edges = []
    for edge in (left_outer, right_outer):
        edges.append(edge[holed])
    for i in () if model.closed else (0, len(model) - 1):  # a loop has no ends
        if not holed[i]:
            continue
        a, b = left_outer[i], right_outer[i]
        n = max(2, math.ceil(np.linalg.norm(b - a) / 1.0))
        t = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
        edges.append(a + t * (b - a))
    if extra is not None and len(extra.edge_points):
        edges.append(np.asarray(extra.edge_points, np.float64).reshape(-1, 3))
    e3 = np.concatenate(edges)
    # Drop duplicates (merged fold-over points) and points inside another part of the road.
    _, first = np.unique(np.round(e3[:, [0, 2]], 4), axis=0, return_index=True)
    e3 = e3[np.sort(first)]
    if not foot.is_empty:
        e3 = e3[~shapely.contains_xy(foot.buffer(-0.05), e3[:, 0], e3[:, 2])]
    if extra_foot is not None and not extra_foot.is_empty:
        # Points inside the union of the route's hole and the network's (e.g. a route
        # shoulder edge across a junction mouth) are not on the terrain's edge.
        near = shapely.dwithin(extra_foot, shapely.points(e3[:, [0, 2]]), 0.5)
        if near.any():
            idx = np.flatnonzero(near)
            local = foot.intersection(extra_foot.buffer(30.0)) if not foot.is_empty else foot
            both = shapely.union(local, extra_foot).buffer(-0.05)
            inside = shapely.contains_xy(both, e3[idx, 0], e3[idx, 2])
            keep = np.ones(len(e3), bool)
            keep[idx[inside]] = False
            e3 = e3[keep]
    grid = np.concatenate(grids)
    fd = np.concatenate(dists)
    pts = np.concatenate([e3[:, [0, 2]], grid])
    is_edge = np.concatenate([np.ones(len(e3), bool), np.zeros(len(grid), bool)])
    heights = np.concatenate([e3[:, 1], np.full(len(grid), np.nan)])
    fdist = np.concatenate([np.zeros(len(e3)), fd])
    return pts, fdist, is_edge, heights


def _network_grid(
    grids: list[np.ndarray],
    dists: list[np.ndarray],
    tree: cKDTree,
    model: RoadModel,
    extra: TerrainExtra,
    options: TerrainOptions,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Clear the grid around the network's footprint (`edge_clearance_m`) and make it
    `fine_cell_m` within `fine_m` of it (replacing coarser ring points there)."""
    foot = extra.footprint
    band = foot.buffer(extra.fine_m, quad_segs=4)
    shapely.prepare(band)
    shapely.prepare(foot)
    cell = extra.fine_cell_m
    out_g, out_d = [], []
    for k, (p, fd) in enumerate(zip(grids, dists, strict=True)):
        if not len(p):
            out_g.append(p)
            out_d.append(fd)
            continue
        drop = shapely.dwithin(foot, shapely.points(p), options.edge_clearance_m)
        if options.rings[k][1] > cell:
            drop |= shapely.contains_xy(band, p[:, 0], p[:, 1])
        out_g.append(p[~drop])
        out_d.append(fd[~drop])
    x0, z0, x1, z1 = band.bounds
    gx = np.arange(math.floor(x0 / cell), math.ceil(x1 / cell) + 1) * cell
    gz = np.arange(math.floor(z0 / cell), math.ceil(z1 / cell) + 1) * cell
    fine = []
    for chunk in np.array_split(gx, max(1, len(gx) // 256)):
        xx, zz = np.meshgrid(chunk, gz, indexing="ij")
        q = np.stack([xx.ravel(), zz.ravel()], axis=1)
        q = q[shapely.contains_xy(band, q[:, 0], q[:, 1])]
        if len(q):
            fine.append(q)
    if fine:
        q = np.concatenate(fine)
        d, i = tree.query(q)
        fd = d - model.outer[i]
        first_ring = options.rings[0][0] if options.rings[0][1] <= cell else -np.inf
        ok = (fd >= first_ring) & (fd >= options.edge_clearance_m) & (fd < options.far_m)
        q, fd = q[ok], fd[ok]
        ok = ~shapely.dwithin(foot, shapely.points(q), options.edge_clearance_m)
        out_g.append(q[ok])
        out_d.append(np.maximum(fd[ok], 0.0))
    # A ring of points just outside the network's outline where it meets the route (junction
    # mouths, corners): the triangulation then follows those corners instead of bridging them
    # with triangles that the hole test removes (leaving holes).
    ring = shapely.segmentize(shapely.boundary(foot.buffer(extra.ring_m, quad_segs=4)), 1.0)
    q = shapely.get_coordinates(ring)
    if len(q):
        d, i = tree.query(q)
        fd = d - model.outer[i]
        ok = (fd >= 0.5) & (fd <= extra.ring_reach_m)
        if extra.ring_zone is not None:
            ok &= shapely.intersects_xy(extra.ring_zone, q)
        q, fd = q[ok], fd[ok]
        ok = ~shapely.dwithin(foot, shapely.points(q), 0.9 * extra.ring_m)
        out_g.append(q[ok])
        out_d.append(fd[ok])
    return out_g, out_d


def _batter_bounds(
    model: RoadModel,
    pts: np.ndarray,
    options: TerrainOptions,
    network: TerrainExtra | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lower/upper height bounds (M,) from the batter planes of nearby road stations (and the
    network's stations)."""
    step = max(1, options.station_step)
    idx = np.arange(0, len(model), step)
    if idx[-1] != len(model) - 1:
        idx = np.append(idx, len(model) - 1)
    xz = model.centre[idx][:, [0, 2]]
    z = model.centre[idx, 1]
    outer = model.outer[idx]
    bridge = model.bridge[idx]
    if network is not None and len(network.stations):
        st = np.asarray(network.stations, np.float64).reshape(-1, 3)
        xz = np.concatenate([xz, st[:, [0, 2]]])
        z = np.concatenate([z, st[:, 1]])
        outer = np.concatenate([outer, np.asarray(network.outer, np.float64)])
        bridge = np.concatenate([bridge, np.zeros(len(st), bool)])
    tree = cKDTree(xz)
    k = min(48, len(idx))
    lo = np.full(len(pts), -np.inf)
    hi = np.full(len(pts), np.inf)
    for c0 in range(0, len(pts), 100_000):
        p = pts[c0 : c0 + 100_000]
        d, j = tree.query(p, k=k, distance_upper_bound=options.influence_m + outer.max())
        if k == 1:
            d, j = d[:, None], j[:, None]
        valid = np.isfinite(d)
        jj = np.where(valid, j, 0)
        dd = np.maximum(np.where(valid, d, 0.0) - outer[jj], 0.0)
        extra = options.batter_widen * np.maximum(dd - options.batter_free_m, 0.0) ** 2
        zz = z[jj]
        br = bridge[jj]
        lower = np.where(br, -np.inf, zz - options.fill_slope * dd - extra)
        upper = np.where(
            br,
            zz - options.bridge_clearance_m + options.cut_slope * dd + extra,
            zz + options.cut_slope * dd + extra,
        )
        lower = np.where(valid, lower, -np.inf)
        upper = np.where(valid, upper, np.inf)
        # Under a deck (nearest station on a bridge) nothing fills the ground up: the
        # approaches' fill batters would otherwise raise the valley floor under short bridges.
        under_deck = valid[:, 0] & br[:, 0]
        lower[under_deck] = -np.inf
        lo[c0 : c0 + len(p)] = lower.max(axis=1)
        hi[c0 : c0 + len(p)] = upper.min(axis=1)
    return lo, hi


def build_terrain(
    model: RoadModel,
    left_outer: np.ndarray,
    right_outer: np.ndarray,
    height_fn: HeightFn,
    options: TerrainOptions | None = None,
    extra: TerrainExtra | None = None,
    water=None,
) -> Terrain:
    """Triangulated corridor terrain. `height_fn(xz (M, 2), far)` returns DEM heights in AC Y
    (relative to the same reference as the road); `far` is True for points beyond `near_m`,
    which may come from a coarser source. NaN heights are filled from the nearest valid point.
    `extra`: the road network's holes, edge points and batter stations (`TerrainExtra`);
    `water`: the shores and beds of the water beside the road (`shores.WaterGround`)."""
    options = options or TerrainOptions()
    pts, fdist, is_edge, heights = terrain_points(model, left_outer, right_outer, options, extra)
    if water is not None:
        dry = footprint_polygon(left_outer, right_outer, _route_segments(model, extra))
        if extra is not None and not extra.footprint.is_empty:
            dry = shapely.union(extra.footprint, dry)
        water.begin(dry)
        pts, fdist, is_edge, heights = water.add_points(
            pts, fdist, is_edge, heights, lambda xz: height_fn(xz, False))
    grid = ~is_edge
    gi = np.flatnonzero(grid)
    far = fdist[gi] >= options.near_m
    dem = np.full(len(gi), np.nan)
    if (~far).any():
        dem[~far] = height_fn(pts[gi[~far]], False)
    if far.any():
        dem[far] = height_fn(pts[gi[far]], True)
    bad = ~np.isfinite(dem)
    if bad.all():
        raise ValueError("no terrain heights: the DEM has no data around the road")
    if bad.any():
        good = np.flatnonzero(~bad)
        _, nn = cKDTree(pts[gi[good]]).query(pts[gi[bad]])
        dem[bad] = dem[good[nn]]
    lo, hi = _batter_bounds(model, pts[gi], options, extra)
    clamped = np.clip(dem, lo, hi)
    conflict = lo > hi
    clamped[conflict] = 0.5 * (lo[conflict] + hi[conflict])
    if water is not None:
        clamped = water.shape(pts[gi], clamped, lo, heights[gi])
    heights = heights.copy()
    heights[gi] = clamped

    tri = Delaunay(pts)
    simplices = tri.simplices
    a, b, c = (pts[simplices[:, k]] for k in range(3))
    # The hole reaches the first station on a bridge: the metre before it is road, and a strip
    # of ground left there lies across the lanes.
    seg_road = _route_segments(model, extra)
    seg_road |= model.bridge[:-1] != model.bridge[1:]
    if extra is not None and extra.hidden is not None:
        seg_road &= ~np.asarray(extra.hidden, bool)
    foot = footprint_polygon(left_outer, right_outer, seg_road)
    keep = np.ones(len(simplices), bool)
    hole = foot
    if extra is not None and not extra.footprint.is_empty:
        hole = shapely.union(extra.footprint, foot)
    # On a fine grid: with outlines that all but touch, GEOS 3.14 finds that a triangle in the
    # middle of the road does not meet the hole at all, and the ground stays there.
    hole = shapely.set_precision(hole, HOLE_GRID_M)
    if not hole.is_empty:
        hole = _without_slits(hole)
        polys = shapely.polygons(pts[simplices])
        near = local_parts(hole, polys)
        touch = np.flatnonzero(shapely.intersects(near, polys))
        over = shapely.area(shapely.intersection(near[touch], polys[touch]))
        most = np.minimum(ON_ROAD_M2, 0.5 * shapely.area(polys[touch]))
        keep[touch[over > most]] = False
    edge_len = np.max(
        [
            np.linalg.norm(a - b, axis=1),
            np.linalg.norm(b - c, axis=1),
            np.linalg.norm(c - a, axis=1),
        ],
        axis=0,
    )
    short = edge_len <= options.max_edge_m
    # What is left of the triangles over the road's edge, cut along it.
    edge = is_edge & np.isfinite(heights)
    # (None on a bridge's first metres: at the road's height they would lie on its deck, and the
    # abutment hides the gap.)
    ends = model.s[:-1][model.bridge[:-1] != model.bridge[1:]]
    if len(ends):
        mid = 0.5 * (model.s[:-1] + model.s[1:])
        seg = model.bridge[:-1] & model.bridge[1:]
        seg &= np.abs(mid[:, None] - ends).min(axis=1) < DECK_END_M
        across = left_outer - right_outer
        across *= DECK_SIDE_M / np.maximum(np.linalg.norm(across, axis=1), 1e-9)[:, None]
        deck = footprint_polygon(left_outer + across, right_outer - across, seg)
        hole = shapely.set_precision(shapely.union(hole, deck), HOLE_GRID_M)
    patch = terrain_patches(hole, pts, heights, simplices[short & ~keep], edge,
                            _deck_end_outline(model, left_outer, right_outer))  # fmt: skip
    keep &= short
    tris = simplices[keep]
    if patch is not None:
        pts = np.concatenate([pts, patch[0]])
        heights = np.concatenate([heights, patch[1]])
        is_edge = np.concatenate([is_edge, np.ones(len(patch[0]), bool)])
        tris = np.concatenate([tris, patch[2]])

    # Delaunay simplices may be clockwise; make every kept triangle face up (+Y) in AC space.
    pos = np.stack([pts[:, 0], heights, pts[:, 1]], axis=1)
    n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    flip = n[:, 1] < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    vnorm, dirt = _shading(pts, heights, tris, options.dirt_slope_deg)
    tcent = (pts[tris[:, 0]] + pts[tris[:, 1]] + pts[tris[:, 2]]) / 3.0
    xz = model.centre[:, [0, 2]]
    d, i = cKDTree(xz).query(tcent)
    cfd = d - model.outer[i]
    near = cfd < options.near_m
    return Terrain(
        points=pts,
        heights=heights,
        triangles=tris,
        near=near,
        dirt=dirt,
        normals=vnorm,
        is_edge=is_edge,
        delaunay=tri,
        kept=keep,
    )


def _without_slits(hole: shapely.Geometry) -> shapely.Geometry:
    """The `hole` with the hair-thin slits in it closed. Ground was left in them, at heights from
    beyond their ends: blades up to 20 cm high through the road, where a driveway all but meets
    the curb or another driveway."""
    shut = hole.buffer(0.5 * SLIT_M, join_style="mitre").buffer(-0.5 * SLIT_M, join_style="mitre")
    slits = [p for p in shapely.get_parts(shut.difference(hole))
             if p.geom_type == "Polygon" and p.length > 2.0 * SLIT_M]  # fmt: skip
    if not slits:
        return hole
    slits = shapely.union_all(shapely.buffer(slits, 10.0 * HOLE_GRID_M, join_style="mitre"))
    return shapely.set_precision(shapely.union(hole, slits), HOLE_GRID_M)


def _deck_end_outline(
    model: RoadModel, left_outer: np.ndarray, right_outer: np.ndarray, step_m: float = 0.5
) -> np.ndarray:
    """Points (K, 3) along the road's edge between the last station on the ground and the
    first one on a bridge. The edge comes in there from the sidewalk's back, 0.2 m above the
    road, to the deck's corner at the road's height, and the ground cut along it took the
    sidewalk's height all the way: it stood up through the deck's corner."""
    out = [np.zeros((0, 3))]
    for k in np.flatnonzero(model.bridge[:-1] != model.bridge[1:]):
        g, d = (k, k + 1) if model.bridge[k + 1] else (k + 1, k)  # ground, deck
        for edge in (left_outer, right_outer):
            n = max(1, math.ceil(float(np.linalg.norm(edge[d] - edge[g])) / step_m))
            t = np.linspace(0.0, 1.0, n + 1)[1:, None]
            out.append(edge[g] + t * (edge[d] - edge[g]))
    return np.concatenate(out)


def _shading(
    pts: np.ndarray, heights: np.ndarray, tris: np.ndarray, dirt_slope_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """(vertex normals (M, 3), dirt flag per triangle (T,)) of up-facing triangles."""
    pos = np.stack([pts[:, 0], heights, pts[:, 1]], axis=1)
    n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    vnorm = np.zeros_like(pos)
    for k in range(3):
        np.add.at(vnorm, tris[:, k], n)
    length = np.linalg.norm(vnorm, axis=1)
    vnorm = np.where(
        length[:, None] > 1e-12, vnorm / np.maximum(length, 1e-12)[:, None], [0.0, 1.0, 0.0]
    )
    tri_n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    dirt = tri_n[:, 1] < math.cos(math.radians(dirt_slope_deg))
    return vnorm, dirt


def clamp_heights(
    terrain: Terrain, ceiling: np.ndarray, options: TerrainOptions | None = None
) -> tuple[Terrain, int]:
    """Lower every grid point above `ceiling` (M,) (one value per `terrain.points`; +inf = no
    limit, e.g. `geometry.bridges.deck_ceiling(model, plans, terrain.points)`) to it.

    The road's shoulder-edge points are never moved (they must meet the road mesh). Normals
    and the grass/dirt split are recomputed; triangle winding stays valid because lowering
    a point does not change a triangle's orientation seen from above. Returns the new terrain
    and how many points moved."""
    options = options or TerrainOptions()
    ceiling = np.asarray(ceiling, np.float64).reshape(-1)
    if ceiling.shape != terrain.heights.shape:
        raise ValueError(f"need one ceiling per terrain point, got {ceiling.shape}")
    move = (terrain.heights > ceiling) & ~terrain.is_edge
    if not move.any():
        return terrain, 0
    heights = np.where(move, ceiling, terrain.heights)
    normals, dirt = _shading(terrain.points, heights, terrain.triangles, options.dirt_slope_deg)
    out = dataclasses.replace(terrain, heights=heights, normals=normals, dirt=dirt)
    return out, int(move.sum())


def drop_above(
    terrain: Terrain,
    ceiling_fn: Callable[[np.ndarray], np.ndarray],
    options: TerrainOptions | None = None,
    *,
    tolerance_m: float = 0.25,
) -> tuple[Terrain, int]:
    """Remove the triangles that still rise more than `tolerance_m` above a ceiling after
    `clamp_heights` (`ceiling_fn(xz (K, 2)) -> (K,)`, +inf = no limit, e.g.
    `geometry.bridges.deck_ceiling`), tested at each triangle's centroid and edge midpoints.

    `clamp_heights` never moves the road's shoulder-edge points, so where a bridge starts,
    triangles fanning from the last edge points on the ground across the deck (to the far
    shoulder edge, or to a side road's edge beside the deck) keep road height and poke
    through the deck and its shoulders. Under a deck such a triangle has no business at
    road height at all: the abutment block hides the gap it leaves. Returns the new terrain
    and how many triangles were dropped."""
    options = options or TerrainOptions()
    tris = terrain.triangles
    if len(tris) == 0:
        return terrain, 0
    p, h = terrain.points, terrain.heights
    w = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
    xz = np.einsum("sk,tkd->tsd", w, p[tris])  # (T, 4, 2)
    y = np.einsum("sk,tk->ts", w, h[tris])  # (T, 4)
    lim = np.asarray(ceiling_fn(xz.reshape(-1, 2)), np.float64).reshape(y.shape)
    drop = np.any(y > lim + tolerance_m, axis=1)
    if not drop.any():
        return terrain, 0
    kept = terrain.kept.copy()  # (the triangles after the kept simplices are the patches)
    whole = np.flatnonzero(kept)
    kept[whole[drop[: len(whole)]]] = False
    tris = tris[~drop]
    normals, dirt = _shading(p, h, tris, options.dirt_slope_deg)
    out = dataclasses.replace(
        terrain, triangles=tris, near=terrain.near[~drop], dirt=dirt, normals=normals, kept=kept
    )
    return out, int(drop.sum())


def tile_keys(terrain: Terrain, select: np.ndarray, tile_m: float) -> np.ndarray:
    """(T, 2) integer tile index of each triangle's centroid."""
    tris = terrain.triangles
    cent = terrain.points[tris].mean(axis=1)
    return np.floor(cent / tile_m).astype(np.int64)
