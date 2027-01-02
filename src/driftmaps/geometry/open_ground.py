"""Footpaths, squares, shop front pavements, golf courses, flower beds and swimming pools as
surfaces of their own, instead of the aerial photo stretched over the ground (`geo.open_ground`
data, checked against the photo).

Everything follows the terrain's own triangles (`places.Drape`), `LIFT_M` above it, never on a
road, sidewalk, building, driveway or another recognized place, and each surface once: what is
laid first keeps its ground (paths, squares, shop fronts, pools, bunkers, greens, tees, beds,
fairways).

**Paths.** The mapped line, in the width and surface of its tags; without them by what it is
(`_width`) and by the photo's colour under it (`_surface`): grey is asphalt or concrete, brown a
trail; a line the photo shows as plain lawn is left out. The map is often a metre or two beside
the photo's path, and both would show: the line moves onto the photo's (`_Lines.settle`), joints
together. A sidewalk mapped as a line of its own is left out where the road already has one, and
so is any path that runs right along a built one. Ends near a sidewalk or road reach it.
A footbridge is a deck with rails from bank to bank.

**Shop fronts** (`_Planner.fronts`): behind the walk of a main street (`geometry.paved_front`) the
pavement goes on to the walls, up to `FRONT_M` deep, except where the photo shows green.

**Golf**: bunkers with a grass lip, greens with a collar and a flag, tees, striped fairways.

**Pools**: water, coping and a deck; the mapped ones and those the photo clearly shows
(`photo_pools`): the turquoise of a pool, the size and shape of one, in the yard of a house.

Lawns, parks and meadows keep the photo: it shows their real colour, and up close the terrain's
shader lays grass over it. What a car can reach (`corridor`) is `1ROAD` physics, the rest is
visual only.

**Benches, bins and picnic tables** (`stand_things`) stand where they are mapped, beside the
sidewalk or path if the map puts them on it.

**Tree pits** (`tree_pits`): a street tree in the pavement stands in an opening with mulch.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
import shapely.ops
from scipy import ndimage

from driftmaps.ac.open_ground_textures import TILE_M, open_ground_texture
from driftmaps.ac.scene import HIDDEN_WALL_FLAGS, Scene, ks_per_pixel
from driftmaps.geo.open_ground import OpenGround, OpenPath, Thing
from driftmaps.geometry import place_photo as photo
from driftmaps.geometry.places import Drape
from driftmaps.geometry.primitives import MeshData, merge

__all__ = ["GroundContext", "GroundMesh", "OpenGroundBuild", "add_open_ground",
           "photo_pools", "plan_open_ground", "stand_things",
           "tree_pits"]  # fmt: skip

LIFT_M = 0.05  # above the terrain, as the parking lots
EDGE_LIFT_M = 0.012  # at the edge of a road's own surfaces: no step there
MAX_DISTANCE_M = 220.0  # from the driven line
CELL_M = 200.0
FRONT_M = 11.0  # a shop front's pavement reaches at most this far behind the walk
END_REACH_M = 5.0  # a path's end this near a sidewalk reaches it
TWIN_M = 2.2  # a path this close beside a built pavement ...
WALK_TWIN_M = 7.0  # ... or a mapped sidewalk this close to a built one is the same one
SAME_WALK_M = 4.0  # a surveyed sidewalk this close to a mapped one is the same one
TWIN_RUN_M = 9.0
SHIFT_MAX_M = 3.0  # a path moves at most this far onto the photo's
LOD_M = 380.0
# surface key -> (material name, texture stem or None for the build's own, metres per repeat)
MATERIALS: dict[str, tuple[str, str, float]] = {
    "asphalt": ("road_old", "asphalt_old", 16.0),
    "concrete": ("dm_og_slabs", "dm_og_slabs", TILE_M["dm_og_slabs"]),
    **{k: (f"dm_og_{k}", f"dm_og_{k}", TILE_M[f"dm_og_{k}"])
       for k in ("pavers", "wood", "trail", "screenings", "green", "fairway", "sand", "flowers",
                 "pool", "pit")},
}  # fmt: skip
HARD = ("asphalt", "concrete", "pavers", "wood")
_SURFACES = {
    "asphalt": "asphalt", "paved": "asphalt", "chipseal": "asphalt",
    "concrete": "concrete", "concrete:plates": "concrete", "concrete:lanes": "concrete",
    "paving_stones": "pavers", "sett": "pavers", "cobblestone": "pavers", "bricks": "pavers",
    "brick": "pavers", "unhewn_cobblestone": "pavers", "paving_stones:lanes": "pavers",
    "wood": "wood", "boardwalk": "wood",
    "gravel": "screenings", "fine_gravel": "screenings", "compacted": "screenings",
    "pebblestone": "screenings", "unpaved": "screenings", "stone": "screenings",
    "dirt": "trail", "ground": "trail", "earth": "trail", "mud": "trail", "woodchips": "trail",
    "grass": "", "sand": "sand",
}  # fmt: skip


@dataclass
class GroundContext:
    """What the planner reads of the build (AC XZ)."""

    projection: object  # geo.project.LocalProjection
    terrain: object
    ground: Callable[[np.ndarray], np.ndarray]
    route_xz: np.ndarray
    paved: shapely.Geometry  # roads with their curbs, boulevards and sidewalks
    walks: shapely.Geometry | None = None  # the built sidewalks and paths beside the roads
    lawn_walks: Sequence[np.ndarray] = ()  # surveyed, along streets without curbs (AC XZ)
    fronts: shapely.Geometry | None = None  # paved boulevards (`paved_front`)
    corridor: shapely.Geometry | None = None  # where a car can get
    buildings: Sequence[shapely.Geometry] = ()
    taken: Sequence[shapely.Geometry] = ()  # parking lots, pitches, ponds, driveways ...
    aerial: object | None = None

    def __post_init__(self) -> None:
        # A long map's roads can come with stray points or lines between them: such a collection
        # has no boundary to ask for.
        if self.paved.geom_type == "GeometryCollection":
            self.paved = _union(_polys(self.paved, 0.0))


@dataclass
class GroundMesh:
    name: str
    material: str
    mesh: MeshData
    flags: dict


@dataclass
class OpenGroundBuild:
    meshes: list[GroundMesh] = field(default_factory=list)
    built: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    solid: shapely.Geometry = field(default_factory=shapely.Polygon, repr=False)  # no plants here
    covered: list = field(default_factory=list, repr=False)  # all of it
    walked: shapely.Geometry = field(default_factory=shapely.Polygon, repr=False)  # + roads
    path_m: float = 0.0
    moved: list[float] = field(default_factory=list, repr=False)
    seconds: float = 0.0

    def stats(self) -> dict:
        return {"built": dict(sorted(self.built.items())),
                "skipped": dict(sorted(self.skipped.items())),
                "path_m": round(self.path_m),
                "moved_m": round(float(np.median(self.moved)), 2) if self.moved else 0.0,
                "meshes": len(self.meshes),
                "vertices": int(sum(m.mesh.vertex_count for m in self.meshes)),
                "seconds": round(self.seconds, 1)}  # fmt: skip


def _xz(projection, lonlat: np.ndarray) -> np.ndarray:
    en = projection.to_xy(np.asarray(lonlat, np.float64).reshape(-1, 2))
    return np.stack([en[:, 0], -en[:, 1]], axis=1)


def _polys(geom: shapely.Geometry, least: float = 0.02) -> list[shapely.Polygon]:
    return [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > least]


def _union(geoms: Sequence) -> shapely.Geometry:
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    return shapely.union_all(geoms) if geoms else shapely.Polygon()


# --------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------


def _metres(text: str | None) -> float | None:
    num = "".join(ch for ch in (text or "").split(";")[0] if ch.isdigit() or ch == ".")
    try:
        v = float(num)
    except ValueError:
        return None
    return v * 0.3048 if "'" in str(text) or "ft" in str(text) else v


def _width(p: OpenPath) -> float:
    """The `width` tag, else what such paths usually have in Ontario towns (ASSUMED)."""
    w = _metres(p.tags.get("width"))
    if w is not None and 0.5 <= w <= 12.0:
        return w
    way = p.tags.get("highway", "")
    if p.kind == "cart":
        return 2.4
    if p.kind == "walk":
        return 1.6
    if way == "pedestrian":
        return 4.5
    if way == "cycleway" or p.tags.get("bicycle") == "designated":
        return 3.0
    if p.kind == "steps":
        return 2.0
    return 1.8


class _Lines:
    """The paths' lines in XZ, moved together onto the photo's."""

    def __init__(self, paths: Sequence[OpenPath], xz: Sequence[np.ndarray]) -> None:
        self.paths, self.xz = list(paths), [np.asarray(p, float) for p in xz]

    def settle(self, sample: Callable[[np.ndarray], np.ndarray] | None) -> list[float]:
        """Every line moved sideways, at most `SHIFT_MAX_M`, to where the photo shows a strip
        between grass; ends that meet move together. Returns how far each moved."""
        if sample is None:
            return []
        offs = np.arange(-SHIFT_MAX_M - 1.5, SHIFT_MAX_M + 1.51, 0.5)
        cut, probe = [], []
        for ln in self.xz:
            line = shapely.LineString(ln)
            n = max(2, int(line.length / 2.0) + 1)
            at = shapely.get_coordinates(shapely.line_interpolate_point(
                line, np.linspace(0, line.length, n)))  # fmt: skip
            tan = np.gradient(at, axis=0)
            tan /= np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
            nrm = np.stack([-tan[:, 1], tan[:, 0]], axis=1)
            cut.append((at, nrm))
            probe.append((at[:, None] + offs[None, :, None] * nrm[:, None]).reshape(-1, 2))
        if not probe:
            return []
        px = sample(np.concatenate(probe))
        ndvi = (px[:, 3] - px[:, 0]) / (px[:, 3] + px[:, 0] + 1.0)
        shifts, k = [], 0
        for (at, _), p in zip(cut, self.paths, strict=True):
            m = len(at) * len(offs)
            v = np.nan_to_num(ndvi[k : k + m].reshape(len(at), -1), nan=0.0)
            k += m
            shifts.append(_best_shift(v, offs, _width(p)))
        # What the ends that share a point do, they do together.
        ends: dict[tuple, list[np.ndarray]] = defaultdict(list)
        for (at, nrm), d in zip(cut, shifts, strict=True):
            for e in (0, -1):
                ends[tuple(np.round(at[e], 1))].append(nrm[e] * d[e])
        moved = []
        for j, ((at, nrm), d) in enumerate(zip(cut, shifts, strict=True)):
            move = nrm * d[:, None]
            s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(at, axis=0).T))]
            for e, away in ((0, s), (-1, s[-1] - s)):
                want = np.mean(ends[tuple(np.round(at[e], 1))], axis=0) - move[e]
                move = move + want * np.clip(1.0 - away / 8.0, 0.0, 1.0)[:, None]
            moved.append(float(np.median(np.hypot(*move.T))))
            self.xz[j] = np.asarray(shapely.LineString(at + move).simplify(0.08).coords)
        return moved


def _best_shift(ndvi: np.ndarray, offs: np.ndarray, width: float) -> np.ndarray:
    """(S,) sideways offsets where the cross-sections `ndvi` (S, O) show a bare strip `width`
    wide between green; 0 where they show none."""
    v = ndimage.uniform_filter1d(ndvi, min(9, len(ndvi)), axis=0, mode="nearest")
    half = max(width / 2, 0.75)
    tries = offs[np.abs(offs) <= SHIFT_MAX_M + 1e-6]
    score = np.empty((len(v), len(tries)))
    for k, o in enumerate(tries):
        inside = np.abs(offs - o) <= half + 1e-6
        beside = (np.abs(offs - o) > half + 0.2) & (np.abs(offs - o) <= half + 1.3)
        score[:, k] = v[:, beside].mean(axis=1) - v[:, inside].mean(axis=1)
    best = score.argmax(axis=1)
    sure = score[np.arange(len(v)), best] > 0.05
    if sure.mean() < 0.25:
        return np.zeros(len(v))
    at = np.flatnonzero(sure)
    d = np.interp(np.arange(len(v)), at, tries[best[at]])
    d = ndimage.median_filter(d, size=min(15, len(d)), mode="nearest")
    return ndimage.uniform_filter1d(d, min(11, len(d)), mode="nearest")


def _surface(p: OpenPath, px: np.ndarray | None) -> str:
    """The surface key of a path; `px` the photo under its middle. "" : nothing is built."""
    tag = p.tags.get("surface", "").split(";")[0]
    if tag in _SURFACES:
        return _SURFACES[tag]
    usual = {"walk": "concrete", "steps": "concrete", "cart": "asphalt"}.get(p.kind)
    if px is None or not np.isfinite(px[:, 0]).any():
        way = p.tags.get("highway")
        return usual or {"path": "screenings", "bridleway": "trail"}.get(way, "asphalt")
    px = px[np.isfinite(px[:, 0])]
    got = photo.classes(px)
    lum = px[:, :3].mean(axis=1)
    if usual:
        return usual
    veg = float(got["veg"].mean())
    informal = p.tags.get("informal") == "yes" or "trail_visibility" in p.tags
    if veg > 0.6:  # lawn, or trees above it: only what somebody called a path in the woods
        return "trail" if p.tags.get("highway") in ("path", "bridleway") else ""
    if informal:
        return "trail"
    bare = px[~got["veg"]]
    r, g, b = np.median(bare[:, :3], axis=0)
    if (r - b) / (r + g + b) > 0.075:  # brown
        return "trail" if float(np.median(lum)) < 125.0 else "screenings"
    return "concrete" if float(np.median(bare[:, :3].mean(axis=1))) > 158.0 else "asphalt"


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    return list(zip(d[::2].tolist(), d[1::2].tolist(), strict=True))


def without_twins(ln: np.ndarray, built, near_m: float, run_m: float = TWIN_RUN_M) -> list:
    """The parts of a line that do not run along `built` (within `near_m` for `run_m` or more):
    crossing it or ending at it is fine."""
    line = shapely.LineString(ln)
    if built is None or built.is_empty or line.length < 1.0:
        return [ln]
    s = np.linspace(0.0, line.length, max(2, int(line.length) + 1))
    pts = shapely.line_interpolate_point(line, s)
    shapely.prepare(built)
    near = shapely.dwithin(built, pts, near_m)
    keep = np.ones(len(s), bool)
    for a, b in _runs(near):
        if s[b - 1] - s[a] >= run_m:
            keep[a:b] = False
    if keep.all():
        return [ln]
    return [shapely.get_coordinates(shapely.ops.substring(line, s[a], s[b - 1]))
            for a, b in _runs(keep) if s[b - 1] - s[a] > 3.0]  # fmt: skip


def reach_ends(
    ln: np.ndarray, built, reach_m: float = END_REACH_M, ahead: bool = False
) -> np.ndarray:
    """The line with its ends led onto `built` where they stop just short of it (`ahead`: only
    where the line heads there, not sideways from a sidewalk beside the road)."""
    if built is None or built.is_empty:
        return ln
    out = [np.asarray(ln, float)]
    for e in (0, -1):
        p = shapely.Point(ln[e])
        d = built.distance(p)
        if 0.0 < d <= reach_m:
            q = np.asarray(shapely.ops.nearest_points(built, p)[0].coords[0])
            if ahead:
                line = shapely.LineString(ln if e else ln[::-1])
                back = line.interpolate(max(line.length - 2.0, 0.0))
                on = np.asarray(ln[e]) - np.asarray(back.coords[0])
                if (q - ln[e]) @ on < 0.5 * d * float(np.hypot(*on)):
                    continue
            q = q + (q - ln[e]) / max(d, 1e-9) * 0.3
            out.insert(0, q[None]) if e == 0 else out.append(q[None])
    return np.concatenate(out)


# --------------------------------------------------------------------------------------------
# Pools in the photo
# --------------------------------------------------------------------------------------------

POOL_M2 = (14.0, 130.0)
POOL_RES_M = 0.5


def pool_pixels(px: np.ndarray) -> np.ndarray:
    """Pixels (..., 4) in a pool's turquoise: blue and green well over red, and dark in the near
    infrared, which paint, tarpaulins and blue cars are not. In the spring photos most pools
    are covered or dark: only the open blue ones are recognized."""
    r, g, b, n = (px[..., k] for k in range(4))
    pale = (g > 1.18 * r) & (b > 1.15 * r) & (n < 0.8 * g) & (n < 1.05 * r)
    deep = (g > 1.26 * r) & (b > 1.2 * r) & (b > 0.9 * g) & (n < 1.1 * b)
    return (g > 48) & (b < 1.4 * g) & (pale | deep)


def photo_pools(
    px: np.ndarray, x0: float, z0: float, res: float, keep_off=None, houses=None
) -> list[shapely.Polygon]:
    """Pools in a photo square (H, W, 4) whose top left corner is at (x0, z0): blobs of
    `pool_pixels` as big and as compact as a pool, off `keep_off` and within 30 m of a house."""
    mask = ndimage.binary_closing(pool_pixels(px), iterations=1)
    lab, n = ndimage.label(mask)
    out = []
    for k, box in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[box] == k
        area = float(m.sum()) * res * res
        if not POOL_M2[0] <= area <= POOL_M2[1]:
            continue
        g = photo.band_mask_polygon(np.pad(m, 1), x0 + (box[1].start - 1) * res,
                                    z0 + (box[0].start - 1) * res, res)  # fmt: skip
        g = max(_polys(g), key=lambda p: p.area, default=None)
        if g is None:
            continue
        rect = shapely.minimum_rotated_rectangle(g)
        a, b = sorted(np.hypot(*np.diff(np.asarray(rect.exterior.coords)[:3], axis=0).T))
        hull = g.convex_hull
        if a < 2.6 or b > 3.5 * a or g.area < 0.72 * hull.area:
            continue
        if keep_off is not None and keep_off.intersects(hull):
            continue
        if houses is not None and not shapely.dwithin(houses, hull, 30.0):
            continue
        if hull.area >= 0.86 * rect.area:
            out.append(rect)
        else:
            out.append(hull.buffer(0.5).buffer(-0.5).simplify(0.15))
    return out


# --------------------------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------------------------


class _Planner:
    def __init__(self, ctx: GroundContext) -> None:
        self.ctx = ctx
        self.drape = Drape(ctx.terrain)
        self.out = OpenGroundBuild()
        self.groups: dict[tuple, list[MeshData]] = {}
        self.route = shapely.LineString(ctx.route_xz)
        self.near = self.route.buffer(MAX_DISTANCE_M, quad_segs=4)
        shapely.prepare(self.near)
        self.house_tree = shapely.STRtree(list(ctx.buildings))
        self.built = ctx.paved
        self.hard = ctx.paved  # what `free` keeps off, besides `off` and what is laid
        off = [*(b.buffer(0.02) for b in ctx.buildings), *ctx.taken]
        self.off = [g for g in off if g is not None and not g.is_empty]
        self.tree = shapely.STRtree(self.off)
        self.laid: list[shapely.Geometry] = []
        self.solid: list[shapely.Geometry] = []
        for g in (ctx.paved, ctx.corridor):
            if g is not None:
                shapely.prepare(g)
        self.edge = None
        if not ctx.paved.is_empty:
            self.edge = shapely.STRtree(_segments(ctx.paved.boundary))

    def free(self, geom: shapely.Geometry) -> shapely.Geometry:
        """`geom` without roads, houses, places and what is laid already."""
        g = geom if geom.is_valid else shapely.make_valid(geom)
        cut = [self.off[i] for i in self.tree.query(g, predicate="intersects")]
        cut += [self.hard] if self.hard.intersects(g) else []
        cut += [o for o in self.laid if o.intersects(g)]
        for c in cut:
            try:
                g = g.difference(c)
            except shapely.errors.GEOSException:
                g = shapely.difference(g.buffer(0), c.buffer(0), grid_size=0.001)
        return g

    def lay(
        self, geom: shapely.Geometry, key: str, *, uv=None, lift=0.0, solid: bool = False,
        take: bool = True, clip: bool = True,
    ) -> float:  # fmt: skip
        """Lays one surface on the ground that is still free. `lift` (metres, or a function of
        XZ) is added to `LIFT_M`. Returns the area."""
        g = self.free(geom) if clip else geom
        parts = _polys(g, 0.3)
        if not parts:
            return 0.0
        g = shapely.union_all(parts) if len(parts) > 1 else parts[0]
        tile = MATERIALS[key][2]
        uv = uv or (lambda xz: np.asarray(xz, float) / tile)
        zones = [("ground_", g)]
        cor = self.ctx.corridor
        if key in HARD and cor is not None and cor.intersects(g):
            zones = [("1ROAD_ground_", g.intersection(cor)), ("ground_", g.difference(cor))]
        for group, z in zones:
            for part in _polys(z, 0.02):
                mesh = self.drape.mesh(part, 0.0, uv)
                if mesh is None:
                    continue
                xz = mesh.positions[:, [0, 2]]
                up = LIFT_M + (lift(xz) if callable(lift) else lift)
                if self.edge is not None:  # level with the road's surfaces where they meet
                    pts = shapely.points(xz)
                    i, d = self.edge.query_nearest(pts, max_distance=0.8, return_distance=True,
                                                   all_matches=False)  # fmt: skip
                    k = np.ones(len(xz))
                    k[i[0]] = np.clip(d / 0.8, 0.0, 1.0)
                    up = EDGE_LIFT_M + (up - EDGE_LIFT_M) * k
                pos = mesh.positions.copy()
                pos[:, 1] += up
                mesh.positions = pos
                c = np.floor(xz.mean(axis=0) / CELL_M).astype(int)
                self.groups.setdefault((group, key, *c.tolist()), []).append(mesh)
        if take:
            self.laid.append(g)
        if solid:
            self.solid.append(g)
        return float(g.area)

    # -- paths ---------------------------------------------------------------------------------

    def sample(self, xz: np.ndarray, res: float = 0.4) -> np.ndarray:
        self.ctx.aerial.prefetch(xz, res)
        return self.ctx.aerial.sample_at(xz, res)

    def paths(self, paths: Sequence[OpenPath]) -> None:
        near = []
        for p in paths:
            if p.kind == "crossing":
                continue
            xz = _xz(self.ctx.projection, p.lonlat)
            line = shapely.LineString(xz)
            if line.length < 1.0 or not self.near.intersects(line):
                continue
            near.append((p, xz))
        # Along streets without curbs the surveyed sidewalks, not the map's rougher ones.
        lawn = [np.asarray(xz, float) for xz in self.ctx.lawn_walks if len(xz) > 1]
        beside = _union([shapely.LineString(xz) for xz in lawn])
        near = [(p, q) for p, xz in near for q in (
            without_twins(xz, beside, SAME_WALK_M) if p.kind == "walk" else [xz])]  # fmt: skip
        near += [(OpenPath(0, "walk", np.zeros((0, 2)), {}), xz) for xz in lawn
                 if self.near.intersects(shapely.LineString(xz))]  # fmt: skip
        if not near:
            return
        lines = _Lines([p for p, _ in near], [x for _, x in near])
        sample = self.sample if self.ctx.aerial is not None else None
        self.out.moved = lines.settle(sample)
        under = []
        for xz in lines.xz:
            ln = shapely.LineString(xz)
            under.append(shapely.get_coordinates(shapely.line_interpolate_point(
                ln, np.arange(0.5, max(ln.length, 1.0), 1.5))))  # fmt: skip
        px = sample(np.concatenate(under)) if sample is not None else None
        todo, k = [], 0
        for p, xz, u in zip(lines.paths, lines.xz, under, strict=True):
            mine = None if px is None else px[k : k + len(u)]
            k += len(u)
            key = _surface(p, mine)
            if not key:
                self.out.skipped["path:lawn_in_photo"] += 1
                continue
            todo.append((p, xz, key))
        # The better paved path runs on where two meet.
        rank = {k: i for i, k in enumerate(MATERIALS)}
        todo.sort(key=lambda t: (rank[t[2]], -_width(t[0]), t[0].id))
        walks = self.ctx.walks
        for p, xz, key in todo:
            w = _width(p)
            if p.tags.get("bridge", "no") != "no":
                if p.kind == "walk":  # it belongs to a road's bridge
                    self.out.skipped["walk:bridge"] += 1
                else:
                    self.footbridge(xz, w, key)
                continue
            parts = [xz]
            if p.kind == "walk":
                parts = [q for a in parts for q in without_twins(a, walks, WALK_TWIN_M)]
            elif p.tags.get("highway") == "footway":  # most likely the sidewalk, untagged
                parts = [q for a in parts for q in without_twins(a, walks, 5.0, 14.0)]
            if p.id:  # (a surveyed sidewalk does lie this close to its road)
                parts = [q for a in parts for q in without_twins(a, self.built, TWIN_M)]
            if not parts:
                self.out.skipped[f"{p.kind}:beside_a_road"] += 1
                continue
            for q in parts:
                q = reach_ends(q, self.built, ahead=p.kind == "walk")
                ln = shapely.LineString(q)
                body = ln.buffer(w / 2, cap_style="flat", quad_segs=4)
                body = body.union(shapely.Point(q[0]).buffer(w / 2, quad_segs=4)).union(
                    shapely.Point(q[-1]).buffer(w / 2, quad_segs=4))  # fmt: skip
                if self.lay(body, key, uv=self._along(ln, key), solid=True) > 0.0:
                    self.out.built[f"path:{key}"] += 1
                    self.out.path_m += ln.length

    def footbridge(self, xz: np.ndarray, w: float, key: str) -> None:
        """A deck with rails from bank to bank (its ends 0.3 m into them), the ground's height
        at each end; none over a road, whose clearance nobody knows."""
        line = shapely.LineString(xz)
        beside = self.ctx.paved.intersection(line.buffer(WALK_TWIN_M, cap_style="flat"))
        if not 2.0 <= line.length <= 150.0 or line.intersection(self.ctx.paved).length > 1.0 or (
            beside.area > WALK_TWIN_M * line.length / 2  # the sidewalk of a road's bridge
        ):
            self.out.skipped["path:bridge"] += 1
            return
        from driftmaps.geometry.place_props import PropSet

        ends = np.asarray(self.ctx.ground(xz[[0, -1]]), float)
        if not np.isfinite(ends).all():
            return
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xz, axis=0).T))]
        y = np.interp(s, s[[0, -1]], ends) + LIFT_M + 0.02
        colour = "concrete" if key in ("concrete", "asphalt") else "wood"
        pr = PropSet(self.ctx.ground)
        up = np.array([0.0, 1.0, 0.0])
        for a, b, ya, yb in zip(xz[:-1], xz[1:], y[:-1], y[1:], strict=True):
            run = float(np.hypot(*(b - a)))
            if run < 0.3:
                continue
            t = (b - a) / run
            n = np.array([-t[1], t[0]])
            a, b = a - t * 0.3, b + t * 0.3
            for o in np.arange(-w / 2 + 0.1, w / 2, 0.2):  # the deck, in boards along it
                p0, p1 = a + n * o, b + n * o
                pr.beam(np.array([p0[0], ya - 0.1, p0[1]]), np.array([p1[0], yb - 0.1, p1[1]]),
                        0.2, colour)  # fmt: skip
            for side in (-w / 2, w / 2):
                c0 = np.array([a[0] + n[0] * side, ya, a[1] + n[1] * side])
                c1 = np.array([b[0] + n[0] * side, yb, b[1] + n[1] * side])
                for h in (0.55, 1.1):
                    pr.beam(c0 + up * h, c1 + up * h, 0.06, "dark")
                for f in np.linspace(0.0, 1.0, max(2, int(run / 2.0) + 1)):
                    c = c0 + (c1 - c0) * f
                    pr.beam(c - up * 0.2, c + up * 1.1, 0.06, "dark")
        if pr.parts["atlas"]:
            c = np.floor(xz.mean(axis=0) / CELL_M).astype(int)
            self.groups.setdefault(("ground_bridge_", "atlas", *c.tolist()), []).append(
                merge(pr.parts["atlas"]))  # fmt: skip
            self.solid.append(line.buffer(w / 2 + 0.3, cap_style="flat"))
            self.out.built["footbridge"] += 1
            self.out.path_m += line.length

    @staticmethod
    def _along(line: shapely.LineString, key: str):
        """UVs along a path, so that joints and planks lie across it; others by the map."""
        if key not in ("concrete", "wood", "pavers"):
            return None
        tile = MATERIALS[key][2]
        a = np.asarray(line.coords)
        tan = a[-1] - a[0]
        ln = float(np.hypot(*tan))
        seg = np.diff(a, axis=0)
        if ln < 0.7 * line.length:  # a bend: its longest piece
            tan = seg[np.argmax(np.hypot(*seg.T))]
            ln = float(np.hypot(*tan))
        t = tan / max(ln, 1e-9)
        n = np.array([-t[1], t[0]])

        def uv(xz: np.ndarray) -> np.ndarray:
            rel = np.asarray(xz, float) - a[0]
            # (concrete: joints 0.75 m either side of the middle)
            return np.stack([rel @ n / tile + 0.25, rel @ t / tile], axis=1)

        return uv

    # -- shop fronts and squares --------------------------------------------------------------

    def fronts(self) -> None:
        """The pavement behind a main street's walk, up to the walls (module notes)."""
        strips = self.ctx.fronts
        if strips is None or strips.is_empty:
            return
        # From the strip across the walk (up to 3 m wide) and FRONT_M on.
        zone = strips.buffer(3.0 + FRONT_M, quad_segs=2)
        walls = [self.ctx.buildings[i] for i in self.house_tree.query(zone, "dwithin", FRONT_M)]
        if not walls:
            return
        walls = shapely.union_all(walls)
        # The road's outline is up to a metre wider than its last drawn strip, and the terrain
        # begins at that: the pavement (which follows the terrain) goes in to there.
        walks = self.ctx.walks if self.ctx.walks is not None else shapely.Polygon()
        self.hard = _union([self.ctx.paved.buffer(-1.2, quad_segs=2), walks, strips])
        shapely.prepare(self.hard)
        # What lies between walk and wall, or wall and wall: up to FRONT_M wide.
        both = walls.union(self.ctx.paved.intersection(zone)).buffer(FRONT_M / 2, quad_segs=2)
        both = [shapely.Polygon(p.exterior, [h for h in p.interiors
                                             if shapely.Polygon(h).area > FRONT_M**2])
                for p in _polys(both.buffer(-FRONT_M / 2, quad_segs=2))]  # fmt: skip
        zone = zone.intersection(_union(both)).difference(self.hard)
        shapely.prepare(walls)
        touch = self.ctx.paved.boundary
        for part in _polys(self.free(zone), 1.0):
            # Behind the walk (or a corner's concrete), not across the street.
            if part.distance(self.ctx.paved) > 0.1 or part.distance(strips) > 9.0:
                continue
            g = part
            p = photo.patch(self.ctx.aerial, part, 0.0, 0.4)
            if p is not None:
                green = ndimage.binary_opening(photo.classes(p.px)["veg"], iterations=2)
                if green.any():
                    lawn = photo.band_mask_polygon(green & p.inside(part), p.x0, p.z0, p.res)
                    # Real lawns only: a hedge, a planter or a tree is no gap in the pavement.
                    lawn = lawn.buffer(-0.7, quad_segs=2).buffer(1.1, quad_segs=2).simplify(0.3)
                    lawn = _union([q for q in _polys(lawn) if q.area > 8.0])
                    if not lawn.is_empty:  # and no scraps round it
                        g = part.difference(lawn).buffer(-0.35, quad_segs=1)
                        g = g.buffer(0.4, quad_segs=1).intersection(part)
            for q in _polys(g, 1.5):
                if not (touch.dwithin(q, 0.6) and walls.dwithin(q, 0.6)):
                    continue  # it leads from the walk to a wall
                box = shapely.minimum_rotated_rectangle(q)
                self.lay(q, "concrete", uv=_square_to(box, MATERIALS["concrete"][2]))
                self.out.built["shop_front"] += 1
        self.hard = self.ctx.paved

    def squares(self, areas) -> None:
        for a, poly in areas:
            tag = a.tags.get("surface", "").split(";")[0]
            key = _SURFACES.get(tag, "pavers" if not tag else "")
            if not key:
                continue
            fr = photo.fractions(self.ctx.aerial, poly) if not tag else None
            if fr is not None and fr["veg"] > 0.5:
                self.out.skipped["square:lawn_in_photo"] += 1
                continue
            box = shapely.minimum_rotated_rectangle(poly)
            if self.lay(poly, key, uv=_square_to(box, MATERIALS[key][2])):
                self.out.built[f"square:{key}"] += 1

    # -- golf, beds, pools --------------------------------------------------------------------

    def bunker(self, poly) -> None:
        lip = poly.buffer(0.45, quad_segs=3)
        ring = self.free(lip.difference(poly.buffer(-0.25, quad_segs=3)))
        crest = poly.boundary

        def rise(xz: np.ndarray) -> np.ndarray:  # the grass lip stands over the sand
            return 0.16 * np.clip(1.0 - shapely.distance(crest, shapely.points(xz)) / 0.4, 0, 1)

        self.lay(poly.buffer(-0.25, quad_segs=3), "sand", lift=-0.02)
        self.lay(shapely.segmentize(ring, 1.5), "fairway", lift=rise)
        self.out.built["golf:bunker"] += 1

    def green(self, poly) -> None:
        if self.lay(poly, "green", lift=0.01):
            self.lay(poly.buffer(1.4, quad_segs=4), "fairway")
            self.out.built["golf:green"] += 1
            self.flag(np.asarray(poly.representative_point().coords[0]))

    def flag(self, xz: np.ndarray) -> None:
        from driftmaps.geometry.place_props import PropSet

        pr = PropSet(self.ctx.ground)
        y = pr.post(xz, 2.2, 0.03, "white")
        a, b = xz, xz + np.array([0.45, 0.15])
        for s in (0.0, 0.012):
            mid = (a + b) / 2
            pr.block(np.array([mid[0], y + 2.0, mid[1] + s]), (0.01, 0.32, 0.48), b - a, "red")
        c = np.floor(xz / CELL_M).astype(int)
        self.groups.setdefault(("ground_flags_", "atlas", *c.tolist()), []).append(
            merge(pr.parts["atlas"]))  # fmt: skip

    def pool(self, poly, how: str) -> None:
        if not 6.0 <= poly.area <= 2500.0:
            return
        free = self.free(poly)
        if free.area < 0.85 * poly.area:
            self.out.skipped["pool:in_the_way"] += 1
            return
        self.lay(poly, "pool", solid=True)
        self.lay(poly.buffer(0.35, join_style="mitre"), "concrete", lift=0.07, solid=True)
        self.lay(poly.buffer(1.8, quad_segs=3), "concrete", solid=True)
        self.out.built[f"pool:{how}"] += 1

    def bed(self, poly) -> None:
        if poly.area < 1.0:
            return
        edge = poly.boundary

        def rise(xz: np.ndarray) -> np.ndarray:
            return 0.22 * np.clip(shapely.distance(edge, shapely.points(xz)) / 0.5, 0.0, 1.0)

        inner = poly.buffer(-0.5, quad_segs=2)
        self.lay(shapely.segmentize(poly.difference(inner), 2.0), "flowers", lift=rise, solid=True)
        if not inner.is_empty:
            self.lay(shapely.segmentize(inner, 2.0), "flowers", lift=rise, solid=True)
        self.out.built["flower_bed"] += 1

    def seen_pools(self, mapped: Sequence[shapely.Geometry]) -> None:
        """Back yard pools the map does not have (`photo_pools`), within 110 m of the road."""
        if self.ctx.aerial is None or not len(self.ctx.buildings):
            return
        reach = self.route.buffer(110.0, quad_segs=2)
        shapely.prepare(reach)
        blocks = [self.ctx.paved, *self.off, *(m.buffer(2.0) for m in mapped)]
        tree = shapely.STRtree(blocks)
        size, step = 120.0, 112.0  # squares that overlap by more than a pool's half
        x0, z0, x1, z1 = reach.bounds
        cells = [shapely.box(x, z, x + size, z + size) for x in np.arange(x0, x1, step)
                 for z in np.arange(z0, z1, step)]  # fmt: skip
        cells = [c for c in cells if reach.intersects(c)]
        found: list[shapely.Polygon] = []
        for c in cells:
            houses = [self.ctx.buildings[i] for i in self.house_tree.query(c, "dwithin", 30.0)]
            p = photo.patch(self.ctx.aerial, c, 0.0, POOL_RES_M) if houses else None
            if p is None:
                continue
            off = shapely.GeometryCollection([blocks[i] for i in tree.query(c)])
            for g in photo_pools(p.px, p.x0, p.z0, p.res, off, shapely.MultiPolygon(
                    [q for h in houses for q in _polys(h)])):  # fmt: skip
                if reach.contains(g) and not any(g.intersects(f) for f in found):
                    found.append(g)
        for g in found:
            self.pool(g, "photo")

    # -- output -------------------------------------------------------------------------------

    def finish(self) -> OpenGroundBuild:
        for k, ((group, key, *_), meshes) in enumerate(sorted(self.groups.items())):
            m = merge(meshes) if len(meshes) > 1 else meshes[0]
            name = f"{group}{k:03d}" if group.startswith("1ROAD") else f"{group}{key}_{k:03d}"
            self.out.meshes.append(GroundMesh(name, key, m, {"cast_shadows": False,
                                                             "lod_out": LOD_M}))  # fmt: skip
        self.out.solid = _union(self.solid)
        self.out.covered = list(self.laid)
        roads = self.ctx.paved
        if self.ctx.fronts is not None:
            roads = roads.difference(self.ctx.fronts)
        self.out.walked = _union([roads, self.out.solid])
        return self.out


def _segments(lines: shapely.Geometry) -> np.ndarray:
    xy, k = shapely.get_coordinates(shapely.get_parts(lines), return_index=True)
    same = k[1:] == k[:-1]
    return shapely.linestrings(np.stack([xy[:-1][same], xy[1:][same]], axis=1))


def _square_to(box: shapely.Geometry, tile: float):
    """UVs along the longer side of a rectangle."""
    c = np.asarray(box.exterior.coords)[:3] if box.geom_type == "Polygon" else np.eye(3)[:, :2]
    seg = np.diff(c, axis=0)
    t = seg[np.argmax(np.hypot(*seg.T))]
    t = t / max(float(np.hypot(*t)), 1e-9)
    n = np.array([-t[1], t[0]])

    def uv(xz: np.ndarray) -> np.ndarray:
        rel = np.asarray(xz, float) - c[0]
        return np.stack([rel @ n / tile, rel @ t / tile], axis=1)

    return uv


def plan_open_ground(data: OpenGround, ctx: GroundContext) -> OpenGroundBuild:
    """The meshes of the open ground near the route (module notes)."""
    t0 = time.perf_counter()
    pl = _Planner(ctx)
    kinds: dict[str, list] = defaultdict(list)
    for a in data.areas:
        outer = _xz(ctx.projection, a.outer)
        if len(outer) < 4:
            continue
        holes = [_xz(ctx.projection, h) for h in a.inners if len(h) >= 4]
        for poly in _polys(shapely.make_valid(shapely.Polygon(outer, holes)), 0.5):
            if pl.near.intersects(poly):
                kinds[a.kind].append((a, poly))
    pl.paths(data.paths)
    pl.squares(kinds["square"])
    pl.fronts()
    pools = [p for _, p in kinds["pool"]]
    for p in pools:
        pl.pool(p, "map")
    pl.seen_pools(pools)
    for _, p in kinds["bunker"]:
        pl.bunker(p)
    for _, p in kinds["green"]:
        pl.green(p)
    for _, p in kinds["flowers"]:
        pl.bed(p)
    for kind, key in (("tee", "fairway"), ("fairway", "fairway"), ("sand", "sand")):
        for _, p in kinds[kind]:
            box = shapely.minimum_rotated_rectangle(p)
            if pl.lay(p.intersection(pl.near), key, uv=_square_to(box, MATERIALS[key][2]),
                      lift=0.005 if kind == "tee" else 0.0):  # fmt: skip
                pl.out.built[f"golf:{kind}" if kind != "sand" else "sand"] += 1
    out = pl.finish()
    out.seconds = time.perf_counter() - t0
    return out


THING_SIDE_M = 2.0  # a bench mapped on the sidewalk moves at most this far off it


def stand_things(
    things: Sequence[Thing], projection, pavement: Sequence[MeshData],
    ground: Callable[[np.ndarray], np.ndarray], walked: shapely.Geometry,
    solid: Sequence[shapely.Geometry], posts: np.ndarray, near: shapely.Geometry,
) -> tuple[list[GroundMesh], Counter]:  # fmt: skip
    """The mapped benches, bins and picnic tables in `near`: on the `pavement` meshes or the
    `ground`, off what is `walked` or driven on, away from `solid` shapes and `posts` (trees,
    lamps ...; XZ). A bench looks where its `direction` says, else at the walk beside it."""
    from driftmaps.geometry.place_props import PropSet

    made: Counter = Counter()
    if not things:
        return [], made
    xz = _xz(projection, np.array([[t.lon, t.lat] for t in things]))
    pavement = [m for m in pavement if m is not None and len(m.indices)]
    tri = np.concatenate([m.positions[m.triangles] for m in pavement]) if pavement else None
    tree = shapely.STRtree(shapely.polygons(tri[:, :, [0, 2]])) if pavement else None

    def height(p: np.ndarray) -> np.ndarray:
        out = np.array(ground(p), float)
        for i, q in enumerate(shapely.points(p) if tree is not None else ()):
            for t in tree.query(q, predicate="intersects"):
                a, b, c = tri[t]
                n = np.cross(b - a, c - a)
                if abs(n[1]) > 1e-9:
                    out[i] = a[1] - (p[i] - a[[0, 2]]) @ n[[0, 2]] / n[1]
        return out

    pr = PropSet(height)
    shapely.prepare(walked)
    shapely.prepare(near)
    blocks = shapely.STRtree(solid)
    placed = np.asarray(posts, float).reshape(-1, 2)
    room = {"bench": 0.45, "waste_basket": 0.4, "picnic_table": 1.1}
    cells: dict[tuple, list[MeshData]] = defaultdict(list)
    for t, at in zip(things, xz, strict=True):
        r = room[t.kind]
        p = shapely.Point(at)
        if not near.contains(p):
            continue
        if walked.distance(p) < r:
            zone = walked.intersection(p.buffer(8.0)).buffer(r + 0.02, quad_segs=4)
            q = shapely.ops.nearest_points(zone.boundary, p)[0]
            if q.distance(p) > THING_SIDE_M or walked.distance(q) < r:
                made["left_out"] += 1
                continue
            p = q
        c = np.array([p.x, p.y])
        if len(blocks.query(p, predicate="dwithin", distance=r)) or (
            len(placed) and np.hypot(*(placed - c).T).min() < r + 0.35
        ):
            made["left_out"] += 1
            continue
        face = None
        try:
            d = np.radians(float(t.tags.get("direction", "")))
            face = np.array([np.sin(d), -np.cos(d)])
        except ValueError:
            if not walked.is_empty:
                v = np.asarray(shapely.ops.nearest_points(walked, p)[0].coords[0]) - c
                if np.hypot(*v) > 1e-6:
                    face = v / np.hypot(*v)
        face = np.array([0.0, 1.0]) if face is None else face
        side = np.array([-face[1], face[0]])
        y = float(height(c[None])[0])

        def v3(q: np.ndarray, h: float) -> np.ndarray:
            return np.array([q[0], h, q[1]])

        if t.kind == "bench":
            pr.bench(c, side, -face, y)
            pr.hidden(v3(c, y + 0.45), (1.8, 0.9, 0.5), face)
        elif t.kind == "waste_basket":
            pr.block(v3(c, y + 0.42), (0.5, 0.84, 0.5), face, "dark")
            pr.block(v3(c, y + 0.87), (0.56, 0.06, 0.56), face, "galv")
            pr.hidden(v3(c, y + 0.5), (0.5, 1.0, 0.5), face)
        else:
            pr.block(v3(c, y + 0.74), (1.8, 0.05, 0.75), face, "wood")
            for s in (-0.7, 0.7):
                pr.block(v3(c + face * s, y + 0.44), (1.8, 0.05, 0.28), face, "wood")
                pr.beam(v3(c + side * s - face * 0.7, y), v3(c + side * s + face * 0.2, y + 0.74),
                        0.07, "wood")  # fmt: skip
                pr.beam(v3(c + side * s + face * 0.7, y), v3(c + side * s - face * 0.2, y + 0.74),
                        0.07, "wood")  # fmt: skip
            pr.hidden(v3(c, y + 0.4), (1.8, 0.8, 1.6), face)
        placed = np.concatenate([placed, c[None]])
        made[t.kind] += 1
        for key in ("atlas", "hidden"):
            cells[(key, *np.floor(c / CELL_M).astype(int).tolist())] += pr.parts[key]
            pr.parts[key].clear()
    out = []
    for k, ((key, *_), ms) in enumerate(sorted(cells.items(), key=lambda kv: kv[0])):
        hidden = key == "hidden"
        out.append(GroundMesh(f"1WALL_ground_{k:03d}" if hidden else f"ground_things_{k:03d}", key,
                              merge(ms), dict(HIDDEN_WALL_FLAGS) if hidden else {
                                  "lod_out": 250.0}))  # fmt: skip
    return out, made


PIT_M = 1.1
PIT_LIFT_M = 0.012


def tree_pits(xz: np.ndarray, pavement: Sequence[MeshData]) -> list[GroundMesh]:
    """An opening round every tree (`xz`) that stands on one of the `pavement` meshes, lying in
    the plane of the triangle under the trunk and cut off at the pavement's edge."""
    pavement = [m for m in pavement if m is not None and len(m.indices)]
    if not pavement or not len(xz):
        return []
    tri = np.concatenate([m.positions[m.triangles] for m in pavement])
    flat = shapely.polygons(tri[:, :, [0, 2]])
    tree = shapely.STRtree(flat)
    who, hit = tree.query(shapely.points(xz), predicate="intersects")
    cells: dict[tuple, list[MeshData]] = defaultdict(list)
    done = set()
    for k, t in zip(who.tolist(), hit.tolist(), strict=True):
        a, b, c = tri[t]
        n = np.cross(b - a, c - a)
        if k in done or abs(n[1]) < 1e-9:
            continue
        done.add(k)
        d = b - a if np.hypot(*(b - a)[[0, 2]]) > np.hypot(*(c - b)[[0, 2]]) else c - b
        u = d[[0, 2]] / max(float(np.hypot(*d[[0, 2]])), 1e-9)
        v = np.array([-u[1], u[0]])
        p = np.asarray(xz[k], float)
        h = PIT_M / 2
        box = shapely.Polygon([p + sa * h * u + sb * h * v
                               for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])  # fmt: skip
        room = shapely.union_all(flat[tree.query(box)], grid_size=0.001)
        parts = _polys(shapely.constrained_delaunay_triangles(box.intersection(room)), 0.001)
        if not parts:
            continue
        q = np.concatenate([np.asarray(g.exterior.coords)[:3] for g in parts])
        y = a[1] - ((q - a[[0, 2]]) @ n[[0, 2]]) / n[1] + PIT_LIFT_M
        rel = (q - p) / PIT_M
        idx = np.arange(len(q)).reshape(-1, 3)
        pos = np.stack([q[:, 0], y, q[:, 1]], axis=1)
        up = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])[:, 1] < 0
        idx[up] = idx[up][:, [0, 2, 1]]
        cells[tuple(np.floor(p / CELL_M).astype(int).tolist())].append(MeshData(
            pos, np.tile([0.0, 1.0, 0.0], (len(q), 1)),
            np.stack([rel @ u + 0.5, rel @ v + 0.5], axis=1), np.zeros_like(pos),
            idx.reshape(-1)))  # fmt: skip
    return [GroundMesh(f"ground_pits_{k:03d}", "pit", merge(ms) if len(ms) > 1 else ms[0],
                       {"cast_shadows": False, "lod_out": 160.0})
            for k, (_, ms) in enumerate(sorted(cells.items()))]  # fmt: skip


# --------------------------------------------------------------------------------------------
# KN5
# --------------------------------------------------------------------------------------------


def _material(scene: Scene, key: str, ext: str) -> int:
    if key in ("atlas", "hidden"):
        from driftmaps.geometry.places import _material as place_material

        return place_material(scene, key, ext)
    name, stem, _ = MATERIALS[key]
    for i, mat in enumerate(scene.materials):
        if mat.name == name:
            return i
    if not stem.startswith("dm_og"):  # the build's own (the asphalts are always DDS)
        return scene.material(name, stem + ".dds")
    tex = f"{stem}{ext}"
    if tex not in scene.textures:
        scene.textures[tex] = open_ground_texture(tex)
    scene.materials.append(ks_per_pixel(name, tex))
    return len(scene.materials) - 1


def add_open_ground(scene: Scene, build: OpenGroundBuild, ext: str,
                    add: Callable[..., None]) -> None:  # fmt: skip
    """Adds the meshes to `scene`; `add` as for `places.add_places`."""
    for gm in build.meshes:
        add(gm.mesh, gm.name, _material(scene, gm.material, ext), 
            "scenery_collision" if gm.name.startswith("1WALL") else "open_ground", **gm.flags)


def summary(stats: Mapping) -> str:
    """The build log's line."""
    built = ", ".join(f"{k} {v}" for k, v in stats["built"].items()) or "none"
    left = ", ".join(f"{k} {v}" for k, v in stats["skipped"].items())
    return (f"ground   {built}; {stats['path_m']} m of paths (moved {stats['moved_m']} m onto the "
            f"photo's){'; left out: ' + left if left else ''}; {stats['vertices']:,} vertices, "
            f"{stats['seconds']} s")  # fmt: skip


