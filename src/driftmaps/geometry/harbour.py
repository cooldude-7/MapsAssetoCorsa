"""What stands in and at the water: docks and piers, boats afloat and ashore, breakwaters, boat
ramps, harbour lights and mooring buoys.

`plan_harbour` places them, on the levels of the build's `water.WaterPlan`:

- **docks**: the straight bars the aerial photo shows on the water (`harbour_photo.docks_seen`),
  near anything OpenStreetMap maps at the shore, and along any other shore near the route where
  a bar stands out into open water. A mapped pier the photo does not show (many docks are taken
  out for the winter) is built from its line. Up to `FLOAT_WIDE_M` wide a dock floats
  `FLOAT_M` above the water between its piles; a wider one is a fixed pier. A pier mapped as an
  area gets its outline, with a railing along the water;
- **boats**: where the photo shows one, afloat or in the boatyard, each with its size, direction
  and colour. Ontario's photos are taken in spring, when most boats are still ashore, while the
  map's trees have their summer leaves: so the free slips beside the finger docks are filled
  by chance too (`SLIP_SHARE`; far fewer where the photo is a summer one and shows the boats
  afloat). That is a guess, the docks and the yard are not;
- **breakwaters** that lie in the water: a mound of rock (one that is land in the map is shaped by
  `geometry.shores`);
- **boat ramps**: a concrete slab from the land into the water at each mapped `leisure=slipway`;
- **lighthouses**: a white tapered tower with a lantern, in the mapped colours and height.

Boats have two levels of detail with the same mast, so a harbour is a forest of masts from far
off. What reaches into the corridor a car can drive in gets a hidden box to hit.
"""

from __future__ import annotations

import functools
import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.model import Texture
from driftmaps.ac.scene import HIDDEN_WALL_FLAGS, Scene
from driftmaps.ac.textures import _rng, _spectral_noise, _to_image, kn5_texture
from driftmaps.geo.waterfront import ShoreFeature
from driftmaps.geometry import boats as B
from driftmaps.geometry.buildings import _u01
from driftmaps.geometry.detail.kit import PARTS, Frame, Kit
from driftmaps.geometry.harbour_photo import (
    BOAT_RES_M,
    RES_M,
    Bar,
    Clock,
    SeenBoat,
    boats_seen,
    docks_seen,
    photo_points,
)
from driftmaps.geometry.primitives import MeshData, box, merge

__all__ = ["Harbour", "Moored", "plan_harbour"]

REACH_M = 650.0  # from the route
OPEN_SHORE_M = 220.0  # unmapped docks are looked for this near the route ...
OPEN_OUT_M = 60.0  # ... and this far out
ZONE_M = {"marina": 170.0, "boatyard": 80.0, "pier": 45.0, "slipway": 70.0, "quay": 45.0,
          "dock": 30.0, "breakwater": 20.0, "mooring": 30.0}  # fmt: skip
AREA_ZONE_M = 40.0  # round a marina or yard mapped as an area
EDGE_M = 3.0
YARD_M = 190.0  # boats ashore stand this near a dock, a ramp or a marina
MAX_TILES = 40  # photo squares of 160 m read per map ...
OPEN_TILES = 14  # ... and along shores where nothing is mapped
LIMIT_S = 90.0  # for reading boats and docks from the photo; what is found by then is built ...
SHARES = (0.25, 0.6, 1.0)  # ... with the boats afloat, the docks and the yard done by this
DOWNLOAD_S = 120.0  # before that, for photos that are not in the cache yet

LANE_FREE_M = 1.9  # free on either side of the middle of a service lane ...
CLOSED_BY, CLOSED_M = 3, 25.0  # ... unless so many boats this close stand on it: then it is
# closed for the winter

FLOAT_WIDE_M = 3.3
FLOAT_M, FIXED_M = 0.45, 1.5  # a deck above the water
PIER_W_M = 2.2  # a mapped line's width
SHORE_BAR = 0.6  # a "dock" with this share of it within 2 m of land is the shore itself
SLIP_SHARE = 0.68
SUMMER_SHARE = 0.25  # of that where the photo shows the boats afloat
SIDE_SHARE = 0.3  # places along a dock without fingers
FINGER_M = (3.5, 17.0)
MAX_BOATS = 1500

CELL_M = 90.0
NEAR_M, FAR_M = 190.0, 1500.0
DETAIL_M = 260.0  # piles, posts, railings
MESH_VERTS = 30_000
PLANKS, STONE, CEMENT = "dm_dock.dds", "dm_dock_rock.dds", "dm_dock_concrete.dds"
_NONE = shapely.Polygon()


@dataclass
class Moored:
    """One boat: `heading` is the direction of its bow in the XZ plane (0: +X, pi/2: +Z)."""

    x: float
    y: float  # of its waterline
    z: float
    heading: float
    boat: B.Boat
    place: str  # slip, side, seen, yard, mooring

    def footprint(self, pad: float = 0.0) -> shapely.Polygon:
        return B.room(self.x, self.z, self.heading, self.boat.kind, self.boat.length, pad)


@dataclass
class Dock:
    bar: Bar
    top: float  # AC Y of the deck
    level: float  # of the water
    floats: bool


@dataclass
class Harbour:
    docks: list[Dock] = field(default_factory=list)
    piers: list[tuple[shapely.Geometry, float, float, bool]] = field(default_factory=list)
    boats: list[Moored] = field(default_factory=list)
    meshes: list[tuple[str, str, MeshData, dict]] = field(default_factory=list, repr=False)
    stats: Counter = field(default_factory=Counter)
    cut_short: list[str] = field(default_factory=list)  # what the time limit left unfinished

    def __bool__(self) -> bool:
        return bool(self.docks or self.boats or self.meshes or self.piers)

    def footprints(self) -> list[shapely.Geometry]:
        """The ground boats and docks take: no parked car or tree there."""
        return ([b.footprint(0.2) for b in self.boats] + [d.bar.polygon for d in self.docks]
                + [p for p, *_ in self.piers])  # fmt: skip

    def yard(self) -> shapely.Geometry:
        """The ground among the boats ashore: what stands as high as a tree there is a boat."""
        got = [b.footprint(9.0) for b in self.boats if b.place == "yard"]
        return shapely.union_all(got).buffer(-5.0) if got else _NONE

    def add(self, scene: Scene, hidden: int, add: Callable[..., None]) -> None:
        """Textures, materials and meshes; `add(mesh, name, material, key, **flags)`."""
        for name, mat, mesh, flags in self.meshes:
            if mat == "hidden":
                add(mesh, name, hidden, "scenery_collision", **flags)
                continue
            if mat not in scene.textures:
                scene.textures[mat] = _texture(mat)
            m = scene.material(mat.removesuffix(".dds"), mat)
            if mat == B.BOAT_TEXTURE:  # gelcoat shines a little
                for p in scene.materials[m].properties:
                    if p.name == "ksSpecular":
                        p.a = 0.2
                    elif p.name == "ksSpecularEXP":
                        p.a = 40.0
            add(mesh, name, m, "harbour", **flags)

    def summary(self) -> dict:
        by = Counter(b.place for b in self.boats)
        tri = sum(m.triangle_count for _, mat, m, _ in self.meshes if mat != "hidden")
        return {"docks": len(self.docks), "piers": len(self.piers), "boats": len(self.boats),
                "places": dict(sorted(by.items())),
                "kinds": dict(Counter(b.boat.kind for b in self.boats).most_common()),
                "triangles": tri, "meshes": len(self.meshes),
                **({"cut_short": self.cut_short} if self.cut_short else {}),
                **{k: int(v) for k, v in sorted(self.stats.items())}}  # fmt: skip


def summary_line(st: dict) -> str:
    pl = st.get("places") or {}
    return (f"harbour  {st['docks']} docks ({st.get('docks in the photo', 0)} seen in the photo), "
            f"{st['boats']} boats: {pl.get('yard', 0)} ashore and {pl.get('seen', 0)} afloat as in "
            f"the photo, {pl.get('slip', 0) + pl.get('side', 0)} more in the slips; "
            f"{st.get('ramps', 0)} boat ramps, {st.get('lighthouses', 0)} lighthouses, "
            f"{st.get('breakwaters', 0)} breakwaters; {st['triangles']:,} triangles, "
            f"{st.get('seconds', 0)} s"
            + (f"; time limit reached, not all found: {', '.join(st['cut_short'])}"
               if st.get("cut_short") else ""))  # fmt: skip


# --------------------------------------------------------------------------------------------
# Water levels
# --------------------------------------------------------------------------------------------


class _Levels:
    """The nearest water's level, also on the land beside it."""

    def __init__(self, plan, near: shapely.Geometry):
        self.bodies = []
        for b in plan.bodies:
            g = shapely.clip_by_rect(b.polygon, *near.bounds)
            if b.kind != "creek" and not g.is_empty:
                self.bodies.append((b, g))
        self.water = shapely.union_all([g for _, g in self.bodies]) if self.bodies else _NONE
        shapely.prepare(self.water)

    def at(self, x: float, z: float) -> float:
        p = shapely.Point(x, z)
        b, _ = min(self.bodies, key=lambda bg: bg[1].distance(p))
        return float(b.height(np.array([[x, z]]))[0])


# --------------------------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------------------------


def _xz_of(projection) -> Callable[[np.ndarray], np.ndarray]:
    def to_xz(ll: np.ndarray) -> np.ndarray:
        en = projection.to_xy(np.asarray(ll, np.float64).reshape(-1, 2))
        return np.stack([en[:, 0], -en[:, 1]], axis=1)

    return to_xz


def _polys(g: shapely.Geometry) -> list[shapely.Polygon]:
    return [p for p in shapely.get_parts(shapely.get_parts(g)) if p.geom_type == "Polygon"
            and p.area > 0.05]  # fmt: skip


def _number(tags, key: str, lo: float, hi: float) -> float | None:
    try:
        v = float(str(tags.get(key, "")).replace("m", " ").split()[0])
    except (ValueError, IndexError):
        return None
    return v if lo <= v <= hi else None


def _nearest_tiles(zone: shapely.Geometry, route: shapely.Geometry, most: int) -> shapely.Geometry:
    """`zone`, or the part of it in the `most` photo squares nearest the route."""
    from driftmaps.geometry.harbour_photo import TILE_M

    if zone.is_empty:
        return zone
    x0, z0, x1, z1 = zone.bounds
    cells = [shapely.box(i * TILE_M, j * TILE_M, (i + 1) * TILE_M, (j + 1) * TILE_M)
             for i in range(math.floor(x0 / TILE_M), math.floor(x1 / TILE_M) + 1)
             for j in range(math.floor(z0 / TILE_M), math.floor(z1 / TILE_M) + 1)]  # fmt: skip
    cells = [c for c in cells if zone.intersects(c)]
    if len(cells) <= most:
        return zone
    cells.sort(key=lambda c: c.distance(route))
    return shapely.intersection(zone, shapely.union_all(cells[:most]))


def _near_shore(bar: Bar, land: shapely.Geometry) -> float:
    p = bar.polygon
    return shapely.intersection(p, land).area / max(p.area, 1e-6)


def _docks(lev: _Levels, shapes, look, zone, route, aerial, seen_boats, late, st: Counter
           ) -> list[Bar]:  # fmt: skip
    """The docks, from the photo and from the mapped pier lines it does not show."""
    water = lev.water
    keep_off = shapely.union_all([b.footprint(0.37) for b in seen_boats]) if seen_boats else None
    bars: list[Bar] = []
    if aerial is not None and not look.is_empty:  # (a pond too small for docks)
        found = docks_seen(aerial, look, keep_off, near=route, late=late)
        land = shapely.box(*look.buffer(60.0).bounds).difference(water).buffer(2.0)
        shapely.prepare(land)
        for b in found:
            if _near_shore(b, land) > SHORE_BAR:
                continue
            mid = shapely.Point((b.a[0] + b.b[0]) / 2, (b.a[1] + b.b[1]) / 2)
            if not zone.contains(mid):  # nothing mapped here: only what is plainly a dock
                ends = [shapely.Point(q).distance(land) for q in (b.a, b.b)]
                if b.length < 5.0 or b.width > 3.6 or min(ends) > 1.0 or max(ends) < 3.0:
                    st["unsure docks left out"] += 1
                    continue
            bars.append(b)
        st["docks in the photo"] = len(bars)
    seen = shapely.union_all([b.polygon.buffer(2.0) for b in bars]) if bars else _NONE
    shown = list(bars)
    for f, g in shapes:
        if f.kind != "pier" or not _is_line(f, g):
            continue
        g = g.exterior if g.geom_type == "Polygon" else g
        wet = g.intersection(water.buffer(1.5))
        for part in shapely.get_parts(wet):
            if part.geom_type != "LineString" or part.length < 2.0:
                continue
            if part.intersection(seen).length > 0.35 * part.length:
                continue  # as the photo shows it
            if _moved(part, shown):
                st["mapped docks the photo shows elsewhere"] += 1
                continue
            c = np.asarray(part.simplify(0.4).coords)
            w = _number(f.tags, "width", 0.8, 20.0) or PIER_W_M
            for a, b in zip(c[:-1], c[1:], strict=True):
                if math.dist(a, b) > 1.0:
                    bars.append(Bar(tuple(a.tolist()), tuple(b.tolist()), w))
                    st["docks from the map"] += 1
    return bars


def _dock_water(lev: _Levels, zone, route) -> shapely.Geometry:
    """Where docks are looked for."""
    edge = lev.water.boundary.intersection(route.buffer(OPEN_SHORE_M)).buffer(OPEN_OUT_M)
    big = shapely.union_all([g for b, g in lev.bodies if b.kind != "pond"])  # basins have none
    return shapely.union(
        _nearest_tiles(lev.water.intersection(zone), route, MAX_TILES),
        _nearest_tiles(big.intersection(edge).difference(zone), route, OPEN_TILES))  # fmt: skip


def _is_line(f: ShoreFeature, g: shapely.Geometry) -> bool:
    """A line, or an "area" with no room in it: a line drawn there and back."""
    return not f.area or (g.geom_type == "Polygon" and g.buffer(-0.6).is_empty)


def _moved(line: shapely.LineString, bars: list[Bar]) -> bool:
    """Does the photo show a dock like this mapped one nearby? Old maps are off by up to a
    boat's length or two, and floating docks get moved."""
    a, b = np.array(line.coords[0]), np.array(line.coords[-1])
    ln = float(np.linalg.norm(b - a))
    if ln < 1.0:
        return False
    d = (b - a) / ln
    for s in bars:
        e = (np.array(s.b) - s.a) / s.length
        if abs(float(d @ e)) > 0.93 and s.length > 0.5 * ln and s.polygon.distance(line) < 40.0:
            return True
    return False


def _fits(room: shapely.Polygon, water, docks: shapely.STRtree, dock_polys, taken: list) -> bool:
    if not water.contains(room):
        return False
    if any(dock_polys[i].intersects(room) for i in docks.query(room).tolist()):
        return False
    c = room.centroid
    return not any(abs(c.x - t[0]) + abs(c.y - t[1]) < 40.0 and t[2].intersects(room)
                   for t in taken)  # fmt: skip


def _afloat_kind(length: float, u: float, busy: bool) -> str:
    if length < 6.4:
        return "runabout" if u < 0.68 else "pontoon" if u < 0.86 else "cruiser"
    if not busy:  # a private dock on a lake or a river
        return "pontoon" if u < 0.4 else "runabout" if u < 0.75 else "cruiser"
    return "sail" if u < 0.52 else "cruiser" if u < 0.95 else "pontoon"


def _boat(kind: str, length: float, *keys, **kw) -> B.Boat:
    """A boat with its colours drawn by chance; lengths in half metres, so models repeat."""
    u = [_u01(*keys, k) for k in ("hull", "cover", "bottom", "variant")]
    kw = {"hull": B.pick(B.HULLS, u[0]), "cover": B.pick(B.COVERS, u[1]),
          "bottom": B.pick(B.BOTTOMS, u[2]), "variant": int(u[3] * 6), **kw}  # fmt: skip
    return B.Boat(kind, round(length * 2) / 2, **kw)


def _slips(bars: list[Bar], lev: _Levels, zone, off, seed, taken: list,
           share: float = 1.0) -> list[Moored]:  # fmt: skip
    """Boats in the free slips beside finger docks and along docks without fingers; `share`:
    times as many as usual."""
    if not bars:
        return []
    polys = [b.polygon for b in bars]
    tree = shapely.STRtree(polys)
    water = lev.water.difference(off) if not off.is_empty else lev.water
    shapely.prepare(water)
    ends = [[shapely.Point(p) for p in (b.a, b.b)] for b in bars]
    fingers: dict[int, int] = {}  # bar -> which of its ends is fixed
    parents: Counter = Counter()
    for i, b in enumerate(bars):
        if not (FINGER_M[0] <= b.length <= FINGER_M[1] and b.width <= 3.0):
            continue
        for e, p in enumerate(ends[i]):
            by = [j for j in tree.query(p, predicate="dwithin", distance=1.3).tolist()
                  if j != i and bars[j].length > b.length]  # fmt: skip
            if by or p.distance(lev.water.boundary) < 2.5:
                fingers[i] = e
                parents.update(by)
                break
    out: list[Moored] = []

    def moor(x, z, heading, kind, length, place, key) -> bool:
        room = B.room(x, z, heading, kind, length, 0.12)
        if not _fits(room, water, tree, polys, taken):
            return False
        c = room.centroid
        taken.append((c.x, c.y, room))
        out.append(Moored(x, lev.at(x, z), z, heading, _boat(kind, length, seed, key), place))
        return True

    for i, b in enumerate(bars):
        a, e = np.array(b.a), np.array(b.b)
        busy = zone.contains(shapely.Point(*((a + e) / 2)))
        key = f"{round(a[0])},{round(a[1])},{round(e[0])},{round(e[1])}"
        if i in fingers:
            if fingers[i]:
                a, e = e, a
            d = (e - a) / b.length
            n = np.array([-d[1], d[0]])
            for s in (-1, 1):
                k = f"{key}/{s}"
                if _u01(seed, k, "taken") > share * (SLIP_SHARE if busy else 0.55):
                    continue
                want = float(np.clip(b.length * (0.95 + 0.35 * _u01(seed, k, "len")), 5.0, 13.5))
                kind = _afloat_kind(want, _u01(seed, k, "kind"), busy)
                if kind in ("runabout", "pontoon"):
                    want = min(want, 7.5)
                for long in (want, want * 0.85, want * 0.7):  # as long as there is room for
                    if long < 4.8:
                        break
                    beam = B.beam_of(kind, long)
                    m = a + d * (0.9 + long / 2) + n * s * (b.width / 2 + beam / 2 + 0.35)
                    bow = math.atan2(-d[1], -d[0])  # most lie with the bow to the dock
                    if _u01(seed, k, "way") < 0.25:
                        bow += math.pi
                    if moor(float(m[0]), float(m[1]), bow, kind, long, "slip", k):
                        break
        elif not parents[i] and b.width <= FLOAT_WIDE_M and b.length >= 7.0:
            d = (e - a) / b.length
            n = np.array([-d[1], d[0]])
            for s in (-1, 1):
                t = 1.0
                while t < b.length - 5.0:
                    k = f"{key}/{s}/{round(t)}"
                    long = 5.5 + 4.5 * _u01(seed, k, "len")
                    if _u01(seed, k, "taken") < share * SIDE_SHARE and t + long < b.length + 2.0:
                        kind = _afloat_kind(long, _u01(seed, k, "kind"), busy)
                        beam = B.beam_of(kind, long)
                        m = a + d * (t + long / 2) + n * s * (b.width / 2 + beam / 2 + 0.3)
                        moor(float(m[0]), float(m[1]), math.atan2(d[1], d[0]), kind, long,
                             "side", k)  # fmt: skip
                    t += long + 1.2
    return out


def _off_lanes(boats: list[SeenBoat], lanes, st: Counter) -> list[SeenBoat]:
    """The yard's boats without a lone one in the way on a lane. Where several stand on a lane
    in the photo it is a summer one, closed until they are launched, and they stay."""
    if not lanes or not boats:
        return boats
    hulls = np.array([b.footprint(0.34) for b in boats])
    at = np.array([[b.x, b.z] for b in boats])
    keep = np.ones(len(boats), bool)
    for lane in lanes:
        on = np.flatnonzero(shapely.dwithin(hulls, lane, LANE_FREE_M))
        near = np.linalg.norm(at[on, None] - at[None, on], axis=2) < CLOSED_M
        closed = near.sum(axis=1) >= CLOSED_BY
        st["lanes closed by boats"] += int(closed.any())
        keep[on[~closed]] = False
    st["boats left out on lanes"] = int((~keep).sum())
    return [b for b, k in zip(boats, keep.tolist(), strict=True) if k]


def _yard_boat(b: SeenBoat, seed, key: str) -> B.Boat:
    """What stands ashore, after its colour in the photo."""
    r, g, bl = b.rgb
    u = _u01(seed, key, "kind")
    light = (r + g + bl) / 3.0
    if bl - r > 28 or g - r > 28:  # a blue or green cover
        return _boat("wrapped" if u < 0.7 else "runabout", b.length, seed, key, ashore=True,
                     cover="forest" if g > bl else "bin_blue", variant=0)  # fmt: skip
    if light > 212 and u < 0.7:  # white shrink wrap
        return _boat("wrapped", b.length, seed, key, ashore=True, cover="white")
    if light < 172 and u < 0.5:
        return _boat("wrapped", b.length, seed, key, ashore=True, cover="taupe")
    kind = ("runabout" if b.length < 7 and u < 0.6 else "sail" if u < 0.66 else "cruiser")
    return _boat(kind, b.length, seed, key, ashore=True, mast=_u01(seed, key, "mast") < 0.4)


def plan_harbour(features: Sequence[ShoreFeature], water, projection, ground, *,
                 route_xz: np.ndarray, aerial=None, buildings: Sequence[shapely.Geometry] = (),
                 paved: shapely.Geometry = _NONE,
                 lanes: Sequence[shapely.LineString] = (), reachable: shapely.Geometry = _NONE,
                 seed: object = "harbour", limit_s: float = LIMIT_S) -> Harbour:  # fmt: skip
    """The harbour things near the route. `water`: the build's `WaterPlan`; `ground(xz)`: the top
    of the land (AC Y); `paved`: roads; `lanes`: the middle of service lanes, which are not in
    `paved`; `reachable`: where a car can drive; `limit_s`: how long the photo may be read (what
    is found by then is built)."""
    hb, t0 = Harbour(), time.perf_counter()
    route = (shapely.LineString(route_xz) if len(route_xz) > 1
             else shapely.Point(route_xz[0])).simplify(3.0)  # fmt: skip
    near = route.buffer(REACH_M, quad_segs=4)
    shapely.prepare(near)
    lev = _Levels(water, near)
    if lev.water.is_empty:
        return hb
    to_xz = _xz_of(projection)
    shapes = [(f, g) for f in features if not (g := f.shape(to_xz)).is_empty and near.intersects(g)]
    mapped = ("marina", "boatyard")
    zones = [g.buffer(AREA_ZONE_M if f.area and f.kind in mapped else ZONE_M[f.kind])
             for f, g in shapes if f.kind in ZONE_M]  # fmt: skip
    zone = shapely.union_all(zones).intersection(near) if zones else _NONE
    solid = shapely.union_all([*buildings]) if len(buildings) else _NONE
    roads = paved.buffer(0.4) if not paved.is_empty else _NONE

    afloat = dock_water = yard = _NONE
    if aerial is not None:
        dock_water = _dock_water(lev, zone, route)
        if not zone.is_empty:
            afloat = _nearest_tiles(lev.water.intersection(zone).buffer(-0.8), route,
                                    MAX_TILES // 2)  # fmt: skip
            by = [g.buffer(AREA_ZONE_M if f.area else YARD_M) for f, g in shapes
                  if f.kind in ("marina", "boatyard", "pier", "slipway")]  # fmt: skip
            # Not on the edge itself: a boardwalk's planks are as light and as long as a boat.
            yard = shapely.union_all(by).intersection(near).difference(lev.water.buffer(EDGE_M))
            yard = _nearest_tiles(yard, route, MAX_TILES)
        if hasattr(aerial, "prefetch_within"):
            jobs = [(photo_points(z), r) for z, r in ((afloat, BOAT_RES_M), (dock_water, RES_M),
                                                      (yard, BOAT_RES_M))]  # fmt: skip
            aerial.prefetch_within([j for j in jobs if len(j[0])], DOWNLOAD_S)
    clock = Clock(limit_s)

    def late(k: int) -> Callable[[], bool]:
        return lambda: clock.over(SHARES[k], ("boats afloat", "docks", "boats ashore")[k])

    seen = boats_seen(aerial, afloat, water=True, off=roads, near=route, late=late(0))
    seen = [b for b in seen if lev.water.contains(b.footprint(0.24))]
    bars = _docks(lev, shapes, dock_water, zone, route, aerial, seen, late(1), hb.stats)

    # Piers mapped as areas take the place of the bars inside them.
    for f, g in shapes:
        if f.kind not in ("pier", "quay") or _is_line(f, g):
            continue
        wet = shapely.union_all(_polys(g.intersection(lev.water.buffer(3.0))))
        if wet.is_empty or wet.area < 4.0 or g.intersection(lev.water).area < 0.2 * g.area:
            continue
        wide = g.buffer(1.0)
        bars = [b for b in bars if b.polygon.intersection(wide).area < 0.6 * b.polygon.area]
        c = wet.representative_point()
        level = lev.at(c.x, c.y)
        stone = f.tags.get("surface") in ("concrete", "asphalt", "paved", "paving_stones") or (
            f.tags.get("surface") is None and g.area > 250.0)  # fmt: skip
        floats = f.tags.get("floating") == "yes" or (g.area < 120.0 and not stone)
        shore = shapely.get_coordinates(wet.boundary)
        on = shore[~shapely.contains_xy(lev.water, shore[:, 0], shore[:, 1])]
        h = ground(on) if len(on) else np.array([])
        h = h[np.isfinite(h)]
        fixed = float(np.clip(np.median(h) - level, 0.7, 3.0)) if len(h) else FIXED_M
        top = level + (FLOAT_M if floats else fixed)
        hb.piers.append((wet, top, level, stone))
    for b in bars:
        level = lev.at((b.a[0] + b.b[0]) / 2, (b.a[1] + b.b[1]) / 2)
        floats = b.width <= FLOAT_WIDE_M
        hb.docks.append(Dock(b, level + (FLOAT_M if floats else FIXED_M), level, floats))

    taken: list = []
    for b in seen:
        key = f"{round(b.x)},{round(b.z)}"
        kind = _afloat_kind(b.length, _u01(seed, key, "kind"), True)
        kind = "cruiser" if kind == "pontoon" else kind
        h = b.angle + (math.pi if _u01(seed, key, "way") < 0.5 else 0.0)
        m = Moored(b.x, lev.at(b.x, b.z), b.z, h, _boat(kind, b.length, seed, key), "seen")
        hb.boats.append(m)
        taken.append((b.x, b.z, m.footprint(0.12)))
    piers = shapely.union_all([p for p, *_ in hb.piers]) if hb.piers else _NONE
    # A photo taken in summer shows the boats in their slips: the others are free for a reason.
    share = SUMMER_SHARE if len(seen) >= max(6, 0.15 * len(bars)) else 1.0
    hb.boats += _slips(bars, lev, zone, shapely.union_all([roads, piers]), seed, taken, share)

    if not yard.is_empty:
        off = shapely.union_all([solid.buffer(0.3), roads, piers.buffer(0.5)])
        ashore = [b for b in boats_seen(aerial, yard, off=off, near=route, late=late(2))
                  if not off.intersects(b.footprint(0.2))
                  and not roads.intersects(b.footprint(0.34))]  # fmt: skip
        for b in _off_lanes(ashore, lanes, hb.stats):
            key = f"{round(b.x)},{round(b.z)}"
            boat = _yard_boat(b, seed, key)
            # Rows stand the same way round, all but a few.
            row = f"{round(b.angle, 1)},{round(b.x / 60)},{round(b.z / 60)}"
            back = (_u01(seed, row, "way") < 0.5) ^ (_u01(seed, key, "way") < 0.12)
            c = np.array([[b.x + t * math.cos(b.angle), b.z + t * math.sin(b.angle)]
                          for t in (-2.0, 0.0, 2.0)])  # fmt: skip
            y = ground(c)
            if not np.isfinite(y).all():
                continue
            hb.boats.append(Moored(b.x, float(np.max(y)) + B.ashore(boat.kind, boat.length), b.z,
                                   b.angle + (math.pi if back else 0.0), boat, "yard"))  # fmt: skip
    for f, g in shapes:
        if f.kind == "mooring" and g.geom_type == "Point" and lev.water.contains(g):
            _mooring(hb, g, lev, seed, taken)
    if len(hb.boats) > MAX_BOATS:
        d = shapely.distance(route, shapely.points([(b.x, b.z) for b in hb.boats]))
        keep = np.sort(np.argsort(d, kind="stable")[:MAX_BOATS])
        hb.stats["boats over the limit"] = len(hb.boats) - MAX_BOATS
        hb.boats = [hb.boats[i] for i in keep.tolist()]
    hb.cut_short = clock.stopped
    _build(hb, shapes, lev, ground, reachable, seed)
    hb.stats["seconds"] = round(time.perf_counter() - t0)
    return hb


def _mooring(hb: Harbour, g: shapely.Point, lev: _Levels, seed, taken: list) -> None:
    key = f"{round(g.x)},{round(g.y)}"
    hb.stats["moorings"] += 1
    if _u01(seed, key, "taken") > 0.55:
        return
    h, long = 2.1 + 0.4 * _u01(seed, key, "swing"), 7.0 + 3.0 * _u01(seed, key, "len")  # one wind
    x, z = g.x - math.cos(h) * (long / 2 + 3.0), g.y - math.sin(h) * (long / 2 + 3.0)
    room = B.room(x, z, h, "sail", long, 0.3)
    if lev.water.contains(room) and not any(t[2].intersects(room) for t in taken):
        taken.append((x, z, room))
        hb.boats.append(Moored(x, lev.at(x, z), z, h, _boat("sail", long, seed, key), "mooring"))


# --------------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------------


class _Faces:
    """Flat faces in world space with texture coordinates in metres."""

    def __init__(self) -> None:
        self.p: list = []
        self.n: list = []
        self.uv: list = []
        self.t: list = []
        self.i: list = []

    def poly(self, pts, uvs) -> None:
        """A convex face, counter-clockwise from its visible side."""
        q = [(float(x), float(y), float(z)) for x, y, z in pts]
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = q[:3]
        ux, uy, uz, vx, vy, vz = bx - ax, by - ay, bz - az, cx - ax, cy - ay, cz - az
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        ln, lt = math.hypot(nx, ny, nz), max(math.hypot(ux, uy, uz), 1e-9)
        if ln < 1e-9:
            return
        b = len(self.p)
        self.p += q
        self.n += [(nx / ln, ny / ln, nz / ln)] * len(q)
        self.t += [(ux / lt, uy / lt, uz / lt)] * len(q)
        self.uv += [tuple(u) for u in uvs]
        for k in range(1, len(q) - 1):
            self.i += [b, b + k, b + k + 1]

    def mesh(self) -> MeshData | None:
        if not self.i:
            return None
        return MeshData(np.array(self.p), np.array(self.n), np.array(self.uv, float),
                        np.array(self.t), np.array(self.i))  # fmt: skip


def _slab(f: _Faces, bar: Bar, top: float, low: float, tile: float) -> None:
    """A long box: planks across its top, boards along its sides."""
    a, e = np.array(bar.a), np.array(bar.b)
    ln = bar.length
    d = (e - a) / ln
    n = np.array([-d[1], d[0]]) * bar.width / 2
    w = bar.width

    def at(p, y):
        return (float(p[0]), y, float(p[1]))

    al, ar, el, er = a + n, a - n, e + n, e - n
    f.poly([at(al, top), at(el, top), at(er, top), at(ar, top)],
           [(0, 0), (ln / tile, 0), (ln / tile, w / tile), (0, w / tile)])  # fmt: skip
    h = (top - low) / tile
    for p, q, s in ((el, al, ln), (ar, er, ln), (al, ar, w), (er, el, w)):
        f.poly([at(p, low), at(q, low), at(q, top), at(p, top)],
               [(0.13, 0), (0.13, s / tile), (0.13 + h, s / tile), (0.13 + h, 0)])  # fmt: skip


def _up(f: _Faces, tri: np.ndarray, y, tile: float) -> None:
    """Triangles (3, 2) of the XZ plane at heights y (3,), seen from above."""
    a, b, c = tri
    if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0:
        tri, y = tri[::-1], y[::-1]
    f.poly([(float(p[0]), float(h), float(p[1])) for p, h in zip(tri, y, strict=True)],
           [(float(p[0]) / tile, float(p[1]) / tile) for p in tri])  # fmt: skip


def _tris(g: shapely.Geometry) -> list[np.ndarray]:
    out = []
    for p in _polys(g):
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p)):
            out.append(np.asarray(t.exterior.coords)[:3])
    return out


def _pier_area(f: _Faces, g, top: float, low: float, tile: float) -> None:
    for p in _polys(g.simplify(0.1)):
        for t in _tris(p):
            _up(f, t, np.full(3, top), tile)
        for ring in (p.exterior, *p.interiors):
            c = np.asarray(ring.coords)
            if shapely.is_ccw(ring) == (ring is p.exterior):
                c = c[::-1]
            s = 0.0
            for a, b in zip(c[:-1], c[1:], strict=True):
                ln = math.dist(a, b)
                pts = [(b[0], low, b[1]), (a[0], low, a[1]), (a[0], top, a[1]), (b[0], top, b[1])]
                f.poly(pts[::-1] if _faces_in(pts, p) else pts,
                       [((s + ln) / tile, 0), (s / tile, 0), (s / tile, (top - low) / tile),
                        ((s + ln) / tile, (top - low) / tile)])  # fmt: skip
                s += ln


def _faces_in(pts, poly: shapely.Polygon) -> bool:
    """Does this upright face look into `poly`?"""
    q = np.asarray(pts, float)
    n = np.cross(q[1] - q[0], q[2] - q[0])
    ln = math.hypot(n[0], n[2])
    if ln < 1e-9:
        return False
    m = q[:, [0, 2]].mean(axis=0) + np.array([n[0], n[2]]) / ln * 0.02
    return bool(shapely.contains_xy(poly, m[0], m[1]))


def _mound(f: _Faces, g: shapely.Geometry, level: float, high: float) -> None:
    """A rubble mound over `g`: from below the water up its slopes to a flat crest."""
    rings = [(g.buffer(1.0), level - 1.2), (g.buffer(-0.6), level + 0.55 * high),
             (g.buffer(-1.7), level + high)]  # fmt: skip
    rings = [(r, y) for r, y in rings if not r.is_empty]
    for k, (outer, y0) in enumerate(rings):
        if k + 1 == len(rings):
            for t in _tris(shapely.segmentize(outer, 3.0)):
                _up(f, t, np.full(3, y0), 3.0)
            break
        inner, y1 = rings[k + 1]
        band = shapely.segmentize(outer, 3.0).difference(shapely.segmentize(inner, 3.0))
        edge = inner.boundary
        for t in _tris(band):
            on = shapely.distance(edge, shapely.points(t)) < 0.01
            _up(f, t, np.where(on, y1, y0), 3.0)


@functools.lru_cache(maxsize=8)
def _rock(k: int) -> tuple[np.ndarray, np.ndarray]:
    """A boulder about a metre wide: a jittered, flattened ball. (corners, triangles)"""
    rng = np.random.default_rng(100 + k)
    ring = [(math.cos(a) * r, y, math.sin(a) * r) for y, r, o in ((0.0, 0.52, 0.0), (0.3, 0.4, 0.5))
            for a in (2 * math.pi * (i + o) / 5 for i in range(5))]  # fmt: skip
    p = np.array([*ring, (0.0, 0.42, 0.0)]) * rng.uniform(0.78, 1.22, (11, 3))
    tri = []
    for i in range(5):
        j = (i + 1) % 5
        tri += [(i, 5 + i, j), (j, 5 + i, 5 + j), (5 + i, 10, 5 + j)]
    return p, np.array(tri)


def _boulders(f: _Faces, g: shapely.Geometry, level: float, high: float, seed) -> int:
    band = shapely.union(g.buffer(0.6).difference(g.buffer(-1.8)), _NONE)
    if band.is_empty:
        return 0
    n = int(min(900, band.area / 1.7))
    rng = np.random.default_rng(int(_u01(seed, round(g.centroid.x), "rocks") * 1e9))
    x0, z0, x1, z1 = band.bounds
    q = np.stack([rng.uniform(x0, x1, n * 12), rng.uniform(z0, z1, n * 12)], axis=1)
    q = q[shapely.contains_xy(band, q[:, 0], q[:, 1])][:n]
    d = shapely.distance(g.buffer(0.6).boundary, shapely.points(q)) if len(q) else []
    for i, (x, z) in enumerate(q.tolist()):
        p, tri = _rock(i % 8)
        a, s = rng.uniform(0, 2 * math.pi), rng.uniform(0.8, 1.9)
        c, sn = math.cos(a) * s, math.sin(a) * s
        y = level - 0.45 + min(float(d[i]) / 2.4, 1.0) * high * 0.95
        w = np.stack([x + p[:, 0] * c - p[:, 2] * sn, y + p[:, 1] * s,
                      z + p[:, 0] * sn + p[:, 2] * c], axis=1)  # fmt: skip
        for t in tri:
            f.poly(w[t], (w[t][:, [0, 2]] + w[t][:, [1]] * 0.7) / 2.2 + i * 0.37)
    return len(q)


def _railing(k: Kit, a, b) -> None:
    ln = math.dist(a[::2], b[::2])
    if ln < 0.6:
        return
    f = Frame.along((a[0], a[2]), (b[0], b[2]))
    y = a[1]
    for h in (0.35, 0.68, 1.05):
        k.box(f, 0.0, ln, y + h, y + h + 0.045, -0.025, 0.025, "aluminium", "tfk")
    n = max(1, round(ln / 2.0))
    for i in range(n + 1):
        x = min(max(ln * i / n, 0.04), ln - 0.04)
        k.box(f, x - 0.03, x + 0.03, y, y + 1.05, -0.03, 0.03, "aluminium", "rlfk")


def _lighthouse(k: Kit, x: float, y: float, z: float, tags) -> float:
    """A harbour light: a white tapered eight-sided tower, a gallery and a lantern."""
    high = _number(tags, "height", 3.0, 60.0) or (8.5 if "seamark:type" not in tags else 7.0)
    names = {"red": "car_red", "green": "forest", "black": "black", "blue": "bin_blue"}
    top = next((names[c] for key in ("beacon:colour", "light:colour", "roof:colour",
                                     "seamark:light:colour")
                for c in [tags.get(key, "").split(";")[0]] if c in names), "car_red")  # fmt: skip
    body = {"red": "car_red", "green": "forest"}.get(
        tags.get("building:colour", tags.get("colour", "")).split(";")[0], "white")  # fmt: skip
    f = Frame(x, z, (1.0, 0.0), (0.0, 1.0))
    r = 0.13 * high + 0.25
    t = y + high * 0.76
    k.prism(f, 0.0, 0.0, y - 0.6, y + 0.25, r + 0.25, r + 0.25, 8, "car_grey")
    k.prism(f, 0.0, 0.0, y + 0.2, t, r, r * 0.62, 8, body)
    g = r * 0.62
    k.prism(f, 0.0, 0.0, t, t + 0.18, g + 0.45, g + 0.5, 8, top)
    for i in range(8):  # the gallery's railing
        a0, a1 = (2 * math.pi * (i + s) / 8 for s in (0, 1))
        p, q = ((x + math.cos(a) * (g + 0.42), t + 0.18, z + math.sin(a) * (g + 0.42))
                for a in (a0, a1))  # fmt: skip
        B._bar(k, (p[0], p[1] + 0.8, p[2]), (q[0], q[1] + 0.8, q[2]), 0.03, top)
        B._bar(k, p, (p[0], p[1] + 0.8, p[2]), 0.025, top)
    lamp = high * 0.13 + 0.2
    k.prism(f, 0.0, 0.0, t + 0.18, t + 0.5, g * 0.72, g * 0.72, 8, body)
    k.prism(f, 0.0, 0.0, t + 0.5, t + 0.5 + lamp, g * 0.66, g * 0.66, 8, "glass", top=False)
    k.prism(f, 0.0, 0.0, t + 0.5 + lamp, y + high, g * 0.86, 0.06, 8, top)
    # A door and two small windows.
    for a, y0, y1, w, c in ((0.0, 0.25, 2.2, 0.42, top), (0.0, 0.45 * high, 0.45 * high + 0.6, 0.22,
                            "glass")):  # fmt: skip
        for turn in (0, 1) if c == "glass" else (0,):
            rr = [(r + (g - r) * (v / (0.76 * high))) * 0.93 + 0.03 for v in (y0, y1)]
            q = math.pi / 8 + turn * math.pi / 2 + a
            d, s = (math.cos(q), math.sin(q)), (-math.sin(q), math.cos(q))
            pts = [(x + d[0] * rr[i] + s[0] * e, y + (y0, y1)[i], z + d[1] * rr[i] + s[1] * e)
                   for i, e in ((0, w), (0, -w), (1, -w), (1, w))]  # fmt: skip
            k.flat(pts, c)
    return high


def _ramp(f: _Faces, g: shapely.Geometry, lev: _Levels, ground, tags) -> bool:
    """A boat ramp's slab, from the land into the water; False where no water is near."""
    p = g.representative_point() if g.geom_type != "Point" else g
    edge = lev.water.boundary
    if edge.is_empty or edge.distance(p) > 45.0:
        return False
    if g.geom_type == "LineString" and lev.water.intersects(g) and not lev.water.contains(g):
        c = [shapely.Point(q) for q in (g.coords[0], g.coords[-1])]
        wet, dry = (c if lev.water.distance(c[0]) < lev.water.distance(c[1])
                    or lev.water.contains(c[0]) else c[::-1])  # fmt: skip
        d = np.array([wet.x - dry.x, wet.y - dry.y])
        cross = shapely.intersection(shapely.LineString(g.coords), edge)
        s = cross.representative_point() if not cross.is_empty else p
        s = np.array([s.x, s.y])
    else:
        s = np.asarray(shapely.shortest_line(p, edge).coords)[1]
        disc = shapely.Point(s).buffer(9.0)
        w = shapely.intersection(disc, lev.water).centroid
        d = np.array([w.x - s[0], w.y - s[1]])
    ln = float(np.linalg.norm(d))
    if ln < 0.3:
        return False
    d = d / ln
    half = (_number(tags, "width", 2.5, 25.0) or 5.5) / 2
    level = lev.at(float(s[0]), float(s[1]))
    n = np.array([-d[1], d[0]]) * half
    out = [-9.0, -6.0, -3.0, 0.0, 3.5, 7.0]
    land = [float(np.nanmax(ground(np.array([s + d * t + n * e for e in (-0.9, 0.0, 0.9)]))))
            for t in out[:3]]  # fmt: skip
    start = max(land[0], level + 0.3)
    y = [start + 0.03, max(land[1] + 0.04, start + (level + 0.1 - start) * 0.33),
         max(land[2] + 0.04, start + (level + 0.1 - start) * 0.66), level + 0.12, level - 0.35,
         level - 0.95]  # fmt: skip
    q = [s + d * t for t in out]
    for i in range(len(out) - 1):
        a, b = q[i], q[i + 1]
        pts = [(*(a + n), y[i]), (*(b + n), y[i + 1]), (*(b - n), y[i + 1]), (*(a - n), y[i])]
        f.poly([(u, h, v) for u, v, h in pts],
               [(out[i] / 3, 0), (out[i + 1] / 3, 0), (out[i + 1] / 3, half / 1.5),
                (out[i] / 3, half / 1.5)])  # fmt: skip
        for e, flip in ((n, False), (-n, True)):  # its sides
            r = [(*(a + e), y[i] - 0.5), (*(b + e), y[i + 1] - 0.5), (*(b + e), y[i + 1]),
                 (*(a + e), y[i])]  # fmt: skip
            r = [(u, h, v) for u, v, h in r]
            f.poly(r[::-1] if not flip else r, [(0, 0), (1, 0), (1, 0.17), (0, 0.17)])
    return True


def _posts(k: Kit, docks: list[Dock], which: list[int], polys, tree) -> None:
    """Piles that hold the docks, and power posts along the ones with slips."""
    for i in which:
        dk = docks[i]
        b = dk.bar
        a, e = np.array(b.a), np.array(b.b)
        d = (e - a) / b.length
        n = np.array([-d[1], d[0]])
        f0 = Frame(0.0, 0.0, (1.0, 0.0), (0.0, 1.0))
        finger = b.length < FINGER_M[1] and b.width < 2.0
        step = b.length if finger else 12.0
        high = 1.5 if dk.floats else 0.12
        ts = [b.length - 0.3] if finger else list(np.arange(0.4, b.length, step))
        for j, t in enumerate(ts):
            for s in ((1,) if finger else (-1, 1) if not dk.floats else ((-1) ** j,)):
                p = a + d * t + n * s * (b.width / 2 + 0.14)
                q = shapely.Point(p)
                if any(m != i and polys[m].distance(q) < 0.12 for m in
                       tree.query(q.buffer(0.3)).tolist()):  # fmt: skip
                    continue
                k.prism(f0, float(p[0]), float(p[1]), dk.level - 1.5, dk.top + high, 0.14, 0.13, 6,
                        "wood")  # fmt: skip
        by = [m for m in tree.query(polys[i].buffer(0.5)).tolist() if m != i]
        if dk.floats and b.length > 20.0 and len(by) >= 3:
            for j, t in enumerate(np.arange(4.0, b.length - 1.0, 9.0)):
                p = a + d * t + n * (-1) ** j * (b.width / 2 - 0.2)
                f = Frame(float(p[0]), float(p[1]), (float(d[0]), float(d[1])),
                          (float(n[0]), float(n[1])))  # fmt: skip
                k.box(f, -0.13, 0.13, dk.top, dk.top + 0.95, -0.13, 0.13, "white")


def _place(m: MeshData, x: float, y: float, z: float, heading: float) -> MeshData:
    """A boat model (bow to -Z) turned with its bow along `heading` and moved."""
    # -Z must become (cos h, sin h): local x -> (-sin h, cos h), local z -> (-cos h, -sin h).
    c, s = math.cos(heading), math.sin(heading)
    r = np.array([[-s, 0.0, c], [0.0, 1.0, 0.0], [-c, 0.0, -s]])  # row vectors
    return MeshData(m.positions @ r + (x, y, z), m.normals @ r, m.uvs, m.tangents @ r, m.indices)


def _lots(meshes: list[MeshData]) -> list[list[MeshData]]:
    out: list[list[MeshData]] = []
    size = MESH_VERTS + 1
    for m in meshes:
        if size + m.vertex_count > MESH_VERTS:
            out.append([])
            size = 0
        out[-1].append(m)
        size += m.vertex_count
    return out


def _sphere(meshes: list[MeshData]) -> tuple[tuple[float, float, float], float]:
    lo = np.min([m.positions.min(axis=0) for m in meshes], axis=0)
    hi = np.max([m.positions.max(axis=0) for m in meshes], axis=0)
    mid = (lo + hi) / 2
    return tuple(float(v) for v in mid), float(np.linalg.norm(hi - mid))


def _cell(x: float, z: float) -> tuple[int, int]:
    return math.floor(x / CELL_M), math.floor(z / CELL_M)


def _build(hb: Harbour, shapes, lev: _Levels, ground, reachable, seed) -> None:
    """All meshes, into `hb.meshes`: (name, texture, mesh, flags)."""
    out = hb.meshes
    # Boats: near and far versions of a cell share one sphere, so they swap at one moment.
    cells: dict[tuple[int, int], list[Moored]] = {}
    for b in hb.boats:
        cells.setdefault(_cell(b.x, b.z), []).append(b)
    shapely.prepare(reachable)
    for c, key in enumerate(sorted(cells)):
        mine = cells[key]
        near = [_place(B.boat_mesh(b.boat), b.x, b.y, b.z, b.heading) for b in mine]
        far = [_place(B.boat_mesh(b.boat, True), b.x, b.y, b.z, b.heading) for b in mine]
        sphere = _sphere(near)
        for i, lot in enumerate(_lots(near)):
            out.append((f"harbour_boats_{c:03d}_{i}", B.BOAT_TEXTURE, merge(lot),
                        {"lod_out": NEAR_M, "bounding_sphere": sphere}))  # fmt: skip
        for i, lot in enumerate(_lots(far)):
            out.append((f"harbour_boats_far_{c:03d}_{i}", B.BOAT_TEXTURE, merge(lot),
                        {"lod_in": NEAR_M, "lod_out": FAR_M, "bounding_sphere": sphere,
                         "cast_shadows": False}))  # fmt: skip
        hit = [b for b in mine if not reachable.is_empty and reachable.intersects(b.footprint())]
        if hit:
            hb.stats["boats to hit"] += len(hit)
            walls = []
            for b in hit:
                w, ln = B.beam_of(b.boat.kind, b.boat.length), b.boat.length
                h = B.ashore(b.boat.kind, ln) + 1.0
                m = box((0.0, 1.0 - h / 2, 0.0), (w * 0.8, h, ln * 0.92))
                walls.append(_place(m, b.x, b.y, b.z, b.heading))
            out.append((f"1WALL_harbour_{c:03d}", "hidden", merge(walls), dict(HIDDEN_WALL_FLAGS)))

    # Docks, by cell.
    polys = [d.bar.polygon for d in hb.docks]
    tree = shapely.STRtree(polys)
    planks: dict = {}
    cement: dict = {}
    small: dict = {}
    for i, d in enumerate(hb.docks):
        m = d.bar.polygon.centroid
        key = _cell(m.x, m.y)
        kind = planks if d.floats else cement
        # Fingers lie a finger's breadth lower, so the two decks never fight for one height.
        drop = 0.0 if d.bar.length > FINGER_M[1] else 0.006 + 0.004 * (i % 3)
        _slab(kind.setdefault(key, _Faces()), d.bar, d.top - drop,
              d.level - (0.15 if d.floats else 1.6), 2.0 if d.floats else 4.0)  # fmt: skip
        small.setdefault(key, []).append(i)
    for n, (g, top, level, stone) in enumerate(hb.piers):
        m = g.centroid
        f = (cement if stone else planks).setdefault(_cell(m.x, m.y), _Faces())
        _pier_area(f, g, top + 0.02, level - 1.6, 4.0 if stone else 2.0)
        if top - level < 0.6:
            continue
        kit = Kit()
        land = lev.water.buffer(-1.0)
        for p in _polys(g.simplify(0.3)):
            c = np.asarray(p.buffer(-0.25).exterior.coords) if p.area > 6 else np.empty((0, 2))
            for a, b in zip(c[:-1], c[1:], strict=True):
                if land.contains(shapely.Point((a + b) / 2)):
                    _railing(kit, (a[0], top + 0.02, a[1]), (b[0], top + 0.02, b[1]))
        mesh = kit.mesh(PARTS)
        if mesh is not None:
            out.append((f"harbour_rail_{n:03d}", B.BOAT_TEXTURE, _own(mesh), {"lod_out": 450.0}))
    for tag, tex, group in (("deck", PLANKS, planks), ("pier", CEMENT, cement)):
        for c, key in enumerate(sorted(group)):
            mesh = group[key].mesh()
            if mesh is not None:
                out.append((f"harbour_{tag}_{c:03d}", tex, mesh, {"lod_out": FAR_M}))
    for c, key in enumerate(sorted(small)):
        kit = Kit()
        _posts(kit, hb.docks, small[key], polys, tree)
        mesh = kit.mesh(PARTS)
        if mesh is not None:
            out.append((f"harbour_posts_{c:03d}", B.BOAT_TEXTURE, _own(mesh),
                        {"lod_out": DETAIL_M}))  # fmt: skip

    # Breakwaters in the water.
    for f, g in shapes:
        if f.kind != "breakwater" or g.geom_type == "Point":
            continue
        body = g if f.area else g.buffer((_number(f.tags, "width", 1.5, 40.0) or 6.0) / 2)
        wet = body.intersection(lev.water)
        if wet.area < 0.3 * body.area:
            continue  # land in the map: shaped and dressed with the shores
        c = body.representative_point()
        level = lev.at(c.x, c.y)
        high = _number(f.tags, "height", 0.5, 5.0) or 1.6
        mound, rocks = _Faces(), _Faces()
        _mound(mound, body, level, high)
        _boulders(rocks, body, level, high, seed)
        n = hb.stats["breakwaters"]
        hb.stats["breakwaters"] += 1
        for tag, m, lod in (("mound", mound.mesh(), FAR_M), ("rocks", rocks.mesh(), 420.0)):
            if m is not None:
                out.append((f"harbour_{tag}_{n:03d}", STONE, m, {"lod_out": lod}))

    ramps = _Faces()
    for f, g in shapes:
        if f.kind == "slipway" and _ramp(ramps, g, lev, ground, f.tags):
            hb.stats["ramps"] += 1
    m = ramps.mesh()
    if m is not None:
        out.append(("harbour_ramps", CEMENT, m, {"lod_out": 700.0}))

    kit = Kit()
    for f, g in shapes:
        if f.kind == "lighthouse":
            c = g.centroid
            y = _standing(c, hb, lev, ground)
            if y is not None:
                _lighthouse(kit, c.x, y, c.y, f.tags)
                hb.stats["lighthouses"] += 1
        elif f.kind == "mooring" and g.geom_type == "Point" and lev.water.contains(g):
            y = lev.at(g.x, g.y)
            fr = Frame(g.x, g.y, (1.0, 0.0), (0.0, 1.0))
            kit.prism(fr, 0.0, 0.0, y - 0.1, y + 0.18, 0.22, 0.3, 8, "white", top=False)
            kit.prism(fr, 0.0, 0.0, y + 0.18, y + 0.24, 0.3, 0.3, 8, "bin_blue", top=False)
            kit.prism(fr, 0.0, 0.0, y + 0.24, y + 0.45, 0.3, 0.12, 8, "white")
    mesh = kit.mesh(PARTS)
    if mesh is not None:
        out.append(("harbour_lights", B.BOAT_TEXTURE, _own(mesh), {"lod_out": 2500.0}))


def _standing(p: shapely.Point, hb: Harbour, lev: _Levels, ground) -> float | None:
    """The height something at `p` stands on: a pier, a dock, the ground or a breakwater."""
    for g, top, *_ in hb.piers:
        if g.buffer(1.0).contains(p):
            return top
    for d in hb.docks:
        if d.bar.polygon.buffer(1.0).contains(p):
            return d.top
    level = lev.at(p.x, p.y)
    if not lev.water.contains(p):
        y = float(ground(np.array([[p.x, p.y]]))[0])
        return y if math.isfinite(y) else level + 1.5
    return level + 1.5  # on its own footing in the water


def _own(m: MeshData) -> MeshData:
    return MeshData(m.positions, m.normals, B._own_uvs(m.uvs), m.tangents, m.indices)


# --------------------------------------------------------------------------------------------
# Textures
# --------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def _texture(name: str) -> Texture:
    if name == B.BOAT_TEXTURE:
        return B.boat_texture()
    n = 256
    rng = _rng({PLANKS: 61, STONE: 62, CEMENT: 63}[name])
    noise = _spectral_noise((n, n), rng, beta=1.4)[..., None]
    fine = _spectral_noise((n, n), rng, beta=0.4)[..., None]
    if name == PLANKS:  # 14 weathered boards of 14 cm across a dock, u along it
        img = np.empty((n, n, 3), np.float32)
        img[:] = (150, 142, 128)
        board = (np.arange(n) * 14 // n)
        tone = rng.uniform(-13, 13, 14)[board][None, :, None]
        grain = np.repeat(rng.normal(0, 1, (1, n)), n, axis=0)[..., None]
        img += tone + grain * 3.0 + noise * 5.0 + fine * 3.0
        gap = np.minimum(np.arange(n) * 14 % n, n - 1 - np.arange(n) * 14 % n) < 12
        img[:, gap] *= 0.42
    elif name == STONE:  # broken grey armour stone, 3 m
        c = rng.uniform(0, n, (46, 2))
        g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), axis=-1)
        tiled = np.concatenate([c + (i * n, j * n) for i in (-1, 0, 1) for j in (-1, 0, 1)])
        d, k = cKDTree(tiled).query(g.reshape(-1, 2).astype(float), k=2)
        edge = (d[:, 1] - d[:, 0]).reshape(n, n, 1)
        tone = rng.uniform(-24, 24, 46)[k[:, 0] % 46].reshape(n, n, 1)
        img = np.array([148, 143, 134], np.float32) + tone + noise * 8.0 + fine * 7.0
        img *= np.clip(0.42 + edge / 9.0, 0.42, 1.0)
    else:  # poured concrete, 4 m, with a joint each way
        img = np.array([164, 160, 150], np.float32) + noise * 6.0 + fine * 4.0
        img[:2] *= 0.72
        img[:, :2] *= 0.72
    return kn5_texture(name, _to_image(np.clip(img, 0, 255).astype(np.float32)), "BC1")
