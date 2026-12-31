"""Recognized places near the route (`geo.places` data, checked against the aerial photo):
sports pitches, running tracks, parking lots, bus stops, ponds and playgrounds.

**Surfaces** follow the terrain exactly: each place polygon is clipped against the terrain's
own triangles (`Drape`), so a pitch, a lot or a track lies on the very planes of the ground
under it, `PlaceOptions.lift_m` (5 cm) above them, and the terrain's holes (roads, sidewalks,
junctions) stay holes. Line markings are thin polygons draped the same way 3 cm higher; dirt
(infields, mounds) 1.2 cm over the grass. Later places never cover earlier ones (pitches,
then mapped tracks, photo-found tracks and the fields they enclose, playgrounds, parking, then
water).

**What is built** (dimensions in `geometry.place_layouts` and `geometry.place_props`):
- pitches (`leisure=pitch`): the mapped polygon in its surface (the `surface` tag, else the
  photo: natural grass, artificial turf, dirt, hard court in the photo's court colour) and,
  for soccer, football, baseball/softball, tennis and basketball, the line markings at real
  size in the polygon's minimum rotated rectangle (a diamond from its home-plate corner), goals
  or goal posts, a chain-link backstop, tennis nets and fences, basketball hoops. Other
  sports get their surface only.
- running tracks (`leisure=track`, running, athletics or untagged; others only if the photo
  shows a track surface): a stadium oval fitted to the mapped shape (400 m: 84.39 m straights,
  36.5 m inner radius, 1.22 m lanes) in red rubber (or cinder where the photo is brown), lane
  lines, a finish line and the infield; pitches inside keep their own surface. Other ovals
  (horse training, `sport=multi`) with no rubber in the photo: a plain 10 m pale dirt band
  where the photo shows bare ground, the infield left to the terrain.
- photo-found tracks (`place_photo.detect_band`): a red band surrounding a mapped pitch, with
  the field it encloses; only when the detection is clear (module notes there).
- parking (`amenity=parking`, surface lots): asphalt (gravel when tagged so), stall lines
  along the `service=parking_aisle` ways, curbs around mapped islands (inner rings). A lot
  of `ROWS_MIN_M2` or more with no mapped aisle gets straight rows (`place_layouts.lot_aisles`)
  in the direction the photo's cars and lines show (`place_photo.aisle_direction`), else along
  its long side. The lines are yellow where the photo shows yellow ones
  (`place_photo.line_colour`), else white. Long rows end in curbed grass islands, light
  poles stand at the back of the
  stalls and big lots have cart corrals (`geometry.lot_details`). Per stall, whether the
  photo shows a car in it (`PlacesBuild.stall_cars`, for `geometry.parked_cars`). The
  pavement the photo shows around the lots (the lanes between a plaza's lots, unmapped rows)
  is paved too, with the cars the photo shows on it (`_Planner.plaza_ground`). Skipped
  where the photo shows mostly vegetation. The lots, their mapped aisles,
  drive-throughs and driveways and the ground between them that hang together with the streets
  (`geometry.plazas.drive_zone`; on an A to B map within `DRIVABLE_REACH_M` of the route) join
  the hidden walls' corridor (`drivable_corridor`) and are `1ROAD` physics: drivable, without
  a step at the street's edge (`plazas.Level`). Others are visual only.
- bus stops (`highway=bus_stop`, `public_transport=platform` + `bus=yes`) within
  `STOP_REACH_M` of a built road: a sign on a pole `SIGN_BEHIND_M` behind the edge of the
  drivable surface (`clearance.DrivableSurface`) on the stop's side, a shelter (`shelter=yes`)
  behind the sidewalk (municipal sidewalk lines, else `SHELTER_BEHIND_M`), a bench
  (`bench=yes`) inside it or beside the sign; each moved out until it is clear of the road and
  of buildings, else left out. Hidden collision boxes.
- water (`natural=water` ponds, basins, lakes; `landuse=basin`): a flat surface at the 25th
  percentile of the terrain inside plus 8 cm (the terrain rises through it at the shore), a
  1.8 m muddy shore band along the outline; visual only (the terrain keeps its grass
  physics). Skipped where the photo shows no water (a dry basin).
- playgrounds (`leisure=playground`, areas or nodes): a mulch surface, a play structure
  (deck, roof, slide, ladder) and a swing set where they fit.

**Size**: everything is merged per `cell_m` cell and material (about 20 materials' worth of
meshes per cell at most), surfaces `lod_out` at `lod_surface_m` (the photo-draped terrain
shows the same field beyond), lines at `lod_lines_m`, props at `lod_props_m`; textures are
the ~160 kB of `ac.place_textures` plus the build's asphalt and white paint.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.model import BlendMode, DepthMode, Material, MaterialProperty, TextureMapping
from driftmaps.ac.place_textures import ATLAS, GLASS, MESH, TILE_M, place_texture, swatch_uv
from driftmaps.ac.plaza_textures import FACES, PLAZA_ATLAS, plaza_texture, text_cells
from driftmaps.ac.plaza_textures import WIDTH as ATLAS_W
from driftmaps.ac.scene import DECAL_FLAGS, HIDDEN_WALL_FLAGS, Scene, ks_per_pixel
from driftmaps.geo.places import OsmArea, Places
from driftmaps.geometry import lot_details as lots
from driftmaps.geometry import place_layouts as lay
from driftmaps.geometry import place_photo as photo
from driftmaps.geometry import plazas, shores
from driftmaps.geometry.place_props import PropSet, _quad4
from driftmaps.geometry.plazas import Level, PlazaPlan, Store
from driftmaps.geometry.primitives import MeshData, merge
from driftmaps.geometry.terrain import Terrain
from driftmaps.rows import unique_rows

__all__ = [
    "PlaceContext",
    "PlaceOptions",
    "PlacesBuild",
    "add_places",
    "area_polygons",
    "drivable_corridor",
    "plan_places",
]

DRIVABLE_REACH_M = 140.0  # TerrainOptions.near_m (150 m of physical terrain) less a margin
STOP_REACH_M = 25.0
ROWS_MIN_M2 = 300.0  # a lot this big with no mapped aisle gets rows of its own
PLAZA_REACH_M = 22.0  # pavement in the photo this near a built lot is paved too ...
PLAZA_GAP_M = 12.0  # ... where it lies between lots and buildings no farther apart than twice this
GAP_FILL_M = 1.2  # scraps of photo up to twice this wide between a plaza's pavement pieces ...
GAP_FILL_M2 = 90.0  # ... or enclosed by them, up to this large, are paved
PLAZA_RIM_M = 3.0  # ... or this close around them
SIGN_BEHIND_M = 0.9
SHELTER_BEHIND_M = 3.4
FIELD_SPORTS = ("soccer", "american_football", "canadian_football", "rugby", "rugby_union",
                "rugby_league", "field_hockey", "lacrosse", "ultimate", "multi",
                "football")  # fmt: skip
DIAMOND_SPORTS = ("baseball", "softball")
# base distance -> pitching distance (60 ft bases: 46 ft little league, 43 ft softball)
PITCH_M = {18.29: 14.02, 21.34: 15.24, 24.38: 16.46, 27.43: 18.44}
COURT_SPORTS = ("tennis", "basketball", "volleyball", "pickleball", "netball", "beachvolleyball",
                "padel")  # fmt: skip
TRACK_SPORTS = ("athletics", "running", "")
DIRT_TRACK_M = 10.0  # band of a non-running oval
HARD_SURFACES = ("asphalt", "concrete", "paved", "acrylic", "tartan", "hard", "clay",
                 "artificial", "paving_stones")  # fmt: skip
GRAVEL_SURFACES = ("gravel", "fine_gravel", "compacted", "unpaved", "dirt", "ground", "pebblestone")


@dataclass(frozen=True)
class PlaceOptions:
    pitches: bool = True
    tracks: bool = True
    parking: bool = True
    bus_stops: bool = True
    water: bool = True
    playgrounds: bool = True
    photo_tracks: bool = True  # look for running-track bands the map lacks
    drivable_lots: bool = True
    max_distance_m: float = 220.0  # places this close to the route centreline
    lift_m: float = 0.05
    line_lift_m: float = 0.03  # over the surface
    dirt_lift_m: float = 0.012
    cell_m: float = 250.0
    lod_surface_m: float = 500.0
    lod_lines_m: float = 220.0
    lod_props_m: float = 350.0


# material key -> (KN5 material name, texture stem, style)
MATERIALS: dict[str, tuple[str, str, str]] = {
    "turf": ("dm_pl_turf", "dm_pl_turf", "plain"),
    "artturf": ("dm_pl_artturf", "dm_pl_artturf", "plain"),
    "clay": ("dm_pl_clay", "dm_pl_clay", "plain"),
    "dirt": ("dm_pl_dirt", "dm_pl_dirt", "plain"),
    "rubber": ("dm_pl_rubber", "dm_pl_rubber", "plain"),
    "water": ("dm_pl_water", "dm_pl_water", "water"),
    "lake": ("dm_pl_lake", "dm_pl_lake", "water"),
    "mouth": ("dm_pl_mouth", "dm_pl_mouth", "water"),
    "rock": ("dm_pl_rock", "dm_pl_rock", "plain"),
    "sand": ("dm_pl_sand", "dm_pl_sand", "plain"),
    "plaza": (PLAZA_ATLAS, PLAZA_ATLAS, "texts"),
    "atlas": ("dm_places", ATLAS, "plain"),
    "sign": ("dm_places_sign", ATLAS, "bright"),
    "mesh": ("dm_pl_mesh", MESH, "alpha"),
    "glass": ("dm_pl_glass", GLASS, "glass"),
    "asphalt": ("road", "asphalt", "build"),
    "gravel": ("gravel", "gravel", "build"),
    "brick": ("dm_pl_brick", "dm_pl_brick", "plain"),
    "grass": ("grass", "grass", "build"),
    "paint": ("paint_white", "paint_white", "build"),
    "paint_yellow": ("paint_yellow", "paint_yellow", "build"),
    "hidden": ("wall_hidden", "wall_hidden", "build"),
}


@dataclass
class PlaceContext:
    """What the planner reads of the build (AC XZ)."""

    projection: object  # geo.project.LocalProjection
    terrain: Terrain
    ground: Callable[[np.ndarray], np.ndarray]
    route_xz: np.ndarray  # the centreline (N, 2)
    paved: shapely.Geometry  # route and network pavement
    surface: object | None = None  # clearance.DrivableSurface (bus stops)
    aerial: object | None = None  # aerial_ground.AerialGround
    buildings: Sequence[np.ndarray] = ()  # footprint rings
    walks: Sequence[np.ndarray] = ()  # municipal sidewalk lines
    reachable: frozenset[int] = frozenset()  # lot ids joined to the wall corridor
    water: object | None = None  # `water.WaterPlan`; None: the ponds among the places
    plaza: PlazaPlan | None = None  # the lots' lanes, entrances and drivable ground
    stores: Sequence[Store] = ()  # the stores and canopies among the buildings
    posts: np.ndarray | None = None  # (N, 2) signs, poles and lights that stand already


@dataclass
class PlaceMesh:
    name: str
    material: str
    mesh: MeshData
    flags: dict


@dataclass
class PlacesBuild:
    meshes: list[PlaceMesh] = field(default_factory=list)
    built: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    props: dict[str, int] = field(default_factory=dict)
    detected: list[dict] = field(default_factory=list)
    stalls: int = 0
    stall_rects: list = field(default_factory=list, repr=False)  # aisle side first
    # per stall: the photo shows a car there (None: no photo), for geometry.parked_cars
    stall_cars: list = field(default_factory=list, repr=False)
    drivable_lots: int = 0
    taken: list = field(default_factory=list, repr=False)  # the ground every place covers
    seconds: float = 0.0
    log: list[tuple[int, str, list[str]]] = field(default_factory=list)  # (osm id, kind, what)
    texts: tuple[str, ...] = ()  # on the plazas' signs (`ac.plaza_textures`)
    no_trees: list[shapely.Geometry] = field(default_factory=list)  # lanes, pylon signs

    def stats(self) -> dict:
        return {
            "built": dict(sorted(self.built.items())),
            "skipped": dict(sorted(self.skipped.items())),
            "props": dict(sorted(self.props.items())),
            "photo_found": self.detected,
            "stalls": self.stalls,
            "stalls_taken_in_photo": int(sum(1 for v in self.stall_cars if v)),
            "drivable_lots": self.drivable_lots,
            "meshes": len(self.meshes),
            "vertices": int(sum(m.mesh.vertex_count for m in self.meshes)),
            "seconds": round(self.seconds, 1),
        }


# --------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------


def _xz(projection, lonlat: np.ndarray) -> np.ndarray:
    en = projection.to_xy(np.asarray(lonlat, np.float64).reshape(-1, 2))
    return np.stack([en[:, 0], -en[:, 1]], axis=1)


def _polys(geom: shapely.Geometry) -> list[shapely.Polygon]:
    return [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon" and g.area > 1e-6]


BOULDERS_M = 260.0  # loose stones on rock shores this near the route
REACH_M = 1500.0  # of a lake or park larger than this, only what is this near the route
MAX_HEIGHTS = 250_000  # terrain heights read under one place


def area_polygons(places: Places, projection) -> list[tuple[OsmArea, shapely.Geometry]]:
    """Every place area as a valid XZ polygon."""
    out = []
    for a in places.areas:
        outer = _xz(projection, a.outer)
        if len(outer) < 4:
            continue
        holes = [_xz(projection, h) for h in a.inners if len(h) >= 4]
        poly = shapely.make_valid(shapely.Polygon(outer, holes))
        parts = _polys(poly)
        if not parts:
            continue
        out.append((a, shapely.union_all(parts) if len(parts) > 1 else parts[0]))
    return out


def _near_areas(
    places: Places, projection, route: shapely.Geometry, max_distance_m: float
) -> list[tuple[OsmArea, shapely.Geometry]]:
    """The areas within `max_distance_m` of the route. Of one that reaches far beyond it (Lake
    Ontario is 300 km long) only the part within `REACH_M`."""
    out = []
    reach = None
    for a, p in area_polygons(places, projection):
        if route.distance(p) > max_distance_m:
            continue
        x0, z0, x1, z1 = p.bounds
        if max(x1 - x0, z1 - z0) > REACH_M:
            reach = route.buffer(REACH_M) if reach is None else reach
            parts = [q for q in _polys(shapely.make_valid(p.intersection(reach)))
                     if route.distance(q) <= max_distance_m]  # fmt: skip
            if not parts:
                continue
            p = shapely.union_all(parts) if len(parts) > 1 else parts[0]
        out.append((a, p))
    return out


def drivable_corridor(
    places: Places, projection, corridor: shapely.Geometry, zone: shapely.Geometry
) -> tuple[shapely.Geometry, frozenset[int]]:
    """The hidden walls' corridor with the plazas' drivable ground (`plazas.drive_zone`)
    joined in, and the ids of the parking lots in it: a car can get to those."""
    if zone.is_empty:
        return corridor, frozenset()
    shapely.prepare(zone)
    ids = [a.id for a, poly in area_polygons(places, projection)
           if a.kind == "parking" and a.tags.get("access") != "no" and zone.intersects(poly)
           and zone.intersection(poly).area > 0.3 * poly.area]  # fmt: skip
    return shapely.make_valid(shapely.union(corridor, zone)), frozenset(ids)


class Drape:
    """Polygons clipped against the terrain's triangles, as meshes on its planes."""

    def __init__(self, terrain: Terrain, level: Level | None = None) -> None:
        self.t, self.level = terrain, level
        self.tri = terrain.triangles
        self.xz = terrain.points[self.tri]  # (T, 3, 2)
        self.lo = self.xz.min(axis=1)
        self.hi = self.xz.max(axis=1)
        a = self.xz[:, 0]
        m = np.stack([self.xz[:, 1] - a, self.xz[:, 2] - a], axis=2)  # (T, 2, 2) columns
        det = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
        self.ok = np.abs(det) > 1e-9
        det = np.where(self.ok, det, 1.0)
        self.inv = (
            np.stack(
                [np.stack([m[:, 1, 1], -m[:, 0, 1]], 1), np.stack([-m[:, 1, 0], m[:, 0, 0]], 1)], 1
            )
            / det[:, None, None]
        )

    def heights(self, geom: shapely.Geometry) -> np.ndarray:
        """Terrain heights at a grid inside `geom` (2 m, at least 9 points)."""
        x0, z0, x1, z1 = geom.bounds
        step = max(1.0, min(2.0, math.sqrt(max(geom.area, 1.0) / 9.0)))
        step = max(step, math.sqrt((x1 - x0) * (z1 - z0) / MAX_HEIGHTS))
        gx, gz = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(z0, z1, step) + step / 2)
        ins = shapely.contains_xy(geom, gx, gz)
        pts = np.stack([gx[ins], gz[ins]], axis=1)
        if not len(pts):
            pts = np.asarray(geom.representative_point().coords)
        return self.t.height_at(pts)

    def mesh(
        self, geom: shapely.Geometry, lift: float, uv: Callable[[np.ndarray], np.ndarray]
    ) -> MeshData | None:
        """`geom` `lift` over the ground, coming down to a street's edge (`plazas.Level`)."""
        if geom is None or geom.is_empty:
            return None
        if self.level is None or not self.level.strip.intersects(geom):
            return self._mesh(geom, lift, uv)
        near = geom.intersection(self.level.strip)
        parts = [self._mesh(shapely.segmentize(near, 1.0), lift, uv, self.level)]
        if not near.equals(geom):
            parts.append(self._mesh(geom.difference(self.level.strip), lift, uv))
        parts = [m for m in parts if m is not None]
        return merge(parts) if len(parts) > 1 else parts[0] if parts else None

    def _mesh(self, geom, lift: float, uv, level=None) -> MeshData | None:
        if geom.is_empty:
            return None
        x0, z0, x1, z1 = geom.bounds
        cand = np.flatnonzero(
            (self.lo[:, 0] <= x1) & (self.hi[:, 0] >= x0) & (self.lo[:, 1] <= z1)
            & (self.hi[:, 1] >= z0) & self.ok
        )  # fmt: skip
        if not len(cand):
            return None
        ring = np.concatenate([self.xz[cand], self.xz[cand][:, :1]], axis=1)
        tris = shapely.polygons(ring)
        shapely.prepare(geom)
        hit = shapely.intersects(geom, tris)
        whole = hit & shapely.contains_properly(geom, tris)
        part = hit & ~whole
        out_xz = [self.xz[cand[whole]]]
        out_src = [cand[whole]]
        if part.any():
            pieces = shapely.intersection(tris[part], geom)
            parts, idx = shapely.get_parts(pieces, return_index=True)
            poly = shapely.get_type_id(parts) == 3
            parts, idx = parts[poly], idx[poly]
            if len(parts):
                cdt = shapely.constrained_delaunay_triangles(parts)
                sub, j = shapely.get_parts(cdt, return_index=True)
                good = shapely.get_type_id(sub) == 3
                sub, j = sub[good], j[good]
                if len(sub):
                    c = shapely.get_coordinates(shapely.get_exterior_ring(sub)).reshape(-1, 4, 2)
                    out_xz.append(c[:, :3])
                    out_src.append(cand[part][idx[j]])
        xz = np.concatenate(out_xz)
        src = np.concatenate(out_src)
        if not len(xz):
            return None
        # barycentric weights in the source triangle
        rel = xz - self.xz[src][:, :1, :]
        w12 = np.einsum("tij,tkj->tki", self.inv[src], rel)  # (T, 3, 2)
        w = np.concatenate([1.0 - w12.sum(axis=2, keepdims=True), w12], axis=2)
        w = np.clip(w, -0.01, 1.01)
        vid = self.tri[src]  # (T, 3)
        h = np.einsum("tkj,tj->tk", w, self.t.heights[vid]) + lift
        nrm = np.einsum("tkj,tjd->tkd", w, self.t.normals[vid])
        pos = np.stack([xz[..., 0], h, xz[..., 1]], axis=2).reshape(-1, 3)
        nrm = nrm.reshape(-1, 3)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        key = np.round(xz.reshape(-1, 2) / 1e-4).astype(np.int64)
        _, first, inv = unique_rows(key, return_index=True, return_inverse=True)
        tri = inv.reshape(-1, 3)
        p = pos[first]
        d1, d2 = p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]]
        ny = d1[:, 2] * d2[:, 0] - d1[:, 0] * d2[:, 2]
        tri = tri[np.abs(ny) > 1e-8]
        ny = ny[np.abs(ny) > 1e-8]
        tri[ny < 0] = tri[ny < 0][:, [0, 2, 1]]
        if not len(tri):
            return None
        if level is not None:
            p[:, 1] -= level(p[:, [0, 2]])
        uvs = uv(p[:, [0, 2]])
        return MeshData(p, nrm[first], uvs, np.zeros_like(p), tri.reshape(-1))


def _flat(geom: shapely.Geometry, y: float, uv) -> MeshData | None:
    """A flat (constant-height) mesh of the polygon(s)."""
    parts = _polys(shapely.segmentize(geom, 6.0))
    if not parts:
        return None
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(np.array(parts, object)))
    tris = tris[shapely.get_type_id(tris) == 3]
    if not len(tris):
        return None
    c = shapely.get_coordinates(shapely.get_exterior_ring(tris)).reshape(-1, 4, 2)[:, :3]
    key = np.round(c.reshape(-1, 2) / 1e-4).astype(np.int64)
    _, first, inv = unique_rows(key, return_index=True, return_inverse=True)
    xz = c.reshape(-1, 2)[first]
    tri = inv.reshape(-1, 3)
    d1, d2 = xz[tri[:, 1]] - xz[tri[:, 0]], xz[tri[:, 2]] - xz[tri[:, 0]]
    ny = d1[:, 1] * d2[:, 0] - d1[:, 0] * d2[:, 1]
    tri[ny < 0] = tri[ny < 0][:, [0, 2, 1]]
    pos = np.stack([xz[:, 0], np.full(len(xz), y), xz[:, 1]], axis=1)
    n = np.tile([0.0, 1.0, 0.0], (len(xz), 1))
    return MeshData(pos, n, uv(xz), np.zeros_like(pos), tri.reshape(-1))


def _planar(tile: float, frame: lay.Frame | None = None):
    def uv(xz: np.ndarray) -> np.ndarray:
        if frame is None:
            return np.asarray(xz, float) / tile
        return frame.local(xz) / tile

    return uv


def _swatch(name: str):
    u, v = swatch_uv(name)

    def uv(xz: np.ndarray) -> np.ndarray:
        return np.tile([u, v], (len(xz), 1))

    return uv


# --------------------------------------------------------------------------------------------
# The planner
# --------------------------------------------------------------------------------------------


class _Planner:
    def __init__(self, ctx: PlaceContext, o: PlaceOptions) -> None:
        self.ctx, self.o = ctx, o
        section = ctx.plaza.section if ctx.plaza is not None else ctx.paved
        self.plaza = ctx.plaza or PlazaPlan()
        self.drape = Drape(ctx.terrain, None if section.is_empty else Level(section, o.lift_m))
        self.out = PlacesBuild()
        self.groups: dict[tuple, list[MeshData]] = {}
        self.taken: list[shapely.Geometry] = []
        self.props = PropSet(ctx.ground)
        self.keep = ctx.paved.buffer(0.3) if not ctx.paved.is_empty else ctx.paved
        self.road = ctx.paved.buffer(0.01) if not ctx.paved.is_empty else ctx.paved
        self.route = shapely.LineString(ctx.route_xz)
        self.lots: list[shapely.Geometry] = []  # asphalt lots built
        self.beds: list[shapely.Polygon] = []  # planted islands
        self.by_photo = ctx.aerial is not None  # the islands are where the photo shows them
        self.paving: list[shapely.Geometry] = []  # all that is paved of the plazas
        self.lot_stalls: list[tuple[int, int]] = []  # each lot's part of `out.stall_rects`
        self.boards: list[tuple[np.ndarray, str]] = []  # (4 corners, face of the plaza atlas)
        self.paint_at: list[tuple[shapely.Polygon, lay.Frame, str]] = []
        bl = [shapely.Polygon(r) for r in ctx.buildings if len(r) >= 3]
        self.blds = shapely.union_all([b.buffer(0) for b in bl]) if bl else shapely.Polygon()
        shapely.prepare(self.blds)
        through = [ln.area() for ln in self.plaza.lanes if ln.kind != "aisle"]
        self.through = shapely.union_all(through) if through else None

    # -- output -------------------------------------------------------------------------------

    def _cell(self, mesh: MeshData) -> tuple[int, int]:
        c = mesh.positions[:, [0, 2]].mean(axis=0)
        return (int(math.floor(c[0] / self.o.cell_m)), int(math.floor(c[1] / self.o.cell_m)))

    def emit(self, mesh: MeshData | None, material: str, group: str) -> None:
        if mesh is None or mesh.vertex_count == 0:
            return
        self.groups.setdefault((group, material, self._cell(mesh)), []).append(mesh)

    def free(self, geom: shapely.Geometry, tight: bool = False) -> shapely.Geometry:
        """`geom` off the roads and off what is built; `tight`: right up to the road's edge (a
        plaza's pavement)."""
        g, keep = geom, self.road if tight else self.keep
        if not keep.is_empty:
            g = g.difference(keep)
        if self.taken:
            g = g.difference(shapely.union_all(self.taken))
        return g

    def surface(self, geom, material: str, uv, group: str = "surface", lift: float = 0.0,
                take: bool = True) -> shapely.Geometry:  # fmt: skip
        g = self.free(geom) if take else geom.difference(self.keep)
        if g.is_empty:
            return g
        self.emit(self.drape.mesh(g, self.o.lift_m + lift, uv), material, group)
        if take:
            self.taken.append(geom)
        return g

    def lines(self, geom, clip: shapely.Geometry | None = None, lift: float = 0.0,
              material: str = "paint") -> None:  # fmt: skip
        if geom is None or geom.is_empty:
            return
        g = geom.intersection(clip) if clip is not None else geom
        g = g.difference(self.keep) if not self.keep.is_empty else g
        uv = lambda xz: np.full((len(xz), 2), 0.5)  # noqa: E731 - solid paint
        self.emit(self.drape.mesh(g, self.o.lift_m + self.o.line_lift_m + lift, uv), material,
                  "lines")  # fmt: skip

    def finish(self) -> PlacesBuild:
        names = {
            "surface": "places_", "lot": "1ROAD_places_", "lines": "places_lines_",
            "props": "places_props_", "hidden": "1WALL_places_", "water": "places_water_",
            "stones": "places_stones_", "quay": "places_quay_",
        }  # fmt: skip
        o = self.o
        lods = {"surface": o.lod_surface_m, "lot": o.lod_surface_m, "water": 0.0,
                "stones": BOULDERS_M, "quay": 2 * o.lod_surface_m,
                "lines": o.lod_lines_m, "props": o.lod_props_m}  # fmt: skip
        k = 0
        for (group, mat, _cell), meshes in sorted(self.groups.items()):
            m = merge(meshes) if len(meshes) > 1 else meshes[0]
            if group == "hidden":
                flags = dict(HIDDEN_WALL_FLAGS)
            elif group == "lines":
                flags = {**DECAL_FLAGS, "lod_out": lods[group]}
            else:
                flags = {"lod_out": lods[group]}
                if group in ("surface", "lot", "water"):
                    flags["cast_shadows"] = False
            if mat == "glass":
                flags |= {"is_transparent": True, "cast_shadows": False}
            prefix = names[group] + ("" if group in ("lot", "hidden") else f"{mat}_")
            self.out.meshes.append(PlaceMesh(f"{prefix}c{k:03d}", mat, m, flags))
            k += 1
        self.out.props = dict(self.props.count)
        self.out.taken = list(self.taken)
        return self.out

    def flush_props(self) -> None:
        for key, parts in self.props.parts.items():
            for m in parts:
                self.emit(m, key, "hidden" if key == "hidden" else "props")
            parts.clear()

    def logged(self, fn, a: OsmArea | None, *args) -> None:
        """Run one place's builder and note what it built or skipped (`PlacesBuild.log`)."""
        before = self.out.built + self.out.skipped
        fn(a, *args)
        after = self.out.built + self.out.skipped
        what = sorted((after - before).keys())
        self.out.log.append((a.id if a is not None else 0, a.kind if a else "playground", what))

    # -- places -------------------------------------------------------------------------------

    def near(self, geom: shapely.Geometry) -> bool:
        return self.route.distance(geom) <= self.o.max_distance_m

    def turf_kind(self, geom: shapely.Geometry, tags) -> str:
        s = tags.get("surface", "")
        if s in ("artificial_turf", "artificial_grass"):
            return "artturf"
        if s == "grass":
            return "turf"
        if s in ("dirt", "clay", "sand", "earth"):
            return "clay"
        fr = photo.fractions(self.ctx.aerial, geom)
        if fr is None:
            return "turf"
        if fr["turf"] > 0.5 and fr["veg"] < 0.25:
            self.out.built["photo:artificial_turf"] += 1
            return "artturf"
        if fr["dirt"] > 0.55 and fr["veg"] < 0.2:
            return "clay"
        return "turf"

    def clear_of_road(self, geom: shapely.Geometry, gap_m: float) -> bool:
        return self.ctx.paved.is_empty or geom.distance(self.ctx.paved) > gap_m

    def pitch(self, a: OsmArea, poly: shapely.Geometry) -> None:
        sports = [s.strip() for s in a.tags.get("sport", "").split(";") if s.strip()]
        sport = next((s for s in sports if s in FIELD_SPORTS + DIAMOND_SPORTS + COURT_SPORTS),
                     sports[0] if sports else "")  # fmt: skip
        f = lay.frame_of(poly)
        rectish = f.L * f.W > 0 and poly.area / (f.L * f.W) > 0.82
        if sport in COURT_SPORTS or a.tags.get("surface", "") in HARD_SURFACES:
            self.court(a, poly, f, sport, rectish)
            return
        mat = self.turf_kind(poly, a.tags)
        tile = TILE_M[MATERIALS[mat][1]]
        self.surface(poly, mat, _planar(tile, f))
        if sport in DIAMOND_SPORTS:
            self.diamond(a, poly, sport)
            return
        if sport in FIELD_SPORTS and rectish and f.L >= 30 and f.W >= 18:
            if sport in ("american_football", "canadian_football", "football"):
                ln, posts = lay.football_lines(f, None if sport == "football" else
                                               sport == "canadian_football")  # fmt: skip
                self.lines(ln, poly.buffer(0.2))
                for c, w, bar in posts:
                    self.props.goal_posts(c, f.v, w, bar)
            else:
                ln, goals = lay.soccer_lines(f)
                self.lines(ln, poly.buffer(0.2))
                for c, w, h in goals:
                    into = -np.sign((c - f.c) @ f.u) * f.u
                    self.props.soccer_goal(c, into, w, h)
            self.out.built[f"pitch:{sport}"] += 1
            return
        self.out.built[f"pitch:{sport or 'other'}"] += 1

    def court(self, a: OsmArea, poly, f: lay.Frame, sport: str, rectish: bool) -> None:
        colour = photo.court_colour(self.ctx.aerial, poly) or (
            "court_green" if sport == "tennis" else "court_grey"
        )
        s = a.tags.get("surface", "")
        if s in ("asphalt", "concrete", "paved") and colour == "court_grey":
            self.surface(poly, "asphalt", _planar(16.0))
        else:
            self.surface(poly, "atlas", _swatch(colour))
        if sport == "tennis" and rectish and f.L >= 23.0 and f.W >= 10.5:
            ln, nets, courts, n = lay.tennis_lines(f)
            inner = photo.court_colour(self.ctx.aerial, shapely.union_all(courts))
            if inner and inner != colour:
                for c in courts:
                    self.surface(c, "atlas", _swatch(inner), lift=0.004, take=False)
            self.lines(ln, poly.buffer(0.2), lift=0.01)
            for c, length, along in nets:
                self.props.tennis_net(c, along, length)
            ring = np.asarray(poly.exterior.coords)[:-1]
            if self.clear_of_road(poly, 1.5):
                self.props.fence(ring, 3.0, closed=True)
            self.out.built["pitch:tennis"] += 1
            self.out.built["tennis_courts"] += n
            return
        if sport == "basketball" and rectish and f.L >= 12.0 and f.W >= 8.0:
            ln, hoops, _ = lay.basketball_lines(f)
            self.lines(ln, poly.buffer(0.2), lift=0.01)
            for c, into in hoops:
                self.props.hoop(c, into)
            self.out.built["pitch:basketball"] += 1
            return
        self.out.built[f"pitch:{sport or 'hard'}"] += 1

    def diamond(self, a: OsmArea, poly, sport: str) -> None:
        hp = lay.home_plate(poly)
        if hp is None:
            hp = self.photo_home(poly)
        if hp is None:
            self.out.skipped["diamond:no_home_plate_corner"] += 1
            self.out.built[f"pitch:{sport}"] += 1
            return
        home, b, reach = hp
        base_m, skinned = photo.diamond_size(
            self.ctx.aerial, lambda a: lay.Diamond(home, b, a, PITCH_M[a])
        )
        if base_m is not None:  # the bases' dirt cutouts in the photo give the size
            self.out.built["photo:diamond_size"] += 1
        else:  # baseball: 90 ft unless the field is too small for it; softball: 60 ft
            big = sport == "baseball" and (reach >= 85.0 or reach < 50.0)
            base_m = 27.43 if big else 18.29
        if skinned is None:
            skinned = sport == "softball"
        pitch_m = PITCH_M[base_m] if base_m != 18.29 or sport != "softball" else 13.11
        d = lay.Diamond(home, b, base_m, pitch_m)
        lines, dirt, whites = lay.diamond_parts(d, skinned, max(reach, base_m + 5))
        clip = poly.buffer(3.0)
        self.surface(dirt.intersection(clip), "clay", _planar(TILE_M["dm_pl_clay"]),
                     lift=self.o.dirt_lift_m, take=False)  # fmt: skip
        self.lines(lines, poly.buffer(0.5), lift=self.o.dirt_lift_m)
        self.surface(whites, "atlas", _swatch("white"), lift=self.o.dirt_lift_m + 0.02,
                     take=False)  # fmt: skip
        radius = float(np.clip(0.3 * base_m, 6.0, 9.0))  # municipal backstops: 6 to 9 m
        stop = shapely.Point(home).buffer(radius + 1.0).difference(poly)
        if self.clear_of_road(stop, 2.0):
            self.props.backstop(home, b, radius)
        self.out.built[f"pitch:{sport}"] += 1
        self.out.built["diamond:" + ("skinned" if skinned else "grass")] += 1

    def photo_home(self, poly):
        """Home plate at the corner of a rectangular diamond polygon where the photo shows
        the most dirt (the home circle and the infield are near it), when clearly so."""
        if self.ctx.aerial is None:
            return None
        scores = []
        for corner, b in lay.corner_candidates(poly):
            fr = photo.fractions(self.ctx.aerial, shapely.Point(corner + b * 9.0).buffer(7.0), 0.4)
            scores.append((fr["dirt"] + fr["rubber"]) if fr else 0.0)
        k = int(np.argmax(scores))
        rest = sorted(scores)[-2] if len(scores) > 1 else 0.0
        if scores[k] < 0.2 or scores[k] < 2.0 * rest:
            return None
        corner, b = lay.corner_candidates(poly)[k]
        reach = float(np.max(np.linalg.norm(np.asarray(poly.exterior.coords) - corner, axis=1)))
        self.out.built["photo:home_plate"] += 1
        return corner, b, reach

    def track(self, a: OsmArea, poly) -> None:
        sport = a.tags.get("sport", "")
        f = lay.frame_of(poly)
        centreline = a.tags.get("area") != "yes" and not a.inners
        got = lay.track_layout(f, centreline)
        if got is None:
            self.out.skipped["track:not_an_oval"] += 1
            return
        band, inner, lines, lanes, standard = got
        fr = photo.fractions(self.ctx.aerial, band)
        mat = "rubber"
        if fr is not None:
            if fr["veg"] > 0.5:
                self.out.skipped["track:grass_in_photo"] += 1
                return
            if fr["dirt"] > fr["rubber"] and fr["rubber"] < 0.25:
                mat = "clay"
        elif sport not in TRACK_SPORTS:
            self.out.skipped["track:not_running"] += 1
            return
        if sport not in TRACK_SPORTS and fr is not None and fr["rubber"] < 0.3:
            self.dirt_oval(poly, centreline)  # horses, multi-use: no red rubber in the photo
            return
        self.surface(band, mat, _planar(TILE_M[MATERIALS[mat][1]]))
        if mat == "rubber":
            self.lines(lines, band.buffer(0.1))
        infield_mat = self.turf_kind(inner.buffer(-5.0) if inner.area > 400 else inner, {})
        self.surface(inner, infield_mat, _planar(TILE_M[MATERIALS[infield_mat][1]], f))
        self.out.built["track:" + ("400m" if standard else "oval")] += 1

    def dirt_oval(self, poly, centreline: bool) -> None:
        """A non-running oval (horse training, multi-use): a pale dirt band, DIRT_TRACK_M
        wide, where the photo shows bare ground; the infield is left to the terrain."""
        if centreline:
            band = shapely.LinearRing(poly.exterior.coords).buffer(DIRT_TRACK_M / 2)
        else:
            band = poly.difference(poly.buffer(-DIRT_TRACK_M))
        fr = photo.fractions(self.ctx.aerial, band)
        if fr is None or fr["pave"] + fr["dirt"] < 0.45:
            self.out.skipped["track:not_running"] += 1
            return
        self.surface(band, "dirt", _planar(TILE_M["dm_pl_dirt"]))
        self.out.built["track:dirt_oval"] += 1

    def photo_track(self, b: photo.Band) -> None:
        self.surface(b.band, "rubber", _planar(TILE_M["dm_pl_rubber"]))
        ln, lanes = lay.band_lanes(b.band, b.inner, b.width_m)
        if ln is not None:
            self.lines(ln)
        mat = self.turf_kind(b.inner.buffer(-3.0), {})
        self.surface(b.inner, mat, _planar(TILE_M[MATERIALS[mat][1]], lay.frame_of(b.inner)))
        c = np.asarray(b.inner.centroid.coords[0])
        lon, lat = self.ctx.projection.to_lonlat(c[0], -c[1])
        self.out.detected.append({"kind": "running_track", "lat": round(float(lat), 6),
                                  "lon": round(float(lon), 6), "width_m": round(b.width_m, 1),
                                  "lanes": lanes, "length_m": round(b.inner.exterior.length, 0),
                                  "field": mat})  # fmt: skip
        self.out.built["track:photo"] += 1

    def playground(self, a: OsmArea | None, poly) -> None:
        g = self.surface(poly, "atlas", _swatch("mulch"))
        if g.is_empty:
            return
        f = lay.frame_of(poly)
        room = poly.buffer(-1.0)
        if self.blds is not None and not self.blds.is_empty:
            room = room.difference(self.blds.buffer(1.0))
        placed = 0
        if f.L >= 9.0 and f.W >= 5.0:
            c = f.c - f.u * f.L * 0.18
            fp = shapely.Point(c).buffer(2.0).union(shapely.Point(c + f.u * 2.8).buffer(0.8))
            if room.contains(fp):
                self.props.play_structure(c, f.u)
                placed += 1
            c2 = f.c + f.u * f.L * 0.28
            if room.contains(shapely.Point(c2).buffer(1.6)):
                self.props.swings(c2, f.v if f.W >= 5 else f.u)
                placed += 1
        elif f.L >= 4.0 and room.contains(shapely.Point(f.c).buffer(1.6)):
            self.props.swings(f.c, f.u)
            placed += 1
        self.out.built["playground"] += 1
        if not placed:
            self.out.built["playground:surface_only"] += 1

    def parking(self, a: OsmArea, poly, aisles: list[np.ndarray]) -> None:
        fr = photo.fractions(self.ctx.aerial, poly)
        if fr is not None and fr["veg"] > 0.55 and fr["pave"] < 0.25:
            self.out.skipped["parking:green_in_photo"] += 1
            return
        s = a.tags.get("surface", "")
        mat = "gravel" if s in GRAVEL_SURFACES else "asphalt"
        drivable = a.id in self.ctx.reachable
        g = self.free(poly, tight=True)
        if g.is_empty:
            return
        tile = 16.0 if mat == "asphalt" else 2.0
        self.emit(self.drape.mesh(g, self.o.lift_m, _planar(tile)), mat,
                  "lot" if drivable else "surface")  # fmt: skip
        self.taken.append(poly)
        self.paving.append(g)
        if mat == "asphalt":
            mine = []
            shapely.prepare(poly)
            for ln in aisles:
                seg = shapely.LineString(ln).intersection(poly.buffer(1.0))
                for part in shapely.get_parts(seg):
                    if part.geom_type == "LineString" and part.length > 4.0:
                        mine.append(np.asarray(part.coords))
            off = self.blds if not self.blds.is_empty else None
            beds = self.planted(g)
            if beds:  # nor on a planted island
                grown = shapely.union_all(beds).buffer(-0.3)
                off = grown if off is None else shapely.union(off, grown)
            if self.through is not None:  # no stall on a drive-through lane or a driveway
                off = self.through if off is None else shapely.union(off, self.through)
            if not mine and poly.area >= ROWS_MIN_M2:
                # No aisle is mapped: straight rows as the photo shows them, else along the
                # lot's long side, and none on the roads that cross the lot.
                along = photo.aisle_direction(self.ctx.aerial, poly)
                mine = lay.lot_aisles(poly, along)
                if not mine and along is not None:  # no room that way
                    along, mine = None, lay.lot_aisles(poly)
                if mine:
                    self.out.built["parking:rows_by_photo" if along is not None
                                   else "parking:rows_by_shape"] += 1  # fmt: skip
            if mine and not self.keep.is_empty:
                road = self.keep.intersection(poly.envelope)
                off = road if off is None else shapely.union(off, road)
            if mine:
                first = len(self.out.stall_rects)
                ln, n = lay.parking_stalls(poly, mine, off, self.out.stall_rects)
                yellow = photo.line_colour(self.ctx.aerial, poly) == "yellow"
                self.out.built["parking:yellow_lines"] += yellow
                self.lines(ln, g.buffer(0.05), material="paint_yellow" if yellow else "paint")
                self.out.stalls += n
                seen = photo.stall_cars(self.ctx.aerial, poly, self.out.stall_rects[first:])
                self.out.stall_cars += seen if seen is not None else [None] * n
                self.lot_details(first)
                self.lot_stalls.append((first, len(self.out.stall_rects)))
            self.lots.append(poly)
        for hole in poly.interiors if poly.geom_type == "Polygon" else []:
            isl = shapely.Polygon(hole)
            if 6.0 <= isl.area <= 800.0:
                self.curb(np.asarray(hole.coords))
        self.out.built["parking"] += 1
        self.out.drivable_lots += int(drivable)

    def lot_details(self, first: int) -> None:
        """Row-end islands (curb and grass), light poles and cart corrals of the lot whose
        stalls start at `out.stall_rects[first]` (`geometry.lot_details`); never on a road.
        The stalls they take are stalls no more."""
        stalls = self.out.stall_rects[first:]
        mapped = [p for p, _ in self.plaza.points("corral")]
        own = [k for p in mapped for k, q in enumerate(stalls) if q.contains(shapely.Point(p))]
        plan = lots.plan_lot(stalls, islands=not self.by_photo, corrals=not own)
        if own:
            for row in lots.rows_of(stalls):
                for k in own:
                    if row.first <= k < row.first + row.n and k not in plan.gone:
                        mid = np.asarray(stalls[k].exterior.coords)[:4].mean(axis=0)
                        plan.corrals.append((mid, row.d, row.w, row.depth))
                        plan.gone.add(k)
        road = self.keep

        def clear(g: shapely.Geometry) -> bool:
            return road.is_empty or not road.intersects(g)

        for isl in plan.islands:
            if clear(isl):
                self.island(isl, "grass")
        for xz, along in plan.poles:
            at = shapely.Point(xz).buffer(0.7)
            if clear(at) and not self.blds.intersects(at):
                self.props.lot_light(xz, along)
        for mid, into, w, depth in plan.corrals:
            if clear(shapely.Point(mid).buffer(3.0)):
                self.props.cart_corral(mid, into, w, depth)
        keep = [i for i in range(len(stalls)) if i not in plan.gone]
        self.out.stall_rects[first:] = [stalls[i] for i in keep]
        cars = self.out.stall_cars[first:]
        self.out.stall_cars[first:] = [cars[i] for i in keep]
        self.out.stalls -= len(plan.gone)

    def island(self, g: shapely.Polygon, material: str) -> None:
        """A curbed island in the pavement."""
        self.curb(np.asarray(g.exterior.coords))
        inner = g.buffer(-0.12, join_style="mitre")
        uv = _planar(4.0) if material == "grass" else _swatch(material)
        self.surface(inner, "grass" if material == "grass" else "atlas", uv, lift=0.1, take=False)

    def planted(self, ground: shapely.Geometry) -> list[shapely.Polygon]:
        """The planted islands the photo shows in a piece of pavement, built: lawn, or mulch
        where they are brown. Clear of the streets."""
        out = []
        for g, green in photo.planted(self.ctx.aerial, ground):
            if (not self.blds.is_empty and self.blds.intersection(g).area > 0.2 * g.area
                    or self.through is not None
                    and self.through.intersection(g).area > 0.5 * g.area):  # fmt: skip
                continue
            for q in _polys(g.difference(self.keep)):
                if q.area >= photo.PLANTED_M2:
                    self.island(shapely.Polygon(q.exterior),
                                "grass" if green > photo.GREEN_SHARE else "mulch")  # fmt: skip
                    self.out.built["parking:planted"] += 1
                    out.append(q)
        self.beds += out
        return out

    def ground_group(self, g: shapely.Geometry) -> str:
        """The mesh group of a piece of a plaza's pavement: "lot" where a car can get to."""
        z = self.plaza.zone
        inside = not z.is_empty and z.intersection(g).area > 0.5 * g.area
        return "lot" if inside else "surface"

    def lot_lanes(self) -> None:
        """The mapped lanes of the plazas outside the lots' own polygons, paved like them."""
        for ln in self.plaza.lanes:
            if self.route.distance(ln.line) > self.o.max_distance_m:
                continue
            area = ln.area()
            if not self.blds.is_empty and ln.tags.get("covered") != "yes":
                area = area.difference(self.blds.buffer(0.2, quad_segs=1))
            fr = photo.fractions(self.ctx.aerial, area)
            if fr is not None and fr["veg"] > 0.6 and fr["pave"] < 0.2:
                self.out.skipped["lane:green_in_photo"] += 1
                continue
            g = shapely.union_all([p for p in _polys(self.free(area, tight=True)) if p.area > 0.5])
            if g.is_empty:
                continue
            mat = "gravel" if ln.tags.get("surface") in GRAVEL_SURFACES else "asphalt"
            tile = 16.0 if mat == "asphalt" else 2.0
            self.emit(self.drape.mesh(g, self.o.lift_m, _planar(tile)), mat, self.ground_group(g))
            self.taken.append(g)
            self.paving.append(g)
            self.lots.append(g)  # (the pavement the photo shows beside it joins it)
            self.out.built["parking:lanes"] += 1

    # -- plazas: paint, signs, drive-throughs (`geometry.plazas`) -------------------------------

    def board(self, c: np.ndarray, facing: np.ndarray, w: float, h: float, face: str) -> None:
        """A sign face `w` x `h` with its middle at 3D `c`, read by who it is `facing` (XZ)."""
        r = np.array([facing[1], 0.0, -facing[0]]) * (0.5 * w)  # the reader's right
        up = np.array([0.0, 0.5 * h, 0.0])
        c = np.asarray(c, float)
        self.boards.append((np.array([c - r - up, c + r - up, c + r + up, c - r + up]), face))

    def flush_boards(self) -> None:
        cells, height = text_cells(sorted({f for _, f in self.boards if f not in FACES}))
        self.out.texts = tuple(cells)

        def rect(face: str) -> np.ndarray | None:
            got = FACES.get(face) or cells.get(face)
            if got is None:
                return None
            x, y, w, h = got
            return np.array([(x + 1) / ATLAS_W, (y + 1) / height, (x + w - 1) / ATLAS_W,
                             (y + h - 1) / height])  # fmt: skip

        for pts, face in self.boards:
            uv = rect(face)
            if uv is not None:
                u0, v0, u1, v1 = uv
                self.emit(_quad4(pts, [[u0, v1], [u1, v1], [u1, v0], [u0, v0]]), "plaza", "props")
        for g, f, face in self.paint_at:
            u0, v0, u1, v1 = rect(face)

            def uv(xz: np.ndarray, f=f, r=(u0, v0, u1, v1)) -> np.ndarray:
                q = np.clip(f.local(xz) / np.array([f.L, f.W]) + 0.5, 0.0, 1.0)
                return np.stack([r[0] + q[:, 0] * (r[2] - r[0]), r[1] + q[:, 1] * (r[3] - r[1])], 1)

            self.emit(self.drape.mesh(g, self.o.lift_m + self.o.line_lift_m, uv), "plaza", "lines")

    def plaza_paint(self, places: Places) -> None:
        """Arrows, stop bars and crosswalks on the plazas' pavement; accessible stalls."""
        if not self.paving:
            return
        ground = shapely.union_all(self.paving)
        shapely.prepare(ground)
        white: list[shapely.Geometry] = []
        arrows = [a for ln in self.plaza.lanes for a in plazas.lane_arrows(ln)]
        for g in arrows:
            if ground.contains(g) and self.blds.distance(g) > 0.8:
                white.append(g)
                self.out.built["plaza:arrow"] += 1
        for s in self.plaza.stops:
            if ground.intersection(s.bar).area > 0.7 * s.bar.area:
                white.append(s.bar)
                self.out.built["plaza:stop_bar"] += 1
        for kind, xz, tags in self.plaza.things:
            if kind != "crossing" or len(xz) < 2 or not ground.intersects(shapely.LineString(xz)):
                continue
            how = tags.get("crossing:markings", "")
            if how in ("no", "surface") or tags.get("crossing") == "unmarked":
                continue
            line = shapely.LineString(xz).intersection(ground.buffer(0.3))
            parts = [p for p in shapely.get_parts(line) if p.length > 2.5
                     and p.geom_type == "LineString"]  # fmt: skip
            known = bool(how) or tags.get("crossing") in ("marked", "zebra", "uncontrolled")
            for p in parts:
                if not known and not photo.striped(self.ctx.aerial, p.buffer(1.3)):
                    continue
                bars = [b for b in plazas.crossing_bars(np.asarray(p.coords))
                        if ground.contains(b)]  # fmt: skip
                white += bars
                self.out.built["plaza:crosswalk"] += bool(bars)
        mapped = shapely.union_all(white) if white else shapely.Polygon()
        paint = photo.paint_seen(self.ctx.aerial, ground)
        seen = [b for b in paint.bars if mapped.distance(b) > 2.5]  # drawn by the map already
        self.out.built["plaza:bar_in_photo"] += len(seen)
        white += seen
        brick = [q for b in photo.brick_seen(self.ctx.aerial, ground)
                 for q in _polys(b.intersection(ground)) if q.area > 6.0]
        if brick:
            g = shapely.union_all(brick)
            self.emit(self.drape.mesh(g, self.o.lift_m + 0.015, _planar(2.0)), "brick", "lines")
            self.out.built["plaza:brick"] += len(brick)
        if white:
            self.lines(shapely.union_all(white), lift=0.004)
        yellow = paint.yellow + self.bumps()
        if yellow:
            self.out.built["plaza:yellow_bar"] += len(yellow)
            self.lines(shapely.union_all(yellow).intersection(ground), lift=0.002,
                       material="paint_yellow")  # fmt: skip
        self.accessible(paint.accessible)

    def bumps(self) -> list[shapely.Geometry]:
        """The mapped speed bumps on the lanes: painted across the lane."""
        out = []
        for p, _ in self.plaza.points("bump"):
            pt = shapely.Point(p)
            ln = min(self.plaza.lanes, key=lambda q: q.line.distance(pt), default=None)
            if ln is None or ln.line.distance(pt) > 1.5:
                continue
            s = ln.line.project(pt)
            a, b = (np.asarray(ln.line.interpolate(max(s + e, 0.0)).coords[0]) for e in (-1, 1))
            d = (b - a) / max(float(np.linalg.norm(b - a)), 1e-9)
            n = np.array([-d[1], d[0]]) * (0.5 * ln.width - 0.3)
            out.append(shapely.buffer(shapely.LineString([p - n, p + n]), 0.3, cap_style="flat"))
        return out

    def accessible(self, seen: Sequence[np.ndarray]) -> None:
        """The accessible stalls: the blue symbol on the ground, the sign at their head."""
        stalls = self.out.stall_rects
        fronts = [p for s in self.ctx.stores for p in s.fronts]
        mapped = [p for p, _ in self.plaza.points("accessible")]
        mapped += seen
        for k in plazas.accessible_stalls(stalls, mapped, fronts, self.lot_stalls):
            q = np.asarray(stalls[k].exterior.coords)[:4]
            d = q[1] - q[0]
            depth = float(np.linalg.norm(d))
            d = d / depth
            mid = 0.5 * (q[0] + q[3])
            f = lay.Frame(mid + d * 2.0, np.array([-d[1], d[0]]), -d, 1.4, 1.4)
            sym = shapely.Polygon(f.xz(np.array([[-0.7, -0.7], [0.7, -0.7], [0.7, 0.7],
                                                 [-0.7, 0.7]])))  # fmt: skip
            self.paint_at.append((sym, f, "accessible_paint"))
            head = mid + d * (depth + 0.12)
            if self.keep.is_empty or not self.keep.contains(shapely.Point(head)):
                y = self.props.post(head, 1.95, 0.05, "galv")
                self.board([head[0] - d[0] * 0.035, y + 1.62, head[1] - d[1] * 0.035], -d, 0.3,
                           0.45, "accessible")  # fmt: skip
                self.props.block(np.array([head[0], y + 1.62, head[1]]), (0.3, 0.45, 0.02), d,
                                 "alu")  # fmt: skip
            self.out.built["plaza:accessible_stall"] += 1

    def plaza_signs(self) -> None:
        """Pylon signs, price signs and what stands along the drive-throughs."""
        plan, stores = self.plaza, self.ctx.stores
        paved = shapely.union_all([self.keep, plan.section, *self.paving,
                                   *(ln.area() for ln in plan.lanes)])  # fmt: skip
        solid = shapely.union(paved, self.blds.buffer(1.0))
        shapely.prepare(solid)
        placed: list[shapely.Geometry] = []

        posts = shapely.multipoints(self.ctx.posts) if self.ctx.posts is not None and len(
            self.ctx.posts) else shapely.Point()  # fmt: skip

        def clear(g: shapely.Geometry) -> bool:
            if solid.intersects(g) or any(g.distance(o) < 4.0 for o in placed):
                return False
            return posts.is_empty or g.distance(posts) > 2.0

        doors = [*zip(plan.doors, plan.door_rank, strict=True),
                 *zip(plan.road_doors, plan.road_rank, strict=True)]  # fmt: skip
        doors = [(e, r) for e, r in doors if r >= 2]  # from a street, not between two lots
        shops = [(p, n, s.polygon.area / len(s.shops)) for s in stores for p, n, _ in s.shops if n]
        grounds, rest = [], self.plaza.zone
        for kind, xz, tags in plan.things:
            if kind == "plaza" and len(xz) >= 4:
                g = shapely.make_valid(shapely.Polygon(xz))
                grounds.append((g, tags.get("name", "")))
                rest = rest.difference(g.buffer(5.0))
        grounds += [(g.buffer(12.0), "") for g in _polys(rest) if g.area > 1500.0]
        signs = plazas.pylons(grounds, doors, shops, clear)
        for p in signs:
            placed.append(shapely.Point(p.xz).buffer(2.0))
            self.pylon(p)
            self.out.built["plaza:pylon"] += 1
        for p in plazas.price_signs(plan.fuel, doors, clear):
            placed.append(shapely.Point(p.xz).buffer(2.0))
            self.pylon(p)
            self.out.built["plaza:price_sign"] += 1
        self.out.no_trees += [*placed, *(ln.area() for ln in plan.lanes)]
        blds = [s.polygon for s in stores if not s.canopy]
        for ln in plazas.joined_drive_throughs(plan.lanes):
            got = plazas.drive_through(ln, blds)
            if got is not None and self.route.distance(ln.line) <= self.o.max_distance_m:
                self.drive_through(got)

    def pylon(self, p) -> None:
        """A sign on two posts over a masonry foot, the same on both faces."""
        w, h = p.size
        n = np.array([-p.along[1], p.along[0]])  # across the sign
        # The faces look up and down the street: the board stands square to it.
        x, y, z = p.xz[0], self.props._y(p.xz), p.xz[1]
        self.props.block(np.array([x, y + 0.35, z]), (w + 0.3, 0.9, 0.9), p.along, "concrete")
        for s in (-1.0, 1.0):
            at = p.xz + n * s * (0.5 * w - 0.15)
            self.props.beam(np.array([at[0], y + 0.6, at[1]]), np.array([at[0], y + h, at[1]]),
                            0.24, "dark")  # fmt: skip
        self.props.hidden(np.array([x, y + 1.2, z]), (w + 0.3, 2.6, 0.9), p.along)
        rows: list[tuple[str, ...]] = [("=" + p.title,)] if p.title else []
        if len(p.names) > 5:
            rows += [p.names[k : k + 2] for k in range(0, len(p.names), 2)]
        else:
            rows += [(n_,) for n_ in p.names]
        top, inner = y + h - 0.12, w - 0.36
        heights = [min(inner / (4.0 if len(r) == 1 else 8.0), 0.7) for r in rows]
        body = sum(heights) + 0.08 * (len(rows) + 1)
        self.props.block(np.array([x, top - 0.5 * body, z]), (inner, body, 0.3), p.along, "dark")
        for f in (p.along, -p.along):
            r = np.array([f[1], -f[0]])
            yy = top - 0.08
            for row, hh in zip(rows, heights, strict=True):
                cell = inner / len(row)
                for k, name in enumerate(row):
                    at = p.xz + r * ((k + 0.5) * cell - 0.5 * inner) + f * 0.17
                    self.board([at[0], yy - 0.5 * hh, at[1]], f, min(cell - 0.08, 4.0 * hh), hh,
                               name)  # fmt: skip
                yy -= hh + 0.08

    def drive_through(self, d) -> None:
        """The pick-up window, the menu board with its post, the clearance bar."""
        wall, out = d.window
        y = self.props._y(wall + out * 0.5)
        at = wall + out * 0.12
        self.props.block(np.array([at[0], y + 1.55, at[1]]), (1.7, 1.3, 0.3), out, "alu")
        at = wall + out * 0.28
        self.props.block(np.array([at[0], y + 1.6, at[1]]), (1.4, 0.95, 0.03), out, "glass")
        at = wall + out * 0.35
        self.props.block(np.array([at[0], y + 2.4, at[1]]), (2.2, 0.12, 0.8), out, "dark")
        self.out.built["drive_through"] += 1
        solid = shapely.union(self.keep, self.blds)

        def beside(p: np.ndarray, going: np.ndarray, more: float) -> np.ndarray:
            return p + np.array([-going[1], going[0]]) * d.side * (0.5 * d.width + more)

        if d.menu is not None:
            p, going = d.menu
            to_lane = -np.array([-going[1], going[0]]) * d.side
            # turned towards the car that drives up; along the lane where that is too tight
            for more, turn in ((0.9, 0.6), (0.5, 0.0)):
                at = beside(p, going, more)
                face = to_lane * math.sqrt(1.0 - turn * turn) - going * turn
                r = np.array([-face[1], face[0]]) * 1.05
                if not solid.intersects(shapely.LineString([at - r, at + r]).buffer(0.15)):
                    break
            else:
                at = None
            if at is not None:
                y = self.props._y(at)
                self.props.block(np.array([at[0], y + 0.35, at[1]]), (0.5, 0.8, 0.3), face, "dark")
                self.props.block(np.array([at[0], y + 1.45, at[1]]), (2.1, 1.6, 0.18), face,
                                 "dark")  # fmt: skip
                c = at + face * 0.1
                self.board([c[0], y + 1.45, c[1]], face, 2.0, 1.5, "menu")
                self.props.hidden(np.array([at[0], y + 1.0, at[1]]), (2.1, 2.0, 0.3), face)
                self.out.built["drive_through:menu"] += 1
        if d.bar is not None:
            p, going = d.bar
            at = beside(p, going, 0.5)
            if not solid.intersects(shapely.Point(at).buffer(0.4)):
                y = self.props.post(at, 3.3, 0.14, "yellow")
                tip = p - (at - p) * 0.6
                self.props.beam(np.array([at[0], y + 3.2, at[1]]),
                                np.array([tip[0], y + 3.2, tip[1]]), 0.1, "yellow")  # fmt: skip
                mid = 0.5 * (at + tip)
                self.props.block(np.array([mid[0], y + 2.85, mid[1]]), (2.6, 0.22, 0.05), going,
                                 "yellow")  # fmt: skip
                c = mid - going * 0.03
                self.board([c[0], y + 2.85, c[1]], -going, 2.6, 0.22, "clearance")
                self.props.hidden(np.array([at[0], y + 1.0, at[1]]), (0.3, 2.2, 0.3), going)
                self.out.built["drive_through:clearance"] += 1

    def plaza_ground(self) -> None:
        """The pavement the photo shows around the built lots but the map has no polygon for
        (the lanes between the lots of a plaza, the strips along its stores, unmapped rows):
        asphalt like the lots, so no flat photo with cars baked into it lies between them.
        Only pavement that touches a built lot, within `PLAZA_REACH_M` of one and between
        the plaza's lots and buildings (`PLAZA_GAP_M`); never on a road, a building or
        another place. Visual only."""
        if self.ctx.aerial is None or not self.lots:
            return
        built = shapely.union_all(self.lots)
        # Between the lots and the buildings beside them only (gaps up to 2 x PLAZA_GAP_M),
        # and a narrow rim: a street along the plaza that this map does not build keeps
        # its photo, with its lane lines.
        inside = built
        if not self.blds.is_empty:
            inside = shapely.union(built, self.blds.intersection(built.buffer(PLAZA_REACH_M)))
        zone = inside.buffer(PLAZA_GAP_M, quad_segs=2).buffer(-(PLAZA_GAP_M - PLAZA_RIM_M),
                                                              quad_segs=2)  # fmt: skip
        zone = zone.intersection(built.buffer(PLAZA_REACH_M, quad_segs=2))
        if not self.blds.is_empty:
            zone = zone.difference(self.blds.buffer(0.3, quad_segs=1))
        zone = self.free(zone, tight=True)
        reach = built.buffer(1.5, quad_segs=2)
        shapely.prepare(reach)
        n = 0
        for part in _polys(zone):
            if part.area < 30.0:
                continue
            p = photo.patch(self.ctx.aerial, part, 0.0, 0.8)
            if p is None:
                continue
            mask = photo.classes(p.px)["pave"]
            mask = photo.ndimage.binary_closing(mask, iterations=3)  # cars, lines, shadows
            mask = photo.ndimage.binary_opening(mask, iterations=1) & p.inside(part)
            found = photo.band_mask_polygon(mask, p.x0, p.z0, p.res)
            # out to the lot's own edge: no slivers of photo between the pixels and the lot
            found = found.buffer(0.7, quad_segs=1).intersection(part)
            for g in _polys(found):
                if g.area < 40.0 or not reach.intersects(g):
                    continue
                self.emit(self.drape.mesh(g, self.o.lift_m, _planar(16.0)), "asphalt",
                          self.ground_group(g))  # fmt: skip
                self.taken.append(g)
                self.paving.append(g)
                for hole in g.interiors:  # a bed in the photo stands in a curb too
                    bed = shapely.Polygon(hole)
                    if photo.PLANTED_M2 <= bed.area <= 800.0:
                        self.planted(bed.buffer(0.7))
                n += 1
                # The cars the photo shows there stand there (a place each, no lines: the
                # map has no stalls for them).
                room = g.buffer(-1.0)
                for c, d in photo.cars_seen(self.ctx.aerial, g):
                    a, t = c - d * 2.5, np.array([-d[1], d[0]]) * 1.2
                    spot = shapely.Polygon([a - t, a - t + d * 5.0, a + t + d * 5.0, a + t])
                    if room.contains(spot):
                        self.out.stall_rects.append(spot)
                        self.out.stall_cars.append(True)
                        self.out.built["parking:cars_in_photo"] += 1
        if n:
            self.out.built["parking:photo_pavement"] += n
        self.fill_gaps(zone)

    def fill_gaps(self, near: shapely.Geometry) -> None:
        """Scraps of photo left between the pieces of a plaza's pavement are pavement too, if
        they are not planted."""
        solid = shapely.union_all([*self.taken, self.road])
        if not self.blds.is_empty:
            solid = shapely.union(solid, self.blds)
        paved = shapely.union_all(self.paving) if self.paving else shapely.Polygon()
        closed = solid
        for r in (GAP_FILL_M, -GAP_FILL_M):
            closed = closed.buffer(r, join_style="mitre")
        holes = [shapely.Polygon(r) for p in _polys(solid) for r in p.interiors]
        closed = shapely.union_all([closed, *(h for h in holes if h.area < GAP_FILL_M2)])
        gaps = self.free(closed.difference(solid).intersection(near.buffer(8.0)), tight=True)
        beds = shapely.union_all(self.beds) if self.beds else shapely.Polygon()
        found = []
        for g in _polys(gaps):
            if g.area < 0.05 or g.area > GAP_FILL_M2 or paved.distance(g) > 0.3:
                continue
            if g.area > 6.0:
                green = photo.green_share(self.ctx.aerial, g)
                if green is None or green > 0.4 or beds.intersection(g).area > 0.3 * g.area:
                    continue
            found.append(g.buffer(0.01, join_style="mitre"))
        if found:
            for g in _polys(shapely.union_all(found)):
                self.emit(self.drape.mesh(g, self.o.lift_m, _planar(16.0)), "asphalt",
                          self.ground_group(g))  # fmt: skip
                self.taken.append(g)
                self.paving.append(g)
            self.out.built["parking:gaps"] += len(found)

    def curb(self, ring: np.ndarray) -> None:
        p = np.asarray(ring, float)
        for a, b in zip(p[:-1], p[1:], strict=True):
            ln = float(np.linalg.norm(b - a))
            if ln < 0.3:
                continue
            m = (a + b) / 2
            y = float(np.nanmean(self.ctx.ground(np.array([a, b]))))
            self.props.block(np.array([m[0], y + 0.02, m[1]]), (0.15, 0.3, ln + 0.15),
                             (b - a) / ln, "concrete")  # fmt: skip
        self.props.count["curb_island"] = self.props.count.get("curb_island", 0) + 1

    def water(self, a: OsmArea, poly) -> None:
        if poly.area < 30.0:
            return
        fr = photo.fractions(self.ctx.aerial, poly.buffer(-1.0) if poly.area > 100 else poly)
        if fr is not None and fr["water"] < 0.12:
            self.out.skipped["water:dry_in_photo"] += 1
            return
        inner = poly.buffer(-2.0) if poly.area > 200 else poly
        h = self.drape.heights(inner if not inner.is_empty else poly)
        h = h[np.isfinite(h)]
        if len(h) < 3:
            self.out.skipped["water:no_terrain"] += 1
            return
        level = float(np.percentile(h, 25)) + 0.08
        surf = poly.buffer(1.0)
        if not self.keep.is_empty:
            surf = surf.difference(self.keep)
        if self.taken:
            surf = surf.difference(shapely.union_all(self.taken))
        self.emit(_flat(surf, level, _planar(TILE_M["dm_pl_water"])), "water", "water")
        shore = poly.exterior.buffer(0.9).union(
            poly.difference(poly.buffer(-0.9)) if poly.area > 50 else shapely.Polygon()
        )
        if max(np.ptp(np.reshape(poly.bounds, (2, 2)), axis=0)) > REACH_M:
            shore = shore.intersection(self.route.buffer(REACH_M - 3.0))  # not where it was cut
        self.surface(shore, "atlas", _swatch("shore"), take=False)
        self.taken.append(poly)
        self.out.built["water"] += 1

    def water_plan(self, plan) -> None:
        """The water, its shores and harbour walls (`water.WaterPlan`, `shores`)."""
        if plan.ground is None:
            return
        g = plan.ground
        for kind, m in shores.water_surface(g, TILE_M["dm_pl_lake"], TILE_M["dm_pl_water"]):
            self.emit(m, "lake" if kind in shores.OPEN else "mouth" if kind == "mouth" else "water",
                      "water")  # fmt: skip
        near = self.o.lod_surface_m
        at = self.ctx.terrain.height_at
        for kind, material, land, wet, reach in (
            ("bank", "shore", 0.7, 0.9, near), ("sand", "sand", 14.0, 4.0, 2 * near),
            ("rock", "rock", 2.8, 1.3, 2 * near),
        ):  # fmt: skip
            strip = shores.shore_strip(g.shore, kind, plan, land, wet, reach)
            if kind == "sand":
                mapped = [s.intersection(self.route.buffer(reach)).difference(plan.polygon)
                          for t, s in plan.shores if s.geom_type.endswith("Polygon")
                          and t.get("natural") in ("beach", "sand", "shingle")]  # fmt: skip
                strip = shapely.union_all([strip, *mapped])
            if strip.is_empty:
                continue
            if material == "shore":
                self.surface(strip, "atlas", _swatch("shore"), take=False)
            else:
                self.surface(strip, material, _planar(TILE_M["dm_pl_" + material]), take=False)
        for m in shores.boulders(g, at, BOULDERS_M):
            self.emit(m, "rock", "stones")
        if len(g.shore):
            self.emit(shores.wall_mesh(g.shore, g.wall_top, 2 * near, swatch_uv("concrete"),
                                       g.dry), "atlas", "quay")  # fmt: skip
        self.taken.append(plan.near)
        for b in plan.bodies:
            self.out.built["water:" + b.kind] += 1
        for why, n in plan.skipped.items():
            self.out.skipped["water:" + why] += n
        for k, n in zip(*np.unique(g.shore.kind, return_counts=True), strict=True):
            self.out.built[f"shore:{shores.KINDS[k]}"] += int(n)

    def _stop_spot(self, xz: np.ndarray):
        """Where a stop's sign goes: (road point, tangent, outward normal, edge distance, sign
        position), or why there is none. The stop's node may sit on a junction's asphalt, so
        spots a few metres along the road are tried too."""
        surf = self.ctx.surface
        near = surf.roads_near(xz)
        if not near:
            return "no_road"
        t0 = surf.road_tan[near[0]]
        why = "no_edge"
        for shift in (0.0, 4.0, -4.0, 8.0, -8.0, 12.0, -12.0):
            near = surf.roads_near(xz + t0 * shift)
            rp, t = surf.road_pts[near[0]], surf.road_tan[near[0]]
            n = np.array([-t[1], t[0]])
            off = float((xz + t0 * shift - rp) @ n)
            if abs(off) < 0.5:  # a node on the road's own way: the driving side
                off = -1.0  # right of the road's direction (right-hand traffic)
            n = n * np.sign(off)
            ds = np.arange(0.0, 40.0, 0.25)
            out_k = np.flatnonzero(~surf.inside(rp[None, :] + ds[:, None] * n[None, :]))
            if not len(out_k):
                continue
            edge = float(ds[out_k[0]])
            sign = rp + n * (edge + SIGN_BEHIND_M)
            why = "no_room"
            if float(surf.distance(sign)[0]) < 0.5 or self.blds.contains(shapely.Point(sign)):
                continue
            return rp, t, n, edge, sign
        return why

    def bus_stops(self, places: Places) -> None:
        surf = self.ctx.surface
        stops = [p for p in places.points if p.tags.get("highway") == "bus_stop"
                 or p.tags.get("public_transport") == "platform"]  # fmt: skip
        if surf is None or not len(getattr(surf, "road_pts", ())):
            if stops:
                self.out.skipped["bus_stop:no_road"] += len(stops)
            return
        walk_pts = (np.concatenate([np.asarray(shapely.get_coordinates(shapely.segmentize(
            shapely.LineString(w), 1.0))) for w in self.ctx.walks if len(w) >= 2])
            if self.ctx.walks else np.zeros((0, 2)))  # fmt: skip
        walk_tree = cKDTree(walk_pts) if len(walk_pts) else None
        seen: list[np.ndarray] = []
        for st in stops:
            xz = _xz(self.ctx.projection, np.array([[st.lon, st.lat]]))[0]
            if any(np.linalg.norm(xz - q) < 6.0 for q in seen):
                continue  # the stop and its platform node
            if float(surf.distance(xz)[0]) > STOP_REACH_M:
                self.out.skipped["bus_stop:far_from_built_road"] += 1
                continue
            spot = self._stop_spot(xz)
            if isinstance(spot, str):
                self.out.skipped["bus_stop:" + spot] += 1
                continue
            rp, t, n, edge, sign = spot
            seen.append(xz)
            self.props.bus_sign(sign, t, n)
            shelter = st.tags.get("shelter") == "yes"
            bench = st.tags.get("bench") == "yes"
            placed_shelter = False
            if shelter:
                back = SHELTER_BEHIND_M
                if walk_tree is not None:
                    d, i = walk_tree.query(rp + n * (edge + 2.0))
                    if d < 4.0:
                        back = max(back, float((walk_pts[i] - rp) @ n) - edge + 0.75 + 1.1)
                for extra in np.arange(0.0, 3.01, 0.5):
                    c = rp + n * (edge + back + extra) + t * 2.5
                    fp = shapely.Polygon([c + t * sa * 1.9 + n * so * 0.9 for sa, so in
                                          ((-1, -1), (1, -1), (1, 1), (-1, 1))])  # fmt: skip
                    if (float(surf.distance(np.asarray(fp.exterior.coords)).min()) > 0.6
                            and not self.blds.intersects(fp)):  # fmt: skip
                        self.props.shelter(c, t, n, bench)
                        placed_shelter = True
                        break
                if not placed_shelter:
                    self.out.skipped["bus_shelter:no_room"] += 1
            if bench and not placed_shelter:
                c = sign - t * 2.0 + n * 0.6
                if float(surf.distance(c)[0]) > 0.6 and not self.blds.contains(shapely.Point(c)):
                    self.props.bench(c, t, n)
            self.out.built["bus_stop"] += 1


def photo_jobs(
    places: Places, ctx: PlaceContext, options: PlaceOptions | None = None
) -> list[tuple[np.ndarray, float]]:
    """The photos `plan_places` will look at, to download them side by side beforehand:
    (XZ points, metres per pixel) for `AerialGround.prefetch_within`."""
    o = options or PlaceOptions()
    route = shapely.LineString(ctx.route_xz)
    used = {"pitch": o.pitches, "track": o.tracks, "parking": o.parking, "water": o.water}
    out = []
    for a, p in _near_areas(places, ctx.projection, route, o.max_distance_m):
        if not used.get(a.kind):
            continue
        x0, z0, x1, z1 = p.bounds
        looks = [(0.0, 0.8)]
        if a.kind == "parking":  # the rows' direction (the lot's middle), the ground around
            looks = [(0.0, 0.8), (PLAZA_REACH_M, 0.8), (-0.25 * min(x1 - x0, z1 - z0), 0.25)]
        if a.kind == "pitch":  # the pitch, a running track around it, the bases of a diamond
            looks = [(0.0, 0.4), (30.0, 0.4)]
            if any(s in a.tags.get("sport", "") for s in DIAMOND_SPORTS):
                looks.append((0.0, 0.2))
        for pad, res in looks:
            size = max(x1 - x0, z1 - z0) + 2 * pad
            t = np.linspace(-0.5, 0.5, max(2, math.ceil(size / 200.0) + 1)) * size
            gx, gz = np.meshgrid((x0 + x1) / 2 + t, (z0 + z1) / 2 + t)
            at = np.stack([gx.ravel(), gz.ravel()], axis=1)
            out.append((at, max(res, size / 1024)))  # as in place_photo.patch
            if a.kind == "parking" and not pad:  # its paint and islands, in windows of 90 m
                out.append((at, 0.2))
    return out


def plan_places(
    places: Places, ctx: PlaceContext, options: PlaceOptions | None = None
) -> PlacesBuild:
    """The meshes of every recognized place near the route (module notes)."""
    o = options or PlaceOptions()
    t0 = time.perf_counter()
    pl = _Planner(ctx, o)
    areas = _near_areas(places, ctx.projection, pl.route, o.max_distance_m)
    by_kind: dict[str, list] = {}
    for a, p in areas:
        by_kind.setdefault(a.kind, []).append((a, p))
    tracks = by_kind.get("track", []) if o.tracks else []
    pitches = by_kind.get("pitch", []) if o.pitches else []
    # Photo-found tracks around pitches that no mapped track holds.
    bands: list[photo.Band] = []
    if o.photo_tracks and ctx.aerial is not None:
        for a, p in pitches:
            sport = a.tags.get("sport", "")
            if not any(s in sport for s in FIELD_SPORTS + DIAMOND_SPORTS):
                continue
            c = p.centroid
            if any(tp.buffer(5.0).contains(c) for _, tp in tracks):
                continue
            if any(b.inner.buffer(5.0).contains(c) for b in bands):
                continue
            got = photo.detect_band(ctx.aerial, p)
            if got is not None and pl.keep.intersection(got.band).area < 0.05 * got.band.area:
                bands.append(got)
    for a, p in sorted(pitches, key=lambda ap: ap[1].area):
        pl.logged(pl.pitch, a, p)
    for a, p in tracks:
        pl.logged(pl.track, a, p)
    for b in bands:
        pl.photo_track(b)
    if o.playgrounds:
        for a, p in by_kind.get("playground", []):
            pl.logged(pl.playground, a, p)
        for pt in places.points:
            if pt.tags.get("leisure") == "playground":
                xz = _xz(ctx.projection, np.array([[pt.lon, pt.lat]]))[0]
                circle = shapely.Point(xz).buffer(7.0)
                if pl.near(circle) and not any(t.contains(circle.centroid) for t in pl.taken):
                    pl.playground(None, circle)
    if o.parking:
        aisles = [_xz(ctx.projection, w.lonlat) for w in places.aisles]
        for a, p in by_kind.get("parking", []):
            pl.logged(pl.parking, a, p, aisles)
        pl.lot_lanes()
        pl.plaza_ground()
        pl.plaza_paint(places)
        pl.plaza_signs()
    if o.water and ctx.water is not None:
        pl.water_plan(ctx.water)
    elif o.water:
        for a, p in by_kind.get("water", []):
            pl.logged(pl.water, a, p)
    if o.bus_stops:
        pl.bus_stops(places)
    pl.flush_props()
    pl.flush_boards()
    out = pl.finish()
    out.seconds = time.perf_counter() - t0
    return out


# --------------------------------------------------------------------------------------------
# KN5
# --------------------------------------------------------------------------------------------


def _props(ambient: float, diffuse: float, spec: float, exp: float, alpha_ref: float) -> list:
    return [
        MaterialProperty("ksAmbient", a=ambient),
        MaterialProperty("ksDiffuse", a=diffuse),
        MaterialProperty("ksSpecular", a=spec),
        MaterialProperty("ksSpecularEXP", a=exp),
        MaterialProperty("ksEmissive", c=(0.0, 0.0, 0.0)),
        MaterialProperty("ksAlphaRef", a=alpha_ref),
    ]


def _material(scene: Scene, key: str, ext: str, texts: Sequence[str] = ()) -> int:
    name, stem, style = MATERIALS[key]
    for i, mat in enumerate(scene.materials):
        if mat.name == name:
            return i
    tex = f"{stem}{ext}"
    if style == "build":
        return scene.material(name, tex)
    if tex not in scene.textures:
        scene.textures[tex] = (plaza_texture(texts, tex) if style == "texts"
                               else place_texture(tex))  # fmt: skip
    if style == "plain":
        mat = ks_per_pixel(name, tex)
    elif style in ("bright", "texts"):
        mat = ks_per_pixel(name, tex, bright=True)
    elif style == "water":
        mat = ks_per_pixel(name, tex)
        mat.properties = _props(0.35, 0.35, 0.6, 60.0, 0.0)
    elif style == "alpha":
        mat = Material(
            name=name,
            shader="ksPerPixel",
            alpha_tested=True,
            depth_mode=DepthMode.NORMAL,
            properties=_props(0.45, 0.5, 0.1, 10.0, 0.5),
            textures=[TextureMapping("txDiffuse", 0, tex)],
        )
    else:  # glass: a tinted, mostly clear texture, alpha-blended
        mat = Material(
            name=name,
            shader="ksPerPixel",
            blend_mode=BlendMode.ALPHA_BLEND,
            depth_mode=DepthMode.READ_ONLY,
            properties=_props(0.5, 0.3, 0.5, 40.0, 0.0),
            textures=[TextureMapping("txDiffuse", 0, tex)],
        )
    scene.materials.append(mat)
    return len(scene.materials) - 1


def add_places(scene: Scene, build: PlacesBuild, ext: str,
               add: Callable[[MeshData, str, int, str], None]) -> None:  # fmt: skip
    """Add the places' meshes to `scene`; `add(mesh, name, material, key, **flags)` is the
    build's split-and-count helper."""
    for pm in build.meshes:
        mesh = pm.mesh
        key = "scenery_collision" if pm.name.startswith("1WALL") else "places"
        add(mesh, pm.name, _material(scene, pm.material, ext, build.texts), key, **pm.flags)
