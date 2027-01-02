"""The road network around the route: side roads, junction mouths, roundabouts, cul-de-sacs.

The route itself stays the lattice ribbon of `geometry.road`. Everything else on the network is
built from **polygons** in the AC XZ plane, so overlaps, junction corners and islands are plain
boolean geometry, and meshed on one **height field**, so every piece meets its neighbours:

- **Side roads** (`SideRoad`): every public OSM road within `NetworkOptions.radius_m` of the
  route (not driveways, parking aisles or farm tracks), cut at that radius. Chains of OSM
  segments between junctions are smoothed like the route (fillets, then the Whittaker smoother
  within 1 m of OSM) and get their own height profile from the lidar DTM (`road_profile`, like
  the route), pinned to the road they leave: inside the route's asphalt, inside a roundabout or
  inside a side road built before them (side roads are profiled outward from the route), with
  the pin spread out over `PIN_TAPER_M`. Widths: OSM width, else lanes x lane width, else the
  Ontario class default (`ONTARIO_WIDTH_M`). Rural roads get gravel shoulders; unpaved roads
  are gravel. Markings: double yellow centre line on paved two-way roads with two lanes (on
  minor classes only where `lanes` says so), white edge lines on paved rural arterials and
  collectors, yellow left / white right edge lines on one-way ones.
- **Junctions**: at every node where side roads meet the route or each other, the corners are
  rounded with the class corner radius (`CORNER_RADIUS_M`): morphological closing of the union
  of the roads there (`buffer(R).buffer(-R)` fills each concave corner with an arc of radius R
  tangent to both edges). The route's gravel shoulder and edge line are removed where a mouth
  or island takes their place (`RouteMasks`); its centre line is broken across the junction
  where the route is not the through road. Junction control comes from
  `street_items.approach_stops` (OSM `highway=stop|give_way|traffic_signals` nodes win):
  stop bars on stop-controlled approaches, and `sign:stop` items beside them.
- **Height field** (`HeightField`): on the route's asphalt the route's own height; within
  `ROUTE_BLEND_M` of its edge a smooth blend to the other roads; elsewhere an inverse-distance
  blend of the side roads and roundabout planes nearby. Meshes sample it at every vertex, so a
  mouth meets the route edge exactly whatever the route's grade.
- **Meshing** (`triangulate`): each polygon is cut by a global `cell_m` grid and every piece
  is triangulated with a constrained Delaunay triangulation, so pieces sharing an edge (paved
  area, shoulders, islands) have the same vertices on it; boundaries are densified to 1.5 m.
- **Terrain, walls, trees**: `RoadNetwork.terrain_extra` gives the terrain its holes, edge points
  (the outer boundary vertices of every network mesh, with their heights) and batter stations;
  `RoadNetwork.corridor` (paved area + `verge_m`) joins the hidden-wall corridor, so side roads
  are drivable up to where they end and a wall closes their far end; islands get their own
  hidden walls.

Roundabouts (`geometry.roundabouts`) and driveways plug into the same polygons and height field.
Ontario values: docs in the scratchpad research (network.md, roundabouts.md) and the TAC
Geometric Design Guide; each constant says where it comes from.
"""

from __future__ import annotations

import dataclasses
import math
import pickle
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from types import SimpleNamespace

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.affinity import translate
from shapely.errors import GEOSException
from shapely.ops import substring

from driftmaps.ac.scene import DECAL_FLAGS
from driftmaps.corrections import NEAR_M
from driftmaps.elevation import road_profile
from driftmaps.geo.attributes import (
    BIKE_LANE_M,
    bike_lanes,
    is_oneway,
    lane_width,
    parse_width,
    surface_class,
)
from driftmaps.geometry import (
    corner_fix,
    curb_scan,
    edge_swings,
    elbow,
    lane_walks,
    median_photo,
    median_sides,
    walk_ends,
)
from driftmaps.geometry import intersections as ix
from driftmaps.geometry.aerial_ground import Pixels
from driftmaps.geometry.barriers import ScenePiece
from driftmaps.geometry.clip import only_areas
from driftmaps.geometry.curb_scan import CurbScan, Patch
from driftmaps.geometry.divided import carriageway_key
from driftmaps.geometry.intersections import CROSSWALK_LEN_M, Intersection, Leg, SignSeen
from driftmaps.geometry.junction_rules import arm_rules
from driftmaps.geometry.lanes import CENTRE_DOUBLE, CENTRE_NONE, PaintLine
from driftmaps.geometry.lidar_signals import SignalArms
from driftmaps.geometry.line_tidy import (
    DOUBLE_M,
    clear_of_islands,
    clear_of_lines,
    keep_centre,
    painted_runs,
    tidy_lines,
    white_beside_medians,
)
from driftmaps.geometry.paved_front import PavedFront
from driftmaps.geometry.primitives import MeshData, compute_normals, compute_tangents, merge
from driftmaps.geometry.refuges import brick_bed, bricked, corner_islands
from driftmaps.geometry.road import (
    PAINT_LIFT_M,
    RoadModel,
    fillet_corners,
    footprint_polygon,
    road_columns,
    simplify,
    smooth_centreline,
)
from driftmaps.geometry.road_fit import PhotoRoads, RoadFit, apply_layout, merge_lines
from driftmaps.geometry.seams import drape_paint
from driftmaps.geometry.street_items import (
    MAILBOX,
    SIGN_ALL_WAY,
    SIGN_STOP,
    SIGN_YIELD,
    SIGNAL_TRAFFIC,
    StreetItem,
    highway_rank,
)
from driftmaps.geometry.streetscape import (
    SIDEWALK_LOCAL_M,
    section_lift,
    section_offsets,
    section_width,
)
from driftmaps.geometry.surface_check import TriangleField
from driftmaps.parallel import apart, crew, on_threads
from driftmaps.rows import unique_rows

__all__ = [
    "CORNER_RADIUS_M",
    "ONTARIO_WIDTH_M",
    "CentreLine",
    "HeightField",
    "NetNode",
    "NetWay",
    "NetworkOptions",
    "PlannedItem",
    "RoadNetwork",
    "RouteMasks",
    "SideRoad",
    "build_network",
    "corner_radius",
    "mesh_polygon",
    "side_road_width",
    "triangulate",
    "way_kind",
]

# --------------------------------------------------------------------------------------------
# Ontario values
# --------------------------------------------------------------------------------------------

# Carriageway width (m) when OSM has neither `width` nor `lanes`. Rural two-lane roads in
# Ontario: 3.5-3.75 m lanes on arterials, 3.25-3.5 m on collectors, 3.0-3.25 m on locals
# (TAC GDG Table 4.2.x; MTO Geometric Design Standards); urban locals 8.0-8.5 m curb to curb
# with parking (Halton Region / City of Burlington local road standard ~8.0 m). ASSUMED where
# research gives no better figure.
ONTARIO_WIDTH_M: dict[str, float] = {
    "motorway": 7.5,
    "trunk": 7.4,
    "primary": 7.2,
    "secondary": 7.0,
    "tertiary": 6.7,
    "unclassified": 6.0,
    "residential": 7.0,
    "living_street": 6.0,
    "road": 6.0,
    "busway": 7.0,
    "service": 4.5,
    "track": 3.5,
    "link": 4.8,
}
REFUGE_LEAST_M2 = 3.0
ONEWAY_WIDTH_M = 4.8  # one-way carriageway without tags (single-lane roundabout entry 4.3-4.9 m)
MIN_SIDE_WIDTH_M = 3.0

# Corner (curb-return) radius by the minor road's class at a corner. TAC: 7.5-9 m on local
# streets (passenger car / single unit), 10-12 m on collectors, 12-15 m where trucks turn
# (arterials, rural roads with farm traffic). ASSUMED mid-range values.
CORNER_RADIUS_M: dict[str, float] = {
    "motorway": 15.0,
    "trunk": 15.0,
    "primary": 15.0,
    "secondary": 13.0,
    "tertiary": 12.0,
    "unclassified": 10.0,
    "road": 10.0,
    "residential": 9.0,
    "busway": 12.0,
    "living_street": 6.0,
    "service": 6.0,
    "track": 6.0,
}

SIGN_OFFSET_M = 2.5  # sign post this far beyond the asphalt edge (OTM Book 1: 2-4 m rural)

EDGE_LINE_WIDTH_M = 0.10  # OTM Book 11: 10-15 cm edge lines
EDGE_LINE_INSET_M = 0.15
CENTRE_LINE_WIDTH_M = 0.10
CENTRE_GAP_M = 0.10  # between the two yellow lines

INSIDE_INTERSECTION_M = 40.0  # a road this short with both ends on one intersection is inside it
OPEN_BACK_M = 4.0  # the curbs of a road that ends on a plaza stop this far before its end
OPEN_LOOK_M = 9.0  # so far past the end the photo must show pavement
NOTCH_FILL_M = 2.5  # wedges and notches about this narrow become gravel ...
NOTCH_MAX_M2 = 40.0  # ... when no bigger than this
POLY_SIMPLIFY_M = 0.04  # side road outlines (from 1 m stations) are simplified this much
PIN_TAPER_M = 30.0  # a side road's pinned start blends into its own profile over this
ROUTE_BLEND_M = 5.0  # mouths blend from the route's height to the side road's over this

# Cul-de-sac bulb curb radius: standards say 13-15 m (Hamilton RD-116.01, Richmond Hill C-15),
# measured bulbs 9-14 m (median 11.7 m Brampton): 12 m, clamped 9-15 m (streetscape research).
TURNING_CIRCLE_RADIUS_M = 12.0
# A dead-end street (cul-de-sac) that reaches into the network radius is built whole when its
# end lies at most this far beyond the radius, so the bulb seen from the route is there.
DEAD_END_REACH_M = 100.0
ARM_LEAST_M = 45.0  # an intersection near the edge of the map keeps this much of every street
TURNING_LOOP_ISLAND_M = 5.0  # a turning loop's central island (R 4-6 m, ASSUMED)
# A closed residential loop this short is a cul-de-sac mapped round its landscaped island
# (Oakville's "Old Brompton Way": a 68 m loop); the island is kept when at least this big.
LOOP_CULDESAC_MAX_M = 150.0
MIN_LOOP_ISLAND_M2 = 12.0

_ROAD_CLASSES = frozenset(
    "motorway trunk primary secondary tertiary unclassified residential living_street road "
    "busway service track".split()
)
ELBOW_CLASSES = frozenset({"residential", "living_street", "unclassified"})
NO_CURB_SHOULDER_M = 0.3  # the worn strip between asphalt and lawn
_RURAL_SHOULDER_CLASSES = frozenset(
    "motorway trunk primary secondary tertiary unclassified road".split()
)
_EDGE_LINE_CLASSES = frozenset("motorway trunk primary secondary tertiary".split())


def _base_class(highway: str) -> str:
    return highway[:-5] if highway.endswith("_link") else highway


def way_kind(tags: Mapping[str, str]) -> str:
    """ "road" (a public road the network builds), "ring" (a roundabout's circulatory road),
    "driveway", or "" (left out: parking aisles, drive-throughs, unpaved farm tracks, areas)."""
    hw = tags.get("highway", "")
    if tags.get("area") == "yes" or _base_class(hw) not in _ROAD_CLASSES:
        return ""
    if tags.get("junction") in ("roundabout", "circular") and hw not in ("service", "track"):
        return "ring"
    if hw == "service":
        svc = tags.get("service", "")
        if svc == "driveway":
            return "driveway"
        if svc in ("parking_aisle", "drive-through", "emergency_access", "parking"):
            return ""
        if tags.get("access", "") in ("private", "no"):
            return "driveway"
        return "road"
    if hw == "track":
        return "road" if surface_class(tags) == "asphalt" and "surface" in tags else ""
    return "road"


def side_road_width(tags: Mapping[str, str]) -> float:
    """Carriageway width (m): OSM `width:carriageway` / `width` / `est_width`, else `lanes` x
    the North American lane width, else the Ontario default for the class."""
    for key in ("width:carriageway", "width", "est_width"):
        w = parse_width(tags.get(key))
        if w is not None and w > 0:
            return float(np.clip(w, MIN_SIDE_WIDTH_M, 20.0))
    hw = tags.get("highway", "")
    raw = tags.get("lanes", "").split(";")[0].strip()
    if raw.isdigit() and int(raw) > 0:
        w = int(raw) * lane_width(hw, "na") + BIKE_LANE_M * sum(bike_lanes(tags))
        if int(raw) == 1:
            w += 1.0  # a single lane has some edge to spare
        return float(np.clip(w, MIN_SIDE_WIDTH_M, 20.0))
    if is_oneway(tags) and hw not in ("motorway", "trunk"):
        return ONEWAY_WIDTH_M
    cls = "link" if hw.endswith("_link") else hw
    return ONTARIO_WIDTH_M.get(cls, 6.0) + BIKE_LANE_M * sum(bike_lanes(tags))


def corner_radius(highway_a: str, highway_b: str) -> float:
    """Corner radius between two roads: that of the lower class of the two."""
    low = highway_a if highway_rank(highway_a) <= highway_rank(highway_b) else highway_b
    return CORNER_RADIUS_M.get(_base_class(low), 9.0)


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NetWay:
    """One OSM highway way in AC coordinates: `xz` (K, 2) aligned with `nodes`."""

    id: int
    nodes: tuple[int, ...]
    xz: np.ndarray = field(repr=False)
    tags: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class NetNode:
    """One tagged OSM node (stop sign, turning circle ...) in AC coordinates."""

    id: int
    xz: np.ndarray = field(repr=False)
    tags: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class NetworkOptions:
    radius_m: float = 150.0  # side roads are built this far from the route centreline
    shoulder_m: float = 1.0  # gravel shoulder on rural side roads
    verge_m: float = 4.0  # hidden walls stand this far beyond the paved area
    cell_m: float = 3.0  # mesh grid (interior vertices) of network polygons
    batch_m: float = 400.0  # one KN5 mesh per material per cell of this size
    max_grade: float = 0.20
    max_vertical_curvature: float = 1.0 / 150.0
    source_resolution_m: float = 1.0
    min_piece_m: float = 6.0  # side road pieces shorter than this are dropped
    turning_circles: bool = True
    stop_bars: bool = True
    # free roam: a `geometry.area_network.AreaNetwork` that builds every street of a box.
    area: object | None = field(default=None, repr=False)


# --------------------------------------------------------------------------------------------
# Centre lines and the height field
# --------------------------------------------------------------------------------------------


class CentreLine:
    """A road centreline with heights and half widths per station, for projections."""

    def __init__(self, xz: np.ndarray, y: np.ndarray, half_width: np.ndarray, name: str = ""):
        self.xz = np.asarray(xz, np.float64).reshape(-1, 2)
        self.y = np.asarray(y, np.float64).reshape(-1)
        self.hw = np.broadcast_to(np.asarray(half_width, np.float64), (len(self.xz),)).copy()
        self.name = name
        self.tree = cKDTree(self.xz)
        self.lo = self.xz.min(axis=0)
        self.hi = self.xz.max(axis=0)

    def near(self, p: np.ndarray, reach: float) -> np.ndarray:
        """Mask of the points within the bounding box + `reach`."""
        return np.all((p >= self.lo - reach) & (p <= self.hi + reach), axis=1)

    def nearest(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(foot points (M, 2) on the centreline, unit tangents (M, 2), distances (M,), half
        widths there (M,)) of every point."""
        p = np.asarray(p, np.float64).reshape(-1, 2)
        _, i = self.tree.query(p)
        a, t, d = self._segments(p, i)
        n = len(self.xz)
        b = np.minimum(a + 1, n - 1)
        seg = self.xz[b] - self.xz[a]
        foot = self.xz[a] + t[:, None] * seg
        tan = seg / np.maximum(np.linalg.norm(seg, axis=1), 1e-9)[:, None]
        hw = self.hw[a] + t * (self.hw[b] - self.hw[a])
        return foot, tan, d, hw

    def _segments(self, q: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(segment start index, parameter, distance) of the nearest of the two segments next to
        each point's nearest station `i`."""
        n = len(self.xz)
        best_d = np.full(len(q), np.inf)
        best_t = np.zeros(len(q))
        best_a = i.copy()
        for a in (np.maximum(i - 1, 0), i):
            b = np.minimum(a + 1, n - 1)
            seg = self.xz[b] - self.xz[a]
            ll = np.einsum("ij,ij->i", seg, seg)
            t = np.where(
                ll > 1e-12,
                np.einsum("ij,ij->i", q - self.xz[a], seg) / np.maximum(ll, 1e-12),
                0.0,
            )
            t = np.clip(t, 0.0, 1.0)
            d = np.linalg.norm(self.xz[a] + t[:, None] * seg - q, axis=1)
            better = d < best_d
            best_d = np.where(better, d, best_d)
            best_t = np.where(better, t, best_t)
            best_a = np.where(better, a, best_a)
        return best_a, best_t, best_d

    def project(self, p: np.ndarray, reach: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        """(distance beyond the asphalt edge (0 inside), height) of every point; inf / NaN for
        points further than `reach` from the centreline."""
        p = np.asarray(p, np.float64).reshape(-1, 2)
        d_out = np.full(len(p), np.inf)
        h_out = np.full(len(p), np.nan)
        if len(self.xz) == 0 or len(p) == 0:
            return d_out, h_out
        sel = np.flatnonzero(self.near(p, reach)) if np.isfinite(reach) else np.arange(len(p))
        if not len(sel):
            return d_out, h_out
        q = p[sel]
        dist, i = self.tree.query(q, distance_upper_bound=reach)
        ok = np.isfinite(dist)
        if not ok.any():
            return d_out, h_out
        q, i, sel = q[ok], i[ok], sel[ok]
        best_a, best_t, best_d = self._segments(q, i)
        b = np.minimum(best_a + 1, len(self.xz) - 1)
        h = self.y[best_a] + best_t * (self.y[b] - self.y[best_a])
        hw = self.hw[best_a] + best_t * (self.hw[b] - self.hw[best_a])
        d_out[sel] = np.maximum(best_d - hw, 0.0)
        h_out[sel] = h
        return d_out, h_out


@dataclass
class PlaneZone:
    """A disc where the network surface is a plane (a roundabout): y = a + g . (xz - c)."""

    centre: np.ndarray
    radius: float
    a: float
    grad: np.ndarray

    def height(self, p: np.ndarray) -> np.ndarray:
        return self.a + (np.asarray(p, np.float64).reshape(-1, 2) - self.centre) @ self.grad

    def distance(self, p: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(np.asarray(p, np.float64).reshape(-1, 2) - self.centre, axis=1)
        return np.maximum(r - self.radius, 0.0)


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class HeightField:
    """Network surface height (AC Y) at XZ points; see the module docstring."""

    REACH_M = 60.0

    def __init__(
        self,
        route: CentreLine | Sequence[CentreLine] | None,
        owners: Sequence[CentreLine] = (),
        planes: Sequence[PlaneZone] = (),
        blend_m: float = ROUTE_BLEND_M,
    ):
        # The route: pieces whose `hw` is the outer edge (asphalt + shoulder), so the whole
        # footprint of its ribbon reads the route's own (flat cross-section) height.
        if route is None:
            self.route: list[CentreLine] = []
        elif isinstance(route, CentreLine):
            self.route = [route]
        else:
            self.route = list(route)
        self.owners = list(owners)
        self.planes = list(planes)
        self.blend_m = blend_m
        self._box = np.zeros((0, 2, 2))

    def route_height(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(distance beyond the route's outer edge, route height) from the nearest piece."""
        d_best = np.full(len(p), np.inf)
        h_best = np.full(len(p), np.nan)
        for piece in self.route:
            d, h = piece.project(p)
            better = d < d_best
            d_best = np.where(better, d, d_best)
            h_best = np.where(better, h, h_best)
        return d_best, h_best

    def _boxes(self) -> np.ndarray:
        """(owners, 2, 2) corners of the owners' bounding boxes (owners may be added later)."""
        if len(self._box) != len(self.owners):
            self._box = np.array([(o.lo, o.hi) for o in self.owners]).reshape(-1, 2, 2)
        return self._box

    def others(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(blend of the side roads and planes, weight sum) at the points."""
        num = np.zeros(len(p))
        den = np.zeros(len(p))
        near = np.zeros(0, np.int64)
        if self.owners and len(p):  # (a town has hundreds of side roads: skip the far ones)
            box = self._boxes()
            near = np.flatnonzero(np.all((p.max(axis=0) >= box[:, 0] - self.REACH_M)
                                         & (p.min(axis=0) <= box[:, 1] + self.REACH_M), axis=1))
        for o in (self.owners[i] for i in near):
            i = np.flatnonzero(o.near(p, self.REACH_M))
            d, h = o.project(p[i], self.REACH_M)
            ok = np.isfinite(d) & np.isfinite(h)
            w = 1.0 / (d[ok] + 0.2) ** 3
            num[i[ok]] += w * h[ok]
            den[i[ok]] += w
        for z in self.planes:
            d = z.distance(p)
            ok = d < self.REACH_M
            w = np.where(ok, 1.0 / (d + 0.2) ** 3, 0.0)
            num += w * z.height(p)
            den += w
        return np.where(den > 0, num / np.maximum(den, 1e-300), np.nan), den

    def __call__(self, xz: np.ndarray) -> np.ndarray:
        p = np.asarray(xz, np.float64).reshape(-1, 2)
        other, den = self.others(p)
        if not self.route:
            return other
        d_r, h_r = self.route_height(p)
        a = _smoothstep(d_r / self.blend_m)
        out = np.where(den > 0, (1.0 - a) * h_r + a * np.nan_to_num(other), h_r)
        return np.where(np.isfinite(out), out, other)


# --------------------------------------------------------------------------------------------
# Polygon meshing
# --------------------------------------------------------------------------------------------


def _polygons(geom: shapely.Geometry | None, min_area: float = 1e-4) -> list[shapely.Polygon]:
    if geom is None or geom.is_empty:
        return []
    parts = shapely.get_parts(geom)
    out = []
    for p in parts:
        if isinstance(p, shapely.Polygon) and p.area > min_area:
            out.append(p)
        elif isinstance(p, shapely.MultiPolygon | shapely.GeometryCollection):
            out += _polygons(p, min_area)
    return out


def _segmentize(poly: shapely.Polygon, seg_m: float) -> shapely.Geometry:
    """`poly` with no edge longer than `seg_m`. GEOS repairs a polygon that the new vertices make
    touch itself (a neck 1e-15 m wide, where a corner's curve just meets the road's edge), and
    the repair can drop all of it: a hole in the road as large as the corner. Snapped to
    0.01 mm first, it keeps its shape."""
    out = shapely.segmentize(poly, seg_m)
    if abs(out.area - poly.area) > 1e-6 * max(poly.area, 1.0):
        out = shapely.segmentize(shapely.set_precision(poly, 1e-5), seg_m)
    return out


def _delaunay(pieces: np.ndarray) -> np.ndarray:
    """The triangles of each polygon. GEOS cannot start on some polygons with a neck of no width
    ("Unable to find a convex corner"): only those are snapped to 0.01 mm, which opens or closes
    the neck (`triangulate` joins vertices that near anyway)."""
    try:
        return shapely.constrained_delaunay_triangles(pieces)
    except GEOSException:
        if len(pieces) == 1:
            snapped = np.array(_polygons(shapely.set_precision(pieces[0], SNAP_M), 1e-6), object)
            return shapely.constrained_delaunay_triangles(snapped)
        half = len(pieces) // 2
        return np.concatenate([_delaunay(pieces[:half]), _delaunay(pieces[half:])])


def triangulate(
    geom: shapely.Geometry, cell_m: float = 3.0, seg_m: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """(vertices (V, 2), triangles (T, 3)) covering the polygon(s) exactly: each piece of the
    polygon in a global `cell_m` grid gets a constrained Delaunay triangulation, so meshes of
    neighbouring polygons share their vertices along common edges. Triangles are
    counter-clockwise in (x, z) (they face up in AC, Y = up, Z = south)."""
    polys = _polygons(geom)
    if not polys:
        return np.zeros((0, 2)), np.zeros((0, 3), np.int64)
    tri_xy = []
    for poly in polys:
        poly = _segmentize(poly, seg_m)
        x0, z0, x1, z1 = poly.bounds
        ix = np.arange(math.floor(x0 / cell_m), math.ceil(x1 / cell_m))
        iz = np.arange(math.floor(z0 / cell_m), math.ceil(z1 / cell_m))
        gx, gz = np.meshgrid(ix * cell_m, iz * cell_m, indexing="ij")
        boxes = shapely.box(gx.ravel(), gz.ravel(), gx.ravel() + cell_m, gz.ravel() + cell_m)
        shapely.prepare(poly)
        boxes = boxes[shapely.intersects(poly, boxes)]
        inside = shapely.contains_properly(poly, boxes)
        pieces = np.concatenate([boxes[inside], shapely.intersection(boxes[~inside], poly)])
        if (shapely.get_type_id(pieces) == 3).all():
            pieces = pieces[shapely.area(pieces) > 1e-6]
        else:
            pieces = np.array([q for piece in pieces for q in _polygons(piece, 1e-6)], object)
        if not len(pieces):
            continue
        tris = shapely.get_parts(_delaunay(pieces))
        tris = tris[shapely.get_type_id(tris) == 3]
        if not len(tris):
            continue
        coords = shapely.get_coordinates(shapely.get_exterior_ring(tris)).reshape(-1, 4, 2)
        tri_xy.append(coords[:, :3])
    if not tri_xy:
        return np.zeros((0, 2)), np.zeros((0, 3), np.int64)
    t = np.concatenate(tri_xy)
    key = np.round(t.reshape(-1, 2) / 1e-5).astype(np.int64)
    uniq, inv = unique_rows(key, return_inverse=True)
    verts = np.zeros((len(uniq), 2))
    np.add.at(verts, inv, t.reshape(-1, 2))
    counts = np.bincount(inv, minlength=len(uniq))
    verts /= counts[:, None]
    tri = inv.reshape(-1, 3)
    # The AC normal's Y is -(cross product in (x, z)): make it positive (facing up).
    a, b, c = verts[tri[:, 0]], verts[tri[:, 1]], verts[tri[:, 2]]
    cross = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    tri = tri[np.abs(cross) > 1e-10]
    cross = cross[np.abs(cross) > 1e-10]
    flip = cross > 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return verts, tri


def mesh_polygon(
    geom: shapely.Geometry,
    height_fn: Callable[[np.ndarray], np.ndarray],
    *,
    cell_m: float = 3.0,
    uv_tile_m: float = 4.0,
    lift: float = 0.0,
    seg_m: float = 1.5,
) -> MeshData | None:
    """The polygon(s) as an up-facing mesh on `height_fn` (+ `lift`), planar UVs; `seg_m`:
    the longest boundary edge."""
    return mesh_polygons([geom], height_fn, cell_m=cell_m, uv_tile_m=[uv_tile_m], lift=lift,
                         seg_m=seg_m)[0]  # fmt: skip


def mesh_polygons(
    geoms: Sequence[shapely.Geometry],
    height_fn: Callable[[np.ndarray], np.ndarray],
    *,
    cell_m: float,
    uv_tile_m: Sequence[float],
    lift: float = 0.0,
    seg_m: float = 1.5,
) -> list[MeshData | None]:
    """`mesh_polygon` of each, with one question to `height_fn` for all of them: a town has
    tens of thousands of small pieces of curb, and asking for each took most of the time."""
    flat = [_used_triangles(*triangulate(g, cell_m, seg_m)) for g in geoms]
    ends = np.cumsum([len(v) for v, _ in flat])
    if not len(ends) or not ends[-1]:
        return [None] * len(flat)
    ys = np.split(np.asarray(height_fn(np.concatenate([v for v, _ in flat])), np.float64) + lift,
                  ends[:-1])  # fmt: skip
    return [_mesh_at(v, y, t, uv)
            for (v, t), y, uv in zip(flat, ys, uv_tile_m, strict=True)]  # fmt: skip


def _used_triangles(verts: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The triangles with only the vertices they use."""
    used = np.unique(tri)
    return verts[used], np.searchsorted(used, tri)


def _mesh_at(
    verts: np.ndarray, y: np.ndarray, tri: np.ndarray, uv_tile_m: float
) -> MeshData | None:
    """The flat triangles at the heights `y`; a vertex without one takes its neighbour's."""
    if not len(tri):
        return None
    if not np.isfinite(y).all():
        bad = ~np.isfinite(y)
        good = np.flatnonzero(~bad)
        if not len(good):
            return None
        _, nn = cKDTree(verts[good]).query(verts[bad])
        y[bad] = y[good[nn]]
    pos = np.stack([verts[:, 0], y, verts[:, 1]], axis=1)
    pos_up = _face_up(pos, tri)
    uv = np.stack([verts[:, 0], verts[:, 1]], axis=1) / uv_tile_m
    data = MeshData(pos, np.tile([0.0, 1.0, 0.0], (len(pos), 1)), uv, np.zeros_like(pos), pos_up)
    return compute_tangents(compute_normals(data))


def _face_up(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    n = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    tri = tri.copy()
    flip = n[:, 1] < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri.reshape(-1)


def boundary_points(mesh: MeshData, spacing_m: float = 1.0) -> np.ndarray:
    """(K, 3) points on the mesh's open boundary (edges used by one triangle): its vertices
    and points every `spacing_m` along longer edges (on the edge, so a terrain joined to them
    has no crack, and dense enough for its triangulation to follow the outline)."""
    tri = mesh.triangles
    if not len(tri):
        return np.zeros((0, 3))
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    pos = mesh.positions
    key = np.round(pos[:, [0, 2]] / 1e-5).astype(np.int64)
    _, vid = unique_rows(key, return_inverse=True)
    ee = np.sort(vid[e], axis=1)
    _, inv, counts = unique_rows(ee, return_inverse=True, return_counts=True)
    open_edges = ee[counts[inv] == 1]
    if not len(open_edges):
        return np.zeros((0, 3))
    first = np.zeros(vid.max() + 1, np.int64)
    first[vid[::-1]] = np.arange(len(vid))[::-1]
    a, b = pos[first[open_edges[:, 0]]], pos[first[open_edges[:, 1]]]
    n = np.maximum(1, np.ceil(np.linalg.norm((b - a)[:, [0, 2]], axis=1) / spacing_m)).astype(int)
    seg = np.repeat(np.arange(len(a)), n - 1)
    t = (np.arange((n - 1).sum()) - np.repeat(np.cumsum(n - 1) - (n - 1), n - 1) + 1) / np.repeat(
        n, n - 1
    )
    mids = a[seg] + t[:, None] * (b - a)[seg]
    return np.concatenate([pos[first[np.unique(open_edges)]], mids])


# --------------------------------------------------------------------------------------------
# Decals and batching
# --------------------------------------------------------------------------------------------


def strip_mesh(
    left: np.ndarray,
    right: np.ndarray,
    keep: np.ndarray,
    height_fn: Callable[[np.ndarray], np.ndarray],
    lift: float = PAINT_LIFT_M,
) -> MeshData | None:
    """A painted strip between two (N, 2) XZ edge polylines, on `height_fn` + `lift`, with
    only the segments where `keep` (N - 1,) is True."""
    keep = np.asarray(keep, bool)
    if len(left) < 2 or not keep.any():
        return None
    xz = np.concatenate([left, right])
    y = np.asarray(height_fn(xz), np.float64) + lift
    n = len(left)
    pos = np.stack([xz[:, 0], y, xz[:, 1]], axis=1)
    i = np.flatnonzero(keep)
    a, b, c, d = i, i + 1, n + i + 1, n + i
    tri = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    seg = np.linalg.norm(np.diff(left, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    uv = np.concatenate([np.stack([np.zeros(n), s], 1), np.stack([np.ones(n), s], 1)])
    used = np.unique(tri)
    tri = np.searchsorted(used, tri)
    pos, uv = pos[used], uv[used]
    ok = np.isfinite(pos[:, 1])
    if not ok.all():
        return None
    data = MeshData(
        pos, np.tile([0.0, 1.0, 0.0], (len(pos), 1)), uv, np.zeros_like(pos), _face_up(pos, tri)
    )
    return compute_tangents(compute_normals(data))


# Material keys -> (KN5 node prefix, material name, texture stem, flags)
MATERIALS: dict[str, tuple[str, str, str, dict]] = {
    "asphalt": ("1ROAD_net", "road", "asphalt", {}),
    "gravel": ("1GRAVEL_net", "gravel", "gravel", {}),
    "paint_white": ("paint_white_net", "paint_white", "paint_white", dict(DECAL_FLAGS)),
    "paint_yellow": ("paint_yellow_net", "paint_yellow", "paint_yellow", dict(DECAL_FLAGS)),
    "paint_green": ("paint_green_net", "paint_green", "paint_green", dict(DECAL_FLAGS)),
    # Crosswalks of brick, or painted in rainbow colours: the texture is one crosswalk wide.
    "walk_brick": ("paint_brick_net", "paint_brick", "paint_brick", dict(DECAL_FLAGS)),
    "walk_rainbow": ("paint_rainbow_net", "paint_rainbow", "paint_rainbow", dict(DECAL_FLAGS)),
    "curb": ("1KERB_curb", "concrete", "concrete", {}),
    # The urban section around curbed side roads (geometry.streetscape).
    "kerb": ("1KERB_net", "concrete", "concrete", {}),
    "boulevard": ("1GRASS_bv_net", "grass", "grass", {}),
    "sidewalk": ("1ROAD_sw_net", "concrete", "concrete", {}),
    "path": ("1ROAD_pt_net", "road", "asphalt", {}),  # asphalt, for bicycles too
    "front": ("1ROAD_fr_net", "concrete", "concrete", {}),  # a main street's paved boulevard
    "apron": ("1ROAD_ap_net", "concrete", "concrete", {}),
    "pavers": ("1ROAD_apron", "pavers", "pavers", {}),
    # Vertical faces closing the steps between them (geometry.seams); visual only.
    "step_concrete": ("step_concrete_net", "concrete", "concrete", {}),
    "step_grass": ("step_grass_net", "grass", "grass", {}),
    # Under the joints between the asphalt and what borders it (`_seam_strips`); visual only.
    "seam": ("seam_net", "road", "asphalt", {}),
    "island_grass": ("1GRASS_isl", "grass", "grass", {}),
    "island_concrete": ("1ROAD_isl", "concrete", "concrete", {}),
    "island_brick": ("1ROAD_islb", "pavers", "pavers", {}),
}


PATH_ZONE_M = 8.0  # an asphalt path lies this close to the asphalt's edge
SNAP_M = 1e-5  # outlines GEOS cannot work with are snapped to this grid (0.01 mm)
SEAM_HALF_M = 0.03  # a strip of asphalt this far to both sides of a joint ...
OUTLINE_M = 0.002  # the road's outline is that exact
SEAM_CELL_M = 100.0  # they are made in squares of this size
SEAM_DROP_M = 0.006  # ... and this far under the surfaces


def _seam_strips(
    surfaces: Sequence[shapely.Geometry], ground: shapely.Geometry
) -> shapely.Geometry:
    """Narrow strips under the outlines of `surfaces`, within `ground`. The meshes on the two
    sides of an outline have vertices of their own on it, and in between their edges part by a
    tenth of a millimetre or so: a dotted line of sky along medians, gutters and the joint of
    two roads. With the strip under it, asphalt shows there."""
    lines = _union([g.boundary for g in surfaces if not g.is_empty])
    if lines.is_empty:
        return shapely.Polygon()
    # (in squares: the strips of a long map's outlines at once take many gigabytes)
    x0, z0, x1, z1 = lines.bounds
    parts = shapely.get_parts(lines)
    tree, out = shapely.STRtree(parts), []
    ground_parts = shapely.get_parts(ground)
    ground_tree = shapely.STRtree(ground_parts)
    for x in np.arange(x0 - 1.0, x1 + 1.0, SEAM_CELL_M):
        for z in np.arange(z0 - 1.0, z1 + 1.0, SEAM_CELL_M):
            cell = (x, z, x + SEAM_CELL_M, z + SEAM_CELL_M)
            box = shapely.box(*cell)
            near = parts[tree.query(box.buffer(1.0))]
            if not len(near):
                continue
            strips = _strips(shapely.union_all(shapely.clip_by_rect(
                near, x - 1.0, z - 1.0, cell[2] + 1.0, cell[3] + 1.0)))  # fmt: skip
            under = ground_parts[ground_tree.query(box, predicate="intersects")]
            under = shapely.union_all(shapely.make_valid(shapely.clip_by_rect(under, *cell)))
            out += _polygons(strips.intersection(under))
    return shapely.GeometryCollection(out)  # (they share the squares' sides)


def _strips(lines: shapely.Geometry) -> shapely.Geometry:
    how = {"cap_style": "flat", "join_style": "mitre", "quad_segs": 1}
    strips = lines.buffer(SEAM_HALF_M, **how)
    if not strips.is_valid:
        # Two corners of an outline less than a thousandth of a millimetre apart: the mitre
        # between them points anywhere, and the strip crosses itself. Snapped they are one.
        strips = shapely.set_precision(lines, SNAP_M).buffer(SEAM_HALF_M, **how)
    return strips


class Batcher:
    """Collects meshes per (material, cell) and merges them into KN5 pieces."""

    def __init__(self, cell_m: float = 400.0):
        self.cell_m = cell_m
        self.parts: dict[tuple[str, int, int], list[MeshData]] = defaultdict(list)

    def add(self, key: str, mesh: MeshData | None) -> None:
        if mesh is None or mesh.vertex_count == 0:
            return
        c = mesh.positions[:, [0, 2]].mean(axis=0)
        cell = (key, int(math.floor(c[0] / self.cell_m)), int(math.floor(c[1] / self.cell_m)))
        self.parts[cell].append(mesh)

    def drape(self, keys: Collection[str], road: np.ndarray) -> None:
        """Lay the paint collected so far on the asphalt's triangles (`seams.drape_paint`)."""
        for cell, parts in self.parts.items():
            if cell[0] in keys:
                whole = merge(parts)
                self.parts[cell] = [drape_paint(whole, road, PAINT_LIFT_M + 0.002)]

    def pieces(self) -> list[ScenePiece]:
        out: list[ScenePiece] = []
        counters: dict[str, int] = defaultdict(int)
        for key, cx, cz in sorted(self.parts):
            prefix, material, texture, flags = MATERIALS[key]
            k = counters[key]
            counters[key] += 1
            mesh = merge(self.parts[(key, cx, cz)])
            out.append(ScenePiece(f"{prefix}{k:03d}", material, mesh, dict(flags), texture))
        return out


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


@dataclass
class PlannedItem:
    """A street item before the terrain exists: `xz` on the ground, height filled later."""

    kind: str
    xz: tuple[float, float]
    facing: tuple[float, float]
    source: str = "rule"
    text: str = ""
    ref: str = ""


@dataclass
class RouteMasks:
    """Per route segment (N - 1,) what the network replaces on the route ribbon."""

    hidden: np.ndarray  # road, shoulders and paint left out (a roundabout replaces them)
    shoulder_left: np.ndarray  # True: keep
    shoulder_right: np.ndarray
    edge_left: np.ndarray
    edge_right: np.ndarray
    centre: np.ndarray
    # Driveway curb cuts on the route's urban section (True: the curb is lowered).
    cut_left: np.ndarray | None = None
    cut_right: np.ndarray | None = None
    # Its grass strip is concrete (`intersections.corner_ground`).
    hard_left: np.ndarray | None = None
    hard_right: np.ndarray | None = None
    # Paved from the curb to the shops (`paved_front`), the ground behind the walk too.
    front_left: np.ndarray | None = None
    front_right: np.ndarray | None = None

    @classmethod
    def keep_all(cls, n_seg: int) -> RouteMasks:
        ones = np.ones(n_seg, bool)
        return cls(~ones, ones.copy(), ones.copy(), ones.copy(), ones.copy(), ones.copy())


@dataclass
class SideRoad:
    """One built side road piece: smoothed centreline with its profile (`model`), its tags
    and how its ends attach ("route", "ring", "road" (another side road), "end" (dead end) or
    "cut" (the scenery radius))."""

    index: int
    model: RoadModel
    tags: Mapping[str, str]
    way_ids: np.ndarray  # (N,) OSM way per station
    oneway: int  # +1 traffic along s, -1 against, 0 two-way
    paved: bool
    shoulder: float
    start: tuple[str, int]
    end: tuple[str, int]
    start_node: int
    end_node: int
    urban: np.ndarray | None = None  # (N,) curbed urban section (`geometry.streetscape`)
    along: bool = True  # s runs along its OSM way's direction
    start_nb: int = -1  # the OSM node next to the start / end node
    end_nb: int = -1
    fit: RoadFit | None = None  # what the aerial photo shows (`geometry.road_fit`)

    @property
    def highway(self) -> str:
        return self.tags.get("highway", "")

    @property
    def length(self) -> float:
        return float(self.model.s[-1] - self.model.s[0])

    @property
    def xz(self) -> np.ndarray:
        return self.model.centre[:, [0, 2]]


@dataclass
class Junction:
    node: int
    xz: np.ndarray
    route_s: float | None  # station on the route (None: side roads only)
    legs: list[tuple[int, str]]  # (side road index, "start"/"end")
    radius: float = 9.0
    fillets: shapely.Geometry | None = None
    controls: list[tuple[str, str, str | None]] = field(default_factory=list)  # (leg, class, ctrl)
    road_legs: list[Leg] = field(default_factory=list, repr=False)


@dataclass
class RoadNetwork:
    """What the network stage made (see `build_network`)."""

    model: RoadModel  # the route model (heights adjusted to roundabout planes)
    masks: RouteMasks
    driving_side: str = "right"
    pieces: list[ScenePiece] = field(default_factory=list)
    side_roads: list[SideRoad] = field(default_factory=list)
    junctions: list[Junction] = field(default_factory=list)
    intersections: list[Intersection] = field(default_factory=list, repr=False)
    roundabouts: list = field(default_factory=list)
    planned_items: list[PlannedItem] = field(default_factory=list)
    footprint: shapely.Geometry = field(default_factory=shapely.Polygon)  # terrain holes
    paved: shapely.Geometry = field(default_factory=shapely.Polygon)  # drivable network area
    decks: list[Deck] = field(default_factory=list, repr=False)  # the other carriageway's
    islands: list[shapely.Geometry] = field(default_factory=list)
    medians: list[shapely.Geometry] = field(default_factory=list)  # divided roads' medians
    # The lines beside a median's turn lanes (dashes joined), which no line of the road doubles,
    # and all paint that belongs on another road: these lanes, and a road's centre line carried
    # on across the route at a junction.
    turn_lines: list[shapely.Geometry] = field(default_factory=list, repr=False)
    turn_paint: list[shapely.Geometry] = field(default_factory=list, repr=False)
    # The left-turn arrows the photo shows beside medians: (tail, driven way), XZ.
    walk_ends: np.ndarray | None = field(default=None, repr=False)  # `geometry.walk_ends.of`
    curbed_nodes: frozenset[int] = frozenset()  # the junctions with a curb round their corners
    open_lots: list[shapely.Geometry] = field(default_factory=list)  # `geometry.open_lots`
    lot_mouths: list[shapely.Geometry] = field(default_factory=list)  # (the curb drops there)
    lot_edge: shapely.Geometry = field(default_factory=shapely.Polygon)  # (was sidewalk)
    photo_arrows: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list, repr=False)
    island_walls: list[np.ndarray] = field(default_factory=list)  # closed (K, 2) rings
    edge_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    height: HeightField | None = None
    polygons: dict[str, shapely.Geometry] = field(default_factory=dict)  # for debug images
    stats: dict[str, object] = field(default_factory=dict)
    # For the driveway stage (after buildings): carriageways, the route's asphalt edges and
    # outer edges (N, 3), junction nodes, OSM driveway ways, the driveways built.
    carriage: list[shapely.Geometry] = field(default_factory=list, repr=False)
    route_columns: tuple[np.ndarray, ...] = field(default=(), repr=False)
    junction_xz: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), repr=False)
    driveway_ways: list[NetWay] = field(default_factory=list, repr=False)
    driveways: list = field(default_factory=list)
    driveway_area: shapely.Geometry | None = None  # with their curb cuts (`build._off_driveways`)
    # The urban section around curbed side roads: its band polygons, the curbed asphalt they
    # are measured from, the route's urban segments, and its meshes (re-made with the curb
    # cuts once the driveways are known; the build adds them to the KN5 last).
    urban_bands: dict[str, shapely.Geometry] = field(default_factory=dict, repr=False)
    urban_base: shapely.Geometry = field(default_factory=shapely.Polygon, repr=False)
    # The surveyed sidewalks along the streets without curbs (AC XZ; `_lawn_walks`).
    lawn_walks: list[np.ndarray] = field(default_factory=list, repr=False)
    route_cut: shapely.Geometry = field(default_factory=shapely.Polygon)  # curb and grass over it
    # What the map check measures the curbs with: the photo and the laser scan of the build.
    photo_pixels: Callable | None = field(default=None, repr=False)
    curbs: CurbScan | None = field(default=None, repr=False)
    verges: shapely.Geometry | None = field(default=None, repr=False)  # edges without curbs
    route_urban_seg: np.ndarray | None = field(default=None, repr=False)
    urban_pieces: list[ScenePiece] = field(default_factory=list)

    def corridor(self, verge_m: float) -> shapely.Geometry:
        """The network's share of the hidden-wall corridor (simplified to 0.25 m: the paved
        area's outline has a vertex every metre, which the walls do not need)."""
        if self.paved.is_empty:
            return shapely.Polygon()
        ground = _union([self.paved, *(d.polygon for d in self.decks)])
        grown = shapely.buffer(ground, verge_m, quad_segs=4)
        return shapely.simplify(grown, 0.25).buffer(0)

    def centre_points(self) -> np.ndarray:
        """(K, 3) side road centreline points (for nearest-road heights)."""
        if not self.side_roads:
            return np.zeros((0, 3))
        return np.concatenate([r.model.centre for r in self.side_roads])

    def on_islands(
        self, ground: Callable[[np.ndarray], np.ndarray]
    ) -> Callable[[np.ndarray], np.ndarray]:
        """`ground` with the tops of the raised islands (`islands`: roundabout central and
        splitter islands, raised medians, turning loops) and of the boulevards and sidewalks
        beside its curbed roads where they stand: what a sign there stands on, not the terrain
        hidden under it."""
        bands = _union(list((self.urban_bands or {}).values()))
        if self.height is None or not (self.islands or not bands.is_empty):
            return ground
        from driftmaps.geometry.roundabouts import SPLITTER_CURB_M, _central_top

        tree = shapely.STRtree(self.islands)
        rbs = list(self.roundabouts or ())
        shapely.prepare(bands)

        def surface(xz: np.ndarray) -> np.ndarray:
            xz = np.asarray(xz, np.float64).reshape(-1, 2)
            h = np.array(ground(xz), np.float64)
            lift = np.full(len(xz), np.nan)
            for i in np.flatnonzero(shapely.contains_xy(bands, xz[:, 0], xz[:, 1])):
                lift[i] = section_lift(self.urban_base.boundary.distance(shapely.Point(xz[i])))
            pt, _ = tree.query(shapely.points(xz), predicate="within")
            lift[np.unique(pt)] = SPLITTER_CURB_M
            for rb in rbs:  # the central island's mound
                r = np.hypot(*(xz - np.asarray(rb.centre, np.float64)).T)
                for i in np.flatnonzero(r < rb.island_r):
                    lift[i] = _central_top(rb, float(r[i]))
            on = np.isfinite(lift)
            if on.any():
                h[on] = self.height(xz[on]) + lift[on]
            return h

        return surface

    def street_items(self, ground: Callable[[np.ndarray], np.ndarray]) -> list[StreetItem]:
        """The planned items on the ground (`ground(xz)` = visible terrain height)."""
        if not self.planned_items:
            return []
        xz = np.array([p.xz for p in self.planned_items], np.float64)
        y = np.asarray(ground(xz), np.float64)
        if self.height is not None:
            bad = ~np.isfinite(y)
            if bad.any():
                y[bad] = self.height(xz[bad])
        y = np.nan_to_num(y)
        return [
            StreetItem(
                p.kind,
                (round(float(x), 3), round(float(h), 3), round(float(z), 3)),
                (round(float(p.facing[0]), 4), round(float(p.facing[1]), 4)),
                p.source,
                p.text,
                p.ref,
            )
            for p, (x, z), h in zip(self.planned_items, xz, y, strict=True)
        ]

    def terrain_stations(self, step: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """(points (K, 3), outer half widths (K,)) for the terrain's cut/fill batters: side
        road stations and the network's outer boundary."""
        pts = [r.model.centre[::step] for r in self.side_roads]
        outer = [r.model.outer[::step] for r in self.side_roads]
        if len(self.edge_points):
            pts.append(self.edge_points)
            outer.append(np.zeros(len(self.edge_points)))
        if not pts:
            return np.zeros((0, 3)), np.zeros(0)
        return np.concatenate(pts), np.concatenate(outer)


# --------------------------------------------------------------------------------------------
# Topology: chains of OSM segments between junctions
# --------------------------------------------------------------------------------------------


def _key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


class NetGraph:
    """The OSM network near the route: node positions, the side-road segments (not driven by
    the route, not roundabout rings) and every node's neighbours over all roads."""

    def __init__(
        self,
        ways: Sequence[NetWay],
        route_segments: set[tuple[int, int]],
        route_nodes: set[int],
    ):
        self.coords: dict[int, np.ndarray] = {}
        self.ways: dict[int, NetWay] = {}
        self.adj: dict[int, list[tuple[int, int, bool]]] = defaultdict(list)
        self.nbrs: dict[int, set[int]] = defaultdict(set)
        self.rings: list[NetWay] = []
        self.driveways: list[NetWay] = []
        self.route_nodes = set(route_nodes)
        self.route_segments = set(route_segments)
        self.kind: dict[int, str] = {}
        for way in sorted(ways, key=lambda w: w.id):
            kind = way_kind(way.tags)
            self.kind[way.id] = kind
            if not kind:
                continue
            self.ways[way.id] = way
            for k, nid in enumerate(way.nodes):
                self.coords.setdefault(int(nid), np.asarray(way.xz[k], np.float64))
            if kind == "driveway":
                self.driveways.append(way)
                continue
            if kind == "ring":
                self.rings.append(way)
            for a, b in zip(way.nodes[:-1], way.nodes[1:], strict=True):
                a, b = int(a), int(b)
                if a == b:
                    continue
                self.nbrs[a].add(b)
                self.nbrs[b].add(a)
                if kind == "road" and _key(a, b) not in self.route_segments:
                    self.adj[a].append((b, way.id, True))
                    self.adj[b].append((a, way.id, False))
        for a, b in route_segments:  # the route's own segments count for the degree
            self.nbrs[a].add(b)
            self.nbrs[b].add(a)
        self.ring_nodes = {int(n) for w in self.rings for n in w.nodes}

    def chains(
        self, extra_breaks: set[int] = frozenset()
    ) -> list[tuple[list[int], list[int], list[bool]]]:
        """(nodes, way per segment, along-the-way per segment) for every chain of side-road
        segments between break nodes (junctions, dead ends, route and ring nodes)."""
        breaks = {
            n
            for n in self.adj
            if len(self.nbrs[n]) != 2 or n in self.route_nodes or n in self.ring_nodes
        } | (set(extra_breaks) & set(self.adj))
        seen: set[tuple[int, int, int]] = set()
        out = []

        def walk(start: int, first: tuple[int, int, bool]) -> None:
            nodes, ways, along = [start], [], []
            prev, (cur, w, fw) = start, first
            seen.add((*_key(start, cur), w))
            nodes.append(cur)
            ways.append(w)
            along.append(fw)
            while cur not in breaks and cur != start:
                nxt = [e for e in self.adj[cur] if (*_key(cur, e[0]), e[1]) not in seen]
                if len(nxt) != 1:
                    break
                prev, (cur, w, fw) = cur, nxt[0]
                seen.add((*_key(prev, cur), w))
                nodes.append(cur)
                ways.append(w)
                along.append(fw)
            out.append((nodes, ways, along))

        for n in sorted(breaks):
            for e in sorted(self.adj[n]):
                if (*_key(n, e[0]), e[1]) not in seen:
                    walk(n, e)
        for n in sorted(self.adj):  # closed loops without a break node
            for e in sorted(self.adj[n]):
                if (*_key(n, e[0]), e[1]) not in seen:
                    walk(n, e)
        return out


# --------------------------------------------------------------------------------------------
# Side roads: geometry and profiles
# --------------------------------------------------------------------------------------------


def _resample(xz: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(xz, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(1, math.ceil(s[-1] / step))
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, xz[:, 0]), np.interp(t, s, xz[:, 1])], axis=1), t


def _smooth_chain(xz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stations every ~1 m along a chain and their distance along the OSM polyline."""
    seg = np.linalg.norm(np.diff(xz, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-3])
    xz = xz[keep]
    if len(xz) < 2:
        return xz, np.zeros(len(xz))
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))])
    if s[-1] < 15.0 or len(xz) < 3:
        return _resample(xz)
    f_xz, f_p = fillet_corners(*simplify(xz, s, 0.3), radius_m=10.0)
    out, param = smooth_centreline(f_xz, f_p, max_deviation_m=1.0, cutoff_m=30.0)
    return out, np.clip(np.maximum.accumulate(param), 0.0, s[-1])


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive index ranges of the True runs."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _box(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 3:
        return values.astype(float)
    pad = window // 2
    k = np.ones(2 * pad + 1) / (2 * pad + 1)
    return np.convolve(np.pad(values.astype(float), pad, mode="edge"), k, mode="valid")


def _pinned_profile(
    s: np.ndarray,
    samples: np.ndarray,
    target: np.ndarray,
    options: NetworkOptions,
) -> np.ndarray:
    """`road_profile` of DTM `samples` (N, K) with the stations where `target` is finite held
    on it (exactly, the correction spread over `PIN_TAPER_M`)."""
    pinned = np.isfinite(target)
    z_in = samples.copy()
    z_in[pinned] = target[pinned, None]
    w = np.where(pinned, 25.0, 1.0)
    usable = pinned | np.isfinite(samples).any(axis=1)
    if usable.sum() < 2:
        base = np.nanmean(target) if pinned.any() else 0.0
        return np.full(len(s), base)
    if len(s) >= 4:
        try:
            z = road_profile(
                s,
                z_in,
                np.where(usable, w, 0.0),
                source_resolution_m=options.source_resolution_m,
                max_grade=options.max_grade,
                max_vertical_curvature=options.max_vertical_curvature,
            )
        except ValueError:
            z = np.interp(s, s[usable], np.nanmedian(z_in[usable], axis=1))
    else:
        z = np.interp(s, s[usable], np.nanmedian(z_in[usable], axis=1))
    if pinned.any():
        r = np.where(pinned, target - z, 0.0)
        idx = np.flatnonzero(pinned)
        near = idx[np.clip(np.searchsorted(idx, np.arange(len(s))), 0, len(idx) - 1)]
        near2 = idx[np.clip(np.searchsorted(idx, np.arange(len(s))) - 1, 0, len(idx) - 1)]
        pick = np.where(np.abs(s[near] - s) < np.abs(s[near2] - s), near, near2)
        dist = np.abs(s - s[pick])
        z = z + r[pick] * (1.0 - _smoothstep(dist / PIN_TAPER_M))
    return z


# --------------------------------------------------------------------------------------------
# The network stage
# --------------------------------------------------------------------------------------------


def _quads(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Quad polygons (N - 1,) between two (N, 3) edge polylines, in XZ."""
    q = np.stack([a[:-1], a[1:], b[1:], b[:-1], a[:-1]], axis=1)[..., [0, 2]]
    polys = shapely.polygons(q)
    bad = ~shapely.is_valid(polys)
    if bad.any():
        polys[bad] = shapely.make_valid(polys[bad])
    return polys


def _union(geoms: Sequence[shapely.Geometry]) -> shapely.Geometry:
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return shapely.Polygon()
    return shapely.union_all(np.array(geoms, dtype=object))


def _mask_by_s(s: np.ndarray, ranges: Sequence[tuple[float, float]]) -> np.ndarray:
    """(N - 1,) True for segments whose midpoint lies in any [a, b]."""
    mid = 0.5 * (s[:-1] + s[1:])
    out = np.zeros(len(mid), bool)
    for a, b in ranges:
        out |= (mid >= min(a, b)) & (mid <= max(a, b))
    return out


@crew()
def build_network(
    model: RoadModel,
    ways: Sequence[NetWay],
    nodes: Sequence[NetNode] = (),
    *,
    route_nodes: Sequence[int] = (),
    route_segments: set[tuple[int, int]] = frozenset(),
    route_highway: Sequence[str] | None = None,
    route_oneway: np.ndarray | None = None,
    dtm: Callable[[np.ndarray], np.ndarray] | None = None,
    driving_side: str = "right",
    options: NetworkOptions | None = None,
    nodes_known: bool = True,
    route_way_id: np.ndarray | None = None,
    route_way_tags: Mapping[int, Mapping[str, str]] | None = None,
    urban: object | None = None,
    route_urban: np.ndarray | None = None,
    route_walks: tuple[np.ndarray, np.ndarray] | None = None,
    walks: object | None = None,
    width_fix: Callable | None = None,
    signs_seen: Sequence[SignSeen] = (),
    lights: SignalArms | None = None,
    fixes: Sequence[ControlFix] = (),
    route_lanes: object | None = None,
    photo_roads: PhotoRoads | None = None,
    curbs: CurbScan | None = None,
    route_paint: Sequence[PaintLine] | None = None,
    bare: Callable[[np.ndarray, np.ndarray], bool] | None = None,
    front: PavedFront | None = None,
    refuges: Sequence[shapely.Polygon] = (),
) -> RoadNetwork:
    """Build the network around the route `model` (see the module docstring).

    `ways` / `nodes`: OSM highway ways and tagged nodes in AC coordinates; `route_nodes` and
    `route_segments` (sorted node pairs): the OSM nodes and segments the route drives
    (including the real run-up and run-off); `route_highway` / `route_oneway`: the route's
    highway class and one-way flag (+1 legal, -1 against, 0 two-way) per station; `dtm(xz)`:
    bare-earth heights in AC Y. Returns the network with the route model (heights moved onto
    roundabout planes) and what it replaces on the route ribbon. `route_way_id` (N,) and
    `route_way_tags` (way id -> tags) let a divided road's two carriageways be paired
    (`geometry.divided`), so the median between them is built. `urban`
    (`geometry.streetscape.UrbanContext`) tells urban side roads from rural ones.
    `width_fix(xz, half_width, shoulder, curbed) -> half_width` corrects a paved side road's
    width from the aerial photo (`geometry.aerial_ground.side_width_fn`). `lights`: signals in
    the laser scan; `bare(xz, half_width)`: does a service road run through pavement
    (`geometry.plazas.bare_sides`)? `fixes`: what the user said of an intersection. `signs_seen`:
    photographed stop and yield signs and traffic lights; `route_lanes`: the route's lane
    layout (`geometry.lanes.RoadLanes`), for its stop lines; `route_paint`: its lines, which a
    turn lane's line joins (`RoadNetwork.turn_lines`). `front` tells where the boulevard is
    paved (`geometry.paved_front`). `refuges`: islands in the middle of a two-way street
    (`geometry.refuges`)."""
    from driftmaps.geometry import roundabouts as rbm

    options = options or NetworkOptions()
    n_st = len(model)
    route_highway = list(route_highway) if route_highway is not None else ["tertiary"] * n_st
    route_oneway = (
        np.asarray(route_oneway, np.int64) if route_oneway is not None else np.zeros(n_st, np.int64)
    )
    right_hand = driving_side == "right"
    graph = NetGraph(ways, set(route_segments), set(route_nodes))
    masks = RouteMasks.keep_all(n_st - 1)
    net = RoadNetwork(model=model, masks=masks, driving_side=driving_side)
    if not graph.ways or dtm is None:
        return net

    # Roundabouts first: they move the route onto their planes and hide its ribbon there.
    rbs = rbm.find_roundabouts(graph, driving_side)
    model, hidden = rbm.settle_route(model, rbs, dtm)
    net.model, net.roundabouts = model, rbs
    masks.hidden = hidden
    route_xz = model.centre[:, [0, 2]]
    route_tree = cKDTree(route_xz)
    route_bridge = np.asarray(model.bridge, bool).reshape(-1)
    if len(route_bridge) != len(route_xz):
        route_bridge = np.zeros(len(route_xz), bool)
    route_cl = CentreLine(route_xz, model.centre[:, 1], model.half_width, "route")
    planes = [rb.zone for rb in rbs]

    # ---- Side roads: chains, cut to the scenery radius ----------------------------------
    turning = {
        nd.id: nd for nd in nodes if nd.tags.get("highway") in ("turning_circle", "turning_loop")
    }
    sides: list[SideRoad] = []
    raw: list[dict] = []
    bridge_runs: list[tuple[int, int, int, np.ndarray, np.ndarray]] = []
    for ci, (chain_nodes, chain_ways, along) in enumerate(graph.chains(set(turning))):
        xz_osm = np.array([graph.coords[n] for n in chain_nodes])
        seg_len = np.linalg.norm(np.diff(xz_osm, axis=0), axis=1)
        if seg_len.sum() < 1.0:
            continue
        cum = np.concatenate([[0.0], np.cumsum(seg_len)])
        st, param = _smooth_chain(xz_osm)
        if len(st) < 2:
            continue
        seg_i = np.clip(np.searchsorted(cum, param, side="right") - 1, 0, len(chain_ways) - 1)
        way_ids = np.asarray(chain_ways)[seg_i]
        dist, _ = route_tree.query(st)
        inside = dist <= options.radius_m
        dead_end = any(
            len(graph.nbrs[n]) == 1 and n not in graph.route_nodes
            for n in (chain_nodes[0], chain_nodes[-1])
        )
        if dead_end and inside.any() and dist.max() <= options.radius_m + DEAD_END_REACH_M:
            inside[:] = True  # a cul-de-sac reaching into the radius: built whole, with its bulb
        if options.area is not None:  # free roam: everything in the box
            inside = options.area.inside(st, dead_end)
        _whole_arms(inside, st, [n in graph.route_nodes or n in graph.ring_nodes
                                 or len(graph.nbrs[n]) >= 3
                                 for n in (chain_nodes[0], chain_nodes[-1])])  # fmt: skip
        reached = inside.copy()
        deck = np.zeros(len(st), bool)
        for k, w in enumerate(way_ids.tolist()):  # a bridge is not ground: see `_decks`
            t = graph.ways[w].tags
            if options.area is not None and options.area.at_grade(graph.ways[w], graph):
                continue  # free roam
            deck[k] = t.get("bridge", "no") not in ("no", "")
            if deck[k] or t.get("tunnel", "no") not in ("no", ""):
                inside[k] = False
        for i0, i1 in _runs(deck & reached):
            bridge_runs.append((ci, i0, i1, st, way_ids))
        for i0, i1 in _runs(inside):
            if i1 - i0 < 1:
                continue
            piece = st[i0 : i1 + 1]
            whole = i0 == 0 and i1 == len(st) - 1
            connector = whole and all(  # e.g. a crossing road between two carriageways
                n in graph.route_nodes or n in graph.ring_nodes or len(graph.nbrs[n]) >= 3
                for n in (chain_nodes[0], chain_nodes[-1])
            )
            length = np.linalg.norm(np.diff(piece, axis=0), axis=1).sum()
            if length < (1.0 if connector else options.min_piece_m):
                continue
            raw.append(
                dict(
                    xz=piece,
                    ways=way_ids[i0 : i1 + 1],
                    along=np.asarray(along)[seg_i[i0 : i1 + 1]],
                    start_node=chain_nodes[0] if i0 == 0 else -1,
                    end_node=chain_nodes[-1] if i1 == len(st) - 1 else -1,
                    start_nb=chain_nodes[1],
                    end_nb=chain_nodes[-2],
                    chain=ci,
                    span=(i0, i1),
                    deck=(i0 > 0 and bool(deck[i0 - 1]), i1 < len(st) - 1 and bool(deck[i1 + 1])),
                )
            )

    def attach(node: int) -> tuple[str, int]:
        if node < 0:
            return ("cut", -1)
        if node in graph.ring_nodes:
            return ("ring", node)
        if node in graph.route_nodes:
            return ("route", node)
        if len(graph.nbrs[node]) >= 3:
            return ("road", node)
        return ("end", node)

    for r in raw:
        r["start"], r["end"] = attach(r["start_node"]), attach(r["end_node"])
        # Roads leaving the route or a ring start there (profiles are pinned from the start).
        rank = {"ring": 0, "route": 1, "road": 2, "end": 3, "cut": 4}
        r["flip"] = rank[r["end"][0]] < rank[r["start"][0]]
        if r["flip"]:
            for k in ("xz", "ways", "along"):
                r[k] = r[k][::-1]
            r["along"] = ~r["along"]
            r["start"], r["end"] = r["end"], r["start"]
            r["start_node"], r["end_node"] = r["end_node"], r["start_node"]
            r["start_nb"], r["end_nb"] = r["end_nb"], r["start_nb"]
            r["deck"] = r["deck"][::-1]
    if photo_roads is not None:  # their width, place and lines from the aerial photo
        photo_roads.fit_sides(raw, graph, route_tree, urban)

    # Profile order: outward from the route (roads attached to built ones come after them).
    order = sorted(
        range(len(raw)),
        key=lambda i: (
            {"ring": 0, "route": 0, "road": 1, "end": 2, "cut": 2}[raw[i]["start"][0]],
            i,
        ),
    )
    # DTM for all side roads in one go.
    models0 = []
    for r in raw:
        xz = r["xz"]
        tags = [graph.ways[w].tags for w in r["ways"].tolist()]
        width = _box(np.array([side_road_width(t) for t in tags]), 15)
        if r.get("fit") is not None:
            width = 2.0 * r["fit"].half
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))])
        centre = np.stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]], axis=1)
        m0 = RoadModel(
            s=s, centre=centre, half_width=width / 2, shoulder=0.0, centre_line=False, bridge=False
        )
        models0.append(m0)
    lat = np.array([-0.5, 0.0, 0.5])
    pts = [
        (
            m0.centre[:, None, [0, 2]]
            + (lat[None, :, None] * 2 * m0.half_width[:, None, None]) * m0.left[:, None, [0, 2]]
        ).reshape(-1, 2)
        for m0 in models0
    ]
    if pts:
        allz = np.asarray(dtm(np.concatenate(pts)), np.float64)
        bounds = np.cumsum([0] + [len(p) for p in pts])
    area_y = area_urban = None
    if options.area is not None and pts:  # free roam: all profiles solved together
        cut = [allz[a:b].reshape(-1, 3) for a, b in zip(bounds[:-1], bounds[1:], strict=True)]
        area_y = options.area.profiles(raw, models0, cut, route_cl, planes, graph)
        if urban is not None:
            area_urban = options.area.curbed(raw, models0, urban, graph)
    owners: list[CentreLine] = []
    built: dict[int, int] = {}
    curbed: list[np.ndarray | None] = [None] * len(raw)
    level: set[int] = set()  # roads with pavement right beside them, no shoulder
    if urban is not None:
        curbed = area_urban  # free roam
        if area_urban is None:
            curbed = _urban_flags(raw, models0, graph, urban, route_xz, route_urban)
        for k, (r, m0) in enumerate(zip(raw, models0, strict=True) if bare is not None else ()):
            # a plaza's own road, pavement on both sides in the photo: no curbs, no boulevard
            t = graph.ways[int(r["ways"][len(r["ways"]) // 2])].tags
            if t.get("highway") == "service" and curbed[k] is not None and curbed[k].any() and (
                    bare(m0.centre[:, [0, 2]], m0.half_width)):  # fmt: skip
                curbed[k] = np.zeros(len(m0), bool)
                level.add(k)
        for k, r in enumerate(raw):  # its asphalt ends at the grass, as the laser scan shows
            if curbed[k] is not None and getattr(r.get("fit"), "no_curb", False):
                curbed[k] = np.zeros(len(models0[k]), bool)
    for i in order:
        r, m0 = raw[i], models0[i]
        xz = m0.centre[:, [0, 2]]
        samples = allz[bounds[i] : bounds[i + 1]].reshape(-1, 3)
        target = np.full(len(xz), np.nan)
        d_r, h_r = route_cl.project(xz, 30.0)
        # A side road under a route bridge passes beneath it: only an at-grade crossing (or
        # its junction) pins the profile to the route's height.
        on_route = (d_r <= 0.3) & ~route_bridge[route_tree.query(xz)[1]]
        target[on_route] = h_r[on_route]
        for z in planes:
            inz = z.distance(xz) <= 0.0
            target[inz] = z.height(xz[inz])
        for o in owners if area_y is None else ():
            d_o, h_o = o.project(xz, 30.0)
            hit = (d_o <= 0.0) & ~np.isfinite(target)
            target[hit] = h_o[hit]
        y = area_y[i] if area_y is not None else _pinned_profile(m0.s, samples, target, options)
        tags = graph.ways[int(r["ways"][len(r["ways"]) // 2])].tags
        paved = surface_class(tags) == "asphalt"
        hw_cls = _base_class(tags.get("highway", ""))
        rural = (
            tags.get("sidewalk", "no") in ("no", "none", "") and hw_cls in _RURAL_SHOULDER_CLASSES
        )
        shoulder = (
            options.shoulder_m if (rural and paved) else (0.5 if hw_cls != "service" else 0.3)
        )
        urban_flags = curbed[i]
        if urban_flags is not None and paved and float(np.mean(urban_flags)) > 0.5:
            shoulder = 0.0  # curbed: the urban section takes the shoulder's place
        if i in level:
            shoulder = 0.0
        if getattr(r.get("fit"), "no_curb", False):
            shoulder = NO_CURB_SHOULDER_M
        ow = is_oneway(tags)
        along = bool(r["along"][len(r["along"]) // 2])
        oneway = 0 if ow == 0 else (ow if along else -ow)
        lanes_raw = tags.get("lanes", "").split(";")[0].strip()
        lanes = int(lanes_raw) if lanes_raw.isdigit() else (1 if oneway else 2)
        centre_line = (
            paved
            and oneway == 0
            and lanes >= 2
            and (hw_cls in _EDGE_LINE_CLASSES or lanes_raw.isdigit())
        )
        half = m0.half_width
        if width_fix is not None and paved:
            half = width_fix(xz, half, shoulder, shoulder == 0.0 and urban_flags is not None)
            if r.get("fit") is not None:
                half = np.where(r["fit"].measured, m0.half_width, half)
        m = RoadModel(
            s=m0.s,
            centre=np.stack([xz[:, 0], y, xz[:, 1]], axis=1),
            half_width=half,
            shoulder=shoulder,
            centre_line=centre_line,
            bridge=False,
        )
        sr = SideRoad(
            index=len(sides),
            model=m,
            tags=dict(tags),
            way_ids=np.asarray(r["ways"], np.int64),
            oneway=oneway,
            paved=paved,
            shoulder=shoulder,
            start=r["start"],
            end=r["end"],
            start_node=r["start_node"],
            end_node=r["end_node"],
            start_nb=r["start_nb"],
            end_nb=r["end_nb"],
        )
        sr.urban = urban_flags
        sr.fit = r.get("fit")
        sr.along = along
        built[i] = sr.index
        sides.append(sr)
        owners.append(CentreLine(xz, y, m0.half_width, f"side{sr.index}"))
    _meet_widths(sides)
    net.side_roads = sides
    ends = {}  # (chain, station) -> the side road piece that ends there, and which end
    for i, k in built.items():
        c, (i0, i1) = raw[i]["chain"], raw[i]["span"]
        flip = raw[i]["flip"]
        ends[(c, i0)] = (k, "end" if flip else "start")
        ends[(c, i1)] = (k, "start" if flip else "end")
    net.decks = _decks(bridge_runs, ends, sides, model, route_bridge, route_tree)
    kept_station = np.concatenate([~hidden, [False]]) | np.concatenate([[False], ~hidden])
    # The deck is not the ground: network surfaces under a route bridge keep their own
    # heights (a valley road passing beneath it, not one lifted to the deck).
    kept_station &= ~route_bridge
    pieces = [
        CentreLine(route_xz[a : b + 1], model.centre[a : b + 1, 1], model.outer[a : b + 1])
        for a, b in _runs(kept_station)
        if b > a
    ]
    height = HeightField(pieces, owners, planes)
    if options.area is not None:  # free roam
        height = options.area.height_field(pieces, planes)
    net.height = height

    # ---- Polygons ---------------------------------------------------------------------
    route_left = road_columns(model, model.half_width)
    route_right = road_columns(model, -model.half_width)
    left_outer = road_columns(model, model.outer)
    right_outer = road_columns(model, -model.outer)
    asphalt_q = _quads(route_left, route_right)
    sh_left_q = _quads(left_outer, route_left)
    sh_right_q = _quads(route_right, right_outer)

    carriage: list[shapely.Geometry] = []
    shoulders: list[shapely.Geometry] = []
    loop_islands: list[shapely.Geometry] = []  # turning loops' central islands
    edges: list[tuple[np.ndarray, np.ndarray]] = []
    for sr in sides:
        m = sr.model
        le, ri = road_columns(m, m.half_width), road_columns(m, -m.half_width)
        edges.append((le, ri))
        # Simplified (4 cm): built from 1 m quads, the outline has a vertex every metre.
        poly = footprint_polygon(le, ri).simplify(POLY_SIMPLIFY_M)
        if sr.end[0] == "end" and options.turning_circles:
            bulb = _bulb(sr, turning, nodes_known, _room_at_end(sr, sides, model))
            if bulb is not None:
                poly = _union([poly, bulb])
                tc = turning.get(sr.end[1])
                if tc is not None and tc.tags.get("highway") == "turning_loop":
                    end = sr.model.centre[-1, [0, 2]]
                    loop_islands.append(shapely.Point(end).buffer(TURNING_LOOP_ISLAND_M, 16))
        if curbs is not None and sr.paved and sr.highway in ELBOW_CLASSES:
            green = None if photo_roads is None else photo_roads._green
            for at in elbow.bends(sr.xz):
                bulb = elbow.bulb(curbs, poly, sr.xz, m.half_width, at, green)
                if bulb is not None:
                    poly = _union([poly, bulb])
        if (
            sr.start_node >= 0
            and sr.start_node == sr.end_node
            and sr.highway in ("residential", "living_street", "unclassified")
            and sr.length <= LOOP_CULDESAC_MAX_M
        ):
            # A small closed loop at a street's end: a cul-de-sac mapped round its island.
            ring = shapely.Polygon(sr.xz).buffer(0)
            isl = ring.buffer(-float(np.max(sr.model.half_width)) - 0.3, quad_segs=8)
            if not isl.is_empty and isl.area >= MIN_LOOP_ISLAND_M2:
                loop_islands.append(isl)
                # (paved up to it, whatever becomes of the road's outer edge)
                poly = _union([poly, ring])
        carriage.append(poly)
        if sr.shoulder > 0:
            lo, ro = road_columns(m, m.outer), road_columns(m, -m.outer)
            sh = _union([footprint_polygon(lo, le), footprint_polygon(ri, ro)])
            # Grown into the carriageway, then cut by it: the two share one edge exactly.
            sh = _union([sh.simplify(POLY_SIMPLIFY_M), poly.buffer(0.06)]).difference(poly)
            if sr.end[0] == "end":
                sh = _union([sh, poly.buffer(sr.shoulder, quad_segs=6).difference(poly)])
            shoulders.append(sh)
        else:
            shoulders.append(shapely.Polygon())

    # A side road leaving the route carries on straight back through its node onto the route:
    # where the route's smoothed line cuts a corner (it turns off a road that goes on), the
    # node lies off the route's ribbon and the road it turned off would stop short of it.
    for sr in sides:
        for end, (kind, _) in (("start", sr.start), ("end", sr.end)):
            if kind != "route":
                continue
            m = sr.model
            p = m.centre[0 if end == "start" else -1, [0, 2]]
            d = m.forward[0 if end == "start" else -1, [0, 2]] * (1.0 if end == "start" else -1.0)
            d = d / max(np.linalg.norm(d), 1e-9)
            _, i = route_tree.query(p)
            hw = float(m.half_width[0 if end == "start" else -1])
            at_end = i in (0, len(model.centre) - 1)
            ext = _back_to_the_route(p, d, hw, model.centre[i, [0, 2]], at_end)
            carriage[sr.index] = _union([carriage[sr.index], ext])

    # ---- Junctions ----------------------------------------------------------------------
    by_node: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for sr in sides:
        for end, (kind, node) in (("start", sr.start), ("end", sr.end)):
            if kind in ("route", "road"):
                by_node[node].append((sr.index, end))
    junctions: list[Junction] = []
    for node in sorted(by_node):
        legs = by_node[node]
        xz = graph.coords[node]
        on_route = node in graph.route_nodes
        if not on_route and len(legs) < 2:
            continue
        rs = None
        if on_route:
            _, i = route_tree.query(xz)
            rs = float(model.s[i])
        junctions.append(Junction(node, xz, rs, legs))
    hidden_seg = masks.hidden
    here = _RoadsHere(
        sides, carriage, model, route_highway, route_oneway, asphalt_q, hidden_seg, route_way_id,
        route_way_tags, set(route_segments), graph.coords, route_lanes, driving_side == "right",
    )  # fmt: skip
    curbed_corners: list[Junction] = []
    for j in junctions:
        disc = shapely.Point(j.xz).buffer(40.0, quad_segs=16)
        parts = [carriage[k].intersection(disc) for k, _ in j.legs]
        if j.route_s is not None:
            i = model.index_at(j.route_s)
            lo, hi = max(0, i - 50), min(n_st - 1, i + 50)
            local = asphalt_q[lo:hi][~hidden_seg[lo:hi]]
            route_local = _union(list(local)) if len(local) else shapely.Polygon()
            radii = [corner_radius(route_highway[i], sides[k].highway) for k, _ in j.legs]
        else:
            route_local = shapely.Polygon()
            hws = [sides[k].highway for k, _ in j.legs]
            radii = [corner_radius(a, b) for a in hws for b in hws if a is not b] or [9.0]
        j.radius = max(radii)
        u = _union([*parts, route_local])
        if u.is_empty:
            continue
        two_way = not any(sides[k].oneway for k, _ in j.legs) and not (
            j.route_s is not None and route_oneway[model.index_at(j.route_s)]
        )
        # (a long gore belongs to a ramp, not to a driveway off one half of a divided street)
        bounded = two_way or any(sides[k].highway == "service" for k, _ in j.legs)
        fill = _corner_fill(u, np.asarray(j.xz, float), j.radius, bounded).intersection(disc)
        legs = _legs(j, here)
        outside = _outside_sector(legs)  # the through road's far side: no curb return there
        keep = [
            p
            for p in _polygons(fill, 0.05)
            if any(p.distance(q) < 0.05 for q in parts if not q.is_empty)
            and not (outside is not None and _in_sector(p.centroid.coords[0], j.xz, outside))
        ]
        j.fillets = _union(keep)
        sh = max([sides[k].shoulder for k, _ in j.legs] + [0.0])
        curbed = any(
            sides[k].urban is not None and float(np.mean(sides[k].urban)) > 0.5 for k, _ in j.legs
        ) or (j.route_s is not None and route_urban is not None and len(route_urban) == n_st
              and bool(route_urban[model.index_at(j.route_s)]))  # fmt: skip
        if curbed and not j.fillets.is_empty:
            curbed_corners.append(j)
        # Gravel round the corner, like the roads (a curbed corner has the curb there).
        if sh > 0 and not curbed and not j.fillets.is_empty:
            shoulders.append(j.fillets.buffer(sh, quad_segs=8).difference(u))
    net.junctions = junctions
    net.curbed_nodes = frozenset(j.node for j in curbed_corners)

    # ---- Roundabouts ----------------------------------------------------------------------
    rb_parts = [
        rbm.build_roundabout(
            rb,
            model=model,
            hidden=hidden_seg,
            route_quads=(asphalt_q, sh_left_q, sh_right_q),
            sides=sides,
            carriage=carriage,
            graph=graph,
            height=height,
            driving_side=driving_side,
            route_oneway=route_oneway,
        )
        for rb in rbs
    ]

    # ---- Divided roads: the median between two carriageways ---------------------------------
    connectors = _connectors(sides, route_oneway, model)
    bay_paint: list[shapely.Geometry] = []
    if options.area is not None:  # free roam
        side_paint = {sr.index: options.area.side_paint(sr, right_hand, graph) for sr in sides}
    else:
        side_paint = {sr.index: [(sr, _side_paint(sr, right_hand))] for sr in sides}
    road_lines = _white_lines([(model, route_paint or ()),
                               *((q.model, p) for v in side_paint.values() for q, p in v)])
    medians = _medians(
        model, hidden_seg, route_oneway, route_way_id, route_way_tags, sides, asphalt_q,
        _union([*carriage, *(j.fillets for j in junctions), *(p.pavement for p in rb_parts)]),
        islands=_union([*(isl for p in rb_parts for isl, _ in p.islands), *loop_islands]),
        connectors=connectors, photo=photo_roads, bay_paint=bay_paint,
        carriage=carriage, rings=_union([p.pavement for p in rb_parts]),
        road_lines=road_lines, turn_lines=net.turn_lines, photo_arrows=net.photo_arrows,
    )  # fmt: skip
    painted = _union([p for p, kind in medians if kind == "paved"]).buffer(0.06)
    medians = [(p, kind) for p, kind in medians if kind != "paved"]
    net.intersections = _plan_intersections(
        junctions, here, graph, connectors, nodes, signs_seen, route_urban,
        photo_roads.mouth if photo_roads is not None else None, lights, fixes,
    )  # fmt: skip
    if photo_roads is not None:
        _photo_corners(net.intersections, junctions, sides, carriage, asphalt_q[~hidden_seg],
                       photo_roads.pixels)  # fmt: skip
    _even_sides(net.intersections, junctions, sides, carriage, asphalt_q[~hidden_seg])
    if photo_roads is not None:
        net.walk_ends = walk_ends.of([a for x in net.intersections for a in x.arms],
                                     photo_roads.pixels)  # fmt: skip
    route_cut, stand, as_left = shapely.Polygon(), {}, {}
    net.photo_pixels = None
    if photo_roads is not None:  # (`photo`: what can go to another process)
        net.photo_pixels = getattr(photo_roads, "photo", photo_roads.pixels)
    net.curbs = curbs
    net.verges = _verge_lines(model, getattr(photo_roads, "route_fit", None), sides)
    if photo_roads is not None or curbs is not None:
        route_cut, stand = _photo_outline(
            net.intersections, junctions, net.curbed_nodes, sides, carriage,
            asphalt_q[~hidden_seg], net.photo_pixels, curbs, [p for p, _ in medians], net.verges,
            ends=net.walk_ends, left=as_left,
        )  # fmt: skip
        seen = getattr(photo_roads, "curb_points", ())
        if curbs is not None and seen:
            road = _union([*carriage, *asphalt_q[~hidden_seg],
                           *(j.fillets for j in junctions if j.fillets is not None)])
            bridge = np.asarray(model.bridge, bool)
            bridge = asphalt_q[bridge[:-1] | bridge[1:]]  # (its railing is no curb)
            keep = _union([*(p for p, _ in medians), *(p.pavement for p in rb_parts),
                           _union([*bridge, *(d.polygon for d in net.decks)]).buffer(8.0)])
            road = road.difference(route_cut).buffer(0.1).buffer(-0.1)
            places = _off_their_curbs(np.concatenate(seen), road, net.intersections, keep,
                                      net.verges)  # fmt: skip
            if places:
                route_cut, _ = _photo_outline(
                    net.intersections, junctions, net.curbed_nodes, sides,
                    carriage, asphalt_q[~hidden_seg], net.photo_pixels, curbs,
                    [p for p, _ in medians], net.verges, between=places, cut=route_cut,
                )  # fmt: skip
        if as_left:  # (the next intersection's corners may have moved one that was right)
            route_cut, again = _photo_outline(
                net.intersections, junctions, net.curbed_nodes, sides, carriage,
                asphalt_q[~hidden_seg], net.photo_pixels, curbs, [p for p, _ in medians],
                net.verges, ends=net.walk_ends, left=as_left, cut=route_cut,
            )  # fmt: skip
            stand.update(again)
        if curbs is not None:
            route_cut = _no_swings(
                net, junctions, sides, carriage, asphalt_q[~hidden_seg], model, medians, route_cut,
                lambda places, cut: _photo_outline(
                    net.intersections, junctions, net.curbed_nodes, sides,
                    carriage, asphalt_q[~hidden_seg], net.photo_pixels, curbs,
                    [p for p, _ in medians], net.verges, between=places, cut=cut)[0],
            )  # fmt: skip
    if photo_roads is not None:
        for x, own in lane_walks.find(net.intersections, sides, photo_roads.pixels):
            x.lane_walks.append(own)
    medians, nose_fill = _cut_noses(medians, net.intersections)
    if refuges:
        near = _union([ix.refuge_cut(a) for x in net.intersections for a in x.arms])
        whole = _union(list(refuges)).difference(_union([near, *(p for p, _ in medians)]))
        medians += [(q, "raised_concrete") for q in _polygons(whole, 0.05)
                    if q.area >= REFUGE_LEAST_M2]  # fmt: skip
    corners = corner_islands(
        graph.ways.values(), _union([*carriage, *asphalt_q[~hidden_seg]]),
        photo_roads.ground if photo_roads is not None else None,
    )  # fmt: skip
    boxes = _union([ix.box_of(x) for x in net.intersections])
    corners = [(p, kind) for p, kind in corners if not boxes.contains(p.centroid)]
    if corners:
        whole = _union([*(p for p, _ in medians), *loop_islands, *(p.pavement for p in rb_parts)])
        medians += [(q, kind) for p, kind in corners for q in _polygons(p.difference(whole), 0.05)
                    if q.area >= REFUGE_LEAST_M2]  # fmt: skip
    old_medians, sure = shapely.Polygon(), []
    if curbs is not None:
        old_medians = _union([p for p, k in medians if k != "grass"])
    # The middle of a divided road's junction box, between its connectors: asphalt too.
    box_fill = _box_fill(sides, carriage, junctions, connectors, asphalt_q[~hidden_seg])
    if stand:
        stand = _in_the_road(list(stand.values()), _union([box_fill,
            *carriage, *(j.fillets for j in junctions if j.fillets is not None),
            *(p.pavement for p in rb_parts),
            _union(list(asphalt_q[~hidden_seg])).difference(route_cut), *(p for p, _ in medians),
        ]))  # fmt: skip
        paved = [*carriage, *(j.fillets for j in junctions if j.fillets is not None),
                 *asphalt_q[~hidden_seg]]  # fmt: skip
        loop_islands = _loops_as_scanned(
            loop_islands, stand + _loops_apart(loop_islands, stand, paved, curbs)
        )
        own = _union([*loop_islands, *(p.pavement for p in rb_parts)])
        medians = _islands_as_scanned(
            medians, stand, own, _union([*carriage, *asphalt_q[~hidden_seg]]),
            photo_roads.ground if photo_roads is not None else None, sure)  # fmt: skip
        if photo_roads is not None:
            whole = _union([*carriage, *(j.fillets for j in junctions), *asphalt_q[~hidden_seg],
                            *(p for p, _ in medians)]).buffer(0.1).buffer(-0.1)  # fmt: skip
            free = [p for _, found in stand for p in found]
            for x, own in lane_walks.find_beside(
                net.intersections, free, whole, photo_roads.pixels
            ):
                x.lane_walks.append(own)
    if curbs is not None:
        medians = _whole_medians(medians, curbs)
        known = _union(sure) if sure else None
        medians = [(q, k) for p, k in medians
                   for q in ([p] if k == "grass" else median_sides.as_standing(p, curbs, known))]
    if bay_paint:  # a turn lane's line ends where the median does
        mouths = _union([ix.nose_cut(a) for x in net.intersections for a in x.arms if a.divided])
        bay_paint = [q for g in bay_paint if not (q := g.difference(mouths)).is_empty]
        net.turn_paint = list(bay_paint)
    raised = [(p, k) for p, k in medians if k != "grass"]

    # ---- What replaces the route's shoulders and lines ------------------------------------
    islands = [isl for p in rb_parts for isl, _ in p.islands] + loop_islands
    islands += [p for p, _ in raised]
    islands_all = _union(islands)
    # (what a median had too much of is road)
    old_medians = old_medians.difference(_union([islands_all, *(p for p, _ in medians)]))
    box_fill = _union([box_fill, nose_fill, painted, old_medians.buffer(0.06)])
    paved_raw = _union(
        [*carriage, *(j.fillets for j in junctions), *(p.pavement for p in rb_parts), box_fill]
    )
    slits = _slits(net.intersections, paved_raw, asphalt_q[~hidden_seg], islands_all, route_cut)
    slits = _union([slits, _beside_islands(_union([paved_raw, slits]), islands_all,
                                           asphalt_q[~hidden_seg])])  # fmt: skip
    slits = _union([slits, _thin_holes(_union([paved_raw, slits]), islands_all,
                                       asphalt_q[~hidden_seg], route_cut)])  # fmt: skip
    box_fill, paved_raw = _union([box_fill, slits]), _union([paved_raw, slits])
    cover = _union([paved_raw, islands_all])
    if not route_cut.is_empty:  # (over the edge: the route's own curb ends there)
        cover = _union([cover, route_cut.buffer(0.3)])
        net.route_cut = route_cut
    near = np.zeros(n_st - 1, bool)
    if not cover.is_empty:
        mids = 0.5 * (route_xz[:-1] + route_xz[1:])
        near = shapely.dwithin(cover, shapely.points(mids), float(model.outer.max()) + 3.0)
    # A road down in the valley passes under a bridge: it opens nothing in the bridge's edge.
    on_deck = route_bridge[:-1] | route_bridge[1:]
    cover_deck = cover
    if on_deck.any():
        below = _roads_below(sides, model, route_bridge, junctions)
        cover_deck = _union([paved_raw.difference(below), islands_all])
    removed = {}
    for side, quads in (("left", sh_left_q), ("right", sh_right_q)):
        gone = np.zeros(n_st - 1, bool)
        idx = np.flatnonzero(near & ~hidden_seg)
        if len(idx):
            area = shapely.area(shapely.intersection(quads[idx], cover))
            if on_deck[idx].any():
                at = on_deck[idx]
                area[at] = shapely.area(shapely.intersection(quads[idx[at]], cover_deck))
            # An urban section ends where the corner's curve leaves the road's edge: any later
            # and its curb meets the corner's with a jog.
            share = np.full(len(idx), 0.05)
            if route_urban is not None and len(route_urban) == n_st:
                share[(route_urban[:-1] & route_urban[1:])[idx]] = 0.003
            gone[idx] = area > share * np.maximum(shapely.area(quads[idx]), 1e-9)
        removed[side] = gone
    masks.shoulder_left = ~(removed["left"] | hidden_seg)
    masks.shoulder_right = ~(removed["right"] | hidden_seg)
    grow = np.ones(3, bool)
    masks.edge_left = ~(np.convolve(removed["left"], grow, "same") > 0) & ~hidden_seg
    masks.edge_right = ~(np.convolve(removed["right"], grow, "same") > 0) & ~hidden_seg
    masks.centre = ~hidden_seg.copy()

    # ---- Final surfaces ---------------------------------------------------------------------
    near_idx = np.flatnonzero(near & ~hidden_seg)
    route_kept = _union(list(asphalt_q[near_idx]))
    kept_sh = [
        q
        for q, k in zip(
            np.concatenate([sh_left_q[near_idx], sh_right_q[near_idx]]),
            np.concatenate([masks.shoulder_left[near_idx], masks.shoulder_right[near_idx]]),
            strict=True,
        )
        if k
    ]
    route_sh_kept = _union(kept_sh)
    route_useg = (
        route_urban[:-1] & route_urban[1:]
        if route_urban is not None and len(route_urban) == n_st
        else np.zeros(n_st - 1, bool)
    )
    rural_idx = near_idx[~route_useg[near_idx]]  # an urban section is not paved over
    gone_sh = [
        q
        for q, g in zip(
            np.concatenate([sh_left_q[rural_idx], sh_right_q[rural_idx]]),
            np.concatenate([removed["left"][rural_idx], removed["right"][rural_idx]]),
            strict=True,
        )
        if g
    ]
    # The asphalt goes on a little under the islands' curbs: their outlines are drawn again by
    # the curb's own mesh, and a hairline between the two would show the sky.
    blockers = _union([route_kept, route_sh_kept, islands_all.buffer(-ISLAND_TUCK_M)])
    paved_all = only_areas(_union([paved_raw, *gone_sh]).difference(blockers))
    # (the corners' curves come with a point every few millimetres, which every later step and
    # the meshes would carry along; the strips of `_seam_strips` lie under what is left open)
    paved_all = only_areas(shapely.make_valid(paved_all.simplify(OUTLINE_M)))
    if curbs is not None:
        paved_all, route_cut = _no_threads(
            paved_all, asphalt_q[~hidden_seg], route_cut, islands_all
        )
        if not route_cut.is_empty:
            net.route_cut = route_cut
    unpaved = _union([c for c, sr in zip(carriage, sides, strict=True) if not sr.paved])
    paved_hard = _union(
        [
            *(c for c, sr in zip(carriage, sides, strict=True) if sr.paved),
            *(j.fillets for j in junctions),
            *(p.pavement for p in rb_parts),
            *gone_sh,
            box_fill,
        ]
    )
    gravel_road = unpaved.difference(only_areas(paved_hard)).intersection(paved_all)
    asphalt = only_areas(paved_all.difference(gravel_road))
    shoulder_all = only_areas(_union(shoulders).difference(_union([paved_all, blockers])))
    # Acute notches where the network meets the route (or itself) are filled with gravel: the
    # terrain's triangulation cannot follow a boundary into a sliver that thin. Beside a curbed
    # road the gutter and curb fill them (gravel there was a brown patch in the curb of every
    # corner).
    route_foot_near = _union(
        list(asphalt_q[near_idx]) + list(sh_left_q[near_idx]) + list(sh_right_q[near_idx])
    )
    whole = _union([route_foot_near, paved_all, shoulder_all, islands_all])
    notch = whole.buffer(NOTCH_FILL_M, quad_segs=4).buffer(-NOTCH_FILL_M, quad_segs=4)
    network_area = _union([paved_all, shoulder_all])
    curbed_roads = _union([
        *asphalt_q[near_idx[route_useg[near_idx]]],
        *(c for c, sr in zip(carriage, sides, strict=True) if sr.paved and sr.shoulder == 0.0),
        *(j.fillets for j in curbed_corners),
    ])  # fmt: skip
    fill = [
        p
        for p in _polygons(notch.difference(whole), 0.02)
        if p.area <= NOTCH_MAX_M2 and p.distance(network_area) < 0.01
        and p.distance(curbed_roads) > 0.01
    ]
    if options.area is not None:  # free roam: on curbed streets the curb fills them
        curbed = _union([c for c, sr in zip(carriage, sides, strict=True)
                         if sr.urban is not None and float(np.mean(sr.urban)) > 0.5])  # fmt: skip
        fill = [p for p in fill if p.distance(curbed) > 1.0]
    shoulder_all = _union([shoulder_all, *fill])

    net.lawn_walks = _lawn_walks(sides, walks)
    # ---- The urban section around curbed roads (geometry.streetscape) ---------------------
    bands, urban_base = _urban_section(
        sides, carriage, junctions, model, route_useg, near, hidden_seg, asphalt_q,
        sh_left_q, sh_right_q, masks, _union([paved_all, islands_all, shoulder_all]), walks,
        net.decks,
        () if options.area is None else [p.pavement for p in rb_parts],  # free roam
        route_oneway,
        _open_ends(sides, carriage, {built[i] for i in level if i in built}, by_node, bare,
                   route_kept, {j.node: j.fillets for j in junctions if j.fillets is not None})
        if bare is not None else None,
        route_cut, route_walks,
    )  # fmt: skip
    gap = _urban_gap(
        sh_left_q, sh_right_q, removed, near_idx[route_useg[near_idx]],
        _union([paved_all, islands_all, shoulder_all, route_kept, route_sh_kept,
                *bands.values()]),
    )  # fmt: skip
    if not gap.is_empty:
        bands["boulevard"] = _union([bands.get("boulevard"), gap])
    corners_hard = _union([ix.corner_ground(x) for x in net.intersections])
    if route_useg.any() and not corners_hard.is_empty:
        shapely.prepare(corners_hard)
        for name, sign in (("hard_left", 1.0), ("hard_right", -1.0)):
            at = route_xz + sign * model.left[:, [0, 2]] * (
                model.half_width + BOULEVARD_MID_M)[:, None]  # fmt: skip
            at = 0.5 * (at[:-1] + at[1:])
            setattr(masks, name, shapely.contains_xy(corners_hard, at[:, 0], at[:, 1]))
    if bands.get("boulevard") is not None:  # concrete, not grass, beside the crosswalks
        hard_part = bands["boulevard"].intersection(corners_hard)
        if not hard_part.is_empty:
            bands["boulevard"] = bands["boulevard"].difference(corners_hard)
            bands["walk"] = _union([bands.get("walk"), *_polygons(hard_part, MIN_PIECE_M2)])
        if bands.get("path") is not None:
            corner = bands["path"].intersection(corners_hard)
            bands["path"] = bands["path"].difference(corners_hard)
            bands["walk"] = _union([bands.get("walk"), *_polygons(corner, MIN_PIECE_M2)])
    own_walk = list(asphalt_q[route_useg & ~hidden_seg])  # (the route's, not in `bands`)
    if route_walks is not None:
        main = SimpleNamespace(model=model, xz=route_xz)
        own_walk = [
            _beside_strip(main, sign, a, b, model.half_width + 1.0)
            for walk, sign in zip(route_walks, (1.0, -1.0), strict=True)
            for a, b in _runs(np.asarray(walk, bool)) if b > a
        ]  # fmt: skip
    _no_scraps(bands, paved_all, _union(own_walk))
    if front is not None:
        _pave_front(front, bands, model, route_useg & ~hidden_seg, masks)
    net.urban_bands, net.urban_base, net.route_urban_seg = bands, urban_base, route_useg
    net.paved = _union([paved_all, islands_all, *bands.values()])
    net.islands = islands
    net.medians = [p for p, _ in medians]
    net.polygons = {
        "asphalt": asphalt,
        "gravel": _union([gravel_road, shoulder_all]),
        "islands": islands_all,
        "urban": _union(list(bands.values())),
    }
    net.route_columns = (route_left, route_right, left_outer, right_outer)
    if curbs is not None and bands:
        _open_lots(net, _union([paved_all, islands_all]))

    batch = Batcher(options.batch_m)
    meshes: list[MeshData] = []
    hard: list[np.ndarray] = []  # the asphalt's triangles, for the paint on it
    urban_meshes: list[MeshData] = []  # their outer edges: terrain edge points every 2.5 m

    def add(
        key: str,
        geom: shapely.Geometry,
        lift: float = 0.0,
        tile: float = 4.0,
        cell: float | None = None,
        seg: float = 1.5,
    ) -> None:
        for poly in _polygons(geom, MIN_PIECE_M2):
            mesh = mesh_polygon(
                poly, height, cell_m=cell or options.cell_m, uv_tile_m=tile, lift=lift, seg_m=seg
            )
            if mesh is not None:
                batch.add(key, mesh)
                if lift == 0.0:
                    meshes.append(mesh)
                if key == "asphalt":
                    hard.append(mesh.positions[mesh.triangles])

    add("asphalt", asphalt)
    add("gravel", gravel_road, tile=2.0)
    add("gravel", shoulder_all, tile=2.0, cell=6.0, seg=4.0)  # thin strips: few vertices
    for p in rb_parts:
        for key, mesh in p.meshes:
            batch.add(key, mesh)
            meshes.append(mesh)
    for isl in loop_islands:
        for key, mesh in rbm.island_meshes(isl, height, options.cell_m):
            batch.add(key, mesh)
            meshes.append(mesh)
    if bands:  # meshed now for the terrain's edge points; again after the driveways
        upieces, umeshes = urban_section_meshes(net, _union(net.lot_mouths), options)
        net.urban_pieces = upieces
        urban_meshes = umeshes
    for isl, kind in raised:  # curbed medians: drivable over the curb, no hidden walls
        top = "island_concrete" if kind == "raised_concrete" else "island_grass"
        bed = None
        if photo_roads is not None:
            bed = brick_bed(isl, asphalt, photo_roads.pixels)
            if bed is not None:
                top = "island_concrete"
            elif bricked(isl, asphalt, photo_roads.pixels):
                top = "island_brick"
        for key, mesh in rbm.island_meshes(isl, height, options.cell_m, top=top, bed=bed):
            batch.add(key, mesh)
            meshes.append(mesh)
    ground = _union([net.paved, shoulder_all, route_foot_near])
    strips = _seam_strips([asphalt, islands_all, urban_base], ground)
    add("seam", strips, lift=-SEAM_DROP_M, cell=6.0, seg=3.0)

    # ---- Junction control, stop bars, lines -------------------------------------------------
    items: list[PlannedItem] = []
    stop_paint: list[shapely.Geometry] = []
    stop_bars: list[shapely.Geometry] = []
    stop_yellow: list[shapely.Geometry] = []
    paved_walks: list[tuple] = []  # (material key, polygon, start, along, across, wide)
    side_cut: dict[tuple[int, str], float] = {}  # centre line ends at the stop bar
    centre_off: list[tuple[float, float]] = []
    route_hard = [q.buffer(0.63) if u else q for q, u in zip(
        asphalt_q[near_idx], route_useg[near_idx], strict=True)]  # fmt: skip
    keep_off = _union([paved_all, shoulder_all, *route_hard,
                       *(g for k, g in bands.items() if k not in ("boulevard", "front"))])
    shapely.prepare(keep_off)
    medians_up = ix.medians_of(_union([p for p, _ in raised]))
    for x in net.intersections:
        items += _intersection_items(x, sides, right_hand, keep_off, route_urban)
        _intersection_lines(x, model, side_cut, centre_off)
        if not options.stop_bars:
            continue
        # A corner's curve can reach into the next road's mouth: the smaller road keeps its
        # crosswalk, the bigger road's ends there.
        laid = shapely.Polygon()
        walks: list[tuple[object, shapely.Geometry]] = []
        for arm in sorted(x.arms, key=lambda a: ix.highway_rank(a.highway)):
            corners = [j.fillets for j in junctions if j.node in x.nodes]
            pave = _union([*(lg.poly for lg in arm.legs), nose_fill, *corners])
            walk = ix.crosswalk_polygons(arm, pave.difference(laid))
            if arm.crosswalk in ix.PAVED_WALKS:
                paved_walks += [(f"walk_{arm.crosswalk}", g, *_walk_axes(arm)) for g in walk]
            else:
                stop_paint += walk
            if walk:
                walks.append((arm, shapely.union_all(walk).convex_hull.buffer(0.4)))
                laid = laid.union(walks[-1][1])
        for arm in x.arms:
            if arm_rules(arm, x.kind).stop_line:  # never over the next road's crosswalk
                other = [g for a, g in walks if a is not arm]
                corners = [j.fillets for j in junctions if j.node in x.nodes]
                pave = _union([*(lg.poly for lg in arm.legs), nose_fill, *corners])
                bar = ix.stop_line_polygons(arm, right_hand, pave, painted)
                bar = _beside(ix.this_side(bar, arm, medians_up, right_hand), other)
                (stop_yellow if arm.stop_colour == "yellow" else stop_bars).extend(bar)
        for arm in x.lane_walks:
            lane = shapely.Point(arm.origin).buffer(15.0)
            pave = paved_raw.intersection(lane).difference(islands_all)
            walk = ix.crosswalk_polygons(arm, pave.difference(laid))
            if arm.crosswalk in ix.PAVED_WALKS:
                paved_walks += [(f"walk_{arm.crosswalk}", g, *_walk_axes(arm)) for g in walk]
            else:
                stop_paint += walk
        if photo_roads is not None:
            arrows = _seen_arrows(x, photo_roads.brightness, net.photo_arrows, sides, right_hand,
                                  medians_up)  # fmt: skip
            stop_paint += arrows
            net.turn_paint += arrows
        stop_paint += _side_arrows(x, net.photo_arrows, medians_up, right_hand)
    if options.stop_bars:
        stop_paint += bay_paint
    stopped = {n for x in net.intersections if x.kind in ("signal", "all_way") for n in x.nodes}
    mates, passed = _straight_past(junctions, here, sides, stopped)
    others_for_lines = _union(
        [
            route_kept,
            route_sh_kept,
            *(j.fillets for j in junctions if j.node not in passed),
            islands_all,
            *(p.pavement for p in rb_parts),
        ]
    ).buffer(0.3)
    shapely.prepare(others_for_lines)
    for j in junctions:  # the through road's centre line carries on across the junction
        if j.node in stopped or j.node in passed:
            continue
        legs = _legs(j, here)
        line, style = _crossing_line(
            j, legs, sides, model, others_for_lines, centre_off,
            photo_roads.route_fit if photo_roads is not None else None,
        )  # fmt: skip
        if line is not None:
            g = CENTRE_GAP_M / 2 + CENTRE_LINE_WIDTH_M / 2
            for off in (g, -g) if style == CENTRE_DOUBLE else (0.0,):
                le = _offset_line(line, off + CENTRE_LINE_WIDTH_M / 2)
                ri = _offset_line(line, off - CENTRE_LINE_WIDTH_M / 2)
                keep = np.ones(len(line) - 1, bool)
                batch.add("paint_yellow", strip_mesh(le, ri, keep, height))
            whole = shapely.LineString(line).buffer(g + CENTRE_LINE_WIDTH_M)
            net.turn_paint.append(whole)
    if centre_off:
        masks.centre &= ~_mask_by_s(model.s, centre_off)
    for p in rb_parts:
        items += p.items
        stop_paint += [g for k, g in p.paint if k == "paint_white"]
    # One surface for all of it: crosswalks and stop lines of two legs (a divided road's
    # carriageways, a turn lane) can overlap, and two coplanar copies flicker.
    raised_all = _union([p for p, _ in raised])
    # Nothing under a curbed median, nor past the curbs (they have moved since to the real ones).
    on_road = _union([asphalt, *asphalt_q[~hidden_seg], *(p.pavement for p in rb_parts)])
    on_road = _union([on_road.difference(route_cut), *bay_paint]).buffer(0.01)
    stop_paint += _up_to_islands(stop_bars, raised_all)
    stop_paint = _union(stop_paint).intersection(on_road).difference(raised_all)
    add("paint_white", stop_paint, lift=PAINT_LIFT_M + 0.004, tile=1.0)
    stop_yellow = _union(stop_yellow).intersection(on_road).difference(raised_all)
    add("paint_yellow", stop_yellow, lift=PAINT_LIFT_M + 0.004, tile=1.0)
    stop_paint = _union([stop_paint, stop_yellow])
    for key, walk, *lie in paved_walks:
        for poly in _polygons(walk.intersection(on_road).difference(raised_all), MIN_PIECE_M2):
            mesh = mesh_polygon(poly, height, cell_m=options.cell_m, lift=PAINT_LIFT_M + 0.004)
            batch.add(key, _along_walk(mesh, *lie))
    for p in rb_parts:
        for key, g in p.paint:
            if key != "paint_white":
                add(key, g, lift=PAINT_LIFT_M + 0.004, tile=1.0)
    group = {n: k for k, x in enumerate(net.intersections) for n in x.nodes}
    turn_lines = _union(net.turn_lines)
    shapely.prepare(turn_lines)
    shapely.prepare(raised_all)
    # A driveway or a parking lot's entrance does not interrupt a street's lines, nor does a
    # turn lane that leaves it.
    streets = [shapely.Polygon() if sr.highway == "service" else c
               for sr, c in zip(sides, carriage, strict=True)]  # fmt: skip
    straight = [shapely.Polygon() if sr.highway.endswith("_link") else c
                for sr, c in zip(sides, streets, strict=True)]  # fmt: skip
    for sr in sides:
        others = (carriage if sr.highway == "service" else
                  streets if sr.highway.endswith("_link") else straight)  # fmt: skip
        ends = {group.get(sr.start[1], -1), group.get(sr.end[1], -2)}
        cuts = side_cut
        if len(ends) == 1 and sr.length <= INSIDE_INTERSECTION_M:
            if net.intersections[min(ends)].kind != "none" or not _runs_on(sr, sides):
                continue  # between a divided road's two carriageways: inside the intersection
            cuts = {}
        parts = [(part, clear_of_islands(
            clear_of_lines(white_beside_medians(
                lines, part.model.s, part.xz, _left_xz(part.model), medians_up),
                part.xz, _left_xz(part.model), turn_lines),
            part.model.s, part.xz, _left_xz(part.model), raised_all))
            for part, lines in side_paint[sr.index]]  # fmt: skip
        if options.area is not None:  # free roam
            options.area.side_lines(
                sr, parts, others, others_for_lines, cuts, height, batch, mates[sr.index]
            )
            continue
        for part, lines in parts:
            _side_lines(part, lines, others, others_for_lines, cuts, height, batch,
                        mates[sr.index])  # fmt: skip
    forks = _into_forks(sides, side_paint, _union([raised_all, stop_paint.buffer(0.3),
                                                   route_kept, route_sh_kept]))  # fmt: skip
    forks = only_areas(_union(forks)).intersection(asphalt)
    add("paint_yellow", forks, lift=PAINT_LIFT_M, tile=1.0)

    if hard:
        batch.drape(("paint_white", "paint_yellow", "paint_green", "walk_brick", "walk_rainbow"),
                     np.concatenate(hard))

    for d in net.decks:  # the other carriageway's bridge: its own surface, over the ground
        own = HeightField(None, [CentreLine(d.xz, d.model.centre[:, 1], d.model.outer)])
        poly = d.polygon
        mesh = mesh_polygon(poly, own, cell_m=options.cell_m, seg_m=1.5)
        if mesh is not None:
            batch.add("asphalt", mesh)
        _side_lines(d.road, _side_paint(d.road, right_hand), [], shapely.Polygon(), {}, own, batch)

    # ---- Terrain and walls -----------------------------------------------------------------
    foot = _union([net.paved, shoulder_all])
    net.footprint = foot
    if meshes or urban_meshes:
        bp = np.concatenate(
            [boundary_points(mm) for mm in meshes]
            + [boundary_points(mm, 2.5) for mm in urban_meshes]
        )
        if len(bp):
            near_route = np.flatnonzero(near & ~hidden_seg)
            route_foot = (
                footprint_polygon(left_outer, right_outer, _seg_mask(near_route, n_st - 1))
                if len(near_route)
                else shapely.Polygon()
            )
            inner = _union([foot, route_foot]).buffer(-0.05)
            out = ~shapely.contains_xy(inner, bp[:, 0], bp[:, 2])
            bp = bp[out]
            _, first = np.unique(np.round(bp[:, [0, 2]], 4), axis=0, return_index=True)
            net.edge_points = bp[np.sort(first)]
    net.island_walls = [w for p in rb_parts for w in p.walls] + [
        np.asarray(shapely.segmentize(isl.buffer(-0.5).exterior, 2.0).coords)
        for isl in loop_islands
    ]
    net.pieces = batch.pieces()
    net.planned_items = items
    net.carriage = carriage
    net.junction_xz = np.array([j.xz for j in junctions]).reshape(-1, 2)
    net.driveway_ways = list(graph.driveways)
    net.stats = {
        "side_roads": len(sides),
        "side_road_km": round(sum(sr.length for sr in sides) / 1000.0, 3),
        "junctions": len(junctions),
        "roundabouts": len(rbs),
        "items": len(items),
        "stop_bars": sum(1 for it in items if it.kind == SIGN_STOP),
        "turning_circles": sum(1 for sr in sides if sr.end[0] == "end" and sr.end[1] in turning),
        "medians": len(medians),
        "medians_raised_m2": round(sum(p.area for p, _ in raised), 1),
        "signals": sum(x.kind == "signal" for x in net.intersections),
        "signals_from_lidar": sum(x.found == "lidar" for x in net.intersections),
        "controls_from_user": sum(x.found == "user" for x in net.intersections),
        "verge_m": options.verge_m,
    }
    return net


DECK_REACH_M = 45.0  # a parallel carriageway's bridge this near the route's own is built
DECK_SHOULDER_M = 0.5


@dataclass
class Deck:
    """The bridge of a side road beside the route's (the opposite carriageway of a divided
    road): it joins the two pieces that end at its abutments."""

    road: SideRoad  # stations over the whole span; not one of `RoadNetwork.side_roads`

    @property
    def model(self) -> RoadModel:
        return self.road.model

    @property
    def xz(self) -> np.ndarray:
        return self.road.xz

    @property
    def polygon(self) -> shapely.Geometry:
        m = self.model
        return footprint_polygon(road_columns(m, m.outer), road_columns(m, -m.outer))


def _decks(
    runs: Sequence[tuple[int, int, int, np.ndarray, np.ndarray]],
    ends: Mapping[tuple[int, int], tuple[int, str]],
    sides: Sequence[SideRoad],
    route: RoadModel,
    route_bridge: np.ndarray,
    route_tree: cKDTree,
) -> list[Deck]:
    """The bridges of the side roads that run beside a bridge of the route (within
    `DECK_REACH_M`, the same way or against it) and have a built road at both abutments.
    Bridges anywhere else (a street over or under the route) stay out: their road ends at
    the abutment. The profile follows the route's deck, eased to the roads at both ends."""
    out = []
    route_xz = route.centre[:, [0, 2]]
    for c, i0, i1, st, ways in runs:
        a, b = ends.get((c, i0 - 1)), ends.get((c, i1 + 1))
        if a is None or b is None:
            continue
        xz = st[i0 - 1 : i1 + 2]
        dist, i = route_tree.query(xz)
        t = np.gradient(xz, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        f = route.forward[i][:, [0, 2]]
        beside = route_bridge[i] & (dist < DECK_REACH_M) & (np.abs((t * f).sum(1)) > 0.9)
        if float(np.mean(beside)) < 0.8:
            continue
        ra, rb = (sides[a[0]], a[1]), (sides[b[0]], b[1])
        ya, yb = (float(sr.model.centre[0 if e == "start" else -1, 1]) for sr, e in (ra, rb))
        ha, hb = (float(sr.model.half_width[0 if e == "start" else -1]) for sr, e in (ra, rb))
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))])
        u = s / max(float(s[-1]), 1e-9)
        # The route's height at the foot of the perpendicular, not at the nearest station.
        line = CentreLine(route_xz, route.centre[:, 1], route.half_width)
        ref = line.project(xz, DECK_REACH_M + 20.0)[1]
        y = ref + (ya - ref[0]) * (1.0 - u) + (yb - ref[-1]) * u
        shoulder = max(ra[0].shoulder, rb[0].shoulder, DECK_SHOULDER_M)
        sr = ra[0]
        m = RoadModel(
            s=s,
            centre=np.stack([xz[:, 0], y, xz[:, 1]], axis=1),
            half_width=ha + (hb - ha) * u,
            shoulder=shoulder,
            centre_line=bool(np.asarray(sr.model.centre_line).reshape(-1)[0]),
            bridge=True,
        )
        # Its stations run along the chain; the first road's run away from its start.
        same = a[1] == "end"
        road = replace(
            sr, index=-1, model=m, way_ids=np.asarray(ways[i0 - 1 : i1 + 2]),
            oneway=sr.oneway if same else -sr.oneway, along=sr.along == same, fit=None,
            shoulder=shoulder, start=("cut", -1), end=("cut", -1), start_node=-1, end_node=-1,
            urban=None if sr.urban is None else np.full(len(s), float(np.mean(sr.urban)) > 0.5),
        )  # fmt: skip
        out.append(Deck(road))
    return out


def _medians(
    model: RoadModel,
    hidden: np.ndarray,
    route_oneway: np.ndarray,
    route_way_id: np.ndarray | None,
    route_way_tags: Mapping[int, Mapping[str, str]] | None,
    sides: Sequence[SideRoad],
    asphalt_q: np.ndarray,
    paved: shapely.Geometry,
    islands: shapely.Geometry | None = None,
    connectors: frozenset[int] = frozenset(),
    photo: PhotoRoads | None = None,
    carriage: Sequence[shapely.Geometry] = (),
    rings: shapely.Geometry | None = None,
    bay_paint: list[shapely.Geometry] | None = None,
    road_lines: shapely.Geometry | None = None,
    turn_lines: list[shapely.Geometry] | None = None,
    photo_arrows: list | None = None,
) -> list[tuple[shapely.Polygon, str]]:
    """(median polygon, `divided.median_kind`) between every pair of carriageways of a divided
    road: the route's one-way stretches and the one-way side roads (`geometry.divided`).

    Not medians: the ground inside a divided road's junction (`connectors`, the short pieces
    between its carriageways, pair with nothing: their "median" is the junction box), and
    `islands` already built (roundabout splitter and central islands, turning loops), which
    a median would only double; leftovers shorter than `divided.MIN_MEDIAN_LEN_M` go too.

    With a `photo` the medians are the real ones (`_real_medians`) wherever it shows them, and
    the rest of the ground between the roads is "paved": turn lanes, whose line and arrows go
    to `bay_paint`, and wider lanes. `road_lines`: the white lines the roads have themselves; a
    turn lane's line that is none of them goes to `turn_lines` too, dashes joined."""
    from driftmaps.geometry import divided

    cws: list[divided.Carriageway] = []
    n = len(model)
    if route_way_id is not None and route_way_tags is not None and len(route_way_id) == n:
        shown = np.concatenate([~hidden, [False]]) & np.concatenate([[False], ~hidden])
        shown[0] = shown[-1] = False
        ow = np.asarray(route_oneway)
        key = [divided.carriageway_key(route_way_tags.get(int(w), {})) for w in route_way_id]
        cut = np.ones(n, bool)
        cut[1:] = [key[i] != key[i - 1] or ow[i] != ow[i - 1] for i in range(1, n)]
        run_id = np.cumsum(cut)
        for a, b in _runs((ow != 0) & shown):
            for r in np.unique(run_id[a : b + 1]):
                idx = np.arange(a, b + 1)[run_id[a : b + 1] == r]
                if len(idx) < 3 or not key[idx[0]]:
                    continue
                cw = divided.carriageway(
                    model.centre[idx][:, [0, 2]], model.half_width[idx], int(ow[idx[0]]),
                    route_way_tags.get(int(route_way_id[idx[0]]), {}), "route",
                )  # fmt: skip
                if cw is not None:
                    cws.append(cw)
    for sr in sides:
        if sr.index in connectors:
            continue
        cw = divided.carriageway(sr.xz, sr.model.half_width, sr.oneway, sr.tags, f"side{sr.index}")
        if cw is not None:
            cws.append(cw)
    strips = _union(divided.median_polygons(cws))
    route_asphalt = _union(list(asphalt_q[~hidden]))
    taken = _union([paved, route_asphalt, islands])  # no margin: the slit would show the sky
    out: list[tuple[shapely.Polygon, str]] = []
    if photo is not None and cws:
        of_key = [divided.carriageway_key((route_way_tags or {}).get(int(w), {}))
                  for w in route_way_id[:-1]] if route_way_id is not None else []  # fmt: skip
        out, known = _real_medians(
            cws, photo, strips, taken, islands, rings,
            [(divided.carriageway_key(sr.tags) if sr.index not in connectors else frozenset(), c)
             for sr, c in zip(sides, carriage, strict=True)]
            + [(k, q) for k, q, h in zip(of_key, asphalt_q, hidden, strict=False) if not h],
            [] if bay_paint is None else bay_paint,
            road_lines, [] if turn_lines is None else turn_lines,
            _union(list(asphalt_q[_seg_any(model.bridge, len(asphalt_q))])), photo_arrows,
        )  # fmt: skip
        strips = strips.difference(known)
    if strips.is_empty:
        return out
    for p in _polygons(strips.difference(taken), divided.MIN_MEDIAN_AREA_M2):
        p = p.buffer(-0.05).buffer(0.05)  # no hair-thin spikes where edges nearly touch
        for q in _polygons(p, divided.MIN_MEDIAN_AREA_M2):
            if divided.median_width(q) >= 0.6 and divided.median_length(q) >= (
                divided.MIN_MEDIAN_LEN_M
            ):
                kind = divided.median_kind(q)  # concrete or grass, as the photo shows
                out += [(q, kind)] if photo is None else photo.median_parts(q, kind)
    return out


def _seg_any(flag: np.ndarray, n: int) -> np.ndarray:
    """(n,) segments with the per-station `flag` at either end."""
    flag = np.broadcast_to(np.asarray(flag, bool), n + 1)
    return flag[:-1] | flag[1:]


def _real_medians(
    cws: Sequence[object],
    photo: PhotoRoads,
    strips: shapely.Geometry,
    taken: shapely.Geometry,
    islands: shapely.Geometry | None,
    rings: shapely.Geometry | None,
    asphalt: Sequence[tuple[frozenset[str], shapely.Geometry]],
    paint: list[shapely.Geometry],
    road_lines: shapely.Geometry | None = None,
    turn_lines: list[shapely.Geometry] | None = None,
    bridge: shapely.Geometry | None = None,
    photo_arrows: list | None = None,
) -> tuple[list[tuple[shapely.Polygon, str]], shapely.Geometry]:
    """(medians as the photo shows them, the ground they were looked for on). The rest of that
    ground is "paved". A real median may lie on the two roads' own asphalt, which the map has a
    little off, but never on a crossing road's (`asphalt`: the roads' keys and ground)."""
    from driftmaps.geometry import divided

    out: list[tuple[shapely.Polygon, str]] = []
    known, real = [], []
    tree = shapely.STRtree([g for _, g in asphalt])
    for st in divided.median_strips(cws):
        read = photo.median_read(st)
        if read is None:
            continue
        half = np.maximum(st.gap, 0.0) / 2.0 + 0.1
        ground = st.band(half, -half)
        key = cws[st.a].key & cws[st.b].key
        there = np.isfinite(read.left)
        # Not the corners' curves: where a road's halves draw together one lies between them, and
        # `_cut_noses` ends the median at the crosswalk.
        cut = [islands, rings]
        others = [asphalt[k][1] for k in tree.query(ground.buffer(divided.OVERLAP_MAX_M + 2.0))
                  if not asphalt[k][0] & key]  # fmt: skip
        # A turn lane the map has as a way of its own crosses nothing: it gets the paint too.
        within = [divided.median_length(g.intersection(ground)) > BAY_LEN_M for g in others]
        crossing = _union([*(c for c in cut if c is not None),
                           *(g for g, w in zip(others, within, strict=True) if not w)])  # fmt: skip
        cut += others
        cut_all = _union([c for c in cut if c is not None])
        done = _union(real)
        for i0, i1 in _runs(there):
            whole = st.band(read.left, read.right, i0, i1 + 1).difference(_union([done, cut_all]))
            whole = _union([
                p.buffer(-NOSE_R_M).buffer(NOSE_R_M) if divided.median_width(p) > 1.2 else p
                for p in _polygons(whole, 0.5)
            ])  # fmt: skip
            tops = []
            for a, b in _runs(read.planted & (np.arange(len(there)) >= i0) & (
                    np.arange(len(there)) <= i1)):  # fmt: skip
                tops.append(st.band(read.left + 1.0, read.right - 1.0, a, b + 1))
            green = _union(tops).intersection(whole)
            for g, kind in ((green, "raised_grass"), (whole.difference(green), "raised_concrete")):
                for p in _polygons(g, 0.5):
                    out.append((p, kind))
            real.append(whole)
        known.append(ground)
        paint += _bay_paint(st, read, cws, crossing, road_lines, turn_lines, bridge,
                           photo.brightness, photo_arrows)  # fmt: skip
    if not known:
        return [], shapely.Polygon()
    ground, kept = _union(known), _union(real)
    paved = strips.intersection(ground).difference(_union([taken, kept]))
    out += [(p, "paved") for p in _polygons(paved, 0.02)]
    return out, _union([ground, kept])


NOSE_R_M = 0.4  # a median's ends and corners are rounded
BAY_MIN_M = 2.5  # asphalt this wide between a road and its real median is a turn lane
BAY_MAX_M = 7.5  # ... and wider than a lane and its painted buffer it is something else
BAY_BUFFER_M = 4.8  # wider than this: the lane runs along the median, the rest is a buffer
BAY_LANE_M = 3.4
BAY_LEN_M = 14.0
BAY_LINE_M = 0.12
BAY_SOLID_M = 45.0  # its line where the photo shows none: solid this far back, dashed before
BAY_DASH_M = (3.0, 3.0)
BAY_EASE_ROWS = 21
BAY_BRIDGE_M = 10.0
BAY_INSIDE_M = 4.4  # a turn lane may lie this far under its road's own asphalt


def _white_lines(roads: Sequence[tuple[RoadModel, Sequence[PaintLine]]]) -> shapely.Geometry:
    """The white lines of `roads` (model, lines) as they run, the gaps between dashes too."""
    out = []
    for m, lines in roads:
        xz, left = m.centre[:, [0, 2]], _left_xz(m)
        for p in lines:
            if p.colour == "white":
                at = xz + left * np.asarray(p.offset)[:, None]
                out += [shapely.LineString(at[a : b + 1]) for a, b in painted_runs(p.keep, m.s)]
    return shapely.union_all(out) if out else shapely.LineString()


def _left_xz(m: RoadModel) -> np.ndarray:
    left = np.asarray(m.left)[:, [0, 2]]
    return left / np.maximum(np.linalg.norm(left, axis=1), 1e-9)[:, None]


ROAD_LINE_SHARE = 0.7  # a road line beside this much of a turn lane is that lane's line


def _bay_paint(
    st, read, cws, crossing: shapely.Geometry, road_lines: shapely.Geometry | None = None,
    turn_lines: list[shapely.Geometry] | None = None, bridge: shapely.Geometry | None = None,
    look: Callable[[np.ndarray], np.ndarray] | None = None, photo_arrows: list | None = None,
) -> list[shapely.Geometry]:  # fmt: skip
    """The white line between a left-turn lane beside the real median (`divided.Strip`,
    `median_photo.MedianRead`) and its road's through lanes, and the lane's arrows. No second
    line where the road has it already (`road_lines`); the lines painted here go to
    `turn_lines`. A strip that leads onto the route's `bridge` is no turn lane. The arrows lie
    where the photo shows them (`look`: its brightness at points; they go to `photo_arrows`), else
    by the rule; a lane that lies partly on its road's asphalt, left of the road's outermost line,
    only has those in the photo."""
    lines: list[shapely.Geometry] = []
    arrows: list[shapely.Geometry] = []
    # (Two pairs of carriageways can hold one bay: the next one's lines stop at the last one's.)
    done = _union([g.buffer(DOUBLE_M) for g in turn_lines or ()])
    if road_lines is not None:
        shapely.prepare(road_lines)

    def there_already(line: np.ndarray) -> bool:
        if road_lines is not None and not road_lines.is_empty:
            near = shapely.dwithin(road_lines, shapely.points(line), DOUBLE_M)
            if float(np.mean(near)) >= ROAD_LINE_SHARE:
                return True
        if turn_lines is not None:
            here = shapely.LineString(line).difference(_union([crossing, done]))
            if not here.is_empty:
                turn_lines.append(here)
        return False

    along = np.gradient(st.mid, axis=0)
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    there = np.isfinite(read.left)
    for cw, sign in ((cws[st.b], 1.0), (cws[st.a], -1.0)):
        edge = sign * st.gap / 2.0  # this road's inner asphalt edge
        inner = read.left if sign > 0 else read.right
        width = np.where(there, sign * (edge - inner), 0.0)
        _, k = cKDTree(cw.xz).query(st.mid)
        # The lane is on its drivers' left, where the median is, whatever way the rows run.
        ahead = float(np.sign(np.median(np.einsum("ij,ij->i", cw.travel[k], along)))) or 1.0

        # The turn lane's middle, also where it lies on its road's asphalt, left of its lines.
        middle = np.full(len(width), np.nan)
        if look is not None:
            whole = width + _line_inside(st, sign, edge, width, road_lines)
            whole[whole > BAY_BUFFER_M] = np.nan
            middle = inner + sign * whole / 2.0
        bays: list[tuple[int, int]] = []
        for i0, i1 in _runs((width >= BAY_MIN_M) & (width <= BAY_MAX_M)):
            if i1 - i0 < BAY_LEN_M:
                continue
            end = i1 if ahead > 0 else i0
            if bridge is not None and shapely.dwithin(
                bridge, shapely.Point(st.mid[end]), st.gap[end] / 2.0 + BAY_BRIDGE_M
            ):
                middle[i0 : i1 + 1] = np.nan
                continue
            rows = np.arange(i0, i1 + 1)
            middle[rows] = np.nan
            at, solid = median_photo.line_beside(read, edge, i0, i1)
            at = _box(at, BAY_EASE_ROWS)  # (the road's edge has steps, its line has none)
            back = (i1 - rows) if ahead > 0 else (rows - i0)  # metres before the lane's end
            if solid is None:
                solid = back < BAY_SOLID_M
            lane = np.minimum(np.abs(at - inner[rows]), BAY_LANE_M)
            if float(np.median(width[rows])) <= BAY_BUFFER_M:
                lane = np.abs(at - inner[rows])
            elif i1 - i0 > 2 * BAY_LEN_M:  # the buffer's other line
                beside = inner[rows] + sign * lane
                near = st.mid[rows] + st.left[rows] * beside[:, None]
                if not there_already(near):
                    near_line = shapely.LineString(near)
                    lines.append(near_line.buffer(BAY_LINE_M / 2, cap_style="flat"))
            line = st.mid[rows] + st.left[rows] * at[:, None]
            if there_already(line):
                solid = np.zeros(0, bool)
            for a, b in _runs(solid):
                if b > a:
                    whole = shapely.LineString(line[a : b + 1])
                    lines.append(whole.buffer(BAY_LINE_M / 2, cap_style="flat"))
            for a, b in _runs(~solid):
                whole = shapely.LineString(line[a : b + 1]) if b > a else None
                for s in np.arange(1.5, whole.length - 1.0, sum(BAY_DASH_M)) if whole else ():
                    dash = substring(whole, s, s + BAY_DASH_M[0])
                    lines.append(dash.buffer(BAY_LINE_M / 2, cap_style="flat"))
            if np.mean(shapely.contains_xy(done, line[:, 0], line[:, 1])) > 0.7:
                continue  # (its arrows too)
            middle[rows] = inner[rows] + sign * lane / 2.0
            bays.append((i0, i1))
        seen: list[int] = []  # the rows the tails of the photo's arrows are in
        for i0, i1 in _runs(np.isfinite(middle)) if look is not None else ():
            if i1 - i0 < BAY_LEN_M:
                continue
            middle[i0 : i1 + 1] = _box(middle[i0 : i1 + 1], 9)
            lane = st.mid[i0 : i1 + 1] + st.left[i0 : i1 + 1] * middle[i0 : i1 + 1, None]
            tails = [i0 + int(round(r - 0.5 * ahead * ix.ARROW_LEN_M))
                     for r in median_photo.left_arrows(look, lane, ahead)]  # fmt: skip
            seen += [r for r in tails if i0 <= r <= i1]
        ruled = []
        for i0, i1 in bays:
            for d in (ix.ARROW_SETBACK_M, ix.ARROW_SETBACK_M + ix.ARROW_REPEAT_M):
                tail = d + ix.ARROW_LEN_M
                if tail > i1 - i0 - 4.0:
                    break
                r = i1 - int(round(tail)) if ahead > 0 else i0 + int(round(tail))
                if all(abs(r - q) >= ix.ARROW_APART_M for q in seen):
                    ruled.append(r)
        for r in seen + ruled:
            base = st.mid[r] + st.left[r] * middle[r]
            if photo_arrows is not None:  # another pair of carriageways can hold this lane too
                if ix.arrow_seen(photo_arrows, base, along[r] * ahead,
                                 along=8.0 if r in seen else ix.ARROW_APART_M):  # fmt: skip
                    continue
                if r in seen:
                    photo_arrows.append((base, along[r] * ahead))
            arrows += ix.arrow_polygons("left", base, along[r] * ahead)
    gone = _union([crossing, done])
    out = [g.difference(gone) for g in lines] + [g.difference(crossing) for g in arrows]
    return [g for g in out if not g.is_empty]


def _line_inside(
    st, sign: float, edge: np.ndarray, width: np.ndarray, road_lines: shapely.Geometry | None
) -> np.ndarray:
    """(N,) how far inside a road's edge along the median (`edge`: offsets in the strip, `width`:
    from there to the median) the first of its white lines runs that leaves room for a lane; NaN
    where none does within `BAY_INSIDE_M`."""
    out = np.full(len(edge), np.nan)
    if road_lines is None or road_lines.is_empty:
        return out
    for d in np.arange(BAY_INSIDE_M, -0.01, -0.2):
        at = shapely.points(st.mid + st.left * (edge + sign * d)[:, None])
        out = np.where(shapely.dwithin(road_lines, at, 0.15) & (width + d >= BAY_MIN_M), d, out)
    have = np.isfinite(out) & (width > -1.0)
    if have.sum() < 2:
        return np.full(len(edge), np.nan)
    rows = np.arange(len(out))
    near = _box(have.astype(float), 2 * int(sum(BAY_DASH_M)) + 1) > 1e-6
    return np.where(near, np.interp(rows, rows[have], out[have]), np.nan)


def _clean(g: shapely.Geometry, scrap: float = 0.05) -> shapely.Geometry:
    """`g` on a millimetre grid, valid, without scraps (m²)."""
    return _union(_polygons(shapely.set_precision(shapely.make_valid(g), 0.001), scrap))


LEAST_MOVE_M = 0.05  # a strip of road this narrow is rounding; dropping wider ones leaves steps
SLIT_M = 0.2  # a gap this narrow between two pieces of an intersection's road is none
SLIT_NEAR_M = 45.0
STRIP_M, STRIP_ALONG = 1.4, 0.25


def _slits(
    xs: Sequence[Intersection], paved: shapely.Geometry, route_quads: np.ndarray,
    islands: shapely.Geometry, cut: shapely.Geometry | None = None,
) -> shapely.Geometry:  # fmt: skip
    """The hairlines between the pieces of road that meet in an intersection. Left open, a
    curb was built along each of them, in the middle of the road. `cut`: what the route has too
    much; up to its edge is no road, and a hairline beside it none of these."""
    out = []
    h = 0.5 * SLIT_M
    shapely.prepare(paved)
    for x in xs:
        disc = shapely.Point(x.centre).buffer(SLIT_NEAR_M)
        near = route_quads[shapely.intersects(route_quads, disc)]
        near = _union(list(near))
        if cut is not None and cut.intersects(disc):
            near = near.difference(cut)
        whole = _union([paved.intersection(disc), near])
        gap = whole.buffer(h, quad_segs=2).buffer(-h, quad_segs=2).difference(whole)
        if not gap.is_empty:  # (a hair wider: it has to meet both sides)
            gap = gap.buffer(0.005, quad_segs=1).difference(islands)
            out += _polygons(gap.intersection(disc.buffer(-1.0)), 0.0)
    return _union(out)


SPECK_M2, SPECK_GAP_M = 1.0, 0.003  # road that small on its own is none


def _no_threads(
    paved: shapely.Geometry, route_quads: np.ndarray, cut: shapely.Geometry,
    islands: shapely.Geometry,
) -> tuple[shapely.Geometry, shapely.Geometry]:  # fmt: skip
    """`paved` and the route's `cut` without the threads of road beside a curb
    (`edge_swings.threads`) and the specks in a sidewalk, whichever of the pieces they are left
    of: each would get a curb and a gutter of its own."""
    route = _union(list(route_quads))
    # (a hair wider: pieces that only touch are one road)
    whole = _union([paved, islands, route.difference(cut)]).buffer(SPECK_GAP_M)
    specks = [p for p in shapely.get_parts(whole) if p.area < SPECK_M2]
    thin = edge_swings.threads(whole.buffer(-SPECK_GAP_M))
    thin = _union([thin, *specks]).difference(islands)
    if thin.is_empty:
        return paved, cut
    over = route.intersection(thin)
    if not over.is_empty:
        cut = _clean(_union([cut, over.buffer(0.002)]))
    return _clean(paved.difference(thin)), cut


def _beside_islands(paved, islands, route_quads: np.ndarray) -> shapely.Geometry:
    """The narrow strips of nothing between an island as scanned and a road that was drawn round
    a smaller or larger one: the road goes up to the island's curb."""
    out = []
    for p in _polygons(islands, 0.05):
        area = p.buffer(8.0)
        near = route_quads[shapely.intersects(route_quads, area)]
        raw = _union([paved.intersection(area), *near, p])
        whole = raw.buffer(0.05).buffer(-0.05)
        ends = whole.difference(raw).intersection(p.buffer(0.3))  # (where a strip runs out)
        out.append(ends.buffer(0.005, quad_segs=1).difference(p))
        for q in _polygons(whole, 0.0):
            for r in q.interiors:
                gap = shapely.Polygon(r)
                along = r.intersection(p.buffer(0.1)).length
                if along > STRIP_ALONG * r.length and gap.buffer(-0.5 * STRIP_M).is_empty:
                    out.append(gap.buffer(0.06, quad_segs=1).difference(p))
    return _union(out)


def _thin_holes(paved, islands, route_quads: np.ndarray, cut) -> shapely.Geometry:
    """Holes in the finished road too thin for anything to stand in: where a curb was moved
    from both of its sides. A curb was built round each of them."""
    near = route_quads[shapely.intersects(route_quads, paved.buffer(1.0))]
    route = _union(list(near)).buffer(0.01).difference(cut)
    whole = _union([paved, route, islands]).buffer(0.01, quad_segs=1)
    out = []
    for q in _polygons(whole, 0.0):
        for r in q.interiors:
            hole = shapely.Polygon(r)
            if hole.buffer(-0.5 * HOLE_THIN_M).is_empty:
                out.append(hole.buffer(0.03, quad_segs=1).difference(islands))
    return _union(out)


HOLE_THIN_M = 0.8


def _walk_axes(arm) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """(a corner, unit vectors along and across, width) of an arm's paved crosswalk."""
    side = np.array([-arm.axis[1], arm.axis[0]])
    along = side + arm.axis * arm.lean[0]
    stretch = float(np.hypot(*along))
    along = along / stretch
    across = np.array([along[1], -along[0]])
    if across @ arm.axis < 0:
        across = -across
    if arm.red_last:  # (the texture starts with red)
        along, across = -along, -across
    wide = arm.crosswalk_wide / stretch
    o = arm.origin + arm.axis * (arm.crosswalk_t - arm.lean[0] * arm.lean[1])
    return o - across * wide / 2.0, along, across, wide


def _along_walk(mesh: MeshData | None, start, along, across, wide: float) -> MeshData | None:
    """The mesh with its texture laid along the crosswalk, once over its width."""
    if mesh is None:
        return None
    p = np.asarray(mesh.positions, np.float64)[:, [0, 2]] - start
    uv = np.stack([p @ along, p @ across], axis=1) / wide
    return compute_tangents(dataclasses.replace(mesh, uvs=uv.astype(np.float32)))


ROUTE_CUT_LEAST_M = 0.08  # the route's edge is left where it is this little too far out
ROUTE_CUT_TIP_M = 0.03
ROUTE_CUT_LIFT_M = 0.012  # the gutter over the route's asphalt
CURB_BACK_M = 0.55  # gutter and curb, between the asphalt and what the photo shows as the edge
PHOTO_CORNER_M2 = 1.5  # smaller fills are seams, not corners
ISLAND_MOST_M2 = 900.0  # a bigger hole in the pavement is a block, not an island
JOG_M, JOG_MOST_M2 = 6.0, 4.0
SCAN_BEYOND_M = 12.0
SCAN_ISLAND_LEAST_M2 = 2.0
SCAN_RING_SHARE = 0.7
PHOTO_CORNER_KINDS = ix.SIGNED
# Between the intersections: curbs so far off the street as built, for so long ...
BETWEEN_OFF_M, BETWEEN_MOST_M, BETWEEN_LEAST_M = 0.5, 3.0, 4.0
BEHIND_VERGE_M = 6.0  # no street is that narrow
VERGE_GAP_M, VERGE_ALIKE_M = 80.0, 0.6
SCRAP_M2, SCRAP_BESIDE_M, SCRAP_ROUTE_M = 15.0, 0.25, 4.0  # sidewalk that leads nowhere
BETWEEN_NEXT_M, BETWEEN_BAY_M = 0.8, 7.0  # ... or, further out, one curb without a gap so long
BETWEEN_GAP_M, BETWEEN_EASE_M = 6.0, 14.0


def _own_roads(x: Intersection, sides: Sequence[SideRoad]) -> set[int]:
    """The side roads of an intersection's arms and the pieces between its own junctions."""
    arms = {lg.road for a in x.arms for lg in a.legs if lg.kind == "side"}
    return arms | {sr.index for sr in sides if sr.start[1] in x.nodes and sr.end[1] in x.nodes}


def _photo_corners(
    xs: Sequence[Intersection], junctions: Sequence[Junction], sides: Sequence[SideRoad],
    carriage: Sequence[shapely.Geometry], route_quads: np.ndarray, pixels,
) -> None:  # fmt: skip
    """The corners as wide as the photo shows them (`corner_photo.measure`), where it does."""
    from driftmaps.geometry import corner_photo

    by_node = {j.node: j for j in junctions}
    for x in xs:
        mine = [by_node[n] for n in x.nodes if n in by_node and by_node[n].fillets is not None]
        if x.kind not in PHOTO_CORNER_KINDS or not mine:
            continue
        disc = shapely.Point(x.centre).buffer(45.0)
        # (its own roads: a street that passes close by, or was closed there, has no corner here)
        near = [*(carriage[k] for k in _own_roads(x, sides)),
                *route_quads[shapely.intersects(route_quads, disc)]]
        roads = _union([g.intersection(disc) for g in near]).buffer(0.05).buffer(-0.05)
        # Where divided roads cross, each junction has its own piece of the same corner: as one.
        whole = _union([j.fillets for j in mine]).difference(roads)
        every = [p for p in _polygons(whole, 0.0) if p.area >= PHOTO_CORNER_M2]
        if not every:
            continue
        laid = corner_photo.fills(roads)
        for p in every:
            got = corner_photo.measure(
                pixels, roads, p, [o for o in every if o is not p], laid)  # fmt: skip
            if got is None:
                continue
            for j in mine:
                j.fillets = _clean(j.fillets.difference(p.buffer(0.01)))
            j = min(mine, key=lambda j: p.distance(shapely.Point(j.xz)))
            j.fillets = _clean(_union([j.fillets, got[0]]))


def _even_sides(
    xs: Sequence[Intersection], junctions: Sequence[Junction], sides: Sequence[SideRoad],
    carriage: list[shapely.Geometry], route_quads: np.ndarray,
) -> None:  # fmt: skip
    """The curb across from a T's stem runs on in one line (`intersections.through_sides`):
    where the road is wider on one side of the junction than on the other, its edge jumped
    in the middle. Changes `carriage` and the junctions' corner fills."""
    by_node = {j.node: j for j in junctions}
    for x in xs:
        mine = [by_node[n] for n in x.nodes if n in by_node and by_node[n].fillets is not None]
        if not mine:
            continue
        arms = _own_roads(x, sides)
        whole = _union([*(carriage[k] for k in arms), *(j.fillets for j in mine),
                        *route_quads[shapely.dwithin(route_quads, shapely.Point(x.centre), 60.0)]])
        for line in ix.through_sides(x, whole.buffer(0.05).buffer(-0.05)):
            c = np.asarray(x.centre, float)
            d = line[-1] - line[0]
            out = np.array([d[1], -d[0]]) / max(float(np.hypot(*d)), 1e-9)
            if out @ (line[len(line) // 2] - c) < 0:
                out = -out
            beyond = shapely.make_valid(
                shapely.Polygon(np.concatenate([line, (line + out * ix.SIDE_BAND_M)[::-1]])))
            inside = shapely.make_valid(
                shapely.Polygon(np.concatenate([line, (line - out * ix.SIDE_BAND_M)[::-1]])))
            others = [g for k, g in enumerate(carriage) if k not in arms and g.intersects(beyond)]
            if any(g.intersection(beyond).area > 1.0 for g in others):
                continue  # a driveway leaves here
            for k in arms:
                carriage[k] = _clean(carriage[k].difference(beyond))
            for j in mine:
                j.fillets = _clean(j.fillets.difference(beyond))
            near = route_quads[shapely.intersects(route_quads, inside)]
            have = _union([*(carriage[k] for k in arms), *near, *(j.fillets for j in mine)])
            gap = _polygons(inside.difference(have), 0.02)
            if gap:
                j = min(mine, key=lambda j: float(np.hypot(*(np.asarray(j.xz) - line.mean(0)))))
                j.fillets = _clean(_union([j.fillets, *gap]).buffer(0.02).buffer(-0.02))


def _verge_lines(model, route_fit, sides) -> shapely.MultiLineString:
    """Where the photo shows the edges of the roads that have no curb but bare ground
    (`RoadFit.bare_*`). Past a side street or a spot in the shade such an edge goes straight on
    to where it is seen again, if the road was built like that."""
    out = []
    for m, fit in ((model, route_fit), *((r.model, r.fit) for r in sides)):
        if fit is None or fit.bare_left is None or len(fit.bare_left) != len(m):
            continue
        for bare, at in ((fit.bare_left, fit.edge_left - fit.shift),
                         (fit.bare_right, -fit.edge_right - fit.shift)):  # fmt: skip
            on = bare & np.isfinite(at)
            runs = _runs(on)
            for (_, a), (b, _) in zip(runs[:-1], runs[1:], strict=True):
                if m.s[b] - m.s[a] > VERGE_GAP_M:
                    continue
                line = np.interp(m.s[a : b + 1], m.s[[a, b]], at[[a, b]])
                gap = slice(a, b + 1)
                if np.mean(~(np.abs(at[gap] - line) >= VERGE_ALIKE_M)) > 0.7:  # (NaN: not seen)
                    at = at.copy()
                    at[gap], on[gap] = line, True
            edge = road_columns(m, np.nan_to_num(at))[:, [0, 2]]
            out += [edge[a : b + 1] for a, b in _runs(on) if b > a]
    return shapely.MultiLineString([shapely.LineString(q) for q in out])


def _whole_arms(inside: np.ndarray, line: np.ndarray, junction: Sequence[bool]) -> None:
    """Changes `inside` (which points of the street `line` are built): from each of its two ends
    that is a `junction` and is built, the street goes on for `ARM_LEAST_M`. The edge of the map
    would else take a whole street out of an intersection, and a curb would run across it."""
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
    first, last = bool(inside[0]), bool(inside[-1])
    if junction[0] and first:
        inside |= along <= ARM_LEAST_M
    if junction[1] and last:
        inside |= along >= along[-1] - ARM_LEAST_M


def behind_of(nodes: Iterable[int], curbed: Collection[int]) -> float:
    """How far behind the asphalt's edge an intersection's outline lies: where the curb stands,
    or right there where the road has none."""
    return CURB_BACK_M if any(n in curbed for n in nodes) else 0.0


@dataclass
class _Place:
    """All that `_fit_place` needs of one place, so that another process can do it."""

    photo: object  # see `_shipped`
    centre: np.ndarray
    full: float
    none: float
    behind: float
    scan: Patch | None
    disc: shapely.Geometry
    whole: shapely.Geometry  # the road there
    lanes: shapely.Geometry | None
    small: shapely.Geometry | None
    verges: shapely.Geometry | None
    ends: np.ndarray | None
    theirs: shapely.Geometry | None
    medians: list
    ways: list  # the middles of its roads
    between: bool


def _shipped(pixels) -> object:
    """The photo reader `pixels` as a `_Place` has it: packed once for all of them."""
    try:
        return pickle.dumps(pixels) if isinstance(pixels, Pixels) else pixels
    except (pickle.PicklingError, AttributeError, TypeError):  # (then `apart` stays here)
        return pixels


@lru_cache(maxsize=2)
def _unpacked(photo: bytes) -> Pixels:
    return pickle.loads(photo)  # noqa: S301 - from this build's own main process


def _fit_place(p: _Place) -> tuple | None:
    """What is added to the road and taken off it at one place, and the islands there."""
    from driftmaps.geometry import outline_photo as op

    pixels = _unpacked(p.photo) if isinstance(p.photo, bytes) else p.photo
    centre, full, none, scan, disc, whole = p.centre, p.full, p.none, p.scan, p.disc, p.whole
    slit = _clefts(whole)
    whole = _clean(whole.union(slit)) if slit else whole
    edges = op.read_edges(pixels, whole, centre, p.behind, full, none, scan, verges=p.verges,
                          lanes=p.lanes, ends=p.ends, open_=p.small, theirs=p.theirs)  # fmt: skip
    if not edges and scan is None:
        return None
    again = partial(op.read_edges, pixels, centre=centre, behind_m=p.behind, full_m=full,
                    none_m=none, scan=scan, first=whole, verges=p.verges, lanes=p.lanes,
                    ends=p.ends, open_=p.small, theirs=p.theirs)  # fmt: skip
    times = op.TIMES if scan is not None else 1
    more, less = _until_it_fits(whole, edges, disc, again, times, p.medians, scan)
    more = _union([more, slit.difference(less)]) if slit else more
    if scan is None or p.between:
        return more, less, None
    road = _road_and_islands(whole.union(more).difference(less), p.medians, disc)
    found, land = curb_scan.standing(scan, road, disc)
    found = curb_scan.with_holes(scan, found, _union(p.medians))
    found = curb_scan.with_noses(scan, found, road)
    islands = (shapely.Point(centre).buffer(full), found)
    land = _no_crossing(land, p.ways)
    if land:  # up to the edge, with the gap between
        gap = curb_scan.BESIDE_M + 0.2
        land = _union(land)
        near = land.buffer(2.0 * gap)  # (nor the road's cut ends, far off)
        land = land.union(road.boundary.buffer(0.01)).buffer(gap).buffer(-gap)
        # (room for the curve at its end before the disc's rim)
        land = land.intersection(near).intersection(disc.buffer(-3.0 * LAND_END_M))
        less = _clean(_union([less, land.intersection(_union([whole, more]))]))
        more = _clean(more.difference(less))
        round_off = _rounded(_union([whole, more]).difference(less), land, disc)
        more = _clean(_union([more, round_off[0]]).difference(round_off[1]))
        less = _clean(_union([less, round_off[1]]).difference(round_off[0]))
    return more, less, islands


def _photo_outline(
    xs: Sequence[Intersection], junctions: Sequence[Junction], curbed: Collection[int],
    sides: Sequence[SideRoad], carriage: list[shapely.Geometry], route_quads: np.ndarray, pixels,
    curbs: CurbScan | None = None, medians: Sequence[shapely.Geometry] = (),
    verges: shapely.Geometry | None = None, between: Sequence[tuple[np.ndarray, float]] = (),
    ends: np.ndarray | None = None, left: dict[int, shapely.Geometry] | None = None,
    cut: shapely.Geometry | None = None,
) -> tuple[shapely.Geometry, dict[int, tuple]]:  # fmt: skip
    """The curbs of the intersections moved to where the laser scan has them (`curbs`), or
    else onto the edge the photo shows (`outline_photo`).
    What is added counts as a corner's; what is taken comes off the side roads and corners.
    Changes `carriage`, the corner fills and the arms' own polygons. Returns what the route has
    too much: its surface is one strip and stays, the curb and the grass lie over it. And per
    intersection with a scan the disc it was read in and the islands that stand there.
    `between`: instead of the intersections' the curbs at these places (middle, metres round it).
    `ends`: of the painted crosswalks (`walk_ends.of`).
    (Also where the road has a gap now: a later step may pave it, see `_in_the_road`.)
    `left`: the roads as they were left at each intersection. Empty it is filled in; else only
    those that something else has changed since are done once more.
    `cut`: what the route had too much before this; what is added there it gets back."""
    from driftmaps.geometry import outline_photo as op

    by_node = {j.node: j for j in junctions}
    cut, todo, stand = shapely.Polygon() if cut is None else cut, [], {}
    for x in xs:
        mine = [by_node[n] for n in x.nodes if n in by_node and by_node[n].fillets is not None]
        on = any(j.node in curbed for j in mine)
        # (without a scan only the photo of curbs, where no lane to a yard or a lot begins)
        if mine and (curbs is not None or on and x.kind in PHOTO_CORNER_KINDS):
            full, none = (op.FULL_M, op.NONE_M) if x.kind == "signal" else op.SMALL_M
            todo.append((x.centre, x.arms, mine, full, none, behind_of(x.nodes, curbed)))
    again_only = bool(left)
    corners = [j for j in junctions if j.fillets is not None]
    before, rounded = list(carriage), [j.fillets for j in corners]
    if between:
        todo = [(at, (), corners, m, m + BETWEEN_EASE_M, CURB_BACK_M)
                for at, m in between if corners]  # fmt: skip
    photo = _shipped(pixels)
    roads, theirs = [], {}
    for n, (centre, _, _, full, none, _) in enumerate(todo):
        if again_only:
            disc = shapely.Point(centre).buffer(none + 14.0)
            now = _roads_in(disc, sides, carriage, route_quads, corners, cut)[0]
            theirs[n] = _nearer_to_others(n, [(at, m) for at, _, _, m, _, _ in todo])
            inner = shapely.Point(centre).buffer(full).difference(theirs[n])
            if n not in left or (
                _unlike(now.intersection(inner), left[n].intersection(inner)) < CHANGED_M2
            ):
                continue
        roads.append(n)
    todo = [todo[n] for n in roads]

    def gather(job: tuple[int, tuple]) -> tuple[_Place, tuple]:
        """What `_fit_place` needs of one place; and the roads and corners there, by number."""
        n, (centre, _, _, full, none, behind) = job
        scan = None if curbs is None else curbs.patch(centre, none + op.SCAN_REACH_M + 0.5)
        disc = shapely.Point(centre).buffer(none + 14.0)
        whole, at, quads, fills = _roads_in(disc, sides, carriage, route_quads, corners, cut)
        lanes = op.middles([(sides[k].xz, sides[k].model.half_width) for k in at
                            if sides[k].highway != "service"], disc)  # fmt: skip
        small = [sides[k] for k in at if sides[k].highway == "service" and sides[k].paved]
        small = op.open_lanes([(r.xz, r.model.half_width) for r in small], disc)
        near = None if verges is None else verges.intersection(disc.buffer(60.0))
        place = _Place(
            photo, np.asarray(centre, float), full, none, behind, scan, disc, whole, lanes, small,
            near, ends, theirs.get(n), [m for m in medians if m.intersects(disc)],
            [sides[k].xz for k in at], bool(between),
        )  # fmt: skip
        return place, (at, quads, fills)

    # Those far enough apart do not see what the others change: several at a time.
    jobs = list(zip(roads, todo, strict=True))
    discs = [shapely.Point(at).buffer(none + 14.0) for at, _, _, _, none, _ in todo]
    for wave in _waves(discs):
        places = on_threads(gather, [jobs[k] for k in wave])
        fitted = apart(_fit_place, [p for p, _ in places], 2)  # (each takes seconds)
        for k, (_, (at, quads, fills)), got in zip(wave, places, fitted, strict=True):
            if got is None:
                continue
            n, (centre, arms, mine, full, none, _) = jobs[k]
            more, less, islands = got
            if islands is not None:
                stand[n] = islands
            over = _lay(more, less, at, carriage, quads, fills, mine, arms)
            if over or more.intersects(cut):
                cut = _clean(_union([cut, *over]).difference(more))
            if left is not None:
                now = _roads_in(discs[k], sides, carriage, route_quads, corners, cut)[0]
                left[n] = now.intersection(shapely.Point(centre).buffer(full))
    _close_gaps(sides, before, carriage, [*(j.fillets for j in corners), *route_quads],
                list(zip(corners, rounded, strict=True)))  # fmt: skip
    return cut, stand


def _back_to_the_route(
    p: np.ndarray, d: np.ndarray, hw: float, to: np.ndarray, at_end: bool
) -> shapely.Geometry:
    """The pavement of a side road (half width `hw`) that begins at `p` in the direction `d`, on
    to just past the route, whose nearest point is `to`: straight back. But where the route ends
    short of `p` (`at_end`: a pin between two nodes of the street), to its end: straight back, a
    street with a bend there lay over the lawn beside it."""
    way = p - to
    dist = float(np.hypot(*way))
    if not at_end or dist <= hw:
        return shapely.LineString([p - d * (dist + 1.0), p]).buffer(hw, cap_style="flat")
    line = shapely.LineString([to - way / dist, p, p + d])
    return line.buffer(hw, cap_style="flat", join_style="round")


def _waves(discs: Sequence[shapely.Geometry]) -> list[list[int]]:
    """The numbers of the `discs` in groups to be done one after the other: none meets another of
    its group, nor one of a later group that comes before it in order."""
    if not discs:
        return []
    at = np.zeros(len(discs), int)
    near: list[set[int]] = [set() for _ in discs]
    for a, b in shapely.STRtree(discs).query(discs, predicate="intersects").T.tolist():
        if b < a:
            near[a].add(b)
    for k, before in enumerate(near):
        at[k] = max((at[j] + 1 for j in before), default=0)
    return [np.flatnonzero(at == w).tolist() for w in range(int(at.max()) + 1)]


def _nearer_to_others(n: int, places: Sequence[tuple[np.ndarray, float]]) -> shapely.Geometry:
    """What lies within reach of other `places` (middle, metres round it) than the `n`th and
    nearer to them: read from there the corner of a plaza's entrance fits, and from a traffic
    light 30 m off it does so hardly better than it did before."""
    here, reach = np.asarray(places[n][0], float), places[n][1]
    out = []
    for k, (at, far) in enumerate(places):
        to = np.asarray(at, float) - here
        d = float(np.hypot(*to))
        if k == n or d < 1e-6 or d > reach + far:
            continue
        to, half = to / d, 2.0 * far
        side = np.array([to[1], -to[0]])
        mid = here + 0.5 * d * to
        beyond = shapely.Polygon([mid + half * side, mid + half * side + 2 * half * to,
                                  mid - half * side + 2 * half * to, mid - half * side])
        out.append(shapely.Point(at).buffer(far).intersection(beyond))
    return _union(out)


def _lay(
    more, less, at, carriage, quads, fills, mine, arms=(), fine=False
) -> list[shapely.Polygon]:  # fmt: skip
    """Gives the junctions `mine` the pavement `more` and takes `less` off the side roads `at`
    and the corners `fills`. Changes those; returns what the route's surface `quads` has too
    much. `fine`: small pieces count too. (What evens out a step of 25 cm between two readings is
    a wedge of 0.1 m²: without those the step stayed.)"""
    crumb, scrap, least = (
        (0.01, 0.01, LEAST_MOVE_M) if fine else (0.3, 0.05, ROUTE_CUT_LEAST_M)
    )  # fmt: skip
    over = []
    if not less.is_empty:
        for k in at:
            if carriage[k].intersects(less):
                carriage[k] = _clean(carriage[k].difference(less))
        for j in fills:
            if j.fillets.intersects(less):
                j.fillets = _clean(j.fillets.difference(less))
        for arm in arms:
            for lg in arm.legs:
                if lg.poly is not None and lg.kind == "side":
                    lg.poly = _clean(lg.poly.difference(less))
        # (down to nothing where it ends: cut off at the least width, it left a notch there)
        thin = 0.5 * ROUTE_CUT_TIP_M
        wide = _clean(_union(list(quads))).intersection(less).buffer(-thin).buffer(thin)
        over = [p for p in _polygons(wide, 0.0)
                if p.area > crumb and not p.buffer(-0.5 * least).is_empty]  # fmt: skip
    new: dict[int, list] = defaultdict(list)
    for p in _polygons(more, scrap):
        new[min(range(len(mine)), key=lambda k: p.distance(shapely.Point(mine[k].xz)))].append(p)
    for k, ps in new.items():
        # (see `_fine`; and what fills a gap of a millimetre is no scrap)
        whole = shapely.simplify(_union([mine[k].fillets, *ps]), 0.0005)
        mine[k].fillets = _clean(
            whole.buffer(0.02, quad_segs=3).buffer(-0.02, quad_segs=3), 0.002 if fine else 0.05
        )
    return over


SWING_BESIDE_M, ROAD_NEAR_M, ROAD_FINE_M = 4.0, 5.0, 0.001


def _no_swings(
    net, junctions, sides, carriage, route_quads, model, medians, cut, rebuilt
) -> shapely.Geometry:  # fmt: skip
    """Where the road's edge swings out or in without a real curb (`edge_swings`), it is read
    there once more, and what still swings afterwards runs straight on; a kink where two
    readings meet becomes a curve. Changes `carriage` and the corner fills; returns what the
    route has too much, `cut` with what was added."""
    corners = [j for j in junctions if j.fillets is not None]
    if not corners:
        return cut
    joints = [*(x.centre for x in net.intersections), *(j.xz for j in junctions)]
    ends = edge_swings.road_ends(model.centre[:, [0, 2]], sides, joints)
    stands, green = _union([p for p, _ in medians]), edge_swings.ndvi(net.photo_pixels)

    def road(near: shapely.Geometry, shut_m: float = 0.1, room_m: float = ROAD_NEAR_M):
        """What lies round one place."""
        box = shapely.box(*near.bounds).buffer(room_m, join_style="mitre")
        parts = [g for g, r in zip(carriage, sides, strict=True) if r.paved]
        parts += [j.fillets for j in corners]
        parts = np.array(parts, object)
        quads = route_quads[shapely.intersects(route_quads, box)]
        whole = _union([*shapely.intersection(parts[shapely.intersects(parts, box)], box), *quads])
        whole = _union([whole.difference(cut.intersection(box)), stands.intersection(box)])
        whole = _fine(whole)
        return whole.buffer(shut_m).buffer(-shut_m) if shut_m else whole

    def lay(more, less) -> None:
        nonlocal cut
        here = _union([more, less])
        at = [k for k, g in enumerate(carriage) if sides[k].paved and g.intersects(here)]
        quads = route_quads[shapely.intersects(route_quads, here)]
        over = _lay(more.difference(stands), less, at, carriage, quads, corners, corners, fine=True)
        cut = _clean(_union([cut, *over]).difference(more))

    # Looked at tile by tile, each with enough round it to see its own edges as they are: all of
    # a long map at once takes gigabytes, and many times as long.
    tiles = _tiles([*(g for g, r in zip(carriage, sides, strict=True) if r.paved),
                    *(j.fillets for j in corners), *route_quads, stands])  # fmt: skip

    def each(look, shut_m: float = 0.1) -> list:
        """`look(its road, whether points lie in it, the tile)` of every tile, in order."""
        def one(tile):
            x0, z0, x1, z1 = tile.bounds
            within = lambda p: (x0 <= p[0] < x1) and (z0 <= p[1] < z1)  # noqa: E731
            return look(road(tile, shut_m, TILE_ROOM_M), within, tile)

        return on_threads(one, tiles)

    def evened(find) -> tuple[list, list]:
        """(what to add, what to take off) for what `find` has of the edges of each tile."""
        def one(now, within, _tile):
            found = [w for w in find(now) if within(w.at)]
            return edge_swings.even_out(now, found) if found else None

        got = [g for g in each(one) if g is not None]
        return [a for a, _ in got], [b for _, b in got]

    def swings() -> list:
        return [f for got in each(lambda now, within, _tile: [
            f for f in edge_swings.find(now, net.curbs, green, ends) if within(f.middle)
        ]) for f in got]  # fmt: skip

    none = shapely.Polygon()
    found = swings()
    if found:
        again = [(f.middle, f.half_m + SWING_BESIDE_M) for f in found if not f.jog]
        cut = rebuilt(again, cut) if again else cut
        for f in swings():
            here = f.piece.buffer(0.02)
            if f.jog:  # (two readings that disagree: a long taper between them)
                now = road(here)
                lay(here.difference(now), here.intersection(now).difference(stands))
            elif f.into:
                lay(here, none)
            elif not any(shapely.LineString(r.xz).crosses(here) for r in sides):
                lay(none, here)
    thin = _union(each(
        lambda now, _within, tile: _union(edge_swings.hairs(now)).intersection(tile)))  # fmt: skip
    if not thin.is_empty:
        lay(none, thin.difference(stands))

    def curves(now, within, _tile):
        at = edge_swings.kinks(now, ends)
        return edge_swings.without_kinks(now, at[[within(p) for p in at]] if len(at) else at)

    for _ in range(2):
        got = each(curves)
        more, less = ([g for both in got for g in both[k]] for k in (0, 1))
        if not more and not less:
            break
        lay(_union(more), _union(less).difference(stands))
    more, less = evened(lambda now: edge_swings.unheld(now, net.curbs, green, ends, stands))
    if more:
        lay(_union(more), _union(less).difference(stands))
    for _ in range(2):
        more, less = evened(lambda now: edge_swings.wobbles(now, ends, stands))
        if not more:
            break
        lay(_union(more), _union(less).difference(stands))
    # What lies beside the moved edges: first the threads, which make slits of what is no road.
    thin = _union(each(lambda now, _within, tile: edge_swings.threads(now).intersection(tile), 0.0))
    thin = thin.difference(stands)
    lay(none, thin)
    if not thin.is_empty:  # (thinner than anything that is taken off the route on its own)
        over = _union(list(route_quads[shapely.intersects(route_quads, thin)]))
        cut = _clean(_union([cut, over.intersection(thin).buffer(0.002)]))
    lay(_union(each(lambda now, _within, tile: edge_swings.slits(now).intersection(tile), 0.0)),
        none)  # fmt: skip
    return cut


TILE_M, TILE_ROOM_M = 200.0, 60.0


def _tiles(parts: Sequence[shapely.Geometry]) -> list[shapely.Polygon]:
    """Squares of `TILE_M` that together hold all of the `parts`, only those with any in them."""
    parts = np.array([g for g in parts if not g.is_empty], object)
    if not len(parts):
        return []
    x0, z0, x1, z1 = shapely.total_bounds(parts) / TILE_M
    i, j = (v.ravel() for v in np.meshgrid(np.arange(np.floor(x0), np.floor(x1) + 1),
                                           np.arange(np.floor(z0), np.floor(z1) + 1)))  # fmt: skip
    boxes = shapely.box(i * TILE_M, j * TILE_M, (i + 1) * TILE_M, (j + 1) * TILE_M)
    used = np.unique(shapely.STRtree(boxes).query(parts, predicate="intersects")[1])
    return list(boxes[used])


CLEFT_M = 0.45  # two streets' ends that leave twice that or less between them are one road
CLEFT_LEAST_M, CLEFT_LEAST_M2 = 0.1, 0.3


def _clefts(whole: shapely.Geometry) -> shapely.Geometry:
    """The narrow gaps in a road `whole`. (Hairs along its curves are none: thousands of them
    make everything that follows slow.)"""
    shut = whole.buffer(CLEFT_M).buffer(-CLEFT_M).difference(whole)
    found = [p for p in _polygons(shut, CLEFT_LEAST_M2)
             if not p.buffer(-0.5 * CLEFT_LEAST_M).is_empty]  # fmt: skip
    return _union([p.buffer(0.02, join_style="mitre") for p in found])


CHANGED_M2 = 0.2  # so much moved at an intersection since: its curbs are fitted once more


def _roads_in(disc, sides, carriage, route_quads, corners, cut=None) -> tuple:
    """The pavement round an intersection (in `disc`), and what it is made of: the side roads'
    numbers, the route's pieces and the junctions whose corners reach in. `cut`: what was taken
    off the route already."""
    at = [k for k, g in enumerate(carriage) if g.intersects(disc) and sides[k].paved]
    quads = route_quads[shapely.intersects(route_quads, disc)]
    fills = [j for j in corners if j.fillets.intersects(disc)]
    route = list(quads)
    if cut is not None and cut.intersects(disc):  # (with no threads left beside the cut)
        thin = 0.5 * ROUTE_CUT_LEAST_M
        route = [_union(route).difference(cut).buffer(-thin).buffer(thin)]
    whole = _union([*(carriage[k].intersection(disc) for k in at), *route,
                    *(j.fillets for j in fills)])  # fmt: skip
    whole = _fine(_fine(whole).buffer(0.1, quad_segs=3).buffer(-0.1, quad_segs=3))
    return whole, at, quads, fills


def _fine(g: shapely.Geometry) -> shapely.Geometry:
    """`g` without the points that make no difference of `ROAD_FINE_M`: every rounding leaves
    some a millimetre apart, and among thousands of those the next takes a hundred times as
    long."""
    return shapely.simplify(g, ROAD_FINE_M)


def _unlike(a: shapely.Geometry, b: shapely.Geometry) -> float:
    """How much (m²) of two outlines differs, hairs along them aside."""
    thin = 0.5 * LEAST_MOVE_M
    return shapely.make_valid(a.symmetric_difference(b)).buffer(-thin).area


GAP_LEAST_M, GAP_BESIDE_M, GAP_CORNER_M = 0.5, 2.5, 9.0


def _close_gaps(sides, before: list, carriage: list, others: list, corners=()) -> None:
    """Gives the `carriage` of a street back what it had `before` where nothing is left of it in
    its own middle: a sidewalk's concrete across a lane is no end of it. `corners`: junctions
    with their fills as they were, which come back at a mouth that was closed."""
    cut = [k for k, (a, b) in enumerate(zip(before, carriage, strict=True))
           if a is not b and sides[k].paved]  # fmt: skip
    if not cut:
        return
    parts = np.array([g for g in (*carriage, *others) if g is not None and not g.is_empty], object)
    tree = shapely.STRtree(parts)
    for k in cut:
        line = shapely.LineString(sides[k].xz).intersection(before[k])
        here = _union(list(parts[tree.query(line, predicate="intersects")]))
        half = float(np.max(sides[k].model.half_width))
        back = []
        for gap in _lines(line.difference(here.buffer(0.05))):
            if gap.length < GAP_LEAST_M:
                continue
            a, b = (shapely.LineString(sides[k].xz).project(shapely.Point(q))
                    for q in (gap.coords[0], gap.coords[-1]))  # fmt: skip
            a, b = min(a, b) - GAP_BESIDE_M, max(a, b) + GAP_BESIDE_M
            strip = substring(shapely.LineString(sides[k].xz), max(a, 0.0), b)
            back.append(before[k].intersection(strip.buffer(half + 0.5, cap_style="flat")))
            near = strip.buffer(half + GAP_CORNER_M, cap_style="flat")
            for j, fill in corners:
                if fill is not j.fillets and fill.intersects(near):
                    j.fillets = _clean(_union([j.fillets, fill.intersection(near)]))
        if back:
            carriage[k] = _clean(_union([carriage[k], *back]).buffer(0.02).buffer(-0.02))


def _lines(g: shapely.Geometry) -> list[shapely.LineString]:
    return [p for p in shapely.get_parts(g) if p.geom_type == "LineString"]


CROSSED_M = 1.0  # land with so much of a lane's middle on it is a crossing
LAND_END_M = 2.0  # the radius of the curb where land beside a road begins and ends


def _no_crossing(land: list, lines: Sequence[np.ndarray]) -> list:
    """The `land` beside a road without the sidewalk that runs on across a lane's mouth: as high
    as the ground either side, but the lane (the middle `lines` of all) goes over it."""
    ways = _union([shapely.LineString(xz) for xz in lines if len(xz) > 1])
    return [p for p in land if p.intersection(ways).length < CROSSED_M]


def _rounded(road, land, disc) -> tuple[shapely.Geometry, shapely.Geometry]:
    """What to add to the `road` and to take off it, so that it turns into the `land` cut out of
    it in a curve, as a bay's end does, and not with a corner."""
    r = LAND_END_M
    near = land.buffer(r).intersection(disc.buffer(-2.0 * r))
    road = road.intersection(land.buffer(6.0 * r)).buffer(0.05).buffer(-0.05)
    # (in steps: an arc's own radius further out at once meets in its centre, and breaks)
    smooth = road.buffer(-r).buffer(r).buffer(0.9 * r).buffer(-0.9 * r)
    return tuple(_clean(a.difference(b).intersection(near)) for a, b in
                 ((smooth, road), (road, smooth)))  # fmt: skip


def _length_of(points: np.ndarray) -> float:
    """How long the row of `points` (N, 2) is, end to end."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    return float(np.hypot(*(hi - lo)))


def _distance_to(line: shapely.Geometry, at: np.ndarray) -> np.ndarray:
    """`shapely.distance` of many points to a long line, looked up piece by piece."""
    xy, which = shapely.get_coordinates(shapely.get_parts(line), return_index=True)
    k = np.flatnonzero(which[1:] == which[:-1])
    tree = shapely.STRtree(shapely.linestrings(np.stack([xy[k], xy[k + 1]], axis=1)))
    (mine, _), far = tree.query_nearest(at, all_matches=False, return_distance=True)
    out = np.empty(len(at))
    out[mine] = far
    return out


def _off_their_curbs(
    points: np.ndarray, road: shapely.Geometry, xs: Sequence[Intersection],
    keep_out: shapely.Geometry, verges: shapely.Geometry | None = None,
) -> list[tuple[np.ndarray, float]]:  # fmt: skip
    """Where between the intersections the real curbs (`points` (N, 2) of the scan) leave the
    built `road` for a while, as corners built out into the street and bus bays do: (middle,
    metres round it). A street of one width goes straight past those. Behind an edge without a
    curb (`verges`) stands no curb of the road: a bank, or the sidewalk's."""
    from driftmaps.geometry import outline_photo as op
    from driftmaps.geometry.street_curbs import FACE_M

    if not len(points) or road.is_empty:
        return []
    edge = road.boundary
    shapely.prepare(edge)
    shapely.prepare(road)
    points = np.unique(np.round(points, 1), axis=0)
    at = shapely.points(points)
    off = _distance_to(edge, at)
    off = np.where(shapely.contains(road, at), -off, off) - FACE_M
    bad = (np.abs(off) > BETWEEN_OFF_M) & (np.abs(off) < BETWEEN_MOST_M)
    bad &= ~shapely.dwithin(at, keep_out, 1.0)
    if verges is not None and not verges.is_empty:
        bad &= (off < 0.0) | ~shapely.dwithin(at, verges, BEHIND_VERGE_M)
    for x in xs:
        full = op.FULL_M if x.kind == "signal" else op.SMALL_M[0]
        bad &= np.hypot(*(points - x.centre).T) > full - 2.0
    # (the corners of a driveway's mouth leave the street too, for a few metres)
    far = np.flatnonzero(bad & (off > 0.0))
    if len(far):
        near = shapely.union_all(shapely.buffer(at[far], BETWEEN_NEXT_M))
        for p in _polygons(near, 0.0):
            mine = far[shapely.contains(p, at[far])]
            if _length_of(points[mine]) < BETWEEN_BAY_M:
                bad[mine] = False
    if not bad.any():
        return []
    out = []
    # (a car or a driveway in the curb does not end a stretch; both sides are one place)
    for p in _polygons(shapely.union_all(shapely.buffer(at[bad], BETWEEN_GAP_M)), 0.0):
        mine = points[bad][shapely.contains(p, at[bad])]
        middle = mine.mean(axis=0)
        way = np.linalg.svd(mine - middle, full_matrices=False)[2][0]
        u = (mine - middle) @ way
        if np.ptp(u) < BETWEEN_LEAST_M or len(mine) * op.ALONG_M < BETWEEN_LEAST_M:
            continue
        parts = int(np.ptp(u) // (2.0 * op.FULL_M)) + 1
        step = np.ptp(u) / parts
        out += [(middle + way * (u.min() + (k + 0.5) * step), 0.5 * step + BETWEEN_GAP_M)
                for k in range(parts)]  # fmt: skip
    return out


OFF_CURB_WRONG = 4.0


def _until_it_fits(
    whole, edges, disc, read, times: int = 3, medians=(), scan=None
) -> tuple[shapely.Geometry, shapely.Geometry]:
    """What to add to the road `whole` and to take off it until its edges lie where they are
    seen: moved, `read` again from there (`times`: once for the photo alone, which is vague),
    and at last without spurs and dents. To leave a curb that the `scan` has for where it has
    none counts as far off: what fitted better as a whole had bowed a corner into the road."""
    from driftmaps.geometry import outline_photo as op

    best = None
    for steep in op.STEEP if times > 1 else (None,):
        now = whole
        if steep != op.STEEP[0] and best is not None:
            edges = read(whole, steep=steep)
        for k in range(times):
            more, less = op.redrawn(now, edges)
            now = _fine(_clean(_union([now, more]).difference(less)))
            moved = max((float(np.abs(e.move).max()) for e in edges), default=0.0)
            if times == 1:
                best = (0.0, now, more, less, 1)
                break
            # (moving on can also go too far: the time counts that fits best)
            edges = read(now, steep=steep)
            # (always by the same measure: a line that may go anywhere finds itself right)
            wrong = sum(e.wrong for e in (edges if steep == op.STEEP[0] else read(now)))
            if scan is not None:
                left = edge_swings.off_their_curbs(whole, now, scan)
                wrong += OFF_CURB_WRONG * sum(p.area for p in left)
            if best is None or wrong < best[0] - op.BETTER_M2:
                best = (wrong, now, more, less, k + 1)
            if moved < op.AGAIN_M:
                break
        if best[0] < op.BETTER_M2:
            break
    _, now, more, less, moves = best
    left = [] if scan is None else edge_swings.off_their_curbs(whole, now, scan)
    if left:  # (every time: there it stays as it was)
        left = _union(left)
        now, moves = _clean(_union([now.difference(left), whole.intersection(left)])), 2
    if times > 1:  # (with a scan)
        right = corner_fix.put_right(now, read)
        if right is not now:
            now, moves = _clean(right), 2
    core = disc.buffer(-3.0)  # (at the disc's rim the roads are cut off)
    spurs, dents = op.notches(_road_and_islands(now, medians, disc))
    spurs, dents = ([p.buffer(0.02) for p in g if core.contains(p)] for g in (spurs, dents))
    if moves == 1:  # (what was cut and added, not the difference: that has hairs)
        if dents:
            more, less = _clean(_union([more, *dents])), _clean(less.difference(_union(dents)))
        if spurs:
            more, less = _clean(more.difference(_union(spurs))), _clean(_union([less, *spurs]))
        return more, less
    now = _clean(_union([now, *dents]).difference(_union(spurs)))
    hair = LEAST_MOVE_M / 2.0
    return tuple(_clean(a.difference(b).buffer(-hair).buffer(1.2 * hair))
                 for a, b in ((now, whole), (whole, now)))  # fmt: skip


def _road_and_islands(road, medians, disc) -> shapely.Geometry:
    """The `road` inside its outer curbs, with what stands in it."""
    near = [m for m in medians if m.intersects(disc)]
    whole = _union([road, *near]).buffer(0.6).buffer(-0.6)
    return _union([
        shapely.Polygon(p.exterior, [r for r in p.interiors
                                     if shapely.Polygon(r).area > ISLAND_MOST_M2])
        for p in _polygons(whole, 0.0)
    ])  # fmt: skip


def _whole_medians(medians, curbs: CurbScan) -> list[tuple[shapely.Polygon, str]]:
    """The `medians` with those joined that touch or are one in the laser scan."""
    out = [(p, k) for p, k in medians if k == "grass"]
    raised = [(p, k) for p, k in medians if k != "grass"]
    gaps = median_sides.gaps([p for p, _ in raised], curbs)
    touch = 0.5 * median_sides.GAP_LEAST_M + 0.01
    whole = _union([*(p for p, _ in raised), *gaps]).buffer(touch).buffer(-touch)
    for p in _polygons(whole, 0.05):
        mine = [(q.intersection(p).area, k) for q, k in raised if q.intersects(p)]
        out.append((p, max(mine)[1] if mine else "raised_concrete"))
    return out


def _without_jog(p: shapely.Polygon, disc: shapely.Geometry) -> shapely.Polygon:
    """A median that leaves the `disc`, inside which it is drawn as scanned, without the step in
    its sides there: they go straight from `JOG_M` before to `JOG_M` after. One that ends nearer
    to it than that stays as it is: its front went with the step."""
    at = shapely.get_coordinates(p.exterior.intersection(disc.boundary))
    if not len(at):
        return p
    crossed = shapely.MultiPoint(at)
    for part in (*_polygons(p.intersection(disc), 0.0), *_polygons(p.difference(disc), 0.0)):
        far = shapely.distance(shapely.points(shapely.get_coordinates(part.exterior)), crossed)
        if far.max() < JOG_M + 1.0:
            return p
    ring = np.asarray(shapely.segmentize(p.exterior, 1.0).coords)[:-1]
    keep = cKDTree(at).query(ring)[0] > JOG_M
    if keep.sum() < 4:
        return p
    q = shapely.Polygon(ring[keep], p.interiors).buffer(0)
    fine = q.geom_type == "Polygon" and q.symmetric_difference(p).area < JOG_MOST_M2 * len(at)
    return shapely.simplify(q, 0.02) if fine else p


def _in_the_road(stand: list, road: shapely.Geometry) -> list:
    """`stand` (see `_islands_as_scanned`) without what the finished `road` leaves out anyway:
    the ground inside a loop has the loop's own curb round it. But a gap hardly larger than the
    island in it is there for that."""
    out = []
    for disc, found in stand:
        keep = []
        for q in found:
            near = road.intersection(q.buffer(8.0)).buffer(0.1).buffer(-0.1)
            if q.difference(near).area < 0.5 * q.area:
                keep.append(q)
                continue
            gaps = [g for g in _polygons(q.buffer(7.0).difference(near), 0.0) if g.intersects(q)]
            more = _union(gaps).difference(q.buffer(STRIP_M))  # (a gap's pointed ends are none)
            if more.buffer(-0.5 * HOLE_THIN_M).is_empty:
                keep.append(q)
        out.append((disc, keep))
    return out


def _loops_as_scanned(islands, stand) -> list[shapely.Geometry]:
    """The turning loops' `islands` as the laser scan has them, where it shows one that fills
    about the same place (`stand`: see `_islands_as_scanned`)."""
    out = []
    for isl in islands:
        seen = [q for disc, found in stand if disc.contains(isl) for q in found
                if q.intersection(isl).area > LOOP_ALIKE * q.union(isl).area]  # fmt: skip
        out.append(max(seen, key=lambda q: q.intersection(isl).area) if seen else isl)
    return out


LOOP_ALIKE = 0.6
LOOP_BESIDE_M, LOOP_MOST_M = 6.0, 40.0  # so much round a loop's island is read; of no larger one


def _loops_apart(islands, stand, paved, curbs) -> list[tuple[shapely.Geometry, list]]:
    """What stands in the turning loops that lie at no intersection, as `stand` has it for the
    others. `paved`: pieces of the road's surface."""
    from driftmaps.geometry import curb_scan

    out, paved = [], np.array([g for g in paved if not g.is_empty], object)
    for isl in islands:
        x0, z0, x1, z1 = isl.bounds
        half = 0.5 * max(x1 - x0, z1 - z0) + LOOP_BESIDE_M
        if half > LOOP_MOST_M or any(disc.contains(isl) for disc, _ in stand):
            continue
        mid = (0.5 * (x0 + x1), 0.5 * (z0 + z1))
        patch = curbs.patch(mid, half + 4.0)
        if patch is None:
            continue
        disc = shapely.Point(mid).buffer(half)
        road = _union([isl, *paved[shapely.intersects(paved, disc)]]).buffer(0.1).buffer(-0.1)
        found = curb_scan.standing(patch, road, disc)[0]
        out.append((disc, curb_scan.with_holes(patch, found, isl)))
    return out


def _islands_as_scanned(
    medians, stand, own, lanes, ground, sure: list | None = None
) -> list[tuple[shapely.Polygon, str]]:
    """The raised `medians` with those near the intersections as the laser scan has them
    (`stand`: the disc of each and what stands there): moved, added, and taken away where the
    ground is flat. `own`: roundabouts and turning loops, which have theirs. Into `sure` goes
    where they are now as the scan has them."""
    from driftmaps.geometry.refuges import kind_of

    out = [(p, k) for p, k in medians if k == "grass"]
    flat = _union([p for p, _ in out] + [own])
    raised = [(p, k) for p, k in medians if k != "grass"]
    sure = [] if sure is None else sure
    for disc, found in stand:
        found = [q for q in found if not q.intersects(flat)]
        after = []
        beyond = disc.buffer(SCAN_BEYOND_M)
        for p, k in raised:
            mine = [q for q in found if q.intersection(p).area > 0.25 * min(q.area, p.area)]
            # Beyond the disc too, as far as the scan was read, if it has the median there.
            at, wide = disc, disc.buffer(SCAN_BEYOND_M - 2.0)
            ring = p.intersection(wide.difference(disc))
            if mine and _union(mine).intersection(ring).area >= SCAN_RING_SHARE * ring.area:
                at = wide
            # (one that was begun too late goes on into the disc)
            into = bool(mine) and _union(mine).intersection(disc).area > SCAN_ISLAND_LEAST_M2
            if not p.intersects(at) and not into:
                after.append((p, k))
                continue
            found = [q for q in found if not any(q is m for m in mine)]
            rest = p.difference(at.buffer(0.01))
            # (its last metres beyond the disc: the scan has them too)
            rest = _union([q for q in _polygons(rest, 0.0) if not beyond.contains(q)])
            reach = at.union(rest.buffer(1.0)) if not rest.is_empty else None
            now = [m if reach is None else m.intersection(reach.union(p)) for m in mine]
            sure += [m.buffer(0.6).intersection(at.buffer(-1.0)) for m in now]
            whole = _union([rest, *now]).buffer(0.4).buffer(-0.8).buffer(0.4)
            after += [(_without_jog(q, at), k) for q in _polygons(whole, 0.05)
                      if q.area >= SCAN_ISLAND_LEAST_M2]  # fmt: skip
        # A long median of which another place has the rest, and that hardly overlaps with this.
        for q in [q for q in found if q.intersects(disc)]:
            k = next((k for k, (p, _) in enumerate(after) if p.intersects(q)), None)
            if k is not None and q.difference(after[k][0]).area > SCAN_ISLAND_LEAST_M2:
                both = _union([after[k][0], q]).buffer(0.4).buffer(-0.8).buffer(0.4)
                after[k : k + 1] = [(g, after[k][1]) for g in
                                    _polygons(both, SCAN_ISLAND_LEAST_M2)]  # fmt: skip
                sure.append(q.buffer(0.6).intersection(disc.buffer(-1.0)))
        have = _union([p for p, _ in after]).buffer(0.3)
        after += [(q, kind_of(q, lanes, ground)) for q in found
                  if q.intersects(disc) and not q.intersects(have)]  # fmt: skip
        raised = after
    return out + raised


def _cut_noses(
    medians: Sequence[tuple[shapely.Polygon, str]], xs: Sequence[Intersection]
) -> tuple[list[tuple[shapely.Polygon, str]], shapely.Geometry]:
    """The raised medians ending behind the crosswalks (`intersections.nose_cut`), and the
    ground in front of their noses, which is paved."""
    from driftmaps.geometry import divided

    cut = _union([ix.nose_cut(a) for x in xs for a in x.arms if a.divided])
    if cut.is_empty:
        return list(medians), shapely.Polygon()
    # All of it is paved, also where no median was built (carriageways nearly touching: their
    # gravel shoulders met there in a spike across the crosswalk).
    grass = _union([p for p, kind in medians if kind == "grass"])
    out, fill = [], [cut if grass.is_empty else cut.difference(grass.buffer(0.1))]
    for p, kind in medians:
        if kind == "grass" or not p.intersects(cut):
            out.append((p, kind))
            continue
        for q in _polygons(p.difference(cut), 0.05):
            if q.area < divided.MIN_MEDIAN_AREA_M2 or divided.median_length(q) < (
                divided.MIN_MEDIAN_LEN_M
            ):
                fill.append(q)
            else:
                out.append((q, kind))
    # Grown to meet the carriageways either side (the strips stop 2 cm short of them).
    return out, _union(fill).buffer(0.06, join_style="mitre")


def _open_ends(
    sides: Sequence[SideRoad], carriage: Sequence[shapely.Geometry], level: set[int],
    by_node: Mapping[int, Sequence[tuple[int, str]]], bare, route: shapely.Geometry,
    fillets: Mapping[int, shapely.Geometry],
) -> shapely.Geometry:  # fmt: skip
    """Where curbed service roads end on a plaza's pavement (they go on as roads of the plaza,
    `level`, or the photo shows pavement ahead): the curb and the sidewalk stop there. Closed
    round the end they lay across the way in, 15 cm high."""
    curbed = [sr.urban is not None and float(np.mean(sr.urban)) > 0.5 for sr in sides]
    section = float(section_width(SIDEWALK_LOCAL_M))
    out = []
    for sr, on in zip(sides, curbed, strict=True):
        if not on or sr.highway != "service":
            continue
        for k, (kind, node) in ((0, sr.start), (-1, sr.end)):
            others = {i for i, _ in by_node.get(node, ()) if i != sr.index}
            if kind not in ("road", "end") or not others <= level:
                continue
            d = sr.model.forward[k, [0, 2]] * (-1.0 if k == 0 else 1.0)
            d = d / max(np.linalg.norm(d), 1e-9)
            p, hw = sr.xz[k], float(sr.model.half_width[k])
            ahead = np.array([p + d, p + d * OPEN_LOOK_M])
            if not others and not (bare(ahead, np.array([hw])) and bare(ahead, np.zeros(1))):
                continue
            reach = hw + section + 2.0
            end = shapely.LineString([p - d * OPEN_BACK_M, p + d * reach])
            end = end.buffer(reach, cap_style="flat")
            if others and node in fillets:  # the corners into the plaza's roads, not back along it
                front = shapely.LineString([p - d * OPEN_BACK_M, p + d * 60.0]).buffer(
                    60.0, cap_style="flat")  # fmt: skip
                corners = fillets[node].buffer(section + 0.5)
                end = shapely.union(end, corners.intersection(front))
            out.append((sr.index, end))
    if not out:
        return shapely.Polygon()
    # ... but never the curb of the next street (6 cm of its walk, or a ribbon stays beside it)
    rest = [shapely.union_all([route.intersection(g.buffer(section + 1.0)), *(
                c for i, c in enumerate(carriage)
                if curbed[i] and i != own and c.distance(g) < section)]).buffer(section - 0.06)
            for own, g in out]  # fmt: skip
    cut = _union([g.difference(r) for (_, g), r in zip(out, rest, strict=True)])
    # without strips that would only slit the gutter
    return cut.buffer(-0.5, join_style="mitre").buffer(0.5, join_style="mitre")


def _urban_section(
    sides: Sequence[SideRoad],
    carriage: Sequence[shapely.Geometry],
    junctions: Sequence[Junction],
    model: RoadModel,
    route_useg: np.ndarray,
    near: np.ndarray,
    hidden: np.ndarray,
    asphalt_q: np.ndarray,
    sh_left_q: np.ndarray,
    sh_right_q: np.ndarray,
    masks: RouteMasks,
    taken: shapely.Geometry,
    walks,
    decks: Sequence[Deck] = (),
    rings: Sequence[shapely.Geometry] = (),
    route_oneway: np.ndarray | None = None,
    open_ends: shapely.Geometry | None = None,
    route_cut: shapely.Geometry | None = None,
    route_walks: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[dict[str, shapely.Geometry], shapely.Geometry]:
    """(band polygons, curbed asphalt) of the urban section around the curbed side roads and
    round the route's urban junction mouths (`streetscape.urban_bands`), none past an
    abutment (`decks`) nor round a road's end that opens on a plaza (`open_ends`)."""
    from driftmaps.geometry import streetscape as sts

    ids = [
        sr.index
        for sr in sides
        if sr.paved and sr.urban is not None and float(np.mean(sr.urban)) > 0.5
    ]
    uset = set(ids)
    parts = [carriage[k] for k in ids]
    for j in junctions:
        if j.fillets is None or j.fillets.is_empty:
            continue
        on_urban_route = j.route_s is not None and bool(
            route_useg[min(model.index_at(j.route_s), len(route_useg) - 1)]
        )
        if on_urban_route or any(k in uset for k, _ in j.legs):
            parts.append(j.fillets)
    ri = np.flatnonzero(near & ~hidden & route_useg)
    cut = route_cut is not None and not route_cut.is_empty
    route = list(asphalt_q[ri])
    parts += [_union(route).difference(route_cut)] if cut and route else route
    if not parts:
        return {}, shapely.Polygon()
    curbed = _union(parts)
    for ring in rings:  # roundabouts that curbed streets lead into get the curb all round
        if shapely.intersects(ring, curbed):
            parts += [shapely.Polygon(p.exterior) for p in _polygons(ring, 1.0)]
    base = _union(parts)
    taken = _union([taken, *(shapely.LineString(d.xz).buffer(
        float(d.model.outer.max()) + 6.0, cap_style="flat") for d in decks)])  # fmt: skip
    if open_ends is not None and not open_ends.is_empty:
        taken = _union([taken, open_ends])
    # Everything else keeps its surface: the network's paved areas, islands and shoulders, the
    # route's asphalt and the route's own shoulders or urban section where they stay.
    wide = np.flatnonzero(np.convolve((near & ~hidden).astype(float), np.ones(41), "same") > 0)
    kept = [
        q
        for q, k in zip(
            np.concatenate([sh_left_q[wide], sh_right_q[wide]]),
            np.concatenate([masks.shoulder_left[wide], masks.shoulder_right[wide]]),
            strict=True,
        )
        if k
    ]
    exclude = _union([taken, *asphalt_q[wide], *kept])
    if cut:
        exclude = exclude.difference(route_cut)
    # The sidewalk does not turn into a street that has no curb: it would end at its shoulder.
    no_walk = []
    reach = float(sts.section_width(sts.SIDEWALK_LOCAL_M)) + 0.5
    for j in junctions:
        open_legs = [carriage[k] for k, _ in j.legs if k not in uset
                     and sides[k].highway not in ("service", "track")]  # fmt: skip
        if open_legs and j.fillets is not None and not j.fillets.is_empty:
            beside = _union([g.intersection(shapely.Point(j.xz).buffer(40.0)) for g in open_legs])
            for p in _polygons(j.fillets, 0.05):
                if p.distance(beside) < 0.05:
                    no_walk.append(p.buffer(reach).intersection(beside.buffer(reach)))
    # Along the asphalt paths, per width added to the boulevard: (with a sidewalk, without).
    zones: dict[float, tuple[list, list]] = {}

    def path_zones(xz, left2, half_width, s, far) -> list[sts.PathSide]:
        got = walks.path_sides(xz, left2, half_width, s, far) if walks else []
        for p, sign in zip(got, (1.0, -1.0), strict=False):
            for which, flags in enumerate((p.beside, p.alone)):
                for shift in np.unique(p.shift[flags]).tolist():
                    for a, b in _runs(flags & (p.shift == shift)):
                        out = half_width[a : b + 1] + PATH_ZONE_M + shift
                        outer = xz[a : b + 1] + left2[a : b + 1] * sign * out[:, None]
                        if len(outer) > 1:
                            ring = np.concatenate([xz[a : b + 1], outer[::-1]])
                            zones.setdefault(shift, ([], []))[which].append(
                                shapely.make_valid(shapely.Polygon(ring)))  # fmt: skip
        return got

    strips: list[shapely.Geometry] = []  # up to the surveyed sidewalks beside the streets
    flow = np.asarray(route_oneway) if route_oneway is not None else np.zeros(len(model))
    far = (flow <= 0, flow >= 0)
    main = SimpleNamespace(model=model, xz=model.centre[:, [0, 2]])
    got = path_zones(main.xz, model.left[:, [0, 2]], model.half_width, model.s, far)
    if route_walks is not None and walks:
        # (only where the route's section is made here: elsewhere its own lies beside it)
        here = np.zeros(len(model), bool)
        here[ri] = here[ri + 1] = True
        walked = tuple(np.asarray(w, bool) & here for w in route_walks)
        strips += _walk_strips(main, walks, far, walked, got)
        # Its corners have no sidewalk on a side where it has none (but across a street's mouth
        # it has none either way).
        for walk, sign in zip(route_walks, (1.0, -1.0), strict=True):
            for a, b in _runs(~np.asarray(walk, bool)):
                if model.s[b] - model.s[a] > NO_WALK_LEAST_M:
                    no_walk.append(_beside_strip(main, sign, a, b, model.half_width + reach))
    for k in ids:
        sr = sides[k]
        m = sr.model
        n = len(m)
        xz = sr.xz
        left2 = m.left[:, [0, 2]]
        # No far probe on the left of a one-way carriageway's traffic (a divided road's median).
        go = is_oneway(sr.tags) * (1 if sr.along else -1)
        far = (go <= 0, go >= 0)
        municipal = walks.sides(xz, left2, m.half_width, far) if walks else None
        wl, wr = sts.walk_sides([sr.tags] * n, np.full(n, sr.along), sr.urban, municipal, m.s)
        got = path_zones(xz, left2, m.half_width, m.s, far)
        for p, w in zip(got, (wl, wr), strict=False):
            w |= p.beside | p.alone
        if walks:
            strips += _walk_strips(sr, walks, far, (wl, wr), got)
        reach = m.half_width + float(sts.section_width(sts.SIDEWALK_LOCAL_M)) + 0.5
        for mask, sign in ((wl, 1.0), (wr, -1.0)):
            for a, b in _runs(~mask):
                if b - a < 1:
                    continue
                no_walk.append(_beside_strip(sr, sign, a, b, reach))
    bands = sts.urban_bands(
        base, exclude, _union(no_walk) if no_walk else None,
        paths={shift: (_union(a), _union(b)) for shift, (a, b) in zones.items()},
    )  # fmt: skip
    if walks and walks.concrete.lines:
        sts.surveyed_walks(
            bands, base, walks.concrete.lines, exclude, _union(strips),
            _union([g for pair in zones.values() for both in pair for g in both]),
        )  # fmt: skip
    return {k: v for k, v in bands.items() if not v.is_empty}, base


def _beside_strip(sr, sign: float, a: int, b: int, reach: np.ndarray) -> shapely.Geometry:
    """From the middle of the road `sr` out to `reach` (N,) on one side, stations a to b."""
    inner = sr.xz[a : b + 1]
    outer = inner + sr.model.left[a : b + 1][:, [0, 2]] * sign * reach[a : b + 1, None]
    return shapely.make_valid(shapely.Polygon(np.concatenate([inner, outer[::-1]])))


LAWN_WALK_M = 10.0  # a street's sidewalk lies at most this far from its asphalt


def _lawn_walks(sides: Sequence[SideRoad], walks) -> list[np.ndarray]:
    """The surveyed sidewalks (AC XZ) along the streets without curbs: these have no urban
    section (`SideRoad.urban`), so their sidewalk lies on the ground like any path
    (`geometry.open_ground`)."""
    beside = _union([
        shapely.LineString(sr.xz).buffer(float(sr.model.half_width.max()) + LAWN_WALK_M)
        for sr in sides if len(sr.xz) > 1 and sr.paved and sr.tags.get("highway") != "service" and (
            sr.urban is None or not np.any(sr.urban))
    ])  # fmt: skip
    if not walks or beside.is_empty:
        return []
    out = []
    for ln in walks.concrete.lines:
        part = shapely.LineString(ln).intersection(beside)
        out += [shapely.get_coordinates(p) for p in shapely.get_parts(part)
                if p.geom_type == "LineString" and p.length > 3.0]  # fmt: skip
    return out


NO_WALK_LEAST_M = 40.0


def _walk_strips(sr: SideRoad, walks, far, on, paths) -> list[shapely.Geometry]:
    """Beside the street `sr`: from its edge to the outer side of its surveyed sidewalks (`on`:
    left, right (N,)), but not where an asphalt path runs (`paths`)."""
    from driftmaps.geometry import streetscape as sts

    m, left2 = sr.model, sr.model.left[:, [0, 2]]
    w = sts.SIDEWALK_LOCAL_M
    shifts = walks.shifts(sr.xz, left2, m.half_width, m.s, np.full(len(m), w), far)
    out = []
    for k, sign in enumerate((1.0, -1.0)):
        mask = on[k] & (shifts[k] != 0.0)
        if k < len(paths):
            mask &= ~(paths[k].beside | paths[k].alone)
        reach = m.half_width + float(sts.section_offsets(w)[0][4]) + shifts[k] + w / 2
        for a, b in _runs(mask):
            if b - a < 1:
                continue
            out.append(_beside_strip(sr, sign, a, b, reach))
    return out


def _urban_gap(
    sh_left_q: np.ndarray,
    sh_right_q: np.ndarray,
    removed: Mapping[str, np.ndarray],
    idx: np.ndarray,
    covered: shapely.Geometry,
) -> shapely.Geometry:
    """The part of the route's urban shoulders the network replaced (segments `idx`) that
    nothing covers: at a junction corner, the wedge between the route's and the side road's
    bands. The route's terrain hole still spans it (the shoulder is not hidden, only not
    drawn), so without a surface it is a hole to the sky: it becomes boulevard."""
    gone = [
        q
        for q, g in zip(
            np.concatenate([sh_left_q[idx], sh_right_q[idx]]),
            np.concatenate([removed["left"][idx], removed["right"][idx]]),
            strict=True,
        )
        if g
    ]
    if not gone:
        return shapely.Polygon()
    return _union(_polygons(_union(gone).difference(covered), MIN_PIECE_M2))


def urban_section_meshes(
    net: RoadNetwork, mouths: shapely.Geometry | None, options: NetworkOptions
) -> tuple[list[ScenePiece], list[MeshData]]:
    """(KN5 pieces, meshes) of the network's urban section, with the curb lowered inside the
    driveway `mouths` (their boulevard paved: an apron)."""
    from driftmaps.geometry import streetscape as sts

    batch = Batcher(options.batch_m)
    meshes: list[MeshData] = []
    if not net.urban_bands or net.height is None:
        return [], []
    fn = sts.band_heights(
        net.urban_base, net.height, mouths=mouths, transition_m=CURB_CUT_TRANSITION_M
    )
    if not net.route_cut.is_empty:  # over the route's asphalt, not in it
        level, over = fn, net.route_cut.buffer(0.02)
        shapely.prepare(over)

        def fn(xz):
            at = np.asarray(xz, np.float64).reshape(-1, 2)
            return level(at) + ROUTE_CUT_LIFT_M * shapely.intersects_xy(over, at[:, 0], at[:, 1])

    # Every band is split along the curb cut's outline and along the end of its transition,
    # so neighbouring bands have the same vertices where the curb starts and ends to drop (one
    # band's straight edge over the other's dip was a hole at the foot of the curb).
    cut = split_at = None
    if mouths is not None and not mouths.is_empty:
        cut = mouths.buffer(CURB_CUT_TRANSITION_M, cap_style="flat", join_style="mitre")
        split_at = mouths
    polys: list[tuple[str, shapely.Polygon]] = []
    for name, key in [(n, k) for n, k, _ in sts.BANDS] + [sts.PATH_BAND, sts.FRONT_BAND]:
        geom = net.urban_bands.get(name)
        if geom is None or geom.is_empty:
            continue
        pieces = [(key, geom)]
        if cut is not None:
            inside = "apron" if name in ("boulevard", "front") else key
            near = geom.intersection(cut)
            pieces = [
                (key, geom.difference(cut)),
                (inside, near.difference(split_at)),
                (inside, near.intersection(split_at)),
            ]
        polys += [(k, poly) for k, g in pieces for poly in _polygons(g, MIN_PIECE_M2)]
    for (k, _), mesh in zip(polys, mesh_polygons(
        [p for _, p in polys], fn, cell_m=options.cell_m, seg_m=sts.BAND_SEG_M,
        uv_tile_m=[{"sidewalk": 1.5, "front": 1.5, "path": 4.0}.get(k, 2.0) for k, _ in polys],
    ), strict=True):  # fmt: skip
        if mesh is not None:
            batch.add(k, mesh)
            meshes.append(mesh)
    return batch.pieces(), meshes


def _open_lots(net: RoadNetwork, road: shapely.Geometry) -> None:
    """Finds the lots that lie open to the street (`geometry.open_lots`) and takes the sidewalk
    and the strip beside it off them; the curb drops to them."""
    from driftmaps.geometry.open_lots import open_lots

    net.open_lots = open_lots(net)
    if not net.open_lots:
        return
    bands, lots = net.urban_bands, _union(net.open_lots)
    edge = _union([bands.get(k) for k in ("curb", "gutter")])
    net.lot_mouths = _polygons(edge.intersection(lots.buffer(0.8)), MIN_PIECE_M2)
    edge = []
    for k, band in bands.items():
        if k not in ("curb", "gutter") and band is not None and band.intersects(lots):
            edge.append(band.intersection(lots))
            bands[k] = band.difference(lots)
    net.lot_edge = _union(edge)
    net.polygons["urban"] = _union(list(bands.values()))
    net.paved = _union([road, *bands.values()])


def level_lots(net: RoadNetwork, edge: np.ndarray) -> np.ndarray:
    """(N, 3) a route's outer `edge`, level with the road where an open lot is beside it: the
    ground joins it there, and would rise to a sidewalk that is not built."""
    if net.lot_edge.is_empty or net.height is None:
        return edge
    on = shapely.contains_xy(net.lot_edge.buffer(0.2), edge[:, 0], edge[:, 2])
    out = np.array(edge, float)
    out[on, 1] = net.height(out[on][:, [0, 2]])
    return out


def _pave_front(
    front: PavedFront, bands: dict[str, shapely.Geometry], model: RoadModel, useg: np.ndarray,
    masks: RouteMasks,
) -> None:  # fmt: skip
    """Moves the paved part of the boulevard into a band of its own ("front") and marks the
    route's stretches."""
    from driftmaps.geometry.road import footprint_polygon

    xz, left = model.centre[:, [0, 2]], model.left[:, [0, 2]]
    offs = section_offsets(SIDEWALK_LOCAL_M)[0]
    strips = [bands.get("boulevard", shapely.Polygon())]
    if useg.any():
        for sign in (1.0, -1.0):
            a, b = (model.centre + sign * model.left * (model.half_width + offs[k])[:, None]
                    for k in (3, 4))  # fmt: skip
            strips.append(footprint_polygon(*((b, a) if sign > 0 else (a, b)), useg))
    area = front.area(strips)
    if area.is_empty:
        return
    shapely.prepare(area)
    for name, sign in (("front_left", 1.0), ("front_right", -1.0)):
        at = xz + sign * left * (model.half_width + BOULEVARD_MID_M)[:, None]
        at = 0.5 * (at[:-1] + at[1:])
        setattr(masks, name, useg & shapely.contains_xy(area, at[:, 0], at[:, 1]))
    grass = strips[0]
    paved = [p for p in _polygons(grass.intersection(area), MIN_PIECE_M2)]
    if paved:
        bands["front"] = _union(paved)
        bands["boulevard"] = grass.difference(bands["front"])


def _seg_mask(idx: np.ndarray, n: int) -> np.ndarray:
    m = np.zeros(n, bool)
    m[idx] = True
    return m


BULB_LEAST_M = 7.0  # a smaller turning circle is none
BULB_CLEAR_M = 3.0  # from its curb to another road's


def _room_at_end(sr: SideRoad, sides: Sequence[SideRoad], model: RoadModel) -> float:
    """How large a turning circle fits at the road's dead end, beside the other roads."""
    end = sr.model.centre[-1, [0, 2]]
    room = np.inf
    for m in [model, *(o.model for o in sides if o is not sr)]:
        far = np.hypot(*(m.centre[:, [0, 2]] - end).T) - m.half_width
        room = min(room, float(far.min()))
    return room - BULB_CLEAR_M


def _bulb(
    sr: SideRoad, turning: Mapping[int, NetNode], nodes_known: bool, room: float = np.inf
) -> shapely.Geometry | None:
    """A cul-de-sac bulb at a side road's dead end: an OSM turning circle (radius from its
    `diameter` tag, else `TURNING_CIRCLE_RADIUS_M`), or, where OSM nodes are unknown, at a
    residential dead end."""
    node = sr.end[1]
    tc = turning.get(node)
    if tc is None and (nodes_known or sr.highway not in ("residential", "living_street")):
        return None
    r = TURNING_CIRCLE_RADIUS_M
    if tc is not None:
        d = parse_width(tc.tags.get("diameter"))
        if d is not None and d > 0:
            r = float(np.clip(d / 2.0, 9.0, 15.0))
        if tc.tags.get("highway") == "turning_loop":
            r = max(r, 15.0)
    r = min(r, room)  # (a street that was closed beside a crossing ends right at its corner)
    if r < BULB_LEAST_M:
        return None
    end = sr.model.centre[-1, [0, 2]]
    fwd = sr.model.forward[-1, [0, 2]]
    fwd = fwd / max(np.linalg.norm(fwd), 1e-9)
    # OSM puts the turning circle node in the middle of the bulb: centre the disc on it and
    # round the corners where the road widens into it (radius `rr`).
    disc = shapely.Point(end).buffer(r, quad_segs=16)
    hw = float(sr.model.half_width[-1])
    rr = 8.0
    road = shapely.LineString([end - fwd * (r + rr + 5.0), end]).buffer(hw, cap_style="flat")
    closed = disc.union(road).buffer(rr, quad_segs=8).buffer(-rr, quad_segs=8)
    return closed.difference(road.difference(disc))


def _side_lanes(sr: SideRoad, right_hand: bool = True):
    """The lane layout of a side road along its own stations (`geometry.lanes`)."""
    from driftmaps.geometry import lanes as lanes_mod

    wl = lanes_mod.way_lanes(sr.tags, sr.along)
    if sr.oneway < 0:  # traffic runs against s: its lanes are the "backward" ones
        wl = lanes_mod.WayLanes(0, wl.forward, (), wl.turn_forward, 0, wl.tagged, wl.bike)
    rule = lanes_mod.road_lanes(sr.model.half_width, [wl] * len(sr.model), right_hand=right_hand)
    return apply_layout(rule, sr.fit)


@dataclass
class _RoadsHere:
    """What `_legs` needs to know about the roads around a junction."""

    sides: Sequence[SideRoad]
    carriage: Sequence[shapely.Geometry]
    model: RoadModel
    highway: Sequence[str]
    oneway: np.ndarray
    asphalt_q: np.ndarray
    hidden: np.ndarray
    route_way_id: np.ndarray | None
    route_way_tags: Mapping[int, Mapping[str, str]] | None
    route_segments: set[tuple[int, int]]
    coords: Mapping[int, np.ndarray]
    route_lanes: object = None
    right_hand: bool = True

    def route_key(self, i: int) -> frozenset[str]:
        if self.route_way_id is None or self.route_way_tags is None:
            return frozenset()
        return carriageway_key(self.route_way_tags.get(int(self.route_way_id[i]), {}))

    def route_neighbours(self, node: int) -> list[int]:
        return [b if a == node else a for a, b in self.route_segments if node in (a, b)]


ROUTE_LEG_LOOK_M = 15.0  # past the corner's curve


def _legs(j: Junction, r: _RoadsHere) -> list[Leg]:
    """The roads leaving junction `j`: the route's two legs, then its side roads."""
    legs: list[Leg] = []
    model = r.model
    if j.route_s is not None:
        i = model.index_at(j.route_s)
        fwd = model.forward[i, [0, 2]]
        fwd = fwd / np.linalg.norm(fwd)
        nbs = r.route_neighbours(j.node)
        for kind, sgn in (("route_in", -1.0), ("route_out", 1.0)):
            if (sgn < 0 and i <= 2) or (sgn > 0 and i >= len(model) - 3):
                continue
            k = model.index_at(j.route_s + sgn * 15.0)
            ow = int(r.oneway[k])
            a, b = (max(0, i - 60), i) if sgn < 0 else (i, min(len(model) - 1, i + 60))
            nb = max(nbs, key=lambda n: sgn * float(fwd @ (np.asarray(r.coords[n]) - j.xz)),
                     default=-1) if all(n in r.coords for n in nbs) else -1  # fmt: skip
            legs.append(Leg(
                fwd * sgn, r.highway[k], kind, approach=ow * sgn <= 0,
                poly=_union(list(r.asphalt_q[a:b][~r.hidden[a:b]])), oneway=ow != 0,
                node=j.node, nb=nb, key=r.route_key(k), model=model, s0=float(j.route_s), sgn=sgn,
                length=float(j.route_s - model.s[0] if sgn < 0 else model.s[-1] - j.route_s),
                lanes=r.route_lanes,
            ))  # fmt: skip
            # Where the route turns, its heading at the node is halfway round the corner.
            legs[-1].direction = ix.leg_direction(legs[-1], ROUTE_LEG_LOOK_M)
    for k, end in j.legs:
        sr = r.sides[k]
        m = sr.model
        sgn = 1.0 if end == "start" else -1.0
        lg = Leg(
            np.array([1.0, 0.0]), sr.highway, "side", k, end, sr.oneway * sgn <= 0, r.carriage[k],
            oneway=sr.oneway != 0, node=j.node, nb=sr.start_nb if sgn > 0 else sr.end_nb,
            key=carriageway_key(sr.tags), model=m, s0=float(m.s[0] if sgn > 0 else m.s[-1]),
            sgn=sgn, length=sr.length, lanes=_side_lanes(sr, r.right_hand),
        )  # fmt: skip
        p = lg.at(min(8.0, sr.length))[0]
        d = p - j.xz
        lg.direction = d / max(np.linalg.norm(d), 1e-9)
        legs.append(lg)
    return legs


def _through(legs: Sequence[Leg]) -> tuple[int, int] | None:
    """The pair of legs that forms the through road: highest class, then straightest."""
    best = None
    for a in range(len(legs)):
        for b in range(a + 1, len(legs)):
            cos = float(legs[a].direction @ legs[b].direction)
            if cos > -0.5:  # not a straight-ish pair
                continue
            rank = min(highway_rank(legs[a].highway), highway_rank(legs[b].highway))
            key = (rank, -cos)
            if best is None or key > best[0]:
                best = (key, (a, b))
    return None if best is None else best[1]


def _outside_sector(legs: Sequence[Leg]) -> tuple[float, float] | None:
    """(start, end) angles of the sector between the two through legs that holds no other
    leg (the outside of the through road), or None (no through road, or other legs on both
    sides as at a crossroads)."""
    through = _through(legs)
    if through is None:
        return None
    ang = [math.atan2(lg.direction[1], lg.direction[0]) for lg in legs]
    a, b = (ang[n] for n in through)
    others = [ang[n] for n in range(len(legs)) if n not in through]
    for lo, hi in ((a, b), (b, a)):
        span = (hi - lo) % (2 * math.pi)
        if not any(0.0 < (o - lo) % (2 * math.pi) < span for o in others):
            return (lo, hi)
    return None


def _in_sector(p, centre: np.ndarray, sector: tuple[float, float]) -> bool:
    lo, hi = sector
    t = math.atan2(p[1] - centre[1], p[0] - centre[0])
    return 0.0 < (t - lo) % (2 * math.pi) < (hi - lo) % (2 * math.pi)


def _junction_clusters(
    sides: Sequence[SideRoad], connectors: frozenset[int]
) -> dict[int, frozenset[int]]:
    """Junction node -> the nodes of its divided road's junction: the nodes linked by
    `connectors` (only nodes that hold one are listed)."""
    parent: dict[int, int] = {}

    def find(a: int) -> int:
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for k in sorted(connectors):
        (_, a), (_, b) = sides[k].start, sides[k].end
        parent[find(a)] = find(b)
    groups: dict[int, set[int]] = {}
    for n in list(parent):
        groups.setdefault(find(n), set()).add(n)
    return {n: frozenset(g) for g in groups.values() for n in g}


COURT_LOOP_MAX_M = 120.0  # the loop round an island at the end of a court
WINDOW_STREET_MAX_M = 160.0  # a loop off a road and back onto it, this short, is one
CONNECTOR_MAX_M = 35.0  # a side road this short between two carriageways is a connector
ROUTE_LINK_M = 35.0  # route junctions this close can be one divided road's crossing


def group_junctions(
    junctions: Sequence[Junction], here: _RoadsHere, connectors: frozenset[int]
) -> list[tuple[Intersection, list[Leg]]]:
    """The intersections (nodes and arms, nothing decided yet) and the pieces of road inside
    each: a divided road's nodes belong together. Fills each junction's `road_legs`."""
    at = {j.node: j for j in junctions}
    for j in junctions:
        j.road_legs = _legs(j, here)
    windows = _window_streets(here.sides, at)
    for j in junctions:
        for lg in j.road_legs:
            lg.window = lg.kind == "side" and lg.road in windows
    # Where a road only divides, a crosswalk's length or more before the crossing, is not part
    # of the intersection: its crosswalk and stop line belong between the two.
    splits = _splits(junctions)
    connectors = frozenset(
        k for k in connectors
        if here.sides[k].length < SPLIT_FAR_M
        or not splits & {here.sides[k].start[1], here.sides[k].end[1]}
    )  # fmt: skip
    links = [(here.sides[k].start[1], here.sides[k].end[1]) for k in connectors]
    on_route = sorted((j for j in junctions if j.route_s is not None), key=lambda j: j.route_s)
    for a, b in zip(on_route[:-1], on_route[1:], strict=True):
        # The route crosses a divided road: one node per carriageway, one intersection.
        if b.route_s - a.route_s > ROUTE_LINK_M:
            continue
        if splits & {a.node, b.node} and b.route_s - a.route_s >= SPLIT_FAR_M:
            continue
        ka, kb = (
            {k for lg in j.road_legs if lg.kind == "side" and lg.oneway for k in lg.key}
            for j in (a, b)
        )
        if ka & kb:
            links.append((a.node, b.node))
    out = []
    for group in ix.group_nodes(links, at):
        s_all = [at[n].route_s for n in group if at[n].route_s is not None]
        ext, inner = [], []
        for n in group:
            for lg in at[n].road_legs:
                if lg.kind == "side":
                    inside = lg.road in connectors
                elif lg.kind == "route_out":  # on to another node of this intersection
                    inside = any(s > at[n].route_s for s in s_all)
                else:
                    inside = any(s < at[n].route_s for s in s_all)
                if inside and lg.kind != "side":  # only as far as the next node
                    lg = replace(lg, poly=_route_between(here, min(s_all), max(s_all)))
                (inner if inside else ext).append(lg)
        centre = np.mean([np.asarray(at[n].xz, float) for n in group], axis=0)
        out.append((Intersection(group, ix.make_arms(ext), centre=centre), inner))
    return out


def _beside(lines: Sequence, walks: Sequence) -> list:
    """The stop `lines` without what lies over the crosswalks `walks`, and without the scraps
    left between two of them."""
    parts = [g for b in lines for g in shapely.get_parts(b.difference(_union(walks)))]
    return [g for g in parts if g.area > 0.5]


BEYOND_ISLAND_M2 = 2.6 * ix.STOP_BAR_WIDTH_M  # a lane's width of a stop line


def _up_to_islands(lines: Sequence, islands) -> list:
    """Stop `lines` that end at an island: what comes out behind it, less than a lane wide, lies
    in the mouth of the turn lane there."""
    out = []
    for line in lines:
        parts = [g for g in shapely.get_parts(line.difference(islands)) if not g.is_empty]
        most = max((g.area for g in parts), default=0.0)
        out += [g for g in parts if g.area == most or g.area > BEYOND_ISLAND_M2]
    return out


SPLIT_FAR_M = 15.0  # a road that divides this far before a crossing does so outside it
SPLIT_SIGNAL_M = 60.0  # a signal mapped where it divides is this near a crossing's


def _splits(junctions: Sequence[Junction]) -> frozenset[int]:
    """The junctions where a two-way road only divides into its two one-way carriageways."""
    out = set()
    for j in junctions:
        ones = [lg for lg in j.road_legs if lg.oneway]
        if len(j.road_legs) != 3 or len(ones) != 2 or ones[0].approach == ones[1].approach:
            continue
        if float(ones[0].direction @ ones[1].direction) > 0.0 and frozenset.intersection(
            *(lg.key for lg in j.road_legs)
        ):
            out.add(j.node)
    return frozenset(out)


def _window_streets(sides: Sequence[SideRoad], at: Mapping[int, Junction]) -> frozenset[int]:
    """Side roads that are window streets (crescent lay-bys in front of houses): a short loop
    off a road and back onto it, under its name. They join it without a stop sign or line, like
    a driveway (aerial photos of Oakville show none on them). And the loop at the end of a
    court, round an island and back onto the same street."""
    out = set()
    for sr in sides:
        ends = (sr.start, sr.end)
        if sr.oneway or sr.length > WINDOW_STREET_MAX_M:
            continue
        if sr.start[1] == sr.end[1]:
            legs = at[sr.start[1]].road_legs if sr.start[1] in at else []
            if legs and sr.length <= COURT_LOOP_MAX_M and legs[0].key.intersection(
                *(lg.key for lg in legs)
            ):
                out.add(sr.index)
            continue
        if not all(kind in ("route", "road") and n in at for kind, n in ends):
            continue
        if sr.highway not in ("residential", "living_street", "service", "unclassified"):
            continue
        keys = []
        for _, n in ends:
            legs = at[n].road_legs
            mine = [lg.key for lg in legs if (lg.kind, lg.road) == ("side", sr.index)]
            mine = frozenset().union(*mine)
            rest = [lg for lg in legs if (lg.kind, lg.road) != ("side", sr.index) and lg.key & mine]
            # The road itself runs past: two legs of that name, one each way.
            past = any(float(a.direction @ b.direction) < -0.7 for a in rest for b in rest)
            keys.append(mine if past else frozenset())
        if keys[0] & keys[1]:
            out.add(sr.index)
    return frozenset(out)


def _route_between(here: _RoadsHere, s0: float, s1: float) -> shapely.Geometry:
    a, b = here.model.index_at(s0), here.model.index_at(s1)
    return _union(list(here.asphalt_q[a:b][~here.hidden[a:b]]))


def crossed_roads(arms: Sequence, inner: Sequence[Leg]) -> dict[int, shapely.Geometry]:
    """Arm index -> the carriageways its traffic crosses: the other arms and the pieces inside
    the intersection, without turn lanes and ramps that leave alongside it."""
    out = {}
    for k, arm in enumerate(arms):
        own = {lg.node for lg in arm.legs}
        polys = [lg.poly for lg in inner]
        for i, b in enumerate(arms):
            if i == k:
                continue
            for lg in b.legs:
                beside = float(lg.direction @ arm.direction) > 0.7
                if beside and (lg.highway.endswith("_link") or lg.node not in own):
                    continue
                polys.append(lg.poly)
        out[k] = _union(polys)
        shapely.prepare(out[k])
    return out


def _plan_intersections(
    junctions: Sequence[Junction],
    here: _RoadsHere,
    graph: NetGraph,
    connectors: frozenset[int],
    nodes: Sequence[NetNode],
    seen: Sequence[SignSeen],
    route_urban: np.ndarray | None,
    mouth_seen=None,
    lights: SignalArms | None = None,
    fixes: Sequence[ControlFix] = (),
) -> list[Intersection]:
    """Every intersection (`geometry.intersections`): its arms, its control and where its
    crosswalks and stop lines go. Fills each junction's `road_legs` and `controls`."""
    sides, model = here.sides, here.model
    at = {j.node: j for j in junctions}
    groups = group_junctions(junctions, here, connectors)
    out = []
    mapped, loose = ix.osm_evidence(graph.ways, graph.nbrs, graph.coords, nodes)
    _signals_past_splits(mapped, groups, sides, junctions)
    legs_at = {j.node: j.road_legs for j in junctions}
    xz_at = {j.node: np.asarray(j.xz, float) for j in junctions}
    photo = ix.sign_evidence(seen, xz_at, legs_at)
    signal_nodes = _lights_near(seen, xz_at)
    signals_mapped = sum(nd.tags.get("highway") == "traffic_signals" for nd in nodes)
    crossings = [
        (nd.id, np.asarray(nd.xz, float), _crossing_paint(nd.tags), _crossing_pattern(nd.tags))
        for nd in nodes
        if nd.tags.get("highway") == "crossing"
        and (_crossing_paint(nd.tags) or not nd.tags.keys() & {"crossing", "crossing:markings"})
    ]  # (one mapped without a word on its paint tells only where people cross)
    own = _own_crossings([x.centre for x, _ in groups], crossings,
                         [len(x.arms) >= 3 for x, _ in groups])  # fmt: skip
    fixed = _fixed(groups, fixes)
    scanned = np.zeros(len(groups), bool)
    if lights is not None and groups:
        scanned = lights.signalized(
            [np.asarray(x.centre, float) for x, _ in groups],
            [_union([lg.poly for a in x.arms for lg in a.legs]) for x, _ in groups],
        )
    lit = {k for k, (x, _) in enumerate(groups) if scanned[k] or signal_nodes & set(x.nodes)}
    lines_only = _signals_at_stop_lines(mapped, groups, sides, lit)
    for at_group, (x, inner) in enumerate(groups):
        group, arms = x.nodes, x.arms
        ext = [lg for a in arms for lg in a.legs]
        s_all = [at[n].route_s for n in group if at[n].route_s is not None]
        node_ev: set[str] = set()
        for n in group:
            node_ev |= mapped.get((n, -1), set())
            if n in signal_nodes and len(arms) >= 3 and at_group not in lines_only:
                node_ev.add("signal")
        for lg in inner:  # a signal or stop on the piece between two carriageways
            node_ev |= mapped.get((lg.node, lg.nb), set()) & {"signal"}
        for arm in arms:
            for lg in arm.legs:
                arm.evidence |= mapped.get((lg.node, lg.nb), set())
                k = next(i for i, q in enumerate(at[lg.node].road_legs) if q is lg)
                arm.evidence |= photo.get(lg.node, {}).get(k, set())
        for nd in loose:  # not on a known way (the tile fallback): by direction
            _loose_control(nd, x)
        sure = "signal" in node_ev or any("signal" in a.evidence for a in arms)
        if scanned[at_group] and len(arms) >= 3 and not sure and at_group not in lines_only:
            node_ev.add("signal")
            x.found = "lidar"
        fix = fixed.get(at_group)
        if fix is not None:
            node_ev = (node_ev - {"signal", "all_way"}) | ({fix} - {"none"})
            wrong = {"signal"} if fix == "none" else {"signal", "stop", "minor", "yield"}
            for arm in arms:
                arm.evidence -= wrong
                if fix == "all_way" and not arm.link:
                    arm.evidence.add("all_way")
            x.found = "user"
        if s_all and route_urban is not None:
            urban = bool(route_urban[model.index_at(s_all[0])])
        else:
            urban = any(
                sides[lg.road].urban is not None and float(np.mean(sides[lg.road].urban)) > 0.5
                for lg in ext
                if lg.kind == "side"
            )
        guess = signals_mapped < SIGNALS_MAPPED_MIN and fix is None
        x.kind = ix.decide_control(arms, node_ev, urban=urban, infer_signals=guess)
        ix.lay_out(x, crossed_roads(arms, inner), own[at_group], mouth_seen)
        out.append(x)
    for j in junctions:
        j.controls = [(lg.kind, lg.highway, lg.ctrl) for lg in j.road_legs]
    return out


STOP_LINE_M = 45.0  # a signal mapped at its stop line is this near the crossing it is for


def _signals_at_stop_lines(
    mapped: dict, groups: Sequence, sides: Sequence[SideRoad], lit: Collection[int] = ()
) -> set[int]:
    """Signals are often mapped once per approach, at the stop lines. Where a ramp or a
    driveway happens to join at that very place, it looks like an intersection of its own
    beside the real one, with its own lights and crosswalks; so do lights photographed or
    scanned there (`lit`: indices). The signal goes to the real one; returns the others."""
    of_node = {n: k for k, (x, _) in enumerate(groups) for n in x.nodes}

    def streets(k: int) -> int:
        return sum(a.public and not a.link for a in groups[k][0].arms)

    def signals(k: int) -> bool:
        x = groups[k][0]
        return k in lit or any("signal" in mapped.get((n, -1), ()) for n in x.nodes)

    out: set[int] = set()
    for sr in sides:
        ends = [of_node.get(n) for _, n in (sr.start, sr.end)]
        if sr.length > STOP_LINE_M or None in ends or ends[0] == ends[1]:
            continue
        for k, m in (ends, ends[::-1]):
            if k in out or m in out or not signals(k) or streets(k) > 2 or streets(m) < 3:
                continue
            out.add(k)
            if m not in lit:
                mapped.setdefault((groups[m][0].nodes[0], -1), set()).add("signal")
            for n in groups[k][0].nodes:
                mapped.get((n, -1), set()).discard("signal")
    return out


def _signals_past_splits(
    mapped: dict, groups: Sequence, sides: Sequence[SideRoad], junctions: Sequence[Junction]
) -> None:
    """A signal mapped at its stop line can come before the point where the road divides: it
    belongs to the crossing just beyond, not to the split."""
    legs_of = {j.node: j.road_legs for j in junctions}
    only = _splits(junctions)
    for x, _ in groups:
        n = x.nodes[0]
        if len(x.nodes) > 1 or "signal" not in mapped.get((n, -1), ()):
            continue
        if n not in only and not ix.road_divides(x.arms):
            continue
        ones = [sides[lg.road] for lg in legs_of[n] if lg.kind == "side" and lg.oneway]
        far = {m for sr in ones if sr.length <= SPLIT_SIGNAL_M
               for m in (sr.start[1], sr.end[1])} & (set(legs_of) - {n})  # fmt: skip
        for m in far:
            mapped.setdefault((m, -1), set()).add("signal")
        if far:
            mapped[(n, -1)].discard("signal")


@dataclass(frozen=True)
class ControlFix:
    """What the user said of a real intersection (`driftmaps.corrections`)."""

    xz: tuple[float, float]
    control: str  # "signal", "all_way" or "none"
    node: int = 0


def _fixed(groups: Sequence, fixes: Sequence[ControlFix]) -> dict[int, str]:
    """Intersection index -> the control the user gave it: the one with that node, else the
    nearest within `corrections.NEAR_M`."""
    if not groups or not fixes:
        return {}
    of_node = {n: k for k, (x, _) in enumerate(groups) for n in x.nodes}
    tree = cKDTree(np.array([np.asarray(x.centre, float) for x, _ in groups]))
    out = {}
    for f in fixes:
        d, k = tree.query(f.xz)
        if f.node in of_node:
            out[of_node[f.node]] = f.control
        elif d <= NEAR_M:
            out[int(k)] = f.control
    return out


SIGNALS_MAPPED_MIN = 2  # with this many signals mapped near the route, unmapped ones are none
MLY_LIGHT_NEAR_M = 25.0  # photographed traffic lights belong to a junction this close


def _lights_near(seen: Sequence[SignSeen], xz_at: Mapping[int, np.ndarray]) -> set[int]:
    """Junctions with photographed traffic lights nearer to them than to any other."""
    if not xz_at:
        return set()
    ids = list(xz_at)
    tree = cKDTree(np.array([xz_at[n] for n in ids]))
    out = set()
    for s in seen:
        if s.kind == "signal":
            d, i = tree.query(np.asarray(s.xz, float))
            if d <= MLY_LIGHT_NEAR_M:
                out.add(ids[int(i)])
    return out


SPLIT_NEAR_M = 30.0  # a street cut in two this near to an intersection is a piece of its arm


def _own_crossings(
    centres: Sequence[np.ndarray], crossings: Sequence[tuple], real: Sequence[bool] = ()
) -> list[list[tuple]]:
    """The mapped crosswalks (node id, XZ, paint) of each intersection: every one belongs to the
    nearest, or two close together (a street and the split of its carriageways) both paint it.
    Where only two pieces of one street meet (not `real`: the map's own line begins there),
    it belongs to the intersection that street leads to."""
    out: list[list[tuple]] = [[] for _ in centres]
    if out and crossings:
        _, k = cKDTree(np.asarray(centres, float)).query(np.array([c[1] for c in crossings]))
        at = np.flatnonzero(np.asarray(real, bool))
        for i, c in zip(k.tolist(), crossings, strict=True):
            if len(at) and not real[i]:
                d = [float(np.hypot(*(np.asarray(centres[j], float) - c[1]))) for j in at]
                i = int(at[np.argmin(d)]) if min(d) < SPLIT_NEAR_M else i
            out[i].append(c)
    return out


def _crossing_paint(tags: Mapping[str, str]) -> str | None:
    """How a mapped crossing (`highway=crossing`) is painted: "zebra", "lines" or None."""
    kind, marks = tags.get("crossing", ""), tags.get("crossing:markings", "")
    if kind in ("unmarked", "no", "informal") or marks == "no":
        return None
    if kind == "zebra" or marks.startswith(("zebra", "ladder", "lines:")):
        return "zebra"
    return "lines" if kind or marks else None


def _crossing_pattern(tags: Mapping[str, str]) -> str | None:
    """The pattern a mapper gave a crossing (`crossing:markings=ladder`), None without one."""
    first = tags.get("crossing:markings", "").split(";")[0].split(":")[0]
    return {"zebra": "zebra", "ladder": "ladder", "lines": "lines"}.get(first)


def _loose_control(nd: NetNode, x: Intersection) -> None:
    """A control node that lies on no known way: the arm it stands on, by direction."""
    v = np.asarray(nd.xz, float) - x.centre
    dist = float(np.linalg.norm(v))
    if dist > 40.0:
        return
    hw = nd.tags.get("highway")
    kind = {"stop": "stop", "give_way": "yield", "traffic_signals": "signal"}[hw]
    if hw == "stop" and nd.tags.get("stop") == "all":
        kind = "all_way"
    if dist < 3.0:
        if kind in ("signal", "all_way"):
            for a in x.arms:
                a.evidence.add(kind)
        return
    best = max(x.arms, key=lambda a: float(a.direction @ v), default=None)
    if best is not None and float(best.direction @ v) / dist > 0.85:
        best.evidence.add(kind)


SIGN_BACK_M = 8.5  # a control sign stands at most this far behind its stop line
BOULEVARD_MID_M = 1.4  # the middle of the grass strip, from the asphalt's edge
SIGN_BOULEVARD_M = 1.5  # post beyond the asphalt on a curbed street: mid-boulevard


def _sign_spot(
    lg: Leg, right: bool, keep_off: shapely.Geometry, urban: bool, shoulder: float
) -> tuple[np.ndarray, np.ndarray]:
    """(XZ, facing) of a leg's control sign: on its drivers' right, just behind the stop line
    (OTM Book 5: 1.5-15 m from the crossing road), as near the lane as the corner's curve,
    the curb and the sidewalk allow."""
    m = lg.model
    off = SIGN_BOULEVARD_M if urban else shoulder + SIGN_OFFSET_M
    best = None
    for back in np.arange(ix.STOP_SIGN_BEHIND_M, SIGN_BACK_M + 0.1, 0.5):
        s = float(np.clip(lg.stop_s + lg.sgn * back, m.s[0], m.s[-1]))
        p, f, left = m.at(s)
        hw = float(np.interp(s, m.s, m.half_width))
        face = np.array([f[0], f[2]]) * lg.sgn
        side = np.array([left[0], left[2]]) * (lg.sgn if right else -lg.sgn)
        for extra in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0):  # (a wide corner's curve)
            q = np.array([p[0], p[2]]) + side * (hw + off + extra)
            short = max(0.0, SIGN_CLEAR_M - float(keep_off.distance(shapely.Point(q))))
            cost = 50.0 * short + back + 1.5 * extra
            if best is None or cost < best[0] - 1e-9:
                best = (cost, q, face / max(float(np.linalg.norm(face)), 1e-9))
    return best[1], best[2]


SIGN_CLEAR_M = 0.55  # `clearance.CLEARANCE_M` and a little


def _intersection_items(
    x: Intersection,
    sides: Sequence[SideRoad],
    right: bool,
    keep_off: shapely.Geometry,
    route_urban: np.ndarray | None,
) -> list[PlannedItem]:
    """The stop, all-way and yield signs of an intersection (`_sign_spot`, the same on every
    arm) and its side roads' signals."""
    items = []
    for arm in x.arms:
        for lg in arm.legs:
            if lg.stop_s is None or lg.ctrl is None or (lg.ctrl == "signal" and lg.kind != "side"):
                continue  # the route's signals: `geometry.signals`
            m = lg.model
            i = m.index_at(lg.stop_s)
            if lg.kind == "side":
                flags, shoulder = sides[lg.road].urban, sides[lg.road].shoulder
            else:
                flags = route_urban
                shoulder = float(np.broadcast_to(np.asarray(m.shoulder, float), (len(m),))[i])
            urban = flags is not None and bool(flags[i])
            near = keep_off.intersection(
                shapely.Point(lg.at((lg.stop_s - lg.s0) * lg.sgn)[0]).buffer(25.0, 4)
            )
            pos, face = _sign_spot(lg, right, near, urban, shoulder)
            rules = arm_rules(arm, x.kind)
            kinds = [{"stop": SIGN_STOP, "yield": SIGN_YIELD}.get(rules.sign, SIGNAL_TRAFFIC)]
            if rules.all_way:
                kinds.append(SIGN_ALL_WAY)
            for kind in kinds:
                items.append(PlannedItem(
                    kind, (float(pos[0]), float(pos[1])), (float(face[0]), float(face[1])),
                    lg.source, ref=f"junction:{lg.node}",
                ))  # fmt: skip
    return items


def _intersection_lines(
    x: Intersection, model: RoadModel, side_cut: dict[tuple[int, str], float],
    centre_off: list[tuple[float, float]],
) -> None:  # fmt: skip
    """Where the centre and lane lines of the arms end: at the stop line, else before the
    crosswalk, else at the crossing road. The route's lines run on through an intersection
    where it has the right of way (`centre_off` lists where they do not)."""
    route = [lg for a in x.arms for lg in a.legs if lg.kind != "side"]
    free = len(route) == 2 and all(lg.ctrl is None and lg.crosswalk_s is None for lg in route)
    through = ix.through_pair([a for a in x.arms if a.public and not a.link])
    main = [a for a in x.arms if a.public and not a.link]
    if free and through is not None and len(main) >= 3:
        pair = {id(lg) for k in through for lg in main[k].legs}
        free = all(id(lg) in pair for lg in route)
    # Past a driveway or a parking lot's entrance a street's lines run on.
    past = sum(a.highway != "service" for a in x.arms) == 2
    for arm in x.arms:
        for lg in arm.legs:
            if lg.stop_s is not None:
                end = lg.stop_s
            elif lg.crosswalk_s is not None:
                end = lg.crosswalk_s + lg.sgn * (CROSSWALK_LEN_M / 2 + 0.3)
            else:
                end = lg.s0 if past and arm.highway != "service" else lg.clear_s
            if lg.kind == "side":
                side_cut[(lg.road, lg.end)] = end
            elif not free:
                centre_off.append((min(end, lg.s0), max(end, lg.s0)))
    s_in = [lg.s0 for n in x.arms for lg in n.legs if lg.kind != "side"]
    if not free and len(s_in) == 2:  # between a divided road's two carriageways
        centre_off.append((min(s_in), max(s_in)))


# A left arrow's shaft is this far right of the middle of the whole, its tail so far behind the
# middle that `median_photo` finds.
ARROW_MIDDLE_M, ARROW_BACK_M = 0.675, 3.2
ARROWS_TO_M = 70.0  # a left-turn lane's arrows are looked for this far back


def _seen_arrows(
    x: Intersection, look, photo_arrows: list, sides: Sequence[SideRoad],
    right_hand: bool = True, medians: Sequence = (),
) -> list[shapely.Geometry]:  # fmt: skip
    """The left-turn arrows the photo shows in the lanes that arrive next to the middle of the
    road. They go to `photo_arrows` too: the rule paints no others beside them."""
    out = []
    for arm in x.arms:
        for lg in arm.legs:
            if not (arm.public and lg.approach) or lg.lanes is None or lg.model is None:
                continue
            path = _inner_lane(lg, sides, right_hand)
            if len(path) < 8:
                continue
            way = np.array([p for p, _ in path])
            for r, c in median_photo.left_arrows_at(look, way, -1.0):
                base, ahead = path[min(int(round(r)), len(path) - 1)]
                # (its shaft, and how `arrow_pieces` puts that beside the middle of the whole)
                c += ARROW_MIDDLE_M
                base = base - ARROW_BACK_M * ahead + c * np.array([ahead[1], -ahead[0]])
                base = _over_median(base, ahead, medians, right_hand)
                if not ix.arrow_seen(photo_arrows, base, ahead, along=8.0):
                    photo_arrows.append((base, ahead))
                    out += ix.arrow_polygons("left", base, ahead)
    return out


def _inner_lane(
    lg: Leg, sides: Sequence[SideRoad], right_hand: bool
) -> list[tuple[np.ndarray, np.ndarray]]:  # fmt: skip
    """(point, the way it is driven) every metre along the lane next to the middle of the road
    that arrives on `lg`, from the stop line back to where it begins, `ARROWS_TO_M` at most. On
    through driveways and side streets, where the street is cut into pieces."""
    end = lg.stop_s if lg.stop_s is not None else lg.clear_s
    d, left = (end - lg.s0) * lg.sgn + 2.0, ARROWS_TO_M
    path: list[tuple[np.ndarray, np.ndarray]] = []
    while True:
        at: list[float] = []
        far = np.arange(d, min(d + left, lg.length), 1.0)
        for q in far:
            i = lg.model.index_at(lg.s0 + lg.sgn * q)
            mids = lg.lanes.lane_middles(i, lg.sgn < 0)
            if not at or len(mids) > 1:
                c = mids[0] if mids else math.nan
                if mids and not np.isfinite(c):
                    c = lg.lanes.lane_centres(i, lg.sgn < 0)[0]
            if len(mids) < 2:
                c = _lane_goes_on(lg.lanes, i, c)
            if not np.isfinite(c):
                break
            at.append(c)
        for q, c in zip(far, _box(np.array(at), 9), strict=False):
            p, t, n = lg.at(q)
            path.append((p + n * c, -t))
        left -= len(at)
        if len(at) < len(far) or left < 5.0 or lg.kind != "side" or not path:
            return path
        here = sides[lg.road]
        node = here.end_node if lg.sgn > 0 else here.start_node
        ahead = -path[-1][1]
        nxt = [(sr, sgn) for sr in sides if sr.index != lg.road
               for n, sgn in ((sr.start_node, 1.0), (sr.end_node, -1.0)) if n == node
               and sr.oneway * sgn <= 0 and float(_way_out(sr, sgn) @ ahead) > 0.95]  # fmt: skip
        if len(nxt) != 1:
            return path
        (sr, sgn), m = nxt[0], nxt[0][0].model
        s0 = float(m.s[0] if sgn > 0 else m.s[-1])
        lg = Leg(ahead, sr.highway, "side", sr.index, model=m, sgn=sgn, length=sr.length, s0=s0,
                 lanes=_side_lanes(sr, right_hand))  # fmt: skip
        d = 0.5


def _way_out(sr: SideRoad, sgn: float) -> np.ndarray:
    """Unit XZ from the start (`sgn` > 0) or the end of a side road into it."""
    xz = sr.xz if sgn > 0 else sr.xz[::-1]
    v = xz[min(4, len(xz) - 1)] - xz[0]
    return v / max(float(np.hypot(*v)), 1e-9)


def _lane_goes_on(lanes, i: int, c: float) -> float:
    """The middle of the lane round the offset `c` at the row `i`, between its painted lines,
    however many lanes the map has there; NaN where they do not bound one."""
    a, b = max(i - 12, 0), min(i + 12, len(lanes) - 1)
    at = [float(np.median(p.offset[a:b][p.keep[a:b]])) - c for p in lanes.lines
          if p.colour != "green" and p.keep[a:b].any()]  # fmt: skip
    a = max((d for d in at if -2.6 < d < -0.5), default=math.nan)
    b = min((d for d in at if 0.5 < d < 2.6), default=math.nan)
    return c + 0.5 * (a + b) if 2.2 < b - a < 5.0 else math.nan


ARROW_BESIDE_M = 1.7  # from a median to the middle of the lane beside it


def _over_median(
    base: np.ndarray, ahead: np.ndarray, medians: Sequence, right_hand: bool
) -> np.ndarray:
    """The place `base` of an arrow for drivers who go `ahead`, moved into the lane beside the
    median where the lanes as mapped reach past the real one."""
    right = np.array([-ahead[1], ahead[0]]) * (1.0 if right_hand else -1.0)
    over = ix.past_median(base, right, medians)
    return base + right * (over + ARROW_BESIDE_M) if over > 0.0 else base


def _side_arrows(
    x: Intersection, seen: Sequence = (), medians: Sequence = (), right_hand: bool = True
) -> list[shapely.Geometry]:
    """Turn arrows on the side roads' arriving lanes (`turn:lanes`), as on the route; `seen`: the
    left-turn arrows painted already, where the photo shows them."""
    from driftmaps.geometry.furniture import arrow_kind

    def wrong_side(at: np.ndarray, ahead: np.ndarray) -> bool:
        return _over_median(at, ahead, medians, right_hand) is not at

    out = []
    for arm in x.arms:
        for lg in arm.legs:
            if lg.kind != "side" or not lg.approach or lg.lanes is None:
                continue
            end = lg.stop_s if lg.stop_s is not None else lg.clear_s
            d0 = (end - lg.s0) * lg.sgn + ix.ARROW_SETBACK_M + ix.ARROW_LEN_M
            if d0 + 2.0 > lg.length:
                continue
            i = lg.model.index_at(lg.s0 + lg.sgn * d0)
            forward = lg.sgn < 0
            turns = lg.lanes.turn_fwd[i] if forward else lg.lanes.turn_bwd[i]
            centres = lg.lanes.lane_middles(i, forward)
            tagged, back = any(turns), 0.0
            if not tagged:
                turns, back = ix.seen_turns(x, lg, end)
            if not turns or len(turns) != len(centres):
                continue
            p, t, n = lg.at(d0)
            for turn, c in zip(turns, centres, strict=True):
                kind = arrow_kind(turn)
                if kind == "arrow:left" and ix.arrow_seen(seen, p + n * c, -t):
                    continue
                if np.isfinite(c) and wrong_side(p + n * c, -t):
                    continue
                if kind and np.isfinite(c):
                    out += ix.arrow_polygons(kind.split(":")[1], p + n * c, -t)
            d1 = d0 + ix.ARROW_REPEAT_M  # as on the route (`furniture._Planner.arrows`)
            i = lg.model.index_at(lg.s0 + lg.sgn * d1)
            there = lg.lanes.turn_fwd[i] if forward else lg.lanes.turn_bwd[i]
            near, centres = centres, lg.lanes.lane_middles(i, forward)
            if not tagged:
                centres = ix.turn_mids(turns, near, centres)
            long = turns == there if tagged else (
                back >= ix.ARROW_SETBACK_M + ix.ARROW_LEN_M + ix.ARROW_REPEAT_M + 3.0)  # fmt: skip
            if d1 + 2.0 > lg.length or not long:
                continue
            p, t, n = lg.at(d1)
            for turn, c in zip(turns, centres, strict=True):
                kind = arrow_kind(turn)
                if kind == "arrow:left" and ix.arrow_seen(seen, p + n * c, -t):
                    continue
                if np.isfinite(c) and wrong_side(p + n * c, -t):
                    continue
                if kind in ("arrow:left", "arrow:right") and np.isfinite(c):
                    out += ix.arrow_polygons(kind.split(":")[1], p + n * c, -t)
    return out


BOX_FILL_MAX_M2 = 400.0  # a hole in a divided road's junction box up to this big is paved


def _box_fill(
    sides: Sequence[SideRoad],
    carriage: Sequence[shapely.Geometry],
    junctions: Sequence[Junction],
    connectors: frozenset[int],
    route_quads: Sequence[shapely.Geometry],
) -> shapely.Geometry:
    """The ground enclosed by a divided road's junction (its connectors, the corner fillets
    of its nodes and the route's asphalt `route_quads` through it): the middle of one paved
    junction box, which no carriageway covers (OSM draws the turning paths, not the box)."""
    clusters = _junction_clusters(sides, connectors)
    if not clusters:
        return shapely.Polygon()
    at = {j.node: j for j in junctions}
    quads = list(route_quads)
    tree = shapely.STRtree(quads) if quads else None
    out = []
    for group in {g for g in clusters.values()}:
        polys = [carriage[k] for k in connectors if sides[k].start[1] in group]
        polys += [at[n].fillets for n in group if n in at]
        box = _union(polys)
        if box.is_empty:
            continue
        if tree is not None:
            polys += [quads[i] for i in tree.query(box.envelope.buffer(2.0))]
            box = _union(polys)
        for p in _polygons(box, 0.0):
            out += [shapely.Polygon(r) for r in p.interiors]
    return _union([h for h in out if h.area <= BOX_FILL_MAX_M2])


MEET_MAX_M = 2.5  # half widths further apart than this are a real change of the road
MEET_TAPER = 20.0  # metres along the street per metre of curb moved
UNDER_BRIDGE_M = 3.0  # a road this far below the deck passes under the bridge
UNDER_REACH_M = 60.0  # ... looked for this near the bridge
MIN_PIECE_M2 = 0.0005  # smaller polygons are not drawn (5 cm2)
ISLAND_TUCK_M = 0.03  # the asphalt runs this far under an island's curb
CORNER_ROAD_M = 6.0
CORNER_REACH = 3.0  # a corner's fill reaches at most this many radii past the roads' width
CORNER_AREA = 1.0  # and covers at most this many radii squared (0.2 at a right angle)


def _meet_widths(sides: Sequence[SideRoad]) -> None:
    """Two pieces of one street that meet at a junction with different widths taper to their
    mean there: without it the curb jumps sideways where one ends and the other starts."""
    at: dict[int, list[tuple[int, int, np.ndarray, int]]] = defaultdict(list)
    for sr in sides:
        if sr.highway == "service" or not sr.paved or len(sr.model.s) < 3:
            continue
        c = sr.xz
        for (kind, node), e in ((sr.start, 0), (sr.end, -1)):
            if kind == "road":
                d = c[min(4, len(c) - 1)] - c[0] if e == 0 else c[-min(5, len(c))] - c[-1]
                flow = sr.oneway if e == 0 else -sr.oneway  # 1: traffic leaves the junction
                at[node].append((sr.index, e, d / max(float(np.hypot(*d)), 1e-9), flow))
    own = {sr.index: sr.model.half_width.copy() for sr in sides}
    for legs in at.values():
        pairs = []
        for i, a in enumerate(legs):
            for b in legs[:i]:
                dot = float(a[2] @ b[2])
                gap = abs(own[a[0]][a[1]] - own[b[0]][b[1]])
                # (Two one-way pieces: one comes in, the other goes on. A street that splits
                # round an island has its own rule, `road_fit._open_out`.)
                if a[0] != b[0] and dot < -0.95 and a[3] == -b[3] and 0.02 < gap < MEET_MAX_M:
                    pairs.append((dot, a, b))
        used: set[tuple[int, int]] = set()
        for _, a, b in sorted(pairs, key=lambda p: p[0]):
            if a[:2] in used or b[:2] in used:
                continue
            used |= {a[:2], b[:2]}
            ha, hb = own[a[0]][a[1]], own[b[0]][b[1]]
            for (k, e, _, _), move in ((a, (hb - ha) / 2), (b, (ha - hb) / 2)):
                m = sides[k].model
                reach = min(max(MEET_TAPER * abs(move), 8.0), float(m.s[-1]))
                m.half_width += move * np.clip(1.0 - np.abs(m.s - m.s[e]) / reach, 0.0, 1.0)


def _roads_below(
    sides: Sequence[SideRoad],
    model: RoadModel,
    route_bridge: np.ndarray,
    junctions: Sequence[Junction],
) -> shapely.Geometry:
    """Where side roads run well below (`UNDER_BRIDGE_M`) the route's bridge beside them."""
    deck = model.centre[route_bridge]
    tree = cKDTree(deck[:, [0, 2]])
    out = []
    for sr in sides:
        c = sr.model.centre
        d, i = tree.query(c[:, [0, 2]])
        wide = float(np.max(sr.model.half_width) + np.max(sr.model.shoulder)) + 1.0
        low = (d < UNDER_REACH_M) & (deck[i, 1] - c[:, 1] > UNDER_BRIDGE_M)
        for i0, i1 in _runs(low):
            if i1 > i0:
                line = shapely.LineString(c[i0 : i1 + 1][:, [0, 2]])
                out.append(line.buffer(wide, cap_style="flat"))
    below = _union(out)
    fills = [j.fillets for j in junctions if below.intersects(shapely.Point(j.xz))]
    return _union([below, *(f.buffer(0.1) for f in fills if f is not None)])


def _no_scraps(
    bands: dict[str, shapely.Geometry], paved: shapely.Geometry, route: shapely.Geometry
) -> None:
    """A piece of sidewalk alone on the grass, beside no curb, lane, path or other sidewalk, is
    what the outlines left over: lawn. (`route`: where it has a sidewalk of its own, which is
    not in `bands`.)"""
    if bands.get("walk") is None:
        return
    rest = [bands[k] for k in ("curb", "gutter", "path", "front") if bands.get(k) is not None]
    rest.append(paved)
    parts = _polygons(bands["walk"], 0.0)
    tree = shapely.STRtree([*parts, *(p for g in rest for p in _polygons(g, 0.0))])
    alone = [
        p for k, p in enumerate(parts)
        if p.area < SCRAP_M2 and not p.dwithin(route, SCRAP_ROUTE_M)
        and not np.any(tree.query(p, predicate="dwithin", distance=SCRAP_BESIDE_M) != k)
    ]  # fmt: skip
    if alone:
        bands["walk"] = bands["walk"].difference(_union(alone).buffer(0.005))
        bands["boulevard"] = _union([bands.get("boulevard"), *alone])


def _corner_fill(
    roads: shapely.Geometry, xz: np.ndarray, radius: float, bounded: bool
) -> shapely.Geometry:
    """The curb returns between `roads` meeting at `xz`: each concave corner filled with an arc
    of `radius`. `bounded`: two roads that run side by side after the corner (a window street,
    a crescent) would be filled in for as long as they stay within 2 radii; a corner that
    reaches too far or covers too much for its radius gets a tighter one, which leaves the
    island between them."""
    out: list[shapely.Geometry] = []
    where = None
    for k, r in enumerate((radius, 0.75 * radius, 0.5 * radius, 3.0) if bounded else (radius,)):
        closed = roads.buffer(r, quad_segs=12).buffer(-r, quad_segs=12)
        try:
            fill = closed.difference(roads)
        except GEOSException:  # two outlines a rounding error apart: snapped they are one
            roads = shapely.set_precision(roads, SNAP_M)
            closed = roads.buffer(r, quad_segs=12).buffer(-r, quad_segs=12)
            fill = closed.difference(roads)
        if where is not None:
            fill = fill.intersection(where)
        again = []
        for p in _polygons(fill, 0.0):
            far = float(np.max(np.linalg.norm(shapely.get_coordinates(p) - xz, axis=1)))
            wide = far > CORNER_REACH * r + CORNER_ROAD_M or p.area > CORNER_AREA * r * r
            if bounded and k < 3 and wide:
                again.append(p.buffer(0.01))
            else:
                out.append(p)
        if not again:
            break
        where = _union(again)
    return _union(out)


def _runs_on(sr: SideRoad, sides: Sequence[SideRoad]) -> bool:
    """Whether a short one-way piece between two side streets is its carriageway running on,
    not a link inside a junction: the same street goes straight on at both ends."""
    from driftmaps.geometry import divided

    key = divided.carriageway_key(sr.tags)
    if sr.oneway == 0 or not key:
        return False
    found = [False, False]
    for o in sides:
        if o is sr or o.oneway == 0 or not key & divided.carriageway_key(o.tags):
            continue
        for k, (node, away) in enumerate(((sr.start, sr.xz[1] - sr.xz[0]),
                                          (sr.end, sr.xz[-2] - sr.xz[-1]))):  # fmt: skip
            for mine, on in ((o.start, o.xz[1] - o.xz[0]), (o.end, o.xz[-2] - o.xz[-1])):
                length = float(np.linalg.norm(on) * np.linalg.norm(away))
                found[k] |= mine[1] == node[1] and float(on @ away) < -0.9 * length
    return all(found)


def _connectors(
    sides: Sequence[SideRoad], route_oneway: np.ndarray, model: RoadModel
) -> frozenset[int]:
    """Side roads inside a divided road's junction: short (`CONNECTOR_MAX_M`), attached at
    both ends, and every end node also holds a one-way carriageway (the route's or a side
    road's)."""
    oneway_nodes: set[int] = set()
    for sr in sides:
        if sr.oneway != 0:
            for kind, node in (sr.start, sr.end):
                if kind in ("route", "road"):
                    oneway_nodes.add(node)
    route_one = bool(np.any(route_oneway != 0))
    out = set()
    for sr in sides:
        if sr.length > CONNECTOR_MAX_M:
            continue
        ends = (sr.start, sr.end)
        if not all(kind in ("route", "road") for kind, _ in ends):
            continue
        ok = True
        for kind, node in ends:
            if kind == "route":
                ok &= route_one or node in oneway_nodes
            else:
                ok &= node in oneway_nodes
        if ok:
            out.add(sr.index)
    return frozenset(out)


def _offset_line(xz: np.ndarray, off: float) -> np.ndarray:
    """A polyline (K, 2) moved `off` metres to its left (+) or right (-), in AC XZ."""
    t = np.gradient(xz, axis=0)
    t = t / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    left = np.stack([t[:, 1], -t[:, 0]], axis=1)  # up x forward, with X east and Z south
    return xz + off * left


def _straight_past(
    junctions: Sequence[Junction], here: _RoadsHere, sides: Sequence[SideRoad], stopped: set[int]
) -> tuple[dict[int, set[int]], set[int]]:
    """The junctions where only a turn lane or a driveway leaves a street, whose lines go on as
    if it was not there: for each side road the pieces it runs on into, and those nodes."""
    mates: dict[int, set[int]] = defaultdict(set)
    nodes = set()
    for j in junctions:
        if j.route_s is not None or j.node in stopped:
            continue
        legs = _legs(j, here)
        through = _through(legs)
        minor = [lg.highway == "service" or lg.highway.endswith("_link") for lg in legs]
        if through is None or minor.count(False) != 2 or any(minor[k] for k in through):
            continue
        a, b = (legs[k].road for k in through)
        if a == b or sides[a].oneway or sides[b].oneway:
            continue
        mates[a].add(b)
        mates[b].add(a)
        nodes.add(j.node)
    return mates, nodes


def _crossing_line(
    j: Junction,
    legs: Sequence[Leg],
    sides: Sequence[SideRoad],
    model: RoadModel,
    block: shapely.Geometry,
    centre_off: list[tuple[float, float]],
    route_fit: RoadFit | None = None,
) -> tuple[np.ndarray | None, int]:
    """Where a side road is the through road (the route is the stem, crosses it or turns
    onto it), its centre line across the junction: a curve (K, 2) joining where its two legs'
    own centre lines stop, and its style (`lanes.centre_styles`). The route's centre line is
    cut back across that road."""
    through = _through(legs)
    if through is None:
        return None, CENTRE_NONE
    a, b = (legs[n] for n in through)
    if a.kind != "side" and b.kind != "side":
        return None, CENTRE_NONE  # the route is the through road: its own line carries on
    styles = [_side_style(sides[lg.road], lg.end) for lg in (a, b) if lg.kind == "side"]
    if CENTRE_NONE in styles:
        styles = [CENTRE_NONE]
    ends = []
    i = model.index_at(j.route_s) if j.route_s is not None else 0
    reach = max((float(sides[lg.road].model.half_width[0]) for lg in legs if lg.kind == "side"),
                default=3.0) + float(model.shoulder[i]) + 1.5  # fmt: skip
    for lg in (a, b):
        if lg.kind == "side":
            sr = sides[lg.road]
            m = sr.model
            if sr.oneway != 0 or not m.centre_line[0]:
                return None, CENTRE_NONE
            ss = np.arange(0.0, min(30.0, sr.length), 0.5)
            ss = ss if lg.end == "start" else m.s[-1] - ss
            pts = np.array([np.asarray(m.at(float(s))[0])[[0, 2]] for s in ss])
            free = ~shapely.contains_xy(block, pts[:, 0], pts[:, 1])
            if not free.any():
                return None, CENTRE_NONE
            seen = None if sr.fit is None else sr.fit.centre_at(0 if lg.end == "start" else -1)
            k = int(np.argmax(free))
            ends.append(pts[k] + _aside(m, float(ss[k]), seen))
        else:
            if j.route_s is None or not model.centre_line[i]:
                return None, CENTRE_NONE
            s_end = j.route_s + (reach if lg.kind == "route_out" else -reach)
            s_end = float(np.clip(s_end, model.s[0], model.s[-1]))
            seen = None if route_fit is None else route_fit.centre_at(model.index_at(s_end))
            ends.append(np.asarray(model.at(s_end)[0])[[0, 2]] + _aside(model, s_end, seen))
            centre_off.append((min(s_end, j.route_s), max(s_end, j.route_s)))
    if j.route_s is not None:  # the route's own line also stops short of the through road
        centre_off.append((j.route_s - reach, j.route_s + reach))
    p0, p1 = ends
    if np.linalg.norm(p1 - p0) < 3.0 or styles[0] == CENTRE_NONE:
        return None, CENTRE_NONE
    # A quadratic curve through the junction node's side of the chord: straight for a
    # straight road, bending with it otherwise.
    mid = 0.5 * (p0 + p1)
    ctrl = mid + 0.5 * (j.xz - mid) if np.linalg.norm(j.xz - mid) > 0.5 else mid
    t = np.linspace(0.0, 1.0, max(3, int(np.linalg.norm(p1 - p0) / 1.0) + 1))[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * ctrl + t**2 * p1, styles[0]


def _aside(m: RoadModel, s: float, seen: tuple[int, float] | None) -> np.ndarray:
    """From the road's middle to the centre line the aerial photo shows there."""
    if seen is None:
        return np.zeros(2)
    left = np.asarray(m.left[m.index_at(s)])[[0, 2]]
    return left / max(float(np.linalg.norm(left)), 1e-9) * seen[1]


def _side_style(sr: SideRoad, end: str) -> int:
    """The style of a side road's centre line at its "start" or "end"."""
    from driftmaps.geometry import lanes as lanes_mod

    seen = None if sr.fit is None else sr.fit.centre_at(0 if end == "start" else -1)
    if seen is not None:  # as the aerial photo shows it
        return {0: CENTRE_NONE, 2: CENTRE_DOUBLE}.get(seen[0], lanes_mod.CENTRE_SINGLE)
    n = len(sr.model)
    styles = lanes_mod.centre_styles(
        _side_lanes(sr), urban=np.zeros(n, bool) if sr.urban is None else sr.urban,
        highway=[sr.highway] * n, centre_ok=np.asarray(sr.model.centre_line, bool),
        oneway=np.full(n, sr.oneway), lined=np.full(n, lanes_mod.line_tag(sr.tags)),
    )  # fmt: skip
    return int(styles[0 if end == "start" else -1])


LINK_BESIDE_M = 30.0  # a turn lane or ramp has the section of the road this near


def _urban_flags(
    raw: Sequence[Mapping], models: Sequence[RoadModel], graph, urban,
    route_xz: np.ndarray, route_urban: np.ndarray | None,
) -> list[np.ndarray]:  # fmt: skip
    """Per side road, its urban (curbed) flag per station. A turn lane or ramp (`*_link`) says
    little by its own tags: it has the section of the roads it runs beside, so no gravel
    shoulder opens between a left-turn lane and its own road."""
    tags = [graph.ways[int(r["ways"][len(r["ways"]) // 2])].tags for r in raw]
    out = [np.asarray(urban.urban(m.centre[:, [0, 2]], [t] * len(m), m.half_width, m.s), bool)
           for t, m in zip(tags, models, strict=True)]  # fmt: skip
    link = [t.get("highway", "").endswith("_link") for t in tags]
    if not any(link):
        return out
    xz = [m.centre[:, [0, 2]] for m, k in zip(models, link, strict=True) if not k]
    flags = [f for f, k in zip(out, link, strict=True) if not k]
    if route_urban is not None and len(route_urban) == len(route_xz):
        xz.append(route_xz)
        flags.append(np.asarray(route_urban, bool))
    if not xz:
        return out
    tree, flag = cKDTree(np.concatenate(xz)), np.concatenate(flags)
    for i, k in enumerate(link):
        if not k:
            continue
        d, j = tree.query(models[i].centre[:, [0, 2]])
        near = d < LINK_BESIDE_M
        if near.any():
            out[i] = np.full(len(d), float(np.mean(flag[j[near]])) > 0.5)
    return out


def _side_paint(sr: SideRoad, right_hand: bool = True) -> list[PaintLine]:
    """Centre, lane and edge lines of one side road (`geometry.lanes`)."""
    m = sr.model
    if not sr.paved or len(m) < 2:
        return []
    from driftmaps.geometry import lanes as lanes_mod

    n = len(m)
    cls = _base_class(sr.highway)
    layout = _side_lanes(sr, right_hand)
    urban = sr.urban if sr.urban is not None else np.zeros(n, bool)
    plines = lanes_mod.paint_lines(
        m.s, layout, urban=urban, highway=[sr.highway] * n,
        centre_ok=np.full(n, bool(m.centre_line[0])),
        edge_ok=np.full(n, cls in _EDGE_LINE_CLASSES and not _sidewalk_tagged(sr.tags)),
        oneway=np.full(n, sr.oneway), lined=np.full(n, lanes_mod.line_tag(sr.tags)),
        centre_width=CENTRE_LINE_WIDTH_M,
        centre_gap=CENTRE_GAP_M, edge_width=EDGE_LINE_WIDTH_M, edge_inset=EDGE_LINE_INSET_M,
    )  # fmt: skip
    # (A side road starts and ends at its junctions: none in between.)
    lines = tidy_lines(merge_lines(plines, sr.fit), m.s, m.half_width, urban,
                       np.full(n, sr.oneway))  # fmt: skip
    return keep_centre(lines, plines, m.s)


def _side_lines(
    sr: SideRoad,
    plines: Sequence[PaintLine],
    carriage: Sequence[shapely.Geometry],
    others: shapely.Geometry,
    side_cut: Mapping[tuple[int, str], float],
    height: HeightField,
    batch: Batcher,
    mates: Collection[int] = (),
) -> None:
    """The lines `plines` of one side road, left out where another road or a junction takes over
    (not its own street's next pieces, `mates`) and before its stop bars."""
    if not plines:
        return
    m = sr.model
    other_roads = _union([c for k, c in enumerate(carriage) if k != sr.index and k not in mates])
    block = _union([others, other_roads.buffer(0.3)])
    shapely.prepare(block)
    own = None
    if 0 <= sr.index < len(carriage) and not carriage[sr.index].is_empty:
        own = carriage[sr.index].buffer(0.05)
        shapely.prepare(own)
    s = m.s
    seg_ok = np.ones(len(m) - 1, bool)
    a, b = side_cut.get((sr.index, "start")), side_cut.get((sr.index, "end"))
    mid = 0.5 * (s[:-1] + s[1:])
    for ln in plines:
        off, width = ln.offset, ln.width
        le = road_columns(m, off + width / 2)[:, [0, 2]]
        ri = road_columns(m, off - width / 2)[:, [0, 2]]
        c = 0.5 * (le + ri)
        ok = ~shapely.contains_xy(block, c[:, 0], c[:, 1])
        if own is not None:  # (the photo's curbs may have cut the asphalt back)
            ok &= shapely.contains_xy(own, le) & shapely.contains_xy(own, ri)
        keep = seg_ok & ok[:-1] & ok[1:] & ln.keep
        if a is not None:  # every line stops at the stop bars
            keep &= mid > a
        if b is not None:
            keep &= mid < b
        batch.add(f"paint_{ln.colour}", strip_mesh(le, ri, keep, height))


FORK_MOST_M = 60.0  # branches of a street before an intersection, mapped one for each direction
FORK_WIDE_M = 8.0  # so far apart they have something between them
FORK_EASE_M = 8.0


def _into_forks(
    sides: Sequence[SideRoad], side_paint: Mapping[int, Sequence], block: shapely.Geometry
) -> list[shapely.Geometry]:
    """Where a two-way street is mapped as two one-way branches before an intersection, its
    yellow line runs on between them, up to the stop line or the island's nose (`block`)."""
    at: dict[int, list[tuple[SideRoad, str]]] = defaultdict(list)
    for sr in sides:
        at[sr.start_node].append((sr, "start"))
        at[sr.end_node].append((sr, "end"))
    shapely.prepare(block)
    out = []
    for legs in at.values():
        street = [(sr, e) for sr, e in legs if not sr.oneway and sr.highway != "service"]
        ways = [(sr, e) for sr, e in legs if sr.oneway and sr.length <= FORK_MOST_M]
        if len(legs) != 3 or len(street) != 1 or len(ways) != 2:
            continue
        # (one leads there, the other away)
        if len({(sr.oneway > 0) == (e == "start") for sr, e in ways}) != 2:
            continue
        sr, i = street[0][0], 0 if street[0][1] == "start" else -1
        lines = [ln for part, lns in side_paint[sr.index] if len(part.model) == len(sr.model)
                 for ln in lns if ln.colour == "yellow" and np.broadcast_to(
                     ln.keep, len(sr.model) - 1)[i]]  # fmt: skip
        far = np.arange(0.0, min(w.length for w, _ in ways) - 2.0, 0.5)
        if not lines or len(far) < 4:
            continue
        a, b = (_from_end(w, e, far) for w, e in ways)
        mid = 0.5 * (a + b)
        gap = np.hypot(*(a - b).T)
        ease = np.clip(1.0 - far / FORK_EASE_M, 0.0, 1.0)[:, None]
        for ln in lines:
            off = np.broadcast_to(ln.offset, len(sr.model))
            own = road_columns(sr.model, off)[:, [0, 2]]
            first = own[i]
            line = mid + (first - mid[0]) * ease * ease * (3.0 - 2.0 * ease)
            ok = ~shapely.contains_xy(block, *line.T) & (gap < FORK_WIDE_M)
            n = len(ok) if ok.all() else int(np.argmin(ok))
            if n >= 4:
                start = own[:4] if i == 0 else own[:-5:-1]  # (its own stops short of the fork)
                whole = shapely.LineString(np.concatenate([start[::-1], line[1:n]]))
                out.append(whole.buffer(ln.width / 2, cap_style="flat"))
    return out


def _from_end(sr: SideRoad, end: str, far: np.ndarray) -> np.ndarray:
    """(N, 2) points of a side road `far` metres from that end of it."""
    s = sr.model.s - sr.model.s[0] if end == "start" else sr.model.s[-1] - sr.model.s
    xz = sr.xz
    if end != "start":
        s, xz = s[::-1], xz[::-1]
    return np.stack([np.interp(far, s, xz[:, k]) for k in (0, 1)], axis=1)


def _sidewalk_tagged(tags: Mapping[str, str]) -> bool:
    from driftmaps.geometry.streetscape import sidewalk_sides

    return any(sidewalk_sides(tags))


# --------------------------------------------------------------------------------------------
# Driveways (after the buildings are placed)
# --------------------------------------------------------------------------------------------

# Ontario driveways (streetscape research, Hamilton RD-106 / RD-113, Oakville, Burlington
# zoning): rural entrances 3.6-6.0 m of gravel (or asphalt), flared to the road edge with R 3 m
# corners, straight to the house and perpendicular to the road for the last 15 m; subdivision
# driveways perpendicular to the road, constant width (3.0-6.0 m, 5.5 m for a double garage),
# no flares, asphalt.
DRIVEWAY_RURAL_WIDTH_M = 4.5
CUT_CLEAR_M = 4.0  # from a driveway's middle to where its street is cut off
DRIVEWAY_URBAN_WIDTH_M = 5.5
CURB_CUT_TRANSITION_M = 0.3  # Hamilton RD-106: 300 mm transitions each side of a curb cut
DRIVEWAY_FLARE_M = 3.0
DRIVEWAY_PERPENDICULAR_M = 15.0
DRIVEWAY_MAX_M = 150.0
DRIVEWAY_MIN_M = 3.0
DRIVEWAY_LIFT_M = 0.06  # above the terrain (draped on a 3 m grid; the terrain has no hole)
DRIVEWAY_CLEAR_M = 0.01  # at least this much over the ground between its vertices
DRIVEWAY_SHOULDER_LIFT_M = 0.015  # above a road shoulder it lies on
DRIVEWAY_JUNCTION_CLEAR_M = 15.0  # no inferred driveway mouth this close to a junction
DRIVEWAY_BRIDGE_CLEAR_M = 2.0  # nor this close to a bridge of the route
DRIVEWAY_SERVED_M = 12.0  # a house with a driveway this close already has one
MAILBOX_SETBACK_M = 0.6  # beyond the shoulder (rural route mailbox on a post)
MAILBOX_SIDE_M = 1.0  # beside the driveway edge
HOUSE_KINDS = frozenset(
    "house detached residential semidetached_house bungalow yes farm cabin terrace".split()
)
HOUSE_AREA_M2 = (45.0, 800.0)
DRIVEWAY_FRONT_M = 40.0  # a garage door faces a built road whose edge is this close
DRIVEWAY_DOOR_MARGIN_M = 0.6  # a town driveway: the garage door's width + this
DRIVEWAY_MIN_WIDTH_M = 3.0
DRIVEWAY_TOWN_JUNCTION_M = 10.0  # no town driveway mouth this close to a junction centre
DRIVEWAY_OSM_SERVED_M = 3.0  # an OSM driveway this close to a building serves it
DRIVEWAY_SHARED = 0.3  # a driveway may share this much of its area with another (pairs)
SUBDIVISION_NEIGHBOURS = 5  # this many houses within 60 m: a subdivision, not a rural lot


@dataclass
class Driveway:
    polygon: shapely.Geometry
    path: np.ndarray  # (K, 2) from the road edge to the house
    source: str  # "osm", "inferred" or "lot" (open to the street, `geometry.open_lots`)
    rural: bool
    road: int  # -1: the route, else a side road index
    mouth: np.ndarray  # (2,) on the road's asphalt edge
    normal: np.ndarray  # (2,) away from the road


@dataclass
class DrivewayResult:
    driveways: list[Driveway] = field(default_factory=list)
    pieces: list[ScenePiece] = field(default_factory=list)
    items: list[PlannedItem] = field(default_factory=list)
    mouths: list[shapely.Geometry] = field(default_factory=list)  # side roads' curb cuts, aprons
    masks_changed: bool = False
    skipped: dict[str, int] = field(default_factory=dict)  # garage doors without one, by why

    @property
    def stats(self) -> dict[str, int]:
        return {
            "driveways_osm": sum(1 for d in self.driveways if d.source == "osm"),
            "driveways_inferred": sum(1 for d in self.driveways if d.source == "inferred"),
            "mailboxes": len(self.items),
        }


def _roads_for_driveways(net: RoadNetwork) -> list[tuple[int, CentreLine, float]]:
    """(road index (-1 route), centre line with asphalt half widths, shoulder) per road."""
    m = net.model
    hidden = net.masks.hidden
    kept = np.concatenate([~hidden, [False]]) | np.concatenate([[False], ~hidden])
    out = []
    for a, b in _runs(kept):
        if b > a:
            cl = CentreLine(m.centre[a : b + 1, [0, 2]], m.centre[a : b + 1, 1],
                            m.half_width[a : b + 1])  # fmt: skip
            out.append((-1, cl, m.shoulder[a : b + 1].copy()))  # per station
    for sr in net.side_roads:
        if highway_rank(sr.highway) > highway_rank("service") or sr.highway == "service":
            out.append((sr.index, CentreLine(sr.xz, sr.model.centre[:, 1], sr.model.half_width),
                        sr.shoulder))  # fmt: skip
    return out


def _nearest_road(
    roads: Sequence[tuple[int, CentreLine, float]], p: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """(road, edge point, tangent, normal away from the road, edge distance, shoulder) of the
    road whose asphalt edge is nearest to the point."""
    best = None
    for idx, cl, shoulder in roads:
        if not cl.near(p[None], 200.0).any():
            continue
        foot, tan, d, hw = cl.nearest(p[None])
        edge = float(d[0] - hw[0])
        if best is None or edge < best[4]:
            n = np.array([tan[0, 1], -tan[0, 0]])
            if n @ (p - foot[0]) < 0:
                n = -n
            best = (idx, foot[0] + n * hw[0], tan[0], n, edge, shoulder)
    if best is None:
        return None
    return best


def build_driveways(
    net: RoadNetwork,
    footprints: Sequence[tuple],
    ground: Callable[[np.ndarray], np.ndarray],
    options: NetworkOptions | None = None,
    *,
    infer: bool = True,
    mouths: Sequence[shapely.Geometry] = (),
    lots: Sequence[shapely.Geometry] = (),
) -> DrivewayResult:
    """OSM driveways and inferred ones (`footprints`: the placed buildings' (polygon,
    building kind) in AC XZ, or (polygon, kind, fronts) where `fronts` are the building's
    garage doors as (centre XZ, outward normal, width)), draped on the terrain (`ground(xz)`).
    Their mouths cut the route's edge line and replace the route shoulder they cover
    (`net.masks` is updated: rebuild the route meshes when `masks_changed`); rural driveways
    get a mailbox on the right of the mouth (seen from the road).

    Inferred, in town (the user's Oakville check, 2026-10-16: "some houses not having
    driveways"): every garage door (each house's, each townhouse unit's, each garage's) that
    faces a built road within `DRIVEWAY_FRONT_M` gets a driveway straight from the door to
    that road's edge, as wide as the door + `DRIVEWAY_DOOR_MARGIN_M`, unless an OSM driveway
    already serves the building, it would cross another building or most of another
    driveway, or its mouth falls in a junction. Rural houses (and buildings without doors)
    get one driveway from the road nearest to them (`DRIVEWAY_MAX_M`).

    `mouths`: more places where the curb and the sidewalk drop (the entrances of parking lots,
    `geometry.plazas`); what is paved behind them is built elsewhere. `lots`: asphalt that lies
    open to the street (`geometry.open_lots`), laid like a driveway, in place of the sidewalk."""
    options = options or NetworkOptions()
    res = DrivewayResult()
    lot_mouths = [*mouths, *net.lot_mouths]
    if not net.route_columns:
        return res
    roads = _roads_for_driveways(net)
    if not roads:
        return res
    route_xz = net.model.centre[:, [0, 2]]
    route_tree = cKDTree(route_xz)
    blocked = _union(
        [*net.islands]
        + [shapely.Point(rb.centre).buffer(rb.zone_r + 10.0) for rb in net.roundabouts]
    )
    junction_tree = cKDTree(net.junction_xz) if len(net.junction_xz) else None
    cut_ends = cKDTree(np.array([
        route_xz[0], route_xz[-1],
        *(xz for sr in net.side_roads for (kind, _), xz in ((sr.start, sr.xz[0]),
                                                            (sr.end, sr.xz[-1])) if kind == "cut"),
    ]))  # fmt: skip
    fronts_of: dict[int, tuple] = {}
    houses = []
    for fp in footprints:
        poly, kind = fp[0], fp[1]
        fronts = tuple(fp[2]) if len(fp) > 2 and fp[2] else ()
        if fronts or (kind in HOUSE_KINDS and HOUSE_AREA_M2[0] <= poly.area <= HOUSE_AREA_M2[1]):
            fronts_of[len(houses)] = fronts
            houses.append((poly, kind))
    all_fp = [fp[0] for fp in footprints]
    fp_tree = shapely.STRtree(all_fp) if all_fp else None
    centroids = np.array([p.centroid.coords[0] for p, _ in houses]).reshape(-1, 2)
    # Every garage door is a home of its own: a row of eight is no lone farm house.
    homes = [centroids] + [np.asarray(f[0], np.float64).reshape(1, 2)
                           for fr in fronts_of.values() for f in fr[1:]]  # fmt: skip
    house_tree = cKDTree(np.concatenate(homes)) if len(centroids) else None
    cls = {sr.index: sr.highway for sr in net.side_roads}
    cls[-1] = "secondary"
    drives: list[Driveway] = []
    stops = [shapely.Point(it.xz) for it in net.planned_items if it.kind == "sign:stop"]

    def rural_at(p: np.ndarray, road: int) -> bool:
        if cls.get(road, "") in ("residential", "living_street"):
            return False
        if house_tree is None:
            return True
        return len(house_tree.query_ball_point(p, 60.0)) < SUBDIVISION_NEIGHBOURS

    bridge = np.asarray(net.model.bridge, bool).reshape(-1)
    known = len(bridge) == len(route_xz) and bridge.any()
    bridge_tree = cKDTree(route_xz[bridge]) if known else None

    def on_bridge(road: int, edge_pt: np.ndarray, width: float) -> bool:
        """Nothing drives off a bridge: the house stands in the valley, or by another road."""
        if road != -1 or bridge_tree is None:
            return False
        half = float(net.model.half_width.max())
        return bridge_tree.query(edge_pt)[0] < half + width / 2 + DRIVEWAY_BRIDGE_CLEAR_M

    # OSM driveways: oriented from the end nearest a road.
    for way in net.driveway_ways:
        xz = np.asarray(way.xz, np.float64)
        if len(xz) < 2 or route_tree.query(xz)[0].min() > options.radius_m:
            continue
        ends = [_nearest_road(roads, xz[0]), _nearest_road(roads, xz[-1])]
        k = 0 if (ends[1] is None or (ends[0] is not None and ends[0][4] <= ends[1][4])) else 1
        near = ends[k]
        if near is None or near[4] > 8.0:
            continue
        path = xz if k == 0 else xz[::-1]
        road, edge_pt, _, n, _, _ = near
        keep = np.linalg.norm(path - edge_pt, axis=1) > 0.5
        path = np.vstack([edge_pt - n * 0.3, path[keep]])
        rural = rural_at(path[-1], road)
        w = parse_width(way.tags.get("width")) or (
            DRIVEWAY_RURAL_WIDTH_M if rural else DRIVEWAY_URBAN_WIDTH_M
        )
        if on_bridge(road, edge_pt, w):
            res.skipped["bridge"] = res.skipped.get("bridge", 0) + 1
            continue
        drives.append(Driveway(shapely.LineString(path), path, "osm", rural, road, edge_pt, n))
        drives[-1].polygon = _driveway_polygon(path, w, rural, near, None)

    osm_served = _union([d.polygon for d in drives]) if drives else None
    served = osm_served.buffer(DRIVEWAY_SERVED_M) if osm_served is not None else None
    for lot in lots:
        mid = np.array(lot.representative_point().coords[0])
        near = _nearest_road(roads, mid)
        if near is not None:
            _, edge_pt, _, n, _, _ = near
            drives.append(Driveway(lot, np.array([edge_pt, mid]), "lot", False, -2, edge_pt, n))
    taken: list[shapely.Geometry] = [d.polygon for d in drives]
    taken_tree: list = [None, 0]  # STRtree over `taken`, rebuilt lazily

    def overlaps_taken(dw: shapely.Geometry) -> bool:
        if taken_tree[1] != len(taken):
            taken_tree[0] = shapely.STRtree(taken) if taken else None
            taken_tree[1] = len(taken)
        if taken_tree[0] is None:
            return False
        for j in taken_tree[0].query(dw, predicate="intersects"):
            if shapely.intersection(dw, taken[int(j)]).area > DRIVEWAY_SHARED * dw.area:
                return True
        return False

    def past_the_end(edge_pt, tan, n, to_road) -> bool:
        """Beside the part of its street that is not built: the driveway would slant to the cut,
        or lie half behind the barrier there."""
        far, k = cut_ends.query(edge_pt)
        if far < 15.0 and abs(float((edge_pt - cut_ends.data[k]) @ tan)) < CUT_CLEAR_M:
            return True
        return abs(float(to_road @ tan)) > 1.0 and (
            cut_ends.query(edge_pt - n * 3.0)[0] < 9.0)  # fmt: skip

    def door_driveway(h: int, c: np.ndarray, nrm: np.ndarray, width: float) -> Driveway | None:
        """A town driveway from a garage door at `c` (facing `nrm`) to the road it faces."""
        poly = houses[h][0]
        width = max(DRIVEWAY_MIN_WIDTH_M, width + DRIVEWAY_DOOR_MARGIN_M)
        skip = res.skipped
        near = _road_ahead(roads, c, nrm, DRIVEWAY_FRONT_M + 15.0)
        if near is None:
            near = _nearest_road(roads, c + nrm * 0.5)
        if near is None:
            skip["no_road"] = skip.get("no_road", 0) + 1
            return None
        road, edge_pt, tan, n, edge, _ = near
        to_road = edge_pt - c
        dist = float(np.linalg.norm(to_road))
        why = None
        if not (DRIVEWAY_MIN_M - 1.0 <= edge <= DRIVEWAY_FRONT_M) or dist < 1e-6:
            why = "too_far" if edge > DRIVEWAY_FRONT_M else "at_the_curb"
        elif float(to_road @ nrm) < 0.5 * dist:  # the road is not in front of the door
            why = "faces_no_road"
        elif past_the_end(edge_pt, tan, n, to_road):
            why = "past_the_end"
        elif on_bridge(road, edge_pt, width):
            why = "bridge"
        elif junction_tree is not None and (
                junction_tree.query(edge_pt)[0] < DRIVEWAY_TOWN_JUNCTION_M):  # fmt: skip
            why = "junction"
        elif blocked is not None and not blocked.is_empty and blocked.distance(
                shapely.Point(edge_pt)) < 5.0:  # fmt: skip
            why = "island"
        if why is not None:
            skip[why] = skip.get(why, 0) + 1
            return None
        path = np.array([edge_pt - n * 0.3, c])
        body = shapely.LineString(path).buffer(width / 2, cap_style="flat")
        if osm_served is not None and osm_served.intersects(shapely.LineString(path)):
            skip["driveway"] = skip.get("driveway", 0) + 1
            return None  # the mapped one passes in front of the door: the way in is from there
        dw = body.difference(poly)
        if dw.is_empty:
            return None
        if fp_tree is not None:
            inner = dw.buffer(-0.25)
            hits = fp_tree.query(inner, predicate="intersects")
            if any(all_fp[i] is not poly for i in hits):
                skip["building"] = skip.get("building", 0) + 1
                return None  # never through another building
        if any(dw.distance(s) < 0.3 for s in stops):
            skip["stop_sign"] = skip.get("stop_sign", 0) + 1
            return None  # never through a stop sign
        if overlaps_taken(dw):
            skip["driveway"] = skip.get("driveway", 0) + 1
            return None
        return Driveway(dw, path, "inferred", False, road, edge_pt, n)

    if infer:
        order = np.argsort([route_tree.query(c)[0] for c in centroids]) if len(houses) else []
        for h in order:
            poly, _ = houses[int(h)]
            fronts = fronts_of.get(int(h), ())
            if fronts and not rural_at(centroids[h], -2):
                if osm_served is not None and osm_served.distance(poly) < DRIVEWAY_OSM_SERVED_M:
                    continue  # OSM maps this one's driveway
                for c, nrm, width in fronts:
                    d = door_driveway(int(h), np.asarray(c, np.float64),
                                      np.asarray(nrm, np.float64), float(width))  # fmt: skip
                    if d is not None:
                        drives.append(d)
                        taken.append(d.polygon)
                continue
            if route_tree.query(centroids[h])[0] > options.radius_m:
                continue
            if served is not None and served.intersects(poly):
                continue
            near = _nearest_road(roads, centroids[h])
            if near is None:
                continue
            road, edge_pt, tan, n, _, _ = near
            # The house front: its boundary point nearest the road.
            ring = poly.exterior
            front = np.asarray(ring.interpolate(ring.project(shapely.Point(edge_pt))).coords[0])
            near = _nearest_road(roads, front)
            if near is None:
                continue
            road, edge_pt, tan, n, edge, _ = near
            if not (DRIVEWAY_MIN_M <= edge <= DRIVEWAY_MAX_M):
                continue
            if past_the_end(edge_pt, tan, n, edge_pt - front):
                res.skipped["past_the_end"] = res.skipped.get("past_the_end", 0) + 1
                continue
            if on_bridge(road, edge_pt, DRIVEWAY_RURAL_WIDTH_M):
                res.skipped["bridge"] = res.skipped.get("bridge", 0) + 1
                continue
            if (
                junction_tree is not None
                and junction_tree.query(edge_pt)[0] < DRIVEWAY_JUNCTION_CLEAR_M
            ):
                continue
            if (
                blocked is not None
                and not blocked.is_empty
                and blocked.distance(shapely.Point(edge_pt)) < 5.0
            ):
                continue
            rural = rural_at(centroids[h], road)
            depth = float((front - edge_pt) @ n)
            if rural:
                bend = edge_pt + n * min(DRIVEWAY_PERPENDICULAR_M, max(depth, 0.0) * 0.6)
                path = np.array([edge_pt - n * 0.3, bend, front])
            else:
                path = np.array([edge_pt - n * 0.3, edge_pt + n * max(depth, 1.0)])
            path = path[
                np.concatenate([[True], np.linalg.norm(np.diff(path, axis=0), axis=1) > 0.3])
            ]
            if len(path) < 2:
                continue
            w = DRIVEWAY_RURAL_WIDTH_M if rural else DRIVEWAY_URBAN_WIDTH_M
            dw = _driveway_polygon(path, w, rural, near, poly)
            # Never through another building or another driveway.
            if fp_tree is not None:
                hits = fp_tree.query(dw, predicate="intersects")
                if any(all_fp[i] is not poly for i in hits):
                    continue
            if served is not None and served.intersects(dw):
                continue
            if overlaps_taken(dw):
                continue
            d = Driveway(dw, path, "inferred", rural, road, edge_pt, n)
            drives.append(d)
            taken.append(dw)
            grown = dw.buffer(DRIVEWAY_SERVED_M)
            served = grown if served is None else served.union(grown)

    # Clip, mesh and mark the mouths.
    carriage = _union([c for c in net.carriage])
    route_left, route_right, left_outer, right_outer = net.route_columns
    useg = net.route_urban_seg
    if useg is None or len(useg) != len(route_left) - 1:
        useg = np.zeros(len(route_left) - 1, bool)
    urban_strip = shapely.Polygon()
    if useg.any():  # the route's urban section: driveways start behind its sidewalk
        urban_strip = _union(
            [footprint_polygon(left_outer, route_left, useg),
             footprint_polygon(route_right, right_outer, useg)]
        )  # fmt: skip
    cut = _union(
        [
            carriage,
            # (the route's own edge: its width changes along a driveway's mouth)
            footprint_polygon(route_left, route_right, ~net.masks.hidden),
            net.paved.difference(_union(net.islands)) if net.islands else net.paved,
            urban_strip,
        ]
    )
    if not net.lot_edge.is_empty:  # (round a junction the route's sidewalk is the network's)
        cut = cut.difference(net.lot_edge)
    if net.masks.cut_left is None:
        net.masks.cut_left = np.zeros(len(useg), bool)
        net.masks.cut_right = np.zeros(len(useg), bool)
    out_l = 0.5 * (left_outer[:-1, [0, 2]] + left_outer[1:, [0, 2]])
    out_r = 0.5 * (right_outer[:-1, [0, 2]] + right_outer[1:, [0, 2]])
    mouths = lot_mouths  # curb cuts on the side roads' urban section
    if lot_mouths and useg.any():
        lot_cut = _union(lot_mouths)
        for outs, cut_mask in ((out_l, net.masks.cut_left), (out_r, net.masks.cut_right)):
            hit = useg & shapely.intersects(lot_cut, shapely.points(outs))
            if hit.any():
                cut_mask[hit] = True
                res.masks_changed = True
    outer_cls = [CentreLine(cl.xz, cl.y, cl.hw + sh) for _, cl, sh in roads]

    section = _union([urban_strip, *(net.urban_bands or {}).values()])
    if lots:  # (level with the road where the two meet)
        section = section.difference(_union(lots).buffer(1.2))
    shapely.prepare(section)
    stencil = np.array([[0, 0], [1.5, 0], [-1.5, 0], [0, 1.5], [0, -1.5]], np.float64)

    gravel = _open_gravel(net.polygons.get("gravel", shapely.Polygon()), section)
    shapely.prepare(gravel)
    bed = [p.mesh for p in net.pieces if p.name.startswith("1GRAVEL")]
    bed = merge(bed) if bed else None
    bed = TriangleField(bed.positions, bed.triangles) if bed is not None else None

    def laid(xz: np.ndarray) -> np.ndarray:
        """The gravel as it is built (its triangles are coarser than the ground); NaN beside it."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        if bed is None:
            return np.full(len(xz), np.nan)
        return bed.heights(xz, np.asarray(ground(xz), np.float64), 0.6, 0.6)

    def clear_of_road(xz: np.ndarray) -> np.ndarray:
        """0 over a road's shoulder (the road's own height there), 1 from 1 m beside it."""
        d = np.full(len(xz), np.inf)
        for cl in outer_cls:
            dd, _ = cl.project(xz, 30.0)
            d = np.minimum(d, dd)
        if not gravel.is_empty:  # (wider in a junction's corners and around a cul-de-sac)
            d = np.minimum(d, shapely.distance(gravel, shapely.points(xz)))
        # ... but behind a curbed road's sidewalk the sidewalk's, 0.2 m above the road: the
        # driveway began in a dip that deep, with the ground standing over it.
        by_walk = shapely.dwithin(section, shapely.points(xz), 1.0)
        if not gravel.is_empty:  # (where the sidewalk ends and the shoulder begins, the gravel's)
            by_walk &= ~shapely.dwithin(gravel, shapely.points(xz), 1e-6)
        return np.where(by_walk, 1.0, _smoothstep(d / 1.0))

    def height(xz: np.ndarray) -> np.ndarray:
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        g0 = np.asarray(ground(xz), np.float64)
        # Draped on a 3 m grid over a terrain with its own grid: each vertex takes the highest
        # ground within 1.5 m, so no bump of the terrain pokes through between vertices.
        around = np.asarray(ground((xz[:, None, :] + stencil[None]).reshape(-1, 2)), np.float64)
        g = np.maximum(g0, np.nanmax(around.reshape(len(xz), -1), axis=1))
        w = clear_of_road(xz)
        lift = DRIVEWAY_SHOULDER_LIFT_M + (DRIVEWAY_LIFT_M - DRIVEWAY_SHOULDER_LIFT_M) * w
        bed_y = laid(xz)
        g0 = np.where((w < 1.0) & np.isfinite(bed_y), bed_y, g0)
        return g0 + (np.maximum(g, g0) - g0) * w + lift

    batch = Batcher(options.batch_m)
    sh_l = _quads(left_outer, route_left)
    sh_r = _quads(route_right, right_outer)
    mid_l = 0.5 * (route_left[:-1, [0, 2]] + route_left[1:, [0, 2]])
    mid_r = 0.5 * (route_right[:-1, [0, 2]] + route_right[1:, [0, 2]])
    seg_tree = cKDTree(0.5 * (route_xz[:-1] + route_xz[1:]))
    for d in drives:
        poly = d.polygon.difference(cut) if not cut.is_empty else d.polygon
        poly = _union([p for p in _polygons(poly, 0.5)])
        if not poly.is_empty:
            d.polygon = poly
            res.driveways.append(d)
    # What lies on a gravel shoulder is a piece of its own, bent where the shoulder ends: one
    # piece across that edge hung up to 0.3 m over the gravel.
    pieces = []
    for d, own in zip(res.driveways, _each_once(res.driveways), strict=True):
        over = own.intersection(gravel)
        for part in (over, own.difference(over)) if over.area > 0.05 else (own,):
            if not (part := _union(_polygons(part, 0.01))).is_empty:
                pieces.append((d, part))
    lot = np.array([d.source == "lot" for d, _ in pieces], bool)  # (crosses the curb's old top)
    paved: list = [None] * len(pieces)
    for which, cell in ((~lot, 3.0), (lot, 0.8)):
        k = np.flatnonzero(which)
        got = mesh_polygons([pieces[i][1] for i in k], height, cell_m=cell, seg_m=cell,
                            uv_tile_m=[2.0 if pieces[i][0].rural else 4.0 for i in k])  # fmt: skip
        may = _everywhere if cell < 1.0 else clear_of_road
        for i, mesh in zip(k, _over_ground(got, ground, may), strict=True):
            paved[i] = mesh
    paved = _over_ground(paved, laid, _everywhere)
    for (d, _), mesh in zip(pieces, paved, strict=True):
        batch.add("gravel" if d.rural else "asphalt", mesh)
    for d in res.driveways:
        poly = d.polygon
        if d.road == -1:
            near_seg = seg_tree.query_ball_point(d.mouth, 25.0)
            if near_seg:
                idx = np.array(sorted(near_seg))
                grown = poly.buffer(0.6)
                urb = useg[idx]
                for outs, cut_mask in ((out_l, net.masks.cut_left), (out_r, net.masks.cut_right)):
                    hit = urb & shapely.contains_xy(poly.buffer(1.0), outs[idx, 0], outs[idx, 1])
                    if hit.any():  # the curb drops across the driveway (a curb cut)
                        cut_mask[idx[hit]] = True
                        res.masks_changed = True
                idx = idx[~urb]
                for mids, quads, edge_mask, sh_mask in (
                    (mid_l, sh_l, net.masks.edge_left, net.masks.shoulder_left),
                    (mid_r, sh_r, net.masks.edge_right, net.masks.shoulder_right),
                ):
                    hit = shapely.contains_xy(grown, mids[idx, 0], mids[idx, 1])
                    if hit.any():
                        edge_mask[idx[hit]] = False
                        res.masks_changed = True
                    covered = shapely.contains(poly.buffer(0.05), quads[idx])
                    if covered.any():
                        sh_mask[idx[covered]] = False
                        res.masks_changed = True
        elif net.urban_bands and not d.rural and d.source != "lot":
            # A side road's urban section: the curb cut, across the driveway's width.
            reach = float(section_width(SIDEWALK_LOCAL_M)) + 0.5
            ln = shapely.LineString([d.mouth - d.normal * 0.5, d.mouth + d.normal * reach])
            near_poly = poly.intersection(shapely.Point(d.mouth).buffer(reach + 4.0))
            width = DRIVEWAY_URBAN_WIDTH_M
            if not near_poly.is_empty:
                across = np.array([-d.normal[1], d.normal[0]])
                pts = shapely.get_coordinates(near_poly)
                width = float(np.ptp((pts - d.mouth) @ across)) if len(pts) else width
            mouths.append(ln.buffer(min(width, 9.0) / 2, cap_style="flat"))
        if d.rural:
            # The mailbox: just beyond the shoulder, beside the driveway on its right (seen
            # from the road), facing the road.
            right = np.array([-d.normal[1], d.normal[0]])
            shoulder = next((sh for idx, _, sh in roads if idx == d.road), 1.0)
            shoulder = float(np.median(np.atleast_1d(shoulder)))
            base = d.mouth + d.normal * (shoulder + MAILBOX_SETBACK_M)
            across = shapely.LineString([base - right * 20.0, base + right * 20.0])
            half = 0.0
            for piece in _polygons(across.intersection(poly).buffer(0.01), 0.0):
                pts = np.asarray(piece.exterior.coords)
                half = max(half, float(np.max((pts - base) @ right)))
            pos = base + right * (max(half, DRIVEWAY_RURAL_WIDTH_M / 2) + MAILBOX_SIDE_M)
            face = (float(-d.normal[0]), float(-d.normal[1]))
            res.items.append(
                PlannedItem(
                    MAILBOX, (float(pos[0]), float(pos[1])), face, ref=f"driveway:{d.source}"
                )
            )
    res.mouths = mouths
    res.pieces = batch.pieces()
    for p in res.pieces:  # their own names: they come after the network's pieces
        p.name = p.name.replace("_net", "_dw")
    if mouths and net.urban_bands:
        net.urban_pieces, _ = urban_section_meshes(net, _union(mouths), options)
    return res


def _open_gravel(gravel: shapely.Geometry, section: shapely.Geometry) -> shapely.Geometry:
    """The gravel a driveway lies on: all of it but the slivers left along a sidewalk (a small
    street's own shoulder is as narrow, and may run on from where the sidewalk ends)."""
    if gravel.is_empty or section.is_empty:
        return gravel
    loose = gravel.difference(section)
    near = section.buffer(0.5)
    wide = loose.buffer(-0.2).buffer(0.21, join_style="mitre")
    return _union([*_polygons(loose.difference(near), 0.05),
                   *_polygons(loose.intersection(near).intersection(wide), 0.05)])  # fmt: skip


def _each_once(drives: Sequence[Driveway]) -> list[shapely.Geometry]:
    """What to build of each driveway: where two overlap only one of them, the paved one before
    gravel and the mapped one before a guess. Both in the same place flicker."""
    out = [d.polygon for d in drives]
    first = sorted(range(len(drives)),
                   key=lambda i: (drives[i].rural, drives[i].source != "osm", i))  # fmt: skip
    rank = {i: k for k, i in enumerate(first)}
    a, b = shapely.STRtree(out).query(out, predicate="intersects") if out else ((), ())
    over: dict[int, list[int]] = defaultdict(list)
    for i, j in zip(a, b, strict=True):
        if rank[int(j)] < rank[int(i)]:
            over[int(i)].append(int(j))
    for i, others in over.items():
        rest = drives[i].polygon.difference(_union([drives[j].polygon for j in others]))
        out[i] = _union(_polygons(rest, 0.05))
    return out


def _everywhere(xz: np.ndarray) -> np.ndarray:
    return np.ones(len(xz))


def _over_ground(
    meshes: Sequence[MeshData | None],
    ground: Callable[[np.ndarray], np.ndarray],
    free: Callable[[np.ndarray], np.ndarray],
) -> list[MeshData | None]:
    """The driveways raised where the ground still comes up between their vertices; `free`: how
    much a vertex may move (0 on a road's shoulder)."""
    real = [m for m in meshes if m is not None]
    if not real:
        return list(meshes)
    ends = np.cumsum([len(m.positions) for m in real])
    pos = np.concatenate([np.asarray(m.positions, np.float64) for m in real])
    tri = np.concatenate([np.asarray(m.triangles, np.int64) + e - len(m.positions)
                          for m, e in zip(real, ends, strict=True)])  # fmt: skip
    # (one vertex per place: neighbours stay joined)
    _, first, same = np.unique(np.round(pos[:, [0, 2]], 3), axis=0, return_index=True,
                               return_inverse=True)  # fmt: skip
    same = same.reshape(-1)
    may = np.asarray(free(pos[first][:, [0, 2]]), np.float64)
    at = np.array([[1, 1, 1], [3, 3, 0], [3, 0, 3], [0, 3, 3], [4, 1, 1], [1, 4, 1], [1, 1, 4]])
    at = at / at.sum(axis=1, keepdims=True)
    corners = pos[tri][:, :, [0, 2]]
    probe = np.einsum("kj,tjc->ktc", at, corners)
    top = np.asarray(ground(probe.reshape(-1, 2)), np.float64).reshape(len(at), -1)
    up = np.zeros(len(first))
    for _ in range(3):
        y = pos[:, 1] + up[same]
        low = np.nanmax(top + DRIVEWAY_CLEAR_M - at @ y[tri].T, axis=0, initial=0.0)
        more = np.zeros(len(first))
        np.maximum.at(more, same[tri].ravel(), np.repeat(low, 3))
        if not np.any(more * may > 1e-3):
            break
        up += more * may
    pos[:, 1] += up[same]
    new = iter(np.split(pos, ends[:-1]))
    return [m if m is None else compute_normals(replace(m, positions=next(new))) for m in meshes]


def _road_ahead(
    roads: Sequence[tuple[int, CentreLine, float]], p: np.ndarray, nrm: np.ndarray, reach: float
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    """Like `_nearest_road`, for the first road a ray from `p` along `nrm` crosses within
    `reach` (the road a garage door faces), the edge point taken square to that road."""
    ray = shapely.LineString([p, p + nrm * reach])
    best = None
    for idx, cl, shoulder in roads:
        if not cl.near(p[None], reach).any():
            continue
        hit = ray.intersection(shapely.LineString(cl.xz))
        if hit.is_empty:
            continue
        pts = shapely.get_coordinates(hit)
        t = float(np.min((pts - p) @ nrm))
        if best is None or t < best[0]:
            best = (t, idx, cl, shoulder)
    if best is None:
        return None
    _, idx, cl, shoulder = best
    foot, tan, d, hw = cl.nearest(p[None])
    n = np.array([tan[0, 1], -tan[0, 0]])
    if n @ (p - foot[0]) < 0:
        n = -n
    return idx, foot[0] + n * hw[0], tan[0], n, float(d[0] - hw[0]), shoulder


def _driveway_polygon(
    path: np.ndarray,
    width: float,
    rural: bool,
    near: tuple,
    house: shapely.Geometry | None,
) -> shapely.Geometry:
    """The driveway's surface: the path at `width`, a rural entrance flared into the road
    edge with `DRIVEWAY_FLARE_M` corners, stopping at the house."""
    _, edge_pt, tan, n, _, _ = near
    body = shapely.LineString(path).buffer(width / 2, cap_style="flat", join_style="round")
    if rural:
        road = shapely.LineString([edge_pt - tan * 20 - n * 3, edge_pt + tan * 20 - n * 3]).buffer(
            3.0, cap_style="flat"
        )
        r = DRIVEWAY_FLARE_M
        flared = body.union(road).buffer(r, quad_segs=6).buffer(-r, quad_segs=6)
        # A little under the road: its real edge cuts the mouth (`build_driveways`).
        body = flared.difference(translate(road, *(-0.6 * n))).intersection(
            shapely.Point(edge_pt).buffer(width / 2 + r + 1.0).union(body)
        )
    if house is not None:
        body = body.difference(house)
    return body
