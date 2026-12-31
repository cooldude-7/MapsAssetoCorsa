"""Which fences stand beside the roads, and what they are made of (`geometry.roadside`).

Facts first: lines measured in the lidar cloud (`geometry.fence_lidar`), then fences and walls
drawn in OSM that the cloud has not shown, and only where the cloud saw nothing at all a rule:
houses on a street of their own that turn their back to a main road have a wood fence there.

What a measured fence is made of comes from its height, how many points it returned per metre
(boards return more than wire or pickets), the land beside it and whether it shows as a white
line in the aerial photo. Every line is cut by what it
may not cross: roads, sidewalks, driveways, buildings and the view of a sign.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.ops import substring

from driftmaps.geometry.fence_lidar import FenceLine, FenceScan, find_fences

__all__ = [
    "EdgeDistance",
    "Fence",
    "FenceSite",
    "finish_yards",
    "front_yards",
    "measured_fences",
    "osm_fences",
    "plan_fences",
    "rule_fences",
]

GroundFn = Callable[[np.ndarray], np.ndarray]

KIND_H = {"wood": 1.85, "wood_grey": 1.85, "brick": 1.9, "concrete": 2.4, "iron": 1.4,
          "link": 1.4, "board": 1.3, "wire": 1.2, "hedge": 1.6}  # fmt: skip
SOLID = ("wood", "wood_grey", "brick", "concrete", "hedge")
LOW_M = 1.55  # up to here nobody has privacy: rails, pickets, wire or mesh
PICKET_PER_M = 0.9  # fewer returns than this from a tall fence: pickets, not boards
CLEAR_M = 0.35  # a fence keeps this far from pavement, sidewalks and driveways
SHORT_M = 3.5  # pieces shorter than this are left out
CAR_TOP_M, CAR_ROW_M, PAVED_NDVI = 1.85, 16.0, 0.065
FRONT_CAR_M = 12.0  # cars before a house stand this near the sidewalk
DRIVE_NDVI = 0.10  # a driveway, with cars and the odd weed on it
YARD_KINDS = ("wood", "wood_grey", "iron", "board", "link")  # these close a yard
TOUCH_M = 0.35
AHEAD_M = 7.0  # an end goes straight on to a wall or fence this far ahead
FOLLOW_MOST_M = 60.0  # an end goes on this far where the cloud still shows a few points
GAP_M = 10.5  # two ends that look at each other over a gap like this are one fence ...
GAP_SEEN_M = 25.0  # ... or like this, with points of the cloud in this share of it
GAP_SEEN = 0.6
ROUGH_TOP_M = 0.25  # `FenceLine.even` of a tall line far from any house: more is a row of bushes
GRAVES_EDGE_M = 5.0  # a cemetery's fence is at its edge, what stands farther in are the graves
OVERRUN_M = 12.0  # the end of a fence that sticks out through another at a flat angle ...
CROSS_DEG = 60.0  # ... flatter than this: steeper, it is the corner of four yards
LEG_M, LEG_SEEN = 22.0, 0.75  # round a corner to a wall or fence: this far, with points in it
YARD_M = 14.0  # this near a building a fence is taken for the one of its yard
HEDGE_HOUSE_M = 12.0
GATE_M = 4.5  # from a fence beside a house to its wall
YARD_MOST_M = 19.0  # between the fences of two neighbours
ALONE_M = 30.0  # a shorter fence that leads from nothing to nothing is left out ...
ALONE_CUT_M = 20.0  # ... or than this if it ends at a pavement, a driveway or a sign's view
GUESSED_ALONE_M = 40.0  # ... one nobody measured or mapped: only a long one
STRAY_M = 10.0  # a fence this short does not stand alone
WHITE_BY = (10.0, 22.0)  # `whiteness` of a painted fence: country, town
RAIL_M = 3.0  # guide rails stand this near the pavement
SIGHT_M = 12.0  # rule-made fences keep off corners by this much
SIGN_VIEW_HALF_M = 0.6
FRONT_SIDE_M = 1.0  # a front yard reaches this far past the house's sides ...
FRONT_BACK_M = 1.5  # ... and this far behind its foremost wall
FRONT_MOST_M = 30.0  # houses farther from their street have fences before them too
FRONT_SHARE = 0.6  # a fence with more of it in front yards is none; a side fence may reach in
MAIN = ("motorway", "trunk", "primary", "secondary", "tertiary")
# The second look, only for lines along a road close by: these are the fences a driver sees.
ALONG = FenceScan(least_on=6, cover_m=3.0, beside_share=(0.6, 3.0), per_m=0.5, over_share=0.6,
                  crowd=20, top_h=(1.05, 2.3))  # fmt: skip
ALONG_REACH_M = 14.0
REACH_M = 28.0  # beyond the pavement
ALONG_DEG = 9.0


class EdgeDistance:
    """Distances from many points to an area's edge (outside; 0 inside), to about 0.1 m."""

    def __init__(self, area: shapely.Geometry, step: float = 0.8) -> None:
        self.area = area
        shapely.prepare(area)
        line = shapely.segmentize(shapely.boundary(area), step)
        pts = shapely.get_coordinates(line)
        self.tree = cKDTree(pts) if len(pts) else None

    def __call__(self, xz: np.ndarray, reach: float = np.inf) -> np.ndarray:
        """(N,) metres; inf beyond `reach`."""
        if self.tree is None or not len(xz):
            return np.full(len(xz), np.inf)
        d = self.tree.query(xz, distance_upper_bound=reach, workers=-1)[0]
        inside = np.isfinite(d)
        inside[inside] = shapely.contains_xy(self.area, xz[inside, 0], xz[inside, 1])
        return np.where(inside, 0.0, d)


@dataclass
class Fence:
    """One fence to draw: its line (AC XZ), kind (a band of the roadside atlas, or "hedge"),
    height above the ground, and where it is from: "lidar", "osm" or "rule"."""

    xz: np.ndarray
    kind: str
    height: float
    source: str

    @property
    def length(self) -> float:
        return float(np.hypot(*np.diff(self.xz, axis=0).T).sum())


@dataclass
class FenceSite:
    """What fences are planned with (AC XZ, metres)."""

    hard: shapely.Geometry  # roads, shoulders, sidewalks, islands
    road_xz: np.ndarray  # (K, 2) centre points of the roads, a few metres apart
    road_dir: np.ndarray  # (K, 2) unit directions there
    road_main: np.ndarray  # (K,) a collector or larger
    town: Callable[[np.ndarray], np.ndarray]  # curbed streets or many houses near
    drives: shapely.Geometry | None = None
    solid: shapely.Geometry | None = None  # buildings
    views: shapely.Geometry | None = None  # lines from signs to their drivers
    junctions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    land: Sequence[tuple[shapely.Geometry, str]] = ()  # `roadside_osm.land_kind` areas
    drawn: shapely.Geometry | None = None  # fences and walls other layers draw
    dense: Callable[[np.ndarray], np.ndarray] | None = None  # where the cloud shows fences
    houses: Sequence = ()  # `geometry.buildings.Building`
    photo: Callable[[np.ndarray], np.ndarray] | None = None  # (N, 4) R, G, B, NIR, 0.1 m pixels
    fronts: shapely.Geometry | None = None  # `front_yards`
    undrawn: shapely.Geometry | None = None  # those outlines in `solid` that get no building

    def __post_init__(self) -> None:
        self.edge = EdgeDistance(self.hard)
        if self.solid is not None:
            shapely.prepare(self.solid)

    def land_near(self, line: shapely.Geometry, reach: float = 12.0) -> set[str]:
        return {k for g, k in self.land if shapely.dwithin(g, line, reach)}

    def house_m(self, line: shapely.Geometry) -> float:
        if self.solid is None or self.solid.is_empty:
            return math.inf
        return float(shapely.distance(self.solid, line))


def _ndvi(v: np.ndarray) -> np.ndarray:
    """How green (N, 4) R, G, B, NIR pixels are: pavement about 0, lawns 0.2 and more."""
    v = np.asarray(v, float)
    return (v[:, 3] - v[:, 0]) / np.maximum(v[:, 3] + v[:, 0], 1.0)


def _paved_drive(path: np.ndarray, photo: Callable[[np.ndarray], np.ndarray]) -> bool:
    """Whether the photo shows pavement along a driveway between the street and the house."""
    line = shapely.LineString(np.asarray(path, float))
    at = shapely.get_coordinates(line.interpolate(np.linspace(0.25, 0.85, 13), normalized=True))
    g = _ndvi(photo(at))
    return bool(np.isfinite(g).any() and np.nanmedian(g) < DRIVE_NDVI)


def front_yards(
    houses: Sequence, driveways: Sequence, photo: Callable[[np.ndarray], np.ndarray] | None = None
) -> shapely.Geometry:
    """The ground between the town houses and their street, where what stands knee to chest high is
    a porch rail, a garden wall, shrubs or a car, not a fence. Only a driveway that is paved in
    the photo shows which side is the front: the street nearest to a corner house, where a
    driveway is guessed, often runs along its side yard. A row of units with a driveway each has
    its front there, however the guessed ones lie on the paved ones. None where another building
    stands between house and street: a garage on a lane, a house behind."""
    homes = [b for b in houses if b.category in ("house", "townhouse") and b.town
             and len(b.ring) > 2]  # fmt: skip
    if not homes or not len(driveways):
        return shapely.Polygon()
    every = [shapely.make_valid(shapely.Polygon(b.ring)) for b in houses if len(b.ring) > 2]
    others = shapely.STRtree(every)
    tree = shapely.STRtree([shapely.Polygon(b.ring) for b in homes])
    ends = shapely.points(np.array([np.asarray(d.path, float)[-1] for d in driveways]))
    out = []
    pairs = tree.query_nearest(ends, max_distance=3.0, all_matches=False).T
    units = np.bincount(pairs[:, 1], minlength=len(homes))
    for i, j in pairs:
        if photo is not None and units[j] < 2 and driveways[i].source != "osm" and (
            not _paved_drive(driveways[i].path, photo)
        ):  # fmt: skip
            continue
        n = -np.asarray(driveways[i].normal, float)
        u = np.array([-n[1], n[0]])
        ring = np.asarray(homes[j].ring, float)
        s, front = ring @ u, float((ring @ n).max())
        road = float(np.asarray(driveways[i].mouth, float) @ n)
        if not 1.0 < road - front < FRONT_MOST_M:
            continue
        # A corner of the box: metres along the street, metres towards it.
        (lawn, yard) = (
            shapely.Polygon([u * p + n * q for p, q in ((a, c), (b, c), (b, road), (a, road))])
            for a, b, c in ((s.min(), s.max(), front + 0.5),
                            (s.min() - FRONT_SIDE_M, s.max() + FRONT_SIDE_M, front - FRONT_BACK_M))
        )  # fmt: skip
        if sum(every[k].intersection(lawn).area for k in others.query(lawn)) < 0.1 * lawn.area:
            out.append(yard)
    return shapely.union_all(out) if out else shapely.Polygon()


def _straight(xz: np.ndarray, tol: float = 0.45) -> np.ndarray:
    """Straight between its corners: the noise of the points is not in the real fence."""
    return shapely.get_coordinates(shapely.LineString(xz).simplify(tol))


def _parallel_twins(lines: Sequence[FenceLine]) -> set[int]:
    """Short lines 1.2 to 2.6 m apart side by side: the two sides of a parked car."""
    out: set[int] = set()
    low = [i for i, f in enumerate(lines) if f.top < 1.9 and f.length < 14.0]
    if len(low) < 2:
        return out
    mid = np.array([lines[i].xz.mean(axis=0) for i in low])
    way = np.array([lines[i].xz[-1] - lines[i].xz[0] for i in low])
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    for a, b in cKDTree(mid).query_pairs(4.0):
        d = mid[b] - mid[a]
        off = abs(d[0] * -way[a][1] + d[1] * way[a][0])
        if abs(way[a] @ way[b]) > 0.94 and 1.2 < off < 2.6:
            out |= {low[a], low[b]}
    return out


def measured_fences(xz: np.ndarray, h: np.ndarray, site: FenceSite) -> list[FenceLine]:
    """Fence lines in the unclassified points (`h`: metres above the ground)."""
    if not len(xz):
        return []
    edge = site.edge(xz, REACH_M)
    keep = np.isfinite(edge) & (edge > 0.0) & (h >= 0.5)  # neither grass nor cars on the road
    xz, h, edge = xz[keep], h[keep], edge[keep]
    if not len(xz):
        return []
    lines = find_fences(xz, h)
    twins = _parallel_twins(lines)
    lines = [f for i, f in enumerate(lines) if i not in twins]
    if not len(site.road_xz):
        return lines
    near = edge < ALONG_REACH_M
    tree = cKDTree(site.road_xz)
    have = (
        shapely.union_all([shapely.LineString(f.xz) for f in lines]).buffer(1.5) if lines else None
    )
    more = find_fences(xz[near], h[near], ALONG)
    twins = _parallel_twins(more)
    for i, f in enumerate(more):
        way = f.xz[-1] - f.xz[0]
        way = way / max(float(np.hypot(*way)), 1e-9)
        _, j = tree.query(f.xz.mean(axis=0))
        if i in twins or abs(float(way @ site.road_dir[j])) < math.cos(math.radians(ALONG_DEG)):
            continue
        line = shapely.LineString(f.xz)
        if have is not None:  # only what the first look has not found
            line = line.difference(have)
        lines += [FenceLine(np.array(g.coords), f.top, f.points, f.per_m, f.spread, f.even)
                  for g in shapely.get_parts(line) if g.length >= SHORT_M]  # fmt: skip
    return lines


def whiteness(xz: np.ndarray, photo: Callable[[np.ndarray], np.ndarray]) -> float:
    """How much brighter (0-255) a line is in the aerial photo than the ground on both its sides:
    white rails show from above, weathered boards and wire do not."""
    line = shapely.LineString(xz)
    q = shapely.get_coordinates(
        line.interpolate(np.linspace(0.0, 1.0, max(int(line.length / 0.5), 4) + 1), normalized=True)
    )
    d = np.gradient(q, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    off = np.arange(-1.3, 1.31, 0.13)  # photo and cloud may lie half a metre apart
    p = q[:, None] + off[None, :, None] * np.stack([-d[:, 1], d[:, 0]], axis=1)[:, None]
    v = np.asarray(photo(p.reshape(-1, 2)), float)[:, :3].min(axis=1).reshape(len(q), -1)
    seen = np.isfinite(v).all(axis=1)
    if seen.sum() < 4:
        return 0.0
    v = v[seen].mean(axis=0)
    left, right = v[off < -0.9].mean(), v[off > 0.9].mean()
    return float(v[np.abs(off) < 0.95].max() - max(left, right))


def _cars_on_a_driveway(f: FenceLine, site: FenceSite) -> bool:
    """A row of parked cars looks like a fence along the street, but the ground towards the
    road is pavement in the photo; before a fence it is lawn or the sidewalk's own edge."""
    if site.photo is None or f.top > CAR_TOP_M or f.length > CAR_ROW_M or not len(site.road_xz):
        return False
    if np.median(site.edge(f.xz)) < 3.0:
        return False
    way = (f.xz[-1] - f.xz[0]) / max(float(np.hypot(*(f.xz[-1] - f.xz[0]))), 1e-9)
    j = int(np.argmin(np.hypot(*(site.road_xz - f.xz.mean(axis=0)).T)))
    if abs(float(way @ site.road_dir[j])) < 0.85:
        return False
    line = shapely.LineString(f.xz)
    n = max(4, int(f.length))
    q = shapely.get_coordinates(line.interpolate((np.arange(n) + 0.5) / n, normalized=True))
    side = np.array([-way[1], way[0]])
    side *= 1.0 if (site.road_xz[j] - f.xz.mean(axis=0)) @ side > 0.0 else -1.0
    v = np.asarray(site.photo(np.concatenate([q + 1.5 * side, q + 2.5 * side])), float)
    ndvi = _ndvi(v)
    return bool(np.isfinite(ndvi).any() and np.nanmedian(ndvi) < PAVED_NDVI)


def _cars_side_by_side(f: FenceLine, site: FenceSite) -> bool:
    """The side of a parked car, or two in a row, on a paved front yard: pavement on both sides
    of the line in the photo, between a house and its street."""
    if site.photo is None or f.top > CAR_TOP_M + 0.15 or f.length > CAR_ROW_M:
        return False
    if not 1.0 < np.median(site.edge(f.xz)) < FRONT_CAR_M:
        return False
    way = (f.xz[-1] - f.xz[0]) / max(float(np.hypot(*(f.xz[-1] - f.xz[0]))), 1e-9)
    line = shapely.LineString(f.xz)
    n = max(4, int(f.length))
    q = shapely.get_coordinates(line.interpolate((np.arange(n) + 0.5) / n, normalized=True))
    for side in (np.array([-way[1], way[0]]), np.array([way[1], -way[0]])):
        ndvi = _ndvi(site.photo(np.concatenate([q + 1.0 * side, q + 2.0 * side])))
        if not np.isfinite(ndvi).any() or np.nanmedian(ndvi) >= PAVED_NDVI:
            return False
    return True


def _kink_deg(xz: np.ndarray) -> float:
    """The sharpest corner of a line, small jitter left out."""
    q = shapely.get_coordinates(shapely.LineString(xz).simplify(0.4))
    if len(q) < 3:
        return 0.0
    a = np.unwrap(np.arctan2(*np.diff(q, axis=0).T[::-1]))
    return float(np.degrees(np.abs(np.diff(a))).max())


def material_of(f: FenceLine, site: FenceSite) -> str | None:
    """What a measured fence is (module notes); None for what is more likely brush, a parked
    car, planters along a house or a guide rail."""
    line = shapely.LineString(f.xz)
    town = bool(site.town(f.xz.mean(axis=0)[None])[0])
    if any(k == "graves" and g.contains(line) and shapely.distance(g.boundary, line) > GRAVES_EDGE_M
           for g, k in site.land):  # fmt: skip
        return None
    land, house = site.land_near(line), site.house_m(line)
    thick, low = f.spread > 0.3 and f.top > 1.2, f.top < LOW_M

    def white() -> bool:
        return f.length > 11.0 and site.photo is not None and \
            whiteness(f.xz, site.photo) >= WHITE_BY[town]  # fmt: skip

    if town:
        if _cars_on_a_driveway(f, site) or _cars_side_by_side(f, site):
            return None
        if low and (_kink_deg(f.xz) > 35.0 or house < 1.2):
            return None
        if thick:
            return "hedge"
        if not low and house > 12.0 and (
            f.length < 14.0 or f.even > ROUGH_TOP_M or _kink_deg(f.xz) > 12.0
        ):  # fmt: skip
            return None  # brush, a sign or a machine: lot fences stand by houses or run on
        if not low and (f.per_m >= PICKET_PER_M or house > 25.0):
            return "link" if land & {"school"} and house > 12.0 else "wood"
        if low and white():
            return "board"
        if house > 18.0 and land & {"school", "mown", "graves", "wild"}:
            return "link"
        # Low lines far from any house or park are rows of planted shrubs.
        return "iron" if house < 15.0 or land else None
    # In the country rows of brush are as straight as a fence for a few metres.
    if thick or not low:
        if house > 40.0 or f.length < 14.0 or _kink_deg(f.xz) > 12.0:
            return None
        return "hedge" if thick else "wood_grey"
    if f.length < 10.0 or f.even > 0.2 or _kink_deg(f.xz) > 35.0:
        return None
    if f.top < 1.2 and np.median(site.edge(f.xz)) < RAIL_M:
        return None  # a guide rail: `geometry.barriers` draws those
    return "board" if white() else "wire"


_OSM_KIND = {
    "wood": "wood", "wooden": "wood", "privacy": "wood", "split_rail": "board", "pole": "board",
    "board": "board", "chain_link": "link", "chain": "link", "wire": "wire", "barbed_wire": "wire",
    "electric": "wire", "metal": "iron", "metal_bars": "iron", "railing": "iron",
    "bars": "iron", "wrought_iron": "iron", "brick": "brick", "stone": "concrete",
    "concrete": "concrete", "noise_barrier": "concrete", "hedge": "hedge",
}  # fmt: skip


def osm_kind(tags: dict[str, str]) -> str | None:
    """The kind an OSM barrier's own tags say, or None."""
    if tags.get("barrier") == "hedge":
        return "hedge"
    for key in ("fence_type", "wall", "material"):
        kind = _OSM_KIND.get(tags.get(key, ""))
        if kind:
            return kind
    return "concrete" if tags.get("barrier") in ("wall", "city_wall") else None


def _height(tags: dict[str, str]) -> float | None:
    try:
        return float(np.clip(float(tags.get("height", "").replace("m", "").strip()), 0.6, 4.5))
    except ValueError:
        return None


def osm_fences(lines: Sequence[tuple[np.ndarray, dict[str, str]]], site: FenceSite) -> list[Fence]:
    """The barriers mapped in OSM (AC XZ), their kind from the tags or the land."""
    out = []
    for xz, tags in lines:
        if len(xz) < 2:
            continue
        kind = osm_kind(tags)
        if kind is None:
            line = shapely.LineString(xz)
            land = site.land_near(line)
            if land & {"school", "mown", "graves"}:
                kind = "link"
            elif bool(site.town(xz.mean(axis=0)[None])[0]):
                kind = "wood" if site.house_m(line) < 25.0 else "link"
            else:
                kind = "wire"
        out.append(Fence(np.asarray(xz, float), kind, _height(tags) or KIND_H[kind], "osm"))
    return out


def rule_fences(site: FenceSite, seen: Callable[[np.ndarray], np.ndarray]) -> list[Fence]:
    """Wood fences behind houses that turn their back to a main road (module notes). `seen`:
    where the cloud would have shown a fence; there the rule is silent."""
    out: list[Fence] = []
    if not len(site.road_xz) or not site.road_main.any():
        return out
    main = site.road_xz[site.road_main]
    way = site.road_dir[site.road_main]
    tree, every = cKDTree(main), cKDTree(site.road_xz)
    for b in site.houses:
        front = getattr(b, "front_normal", None)
        if front is None or b.category != "house" or not b.town:
            continue
        c = b.ring.mean(axis=0)
        d, j = tree.query(c)
        nearest = float(every.query(c)[0])
        if not 12.0 < d < 45.0 or nearest > d - 1.0 or seen(c[None])[0]:
            continue  # its own street must be the nearer one
        to = (main[j] - c) / d
        if float(front @ to) > -0.75:
            continue
        u, n = way[j], np.array([-way[j][1], way[j][0]])
        n = n if n @ to > 0 else -n
        s = (b.ring - c) @ u
        back = float(((b.ring - c) @ n).max())
        edge = c + n * (back + 1.0)
        ray = shapely.LineString([edge, edge + n * 40.0]).intersection(site.hard)
        if ray.is_empty:
            continue
        gap = shapely.Point(edge).distance(ray)
        if not 3.0 < gap < 22.0:
            continue
        at = c + n * (back + 1.0 + gap - 0.6)
        out.append(Fence(np.array([at + u * (s.min() - 1.5), at + u * (s.max() + 1.5)]), "wood",
                         KIND_H["wood"], "rule"))  # fmt: skip
    return out


def _off_fronts(fences: list[Fence], fronts: shapely.Geometry | None) -> list[Fence]:
    """Without what stands in the `front_yards`, but for hedges and fences mapped in OSM."""
    if fronts is None or fronts.is_empty:
        return fences
    shapely.prepare(fronts)
    lines = [shapely.LineString(f.xz) for f in fences]
    return [f for f, g in zip(fences, lines, strict=True) if f.kind == "hedge"
            or f.source == "osm" or not fronts.intersects(g)
            or g.intersection(fronts).length <= FRONT_SHARE * g.length]  # fmt: skip


def _cut(fences: list[Fence], away: shapely.Geometry) -> list[Fence]:
    out = []
    shapely.prepare(away)
    for f in fences:
        line = shapely.LineString(f.xz)
        if away.intersects(line):
            line = line.difference(away)
        out += [Fence(np.array(g.coords), f.kind, f.height, f.source)
                for g in shapely.get_parts(line)
                if g.geom_type == "LineString" and g.length >= SHORT_M]  # fmt: skip
    return out


def _drop_strays(
    fences: list[Fence], house_m: Callable[[shapely.Geometry], float], reach: float = 2.5
) -> list[Fence]:
    """Without the short pieces that touch no other fence: planters, bikes, parked cars. Tall
    boards may stand alone where they run away from a house; two cars before a garage lie along
    its front."""
    lines = [shapely.LineString(f.xz) for f in fences]
    if not lines:
        return []
    tree = shapely.STRtree(lines)
    keep = []
    for i, f in enumerate(fences):
        stray = f.source == "lidar" and f.length < STRAY_M
        if stray and f.height >= LOW_M and f.kind != "hedge":
            a, b = (house_m(shapely.Point(p)) for p in (f.xz[0], f.xz[-1]))
            stray = min(a, b) > 3.0 or abs(a - b) < 0.5 * f.length
        if not stray or len(tree.query(lines[i], predicate="dwithin", distance=reach)) > 1:
            keep.append(f)
    return keep


def _join_corners(fences: list[Fence], away: shapely.Geometry, reach: float = 1.8) -> None:
    """Ends that nearly meet another fence are drawn up to it."""
    if len(fences) < 2:
        return
    lines = [shapely.LineString(f.xz) for f in fences]
    tree = shapely.STRtree(lines)
    for i, f in enumerate(fences):
        for end in (0, -1):
            p = shapely.Point(f.xz[end])
            best = None
            for j in tree.query(p, predicate="dwithin", distance=reach):
                if j == i:
                    continue
                q = lines[j].interpolate(lines[j].project(p))
                if best is None or p.distance(q) < p.distance(best):
                    best = q
            if best is not None and 0.05 < p.distance(best) \
                    and not away.intersects(shapely.LineString([p, best])):  # fmt: skip
                k = 0 if end == 0 else len(f.xz)
                f.xz = np.insert(f.xz, k, [best.x, best.y], axis=0)


class _Yards:
    """Closes the yards (`finish_yards`): the cloud shows most fences between two yards, but
    seldom the one behind them (shrubs hide it) or the gate beside the house."""

    def __init__(self, fences: list[Fence], block: shapely.Geometry, site: FenceSite,
                 low: tuple[np.ndarray, np.ndarray] | None = None) -> None:  # fmt: skip
        self.f = fences
        self.cloud = None
        if low is not None:
            m = (low[1] > 0.5) & (low[1] < 3.0)
            if m.any():
                self.cloud, self.cloud_h = cKDTree(low[0][m]), low[1][m]
        self.block = block
        self.front = site.fronts
        shapely.prepare(block)
        solid = site.solid
        if solid is not None and site.undrawn is not None and not site.undrawn.is_empty:
            solid = solid.difference(site.undrawn.buffer(0.5))  # nothing to join there
        self.walls = np.array([]) if solid is None else shapely.get_parts(solid)
        self.wall_tree = shapely.STRtree(self.walls)
        self.inner = shapely.buffer(self.walls, -0.15) if len(self.walls) else self.walls
        self.index()

    def index(self) -> None:
        self.lines = [shapely.LineString(f.xz) for f in self.f]
        self.tree = shapely.STRtree(self.lines)

    def free(self, a, b) -> bool:
        line = shapely.LineString([a, b])
        if self.block.intersects(line):
            return False
        inside = self.wall_tree.query(line, predicate="intersects")
        return not len(inside) or bool(shapely.disjoint(self.inner[inside], line).all())

    def way(self, i: int, end: int) -> np.ndarray:
        """Outward direction of fence i at its end, over its last 3 m."""
        q = self.lines[i]
        at = min(3.0, 0.5 * q.length)
        a = q.interpolate(at if end == 0 else q.length - at)
        d = self.f[i].xz[end] - np.array([a.x, a.y])
        return d / max(float(np.hypot(*d)), 1e-9)

    def loose(self) -> list[tuple[int, int]]:
        """(fence, end) of the ends that touch neither a house nor another fence."""
        out = []
        for i, f in enumerate(self.f):
            if f.kind not in YARD_KINDS:
                continue
            for end in (0, -1):
                p = shapely.Point(f.xz[end])
                if len(self.wall_tree.query(p, predicate="dwithin", distance=TOUCH_M)):
                    continue
                if len(self.tree.query(p, predicate="dwithin", distance=TOUCH_M)) > 1:
                    continue
                out.append((i, end))
        return out

    def draw_to(self, i: int, end: int, q) -> None:
        f = self.f[i]
        q = np.asarray(q, float)
        d = q - f.xz[end]
        if float(d @ self.way(i, end)) > 0.95 * float(np.hypot(*d)) or len(f.xz) == 2 and float(
            np.hypot(*d)
        ) < 0.3:
            f.xz = f.xz.copy()
            f.xz[end] = q  # straight on
        else:
            f.xz = np.insert(f.xz, 0 if end == 0 else len(f.xz), q, axis=0)

    def _next(self, p: np.ndarray, d: np.ndarray, top: float) -> np.ndarray | None:
        """The next point of a fence that ends at `p` in direction `d`, by the few points the
        cloud has ahead: on one line, about as high as the fence, few beside them."""
        k = np.array(self.cloud.query_ball_point(p + 2.3 * d, 2.5), np.int64)
        k = k[self.cloud_h[k] < top + 0.35]
        if len(k) < 4:
            return None
        v = self.cloud.data[k] - p
        x, y = v @ d, v @ np.array([-d[1], d[0]])
        near = (x > 0.2) & (np.abs(y) < 0.3 + 0.09 * x)
        turn = float(np.clip((x * y)[near].sum() / max((x * x)[near].sum(), 1e-9), -0.2, 0.2))
        off = np.abs(y - turn * x)
        on, beside = (x > 0.2) & (off < 0.3), (off > 0.45) & (off < 1.1)
        n = int(on.sum())
        one = int((beside & (y > turn * x)).sum())
        if n < 4 or len(np.unique(np.floor(x[on] / 1.2))) < 3 or (
            np.mean(np.abs(self.cloud_h[k][on] - top) < 0.45) < 0.5
        ) or min(one, int(beside.sum()) - one) > 0.35 * n or beside.sum() > 1.5 * n:  # fmt: skip
            return None
        way = d + turn * np.array([-d[1], d[0]])
        return p + min(float(x[on].max()), 3.0) * way / float(np.hypot(*way))

    def follow(self) -> None:
        """Measured fences go on where the cloud shows too few points for `find_fences`, to the
        next fence, wall or pavement. Beside a house they stop: there is the gate, and what
        stands on before the house is shrubs and cars."""
        if self.cloud is None:
            return
        front = self.front if self.front is not None else shapely.Polygon()
        shapely.prepare(front)
        for i, end in self.loose():
            f = self.f[i]
            if f.source != "lidar":
                continue
            path, d, far, met = [f.xz[end]], self.way(i, end), 0.0, False
            while far < FOLLOW_MOST_M and not met:
                p = path[-1]
                if len(self.wall_tree.query(shapely.Point(p), "dwithin", GATE_M - 0.5)):
                    break
                q = self._next(p, d, f.height)
                if q is None or front.intersects(shapely.Point(q)):
                    break
                step = shapely.LineString([p, q])
                for j in self.tree.query(step, predicate="dwithin", distance=0.6):
                    at = shapely.get_coordinates(shapely.shortest_line(step, self.lines[j]))[1]
                    if j != i and (not met or math.dist(p, at) < math.dist(p, q)):
                        q, met = at, True
                if math.dist(p, q) < 0.2 or not self.free(p, q):
                    break
                d = (q - p) / math.dist(p, q)
                far += math.dist(p, q)
                path.append(q)
            if len(path) > 1:
                more = _straight(np.array(path))[1:]
                f.xz = np.concatenate([more[::-1], f.xz] if end == 0 else [f.xz, more])
                self.index()

    def shown(self, p: np.ndarray, q: np.ndarray, top: float) -> float:
        """The share of the way from `p` to `q` where the cloud has a point of a fence, and not
        as many on both sides of it: shrubs."""
        if self.cloud is None:
            return 0.0
        n = max(1, round(math.dist(p, q) / 2.0))
        at = p + (q - p) * ((np.arange(n) + 0.5) / n)[:, None]
        d = (q - p) / max(math.dist(p, q), 1e-9)
        hits = 0
        for c, k in zip(at, self.cloud.query_ball_point(at, 1.1), strict=True):
            k = np.array(k, np.int64)
            k = k[np.abs(self.cloud_h[k] - top) < 0.45]
            y = (self.cloud.data[k] - c) @ np.array([-d[1], d[0]])
            on = int((np.abs(y) < 0.4).sum())
            hits += on > 0 and on >= min((y >= 0.4).sum(), (y <= -0.4).sum())
        return hits / n

    def ahead(self, i: int, p: np.ndarray, d: np.ndarray, most: float) -> np.ndarray | None:
        """The nearest point of a wall or another fence from `p` on along `d`, with nothing that
        blocks a fence before it."""
        ray = shapely.LineString([p + 0.02 * d, p + most * d])
        hits = [self.walls[k].boundary.intersection(ray)
                for k in self.wall_tree.query(ray, predicate="intersects")]  # fmt: skip
        hits += [self.lines[j].intersection(ray)
                 for j in self.tree.query(ray, predicate="intersects") if j != i]  # fmt: skip
        pts = np.concatenate([np.zeros((0, 2)), *(shapely.get_coordinates(h) for h in hits)])
        if not len(pts):
            return None
        q = pts[int(np.argmin(np.hypot(*(pts - p).T)))]
        return q if self.free(p, q) else None

    def beside(self, i: int, p: np.ndarray, q: np.ndarray) -> bool:
        """Whether another fence runs along most of the way from `p` to `q`."""
        line = shapely.LineString([p, q])
        return any(line.intersection(self.lines[j].buffer(1.2)).length > 0.5 * line.length
                   for j in self.tree.query(line, "dwithin", 1.2) if j != i)  # fmt: skip

    def round_corners(self) -> None:
        """An end goes on, straight or round one corner, to the wall or fence the points of the
        cloud lead to: where shrubs stand along a fence they hide it from `find_fences`."""
        if self.cloud is None:
            return
        for i, end in self.loose():
            f = self.f[i]
            if f.source != "lidar":
                continue
            p, d = f.xz[end], self.way(i, end)
            q = self.ahead(i, p, d, LEG_M)
            best, path = 0.0, None
            if q is not None and self.shown(p, q, f.height) >= LEG_SEEN:
                path = [q]
            for m in np.arange(1.0, LEG_M, 1.0) if path is None else ():
                c = p + m * d
                if self.shown(p, c, f.height) < GAP_SEEN or not self.free(p, c):
                    break
                for side in (np.array([-d[1], d[0]]), np.array([d[1], -d[0]])):
                    q = self.ahead(i, c, side, LEG_M)
                    if q is None or math.dist(c, q) < 2.0:
                        continue
                    seen = 0.0 if self.beside(i, c, q) else self.shown(c, q, f.height)
                    if seen >= LEG_SEEN and seen - 0.01 * m > best:
                        best, path = seen - 0.01 * m, [c, q]
            for q in path or ():
                self.draw_to(i, end, q)
            if path:
                self.index()

    def gaps(self) -> None:
        """Two loose ends that look at each other are one fence with a gap in the points."""
        ends = self.loose()
        if len(ends) < 2:
            return
        p = np.array([self.f[i].xz[e] for i, e in ends])
        pairs = cKDTree(p).query_pairs(GAP_SEEN_M)
        done: set[int] = set()
        for n, a, b in sorted((math.dist(p[a], p[b]), a, b) for a, b in pairs):
            (i, ei), (j, ej) = ends[a], ends[b]
            if a in done or b in done or i == j or n < 0.05:
                continue
            w, f, g = (p[b] - p[a]) / n, self.f[i], self.f[j]
            if min(float(self.way(i, ei) @ w), -float(self.way(j, ej) @ w)) < 0.86 or abs(
                f.height - g.height
            ) > 0.5 or not self.free(p[a], p[b]):  # fmt: skip
                continue
            if n < GAP_M or self.shown(p[a], p[b], max(f.height, g.height)) >= GAP_SEEN:
                self.draw_to(i, ei, p[b])
                done |= {a, b}
        self.index()

    def straight_on(self) -> None:
        """Ends go on to the wall or fence just ahead of them."""
        for i, end in self.loose():
            p, d = self.f[i].xz[end], self.way(i, end)
            q = self.ahead(i, p, d, AHEAD_M)
            if q is not None:
                self.draw_to(i, end, q)
        self.index()

    def corners(self) -> None:
        """Two loose ends that run towards one corner meet there."""
        ends = self.loose()
        done: set[tuple[int, int]] = set()
        for a, (i, ei) in enumerate(ends):
            for j, ej in ends[a + 1 :]:
                if i == j or (i, ei) in done or (j, ej) in done:
                    continue
                p, q = self.f[i].xz[ei], self.f[j].xz[ej]
                if float(np.hypot(*(p - q))) > GAP_M:
                    continue
                u, v = self.way(i, ei), self.way(j, ej)
                det = u[0] * v[1] - u[1] * v[0]
                w = q - p
                if abs(det) < 0.5:
                    if float(u @ v) < -0.95 and abs(u[0] * w[1] - u[1] * w[0]) < 0.8 and (
                        float(w @ u) > 0.0 and self.free(p, q)
                    ):  # one fence with a gap
                        self.draw_to(i, ei, q)
                        done |= {(i, ei), (j, ej)}
                    continue
                s = (w[0] * v[1] - w[1] * v[0]) / det
                t = (w[0] * u[1] - w[1] * u[0]) / det
                if min(s, t) > -1.0 and s + t < 2.0 * AHEAD_M and max(s, t) < GAP_M:
                    c = p + s * u
                    if self.free(p, c) and self.free(q, c):
                        self.draw_to(i, ei, c)
                        self.draw_to(j, ej, c)
                        done |= {(i, ei), (j, ej)}
        self.index()

    def backs(self) -> None:
        """The fence behind a row of yards: through the ends of the fences between them."""
        ends = self.loose()
        if len(ends) < 2:
            return
        p = np.array([self.f[i].xz[e] for i, e in ends])
        d = np.array([self.way(i, e) for i, e in ends])
        links = []
        for a, b in cKDTree(p).query_pairs(YARD_MOST_M):
            w = p[b] - p[a]
            n = float(np.hypot(*w))
            if ends[a][0] == ends[b][0] or n < 2.5 or float(d[a] @ d[b]) < 0.85:
                continue
            if abs(float(w @ d[a])) < 0.5 * n and abs(float(w @ d[b])) < 0.5 * n:
                links.append((n, a, b))
        side: set[tuple[int, bool]] = set()  # one neighbour on each side
        mate: dict[int, list[int]] = {}
        for _, a, b in sorted(links):
            right = float((p[b] - p[a]) @ np.array([-d[a][1], d[a][0]])) > 0.0
            if (a, right) in side or (b, not right) in side:
                continue
            side |= {(a, right), (b, not right)}
            mate.setdefault(a, []).append(b)
            mate.setdefault(b, []).append(a)
        seen: set[int] = set()
        for first in [k for k in mate if len(mate[k]) == 1] + list(mate):
            row = []
            k = first
            while k is not None and k not in seen:
                seen.add(k)
                row.append(k)
                k = next((m for m in mate[k] if m not in seen), None)
            if len(row) > 1:
                self._back(row, ends, p, d)
        self.index()

    def _back(self, row, ends, p, d) -> None:
        """One straight back fence where the ends lie on a line, else from end to end."""
        q = p[row]
        c = q.mean(axis=0)
        u = np.linalg.svd(q - c)[2][0]
        out = d[row].mean(axis=0)
        off = (q - c) - ((q - c) @ u)[:, None] * u
        if float(np.hypot(*off.T).max()) < 2.0:  # as far out as the farthest of them
            c = c + off[int(np.argmax(off @ out))]
            t = np.array([_meet(p[k], d[k], c, u) for k in row])
            if np.all(np.abs(t) < 5.0):
                q = p[row] + t[:, None] * d[row]
        near = self.f[ends[row[0]][0]]
        for a in range(len(row)):
            i, e = ends[row[a]]
            if a and self.free(q[a - 1], q[a]):
                self.f.append(Fence(np.array([q[a - 1], q[a]]), near.kind,
                                    min(near.height, self.f[i].height), "yard"))  # fmt: skip
        for a, k in enumerate(row):
            if float(np.hypot(*(q[a] - p[k]))) > 0.05 and self.free(p[k], q[a]):
                self.draw_to(*ends[k], q[a])

    def gates(self) -> None:
        """A fence beside a house ends at a gate or panel to its wall, on both sides."""
        more = []
        for i, end in self.loose():
            f = self.f[i]
            p = shapely.Point(f.xz[end])
            for k in self.wall_tree.query(p, predicate="dwithin", distance=GATE_M):
                q = shapely.get_coordinates(shapely.shortest_line(p, self.walls[k]))[1]
                if self.free(f.xz[end], q):
                    more.append(Fence(np.array([f.xz[end], q]), f.kind, f.height, "yard"))
        self.f += more
        self.index()

    def untangle(self) -> None:
        """Two fences that run through each other at a flat angle: the shorter end past the
        crossing goes."""
        for _ in range(3 if len(self.f) > 1 else 0):
            pairs = self.tree.query(self.lines, predicate="crosses").T
            cut: set[int] = set()
            for i, j in pairs[pairs[:, 0] < pairs[:, 1]]:
                if i in cut or j in cut:
                    continue
                at = shapely.get_parts(self.lines[i].intersection(self.lines[j]))[0]
                at = at.representative_point()
                way = []
                for ln in (self.lines[i], self.lines[j]):
                    t = ln.project(at)
                    q = shapely.get_coordinates(ln.interpolate([max(t - 1.0, 0.0), t + 1.0]))
                    way.append((q[1] - q[0]) / max(math.dist(q[0], q[1]), 1e-9))
                if abs(float(way[0] @ way[1])) < math.cos(math.radians(CROSS_DEG)):
                    continue
                past, k, first = min(
                    (d, k, first) for k in (int(i), int(j)) for t in [self.lines[k].project(at)]
                    for d, first in ((t, True), (self.lines[k].length - t, False)))  # fmt: skip
                if self.f[k].source == "osm" or not 0.05 < past < OVERRUN_M:
                    continue
                n = self.lines[k].length
                part = substring(self.lines[k], *((past, n) if first else (0.0, n - past)))
                self.f[k].xz = shapely.get_coordinates(part)
                cut |= {int(i), int(j)}
            if not cut:
                return
            self.index()

    def fronts(self) -> None:
        """Without the pieces these steps have put before a house."""
        self.f = _off_fronts(self.f, self.front)
        self.index()

    def drop(self) -> None:
        """Without the short pieces that still lead nowhere. A row of shrubs stands alone rightly,
        but by a house: elsewhere it is brush, a rock wall or a machine."""
        self.f = [f for i, f in enumerate(self.f) if f.kind in YARD_KINDS or f.source != "lidar"
                  or f.length >= ALONE_M
                  or len(self.tree.query(self.lines[i], "dwithin", 1.0)) > 1
                  or f.kind == "hedge" and len(self.wall_tree.query(
                      self.lines[i], "dwithin", HEDGE_HOUSE_M))]  # fmt: skip
        self.index()
        for _ in range(3):
            n: dict[int, list[int]] = {}
            for i, end in self.loose():
                n.setdefault(i, []).append(end)
            gone = set()
            for i, ends in n.items():
                least = 6.0
                if len(ends) == 2:
                    cut = shapely.dwithin(self.block, shapely.points(self.f[i].xz[ends]), 0.5)
                    least = ALONE_CUT_M if cut.any() else ALONE_M
                    if self.f[i].source == "rule":
                        least = max(least, GUESSED_ALONE_M)
                    if len(self.tree.query(self.lines[i], "dwithin", TOUCH_M)) > 1:
                        least = STRAY_M  # others end at it
                if self.f[i].source != "osm" and self.lines[i].length < least:
                    gone.add(i)
            if not gone:
                return
            self.f = [f for i, f in enumerate(self.f) if i not in gone]
            self.index()


def _meet(p, d, c, u) -> float:
    """How far along `d` from `p` the line through `c` along `u` lies."""
    det = d[0] * u[1] - d[1] * u[0]
    w = c - p
    return float((w[0] * u[1] - w[1] * u[0]) / det) if abs(det) > 0.3 else math.inf


def undrawn_outlines(outlines: Sequence, buildings: Sequence) -> shapely.Geometry:
    """The building outlines on which no building was put (too far off, on a road, no room)."""
    parts = np.array([p for p in outlines if p is not None and not p.is_empty], object)
    if not len(parts):
        return shapely.Polygon()
    built = shapely.union_all([b.polygon for b in buildings]) if len(buildings) else None
    if built is None:
        return shapely.union_all(parts)
    area = shapely.area(parts)
    shapely.prepare(built)
    bare = shapely.area(shapely.intersection(parts, built)) < 0.3 * area
    return shapely.union_all(parts[bare]) if bare.any() else shapely.Polygon()


def _orphan_yards(site: FenceSite) -> shapely.Geometry | None:
    """The ground round the outlines without a building, away from those with one: a yard's
    fence there would stand beside nothing."""
    if site.undrawn is None or site.undrawn.is_empty:
        return None
    built = site.solid.difference(site.undrawn.buffer(0.5))
    return site.undrawn.buffer(YARD_M).difference(built.buffer(YARD_M))


def finish_yards(
    fences: list[Fence], block: shapely.Geometry, site: FenceSite,
    low: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[Fence]:  # fmt: skip
    """The fences of the cloud drawn on to the walls and fences they belong to, the back fence
    of a row of yards and the gate beside a house added (source "yard"), and the short pieces
    that then still touch nothing left out. Nothing is drawn across `block`. `low`: the cloud."""
    y = _Yards(fences, block, site, low)
    steps = (y.gaps, y.follow, y.gaps, y.straight_on, y.corners, y.backs, y.round_corners,
             y.gates, y.backs, y.straight_on, y.gates, y.untangle, y.fronts, y.drop)  # fmt: skip
    for step in steps:
        step()
    return y.f


def plan_fences(
    site: FenceSite, low: tuple[np.ndarray, np.ndarray] | None = None,
    osm: Sequence[tuple[np.ndarray, dict[str, str]]] = (), reach_m: float = 40.0,
) -> tuple[list[Fence], dict[str, float]]:  # fmt: skip
    """All fences beside the roads, clipped, and metres by source (module notes)."""
    parts = [site.hard.buffer(CLEAR_M)]
    if site.drives is not None and not site.drives.is_empty:
        parts.append(site.drives.buffer(CLEAR_M))
    if site.solid is not None and not site.solid.is_empty:
        parts.append(site.solid.buffer(0.05))
    if site.views is not None and not site.views.is_empty:
        parts.append(site.views.buffer(SIGN_VIEW_HALF_M))
    orphans = _orphan_yards(site)
    if orphans is not None:
        parts.append(orphans)
    away = shapely.union_all(parts)
    if site.drawn is not None and not site.drawn.is_empty:
        away = away.union(site.drawn.buffer(1.5))
    drawn_osm = osm_fences(osm, site)
    fences: list[Fence] = []
    if low is not None:
        tagged = [(shapely.LineString(xz).buffer(1.6), osm_kind(t)) for xz, t in osm
                  if len(xz) > 1 and osm_kind(t)]  # fmt: skip
        for f in measured_fences(*low, site):
            line = shapely.LineString(f.xz)
            kind = next((k for g, k in tagged if g.intersection(line).length > 0.6 * line.length),
                        None) or material_of(f, site)  # fmt: skip
            if kind is None:
                continue
            fences.append(Fence(_straight(f.xz), kind, float(np.clip(f.top, 0.9, 3.0)), "lidar"))
    fences = _drop_strays(_off_fronts(_cut(fences, away), site.fronts), site.house_m)

    def add(more: list[Fence], gap: float) -> None:
        nonlocal fences
        if more and fences:
            have = shapely.union_all([shapely.LineString(f.xz) for f in fences]).buffer(gap)
            more = _cut(more, have)
        fences += more

    add(_cut(drawn_osm, away), 1.6)
    seen = site.dense if site.dense is not None and low is not None else (
        lambda p: np.zeros(len(p), bool))  # fmt: skip
    rules = rule_fences(site, seen)
    if rules:
        corners = shapely.union_all(shapely.points(site.junctions)).buffer(SIGHT_M) if len(
            site.junctions) else shapely.Polygon()  # fmt: skip
        add(_cut(rules, away.union(corners)), 6.0)
    if len(site.road_xz):
        roads = cKDTree(site.road_xz)
        fences = [f for f in fences if roads.query(f.xz)[0].min() < reach_m]
    _join_corners(fences, away)
    block = [site.hard.buffer(CLEAR_M - 0.1)]
    if site.drives is not None and not site.drives.is_empty:
        block.append(site.drives.buffer(CLEAR_M - 0.1))
    if site.views is not None and not site.views.is_empty:
        block.append(site.views.buffer(SIGN_VIEW_HALF_M - 0.1))
    if orphans is not None:
        block.append(orphans.buffer(-0.1))
    fences = finish_yards(fences, shapely.union_all(block), site, low)
    metres: dict[str, float] = {}
    for f in fences:
        for key in (f.source, f.kind):
            metres[key] = metres.get(key, 0.0) + f.length
    return fences, {k: round(v) for k, v in sorted(metres.items())}
