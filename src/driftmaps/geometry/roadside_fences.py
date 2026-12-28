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

from driftmaps.geometry.fence_lidar import FenceLine, FenceScan, find_fences

__all__ = [
    "EdgeDistance",
    "Fence",
    "FenceSite",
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
STRAY_M = 10.0  # a fence this short does not stand alone
WHITE_BY = (10.0, 22.0)  # `whiteness` of a painted fence: country, town
RAIL_M = 3.0  # guide rails stand this near the pavement
SIGHT_M = 12.0  # rule-made fences keep off corners by this much
SIGN_VIEW_HALF_M = 0.6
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
    red, nir = v[:, 0], v[:, 3]
    ndvi = (nir - red) / np.maximum(nir + red, 1.0)
    return bool(np.isfinite(ndvi).any() and np.nanmedian(ndvi) < PAVED_NDVI)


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
    land, house = site.land_near(line), site.house_m(line)
    thick, low = f.spread > 0.3 and f.top > 1.2, f.top < LOW_M

    def white() -> bool:
        return f.length > 11.0 and site.photo is not None and \
            whiteness(f.xz, site.photo) >= WHITE_BY[town]  # fmt: skip

    if town:
        if _cars_on_a_driveway(f, site):
            return None
        if low and (_kink_deg(f.xz) > 35.0 or house < 1.2):
            return None
        if thick:
            return "hedge"
        if not low and house > 12.0 and (f.length < 14.0 or _kink_deg(f.xz) > 12.0):
            return None  # brush, a sign or a machine: lot fences stand by houses or run on
        if not low and (f.per_m >= PICKET_PER_M or house > 25.0):
            return "link" if land & {"school"} and house > 12.0 else "wood"
        if low and white():
            return "board"
        if house > 18.0 and land & {"school", "mown", "wild"}:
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
            if land & {"school", "mown"}:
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
    fences = _drop_strays(_cut(fences, away), site.house_m)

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
    metres: dict[str, float] = {}
    for f in fences:
        for key in (f.source, f.kind):
            metres[key] = metres.get(key, 0.0) + f.length
    return fences, {k: round(v) for k, v in sorted(metres.items())}
