"""Plazas as a driver uses them: where a car can go, how it gets in, and what is painted and
standing there. Planning only (shapely and numpy); `geometry.places` drapes and builds it.

- **Lanes** (`plaza_lanes`): the mapped aisles, drive-throughs and private driveways of
  parking lots (`service=parking_aisle|drive-through|driveway`, `access=private` service
  roads). The street network builds the other service roads itself; these are paved with the
  lots. A house's driveway is no plaza lane: a driveway counts only when it leads to a lot or
  another lane.
- **Zone** (`drive_zone`): the lots, the lanes and the ground between them, where it joins the
  streets' corridor. The hidden walls go round it, so nothing invisible stands in an entrance
  or between two lots of a plaza. In free roam every plaza of the square, on an A to B map
  those within reach of the physical ground.
- **Entrances** (`entrances`): where a lane meets a built street. The curb and the sidewalk
  drop across it (`mouths`, `network.build_driveways`), and a car leaving finds a stop bar.
- **Level** (`Level`): plaza surfaces lie `lift` over the terrain, and come down to it over
  `FEATHER_M` where they meet a street, so there is no edge to drive over.
- **Marks** (`lane_marks`, `crossing_bars`, `stop_marks`): arrows on one-way lanes, crosswalk
  bars on mapped crossings, stop bars at mapped stop signs and at the exits.
- **Accessible stalls** (`accessible_stalls`): the mapped ones, else as many as the Integrated
  Accessibility Standards ask for (O. Reg. 191/11 s. 80.36: 1 up to 12 stalls, 4 % up to 100,
  1 + 3 % up to 200, 2 + 2 % up to 1000) in the stalls nearest the stores' doors.
- **Signs** (`pylons`, `price_signs`): a pylon at the main entrance of a plaza with
  `PYLON_SHOPS` shops or more, its name and shops in plain text; a price sign with plain
  numbers at a gas station.
- **Drive-throughs** (`drive_through`): the pick-up window where the mapped lane runs beside
  its building, the menu board and the clearance bar before it.

Sizes are ASSUMED (Ontario plaza practice, checked on aerial photos) where no source is given.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.ops import nearest_points, substring

__all__ = [
    "Entrance",
    "Lane",
    "Level",
    "PlazaPlan",
    "Store",
    "accessible_need",
    "accessible_stalls",
    "bare_sides",
    "crossing_bars",
    "drive_through",
    "drive_zone",
    "ease_ground",
    "entrances",
    "joined_drive_throughs",
    "lane_arrows",
    "plaza_lanes",
    "price_signs",
    "pylons",
    "stop_marks",
]

LANE_W = {"aisle": 6.6, "drive_through": 3.6, "driveway": 7.0}
ONE_WAY_W = 4.5
JOIN_M = 1.5  # a driveway this close to a lot or lane belongs to it
ZONE_LANE_M = 5.0  # the zone reaches this far beside a lane ...
ZONE_CLOSE_M = 9.0  # ... and over gaps twice this wide between a plaza's parts
FEATHER_M = 3.0
EDGE_LIFT_M = 0.008  # over the street's edge: no step
BAR_W_M = 0.45  # a stop bar
BAR_BACK_M = 0.8  # behind the sidewalk
CROSS_BAR_M = (0.45, 0.55)  # crosswalk bars: wide, the gap between them
CROSS_HALF_M = 1.3
ARROW_EVERY_M = 22.0
STOP_NEAR_M = 14.0  # an exit with a mapped stop sign this close needs no bar of its own
PYLON_SHOPS = 4
PYLON_PANELS = 8
PYLON_BESIDE_M = 3.2  # from the entrance's edge
PYLON_BACK_M = 2.5  # behind the sidewalk
BARE_GREEN = 0.42  # planted share of the strips beside a plaza's own road, at most
BARE_END_M = 10.0
RAMP_GRADE = 0.10  # the ground behind an entrance rises or falls no faster ...
RAMP_M = 18.0  # ... as far as this from the sidewalk
WINDOW_REACH_M = 6.0  # a drive-through lane runs this close to its building at the window
MENU_BEFORE_M = 24.0  # the menu board, along the lane before the window
BAR_BEFORE_M = 10.0  # the clearance bar, before the menu board


def _u01(*keys: object) -> float:
    h = hashlib.blake2b("|".join(map(str, ("plaza", *keys))).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0**64


def _unit(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, float) / max(float(np.linalg.norm(v)), 1e-9)


def _lines(g: shapely.Geometry) -> list[shapely.LineString]:
    return [p for p in shapely.get_parts(g) if p.geom_type == "LineString" and p.length > 1e-6]


# --------------------------------------------------------------------------------------------
# Lanes, the zone, entrances
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Lane:
    """One mapped lane of a parking lot, in its driving direction when `oneway`."""

    id: int
    kind: str  # "aisle", "drive_through" or "driveway"
    xz: np.ndarray
    oneway: bool = False
    tags: Mapping[str, str] = field(default_factory=dict)

    @property
    def width(self) -> float:
        if self.kind == "drive_through":
            return LANE_W["drive_through"]
        return ONE_WAY_W if self.oneway else LANE_W[self.kind]

    @property
    def line(self) -> shapely.LineString:
        return shapely.LineString(self.xz)

    def area(self) -> shapely.Geometry:
        return shapely.buffer(self.line, self.width / 2, cap_style="round", quad_segs=4)


def _lane_kind(tags: Mapping[str, str]) -> str | None:
    if tags.get("highway") != "service" or tags.get("area") == "yes":
        return None
    svc = tags.get("service", "")
    if svc == "parking_aisle":
        return "aisle"
    if svc == "drive-through":
        return "drive_through"
    if svc == "driveway" or (svc not in ("emergency_access", "parking")
                             and tags.get("access") in ("private", "no")):
        return "driveway"
    return None


def plaza_lanes(
    ways: Iterable[tuple[int, np.ndarray, Mapping[str, str]]], lots: Sequence[shapely.Geometry]
) -> list[Lane]:
    """The lanes among the OSM ways ((id, XZ line, tags)), module notes."""
    got: list[Lane] = []
    drives: list[Lane] = []
    for wid, xz, tags in ways:
        kind = _lane_kind(tags)
        xz = np.asarray(xz, float).reshape(-1, 2)
        if len(xz) >= 2:
            xz = xz[np.concatenate([[True], np.linalg.norm(np.diff(xz, axis=0), axis=1) > 0.01])]
        if kind is None or len(xz) < 2:
            continue
        one = tags.get("oneway", "")
        if one in ("-1", "reverse"):
            xz = xz[::-1]
        oneway = one in ("yes", "1", "true", "-1", "reverse") or (
            kind == "drive_through" and one != "no")  # fmt: skip
        (drives if kind == "driveway" else got).append(Lane(int(wid), kind, xz, oneway, tags))
    known = [*lots, *(ln.line for ln in got)]
    while drives and known:  # a driveway that leads to a lot, maybe over another driveway
        near = shapely.union_all(known).buffer(JOIN_M)
        new = [d for d in drives if near.intersects(d.line)]
        if not new:
            break
        got += new
        drives = [d for d in drives if d not in new]
        known = [d.line for d in new]
    return sorted(got, key=lambda ln: ln.id)


def drive_zone(
    lots: Sequence[shapely.Geometry], lanes: Sequence[Lane], region: shapely.Geometry,
    corridor: shapely.Geometry, gap_m: float = 4.0,
) -> shapely.Geometry:  # fmt: skip
    """The ground of the plazas inside `region` that hangs together with the streets'
    `corridor` (within `gap_m`); empty where nothing does."""
    parts = [g for g in lots if not g.is_empty]
    parts += [shapely.buffer(ln.line, ZONE_LANE_M, quad_segs=2) for ln in lanes]
    if not parts:
        return shapely.Polygon()
    z = shapely.union_all(parts).buffer(ZONE_CLOSE_M, quad_segs=2)
    z = shapely.make_valid(z.buffer(1.0 - ZONE_CLOSE_M, quad_segs=2)).intersection(region)
    grown = corridor.buffer(gap_m, quad_segs=2)
    shapely.prepare(grown)
    keep = []
    for g in shapely.get_parts(z):
        if g.geom_type == "Polygon" and g.area > 20.0 and grown.intersects(g):
            keep += [g, g.buffer(gap_m + 0.5, quad_segs=2).intersection(grown)]
    return shapely.union_all(keep) if keep else shapely.Polygon()


@dataclass(frozen=True)
class Entrance:
    """Where a lane meets a built street: `edge` on the street's asphalt, `out` the lane's
    direction away from it, `width` of the opening, `back_m` how far the street's own section
    (curb, boulevard, sidewalk) reaches along the lane, `street` its rank (0: a service road)."""

    lane: int
    edge: np.ndarray
    out: np.ndarray
    width: float
    back_m: float
    # cars leave here (not the start of a one-way lane, nor another way on from one opening)
    exits: bool = True

    def mouth(self) -> shapely.Geometry:
        """The part of the street's section that drops for the lane."""
        a, b = self.edge - self.out * 0.5, self.edge + self.out * (self.back_m + 0.5)
        return shapely.buffer(shapely.LineString([a, b]), self.width / 2, cap_style="flat")


def entrances(
    lanes: Sequence[Lane], asphalt: shapely.Geometry, section: shapely.Geometry
) -> list[Entrance]:
    """The entrances of `lanes` from the streets: `asphalt` their carriageways, `section` all
    that is built of them (with curbs, boulevards and sidewalks)."""
    out: list[Entrance] = []
    if asphalt.is_empty:
        return out
    street = asphalt.buffer(0.05)
    whole = shapely.union(section, street).buffer(0.05)
    shapely.prepare(street)
    for ln in lanes:
        line = ln.line
        if not street.intersects(line):
            # A lane mapped to the edge of the street, not to its middle: straight on to it.
            grown = []
            for end, prev in ((0, 1), (-1, -2)):
                d = _unit(ln.xz[end] - ln.xz[prev])
                ray = shapely.LineString([ln.xz[end], ln.xz[end] + d * 6.0])
                if street.intersects(ray):
                    grown.append((end, ray.coords[-1]))
            if not grown:
                continue
            xz = ln.xz
            for end, p in grown:
                xz = np.vstack([p, xz]) if end == 0 else np.vstack([xz, p])
            line = shapely.LineString(xz)
        for part in _lines(line.difference(street)):
            for flip in (False, True):
                p = np.asarray(part.coords)[::-1] if flip else np.asarray(part.coords)
                if street.distance(shapely.Point(p[0])) > 0.05 or part.length < 3.0:
                    continue
                way = shapely.LineString(p)
                beyond = _lines(way.difference(whole))
                back = way.project(shapely.Point(beyond[0].coords[0])) if beyond else way.length
                if back > 15.0:  # along the street, not away from it
                    continue
                to = np.asarray(way.interpolate(max(back, min(4.0, way.length))).coords[0])
                direction = _unit(to - p[0])
                near = [e for e in out if np.linalg.norm(e.edge - p[0]) < 3.0]
                if any(e.out @ direction > 0.6 for e in near):
                    continue
                w = max(ln.width, 7.0) if not ln.oneway else ln.width + 0.6
                out.append(Entrance(ln.id, p[0], direction, float(w), float(back),
                                    not near and not (ln.oneway and not flip)))  # fmt: skip
    return out


class Level:
    """How far the plaza surfaces and their paint come down from `lift` over the terrain near
    the edge of the streets' `section`: to `EDGE_LIFT_M` over it on the edge itself."""

    def __init__(self, section: shapely.Geometry, lift: float,
                 feather_m: float = FEATHER_M) -> None:  # fmt: skip
        self.feather, self.most = feather_m, max(lift - EDGE_LIFT_M, 0.0)
        self.edge = shapely.boundary(section)
        self.strip = shapely.buffer(self.edge, feather_m, quad_segs=2)
        shapely.prepare(self.edge)
        shapely.prepare(self.strip)

    def __call__(self, xz: np.ndarray) -> np.ndarray:
        out = np.zeros(len(xz))
        pts = shapely.points(np.asarray(xz, float))
        near = np.flatnonzero(shapely.dwithin(self.edge, pts, self.feather))
        if len(near):
            t = shapely.distance(self.edge, pts[near]) / self.feather
            out[near] = self.most * (1.0 - t * t * (3.0 - 2.0 * t))
        return out


# --------------------------------------------------------------------------------------------
# Paint
# --------------------------------------------------------------------------------------------


def _arrow(at: np.ndarray, d: np.ndarray, length: float = 3.0) -> shapely.Polygon:
    """A straight pavement arrow with its middle at `at`."""
    n = np.array([-d[1], d[0]])
    a = -0.5 * length
    pts = [(a, 0.08), (0.5 * length - 1.1, 0.08), (0.5 * length - 1.1, 0.35), (0.5 * length, 0.0),
           (0.5 * length - 1.1, -0.35), (0.5 * length - 1.1, -0.08), (a, -0.08)]  # fmt: skip
    return shapely.Polygon([at + d * u + n * v for u, v in pts])


def lane_arrows(lane: Lane) -> list[shapely.Polygon]:
    """Arrows along a lane mapped as one-way, the first soon after its start."""
    line = lane.line
    if not lane.oneway or "oneway" not in lane.tags or line.length < 12.0:
        return []
    k = max(1, round((line.length - 8.0) / ARROW_EVERY_M))
    out = []
    for i in range(k):
        s = 6.0 + (line.length - 12.0) * (i / max(k - 1, 1) if k > 1 else 0.3)
        a, b = (np.asarray(line.interpolate(s + e).coords[0]) for e in (-1.4, 1.4))
        c = np.asarray(line.interpolate(s).coords[0])
        if np.linalg.norm(b - a) > 2.6:  # not in a bend
            out.append(_arrow(c, _unit(b - a)))
    return out


def crossing_bars(path: np.ndarray) -> list[shapely.Polygon]:
    """The bars of a crosswalk along the walking line `path`: each lies along the traffic."""
    line = shapely.LineString(path)
    wide, gap = CROSS_BAR_M
    n = int((line.length - 0.4 + gap) // (wide + gap))
    if n < 3:
        return []
    s0 = 0.5 * (line.length - n * (wide + gap) + gap)
    out = []
    for i in range(n):
        s = s0 + i * (wide + gap)
        a, b = (np.asarray(line.interpolate(x).coords[0]) for x in (s, s + wide))
        d = _unit(b - a)
        m = np.array([-d[1], d[0]]) * CROSS_HALF_M
        out.append(shapely.Polygon([a - m, b - m, b + m, a + m]))
    return out


@dataclass(frozen=True)
class StopMark:
    """A stop line across the lane's half that leaves, and where its sign goes (None: none)."""

    bar: shapely.Polygon
    sign: np.ndarray | None
    facing: np.ndarray  # towards the drivers that stop


def _half_bar(at: np.ndarray, going: np.ndarray, half: float, both: bool) -> shapely.Polygon:
    """A stop bar at `at` on the lane's middle, for traffic `going`, right of the middle."""
    right = np.array([-going[1], going[0]])  # XZ with Z south: right of (x, z) is (-z, x)
    a = at + right * (-(half - 0.3) if both else 0.15)
    b = at + right * (half - 0.3)
    t = going * (0.5 * BAR_W_M)
    return shapely.Polygon([a - t, b - t, b + t, a + t])


def stop_marks(
    lanes: Sequence[Lane], stops: Sequence[tuple[np.ndarray, Mapping[str, str]]],
    doors: Sequence[Entrance],
) -> list[StopMark]:  # fmt: skip
    """Stop bars and signs at the mapped stop signs on the lanes, and a bar (no sign: the map
    has none) at every other exit to a street."""
    out: list[StopMark] = []
    by_id = {ln.id: ln for ln in lanes}
    used: list[np.ndarray] = []
    for p, tags in stops:
        p = np.asarray(p, float)
        pt = shapely.Point(p)
        near = [(ln.line.distance(pt), ln) for ln in lanes]
        near = [x for x in near if x[0] < 1.5]
        if not near:
            continue
        _, ln = min(near, key=lambda x: (round(x[0], 2), x[1].id))
        line = ln.line
        s = line.project(pt)
        way = tags.get("direction") or tags.get("traffic_sign:direction") or ""
        fwd = way == "forward" if way in ("forward", "backward") else s >= 0.5 * line.length
        fwd = fwd or ln.oneway
        a, b = (np.asarray(line.interpolate(min(max(s + e, 0.0), line.length)).coords[0])
                for e in (-1.5, 1.5))  # fmt: skip
        going = _unit(b - a) * (1.0 if fwd else -1.0)
        at = np.asarray(line.interpolate(s).coords[0])
        if min(s, line.length - s) < 1.0:  # mapped on the junction itself: back from it
            at = at - going * 4.0
        right = np.array([-going[1], going[0]])
        half = 0.5 * ln.width
        out.append(StopMark(_half_bar(at, going, half, ln.oneway),
                            at + right * (half + 0.7), -going))  # fmt: skip
        used.append(at)
    for e in doors:
        if not e.exits or any(np.linalg.norm(u - e.edge) < STOP_NEAR_M for u in used):
            continue
        ln = by_id[e.lane]
        at = e.edge + e.out * (e.back_m + BAR_BACK_M)
        out.append(StopMark(_half_bar(at, -e.out, 0.5 * ln.width, ln.oneway), None, e.out))
    return out


# --------------------------------------------------------------------------------------------
# Accessible stalls
# --------------------------------------------------------------------------------------------


def accessible_need(stalls: int) -> int:
    """How many accessible stalls a lot of `stalls` must have (O. Reg. 191/11 s. 80.36)."""
    if stalls <= 0:
        return 0
    if stalls <= 12:
        return 1
    if stalls <= 100:
        return math.ceil(0.04 * stalls)
    if stalls <= 200:
        return 1 + math.ceil(0.03 * stalls)
    return 2 + math.ceil(0.02 * min(stalls, 1000))


def accessible_stalls(
    stalls: Sequence[shapely.Polygon], mapped: Sequence[np.ndarray], fronts: Sequence[np.ndarray],
    lots: Sequence[tuple[int, int]] = (),
) -> list[int]:  # fmt: skip
    """Indices of the accessible stalls: those under a mapped point, else per lot (its part
    of `stalls`) the law's number in the stalls nearest the stores' `fronts` (within 60 m)."""
    if not len(stalls):
        return []
    mid = np.array([np.asarray(s.exterior.coords)[:4].mean(axis=0) for s in stalls])
    out: set[int] = set()
    for p in mapped:
        d = np.linalg.norm(mid - np.asarray(p, float), axis=1)
        for k in np.argsort(d)[:4]:
            if d[k] < 4.5 and int(k) not in out:
                out.add(int(k))
                break
    if not len(fronts):
        return sorted(out)
    f = np.asarray(fronts, float).reshape(-1, 2)
    for a, b in lots or [(0, len(stalls))]:
        if b - a < 8 or any(a <= k < b for k in out):
            continue
        d = np.linalg.norm(mid[a:b, None] - f[None], axis=2).min(axis=1)
        order = [int(k) for k in np.argsort(d, kind="stable") if d[k] < 60.0]
        out.update(a + k for k in order[: accessible_need(b - a)])
    return sorted(out)


# --------------------------------------------------------------------------------------------
# Signs
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Pylon:
    """A plaza's sign: `along` the street (its faces look up and down it), panels top down."""

    xz: np.ndarray
    along: np.ndarray
    title: str
    names: tuple[str, ...]
    size: tuple[float, float] = (2.6, 7.0)  # wide, high


def _beside(
    doors: Sequence[Entrance], clear: Callable[[shapely.Geometry], bool], size_m: float,
    beside: float = PYLON_BESIDE_M, back: float = PYLON_BACK_M,
) -> tuple[np.ndarray, Entrance] | None:  # fmt: skip
    """A clear place for a sign next to the first door that has one, behind the sidewalk."""
    for e in doors:
        side = np.array([-e.out[1], e.out[0]])
        for more in (0.0, 1.5, 3.0, 5.0, 8.0):
            for s in (-1.0, 1.0):
                for deep in (0.0, 1.5, 3.0):
                    p = (e.edge + e.out * (e.back_m + back + deep)
                         + side * s * (0.5 * e.width + beside + more))  # fmt: skip
                    if clear(shapely.Point(p).buffer(size_m)):
                        return p, e
    return None


def pylons(
    grounds: Sequence[tuple[shapely.Geometry, str]], doors: Sequence[tuple[Entrance, int]],
    shops: Sequence[tuple[np.ndarray, str, float]], clear: Callable[[shapely.Geometry], bool],
) -> list[Pylon]:  # fmt: skip
    """One pylon per plaza (`grounds`: its outline and name, "" when it has none) with at
    least `PYLON_SHOPS` named shops ((XZ, name, floor area m2) in `shops`), at its entrance
    from the most important street (`doors`: each with its street's rank)."""
    out = []
    for g, title in grounds:
        area = g.buffer(3.0)
        shapely.prepare(area)
        size: dict[str, float] = {}
        for p, name, m2 in shops:
            if name and area.contains(shapely.Point(p)):
                size[name] = max(size.get(name, 0.0), m2)
        if len(size) < PYLON_SHOPS:
            continue
        near = [(rank, e) for e, rank in doors
                if area.distance(shapely.Point(e.edge + e.out * e.back_m)) < 15.0]  # fmt: skip
        near.sort(key=lambda x: (-x[0], -x[1].width, float(x[1].edge[0]), float(x[1].edge[1])))
        got = _beside([e for _, e in near], clear, 1.7)
        if got is None:
            continue
        p, e = got
        names = sorted(size, key=lambda n: (-size[n], n))[:PYLON_PANELS]
        tall = 3.2 + 0.62 * math.ceil(len(names) / 2 if len(names) > 5 else len(names))
        out.append(Pylon(p, np.array([-e.out[1], e.out[0]]), title, tuple(names),
                         (3.0 if len(names) > 5 else 2.4, float(np.clip(tall, 5.0, 7.5)))))
    return out


def price_signs(
    stations: Sequence[tuple[np.ndarray, str, bool]], doors: Sequence[tuple[Entrance, int]],
    clear: Callable[[shapely.Geometry], bool], reach_m: float = 60.0,
) -> list[Pylon]:  # fmt: skip
    """A price sign for each gas station ((XZ, name, sells diesel)) at its entrance."""
    out = []
    for p, name, diesel in stations:
        near = [(e, r) for e, r in doors if np.linalg.norm(e.edge - p) < reach_m]
        near.sort(key=lambda x: (-x[1], float(np.linalg.norm(x[0].edge - p))))
        got = _beside([e for e, _ in near], clear, 1.2)
        if got is None:
            continue
        at, e = got
        base = 149.9 + round(14 * _u01("fuel", round(p[0]), round(p[1])))
        rows = (f"#{base:.1f}", *((f"#{base + 9:.1f}",) if diesel else ()))
        out.append(Pylon(at, np.array([-e.out[1], e.out[0]]), name, rows, (2.0, 5.2)))
    return out


# --------------------------------------------------------------------------------------------
# Drive-throughs
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DriveThrough:
    """Along one lane: each (XZ on the lane's middle, unit driving direction); `window`: (XZ
    on the wall, unit normal out of it)."""

    window: tuple[np.ndarray, np.ndarray]
    menu: tuple[np.ndarray, np.ndarray] | None
    bar: tuple[np.ndarray, np.ndarray] | None
    side: float  # -1: the building is on the left of the lane, the driver's side (+1: right)
    width: float


def joined_drive_throughs(lanes: Sequence[Lane]) -> list[Lane]:
    """The drive-through lanes, those mapped in pieces (a covered part) put end to end."""
    todo = [ln for ln in lanes if ln.kind == "drive_through"]
    done = []
    while todo:
        cur = todo.pop(0)
        again = True
        while again:
            again = False
            for o in todo:
                if np.linalg.norm(cur.xz[-1] - o.xz[0]) < 0.6:
                    xz = np.vstack([cur.xz, o.xz[1:]])
                elif np.linalg.norm(o.xz[-1] - cur.xz[0]) < 0.6:
                    xz = np.vstack([o.xz, cur.xz[1:]])
                else:
                    continue
                cur, again = Lane(cur.id, cur.kind, xz, cur.oneway, cur.tags), True
                todo.remove(o)
                break
        done.append(cur)
    return done


def drive_through(lane: Lane, buildings: Sequence[shapely.Geometry]) -> DriveThrough | None:
    """The window, menu board and clearance bar of a drive-through lane; None where it passes
    no building on the driver's side (the left). A lane mapped without a direction is taken
    the way round that has the building there. The window is late on the stretch beside it."""
    if lane.line.length < 12.0 or not len(buildings):
        return None
    found = _window(lane.line, buildings)
    line = lane.line
    if found is None and lane.tags.get("oneway", "no") == "no":
        line = shapely.reverse(lane.line)
        found = _window(line, buildings)
    if found is None:
        return None
    s0, wall, normal = found

    def spot(x: float) -> tuple[np.ndarray, np.ndarray] | None:
        if not 2.0 <= x <= line.length - 2.0:
            return None
        a, e = (np.asarray(line.interpolate(x + o).coords[0]) for o in (-1.0, 1.0))
        return np.asarray(line.interpolate(x).coords[0]), _unit(e - a)

    menu_s = s0 - MENU_BEFORE_M
    menu = spot(menu_s)
    return DriveThrough((wall, normal), menu, spot(menu_s - BAR_BEFORE_M) if menu else None, -1.0,
                        lane.width)  # fmt: skip


def _window(line: shapely.LineString, buildings: Sequence[shapely.Geometry]):
    """(metres along the lane, point on the wall, the wall's way out) of the pick-up window."""
    best = None
    for b in buildings:
        near = []
        for x in np.arange(1.0, line.length - 1.0, 1.0):
            p = line.interpolate(x)
            d = b.distance(p)
            if not 0.3 < d < WINDOW_REACH_M:  # inside: the lane runs under a roof
                continue
            at = np.asarray(p.coords[0])
            wall = np.asarray(nearest_points(b, p)[0].coords[0])
            a, e = (np.asarray(line.interpolate(x + o).coords[0]) for o in (-1.0, 1.0))
            going = _unit(e - a)
            if (wall - at) @ np.array([going[1], -going[0]]) > 0.8 * d:
                near.append((x, d, wall, _unit(at - wall)))
        if len(near) >= 2 and (best is None or len(near) > len(best)):
            best = near
    if best is None:
        return None
    first, last = best[0][0], best[-1][0]
    late = [n for n in best if n[0] >= first + 0.6 * (last - first)]
    mean = sum(n[0] for n in late) / len(late)
    x, _, wall, out = min(late, key=lambda n: n[1] + 0.02 * abs(n[0] - mean))
    return x, wall, out


@dataclass(frozen=True)
class Store:
    """What a plaza needs to know of a building: its outline, its shops ((XZ, name, tags)),
    points along its storefront."""

    polygon: shapely.Geometry
    shops: tuple[tuple[np.ndarray, str, Mapping[str, str]], ...] = ()
    fronts: tuple[np.ndarray, ...] = ()
    canopy: bool = False

    @classmethod
    def of(cls, b) -> Store:
        """From a `buildings.Building`."""
        from driftmaps.geometry.storefronts import shop_name

        ring = np.asarray(b.ring, float)
        fronts = []
        if b.ground_style == "storefront" and b.ground_edges is not None:
            for a, c, on in zip(ring, np.roll(ring, -1, axis=0), b.ground_edges, strict=True):
                n = int(np.linalg.norm(c - a) // 4.0) + 1
                fronts += [a + (c - a) * ((k + 0.5) / n) for k in range(n)] if on else []
        return cls(b.polygon, tuple((np.asarray(p, float), shop_name(t), t) for p, t in b.shops),
                   tuple(fronts), b.canopy is not None)  # fmt: skip


# --------------------------------------------------------------------------------------------
# The plan the build carries
# --------------------------------------------------------------------------------------------


@dataclass
class PlazaPlan:
    """What the build finds out before the ground is built (AC XZ), for `places`."""

    lanes: list[Lane] = field(default_factory=list)
    zone: shapely.Geometry = field(default_factory=shapely.Polygon)
    doors: list[Entrance] = field(default_factory=list)
    door_rank: list[int] = field(default_factory=list)
    road_doors: list[Entrance] = field(default_factory=list)  # of the network's service roads
    road_rank: list[int] = field(default_factory=list)
    section: shapely.Geometry = field(default_factory=shapely.Polygon)  # the streets' ground
    stops: list[StopMark] = field(default_factory=list)
    fuel: Sequence[tuple[np.ndarray, str, bool]] = ()  # gas stations (XZ, name, diesel)
    things: Sequence[tuple[str, np.ndarray, Mapping[str, str]]] = ()  # (kind, XZ, tags)

    def points(self, kind: str) -> list[tuple[np.ndarray, Mapping[str, str]]]:
        return [(xz.mean(axis=0) if len(xz) > 1 else xz[0], t) for k, xz, t in self.things
                if k == kind]  # fmt: skip


def bare_sides(aerial) -> Callable[[np.ndarray, np.ndarray], bool]:
    """(centre line XZ, half widths) -> does the photo show pavement on both sides of a service
    road, no lawn or planted strip: a plaza's own road, level with the lots beside it."""
    from driftmaps.geometry import place_photo as photo

    def bare(xz: np.ndarray, half: np.ndarray) -> bool:
        line = shapely.LineString(xz)
        if line.length < 2.0 * BARE_END_M + 6.0:
            line = shapely.LineString(xz)
        else:  # not the corners at its ends
            line = substring(line, BARE_END_M, line.length - BARE_END_M)
        w = float(np.median(half))
        for side in (-1.0, 1.0):
            strip = shapely.buffer(line, side * (w + 3.2), single_sided=True).difference(
                shapely.buffer(line, w + 0.9))  # fmt: skip
            share = photo.green_share(aerial, strip)
            if share is None or share > BARE_GREEN:
                return False
        return True

    return bare


def ease_ground(terrain, plan: PlazaPlan):
    """`terrain` with the ground behind each entrance eased to `RAMP_GRADE`: beside a street the
    ground may fall or rise as steeply as a ditch's side, which a car would hit as a step."""
    from driftmaps.geometry.terrain import TerrainOptions, _shading

    doors = plan.doors
    edge = np.flatnonzero(terrain.is_edge)
    if not doors or not len(edge):
        return terrain
    lanes = {ln.id: ln for ln in plan.lanes}
    pts, heights = terrain.points, terrain.heights.copy()
    tree, edges = cKDTree(pts), cKDTree(pts[edge])
    lo = np.full(len(pts), -np.inf)
    hi = np.full(len(pts), np.inf)
    for d in doors:
        start = d.edge + d.out * d.back_m
        gap, k = edges.query(start, k=3)
        ok = gap < 2.5
        if not ok.any():
            continue
        y0 = float(np.mean(heights[edge[k[ok]]]))
        line = shapely.LineString([start, start + d.out * RAMP_M])
        if d.lane in lanes:  # the way it goes on, also round a bend
            ln = lanes[d.lane].line
            near = ln.intersection(shapely.Point(start).buffer(RAMP_M))
            line = shapely.union(line, near) if not near.is_empty else line
        i = np.asarray(tree.query_ball_point(start, RAMP_M), int)
        i = i[~terrain.is_edge[i]] if len(i) else i
        if not len(i):
            continue
        off = np.maximum(shapely.distance(line, shapely.points(pts[i])) - 0.5 * d.width - 1.0, 0.0)
        room = RAMP_GRADE * np.linalg.norm(pts[i] - start, axis=1) + 0.4 * off
        lo[i], hi[i] = np.maximum(lo[i], y0 - room), np.minimum(hi[i], y0 + room)
    both = lo > hi  # between two entrances: halfway
    mid = 0.5 * (lo + hi)
    lo[both], hi[both] = mid[both], mid[both]
    new = np.where(terrain.is_edge, heights, np.clip(heights, lo, hi))
    if np.array_equal(new, heights):
        return terrain
    slope = TerrainOptions().dirt_slope_deg
    normals, dirt = _shading(pts, new, terrain.triangles, slope)
    return dataclasses.replace(terrain, heights=new, normals=normals, dirt=dirt)
