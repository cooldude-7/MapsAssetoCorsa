"""Which hydro poles, wires and street lights stand along the streets, and where.

`plan_street_objects` runs on the finished `FurniturePlan` (build stage `_furniture`) and
replaces its poles and lights; signs, signals and markings stay as they are.

**Poles and wires.** Inside the lidar survey the poles measured in it (`lidar_objects`) replace
the ones guessed from photo detections and spacing rules: none is better than a wrong one, and
the survey sees every line. Outside it the plan's own poles stay.

**Street lights**, by the first that applies:

1. lamps measured in the lidar beside a road (post at most `LAMP_ROAD_M` off the pavement, or
   on a median), with their height, arm and direction;
2. on a hydro pole, where the measured arm hangs on one;
3. rule-made lamps on lit streets (`lit=yes`, sidewalks, curbs, or a town) where the survey is
   missing or sparse: one side on local streets, both sides on wide roads, double arms in the
   median of divided roads. Where the survey is dense, only holes in a measured row are filled
   (`HOLE`); a street without any measured lamp stays dark.

Styles (`StreetItem.ref` = "lamp:<style>:<height>:<reach>", drawn by `street_lamps`): "cobra",
"double", "lantern" (the black lantern on a short scrolled arm of newer Halton house streets) and
"post" (lantern on the post's top). A measured head at most `LANTERN_LOW` high and far out is a
lantern on any road class (street photos of north Oakville collectors, 2026-12-30), beside a
lane or a lot aisle only near a lantern street. The luminaire on signal poles is kept.
Poles carry "pole:<height>".
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.boulevard_items import rule_boxes, rule_hydrants
from driftmaps.geometry.clearance import DrivableSurface, _edge_tree
from driftmaps.geometry.lidar_objects import Lamp, StreetObjects
from driftmaps.geometry.street_items import (
    LIGHT_STREET,
    POLE_UTILITY,
    SIGNAL_TRAFFIC,
    StreetItem,
)

__all__ = ["Street", "lamp_ref", "parse_ref", "plan_street_objects", "street_surface",
           "streets_of"]  # fmt: skip

LAMP_ROAD_M = 9.0
LAMP_MAX_M = 13.6  # a taller post with one arm is a hydro pole
# On unlit roads most lone posts are hydro poles whose wires the survey missed: a lamp there has
# to show a long arm over the road, high up (roundabouts, lit junctions).
LIT_NEAR_M = 80.0  # a lot or lane this close to a lit street may have lamps
DARK_LAMP = (9.5, 1.8, 0.6)  # least height, reach, and cosine between arm and road
LANTERN_LOW = (7.4, 2.4)  # a head this low on an arm this short is a lantern on any road ...
LANTERN_LANE_M = 120.0  # ... beside a lane or an aisle with a lantern street this near
LOW_POLE_ROAD_M = 20.0  # farther off, a line under `LOW_POLE_M` is a yard's or a building site's
LOW_POLE_M = 11.0
POLE_CLEAR_M = 0.6  # poles and lamp posts keep this off the drivable surface
WALK_CLEAR_M = 0.15
HOUSE_CLEAR_M = 0.5
POLE_MOVE_M = 3.0  # and move at most this far for it, else they are dropped
LAMP_MOVE_M = 5.5
DRIVE_CLEAR_M = 0.5  # and this off a driveway and its curb cut ...
DRIVE_MOVE_M = 7.0  # ... a lamp moving at most this far along the road for it
HOLE = (1.6, 7.0)  # a gap in a measured row, in lamp spacings, that is filled
SPACING_M = {"motorway": 60.0, "trunk": 55.0, "primary": 50.0, "secondary": 50.0,
             "tertiary": 45.0}  # fmt: skip
SPACING_LOCAL_M = 45.0
WIDE_HALF_M = 7.0
POST_LATS = (1.6, 1.2, 2.0, 2.6, 3.4, 4.4, 5.6)  # beyond the asphalt: the first with room
CORNER_M = 9.0  # rule-made lamps stay this far off a junction's edge
_UNLIT = frozenset({"service", "track", "path", "footway", "cycleway"})
_LOCAL = frozenset({"residential", "living_street", "unclassified", "road"})
_WALKS = ("sidewalk", "sidewalk:both", "sidewalk:left", "sidewalk:right")


@dataclass(frozen=True)
class Street:
    """One road as this layer needs it."""

    xz: np.ndarray  # (N, 2) centreline
    edge: np.ndarray  # (N,) half width of the pavement
    lit: np.ndarray  # (N,) a lit stretch
    highway: np.ndarray  # (N,) class
    oneway: bool = False


def _is_lit(tags: Mapping[str, str], urban: bool, town: bool) -> bool:
    if tags.get("lit") == "no" or tags.get("highway") in _UNLIT:
        return False
    walks = any(tags.get(k) in ("both", "left", "right", "yes", "separate") for k in _WALKS)
    return tags.get("lit") == "yes" or walks or urban or town


def streets_of(
    model, ways: Mapping[int, Mapping[str, str]], way_id: np.ndarray, network=None,
    urban: np.ndarray | None = None, town_at: Callable[[np.ndarray], bool] | None = None,
    oneway: np.ndarray | None = None, section=None,
) -> list[Street]:  # fmt: skip
    """The route first (`section`: its curbs, `geometry.streetscape.RouteSection`), then every
    paved side road."""

    def make(m, tags_at, urb, one, edge=None) -> Street:
        xz = np.asarray(m.centre)[:, [0, 2]].astype(float)
        n = len(xz)
        town = np.zeros(n, bool)
        if town_at is not None:  # every ~20 m: the town changes slowly
            step = max(1, int(round(20.0 / max(float(m.s[-1] - m.s[0]) / max(n - 1, 1), 0.1))))
            for i in range(0, n, step):
                town[i : i + step] = bool(town_at(xz[i]))
        urb = np.zeros(n, bool) if urb is None or len(urb) != n else np.asarray(urb, bool)
        lit = np.array([_is_lit(tags_at(i), bool(urb[i]), bool(town[i])) for i in range(n)], bool)
        hw = np.array([str(tags_at(i).get("highway", "")).removesuffix("_link") for i in range(n)])
        return Street(xz, np.asarray(m.outer if edge is None else edge, float), lit, hw, one)

    ids = np.asarray(way_id)
    have = len(ids) == len(model.s)
    one = oneway is not None and len(oneway) and float(np.mean(np.asarray(oneway) != 0)) > 0.5
    # On a curbed street the lamps stand in the boulevard, not behind the sidewalk.
    edge = None if section is None else np.where(section.urban, model.half_width, model.outer)
    out = [make(model, lambda i: (ways.get(int(ids[i])) or {}) if have else {}, urban, bool(one),
                edge)]  # fmt: skip
    for r in network.side_roads if network is not None else ():
        if r.paved and len(r.model.s) >= 2:
            out.append(make(r.model, lambda i, t=r.tags: t, r.urban, r.oneway != 0))
    return out


def street_surface(surface: DrivableSurface, bands: Mapping[str, shapely.Geometry]):
    """`surface` up to the curb: in town the drivable surface runs to the back of the sidewalk
    (`network.urban_bands`), but posts and street trees stand in the grass behind the curb, as
    the signs do (`surface.signs`: without the route's boulevards)."""
    surface = surface.signs
    strip = [g for k in ("boulevard", "front", "walk", "path") if (g := bands.get(k)) is not None]
    if not strip or all(g.is_empty for g in strip):
        return surface
    out = copy.copy(surface)
    left = surface.drivable.difference(shapely.union_all(strip).buffer(0.02))
    out.drivable = left.buffer(-0.12, join_style="mitre").buffer(0.12, join_style="mitre")
    shapely.prepare(out.drivable)
    out._drv_tree = _edge_tree(out.drivable)
    return out


def lamp_ref(style: str, height: float, reach: float) -> str:
    return f"lamp:{style}:{height:.1f}:{reach:.1f}"


def parse_ref(ref: str) -> tuple[str, float, float] | None:
    """(style, height, reach) of a lamp planned here, else None."""
    p = ref.split(":")
    if len(p) != 4 or p[0] != "lamp":
        return None
    return p[1], float(p[2]), float(p[3])


def _ground_y(ground, p: np.ndarray) -> float:
    return float(np.asarray(ground(np.asarray(p, float)[None, :])).reshape(-1)[0])


def _off_road(p: np.ndarray, room, most: float) -> np.ndarray | None:
    """`p`, or the nearest spot `POLE_CLEAR_M` off the road and walk within `most` m."""
    if float(room(p[None, :])[0]) >= POLE_CLEAR_M:
        return p
    a = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    for r in np.arange(0.4, most + 0.01, 0.4):
        q = p + r * np.stack([np.cos(a), np.sin(a)], 1)
        d = room(q)
        if d.max() >= POLE_CLEAR_M:
            return q[int(np.argmax(d))]
    return None


def _off_drive(p: np.ndarray, room, drives, most: float) -> np.ndarray:
    """`p`, or the nearest spot beside the driveway it stands in, about as far from the road; `p`
    where there is none (driveway beside driveway)."""
    if drives is None or not shapely.dwithin(drives, shapely.Point(p), DRIVE_CLEAR_M):
        return p
    a = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    r = np.arange(0.4, most + 0.01, 0.4)[:, None, None]
    q = (p + r * np.stack([np.cos(a), np.sin(a)], 1)).reshape(-1, 2)
    d, was = room(q), float(room(p[None, :])[0])
    ok = (d >= POLE_CLEAR_M) & ~shapely.dwithin(drives, shapely.points(q), DRIVE_CLEAR_M)
    if not ok.any():
        return p
    q, d = q[ok], d[ok]
    return q[int(np.argmin(np.hypot(*(q - p).T) + 2.0 * np.abs(d - was)))]


def _style(lamp: Lamp, highway: str, lanterns: cKDTree | None = None) -> str:
    """`lanterns`: the measured lanterns of the streets (`_lantern_streets`)."""
    if lamp.double:
        return "double"
    # Nobody hangs a cobra head that low on so short an arm: it is the lantern, on a collector
    # as well; beside a lane or a lot aisle only where the streets around have lanterns.
    low = lamp.height <= LANTERN_LOW[0] and lamp.reach <= LANTERN_LOW[1]
    if low and highway in _UNLIT:
        low = lanterns is not None and lanterns.query(lamp.xz)[0] <= LANTERN_LANE_M
    if low or (highway in _LOCAL and lamp.height <= 9.3 and lamp.reach <= 1.9):
        return "lantern" if lamp.height > 5.4 or lamp.reach > 0.6 else "post"
    return "cobra"


def plan_street_objects(
    plan, streets: Sequence[Street], surface: DrivableSurface,
    ground: Callable[[np.ndarray], np.ndarray], *,
    objects: StreetObjects | None = None,
    covered: Callable[[np.ndarray], np.ndarray] | None = None,
    dense: Callable[[np.ndarray], np.ndarray] | None = None,
    medians: Sequence[shapely.Geometry] = (),
    walks: shapely.Geometry | None = None,
    keep_off: shapely.Geometry | None = None,
    junctions: np.ndarray | None = None,
    houses: Sequence[shapely.Geometry] = (),
    boxes: bool = False,
    hydrants: bool = False,
) -> dict[str, int]:  # fmt: skip
    """Replace the plan's poles, wires and lights (module docs), in place; returns counts.
    `covered(xz)`: the survey saw the place; `dense(xz)`: well enough to trust an empty spot;
    `walks`: sidewalks; `keep_off`: driveways and their curb cuts; `junctions` (K, 2);
    `houses`: buildings, which nothing stands in; `boxes`, `hydrants`: also the green hydro
    boxes / the hydrants that no photo or map shows (`geometry.boulevard_items`)."""
    stats: Counter = Counter()

    def seen(xz: np.ndarray) -> np.ndarray:
        if covered is None or objects is None:
            return np.zeros(len(xz), bool)
        return np.asarray(covered(xz), bool)

    if walks is not None:
        shapely.prepare(walks)
    if keep_off is not None:
        shapely.prepare(keep_off)
    house_tree = shapely.STRtree(list(houses)) if len(houses) else None

    def room(q: np.ndarray) -> np.ndarray:
        """Distance to the road, 0 on a sidewalk and in a house."""
        d = surface.distance(q)
        if walks is not None:
            d[shapely.dwithin(walks, shapely.points(q), WALK_CLEAR_M)] = 0.0
        if house_tree is not None:
            at = np.atleast_1d(shapely.points(q))
            d[house_tree.query(at, predicate="dwithin", distance=HOUSE_CLEAR_M)[0]] = 0.0
        return d

    items = list(plan.items)
    pos = np.array([(it.position[0], it.position[2]) for it in items]).reshape(-1, 2)
    hidden = seen(pos)
    signals = np.array([(it.position[0], it.position[2]) for it in items
                        if it.kind == SIGNAL_TRAFFIC]).reshape(-1, 2)  # fmt: skip
    sig_tree = cKDTree(signals) if len(signals) else None
    kept: list[StreetItem] = []
    gone: set[tuple[float, float]] = set()
    for k, it in enumerate(items):
        if it.kind == POLE_UTILITY and hidden[k]:
            gone.add((round(it.position[0], 2), round(it.position[2], 2)))
            stats["guessed_poles_dropped"] += 1
        elif it.kind == LIGHT_STREET and not (
            sig_tree is not None and sig_tree.query(pos[k])[0] < 0.3
        ):
            if it.source == "mapillary" and not hidden[k] and it.text != "on_pole":
                kept.append(it)
        else:
            kept.append(it)
    wires = [w for w in plan.wires
             if not any((round(e[0], 2), round(e[2], 2)) in gone for e in w)]  # fmt: skip

    cat = np.concatenate([s.xz for s in streets])
    sid = np.concatenate([np.full(len(s.xz), k) for k, s in enumerate(streets)])
    row = np.concatenate([np.arange(len(s.xz)) for s in streets])
    tree = cKDTree(cat)
    lit = cat[np.concatenate([s.lit for s in streets])]
    lit_tree = cKDTree(lit) if len(lit) else None

    def street_at(p: np.ndarray) -> tuple[Street, int]:
        j = int(tree.query(p)[1])
        return streets[sid[j]], int(row[j])

    def beyond(p: np.ndarray) -> float:
        st, i = street_at(p)
        return math.dist(p, st.xz[i]) - float(st.edge[i])

    # -- poles ---------------------------------------------------------------------------------
    placed: dict[int, StreetItem] = {}
    if objects is not None:
        near_line: dict[int, np.ndarray] = {}
        for a, b in objects.spans:
            v = np.subtract(objects.poles[b].xz, objects.poles[a].xz)
            near_line[a] = near_line[b] = v / max(float(np.hypot(*v)), 1e-9)
        for i, p in enumerate(objects.poles):
            if i not in near_line:  # a pole with no wire to a neighbour
                stats["lone_poles_dropped"] += 1
                continue
            if p.height < LOW_POLE_M and beyond(np.asarray(p.xz, float)) > LOW_POLE_ROAD_M:
                stats["yard_poles_dropped"] += 1
                continue
            q = _off_road(np.asarray(p.xz, float), room, POLE_MOVE_M)
            if q is None or (sig_tree is not None and sig_tree.query(q)[0] < 1.5):
                stats["poles_on_road_dropped"] += 1
                continue
            q = _off_drive(q, room, keep_off, POLE_MOVE_M)
            t = near_line[i]
            n = np.array([-t[1], t[0]])
            placed[i] = StreetItem(
                POLE_UTILITY, (float(q[0]), _ground_y(ground, q), float(q[1])),
                (float(n[0]), float(n[1])), "lidar", "", f"pole:{p.height:.1f}",
            )  # fmt: skip
        kept += placed.values()
        for a, b in objects.spans:
            if a in placed and b in placed:
                wires.append(np.array([placed[a].position, placed[b].position]))
    stats["lidar_poles"] = len(placed)
    poles = [it for it in kept if it.kind == POLE_UTILITY]
    pole_xz = np.array([(it.position[0], it.position[2]) for it in poles]).reshape(-1, 2)
    pole_tree = cKDTree(pole_xz) if len(poles) else None

    # -- measured lamps ------------------------------------------------------------------------
    lamps: list[StreetItem] = []
    lamp_xz: list[np.ndarray] = [np.array([it.position[0], it.position[2]]) for it in kept
                                 if it.kind == LIGHT_STREET]  # fmt: skip

    def add(p, toward, style, height, reach, source, on_pole=False) -> None:
        y = _ground_y(ground, p)
        lamps.append(StreetItem(
            LIGHT_STREET, (float(p[0]), y, float(p[1])), (float(toward[0]), float(toward[1])),
            source, "on_pole" if on_pole else "", lamp_ref(style, height, reach)))  # fmt: skip
        lamp_xz.append(np.asarray(p, float))
        stats[f"lamps_{source}_{style}"] += 1

    lanterns = []  # the measured lanterns of the streets themselves (not of lanes and aisles)
    for m in objects.lamps if objects is not None else ():
        st, i = street_at(np.asarray(m.xz, float))
        if beyond(np.asarray(m.xz, float)) <= LAMP_ROAD_M and _style(
                m, str(st.highway[i])) in ("lantern", "post"):  # fmt: skip
            lanterns.append(m.xz)
    lantern_tree = cKDTree(np.array(lanterns)) if lanterns else None
    for m in objects.lamps if objects is not None else ():
        p = np.asarray(m.xz, float)
        t = np.asarray(m.toward, float)
        st, i = street_at(p)
        off = beyond(p)
        if off > LAMP_ROAD_M and surface.island_at(p) < 0:
            stats["lamps_off_street"] += 1
            continue
        if sig_tree is not None and sig_tree.query(p)[0] < 9.0 and not m.double:
            stats["lamps_at_signals"] += 1  # the signal pole carries that one
            continue
        if any(math.dist(p, q) < 9.0 for q in lamp_xz):
            continue
        road = st.xz[i] - p
        road /= max(float(np.hypot(*road)), 1e-9)
        dark = not m.double and (lit_tree is None or lit_tree.query(p)[0] > LIT_NEAR_M)
        if (not m.double and m.height > LAMP_MAX_M) or (dark and (
            m.height < DARK_LAMP[0] or m.reach < DARK_LAMP[1] or float(t @ road) < DARK_LAMP[2]
        )):  # fmt: skip
            stats["lamps_doubtful"] += 1
            continue
        # A lamp that looks away from its road was read the wrong way round, or lights a yard.
        if not m.double and float(t @ road) < 0 and surface.island_at(p) < 0:
            t = road
        reach = float(np.clip(m.reach, 0.0, 4.6))
        if pole_tree is not None:
            d, j = pole_tree.query(p)
            if d < 2.6:
                h = float(np.clip(m.height, 6.5, 9.5))
                add(pole_xz[j], t, "cobra", h, max(reach, 1.8), "lidar", True)
                continue
        q = _off_road(p, room, LAMP_MOVE_M)
        if q is None:
            stats["lamps_on_road_dropped"] += 1
            continue
        q = _off_drive(q, room, keep_off, DRIVE_MOVE_M)
        add(q, t, _style(m, str(st.highway[i]), lantern_tree), m.height,
            max(reach, 1.0 if off < 9 else 0.5),
            "lidar")  # fmt: skip

    # -- rule-made lamps -----------------------------------------------------------------------
    median_all = shapely.union_all([g for g in medians if not g.is_empty]) if medians else None
    if median_all is not None and median_all.is_empty:
        median_all = None
    measured = [it for it in lamps if it.source == "lidar"]
    m_xz = np.array([(it.position[0], it.position[2]) for it in measured]).reshape(-1, 2)
    m_tree = cKDTree(m_xz) if len(measured) else None
    for st in streets:
        _fill(st, add, lamp_xz, room, dense, measured, m_tree, pole_tree, pole_xz, median_all,
              keep_off, junctions, sig_tree)  # fmt: skip
    plan.items = kept + lamps
    plan.wires = wires
    for on, name, rule in ((boxes, "boxes_rule", rule_boxes),
                           (hydrants, "hydrants_rule", rule_hydrants)):  # fmt: skip
        if on:
            made = rule(streets, surface, ground, plan.items, walks=walks, keep_off=keep_off,
                        junctions=junctions, houses=house_tree)  # fmt: skip
            plan.items += made
            stats[name] = len(made)
    stats["lamps"] = len(lamp_xz)
    stats["wire_spans"] = len(wires)
    for kind in (POLE_UTILITY, LIGHT_STREET):
        plan.counts[kind] = dict(Counter(it.source for it in plan.items if it.kind == kind))
        if not plan.counts[kind]:
            del plan.counts[kind]
    return dict(sorted(stats.items()))


def _fill(
    st: Street, add, lamp_xz: list[np.ndarray], room, dense,
    measured: Sequence[StreetItem], m_tree: cKDTree | None, pole_tree: cKDTree | None,
    pole_xz: np.ndarray, median: shapely.Geometry | None, keep_off: shapely.Geometry | None,
    junctions: np.ndarray | None, sig_tree: cKDTree | None,
) -> None:  # fmt: skip
    """Rule-made lamps in the dark parts of one lit street."""
    seg = np.hypot(*np.diff(st.xz, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < 25.0 or not st.lit.any():
        return
    tan = np.gradient(st.xz, axis=0)
    tan /= np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
    left = np.stack([tan[:, 1], -tan[:, 0]], 1)  # +90 degrees in the XZ plane (z south)
    # The row this street already has: its lamps' stations and sides, and their usual gap.
    mine: list[tuple[float, float, StreetItem]] = []
    if m_tree is not None:
        line = cKDTree(st.xz)
        for j in {j for g in m_tree.query_ball_point(st.xz, 14.0) for j in g}:
            it = measured[j]
            p = np.array([it.position[0], it.position[2]])
            i = int(line.query(p)[1])
            lat = float((p - st.xz[i]) @ left[i])
            if 0 < i < len(s) - 1 and abs(lat) <= float(st.edge[i]) + LAMP_ROAD_M:
                mine.append((float(s[i]), lat, it))
    mine.sort(key=lambda t: t[0])
    ms = np.array([t[0] for t in mine])
    hw = str(st.highway[len(s) // 2])
    space = SPACING_M.get(hw, SPACING_LOCAL_M)
    gaps = np.diff(ms)
    gaps = gaps[(gaps > 22.0) & (gaps < 75.0)]
    if len(gaps) >= 3:
        space = float(np.median(gaps))
    if mine:
        side = 1.0 if sum(np.sign(t[1]) for t in mine) > 0 else -1.0
        kinds = Counter(parse_ref(t[2].ref) for t in mine if t[2].text != "on_pole")
        style = kinds.most_common(1)[0][0] if kinds else None
    else:
        side, style = 0.0, None
    if style is None and m_tree is not None and hw in _LOCAL:  # the neighbours' lamps
        near = m_tree.query_ball_point(st.xz[len(s) // 2], 250.0)
        kinds = Counter(parse_ref(measured[j].ref) for j in near)
        for (name, h, r), _ in kinds.most_common():
            if name in ("lantern", "post") or h <= 9.3:
                style = (name, h, r)
                break
    if style is None or style[0] == "double":
        style = ("cobra", 8.6 if hw in _LOCAL else 10.0, 2.4 if hw in _LOCAL else 3.0)
    signs = [float(np.sign(t[1])) for t in mine]
    # Lamps on alternate sides: a new one goes opposite the one before it.
    staggered = len(signs) >= 6 and min(signs.count(1.0), signs.count(-1.0)) >= 0.25 * len(signs)
    row = list(zip(ms.tolist(), signs, strict=True))
    if side == 0.0:
        side = -1.0
        if pole_tree is not None:  # the hydro poles' side
            on = [float((pole_xz[j] - st.xz[i]) @ left[i]) for i in range(0, len(s), 10)
                  for j in pole_tree.query_ball_point(st.xz[i], 14.0)]  # fmt: skip
            side = 1.0 if sum(np.sign(on)) > 0 else -1.0

    def spot(x: float, lat: float) -> np.ndarray:
        c = np.array([np.interp(x, s, st.xz[:, 0]), np.interp(x, s, st.xz[:, 1])])
        i = int(np.clip(np.searchsorted(s, x), 0, len(s) - 1))
        return c + left[i] * lat

    def free(p: np.ndarray, clear: float) -> bool:
        if junctions is not None and len(junctions) and float(
            np.hypot(*(junctions - p).T).min()) < CORNER_M + 4.0:  # fmt: skip
            return False
        if keep_off is not None and shapely.dwithin(keep_off, shapely.Point(p), 0.8):
            return False
        return float(room(p[None, :])[0]) >= clear

    sure = np.zeros(len(s), bool) if dense is None else np.asarray(dense(st.xz), bool)
    x = 0.35 * space
    while x < s[-1] - 8.0:
        i = int(np.clip(np.searchsorted(s, x), 0, len(s) - 1))
        if not st.lit[i]:
            x += 5.0
            continue
        if sure[i]:
            before, after = ms[ms <= x], ms[ms > x]
            hole = len(before) and len(after) and (
                HOLE[0] * space < after[0] - before[-1] < HOLE[1] * space)
            if not hole:
                x += 5.0
                continue
        half = float(st.edge[i])
        done = False
        for dx in (0.0, 3.0, -3.0, 6.0, -6.0):
            if median is not None and st.oneway:  # a double lamp in the divided road's median
                for sg in (1.0, -1.0):
                    for w in (1.0, 2.0, 3.0, 4.5):
                        p = spot(x + dx, sg * (half + w))
                        if shapely.contains_xy(median, *p) and free(p, 0.3):
                            c = shapely.Point(p)
                            near = [q for q in lamp_xz if math.dist(p, q) < 0.65 * space]
                            if not near and shapely.dwithin(median, c, 0.0):
                                add(p, sg * -left[i], "double", 11.0, 3.4, "rule")
                            done = True
                            break
                    if done:
                        break
            if done:
                break
            sides = (1.0, -1.0) if half >= WIDE_HALF_M else (side,)
            if staggered:
                sides = (-max((r for r in row if r[0] < x), default=(0.0, -side))[1],)
            for sg in sides:
                p, on = spot(x + dx, sg * (half + POST_LATS[0])), False
                for w in POST_LATS:
                    q = spot(x + dx, sg * (half + w))
                    if free(q, POLE_CLEAR_M):
                        p = q
                        break
                if pole_tree is not None:
                    d, j = pole_tree.query(p)
                    if d < 8.0 and abs(float((pole_xz[j] - st.xz[i]) @ left[i])) < half + 6.0:
                        p, on = pole_xz[j].copy(), True
                reachm = 0.65 * space
                same = [q for q in lamp_xz if math.dist(p, q) < reachm and (
                    len(sides) == 1 or float((q - st.xz[i]) @ left[i]) * sg > 0)]  # fmt: skip
                if same:
                    done = True
                    continue
                if not on and not free(p, POLE_CLEAR_M):
                    continue
                if on:
                    add(p, -sg * left[i], "cobra", 8.2, 2.4, "rule", True)
                else:
                    add(p, -sg * left[i], *style, "rule")
                row.append((x, sg))
                done = True
            if done:
                break
        x += space if done else 5.0
