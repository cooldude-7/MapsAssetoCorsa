"""Intersections: one decision per intersection, then the same signs and paint on every leg.

An intersection is not one OSM node: a divided road is drawn as two one-way ways, so where it
meets a cross street there are two nodes (four when both roads are divided). This module works
on the whole intersection (`group_nodes`):

- **Arms** (`make_arms`): the roads that leave it. The two carriageways of a divided road that
  leave side by side are one arm; the pieces between the nodes are inside the intersection.
- **Evidence** (`osm_evidence`, `sign_evidence`): OSM stop / give-way / signal nodes are walked
  along their way (their `direction`) to the junction they belong to; photographed stop and
  yield signs (Mapillary) go to the approach whose drivers they face.
- **Control** (`decide_control`): signals, all-way stop, stop or yield on the minor road, or
  nothing, for the intersection as a whole: a stop sign seen on the through road makes it an
  all-way stop, the stem of a T always stops, both sides of a crossing minor road stop.
- **Layout** (`lay_out`): one straight line per arm for the crosswalk and one for the stop line,
  both square to the road and beyond every road the arm crosses, so the two halves of a divided
  road's crosswalk line up. Signs, turn arrows and the ends of the lane lines use them too.

Values: docs/research/intersections.md (OTM Books 5, 11 and 12).
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from driftmaps.geometry.junction_rules import arm_rules
from driftmaps.geometry.photo_road import StopLine
from driftmaps.geometry.street_items import HIGHWAY_RANK, highway_rank, signalized

__all__ = [
    "Arm",
    "Intersection",
    "Leg",
    "SignSeen",
    "crosswalk_polygons",
    "decide_control",
    "group_nodes",
    "make_arms",
    "osm_evidence",
    "road_divides",
    "sign_evidence",
]

# Crosswalks and stop lines (OTM Book 11 §3.8; docs/research/intersections.md §3).
CROSSWALK_EDGE_M = 1.0  # the crosswalk starts this far beyond the crossing road's edge
CROSSWALK_LEN_M = 3.0
STOP_LINE_SETBACK_M = 1.0  # stop line behind the crosswalk
STOP_BAR_SETBACK_M = 2.0  # stop line beyond the crossing road where there is no crosswalk
STOP_BAR_WIDTH_M = 0.45
STOP_SIGN_BEHIND_M = 1.0
ZEBRA_BAR_M, ZEBRA_GAP_M = 0.5, 0.6
CROSSWALK_LINE_M = 0.20
NOSE_GAP_M = 0.5  # a median's nose ends this far behind the crosswalk (or the crossing road)

CONTROL_REACH_M = 60.0  # a mapped stop or signal belongs to a junction at most this far on
SIGNAL_NEAR_M = 30.0  # ... without a direction tag, a signal this close
SIGN_REACH_M = 32.0  # a photographed stop sign stands at most this far from its junction
PAIR_COS = 0.7  # the two carriageways of one arm leave within 45 degrees of each other
OPPOSITE_COS = -0.5  # two arms this opposed can be one road through the intersection
CROSSING_NEAR_M = 14.0  # a mapped crosswalk this far past the crossed road is the arm's own
BARE_PAIR = 2.0  # `Mouth.scores`: no trace of two lines
STOP_SEEN_M = 14.0  # a photographed stop line this far behind the standard place is this arm's
STOP_CLEAR_M, STOP_CLEAR = 20.0, 0.12  # ... or this far, where it is as clear as this
SIGNAL_CROSSING_NEAR_M = 22.0  # ... at signals (big corners; no second crosswalk that near)
CORNER_WIDENS_M = 5.0  # ... and is painted this much wider where the curbs curve away
CROSS_SCAN_M = 45.0
CROSS_STEP_M = 0.25


# --------------------------------------------------------------------------------------------
# Evidence
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SignSeen:
    """A photographed sign or light: `kind` "stop", "all_way", "yield" or "signal", its place
    and the direction its face points to (unit XZ; None: unknown)."""

    kind: str
    xz: tuple[float, float]
    facing: tuple[float, float] | None = None


_KIND = {"stop": "stop", "give_way": "yield", "traffic_signals": "signal"}
_ONEWAY = {"yes": 1, "1": 1, "true": 1, "-1": -1, "reverse": -1}


def osm_evidence(
    ways: Mapping[int, object],
    nbrs: Mapping[int, set[int]],
    coords: Mapping[int, np.ndarray],
    nodes: Iterable,
) -> tuple[dict[tuple[int, int], set[str]], list]:
    """({(junction node, neighbour node): kinds}, the control nodes that lie on no way).

    `ways` (id -> `.nodes`, `.tags`), `nbrs` every node's neighbours, `nodes` the tagged OSM
    nodes. The neighbour says which leg of the junction the control stands on; -1 is the whole
    junction (a signal or `stop=all` mapped on the junction node itself). A control on a way
    belongs to the first junction its traffic reaches: along the way for `direction=forward`,
    against it for `backward`, to the nearer end without a direction."""
    on: dict[int, list[tuple[object, int]]] = defaultdict(list)
    wanted = {int(nd.id) for nd in nodes if nd.tags.get("highway") in _KIND}
    for way in ways.values():
        for k, n in enumerate(way.nodes):
            if int(n) in wanted:
                on[int(n)].append((way, k))
    out: dict[tuple[int, int], set[str]] = defaultdict(set)
    loose = []

    def walk(prev: int, cur: int) -> tuple[float, int, int] | None:
        """(distance, junction, the node before it) from `prev` on through `cur`."""
        d = 0.0
        for _ in range(60):
            d += float(np.linalg.norm(np.asarray(coords[cur]) - np.asarray(coords[prev])))
            if d > CONTROL_REACH_M:
                return None
            nb = nbrs.get(cur, set())
            if len(nb) >= 3:
                return d, cur, prev
            on_ = [n for n in nb if n != prev]
            if len(on_) != 1:
                return None
            prev, cur = cur, on_[0]
        return None

    for nd in nodes:
        hw = nd.tags.get("highway")
        if hw not in _KIND:
            continue
        nid = int(nd.id)
        kind = _KIND[hw]
        if hw == "stop" and nd.tags.get("stop") in ("all", "4way", "all_way"):
            kind = "all_way"
        elif hw == "stop" and nd.tags.get("stop") == "minor":
            kind = "minor"
        if nid not in on or nid not in coords:
            loose.append(nd)
            continue
        if len(nbrs.get(nid, ())) >= 3:
            out[(nid, -1)].add(kind)
            continue
        want = str(nd.tags.get("direction") or nd.tags.get("traffic_signals:direction") or "")
        found: list[tuple[float, int, int]] = []
        for way, k in on[nid]:
            ow = _ONEWAY.get(str(way.tags.get("oneway", "")), 0)
            for sgn in (1, -1):
                if ow and sgn != ow:
                    continue
                if want in ("forward", "backward") and (want == "forward") != (sgn > 0):
                    continue
                i = k + sgn
                if 0 <= i < len(way.nodes):
                    nxt = int(way.nodes[i])
                elif 0 <= k - sgn < len(way.nodes) and len(nbrs.get(nid, ())) == 2:
                    # The way ends here: on along the next one.
                    nxt = next((n for n in nbrs[nid] if n != int(way.nodes[k - sgn])), None)
                else:
                    nxt = None
                hit = walk(nid, nxt) if nxt is not None and nxt in coords else None
                if hit is not None and hit not in found:
                    found.append(hit)
        if not found:
            continue
        found.sort()
        if want == "both":
            for _, j, b in found:
                out[(j, b)].add(kind)
            continue
        d, j, b = found[0]
        if kind == "signal" and not want and d > SIGNAL_NEAR_M:
            continue  # a pedestrian signal between junctions
        out[(j, b)].add(kind)
    return dict(out), loose


def sign_evidence(
    seen: Iterable[SignSeen],
    junctions: Mapping[int, np.ndarray],
    legs: Mapping[int, Sequence[Leg]],
    reach_m: float = SIGN_REACH_M,
) -> dict[int, dict[int, set[str]]]:
    """{junction node: {leg index: kinds}} from photographed signs: a sign belongs to the
    nearest junction with a leg it stands beside whose arriving drivers it faces."""
    out: dict[int, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))
    ids = list(junctions)
    if not ids:
        return {}
    xz = np.array([junctions[n] for n in ids], float).reshape(-1, 2)
    for s in seen:
        if s.facing is None or s.kind not in ("stop", "all_way", "yield"):
            continue
        p = np.asarray(s.xz, float)
        f = np.asarray(s.facing, float)
        dist = np.linalg.norm(xz - p, axis=1)
        best = None
        for i in np.flatnonzero(dist < reach_m).tolist():
            v = p - xz[i]
            for k, leg in enumerate(legs.get(ids[i], ())):
                if not leg.approach or float(f @ leg.direction) < 0.7:
                    continue
                along = float(v @ leg.direction)
                off = abs(float(v[0] * leg.direction[1] - v[1] * leg.direction[0]))
                if along < 1.0 or off > 14.0:
                    continue
                key = (float(dist[i]) + off, ids[i], k)
                if best is None or key < best:
                    best = key
        if best is not None:
            out[best[1]][best[2]].add(s.kind)
    return {j: dict(v) for j, v in out.items()}


# --------------------------------------------------------------------------------------------
# Legs, groups, arms
# --------------------------------------------------------------------------------------------


@dataclass
class Leg:
    """One road leaving a junction node."""

    direction: np.ndarray  # unit XZ vector away from the junction
    highway: str
    kind: str  # "route_in", "route_out", "side"
    road: int = -1  # side road index
    end: str = ""  # "start" / "end" of that side road
    approach: bool = True  # traffic arrives at the junction on it
    poly: shapely.Geometry | None = None  # its carriageway near the junction
    oneway: bool = False
    node: int = -1
    nb: int = -1  # the next OSM node along it
    key: frozenset[str] = frozenset()  # its name and refs (`divided.carriageway_key`)
    window: bool = False  # a window street: a short loop off a road and back onto it
    # Its line: stations s0 + sgn * d of `model`, d metres from the junction node.
    model: object = None
    s0: float = 0.0
    sgn: float = 1.0
    length: float = 0.0
    lanes: object = None  # geometry.lanes.RoadLanes of the whole road (None: halves)
    # Filled by `lay_out` (stations of `model`; None: not there).
    clear_s: float | None = None  # past every road it crosses
    crosswalk_s: float | None = None
    stop_s: float | None = None
    ctrl: str | None = None
    all_way: bool = False
    source: str = "rule"

    def at(self, d: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(XZ point, unit XZ away from the junction, unit XZ to the left of the *model*)."""
        p, f, left = self.model.at(self.s0 + self.sgn * d)
        t = np.array([f[0], f[2]]) * self.sgn
        n = np.array([left[0], left[2]])
        return np.array([p[0], p[2]]), t / max(np.linalg.norm(t), 1e-9), n

    def half(self, d: float) -> float:
        m = self.model
        return float(np.interp(self.s0 + self.sgn * d, m.s, m.half_width))

    def approach_span(self, d: float, right_hand: bool = True) -> tuple[float, float] | None:
        """Lateral span (+ left of the model) of the lanes that arrive at the junction."""
        hw = self.half(d)
        if not self.approach:
            return None
        if self.oneway:
            return (-hw, hw)
        forward = self.sgn < 0  # arriving traffic runs along +s
        if self.lanes is not None:
            sp = self.lanes.span(self.model.index_at(self.s0 + self.sgn * d), forward)
            if sp is not None and sp[1] - sp[0] > 1.5:
                return (float(sp[0]), float(sp[1]))
        return (-hw, 0.0) if forward == right_hand else (0.0, hw)


@dataclass
class Arm:
    """One road leaving an intersection: a leg, or the two carriageways of a divided road, with
    the turn lanes mapped beside them."""

    legs: list[Leg]
    evidence: set[str] = field(default_factory=set)
    ctrl: str | None = None
    all_way: bool = False
    source: str = "rule"
    # "seen" or "none": the photo decided on the crosswalk; "map": a mapper saw what it does not.
    photo: str | None = None
    crosswalk: str | None = None  # what `lay_out` painted: "ladder", "zebra" or "lines"
    axis: np.ndarray | None = None  # unit XZ away from the intersection, square to the paint
    origin: np.ndarray | None = None
    clear_t: float = 0.0  # along `axis` from `origin`: past every crossed road ...
    crosswalk_t: float | None = None  # ... the crosswalk's middle, the stop line's middle
    stop_t: float | None = None
    stop_seen: bool = False  # the photo shows the stop line there
    stop_colour: str = "white"  # or "yellow", as owners of parking lots paint it
    unlined: bool = False  # a private road whose stop line the photo does not have
    span: tuple[float, float] = (0.0, 0.0)  # across, + to the right of `axis`
    # Paint that is not square to the axis: metres farther out per metre to the right, and how
    # far right of `origin` the distances above hold.
    lean: tuple[float, float] = (0.0, 0.0)
    stop_lean: tuple[float, float] = (0.0, 0.0)
    crosswalk_wide: float = CROSSWALK_LEN_M
    red_last: bool = False  # a rainbow crosswalk with its violet side to the intersection

    @property
    def direction(self) -> np.ndarray:
        d = np.sum([lg.direction for lg in self.legs], axis=0)
        return d / max(float(np.linalg.norm(d)), 1e-9)

    @property
    def highway(self) -> str:
        return max((lg.highway for lg in self.legs), key=highway_rank)

    @property
    def key(self) -> frozenset[str]:
        return frozenset().union(*(lg.key for lg in self.legs))

    @property
    def approach(self) -> bool:
        return any(lg.approach for lg in self.legs)

    @property
    def link(self) -> bool:
        return all(lg.highway.endswith("_link") for lg in self.legs)

    @property
    def public(self) -> bool:
        return highway_rank(self.highway) > HIGHWAY_RANK["service"]

    @property
    def divided(self) -> bool:
        return len(self.legs) > 1

    @property
    def window(self) -> bool:
        return all(lg.window for lg in self.legs)


SIGNED = ("signal", "all_way", "stop", "yield")


@dataclass
class Intersection:
    nodes: tuple[int, ...]
    arms: list[Arm]
    kind: str = "none"  # "signal", "all_way", "stop", "yield" or "none"
    centre: np.ndarray = field(default_factory=lambda: np.zeros(2))
    crossings: set[int] = field(default_factory=set)  # OSM crossing nodes its paint stands for
    lane_walks: list[Arm] = field(default_factory=list)  # crosswalks over its turn lanes
    found: str = ""  # who knew its control: "lidar", "user" or "" (the map, photos, rules)


def group_nodes(links: Iterable[tuple[int, int]], nodes: Iterable[int]) -> list[tuple[int, ...]]:
    """The nodes of each intersection: connected by `links` (node pairs inside one)."""
    parent = {int(n): int(n) for n in nodes}

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in links:
        if a in parent and b in parent:
            parent[find(a)] = find(b)
    groups: dict[int, list[int]] = defaultdict(list)
    for n in sorted(parent):
        groups[find(n)].append(n)
    return [tuple(g) for g in groups.values()]


BESIDE_COS = 0.94  # a turn lane mapped as its own way runs within 20 degrees of its road ...
BESIDE_GAP_M = 6.0  # ... and this close to it, ...
BESIDE_LOOK_M = (20.0, 35.0)  # ... this far from the junction


def _beside(link: Leg, arm: Arm) -> bool:
    """Whether a turning lane's way runs alongside the arm's carriageways (a turn bay with
    its own line on the map, not a roadway round an island)."""
    top = min(0.8 * link.length, *(0.8 * lg.length for lg in arm.legs))
    for d in {min(BESIDE_LOOK_M[0], top), min(BESIDE_LOOK_M[1], top)}:
        p, t, n = link.at(d)
        for lg in arm.legs:
            q = lg.at(d)
            gap = abs(float((p - q[0]) @ n)) - link.half(d) - lg.half(d)
            if float(t @ q[1]) > BESIDE_COS and gap < BESIDE_GAP_M:
                return True
    return False


def make_arms(legs: Sequence[Leg]) -> list[Arm]:
    """The legs grouped into arms: an arriving and a leaving one-way carriageway of the same
    road that run alongside each other are one arm, and so are the turn lanes mapped as ways
    of their own beside them."""
    left = list(range(len(legs)))
    arms = []
    while left:
        i = left.pop(0)
        a = legs[i]
        mate, best = None, PAIR_COS
        if a.oneway:
            for k in left:
                b = legs[k]
                if not b.oneway or b.approach == a.approach:
                    continue
                # The same road; or both without a name: a plaza's divided entrance.
                if not (a.key & b.key or (not a.key and not b.key and a.highway == b.highway)):
                    continue
                if a.highway.endswith("_link") != b.highway.endswith("_link"):
                    continue
                cos = float(a.direction @ b.direction)
                if cos > best:
                    mate, best = k, cos
        if mate is None:
            arms.append(Arm([a]))
        else:
            left.remove(mate)
            arms.append(Arm([a, legs[mate]]))
    roads = [a for a in arms if not a.link]
    out = list(roads)
    for a in arms:
        if a.link:
            host = next((r for r in roads if a.legs[0].model is not None
                         and _beside(a.legs[0], r)), None)  # fmt: skip
            if host is None:
                out.append(a)
            else:
                host.legs += a.legs
    return out


# --------------------------------------------------------------------------------------------
# Control
# --------------------------------------------------------------------------------------------


def through_pair(arms: Sequence[Arm]) -> tuple[int, int] | None:
    """The two arms that are the through road: the highest class, then the same street name,
    then the straightest. Without an opposed pair (a Y), the most opposed one."""
    best = None
    for a in range(len(arms)):
        for b in range(a + 1, len(arms)):
            cos = float(arms[a].direction @ arms[b].direction)
            rank = min(highway_rank(arms[a].highway), highway_rank(arms[b].highway))
            key = (
                cos <= OPPOSITE_COS,
                rank if cos <= OPPOSITE_COS else 0,
                bool(arms[a].key & arms[b].key),
                -cos,
            )
            if best is None or key > best[0]:
                best = (key, (a, b))
    return None if best is None else best[1]


def road_divides(arms: Sequence[Arm]) -> bool:
    """Whether a two-way road just splits here into its two one-way carriageways (or round an
    island): one arriving and one leaving one-way leg on the same side. Not an intersection."""
    ones = [a for a in arms if len(a.legs) == 1 and a.legs[0].oneway]
    if len(arms) != 3 or len(ones) != 2 or ones[0].approach == ones[1].approach:
        return False
    return float(ones[0].direction @ ones[1].direction) > 0.0


def _rejoins(arms: Sequence[Arm]) -> bool:
    """Whether a street only meets a one-way piece of itself (the far side of an island, a
    bypass): nobody crosses, and there is no other road to stop for."""
    return (len(arms) == 3 and bool(frozenset.intersection(*(a.key for a in arms)))
            and any(len(a.legs) == 1 and a.legs[0].oneway for a in arms))  # fmt: skip


def decide_control(
    arms: Sequence[Arm],
    node_evidence: Collection[str] = (),
    *,
    urban: bool = False,
    infer_signals: bool = True,
) -> str:
    """Set every arm's `ctrl` ("signal", "stop", "yield", None), `all_way` and `source`, and
    return the intersection's kind. `node_evidence`: what is mapped on its nodes themselves;
    `infer_signals`: a town junction of arterials without data gets signals (`signalized`).

    The rules, for the whole intersection:

    1. Signals mapped or photographed on any part: every arm is signalized (a channelized
       turn lane or ramp without its own signal yields).
    2. A stop on two different roads, on the through road, or `stop=all`: an all-way stop.
    3. A stop (or nothing) on the minor road only: the minor road stops, on both sides.
    4. Fewer than three public roads (a private or commercial entrance, a window street), or a
       road that only divides (`road_divides`). Nothing, except what is mapped on an arm."""
    for a in arms:
        a.ctrl, a.all_way, a.source = None, False, "rule"
    ev = set(node_evidence).union(*(a.evidence for a in arms)) if arms else set()
    main = [a for a in arms if a.public and not a.link and (a.evidence or not a.window)]

    def put(arm: Arm, ctrl: str, all_way: bool = False) -> None:
        arm.ctrl, arm.all_way = ctrl, all_way
        arm.source = "osm" if arm.evidence or node_evidence else "rule"

    for a in arms:  # turning roadways yield unless something else is mapped on them
        if a.link and a.public and len(arms) >= 3:
            put(a, "stop" if a.evidence & {"stop", "minor", "all_way"} else "yield")

    def signals() -> str:
        for a in arms:
            if not a.link or "signal" in a.evidence or len(main) < 3:
                put(a, "signal")
        return "signal"

    if "signal" in ev and len(arms) >= 3:
        return signals()
    stops = {"stop", "all_way", "minor"}
    if len(main) < 3:
        for a in arms:
            if a.link:
                continue
            if a.evidence & stops:
                put(a, "stop")
            elif "yield" in a.evidence:
                put(a, "yield")
        kinds = {a.ctrl for a in arms if not a.link}
        return "stop" if "stop" in kinds else "yield" if "yield" in kinds else "none"

    if road_divides(main) and not any(a.evidence & (stops | {"yield"}) for a in main):
        return "none"
    if _rejoins(main) and not any(a.evidence & (stops | {"yield"}) for a in main):
        return "none"
    pair = through_pair(main)
    through = [main[k] for k in pair]
    minor = [a for a in main if not any(a is t for t in through)]
    seen = [a for a in main if a.evidence & stops]
    service = [a for a in arms if not a.public]
    all_way = bool(ev & {"all_way"})
    if not all_way and any(any(a is t for t in through) for a in seen):
        if len(seen) == 1 and len(main) == 3:
            # One stop, on what looks like the through road: where the other two arms are one
            # street that bends here, the stop is the third road's.
            other = [a for a in main if a is not seen[0]]
            all_way = not (other[0].key & other[1].key)
            through, minor = (other, seen) if not all_way else (through, minor)
        elif len(main) == 4 and not any(any(a is m for m in minor) for a in seen):
            r_through = min(highway_rank(a.highway) for a in through)
            r_minor = min(highway_rank(a.highway) for a in minor)
            if r_minor >= r_through:  # equal roads: the one with the stops is the minor one
                through, minor = minor, through
            else:
                all_way = True
        else:
            all_way = True
    if all_way:
        for a in main:
            put(a, "stop", True)
        for a in service:
            if a.evidence & stops:
                put(a, "stop", True)
        return "all_way"
    yields = [a for a in main if "yield" in a.evidence]
    if not seen and not yields and "stop" not in ev and "minor" not in ev and infer_signals:
        if urban and any(
            signalized(a.highway, [b.highway for b in main if b is not a and not (
                any(a is t for t in through) and any(b is t for t in through))])
            for a in main
        ):  # fmt: skip
            return signals()
    for a in minor:
        put(a, "yield" if "yield" in a.evidence and not a.evidence & stops else "stop")
    for a in through:
        if "yield" in a.evidence:
            put(a, "yield")
    for a in service:
        if a.evidence & stops:
            put(a, "stop")
    return "stop"


# --------------------------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------------------------


def _clear(leg: Leg, obstacle: shapely.Geometry, gap_m: float) -> float:
    """How far along the leg both edges of its carriageway are clear of `obstacle`: past the
    last touch that is not followed by `gap_m` of free road."""
    reach = min(CROSS_SCAN_M, leg.length)
    if obstacle.is_empty or reach <= 0:
        return 0.0
    ds = np.arange(0.0, reach + 1e-9, CROSS_STEP_M)
    pts = []
    for d in ds:
        p, _, n = leg.at(float(d))
        h = leg.half(float(d)) - 0.05
        pts.append((p + n * h, p, p - n * h))
    q = np.array(pts).reshape(-1, 2)
    hit = shapely.contains_xy(obstacle, q[:, 0], q[:, 1]).reshape(-1, 3).any(1)
    last = -1
    for i in np.flatnonzero(hit).tolist():
        if last >= 0 and ds[i] - ds[last] > gap_m:
            break
        if last < 0 and ds[i] > gap_m:
            break
        last = i
    return 0.0 if last < 0 else float(min(ds[last] + CROSS_STEP_M, reach))


def _station_at(leg: Leg, origin: np.ndarray, axis: np.ndarray, t: float) -> float | None:
    """The distance d along the leg where its centre line is `t` along `axis`; None beyond
    its end."""
    lo, hi = 0.0, min(leg.length, CROSS_SCAN_M + 30.0)
    ds = np.arange(lo, hi + 1e-9, 0.5)
    if len(ds) < 2:
        return None
    v = np.array([(leg.at(float(d))[0] - origin) @ axis for d in ds])
    up = np.flatnonzero((v[:-1] <= t) & (v[1:] > t))
    if not len(up):
        return None
    i = int(up[0])
    return float(ds[i] + (t - v[i]) / max(v[i + 1] - v[i], 1e-9) * 0.5)


STOP_LINE_LEAST_M = 0.45  # between a crosswalk and its stop line
STOP_LEAN_MOST, STOP_LEAN_NEAR_M = 0.12, 4.0


def _with_its_crosswalk(arm: Arm, photo) -> None:
    """Right behind a white crosswalk the stop line lies parallel to it. Read off by more, a car
    or a worn end of the line has tilted it: the crosswalk is the longer one of the two."""
    lean, at = arm.stop_lean
    near = photo.stop - photo.at < STOP_LEAN_NEAR_M
    if photo.kind not in PAVED_WALKS and near and abs(lean - photo.lean) > STOP_LEAN_MOST:
        arm.stop_lean = (photo.lean, at)


def _past_the_end(leg: Leg, origin: np.ndarray, axis: np.ndarray, t: float) -> float | None:
    """As `_station_at`, also past the end of a very short street, as far as that runs on
    straight: the map's line can begin a few metres from the corner, before the paint."""
    d = _station_at(leg, origin, axis, t)
    if d is None and leg.length < CROSS_SCAN_M:
        d = leg.length + t - float((leg.at(leg.length)[0] - origin) @ axis)
    return d


def _no_crosswalk(reads: Sequence[object | None]) -> list[bool]:
    """Which arms of a signal have no crosswalk by the photo (`reads`, one `Mouth` per arm).
    It must be readable there: the paint of another arm's crosswalk shows. Where no arm shows
    one, worn paint or brick is as likely as none, so all of them must be bare up to their
    stop lines. Next to two crosswalks of brick a bare arm has one that is worn or asphalted."""
    got = [r for r in reads if r is not None]
    if sum(r.kind == "brick" for r in got) > 1:
        return [False] * len(reads)
    if any(r.kind is not None for r in got):
        return [r is not None and r.likely_clear for r in reads]
    bare = [r.clear and r.scores[1] < BARE_PAIR for r in got]
    sure = len(got) > 1 and all(bare) and any(r.stop is not None for r in got)
    return [sure and r is not None for r in reads]


LOCAL_STREETS = frozenset(("residential", "living_street", "unclassified", "service"))


STOP_WALK_SURE, STOP_WALK_BARS = 0.13, 0.10  # of `photo_road.Mouth.scores`: its stop line, its bars
STOP_WALK_M = (1.9, 4.0)  # from the crosswalk's middle to the stop line behind it


def _walk_before_the_line(read) -> bool:
    """Whether the crosswalk in the photo (`photo_road.Mouth`) of a stop sign's street is one:
    a clear stop line stands right behind it. What else looks like two lines there (the gutter of
    the crossed road, a driveway's edge, a car) has none, or not in that place."""
    if read.kind is None or read.at is None or read.stop is None:
        return False
    if read.kind == "ladder" and read.scores[0] < STOP_WALK_BARS:
        return False
    lo, hi = STOP_WALK_M
    return read.scores[3] >= STOP_WALK_SURE and lo <= read.stop - read.at <= hi


def _as_at_a_stop(read, local: bool):
    """What the photo showed (`photo_road.Mouth`) at a stop sign's street: its crosswalk, if that
    is sure, and its stop line, or that it has none. Where a tree hides the line, there is one
    unless all are `local` streets: hardly any has."""
    if read is None:
        return None
    line = StopLine() if read.line is None and local else read.line
    if _walk_before_the_line(read):
        return dataclasses.replace(read, brick=None)
    return dataclasses.replace(
        read, kind=None, at=None, lean=0.0, brick=None, stop=line.at if line else None,
        stop_lean=line.lean if line else 0.0, likely_clear=line is not None,
        scores=(*read.scores[:3], line.strength if line else 0.0),
    )  # fmt: skip


def lay_out(
    x: Intersection,
    obstacles: Mapping[int, shapely.Geometry],
    crossings: Sequence[tuple[int, np.ndarray, str]] = (),
    seen: Callable[[Arm], object | None] | None = None,
) -> None:
    """Place every arm's crosswalk and stop line. `obstacles[k]`: the roads arm k crosses;
    `crossings`: mapped crosswalks (node id, XZ, "zebra" / "lines", and the pattern where the
    map names it: it wins over the photo; None: paint unknown): one on an arm near the
    intersection is painted at the arm's standard place, or where it is mapped when that is
    farther out (a big corner radius). At signals every arm has one, in the pattern known of the
    others where nothing shows its own, unless the photo shows that it has none. `seen(arm)`:
    what the aerial photo shows (`photo_road.Mouth`, along the arm's axis), at signals and
    where drivers stop.

    The paint is square to the arm's axis (or leans as in the photo), at one distance for both
    carriageways of a divided road: the farther of their two clear points."""
    gap = 6.0 if len(x.nodes) == 1 else 35.0
    local = all(a.highway in LOCAL_STREETS for a in x.arms)
    bends = _route_turns(x.arms)
    unseen: list[Arm] = []  # at signals: crosswalks nothing tells the pattern of
    known: list[str] = []
    placed = []
    for k, arm in enumerate(x.arms):
        ds = [_clear(lg, obstacles[k], gap) for lg in arm.legs]
        # (as the road runs where the paint goes: a route that turns here still bends before,
        # and even there: its direction is the one past the bend)
        tang = [_past_bend(lg, d) if bends and lg.kind != "side" else
                lg.at(min(d + 4.0, lg.length))[1]
                for lg, d in zip(arm.legs, ds, strict=True)]  # fmt: skip
        axis = np.sum(tang, axis=0)
        axis /= max(float(np.linalg.norm(axis)), 1e-9)
        side = np.array([-axis[1], axis[0]])  # right of the axis (X east, Z south)
        o = np.asarray(x.centre, float)
        arm.axis, arm.origin = axis, o
        ts = []
        for lg, d in zip(arm.legs, ds, strict=True):
            p, _, n = lg.at(d)
            ts += [float((p + n * h - o) @ axis) for h in (lg.half(d), -lg.half(d))]
            lg.clear_s = lg.s0 + lg.sgn * d
        arm.clear_t = max(ts)
        photo = None
        if seen is not None and x.kind in ("signal", "all_way") and not arm.link:
            photo = seen(arm)
        elif seen is not None and arm.ctrl is not None and arm.approach and not arm.link:
            photo = _as_at_a_stop(seen(arm), local)
            line = photo.line if photo is not None else None
            arm.stop_colour = "white" if line is None else line.colour
        placed.append((arm, ds, o, axis, side, photo))
    reads = [p[-1] for p in placed]
    _brick_walks(placed)
    none_there = _no_crosswalk(reads) if x.kind == "signal" else [False] * len(reads)
    for (arm, ds, o, axis, side, photo), none, no_bars in zip(
        placed, none_there, _no_bars(reads), strict=True
    ):
        mapped, sure, at = None, None, []
        near = SIGNAL_CROSSING_NEAR_M if x.kind == "signal" else CROSSING_NEAR_M
        for nid, p, how, *marks in crossings:
            for lg, d in zip(arm.legs, ds, strict=True):
                v = p - lg.at(d)[0]
                along = float(v @ axis)
                if -2.0 <= along <= near and abs(float(v @ side)) < lg.half(d) + 1.0:
                    mapped = how or mapped
                    sure = marks[0] if marks and marks[0] else sure
                    at.append(float((p - o) @ axis))
                    x.crossings.add(nid)
        # (across the road, as `photo_road` was shown it)
        strip = sorted(float((lg.at(d)[0] + lg.at(d)[2] * h - o) @ side)
                       for lg, d in zip(arm.legs, ds, strict=True)
                       for h in (lg.half(d), -lg.half(d)))  # fmt: skip
        kind = "ladder" if arm_rules(arm, x.kind).crosswalk else mapped
        if photo is not None and photo.kind is not None:
            kind, arm.photo = photo.kind, "seen"
        elif none:
            kind, arm.photo = None, "none"
        elif kind == "ladder" and no_bars:
            kind = "lines"
        if sure == "zebra" and x.kind == "signal":
            sure = "ladder"  # mappers call both styles that; at signals bars have border lines
        # The map names the pattern itself; the photo, where it shows one, knows better.
        if sure is not None and not arm.link and arm.photo != "seen":
            kind, arm.photo = sure, "map" if arm.photo == "none" else arm.photo
        t_stop = arm.clear_t + STOP_BAR_SETBACK_M
        if kind is not None:
            t_std = arm.clear_t + CROSSWALK_EDGE_M + CROSSWALK_LEN_M / 2
            t_far = max(t_std, float(np.median(at))) if at else t_std
            if arm.photo == "seen":
                back = BRICK_BACK_M if kind in PAVED_WALKS else 1.0 if x.kind == "signal" else 3.0
                # (one that leans goes on past the crossed road's line at its near end)
                back = max(back, abs(photo.lean) * (strip[-1] - strip[0]) / 2)
                t_far = float(np.clip(photo.at, t_std - back, t_std + 14.0))
            elif photo is not None and photo.stop is not None:  # right before its stop line
                back = STOP_LINE_SETBACK_M + (CROSSWALK_LEN_M + STOP_BAR_WIDTH_M) / 2
                back -= photo.stop_lean * (0.5 - STOP_READ_AT) * (strip[-1] - strip[0])
                t_far = float(np.clip(photo.stop - back, t_std - 1.5, t_std + 14.0))
            # Where it is mapped, unless the arm is too short for that (it splits just there).
            for t_cw in (t_far, t_std):
                there = arm.photo == "seen" and t_cw == t_far and len(arm.legs) == 1
                find = _past_the_end if there else _station_at
                d_cw = [find(lg, o, axis, t_cw) for lg in arm.legs]
                fits = all(
                    d is not None and (there or d + CROSSWALK_LEN_M / 2 <= lg.length)
                    for lg, d in zip(arm.legs, d_cw, strict=True)
                )
                if fits:
                    break
            if fits:
                arm.crosswalk, arm.crosswalk_t = kind, t_cw
                if x.kind == "signal" and not arm.link:
                    told = arm.photo == "seen" or sure is not None
                    (known if told else unseen).append(kind if told else arm)
                lat = []
                for lg, d in zip(arm.legs, d_cw, strict=True):
                    d = min(d, lg.length)
                    lg.crosswalk_s = lg.s0 + lg.sgn * d
                    p, _, n = lg.at(d)
                    lat += [float((p + n * h - o) @ side) for h in (lg.half(d), -lg.half(d))]
                arm.span = (min(lat), max(lat))
                t_stop = t_cw + CROSSWALK_LEN_M / 2 + STOP_LINE_SETBACK_M + STOP_BAR_WIDTH_M / 2
                if photo is not None and t_cw == t_far:
                    lean = photo.lean if arm.photo == "seen" else photo.stop_lean
                    arm.lean = arm.stop_lean = (lean, sum(arm.span) / 2.0)
                    if kind == "rainbow":
                        arm.crosswalk_wide = photo.rainbow.wide
                        arm.red_last = not photo.rainbow.red_first
        if photo is not None and photo.stop is not None:  # where the photo has it
            at = strip[0] + STOP_READ_AT * (strip[-1] - strip[0])
            here = arm.stop_lean[0] * (at - arm.stop_lean[1])
            first = arm.clear_t if arm.crosswalk is None else t_stop - STOP_LINE_SETBACK_M
            far = STOP_CLEAR_M if photo.scores[3] > STOP_CLEAR else STOP_SEEN_M
            if first < photo.stop - here < t_stop + far:
                t_stop, arm.stop_seen = photo.stop, True
                arm.stop_lean = (photo.stop_lean, at)
                if arm.crosswalk is not None and arm.photo == "seen":
                    _with_its_crosswalk(arm, photo)
                    t_stop = max(t_stop, first + STOP_LINE_LEAST_M + here)
        arm.unlined = ((not arm.public or x.kind not in ("signal", "all_way"))
                       and arm.crosswalk is None and photo is not None
                       and photo.likely_clear and photo.stop is None)  # fmt: skip
        for lg in arm.legs:
            lg.ctrl = arm.ctrl if lg.approach else None
            lg.all_way, lg.source = arm.all_way, arm.source
            if not lg.approach or arm.ctrl is None:
                continue
            there = arm.photo == "seen" and arm.stop_seen and len(arm.legs) == 1
            find = _past_the_end if there or arm.crosswalk is None else _station_at
            d = find(lg, o, axis, t_stop)
            if there and d is not None:
                d = min(d, lg.length - STOP_BAR_WIDTH_M)
            over = 0.0 if d is None else d + STOP_BAR_WIDTH_M - lg.length
            if arm.crosswalk is None and 0.0 < over < 1.7 and len(arm.legs) == 1:
                d, t_stop = d - over, t_stop - over  # a short street: a little nearer
                over = 0.0
            if d is None or over > 0.0:
                continue
            arm.stop_t = t_stop
            lg.stop_s = lg.s0 + lg.sgn * d
    if len(set(known)) == 1:  # a town paints all crosswalks of an intersection alike
        for arm in unseen:
            arm.crosswalk = known[0]


BARS_SURE_NOT = 0.045  # `photo_road.Mouth.scores`: a crosswalk with bars always shows more
PAVED_WALKS = ("brick", "rainbow")
BRICK_SURE, BRICK_PARTS = 0.02, 0.5  # of `photo_road.Brick`: no doubt about it ...
BRICK_FAINT = 0.004  # ... and worn away, where two others at the intersection are of brick
BRICK_BACK_M = 7.0  # it may lie this far before the rule's place
STOP_READ_AT = 0.22  # `read_mouth` gives the stop line's place this far across the road


def _no_bars(reads: Sequence[object | None]) -> list[bool]:
    """Which arms' crosswalks have no bars: worn lines are easily missed, bars never are. A town
    paints an intersection alike: beside others without bars it is a car that looks like some."""
    not_here = [r is not None and r.scores[0] < BARS_SURE_NOT for r in reads]
    alike = not any(r is not None and r.kind == "ladder" for r in reads)
    alike &= sum(not_here) >= 2 and sum(not_here) > 0.5 * len(reads)
    return [no or (alike and r is not None) for no, r in zip(not_here, reads, strict=True)]


def _brick_walks(placed: Sequence[tuple]) -> None:
    """Crosswalks of brick, red paving or in rainbow colours, where the photo shows them. A town
    paves all of an intersection alike: next to two sure ones a faint one counts too."""
    got = [(p[0], p[-1], p[-1].brick) for p in placed
           if p[-1] is not None and getattr(p[-1], "brick", None) is not None]  # fmt: skip
    got = [(a, r, b) for a, r, b in got if b.row > a.clear_t - 5.0]
    sure = [b.score > BRICK_SURE and b.parts > BRICK_PARTS for _, _, b in got]
    for (_, r, b), yes in zip(got, sure, strict=True):
        if yes or (sum(sure) > 1 and r.kind is None and b.score > BRICK_FAINT):
            r.kind, r.at, r.lean = "brick", b.row, b.slope
            if yes and r.rainbow is not None:
                r.kind, r.at, r.lean = "rainbow", r.rainbow.at, r.rainbow.lean
            r.clear = r.likely_clear = False


ROUTE_BEND_M = 14.0  # this far past the crossing road, the route's bend through a turn is over


def _past_bend(leg: Leg, d: float) -> np.ndarray:
    """The road's direction where the route has turned into it: at its straightest spot up to
    `ROUTE_BEND_M` past `d` (the next junction's bend can follow at once)."""
    at = np.arange(d + 2.0, min(d + ROUTE_BEND_M, leg.length) + 0.1, 1.0)
    if len(at) < 4:
        return leg.at(min(d + 4.0, leg.length))[1]
    t = np.array([leg.at(float(a))[1] for a in at])
    turn = 1.0 - (t[:-3] * t[3:]).sum(1)  # over 3 m
    return t[int(np.argmin(np.round(turn, 5))) + 1]


def _route_turns(arms: Sequence[Arm]) -> bool:
    """Whether the route turns off here: its line, and so its legs, bend through the corner."""
    way = [lg.direction for a in arms for lg in a.legs if lg.kind != "side"]
    return len(way) == 2 and float(way[0] @ way[1]) > -0.85


def _rect(
    o, axis, t0: float, t1: float, a0: float, a1: float, lean: tuple[float, float] = (0.0, 0.0)
) -> shapely.Polygon:
    """From `t0` to `t1` along `axis` and `a0` to `a1` to its right; with a `lean` (metres
    farther out per metre to the right of the second number) its long sides are slanted."""
    side = np.array([-axis[1], axis[0]])
    return shapely.Polygon([o + axis * (t + lean[0] * (a - lean[1])) + side * a
                            for t, a in ((t0, a0), (t1, a0), (t1, a1), (t0, a1))])  # fmt: skip


def crosswalk_polygons(arm: Arm, pavement: shapely.Geometry) -> list[shapely.Geometry]:
    """The arm's crosswalk on `pavement`, in one straight line over all its carriageways and on
    to the curbs, where the corners' curves have already widened the road: two lines ("lines"),
    bars ("zebra"), both ("ladder") or the whole band (`PAVED_WALKS`)."""
    if arm.crosswalk_t is None:
        return []
    o, axis, t = arm.origin, arm.axis, arm.crosswalk_t
    a0, a1 = arm.span
    h, lean = arm.crosswalk_wide / 2, arm.lean
    own = _rect(o, axis, t - h, t + h, a0, a1, lean)
    wide = _rect(o, axis, t - h, t + h, a0 - CORNER_WIDENS_M, a1 + CORNER_WIDENS_M, lean)
    parts = shapely.get_parts(wide.intersection(pavement))
    pavement = shapely.union_all([p for p in parts if p.intersection(own).area > 0.01])
    if not pavement.is_empty:
        lat = (shapely.get_coordinates(pavement) - o) @ np.array([-axis[1], axis[0]])
        a0, a1 = min(a0, float(lat.min())), max(a1, float(lat.max()))
    out = []
    if arm.crosswalk in PAVED_WALKS:
        out.append(_rect(o, axis, t - h, t + h, a0, a1, lean).intersection(pavement))
    if arm.crosswalk in ("ladder", "lines"):
        for t0 in (t - h, t + h - CROSSWALK_LINE_M):
            line = _rect(o, axis, t0, t0 + CROSSWALK_LINE_M, a0, a1, lean)
            out.append(line.intersection(pavement))
    if arm.crosswalk in ("ladder", "zebra"):
        n = max(1, int((a1 - a0 + ZEBRA_GAP_M) // (ZEBRA_BAR_M + ZEBRA_GAP_M)))
        used = n * ZEBRA_BAR_M + (n - 1) * ZEBRA_GAP_M
        for b in range(n):
            lo = a0 + (a1 - a0 - used) / 2 + b * (ZEBRA_BAR_M + ZEBRA_GAP_M)
            bar = _rect(o, axis, t - h, t + h, lo, lo + ZEBRA_BAR_M, lean)
            cut = bar.intersection(pavement)
            if cut.area > 0.5 * bar.area:  # no slivers at a curb or a median
                out.append(cut)
    return [g for g in out if not g.is_empty]


LANDING_M = 0.8  # the concrete at a crosswalk's end, beyond the crosswalk on both sides
LANDING_REACH_M = 9.0  # ... and out from the road's edge: past the corner's curve and the grass
CORNER_R_M = 8.0  # the corner itself, where the two crosswalks meet beyond the curb or on it
CORNER_ANGLES = (30.0, 150.0)  # degrees between two arms that have a corner between them


def corner_ground(x: Intersection) -> shapely.Geometry:
    """Where the ground beside the curb is concrete, not grass: at each end of a crosswalk and,
    with traffic lights, the whole corner from one crosswalk to the next."""
    arms = [a for a in x.arms if a.crosswalk_t is not None and a.axis is not None]
    h = CROSSWALK_LEN_M / 2 + LANDING_M
    out = [_rect(a.origin, a.axis, a.crosswalk_t - h, a.crosswalk_t + h,
                 a.span[0] - LANDING_REACH_M, a.span[1] + LANDING_REACH_M, a.lean)
           for a in [*arms, *x.lane_walks]]  # fmt: skip
    past = [_rect(a.origin, a.axis, a.crosswalk_t + h, a.crosswalk_t + h + 60.0,
                  a.span[0] - 15.0, a.span[1] + 15.0, a.lean) for a in arms]  # fmt: skip
    ground = shapely.union_all(out).difference(shapely.union_all(past))
    out = [ground]
    if x.kind == "signal":
        for i, a in enumerate(arms):
            for b in arms[i + 1 :]:
                angle = math.degrees(math.acos(float(np.clip(a.axis @ b.axis, -1.0, 1.0))))
                if not CORNER_ANGLES[0] < angle < CORNER_ANGLES[1]:
                    continue
                if any(c is not a and c is not b and _between(c.axis, a.axis, b.axis)
                       for c in x.arms if c.axis is not None):  # fmt: skip
                    continue  # another road lies between them
                reach = 4.0 * (a.crosswalk_t + b.crosswalk_t)
                parts = []
                for p, q in ((a, b), (b, a)):
                    right = float(np.array([-p.axis[1], p.axis[0]]) @ q.axis) > 0
                    lo, hi = (p.span[1], reach) if right else (-reach, p.span[0])
                    grow = CORNER_WIDENS_M  # the span's end may lie a little off the curb
                    lo, hi = (lo - grow, hi) if right else (lo, hi + grow)
                    parts.append(
                        _rect(p.origin, p.axis, -reach, p.crosswalk_t + h, lo, hi, p.lean))
                out.append(parts[0].intersection(parts[1]))
                # Where the two crosswalks' middles meet.
                m = np.array([a.axis, b.axis])
                r = [a.crosswalk_t + a.axis @ a.origin, b.crosswalk_t + b.axis @ b.origin]
                at = shapely.Point(np.linalg.solve(m, r))
                out.append(at.buffer(CORNER_R_M, quad_segs=8))
    return shapely.union_all(out)


def _between(c: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
    """Whether direction `c` lies in the (smaller) angle between `a` and `b`."""
    ab = a[0] * b[1] - a[1] * b[0]
    ac, cb = a[0] * c[1] - a[1] * c[0], c[0] * b[1] - c[1] * b[0]
    return ac * ab > 0 and cb * ab > 0


def _room_beside(arm: Arm, edge: float, inner: float, w: float, pavement) -> float:
    """How far (0 to CORNER_WIDENS_M) the stop line can grow from its end `edge` away from
    `inner` with both its long edges still on the pavement: a square end, not a point."""
    side = np.array([-arm.axis[1], arm.axis[0]])
    way = 1.0 if edge > inner else -1.0
    room = CORNER_WIDENS_M
    for t in (arm.stop_t - w, arm.stop_t + w):
        lean, mid = arm.stop_lean
        p = arm.origin + arm.axis * (t + lean * (edge - mid)) + side * (edge - way * 0.1)
        along = side + arm.axis * lean
        ray = shapely.LineString([p, p + along * way * (CORNER_WIDENS_M + 0.1)])
        first = [g for g in shapely.get_parts(ray.intersection(pavement))
                 if g.distance(shapely.Point(p)) < 0.02]  # fmt: skip
        room = min(room, max((g.length for g in first), default=0.0) - 0.1 - 0.05)
    return max(room, 0.0)


def _to_the_centre(lg: Leg, d: float, span: tuple[float, float], right_hand: bool):
    """The arriving lanes' `span` at the stop line `d` metres out, up to the centre line as the
    photo shows it farther back: in the last metres before the intersection it shows none."""
    if lg.lanes is None or not lg.lanes.lines or lg.oneway:
        return span
    k = 1 if (lg.sgn < 0) == right_hand else 0  # the end at the centre
    back = [lg.approach_span(d + q, right_hand) for q in (4.0, 6.0, 8.0) if d + q < lg.length]
    if len(back) < 3:
        return span
    c = float(np.median([s[k] for s in back]))
    return (span[0], max(c, span[0] + 1.0)) if k else (min(c, span[1] - 1.0), span[1])


def stop_line_polygons(
    arm: Arm, right_hand: bool = True, pavement: shapely.Geometry | None = None,
    bays: shapely.Geometry | None = None,
) -> list[shapely.Geometry]:  # fmt: skip
    """The stop line across the arriving lanes, parallel to the crosswalk; on `pavement`, up to
    the right curb where the corner's curve has already widened the road, and over the turn
    lanes (`bays`: asphalt between a divided road's halves) to the median."""
    if arm.stop_t is None or arm.unlined:
        return []
    side = np.array([-arm.axis[1], arm.axis[0]])
    out = []
    for lg in arm.legs:
        if lg.stop_s is None:
            continue
        d = (lg.stop_s - lg.s0) * lg.sgn
        sp = lg.approach_span(d, right_hand)
        if sp is None:
            continue
        lo, hi = _to_the_centre(lg, d, sp, right_hand)
        hw = lg.half(d)
        lo += 0.2 if lo > -hw + 0.05 else 0.05  # clear of the centre line; up to the curb
        hi -= 0.2 if hi < hw - 0.05 else 0.05
        p, _, n = lg.at(d)
        a = sorted(float((p + n * v - arm.origin) @ side) for v in (lo, hi))
        w = STOP_BAR_WIDTH_M / 2
        bar = _rect(arm.origin, arm.axis, arm.stop_t - w, arm.stop_t + w, *a, arm.stop_lean)
        if pavement is not None:  # the drivers' right is the left of the axis (they arrive)
            more = _room_beside(arm, *(a if right_hand else a[::-1]), w, pavement)
            a = [a[0] - more, a[1]] if right_hand else [a[0], a[1] + more]
            if bays is not None and arm.divided:
                a = _over_bay(arm, a, 1 if right_hand else 0, w, bays)
            bar = _rect(arm.origin, arm.axis, arm.stop_t - w, arm.stop_t + w, *a, arm.stop_lean)
        out.append(bar)
    return out


BAY_REACH_M = 9.0


def _over_bay(arm: Arm, a: list[float], end: int, w: float, bays: shapely.Geometry):
    """The stop line `a` (its two ends) with the end at the median moved over the turn lane."""
    way = 1.0 if end else -1.0
    lo, hi = sorted((a[end] - way * 0.3, a[end] + way * BAY_REACH_M))
    strip = _rect(arm.origin, arm.axis, arm.stop_t - w, arm.stop_t + w, lo, hi, arm.stop_lean)
    side = np.array([-arm.axis[1], arm.axis[0]])
    t = arm.stop_t + arm.stop_lean[0] * (a[end] - arm.stop_lean[1])
    tip = arm.origin + arm.axis * t + side * a[end]
    for p in shapely.get_parts(strip.intersection(bays)):
        if p.geom_type == "Polygon" and p.distance(shapely.Point(tip)) < 0.6:
            v = (shapely.get_coordinates(p) - arm.origin) @ side * way
            top = float(v.max()) - 0.1
            if top > a[end] * way:
                a = [a[0], top * way] if end else [top * way, a[1]]
    return a


MEDIAN_LONG_M, MEDIAN_WIDE_M = 8.0, 3.5


def medians_of(islands: shapely.Geometry) -> list[shapely.Geometry]:
    """The long narrow ones of the raised `islands`: traffic goes the other way past them (past
    a corner's island it turns)."""
    out = []
    for p in shapely.get_parts(islands):
        if p.geom_type != "Polygon" or p.area < 1.0:
            continue
        long = 0.5 * float(p.exterior.length)
        if long > MEDIAN_LONG_M and p.area / long < MEDIAN_WIDE_M:
            out.append(p)
    return out


def past_median(p: np.ndarray, right: np.ndarray, medians: Sequence, reach: float = 7.0) -> float:
    """How far to the drivers' `right` of `p` the far side of a median lies, 0 without one in
    the way: what is painted there is on the wrong side of it."""
    ray = shapely.LineString([p, np.asarray(p, float) + np.asarray(right, float) * reach])
    hits = [shapely.get_coordinates(ray.intersection(m)) for m in medians if m.intersects(ray)]
    return max((float(((h - p) @ right).max()) for h in hits if len(h)), default=0.0)


def this_side(bars: Sequence, arm: Arm, medians: Sequence, right_hand: bool = True) -> list:
    """An arm's stop lines without what lies past its median."""
    right = np.array([arm.axis[1], -arm.axis[0]]) * (1.0 if right_hand else -1.0)
    out = []
    for bar in bars:
        near = [m for m in medians if m.intersects(bar)]
        if not near:
            out.append(bar)
            continue
        parts = [g for g in shapely.get_parts(bar.difference(shapely.union_all(near).buffer(0.1)))
                 if g.geom_type == "Polygon" and g.area > 0.05]  # fmt: skip
        mine = [g for g in parts
                if not past_median(shapely.get_coordinates(g.centroid)[0], right, near, 15.0)]
        out += mine or parts
    return out


def nose_cut(arm: Arm) -> shapely.Geometry:
    """The ground of a divided arm between the intersection and `NOSE_GAP_M` behind its
    crosswalk (or the crossing road's edge), where no raised median may stand."""
    if not arm.divided or arm.axis is None:
        return shapely.Polygon()
    t1 = arm.clear_t + NOSE_GAP_M
    if arm.crosswalk_t is not None:
        t1 = arm.crosswalk_t + CROSSWALK_LEN_M / 2 + NOSE_GAP_M
    side = np.array([-arm.axis[1], arm.axis[0]])
    lat = []
    for lg in arm.legs:
        d = _station_at(lg, arm.origin, arm.axis, t1)
        p = lg.at(d if d is not None else min(lg.length, t1))[0]
        lat.append(float((p - arm.origin) @ side))
    return _rect(arm.origin, arm.axis, min(0.0, t1), t1, min(lat), max(lat))


REFUGE_SIDE_M = 6.0


def box_of(x: Intersection) -> shapely.Geometry:
    """The middle of an intersection, between the mouths of its arms: no island stands there."""
    at = [a.origin + a.axis * a.clear_t for a in x.arms if a.axis is not None]
    return shapely.MultiPoint(at).convex_hull if len(at) > 2 else shapely.Polygon()


THROUGH_DEG = (150.0, 212.0)  # between two arms with no road between them: one straight side
SIDE_BAND_M = 7.0
TAPER = 5.0  # a road gets a metre wider over this many along it, at least
TAPER_MOST_M = 14.0  # ... reaching this far into each arm


def through_sides(x: Intersection, pavement: shapely.Geometry | None = None) -> list[np.ndarray]:
    """The sides of an intersection where no road leaves, each as the line (K, 2) its curb
    follows from one arm's mouth to the next: straight, or one even bend. It begins and ends
    on the edge of the `pavement` as built."""
    arms = [a for a in x.arms if a.axis is not None]
    arms.sort(key=lambda a: math.atan2(a.axis[1], a.axis[0]))
    out = []
    for i, a in enumerate(arms):
        b = arms[(i + 1) % len(arms)]
        if a is b:
            continue
        gap = math.degrees(math.atan2(b.axis[1], b.axis[0]) - math.atan2(a.axis[1], a.axis[0]))
        if not THROUGH_DEG[0] <= gap % 360.0 <= THROUGH_DEG[1]:
            continue
        ends = []
        mouths = [a.clear_t if a.crosswalk_t is None else max(a.crosswalk_t, a.clear_t)
                  for a in (a, b)]  # fmt: skip
        jump = abs(abs(a.span[1]) - abs(b.span[0]))
        more_t = float(np.clip(0.5 * (TAPER * jump - sum(mouths)), 3.0, TAPER_MOST_M))
        for arm, lat, t in ((a, a.span[1], mouths[0]), (b, b.span[0], mouths[1])):
            side = np.array([-arm.axis[1], arm.axis[0]])
            t += more_t if pavement is not None else 0.0
            at = []
            for more in (0.0, 4.0):
                c = arm.origin + arm.axis * (t + more)
                if pavement is None:
                    at.append(c + side * lat)
                    continue
                way = 1.0 if lat > 0 else -1.0
                ray = shapely.LineString([c, c + side * way * (abs(lat) + 5.0)])
                on = [g for g in shapely.get_parts(ray.intersection(pavement))
                      if g.distance(shapely.Point(c + side * (lat - way * 1.5))) < 1.0]  # fmt: skip
                if on:
                    far = max(shapely.get_coordinates(on[0]), key=lambda v: abs((v - c) @ side))
                    at.append(np.asarray(far))
            if len(at) < 2:
                break
            along = at[1] - at[0]
            along = along / max(float(np.hypot(*along)), 1e-9)
            ends.append((at[0], along if along @ arm.axis > 0.9 else arm.axis))
        if len(ends) < 2:
            continue
        (p, da), (q, db) = ends
        far = float(np.hypot(*(q - p)))
        if far < 4.0:
            continue
        u = np.linspace(0.0, 1.0, max(int(far), 8))[:, None]
        # (a cubic that leaves along one arm's edge and comes in along the other's)
        out.append((2 * u**3 - 3 * u**2 + 1) * p + (u**3 - 2 * u**2 + u) * far * -da
                   + (3 * u**2 - 2 * u**3) * q + (u**3 - u**2) * far * db)  # fmt: skip
    return out


def refuge_cut(arm: Arm) -> shapely.Geometry:
    """`nose_cut` for the island in the middle of a two-way arm."""
    if arm.divided or arm.axis is None:
        return shapely.Polygon()
    t1 = arm.clear_t + NOSE_GAP_M
    if arm.crosswalk_t is not None:
        t1 = arm.crosswalk_t + CROSSWALK_LEN_M / 2 + NOSE_GAP_M
    return _rect(arm.origin, arm.axis, min(0.0, t1), t1, -REFUGE_SIDE_M, REFUGE_SIDE_M)


ARROW_SETBACK_M = 6.0
ARROW_LEN_M = 4.2
ARROW_SHAFT_M = 0.2
ARROW_REPEAT_M = 28.0  # a turn lane's arrow is painted again this far back
TURN_SOLID_M = 170.0  # a longer solid line is a bus or bicycle lane's
LEFT_SOLID_M = 15.0  # a left-turn lane's line is solid so far back from the stop line,
LEFT_SURE_M = 35.0  # ... or so far, whatever the count of the lanes that go on says
RIGHT_SOLID_M = 25.0  # a right-turn lane's,
RIGHT_MORE_M = 8.0  # ... and so much farther than the lines between the lanes that go on


def _ways_on(x: Intersection, lg: Leg) -> dict[str, list[Leg]]:
    """The legs traffic arriving on `lg` may leave by: "left", "straight" and "right"."""
    t = -lg.direction
    out: dict[str, list[Leg]] = {"left": [], "straight": [], "right": []}
    for o in (o for a in x.arms for o in a.legs):
        if o is lg or (o.oneway and o.approach):
            continue
        ahead = float(o.direction @ t)
        side = float(o.direction[0] * t[1] - o.direction[1] * t[0])  # + left (Z is south)
        if ahead > 0.75:
            out["straight"].append(o)
        elif ahead > -0.75:
            out["left" if side > 0 else "right"].append(o)
    return out


def turn_mids(turns: Sequence[str], near: Sequence[float], there: Sequence[float]) -> list[float]:
    """Where the outer lanes with these `turns` (at `near`) lie farther back, where the road has
    the lanes `there`, maybe one less: NaN for a lane that is not in its place there."""
    out = [math.nan] * len(turns)
    if len(there) == len(turns):
        return list(there)
    for k in (0, -1):
        if turns[k] and len(there) and abs(there[k] - near[k]) < 1.5:
            out[k] = there[k]
    return out


def seen_turns(x: Intersection, lg: Leg, end: float) -> tuple[tuple[str, ...], float]:
    """`turn:lanes` of the lanes arriving on `lg` at its stop line (station `end`) where the
    map has none: an outer lane is for turning only if its line is solid in the photo, a road
    leads off to that side and the road ahead goes on with fewer lanes. With how far back that
    line is solid; ((), 0) if no lane is, or it may be for going straight as well."""
    none = ((), 0.0)
    if lg.lanes is None or lg.model is None or not lg.lanes.lines:
        return none
    solid = lg.lanes.solid_back(lg.model.s, end, lg.sgn < 0)
    n = len(solid) + 1
    if n < 2 or max(solid) < LEFT_SOLID_M:
        return none
    to = _ways_on(x, lg)
    on = 0  # lanes that go on
    for o in to["straight"]:
        if o.lanes is not None and o.model is not None and o.length > 30.0:
            i = o.model.index_at(o.s0 + o.sgn * min(40.0, 0.7 * o.length))
            on = max(on, len(o.lanes.lane_centres(i, o.sgn > 0)))
    inner = max(solid[1:-1], default=min(solid) if n == 3 else 0.0)
    left, right = (far if far <= TURN_SOLID_M else 0.0 for far in (solid[0], solid[-1]))
    if n == 2 and to["straight"] and to["left"] and to["right"]:
        return none  # one line: it may be either lane's
    turns = [""] * n
    back = []
    if to["left"] and left >= (LEFT_SOLID_M if on < n else LEFT_SURE_M):
        turns[0] = "left"
        back.append(left)
    if to["right"] and right >= max(RIGHT_SOLID_M, inner + RIGHT_MORE_M) and (
            on < n - len(back) and (n > 2 or not back)):  # fmt: skip
        turns[-1] = "right"
        back.append(right)
    return (tuple(turns), min(back)) if back else none


def arrow_pieces(turn: str) -> list[np.ndarray]:
    """The convex pieces (K, 2) of a lane-use arrow, (metres ahead of its tail, metres to the
    left of the lane's middle): a straight shaft, or one that curves over to the side it
    points to (OTM Book 11). `turn`: "left", "straight", "right" or several joined by "_"."""
    parts = turn.split("_")
    ahead = "straight" in parts
    sides = [1.0 if p == "left" else -1.0 for p in parts if p in ("left", "right")]
    w, r, head = 0.5 * ARROW_SHAFT_M, 0.7, 0.75  # half the shaft, the bend's radius, the head
    bend = 1.0 if ahead else ARROW_LEN_M - r - 0.5  # the shaft is straight up to here
    end = ARROW_LEN_M - 1.2 if ahead else bend
    # One bend: the whole arrow is in the lane's middle, not its shaft.
    mid = -0.5 * sides[0] * (r + head - w) if len(sides) == 1 and not ahead else 0.0
    out = [np.array([(0, mid - w), (end, mid - w), (end, mid + w), (0, mid + w)])]
    if ahead:
        out.append(np.array([(end, mid - 0.4), (ARROW_LEN_M, mid), (end, mid + 0.4)]))
    phi = np.linspace(0.0, np.pi / 2, 7)
    for g in sides:
        inner = np.c_[bend + (r - w) * np.sin(phi), mid + g * (r - (r - w) * np.cos(phi))]
        outer = np.c_[bend + (r + w) * np.sin(phi), mid + g * (r - (r + w) * np.cos(phi))]
        out += [np.array([outer[k], outer[k + 1], inner[k + 1], inner[k]]) for k in range(6)]
        t = bend + r
        out.append(np.array([(t - 0.5, mid + g * r), (t + 0.5, mid + g * r),
                             (t, mid + g * (r + head))]))  # fmt: skip
    return out


ARROW_APART_M = 24.0  # no arrow by the rule this near one the photo shows in the same lane


def arrow_seen(
    seen: Sequence[tuple[np.ndarray, np.ndarray]], at, ahead, *,
    right: float = 2.0, left: float = 2.0, along: float = ARROW_APART_M,
) -> bool:  # fmt: skip
    """Whether one of the arrows the photo shows (`seen`: their tails and the way they are
    driven, unit XZ) is the one drawn at `at` for drivers going `ahead`: in the same lane, or up
    to `right` / `left` metres beside it."""
    ahead = np.asarray(ahead, float)
    for tail, way in seen:
        d = np.asarray(tail, float) - np.asarray(at, float)
        off = float(d[0] * ahead[1] - d[1] * ahead[0])  # + left (Z is south)
        if float(way @ ahead) > 0.7 and abs(float(d @ ahead)) < along and -right < off < left:
            return True
    return False


def arrow_polygons(turn: str, base: np.ndarray, ahead: np.ndarray) -> list[shapely.Polygon]:
    """A lane-use arrow (`furniture.marking_meshes` draws the same on the route) from its tail
    at `base`, pointing `ahead` (unit XZ, the direction of travel): `turn` "left",
    "straight", "right" or several joined by "_"."""
    left = np.array([ahead[1], -ahead[0]])
    return [shapely.Polygon(base + p[:, :1] * ahead + p[:, 1:] * left) for p in arrow_pieces(turn)]


def leg_direction(leg: Leg, d: float = 8.0) -> np.ndarray:
    """Unit XZ from the junction node to the leg's point `d` metres out."""
    p0, _, _ = leg.at(0.0)
    p1, t, _ = leg.at(min(d, leg.length))
    v = p1 - p0
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else t
