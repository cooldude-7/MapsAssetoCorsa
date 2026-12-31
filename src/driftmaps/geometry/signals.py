"""Ontario traffic signals: corner poles, short mast arms, two heads per approach, pedestrian
signals.

The furniture layer (`geometry.furniture`) asks `plan_signals` for every signalised junction on
the route and draws the result with `draw_pole`. Coordinates: AC world (X east, Y up, Z south).

**Which junctions.** A route junction (a route node with side roads, `route.stubs`) is
signalised when an OSM `highway=traffic_signals` node lies within `SIGNAL_NODE_M` of it (on
the junction or on any approach: Ontario mappers do both), or Mapillary saw a traffic light
(`object--traffic-light--*`) within `MLY_LIGHT_M`. Every approach of a signalised junction is
signalised (the side streets too: the user's Burlington check, 2026-10-16, found signals on the
route's two approaches only), and no stop or yield sign stands on any of them
(`plan_furniture` drops them).

**Layout.** As the street photos of Oakville and Burlington show it (Mapillary, about 60
approaches looked at), with the numbers of docs/research/intersections.md §4 ([TOR-SIG] City of
Toronto TTR 801.320, Location of Traffic Signal Equipment, 2012, after the Highway Traffic Act
s.124 and OTM Book 12):
- Two heads per approach, however many lanes it has (HTA s.124(20): at least two). The primary
  one is on the FAR right ([TOR-SIG] §3.6.1): a pole on the approach's far-right corner with a
  mast arm to the left, the head at its end over the outer through lane, up to
  `STANDARD_ARM_M` (7.6 m, [TOR-SIG] Tables 1-2) from the pole, longer (`MAX_ARM_M`) only where
  the head would hang outside the arriving lanes.
- The secondary head (§3.6.2) is on a pole in the far side's median when that road is divided
  and its median has room; else on the far-left corner, on the pole that stands there or one of
  its own, on a short arm towards the lanes where the corner is far from them. A corner more
  than `FAR_LEFT_M` from them (a wide road without room in its median) is of no use: the
  head hangs on the far-right pole.
- Heads: a yellow housing 0.36 x 1.10 m without a backplate, as Halton's are. Overhead heads:
  housing bottom `HEAD_CLEAR_M` (4.9 m, the standard; 4.5 m minimum) above the road, the arm
  `ARM_Y_M` above it; side-mounted heads: bottom `SIDE_HEAD_M`.
- Poles: galvanized steel, 9.1 m tall, at the corner `POLE_SETBACK_M` behind both curb
  lines; the furniture clearance (`geometry.clearance`) then moves them off the drivable
  surface (1 m behind its edge, §3.9: at least 1.0 m from the curb). Arms keep their direction
  (square to the approach) wherever the pole ends up.
- A street name sign (white on green, the furniture atlas's blades) on each mast arm between
  the pole and the head, naming the street the approach crosses.
- Pedestrian signals: at both ends of a crosswalk across every leg (centred 2.5 m beyond the
  crossing road's edge: a 3 m crosswalk 1 m out, intersections.md §3), a countdown head
  (bottom `PED_HEAD_M`, 2.75 m, §3.6.4) facing across the street, on the corner pole when one
  stands within `PED_SNAP_M` (3 m: push buttons within 3.0 m of the crosswalk, §3.9), else on
  a 3.9 m pedestrian post; each end also gets a push button at `BUTTON_M` (1.05 m; AODA
  accessible pedestrian signals: about 1.0-1.1 m, ASSUMED).
- Signals cannot change in AC: the approach the route arrives on and the one opposite show
  green, the streets that cross them red; pedestrian heads show the orange hand.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from driftmaps.ac.furniture_textures import name_tile, sign_tile, swatch_uv

__all__ = [
    "ARM_Y_M",
    "HEAD_CLEAR_M",
    "MAX_ARM_M",
    "MIN_ARM_M",
    "SignalApproach",
    "SignalPlan",
    "SignalPole",
    "approach_lanes",
    "arm_reach",
    "draw_pole",
    "head_places",
    "plan_intersections",
    "plan_junction",
    "plan_signals",
    "signalised",
]

SIGNAL_NODE_M = 40.0  # an OSM traffic_signals node this close to a route junction signals it
MLY_LIGHT_M = 30.0  # a Mapillary traffic light this close does too
POLE_SETBACK_M = 1.5  # corner poles stand this far behind both curb lines (before clearance)
STANDARD_ARM_M = 7.6  # the longest standard mast arm ([TOR-SIG] Tables 1-2)
MAX_ARM_M = 10.0  # ... where the head would hang beside the lanes otherwise (ASSUMED)
MIN_ARM_M = 4.5  # the shortest arm drawn
MEDIAN_POLE_M = 1.0  # a median pole stands this far left of the lanes beyond the junction
FAR_LEFT_M = 14.0  # a corner farther left of the lanes is out of a driver's sight
NEAREST_M = 13.0  # heads stand 12 m or more past the stop line (OTM Book 12, [TOR-SIG] 3.6.1)
HOST_SHIFT_M = 3.0  # a corner pole moves this far along to carry another approach's head
HOST_SPARE_M = 1.0  # ... and this much more: moving off the pavement can bring it back
STOP_BEHIND_M = 2.7  # the stop line's middle, behind the middle of a crosswalk
HEADS_APART_M = 4.0  # between the two heads of an approach, across
SIDE_ARM_M = (2.5, 6.0)  # arm of a far-left head: none for less than this, never longer
TURN_ARM_M = 1.2  # the bracket of a left-turn head, from its median pole
POLE_M = 9.1  # signal pole height above the ground (a 7.6 m arm's pole)
HEAD_CLEAR_M = 4.9  # bottom of an overhead head's housing above the road (>= 4.5 m)
ARM_Y_M = HEAD_CLEAR_M + 1.10 + 0.25  # the arm, above the road (head + hanger)
SIDE_HEAD_M = 4.9  # bottom of a pole-mounted head above the ground (>= 2.75 m)
PED_HEAD_M = 2.75  # bottom of a pedestrian head above the ground (>= 2.75 m)
PED_SNAP_M = 3.0  # a crosswalk end this close to a corner pole uses it
BUTTON_M = 1.05  # push button height
CROSSWALK_SETBACK_M = 2.5  # crosswalk centre this far beyond the crossing road's curb line
HEAD_W, HEAD_H, HEAD_D = 0.36, 1.10, 0.24  # 3-section 300 mm head housing
LANE_W = (2.8, 3.75)  # lane width clamp
_UP = np.array([0.0, 1.0, 0.0])


def _unit(v) -> np.ndarray:
    v = np.asarray(v, np.float64)[:2]
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _right(t: np.ndarray) -> np.ndarray:
    """The driver's right of travel direction t (XZ, X east, Z south: left = (t_z, -t_x))."""
    return np.array([-t[1], t[0]])


# --------------------------------------------------------------------------------------------
# Lanes
# --------------------------------------------------------------------------------------------


def _count(tags: Mapping[str, str], key: str) -> int | None:
    try:
        v = int(str(tags.get(key, "")).split(";")[0])
    except ValueError:
        return None
    return v if 1 <= v <= 8 else None


def _turns(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [lane.strip() for lane in str(value).split("|")]


def approach_turns(tags: Mapping[str, str], toward: bool | None) -> list[str] | None:
    """The `turn:lanes` values (left to right) of the lanes arriving on a way, or None."""
    if str(tags.get("oneway", "")) in ("yes", "1", "true", "-1"):
        return _turns(tags.get("turn:lanes"))
    tf, tb = _turns(tags.get("turn:lanes:forward")), _turns(tags.get("turn:lanes:backward"))
    if toward is None:
        return max((tf or [], tb or []), key=lambda t: sum("left" in x for x in t)) or None
    return tf if toward else tb


def approach_lanes(tags: Mapping[str, str], toward: bool | None) -> tuple[int, int]:
    """(through lanes, left-turn-only lanes) for traffic arriving at a junction on a way with
    these OSM `tags`. `toward` True: that traffic travels in the way's direction (OSM
    forward), False: against it, None: unknown (the busier direction is assumed). Through
    lanes are every lane that is not left-only or right-only (at least one); without
    `turn:lanes` all lanes are through lanes."""
    oneway = str(tags.get("oneway", "")) in ("yes", "1", "true", "-1")
    if oneway:
        n = _count(tags, "lanes") or 1
        turns = _turns(tags.get("turn:lanes"))
    else:
        fwd, bwd = _count(tags, "lanes:forward"), _count(tags, "lanes:backward")
        total = _count(tags, "lanes")
        tf, tb = _turns(tags.get("turn:lanes:forward")), _turns(tags.get("turn:lanes:backward"))
        if toward is None:
            n = max(fwd or 0, bwd or 0) or (max(1, total // 2) if total else 1)
            turns = max((tf or [], tb or []), key=lambda t: sum("left" in x for x in t)) or None
        else:
            n = (fwd if toward else bwd) or (max(1, total // 2) if total else 1)
            turns = tf if toward else tb
    if turns:
        n = len(turns)
        left = sum(1 for x in turns if "left" in x and "through" not in x and "right" not in x)
        right = sum(1 for x in turns if "right" in x and "through" not in x and "left" not in x)
        return max(1, n - left - right), left
    return n, 0


# --------------------------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------------------------


@dataclass
class SignalApproach:
    """One leg of a junction: `direction` points away from the junction along it; traffic
    arriving on it travels -direction. `half` is its half width (two-way: centreline to edge;
    one-way: half the carriageway); `oneway` +1 traffic leaves the junction only, -1 arrives
    only, 0 both; `on_route` True for the approaches that show green (module notes). A
    divided road's two carriageways merged into one leg (`_merge`) carry `extent`, the paved span
    across the leg (offsets right of the arriving traffic, from the junction centre's axis),
    `span`, the arriving lanes' part of it, and `median`, the ground between the two."""

    direction: np.ndarray
    half: float
    tags: Mapping[str, str]
    toward: bool | None = None  # arriving traffic moves in the OSM way's direction
    oneway: int = 0
    on_route: bool = False
    extent: tuple[float, float] | None = None
    span: tuple[float, float] | None = None
    crosswalk: float | None = None  # its crosswalk's middle, from the junction centre
    median: tuple[float, float] | None = None  # (as `extent`)
    left_heads: int = 0  # heads for its left turn alone (`junction_rules`)
    walk: bool = True  # people cross it: pedestrian signals (the photo may show no crosswalk)

    @property
    def name(self) -> str:
        return str(self.tags.get("name", "")).strip()

    @property
    def arrives(self) -> bool:
        return self.oneway <= 0

    @property
    def across(self) -> tuple[float, float]:
        """(lo, hi): the paved span right of the arriving traffic's axis."""
        return self.extent if self.extent is not None else (-self.half, self.half)

    @property
    def lanes_span(self) -> tuple[float, float]:
        if self.span is not None:
            return self.span
        return (0.0, self.half) if self.oneway == 0 else (-self.half, self.half)


@dataclass
class SignalPole:
    """A corner pole (or a `median` one, or, with `post`, a pedestrian post). `axis` is the
    approach's travel direction (its arm is square to it, reaching left), `origin` the junction
    centre; `heads` holds the arm's head (lateral offset right of the axis line through
    `origin`, "through"), at least up to `edge`, its approach's outer lane; `side` the facings
    of the secondary heads mounted on the pole, `side_go` whether each shows green, `side_lat`
    the left edge of its approach's lanes (as `heads`, right of its own travel direction);
    `turn` the facings of left-turn heads, on a bracket to the left of the pole; `ped` the
    facings of pedestrian heads, and `buttons` those of push buttons. `go` True: the
    arm's head shows green. A median pole without room moves to `corner`; `boulevard`: it stands
    on the grass between the curb and the sidewalk (`furniture._fit_poles`)."""

    ref: str
    xz: np.ndarray
    origin: np.ndarray
    axis: np.ndarray | None = None
    heads: list[tuple[float, str]] = field(default_factory=list)
    side: list[np.ndarray] = field(default_factory=list)
    side_go: list[bool] = field(default_factory=list)
    side_lat: list[float] = field(default_factory=list)
    turn: list[np.ndarray] = field(default_factory=list)
    ped: list[np.ndarray] = field(default_factory=list)
    buttons: list[np.ndarray] = field(default_factory=list)
    name: str = ""
    go: bool = False
    post: bool = False
    median: bool = False
    corner: np.ndarray | None = None
    edge: float | None = None
    boulevard: bool = False

    def arm_heads(self, xz: np.ndarray) -> list[tuple[float, str]]:
        """(distance along the arm, kind) of the arm's heads for a pole at `xz`: over the lane
        they are for, or at the end of the longest arm. No approach goes without."""
        if self.post or self.axis is None:
            return []
        lat = float((np.asarray(xz, np.float64)[:2] - self.origin) @ _right(_unit(self.axis)))
        longest = STANDARD_ARM_M
        if self.edge is not None:
            longest = float(np.clip(lat - self.edge, STANDARD_ARM_M, MAX_ARM_M))
        return [(float(np.clip(lat - off, 1.5, longest)), kind) for off, kind in self.heads]

    def side_arm(self, k: int, xz: np.ndarray) -> float:
        """Length of the arm, to the right of its traffic, that brings side head `k` of a pole
        at `xz` near its lanes; 0: on the pole."""
        if self.median or k >= len(self.side_lat):
            return 0.0
        r = _right(-_unit(self.side[k]))
        gap = self.side_lat[k] - float((np.asarray(xz, np.float64)[:2] - self.origin) @ r)
        return 0.0 if gap < SIDE_ARM_M[0] else min(gap, SIDE_ARM_M[1])


def head_places(pole: SignalPole, xz: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """(XZ, unit travel direction of the drivers it is for) of every vehicle head of `pole`
    standing at `xz`."""
    p = np.asarray(xz, np.float64)[:2]
    out = []
    if pole.axis is not None:
        t = _unit(pole.axis)
        out += [(p - _right(t) * a, t) for a, _ in pole.arm_heads(p)]
    for k, f in enumerate(pole.side):
        t = -_unit(f)
        out.append((p + _right(t) * pole.side_arm(k, p), t))
    return out


@dataclass
class SignalPlan:
    poles: list[SignalPole] = field(default_factory=list)
    junctions: list[tuple[int, np.ndarray, float]] = field(default_factory=list)  # node, xz, r
    approaches: int = 0
    nodes: set[int] = field(default_factory=set)  # every route node of a signalised junction

    def stats(self) -> dict[str, int]:
        arms = [p for p in self.poles if not p.post]
        return {
            "junctions": len(self.junctions),
            "approaches": self.approaches,
            "poles": len(arms),
            "ped_posts": len(self.poles) - len(arms),
            "heads": sum(len(p.heads) + len(p.side) + len(p.turn) for p in arms),
            "median_poles": sum(p.median for p in arms),
            "ped_heads": sum(len(p.ped) for p in self.poles),
            "push_buttons": sum(len(p.buttons) for p in self.poles),
        }

    def near(self, xz: np.ndarray, extra_m: float = 0.0) -> bool:
        """True within a signalised junction's reach (its radius + `extra_m`)."""
        p = np.asarray(xz, np.float64)[:2]
        return any(float(np.hypot(*(p - c))) <= r + extra_m for _, c, r in self.junctions)


def signalised(
    junction_xz: np.ndarray,
    signal_xz: np.ndarray,
    light_xz: np.ndarray,
    others_xz: np.ndarray,
) -> bool:
    """A junction at `junction_xz` is signalised by an OSM signal node within SIGNAL_NODE_M
    that is not nearer another route junction (`others_xz`), or a Mapillary traffic light
    within MLY_LIGHT_M."""
    j = np.asarray(junction_xz, np.float64)
    for p in np.asarray(signal_xz, np.float64).reshape(-1, 2):
        d = float(np.hypot(*(p - j)))
        if d > SIGNAL_NODE_M:
            continue
        o = np.asarray(others_xz, np.float64).reshape(-1, 2)
        if d <= 12.0 or not len(o) or d <= float(np.min(np.hypot(*(o - p).T))) + 1e-6:
            return True
    lights = np.asarray(light_xz, np.float64).reshape(-1, 2)
    return bool(len(lights)) and float(np.min(np.hypot(*(lights - j).T))) <= MLY_LIGHT_M


def _outer_lane(leg: SignalApproach) -> float:
    """Middle of the arriving outer through lane, right of the leg's axis."""
    turns = approach_turns(leg.tags, leg.toward) or []
    right = sum(1 for x in turns if "right" in x and "through" not in x and "left" not in x)
    n = sum(approach_lanes(leg.tags, leg.toward)) + right
    start, end = leg.lanes_span
    width = float(np.clip((end - start) / n, *LANE_W))
    return max(end - (right + 0.5) * width, start + 0.5 * width)


def _median_spot(far: SignalApproach | None) -> float | None:
    """Where the median pole beyond the junction stands, right of the axis of the traffic that
    drives on into `far`; None without a median."""
    if far is None or far.median is None:
        return None
    lo, hi = -far.median[1], -far.median[0]  # seen the other way round
    return max(hi - MEDIAN_POLE_M, 0.5 * (lo + hi))


def _beyond(leg: SignalApproach, legs: Sequence[SignalApproach]) -> SignalApproach | None:
    """The leg `leg`'s traffic drives on into: the opposite one, of two the one in line."""
    t = -_unit(leg.direction)

    def off(m: SignalApproach) -> float:
        return abs(sum(m.across) + sum(leg.across)) / 2.0

    ahead = [m for m in legs if float(_unit(m.direction) @ t) > 0.7]
    return max(ahead, key=lambda m: float(_unit(m.direction) @ t) - 0.02 * off(m), default=None)


def plan_junction(
    node: int, centre: np.ndarray, legs: Sequence[SignalApproach]
) -> tuple[list[SignalPole], float]:
    """The poles and pedestrian posts for one signalised junction (module notes), and the
    junction's reach (centre to the farthest pole). Needs at least three legs."""
    c = np.asarray(centre, np.float64)
    if len(legs) < 3:
        return [], 0.0
    corners: list[SignalPole] = []
    second: list[tuple[SignalPole, SignalApproach, np.ndarray | None, np.ndarray]] = []
    nearest: dict[int, float] = {}  # per corner pole: how near to the centre its heads may be
    for k, leg in enumerate(legs):
        if not leg.arrives:
            continue
        t = -_unit(leg.direction)  # arriving traffic's direction
        r = _right(t)
        far = _beyond(leg, legs)
        across = [m for m in legs if m is not leg and abs(float(_unit(m.direction) @ t)) < 0.6]
        # The far curb of the crossing roads (along t), and the far leg's edge on our right
        # (the far leg's arriving traffic runs the other way: its "left" is our right).
        if across:
            a = max(_reach(m, t) for m in across) + POLE_SETBACK_M
        else:  # side roads that leave nearly along the road
            a = (far.crosswalk if far is not None and far.crosswalk else 8.0) + POLE_SETBACK_M
        if leg.crosswalk is not None:  # never too near to be seen from the stop line
            a = max(a, NEAREST_M - leg.crosswalk - STOP_BEHIND_M)
        lanes = leg.lanes_span
        b = max(-far.across[0] if far is not None else leg.across[1], lanes[1]) + POLE_SETBACK_M
        name = max(across, key=lambda m: abs(float(r @ _unit(m.direction)))).name if across else ""
        pole = SignalPole(f"sig:{node}:{k}", c + t * a + r * b, c, t,
                          [(_outer_lane(leg), "through")], name=name, go=leg.on_route,
                          edge=lanes[1] - 1.0)  # fmt: skip
        corners.append(pole)
        left = (far.across[1] if far is not None else -leg.across[0]) + POLE_SETBACK_M
        seen = lanes[0] + left <= FAR_LEFT_M
        spot = _median_spot(far)
        if spot is not None:  # its nose starts behind the far crosswalk, where that road runs
            on = _unit(far.direction)
            spot = c + on * max(a, (far.crosswalk or 0.0) + 3.0) + _right(on) * spot
        second.append((pole, leg, spot, c + t * a - r * left if seen else pole.xz))
        nearest[id(pole)] = (-math.inf if leg.crosswalk is None
                             else NEAREST_M - leg.crosswalk - STOP_BEHIND_M)  # fmt: skip
    poles = list(corners)
    # Secondary heads: in the far median, else on the far-left corner's pole or one of their own.
    for pole, leg, spot, corner in second:
        t = pole.axis
        host = None
        if spot is None:
            near = [q for q in corners if np.hypot(*(q.xz - corner)) <= 6.0
                    and float((q.xz - corner) @ t) > -2.0]  # (not much nearer to the drivers)
            host = min(near, key=lambda q: float(np.hypot(*(q.xz - corner))), default=None)
            # The crossing street's pole may stand too near this approach's stop line (a
            # crosswalk close to the junction): it stands a little farther along then, its
            # own arm square to its street as before, or the head gets a pole of its own.
            short = 0.0 if host is None else nearest[id(pole)] - float((host.xz - c) @ t)
            if short > HOST_SHIFT_M:
                host = None
            elif short > 0.0:
                host.xz = host.xz + t * (short + HOST_SPARE_M)
        if host is None:
            at = corner if spot is None else spot
            ref = f"{pole.ref}{'s' if spot is None else 'm'}"
            host = SignalPole(ref, at, c, t, median=spot is not None, corner=corner)
            poles.append(host)
        host.side.append(-t)
        host.side_go.append(leg.on_route)  # the approach's own colour, not the host pole's
        if leg.left_heads and host.median:  # in line with the lanes that turn (OTM Book 12)
            host.turn.append(-t)
        host.side_lat.append(min(leg.lanes_span[0], pole.heads[0][0] - HEADS_APART_M))
    # Pedestrian signals and push buttons at both ends of a crosswalk across every leg.
    for k, leg in enumerate(legs):
        if not leg.walk:
            continue
        d = _unit(leg.direction)
        n = _right(d)
        others = [m for m in legs if m is not leg and abs(float(_unit(m.direction) @ d)) < 0.6]
        cdist = (max(_reach(m, d) for m in others) if others else 6.0) + CROSSWALK_SETBACK_M
        cdist = leg.crosswalk if leg.crosswalk is not None else cdist
        lo, hi = leg.across  # right of the arriving traffic = left of d
        ends = [c + d * cdist - n * o for o in (lo - 1.0, hi + 1.0)]
        for e, other in ((ends[0], ends[1]), (ends[1], ends[0])):
            facing = _unit(other - e)
            arms = [p for p in poles if not p.post and not p.median]
            dist = [float(np.hypot(*(p.xz - e))) for p in arms]
            if arms and min(dist) <= PED_SNAP_M:
                host = arms[int(np.argmin(dist))]
            else:
                host = SignalPole(ref=f"sig:{node}:p{k}{len(poles)}", xz=e, origin=c, post=True)
                poles.append(host)
            host.ped.append(facing)
            host.buttons.append(facing)
    reach = max((float(np.hypot(*(p.xz - c))) for p in poles), default=0.0)
    return poles, reach


def _reach(m: SignalApproach, t: np.ndarray) -> float:
    """How far leg m's paved span reaches from the junction centre along direction t (m runs
    across t)."""
    r_m = _right(-_unit(m.direction))  # right of m's arriving traffic
    lo, hi = m.across
    return hi if float(r_m @ t) > 0 else -lo


CLUSTER_M = 30.0  # route junctions this close are one intersection (a divided road's two)
_PARALLEL = math.cos(math.radians(25.0))


def _merge(members: Sequence[tuple[int, np.ndarray, Sequence[SignalApproach]]]):
    """One intersection from route junctions a few metres apart (the two carriageways of a
    divided road): legs that lead to another member are dropped, parallel legs (the two
    carriageways leaving the same way) become one with the carriageways' joint `extent` and
    the arriving one's lanes as `span`. Returns (node, centre, legs)."""
    if len(members) == 1:
        return members[0]
    centres = np.array([np.asarray(c, np.float64) for _, c, _ in members])
    centre = centres.mean(axis=0)
    legs: list[tuple[SignalApproach, np.ndarray]] = []
    for i, (_, c, ls) in enumerate(members):
        for leg in ls:
            d = _unit(leg.direction)
            inner = False
            for j, oc in enumerate(centres):
                v = oc - np.asarray(c, np.float64)
                dist = float(np.hypot(*v))
                if j != i and 0.5 < dist <= CLUSTER_M and float(d @ v) > 0.85 * dist:
                    inner = True
            if not inner:
                legs.append((leg, np.asarray(c, np.float64)))
    groups: list[list[tuple[SignalApproach, np.ndarray]]] = []
    for leg, c in legs:
        for g in groups:
            if float(_unit(g[0][0].direction) @ _unit(leg.direction)) > _PARALLEL:
                g.append((leg, c))
                break
        else:
            groups.append([(leg, c)])
    out: list[SignalApproach] = []
    for g in groups:
        d = _unit(np.sum([_unit(leg.direction) for leg, _ in g], axis=0))
        r = _right(-d)  # right of the arriving traffic
        spans = []
        for leg, c in g:
            o = float((c - centre) @ r)
            lo, hi = leg.across
            spans.append((o + lo, o + hi, leg))
        lo = min(x[0] for x in spans)
        hi = max(x[1] for x in spans)
        if len(g) == 1:
            leg, c = g[0]
            o = float((c - centre) @ r)
            s0, s1 = leg.lanes_span
            out.append(SignalApproach(d, max(-lo, hi), leg.tags, leg.toward, leg.oneway,
                                      leg.on_route, (lo, hi), (o + s0, o + s1)))  # fmt: skip
            continue
        # The arriving carriageway keeps right: the one farthest right.
        a_lo, a_hi, arriving = max(spans, key=lambda x: x[0] + x[1])
        beside = max(x[1] for x in spans if x[2] is not arriving)
        out.append(SignalApproach(d, max(-lo, hi), arriving.tags, None, 0,
                                  any(leg.on_route for leg, _ in g), (lo, hi), (a_lo, a_hi),
                                  median=(beside, a_lo) if a_lo > beside else None))  # fmt: skip
    node = min(int(n) for n, _, _ in members)
    return node, centre, out


def _clusters(centres: np.ndarray) -> list[list[int]]:
    """Indices of junctions grouped by chains of centres within CLUSTER_M."""
    n = len(centres)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if float(np.hypot(*(centres[i] - centres[j]))) <= CLUSTER_M:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def plan_signals(
    junctions: Sequence[tuple[int, np.ndarray, Sequence[SignalApproach]]],
    signal_xz: np.ndarray,
    light_xz: np.ndarray,
    nodes: Collection[int] = (),
) -> SignalPlan:
    """Poles for every signalised junction among `junctions` ((node, centre XZ, legs)):
    `signal_xz` are the OSM traffic signal nodes, `light_xz` Mapillary traffic lights (XZ).
    Route junctions within CLUSTER_M of each other (a divided road's two carriageways) are
    one intersection, signalised when any of them is. `nodes` are route nodes known to be
    signalised otherwise (the network's junction control, `RoadNetwork.junctions[].controls`:
    mapped or inferred signals)."""
    plan = SignalPlan()
    centres = np.array([np.asarray(j[1], np.float64) for j in junctions]).reshape(-1, 2)
    for group in _clusters(centres):
        others = np.delete(centres, group, axis=0)
        known = any(int(junctions[i][0]) in nodes for i in group)
        if not known and not any(
            signalised(centres[i], signal_xz, light_xz, others) for i in group
        ):
            continue
        node, centre, legs = _merge([junctions[i] for i in group])
        poles, reach = plan_junction(node, centre, legs)
        if not poles:
            continue
        plan.nodes.update(int(junctions[i][0]) for i in group)
        plan.poles += poles
        plan.junctions.append((int(node), np.asarray(centre, np.float64), reach))
        plan.approaches += sum(1 for p in poles if p.heads)
    return plan


def plan_intersections(
    intersections: Sequence[tuple[Sequence[int], np.ndarray, Sequence[SignalApproach]]],
) -> SignalPlan:
    """Poles for whole signalised intersections ((nodes, centre XZ, approaches): every arm,
    a divided road's two carriageways as one, `intersections.Intersection`)."""
    plan = SignalPlan()
    for nodes, centre, legs in intersections:
        node = min(int(n) for n in nodes)
        poles, reach = plan_junction(node, centre, legs)
        if not poles:
            continue
        plan.nodes.update(int(n) for n in nodes)
        plan.poles += poles
        plan.junctions.append((node, np.asarray(centre, np.float64), reach))
        plan.approaches += sum(1 for p in poles if p.heads)
    return plan


# --------------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------------


def _quad_uv(b, centre, right, up, w, h, nrm, uv) -> None:
    """A w x h quad facing `nrm`; `uv` a constant (u, v) or a (u0, v0, u1, v1) tile."""
    pts = [centre - right * w / 2 - up * h / 2, centre + right * w / 2 - up * h / 2,
           centre + right * w / 2 + up * h / 2, centre - right * w / 2 + up * h / 2]  # fmt: skip
    if len(uv) == 4:
        u0, v0, u1, v1 = uv
        du, dv = 0.5 / 1024, 0.5 / 1024
        uvs = np.array([[u0 + du, v1 - dv], [u1 - du, v1 - dv], [u1 - du, v0 + dv],
                        [u0 + du, v0 + dv]])  # fmt: skip
    else:
        uvs = np.tile(np.asarray(uv, float), (4, 1))
    b.polygon(np.array(pts), nrm, uvs)


def _vehicle_head(cell, centre: np.ndarray, facing: np.ndarray, go: bool) -> None:
    """A 3-section 300 mm head (yellow housing centre `centre`), a visor over every lens."""
    f3 = np.array([facing[0], 0.0, facing[1]])
    right = np.cross(_UP, f3)  # viewer's right when facing the head
    black = swatch_uv("signal_black")
    cell.furn.box(centre, (HEAD_D, HEAD_H, HEAD_W), f3, swatch_uv("signal_yellow"))
    front = centre + f3 * (HEAD_D / 2 + 0.006)
    lit = ("lens_off", "lens_off", "lens_green") if go else ("lens_red", "lens_off", "lens_off")
    for k, lens in enumerate(lit):
        q = front + _UP * (0.35 - 0.35 * k)
        _quad_uv(cell.furn, q - f3 * 0.003, right, _UP, 0.32, 0.32, f3, black)
        cell.furn.box(q + _UP * 0.155 + f3 * 0.1, (0.2, 0.02, 0.3), f3, black)
        b = cell.furn if lens == "lens_off" else cell.signs
        _quad_uv(b, q, right, _UP, 0.28, 0.28, f3, swatch_uv(lens))


def _ped_head(cell, centre: np.ndarray, facing: np.ndarray) -> None:
    f3 = np.array([facing[0], 0.0, facing[1]])
    right = np.cross(_UP, f3)
    cell.furn.box(centre, (0.22, 0.46, 0.46), f3, swatch_uv("signal_black"))
    front = centre + f3 * 0.116
    _quad_uv(cell.signs, front + _UP * 0.0, right, _UP, 0.36, 0.36, f3, sign_tile("ped_hand").uv)


def _button(cell, base: np.ndarray, facing: np.ndarray, y: float) -> None:
    f3 = np.array([facing[0], 0.0, facing[1]])
    right = np.cross(_UP, f3)
    c = np.array([base[0], y, base[2]]) + f3 * 0.2
    cell.furn.box(c, (0.08, 0.24, 0.12), f3, swatch_uv("signal_black"))
    _quad_uv(cell.furn, c + f3 * 0.042, right, _UP, 0.08, 0.12, f3, swatch_uv("paint_white"))


def draw_pole(
    cell,
    pole: SignalPole,
    base: np.ndarray,
    road_y: Callable[[np.ndarray], np.ndarray],
    names: Mapping[str, int],
    metal: tuple[float, float],
) -> None:
    """The meshes of one pole standing at `base` (its position after clearance, XYZ on the
    ground): `cell` has `furn` (atlas) and `signs` (bright faces) builders; `road_y(xz)` is
    the road height there; `names` the atlas index per street name."""
    base = np.asarray(base, np.float64)
    gy = float(base[1])
    pxz = base[[0, 2]]
    if pole.post:
        cell.furn.prism(base + np.array([0.0, -0.4, 0.0]), 4.3, 0.07, 0.06, 8, metal)
        for k, f in enumerate(pole.ped):
            f3 = np.array([f[0], 0.0, f[1]])
            _ped_head(cell, np.array([base[0], gy + PED_HEAD_M + 0.23 + 0.5 * (k % 2), base[2]])
                      + f3 * 0.3, f)  # fmt: skip
        for f in pole.buttons:
            _button(cell, base, f, gy + BUTTON_M)
        return
    t = _unit(pole.axis if pole.axis is not None else np.array([1.0, 0.0]))
    r = _right(t)
    lanes = pole.arm_heads(pxz)
    side_arms = [pole.side_arm(k, pxz) for k in range(len(pole.side))]
    hxz = [pxz - r * along for along, _ in lanes]
    hxz += [pxz + _right(-_unit(f)) * a for f, a in zip(pole.side, side_arms, strict=True) if a]
    # The road under the heads (never more than 3 m off the pole's ground: another road's
    # deck or a bad lookup must not stretch the pole).
    ry = max([float(road_y(np.asarray(h)[None, :])[0]) for h in hxz] + [gy - 0.3])
    ry = float(np.clip(ry, gy - 3.0, gy + 3.0))
    arm_y = ry + ARM_Y_M
    top = max(arm_y + 0.9, gy + POLE_M)
    cell.furn.prism(base + np.array([0.0, -0.4, 0.0]), top - gy + 0.4, 0.17, 0.12, 8, metal)
    f2 = -t  # heads face the arriving drivers
    f3 = np.array([f2[0], 0.0, f2[1]])
    a3 = -np.array([r[0], 0.0, r[1]])  # the arm reaches left over the lanes
    if lanes:
        sign_w = float(np.clip(0.11 * len(pole.name) + 0.5, 1.2, 2.4)) if pole.name else 0.0
        near = min(a for a, _ in lanes) - HEAD_W  # free arm between the pole and the head
        far = max(a for a, _ in lanes) + 0.4
        sign_at = near - 0.1 - sign_w / 2 if sign_w and near >= sign_w + 0.5 else None
        if sign_w and sign_at is None:  # beyond the head
            sign_at = far + 0.1 + sign_w / 2
        length = max(far, sign_at + sign_w / 2 + 0.2 if sign_at else 0.0)
        p0 = np.array([base[0], arm_y, base[2]])
        cell.furn.box(p0 + a3 * length / 2, (length, 0.2, 0.2), a3, metal)
        for along, _ in lanes:
            hc = p0 + a3 * along - _UP * (0.25 + HEAD_H / 2)
            cell.furn.box(p0 + a3 * along - _UP * 0.12, (0.06, 0.24, 0.06), a3, metal)  # hanger
            _vehicle_head(cell, hc, f2, pole.go)
        idx = names.get(pole.name) if pole.name else None
        if sign_at is not None and idx is not None:
            sc = p0 + a3 * sign_at - _UP * (0.1 + 0.25)
            right = np.cross(_UP, f3)
            for sgn in (1.0, -1.0):  # readable from both sides
                _quad_uv(cell.signs, sc + f3 * 0.02 * sgn, right * sgn, _UP, sign_w, 0.5,
                         f3 * sgn, name_tile(idx).uv)  # fmt: skip
    # Pole-mounted heads, pedestrian heads, push buttons.
    for k, (f, arm) in enumerate(zip(pole.side, side_arms, strict=True)):
        s3 = np.array([f[0], 0.0, f[1]])
        go = pole.side_go[k] if k < len(pole.side_go) else pole.go
        if arm:
            q = _right(-_unit(f))
            q3 = np.array([q[0], 0.0, q[1]])
            p0 = np.array([base[0], arm_y, base[2]])
            cell.furn.box(p0 + q3 * (arm + 0.4) / 2, (arm + 0.4, 0.2, 0.2), q3, metal)
            cell.furn.box(p0 + q3 * arm - _UP * 0.12, (0.06, 0.24, 0.06), q3, metal)
            _vehicle_head(cell, p0 + q3 * arm - _UP * (0.25 + HEAD_H / 2), f, go)
            continue
        c = np.array([base[0], gy + SIDE_HEAD_M + HEAD_H / 2, base[2]]) + s3 * 0.35
        _vehicle_head(cell, c, f, go)
    for f in pole.turn:  # the left turn waits: a phase of its own (nothing changes in AC)
        s3, q = np.array([f[0], 0.0, f[1]]), _right(-_unit(f))
        q3 = -np.array([q[0], 0.0, q[1]])
        c = np.array([base[0], gy + SIDE_HEAD_M + HEAD_H / 2, base[2]])
        cell.furn.box(c + q3 * TURN_ARM_M / 2, (TURN_ARM_M, 0.1, 0.1), q3, metal)
        _vehicle_head(cell, c + q3 * TURN_ARM_M + s3 * 0.2, f, False)
    for f in pole.ped:
        p3 = np.array([f[0], 0.0, f[1]])
        _ped_head(cell, np.array([base[0], gy + PED_HEAD_M + 0.23, base[2]]) + p3 * 0.32, f)
    for f in pole.buttons:
        _button(cell, base, f, gy + BUTTON_M)


def arm_reach(pole: SignalPole, xz: np.ndarray) -> float:
    """How far the arm of `pole`, standing at `xz`, reaches (0 without one)."""
    return max((a + 0.4 for a, _ in pole.arm_heads(xz)), default=0.0)
