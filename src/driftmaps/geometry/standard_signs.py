"""Standard Ontario signs filled in by rule where no photo or map shows one.

The user asked (2026-12-15) for the standard signs only ("stop signs, street names, yield,
turn sign, standard ones like that"), no parking signs. Measured positions (municipal,
Mapillary, OSM) stay first: a rule-made sign here is left out when a measured or earlier sign
of the same family (`furniture._dedupe_group`) stands within that family's `DEDUPE_M`,
facing the same drivers. Every sign then goes through `geometry.clearance` (never on the
drivable surface).

Placed elsewhere: stop, ALL WAY tab, stop ahead, yield at roundabouts and where mapped, speed
limits, rural chevrons, keep right at roundabouts (`geometry.furniture`, `geometry.network`,
`geometry.roundabouts`); yield at ramps and channelized turning roadways is
`street_items.approach_stops`. Here (`standard_signs`):

1. **Street name blades** at every intersection of two or more named public streets (not
   driveways, service roads or ramps): one blade per street, both on one post (Ontario
   municipal practice, ASSUMED: no OTM rule fixes the post; OTM Book 8 covers guide signs),
   on the minor road's stop or yield sign post where there is one, else on a post at the near
   right corner of the minor road's approach. Signalized junctions carry the cross street's
   name on the mast arms instead (`geometry.signals`).
2. **Alignment warnings** before sharp bends of the route (OTM Book 6 §3, Wa-1 to Wa-5 with
   the Wa-7t advisory speed tab), on roads posted 50 km/h or more: advisory speed
   v = sqrt(127 R (e + f)), e = 0.06, f = 0.16 (as the chevrons); a sign where it is at least
   `RURAL_DROP_KMH` below the limit (rural) and the curve turns `MIN_DEFLECTION_DEG` or more.
   In towns only on collectors and arterials and only where it is `TOWN_DROP_KMH` below
   (genuinely sharp; ASSUMED). Turn (Wa-1) where the advisory speed is 50 km/h or less, curve
   (Wa-2) above (OTM Book 6 / TAC MUTCDC A3: turn vs curve by advisory speed; the 50 km/h
   threshold ASSUMED after MUTCD 2009 Table 2C-5); two bends in opposite directions closer
   than `REVERSE_GAP_M` (180 m, MUTCD 2009 §2C.07) get one reverse turn / curve sign (Wa-3 /
   Wa-4), three or more a winding road sign (Wa-5). Tab: the advisory speed rounded down to
   10 km/h, only when below the limit. Placed `_advance_m` ahead of the first bend on the
   right (ASSUMED: the deceleration from the limit to the advisory speed at 3 m/s^2 plus 10 m,
   30-150 m, close to OTM Book 6 / MUTCD Table 2C-4 condition B). Never at a junction the
   route turns through or at a roundabout. The rural chevrons (`furniture._Planner.chevrons`,
   20 km/h drop) always lie inside a curve warned here (15 km/h drop).
3. **Lane designation signs** (OTM Book 5 Rb-41 / Rb-42 style) from OSM `turn:lanes` on the
   route's unsignalized approaches: ground-mounted `LANE_START_M` past the start of the turn
   lane, on the right (a right-turn or through-right lane, or the left-turn lane on an
   undivided road), or in the median of a divided road for a left-turn lane (ASSUMED layout).
4. **One way, do not enter, keep right** (OTM Book 5 Rb-21, Rb-19, Rb-25): at every junction
   with a one-way street, or a divided road with a median of `WIDE_MEDIAN_M` or more, one post
   with ONE WAY plates back to back at the corner that is the near right of the cross traffic
   with the one-way street on its right and the far left of the other direction (OTM
   Book 5: near right and far left);
   DO NOT ENTER on both sides of the one-way roadway's wrong-way entry, facing the junction;
   KEEP RIGHT on the nose of every median of a divided road, facing the traffic arriving at
   it. Splits where a road divides (one street, no cross street) and ramps get none (ASSUMED).
5. **NO EXIT** at the entrance of every dead-end public street at least `NO_EXIT_MIN_M` long
   (ASSUMED: shorter stubs are seen end to end), facing the drivers turning in, on their
   right `NO_EXIT_IN_M` into the street (ASSUMED). Mapillary dead-end signs replace it.

Coordinates: AC world frame (X east, Y up, Z south).
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import shapely

from driftmaps.ac.furniture_textures import ADVISORY
from driftmaps.geometry.driveway_clearance import free_spot, on_driveway
from driftmaps.geometry.street_items import (
    HIGHWAY_RANK,
    SIGN_ADVISORY,
    SIGN_CURVE,
    SIGN_DO_NOT_ENTER,
    SIGN_KEEP_RIGHT,
    SIGN_LANE,
    SIGN_NO_EXIT,
    SIGN_ONE_WAY_LEFT,
    SIGN_ONE_WAY_RIGHT,
    SIGN_REVERSE_CURVE,
    SIGN_REVERSE_TURN,
    SIGN_STOP,
    SIGN_STREET_NAME,
    SIGN_TURN,
    SIGN_WINDING,
    SIGN_YIELD,
    StreetItem,
    alignment_kind,
    highway_rank,
    lane_code,
)

__all__ = ["standard_signs"]

MIN_SPEED_KMH = 50
RURAL_DROP_KMH = 15.0  # MUTCD 2009 Table 2C-5: a warning from a 10-15 mph (16-24 km/h) drop
TOWN_DROP_KMH = 25.0  # ASSUMED: town streets only for genuinely sharp bends
MIN_DEFLECTION_DEG = 30.0  # as the chevrons (`FurnitureOptions.min_curve_deflection_deg`)
CURVE_K = 1.0 / 400.0  # a bend: curvature above this (as the chevrons)
TURN_MAX_ADVISORY = 50.0
REVERSE_GAP_M = 180.0
JUNCTION_APEX_M = 25.0  # a bend whose tightest point is this close to a junction is a turn
LANE_SIGN_APART_M = 20.0  # no second identical lane sign this close to the first
LANE_START_M = 10.0
LANE_SCAN_M = 150.0
NO_EXIT_MIN_M = 60.0
NO_EXIT_IN_M = 15.0
CORNER_GAP_M = 2.0  # corner posts: this far beyond both roads' edges (clearance refines it)
# ONE WAY and DO NOT ENTER signs: at one-way streets, and at divided roads whose carriageways
# are at least this far apart (MUTCD 2009 2B.40 / 2A.23: 30 ft; ASSUMED for Ontario). With a
# narrower median the driver sees both carriageways: the keep right signs do.
WIDE_MEDIAN_M = 9.0
MEDIAN_LOOK_M = 20.0
SHORT_SPLIT_M = 120.0  # one-way pieces shorter than this in all: a street round an island
CONNECTOR_M = 35.0  # side roads this short between carriageways (`network.CONNECTOR_MAX_M`)
NAME_DEDUPE_M = 60.0  # the two nodes of a divided road's crossing: one set of blades
# Family (furniture._dedupe_group) -> radius within which a measured sign replaces ours.
DEDUPE_M = {
    "sign:alignment": 80.0,
    SIGN_ADVISORY: 80.0,
    SIGN_ONE_WAY_LEFT: 15.0,
    SIGN_DO_NOT_ENTER: 15.0,
    SIGN_KEEP_RIGHT: 12.0,
    SIGN_LANE: 30.0,
    "sign:dead_end": 40.0,
    SIGN_STREET_NAME: 30.0,
}


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)[:2]
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _mid_of(poly: shapely.Polygon, q: np.ndarray, u: np.ndarray) -> np.ndarray:
    """`q` moved across a median that runs along `u` to its middle."""
    n = _left(u)
    across = shapely.LineString([q - n * 20.0, q + n * 20.0]).intersection(poly)
    part = min(shapely.get_parts(across), key=lambda g: g.distance(shapely.Point(q)), default=None)
    return q if part is None or part.is_empty else np.array(part.centroid.coords[0])


def _left(t: np.ndarray) -> np.ndarray:
    """Left of travel direction t in AC XZ (X east, Z south)."""
    return np.array([t[1], -t[0]])


def _right(t: np.ndarray) -> np.ndarray:
    return -_left(t)


def _public(highway: str) -> bool:
    """A public street: not a service road, driveway, track or path."""
    return highway_rank(highway) > HIGHWAY_RANK["service"]


@dataclasses.dataclass
class _Arm:
    d: np.ndarray  # unit XZ away from the junction node
    name: str
    highway: str
    half: float
    flow: int  # +1: traffic only moves away from the node, -1 only towards it, 0 both
    side: int = -1  # side road index; -1 the route
    length: float = 1e9
    ctrl: str | None = None
    key: str = ""  # street identity (name, else ref, else the way)


def _street_key(tags: Mapping[str, str], fallback: str) -> str:
    return str(tags.get("name") or tags.get("ref") or fallback).strip().lower()


class _Ctx:
    def __init__(self, pl, net, route_oneway, ground, place):
        self.pl = pl
        self.net = net
        self.m = pl.m
        n = len(self.m.s)
        ow = np.zeros(n, np.int64)
        if route_oneway is not None and len(route_oneway) == n:
            ow = np.asarray(route_oneway, np.int64)
        self.ow = ow
        self.ground = ground
        self.place = place  # (kind, xz, facing, text, ref) -> StreetItem
        self.items: list[StreetItem] = []
        self.signals = pl.plan.signals

    def add(self, kind, xz, facing, text="", ref="") -> StreetItem:
        it = self.place(kind, np.asarray(xz, float), _unit(facing), text, ref)
        self.items.append(it)
        return it

    # -- junction arms ---------------------------------------------------------------------

    def arms(self, j) -> list[_Arm]:
        m, pl = self.m, self.pl
        out: list[_Arm] = []
        if j.route_s is not None:
            i = m.index_at(j.route_s)
            fwd = _unit(m.forward[i, [0, 2]])
            for d_s, sgn in ((-15.0, -1.0), (15.0, 1.0)):
                if (sgn < 0 and i <= 2) or (sgn > 0 and i >= len(m) - 3):
                    continue
                k = m.index_at(j.route_s + d_s)
                tags = pl._tags_at(float(m.s[k]))
                ow = int(self.ow[k])  # +1: traffic along +s
                flow = (-ow if sgn < 0 else ow) if ow else 0
                out.append(_Arm(fwd * sgn, str(tags.get("name", "")).strip(),
                                str(tags.get("highway", "")), float(m.half_width[i]), flow,
                                key=_street_key(tags, "route")))  # fmt: skip
        for k, end in j.legs:
            sr = self.net.side_roads[k]
            sm = sr.model
            if end == "start":
                p = np.asarray(sm.at(min(8.0, sr.length))[0])[[0, 2]]
                hw = float(sm.half_width[0])
                flow = int(sr.oneway)
            else:
                p = np.asarray(sm.at(max(0.0, sr.length - 8.0))[0])[[0, 2]]
                hw = float(sm.half_width[-1])
                flow = -int(sr.oneway)
            name = str(sr.tags.get("name", "")).strip()
            key = _street_key(sr.tags, f"side{k}")
            out.append(_Arm(_unit(p - j.xz), name, sr.highway, hw, flow, k, sr.length, key=key))
        if len(j.controls) == len(out):
            for a, (_, _, ctrl) in zip(out, j.controls, strict=True):
                a.ctrl = ctrl
        return out

    def signalized(self, j, arms: Sequence[_Arm]) -> bool:
        return any(a.ctrl == "signal" for a in arms) or self.signals.near(j.xz, 5.0)

    def near_roundabout(self, xz: np.ndarray, extra: float) -> bool:
        for rb in getattr(self.net, "roundabouts", ()) or ():
            if float(np.hypot(*(xz - np.asarray(rb.centre, float)))) <= rb.radius + extra:
                return True
        return False

    # -- 1. street names ---------------------------------------------------------------------

    def street_names(self, existing: Sequence[StreetItem]) -> None:
        done: list[tuple[frozenset[str], np.ndarray]] = []
        hosts = [it for it in existing if it.kind in (SIGN_STOP, SIGN_YIELD)]
        for j in self.net.junctions:
            arms = [a for a in self.arms(j) if _public(a.highway) and not
                    a.highway.endswith("_link") and a.name]  # fmt: skip
            names = {a.name for a in arms}
            if len(names) < 2 or self.signalized(j, self.arms(j)):
                continue
            key = frozenset(names)
            if any(k == key and float(np.hypot(*(p - j.xz))) < NAME_DEDUPE_M for k, p in done):
                continue
            done.append((key, np.asarray(j.xz, float)))
            # On the stop (or yield) sign of an approach here, the nearest; else at the minor
            # road's near-right corner (the lowest class, a side road first).
            minor = min(arms, key=lambda a: (a.ctrl not in ("stop", "yield"),
                                             highway_rank(a.highway), a.side < 0))  # fmt: skip
            pos = None
            best = 35.0
            for h in hosts:
                hp = np.array([h.position[0], h.position[2]])
                dist = float(np.hypot(*(hp - j.xz)))
                if dist < best and any(float(np.dot(h.facing, a.d)) > 0.7 for a in arms):
                    pos, best = hp, dist
            if pos is None:
                others = [a.half for a in self.arms(j) if a is not minor]
                cross = max(others, default=4.0)
                pos = (np.asarray(j.xz, float) + minor.d * (cross + CORNER_GAP_M)
                       + _right(-minor.d) * (minor.half + CORNER_GAP_M))  # fmt: skip
            order = sorted(sorted(names), key=lambda n: -max(highway_rank(a.highway) for a in arms
                                                     if a.name == n))  # fmt: skip
            for n in order:
                u = next(a.d for a in arms if a.name == n)
                self.add(SIGN_STREET_NAME, pos, _left(u), text=n, ref=f"names:{j.node}")

    # -- 2. alignment warnings ---------------------------------------------------------------

    def _turn_stations(self) -> list[float]:
        out = [float(j.route_s) for j in self.net.junctions if j.route_s is not None]
        return out

    def alignment(self) -> None:
        pl, m = self.pl, self.m
        k = np.abs(m.curvature)
        lo, hi = m.index_at(pl.frame.s0), m.index_at(pl.frame.s1)
        juncs = np.array(self._turn_stations())
        curves = []  # (s_a, s_b, r_min, left, s_apex)
        i = lo
        while i < hi:
            if k[i] < CURVE_K:
                i += 1
                continue
            j = i
            while j < hi and k[j] >= CURVE_K and np.sign(m.curvature[j]) == np.sign(m.curvature[i]):
                j += 1
            seg = slice(i, j)
            s_a, s_b = float(m.s[i]), float(m.s[j - 1])
            defl = math.degrees(float(np.abs(np.trapezoid(m.curvature[seg], m.s[seg]))))
            apex = i + int(np.argmax(k[seg]))
            r_min = 1.0 / max(float(k[apex]), 1e-6)
            left = bool(m.curvature[seg].mean() > 0)
            i = j
            if defl < MIN_DEFLECTION_DEG:
                continue
            s_apex = float(m.s[apex])
            if len(juncs) and float(np.min(np.abs(juncs - s_apex))) < JUNCTION_APEX_M:
                continue  # the route turns at a junction
            mid = (s_a + s_b) / 2
            tags_a, tags_b = pl._tags_at(s_a - 20.0), pl._tags_at(s_b + 20.0)
            if _street_key(tags_a, "a") != _street_key(tags_b, "a"):
                continue  # onto another street
            if self.near_roundabout(pl.frame.point(s_apex, 0.0), 30.0):
                continue
            tags = pl._tags_at(mid)
            v = pl._speed_at(mid)
            if v is None:
                v = 50 if tags.get("highway") in ("residential", "living_street", "service") else 80
            if v < MIN_SPEED_KMH:
                continue
            adv = math.sqrt(127.0 * r_min * (0.06 + 0.16))
            rural = pl.rural_at(s_a) and pl.rural_at(s_b) and pl.rural_at(mid)
            if rural:
                ok = v - adv >= RURAL_DROP_KMH
            else:
                ok = (highway_rank(str(tags.get("highway", ""))) >= HIGHWAY_RANK["tertiary"]
                      and v - adv >= TOWN_DROP_KMH)  # fmt: skip
            if ok:
                curves.append((s_a, s_b, adv, left, v))
        if not curves:
            return
        for forward in (True, False):
            seq = curves if forward else [(b, a, adv, not lf, v) for a, b, adv, lf, v in
                                          reversed(curves)]  # fmt: skip
            groups: list[list] = []
            for c in seq:
                if groups:
                    g = groups[-1]
                    gap = abs(c[0] - g[-1][1])
                    if gap < REVERSE_GAP_M and (len(g) > 1 or c[3] != g[-1][3]):
                        g.append(c)
                        continue
                groups.append([c])
            for g in groups:
                adv = min(c[2] for c in g)
                v = max(c[4] for c in g)
                turn = adv <= TURN_MAX_ADVISORY
                if len(g) == 1:
                    base = SIGN_TURN if turn else SIGN_CURVE
                elif len(g) == 2:
                    base = SIGN_REVERSE_TURN if turn else SIGN_REVERSE_CURVE
                else:
                    base = SIGN_WINDING
                kind = alignment_kind(base, g[0][3])
                d = _advance_m(v, adv)
                s = g[0][0] - d if forward else g[0][0] + d
                if not pl.frame.s0 + 5.0 <= s <= pl.frame.s1 - 5.0:
                    continue
                if pl.span(s, forward) is None:
                    continue  # no lane runs this way (a one-way carriageway)
                ref = f"align:{round(g[0][0])}:{int(forward)}"
                side = -1 if forward else 1
                self._side(kind, s, side, not forward, ref)
                tab = int(adv // 10 * 10)
                if tab < v and tab in ADVISORY:
                    self._side(f"{SIGN_ADVISORY}:{tab}", s, side, not forward, ref, post_of=kind)

    def _side(self, kind, s, side, facing_fwd, ref, post_of=None) -> None:
        n0 = len(self.pl.items)
        self.pl.side_sign(kind, s, side, facing_fwd, post_of=post_of)
        for it in self.pl.items[n0:]:
            self.items.append(dataclasses.replace(it, ref=ref))
        del self.pl.items[n0:]

    # -- 3. lane designation (ground) ------------------------------------------------------------

    def lane_signs(self) -> None:
        pl, m = self.pl, self.m
        if pl.lanes is None:
            return
        done: list[tuple[bool, float, list]] = []
        for j in self.net.junctions:
            if j.route_s is None or self.signalized(j, self.arms(j)):
                continue
            for forward in (True, False):
                dsg = 1.0 if forward else -1.0
                up = j.route_s - dsg * 15.0
                if not pl.frame.s0 <= up <= pl.frame.s1:
                    continue
                i = m.index_at(up)
                turns = pl.lanes.turn_fwd[i] if forward else pl.lanes.turn_bwd[i]
                if not turns:
                    continue
                codes = [lane_code(t) for t in turns]
                if all(c in (None, "through") for c in codes):
                    continue
                start = up
                for step in np.arange(5.0, LANE_SCAN_M, 5.0):
                    s = up - dsg * step
                    if not pl.frame.s0 <= s <= pl.frame.s1:
                        break
                    k = m.index_at(s)
                    t2 = pl.lanes.turn_fwd[k] if forward else pl.lanes.turn_bwd[k]
                    if tuple(t2 or ()) != tuple(turns):
                        break
                    start = s
                s_sign = start + dsg * LANE_START_M
                if dsg * (s_sign - up) > 0:
                    s_sign = up
                # Two side roads along one turn lane: one sign where it starts.
                if any(fw == forward and abs(s0 - s_sign) < LANE_SIGN_APART_M and c == codes
                       for fw, s0, c in done):  # fmt: skip
                    continue
                done.append((forward, s_sign, codes))
                divided = int(self.ow[m.index_at(s_sign)]) != 0
                right_side = -1 if forward else 1
                ref = f"lane:{j.node}:{int(forward)}"
                rc, lc = codes[-1], codes[0]
                placed_right = False
                if rc in ("right", "through_right"):
                    self._side(f"{SIGN_LANE}:{rc}", s_sign, right_side, not forward, ref)
                    placed_right = True
                if lc in ("left", "through_left", "left_right") and len(codes) > 1:
                    if divided:
                        self._side(f"{SIGN_LANE}:{lc}", s_sign, -right_side, not forward, ref)
                    elif not placed_right:
                        self._side(f"{SIGN_LANE}:{lc}", s_sign, right_side, not forward, ref)

    # -- 4. one way, do not enter, keep right ----------------------------------------------------

    def _boxes(self) -> dict[int, list[np.ndarray]]:
        """Junction node -> where the other nodes of its divided road's junction are (the
        nodes linked by connectors, `network._junction_clusters`)."""
        from driftmaps.geometry.network import _connectors, _junction_clusters

        sides = self.net.side_roads
        clusters = _junction_clusters(sides, _connectors(sides, self.ow, self.m))
        at = {j.node: np.asarray(j.xz, float) for j in self.net.junctions}
        return {n: [at[o] for o in group if o != n and o in at] for n, group in clusters.items()}

    def median_gap(self, jxz: np.ndarray, a: _Arm) -> float | None:
        """The width between a one-way arm and the opposite carriageway of the same street,
        20 m from the junction (less on a short arm); None: a one-way street."""
        d = min(MEDIAN_LOOK_M, 0.8 * a.length)
        if a.side >= 0:
            sr = self.net.side_roads[a.side]
            end = np.asarray(sr.model.centre)[[0, -1]][:, [0, 2]]
            first = np.linalg.norm(end[0] - jxz) <= np.linalg.norm(end[1] - jxz)
            p, f, _ = sr.model.at(d if first else sr.length - d)
        else:
            i = self.m.index_at(self.pl.frame.project(jxz.reshape(1, 2))[0][0])
            sgn = 1.0 if float(_unit(self.m.forward[i, [0, 2]]) @ a.d) > 0 else -1.0
            p, f, _ = self.m.at(float(np.clip(self.m.s[i] + sgn * d, self.m.s[0], self.m.s[-1])))
        p = np.asarray(p)[[0, 2]]
        t = _unit(np.asarray(f)[[0, 2]])
        go = t * (a.flow if float(t @ a.d) > 0 else -a.flow)  # the way its traffic moves
        n = _left(go)
        best = None
        named = _street_key(self.net.side_roads[a.side].tags, "") if a.side >= 0 else a.key
        roads = [(sr.model, np.full(len(sr.model), int(sr.oneway)), _street_key(sr.tags, ""))
                 for sr in self.net.side_roads if sr.oneway and sr.index != a.side]  # fmt: skip
        if a.side >= 0:
            roads.append((self.m, self.ow, None))
        for model, ow, key in roads:
            v = np.asarray(model.centre)[:, [0, 2]] - p
            near = np.flatnonzero((np.abs(v @ go) < 6.0) & (np.abs(v @ n) < 45.0) & (ow != 0))
            for i in near.tolist():
                q = _unit(np.asarray(model.forward[i])[[0, 2]]) * int(ow[i])
                if float(q @ go) > -0.8:
                    continue
                k = key
                if k is None:
                    k = _street_key(self.pl._tags_at(float(model.s[i])), "route")
                if k != named:  # two unnamed ones side by side are one street too
                    continue
                gap = abs(float(v[i] @ n)) - a.half - float(model.half_width[i])
                best = gap if best is None else min(best, gap)
        return best

    def short_split(self, k: int) -> bool:
        """Whether one-way side road `k` is part of a street that only divides round an island:
        its one-way pieces are together shorter than `SHORT_SPLIT_M` and it goes on both ways."""
        by_index = {sr.index: sr for sr in self.net.side_roads}
        name = _street_key(by_index[k].tags, "")
        seen, todo, length, both_ways = {k}, [k], 0.0, False
        while todo and length < SHORT_SPLIT_M:
            here = by_index[todo.pop()]
            length += float(here.length)
            ends = {int(here.start_node), int(here.end_node)}
            for sr in self.net.side_roads:
                if sr.index in seen or not ends & {int(sr.start_node), int(sr.end_node)}:
                    continue
                if _street_key(sr.tags, "") != name:
                    continue
                if sr.oneway == 0:
                    both_ways = True
                    continue
                seen.add(sr.index)
                todo.append(sr.index)
        return bool(name) and both_ways and length < SHORT_SPLIT_M

    def one_way(self) -> None:
        boxes = self._boxes()
        placed: list[tuple[str, np.ndarray, np.ndarray]] = []

        def add(kind, xz, facing, ref) -> None:
            # A divided road's junction has a node per carriageway: one plate per spot.
            f = _unit(facing)
            for k, q, g in placed:
                if k == kind and float(np.hypot(*(q - xz))) < 3.0 and float(g @ f) > 0.7:
                    return
            placed.append((kind, np.asarray(xz, float), f))
            self.add(kind, xz, f, ref=ref)

        for j in self.net.junctions:
            arms = self.arms(j)
            if len(arms) < 3 or len({a.key for a in arms if _public(a.highway)}) < 2:
                continue  # a road dividing or merging (no cross street)
            if self.near_roundabout(np.asarray(j.xz, float), 15.0):
                continue
            jxz = np.asarray(j.xz, float)
            box = boxes.get(j.node, [])
            for a in arms:
                if (a.flow == 0 or not _public(a.highway) or a.highway.endswith("_link")
                        or a.length < CONNECTOR_M):  # fmt: skip
                    continue
                gap = self.median_gap(jxz, a)
                if gap is not None and gap < WIDE_MEDIAN_M:
                    continue  # the other carriageway is right there: keep right on the median
                if a.side >= 0 and self.short_split(a.side):
                    continue  # past a traffic island: keep right is enough
                if any(_into(a.d, q - jxz) for q in box):
                    continue  # the arm leads on into the junction: its signs are at the far node
                cross = max((b.half for b in arms if b is not a and b.key != a.key), default=4.0)
                n = _left(a.d)
                corner = (np.asarray(j.xz, float) + a.d * (cross + CORNER_GAP_M)
                          - n * (a.half + CORNER_GAP_M))  # fmt: skip
                arrow = a.d * a.flow
                for f in (n, -n):
                    viewer_right = np.array([f[1], -f[0]])
                    kind = SIGN_ONE_WAY_RIGHT if float(arrow @ viewer_right) > 0 else (
                        SIGN_ONE_WAY_LEFT)  # fmt: skip
                    add(kind, corner, f, f"oneway:{j.node}:{a.side}")
                if a.flow < 0:  # traffic only arrives: entering it is the wrong way
                    for sgn in (1.0, -1.0):
                        p = (np.asarray(j.xz, float) + a.d * (cross + CORNER_GAP_M + 1.0)
                             + sgn * n * (a.half + CORNER_GAP_M))  # fmt: skip
                        add(SIGN_DO_NOT_ENTER, p, -a.d, f"dne:{j.node}:{a.side}")

    def keep_right(self) -> None:
        for poly in getattr(self.net, "medians", ()) or ():
            if poly.is_empty or poly.area < 6.0:
                continue
            hull = shapely.get_coordinates(poly.convex_hull)
            if len(hull) < 3:
                continue
            dd = np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=2)
            a, b = np.unravel_index(int(np.argmax(dd)), dd.shape)
            if dd[a, b] < 15.0:
                continue
            for tip in (hull[a], hull[b]):
                if self.near_roundabout(tip, 20.0):
                    continue
                near = poly.intersection(shapely.Point(tip).buffer(12.0))
                if near.is_empty:
                    continue
                c = np.array(near.centroid.coords[0])
                u = _unit(c - tip)
                core = poly.buffer(-0.35)
                for back in (1.2, 2.5, 4.0):
                    q = _mid_of(poly, tip + u * back, u)
                    if core.contains(shapely.Point(q)):
                        self.add(SIGN_KEEP_RIGHT, q, -u, ref="median")
                        break

    # -- 5. no exit ---------------------------------------------------------------------------

    def no_exit(self) -> None:
        sides = self.net.side_roads
        at: dict[int, list[tuple[int, str]]] = {}
        for sr in sides:
            at.setdefault(int(sr.start_node), []).append((sr.index, "start"))
            at.setdefault(int(sr.end_node), []).append((sr.index, "end"))
        route_nodes = {j.node for j in self.net.junctions if j.route_s is not None}
        done: set[int] = set()
        by_index = {sr.index: sr for sr in sides}
        for sr in sides:
            ends = [e for e, (kind, _) in (("start", sr.start), ("end", sr.end)) if kind == "end"]
            if len(ends) != 1 or not _public(sr.highway) or sr.highway.endswith("_link"):
                continue
            cur, entry_end = sr, ("end" if ends[0] == "start" else "start")
            length = sr.length
            for _ in range(12):
                node = int(cur.start_node if entry_end == "start" else cur.end_node)
                attach = cur.start if entry_end == "start" else cur.end
                here = at.get(node, [])
                if attach[0] in ("route", "ring") or node in route_nodes or len(here) != 2:
                    break
                nxt = [(k, e) for k, e in here if k != cur.index]
                if len(nxt) != 1:
                    break
                k, e = nxt[0]
                cur = by_index[k]
                entry_end = "end" if e == "start" else "start"
                length += cur.length
            else:
                continue
            if cur.index in done or length < NO_EXIT_MIN_M or cur.length < NO_EXIT_IN_M + 5.0:
                continue
            if attach[0] in ("cut",):
                continue
            done.add(cur.index)
            cm = cur.model
            if entry_end == "start":  # drivers turning in move along +s
                s = float(cm.s[0]) + NO_EXIT_IN_M
                p, f, left = cm.at(s)
                hw = float(np.interp(s, cm.s, cm.half_width))
                xz = np.asarray(p)[[0, 2]] - np.asarray(left)[[0, 2]] * (hw + cur.shoulder + 2.3)
                face = -np.asarray(f)[[0, 2]]
            else:
                s = float(cm.s[-1]) - NO_EXIT_IN_M
                p, f, left = cm.at(s)
                hw = float(np.interp(s, cm.s, cm.half_width))
                xz = np.asarray(p)[[0, 2]] + np.asarray(left)[[0, 2]] * (hw + cur.shoulder + 2.3)
                face = np.asarray(f)[[0, 2]]
            self.add(SIGN_NO_EXIT, xz, face, ref=f"noexit:{cur.index}")


def _into(d: np.ndarray, v: np.ndarray) -> bool:
    """Whether another node of the junction at offset `v` lies along the arm direction `d`
    (within a connector's length)."""
    dist = float(np.hypot(*v))
    return 0.5 < dist <= CONNECTOR_M and float(d @ v) / dist > 0.7


def _advance_m(v_kmh: float, adv_kmh: float) -> float:
    """Advance placement of an alignment warning (module notes, ASSUMED)."""
    dv = (v_kmh / 3.6) ** 2 - (adv_kmh / 3.6) ** 2
    return float(np.clip(dv / (2 * 3.0) + 10.0, 30.0, 150.0))


def _measured_near(it: StreetItem, existing: Sequence[StreetItem], group, radius: float) -> bool:
    g = group(it.kind)
    for e in existing:
        if group(e.kind) != g:
            continue
        if it.kind == SIGN_STREET_NAME and e.text != it.text:
            continue
        if math.hypot(e.position[0] - it.position[0], e.position[2] - it.position[2]) > radius:
            continue
        if it.facing[0] * e.facing[0] + it.facing[1] * e.facing[1] < 0.5:
            continue
        return True
    return False


def _beside_driveways(it: StreetItem, net, existing: Sequence[StreetItem]):
    """The position of a sign's post, off a driveway it would stand on; one that hangs on a stop
    or yield sign stays there."""
    x, y, z = it.position
    lanes = getattr(net, "driveway_area", None)
    if not on_driveway((x, z), lanes):
        return it.position
    hosts = [h.position for h in existing if h.kind in (SIGN_STOP, SIGN_YIELD)]
    if any(math.hypot(h[0] - x, h[2] - z) < 0.5 for h in hosts):
        return it.position
    road = shapely.union_all([net.urban_base, net.polygons.get("asphalt")])
    nx, nz = free_spot((x, z), it.facing, lanes, road)
    return (nx, y, nz)


def standard_signs(
    pl,
    net,
    *,
    route_oneway: np.ndarray | None,
    clear: Callable[[list[StreetItem]], list[StreetItem]],
    group: Callable[[str], str],
) -> tuple[list[StreetItem], Counter]:
    """The rule-made standard signs (module notes) for planner `pl` (`furniture._Planner`,
    after its other items) and the road network `net`: cleared off the drivable surface
    (`clear`), without those a measured or earlier sign of the same family replaces
    (`group` = `furniture._dedupe_group`). Returns (items, counts per kind and why dropped)."""
    stats: Counter = Counter()
    if net is None:
        return [], stats
    existing = list(pl.items)

    def place(kind, xz, facing, text, ref) -> StreetItem:
        y = float(np.asarray(pl.ground(np.asarray(xz, float).reshape(1, 2))).reshape(-1)[0])
        return StreetItem(kind, (float(xz[0]), y, float(xz[1])),
                          (float(facing[0]), float(facing[1])), "rule", text, ref)  # fmt: skip

    ctx = _Ctx(pl, net, route_oneway, pl.ground, place)
    ctx.street_names(existing)
    ctx.alignment()
    ctx.lane_signs()
    ctx.one_way()
    ctx.keep_right()
    ctx.no_exit()
    # Measured (and earlier rule) signs first; a main sign's tab goes with it.
    gone: set[str] = set()
    kept = []
    for it in ctx.items:
        r = DEDUPE_M.get(group(it.kind), 12.0)
        if _measured_near(it, existing, group, r):
            stats[f"replaced:{group(it.kind)}"] += 1
            if it.ref.startswith("align:") and not it.kind.startswith(SIGN_ADVISORY):
                gone.add(it.ref)
            continue
        kept.append(it)
    kept = [it for it in kept if not (it.ref in gone and it.kind.startswith(SIGN_ADVISORY))]
    out = clear(kept)
    # Blades of one post stay together (clearance moves each item on its own), and a sign with
    # its tab where a driveway makes it move.
    first: dict[object, tuple[float, float, float]] = {}
    snapped = []
    for it in out:
        post = it.ref if it.kind == SIGN_STREET_NAME else tuple(np.round(it.position, 1))
        if post not in first:
            first[post] = _beside_driveways(it, net, existing)
        if it.kind == SIGN_STREET_NAME or first[post] != it.position:
            it = dataclasses.replace(it, position=first[post])
        snapped.append(it)
    for it in snapped:
        stats[group(it.kind) if it.kind.startswith(SIGN_ADVISORY) else it.kind] += 1
    return snapped, stats
