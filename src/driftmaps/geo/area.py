"""Free roam areas: which streets a map of a square holds, before anything is built.

`plan_area(spec)` fetches the OSM streets of a box and works out

- the **streets kept**: public roads joined to each other inside the box (a street that can
  only be reached from outside is left out: nobody could drive to it);
- the **strokes**: one street followed straight on through its junctions (`pair_ends`);
- the **spine**: the one stroke `build.py` builds as its "route" (see docs/FREE_ROAM.md): two
  way, never turning at a corner, preferably from edge to edge, with room for the grid;
- a closed **loop** along real streets past the grid, for the AI line and lap timing.

Everything here is topology in a local metric frame; `geometry.area` builds on it."""

from __future__ import annotations

import heapq
import math
import re
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import shapely

from driftmaps.geo.overpass import NetworkData, OsmData, Way, fetch_network, paved_within
from driftmaps.geo.private_roads import open_streets
from driftmaps.geo.project import LocalProjection
from driftmaps.geo.router import Continuation, Route, bridges_along, route_from_path
from driftmaps.geo.splits import close_splits
from driftmaps.geometry.network import NetWay, is_oneway, surface_class, way_kind

__all__ = [
    "AreaError",
    "AreaPlan",
    "AreaSpec",
    "Chain",
    "StreetEnd",
    "area_chains",
    "find_loop",
    "pair_ends",
    "parse_area",
    "plan_area",
    "plan_grown_area",
    "strokes",
]

M_PER_DEG = 111_320.0
MIN_SIDE_M = 400.0
GROW_M, GROW_STEP_M = 800.0, 200.0  # `plan_grown_area`
REACH_SHARE = 0.6  # ... and when less than this of the streets can be reached
MAX_AREA_KM2 = 6.25  # refused above this: everything is loaded at once
TOWN_KM_PER_KM2 = 4.0  # residential streets: a town, not farmland
WARN_AREA_KM2 = 4.2  # 2 x 2 km is what the size budget is made for
FETCH_MARGIN_M = 200.0  # streets fetched this far outside: they carry on past the edge
EDGE_SETBACK_M = 1.0  # the spine's ribbon stops this far inside the edge

MAX_TURN_DEG = 55.0  # a street goes "straight on" up to this bend at a junction ...
MAX_TURN_NAMED_DEG = 100.0  # ... or this one when it keeps its name
SPINE_MIN_M = 320.0
SPINE_CLASS = {"tertiary": 0.0, "secondary": 150.0, "unclassified": 150.0, "residential": 250.0,
               "primary": 400.0}  # fmt: skip
LOOP_WANT_M = 4500.0  # the AI loop is about this long at most
LOOP_MIN_M = 900.0
OWN_NODE = 9_000_000_000_000_000  # ids of the nodes made here (far above any OSM id)

_RANK = {"motorway": 7, "trunk": 6, "primary": 5, "secondary": 4, "tertiary": 3,
         "unclassified": 2, "residential": 2, "living_street": 1, "road": 1, "busway": 1,
         "service": 0, "track": 0}  # fmt: skip


class AreaError(ValueError):
    """The area cannot be built; the message says why in plain words."""


class AreaTooSmall(AreaError):
    """No street in the area can hold the start line and pits; a bigger area may have one."""


def street_rank(highway: str) -> int:
    """How important a road class is (a link counts as its class)."""
    return _RANK.get(highway.removesuffix("_link"), 0)


# --------------------------------------------------------------------------------------------
# The box
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AreaSpec:
    """A box in degrees."""

    south: float
    west: float
    north: float
    east: float

    @classmethod
    def around(cls, lat: float, lon: float, side_m: float) -> AreaSpec:
        dlat = side_m / 2.0 / M_PER_DEG
        dlon = dlat / max(math.cos(math.radians(lat)), 0.1)
        return cls(lat - dlat, lon - dlon, lat + dlat, lon + dlon)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.south + self.north) / 2.0, (self.west + self.east) / 2.0

    @property
    def size_m(self) -> tuple[float, float]:
        """(east-west, north-south) metres."""
        lat = math.radians(self.centre[0])
        return (
            (self.east - self.west) * M_PER_DEG * math.cos(lat),
            (self.north - self.south) * M_PER_DEG,
        )

    @property
    def km2(self) -> float:
        w, h = self.size_m
        return w * h / 1e6

    def check(self) -> str | None:
        """Raise `AreaError` for a box that cannot be built; a warning for a heavy one."""
        vals = (self.south, self.west, self.north, self.east)
        if not all(math.isfinite(v) for v in vals) or not (
            -85 <= self.south < self.north <= 85 and -180 <= self.west < self.east <= 180
        ):
            raise AreaError("the area's corners are not a valid box")
        w, h = self.size_m
        if min(w, h) < MIN_SIDE_M - 1.0:  # (a box of just that size, in rounded degrees)
            raise AreaError(
                f"the area is {w / 1000:.2f} x {h / 1000:.2f} km; each side must be at least "
                f"{MIN_SIDE_M / 1000:.1f} km"
            )
        if self.km2 > MAX_AREA_KM2:
            raise AreaError(
                f"the area is {w / 1000:.1f} x {h / 1000:.1f} km ({self.km2:.1f} km2); the "
                f"limit is {MAX_AREA_KM2:g} km2 (2.5 x 2.5 km), because the game loads all of "
                "it at once"
            )
        if self.km2 > WARN_AREA_KM2:
            return (
                f"This area is {self.km2:.1f} km2. Above 4 km2 (2 x 2 km) the map gets heavy "
                "for a laptop."
            )
        return None

    def corners(self) -> np.ndarray:
        """(4, 2) lon/lat, counter-clockwise from the south-west."""
        return np.array(
            [[self.west, self.south], [self.east, self.south], [self.east, self.north],
             [self.west, self.north]]
        )  # fmt: skip

    def sweep(self, pitch_m: float) -> np.ndarray:
        """(K, 2) lon/lat of a line sweeping the box in rows at most `pitch_m` apart: an
        "along the route" query with a radius of half the pitch or more covers the box."""
        w, h = self.size_m
        rows = max(1, math.ceil(h / pitch_m))
        lats = self.south + (np.arange(rows) + 0.5) / rows * (self.north - self.south)
        cols = max(2, math.ceil(w / 100.0) + 1)
        lons = np.linspace(self.west, self.east, cols)
        out = [np.stack([lons if k % 2 == 0 else lons[::-1], np.full(cols, lat)], axis=1)
               for k, lat in enumerate(lats)]  # fmt: skip
        return np.concatenate(out)


def parse_area(text: str) -> AreaSpec:
    """`LAT,LON,LAT,LON` (two opposite corners) or `LAT,LON,SIZE` (centre and side, in metres
    or with a unit: `2000`, `2000m`, `2km`)."""
    parts = [p.strip() for p in text.split(",")]
    try:
        if len(parts) == 4:
            a, b, c, d = (float(p) for p in parts)
            spec = AreaSpec(min(a, c), min(b, d), max(a, c), max(b, d))
        elif len(parts) == 3:
            m = re.fullmatch(r"([0-9.]+)\s*(km|m)?", parts[2].lower())
            if m is None:
                raise ValueError
            side = float(m[1]) * (1000.0 if m[2] == "km" else 1.0)
            spec = AreaSpec.around(float(parts[0]), float(parts[1]), side)
        else:
            raise ValueError
    except ValueError:
        raise AreaError(
            "an area is LAT,LON,LAT,LON (two corners) or LAT,LON,SIZE (centre and side, "
            "for example 43.5,-79.8,2km)"
        ) from None
    spec.check()
    return spec


# --------------------------------------------------------------------------------------------
# Chains and strokes
# --------------------------------------------------------------------------------------------


@dataclass
class Chain:
    """A piece of street between two junctions."""

    nodes: list[int]
    xy: np.ndarray  # (K, 2) metres (x east, y north), aligned with `nodes`
    name: str
    highway: str
    oneway: int  # +1 along the nodes, -1 against, 0 both ways
    ring: bool = False
    paved: bool = True
    s: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        d = np.linalg.norm(np.diff(self.xy, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(d)])

    @property
    def length(self) -> float:
        return float(self.s[-1])


@dataclass(frozen=True)
class StreetEnd:
    """One end of a piece of street at a junction, for `pair_ends`: `away` is the unit vector
    pointing along the piece away from the junction, `flow` +1 when its traffic only leaves
    the junction, -1 when it only arrives, 0 for two-way."""

    key: tuple[int, str]  # (piece, "start" | "end")
    away: np.ndarray
    name: str
    highway: str
    flow: int = 0


def pair_ends(ends: Sequence[StreetEnd]) -> list[tuple[tuple[int, str], tuple[int, str]]]:
    """Which pieces carry on into each other at one junction: the best pairs first, by the
    bend between them, their names and their classes; each end is used once."""
    scored = []
    for i, a in enumerate(ends):
        for b in ends[i + 1 :]:
            if a.key[0] == b.key[0] or (a.flow and a.flow == b.flow):
                continue  # a piece never follows itself; two one-ways both leaving cannot join
            bend = math.degrees(math.acos(float(np.clip(-a.away @ b.away, -1.0, 1.0))))
            same = bool(a.name) and a.name == b.name
            if bend > (MAX_TURN_NAMED_DEG if same else MAX_TURN_DEG):
                continue
            ranks = abs(street_rank(a.highway) - street_rank(b.highway))
            cost = bend + (0.0 if same else 45.0) + 10.0 * ranks
            scored.append((cost, a.key, b.key))
    used: set[tuple[int, str]] = set()
    out = []
    for _, a, b in sorted(scored):
        if a not in used and b not in used:
            used |= {a, b}
            out.append((a, b))
    return out


def link_pieces(
    n: int, pairs: Sequence[tuple[tuple[int, str], tuple[int, str]]]
) -> list[list[tuple[int, bool]]]:
    """The strokes: lists of (piece, reversed) in driving order, every piece once."""
    nxt: dict[tuple[int, str], tuple[int, str]] = {}
    for a, b in pairs:
        nxt[a], nxt[b] = b, a
    seen: set[int] = set()
    out = []

    def follow(piece: int, leave: str) -> list[tuple[int, bool]]:
        run = []
        while piece not in seen:
            seen.add(piece)
            run.append((piece, leave == "start"))
            joined = nxt.get((piece, leave))
            if joined is None:
                break
            piece, leave = joined[0], "end" if joined[1] == "start" else "start"
        return run

    for k in range(n):  # from the free ends first ...
        if k not in seen:
            if (k, "start") not in nxt:
                out.append(follow(k, "end"))
            elif (k, "end") not in nxt:
                out.append(follow(k, "start"))
    for k in range(n):  # ... then what goes round in circles
        if k not in seen:
            out.append(follow(k, "end"))
    return out


def _away(xy: np.ndarray, reach_m: float = 15.0) -> np.ndarray:
    d = np.linalg.norm(xy - xy[0], axis=1)
    far = np.flatnonzero(d >= reach_m)
    v = xy[int(far[0]) if len(far) else -1] - xy[0]
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def area_chains(ways: Sequence[NetWay]) -> list[Chain]:
    """The street pieces between junctions of the drivable ways (roundabouts included). A
    piece also ends where its name, class or one-way changes."""
    segs: dict[int, list[tuple[int, int, bool]]] = defaultdict(list)  # node -> (nbr, way, fwd)
    pos: dict[int, np.ndarray] = {}
    tags: dict[int, Mapping[str, str]] = {}
    ring: dict[int, bool] = {}
    for w in sorted(ways, key=lambda w: w.id):
        kind = way_kind(w.tags)
        if kind not in ("road", "ring"):
            continue
        tags[w.id], ring[w.id] = w.tags, kind == "ring"
        for nid, p in zip(w.nodes, w.xz, strict=True):
            pos.setdefault(int(nid), np.asarray(p, np.float64))
        for a, b in zip(w.nodes[:-1], w.nodes[1:], strict=True):
            if a != b:
                segs[int(a)].append((int(b), w.id, True))
                segs[int(b)].append((int(a), w.id, False))

    def look(way: int, fwd: bool) -> tuple:
        t = tags[way]
        return (t.get("name", ""), t.get("highway", ""), is_oneway(t) * (1 if fwd else -1),
                ring[way])  # fmt: skip

    def through(n: int) -> bool:
        e = segs[n]
        return len(e) == 2 and e[0][0] != e[1][0] and look(e[0][1], not e[0][2]) == look(*e[1][1:])

    seen: set[tuple[int, int, int]] = set()
    out: list[Chain] = []

    def walk(start: int, first: tuple[int, int, bool]) -> None:
        nodes, (cur, way, fwd) = [start], first
        head = first
        while True:
            seen.add((min(nodes[-1], cur), max(nodes[-1], cur), way))
            prev = nodes[-1]
            nodes.append(cur)
            if cur == start or not through(cur):
                break
            nxt = [e for e in segs[cur] if e[0] != prev]
            if not nxt or (min(cur, nxt[0][0]), max(cur, nxt[0][0]), nxt[0][1]) in seen:
                break
            cur, way, fwd = nxt[0]
        name, highway, ow, is_ring = look(head[1], head[2])
        xy = np.array([pos[n] for n in nodes]) * np.array([1.0, -1.0])  # AC Z is south
        out.append(Chain(nodes, xy, name, highway, ow, is_ring,
                         surface_class(tags[head[1]]) == "asphalt"))  # fmt: skip

    for only_ends in (True, False):
        for n in sorted(segs):
            if only_ends and through(n):
                continue
            for e in sorted(segs[n]):
                if (min(n, e[0]), max(n, e[0]), e[1]) not in seen:
                    walk(n, e)
    return out


def strokes(chains: Sequence[Chain]) -> list[list[tuple[int, bool]]]:
    """The chains joined straight on through junctions; roundabouts end a stroke."""
    at: dict[int, list[StreetEnd]] = defaultdict(list)
    ring_nodes = {n for c in chains if c.ring for n in c.nodes}
    for k, c in enumerate(chains):
        if c.ring:
            continue
        for node, end, xy, flow in (
            (c.nodes[0], "start", c.xy, c.oneway),
            (c.nodes[-1], "end", c.xy[::-1], -c.oneway),
        ):
            if node not in ring_nodes:
                at[node].append(StreetEnd((k, end), _away(xy), c.name, c.highway, flow))
    pairs = [p for node in sorted(at) for p in pair_ends(at[node])]
    return link_pieces(len(chains), pairs)


# --------------------------------------------------------------------------------------------
# The spine and the loop
# --------------------------------------------------------------------------------------------


@dataclass
class Spine:
    """The street built as the route: its node path A to B, and what lies beyond each end."""

    path: list[int]
    before: tuple[np.ndarray, tuple[int, ...]]  # (xy from A outwards, nodes passed)
    after: tuple[np.ndarray, tuple[int, ...]]
    run_up_m: float
    run_off_m: float
    name: str
    length_m: float
    at_edge: tuple[bool, bool] = (True, True)


def _cut_xy(xy: np.ndarray, length: float) -> np.ndarray:
    """The first `length` metres of a polyline."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    if length >= s[-1]:
        return xy
    end = np.array([np.interp(length, s, xy[:, 0]), np.interp(length, s, xy[:, 1])])
    return np.vstack([xy[s < length - 1e-6], end])


def find_spines(
    chains: Sequence[Chain],
    runs: Sequence[Sequence[tuple[int, bool]]],
    inside: Callable[[np.ndarray], np.ndarray],
    need_behind_m: float,
    need_ahead_m: float = 40.0,
) -> list[Spine]:
    """The streets that could be the route ribbon (module notes), best first. `inside(xy)`:
    in the box."""
    crossings: dict[int, int] = defaultdict(int)
    for c in chains:
        crossings[c.nodes[0]] += 1
        crossings[c.nodes[-1]] += 1
    found: list[tuple[float, Spine]] = []
    for run in runs:
        parts = [chains[k] for k, _ in run]
        if any(c.oneway or c.ring or not c.paved for c in parts):
            # keep the longest two-way, paved stretch
            ok = [not (c.oneway or c.ring) and c.paved for c in parts]
            cuts, cur = [], []
            for item, good in zip(run, ok, strict=True):
                if good:
                    cur.append(item)
                elif cur:
                    cuts.append(cur)
                    cur = []
            if cur:
                cuts.append(cur)
        else:
            cuts = [list(run)]
        for piece in cuts:
            nodes: list[int] = []
            xy: list[np.ndarray] = []
            for k, rev in piece:
                n = chains[k].nodes[::-1] if rev else chains[k].nodes
                p = chains[k].xy[::-1] if rev else chains[k].xy
                nodes += n if not nodes else n[1:]
                xy.append(p if not xy else p[1:])
            line = np.concatenate(xy)
            if len(set(nodes)) != len(nodes):
                continue  # crosses itself
            got = _spine_on(nodes, line, inside, crossings, need_behind_m, need_ahead_m)
            if got is None:
                continue
            path, before, after, up, off, length, edges = got
            by_len: dict[str, float] = defaultdict(float)
            for k, _ in piece:
                by_len[chains[k].highway] += chains[k].length
            cls = max(by_len, key=by_len.get)
            if cls not in SPINE_CLASS:
                continue
            score = length + 800.0 * sum(edges) - SPINE_CLASS[cls]
            names = [chains[k].name for k, _ in piece if chains[k].name]
            name = max(set(names), key=names.count) if names else ""
            found.append((score, Spine(path, before, after, up, off, name, length, edges)))
    return [sp for _, sp in sorted(found, key=lambda f: -f[0])]


def _spine_on(nodes, line, inside, crossings, need_behind, need_ahead):
    """A and B on one street: (path, before, after, run-up, run-off, length, ends at the
    edge) or None when it is too short."""
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    if s[-1] < SPINE_MIN_M:
        return None
    t = np.arange(0.0, s[-1], 1.0)
    p = np.stack([np.interp(t, s, line[:, 0]), np.interp(t, s, line[:, 1])], axis=1)
    ok = inside(p)
    # the longest run inside the box
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(np.int8), [0]])))
    if not len(edges):
        return None
    runs = edges.reshape(-1, 2)
    a, b = runs[int(np.argmax(runs[:, 1] - runs[:, 0]))]
    s0, s1 = float(t[a]), float(t[b - 1])
    at_edge0, at_edge1 = a > 0, b < len(t)
    # Off the edge the street has to stop short of its own end (a corner or a dead end).
    s0 += EDGE_SETBACK_M if at_edge0 else 14.0
    s1 -= EDGE_SETBACK_M if at_edge1 else 14.0
    if s1 - s0 < SPINE_MIN_M:
        return None
    busy = np.array([crossings[n] > 1 for n in nodes])
    want = s0 + need_behind
    cand = [i for i in range(len(nodes)) if want <= s[i] <= s1 - need_ahead - 20.0]
    if len(cand) < 2:
        return None
    # A: few junctions in the grid behind it, and not far along.
    def cost(i: int) -> float:
        grid = busy & (s > s[i] - need_behind) & (s < s[i] + 5.0)
        joins = busy & (s > s0) & (s <= s[i] - need_behind)  # where a lap can come back in
        return 100.0 * int(grid.sum()) + 0.05 * (s[i] - want) + (0.0 if joins.any() else 1000.0)

    ib = cand[-1]
    starts = [i for i in cand[:-1] if s[ib] - s[i] >= 40.0]
    if not starts:
        return None
    ia = min(starts, key=cost)
    before = line[: ia + 1][::-1]
    after = line[ib:]
    # The nodes passed, and the one past the edge: that whole segment is the ribbon's. An end
    # inside the box gets a node of its own instead (`plan_area`).
    up, off = float(s[ia] - s0), float(s1 - s[ib])
    b_xy, a_xy = _cut_xy(before, up), _cut_xy(after, off)
    kb = max(i for i in range(ia + 1) if s[i] <= s0)
    ka = min(i for i in range(ib, len(nodes)) if s[i] >= s1)
    b_nodes = tuple(nodes[ia - j] for j in range(ia - kb + 1))
    a_nodes = tuple(nodes[ib : ka + 1])
    return (nodes[ia : ib + 1], (b_xy, b_nodes), (a_xy, a_nodes), up, off, s1 - s0,
            (at_edge0, at_edge1))  # fmt: skip


def find_loop(
    chains: Sequence[Chain],
    inside: Callable[[np.ndarray], np.ndarray],
    spine: Spine,
    behind_m: float,
) -> list[int] | None:
    """A closed node path (first == last) along legal directions that drives the spine from
    `behind_m` before A towards B, never the same street twice; None when there is none."""
    # Directed arcs over the chains that lie wholly in the box.
    arcs: list[tuple[int, bool]] = []
    out_of: dict[int, list[int]] = defaultdict(list)
    for k, c in enumerate(chains):
        if not inside(c.xy).all() or (street_rank(c.highway) == 0 and not c.ring):
            continue
        for rev in (False, True):
            if c.oneway == (1 if rev else -1):
                continue
            out_of[c.nodes[-1] if rev else c.nodes[0]].append(len(arcs))
            arcs.append((k, rev))

    def ends(i: int) -> tuple[int, int]:
        k, rev = arcs[i]
        n = chains[k].nodes
        return (n[-1], n[0]) if rev else (n[0], n[-1])

    drive = list(spine.before[1][::-1]) + spine.path[1:]
    order = {n: i for i, n in enumerate(drive)}
    ia = order[spine.path[0]]
    along = []  # the spine's arcs in driving order
    for i, (k, rev) in enumerate(arcs):
        n = chains[k].nodes[::-1] if rev else chains[k].nodes
        if all(x in order for x in n) and all(
            order[y] == order[x] + 1 for x, y in zip(n[:-1], n[1:], strict=True)
        ):
            along.append((order[n[0]], order[n[-1]], i))
    along.sort()
    need: list[int] = []
    for _, _, i in reversed([x for x in along if x[0] < ia]):
        need.insert(0, i)
        if _dist_to(chains, arcs, need, spine.path[0]) >= behind_m:
            break
    ahead = [i for a, _, i in along if a >= ia]
    if not need and not ahead:
        return None
    if ahead and (not need or ends(need[-1])[1] == spine.path[0]):
        need.append(ahead[0])
    if not need:
        return None
    if any(ends(x)[1] != ends(y)[0] for x, y in zip(need[:-1], need[1:], strict=True)):
        return None
    used = {arcs[i][0] for i in need}

    def dijkstra(src: int, banned: set[int], reverse: bool) -> tuple[dict, dict]:
        into: dict[int, list[int]] = defaultdict(list)
        if reverse:
            for i in range(len(arcs)):
                into[ends(i)[1]].append(i)
        dist = {src: 0.0}
        prev: dict[int, int] = {}
        heap = [(0.0, src)]
        while heap:
            d, i = heapq.heappop(heap)
            if d > dist[i]:
                continue
            nbrs = into[ends(i)[0]] if reverse else out_of[ends(i)[1]]
            for j in nbrs:
                k = arcs[j][0]
                if k in banned or k == arcs[i][0]:
                    continue
                nd = d + chains[k].length + 15.0
                if nd < dist.get(j, math.inf):
                    dist[j], prev[j] = nd, i
                    heapq.heappush(heap, (nd, j))
        return dist, prev

    fwd, fprev = dijkstra(need[-1], used, False)
    goal, gprev = dijkstra(need[0], used, True)
    req = sum(chains[arcs[i][0]].length for i in need)
    options = []
    for i in fwd:
        if i in goal and i != need[-1] and i != need[0]:
            total = req + fwd[i] + goal[i] - chains[arcs[i][0]].length
            options.append((total <= LOOP_WANT_M, total if total <= LOOP_WANT_M else -total, i))
    if ends(need[-1])[1] == ends(need[0])[0]:
        return _path_nodes(chains, arcs, need)
    for _, _, mid in sorted(options, reverse=True):
        first, i = [mid], mid
        while fprev.get(i) is not None and fprev[i] != need[-1]:
            i = fprev[i]
            first.insert(0, i)
        last, i = [], mid
        while gprev.get(i) is not None and gprev[i] != need[0]:
            i = gprev[i]
            last.append(i)
        whole = need + first + last
        streets = [arcs[i][0] for i in whole]
        if len(set(streets)) == len(streets):
            nodes = _path_nodes(chains, arcs, whole)
            length = sum(chains[k].length for k in streets)
            if length >= LOOP_MIN_M and len(set(nodes)) == len(nodes) - 1:
                return nodes
    return None


def _path_nodes(chains, arcs, seq) -> list[int]:
    nodes: list[int] = []
    for i in seq:
        k, rev = arcs[i]
        n = chains[k].nodes[::-1] if rev else chains[k].nodes
        nodes += n if not nodes else n[1:]
    return [int(n) for n in nodes]


def _dist_to(chains, arcs, seq, node: int) -> float:
    """Metres from the start of the arcs `seq` to `node`."""
    total = 0.0
    for i in seq:
        k, rev = arcs[i]
        c = chains[k]
        if node in c.nodes:
            s = float(c.s[c.nodes.index(node)])
            return total + (c.length - s if rev else s)
        total += c.length
    return total


# --------------------------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------------------------


@dataclass
class AreaPlan:
    """What `build_area` needs (module notes)."""

    spec: AreaSpec
    osm: NetworkData  # the streets kept (whole ways) and the tagged nodes
    route: Route
    ends: tuple[Continuation, Continuation]
    run_up_m: float
    run_off_m: float
    spine_name: str
    loop_lonlat: np.ndarray | None  # (K, 2) the AI loop's nodes, first == last
    loop_nodes: list[int] | None
    street_km: float
    unreachable: list[str] = field(default_factory=list)  # streets left out, by name
    warning: str | None = None
    reached: float = 1.0  # the share of the box's streets (by weight, `_way_km`) that is kept


def _kept(ways: Sequence[NetWay], inside, start: set[int]) -> tuple[set[int], dict[int, set[int]]]:
    """Ids of the ways that can be reached from the nodes `start` without leaving the box."""
    nodes_of: dict[int, set[int]] = {}
    at: dict[int, set[int]] = defaultdict(set)
    for w in ways:
        if way_kind(w.tags) not in ("road", "ring"):
            continue
        ok = inside(np.asarray(w.xz) * np.array([1.0, -1.0]))
        mine = {int(n) for n, k in zip(w.nodes, ok, strict=True) if k}
        nodes_of[w.id] = mine
        for n in mine:
            at[n].add(w.id)
    todo = [w for n in start for w in at.get(n, ())]
    seen: set[int] = set()
    while todo:
        w = todo.pop()
        if w in seen:
            continue
        seen.add(w)
        for n in nodes_of[w]:
            todo += [x for x in at[n] if x not in seen]
    return seen, nodes_of


_WEIGHT = {"motorway": 0.0, "trunk": 3.0, "primary": 3.0, "secondary": 3.0, "tertiary": 2.0,
           "service": 0.2}  # fmt: skip


def _way_km(ways: Sequence[NetWay], inside) -> dict[int, float]:
    """Way id -> its length in the box, km; a main road counts more, a parking lane less."""
    out = {}
    for w in ways:
        if way_kind(w.tags) not in ("road", "ring"):
            continue
        xy = np.asarray(w.xz) * np.array([1.0, -1.0])
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        cls = w.tags.get("highway", "").removesuffix("_link")
        out[w.id] = float(seg[inside(0.5 * (xy[1:] + xy[:-1]))].sum()) / 1000.0
        out[w.id] *= _WEIGHT.get(cls, 1.0)
    return out


def _own_ends(spine: Spine, ways: list[Way], proj: LocalProjection) -> tuple[Spine, list[Way]]:
    """Where the spine's ribbon stops inside the box (short of a corner or a dead end), put a
    node there: the rest of that street is then a side road that starts at the ribbon's end."""
    for k, part in enumerate((spine.before, spine.after)):
        if spine.at_edge[k] or len(part[1]) < 2:
            continue
        xy, passed = part
        a, b, new = passed[-2], passed[-1], OWN_NODE + k
        ll = np.array([np.asarray(v).reshape(-1)[0] for v in proj.to_lonlat(*xy[-1])])
        out = []
        for w in ways:
            nodes = list(w.nodes)
            at = [i for i in range(len(nodes) - 1) if {nodes[i], nodes[i + 1]} == {a, b}]
            if at:
                nodes.insert(at[0] + 1, new)
                w = replace(w, nodes=tuple(nodes),
                            lonlat=np.insert(np.asarray(w.lonlat), at[0] + 1, ll,
                                             axis=0))  # fmt: skip
            out.append(w)
        ways = out
        part = (xy, (*passed[:-1], new))
        spine = replace(spine, **{"before" if k == 0 else "after": part})
    return spine, ways


def plan_grown_area(spec: AreaSpec, *, grow_m: float = GROW_M, **kw) -> AreaPlan:
    """`plan_area`, with the box made bigger (by up to `grow_m`, in steps) when no street in it
    can hold the start line and pits, or when that street does not lead to the main roads: any
    place on the map gives a track of that place."""
    best: tuple[AreaPlan, float] | None = None
    error: AreaTooSmall | None = None
    w, h = spec.size_m
    for grown in np.arange(0.0, grow_m + 1.0, GROW_STEP_M):
        if grown and (w + grown) * (h + grown) / 1e6 > MAX_AREA_KM2:
            break
        lat = grown / 2.0 / M_PER_DEG
        dlon = lat / max(math.cos(math.radians(spec.centre[0])), 0.1)
        box = AreaSpec(spec.south - lat, spec.west - dlon, spec.north + lat, spec.east + dlon)
        try:
            plan = plan_area(box if grown else spec, **kw)
        except AreaTooSmall as e:
            error = error or e
            continue
        if best is None or plan.reached > best[0].reached + 0.1:
            best = plan, float(grown)
        if plan.reached >= REACH_SHARE:
            break
    if best is None:
        raise error or AreaTooSmall("this area is too small")
    plan, grown = best
    if grown:
        why = "The main roads of the area you chose do not meet inside it"
        if error:
            why = "No street in the area you chose was long enough for the start line and pits"
        w, h = plan.spec.size_m
        note = f"{why}, so it was made bigger: {w / 1000:.1f} x {h / 1000:.1f} km."
        plan = replace(plan, warning=" ".join(x for x in (note, plan.warning) if x))
    return plan


def plan_area(
    spec: AreaSpec,
    *,
    behind_m: float,
    cache_dir: Path | None = None,
    offline: bool = False,
    osm: NetworkData | None = None,
) -> AreaPlan:
    """Fetch the streets of the box and choose the spine and the loop. `behind_m`: the street
    the grid and pits need behind the start line."""
    warning = spec.check()
    if osm is None:
        pitch = 300.0
        osm = fetch_network(
            spec.sweep(pitch), around_m=FETCH_MARGIN_M + pitch / 2.0, cache_dir=cache_dir,
            offline=offline,
        )  # fmt: skip
    proj = LocalProjection(*spec.centre)
    half = np.array(spec.size_m) / 2.0

    def inside(xy: np.ndarray) -> np.ndarray:
        return np.all(np.abs(np.asarray(xy).reshape(-1, 2)) <= half, axis=1)

    def closed(tags: Mapping[str, str]) -> bool:
        return tags.get("access") in ("private", "no") and tags.get("highway") == "service"

    osm = replace(osm, ways=open_streets(osm.ways))
    osm = replace(osm, ways=paved_within(osm.ways, shapely.box(*-half, *half), proj))
    osm, _ = close_splits(osm, proj)
    ways = []
    for w in osm.ways:
        if closed(w.tags) and way_kind(w.tags) == "road":
            continue
        xy = proj.to_xy(w.lonlat)
        ways.append(NetWay(w.id, w.nodes, xy * np.array([1.0, -1.0]), w.tags))
    chains = area_chains(ways)
    if not any(inside(c.xy).any() for c in chains):
        raise AreaTooSmall("there are no public streets in this area")
    spines = find_spines(chains, strokes(chains), inside, behind_m)
    if not spines:
        raise AreaTooSmall(
            "this area has no straight-on two-way street long enough for the start line and "
            f"pits (about {SPINE_MIN_M:.0f} m); move it or make it bigger"
        )
    # Only from a street that leads to (nearly) all the streets there are: the box may hold a
    # crescent of its own beside the main road, and what cannot be reached is left out.
    km_of = _way_km(ways, inside)
    reach: dict[int, float] = {}  # by the smallest way id of what is reached from it
    share = []
    for sp in spines:
        known = next((k for k in reach if k in set(sp.path)), None)
        got = _kept(ways, inside, set(sp.path))[0] if known is None else None
        share.append(sum(km_of.get(w, 0.0) for w in got) if got is not None else reach[known])
        if got is not None:
            reach.update({n: share[-1] for w in ways if w.id in got for n in w.nodes})
    spines = [sp for sp, km in zip(spines, share, strict=True) if km >= 0.8 * max(share)]
    reached = max(share) / max(sum(km_of.values()), 1e-9)
    # The best street that a lap can use; without any lap, simply the best street.
    laps = ((sp, find_loop(chains, inside, sp, behind_m)) for sp in spines[:8])
    spine, _ = next((x for x in laps if x[1]), (spines[0], None))
    keep, nodes_of = _kept(ways, inside, set(spine.path))
    lost: dict[str, float] = defaultdict(float)
    kept_ways = []
    ids = {w.id for w in ways}
    for w in osm.ways:
        if w.id not in ids:
            continue
        kind = way_kind(w.tags)
        if kind in ("road", "ring") and w.id not in keep:
            if nodes_of.get(w.id):
                lost[w.tags.get("name", "") or "unnamed service road"] += 1
            continue
        kept_ways.append(w)
    spine, kept_ways = _own_ends(spine, kept_ways, proj)
    data = replace(osm, ways=tuple(kept_ways))
    ways = [
        NetWay(w.id, w.nodes, proj.to_xy(w.lonlat) * np.array([1.0, -1.0]), w.tags)
        for w in kept_ways
    ]
    kept_net = [w for w in ways if w.id in keep]
    chains = area_chains(kept_net)
    nodes = find_loop(chains, inside, spine, behind_m)
    where = {int(n): tuple(ll) for w in data.ways for n, ll in zip(w.nodes, w.lonlat, strict=True)}
    route = route_from_path(OsmData(data.ways, data.osm_base), spine.path)

    def beyond(part: tuple[np.ndarray, tuple[int, ...]]) -> Continuation:
        lon, lat = proj.to_lonlat(part[0][:, 0], part[0][:, 1])
        return Continuation(np.stack([np.asarray(lon), np.asarray(lat)], axis=1), part[1],
                            bridges_along(part[1], data.ways))  # fmt: skip

    km = 0.0
    for c in chains:
        mid = 0.5 * (c.xy[1:] + c.xy[:-1])
        km += float(np.diff(c.s)[inside(mid)].sum()) / 1000.0
    return AreaPlan(
        spec, data, route, (beyond(spine.before), beyond(spine.after)), spine.run_up_m,
        spine.run_off_m, spine.name,
        np.array([where[n] for n in nodes]) if nodes else None, nodes, km,
        sorted(lost), warning, reached,
    )  # fmt: skip
