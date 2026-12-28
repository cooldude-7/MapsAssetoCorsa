"""Street furniture of a free roam area (docs/FREE_ROAM.md): the planner of
`geometry.furniture` runs once per stroke (one street followed straight on), as if that street
were the main route, and the results are put together:

- signs, stop bars and crosswalks at the streets' own junctions already come from
  `geometry.network` (every street there is a side road); a stroke adds its lights, hydro
  poles and wires, speed signs, chevrons and turn arrows;
- the spine (the built route) is planned like any route, with the standard signs of all
  junctions (`geometry.standard_signs`);
- signals are planned once per junction, over all junctions, from the built streets.
"""

from __future__ import annotations

import dataclasses
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from driftmaps.geometry import furniture as fur
from driftmaps.geometry import lanes as lanes_mod
from driftmaps.geometry.area_network import Piece, street_strokes
from driftmaps.geometry.clearance import DrivableSurface, clear_items
from driftmaps.geometry.network import RoadNetwork
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.signals import SignalApproach
from driftmaps.geometry.street_items import StreetItem

__all__ = ["StrokeRoute", "area_furniture", "network_strokes", "stroke_route"]

MIN_STROKE_M = 60.0  # shorter streets get no lights or poles of their own
ITEM_REACH_M = 40.0


@dataclass(frozen=True)
class _Edge:
    way: int
    u: int
    v: int
    dir: int


@dataclass
class StrokeRoute:
    """A stroke in the shape of a `geo.router.Route`, as far as the planner reads one, with
    its road model and lanes."""

    model: RoadModel
    ways: Mapping[int, Mapping[str, str]]
    nodes: dict[int, tuple[float, float]]
    edges: list[_Edge]
    stubs: list[tuple[int, int, int]]
    path: list[int]
    way_id: np.ndarray
    urban: np.ndarray
    oneway: np.ndarray
    lanes: object
    pieces: list[int] = field(default_factory=list)

    def node_path(self) -> list[int]:
        return self.path


def network_strokes(net: RoadNetwork) -> list[list[tuple[int, bool]]]:
    return street_strokes([
        Piece(sr.xz, sr.start_node, sr.end_node, sr.start[0], sr.end[0], sr.tags.get("name", ""),
              sr.highway, sr.oneway)
        for sr in net.side_roads
    ])  # fmt: skip


def stroke_route(
    net: RoadNetwork, run: Sequence[tuple[int, bool]], ways: Mapping[int, Mapping[str, str]],
    projection, right_hand: bool = True,
) -> StrokeRoute:  # fmt: skip
    """The stroke `run` of the network's side roads as a route of its own."""
    centre, hw, sh, cl, wid, urban, ow, along = [], [], [], [], [], [], [], []
    path: list[int] = []
    edges: list[_Edge] = []
    at: dict[int, np.ndarray] = {}
    made = 0

    def fresh(p: np.ndarray) -> int:
        nonlocal made
        made += 1
        at[-made] = np.asarray(p, np.float64)
        return -made

    mine = {k for k, _ in run}
    for k, rev in run:
        sr = net.side_roads[k]
        m = sr.model
        step = slice(None, None, -1) if rev else slice(None)
        first, last = (sr.end_node, sr.start_node) if rev else (sr.start_node, sr.end_node)
        c = m.centre[step]
        w = sr.way_ids[step]
        fw = sr.along != rev
        n = len(c)
        if not path:
            path.append(first if first > 0 and (sr.end if rev else sr.start)[0] != "cut"
                        else fresh(c[0, [0, 2]]))  # fmt: skip
            at.setdefault(path[0], c[0, [0, 2]])
        mid = fresh(c[n // 2, [0, 2]])
        end = last if last > 0 else fresh(c[-1, [0, 2]])
        at.setdefault(end, c[-1, [0, 2]])
        edges += [_Edge(int(w[min(2, n - 1)]), path[-1], mid, 1 if fw else -1),
                  _Edge(int(w[max(0, n - 3)]), mid, end, 1 if fw else -1)]  # fmt: skip
        path += [mid, end]
        skip = 1 if centre else 0  # the shared node
        centre.append(c[skip:])
        hw.append(m.half_width[step][skip:])
        sh.append(m.shoulder[step][skip:])
        cl.append(m.centre_line[step][skip:])
        wid.append(w[skip:])
        u = sr.urban if sr.urban is not None else np.zeros(n, bool)
        urban.append(np.asarray(u)[step][skip:])
        ow.append(np.full(n - skip, -sr.oneway if rev else sr.oneway))
        along.append(np.full(n - skip, fw))
    c = np.concatenate(centre)
    d = np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1)
    keep = np.concatenate([[True], d > 0.02])

    def cat(parts: list[np.ndarray]) -> np.ndarray:
        return np.concatenate(parts)[keep]

    c = c[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    oneway, way_id, fwd = cat(ow), cat(wid), cat(along)
    model = RoadModel(s=s, centre=c, half_width=cat(hw), shoulder=cat(sh), centre_line=cat(cl),
                      bridge=False)  # fmt: skip
    cache: dict[tuple[int, bool, int], object] = {}
    lanes = []
    for w, f, o in zip(way_id.tolist(), fwd.tolist(), oneway.tolist(), strict=True):
        key = (w, f, o)
        if key not in cache:
            wl = lanes_mod.way_lanes(ways.get(w, {}), f)
            if o < 0:
                wl = dataclasses.replace(wl, forward=0, backward=wl.forward, turn_forward=(),
                                         turn_backward=wl.turn_forward)  # fmt: skip
            cache[key] = wl
        lanes.append(cache[key])
    layout = lanes_mod.road_lanes(model.half_width, lanes, right_hand=right_hand)
    inner = set(path)
    stubs = []
    for j in net.junctions:
        if j.node not in inner:
            continue
        for k, end in j.legs:
            if k in mine:
                continue
            sr = net.side_roads[k]
            i = min(15, len(sr.xz) - 1) if end == "start" else max(0, len(sr.xz) - 16)
            way = int(sr.way_ids[0 if end == "start" else -1])
            stubs.append((j.node, way, fresh(sr.xz[i])))
    ids = list(at)
    p = np.array([at[i] for i in ids])
    lon, lat = projection.to_lonlat(p[:, 0], -p[:, 1])
    nodes = {i: (float(a), float(b)) for i, a, b in zip(ids, lon, lat, strict=True)}
    return StrokeRoute(model, ways, nodes, edges, stubs, path, way_id, cat(urban), oneway, layout,
                       [k for k, _ in run])  # fmt: skip


# --------------------------------------------------------------------------------------------
# Signals
# --------------------------------------------------------------------------------------------


def signal_legs(net: RoadNetwork, ways: Mapping[int, Mapping[str, str]], skip: Callable):
    """(node, centre, legs) of the junctions between side roads for `signals.plan_signals`,
    from the built streets; `skip(xz)`: junctions the spine's own plan has."""
    out = []
    for j in net.junctions:
        if j.route_s is not None or skip(j.xz):
            continue
        legs = []
        for k, end in j.legs:
            sr = net.side_roads[k]
            m = sr.model
            at_start = end == "start"
            i = min(12, len(m) - 1) if at_start else max(0, len(m) - 13)
            v = sr.xz[i] - np.asarray(j.xz)
            n = float(np.linalg.norm(v))
            if n < 1e-6:
                continue
            tags = ways.get(int(sr.way_ids[0 if at_start else -1]), sr.tags)
            leaves = sr.oneway if at_start else -sr.oneway
            toward = (not sr.along) if at_start else sr.along
            legs.append(SignalApproach(v / n, float(m.half_width[i]), tags, toward, leaves))
        if len(legs) >= 2:
            out.append((j.node, np.asarray(j.xz, np.float64), legs))
    return out


class _JunctionPlanner:
    """What `furniture._signals` reads of its planner, for junctions of side roads."""

    def __init__(self, like: fur._Planner, items: list[StreetItem], junctions: list) -> None:
        self.proj, self.ground, self.frame = like.proj, like.ground, like.frame
        self.items = items
        self.plan = fur.FurniturePlan()
        self.junctions = junctions

    def signal_junctions(self, _juncs):
        return self.junctions


# --------------------------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------------------------


def _split_by_street(xz: np.ndarray, trees: Sequence[cKDTree], reach: float) -> np.ndarray:
    """Index of the nearest street line per point (-1: none within `reach`)."""
    best, who = np.full(len(xz), reach), np.full(len(xz), -1)
    if len(xz):
        for k, t in enumerate(trees):
            d, _ = t.query(xz, distance_upper_bound=reach)
            better = d < best
            best[better], who[better] = d[better], k
    return who


def area_furniture(
    net: RoadNetwork,
    projection,
    route,
    ground: Callable[[np.ndarray], np.ndarray],
    *,
    spine: Mapping[str, object],
    ways: Mapping[int, Mapping[str, str]],
    items: Sequence[StreetItem],
    osm=None,
    mapillary: Sequence = (),
    coverage: np.ndarray | None = None,
    surface: DrivableSurface,
    options: fur.FurnitureOptions,
    town_at=None,
    signal_nodes: Sequence[int] = (),
    right_hand: bool = True,
) -> tuple[fur.FurniturePlan, list[tuple[fur.Marking, RoadModel]]]:
    """(the plan of the whole area, every marking with the road model it is on).

    `spine`: `plan_furniture`'s arguments for the built route (`s_range`, `way_id`, `lanes`,
    `urban`, `route_oneway`); `ways`: tags per OSM way; `items`: the network's own."""
    runs = network_strokes(net)
    routes = [stroke_route(net, run, ways, projection, right_hand) for run in runs]
    routes = [r for r in routes if r.model.length >= 10.0]
    trees = [cKDTree(net.model.centre[:, [0, 2]])]
    trees += [cKDTree(r.model.centre[:, [0, 2]]) for r in routes]

    def shared(points: Sequence, lonlat: Callable) -> dict[int, list]:
        out: dict[int, list] = defaultdict(list)
        if points:
            xz = fur._xz_of(projection, np.array([lonlat(p) for p in points]))
            for p, k in zip(points, _split_by_street(xz, trees, ITEM_REACH_M).tolist(),
                            strict=True):  # fmt: skip
                if k >= 0:
                    out[k].append(p)
        return out

    mly = shared(list(mapillary), lambda f: (f.lon, f.lat))
    osm_nodes = shared(list(osm.nodes) if osm is not None else [], lambda n: (n.lon, n.lat))

    def osm_for(k: int):
        return None if osm is None else dataclasses.replace(osm, nodes=tuple(osm_nodes.get(k, ())))

    marks: list[tuple[fur.Marking, RoadModel]] = []
    added: list[StreetItem] = []
    wires: list[np.ndarray] = []
    total = fur.FurniturePlan()
    stats: Counter = Counter()
    for k, r in enumerate(routes, start=1):
        m = r.model
        pl = fur._Planner(m, projection, r, (float(m.s[0]), float(m.s[-1])), ground, r.way_id,
                          options, coverage, r.lanes, r.urban, town_at)  # fmt: skip
        pl.add_mapillary(mly.get(k, []))
        pl.add_osm(osm_for(k))
        juncs = fur._junctions(r, pl.frame, projection)
        before, seen = list(pl.items), list(pl.markings)
        pl.junction_controls(osm_for(k), mly.get(k, []))
        # Stop bars, signs and crosswalks are the network's; only the turn arrows are new.
        arrows = [mk for mk in pl.markings[len(seen) :] if mk.kind.startswith("arrow:")]
        pl.items, pl.markings = before, seen + arrows
        if m.length >= MIN_STROKE_M:
            pl.speed_signs(juncs)
            pl.chevrons()
        _clear(pl, surface, ground, options, stats, True)
        pl.items = fur.dedupe(pl.items, options.dedupe_m, pole_radius_m=options.pole_dedupe_m)
        if m.length >= MIN_STROKE_M:
            pl.pole_lines()
            pl.street_lights(juncs, surface)
        _clear(pl, surface, ground, options, stats, False)
        added += pl.items
        wires += pl.plan.wires
        marks += [(mk, m) for mk in fur._dedupe_markings(pl.markings)]
        total.osm_nodes += pl.plan.osm_nodes
        total.osm_lines += pl.plan.osm_lines
        total.mapillary_used += pl.plan.mapillary_used
    signs = [it for it in added if fur._is_sign(it.kind)]
    rest = [it for it in added if not fur._is_sign(it.kind)]
    plan = fur.plan_furniture(
        net.model, projection, route, ground, items=[*items, *signs], osm=osm_for(0),
        mapillary=mly.get(0, []), coverage=coverage, surface=surface, options=options,
        town_at=town_at, signal_nodes=signal_nodes, network=net, **spine,
    )  # fmt: skip
    marks += [(mk, net.model) for mk in plan.markings]
    # Signals of every other junction, planned together.
    like = fur._Planner(net.model, projection, route, spine["s_range"], ground,
                        spine["way_id"], options, None)  # fmt: skip
    near = plan.signals.near
    legs = signal_legs(net, ways, lambda p: near(p, 5.0))
    jp = _JunctionPlanner(like, [*plan.items, *rest], legs)
    fur._signals(jp, [], osm, list(mapillary), surface, signal_nodes)
    spine_poles = list(plan.signals.poles)
    plan.signals.poles = spine_poles + jp.plan.signals.poles
    plan.signals.junctions += jp.plan.signals.junctions
    plan.signals.approaches += jp.plan.signals.approaches
    plan.signals.nodes |= jp.plan.signals.nodes
    plan.stops_under_signals += jp.plan.stops_under_signals
    plan.wires += wires
    res = clear_items(
        jp.items, surface, ground, plate_width=_plate, sign_gap_m=options.sign_edge_gap_m,
        pole_edge_m=fur.POLE_EDGE_M, wires=plan.wires, max_span_m=1.8 * options.pole_span_m[1],
        first=False,
    )  # fmt: skip
    stats.update(res.stats)
    plan.items, plan.wires = _far_apart(res.items, options), res.wires
    plan.markings = [mk for mk, _ in marks]
    plan.osm_nodes = sorted(set(plan.osm_nodes) | set(total.osm_nodes))
    plan.osm_lines = sorted(set(plan.osm_lines) | set(total.osm_lines))
    plan.mapillary_used += total.mapillary_used
    plan.clearance = dict(sorted(stats.items())) | fur._on_surface(plan.items, surface)
    plan.counts = _counts(plan)
    return plan, marks


def _plate(kind: str) -> float:
    return 0.1 if kind == fur.SIGN_STREET_NAME else fur._plate_size(kind, None)[0]


def _clear(pl, surface, ground, options, stats: Counter, first: bool) -> None:
    res = clear_items(
        pl.items, surface, ground, plate_width=_plate, sign_gap_m=options.sign_edge_gap_m,
        pole_edge_m=fur.POLE_EDGE_M, wires=pl.plan.wires,
        max_span_m=1.8 * options.pole_span_m[1], first=first,
    )  # fmt: skip
    pl.items, pl.plan.wires = res.items, res.wires
    stats.update(res.stats)


LIGHT_APART_M = 14.0  # lights of two streets at one corner: one of them


def _far_apart(items: list[StreetItem], options) -> list[StreetItem]:
    """Without the second light where two streets both put one at their corner (signal poles'
    own lights stay)."""
    lights = [k for k, it in enumerate(items) if it.kind == fur.LIGHT_STREET]
    if len(lights) < 2:
        return items
    xz = np.array([(items[k].position[0], items[k].position[2]) for k in lights])
    drop: set[int] = set()
    for a, b in sorted(cKDTree(xz).query_pairs(LIGHT_APART_M)):
        if a not in drop and b not in drop:
            drop.add(b)
    gone = {lights[k] for k in drop}
    return [it for k, it in enumerate(items) if k not in gone]


def _counts(plan: fur.FurniturePlan) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    numbered = (fur.SIGN_SPEED_LIMIT, fur.SIGN_ADVISORY)
    keys = [(fur._dedupe_group(it.kind) if it.kind.startswith(numbered) else it.kind, it.source)
            for it in plan.items]  # fmt: skip
    keys += [(f"marking:{mk.kind.split(':')[0]}", mk.source) for mk in plan.markings]
    for kind, source in keys:
        out.setdefault(kind, {})
        out[kind][source] = out[kind].get(source, 0) + 1
    return out
