"""The build of a free roam area (docs/FREE_ROAM.md): what `build.build_track` needs instead
of its "distance from the route" rules. `BuildOptions.area` holds an `AreaBuild`; every hook in
build.py asks it and none of it runs for ordinary tracks.

Models it makes from the finished network:

- `tour`: one unbroken line there and back along every street, for the stages that only ask
  "how far is this from the road" (trees, buildings, lidar, places);
- `stations`: every street one after the other, for the terrain and the furniture.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from driftmaps.geo.area import TOWN_KM_PER_KM2, AreaPlan
from driftmaps.geometry.aerial_ground import (
    MASK_PX,
    AerialGround,
    DrapePlan,
    DrapeTile,
    Rect,
    _mask,
    erase_ghosts,
    summer_colours,
)
from driftmaps.geometry.area_network import AreaNetwork
from driftmaps.geometry.barriers import HIDDEN_WALL_FLAGS, ScenePiece
from driftmaps.geometry.buildings import BuildingOptions
from driftmaps.geometry.clearance import DrivableSurface
from driftmaps.geometry.clip import clip_box
from driftmaps.geometry.network import RoadNetwork
from driftmaps.geometry.primitives import MeshData, compute_normals, compute_tangents
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.surface_check import TriangleField
from driftmaps.geometry.terrain import TerrainExtra, TerrainOptions
from driftmaps.parallel import on_threads

__all__ = ["AreaBuild", "Stations", "area_terrain_options", "edge_barriers", "plan_area_drape"]

# Terrain: 2 m cells within 8 m of the streets (`TerrainExtra.fine_m`), then coarser. Only
# what a car can reach is physical: the hidden walls stand 4 m from the streets.
AREA_RINGS = ((8.0, 4.0), (60.0, 8.0), (150.0, 14.0), (900.0, 40.0))
AREA_NEAR_M = 14.0
REACH_M = 0.75
STREET_MESHES = ("1ROAD_", "1KERB_", "1GRAVEL_", "1GRASS_bv")
JOIN_M, PROBE_M, EDGE_LIFT_M, OVER_LIFT_M = 1.2, 0.03, 0.008, 0.013
EDGE_MERGE_M = 0.05  # the ground joins the streets' edges at points at least this far apart
FINE_CELL_M = 4.0
CORNER_DEG, CORNER_M = 10.0, 3.0  # the ground follows a corner this sharp, this far around
BUILDING_BYTES = 56_000_000  # mesh bytes for 4 square kilometres
FAR_DEM_M = 250.0  # the coarse elevation source is used this far outside the box
TILE_M = 250.0  # photo tiles: a plain square grid, the size the tile streaming test uses
TILE_PX = 1024
FAR_TILE_M = 1000.0
FAR_TILE_PX = 512
QUERY_PITCH_M = 45.0
WIDE_PITCH_M = 600.0
BARRIER_H_M = 0.85
OBJECTS_PAST_M = 15.0  # measured poles and street trees are built this far past the edge


@dataclass
class Stations:
    """Road stations without frames: what distance rules need of a `RoadModel`."""

    centre: np.ndarray
    half_width: np.ndarray
    shoulder: np.ndarray
    bridge: np.ndarray = field(init=False)
    s: np.ndarray = field(init=False)
    closed: bool = False

    def __post_init__(self) -> None:
        self.bridge = np.zeros(len(self.centre), bool)
        d = np.linalg.norm(np.diff(self.centre, axis=0), axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(d)])

    def __len__(self) -> int:
        return len(self.centre)

    @property
    def outer(self) -> np.ndarray:
        return self.half_width + self.shoulder

    @property
    def length(self) -> float:
        return float(self.s[-1])


def _joined(parts: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Stations:
    """The parts one after the other, without stations on top of each other."""
    c = np.concatenate([p[0] for p in parts])
    hw = np.concatenate([p[1] for p in parts])
    sh = np.concatenate([p[2] for p in parts])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1) > 0.05])
    return Stations(c[keep], hw[keep], sh[keep])


@dataclass
class AreaBuild:
    """`BuildOptions.area`: the plan, the network hooks and the models made on the way."""

    plan: AreaPlan
    network: AreaNetwork | None = None  # made once the projection is known (`bind`)
    tour: Stations | None = field(default=None, repr=False)
    places: list[tuple[str, str, float, float]] = field(default_factory=list)  # lon, lat
    notes: list[str] = field(default_factory=list)
    lap_m: float = 0.0
    net: RoadNetwork | None = field(default=None, repr=False)  # the built network and spine
    model: RoadModel | None = field(default=None, repr=False)

    def bind(self, projection) -> AreaNetwork:
        """The network hooks, with the box in AC metres."""
        en = projection.to_xy(self.plan.spec.corners())
        x0, y0 = en.min(axis=0)
        x1, y1 = en.max(axis=0)
        self.network = AreaNetwork((float(x0), float(-y1), float(x1), float(-y0)))
        return self.network

    # -- downloads ----------------------------------------------------------------------------

    def lonlat(self, wide: bool = False) -> np.ndarray:
        """A line sweeping the box for the "along the route" downloads; `wide`: rows far
        apart, for sources that reach 300 m and more."""
        return self.plan.spec.sweep(WIDE_PITCH_M if wide else QUERY_PITCH_M)

    # -- models -------------------------------------------------------------------------------

    def make_tour(self, net: RoadNetwork) -> Stations:
        self.tour = tour_model(net)
        return self.tour

    def terrain(
        self, net: RoadNetwork, left_outer: np.ndarray, right_outer: np.ndarray, height_fn
    ) -> tuple[Stations, np.ndarray, np.ndarray, Callable, TerrainOptions, TerrainExtra]:
        """The arguments of `terrain.build_terrain` for the whole area."""
        m = net.model
        parts = [(m.centre, m.half_width, m.shoulder)]
        lefts, rights = [left_outer], [right_outer]
        for sr in net.side_roads:
            sm = sr.model
            parts.append((sm.centre, sm.half_width, sm.shoulder))
            lefts.append(sm.centre + sm.left * sm.outer[:, None])
            rights.append(sm.centre - sm.left * sm.outer[:, None])
        st = Stations(*(np.concatenate([p[k] for p in parts]) for k in range(3)))
        hidden = np.ones(len(st) - 1, bool)
        hidden[: len(m) - 1] = net.masks.hidden
        caps = []  # the terrain closes the spine's two ends
        for i in (0, -1):
            a, b = left_outer[i], right_outer[i]
            n = max(2, math.ceil(float(np.linalg.norm(b - a))))
            caps.append(a + np.linspace(0.0, 1.0, n + 1)[1:-1, None] * (b - a))
        edge = _thin(np.concatenate([net.edge_points, *caps]), EDGE_MERGE_M)
        extra = TerrainExtra(net.footprint, edge, edge, np.zeros(len(edge)), hidden,
                             fine_cell_m=FINE_CELL_M,
                             ring_zone=_corners(net.footprint))  # fmt: skip
        box = self.network

        def fn(xz: np.ndarray, far: bool) -> np.ndarray:
            out = np.full(len(xz), np.nan)
            coarse = ~box.contains(xz, FAR_DEM_M)
            for sel, flag in ((~coarse, False), (coarse, True)):
                if sel.any():
                    out[sel] = height_fn(xz[sel], flag)
            return out

        return (st, np.concatenate(lefts), np.concatenate(rights), fn, area_terrain_options(),
                extra)  # fmt: skip

    def reach(self, terrain, corridor: shapely.Geometry) -> None:
        """Only the ground inside the hidden walls (plus `REACH_M`) stays physical: the game
        keeps every physical triangle loaded, and nobody can get to the rest."""
        zone = corridor.buffer(REACH_M, quad_segs=2)
        shapely.prepare(zone)
        tri = terrain.points[terrain.triangles]
        near = np.zeros(len(tri), bool)
        near[shapely.intersects_xy(zone, tri.mean(axis=1))] = True
        for k in range(3):  # a corner inside is enough
            rest = np.flatnonzero(~near)
            near[rest[shapely.intersects_xy(zone, tri[rest, k])]] = True
        terrain.near = near

    def building_options(self) -> BuildingOptions:
        """Room for the houses of every street. Only buildings the hidden walls do not already
        keep cars away from get walls of their own."""
        share = max(self.plan.spec.km2 / 4.0, 0.25)
        size = int(BUILDING_BYTES * share)
        out = BuildingOptions(max_buildings=int(7000 * share), budget_bytes=size,
                              town_budget_bytes=size, budget_km=math.inf,
                              collide_within_m=4.5)  # fmt: skip
        if self.plan.street_km / self.plan.spec.km2 >= TOWN_KM_PER_KM2:
            # A plaza among its parking lots has few neighbours, but it is no barn.
            out = dataclasses.replace(out, urban_min_neighbours=0, urban_town=0.5)
        return out

    def driveways(self, net: RoadNetwork, pieces: Sequence, roads) -> None:
        streets = [p.mesh for p in pieces if p.name.startswith(STREET_MESHES)
                   and "_dw" not in p.name]  # fmt: skip
        spine = [*roads.road, *roads.gravel, *(m for ms in roads.urban.values() for m in ms)]
        join_driveways(pieces, [*streets, *(m for m in spine if m is not None)])

    def drape(self, aerial: AerialGround, terrain, paved, lawn=None) -> DrapePlan:
        return plan_area_drape(aerial, terrain, paved, self.network.box, lawn)

    def street_lines(self, net: RoadNetwork) -> list[np.ndarray]:
        """Every street's centreline (N, 3), the spine first, for map.png and the preview."""
        lines = [net.model.centre]
        lines += [sr.model.centre for sr in net.side_roads if len(sr.model) >= 2]
        for rb in net.roundabouts:
            a = np.linspace(0.0, 2.0 * math.pi, 49)
            y = np.full(len(a), rb.zone.a if rb.zone is not None else 0.0)
            lines.append(np.stack([rb.centre[0] + rb.radius * np.cos(a), y,
                                   rb.centre[1] + rb.radius * np.sin(a)], axis=1))  # fmt: skip
        return lines

    # -- furniture ----------------------------------------------------------------------------

    def clip_objects(self, objects):
        """The lidar's poles, lamps and small trees (`lidar_objects.StreetObjects`) without
        those past the area's edge, where no street is built."""
        if objects is None:
            return None
        keep = [bool(self.network.contains(np.array([p.xz], float), OBJECTS_PAST_M)[0])
                for p in objects.poles]  # fmt: skip
        new = np.cumsum(keep) - 1
        objects.spans = [(int(new[a]), int(new[b])) for a, b in objects.spans
                         if keep[a] and keep[b]]  # fmt: skip
        objects.poles = [p for p, k in zip(objects.poles, keep, strict=True) if k]
        objects.lamps = [p for p in objects.lamps
                         if self.network.contains(np.array([p.xz], float), 0.0)[0]]  # fmt: skip
        c = objects.crowns
        if c is not None and len(c):
            near = self.network.contains(c.xz, OBJECTS_PAST_M)
            objects.crowns = dataclasses.replace(
                c, **{f.name: getattr(c, f.name)[near] for f in dataclasses.fields(c)}
            )
        return objects

    def furniture(self, geo, ground, options, sc, items, osm, mapillary, coverage,
                  town_at, signal_nodes, street_objects=None) -> None:  # fmt: skip
        """`build._furniture` for every street (`geometry.area_furniture`).
        `street_objects(plan, surface, ways)`: the measured poles, wires and lights
        (`build._street_objects`)."""
        from driftmaps.ac.scene import DECAL_FLAGS
        from driftmaps.geometry import furniture as fur
        from driftmaps.geometry.area_furniture import area_furniture
        from driftmaps.geometry.primitives import merge

        net = sc.network
        surface = street_surface(net, geo)
        ways = {**{w.id: w.tags for w in self.plan.osm.ways}, **geo.route.ways}
        plan, marks = area_furniture(
            net, geo.projection, geo.route, ground,
            spine=dict(s_range=(geo.s_a, geo.s_b), way_id=geo.way_id, lanes=geo.lane_layout,
                       urban=geo.urban, route_oneway=geo.oneway),
            ways=ways, items=items, osm=osm, mapillary=mapillary, coverage=coverage,
            surface=surface, options=options.furniture_options, town_at=town_at,
            signal_nodes=sorted(signal_nodes), right_hand=geo.driving_side == "right",
        )  # fmt: skip
        if street_objects is not None:
            street_objects(plan, surface, ways)
        sc.furniture = plan
        names = fur.street_names(plan.items, plan.signals)
        sc.furniture_names = tuple(sorted(names, key=names.get))
        # Every street one after the other: the nearest one turns the lights and lifts the
        # signs above its edge.
        line = _street_model(net)
        limit = np.concatenate(
            [[fur.parse_speed((ways.get(int(w)) or {}).get("maxspeed")) or 0 for w in ids]
             for ids in (geo.way_id, *(sr.way_ids for sr in net.side_roads))]
        )  # fmt: skip
        at = cKDTree(np.concatenate([net.model.centre[:, [0, 2]],
                                     *(sr.xz for sr in net.side_roads)]))  # fmt: skip

        def speed_at(xz: np.ndarray) -> int | None:
            return int(limit[at.query(np.asarray(xz, float).reshape(2))[1]]) or None

        drawn = plan if sc.details is None else sc.details.plain_furniture(plan)
        sc.furniture_meshes = fur.furniture_meshes(
            drawn, line, verge_m=options.verge_m, names=names, speed_at=speed_at,
            options=options.furniture_options,
        )  # fmt: skip
        cells: dict[tuple[int, int], list[MeshData]] = defaultdict(list)
        by_model: dict[int, tuple[RoadModel, list]] = {}
        for mk, m in marks:
            by_model.setdefault(id(m), (m, []))[1].append(mk)
        for m, mks in by_model.values():
            for _, mesh in fur.marking_meshes(mks, m, 60.0):
                if net.height is not None:  # near a junction the street leans to its side
                    flat = mesh.positions[:, [0, 2]].astype(np.float64)
                    mesh.positions[:, 1] = net.height(flat) + fur.MARK_LIFT_M
                c = np.floor(mesh.positions[:, [0, 2]].mean(axis=0) / TILE_M).astype(int)
                cells[(int(c[0]), int(c[1]))].append(mesh)
        for k, key in enumerate(sorted(cells)):
            sc.pieces.append(
                ScenePiece(f"marks_{k:03d}", "paint_white", merge(cells[key]), dict(DECAL_FLAGS))
            )
        if plan.mapillary_used:
            from driftmaps.build import MAPILLARY_ATTRIBUTION

            if MAPILLARY_ATTRIBUTION not in sc.attributions:
                sc.attributions.append(MAPILLARY_ATTRIBUTION)

    # -- the lap, the files --------------------------------------------------------------------

    def lap(self, net: RoadNetwork, geo, dummies):
        """(the closed AI line, the start / pit dummies with a lap's timing gates, the gates)
        along real streets; None without a loop (the spine's own A to B line stays)."""
        from driftmaps.ac.ai_line import build_ai_line
        from driftmaps.ac.scene import gate_dummies

        if self.plan.loop_lonlat is None:
            self.notes.append("no loop of streets passes the start: the AI line runs along one "
                              "street only")  # fmt: skip
            return None
        en = geo.projection.to_xy(self.plan.loop_lonlat)
        p, left, right = loop_line(np.stack([en[:, 0], -en[:, 1]], axis=1), net, net.height,
                                   geo.driving_side == "right")  # fmt: skip
        start = geo.model.at(geo.s_a)[0]
        k = int(np.argmin(np.linalg.norm(p[:, [0, 2]] - start[[0, 2]], axis=1)))
        p, left, right = (np.roll(a, -k, axis=0) for a in (p, left, right))
        ai = build_ai_line(p, left, right, closed=True, max_speed_mps=22.0, with_grid=True)
        d = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
        self.lap_m = float(d.sum())
        nodes = [n for n in dummies.nodes if not n.name.startswith(("AC_AB_", "AC_TIME_"))]
        gates = {}
        n = len(p)
        for g in range(3):
            i = g * n // 3
            # Not in a bend: the straightest spot within 60 m.
            if g:
                look = [(j % n) for j in range(i - 60, i + 61, 4)]
                i = min(look, key=lambda j: float(np.linalg.norm(
                    p[(j + 12) % n] - 2.0 * p[j] + p[j - 12])))  # fmt: skip
            fwd = p[(i + 3) % n] - p[i - 3]
            fwd = fwd / np.linalg.norm(fwd)
            side = np.cross([0.0, 1.0, 0.0], fwd)
            side /= np.linalg.norm(side)
            mid = p[i] + side * (left[i] - right[i]) / 2.0
            nodes += gate_dummies(f"AC_TIME_{g}", mid, fwd, side,
                                  (left[i] + right[i]) / 2.0 + 1.0, 1.0)  # fmt: skip
            gates[f"AC_TIME_{g}"] = float(g) * self.lap_m / 3.0
        return ai, nodes, gates

    def ui(self, options, net: RoadNetwork, ai, dem: str, scenery: str):
        """(description, tags, run, length) for ui_track.json: a free roam map."""
        w, h = self.plan.spec.size_m
        km = street_stats(self.plan, net)["street_km"]
        text = options.description or (
            f"{options.name}: a free roam area of {w / 1000:.1f} x {h / 1000:.1f} km with "
            f"{km:.0f} km of real streets, every one drivable both ways. Open it in Practice. "
            "Road data (c) OpenStreetMap contributors, ODbL. "
            f"Elevation: {dem}{scenery} See LICENSE-DATA.txt. Not affiliated with Kunos "
            "Simulazioni."
        )
        tags = ["free roam", "freeroam", "city", "street", "cruise", "drift-maps"]
        return text, tags, "free roam", self.lap_m or net.model.length

    def write_files(self, net: RoadNetwork, geo, data_dir) -> None:
        """`data/acmg_nav.json` for the in-game GPS (`driftmaps.nav_export`), with every named
        place of the area."""
        from driftmaps import nav_export

        self.net, self.model = net, geo.model  # for `driftmaps.area.check_surface`
        start = geo.model.at(geo.s_a)[0]
        places = [nav_export.Place("Start", "start", (float(start[0]), float(start[2])))]
        if self.places:
            xy = geo.projection.to_xy(np.array([[p[2], p[3]] for p in self.places]))
            places += [nav_export.Place(p[0], p[1], (float(q[0]), float(-q[1])))
                       for p, q in zip(self.places, xy, strict=True)]  # fmt: skip
        ways = {**{w.id: w.tags for w in self.plan.osm.ways}, **geo.route.ways}
        nav = nav_export.build_nav(geo.model, geo.way_id, ways, geo.oneway, net,
                                   driving_side=geo.driving_side, places=places)  # fmt: skip
        open_lots(nav)
        nav_export.write_nav(data_dir / nav_export.NAV_FILE, nav)
        ends = street_ends(net, geo)  # for `driftmaps.town`: do neighbouring squares meet?
        (data_dir / EDGES_FILE).write_text(json.dumps({"version": 1, "ends": ends}, indent=0),
                                           encoding="utf-8", newline="\n")  # fmt: skip

    def stats(self, net: RoadNetwork) -> dict[str, object]:
        return street_stats(self.plan, net) | {"lap_m": round(self.lap_m)}


def open_lots(nav: dict) -> int:
    """One-way lanes of a parking lot whose way in or out is not built (an aisle) become two-way
    for the GPS, which could not lead there otherwise. How many."""
    edges = nav["edges"]
    ahead: dict[int, list[int]] = defaultdict(list)
    back: dict[int, list[int]] = defaultdict(list)
    for e in edges:
        for a, b in ((e["a"], e["b"]), *(() if e["oneway"] else ((e["b"], e["a"]),))):
            ahead[a].append(b)
            back[b].append(a)

    def reach(start: int, links: dict[int, list[int]]) -> set[int]:
        seen, todo = {start}, [start]
        while todo:
            for n in links.get(todo.pop(), ()):
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        return seen

    town: set[int] = set()
    for n in range(len(nav["nodes"])):
        if n not in town:
            town = max(town, reach(n, ahead) & reach(n, back), key=len)
        if 2 * len(town) > len(nav["nodes"]):
            break
    lots = [e for e in edges if e["oneway"] and e["class"] == "service"
            and not (e["a"] in town and e["b"] in town)]  # fmt: skip
    for e in lots:
        e["oneway"] = False
    return len(lots)


def _corners(foot: shapely.Geometry) -> shapely.Geometry:
    """The surroundings of the paved outline's corners."""
    out = []
    for ring in shapely.get_rings(shapely.simplify(shapely.get_parts(foot), 0.03)):
        p = shapely.get_coordinates(ring)[:-1]
        d = np.diff(np.vstack([p, p[:1]]), axis=0)
        a = np.arctan2(d[:, 1], d[:, 0])
        turn = np.abs((a - np.roll(a, 1) + math.pi) % (2.0 * math.pi) - math.pi)
        out.append(p[turn > math.radians(CORNER_DEG)])
    corners = shapely.points(np.concatenate(out))
    zone = shapely.union_all(shapely.buffer(corners, CORNER_M, quad_segs=2))
    shapely.prepare(zone)
    return zone


def _thin(p: np.ndarray, merge_m: float) -> np.ndarray:
    """`p` without points closer than `merge_m` to an earlier one."""
    keep = np.ones(len(p), bool)
    for a, b in sorted(cKDTree(p).query_pairs(merge_m)):
        if keep[a]:
            keep[b] = False
    return p[keep]


def street_surface(net: RoadNetwork, geo) -> DrivableSurface:
    """What cars drive on, for placing poles and signs. The network's own footprint counts the
    boulevards and sidewalks of curbed streets, where all the poles stand."""
    like = copy.copy(net)
    like.footprint = shapely.make_valid(
        shapely.union(net.polygons["asphalt"], net.polygons["gravel"])
    )
    return DrivableSurface.build(geo.model, oneway=geo.oneway, net=like,
                                 driving_side=geo.driving_side)  # fmt: skip


def join_driveways(pieces: Sequence, surfaces: Sequence) -> int:
    """Bring the driveways' front edges down onto the pavement they meet, over `JOIN_M`.
    They lie on the highest ground around plus a lift, which on every street of an area would
    be a step of 6 to 20 cm. `surfaces`: the meshes of the streets."""
    drives = [p for p in pieces if "_dw" in p.name]
    if not drives or not surfaces:
        return 0
    base = np.cumsum([0, *(len(m.positions) for m in surfaces)])
    field = TriangleField(
        np.concatenate([m.positions for m in surfaces]),
        np.concatenate([m.triangles + b for m, b in zip(surfaces, base, strict=False)]),
    )
    ang = np.arange(8) * math.pi / 4
    ring = PROBE_M * np.stack([np.cos(ang), np.sin(ang)], axis=1)
    joined = 0
    for piece in drives:
        pos = piece.mesh.positions.copy()
        q = pos[:, [0, 2]]
        probe = (q[:, None] + ring[None]).reshape(-1, 2)
        h = field.heights(probe, np.repeat(pos[:, 1], len(ang)), 0.6, 0.6).reshape(len(q), -1)
        seen = np.isfinite(h)
        edge = np.flatnonzero(seen.any(axis=1) & ~seen.all(axis=1))
        if not len(edge):
            continue
        level = np.where(seen[edge], h[edge], 0.0).sum(axis=1) / seen[edge].sum(axis=1)
        d, k = cKDTree(q[edge]).query(q, distance_upper_bound=JOIN_M)
        near = np.isfinite(d)
        at = level[k[near]]
        pos[near, 1] = at + (pos[near, 1] - at) * (d[near] / JOIN_M)
        pos[edge, 1] = level + EDGE_LIFT_M
        over = np.flatnonzero(seen.all(axis=1))  # (on a gravel shoulder: it flickered through)
        pos[over, 1] = np.maximum(pos[over, 1], h[over].max(axis=1) + OVER_LIFT_M)
        joined += len(edge)
        piece.mesh = compute_normals(dataclasses.replace(piece.mesh, positions=pos))
    return joined


def _street_model(net: RoadNetwork) -> RoadModel:
    """Every street one after the other as one `RoadModel` (its frames are right along each
    street; the jumps between them lie nowhere near anything)."""
    parts = [net.model, *(sr.model for sr in net.side_roads)]
    c = np.concatenate([p.centre for p in parts])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(c[:, [0, 2]], axis=0), axis=1) > 0.02])

    def cat(name: str) -> np.ndarray:
        return np.concatenate([getattr(p, name) for p in parts])[keep]

    c = c[keep]
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    m = RoadModel(s=s, centre=c, half_width=cat("half_width"), shoulder=cat("shoulder"),
                  centre_line=cat("centre_line"), bridge=False)  # fmt: skip
    for name in ("forward", "left", "up"):
        setattr(m, name, cat(name))
    return m


# --------------------------------------------------------------------------------------------
# The tour
# --------------------------------------------------------------------------------------------


def tour_model(net: RoadNetwork) -> Stations:
    """One unbroken walk along every built street: each is walked once out and once back, so
    the line never jumps across open ground between streets that are joined."""
    ring_of: dict[int, int] = {}
    for k, rb in enumerate(net.roundabouts):
        for n in rb.nodes:
            ring_of[int(n)] = -(k + 2)
    edges: list[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]] = []
    loose = 0

    def node_id(n: int, kind: str) -> int:
        nonlocal loose
        if n == -1 or kind == "cut":
            loose += 1
            return -(10**9) - loose
        return ring_of.get(int(n), int(n))

    m = net.model
    on_spine = sorted({(float(j.route_s), int(j.node)) for j in net.junctions
                       if j.route_s is not None})  # fmt: skip
    spine_nodes = {n for _, n in on_spine}
    for sr in net.side_roads:  # streets joining the spine without a junction (roundabouts)
        for (kind, n), i in ((sr.start, 0), (sr.end, -1)):
            if kind == "route" and n not in spine_nodes:
                d = np.linalg.norm(m.centre[:, [0, 2]] - sr.xz[i], axis=1)
                on_spine.append((float(m.s[int(np.argmin(d))]), int(n)))
                spine_nodes.add(n)
    for rb, k in zip(net.roundabouts, range(len(net.roundabouts)), strict=True):
        d = np.linalg.norm(m.centre[:, [0, 2]] - rb.centre, axis=1)
        if d.min() < rb.radius + 5.0:
            on_spine.append((float(m.s[int(np.argmin(d))]), -(k + 2)))
    cuts = [(0, node_id(-1, "cut"))]
    cuts += [(m.index_at(s), ring_of.get(n, n)) for s, n in sorted(on_spine)]
    cuts.append((len(m) - 1, node_id(-1, "cut")))
    for (i, a), (j, b) in zip(cuts[:-1], cuts[1:], strict=True):
        sl = slice(i, j + 1)
        edges.append((a, b, m.centre[sl], m.half_width[sl], m.shoulder[sl]))
    for sr in net.side_roads:
        sm = sr.model
        edges.append((node_id(sr.start_node, sr.start[0]), node_id(sr.end_node, sr.end[0]),
                      sm.centre, sm.half_width, sm.shoulder))  # fmt: skip
    at: dict[int, list[int]] = defaultdict(list)
    for k, e in enumerate(edges):
        at[e[0]].append(k)
        at[e[1]].append(k)
    used = [False] * len(edges)
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def lay(k: int, forward: bool) -> None:
        _, _, c, hw, sh = edges[k]
        step = slice(None) if forward else slice(None, None, -1)
        parts.append((c[step], hw[step], sh[step]))

    for first in range(len(edges)):
        if used[first]:
            continue
        # Iterative depth-first walk: (node, the edge that led here, driven forward).
        stack: list[tuple[int, int, bool]] = [(edges[first][0], -1, True)]
        nexts = {}
        while stack:
            node, came, fwd = stack[-1]
            it = nexts.setdefault(len(stack), iter(sorted(at[node])))
            for k in it:
                if not used[k]:
                    used[k] = True
                    out = edges[k][0] == node
                    lay(k, out)
                    stack.append((edges[k][1] if out else edges[k][0], k, out))
                    break
            else:
                nexts.pop(len(stack), None)
                stack.pop()
                if came >= 0:
                    lay(came, not fwd)
    return _joined(parts)


# --------------------------------------------------------------------------------------------
# Terrain and photo
# --------------------------------------------------------------------------------------------


def area_terrain_options() -> TerrainOptions:
    return TerrainOptions(rings=AREA_RINGS, near_m=AREA_NEAR_M)


def plan_area_drape(
    ground: AerialGround,
    terrain,
    paved: shapely.Geometry,
    box: tuple[float, float, float, float],
    lawn: shapely.Geometry | None = None,
) -> DrapePlan:
    """The aerial photo as one square grid: `TILE_M` tiles over the box, `FAR_TILE_M` ones
    around it. Within a tile the ground a car can reach is physical (band A), the rest is only
    seen (band B, drawn as far terrain: `build._drape_meshes` names band C pieces so). `lawn`:
    curbside grass that will wear the photo too (`surface_look.lawn_fill`)."""
    cent = terrain.points[terrain.triangles].mean(axis=1)
    x0, z0, x1, z1 = box
    grow = 40.0
    inner = ((cent[:, 0] > x0 - grow) & (cent[:, 0] < x1 + grow)
             & (cent[:, 1] > z0 - grow) & (cent[:, 1] < z1 + grow))  # fmt: skip
    near = terrain.near
    from driftmaps.geometry.surface_look import lawn_fill

    plan = DrapePlan(bands={"A": near, "B": np.zeros(len(near), bool), "C": ~near})
    shapely.prepare(paved)
    for sel, size, px in ((inner, TILE_M, TILE_PX), (~inner, FAR_TILE_M, FAR_TILE_PX)):
        idx = np.flatnonzero(sel)
        if not len(idx):
            continue
        keys = np.floor(cent[idx] / size).astype(np.int64)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        idx, keys = idx[order], keys[order]
        cuts = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1
        for grp, k in zip(np.split(idx, cuts), np.split(keys, cuts), strict=True):
            # A triangle belongs to the tile of its middle, so it may stick out: the photo
            # covers the triangles' own extent.
            v = terrain.points[np.unique(terrain.triangles[grp])]
            lo, hi = v.min(axis=0) - 0.5, v.max(axis=0) + 0.5
            rect = Rect(np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                        float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]), px, px)  # fmt: skip
            key = (int(k[0, 0]), int(k[0, 1]))
            for band, part in (("A", grp[near[grp]]), ("C", grp[~near[grp]])):
                if len(part):
                    plan.tiles.append(DrapeTile(band, key, part, rect))
    # One photo per grid square, shared by its physical and its seen part.
    rects = list({id(t.rect): t.rect for t in plan.tiles}.values())
    photos = dict(zip((id(r) for r in rects), ground.rects(rects), strict=True))

    # Each photo's own work. The pavement around it is cut out here, one at a time; the image
    # work then runs several photos at once (it is the longest step of an area build), and a
    # photo as it was fetched is let go as soon as its turn is over.
    def finish(job: tuple[Rect, shapely.Geometry | None]):
        r, local = job
        img = photos.pop(id(r))
        if local is not None:
            img = erase_ghosts(img, r, local)
            if lawn is not None:
                img = lawn_fill(img, r, lawn)
        rgb = summer_colours(img) if ground.o.colours == "summer" else img[..., :3].copy()
        mask = None
        if ground.o.detail and local is not None:
            small = Image.fromarray(img, "RGBA").resize((MASK_PX, MASK_PX), Image.BILINEAR)
            mask = _mask(np.asarray(small))
        return rgb, mask

    jobs = []
    for r in rects:
        if photos[id(r)] is None:
            continue
        local = None
        if r.u1 - r.u0 < 2.0 * TILE_M:
            local = shapely.make_valid(clip_box(paved, r.u0 - 8, r.v0 - 8, r.u1 + 8, r.v1 + 8))
        jobs.append((r, local))
    done = dict(zip((id(j[0]) for j in jobs), on_threads(finish, jobs), strict=True))
    for t in plan.tiles:
        if id(t.rect) not in done:
            plan.failed += 1
            continue
        t.rgb, t.mask = done[id(t.rect)]
    return plan


# --------------------------------------------------------------------------------------------
# The edge of the area
# --------------------------------------------------------------------------------------------


def _jersey(a: np.ndarray, b: np.ndarray, height: Callable, facing: np.ndarray) -> MeshData:
    """A concrete safety-shape barrier from `a` to `b` (XZ) standing on `height(xz)`."""
    n = max(1, int(round(float(np.linalg.norm(b - a)) / 2.0)))
    t = np.linspace(0.0, 1.0, n + 1)[:, None]
    line = a + t * (b - a)
    y = np.asarray(height(line), np.float64)
    prof = [(-0.30, -0.15), (-0.30, 0.08), (-0.14, 0.33), (-0.08, BARRIER_H_M),
            (0.08, BARRIER_H_M), (0.14, 0.33), (0.30, 0.08), (0.30, -0.15)]  # fmt: skip
    ring = [np.stack([line[:, 0] + facing[0] * o, y + h, line[:, 1] + facing[1] * o], axis=1)
            for o, h in prof]  # fmt: skip
    pos, uv, tri = [], [], []
    s = np.linalg.norm(line - line[0], axis=1)
    run = 0.0

    def quad(p: np.ndarray, u: np.ndarray, core: np.ndarray) -> None:
        if np.cross(p[1] - p[0], p[2] - p[0]) @ (p.mean(axis=0) - core) < 0:
            p, u = p[::-1], u[::-1]  # faces outwards
        k = sum(len(q) for q in pos)
        pos.append(p)
        uv.append(u)
        tri.append(np.array([[0, 1, 2], [0, 2, 3]]) + k)

    core = np.stack([line[:, 0], y + 0.2, line[:, 1]], axis=1)
    for r0, r1, (o0, h0), (o1, h1) in zip(ring[:-1], ring[1:], prof[:-1], prof[1:], strict=True):
        w = math.hypot(o1 - o0, h1 - h0)
        for i in range(n):
            p = np.array([r0[i], r0[i + 1], r1[i + 1], r1[i]])
            u = np.array([[s[i], run], [s[i + 1], run], [s[i + 1], run + w], [s[i], run + w]]) / 2.0
            quad(p, u, 0.5 * (core[i] + core[i + 1]) + np.array([0.0, min(h0, h1), 0.0]) * 0.5)
        run += w
    for i in (0, n):  # the two ends
        c = [q[i] for q in ring]
        for four in ((0, 1, 6, 7), (1, 2, 5, 6), (2, 3, 4, 5)):
            p = np.array([c[k] for k in four])
            across = np.linalg.norm(p[:, [0, 2]] - p[0, [0, 2]], axis=1)
            quad(p, np.stack([p[:, 1], across], axis=1), core[n // 2 if n > 1 else 1 - (i > 0)])
    v = np.concatenate(pos)
    mesh = MeshData(v, np.zeros_like(v), np.concatenate(uv), np.zeros_like(v),
                    np.concatenate(tri).reshape(-1))  # fmt: skip
    return compute_tangents(compute_normals(mesh))


EDGES_FILE = "acmg_edges.json"


def street_ends(net: RoadNetwork, geo) -> list[dict]:
    """Every street end that is cut (the same ends `edge_barriers` closes), in numbers that do
    not depend on this map's own origin: where (lon, lat), how high above sea level, how wide,
    which way out (degrees east of north) and how steep (rise per metre, outwards)."""
    found: list[tuple[RoadModel, int, bool]] = [(net.model, 0, True), (net.model, -1, True)]
    for sr in net.side_roads:
        found += [(sr.model, i, False)
                  for (kind, _), i in ((sr.start, 0), (sr.end, -1)) if kind == "cut"]  # fmt: skip
    out = []
    for m, i, spine in found:
        if len(m.centre) < 2:
            continue
        p, q = m.centre[i], m.centre[1 if i == 0 else -2]
        lon, lat = geo.projection.to_lonlat(float(p[0]), float(-p[2]))
        run = float(np.hypot(p[0] - q[0], p[2] - q[2]))
        out.append({
            "lon": round(float(lon), 8), "lat": round(float(lat), 8),
            "height_m": round(float(p[1]) + float(geo.z_ref), 3),
            "half_width_m": round(float(np.atleast_1d(m.half_width)[i]), 3),
            "outer_m": round(float(np.atleast_1d(m.outer)[i]), 3),
            "heading_deg": round(float(np.degrees(np.arctan2(p[0] - q[0], q[2] - p[2]))) % 360, 1),
            "slope": round((float(p[1]) - float(q[1])) / max(run, 1e-6), 4),
            "spine": spine,
        })  # fmt: skip
    return out


def edge_barriers(net: RoadNetwork, height: Callable) -> tuple[list[ScenePiece], int]:
    """Concrete barriers across every street that is cut (at the area's edge, or before a
    bridge that is not built): (pieces, how many)."""
    ends: list[tuple[np.ndarray, np.ndarray, float]] = []

    def end(m: RoadModel, i: int) -> None:
        out = m.forward[i, [0, 2]] * (1.0 if i else -1.0)
        ends.append((m.centre[i, [0, 2]], out / np.linalg.norm(out), float(m.outer[i])))

    end(net.model, 0)
    end(net.model, -1)
    for sr in net.side_roads:
        for (kind, _), i in ((sr.start, 0), (sr.end, -1)):
            if kind == "cut":
                end(sr.model, i)
    pieces = []
    for k, (p, out, hw) in enumerate(ends):
        side = np.array([out[1], -out[0]])
        p = p - out * 0.6  # on the asphalt
        reach = hw + 1.5
        mesh = _jersey(p - side * reach, p + side * reach, height, out)
        flags = dict(HIDDEN_WALL_FLAGS)
        pieces.append(ScenePiece(f"1WALL_edge{k:03d}", "wall_hidden", mesh, flags))
        pieces.append(ScenePiece(f"edge_block{k:03d}", "concrete", mesh))
    return pieces, len(ends)


# --------------------------------------------------------------------------------------------
# The AI line
# --------------------------------------------------------------------------------------------


def _resampled(p: np.ndarray, step: float) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
    n = max(8, int(round(d[-1] / step)))
    t = np.linspace(0.0, d[-1], n, endpoint=False)
    return np.stack([np.interp(t, d, p[:, 0]), np.interp(t, d, p[:, 1])], axis=1)


def loop_line(
    nodes_xz: np.ndarray, net: RoadNetwork, height: Callable, right_hand: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The closed lap in its driving lane: (points (N, 3), room on the left, on the right).
    The first point is the first node's; corners are rounded."""
    line = _resampled(nodes_xz, 1.0)
    xz, hw, two = [net.model.centre[:, [0, 2]]], [net.model.half_width], [net.model.centre_line]
    for sr in net.side_roads:
        xz.append(sr.xz)
        hw.append(sr.model.half_width)
        two.append(np.full(len(sr.xz), sr.oneway == 0))
    tree = cKDTree(np.concatenate(xz))
    hws, twos = np.concatenate(hw), np.concatenate(two)
    d, i = tree.query(line)
    half = np.where(d < 6.0, hws[i], 3.0)
    side = np.where((d < 6.0) & twos[i], half / 2.0, 0.0) * (1.0 if right_hand else -1.0)

    def smooth(a: np.ndarray, r: int, times: int = 1) -> np.ndarray:
        k = np.ones(2 * r + 1) / (2 * r + 1)
        for _ in range(times):
            ring = np.concatenate([a[-r:], a, a[:r]])
            a = np.stack([np.convolve(ring[:, c], k, "valid") for c in range(a.shape[1])], 1)
        return a

    side = smooth(side[:, None], 8)[:, 0]
    soft = smooth(line, 4, 2)
    tan = np.roll(soft, -1, axis=0) - np.roll(soft, 1, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    right = np.stack([-tan[:, 1], tan[:, 0]], axis=1)  # AC: X east, Z south
    p = smooth(soft + right * side[:, None], 3, 2)
    p = _resampled(np.vstack([p, p[:1]]), 1.0)
    y = np.asarray(height(p), np.float64)
    y = smooth(y[:, None], 2)[:, 0]
    d, i = cKDTree(soft).query(p)
    return (np.stack([p[:, 0], y, p[:, 1]], axis=1), np.maximum(half[i] + side[i], 1.5),
            np.maximum(half[i] - side[i], 1.0))  # fmt: skip


# --------------------------------------------------------------------------------------------
# Numbers
# --------------------------------------------------------------------------------------------


def street_stats(plan: AreaPlan, net: RoadNetwork) -> dict[str, object]:
    km: dict[str, float] = defaultdict(float)
    for sr in net.side_roads:
        km[sr.highway] += sr.length / 1000.0
    w, h = plan.spec.size_m
    return {
        "size_km": [round(w / 1000.0, 2), round(h / 1000.0, 2)],
        "street_km": round(sum(km.values()) + net.model.length / 1000.0, 1),
        "street_km_by_class": {k: round(v, 2) for k, v in sorted(km.items())},
        "spine_m": round(net.model.length),
        "left_out": list(plan.unreachable),
    }
