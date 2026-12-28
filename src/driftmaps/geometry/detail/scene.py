"""Detailed models in a build: what gets one, what it stands next to, and its meshes.

`DetailScene` runs in three steps, called from `build.py`:

1. `plan_houses` once the buildings are placed and their roofs coloured. It designs a house for
   every house within `HOUSE_M` of the road, and every row within `ROW_M`, and gives the
   building the garage doors of that design, so the driveways made next start at the right doors.
2. `plan_street` once driveways, street furniture and places exist: parked cars and the street
   objects that stand in relation to them.
3. `add` writes the meshes. `plain_buildings` gives `building_scene` the same buildings with an
   empty visual mesh for those that have a detailed model (their hidden collision stays).

**Levels of detail.** Houses come in cells of `CELL_M`. The parts that look the same near and
far (roof, side walls, porches) are one mesh drawn out to `FAR_M`; the front walls exist twice,
with their openings set into the wall up to `NEAR_M` and with flat windows beyond. All meshes of
a cell share one bounding sphere, so the two swap at the same moment. Houses farther than
`FULL_M` from the road never come close enough and have only the flat fronts. Buildings beyond
those distances, and any the planner declines, keep the plain model.
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import shapely

from driftmaps.ac.model import Material
from driftmaps.ac.model_textures import HOUSE_TEXTURE, PARTS_TEXTURE, model_texture
from driftmaps.ac.scene import HIDDEN_WALL_FLAGS, Scene, ks_per_pixel
from driftmaps.geometry.buildings import Building, _u01
from driftmaps.geometry.detail import cars as C
from driftmaps.geometry.detail import houses as H
from driftmaps.geometry.detail import others as O
from driftmaps.geometry.detail import street as T
from driftmaps.geometry.detail.kit import HOUSE, PARTS, Frame, Kit
from driftmaps.geometry.pole_lines import line_directions
from driftmaps.geometry.primitives import MeshData, merge
from driftmaps.geometry.street_items import (
    HYDRANT,
    LIGHT_STREET,
    MAILBOX,
    POLE_UTILITY,
    SIGNAL_TRAFFIC,
)
from driftmaps.geometry.street_lamps import pole_height
from driftmaps.geometry.street_plan import parse_ref

__all__ = ["DetailScene", "cell_meshes", "models_summary"]

HOUSE_M = 75.0  # houses this close to the road get a detailed model
ROW_M = 130.0  # and rows of attached houses this close: one plain row is a long bare slab
FULL_M = 38.0  # and this close their openings, sills, soffits and gutters
CELL_M = 130.0
NEAR_M = 190.0  # from the middle of the cell
FAR_M = 1200.0
STREET_M = 260.0  # fences, bins, shrubs, boxes: drawn this near
POLE_M = 900.0  # hydro poles, wires and lights
CAR_M = 320.0
CAR_CELL_M = 150.0
FENCE_M = 40.0  # houses this close to the road get fences, shrubs and bins
LOT_M = 90.0  # cars only in stalls this close to a road
MAX_CARS = 200
SIDEWALK_GAP_M = 0.25
TAKEN = (POLE_UTILITY, LIGHT_STREET, HYDRANT, MAILBOX)  # furniture kinds drawn here instead
MATERIALS = {HOUSE: "dm_house", PARTS: "dm_parts"}
_TEXTURES = {HOUSE: HOUSE_TEXTURE, PARTS: PARTS_TEXTURE}
_EMPTY = MeshData(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 2)), np.zeros((0, 3)),
                  np.zeros(0, np.int64))  # fmt: skip

_NONE = shapely.Polygon()
AddFn = Callable[..., None]
P2 = tuple[float, float]
PARKED_FILE = C.PARKED_FILE


@dataclass
class DetailMesh:
    name: str
    material: str  # HOUSE, PARTS or "hidden"
    mesh: MeshData
    flags: dict


def _longest(b: Building) -> float:
    """The longer side of the box around a building, along its own axis (metres)."""
    ax = b.roof.long_axis
    return max(float(np.ptp(b.ring @ ax)), float(np.ptp(b.ring @ np.array([-ax[1], ax[0]]))))


class _Neighbours:
    """Free space around a house: other buildings, roads, driveways."""

    def __init__(self, buildings: Sequence[Building], keep_clear: shapely.Geometry) -> None:
        self.polys = [b.polygon for b in buildings]
        self.tree = shapely.STRtree(self.polys)
        self.keep = keep_clear
        shapely.prepare(self.keep)

    def surroundings(self, k: int, ground, paved_look) -> H.Surroundings:
        def gap(p: np.ndarray, n: np.ndarray, reach: float = 8.0) -> float:
            ray = shapely.LineString([p, p + reach * n])
            best = 99.0
            start = shapely.Point(p)
            for j in self.tree.query(ray, predicate="intersects"):
                if j != k:
                    best = min(best, start.distance(self.polys[j].intersection(ray)))
            return best

        def clear(poly: shapely.Geometry) -> bool:
            if self.keep.intersects(poly):
                return False
            near = self.tree.query(poly.buffer(0.4), predicate="intersects")
            return all(j == k for j in near)

        def street(p: np.ndarray, n: np.ndarray, reach: float = 45.0) -> float:
            ray = shapely.LineString([p + 0.5 * n, p + reach * n])
            start = shapely.Point(p)
            hit = self.keep.intersection(ray)
            d = math.inf if hit.is_empty else start.distance(hit)
            for j in self.tree.query(ray, predicate="intersects"):
                if j != k and start.distance(self.polys[j].intersection(ray)) < d:
                    return math.inf
            return d

        return H.Surroundings(ground, gap, clear, paved_look, street)


def photo_paved(aerial) -> Callable[[np.ndarray, np.ndarray], float] | None:
    """`Surroundings.paved_look` from the aerial photo: how grey (rather than green) the
    ground is between two points."""
    if aerial is None:
        return None

    def look(a: np.ndarray, b: np.ndarray) -> float:
        along = b - a
        ln = float(np.hypot(*along))
        side = np.array([-along[1], along[0]]) / max(ln, 1e-6)
        t = np.linspace(0.15, 1.0, 7)
        pts = np.concatenate([a + t[:, None] * along + w * side for w in (-0.8, 0.0, 0.8)])
        px = aerial.sample(pts)
        px = px[np.all(np.isfinite(px), axis=1)]
        if len(px) < 6:
            return 0.5
        ndvi = (px[:, 3] - px[:, 0]) / (px[:, 3] + px[:, 0] + 1.0)
        return float(np.mean(ndvi < 0.08))

    return look


def _post(base: Sequence[float], r: float) -> MeshData:
    """A hidden eight-sided post a car can hit."""
    kit = Kit()
    kit.prism(Frame(0.0, 0.0, (1.0, 0.0), (0.0, 1.0)), 0.0, 0.0, -1.0, 4.0, r, r, 8, "black",
              top=False)  # fmt: skip
    return kit.mesh(PARTS, tuple(float(v) for v in base))


def cell_meshes(items: Iterable[tuple[tuple[float, float], str, str, MeshData]], cell_m: float,
                lods: dict[str, tuple[float, float]], prefix: str,
                shadows: Callable[[str], bool] = lambda g: True) -> list[DetailMesh]:  # fmt: skip
    """Merge (position XZ, group, material, mesh) per cell, group and material. `lods`: the
    distances in and out per group. Every mesh of a cell gets the cell's bounding sphere."""
    cells: dict[tuple[int, int], dict[tuple[str, str], list[MeshData]]] = {}
    for (x, z), group, mat, mesh in items:
        key = (math.floor(x / cell_m), math.floor(z / cell_m))
        cells.setdefault(key, {}).setdefault((group, mat), []).append(mesh)
    out = []
    for n, key in enumerate(sorted(cells)):
        groups = cells[key]
        pts = [m.positions for ms in groups.values() for m in ms]
        lo = np.min([p.min(axis=0) for p in pts], axis=0)
        hi = np.max([p.max(axis=0) for p in pts], axis=0)
        c = 0.5 * (lo + hi)
        r = max(float(np.sqrt(((p - c) ** 2).sum(axis=1).max())) for p in pts)
        sphere = ((float(c[0]), float(c[1]), float(c[2])), r + 0.01)
        for (group, mat), ms in sorted(groups.items()):
            lo_m, hi_m = lods[group]
            flags = {"lod_in": lo_m, "lod_out": hi_m, "bounding_sphere": sphere,
                     "cast_shadows": shadows(group)}  # fmt: skip
            out.append(DetailMesh(f"{prefix}{group}_{mat}_c{n:03d}", mat, merge(ms), flags))
    return out


@dataclass
class DetailScene:
    seed: object
    ground: Callable[[np.ndarray], np.ndarray]
    houses: dict[str, H.HousePlan] = field(default_factory=dict)  # by building id
    distance: dict[str, float] = field(default_factory=dict)
    meshes: list[DetailMesh] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    seconds: float = 0.0
    _other_y: dict[str, float] = field(default_factory=dict, repr=False)
    _walls: list[tuple[P2, MeshData]] = field(default_factory=list, repr=False)
    _signal_xz: list = field(default_factory=list, repr=False)
    others: dict[str, tuple[Kit, np.ndarray, np.ndarray]] = field(default_factory=dict)
    additions: list[tuple[Building, Kit]] = field(default_factory=list)  # on plain buildings
    cars: list[C.Spot] = field(default_factory=list)
    furniture: object | None = field(default=None, repr=False)  # the full furniture plan
    # Where no tree may stand (`plan_street`): porches and bays, and with them fences and boxes.
    porches: shapely.Geometry = field(default=_NONE, repr=False)
    obstacles: list[shapely.Geometry] = field(default_factory=list, repr=False)

    # -- 1: houses --------------------------------------------------------------------------

    def plan_houses(self, buildings: Sequence[Building], *, keep_clear: shapely.Geometry,
                    aerial=None, route_xz: np.ndarray | None = None,
                    palette_of: H.PaletteFn | None = None,
                    drivable: shapely.Geometry | None = None) -> None:  # fmt: skip
        """Design the houses near the road. `keep_clear`: roads and sidewalks, where no porch
        may stand; one within `drivable` (inside the hidden walls) gets a hidden box. A house
        that shows its front to no point of the route gets no deep openings. `palette_of`:
        see `houses.street_styles` (one palette per street, chosen elsewhere). Changes the
        `doors` of the buildings it designs."""
        t = time.perf_counter()
        around = _Neighbours(buildings, keep_clear)
        styles = H.street_styles(buildings, self.seed, palette_of)
        look = photo_paved(aerial)
        for k, b in enumerate(buildings):
            if b.category not in ("house", "townhouse"):
                self._other(b)
                continue
            far = b.road_distance_m > HOUSE_M
            if b.road_distance_m > ROW_M or (far and _longest(b) < H.LONG_FRONT_M):
                self.counts["houses too far"] += 1
                continue
            sur = around.surroundings(k, self.ground, look)
            plan = H.plan_house(b, styles[b.id], sur, self.seed)
            if plan is None:
                self.counts["houses plain"] += 1
                continue
            if far and plan.units < 2:
                self.counts["houses too far"] += 1
                continue
            self.houses[b.id] = plan
            self.distance[b.id] = b.road_distance_m
            b.doors = H.garage_doors(plan)
            self.counts["houses"] += 1
            self.counts["house units"] += plan.units
            self.counts["porches"] += len(plan.porches)
            self.counts["bays"] += len(plan.bays)
            self.counts["garage doors"] += len(b.doors)
        self._house_meshes(route_xz)
        if drivable is not None:
            self._porch_boxes(drivable)
        self.seconds += time.perf_counter() - t

    def _other(self, b: Building) -> None:
        if b.road_distance_m > 150.0:
            return
        made = O.build_outbuilding(b, self.seed)
        if made is not None:
            self.others[b.id] = made
            self._other_y[b.id] = b.ground_y
            self.counts["outbuildings"] += 1
            return
        for part in (b, *b.levels):  # Hook: geometry.roof_levels
            kit = O.flat_roof_kit(part, self.seed)
            if kit is not None:
                self.additions.append((part, kit))
                self.counts["flat roofs"] += 1

    def _porch_boxes(self, drivable: shapely.Geometry) -> None:
        shapely.prepare(drivable)
        for plan in self.houses.values():
            for p in plan.porches:
                f = p.edge.frame
                c = plan.world(H.xz2(f, 0.5 * (p.x0 + p.x1), p.depth))
                if not drivable.intersects(shapely.Point(c).buffer(1.5)):
                    continue
                kit = Kit()
                kit.box(f, p.x0, p.x1, plan.base, p.top + 2.0, 0.0, p.depth, "black", "rltf")
                m = kit.mesh(PARTS, (float(plan.origin[0]), plan.b.ground_y, float(plan.origin[1])),
                             (float(plan.axis[0]), float(plan.axis[1])))  # fmt: skip
                self._walls.append(((float(c[0]), float(c[1])), m))

    def _front_seen(self, plan: H.HousePlan, route: np.ndarray | None) -> bool:
        if route is None:
            return True
        fr = plan.world(plan.front) - plan.world((0.0, 0.0))
        d = route - plan.origin
        ln = np.hypot(d[:, 0], d[:, 1])
        near = ln < 130.0
        return bool(np.any(d[near] @ fr > 0.2 * ln[near]))

    def _house_meshes(self, route: np.ndarray | None = None) -> None:
        items = []
        for key in sorted(self.houses):
            plan = self.houses[key]
            kits = H.build_house(plan)
            b = plan.b
            at = (float(plan.origin[0]), b.ground_y, float(plan.origin[1]))
            full = self.distance[key] <= FULL_M and self._front_seen(plan, route)
            groups: list[tuple[str, Kit]] = [("house", kits.base)]
            if full:
                groups += [("near", kits.near.add(kits.under)), ("far", kits.far)]
            else:
                groups[0] = ("house", Kit().add(kits.base).add(kits.far).add(kits.under))
            self.counts["houses full"] += full
            for group, kit in groups:
                for mat in (HOUSE, PARTS):
                    m = kit.mesh(mat, at, (float(plan.axis[0]), float(plan.axis[1])))
                    if m is not None:
                        items.append(((at[0], at[2]), group, mat, m))
        for key, (kit, o, ax) in sorted(self.others.items()):
            for mat in (HOUSE, PARTS):
                m = kit.mesh(mat, (o[0], self._other_y[key], o[1]), (float(ax[0]), float(ax[1])))
                if m is not None:
                    items.append(((float(o[0]), float(o[1])), "house", mat, m))
        for b, kit in self.additions:
            for mat in (HOUSE, PARTS):
                m = kit.mesh(mat, (0.0, b.ground_y, 0.0))
                if m is not None:
                    c = b.centroid
                    items.append(((float(c[0]), float(c[1])), "house", mat, m))
        lods = {"house": (0.0, FAR_M), "near": (0.0, NEAR_M), "far": (NEAR_M, FAR_M)}
        self.meshes += cell_meshes(items, CELL_M, lods, "models_")

    def plain_buildings(self, buildings: Sequence[Building]) -> list[Building]:
        """The buildings for the plain meshes: an empty one where a detailed model stands."""
        done = self.houses.keys() | self.others.keys()
        return [replace(b, mesh=_EMPTY) if b.id in done else b for b in buildings]

    # -- 2: street --------------------------------------------------------------------------

    def plain_furniture(self, plan):
        """The furniture plan without the kinds drawn here; keeps the full one."""
        self.furniture = plan
        keep = [i for i in plan.items if i.kind not in TAKEN]
        return replace(plan, items=keep, wires=[])

    def plan_street(self, buildings: Sequence[Building], *, paved: shapely.Geometry,
                    sidewalks: shapely.Geometry, driveways: Sequence, stalls: Sequence,
                    route_xz: np.ndarray, areas: shapely.Geometry | None = None,
                    pavement: Sequence[MeshData | None] = (),
                    parked: Sequence[C.Spot] | None = None) -> None:  # fmt: skip
        """Everything on the street and in the yards. `paved`: road pavement, `driveways`: the
        network's (`polygon`), `stalls`: painted parking stalls, `areas`: lots, fields and
        ponds, where nothing of ours but cars may stand; `pavement`: the meshes of driveways
        and lots, whose surface the cars stand on. `parked`: the cars, planned and drawn by
        `geometry.parked_cars`; None: planned and drawn here."""
        t = time.perf_counter()
        from scipy.spatial import cKDTree

        drives = shapely.union_all([d.polygon for d in driveways]) if driveways else _NONE
        porches = self.porches = self._porch_area()
        self.obstacles = [porches]
        solid = shapely.union_all([b.polygon for b in buildings] + [porches]).buffer(0)
        road = shapely.union(paved, sidewalks.buffer(SIDEWALK_GAP_M))
        route = cKDTree(np.asarray(route_xz, float))
        near: list[tuple[P2, str, Kit]] = []
        walls = self._walls
        self._furniture_models(near, walls, route)
        # Parked cars.
        garages = []
        for key in sorted(self.houses):
            for i, d in enumerate(self.houses[key].b.doors):
                along = d.b - d.a
                w = float(np.hypot(*along))
                n = np.array([-along[1], along[0]]) / max(w, 1e-9)
                garages.append((f"{key}/{i}", d.centre, n, w))
        posts = [shapely.Point(i.position[0], i.position[2]).buffer(0.5)
                 for i in (self.furniture.items if self.furniture else ())]  # fmt: skip
        avoid = shapely.union_all([road, solid, *posts])
        if parked is not None:  # geometry.parked_cars
            cars = list(parked)
            self.counts["parked cars"] = len(cars)
        else:
            on = C.pavement_height([p for p in pavement if p is not None], self.ground)
            cars = C.driveway_spots(garages, drives, avoid, on, self.seed)
            close = [s for s in stalls if route.query(np.array(s.centroid.coords[0]))[0] < LOT_M]
            cars += C.lot_spots(close, avoid, on, self.seed)
            far = route.query(np.array([[c.x, c.z] for c in cars]))[0] if cars else []
            order = sorted(zip(far, range(len(cars)), cars, strict=True))
            cars = [c for _, _, c in order][:MAX_CARS]
            self._car_meshes(cars, walls)
        # Yards: what stands on the grass keeps off everything above.
        busy = [road, drives, solid, *posts, *(c.footprint() for c in cars)]
        if areas is not None and not areas.is_empty:
            busy.append(areas)
        self._yards(near, solid, shapely.union_all(busy), buildings, drives, route)
        items = []
        for at, group, kit in near:
            for mat in (HOUSE, PARTS):
                m = kit.mesh(mat)
                if m is not None:
                    items.append((at, group, mat, m))
        lods = {"street": (0.0, STREET_M), "poles": (0.0, POLE_M)}
        self.meshes += cell_meshes(items, 125.0, lods, "models_")
        self._hidden(walls)
        self.seconds += time.perf_counter() - t

    def _porch_area(self) -> shapely.Geometry:
        out = []
        for plan in self.houses.values():
            for p in plan.porches:
                f = p.edge.frame
                q = [H.xz2(f, x, z) for x, z in ((p.x0, 0.0), (p.x1, 0.0), (p.x1, p.depth + 0.9),
                                                 (p.x0, p.depth + 0.9))]  # fmt: skip
                out.append(shapely.Polygon([plan.world(v) for v in q]))
            for y in plan.bays:
                f = y.edge.frame
                a, b = y.x - y.width / 2, y.x + y.width / 2
                q = [H.xz2(f, x, z) for x, z in ((a, 0.0), (b, 0.0), (b, 0.7), (a, 0.7))]
                out.append(shapely.Polygon([plan.world(v) for v in q]))
        return shapely.union_all(out) if out else _NONE

    def _furniture_models(self, near: list, walls: list, route) -> None:
        """The furniture plan's poles, wires, lights, hydrants and mailboxes, better drawn."""
        plan = self.furniture
        if plan is None:
            return
        poles = [i for i in plan.items if i.kind == POLE_UTILITY]
        xz = np.array([[p.position[0], p.position[2]] for p in poles]).reshape(-1, 2)
        points: dict[int, list[np.ndarray]] = {}
        spots = {(round(x, 2), round(z, 2)): k for k, (x, z) in enumerate(xz.tolist())}
        ends = [[spots.get((round(float(e[0]), 2), round(float(e[2]), 2))) for e in w]
                for w in plan.wires]  # fmt: skip
        strung = [(i, j) for i, j in ends if i is not None and j is not None and i != j]
        lines = line_directions(xz, strung)
        for k, p in enumerate(poles):
            d = np.hypot(*(xz - xz[k]).T)
            d[k] = np.inf
            order = [j for j in np.argsort(d)[:2] if np.isfinite(d[j])]
            along = np.asarray(p.facing, float)[::-1] * (1.0, -1.0)
            if order and not p.ref.startswith("pole:"):  # a measured one knows its line
                along = xz[order[0]] - (xz[order[1]] if len(order) == 2 and np.dot(
                    xz[order[0]] - xz[k], xz[order[1]] - xz[k]) < 0 else xz[k])  # fmt: skip
            along = lines.get(k, along)
            kit = Kit()
            can = _u01(self.seed, "can", k) < 0.3
            points[k] = T.utility_pole(kit, p.position, along, pole_height(p, 11.0), can)
            near.append(((p.position[0], p.position[2]), "poles", kit))
            walls.append(((p.position[0], p.position[2]), _post(p.position, 0.2)))
            self.counts["hydro poles"] += 1
        for i, j in strung:
            a, b = poles[i].position, poles[j].position
            kit = Kit()
            T.wires(kit, points[i], points[j])
            near.append(((float(a[0] + b[0]) / 2, float(a[2] + b[2]) / 2), "poles", kit))
            self.counts["wire spans"] += 1
        for i in plan.items:
            at = (i.position[0], i.position[2])
            kit = Kit()
            if i.kind == LIGHT_STREET:
                on_pole = i.text == "on_pole"
                toward = np.asarray(i.facing, float)
                lamp = parse_ref(i.ref)  # placed by geometry.street_plan: measured or by street
                if lamp is None:
                    d, j = route.query(np.array(at))
                    if d < 25.0:  # beside the route: the arm reaches over it
                        toward = route.data[j] - np.array(at)
                    T.led_light(kit, i.position, toward, on_pole)
                elif lamp[0] in ("lantern", "post") and not on_pole:
                    style, h, reach = lamp
                    T.lantern_light(kit, i.position, toward, h, reach if style == "lantern" else 0)
                else:
                    style, h, reach = lamp
                    T.led_light(kit, i.position, toward, on_pole, h - 0.47,
                                max(reach, 1.8 if on_pole else 1.6),
                                style == "double" and not on_pole)  # fmt: skip
                near.append((at, "poles", kit))
                if not on_pole:
                    walls.append((at, _post(i.position, 0.14)))
                self.counts["lights"] += 1
            elif i.kind in (HYDRANT, MAILBOX):
                (T.hydrant if i.kind == HYDRANT else T.rural_mailbox)(kit, i.position, i.facing)
                near.append((at, "street", kit))
                self.counts[i.kind + "s"] += 1
        cabinets: list[np.ndarray] = []
        for p in plan.signals.poles:
            base = next((i.position for i in plan.items if i.kind == SIGNAL_TRAFFIC
                         and i.ref == p.ref), None)  # fmt: skip
            if base is None or p.post:
                continue
            kit = Kit()
            axis = p.axis if p.axis is not None else np.array([0.0, 1.0])
            T.signal_base(kit, base, axis)
            near.append(((base[0], base[2]), "street", kit))
            cabinets.append(np.array(base, float))
        self._signal_xz = cabinets

    def _car_meshes(self, cars: list[C.Spot], walls: list) -> None:
        cells: dict[tuple[int, int], list[C.Spot]] = {}
        for c in cars:
            cells.setdefault((math.floor(c.x / CAR_CELL_M), math.floor(c.z / CAR_CELL_M)),
                             []).append(c)  # fmt: skip
        for n, key in enumerate(sorted(cells)):
            name = f"{C.MESH_PREFIX}{n:03d}"
            for c in cells[key]:
                c.mesh = name
                self.cars.append(c)
                self.counts[f"parked {c.place}"] += 1
            mesh = merge([C.car_mesh(c) for c in cells[key]])
            self.meshes.append(DetailMesh(name, PARTS, mesh, {"lod_out": CAR_M}))
            box = merge([C.collision_box(c) for c in cells[key]])
            self.meshes.append(DetailMesh(f"{C.WALL_PREFIX}{n:03d}", "hidden", box,
                                          dict(HIDDEN_WALL_FLAGS)))  # fmt: skip
        self.counts["parked cars"] = len(cars)

    def _hidden(self, walls: list) -> None:
        cells: dict[tuple[int, int], list[MeshData]] = {}
        for (x, z), m in walls:
            cells.setdefault((math.floor(x / 250.0), math.floor(z / 250.0)), []).append(m)
        for n, key in enumerate(sorted(cells)):
            self.meshes.append(DetailMesh(f"1WALL_models_{n:03d}", "hidden", merge(cells[key]),
                                          dict(HIDDEN_WALL_FLAGS)))  # fmt: skip

    def _yards(self, near: list, solid, busy, buildings, drives, route) -> None:
        """Fences, shrubs, bins, transformers and community mailboxes (rule-made)."""
        around = _Neighbours(buildings, shapely.Polygon())
        shapely.prepare(busy)

        def free(xz: np.ndarray, r: float) -> bool:
            p = shapely.Point(xz).buffer(r)
            if busy.intersects(p) or any(q.distance(p) < 0.3 for q in placed[-40:]):
                return False
            placed.append(p)
            return True

        def level(xz: np.ndarray, r: float) -> float | None:
            y = np.asarray(self.ground(xz + r * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])))
            return float(y.min()) if np.all(np.isfinite(y)) and np.ptp(y) < 0.35 else None

        placed: list[shapely.Geometry] = []
        yards = []
        for key in sorted(self.houses):
            plan, b = self.houses[key], self.houses[key].b
            if self.distance[key] > FENCE_M:
                continue
            fr = plan.world(plan.front) - plan.world((0.0, 0.0))
            r = np.array([fr[1], -fr[0]])
            p = b.ring - plan.origin
            x, z = p @ r, p @ fr
            if b.town and _u01(self.seed, key, "fence") < 0.85:
                tile = "fence_grey" if _u01(self.seed, key, "old") < 0.4 else "fence"
                yards.append(T.Yard(key, plan.origin, fr, float(x.min()), float(x.max()),
                                    float(z.min()), float(z.max()), tile))  # fmt: skip
            self._shrubs(near, plan, busy)
            self._bins(near, plan, free, level)
        gap = around.surroundings(-1, self.ground, None).gap
        shapely.prepare(solid)

        def seen(p: np.ndarray) -> bool:
            """A straight look from the route, square on or up to 40 m along it."""
            _, k = route.query(p)
            for j in (k, max(0, k - 15), min(len(route.data) - 1, k + 15)):
                q = route.data[j]
                if math.dist(p, q) < 70.0 and not solid.intersects(
                        shapely.LineString([p, q])):  # fmt: skip
                    return True
            return False

        runs = T.fence_runs(yards, solid, busy, gap, self.counts, seen)
        for a, b2, tile in runs:
            kit = Kit()
            T.fence(kit, a, b2, self.ground, tile)
            near.append(((float(a[0] + b2[0]) / 2, float(a[1] + b2[1]) / 2), "street", kit))
        self._boxes(near, drives, free, level)
        self.obstacles += [shapely.LineString([a, b2]) for a, b2, _ in runs] + placed

    def _shrubs(self, near: list, plan: H.HousePlan, busy) -> None:
        key = plan.b.id
        if _u01(self.seed, key, "shrubs") > 0.55:
            return
        for i, e in enumerate(plan.edges):
            if e.facing != "front" or not e.recessed:
                continue
            taken = [(p.x0 - 0.3, p.x1 + 0.3) for p in plan.porches if p.edge is e]
            taken += [(y.x - y.width / 2 - 0.2, y.x + y.width / 2 + 0.2) for y in plan.bays
                      if y.edge is e]  # fmt: skip
            taken += [(o.x0 - 0.3, o.x1 + 0.3) for o in e.openings if o.kind != "window"]
            x = 0.25
            for a, b in [*sorted(taken), (e.length - 0.25, e.length)]:
                if a - x > 1.0:
                    q = [H.xz2(e.frame, s, t) for s, t in ((x, 0.2), (a, 0.2), (a, 1.1), (x, 1.1))]
                    ring = [plan.world(v) for v in q]
                    if not busy.intersects(shapely.Polygon(ring)):
                        g = np.asarray(self.ground(np.array(ring[2:])))
                        if np.all(np.isfinite(g)):
                            kit = Kit()
                            f = Frame.along(tuple(plan.world(H.xz2(e.frame, 0.0, 0.0))),
                                            tuple(plan.world(H.xz2(e.frame, 1.0, 0.0))))
                            T.shrubs(kit, f, x, a, float(g.min()), 0.65,
                                     0.55 + 0.4 * _u01(self.seed, key, "h"), (key, i, round(x, 1)))
                            c = plan.world(q[0])
                            near.append(((float(c[0]), float(c[1])), "street", kit))
                            self.counts["shrub rows"] += 1
                x = max(x, b)

    def _bins(self, near: list, plan: H.HousePlan, free, level) -> None:
        """Two or three carts against the wall beside the garage door."""
        key = plan.b.id
        doors = plan.garages()
        if not doors or _u01(self.seed, key, "bins") > 0.3:
            return
        e, o = doors[0]
        left = o.x0 > e.length - o.x1
        x = o.x0 - 0.55 if left else o.x1 + 0.55
        n = 2 + (_u01(self.seed, key, "n") < 0.5)
        for colour in ("bin_blue", "bin_green", "bin_grey")[:n]:
            if not 0.35 < x < e.length - 0.35:
                return
            c = np.array(plan.world(H.xz2(e.frame, x, 0.45)))
            y = level(c, 0.3)
            if y is None or not free(c, 0.24):
                return
            out = plan.world(H.xz2(e.frame, x, 1.45)) - c
            kit = Kit()
            T.bin_cart(kit, (c[0], y, c[1]), out, colour)
            near.append(((float(c[0]), float(c[1])), "street", kit))
            self.counts["bins"] += 1
            x += -0.72 if left else 0.72

    def _boxes(self, near: list, drives, free, level) -> None:
        """A pad-mounted transformer every ten houses or so and a community mailbox every
        thirty, on the lawn between two houses, a little behind the sidewalk."""
        town = [k for k in sorted(self.houses) if self.houses[k].b.town]
        for name, share, r in (("transformers", 0.10, 0.7), ("community mailboxes", 0.035, 0.85)):
            for key in town:
                if _u01(self.seed, key, name) >= share:
                    continue
                plan = self.houses[key]
                fr = plan.world(plan.front) - plan.world((0.0, 0.0))
                side = np.array([fr[1], -fr[0]])
                p = plan.b.ring - plan.origin
                x1, z1 = float((p @ side).max()), float((p @ fr).max())
                for ahead in (4.5, 3.5, 2.5):
                    c = plan.origin + side * (x1 + 0.3) + fr * (z1 + ahead)
                    y = level(c, r)
                    if y is None or not free(c, r):
                        continue
                    kit = Kit()
                    base = (float(c[0]), y, float(c[1]))
                    if name == "transformers":
                        T.pad_transformer(kit, base, fr)
                    else:
                        T.community_mailbox(kit, base, fr, 2 + (_u01(self.seed, key, "m") < 0.4))
                    near.append(((base[0], base[2]), "street", kit))
                    self.counts[name] += 1
                    break
        for base in self._signal_xz[::4]:
            for d in ((2.0, 0.0), (-2.0, 0.0), (0.0, 2.0), (0.0, -2.0)):
                c = base[[0, 2]] + np.array(d)
                y = level(c, 0.5)
                if y is not None and free(c, 0.55):
                    kit = Kit()
                    T.signal_cabinet(kit, (c[0], y, c[1]), np.array(d))
                    near.append(((float(c[0]), float(c[1])), "street", kit))
                    self.counts["signal cabinets"] += 1
                    break

    def write_data(self, data_dir: Path) -> None:
        """data/acmg_parked.json (`cars` module notes)."""
        text = json.dumps(C.parked_json(self.cars), separators=(",", ":"))
        (Path(data_dir) / PARKED_FILE).write_text(text + "\n", encoding="utf-8", newline="\n")

    # -- 3: output --------------------------------------------------------------------------

    def add(self, scene: Scene, hidden: int, add: AddFn) -> None:
        """Write textures, materials and meshes. `add(mesh, name, material, key, **flags)`."""
        mats = {"hidden": hidden}
        for kind in sorted({m.material for m in self.meshes} - {"hidden"}):
            tex = _TEXTURES[kind]
            scene.textures.setdefault(tex, model_texture(tex))
            mats[kind] = _material(scene, MATERIALS[kind], tex)
        for m in self.meshes:
            key = "scenery_collision" if m.material == "hidden" else "models"
            add(m.mesh, m.name, mats[m.material], key, **m.flags)

    def stats(self) -> dict:
        by: Counter = Counter()
        for m in self.meshes:
            if m.material != "hidden":
                group = "parked" if m.name.startswith(C.MESH_PREFIX) else m.name.split("_")[1]
                by[group] += m.mesh.triangle_count
        vis = [m for m in self.meshes if m.material != "hidden"]
        return {
            **dict(sorted(self.counts.items())),
            "triangles": dict(sorted(by.items())),
            "vertices": int(sum(m.mesh.vertex_count for m in vis)),
            "meshes": len(vis),
            "seconds": round(self.seconds, 1),
        }


def models_summary(stats: dict) -> str:
    """One line for the build's summary."""
    tri = stats.get("triangles") or {}
    return (
        f"models   {stats.get('houses', 0)} detailed houses ({stats.get('houses full', 0)} in "
        f"full, {stats.get('houses plain', 0)} left plain), {stats.get('parked cars', 0)} parked "
        f"cars, {sum(tri.values()):,} triangles, {stats.get('meshes', 0)} meshes, "
        f"{stats.get('seconds', 0)} s"
    )


def _material(scene: Scene, name: str, texture: str) -> int:
    for i, mat in enumerate(scene.materials):
        if mat.name == name:
            return i
    m: Material = ks_per_pixel(name, texture)
    if name == MATERIALS[PARTS]:  # glass, car paint and trim catch a little light
        for p in m.properties:
            if p.name == "ksSpecular":
                p.a = 0.22
            elif p.name == "ksSpecularEXP":
                p.a = 45.0
    scene.materials.append(m)
    return len(scene.materials) - 1
