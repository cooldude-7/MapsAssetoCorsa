"""Adds the CSP graphics to a finished KN5: extra meshes, `extension/ext_config.ini` and its
textures (docs/research/graphics.md).

`apply_graphics` works on copies and checks the finished config against the names in the KN5
before it touches anything: if any part fails, the track stays exactly as it was and the build
says so. Brightness, sizes and reach are ASSUMED values, to be tuned in the game.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon

from driftmaps.ac import model_textures as models
from driftmaps.ac.building_textures import STYLES
from driftmaps.ac.furniture_textures import sign_tile
from driftmaps.ac.model import Kn5, Material, Mesh, Texture
from driftmaps.ac.scene import ks_per_pixel
from driftmaps.ac.textures import encode_dds
from driftmaps.geometry.primitives import MeshData, compute_tangents, merge, split, to_kn5_mesh
from driftmaps.geometry.street_items import SIGNAL_TRAFFIC
from driftmaps.graphics import cycle, extract, maps
from driftmaps.graphics.ini import Names, Writer, check, number
from driftmaps.graphics.options import GraphicsOptions

FAILED = "CSP graphics failed"
FOLDER, CONFIG = "extension", "ext_config.ini"
LENS_TEXTURE = "dm_gfx_lens.dds"
BUILDING_TEXTURE, FURNITURE_TEXTURE = "dm_buildings.dds", "dm_furniture.dds"
PARTS_TEXTURE = models.PARTS_TEXTURE

# The road's materials (geometry.surface_look.MATERIALS) and the ground beside it.
ROADS = {"road": "gfx_asphalt_nm.dds", "road_new": "gfx_asphalt_new_nm.dds",
         "road_old": "gfx_asphalt_old_nm.dds"}  # fmt: skip
ROAD_TAR = "road_tar"  # sealed cracks: a flat colour
STONE = {"shoulder": "gfx_shoulder_nm.dds", "gravel": "gfx_gravel_nm.dds"}
WALKS = {"curb": "gfx_curb_nm.dds", "walk": "gfx_walk_nm.dds",
         "concrete_flat": "gfx_flat_nm.dds"}  # fmt: skip

CELL_M = 150.0  # overlay meshes are cut into cells this big
LENS_GAP_M = 0.04  # overlay lenses sit this far in front: closer ones flicker at 200 m
WINDOW_GAP_M = 0.025
LENS_LOD_M, WINDOW_LOD_M = 450.0, 800.0

LIT_HOMES, LIT_WINDOWS = 0.65, 0.35  # share of homes with lights on, and of their windows
LATE_HOMES = 0.2  # of the lit homes, the ones that stay up late
LIT_WORK_WINDOWS = 0.5

ROUTE_LIGHT_M = 25.0  # lamps this close to the driven road are main-road lamps (cooler white)
LIGHTS_PER_SERIES = 24
RAIN_ROOF_M = 15.0  # bridge decks shelter the road below in pieces this long
# A ground tile with this many buildings, or this much building area, on it or within
# TOWN_REACH_M has mown lawns.
TOWN_BUILDINGS, TOWN_AREA_M2, TOWN_REACH_M = 3, 800.0, 30.0
HOMES = frozenset({"house", "townhouse"})
ALL_NIGHT = frozenset({"institutional", "apartments"})


@dataclass
class House:
    """What the lights need to know about a building: XZ outline and what it is."""

    ring: np.ndarray
    category: str = "house"
    use: str = ""


@dataclass
class TrackFacts:
    """What the KN5 can't tell: the driven centre line (N, 3), signalised junctions (XZ and
    reach), buildings, and bridge decks as (4, 3) corner points."""

    centre: np.ndarray
    junctions: list[tuple[np.ndarray, float]] = field(default_factory=list)
    houses: list[House] = field(default_factory=list)
    decks: list[np.ndarray] = field(default_factory=list)
    # Where left-arrow heads hang (XZ): drawn red they look like any other head.
    left_heads: list[np.ndarray] = field(default_factory=list)
    # Free roam: points (N, 2) along the main roads, for their cooler lamps. None: `centre`.
    main: np.ndarray | None = None


@dataclass
class Graphics:
    """The files for the track's `extension` folder, and what they contain."""

    files: dict[str, bytes]
    stats: dict[str, object]

    @property
    def config(self) -> str:
        return self.files[CONFIG].decode("utf-8")

    def write(self, track_dir: Path) -> Path:
        folder = track_dir / FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        for name, data in self.files.items():
            (folder / name).write_bytes(data)
        return folder


class GraphicsError(ValueError):
    """The generated config did not pass its own checks."""


def facts_from_build(model, scenery) -> TrackFacts:
    """`TrackFacts` of a build: its road model and `_Scenery`."""
    facts = TrackFacts(np.asarray(model.centre, np.float64))
    signals = getattr(scenery.furniture, "signals", None)
    if signals is not None:
        facts.junctions = [(np.asarray(xz, np.float64), float(r)) for _, xz, r in signals.junctions]
        facts.left_heads = _left_heads(scenery.furniture)
    facts.houses = [House(np.asarray(b.ring), b.category, b.use) for b in scenery.buildings]
    left = np.asarray(model.left, np.float64)
    if left.shape[1] == 2:
        left = np.column_stack([left[:, 0], np.zeros(len(left)), left[:, 1]])
    half = np.broadcast_to(np.asarray(model.half_width, np.float64), (len(left),))
    for plan in scenery.plans:
        if plan.solid or plan.open_length < 3.0:
            continue
        n = max(1, math.ceil(plan.open_length / RAIN_ROOF_M))
        cuts = np.linspace(plan.face0, plan.face1, n + 1)
        at = [np.array([np.interp(c, model.s, facts.centre[:, k]) for k in range(3)]) for c in cuts]
        side = [np.array([np.interp(c, model.s, left[:, k] * half) for k in range(3)])
                for c in cuts]  # fmt: skip
        for (p, a), (q, b) in zip(
            zip(at, side, strict=True), list(zip(at, side, strict=True))[1:], strict=False
        ):
            facts.decks.append(np.array([p + a, q + b, q - b, p - a]))
    return facts


MAIN_ROADS = ("motorway", "trunk", "primary", "secondary")


def main_roads(streets) -> np.ndarray:
    """XZ points every 10 m along the main roads among `geometry.street_plan.Street`s."""
    out = [np.zeros((0, 2))]
    for s in streets:
        keep = np.array([str(h).removesuffix("_link") in MAIN_ROADS for h in s.highway], bool)
        for a, b in zip(s.xz[:-1][keep[:-1]], s.xz[1:][keep[:-1]], strict=True):
            n = max(1, math.ceil(float(np.hypot(*(b - a))) / 10.0))
            out.append(a + (b - a) * (np.arange(n + 1) / n)[:, None])
    return np.concatenate(out)


def _left_heads(furniture) -> list[np.ndarray]:
    """Where the left-arrow heads of a `FurniturePlan`'s signal poles hang (as `signals.
    draw_pole` places them)."""
    poles = {p.ref: p for p in furniture.signals.poles if not p.post and p.axis is not None}
    out = []
    for item in furniture.items:
        pole = poles.get(getattr(item, "ref", None)) if item.kind == SIGNAL_TRAFFIC else None
        if pole is None:
            continue
        xz = np.asarray(item.position, np.float64)[[0, 2]]
        t = np.asarray(pole.axis, np.float64) / np.hypot(*pole.axis)
        r = np.array([-t[1], t[0]])  # the driver's right (X east, Z south)
        sgn = 1.0 if pole.right_arm else -1.0
        out += [xz + sgn * r * along for along, kind in pole.arm_heads(xz) if kind == "left"]
    return out


# --------------------------------------------------------------------------------------------
# Extra meshes
# --------------------------------------------------------------------------------------------


@dataclass
class _Extra:
    """Meshes, materials and textures to add; material indices count on from the KN5's."""

    kn5: Kn5
    materials: list[Material] = field(default_factory=list)
    meshes: list[Mesh] = field(default_factory=list)
    textures: list[Texture] = field(default_factory=list)

    def material(self, name: str, texture: str) -> int:
        for i, m in enumerate(self.materials):
            if m.name == name:
                return len(self.kn5.materials) + i
        self.materials.append(ks_per_pixel(name, texture))
        return len(self.kn5.materials) + len(self.materials) - 1

    def add(self, material: str, texture: str, quads: Sequence[MeshData], lod: float,
            lod_in: float = 0.0) -> None:  # fmt: skip
        """Quads as meshes `gfx_<material>_<n>`, one per `CELL_M` cell."""
        if not quads:
            return
        index = self.material(material, texture)
        cells: dict[tuple[int, int], list[MeshData]] = {}
        for q in quads:
            c = q.positions.mean(axis=0) // CELL_M
            cells.setdefault((int(c[0]), int(c[2])), []).append(q)
        n = sum(m.material_id == index for m in self.meshes)
        for key in sorted(cells):
            for piece in split(compute_tangents(merge(cells[key]))):
                name = f"gfx_{material.removeprefix('dm_gfx_')}_{n}"
                self.meshes.append(to_kn5_mesh(piece, name, index, cast_shadows=False,
                                               lod_in=lod_in, lod_out=lod))  # fmt: skip
                n += 1


def _face(corners: np.ndarray, normal: np.ndarray, uv: tuple[float, float, float, float]):
    """A quad from its corners (top left, top right, bottom right, bottom left, as seen) with
    `uv` = u0, v0, u1, v1 of its top left and bottom right; its winding follows `normal`."""
    u0, v0, u1, v1 = uv
    tris = np.array([0, 1, 2, 0, 2, 3])
    if np.cross(corners[1] - corners[0], corners[2] - corners[0]) @ normal < 0:
        tris = np.array([0, 2, 1, 0, 3, 2])
    return MeshData(corners, np.tile(normal, (4, 1)), np.array([[u0, v0], [u1, v0], [u1, v1],
                    [u0, v1]]), np.zeros((4, 3)), tris)  # fmt: skip


def _overlay(q: extract.Quad, uv, gap: float) -> MeshData:
    """A quad right in front of `q`, seen from its front: `right` is the viewer's right."""
    c = q.centre + q.normal * gap
    # Looking at the face, the viewer's right is up x normal ("right" of _quad).
    r, u = q.right * q.width / 2, q.up * q.height / 2
    return _face(np.array([c - r + u, c + r + u, c + r - u, c - r - u]), q.normal, uv)


def _chance(*key: object) -> float:
    """0..1, the same for the same key in every build."""
    return zlib.crc32(repr(key).encode()) / 0xFFFFFFFF


def _windows(kn5: Kn5, houses: Sequence[House], extra: _Extra) -> dict[str, int]:
    """Lit windows by schedule; returns windows per material. Which homes and windows are lit
    depends on their place only, so a rebuild lights the same ones."""
    rects = maps.window_rects()
    full = {s.band for s in STYLES if s.name in maps.FULL_WALL}
    walls = extract.wall_quads(kn5, frozenset(rects))
    polys = [Polygon(h.ring) for h in houses]
    polys = [p if p.is_valid else p.buffer(0) for p in polys]
    tree = STRtree(polys) if polys else None
    out: dict[str, list[MeshData]] = {}
    lit_homes: set[int] = set()
    for w in walls:
        k = -1
        if tree is not None:
            p = w.centre - w.normal * 0.3
            spot = Point(p[0], p[2])
            near = int(tree.nearest(spot))
            k = near if polys[near].distance(spot) < 0.5 else -1
        house = houses[k] if k >= 0 else House(np.zeros((0, 2)))
        place = polys[k].centroid.coords[0] if k >= 0 else (w.centre[0] // 12, w.centre[2] // 12)
        key = (round(place[0]), round(place[1]))
        if w.band in full:
            shop = "allnight" if house.use in ALL_NIGHT else "shop"
            name, share = f"dm_gfx_win_{shop}", 1.0
        elif house.category in HOMES:
            if _chance("home", key) > LIT_HOMES:
                continue
            late = _chance("late", key) < LATE_HOMES
            name, share = f"dm_gfx_win_{'late' if late else 'home'}", LIT_WINDOWS
        elif house.category == "commercial":
            allnight = house.use in ALL_NIGHT
            name = f"dm_gfx_win_{'allnight' if allnight else 'shop'}"
            share = LIT_WORK_WINDOWS
        else:
            continue  # garages, sheds and barns stay dark
        for u0, v0, u1, v1 in extract.windows_on(w, rects[w.band]):
            c = w.at((u0 + u1) / 2, (v0 + v1) / 2)
            if _chance("window", *(round(float(x), 1) for x in c)) > share:
                continue
            lift = w.normal * WINDOW_GAP_M
            corners = np.array([w.at(u0, v0), w.at(u1, v0), w.at(u1, v1), w.at(u0, v1)]) + lift
            out.setdefault(name, []).append(_face(corners, w.normal, (u0, v0, u1, v1)))
            if house.category in HOMES and k >= 0:
                lit_homes.add(k)
    for name in sorted(out):
        extra.add(name, BUILDING_TEXTURE, out[name], WINDOW_LOD_M)
    counts = {n.removeprefix("dm_gfx_win_"): len(v) for n, v in sorted(out.items())}
    return counts | {"lit_homes": len(lit_homes)}


def _model_windows(kn5: Kn5, houses: Sequence[House], extra: _Extra) -> dict[str, int]:
    """Lit windows of the detailed houses (geometry.detail), whose windows are quads of their
    own. Each level of detail gets its own, seen from as near and as far as its house."""
    polys = [Polygon(h.ring) for h in houses]
    polys = [p if p.is_valid else p.buffer(0) for p in polys]
    tree = STRtree(polys) if polys else None
    out: dict[tuple[str, float, float], list[MeshData]] = {}
    seen: set[tuple] = set()
    homes: set[int] = set()
    counts: dict[str, int] = {}
    for mesh, q in extract.tile_quads(kn5, "dm_parts", list(maps.window_tiles().values())):
        c, normal = q.positions.mean(axis=0), q.normals[0]
        if tree is None or abs(normal[1]) > 0.2:
            continue
        spot = Point(*(c - 0.3 * normal)[[0, 2]])
        k = int(tree.nearest(spot))
        if polys[k].distance(spot) > 2.5 or houses[k].category not in HOMES:
            continue  # bays and entrances stand up to 2 m outside the outline
        place = polys[k].centroid.coords[0]
        key = (round(place[0]), round(place[1]))
        if _chance("home", key) > LIT_HOMES:
            continue
        # The same windows at every level of detail: their depth in the wall differs, so along it.
        side = np.array([-normal[2], normal[0]])
        spot_key = (*(int(v) for v in np.rint(normal[[0, 2]] * 4)),
                    round(float(c[[0, 2]] @ side) * 2), round(float(c[1]) * 2))  # fmt: skip
        if _chance("window", key, spot_key) > LIT_WINDOWS:
            continue
        kind = "late" if _chance("late", key) < LATE_HOMES else "home"
        name = f"dm_gfx_dwin_{kind}"
        q.positions = q.positions + normal * WINDOW_GAP_M
        lods = (float(mesh.lod_in), float(mesh.lod_out) or WINDOW_LOD_M)
        out.setdefault((name, *lods), []).append(q)
        homes.add(k)
        if (key, spot_key) not in seen:
            seen.add((key, spot_key))
            counts[f"model_{kind}"] = counts.get(f"model_{kind}", 0) + 1
    for name, near, far in sorted(out):
        extra.add(name, PARTS_TEXTURE, out[name, near, far], far, near)
    return counts | ({"lit_model_homes": len(homes)} if homes else {})


@dataclass(frozen=True)
class _Lens:
    """One switching lens material: whose plan, movement and colour it shows."""

    material: str
    plan: cycle.Plan
    movement: cycle.Movement
    colour: str


def _signals(kn5: Kn5, facts: TrackFacts, extra: _Extra) -> tuple[list[_Lens], dict[str, int]]:
    """Switching lenses in front of every signal lens. Returns the lens materials and counts."""
    heads = extract.signal_heads(kn5)
    for h in heads:
        h.left = h.left or any(np.hypot(*(h.xz - p)) < 0.6 for p in facts.left_heads)
    junctions = extract.group_heads(heads, facts.junctions)
    quads: dict[_Lens, list[MeshData]] = {}
    count = arrows = 0
    for n, j in enumerate(junctions):
        if len(j.streets) > 4:
            continue  # stays as drawn: no plan for five streets
        lefts = [any(h.left for h in street) for street in j.streets]
        plan = cycle.plan_for(lefts, n)
        for k, street in enumerate(j.streets):
            for h in street:
                m = cycle.Movement(k, h.left)
                count += 1
                arrows += h.left
                for colour, q in zip(cycle.COLOURS, h.lenses, strict=True):
                    lens = _Lens(f"dm_gfx_sig_{plan.key}_{m.tag}_{colour}", plan, m, colour)
                    cell = "arrow" if h.left and colour == "green" else colour
                    quads.setdefault(lens, []).append(_overlay(q, maps.lens_uv(cell), LENS_GAP_M))
    for lens in quads:
        extra.add(lens.material, LENS_TEXTURE, quads[lens], LENS_LOD_M)
    return list(quads), {"junctions": len(junctions), "heads": count, "left_arrows": arrows}


def _lamps(kn5: Kn5, facts: TrackFacts, extra: _Extra) -> dict[str, list[np.ndarray]]:
    """Lamp glasses that glow, and the light positions: "main" along the driven road, "side"
    on the other streets."""
    lamps = extract.quads_with(extract.visible_meshes(kn5, ("dm_signs",)), "lamp_lens")
    lamps += extract.quads_in(  # the detailed models' lamps
        extract.visible_meshes(kn5, ("dm_parts",)), extract.around(models.swatch_uv("led")))
    line = facts.main if facts.main is not None else facts.centre[:, [0, 2]]
    out: dict[str, list[np.ndarray]] = {"main": [], "side": []}
    quads: dict[str, list[MeshData]] = {"main": [], "side": []}
    for q in lamps:
        if q.normal[1] > -0.5:
            continue
        near = bool((np.hypot(*(line - q.centre[[0, 2]]).T) < ROUTE_LIGHT_M).any())
        kind = "main" if near else "side"
        out[kind].append(q.centre + q.normal * 0.1)
        quads[kind].append(_overlay(q, maps.lens_uv("lamp"), LENS_GAP_M))
    for kind, qs in quads.items():
        extra.add(f"dm_gfx_lamp_{kind}", LENS_TEXTURE, qs, WINDOW_LOD_M)
    return out


def _pedestrians(kn5: Kn5, extra: _Extra) -> int:
    """The steady hand of pedestrian signals glows (it does not change with the traffic)."""
    qs = extract.quads_with(extract.visible_meshes(kn5, ("dm_signs",)), "ped_hand")
    qs = [q for q in qs if abs(q.normal[1]) < 0.2]
    uv = sign_tile("ped_hand").uv
    extra.add("dm_gfx_ped", FURNITURE_TEXTURE, [_overlay(q, uv, LENS_GAP_M) for q in qs],
              LENS_LOD_M)  # fmt: skip
    return len(qs)


# --------------------------------------------------------------------------------------------
# Config sections
# --------------------------------------------------------------------------------------------


def _have(names: Names, *wanted: str) -> list[str]:
    return [w for w in wanted if w in names.materials]


def _aerial(names: Names) -> list[str]:
    return ["dm_aer?"] if any(n.startswith("dm_aer") for n in names.materials) else []


def _replace(w: Writer, materials: Sequence[str], shader: str, props: dict[str, object],
             textures: dict[str, str | tuple] | None = None) -> None:  # fmt: skip
    """One SHADER_REPLACEMENT; `textures`: slot -> file next to the config, or a flat colour."""
    if not materials:
        return
    keys: list[tuple[str, object]] = [("MATERIALS", list(materials))]
    if shader:
        keys.append(("SHADER", shader))
    for i, (k, v) in enumerate(props.items()):
        keys.append((f"PROP_{i}", [k, *v] if isinstance(v, tuple) else [k, v]))
    for i, (slot, tex) in enumerate((textures or {}).items()):
        keys.append((f"RESOURCE_{i}", slot))
        keys.append((f"RESOURCE_{'FILE' if isinstance(tex, str) else 'COLOR'}_{i}", tex))
    if shader:
        keys.append(("FILL_MISSING_TEXTURES", 1))
    w.section("SHADER_REPLACEMENT_...", keys)


def _surface(w: Writer, names: Names, files: set[str], high: bool) -> None:
    w.comment("Surface detail. Textures are generated and sit next to this file.")
    matte = {"fresnelC": 0.0, "fresnelEXP": 5, "fresnelMaxLevel": 0.0, "isAdditive": 0,
             "nmObjectSpace": 0}  # fmt: skip

    def use(*textures: str) -> None:
        files.update(textures)

    def relief(files_of: dict[str, str], props: dict[str, object]) -> None:
        """Bumps that fit each material's own texture; its colour stays as built."""
        for material in _have(names, *files_of):
            use(files_of[material])
            _replace(w, [material], "ksPerPixelNM", {**props}, {"txNormal": files_of[material]})

    relief(ROADS, {"ksSpecular": 0.12, "ksSpecularEXP": 14, **matte, "fresnelMaxLevel": 0.03})
    _replace(w, _have(names, ROAD_TAR), "", {"ksSpecular": 0.15, "ksSpecularEXP": 20})
    relief(STONE, {"ksSpecular": 0.03, "ksSpecularEXP": 6, **matte})
    relief(WALKS, {"ksSpecular": 0.06, "ksSpecularEXP": 10, **matte})
    if _have(names, "concrete"):
        use("gfx_concrete_nm.dds")
        _replace(w, ["concrete"], "ksPerPixelNM", {"ksSpecular": 0.06, "ksSpecularEXP": 10,
                 **matte}, {"txNormal": "gfx_concrete_nm.dds"})  # fmt: skip
    if _have(names, "pavers"):
        use("gfx_pavers_nm.dds")
        _replace(w, ["pavers"], "ksPerPixelNM", {"ksSpecular": 0.06, "ksSpecularEXP": 10,
                 **matte}, {"txNormal": "gfx_pavers_nm.dds"})  # fmt: skip
    paint = _have(names, "paint_white", "paint_yellow", "paint_green")
    _replace(w, paint, "ksPerPixelNM", {"ksSpecular": 0.12, "ksSpecularEXP": 20, **matte,
             "extBounceBack": 0.35})  # fmt: skip
    signs = _have(names, "dm_signs", "dm_places_sign")
    _replace(w, signs, "ksPerPixelMultiMap",
             {"ksSpecular": 0.15, "ksSpecularEXP": 30, "fresnelC": 0.01, "fresnelEXP": 5,
              "fresnelMaxLevel": 0.1, "isAdditive": 0, "useDetail": 0, "extBounceBack": 1},
             {"txMaps": (0.6, 0.6, 0.4)})  # fmt: skip
    _replace(w, _have(names, "steel"), "ksPerPixelMultiMap",
             {"ksSpecular": 0.4, "ksSpecularEXP": 40, "fresnelC": 0.08, "fresnelEXP": 4,
              "fresnelMaxLevel": 0.35, "isAdditive": 0, "useDetail": 0},
             {"txMaps": (0.8, 0.6, 0.7)})  # fmt: skip
    _replace(w, _have(names, "dm_cars"), "ksPerPixelMultiMap",  # parked cars: paint and glass
             {"ksSpecular": 0.3, "ksSpecularEXP": 60, "fresnelC": 0.05, "fresnelEXP": 4,
              "fresnelMaxLevel": 0.3, "isAdditive": 0, "useDetail": 0},
             {"txMaps": (0.7, 0.7, 0.6)})  # fmt: skip
    _replace(w, _have(names, "dm_pl_glass"), "ksPerPixelReflection",
             {"fresnelC": 0.08, "fresnelEXP": 4, "fresnelMaxLevel": 0.6, "isAdditive": 1})
    flat = _have(names, "grass", "dirt", "dm_trees", "dm_places", "dm_pl_artturf", "dm_pl_clay",
                 "dm_pl_rubber", "dm_pl_turf", "dm_fences", "dm_verge", "dm_rough")
    flat += _aerial(names)  # fmt: skip
    _replace(w, [m for m in flat if m not in ("dm_trees", "dm_verge")], "",
             {"ksSpecular": 0.02, "ksSpecularEXP": 5})  # fmt: skip
    if _have(names, "dm_buildings"):
        use("gfx_buildings_nm.dds", "gfx_buildings_maps.dds")
        _replace(w, ["dm_buildings"], "ksPerPixelMultiMap", _WALL_PROPS, _WALL_TEXTURES)
    if _have(names, "dm_house"):  # the detailed houses' walls and roofs
        use("gfx_house_nm.dds")
        _replace(w, ["dm_house"], "ksPerPixelNM", {"ksSpecular": 0.05, "ksSpecularEXP": 10,
                 **matte}, {"txNormal": "gfx_house_nm.dds"})  # fmt: skip
    if _have(names, "dm_pl_water"):
        w.section("Material_Water", {"Materials": "dm_pl_water", "Type": "POND"})
    if _have(names, "dm_trees"):
        w.comment("Hides tree cards seen edge-on, which show as thin lines.")
        w.section("SHADER_REPLACEMENT_...", {"MATERIALS": "dm_trees", "MATERIAL_FLAG_0": 1})
    if _have(names, "dm_verge"):  # grass and brush cards (geometry.roadside)
        w.section("SHADER_REPLACEMENT_...", {"MATERIALS": "dm_verge", "MATERIAL_FLAG_0": 1})


_WALL_PROPS = {"ksSpecular": 0.5, "ksSpecularEXP": 80, "fresnelC": 0.1, "fresnelEXP": 4,
               "fresnelMaxLevel": 0.6, "isAdditive": 0, "useDetail": 0,
               "detailUVMultiplier": 1}  # fmt: skip
_WALL_TEXTURES: dict[str, str | tuple] = {
    "txNormal": "gfx_buildings_nm.dds", "txMaps": "gfx_buildings_maps.dds"}  # fmt: skip


def _bounds(mesh: Mesh) -> tuple[float, float, float, float]:
    lo, hi = mesh.positions.min(axis=0), mesh.positions.max(axis=0)
    return float(lo[0]), float(lo[2]), float(hi[0]), float(hi[2])


def grass_kinds(kn5: Kn5, houses: Sequence[House]) -> dict[str, list[str]]:
    """Grass meshes by how they are kept: "lawn" (towns, boulevards, islands), "ditch" (rural
    ground next to the road), "field" (rural ground further out)."""
    lo = np.array([h.ring.min(axis=0) for h in houses]).reshape(-1, 2) - TOWN_REACH_M
    hi = np.array([h.ring.max(axis=0) for h in houses]).reshape(-1, 2) + TOWN_REACH_M
    area = np.array([Polygon(h.ring).area for h in houses])
    out: dict[str, list[str]] = {"lawn": [], "ditch": [], "field": []}
    for mesh in kn5.iter_nodes():
        if not isinstance(mesh, Mesh) or not mesh.name.startswith("1GRASS_"):
            continue
        kind = "lawn"
        if mesh.name.startswith("1GRASS_t"):
            x0, z0, x1, z1 = _bounds(mesh)
            near = ((hi > (x0, z0)) & (lo < (x1, z1))).all(axis=1)
            if near.sum() < TOWN_BUILDINGS and area[near].sum() < TOWN_AREA_M2:
                kind = "field" if mesh.name.startswith("1GRASS_tB") else "ditch"
        out[kind].append(mesh.name)
    return out


# Everything drawn flat on or over the lawns; checked against the KN5 before use.
GRASS_OCCLUDERS = (
    *ROADS, ROAD_TAR, *STONE, *WALKS, "concrete", "pavers", "paint_white", "paint_yellow",
    "paint_green", "dm_buildings", "dm_house",
    "dm_places", "dm_pl_artturf", "dm_pl_clay", "dm_pl_rubber", "dm_pl_turf", "dm_pl_water",
    "dm_rough",
)  # fmt: skip


def _grass(w: Writer, kn5: Kn5, names: Names, houses: Sequence[House], high: bool) -> dict:
    kinds = grass_kinds(kn5, houses)
    if not any(kinds.values()):
        return {}
    w.comment(
        "3D grass on the ground meshes. It grows only where the ground is green, so driveways\n"
        "and patios seen in the aerial photo stay clear. Bare patches in green lawns: lower\n"
        "MASK_MAIN_THRESHOLD. Grass on brown or grey ground: raise it."
    )
    over = _have(names, *GRASS_OCCLUDERS)
    w.section("GRASS_FX", {
        "GRASS_MESHES": "1GRASS_?", **({"OCCLUDING_MATERIALS": over} if over else {}),
        "MASK_MAIN_THRESHOLD": 0.25, "MASK_RED_THRESHOLD": 0.05,
        "MASK_MIN_LUMINANCE": 0.01, "MASK_MAX_LUMINANCE": 0.5, "MASK_BLUR": 1,
        "SHAPE_SIZE": 0.7, "SHAPE_TIDY": 0.8, "SHAPE_CUT": 0.8, "SHAPE_WIDTH": 1,
    })  # fmt: skip
    shapes = {"ditch": ("A", 2.2, 0.15), "field": ("B", 3.2 if high else 2.8, 0.0)}
    for kind, (letter, size, tidy) in shapes.items():
        if not kinds[kind]:
            continue
        w.section(f"GRASS_FX_CONFIGURATION_{letter}", {
            "MASK_MAIN_THRESHOLD": 0.2, "MASK_RED_THRESHOLD": 0.08,
            "MASK_MIN_LUMINANCE": 0.01, "MASK_MAX_LUMINANCE": 0.5,
            "SHAPE_SIZE": size, "SHAPE_TIDY": tidy, "SHAPE_CUT": 0, "SHAPE_WIDTH": 1,
        })  # fmt: skip
        w.section("GRASS_FX_ADJUSTMENT_...", {"MESHES": sorted(kinds[kind]), "MAP": [letter, 1]})
    if high:
        w.section("EXTRA_FX", {"FORCE_GRASSFX_GBUFFER_PASS": 1})
    return {k: len(v) for k, v in kinds.items()}


def _rain(w: Writer, names: Names, decks: Sequence[np.ndarray]) -> None:
    w.comment("Rain (needs a CSP build with rain effects). Puddles on the roads only.")
    lists = {
        "PUDDLES_MATERIALS": _have(names, *ROADS),
        "SOAKING_MATERIALS": _have(names, *ROADS, ROAD_TAR, *WALKS, "concrete", "pavers"),
        "SMOOTH_MATERIALS": _have(names, "steel", "dm_signs", "dm_places_sign", "dm_pl_glass"),
        "ROUGH_MATERIALS": _have(names, "grass", "dirt", *STONE, "dm_trees", "dm_pl_artturf",
                                 "dm_pl_clay", "dm_pl_turf", "dm_fences", "dm_verge",
                                 "dm_rough") + _aerial(names),
        "LINES_MATERIALS": _have(names, "paint_white", "paint_yellow", "paint_green"),
    }  # fmt: skip
    if any(lists.values()):
        w.section("RAIN_FX", {k: v for k, v in lists.items() if v})
    for k, corners in enumerate(decks):
        w.section("TRACK_OCCLUDER_BOX_...", [("DESCRIPTION", f"under bridge deck {k}")]
                  + [(f"POINT_{i}", tuple(p)) for i, p in enumerate(corners)])  # fmt: skip


HOUR = 3600
# When windows are lit, over the day (seconds; the dusk condition switches them off by day).
SCHEDULES = {
    "home": ((0, 0), (5.75, 0), (5.76, 1), (23.25, 1), (23.5, 0), (24, 0)),
    "late": ((0, 1), (1.5, 1), (1.75, 0), (6.5, 0), (6.51, 1), (24, 1)),
    "shop": ((0, 0.12), (6.5, 0.12), (6.6, 1), (22, 1), (22.1, 0.12), (24, 0.12)),
    "allnight": ((0, 1), (24, 1)),
}


def _lut(points: Sequence[tuple[float, float]], scale: float = 1.0) -> str:
    return "(|" + "|".join(f"{number(a * scale)}={number(b)}" for a, b in points) + "|)"


def _night(w: Writer, lamps: dict[str, list[np.ndarray]], windows: dict[str, int],
           names: Names, files: set[str], high: bool, extent_km: float) -> dict:  # fmt: skip
    w.comment("Night. SUN is the sun's angle from straight up: 90 is the horizon.")
    w.section("CONDITION_...", {"NAME": "DM_DUSK", "INPUT": "SUN",
                                "LUT": "(|0=0|86=0|90=1|180=1|)"})  # fmt: skip
    colour = {"main": (1.0, 0.93, 0.82), "side": (1.0, 0.82, 0.6)}  # 4000 K and 3000 K LEDs
    fade = (350, 80) if high else (220, 50)
    n = 0
    for kind, spots in lamps.items():
        if not spots:
            continue
        for k in range(0, len(spots), LIGHTS_PER_SERIES):
            part = spots[k : k + LIGHTS_PER_SERIES]
            n += len(part)
            keys: list[tuple[str, object]] = [
                ("DESCRIPTION", f"street lights ({kind} road)"), ("ACTIVE", 1),
                *((f"POSITION_{i}", tuple(p)) for i, p in enumerate(part)),
                ("DIRECTION", (0, -1, 0)), ("SPOT", 130), ("SPOT_SHARPNESS", 0.2),
                ("RANGE", 24 if kind == "main" else 20), ("RANGE_GRADIENT_OFFSET", 0.2),
                ("COLOR", (*colour[kind], 26 if kind == "main" else 20)),
                ("SPECULAR_MULT", 1 if high else 0.5), ("DIFFUSE_CONCENTRATION", 0.88),
                ("CONDITION", "DM_DUSK"), ("FADE_AT", fade[0]), ("FADE_SMOOTH", fade[1]),
                ("SHADOWS", 0), ("LONG_SPECULAR", high),
            ]  # fmt: skip
            w.section("LIGHT_SERIES_...", keys)
        w.section("MATERIAL_ADJUSTMENT_...", {
            "MATERIALS": f"dm_gfx_lamp_{kind}", "CONDITION": "DM_DUSK", "KEY_0": "ksEmissive",
            "VALUE_0": (*colour[kind], 25), "VALUE_0_OFF": (0, 0, 0)})  # fmt: skip
        if high:
            w.section("Material_DistantEmissive", {
                "Meshes": f"gfx_lamp_{kind}_?", "DotMaxDistance": 1500})  # fmt: skip
    lit = [k for k in SCHEDULES if windows.get(k)]
    if lit:
        files.add("gfx_buildings_night.dds")
        _replace(w, [f"dm_gfx_win_{k}" for k in lit], "ksPerPixelMultiMap_emissive",
                 {**_WALL_PROPS, "emSkipDiffuseMap": 1, "emChannelsMode": 0},
                 {**_WALL_TEXTURES, "txEmissive": "gfx_buildings_night.dds"})  # fmt: skip
    models_lit = [k for k in ("home", "late") if windows.get(f"model_{k}")]
    if models_lit:  # detailed houses: the same glow, by their own atlas
        files.add("gfx_parts_night.dds")
        _replace(w, [f"dm_gfx_dwin_{k}" for k in models_lit], "ksPerPixelMultiMap_emissive",
                 {**_WALL_PROPS, "emSkipDiffuseMap": 1, "emChannelsMode": 0},
                 {"txNormal": (0.5, 0.5, 1.0), "txMaps": (0.6, 0.8, 0.4),
                  "txEmissive": "gfx_parts_night.dds"})  # fmt: skip
    for kind in [k for k in SCHEDULES if k in lit or k in models_lit]:
        name = f"DM_WIN_{kind.upper()}"
        w.section("CONDITION_...", {"NAME": f"{name}_T", "INPUT": "TIME",
                                    "LUT": _lut(SCHEDULES[kind], HOUR)})  # fmt: skip
        w.section("CONDITION_...", {"NAME": name, "INPUT": f"'{name}_T * DM_DUSK'"})
        level = 7 if kind == "shop" else 4
        w.section("MATERIAL_ADJUSTMENT_...", {
            "MATERIALS": [f"dm_gfx_win_{kind}"] * (kind in lit)
            + [f"dm_gfx_dwin_{kind}"] * (kind in models_lit),
            "CONDITION": name, "KEY_0": "ksEmissive",
            "VALUE_0": (1, 1, 1, level), "VALUE_0_OFF": (0, 0, 0)})  # fmt: skip
        if high and kind == "shop":
            w.section("EXTRA_FX_EMISSIVE_...", {"MATERIALS": f"dm_gfx_win_{kind}", "RANGE": 6})
    if n >= 20:  # a lit town has a faint sky glow
        w.section("LIGHT_POLLUTION", {
            "RELATIVE_POSITION": (0, 0, 0), "RADIUS_KM": max(0.5, extent_km),
            "DENSITY": min(0.3, 0.1 + n / 2000), "COLOR": (1.0, 0.88, 0.72)})  # fmt: skip
    return {"lights": n, "main_road": len(lamps["main"]), "side_roads": len(lamps["side"]),
            "fade_at_m": fade[0], "range_m": 24}  # fmt: skip


def _signal_sections(w: Writer, lenses: Sequence[_Lens], pedestrians: int) -> None:
    if lenses:
        w.comment(
            "Traffic signals. The clock counts seconds inside a cycle; each lens has its own\n"
            "table of when it is lit. Movements that cross never show green together."
        )
    glow = {"red": (1.0, 0.18, 0.12), "amber": (1.0, 0.62, 0.12), "green": (0.25, 1.0, 0.75)}
    clocks: set[str] = set()
    for lens in lenses:
        clock = f"DM_CLOCK_{lens.plan.cycle_s:.0f}_{lens.plan.offset_s:.0f}"
        if clock not in clocks:
            clocks.add(clock)
            w.section("CONDITION_...", {"NAME": clock,
                      "INPUT": f"'{cycle.clock_expression(lens.plan)}'"})  # fmt: skip
        name = lens.material.replace("dm_gfx_sig_", "DM_SIG_").upper()
        table = lens.plan.table(lens.movement, lens.colour)
        w.section("CONDITION_...", {"NAME": name, "INPUT": clock, "LUT": _lut(table)})
        w.section("MATERIAL_ADJUSTMENT_...", {
            "MATERIALS": lens.material, "CONDITION": name, "KEY_0": "ksEmissive",
            "VALUE_0": (*glow[lens.colour], 30), "VALUE_0_OFF": (0, 0, 0)})  # fmt: skip
    if pedestrians:
        _replace(w, ["dm_gfx_ped"], "", {"ksEmissive": (8, 8, 8)})


HEADER = """Made by Map Generator (graphics: {level}). UNTESTED in the game.
Looks wrong or runs slowly? Rename the "extension" folder: the plain track comes back.
Every section and key is explained at https://cup.acstuff.club/docs/csp"""


def apply_graphics(kn5: Kn5, options: GraphicsOptions, facts: TrackFacts) -> Graphics:
    """Adds the night and signal meshes to `kn5` and returns the `extension` files. Raises
    without touching `kn5` if anything fails, `GraphicsError` if the config has a mistake."""
    if not options.on:
        raise ValueError("graphics are off")
    high = options.high
    existing = {m.name for m in kn5.materials}
    extra = _Extra(kn5)
    windows = _windows(kn5, facts.houses, extra) if "dm_buildings" in existing else {}
    if "dm_parts" in existing:
        windows |= _model_windows(kn5, facts.houses, extra)
    lenses, signals = _signals(kn5, facts, extra)
    lamps = _lamps(kn5, facts, extra)
    pedestrians = _pedestrians(kn5, extra)
    if lenses or any(lamps.values()):
        extra.textures.append(
            Texture(LENS_TEXTURE, encode_dds(maps.lens_texture(), "BC1", True)))  # fmt: skip

    shown = [n for n in kn5.iter_nodes() if isinstance(n, Mesh)] + extra.meshes
    all_materials = [*kn5.materials, *extra.materials]
    names = Names(frozenset(all_materials[m.material_id].name for m in shown if m.is_renderable),
                  frozenset(m.name for m in shown))  # fmt: skip

    files: set[str] = set()
    extent = facts.centre[:, [0, 2]]
    extent_km = float(np.hypot(*(extent.max(axis=0) - extent.min(axis=0)))) / 2000
    w = Writer()
    w.comment(HEADER.format(level=options.level))
    if "dm_pl_water" in names.materials or (high and any(lamps.values())):
        w.include("common/materials_track.ini")
    grass = _grass(w, kn5, names, facts.houses, high)
    night = _night(w, lamps, windows, names, files, high, extent_km)
    _signal_sections(w, lenses, pedestrians)
    _rain(w, names, facts.decks)
    _surface(w, names, files, high)

    text = w.text()
    names = Names(names.materials, names.meshes, frozenset(files))
    problems = check(text, names)
    if problems:
        raise GraphicsError("; ".join(problems[:5]))
    data = {CONFIG: text.encode("utf-8")}
    data |= {name: maps.texture_file(name, high) for name in sorted(files)}

    have = {t.name for t in kn5.textures}
    kn5.textures.extend(t for t in extra.textures if t.name not in have)
    kn5.materials.extend(extra.materials)
    kn5.root.children.extend(extra.meshes)
    normal = sum(len(b) for n, b in data.items() if n.endswith("_nm.dds"))
    stats: dict[str, object] = {
        "level": options.level,
        "extension_mb": round(sum(map(len, data.values())) / 1e6, 2),
        "normal_maps_mb": round(normal / 1e6, 2),
        "texture_mb": round(sum(len(b) for n, b in data.items() if n.endswith(".dds")) / 1e6, 2),
        "kn5_added_meshes": len(extra.meshes),
        "kn5_added_vertices": sum(m.vertex_count for m in extra.meshes),
        "kn5_added_materials": len(extra.materials),
        "grass_meshes": grass,
        "lights": night,
        "windows": windows,
        "signals": {**signals, "lens_materials": len(lenses), "pedestrian_heads": pedestrians},
        "rain_shelters": len(facts.decks),
    }  # fmt: skip
    return Graphics(data, stats)


def summary(stats: dict) -> str:
    """One line for the build log."""
    if stats.get("error"):
        return f"graphics off: {stats['error']}"
    li, sg = stats["lights"], stats["signals"]
    win = sum(v for k, v in stats["windows"].items() if not k.startswith("lit_"))
    return (
        f"graphics {stats['level']} (untested in game): {li['lights']} lights, {win} lit windows, "
        f"{sg['heads']} changing signal heads at {sg['junctions']} junctions, "
        f"{stats['extension_mb']} MB of files ({stats['normal_maps_mb']} MB normal maps)"
    )
