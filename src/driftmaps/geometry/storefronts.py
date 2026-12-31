"""What tells a store from a house: sign bands, rooftop units, fuel canopies.

`geometry.buildings.place_buildings` decides which footprints are stores (a shop inside, or
retail land around) and gives them a flat roof with a parapet and a storefront ground storey.
This module adds, from the same `Building`s:

- **Sign bands** (`store_signs`): one panel per shop above the storefront, where the shop's
  point lies along the front, with its name from the map data in plain lettering
  (`ac.storefront_textures`). A building with one shop gets one larger sign.
- **Rooftop units** (`rooftop_units`): grey boxes on every large flat roof, as many as its
  area asks for, placed by a hash of the building's id (the same on every build).
- **Canopies** (`plan_canopy`, `canopy_mesh`): an OSM `building=roof` (a fuel station's
  canopy) is a deck on columns over pump islands, never a walled box. Columns and islands
  never stand on a paved lane; they get collision boxes (`canopy_collision`).

`add_storefronts` puts signs and units into the KN5 scene (visual only: no digit prefix).
ASSUMED sizes throughout (Ontario plazas and fuel stations, checked against aerial photos).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import shapely

from driftmaps.ac.building_textures import (
    ATLAS_SIZE,
    ATLAS_U_M,
    STOREY_M,
    WINDOW_ZONE_M,
    WINDOWED,
    band_v,
)
from driftmaps.ac.storefront_textures import SIGN_ATLAS, sign_cells, sign_texture
from driftmaps.geometry.primitives import MeshData, box, compute_tangents, merge, split

if TYPE_CHECKING:
    from driftmaps.ac.scene import Scene
    from driftmaps.geometry.buildings import Building

__all__ = [
    "Canopy",
    "add_storefronts",
    "canopy_collision",
    "canopy_mesh",
    "front_units",
    "pilasters",
    "plan_canopy",
    "rooftop_units",
    "shop_name",
    "sign_names",
    "store_signs",
]

GROUND_STOREY_M = 3.3  # the storefront band (`geometry.buildings._GROUND_STOREY_M`)
SIGN_GAP_M = 0.15  # a sign band starts this far above the storefront
SIGN_OFF_M = 0.06  # and stands this far off the wall
SIGN_H_M = (0.5, 0.95)  # a unit's sign, by its width
BIG_SIGN_H_M = 1.6  # the one sign of a large single store
UNIT_M = 7.5  # a strip plaza's unit is about this wide
BIG_BOX_M2 = 2500.0  # a store this large without any mapped shop is one store
PILASTER_M = (0.5, 0.3)  # the pier between two units: wide, deep
PLAZA_WALL_M = 8.0  # a store's wall up to this tall is one storey and its parapet
UNIT_MIN_M2 = 150.0  # smaller flat roofs carry no unit
UNIT_PER_M2 = 140.0  # one rooftop unit per this much roof
UNIT_MAX = 40
_UNITS = ((2.8, 1.3, 1.8), (2.2, 1.1, 1.5), (3.6, 1.5, 2.2), (1.4, 0.9, 1.4))  # along, up, across
DECK_M = 0.9  # a canopy's fascia height
COLUMN_M = 0.4
ISLAND_GAP_M = 8.5  # between pump islands along the canopy
SIGN_LOD_M = 500.0
UNIT_LOD_M = 900.0
CELL_M = 250.0


def _u01(*keys: object) -> float:
    h = hashlib.blake2b("|".join(map(str, ("store", *keys))).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0**64


def _painted(mesh: MeshData, style: str, size: int, u0: float = 0.0, span_m: float = 2.0,
             rows: tuple[float, float] = (0.2, 0.8)) -> MeshData:  # fmt: skip
    """`mesh` (UV 0..1 per face) wearing a patch of the atlas band `style`."""
    v_top, v_bot = band_v(style, size)
    uv = mesh.uvs.copy()
    uv[:, 0] = (u0 + uv[:, 0] * span_m) / ATLAS_U_M
    uv[:, 1] = v_top + (v_bot - v_top) * (rows[0] + (rows[1] - rows[0]) * uv[:, 1])
    return MeshData(mesh.positions, mesh.normals, uv, mesh.tangents, mesh.indices)


def _heading(axis: np.ndarray) -> float:
    """Compass heading (deg, 0 = north = -Z) of an XZ direction."""
    return math.degrees(math.atan2(float(axis[0]), -float(axis[1])))


# --------------------------------------------------------------------------------------------
# Sign bands
# --------------------------------------------------------------------------------------------


def shop_name(tags: Mapping[str, str]) -> str:
    """What a shop's sign says: its name, else its brand; "" when the map has neither."""
    return " ".join(str(tags.get("name") or tags.get("brand") or "").split())[:40]


def _front_edges(b: Building) -> list[int]:
    """The ring edges of `b` that carry a storefront."""
    if b.ground_style != "storefront" or len(b.ring) < 3:
        return []
    ring = np.asarray(b.ring, np.float64)
    length = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    flagged = np.ones(len(ring), bool)
    if b.ground_edges is not None and len(b.ground_edges) == len(ring):
        flagged = np.asarray(b.ground_edges, bool)
    return [i for i in range(len(ring)) if flagged[i] and length[i] >= 3.0]


def front_units(b: Building) -> list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]]:
    """The units along a store's front: (ring edge, start XZ, direction, outward normal, width),
    at most about 9 m wide (one large store is several bays of glass)."""
    out = []
    ring = np.asarray(b.ring, np.float64)
    names = {}
    for edge in _units_of(b)[2].values():
        names[edge] = names.get(edge, 0) + 1
    for i in _front_edges(b):
        d = ring[(i + 1) % len(ring)] - ring[i]
        length = float(np.linalg.norm(d))
        n = max(names.get(i, 0), round(length / UNIT_M), math.ceil(length / 9.0 - 0.1), 1)
        along = d / length
        normal = np.array([-along[1], along[0]])
        out += [(i, ring[i] + along * length * k / n, along, normal, length / n)
                for k in range(n)]  # fmt: skip
    return out


def _units_of(b: Building) -> tuple[list, list, dict[str, int]]:
    """A store's front cut into units: (signs, pilasters, name -> edge). A sign is
    (name, centre XZ on the wall, outward normal XZ, width, height, bottom y); a pilaster
    (XZ on the wall, normal).
    Every front wall is cut into equal units, at least one per shop on it and about one per
    `UNIT_M`; each shop's sign hangs over the unit nearest its point on the map. A building
    with one shop is one unit with one larger sign."""
    edges = _front_edges(b)
    if not edges:
        return [], [], {}
    ring = np.asarray(b.ring, np.float64)
    d = np.roll(ring, -1, axis=0) - ring
    length = np.linalg.norm(d, axis=1)
    seen: dict[str, tuple[int, float]] = {}
    for p, tags in b.shops:
        name = shop_name(tags)
        if not name or name in seen:
            continue
        p = np.asarray(p, np.float64)
        best = None
        for i in edges:
            t = float(np.clip((p - ring[i]) @ d[i] / length[i] ** 2, 0.0, 1.0))
            gap = float(np.linalg.norm(ring[i] + t * d[i] - p))
            # A shop deep inside belongs to the front wall, not to the nearest side wall.
            gap -= 0.02 * length[i] + (3.0 if i == b.front_edge else 0.0)
            if best is None or gap < best[0]:
                best = (gap, i, t)
        seen[name] = (best[1], best[2])
    signs, pilasters = [], []
    room = b.eave_h - GROUND_STOREY_M - SIGN_GAP_M - 0.15
    single = len(seen) == 1 or (not seen and b.area_m2 >= BIG_BOX_M2)
    for i in edges:
        here = sorted((t, n) for n, (e, t) in seen.items() if e == i)
        units = 1 if single else max(len(here), round(length[i] / UNIT_M), 1)
        normal = np.array([-d[i][1], d[i][0]]) / length[i]
        along = d[i] / length[i]
        slot_m = length[i] / units
        if slot_m >= 3.5 and b.use == "retail" and b.eave_h < 6.5 and not b.row:
            pilasters += [(ring[i] + along * slot_m * k, normal) for k in range(1, units)]
        last = -1
        for k, (t, name) in enumerate(here):
            # The unit under the shop's point, in the order of the shops along the wall.
            slot = int(np.clip(math.floor(t * units), last + 1, units - (len(here) - k)))
            last = slot
            aspect = 4.0 if len(name) <= 9 else 8.0
            big = single and length[i] >= 25.0 and room >= BIG_SIGN_H_M
            h = BIG_SIGN_H_M if big else float(np.clip(slot_m * 0.8 / aspect, *SIGN_H_M))
            if room < SIGN_H_M[0]:  # a low wall: on the fascia of the storefront itself
                h, y0 = 0.5, b.ground_y + 2.42
            else:
                h = min(h, room)
                y0 = b.ground_y + GROUND_STOREY_M + SIGN_GAP_M
            w = min(h * aspect, slot_m * 0.86)
            if w < 1.2:
                continue
            signs.append((name, ring[i] + along * slot_m * (slot + 0.5), normal, w, w / aspect,
                          y0))  # fmt: skip
    return signs, pilasters, {n: e for n, (e, _) in seen.items()}


def _signs_of(b: Building) -> list[tuple[str, np.ndarray, np.ndarray, float, float, float]]:
    return _units_of(b)[0] if b.shops else []


def pilasters(b: Building, atlas_size: int = ATLAS_SIZE) -> MeshData | None:
    """The piers between a strip plaza's units, in the wall's own material, from the ground
    to the top of the parapet (of the shop floor, where there are floors above it)."""
    spots = _units_of(b)[1]
    if not spots:
        return None
    parts = []
    top = b.eave_y + 0.12
    if b.eave_h > PLAZA_WALL_M:  # floors over the shops: the piers stop below their windows
        top = b.ground_y + GROUND_STOREY_M
    tall = top - b.base_y
    u0 = WINDOW_ZONE_M + 1.0 if b.wall_style in WINDOWED else 0.6  # wall without windows
    n = max(1, round(tall / STOREY_M))  # storey by storey, so brick stays brick
    for xz, n2 in spots:
        c = xz + n2 * (0.5 * PILASTER_M[1] - 0.02)
        for k in range(n):
            m = box((c[0], b.base_y + tall * (k + 0.5) / n, c[1]),
                    (PILASTER_M[0], tall / n, PILASTER_M[1]), _heading(n2))  # fmt: skip
            parts.append(_painted(m, b.wall_style, atlas_size, u0=u0, span_m=0.5, rows=(0, 1)))
    return merge(parts)


def sign_names(buildings: Sequence[Building]) -> tuple[str, ...]:
    """The distinct names on the signs of `buildings`, in a stable order."""
    names = {s[0] for b in buildings for s in _signs_of(b)}
    return tuple(sorted(names))


def store_signs(buildings: Sequence[Building], names: Sequence[str]) -> MeshData | None:
    """The sign panels of `buildings` on the atlas of `names` (`ac.storefront_textures`)."""
    cells, width, height = sign_cells(names)
    pos, nrm, uvs, tan = [], [], [], []
    for b in buildings:
        for name, c, n2, w, h, y0 in _signs_of(b):
            if name not in cells:
                continue
            x, y, cw, ch = cells[name]
            right = np.array([n2[1], -n2[0]])  # the reader's right, facing the wall
            a, e = c - right * 0.5 * w + n2 * SIGN_OFF_M, c + right * 0.5 * w + n2 * SIGN_OFF_M
            pos += [[a[0], y0, a[1]], [e[0], y0, e[1]], [e[0], y0 + h, e[1]], [a[0], y0 + h, a[1]]]
            nrm += [[n2[0], 0.0, n2[1]]] * 4
            tan += [[right[0], 0.0, right[1]]] * 4
            u0, u1 = (x + 0.5) / width, (x + cw - 0.5) / width
            v0, v1 = (y + 0.5) / height, (y + ch - 0.5) / height
            uvs += [[u0, v1], [u1, v1], [u1, v0], [u0, v0]]
    if not pos:
        return None
    k = len(pos) // 4
    idx = (np.arange(k)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])[None, :]).reshape(-1)
    return MeshData(np.array(pos), np.array(nrm), np.array(uvs), np.array(tan), idx)


# --------------------------------------------------------------------------------------------
# Rooftop units
# --------------------------------------------------------------------------------------------


def _roof_y(b: Building, p: shapely.Point) -> float:
    """The flat roof's height under `p`: the building's, or that of the level standing there."""
    from driftmaps.geometry.buildings import _parapet

    for part in b.levels:
        if part.polygon.contains(p):
            return _roof_y(part, p)
    return b.eave_y - _parapet(b)


def rooftop_units(b: Building, atlas_size: int = ATLAS_SIZE) -> MeshData | None:
    """Rooftop units on a store's, plant's or office's flat roof; None for other buildings."""
    from driftmaps.geometry.buildings import ROOF_FLAT

    if not b.use or b.use == "parking" or b.roof.shape != ROOF_FLAT or b.canopy is not None:
        return None
    poly = b.polygon
    if poly.area < UNIT_MIN_M2:
        return None
    inner = poly.buffer(-3.0)
    if inner.is_empty:
        return None
    want = int(np.clip(round(poly.area / UNIT_PER_M2), 1, UNIT_MAX))
    r = b.roof
    head = _heading(r.long_axis)
    placed: list[np.ndarray] = []
    parts = []
    for k in range(want * 12):
        if len(placed) >= want:
            break
        a = (2.0 * _u01(b.id, k, "a") - 1.0) * r.half_length
        c = (2.0 * _u01(b.id, k, "c") - 1.0) * r.half_width
        # Units stand in rows across the roof, like the bays of the building below.
        a = round(a / 6.0) * 6.0
        xz = r.centre + r.long_axis * a + r.short_axis * c
        pt = shapely.Point(xz)
        if not inner.contains(pt) or any(np.linalg.norm(xz - q) < 5.0 for q in placed):
            continue
        placed.append(xz)
        la, up, ac = _UNITS[int(_u01(b.id, k, "size") * len(_UNITS)) % len(_UNITS)]
        y = _roof_y(b, pt)
        m = box((xz[0], y + 0.5 * up - 0.02, xz[1]), (ac, up, la), head)
        # Light sheet metal, so the units stand out from the dark roof they sit on.
        parts.append(_painted(m, "steel_white", atlas_size, u0=6.0 * _u01(b.id, k, "u"),
                              span_m=0.4, rows=(0.05, 0.3)))  # fmt: skip
    return merge(parts) if parts else None


# --------------------------------------------------------------------------------------------
# Canopies
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Canopy:
    """A roof on columns. `columns` (N, 3): the foot of each column; `islands`: (centre XYZ,
    heading deg, length) of each pump island; `pumps` (M, 3): the foot of each pump."""

    columns: np.ndarray
    islands: tuple[tuple[np.ndarray, float, float], ...]
    pumps: np.ndarray
    heading: float
    deck_m: float = DECK_M


def plan_canopy(
    b: Building, paved: shapely.Geometry | None = None,
    ground: Callable[[np.ndarray], np.ndarray] | None = None, pumps: bool = True,
) -> Canopy:  # fmt: skip
    """Where the columns and pump islands of the canopy `b` stand: islands across the canopy
    every `ISLAND_GAP_M` along it, two columns on each, none on a `paved` lane. Without
    `pumps` (a shelter, a covered walk: no fuel station at it) a thin deck on corner columns."""
    r = b.roof
    L, S = np.asarray(r.long_axis, float), np.asarray(r.short_axis, float)
    n = max(1, round(2.0 * r.half_length / ISLAND_GAP_M))
    step = 2.0 * r.half_length / n
    isl_len = float(np.clip(2.0 * r.half_width - 5.0, 0.0, 5.0))
    poly = b.polygon
    keep_out = paved.buffer(0.3) if paved is not None and not paved.is_empty else None
    cols, islands, pump_at = [], [], []
    head = _heading(S)
    for k in range(n if pumps else 0):
        c = r.centre + L * (-r.half_length + (k + 0.5) * step)
        if isl_len >= 2.5:
            foot = shapely.LineString([c - S * 0.5 * isl_len, c + S * 0.5 * isl_len]).buffer(0.7)
            spots = [c - S * (0.5 * isl_len - 0.5), c + S * (0.5 * isl_len - 0.5)]
        else:
            foot = shapely.Point(c).buffer(0.5)
            spots = [c]
        if not poly.contains(shapely.Point(c)) or (keep_out is not None
                                                   and foot.intersects(keep_out)):  # fmt: skip
            continue
        cols += spots
        if isl_len >= 2.5:
            islands.append((c, head, isl_len))
            pump_at.append(c)
    if not cols:  # no room for islands: the corners carry the deck, where no lane runs
        for sa in (-1.0, 1.0):
            for sc in (-1.0, 1.0):
                inset = 1.0 if pumps else 0.4
                c = r.centre + L * sa * (r.half_length - inset) + S * sc * (r.half_width - inset)
                pt = shapely.Point(c)
                if poly.buffer(0.1).contains(pt) and not (keep_out is not None
                                                          and pt.buffer(0.4).intersects(keep_out)):
                    cols.append(c)

    def feet(pts: list) -> np.ndarray:
        if not pts:
            return np.zeros((0, 3))
        xz = np.asarray(pts, np.float64)
        y = np.full(len(xz), b.ground_y)
        if ground is not None:
            g = np.asarray(ground(xz), np.float64).reshape(-1)
            y = np.where(np.isfinite(g), g, y)
        return np.stack([xz[:, 0], y, xz[:, 1]], axis=1)

    isl = feet([c for c, _, _ in islands])
    return Canopy(feet(cols), tuple((isl[i], h, ln) for i, (_, h, ln) in enumerate(islands)),
                  feet(pump_at), head, DECK_M if pumps else 0.35)  # fmt: skip


def canopy_mesh(b: Building, atlas_size: int = ATLAS_SIZE) -> MeshData:
    """The canopy `b`: its deck (the outline, `DECK_M` thick, white fascia), columns, pump
    islands and pumps, on the buildings atlas."""
    from driftmaps.geometry.buildings import _planar_piece, _triangles

    cn: Canopy = b.canopy  # type: ignore[assignment]
    top, bot = b.eave_y, b.eave_y - cn.deck_m
    ring = np.asarray(b.ring, np.float64)
    parts: list[MeshData] = []
    tris = _triangles(shapely.Polygon(ring))
    if len(tris):
        u = tris[..., 0] / ATLAS_U_M
        for y, style, up in ((top, "metal_grey", True), (bot, "steel_white", False)):
            v0, v1 = band_v(style, atlas_size)
            v = v0 + (v1 - v0) * (0.3 + 0.4 * ((tris[..., 1] / STOREY_M) % 1.0))
            nrm = np.array([0.0, 1.0 if up else -1.0, 0.0])
            parts.append(_planar_piece(tris, np.full(tris.shape[:2], y), nrm, u, v, up=up))
    v0, v1 = band_v("steel_white", atlas_size)
    pos, nrm, uvs = [], [], []
    run = 0.0
    for i in range(len(ring)):
        a, c = ring[i], ring[(i + 1) % len(ring)]
        d = c - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-6:
            continue
        out = np.array([-d[1], 0.0, d[0]]) / ln  # the ring is clockwise: left is outside
        # Wound counter-clockwise seen from outside (c -> a along the bottom).
        pos += [[c[0], bot, c[1]], [a[0], bot, a[1]], [a[0], top, a[1]], [c[0], top, c[1]]]
        nrm += [out] * 4
        ua, ub = run / ATLAS_U_M, (run + ln) / ATLAS_U_M
        vb = v0 + (v1 - v0) * cn.deck_m / STOREY_M
        uvs += [[ub, vb], [ua, vb], [ua, v0], [ub, v0]]
        run += ln
    if pos:
        k = len(pos) // 4
        idx = (np.arange(k)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])[None, :]).reshape(-1)
        parts.append(MeshData(np.array(pos), np.array(nrm), np.array(uvs),
                              np.tile([1.0, 0.0, 0.0], (4 * k, 1)), idx))  # fmt: skip
    for f in cn.columns:
        h = bot - (f[1] - 0.3)
        m = box((f[0], f[1] - 0.3 + 0.5 * h, f[2]), (COLUMN_M, h, COLUMN_M), cn.heading)
        parts.append(_painted(m, "steel_white", atlas_size, span_m=0.3))
    for c, head, ln in cn.islands:
        m = box((c[0], c[1] - 0.2, c[2]), (1.2, 0.76, ln + 1.4), head)  # 0.18 m above ground
        parts.append(_painted(m, "metal_grey", atlas_size, span_m=0.2))
    for f in cn.pumps:
        body = box((f[0], f[1] + 0.18 + 0.75, f[2]), (0.55, 1.5, 1.1), cn.heading)
        cap = box((f[0], f[1] + 0.18 + 1.5 + 0.3, f[2]), (0.62, 0.6, 1.2), cn.heading)
        parts.append(_painted(body, "metal_charcoal", atlas_size, span_m=0.3))
        parts.append(_painted(cap, "steel_white", atlas_size, span_m=0.3))
    parts = [p for p in parts if p.vertex_count]
    return compute_tangents(merge(parts)) if parts else merge([])


def canopy_collision(b: Building) -> MeshData | None:
    """Boxes around the columns and pumps of the canopy `b` (for hidden `1WALL_` meshes)."""
    cn: Canopy = b.canopy  # type: ignore[assignment]
    tall = max(1.0, b.eave_y - cn.deck_m - b.ground_y)
    parts = [box((f[0], f[1] + 0.5 * tall - 0.3, f[2]), (COLUMN_M + 0.1, tall, COLUMN_M + 0.1),
                 cn.heading) for f in cn.columns]  # fmt: skip
    parts += [box((f[0], f[1] + 1.0, f[2]), (0.7, 2.4, 1.3), cn.heading) for f in cn.pumps]
    return merge(parts) if parts else None


# --------------------------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------------------------


def add_storefronts(scene: Scene, buildings: Sequence[Building], *,
                    building_material: str = "dm_buildings") -> dict[str, int]:  # fmt: skip
    """Add the sign bands (`storesigns_<nnn>`, their own atlas and material) and rooftop units
    (`rooftops_<nnn>`, the buildings' material) of `buildings` to `scene`, batched per 250 m
    cell. Returns counts (signs, units, vertices)."""
    from driftmaps.ac.scene import ks_per_pixel

    out = {"signs": 0, "units": 0, "vertices": 0}
    cells: dict[tuple[int, int], list[Building]] = {}
    for b in buildings:
        cells.setdefault(tuple(int(v) for v in np.floor(b.centroid / CELL_M)), []).append(b)
    names = sign_names(buildings)
    sign_mat = None
    bld_mat = next((i for i, m in enumerate(scene.materials) if m.name == building_material), None)
    for ci, key in enumerate(sorted(cells)):
        members = sorted(cells[key], key=lambda b: b.id)
        signs = store_signs(members, names) if names else None
        if signs is not None:
            if sign_mat is None:
                scene.textures.setdefault(SIGN_ATLAS, sign_texture(names))
                scene.materials.append(ks_per_pixel("dm_storesigns", SIGN_ATLAS, bright=True))
                sign_mat = len(scene.materials) - 1
            for p, piece in enumerate(split(signs)):
                scene.mesh(piece, f"storesigns_{ci:03d}" + (f"_{p}" if p else ""), sign_mat,
                           lod_out=SIGN_LOD_M, cast_shadows=False)  # fmt: skip
            out["signs"] += signs.vertex_count // 4
            out["vertices"] += signs.vertex_count
        if bld_mat is None:
            continue
        units = [u for b in members if (u := rooftop_units(b)) is not None]
        units += [u for b in members if (u := pilasters(b)) is not None]
        if units:
            data = compute_tangents(merge(units))
            for p, piece in enumerate(split(data)):
                scene.mesh(piece, f"rooftops_{ci:03d}" + (f"_{p}" if p else ""), bld_mat,
                           lod_out=UNIT_LOD_M, cast_shadows=True)  # fmt: skip
            out["units"] += data.vertex_count // 24
            out["vertices"] += data.vertex_count
    return out
