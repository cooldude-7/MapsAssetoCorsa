"""Buildings that are not houses: sheds, detached garages, barns; flat roofs of shops and schools.

- `build_outbuilding` gives a shed, garage or barn walls in its material, a roof with overhangs
  and its door (a garage door, double shed doors, a barn's big cross-braced doors), or None
  when its outline is not close to a rectangle: it then stays plain.
- `flat_roof_kit` adds to a plain commercial, school or apartment building what its painted
  walls cannot show: a parapet with a metal coping, rooftop units, canopies over the entrances
  and, at the back of the bigger ones, loading doors with their bumpers.
"""

from __future__ import annotations

import math

import numpy as np
import shapely

from driftmaps.ac.model_textures import GARAGE_SIZES
from driftmaps.geometry.buildings import ROOF_FLAT, ROOF_GABLED, Building, _u01
from driftmaps.geometry.detail.footprint import main_axis
from driftmaps.geometry.detail.kit import Frame, Kit
from driftmaps.geometry.detail.roofs import RoofShape, rect_part

__all__ = ["build_outbuilding", "flat_roof_kit"]


def build_outbuilding(b: Building, seed: object) -> tuple[Kit, np.ndarray, np.ndarray] | None:
    """(faces, origin XZ, local x axis) of a shed, garage or barn; y = 0 is its ground."""
    if b.category not in ("shed", "garage", "barn"):
        return None
    flat = b.roof.shape == ROOF_FLAT
    if flat and (b.category != "shed" or b.area_m2 > 30.0):
        return None  # a garden shed too small for lidar to see its roof gets a low gable
    ax = main_axis(b.ring, b.roof.long_axis)
    if abs(float(ax @ b.roof.long_axis)) < 0.707:
        ax = np.array([-ax[1], ax[0]])
    sx = np.array([-ax[1], ax[0]])
    p = np.stack([b.ring @ ax, b.ring @ sx], axis=1)
    lo, hi = p.min(axis=0), p.max(axis=0)
    if b.area_m2 < 0.86 * float(np.prod(hi - lo)):
        return None
    mid = 0.5 * (lo + hi)
    origin = mid[0] * ax + mid[1] * sx
    # The true area, not the bounding box of a slightly skewed outline.
    k = math.sqrt(b.area_m2 / float(np.prod(hi - lo)))
    hx, hz = 0.5 * (hi - lo) * k
    base = b.base_y - b.ground_y
    barn = b.category == "barn"
    u = _u01(seed, b.id, "wall")
    if barn:
        wall = "barn_red" if u < 0.45 else "barn_grey" if u < 0.8 else "steel_white"
        roof = "metal_grey" if u < 0.6 else "metal_green"
    elif b.category == "shed" and b.area_m2 < 25:
        wall = ("shed_wood", "siding_cream", "siding_grey", "barn_grey")[int(u * 4)]
        roof = b.roof_style if b.roof_style.startswith("shingle") else "shingle_grey"
    else:
        wall = ("siding_white", "siding_cream", "siding_grey", "siding_tan")[int(u * 4)]
        roof = b.roof_style if b.roof_style.startswith("shingle") else "shingle_grey"
    eave = max(b.eave_h, 1.9)
    if b.category == "shed":  # a tree over a small shed can make it measure like a tower
        eave = min(eave, max(2.4, 2.2 * min(hx, hz)))
    pitch = 0.4 if flat else float(np.clip(b.roof.rise / hz, 0.18, 1.1))
    ends = "we" if flat or b.roof.shape == ROOF_GABLED else ""
    if flat:
        eave = max(1.9, eave - 0.4)
    if not ends:
        pitch = float(np.clip(b.roof.rise / min(hx, hz), 0.18, 1.1))
    over = 0.35 if barn else 0.2
    shape = RoofShape([rect_part(-hx, -hz, hx, hz, eave, pitch, ends, eave=over, rake=over)], 0.12)
    kit = Kit()
    trim = "white" if not barn or wall == "barn_red" else "slate"
    corners = [(-hx, hz), (hx, hz), (hx, -hz), (-hx, -hz)]
    best, face = -9.0, 0
    n = b.front_normal
    for i in range(4):
        f = Frame.along(corners[i], corners[(i + 1) % 4])
        ln = math.dist(corners[i], corners[(i + 1) % 4])
        out = f.out[0] * ax + f.out[1] * sx
        score = float(out @ n) if n is not None else 0.0
        score += 0.25 * (i % 2 == 1)  # doors like gable ends
        need = 3.0 if b.category == "garage" else 1.6
        if ln >= need and score > best:
            best, face = score, i
        tops = [(t0 * ln, y0, t1 * ln, y1) for t0, y0, t1, y1 in shape.profile(
            corners[i], corners[(i + 1) % 4])]  # fmt: skip
        poly = [(0.0, base), (ln, base), (ln, tops[-1][3] - 0.06)]
        poly += [(x0, y0 - 0.06) for x0, y0, _, _ in tops[::-1]]
        kit.wall(f, poly, 0.0, wall, 0.0, base)
        for x0, x1 in ((0.0, 0.1), (ln - 0.1, ln)):
            kit.box(f, x0, x1, base, eave - 0.1, 0.0, 0.02, trim, "f")
    shape.emit(kit, roof, trim, "soffit")
    f = Frame.along(corners[face], corners[(face + 1) % 4])
    ln = math.dist(corners[face], corners[(face + 1) % 4])
    c = 0.5 * ln
    if b.category == "garage" or (b.category == "shed" and b.area_m2 >= 25 and ln > 3.2):
        size = "double" if ln >= 5.7 and b.category == "garage" else "single"
        w, h = GARAGE_SIZES[size]
        h = min(h, eave - 0.25)
        kit.tile(f, c - w / 2, 0.02, c + w / 2, h, 0.02, f"garage:white:{size}")
        for x in (c - w / 2 - 0.1, c + w / 2):
            kit.box(f, x, x + 0.1, 0.0, h, 0.0, 0.04, trim, "frl")
        kit.box(f, c - w / 2 - 0.1, c + w / 2 + 0.1, h, h + 0.12, 0.0, 0.05, trim, "ftb")
        return kit, origin, ax
    w = min(5.0, 0.45 * ln) if barn else min(1.5, 0.7 * ln)
    h = min(4.2 if barn else 1.85, eave - 0.2)
    leaf = "barn_red" if wall == "barn_grey" else "white" if not barn else "brown"
    colour = {"barn_red": "burgundy"}.get(leaf, leaf)
    t = 0.16 if barn else 0.06
    for s0, s1 in ((c - w / 2, c - 0.01), (c + 0.01, c + w / 2)):  # two leaves, cross-braced
        kit.wall(f, [(s0, 0.05), (s1, 0.05), (s1, h), (s0, h)], 0.03, wall, 1.5, 0.05)
        for x0, x1, y0, y1 in ((s0, s0 + t, 0.05, h), (s1 - t, s1, 0.05, h),
                               (s0, s1, 0.05, 0.05 + t), (s0, s1, h - t, h)):  # fmt: skip
            kit.box(f, x0, x1, y0, y1, 0.03, 0.055, colour, "f")
        a = f.at
        kit.flat([a(s0 + t, 0.05 + t, 0.05), a(s0 + 2 * t, 0.05 + t, 0.05), a(s1 - t, h - t, 0.05),
                  a(s1 - 2 * t, h - t, 0.05)], colour)  # fmt: skip
    return kit, origin, ax


DOCK_USES = ("", "retail", "industrial")


def flat_roof_kit(b: Building, seed: object) -> Kit | None:
    """Additions to a plain flat-roofed building, in world XZ with y above its ground."""
    if b.roof.shape != ROOF_FLAT or b.area_m2 < 120.0:
        return None
    if b.category in ("house", "townhouse", "shed", "garage", "barn"):
        return None
    kit = Kit()
    ring = [(float(x), float(z)) for x, z in b.ring]
    poly = shapely.Polygon(ring)
    top = b.eave_h - b.parapet_m  # the roof
    cap = 0.10 if b.parapet_m > 0.2 else 0.45  # above the wall top
    n = len(ring)
    inner = poly.buffer(-0.3, join_style="mitre")
    if inner.is_empty or inner.geom_type != "Polygon" or len(inner.exterior.coords) - 1 != n:
        return None
    # The same corners, moved in: match each outline corner to the nearest inner one.
    q = np.asarray(inner.exterior.coords)[:-1]
    inn = [tuple(q[int(np.argmin(np.hypot(*(q - p).T)))]) for p in np.asarray(ring)]
    if len(set(inn)) != n:
        return None
    coping = "slate" if _u01(seed, b.id, "coping") < 0.5 else "aluminium"
    y0, y1 = b.eave_h - 0.12, b.eave_h + cap
    for i in range(n):
        j = (i + 1) % n
        a, c, d, e = ring[i], ring[j], inn[j], inn[i]
        f = Frame.along(a, c)
        ln = math.dist(a, c)
        kit.rect(f, 0.0, y0, ln, y1, 0.03, coping)
        kit.flat([f.at(0.0, y1, 0.0), f.at(0.0, y1, 0.03), f.at(ln, y1, 0.03), f.at(ln, y1, 0.0)],
                 coping)  # fmt: skip
        kit.flat([(a[0], y1, a[1]), (c[0], y1, c[1]), (d[0], y1, d[1]), (e[0], y1, e[1])], coping)
        kit.flat([(d[0], top, d[1]), (e[0], top, e[1]), (e[0], y1, e[1]), (d[0], y1, d[1])],
                 "membrane")  # fmt: skip
    # Rooftop units in rows along the building.
    room = poly.buffer(-3.2)
    for q in b.levels:  # Hook: geometry.roof_levels (higher parts stand on this roof)
        room = room.difference(q.polygon.buffer(1.5))
    shapely.prepare(room)
    units = 0 if b.use == "parking" else min(8, int(b.area_m2 / 260.0) + 1)
    ax = main_axis(b.ring, b.roof.long_axis)
    sx = np.array([-ax[1], ax[0]])
    c0 = np.array(poly.centroid.coords[0])
    placed = 0
    for i in range(units * 3):
        if placed >= units or room.is_empty:
            break
        u = (((i * 0.618) % 1.0) - 0.5) * 2 * b.roof.half_length
        v = (((i * 0.414 + 0.3) % 1.0) - 0.5) * 1.4 * b.roof.half_width
        p = c0 + u * ax + v * sx
        if not room.contains(shapely.Point(p)):
            continue
        f = Frame(float(p[0]), float(p[1]), (float(ax[0]), float(ax[1])),
                  (float(-ax[1]), float(ax[0])))  # fmt: skip
        w, d, h = 1.0 + 0.8 * _u01(seed, b.id, i, "w"), 0.8, 1.0 + 0.5 * _u01(seed, b.id, i, "h")
        kit.box(f, -w - 0.08, w + 0.08, top, top + 0.25, -d - 0.08, d + 0.08, "dark_metal", "frlk")
        kit.box(f, -w, w, top + 0.2, top + 0.2 + h, -d, d, "hvac", "tfrlk")
        kit.tile(f, -w * 0.8, top + 0.35, w * 0.1, top + 0.1 + h, d + 0.01, "louvre")
        kit.prism(f, 0.45 * w, 0.0, top + 0.2 + h, top + 0.38 + h, 0.42, 0.42, 10, "dark_metal")
        placed += 1
    # A canopy over each entrance the plain model painted.
    for door in b.doors:
        if door.style.startswith("garage"):
            continue
        f = Frame.along(tuple(door.a), tuple(door.b))
        w = float(np.hypot(*(door.b - door.a)))
        y = door.y0 - b.ground_y + door.height + 0.15
        if y + 0.3 < b.eave_h:
            kit.box(f, -0.6, w + 0.6, y, y + 0.28, 0.0, 1.5, coping, "tfrlb")
    big = b.category == "commercial" and b.area_m2 > 600.0 and not b.ground_style
    big &= b.use in DOCK_USES  # an office, a clinic or an apartment block has none
    if big and b.front_normal is not None:
        _dock(kit, b, ring)
    return kit


def _dock(kit: Kit, b: Building, ring) -> None:
    """Loading doors on the longest wall facing away from the street."""
    best, wall = 9.0, None
    for i in range(len(ring)):
        a, c = ring[i], ring[(i + 1) % len(ring)]
        if math.dist(a, c) < 9.0:
            continue
        f = Frame.along(a, c)
        side = f.out[0] * b.front_normal[0] + f.out[1] * b.front_normal[1]
        if side < -0.7 and side - 0.01 * math.dist(a, c) < best:
            best, wall = side - 0.01 * math.dist(a, c), (f, math.dist(a, c))
    if wall is None or b.eave_h < 4.6:
        return
    f, ln = wall
    n = min(3, int(ln // 6))
    for i in range(n):
        x = 2.5 + i * 3.7
        kit.tile(f, x, 1.2, x + 2.6, 4.0, 0.03, "dock_door")
        for s in (x - 0.15, x + 2.6):
            kit.box(f, s, s + 0.15, 1.0, 4.1, 0.0, 0.18, "iron", "frlt")
        kit.box(f, x - 0.15, x + 2.75, 4.0, 4.25, 0.0, 0.3, "iron", "frltb")
        for s in (x + 0.2, x + 2.1):
            kit.box(f, s, s + 0.3, 0.75, 1.15, 0.0, 0.12, "tire", "frltb")
    x = 2.5 + n * 3.7
    if x + 1.2 < ln:
        kit.tile(f, x, 0.02, x + 1.0, 2.12, 0.03, "steel_door")
