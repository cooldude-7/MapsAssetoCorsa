"""Detailed Ontario houses on real footprints.

`plan_house` decides everything about one house from its `geometry.buildings.Building` (real
outline, measured eave, ridge and roof type) and its surroundings; `build_house` turns the plan
into faces at one of two levels of detail. All coordinates are in the house's own frame: x and
z along its walls, y = 0 at the median ground under it.

**What is kept from the measurements**: the outline (squared up by at most 0.6 m), the ridge
height, the roof type and ridge direction, the roof colour. The eave is kept too, except where
a single fitted roof cannot be right (`_heights`): a town house whose measured ridge is that of
two storeys never gets a 4 m eave.

**What is added by rule** (nobody has measured it):

- *Front*: the walls facing the street `buildings.place_buildings` picked. The garage takes the
  front wall that stands out most and is wide enough (a 16 ft double door from 5.7 m, else an
  8 ft single), or, when the aerial photo shows pavement in front of one end, that end. The
  front door goes beside the garage, usually in the wall set back from it, with a porch.
- *Windows*: by the width of wall left between the doors, larger on the ground floor in front,
  lined up from floor to floor; fewer on side walls the closer the neighbour stands.
- *Roof*: one ridge for the main body, a lower wing for every part of the outline that sticks
  out, gabled or hipped, and on many two-storey houses one more small gable in front.
- *Materials*: `street_styles` gives a street a common builder's palette and each house its own
  pick from it, never the same as the house beside it. Brick or stone in front; siding, brick
  or stucco elsewhere as that kind of house has it.

Long rows of townhouses are cut into units about 6.5 m wide, mirrored in pairs. An outline that
`footprint.square_up` cannot follow, or a flat roof, gives None: the building stays plain.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from driftmaps.ac.model_textures import BAND_U_M, DOOR_SIZE, GARAGE_SIZES, WINDOW_SIZES
from driftmaps.geometry.buildings import (
    ROOF_FLAT,
    ROOF_GABLED,
    ROOF_HIPPED,
    Building,
    Door,
    _pick,
    _u01,
)
from driftmaps.geometry.detail.footprint import (
    Outline,
    Rect,
    main_axis,
    rectangles,
    square_up,
)
from driftmaps.geometry.detail.kit import P2, Frame, Kit, clip_y
from driftmaps.geometry.detail.roofs import Part, RoofShape, rect_part
from driftmaps.geometry.house_shapes import house_heights, house_storeys

__all__ = [
    "HouseKits",
    "HousePlan",
    "HouseStyle",
    "Surroundings",
    "build_house",
    "plan_house",
    "street_styles",
]

GroundFn = Callable[[np.ndarray], np.ndarray]

FLOOR_M = 0.45  # ground floor above the ground around the house
DEEP_FRONT_M = 9.0  # front-facing walls farther back than this behind the front are not "front"
ROW_FRONT_M = 13.0  # a "townhouse" narrower than this towards the street is one house
UNIT_M = 6.5
LONG_FRONT_M = 21.0  # a town "house" this wide is a row of attached houses of about ...
ROW_UNIT_M = 7.4
TOWER_W_M, TOWER_OUT_M = 3.0, 0.9  # a projecting entrance added to a flat front


@dataclass(frozen=True)
class HouseStyle:
    """One house's materials: wall bands, and swatch / tile names."""

    front: str = "brick_red"
    front_upper: str = "brick_red"
    side: str = "brick_red"
    side_upper: str = "brick_red"
    gable: str = "brick_red"
    trim: str = "white"  # posts, surrounds
    frame: str = "white"  # window frames: "white" or "black"
    fascia: str = "white"
    garage: str = "white"
    door: str = "black"
    sill: str = "precast"
    era: str = "brick90"
    tower: str = ""  # the ground floor of a projecting entrance (`_add_towers`), "" for none


@dataclass
class Surroundings:
    """What a house plan may ask about the world (all in AC XZ)."""

    ground: GroundFn
    # Metres of free space in front of a wall point along a direction, up to a limit.
    gap: Callable[[np.ndarray, np.ndarray], float] | None = None
    # True where a porch may stand (off roads, sidewalks, driveways and neighbours).
    clear: Callable[[shapely.Polygon], bool] | None = None
    # How paved the ground looks in the aerial photo between two points (0 lawn .. 1 asphalt).
    paved_look: Callable[[np.ndarray, np.ndarray], float] | None = None
    # Metres from a point along a direction to a street, inf where none or a building is first.
    street: Callable[[np.ndarray, np.ndarray], float] | None = None


@dataclass
class Edge:
    """One wall of the squared-up outline."""

    a: P2
    b: P2
    frame: Frame
    length: float
    facing: str  # "front", "rear", "side"
    depth: float = 0.0  # how far towards the street it stands
    lat: float = 0.0  # its start along the street (viewer's right positive)
    gap: float = 99.0
    openings: list[Opening] = field(default_factory=list)
    recessed: bool = False  # openings are set into the wall (front walls)


@dataclass
class Opening:
    """A window or door: a rectangle on its wall (metres from the wall's start)."""

    x0: float
    x1: float
    y0: float
    y1: float
    kind: str  # "window", "garage", "door"
    tile: str
    flip: bool = False
    belt: bool = False  # a stone belt runs just above: no lintel of its own


@dataclass
class Porch:
    edge: Edge
    x0: float  # along the edge
    x1: float
    depth: float
    top: float  # floor of the porch
    door_x: float
    roof: str = "hip"  # "hip", "gable", "none", "main" (part of the house's roof)
    piers: bool = False
    walled: tuple[bool, bool] = (False, False)  # left / right end against a house wall


@dataclass
class Bay:
    edge: Edge
    x: float
    width: float
    y0: float
    y1: float
    tile: str


@dataclass
class HousePlan:
    b: Building
    style: HouseStyle
    axis: np.ndarray
    origin: np.ndarray
    outline: Outline
    rects: list[Rect]
    eave: float
    rise: float
    floor: float
    storeys: int
    front: P2
    edges: list[Edge]
    roof: RoofShape
    base: float = 0.0
    porches: list[Porch] = field(default_factory=list)
    bays: list[Bay] = field(default_factory=list)
    chimneys: list[tuple[float, float, float, float, float, float]] = field(default_factory=list)
    vents: list[tuple[float, float]] = field(default_factory=list)
    notches: list[tuple[Edge, float, float]] = field(default_factory=list)
    lamps: list[tuple[Edge, float, float]] = field(default_factory=list)
    units: int = 1
    towers: list[tuple[float, float]] = field(default_factory=list)  # along the street
    rails: list[tuple[Edge, float, float, float]] = field(default_factory=list)  # balconies

    def world(self, p: P2) -> np.ndarray:
        ax = self.axis
        return self.origin + p[0] * ax + p[1] * np.array([-ax[1], ax[0]])

    def garages(self) -> list[tuple[Edge, Opening]]:
        return [(e, o) for e in self.edges for o in e.openings if o.kind == "garage"]


# --------------------------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------------------------

S = HouseStyle


def _brick(c: str, trim: str, frame: str, fascia: str, garage: str, door: str, era: str) -> S:
    return S(c, c, c, c, c, trim, frame, fascia, garage, door, "precast", era)


# A street's palette: houses one builder put up together. ASSUMED mixes, from what stands in
# Oakville and Burlington: 1990s-2000s brick all around, 2000s brick with a stone ground floor,
# 2010s light stone and stucco with dark trim, and older brick fronts with siding elsewhere.
PALETTES: dict[str, tuple[HouseStyle, ...]] = {
    # The 2000s-2010s subdivisions of north Oakville: tan brick all around, lighter stone on
    # the projecting entrance with its arch, a balcony rail above, weathered brown shingles.
    "estate": (
        S("brick_tan", "brick_tan", "brick_tan", "brick_tan", "brick_tan", "cream", "white",
          "taupe", "almond", "wood", "precast", "estate", "stone_light"),
        S("brick_buff", "brick_buff", "brick_buff", "brick_buff", "brick_buff", "cream",
          "white", "cream", "almond", "black", "precast", "estate", "stone_light"),
        S("stone_light", "brick_tan", "brick_tan", "brick_tan", "brick_tan", "cream", "white",
          "brown", "brown", "wood", "precast", "estate", "stone_light"),
        S("brick_tan", "brick_tan", "brick_tan", "brick_tan", "stucco", "white", "white",
          "white", "white", "black", "precast", "estate", "stone_light"),
        S("brick_buff", "brick_buff", "brick_buff", "brick_buff", "stucco", "cream", "white",
          "taupe", "brown", "burgundy", "precast", "estate", "stone"),
    ),
    "brick90": (
        _brick("brick_pale_red", "white", "white", "white", "white", "forest", "brick90"),
        _brick("brick_red", "cream", "white", "cream", "almond", "black", "brick90"),
        _brick("brick_brown", "cream", "white", "brown", "almond", "burgundy", "brick90"),
        _brick("brick_buff", "white", "white", "white", "white", "navy", "brick90"),
        _brick("brick_tan", "cream", "white", "brown", "brown", "forest", "brick90"),
        _brick("brick_grey", "white", "white", "white", "white", "black", "brick90"),
    ),
    "brick00": (
        S("stone_light", "brick_buff", "brick_buff", "brick_buff", "siding_cream", "cream",
          "white", "taupe", "almond", "black", "precast", "brick00"),
        S("stone", "brick_brown", "brick_brown", "brick_brown", "brick_brown", "cream",
          "white", "brown", "brown", "wood", "precast", "brick00"),
        _brick("brick_grey", "white", "white", "grey", "white", "burgundy", "brick00"),
        S("stone_light", "brick_grey", "brick_grey", "brick_grey", "siding_grey", "white",
          "white", "grey", "charcoal", "black", "precast", "brick00"),
        _brick("brick_pale_red", "cream", "white", "taupe", "almond", "forest", "brick00"),
        S("stone", "brick_red", "brick_red", "brick_red", "siding_tan", "taupe",
          "white", "taupe", "brown", "black", "precast", "brick00"),
    ),
    "modern": (
        S("stone_light", "stucco", "stucco", "stucco", "stucco", "black", "black", "black",
          "charcoal", "black", "precast", "modern"),
        S("brick_charcoal", "brick_charcoal", "brick_charcoal", "brick_charcoal", "board_white",
          "black", "black", "black", "charcoal", "wood", "precast", "modern"),
        S("stone_light", "brick_grey", "brick_grey", "brick_grey", "board_white", "white",
          "black", "black", "wood", "black", "precast", "modern"),
        S("brick_grey", "brick_grey", "brick_grey", "brick_grey", "siding_grey", "white",
          "black", "slate", "charcoal", "navy", "precast", "modern"),
    ),
    "older": (
        S("brick_red", "siding_white", "siding_white", "siding_white", "siding_white", "white",
          "white", "white", "white", "white", "precast", "older"),
        S("brick_brown", "siding_cream", "siding_cream", "siding_cream", "siding_cream", "cream",
          "white", "brown", "almond", "burgundy", "precast", "older"),
        S("brick_buff", "brick_buff", "siding_tan", "siding_tan", "siding_tan", "white",
          "white", "white", "white", "wood", "precast", "older"),
        S("brick_pale_red", "siding_grey", "siding_grey", "siding_grey", "siding_grey", "white",
          "white", "white", "white", "black", "precast", "older"),
        S("stone", "siding_blue", "siding_blue", "siding_blue", "siding_blue", "white",
          "white", "white", "white", "navy", "precast", "older"),
    ),
    "country": (
        S("siding_white", "siding_white", "siding_white", "siding_white", "siding_white",
          "white", "white", "white", "white", "forest", "white", "country"),
        _brick("brick_red", "white", "white", "white", "white", "forest", "country"),
        S("board_white", "board_white", "board_white", "board_white", "board_white", "white",
          "black", "black", "charcoal", "wood", "white", "country"),
        S("brick_brown", "siding_cream", "siding_cream", "siding_cream", "siding_cream", "cream",
          "white", "brown", "brown", "burgundy", "precast", "country"),
        S("stone", "siding_grey", "siding_grey", "siding_grey", "siding_grey", "white",
          "white", "white", "white", "black", "precast", "country"),
        _brick("brick_buff", "cream", "white", "brown", "almond", "burgundy", "country"),
    ),
}  # fmt: skip
_TOWN_ERAS = (("estate", 54), ("brick90", 17), ("brick00", 13), ("modern", 5), ("older", 11))
STREET_CELL_M = 140.0


PaletteFn = Callable[[Building], "str | HouseStyle | None"]


def street_styles(buildings: Sequence[Building], seed: object,
                  palette_of: PaletteFn | None = None) -> dict[str, HouseStyle]:  # fmt: skip
    """A style per house: a palette per neighbourhood (`STREET_CELL_M` cells), and from it a
    pick that differs from the nearest houses already done.

    `palette_of(building)` is the hook for a choice made elsewhere, such as one palette per
    street: the name of one of `PALETTES`, a finished `HouseStyle`, or None to choose here."""
    out: dict[str, HouseStyle] = {}
    done: list[tuple[np.ndarray, int, str]] = []
    houses = [b for b in buildings if b.category in ("house", "townhouse")]
    for b in sorted(houses, key=lambda q: (round(q.centroid[0] / 40), q.centroid[1], q.id)):
        c = b.centroid
        cell = (math.floor(c[0] / STREET_CELL_M), math.floor(c[1] / STREET_CELL_M))
        low = b.ridge_h < 6.6
        era = "country"
        if b.town:
            era = _pick(_TOWN_ERAS, _u01(seed, "era", *cell))
            if low and era in ("estate", "brick00", "modern"):
                era = "older" if _u01(seed, "low", *cell) < 0.7 else "brick90"
        chosen = palette_of(b) if palette_of is not None else None
        if isinstance(chosen, HouseStyle):
            out[b.id] = chosen
            continue
        era = chosen or era
        palette = PALETTES[era]
        near = sorted(
            (float(np.hypot(*(c - p))), k) for p, k, e in done if e == era
            and abs(p[0] - c[0]) < 32 and abs(p[1] - c[1]) < 32
        )[:3]  # fmt: skip
        used = {k for _, k in near}
        start = int(_u01(seed, b.id, "style") * len(palette))
        k = next((q % len(palette) for q in range(start, start + len(palette))
                  if q % len(palette) not in used), start)  # fmt: skip
        done.append((c, k, era))
        out[b.id] = palette[k]
    return out


# --------------------------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------------------------


def _local_front(b: Building, ax: np.ndarray, ring: list[P2]) -> P2:
    n = b.front_normal
    if n is None:
        return (0.0, 1.0)
    sx = np.array([-ax[1], ax[0]])
    x, z = float(n @ ax), float(n @ sx)
    if abs(x) > abs(z):
        return (math.copysign(1.0, x), 0.0)
    return (0.0, math.copysign(1.0, z))


def _row_front(b: Building, o: Outline, front: P2, world, sur: Surroundings) -> P2:
    """The front of a long building in town: attached houses face a street with their long
    side, also when the nearest road passes the end of the row."""
    xs, zs = [p[0] for p in o.ring], [p[1] for p in o.ring]
    w, d = max(xs) - min(xs), max(zs) - min(zs)
    if not b.town or sur.street is None or max(w, d) < LONG_FRONT_M or max(w, d) < 1.35 * min(w, d):
        return front
    cx, cz = 0.5 * (max(xs) + min(xs)), 0.5 * (max(zs) + min(zs))
    best, pick = math.inf, front
    for s in (1.0, -1.0):
        n = (0.0, s) if w > d else (s, 0.0)
        far = []
        for t in (-0.3, 0.0, 0.3):
            p = (cx + t * w, cz + 0.5 * s * d) if w > d else (cx + 0.5 * s * w, cz + t * d)
            far.append(sur.street(world(p), world((p[0] + n[0], p[1] + n[1])) - world(p)))
        m = sorted(far)[1] - (0.5 if n == front else 0.0)
        if m < best:
            best, pick = m, n
    return pick


def _side_letter(d: P2) -> str:
    return "e" if d[0] > 0.5 else "w" if d[0] < -0.5 else "s" if d[1] > 0 else "n"


_OPPOSITE = {"n": "s", "s": "n", "e": "w", "w": "e"}


def _cut_part(part: Part, cuts, pitch: float) -> Part:
    """The part with the outline's cut corners taken off it (as eaves of their own)."""
    pts, ks = list(part.pts), list(part.pitch)
    for nx, nz, c, corner in cuts:
        for i, p in enumerate(pts):
            if math.dist(p, corner) > 0.05:
                continue
            prev, nxt = pts[i - 1], pts[(i + 1) % len(pts)]

            def cross(q: P2, p: P2 = p, nx: float = nx, nz: float = nz, c: float = c) -> P2 | None:
                dp, dq = nx * p[0] + nz * p[1] - c, nx * q[0] + nz * q[1] - c
                if dp <= 1e-6 or dq >= -1e-6:
                    return None
                t = dp / (dp - dq)
                return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))

            a, b = cross(prev), cross(nxt)
            if a is not None and b is not None:
                pts[i : i + 1] = [a, b]
                ks[i:i] = [pitch]
            break
    if len(pts) == len(part.pts):
        return part
    return Part(pts, ks, part.z0, part.eave, part.rake, part.kind, wall=part.wall)


def _add_towers(b: Building, o: Outline, rects: list[Rect], front: P2, units: int, world,
                sur: Surroundings, seed: object) -> list[tuple[float, float]]:  # fmt: skip
    """The projecting entrance of each unit, as (from, to) along the street: a part of the
    footprint that already stands out beside the garage, or a shallow one added to a flat
    front (`TOWER_OUT_M`, less than a porch would take), where there is room."""
    right = (front[1], -front[0])

    def lat(p: P2) -> float:
        return p[0] * right[0] + p[1] * right[1]

    def dep(p: P2) -> float:
        return p[0] * front[0] + p[1] * front[1]

    def local(a: float, d: float) -> P2:
        return (a * right[0] + d * front[0], a * right[1] + d * front[1])

    lats = [lat(p) for p in o.ring]
    lo, hi = min(lats), max(lats)
    unit = (hi - lo) / units
    if unit < TOWER_W_M + 3.3:
        return []
    out: list[tuple[float, float]] = []
    for k in range(units):
        u0, u1 = lo + k * unit, lo + (k + 1) * unit
        n = len(o.ring)
        fronts = []  # (from, to, depth, index of the edge)
        for i in range(n):
            a, c = o.ring[i], o.ring[(i + 1) % n]
            if abs(dep(a) - dep(c)) < 1e-6 and lat(c) > lat(a) + 0.3:  # clockwise: to the right
                x0, x1 = max(u0, lat(a)), min(u1, lat(c))
                if x1 - x0 > 0.6:
                    fronts.append((x0, x1, dep(a), i))
        if not fronts:
            continue
        far = max(q[2] for q in fronts)
        near = [q for q in fronts if q[2] > far - 5.0]
        there = [q for q in near if 2.3 <= q[1] - q[0] <= 4.4 and any(
            q[2] >= r[2] + 0.5 and r[1] - r[0] >= 3.2 for r in near)]  # fmt: skip
        if there:
            q = max(there, key=lambda v: (v[2], -v[0]))
            out.append((q[0], q[1]))
            continue
        q = max(near, key=lambda v: (round(v[1] - v[0], 3), v[2]))
        if q[1] - q[0] < TOWER_W_M + 3.3 or q[2] < far - 0.6:
            continue
        w = min(3.4, max(TOWER_W_M, 0.38 * (q[1] - q[0])))
        flip = (k % 2 == 1) if units > 1 else _u01(seed, b.id, "gside") < 0.5
        x0 = q[1] - 0.35 - w if flip else q[0] + 0.35
        a, c, d1, d2 = x0, x0 + w, q[2], q[2] + TOWER_OUT_M
        poly = shapely.Polygon([world(local(*v)) for v in
                                ((a, d1 + 0.02), (c, d1 + 0.02), (c, d2 + 1.0), (a, d2 + 1.0))])
        if sur.clear is not None and not sur.clear(poly):
            continue
        i = q[3]
        o.ring[i + 1 : i + 1] = [local(a, d1), local(a, d2), local(c, d2), local(c, d1)]
        p, r = local(a, d1 - 3.0), local(c, d2)
        rects.append(Rect(min(p[0], r[0]), min(p[1], r[1]), max(p[0], r[0]), max(p[1], r[1])))
        out.append((a, c))
    return out


def _roof_parts(b: Building, o: Outline, rects: list[Rect], eave: float, rise: float,
                ax: np.ndarray, front: P2, style: HouseStyle, seed: object,
                units: int, towers: Sequence[tuple[float, float]] = ()
                ) -> tuple[list[Part], float]:  # fmt: skip
    """The main roof and its wings. Returns the parts and the main pitch."""
    m = rects[0]
    ridge_x = abs(float(b.roof.long_axis @ ax)) >= 0.707
    gable = b.roof.shape == ROOF_GABLED
    if gable:
        half = 0.5 * (m.d if ridge_x else m.w)
        ends = "we" if ridge_x else "ns"
    else:
        half = 0.5 * min(m.w, m.d)
        ends = ""
    k = float(np.clip(rise / max(half, 0.5), 0.2, 1.0))
    main = rect_part(m.x0, m.z0, m.x1, m.z1, eave, k, ends, wall=style.gable)
    top = k * half
    parts = [main]
    f = _side_letter(front)
    street_gables = _u01(seed, b.id, "wing") < (0.9 if gable else 0.62)
    right = (front[1], -front[0])
    lats = [p[0] * right[0] + p[1] * right[1] for p in o.ring]
    # A gable as wide as the house looks like a barn on a hipped house.
    widest = (0.85 if gable else 0.62) * (max(lats) - min(lats)) if units == 1 else 9.0
    for r in rects[1:]:
        out = {"w": m.x0 - r.x0, "e": r.x1 - m.x1, "n": m.z0 - r.z0, "s": r.z1 - m.z1}
        sides = [c for c in "snew" if out[c] > 1e-6]
        if not sides:
            continue
        if len(sides) == 2 and _OPPOSITE[sides[0]] == sides[1]:
            pass  # it runs through the main body: a wing on either side
        else:
            sides = [max(sides, key=lambda c: (round(out[c], 4), c == f))]
        for d in sides:
            x0, z0, x1, z1 = r.x0, r.z0, r.x1, r.z1
            across = r.w if d in "ns" else r.d
            # The wing runs in to the main ridge, not out at the other side of the house.
            if d in "ns" and x0 >= m.x0 - 1e-6 and x1 <= m.x1 + 1e-6:
                mid = 0.5 * (m.z0 + m.z1)
                z0, z1 = (max(z0, mid), z1) if d == "s" else (z0, min(z1, mid))
            elif d in "we" and z0 >= m.z0 - 1e-6 and z1 <= m.z1 + 1e-6:
                mid = 0.5 * (m.x0 + m.x1)
                x0, x1 = (max(x0, mid), x1) if d == "e" else (x0, min(x1, mid))
            kw, g = k, ""
            a = (r.x0, r.x1) if d in "ns" else (r.z0, r.z1)
            a = a if (right[0] + right[1]) > 0 else (-a[1], -a[0])
            if d == f and any(a[0] > t0 - 0.3 and a[1] < t1 + 0.3 for t0, t1 in towers):
                # A steep little hip (or gable) of its own over the entrance.
                kw = min(1.05, max(0.2, (top - 0.02) / (0.5 * across)))
                g = d if _u01(seed, b.id, "towergable") < 0.25 else ""
                parts.append(rect_part(x0, z0, x1, z1, eave, kw, g, kind="wing",
                                       wall=style.gable))  # fmt: skip
                continue
            if (d == f and street_gables and across <= widest) or (
                    gable and d != f and out[d] > 1.5):  # fmt: skip
                g = d
                if d == f and across < 8.0:
                    kw = max(k, 0.62)
            kw = min(kw, max(0.2, (top - 0.02) / (0.5 * across)))
            if not g:
                kw = min(kw, k)
            parts.append(rect_part(x0, z0, x1, z1, eave, kw, g, kind="wing", wall=style.gable))
    if o.cuts:
        parts = [_cut_part(p, o.cuts, k) for p in parts]
    return parts, k


def _trim_overhangs(parts: list[Part], edges: Sequence[Edge]) -> list[Part]:
    """Short eaves where the next house stands close, so roofs never run into each other."""
    tight = [e for e in edges if e.gap < 1.1 and e.length >= 1.0]
    if not tight:
        return parts
    out = []
    for p in parts:
        over = list(p.over or ())
        for i, (nx, nz, c) in enumerate(p.lines):
            for e in tight:
                x, z = e.frame.out
                if nx * x + nz * z > 0.99 and abs(x * e.a[0] + z * e.a[1] - c) < 0.05:
                    over[i] = min(over[i], max(0.01, 0.5 * e.gap - 0.03))
        out.append(p if over == p.over else Part(p.pts, p.pitch, p.z0, p.eave, p.rake, p.kind,
                                                 over, p.wall))  # fmt: skip
    return out


def _edges(o: Outline, front: P2, plan_world, sur: Surroundings, ax: np.ndarray) -> list[Edge]:
    n = len(o.ring)
    right = (front[1], -front[0])  # viewer's right when looking at the front wall
    out = []
    for i in range(n):
        a, b = o.ring[i], o.ring[(i + 1) % n]
        f = Frame.along(a, b)
        dot = f.out[0] * front[0] + f.out[1] * front[1]
        facing = "front" if dot > 0.95 else "rear" if dot < -0.95 else "side"
        e = Edge(a, b, f, math.dist(a, b), facing)
        e.depth = a[0] * front[0] + a[1] * front[1]
        e.lat = a[0] * right[0] + a[1] * right[1]
        out.append(e)
    fronts = [e for e in out if e.facing == "front"]
    if fronts:
        far = max(e.depth for e in fronts)
        for e in fronts:
            if e.depth < far - DEEP_FRONT_M:
                e.facing = "rear"
    if sur.gap is not None:
        sx = np.array([-ax[1], ax[0]])
        for e in out:
            if e.length >= 1.0:
                m = e.frame.at(0.5 * e.length, 0.0, 0.05)
                nrm = e.frame.out[0] * ax + e.frame.out[1] * sx
                e.gap = sur.gap(plan_world((m[0], m[2])), nrm)
    return out


def plan_house(b: Building, style: HouseStyle, sur: Surroundings, seed: object = 0
               ) -> HousePlan | None:  # fmt: skip
    """The whole design of one house, or None when it has to stay plain."""
    if b.roof.shape == ROOF_FLAT or b.roof.shape not in (ROOF_GABLED, ROOF_HIPPED):
        return None
    if b.category not in ("house", "townhouse") or b.area_m2 < 35.0 or b.roof.rise < 0.6:
        return None
    ax = main_axis(b.ring, b.roof.long_axis)
    origin = np.asarray(b.centroid, np.float64)
    sx = np.array([-ax[1], ax[0]])
    rel = b.ring - origin
    ring = [(float(p @ ax), float(p @ sx)) for p in rel]
    o = square_up(ring)
    if o is None:
        return None
    rects = rectangles(o)
    if rects is None:
        return None
    front = _local_front(b, ax, ring)
    if b.drives is None or not b.drives.strips:
        front = _row_front(b, o, front, lambda p: origin + p[0] * ax + p[1] * sx, sur)
    eave, rise = house_heights(b)
    right = (front[1], -front[0])
    lats = [p[0] * right[0] + p[1] * right[1] for p in o.ring]
    width = max(lats) - min(lats)
    units = 1
    if b.category == "townhouse" and width >= ROW_FRONT_M:
        units = max(2, round(width / UNIT_M))
    elif b.town and width >= LONG_FRONT_M:  # no single house: a row mapped as one building
        units = max(3, round(width / ROW_UNIT_M))
    elif b.kind == "semidetached_house" and width >= 11.0:
        units = 2

    def world(p: P2) -> np.ndarray:
        return origin + p[0] * ax + p[1] * sx

    towers: list[tuple[float, float]] = []
    if style.tower and b.town and eave >= 4.6:
        towers = _add_towers(b, o, rects, front, units, world, sur, seed)
    edges = _edges(o, front, world, sur, ax)
    parts, pitch = _roof_parts(b, o, rects, eave, rise, ax, front, style, seed, units, towers)
    parts = _trim_overhangs(parts, edges)
    # The floor sits above the ground along the front, so the door never opens into a bank.
    fr = [e for e in edges if e.facing == "front"] or edges
    pts = np.array([world((q[0], q[2])) for e in fr for q in
                    (e.frame.at(0.3, 0, 0.8), e.frame.at(e.length - 0.3, 0, 0.8))])  # fmt: skip
    g = np.asarray(sur.ground(pts), np.float64) - b.ground_y
    g = g[np.isfinite(g)]
    floor = FLOOR_M if b.town else 0.55
    if g.size:
        floor = float(np.clip(max(floor, np.median(g) + 0.3, g.max() + 0.12), 0.2, eave - 2.35))
    storeys = house_storeys(eave, floor)
    plan = HousePlan(b, style, ax, origin, o, rects, eave, rise, floor, storeys, front, edges,
                     RoofShape(parts), b.base_y - b.ground_y, units=units, towers=towers)
    u0 = min(lats)
    for k in range(units):
        _plan_unit(plan, (u0 + k * width / units, u0 + (k + 1) * width / units), k, sur, seed)
    _roof_extras(plan, parts, pitch, seed)
    parts = _trim_overhangs(parts, edges)
    plan.roof = RoofShape(parts)
    _other_windows(plan, seed)
    _chimneys(plan, seed)
    _vents(plan, seed)
    return plan


def floor_y(plan: HousePlan, k: int) -> float:
    return plan.floor + k * (plan.eave - plan.floor) / plan.storeys


@dataclass
class _Span:
    """A stretch of front wall free for one unit, in metres along its wall."""

    e: Edge
    x0: float
    x1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0


def _plan_unit(plan: HousePlan, lat: tuple[float, float], k: int, sur: Surroundings,
               seed: object) -> None:  # fmt: skip
    """Garage, front door, porch and front windows of one house or one townhouse unit."""
    b, st = plan.b, plan.style
    key = (seed, b.id)  # the units of a row are alike
    spans: list[_Span] = []
    for e in plan.edges:
        if e.facing != "front":
            continue
        x0, x1 = max(0.0, lat[0] - e.lat), min(e.length, lat[1] - e.lat)
        if x1 - x0 > 0.6:
            spans.append(_Span(e, x0, x1))
            e.recessed = True
    if not spans:
        return
    far = max(s.e.depth for s in spans)
    width = lat[1] - lat[0]
    tower = next((s for s in spans for t0, t1 in plan.towers
                  if abs(s.e.lat - t0) < 0.35 and abs(s.e.lat + s.e.length - t1) < 0.35), None)
    mirrored = k % 2 == 1

    # -- the garage
    share = 0.94 if b.town else 0.6
    if b.area_m2 / plan.units < 70.0:
        share = 0.25
    if plan.units > 1:
        share = 0.92
    garage: tuple[_Span, float, float, str] | None = None
    spot, known = None, b.drives is not None
    if known:  # the photo shows where the driveway is, or that there is none
        r = (plan.front[1], -plan.front[0])
        axis = plan.world(r) - plan.world((0.0, 0.0))
        spot = b.drives.spot(plan.origin, axis, *lat)
        known = plan.units == 1 or not b.drives.strips  # the units of a row are alike
    if spot is not None or (not known and _u01(seed, b.id, "garage") < share):
        best = -1e9
        for s in spans:
            if s is tower:
                continue
            for size, need in (("double", 5.7), ("single", 3.1)):
                if s.w < need or (size == "double" and width < 8.6):
                    continue
                gw = GARAGE_SIZES[size][0]
                if s.w < gw + 1.9:
                    places = [0.5 * (s.x0 + s.x1)]
                else:
                    places = [s.x0 + 0.55 + gw / 2, s.x1 - 0.55 - gw / 2]
                if spot is not None and spot[1] < width - 1.5:
                    places = [float(np.clip(spot[0] - s.e.lat, s.x0 + 0.2 + gw / 2,
                                            s.x1 - 0.2 - gw / 2))]  # fmt: skip
                for n, c in enumerate(places):
                    score = 1.0 if size == "double" else 0.0
                    score += 0.35 * min(3.0, 3.0 + s.e.depth - far)
                    if len(places) == 2:
                        want = mirrored if plan.units > 1 else _u01(seed, b.id, "gside") < 0.5
                        score += 0.3 * ((n == 1) == want)
                    if spot is not None:
                        off = abs(s.e.lat + c - spot[0])
                        score += 3.0 * max(0.0, 1.0 - off / 3.0)
                        score -= 1.0 if size == "double" and spot[1] < 4.4 else 0.0
                    elif sur.paved_look is not None:
                        p0 = s.e.frame.at(c, 0.0, 1.0)
                        p1 = s.e.frame.at(c, 0.0, 6.5)
                        score += 2.5 * sur.paved_look(
                            plan.world((p0[0], p0[2])), plan.world((p1[0], p1[2])))  # fmt: skip
                    if score > best + 1e-9:
                        best, garage = score, (s, c, gw, size)
    free = list(spans)
    gate: Opening | None = None
    if garage is not None:
        s, c, gw, size = garage
        out = s.e.frame.at(c, 0.0, 0.8)
        gy = float(np.asarray(sur.ground(plan.world((out[0], out[2]))[None, :]))[0]) - b.ground_y
        gy = plan.floor - 0.25 if not math.isfinite(gy) else gy
        gy = float(np.clip(gy, plan.base + 0.2, plan.eave - 2.5)) + 0.05
        h = min(GARAGE_SIZES[size][1], plan.eave - gy - 0.3)
        gate = Opening(c - gw / 2, c + gw / 2, gy, gy + h, "garage", f"garage:{st.garage}:{size}")
        s.e.openings.append(gate)
        free.remove(s)
        free += [_Span(s.e, a, z) for a, z in ((s.x0, gate.x0 - 0.35), (gate.x1 + 0.35, s.x1))
                 if z - a > 0.9]  # fmt: skip
        if _u01(seed, b.id, "lamps") < 0.75:
            for x in (gate.x0 - 0.28, gate.x1 + 0.28):
                if s.x0 + 0.12 < x < s.x1 - 0.12:
                    plan.lamps.append((s.e, x, gate.y1 - 0.35))

    # -- the front door
    entry: tuple[_Span, float] | None = None
    glat = garage[0].e.lat + garage[1] if garage else 0.5 * (lat[0] + lat[1])
    if free:
        def rank(s: _Span) -> float:
            mid = s.e.lat + 0.5 * (s.x0 + s.x1)
            d = abs(mid - glat)
            return (3.0 if s.w >= 1.5 else -3.0) + min(s.w, 4.0) * 0.15 - 0.2 * d

        s = max(free, key=lambda q: (round(rank(q), 6), q.x0))
        if s.w >= 1.35:
            if s.w <= 3.6 or garage is None:
                x = 0.5 * (s.x0 + s.x1)
            else:  # beside the garage, windows on the far side
                left = s.e.lat + 0.5 * (s.x0 + s.x1) > glat
                x = s.x0 + 1.3 if left else s.x1 - 1.3
            entry = (s, x)
    fy = plan.floor
    windows_on = list(free)
    door_h = DOOR_SIZE[1]
    upper = list(spans)
    if tower is not None and plan.storeys > 1:
        _plan_tower(plan, tower, sur, key)
        windows_on = [s for s in windows_on if s is not tower]
        upper.remove(tower)
        entry = None
    if entry is not None:
        s, x = entry
        side = s.w >= 2.2 and _u01(*key, "sidelight") < 0.6
        w = DOOR_SIZE[0]
        top = min(fy + door_h, plan.eave - 0.25)
        s.e.openings.append(Opening(x - w / 2, x + w / 2, fy, top, "door", f"door:{st.door}"))
        half = w / 2
        if side:
            for sgn in (-1, 1):
                xs = sorted((x + sgn * w / 2, x + sgn * (w / 2 + 0.34)))
                s.e.openings.append(Opening(xs[0], xs[1], fy, top, "door", "sidelight"))
            half += 0.34
        windows_on.remove(s)
        made = len(plan.porches)
        _plan_porch(plan, s, x, half, gate if garage and garage[0].e is s.e else None, spans,
                    sur, key)  # fmt: skip
        lo, hi = x - half - 0.3, x + half + 0.3
        if len(plan.porches) == made:  # no room for a step: no door either
            s.e.openings = [o for o in s.e.openings if o.kind != "door" or not lo < o.x0 < hi]
            lo = hi = s.x0
        if len(plan.porches) > made and s.w > 3.6:  # no window half behind a porch post
            lo = min(lo, plan.porches[-1].x0 - 0.05)
            hi = max(hi, plan.porches[-1].x1 + 0.05)
        windows_on += [_Span(s.e, a, z) for a, z in ((s.x0, lo), (hi, s.x1)) if z - a > 1.0]

    # -- windows: ground floor beside the doors, then every floor above
    rich = _u01(*key, "rich")
    for s in windows_on:
        _front_windows(plan, s, 0, rich, key)
    for n in range(1, plan.storeys):
        for s in upper:
            _front_windows(plan, s, n, rich, key)
    # A bay window on some ground floors (never under a porch roof).
    if plan.units == 1 and b.town and _u01(*key, "bay") < 0.4:
        _plan_bay(plan, sur)


def _plan_tower(plan: HousePlan, s: _Span, sur: Surroundings, key) -> None:
    """The projecting entrance: an open arch with the door inside it, and a tall window behind
    an iron rail above."""
    e, st, fy = s.e, plan.style, plan.floor
    x = 0.5 * (s.x0 + s.x1)
    w = min(2.1, s.w - 0.9)
    first = floor_y(plan, 1)
    e.openings.append(Opening(x - w / 2, x + w / 2, fy - 0.02, min(fy + 2.55, first - 0.2),
                              "arch", f"door:{st.door}"))  # fmt: skip
    plan.porches.append(Porch(e, x - w / 2 - 0.15, x + w / 2 + 0.15, 0.4, fy - 0.03, x, "none"))
    for n in range(1, plan.storeys):
        y = floor_y(plan, n)
        room = (plan.eave - plan.floor) / plan.storeys
        head = y + min(2.25, room - 0.25)
        kind = "transom" if s.w > 2.9 and _u01(*key, "towerwin") < 0.6 else "pair"
        ww = min(1.9 if kind == "transom" else 1.5, s.w - 0.9)
        rail = n == 1 and _u01(*key, "rail") < 0.72
        hh = min(2.05 if rail else 1.75, head - y - 0.12)
        e.openings.append(Opening(x - ww / 2, x + ww / 2, head - hh, head, "window",
                                  f"win:{st.frame}:{kind}:0"))  # fmt: skip
        if rail:
            plan.rails.append((e, s.x0 + 0.2, s.x1 - 0.2, y))


def _front_windows(plan: HousePlan, s: _Span, n: int, rich: float, key) -> None:
    st = plan.style
    y = floor_y(plan, n)
    room = (plan.eave - plan.floor) / plan.storeys
    head = y + min(2.2, room - 0.30)
    x0, x1 = s.x0 + 0.35, s.x1 - 0.35
    w = x1 - x0
    big = "transom" if n == 0 and rich < 0.5 and head - 1.9 > y + 0.2 else "triple"
    if w >= 5.6:
        kinds = [big if n == 0 else "pair", "pair"]
    elif w >= 4.6:
        kinds = ["pair", "pair"] if rich > 0.35 else [big]
    elif w >= 2.5:
        kinds = [big] if rich < 0.6 else ["pair"]
    elif w >= 1.65:
        kinds = ["pair"] if rich < 0.55 else ["sash"]
    elif w >= 0.95:
        kinds = ["sash"]
    elif w >= 0.75 and n > 0:
        kinds = ["tall"]
    else:
        return
    step = w / len(kinds)
    var = int(_u01(*key, "blind", n) < 0.35)
    for i, kind in enumerate(kinds):
        ww, hh = WINDOW_SIZES[kind]
        if ww > step - 0.1:
            kind = "pair" if step >= 1.7 else "sash"
            ww, hh = WINDOW_SIZES[kind]
        hh = min(hh, head - y - 0.35)
        c = x0 + (i + 0.5) * step
        v = var if kind in ("slider", "sash", "pair", "triple") else 0
        belt = n == 0 and plan.storeys > 1 and st.front != st.front_upper
        s.e.openings.append(Opening(c - ww / 2, c + ww / 2, head - hh, head, "window",
                                    f"win:{st.frame}:{kind}:{v}", belt=belt))  # fmt: skip


def _plan_porch(plan: HousePlan, s: _Span, x: float, half: float, gate: Opening | None,
                spans: Sequence[_Span], sur: Surroundings, key) -> None:  # fmt: skip
    e = s.e
    # The walls beside this one that stand further out: the porch fits into the corner.
    left = right = 0.0
    for q in spans:
        if q.e is e:
            continue
        out = q.e.depth - e.depth
        if out > 0.5:
            if abs(q.e.lat + q.e.length - e.lat) < 0.1:
                left = out
            if abs(q.e.lat - (e.lat + e.length)) < 0.1:
                right = out
    notch = max(left, right)
    roomy = s.w <= 5.4 and notch >= 1.0
    lo = s.x0 if s.x0 > 1e-6 or not left else 0.0
    hi = s.x1
    if not roomy:
        lo, hi = max(lo, x - max(1.3, half + 0.4)), min(hi, x + max(1.3, half + 0.4))
    walled = (left > 1.0 and lo < 1e-6, right > 1.0 and hi > e.length - 1e-6)
    if gate is not None:  # beside the garage door on the same wall
        if gate.x1 < x:
            lo = max(lo, gate.x1 + 0.3)
        else:
            hi = min(hi, gate.x0 - 0.3)
    depth = min(notch, 2.4) if notch >= 1.2 else 1.5
    if plan.units > 2:
        depth = min(depth, 1.3)
    if _u01(*key, "porch") < 0.08 and notch < 1.0:
        depth = 1.0
    kind = "hip"
    if not (walled[0] or walled[1]) and _u01(*key, "portico") < 0.5:
        kind = "gable"
    if hi - lo < 1.4:
        return
    if plan.storeys == 1:
        kind = "main" if hi - lo >= 1.8 else "none"
    for d, roof in ((depth, kind), (1.2, kind), (1.0, "none")):
        if d > depth + 1e-6:
            continue
        ov = 0.0 if roof == "none" else 0.3
        steps = 0.9
        c = [e.frame.at(lo - (0 if walled[0] else ov), 0, 0.02), e.frame.at(
            hi + (0 if walled[1] else ov), 0, 0.02), e.frame.at(
            hi + (0 if walled[1] else ov), 0, d + ov), e.frame.at(
            lo - (0 if walled[0] else ov), 0, d + ov)]  # fmt: skip
        q = [e.frame.at(x + sx, 0, d + sz)
             for sx, sz in ((-0.8, 0), (0.8, 0), (0.8, steps), (-0.8, steps))]  # fmt: skip
        poly = shapely.union(shapely.Polygon([plan.world((p[0], p[2])) for p in c]),
                             shapely.Polygon([plan.world((p[0], p[2])) for p in q]))  # fmt: skip
        if sur.clear is None or sur.clear(poly):
            piers = plan.style.era in ("brick00", "modern", "older") and _u01(*key, "piers") < 0.6
            plan.porches.append(Porch(e, lo, hi, d, plan.floor - 0.06, x, roof, piers, walled))
            return


def _plan_bay(plan: HousePlan, sur: Surroundings) -> None:
    """Turn the widest ground-floor front window into a bay."""
    best = None
    for e in plan.edges:
        if e.facing != "front":
            continue
        for o in e.openings:
            if o.kind == "window" and o.y0 < plan.floor + 1.4 and o.x1 - o.x0 >= 1.75:
                near = [p for p in plan.porches if p.edge is e
                        and p.x0 - 0.7 < o.x1 + 0.4 and p.x1 + 0.7 > o.x0 - 0.4]  # fmt: skip
                if not near and o.x0 > 0.75 and o.x1 < e.length - 0.75:
                    if best is None or o.x1 - o.x0 > best[1].x1 - best[1].x0:
                        best = (e, o)
    if best is None:
        return
    e, o = best
    w = o.x1 - o.x0 + 0.5
    c = 0.5 * (o.x0 + o.x1)
    p = [e.frame.at(c - w / 2 - 0.3, 0, 0.02), e.frame.at(c + w / 2 + 0.3, 0, 0.02),
         e.frame.at(c + w / 2 + 0.3, 0, 1.0), e.frame.at(c - w / 2 - 0.3, 0, 1.0)]  # fmt: skip
    poly = shapely.Polygon([plan.world((q[0], q[2])) for q in p])
    if sur.clear is not None and not sur.clear(poly):
        return
    e.openings.remove(o)
    plan.bays.append(Bay(e, c, w, plan.floor + 0.45, max(o.y1, plan.floor + 2.1), o.tile))


def _roof_extras(plan: HousePlan, parts: list[Part], pitch: float, seed: object) -> None:
    """A small front gable over an eave wall; gabled porches of bungalows join the roof."""
    b, st, f = plan.b, plan.style, plan.front
    letter = _side_letter(f)
    main = parts[0]
    m = plan.rects[0]
    front_d = {"s": m.z1, "n": -m.z0, "e": m.x1, "w": -m.x0}[letter]
    top = main.top - plan.eave
    main_eave = main.pitch["senw".index(letter)] > 0 if len(main.pitch) == 4 else True
    gabled = [p for p in parts[1:] if p.kind == "wing" and 0.0 in p.pitch]

    def onto(lat0: float, lat1: float, out: float, k: float, kind: str, rake: float) -> Part:
        """A gable on the main front wall between two positions along the street."""
        run = 0.5 * (lat1 - lat0) * k / max(pitch, 0.05) + 0.4
        lim = m.d if letter in "ns" else m.w
        back = front_d - min(run, 0.5 * lim)
        x_or_z = sorted((lat0, lat1)) if letter in "sw" else sorted((-lat0, -lat1))
        if letter in "ns":
            z0, z1 = sorted((back, front_d + out)) if letter == "s" else sorted(
                (-back, -front_d - out))  # fmt: skip
            return rect_part(x_or_z[0], z0, x_or_z[1], z1, plan.eave, k, letter, kind=kind,
                             rake=rake, wall=st.gable)  # fmt: skip
        x0, x1 = sorted((back, front_d + out)) if letter == "e" else sorted(
            (-back, -front_d - out))  # fmt: skip
        return rect_part(x0, x_or_z[0], x1, x_or_z[1], plan.eave, k, letter, kind=kind,
                         rake=rake, wall=st.gable)  # fmt: skip

    on_main = [e for e in plan.edges if e.facing == "front" and abs(e.depth - front_d) < 0.05]
    taken: list[tuple[float, float]] = []
    for p in plan.porches:
        if p.roof == "main":
            if main_eave and abs(p.edge.depth - front_d) < 0.05 and top > 0.6:
                k = min(max(pitch, 0.5), (top - 0.15) / (0.5 * (p.x1 - p.x0)))
                parts.append(onto(p.edge.lat + p.x0, p.edge.lat + p.x1, p.depth, k, "porch", 0.25))
                plan.notches.append((p.edge, p.x0, p.x1))
                taken.append((p.edge.lat + p.x0, p.edge.lat + p.x1))
            else:
                p.roof = "none"
    if not main_eave or top < 1.1 or plan.storeys < 2:
        return
    want = {0: 0.75, 1: 0.45}.get(len(gabled), 0.0)
    n = 1 if plan.units == 1 else max(1, plan.units // 2)
    if _u01(seed, b.id, "frontgable") >= want and plan.units == 1:
        return
    for i in range(n):
        for e in on_main:
            span = (e.lat + 0.25, e.lat + e.length - 0.25)
            if plan.units > 1:
                w = (e.lat + e.length - e.lat) / n
                span = (e.lat + i * w + 0.25, e.lat + (i + 1) * w - 0.25)
            L = span[1] - span[0]
            if L < 2.6:
                continue
            wide = min(L, 2.9 + 1.6 * _u01(seed, b.id, "gw"))
            k = max(pitch, 0.7 + 0.25 * _u01(seed, b.id, "gk"))
            k = min(k, (top - 0.15) / (0.5 * wide))
            if k < 0.35:
                continue
            # Centred over the upper windows of that wall, where it has them.
            ups = [0.5 * (o.x0 + o.x1) + e.lat for o in e.openings
                   if o.kind == "window" and o.y0 > floor_y(plan, plan.storeys - 1)
                   and span[0] <= 0.5 * (o.x0 + o.x1) + e.lat <= span[1]]  # fmt: skip
            c = min(ups, key=lambda v: abs(v - 0.5 * sum(span))) if ups else 0.5 * sum(span)
            c = float(np.clip(c, span[0] + wide / 2, span[1] - wide / 2))
            if any(a < c + wide / 2 and z > c - wide / 2 for a, z in taken):
                continue
            pa, pb = (xz(e.frame, c + q * wide / 2 - e.lat) for q in (-1, 1))
            if any(max(q[1], q[3]) > plan.eave + 0.02 for q in RoofShape(parts).profile(pa, pb)):
                continue  # a gabled wing stands there already
            parts.append(onto(c - wide / 2, c + wide / 2, 0.0, k, "gable", 0.5))
            plan.notches.append((e, c - wide / 2 - e.lat, c + wide / 2 - e.lat))
            taken.append((c - wide / 2, c + wide / 2))
            break


def _other_windows(plan: HousePlan, seed: object) -> None:
    """Windows of the side and rear walls: flush, fewer where a neighbour is close."""
    b, st = plan.b, plan.style
    for i, e in enumerate(plan.edges):
        if e.facing == "front" and e.recessed:
            continue
        if e.length < 1.6 or e.gap < 0.8:
            continue
        for n in range(plan.storeys):
            y = floor_y(plan, n)
            room = (plan.eave - plan.floor) / plan.storeys
            head = y + min(2.2, room - 0.3)
            if e.facing == "rear":
                every = 3.1
                kinds = ("slider", "pair", "slider", "small")
            elif e.gap < 3.5:
                every = 7.0
                kinds = ("sash", "small", "slider")
            else:
                every = 4.2
                kinds = ("slider", "sash", "pair")
            count = int(e.length // every)
            if e.gap >= 3.5 and e.length > 2.2:
                count = max(1, count)
            elif count == 0:
                count = int(_u01(seed, b.id, i, n, "one") < 0.6 and e.length > 2.2)
            step = e.length / max(count, 1)
            for j in range(count):
                u = _u01(seed, b.id, i, n, j, "side")
                kind = kinds[int(u * len(kinds))]
                if e.facing == "rear" and n == 0 and j == count // 2 and e.length > 3.0:
                    kind = "patio"
                ww, hh = WINDOW_SIZES[kind]
                if ww > step - 0.5:
                    kind = "sash" if step > 1.5 else "small"
                    ww, hh = WINDOW_SIZES[kind]
                top = head if kind != "patio" else y + 2.12
                hh = min(hh, top - y - (0.0 if kind == "patio" else 0.4))
                c = (j + 0.5) * step
                v = int(u * 7 % 1 < 0.4) if kind in ("slider", "sash", "pair", "triple") else 0
                e.openings.append(Opening(c - ww / 2, c + ww / 2, top - hh, top, "window",
                                          f"win:{st.frame}:{kind}:{v}"))  # fmt: skip


def _chimneys(plan: HousePlan, seed: object) -> None:
    """(x, z, half x, half z, foot, top) per chimney: every chase in the outline, else a brick
    stack on the ridge of some older houses."""
    peak = max(p.top for p in plan.roof.parts)
    for u in plan.outline.bumps:
        f = Frame.along(u.a, u.b)
        w = math.dist(u.a, u.b)
        c = f.at(0.5 * w, 0.0, 0.5 * u.depth - 0.05)
        along_x = abs(f.right[0]) > 0.5
        hx, hz = (0.5 * w, 0.5 * u.depth + 0.05) if along_x else (0.5 * u.depth + 0.05, 0.5 * w)
        plan.chimneys.append((c[0], c[2], hx, hz, plan.base, max(peak, plan.eave + 1.2) + 0.5))
    if plan.chimneys or plan.units > 1:
        return
    share = {"older": 0.55, "country": 0.6, "brick90": 0.25}.get(plan.style.era, 0.1)
    if _u01(seed, plan.b.id, "chimney") >= share:
        return
    m = plan.rects[0]
    ridge_x = m.w >= m.d if plan.b.roof.shape == ROOF_HIPPED else abs(
        float(plan.b.roof.long_axis @ plan.axis)) >= 0.707  # fmt: skip
    t = 0.3 if _u01(seed, plan.b.id, "chside") < 0.5 else 0.7
    side = 0.5 - 0.12 * plan.front[1] if ridge_x else 0.5 - 0.12 * plan.front[0]
    x = m.x0 + (t if ridge_x else side) * m.w
    z = m.z0 + (side if ridge_x else t) * m.d
    h = plan.roof.height(x, z)
    if math.isfinite(h):
        plan.chimneys.append((x, z, 0.45, 0.3, h - 0.7, peak + 0.65))


def _vents(plan: HousePlan, seed: object) -> None:
    """Two or three roof vents and a plumbing stack, on the slope away from the street."""
    m = plan.rects[0]
    f = plan.front
    n = 3 if m.w * m.d > 110 else 2
    for i in range(n):
        t = (i + 1) / (n + 1) + 0.08 * (_u01(seed, plan.b.id, "vent", i) - 0.5)
        back = 0.34
        if abs(f[1]) > 0.5:
            x = m.x0 + t * m.w
            z = 0.5 * (m.z0 + m.z1) - f[1] * back * 0.5 * m.d
        else:
            z = m.z0 + t * m.d
            x = 0.5 * (m.x0 + m.x1) - f[0] * back * 0.5 * m.w
        plan.vents.append((x, z))


def garage_doors(plan: HousePlan) -> tuple[Door, ...]:
    """The plan's garage doors in the plain building's terms, for the driveways: `build`
    starts one at each. The style name only says garage; the size comes from a -> b."""
    out = []
    edge = plan.b.front_edge or 0
    for e, o in plan.garages():
        a, c = e.frame.at(o.x0, 0.0), e.frame.at(o.x1, 0.0)
        name = "garage2_white" if o.x1 - o.x0 > 3.5 else "garage1_white"
        out.append(Door(name, edge, plan.world((a[0], a[2])), plan.world((c[0], c[2])),
                        plan.b.ground_y + o.y0, o.y1 - o.y0))  # fmt: skip
    return tuple(out)


# --------------------------------------------------------------------------------------------
# Faces
# --------------------------------------------------------------------------------------------

Section = tuple[float, float, str]  # y from, y to, band (or "=" + swatch)
INSET_WINDOW_M = 0.09
INSET_DOOR_M = 0.14
INSET_GARAGE_M = 0.26
ARCH_DEEP_M = 1.5  # an open entrance behind its arch
ARCH_RISE_M = 0.55


def _fill(kit: Kit, f: Frame, tops: Sequence[tuple[float, float, float, float]], length: float,
          openings: Sequence[Opening], sections: Sequence[Section], drop: float,
          u0: float) -> None:  # fmt: skip
    """A wall with holes: `sections` stacked from the bottom, cut around `openings` and under
    the roof line `tops` (pieces x0, y0, x1, y1, lowered by `drop`)."""
    lo, hi = sections[0][0], sections[-1][1]
    ys = {lo, hi, *(s[0] for s in sections)}
    for o in openings:
        ys |= {o.y0, o.y1}
    levels = sorted(y for y in ys if lo - 1e-9 <= y <= hi + 1e-9)
    levels = [y for i, y in enumerate(levels) if i == 0 or y - levels[i - 1] > 1e-6]
    # Each material starts its texture where it begins, so a storey is one 3 m strip of it.
    starts: list[tuple[float, float]] = []
    for i, sec in enumerate(sections):
        same = i > 0 and sections[i - 1][2] == sec[2]
        starts.append((sec[0], starts[-1][1] if same else sec[0]))
    rows: list[tuple[float, float, str, tuple[tuple[float, float], ...]]] = []
    for ya, yb in zip(levels[:-1], levels[1:], strict=True):
        ym = 0.5 * (ya + yb)
        band = next(s[2] for s in sections if s[0] <= ym <= s[1])
        holes = sorted((o.x0, o.x1) for o in openings if o.y0 < ym < o.y1)
        runs, x = [], 0.0
        for a, c in holes:
            if a - x > 1e-4:
                runs.append((x, a))
            x = max(x, c)
        if length - x > 1e-4:
            runs.append((x, length))
        if rows and rows[-1][2] == band and rows[-1][3] == tuple(runs):
            rows[-1] = (rows[-1][0], yb, band, tuple(runs))
        else:
            rows.append((ya, yb, band, tuple(runs)))
    for ya, yb, band, runs in rows:
        for x0, x1 in runs:
            piece: list[tuple[float, float, float, float]] = []
            for a, y0, c, y1 in tops:
                s0, s1 = max(a, x0), min(c, x1)
                if s1 - s0 < 1e-6:
                    continue
                m = (y1 - y0) / max(c - a, 1e-9)
                t0, t1 = y0 + m * (s0 - a) - drop, y0 + m * (s1 - a) - drop
                if max(t0, t1) <= ya + 1e-6:
                    continue
                full = min(t0, t1) >= yb - 1e-6
                if full and piece and piece[-1][1] >= yb and piece[-1][3] >= yb and abs(
                        piece[-1][2] - s0) < 1e-6:  # fmt: skip
                    piece[-1] = (piece[-1][0], yb, s1, yb)
                else:
                    piece.append((s0, yb if full else t0, s1, yb if full else t1))
            for s0, t0, s1, t1 in piece:
                poly = [(s0, ya - 50), (s1, ya - 50), (s1, t1), (s0, t0)]
                poly = clip_y(clip_y(poly, ya, True), yb, False)
                if len(poly) < 3:
                    continue
                if band[0] == "=":
                    kit.flat([f.at(x, y) for x, y in poly], band[1:])
                else:
                    kit.wall(f, poly, 0.0, band, u0, max(v for v in starts if v[0] <= ya + 1e-9)[1])


def _surround(kit: Kit, f: Frame, o: Opening, inset: float, colour: str,
              beside: Sequence[Opening] = ()) -> None:  # fmt: skip
    """The three inner faces of an opening `inset` deep (left, right and top); none towards an
    opening right beside it (a door's sidelights)."""
    a = f.at
    if not any(abs(q.x1 - o.x0) < 1e-6 and q.kind == o.kind for q in beside):
        kit.flat([a(o.x0, o.y0, 0), a(o.x0, o.y0, -inset), a(o.x0, o.y1, -inset),
                  a(o.x0, o.y1, 0)], colour)  # fmt: skip
    if not any(abs(q.x0 - o.x1) < 1e-6 and q.kind == o.kind for q in beside):
        kit.flat([a(o.x1, o.y0, -inset), a(o.x1, o.y0, 0), a(o.x1, o.y1, 0),
                  a(o.x1, o.y1, -inset)], colour)  # fmt: skip
    kit.flat([a(o.x0, o.y1, -inset), a(o.x1, o.y1, -inset), a(o.x1, o.y1, 0), a(o.x0, o.y1, 0)],
             colour)  # fmt: skip


def arch_points(o: Opening, n: int = 6) -> list[P2]:
    """The curve of an arch opening from its left spring to its right one."""
    c, r = 0.5 * (o.x0 + o.x1), 0.5 * (o.x1 - o.x0)
    rise = min(ARCH_RISE_M, 0.8 * r)
    return [(c - r * math.cos(math.pi * i / n), o.y1 - rise + rise * math.sin(math.pi * i / n))
            for i in range(n + 1)]  # fmt: skip


def _arch(kit: Kit, f: Frame, o: Opening, st: HouseStyle) -> None:
    """An open arch in a masonry wall: the wall around the curve, a precast surround, and the
    space behind it with the front door in its back wall."""
    d = ARCH_DEEP_M
    a = f.at
    pts = arch_points(o)
    h = len(pts) // 2
    band = st.tower or st.front
    for corner, run in (((o.x0, o.y1), pts[: h + 1]), ((o.x1, o.y1), pts[h:])):
        for p, q in zip(run[:-1], run[1:], strict=True):
            if abs((p[0] - corner[0]) * (q[1] - corner[1]) - (q[0] - corner[0]) * (
                    p[1] - corner[1])) > 1e-6:  # fmt: skip
                kit.wall(f, [corner, p, q], 0.0, band, 0.0, o.y1 - 2.9)
    c = (0.5 * (o.x0 + o.x1), pts[0][1])
    ring = [(o.x0, o.y0), *pts, (o.x1, o.y0)]
    t = 0.14  # the surround, just proud of the wall
    wide = [(o.x0 - t, o.y0)] + [
        (c[0] + (p[0] - c[0]) * (1 + t / (0.5 * (o.x1 - o.x0))), c[1] + (p[1] - c[1]) * 1.3)
        for p in pts] + [(o.x1 + t, o.y0)]  # fmt: skip
    for i in range(len(ring) - 1):
        kit.flat([a(*ring[i], 0.03), a(*ring[i + 1], 0.03), a(*wide[i + 1], 0.03),
                  a(*wide[i], 0.03)], st.sill)  # fmt: skip
    # The space behind.
    left = Frame.along((a(o.x0, 0, 0.0)[0], a(o.x0, 0, 0.0)[2]),
                       (a(o.x0, 0, -d)[0], a(o.x0, 0, -d)[2]))  # fmt: skip
    back = Frame.along((a(o.x0, 0, -d)[0], a(o.x0, 0, -d)[2]),
                       (a(o.x1, 0, -d)[0], a(o.x1, 0, -d)[2]))  # fmt: skip
    rgt = Frame.along((a(o.x1, 0, -d)[0], a(o.x1, 0, -d)[2]),
                      (a(o.x1, 0, 0.0)[0], a(o.x1, 0, 0.0)[2]))  # fmt: skip
    w = o.x1 - o.x0
    for g, ln in ((left, d), (rgt, d), (back, w)):
        kit.wall(g, [(0, o.y0), (ln, o.y0), (ln, o.y1), (0, o.y1)], 0.0, st.front, 0.0, o.y0)
    kit.flat([a(o.x0, o.y0, 0), a(o.x1, o.y0, 0), a(o.x1, o.y0, -d), a(o.x0, o.y0, -d)], "concrete")
    kit.flat([a(o.x0, o.y1, -d), a(o.x1, o.y1, -d), a(o.x1, o.y1, 0), a(o.x0, o.y1, 0)], "soffit")
    dw = min(DOOR_SIZE[0], w - 0.2)
    top = min(o.y0 + DOOR_SIZE[1], o.y1 - 0.1)
    kit.tile(back, (w - dw) / 2, o.y0 + 0.02, (w + dw) / 2, top, 0.03, o.tile)
    if w - dw > 0.9:
        for s in (-1, 1):
            xs = sorted((w / 2 + s * dw / 2, w / 2 + s * (dw / 2 + 0.34)))
            kit.tile(back, xs[0], o.y0 + 0.02, xs[1], top, 0.03, "sidelight")


def _rail(kit: Kit, f: Frame, x0: float, x1: float, y: float) -> None:
    """A shallow balcony: a stone ledge and an iron railing."""
    d = 0.42
    kit.box(f, x0 - 0.06, x1 + 0.06, y - 0.16, y + 0.02, 0.0, d + 0.06, "precast", "tfbrl")
    for ya, yb in ((y + 0.10, y + 0.13), (y + 0.92, y + 0.96)):
        kit.box(f, x0, x1, ya, yb, d - 0.03, d, "iron", "tfk")
        for g, x in ((f.turned(1), x1), (f.turned(-1), x0)):
            q = [f.at(x, ya, 0.0), f.at(x, ya, d), f.at(x, yb, d), f.at(x, yb, 0.0)]
            kit.flat(q[::-1] if g.out[0] * f.right[0] + g.out[1] * f.right[1] > 0 else q, "iron")
    n = max(4, round((x1 - x0) / 0.2))
    for i in range(n + 1):
        x = x0 + (x1 - x0) * i / n
        r = 0.018 if 0 < i < n else 0.03
        kit.rect(f, x - r, y + 0.02, x + r, y + 0.92, d - 0.015, "iron")


def _flat_opening(kit: Kit, f: Frame, o: Opening) -> None:
    if o.kind == "arch":
        ring = [(o.x0, o.y0), (o.x1, o.y0), *arch_points(o, 4)[::-1]]
        kit.flat([f.at(x, y, 0.025) for x, y in ring], "dark_metal")
        c, w = 0.5 * (o.x0 + o.x1), 0.46
        kit.tile(f, c - w, o.y0 + 0.02, c + w, o.y0 + 2.1, 0.045, o.tile)
        return
    kit.tile(f, o.x0, o.y0, o.x1, o.y1, 0.025, o.tile, o.flip)


def _deep_opening(kit: Kit, f: Frame, o: Opening, st: HouseStyle,
                  beside: Sequence[Opening]) -> None:  # fmt: skip
    """A window or door set into the wall, with its sill, lintel or trim."""
    if o.kind == "arch":
        _arch(kit, f, o, st)
    elif o.kind == "window":
        kit.tile(f, o.x0, o.y0, o.x1, o.y1, -INSET_WINDOW_M, o.tile, o.flip)
        _surround(kit, f, o, INSET_WINDOW_M, st.frame)
        kit.box(f, o.x0 - 0.07, o.x1 + 0.07, o.y0 - 0.09, o.y0, -INSET_WINDOW_M, 0.05, st.sill,
                "tf" if o.y0 < 2.2 else "tfb")  # fmt: skip
        if not o.belt:
            kit.box(f, o.x0 - 0.1, o.x1 + 0.1, o.y1, o.y1 + 0.2, 0.0, 0.025, st.sill, "fb")
    elif o.kind == "door":
        kit.tile(f, o.x0, o.y0, o.x1, o.y1, -INSET_DOOR_M, o.tile, o.flip)
        _surround(kit, f, o, INSET_DOOR_M, st.trim, beside)
        kit.box(f, o.x0, o.x1, o.y0 - 0.1, o.y0 + 0.02, -INSET_DOOR_M, 0.06, "precast", "tf")
    else:
        kit.tile(f, o.x0, o.y0, o.x1, o.y1, -INSET_GARAGE_M, o.tile)
        _surround(kit, f, o, INSET_GARAGE_M, st.trim)
        w = 0.12
        for x0, x1 in ((o.x0 - w, o.x0), (o.x1, o.x1 + w)):
            kit.box(f, x0, x1, o.y0, o.y1, 0.0, 0.025, st.trim, "f")
        kit.box(f, o.x0 - w - 0.05, o.x1 + w + 0.05, o.y1, o.y1 + 0.2, 0.0, 0.04, st.sill, "fb")
        a = f.at  # the slab under the door
        kit.flat([a(o.x0, o.y0, 0.0), a(o.x1, o.y0, 0.0), a(o.x1, o.y0, -INSET_GARAGE_M),
                  a(o.x0, o.y0, -INSET_GARAGE_M)], "concrete")  # fmt: skip


def _on_tower(plan: HousePlan, e: Edge) -> bool:
    """Is this wall the front or a short side of a projecting entrance?"""
    f = plan.front
    right = (f[1], -f[0])
    ends = sorted(p[0] * right[0] + p[1] * right[1] for p in (e.a, e.b))
    for t0, t1 in plan.towers:
        if e.facing == "front" and abs(ends[0] - t0) < 0.35 and abs(ends[1] - t1) < 0.35:
            return True
        if e.facing == "side" and e.length < 4.5 and min(
                abs(ends[0] - t0), abs(ends[0] - t1)) < 0.35:  # fmt: skip
            return True
    return False


def _sections(plan: HousePlan, e: Edge, hi: float) -> list[Section]:
    st = plan.style
    front = e.facing == "front"
    lower, upper = (st.front, st.front_upper) if front else (st.side, st.side_upper)
    if st.tower and _on_tower(plan, e):
        lower = st.tower
    found = min(plan.floor - 0.12, 0.35)
    out: list[Section] = [(plan.base, found, "=parging"), (found, plan.eave, lower)]
    if upper != lower and plan.storeys > 1:
        y = floor_y(plan, 1) - 0.1
        out[-1] = (found, y, lower)
        out.append((y, plan.eave, upper))
    gable = st.gable
    if hi > plan.eave + 0.05:
        if out[-1][2] == gable:
            out[-1] = (out[-1][0], hi, gable)
        else:
            out.append((plan.eave, hi, gable))
    return out


@dataclass
class HouseKits:
    """A house's faces in three groups, so nothing is stored twice: up close `base` + `near`
    show, from about 150 m on `base` + `far`."""

    base: Kit = field(default_factory=Kit)  # roof, side walls, porch, chimney: always there
    near: Kit = field(default_factory=Kit)  # front walls with their openings set in, trim
    far: Kit = field(default_factory=Kit)  # the same front walls, windows flat on them
    under: Kit = field(default_factory=Kit)  # the soffits: with `near`, or always

    def level(self, lod: int) -> Kit:
        parts = (self.near, self.under) if lod == 0 else (self.far,)
        kit = Kit().add(self.base)
        for p in parts:
            kit.add(p)
        return kit


def build_house(plan: HousePlan) -> HouseKits:
    """The faces of a planned house."""
    out = HouseKits()
    base, near = out.base, out.near
    st, roof = plan.style, plan.roof
    drop = 0.5 * roof.thick
    u_seed = BAND_U_M * _u01(plan.b.id, "brick")
    for e in plan.edges:
        if e.length < 0.05:
            continue
        tops = [(t0 * e.length, y0, t1 * e.length, y1) for t0, y0, t1, y1 in roof.profile(e.a, e.b)]
        if not tops:
            continue
        sections = _sections(plan, e, max(max(t[1], t[3]) for t in tops))
        u0 = u_seed + e.lat
        if e.recessed and e.openings:
            _fill(near, e.frame, tops, e.length, e.openings, sections, drop, u0)
            _fill(out.far, e.frame, tops, e.length, (), sections, drop, u0)
            for o in e.openings:
                _deep_opening(near, e.frame, o, st, e.openings)
                _flat_opening(out.far, e.frame, o)
        else:
            _fill(base, e.frame, tops, e.length, (), sections, drop, u0)
            for o in e.openings:
                _flat_opening(base, e.frame, o)
        belt = st.front != st.front_upper or (st.tower and _on_tower(plan, e))
        if any(q[0] is e for q in plan.rails):
            belt = False
        if e.facing == "front" and belt and plan.storeys > 1:
            y = floor_y(plan, 1) - 0.1  # a stone belt where the material changes
            near.box(e.frame, 0.0, e.length, y - 0.07, y + 0.07, 0.0, 0.045, st.sill, "tfb")
    _step_walls(base, plan, drop, u_seed)
    _cut_notches(plan)
    roof.emit(base, roof_band(plan), st.fascia, "soffit", u_seed, st.fascia, near, plan.front,
              out.under)  # fmt: skip
    for p in plan.porches:
        _porch(out, plan, p)
    for y in plan.bays:
        _bay(out, plan, y)
    for c in plan.chimneys:
        _chimney(out, plan, c)
    for e, x, y in plan.lamps:
        near.box(e.frame, x - 0.06, x + 0.06, y, y + 0.26, 0.02, 0.15, "lamp", "frl")
        near.box(e.frame, x - 0.08, x + 0.08, y + 0.26, y + 0.31, 0.0, 0.18, "iron", "tfrl")
        near.box(e.frame, x - 0.08, x + 0.08, y - 0.04, y, 0.0, 0.17, "iron", "frlb")
    for x, z in plan.vents:
        h = roof.height(x, z)
        if math.isfinite(h):
            f = Frame(x, z, (1.0, 0.0), (0.0, 1.0))
            near.box(f, -0.17, 0.17, h - 0.15, h + 0.17, -0.17, 0.17, "dark_metal", "tfkrl")
    _downspouts(near, plan)
    for e, x0, x1, y in plan.rails:
        _rail(near, e.frame, x0, x1, y)
    return out


# The aerial photo gives a roof its colour, not its material: in a subdivision every house roof
# is asphalt shingles, so a metal style picked for its colour becomes the nearest shingle.
_AS_SHINGLE = {"metal_grey": "shingle_grey", "metal_charcoal": "shingle_charcoal",
               "metal_green": "shingle_grey", "metal_red": "shingle_brown",
               "metal_blue": "shingle_charcoal", "flat_membrane": "shingle_grey"}  # fmt: skip


def roof_band(plan: HousePlan) -> str:
    b = plan.b
    band = _AS_SHINGLE.get(b.roof_style, b.roof_style) if b.town else b.roof_style
    # From the air the weathered-wood shingles of these subdivisions are between the grey and
    # the brown the photo is matched to; from the street they are a light greyish brown.
    if plan.style.era == "estate" and band in ("shingle_grey", "shingle_brown"):
        return "shingle_wood"
    return band


def _cut_notches(plan: HousePlan) -> None:
    """Tell the roof where a front gable breaks the eave line below it."""
    out = []
    for e, x0, x1 in plan.notches:
        a, b = e.frame.at(x0, 0, 0.0), e.frame.at(x1, 0, 0.0)
        c, d = e.frame.at(x1, 0, 1.2), e.frame.at(x0, 0, 1.2)
        out.append([(a[0], a[2]), (b[0], b[2]), (c[0], c[2]), (d[0], d[2])])
    plan.roof.notches = out


def _step_walls(kit: Kit, plan: HousePlan, drop: float, u0: float) -> None:
    """Walls between a roof part and a lower one: gable ends that rise over another part's
    roof, dormer cheeks, and the face of a porch gable."""
    poly = plan.outline.polygon
    roof = plan.roof
    for i, p in enumerate(roof.parts):
        n = len(p.pts)
        for k in range(n):
            a, b = p.pts[k], p.pts[(k + 1) % n]
            f = Frame.along(a, b)
            ln = math.dist(a, b)
            m = f.at(0.5 * ln, 0, 0.02)
            if p.kind == "porch" and p.pitch[k] == 0 and not poly.buffer(0.01).contains(
                    shapely.Point(m[0], m[2])):  # fmt: skip
                top = p.height(*f_mid(f, ln))
                tri = [(0.0, p.z0 - roof.thick), (ln, p.z0 - roof.thick), (ln, p.z0 - drop),
                       (0.5 * ln, top - drop), (0.0, p.z0 - drop)]  # fmt: skip
                kit.wall(f, tri, 0.0, p.wall or plan.style.gable, u0)
                continue
            if p.kind == "porch":
                continue
            ts = roof._breaks(a, b, False)
            for t0, t1 in zip(ts[:-1], ts[1:], strict=True):
                x0, x1 = t0 * ln, t1 * ln
                q = f.at(0.5 * (x0 + x1), 0, 0.01)
                if not poly.contains(shapely.Point(q[0], q[2])):
                    continue
                own = [p.height(*xz(f, x)) for x in (x0, x1)]
                # Of several parts that end in this line only the highest has a wall.
                r, mid = f.at(0.5 * (x0 + x1), 0, -0.01), xz(f, 0.5 * (x0 + x1))
                if any(jj != i and o.inside(r[0], r[2]) and not o.inside(q[0], q[2])
                       and (o.height(*mid), -jj) > (p.height(*mid) + 1e-6 * (jj > i), -i)
                       for jj, o in enumerate(roof.parts) if o.kind != "porch"):  # fmt: skip
                    continue
                j, val = -1, -math.inf
                for jj, o in enumerate(roof.parts):
                    if jj != i and o.inside(q[0], q[2]):
                        h = o.height(q[0], q[2])
                        if h > val:
                            j, val = jj, h
                if j < 0:
                    continue
                low = [roof.parts[j].height(*xz(f, x)) for x in (x0, x1)]
                if min(own[0] - low[0], own[1] - low[1]) < -1e-6 or max(
                        own[0] - low[0], own[1] - low[1]) < 0.03:  # fmt: skip
                    continue
                quad = [(x0, low[0] - 0.05), (x1, low[1] - 0.05), (x1, own[1] - 0.02),
                        (x0, own[0] - 0.02)]  # fmt: skip
                kit.wall(f, quad, 0.0, p.wall or plan.style.gable, u0)


def xz(f: Frame, x: float) -> P2:
    q = f.at(x, 0.0, 0.0)
    return (q[0], q[2])


def f_mid(f: Frame, ln: float) -> P2:
    return xz(f, 0.5 * ln)


def _porch(out: HouseKits, plan: HousePlan, p: Porch) -> None:
    kit, near = out.base, out.near
    f, st = p.edge.frame, plan.style
    x0, x1, d = p.x0, p.x1, p.depth
    base = plan.base
    kit.box(f, x0, x1, base, p.top, 0.0, d, "concrete",
            "tf" + ("" if p.walled[1] else "r") + ("" if p.walled[0] else "l"))  # fmt: skip
    # Steps down to the ground in front of the door.
    gy = plan.floor - FLOOR_M
    rise = max(0.0, p.top - gy)
    n = max(1, math.ceil(rise / 0.19)) - 1
    for i in range(n):
        y = p.top - (i + 1) * rise / (n + 1)
        near.box(f, p.door_x - 0.75, p.door_x + 0.75, base, y, d + 0.3 * i, d + 0.3 * (i + 1),
                 "concrete", "tfrl")  # fmt: skip
    if p.roof == "none":
        return
    main = p.roof == "main"
    beam_top = plan.eave - 0.12 if main else min(p.top + 2.65, floor_y(plan, 1) + 0.15)
    beam_h = 0.24
    b0 = beam_top - beam_h
    # Posts at the free front corners (and between, on a wide porch).
    r = 0.09
    spots = [(x0 + 0.18, p.walled[0]), (x1 - 0.18, p.walled[1])]
    posts = [x for x, w in spots if not w]
    if x1 - x0 > 3.9 and posts:
        posts.append(0.5 * (x0 + x1) if abs(0.5 * (x0 + x1) - p.door_x) > 0.9 else (
            0.75 * x0 + 0.25 * x1))  # fmt: skip
    if not posts:  # between two walls: posts beside the steps
        posts = [x0 + 0.18, x1 - 0.18]
    for x in posts:
        y = p.top
        if p.piers:
            _pier(out, f, x, d - 0.22, y, y + 0.85, 0.2, plan.style.front)
            y += 0.9
        kit.box(f, x - r, x + r, y, b0, d - 0.22 - r, d - 0.22 + r, st.trim, "frl")
        for ya, yb, c in ((y, y + 0.14, "tfrl"), (b0 - 0.12, b0, "bfrl")):
            near.box(f, x - r - 0.035, x + r + 0.035, ya, yb, d - 0.22 - r - 0.035,
                     d - 0.22 + r + 0.035, st.trim, c)  # fmt: skip
    kit.box(f, x0, x1, b0, beam_top, d - 0.34, d - 0.1, st.trim, "fb"
            + ("" if p.walled[1] else "r") + ("" if p.walled[0] else "l"))  # fmt: skip
    for x, w in ((x0, p.walled[0]), (x1 - 0.2, p.walled[1])):
        if not w:
            kit.box(f, x, x + 0.2, b0, beam_top, 0.0, d - 0.34, st.trim, "rlb")
    if main:
        # The ceiling under the house roof's extension.
        kit.flat([f.at(x0, b0 + 0.02, 0.0), f.at(x1, b0 + 0.02, 0.0), f.at(x1, b0 + 0.02, d - 0.34),
                  f.at(x0, b0 + 0.02, d - 0.34)], "soffit")  # fmt: skip
        return
    # Its own roof: a hip leaning on the wall, or a small gable towards the street.
    pts = [xz2(f, x0, d), xz2(f, x1, d), xz2(f, x1, 0.0), xz2(f, x0, 0.0)]
    room = floor_y(plan, 1) + 0.75 - beam_top if plan.storeys > 1 else 0.6
    ends = [0.0 if p.walled[1] else 1.0, 0.0, 0.0 if p.walled[0] else 1.0]
    if p.roof == "gable":
        k = min(0.6, max(0.25, 1.35 * room / (0.5 * (x1 - x0))))
        part = Part(pts, [0.0, k, 0.0, k], beam_top, kind="porch", over=[0.2, 0.25, 0.0, 0.25])
    else:
        k = min(0.42, max(0.12, room / d))
        part = Part(pts, [k, *(k * v for v in ends)], beam_top, eave=0.25, rake=0.0, kind="porch")
    roof = RoofShape([part], 0.14)
    roof.emit(kit, roof_band(plan), st.fascia, "soffit", 0.0, st.fascia, near, None,
              out.under)  # fmt: skip
    if p.roof == "gable":
        g = Frame.along(pts[0], pts[1])
        w = x1 - x0
        kit.wall(g, [(0, beam_top), (w, beam_top), (w, beam_top + 0.01),
                     (w / 2, beam_top + k * w / 2 - 0.07), (0, beam_top + 0.01)], -0.1,
                 plan.style.gable, 0.0)  # fmt: skip
    kit.flat([f.at(x0, b0 + 0.02, 0.0), f.at(x1, b0 + 0.02, 0.0), f.at(x1, b0 + 0.02, d - 0.34),
              f.at(x0, b0 + 0.02, d - 0.34)], "soffit")  # fmt: skip


def xz2(f: Frame, x: float, z: float) -> P2:
    q = f.at(x, 0.0, z)
    return (q[0], q[2])


def _pier(out: HouseKits, f: Frame, x, z, y0, y1, r, band: str) -> None:
    """A square masonry pier with a stone cap."""
    c = f.shifted(x, z)
    for fr in (c, c.turned(1), c.turned(-1)):
        quad = [(-r, y0), (r, y0), (r, y1), (-r, y1)]
        out.base.wall(fr.shifted(0.0, r), quad, 0.0, band, 0.0, y0)
    out.near.box(c, -r - 0.04, r + 0.04, y1, y1 + 0.05, -r - 0.04, r + 0.04, "precast", "tfrl")


def _bay(out: HouseKits, plan: HousePlan, y: Bay) -> None:
    """A three-sided bay: a window in each face, panels below, its own little hip roof."""
    kit, near = out.base, out.near
    f, st = y.edge.frame, plan.style
    d, w = 0.62, y.width
    s = 0.42  # how far the slanted sides come in
    a, b = (y.x - w / 2, 0.0), (y.x - w / 2 + s, d)
    c, e = (y.x + w / 2 - s, d), (y.x + w / 2, 0.0)
    ring = [xz2(f, *a), xz2(f, *b), xz2(f, *c), xz2(f, *e)]
    top = y.y1 + 0.12
    for i in range(3):
        g = Frame.along(ring[i], ring[i + 1])
        ln = math.dist(ring[i], ring[i + 1])
        kit.wall(g, [(0, plan.base), (ln, plan.base), (ln, y.y0), (0, y.y0)], 0.0, st.front, 0.0)
        kit.rect(g, 0.0, y.y0, ln, top, 0.0, st.trim)
        name = y.tile if i == 1 else f"win:{st.frame}:sash:0"
        m = 0.06
        kit.tile(g, m, y.y0 + m, ln - m, top - m, 0.012, name)
        near.box(g, -0.02, ln + 0.02, y.y0 - 0.08, y.y0, 0.0, 0.05, st.sill, "tfb")
    # Clockwise with the outside on the left: slanted side, front, slanted side, wall.
    k = 0.75
    part = Part([ring[0], ring[1], ring[2], ring[3]], [k, k, k, 0.0], top, eave=0.14, rake=0.0,
                kind="bay")  # fmt: skip
    RoofShape([part], 0.1).emit(kit, roof_band(plan), st.fascia, "soffit", near=near)


def _chimney(out: HouseKits, plan: HousePlan, c) -> None:
    kit = out.base
    x, z, hx, hz, y0, y1 = c
    st = plan.style
    band = st.front if st.front.startswith(("brick", "stone")) else "brick_red"
    if st.side.startswith("siding") and hx * hz > 0.3 and plan.style.era != "older":
        band = st.side
    f = Frame(x, z, (1.0, 0.0), (0.0, 1.0))
    for fr, half, dist in ((f, hx, hz), (f.turned(1), hz, hx), (f.turned(-1), hz, hx),
                          (f.turned(1).turned(1), hx, hz)):  # fmt: skip
        g = fr.shifted(0.0, dist)
        kit.wall(g, [(-half, y0), (half, y0), (half, y1), (-half, y1)], 0.0, band, 0.0)
    kit.box(f, -hx - 0.06, hx + 0.06, y1, y1 + 0.1, -hz - 0.06, hz + 0.06, "precast",
            "tfrlk")  # fmt: skip
    out.near.prism(f, 0.0, 0.0, y1 + 0.08, y1 + 0.42, 0.11, 0.1, 6, "flue")


def _downspouts(kit: Kit, plan: HousePlan) -> None:
    """Downspouts at the outer corners of the front, on the side walls."""
    st, roof = plan.style, plan.roof
    n = len(plan.edges)
    done = 0
    for i, e in enumerate(plan.edges):
        if e.facing != "front" or done >= 3:
            continue
        for j, at_end in (((i + 1) % n, False), ((i - 1) % n, True)):
            s = plan.edges[j]
            if s.facing != "side" or s.length < 1.2:
                continue
            # A convex corner: the side wall runs away from the street.
            turn = e.frame.right[0] * s.frame.right[1] - e.frame.right[1] * s.frame.right[0]
            if (turn < 0) == at_end:
                continue
            x = s.length - 0.127 if at_end else 0.127
            q = xz2(s.frame, x, -0.05)
            h = roof.height(*q)
            if not math.isfinite(h) or h > plan.eave + 0.35:
                continue
            kit.box(s.frame, x - 0.04, x + 0.04, 0.12, plan.eave - roof.thick, 0.0, 0.07,
                    st.fascia, "frl")  # fmt: skip
            done += 1


def style_table() -> Mapping[str, tuple[HouseStyle, ...]]:
    """The street palettes (for contact sheets and tests)."""
    return PALETTES
