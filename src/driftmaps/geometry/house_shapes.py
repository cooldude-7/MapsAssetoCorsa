"""Houses with depth for the plain build: garages in front, front gables, porches, rows of units.

A real street of houses is read from its shapes: every house has its own peak towards the
street, a garage or a bay that stands forward, a door set back beside it. Until 0.6.0 the plain
buildings drew one straight wall under one roof per outline, and an outline is often a whole
row: five townhouses mapped as one 34 m x 17 m shape came out as one long slab.

`plan_shape` turns one house (`geometry.buildings.Building`) into a `Shape` in the house's own
frame: `a` metres along the street, `d` metres towards it.

1. **Outline** as two skylines: how far the front and the back reach at every `a`. Any square
   outline without undercuts is exactly that. Steps smaller than `STEP_M` are ironed out, so a
   house costs fewer triangles than its raw outline did.
2. **Units**: a long outline in town is a row. The number of units follows from the length and
   from where the front steps in and out (`row_units`); a unit is about 7 m wide.
3. **Body and blocks**: the body is the full width between the deepest front and back walls.
   What stands out of it is a block with a roof of its own. A block's eave comes from the lidar
   points over it, so a garage with no floor above keeps its low roof. A unit in town whose
   front is flat gets its other half set back `RECESS_M` (within the outline, never beyond it):
   the photos show no flat fronts.
4. **Front**: the garage door in the block of each unit, mirrored between neighbours, the front
   door in the part set back, under a small porch roof; large windows, lined up over them.

`shape_mesh` draws it with the plain buildings' one material and atlas: closed walls, one roof
per part (parts run into each other instead of being cut), eaves that overhang, and flat window
and door quads. Closer than `NEAR_M` to the road all of it, farther away less (`_detail`).

The storey rules (`house_heights`, `house_storeys`) are shared with the detailed models
(`geometry.detail.houses`). A house whose outline does not fit (round, very slanted, a flat
roof) keeps the older one-roof mesh: `plan_shape` returns None.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import shapely

from driftmaps.ac.building_textures import (
    ATLAS_U_M,
    DOORS,
    HOUSE_WINDOWS,
    WINDOW_ZONE_M,
    WINDOWED,
    band_v,
    door_uv,
    house_garage_uv,
    house_trim_uv,
    house_window_uv,
    wall_u_start,
)
from driftmaps.geometry.primitives import MeshData, compute_tangents

if TYPE_CHECKING:
    from driftmaps.geometry.buildings import Building

__all__ = ["Shape", "house_heights", "house_storeys", "plan_shape", "row_front", "row_units",
           "shape_mesh"]  # fmt: skip

HeightsFn = Callable[[shapely.Geometry], np.ndarray]  # XZ area -> roof heights above the ground

STOREY_M = 2.85
STEP_M = 0.45  # smaller steps in a wall are ironed out
SHORT_M = 0.9  # and shorter pieces of wall join their neighbour
ROW_M = 13.5  # a "townhouse" this wide towards the street is a row
LONG_M = 20.5  # and so is any house in town this wide
UNIT_M = 6.8
RECESS_M = 0.9
NEAR_M = 70.0  # full detail this close to the road's edge
MID_M = 160.0  # porches and trim left out, windows still their own
MIN_IOU = 0.86
EAVE_OUT_M, RAKE_OUT_M = 0.38, 0.22
FASCIA_M = 0.2
_NO_GARAGE = frozenset({"church", "chapel", "static_caravan", "dormitory"})


# --------------------------------------------------------------------------------------------
# Rules shared with the detailed models
# --------------------------------------------------------------------------------------------


def house_heights(b: Building) -> tuple[float, float]:
    """(eave, rise). A town house whose ridge is that of a two-storey house but whose fitted
    eave is not (one gable or hip fitted through several roofs comes out too steep and too
    low) gets a two-storey eave under the same ridge."""
    eave, rise = b.eave_h, b.roof.rise
    peak = eave + rise
    if b.town and b.category in ("house", "townhouse") and 3.6 < eave < 5.3 and peak >= 7.2:
        new = min(5.5, peak - 1.6)
        if new > eave:
            return new, peak - new
    return eave, rise


def house_storeys(eave: float, floor: float) -> int:
    """The number of storeys between the ground floor and the eave."""
    n = max(1, round((eave - floor) / STOREY_M))
    if n == 3 and eave - floor < 7.7:  # two high storeys: the townhouses with three start at 8 m
        n = 2
    if (eave - floor) / n < 2.3:
        n = max(1, n - 1)
    return n


def row_front(
    poly: shapely.Polygon, frame: tuple[np.ndarray, np.ndarray, np.ndarray, float, float],
    lines: Sequence[shapely.LineString], tree: shapely.STRtree | None, current: np.ndarray,
) -> np.ndarray:  # fmt: skip
    """The way a long building in town faces: a row shows its long side to a street, also when
    the nearest road passes its end. `frame`: centre, long axis, short axis, half length, half
    width; `current`: the direction to the nearest road, kept for anything but a row."""
    c, la, sa, hl, hw = frame
    if tree is None or 2 * hl < LONG_M or hl < 1.35 * hw:
        return current
    best, pick = math.inf, current
    for s in (1.0, -1.0):
        far = []
        for t in (-0.6, 0.0, 0.6):
            p = shapely.Point(c + t * hl * la + s * (hw + 1.0) * sa)
            ln = lines[int(tree.nearest(p))]
            q = np.asarray(shapely.shortest_line(p, ln).coords)
            v = q[1] - q[0]
            n = float(np.hypot(*v))
            # A street this side of the building, not one seen past its end or behind it.
            far.append(n if n < 0.5 or float(v @ sa) * s > 0.7 * n else 60.0 + n)
        m = sorted(far)[1] - (1.0 if float(current @ sa) * s > 0.7 else 0.0)
        if m < best:
            best, pick = m, s * sa
    return pick if best < 60.0 else current


# --------------------------------------------------------------------------------------------
# The plan
# --------------------------------------------------------------------------------------------


@dataclass
class Block:
    """A part of the house that stands out of the body: `a0..a1` along the street, its outer
    wall at `d`, its inner end at `base` (the body's wall), walls up to `eave`, roof `rise`
    high; `gable`: a peak towards the outside, else hipped."""

    a0: float
    a1: float
    d: float
    base: float
    eave: float
    rise: float
    gable: bool = True
    unit: int = 0

    @property
    def w(self) -> float:
        return self.a1 - self.a0


@dataclass
class Quad:
    """Something flat on a front wall: a window ("w:<name>"), a garage door ("g:<colour>") or a
    front door ("d:<style>"), `a0..a1` and `y0..y1` at depth `d`."""

    kind: str
    a0: float
    a1: float
    y0: float
    y1: float
    d: float


@dataclass
class Porch:
    a0: float
    a1: float
    d0: float
    d1: float
    y: float
    post: float | None  # `a` of the post, None where the roof reaches the block beside it


@dataclass
class Shape:
    """A planned house (module docstring). World XZ = `o + a * A + d * D`; heights above the
    building's `ground_y`."""

    o: np.ndarray
    A: np.ndarray
    D: np.ndarray
    a0: float
    a1: float
    front: float  # the body's front and back walls (d)
    back: float
    eave: float
    rise: float
    along: bool  # the main ridge runs along the street
    hips: tuple[bool, bool]  # hipped ends of the main roof: at (a0, a1), or at (back, front)
    storeys: int
    blocks: list[Block] = field(default_factory=list)
    rear: list[Block] = field(default_factory=list)
    quads: list[Quad] = field(default_factory=list)
    porches: list[Porch] = field(default_factory=list)
    units: int = 1
    level: int = 0  # 0 full, 1 no porches and trim, 2 no single windows

    def world(self, a: float, d: float) -> np.ndarray:
        return self.o + a * self.A + d * self.D

    @property
    def half(self) -> float:
        """Half the width the main roof spans."""
        return 0.5 * ((self.front - self.back) if self.along else (self.a1 - self.a0))

    @property
    def pitch(self) -> float:
        return self.rise / max(self.half, 0.5)

    def falls(self, front: bool) -> bool:
        """Whether the main roof comes down to the front (back) wall: not where a gable is."""
        return self.along or self.hips[1 if front else 0]


Sky = list[list[float]]  # [a0, a1, d] pieces from left to right


def _skylines(ring: np.ndarray) -> tuple[Sky, Sky] | None:
    """How far the outline reaches to the front and to the back along `a`: piecewise constant."""
    n = len(ring)
    nxt = np.roll(ring, -1, axis=0)
    cuts = np.unique(np.round(ring[:, 0], 3))
    keep = [float(cuts[0])]
    for v in cuts[1:]:
        if v - keep[-1] > 0.05:
            keep.append(float(v))
    front: Sky = []
    back: Sky = []
    for x0, x1 in zip(keep[:-1], keep[1:], strict=True):
        m = 0.5 * (x0 + x1)
        ds = []
        for i in range(n):
            p, q = ring[i], nxt[i]
            if (p[0] - m) * (q[0] - m) < 0:
                ds.append(p[1] + (m - p[0]) / (q[0] - p[0]) * (q[1] - p[1]))
        if len(ds) < 2:
            return None
        front.append([x0, x1, max(ds)])
        back.append([x0, x1, min(ds)])
    return front, back


def _iron(sky: Sky, step: float, short: float) -> Sky:
    """Pieces at nearly the same depth joined, short ones given to the closer neighbour."""
    s = [list(p) for p in sky]
    while len(s) > 1:
        join = [(abs(s[i][2] - s[i + 1][2]), i) for i in range(len(s) - 1)]
        gap, i = min(join)
        if gap >= step:
            small = [(p[1] - p[0], k) for k, p in enumerate(s) if p[1] - p[0] < short]
            if not small:
                break
            _, k = min(small)
            near = [j for j in (k - 1, k + 1) if 0 <= j < len(s)]
            j = min(near, key=lambda q: abs(s[q][2] - s[k][2]))
            i = min(j, k)
            s[i : i + 2] = [[s[i][0], s[i + 1][1], s[j][2]]]
            continue
        p, q = s[i], s[i + 1]
        w0, w1 = p[1] - p[0], q[1] - q[0]
        s[i : i + 2] = [[p[0], q[1], (p[2] * w0 + q[2] * w1) / (w0 + w1)]]
    return s


def _polygon(front: Sky, back: Sky) -> shapely.Polygon:
    pts = [(a, d) for a0, a1, d in front for a in (a0, a1)]
    pts += [(a, d) for a0, a1, d in reversed(back) for a in (a1, a0)]
    return shapely.Polygon(pts)


def _wall_line(sky: Sky, sign: float) -> float:
    """The body's wall: the most set back piece that is a real part of the front (`sign` 1) or
    of the back (-1): at least 1.3 m and a ninth of the width."""
    w = sky[-1][1] - sky[0][0]
    need = min(max(1.3, w / 9.0), 0.5 * w)
    got: dict[float, float] = {}
    for a0, a1, d in sorted(sky, key=lambda p: sign * p[2]):
        for k in got:
            if abs(k - d) < 0.7:
                got[k] += a1 - a0
                break
        else:
            got[d] = a1 - a0
        done = [k for k, v in got.items() if v >= need]
        if done:
            return done[0]
    return sorted(sky, key=lambda p: sign * p[2])[0][2]


def row_units(width: float, steps: Sequence[float] = (), lo: float = 0.0) -> list[float]:
    """The party walls of a row `width` metres long that starts at `lo`: `units + 1` positions,
    equal units, their number the one that fits the front's `steps` and a usual width best."""
    best, pick = math.inf, 2
    for n in range(max(2, math.ceil(width / 8.6)), max(2, int(width / 5.2)) + 1):
        u = width / n
        off = [min(1.2, min(abs(s - (lo + k * u)) for s in steps)) if len(steps) else 0.6
               for k in range(1, n)]  # fmt: skip
        cost = float(np.mean(off)) + 0.28 * abs(u - UNIT_M)
        if cost < best:
            best, pick = cost, n
    return [lo + k * width / pick for k in range(pick + 1)]


def _measure_ends(s: Shape, heights: HeightsFn | None) -> None:
    """Hipped or gabled, for each end of the main ridge, from the lidar points at the middle of
    the end wall: near the ridge's height under a gable, near the eave's on a hip. The fitted
    roof of a whole outline cannot tell them apart (most houses it calls gabled are hipped)."""
    if heights is None:
        return
    ma, md = 0.5 * (s.a0 + s.a1), 0.5 * (s.front + s.back)
    got = list(s.hips)
    for i in (0, 1):
        if s.along:
            x = s.a1 - 1.5 if i else s.a0 + 0.3
            box = (x, x + 1.2, md - 1.2, md + 1.2)
        else:
            z = s.front - 1.5 if i else s.back + 0.3
            box = (ma - 1.2, ma + 1.2, z, z + 1.2)
        c = [s.world(a, d) for a, d in ((box[0], box[2]), (box[1], box[2]), (box[1], box[3]),
                                        (box[0], box[3]))]  # fmt: skip
        h = np.asarray(heights(shapely.Polygon(c)), np.float64)
        h = h[np.isfinite(h) & (h > 2.0)]
        if len(h) >= 4:
            got[i] = bool(float(np.median(h)) < s.eave + 0.6 * s.rise)
    s.hips = (got[0], got[1])


def _block_eave(heights: HeightsFn | None, shape: Shape, bl: Block, eave: float) -> float:
    """The block's own eave: that of a single storey where the lidar shows a roof that low
    over it, else the body's."""
    if heights is None or eave < 4.4 or abs(bl.d - bl.base) < 1.6:
        return eave
    lo, hi = sorted((bl.d, bl.base))
    pts = [shape.world(a, d) for a, d in ((bl.a0 + 0.4, lo + 0.4), (bl.a1 - 0.4, lo + 0.4),
                                          (bl.a1 - 0.4, hi - 0.4), (bl.a0 + 0.4, hi - 0.4))]
    h = np.asarray(heights(shapely.Polygon(pts)), np.float64)
    h = h[np.isfinite(h) & (h > 1.5)]
    if len(h) < 6:
        return eave
    m = float(np.median(h))
    if m > eave - 0.9:
        return eave
    return float(np.clip(m - 0.6, 2.5, 3.4)) if m < 4.9 else eave


def plan_shape(b: Building, ground: Callable[[np.ndarray], np.ndarray] | None = None,
               heights: HeightsFn | None = None, seed: object = 0) -> Shape | None:  # fmt: skip
    """The shape of the house `b`, or None when it keeps its one plain roof. Reads the outline,
    the roof, `front_edge`, `town` and `palette`; changes nothing on `b`."""
    from driftmaps.geometry.buildings import _HOUSE_KINDS, ROOF_GABLED, ROOF_HIPPED, _u01
    from driftmaps.geometry.detail.footprint import main_axis, square_up

    if b.kind != "yes" and b.kind not in _HOUSE_KINDS - _NO_GARAGE:
        return None
    if b.category not in ("house", "townhouse") or b.roof.shape not in (ROOF_GABLED, ROOF_HIPPED):
        return None
    n0 = b.front_normal
    if n0 is None or b.area_m2 < 45.0 or b.roof.rise < 0.5:
        return None
    ax = main_axis(b.ring, n0)
    D = ax if float(ax @ n0) > 0 else -ax
    A = np.array([D[1], -D[0]])
    o = np.asarray(b.centroid, np.float64)
    rel = b.ring - o
    loc = np.stack([rel @ A, rel @ D], axis=1)
    outline = square_up([(float(x), float(z)) for x, z in loc])
    ring = np.asarray(outline.square if outline is not None else loc, np.float64)
    sky = _skylines(ring)
    if sky is None:
        return None
    far = b.road_distance_m > MID_M
    step, short = (0.8, 1.6) if far else (STEP_M, SHORT_M)
    front, back = _iron(sky[0], step, short), _iron(sky[1], max(step, 0.8), 1.5)
    true = shapely.Polygon(loc)
    got = _polygon(front, back)
    if not true.is_valid or not got.is_valid:
        return None
    if true.intersection(got).area < MIN_IOU * true.union(got).area:
        return None
    eave, rise = house_heights(b)
    a0, a1 = front[0][0], front[-1][1]
    w = a1 - a0
    # -- units
    town = b.town or b.category == "townhouse"
    row = town and (w >= LONG_M or (b.category == "townhouse" and w >= ROW_M)
                      or (b.kind == "semidetached_house" and w >= 10.5))  # fmt: skip
    walls = row_units(w, [p[0] for p in front[1:]], a0) if row else [a0, a1]
    if row and b.kind == "semidetached_house" and w < LONG_M:
        walls = [a0, 0.5 * (a0 + a1), a1]
    units = len(walls) - 1
    key = (seed, b.id)
    f_wall, b_wall = _wall_line(front, 1.0), _wall_line(back, -1.0)
    want = [_block_width(u1 - u0, town) for u0, u1 in zip(walls[:-1], walls[1:], strict=True)]
    for (u0, u1), v in zip(zip(walls[:-1], walls[1:], strict=True), want, strict=True):
        ds = [p[2] for p in _between(front, u0, u1)]
        if v > 0.0 and max(ds) - min(ds) < 0.5 and max(ds) - RECESS_M < f_wall:
            f_wall = max(max(ds) - RECESS_M, f_wall - RECESS_M)
    if f_wall - b_wall < 4.5:
        return None
    floor = 0.3
    storeys = house_storeys(eave, 0.45)
    ridge_a = abs(float(b.roof.long_axis @ A)) >= 0.707
    was_hip = b.roof.shape == ROOF_HIPPED
    s = Shape(o, A, D, a0, a1, f_wall, b_wall, eave, rise, ridge_a or units > 1,
              (was_hip, was_hip), storeys, units=units,
              level=0 if b.road_distance_m <= NEAR_M else 1 if not far else 2)  # fmt: skip
    _measure_ends(s, heights)
    dp = f_wall - b_wall
    if units == 1 and all(s.hips):
        s.along = w >= dp
    # The ridge stays where it was measured, the slope within what is built.
    s.rise = float(np.clip(s.pitch, 0.18, 0.95)) * s.half
    # -- the front, unit by unit
    gables = _u01(*key, "gables") < (0.9 if b.roof.shape == ROOF_GABLED else 0.72)
    share = (0.94 if b.town else 0.6) if units == 1 else 0.92
    if b.area_m2 / units < 70.0:
        share = 0.25
    garage = _u01(*key, "garage") < share
    side = _u01(*key, "gside") < 0.5
    pal = b.palette
    colour = getattr(pal, "garage", None) or "white"
    door = {"white": "door_white", "burgundy": "door_red"}.get(
        getattr(pal, "door", "") or "", "door_dark")  # fmt: skip
    black = getattr(pal, "trim", "") == "black"
    if ground is not None:
        g = np.asarray(ground(np.array([s.world(a, f_wall + 1.0) for a in
                                        np.linspace(a0 + 0.5, a1 - 0.5, 2 * units + 1)])))
        g = np.where(np.isfinite(g), g, b.ground_y) - b.ground_y  # fmt: skip
    else:
        g = np.zeros(2 * units + 1)
    for u in range(units):
        u0, u1 = walls[u], walls[u + 1]
        right, spot = side ^ (u % 2 == 1), None
        if b.drives is not None:  # the photo shows where the driveway is, or that there is none
            spot = b.drives.spot(o, A, u0, u1)
            if units == 1 or not b.drives.strips:  # the units of a row are alike
                garage = spot is not None
            if spot is not None and spot[1] < u1 - u0 - 1.5:
                right = spot[0] > 0.5 * (u0 + u1)
            else:
                spot = None  # pavement all along the front
        gy = float(np.clip(g[2 * u + 1], b.base_y - b.ground_y + 0.2, eave - 2.6))
        _plan_unit(s, b, front, u, u0, u1, gy, floor, garage, right, gables, colour,
                   door, black, heights, key, spot)  # fmt: skip
    if units > 1 and s.level < 2 and max(p[2] for p in back) - min(p[2] for p in back) < 0.6:
        # The long back of a row: every unit has a wall that stands out under a small gable.
        s.back = b_wall + 0.6
        for u in range(units):
            x = walls[u] + 0.6 if side ^ (u % 2 == 1) else walls[u + 1] - 4.2
            bl = Block(x, x + 3.6, b_wall, s.back, eave, 0.0, gables, u)
            _block_roof(s, bl, 0.6)
            s.rear.append(bl)
        return s
    for p0, p1, d in back:
        if d < b_wall - 0.5:
            bl = Block(p0, p1, d, b_wall, eave, 0.0, _u01(*key, "rear", round(p0)) < 0.5)
            bl.gable &= bl.w < 7.0
            bl.eave = _block_eave(heights, s, bl, eave)
            _block_roof(s, bl, 0.45)
            s.rear.append(bl)
    return s


def _between(sky: Sky, u0: float, u1: float) -> Sky:
    """The pieces of a skyline between two party walls."""
    segs = [[max(p0, u0), min(p1, u1), d] for p0, p1, d in sky if min(p1, u1) - max(p0, u0) > 0.4]
    return _iron(segs, STEP_M, 1.1)


def _block_width(w: float, town: bool) -> float:
    """How wide the part standing forward is on a unit `w` wide with a flat front, 0 = none."""
    if not town or w < 5.4:
        return 0.0
    if w >= 10.4:
        return 6.2
    return min(max(0.56 * w, 3.7), w - 2.1)


def _block_roof(s: Shape, bl: Block, k: float) -> None:
    """The block's rise at pitch `k`, its ridge kept under the body's roof."""
    mid = 0.5 * (bl.a0 + bl.a1)
    top = s.eave + s.rise - 0.15
    ends = [v for v, hip in zip((mid - s.a0, s.a1 - mid), s.hips if s.along else (True, True),
                                strict=True) if hip]  # fmt: skip
    if ends:  # near the end of the body its roof is lower
        top = min(top, s.eave + s.pitch * min(ends) + 0.02)
    rise = 0.5 * bl.w * k
    if bl.eave > s.eave - 0.5:
        rise = min(rise, top - bl.eave)
    else:
        rise = min(rise, s.eave + 0.4 - bl.eave)
    bl.rise = float(max(rise, 0.3))


def _plan_unit(s: Shape, b: Building, front: Sky, u: int, u0: float, u1: float, gy: float,
               floor: float, garage: bool, right: bool, gables: bool, colour: str, door: str,
               black: bool, heights: HeightsFn | None, key: tuple,
               spot: tuple[float, float] | None = None) -> None:  # fmt: skip
    """One house, or one unit of a row, between `u0` and `u1`: what stands forward, the garage,
    the door and the windows. `right`: the garage goes to the right-hand end; `spot`: the
    middle and width of its driveway, where known."""
    from driftmaps.geometry.buildings import _u01

    segs = _between(front, u0, u1)
    if not segs:
        return
    lo, deep = min(p[2] for p in segs), max(p[2] for p in segs)
    want = _block_width(u1 - u0, b.town or b.category == "townhouse")
    fwd: Sky = []
    if deep - lo >= 0.5:
        fwd = [p for p in segs if p[2] > lo + 0.45]
        rest = [p for p in segs if p[2] <= lo + 0.45]
    elif want > 0.0:
        lo = deep - RECESS_M
        fwd = [[u1 - want, u1, deep] if right else [u0, u0 + want, deep]]
        rest = [[u0, u1 - want, lo] if right else [u0 + want, u1, lo]]
        if u1 - u0 - want >= 7.5:  # a wide house has a second, smaller front
            w2 = 3.6
            x = (u0, u0 + w2) if right else (u1 - w2, u1)
            fwd.append([x[0], x[1], deep - 0.3])
            rest = [[x[1], u1 - want, lo] if right else [u0 + want, x[0], lo]]
    else:
        rest = segs
    made: list[Block] = []
    if lo - s.front > 1.3:  # this unit stands forward of the others as a whole
        made += [Block(p0, p1, d, s.front, s.eave, 0.0, False, u) for p0, p1, d in rest]
        rest = []
    made += [Block(p0, p1, d, s.front, s.eave, 0.0, gables, u) for p0, p1, d in fwd]
    for bl in made:
        bl.eave = _block_eave(heights, s, bl, s.eave)
        if bl.w > 8.6:  # too wide for a front gable
            bl.gable = False
        k = 0.42 if bl.w > 7.0 else 0.62 if bl.gable else 0.5
        _block_roof(s, bl, min(k, 0.4) if bl.eave < s.eave - 0.5 else k)
        s.blocks.append(bl)
    _fill_front(s, b, made, rest, u0, u1, gy, floor, garage, right, colour, door, black,
                _u01(*key, "rich"), _u01(*key, "porch"), spot)  # fmt: skip


def _floor_y(s: Shape, k: int) -> float:
    return k * s.eave / s.storeys


def _window(s: Shape, name: str, black: bool, a: float, y_floor: float, d: float,
            head: float = 2.3) -> None:  # fmt: skip
    st = HOUSE_WINDOWS[("black_" if black else "white_") + name]
    y1 = y_floor + head
    s.quads.append(Quad(f"w:{'black' if black else 'white'}_{name}", a - st.width_m / 2,
                        a + st.width_m / 2, y1 - st.height_m, y1, d))  # fmt: skip


def _windows(s: Shape, a0: float, a1: float, k: int, d: float, black: bool, rich: float,
             big: bool) -> None:  # fmt: skip
    """Windows of storey `k` over a wall from `a0` to `a1`."""
    w = a1 - a0
    room = s.eave / s.storeys
    head = min(2.35, room - 0.3)
    if w >= 7.2:
        names = ["pair"] * int(w // 3.3)
    elif w >= 4.6:
        names = ["pair", "pair"] if rich < 0.5 or not big else ["triple"]
    elif w >= 3.3:
        names = ["triple" if big else "pair"]
    elif w >= 2.3:
        names = ["great" if big and rich > 0.6 and w >= 2.9 and room >= 2.7 else "pair"]
    elif w >= 1.4:
        names = ["sash"]
    else:
        return
    for i, n in enumerate(names):
        _window(s, n, black, a0 + (i + 0.5) * w / len(names), _floor_y(s, k), d, head)


def _fill_front(s: Shape, b: Building, blocks: list[Block], rest: Sky, u0: float, u1: float,
                gy: float, floor: float, garage: bool, right: bool, colour: str, door: str,
                black: bool, rich: float, porch: float,
                spot: tuple[float, float] | None = None) -> None:  # fmt: skip
    """Garage door, front door, porch and windows of one unit."""
    wall = [(bl.a0, bl.a1, bl.d, bl) for bl in blocks]
    wall += [(p0, p1, s.front, None) for p0, p1, _ in rest]
    if not wall:
        return
    gate = None
    if garage:
        # The widest place that takes a door, a block before the body.
        fits = [q for q in wall if q[1] - q[0] >= 3.3]
        if fits:
            q = max(fits, key=lambda v: (min(v[1] - v[0], 6.0) + (1.5 if v[3] else 0.0),
                                         v[0] if right else -v[0]))  # fmt: skip
            if spot is not None:  # the wall its driveway runs up to
                p0, p1 = spot[0] - spot[1] / 2, spot[0] + spot[1] / 2
                q = max(fits, key=lambda v: min(v[1], p1) - max(v[0], p0))
            gw = 5.0 if q[1] - q[0] >= 5.7 and (u1 - u0) >= 8.8 else 2.7
            if spot is not None:
                gw = 2.7 if spot[1] < 4.4 else gw
                c = float(np.clip(spot[0], q[0] + 0.3 + gw / 2, q[1] - 0.3 - gw / 2))
            elif q[1] - q[0] < gw + 1.8:
                c = 0.5 * (q[0] + q[1])
            else:
                c = q[1] - 0.5 - gw / 2 if right else q[0] + 0.5 + gw / 2
            top = min(2.4, (q[3].eave if q[3] else s.eave) - gy - 0.25)
            gate = Quad(f"g:{colour}", c - gw / 2, c + gw / 2, gy, gy + top, q[2])
            s.quads.append(gate)
    # The front door: in the part set back, else beside the garage.
    free: list[tuple[float, float, float, Block | None]] = []
    for p0, p1, d, bl in wall:
        if gate is not None and gate.d == d and p0 - 1e-6 <= gate.a0 and gate.a1 <= p1 + 1e-6:
            free += [(x0, x1, d, bl) for x0, x1 in ((p0, gate.a0 - 0.3), (gate.a1 + 0.3, p1))]
        else:
            free.append((p0, p1, d, bl))
    entry = None
    doors = [q for q in free if q[1] - q[0] >= 1.4]
    if doors:
        q = min(doors, key=lambda v: (v[3] is not None, -(v[1] - v[0])))
        c = 0.5 * (q[0] + q[1])
        if q[1] - q[0] > 3.8 and gate is not None:  # next to the garage
            c = q[0] + 1.3 if gate.a0 < q[0] else q[1] - 1.3
        elif q[1] - q[0] > 6.0:
            c = q[0] + 1.6 if not right else q[1] - 1.6
        y0 = gy + floor
        s.quads.append(Quad(f"d:{door}", c - 0.55, c + 0.55, y0, y0 + 2.1, q[2]))
        entry = (c, q)
    for p0, p1, d, bl in free:  # the ground floor beside the doors
        if entry is not None and entry[1] == (p0, p1, d, bl):
            c = entry[0]
            for x0, x1 in ((p0, c - 0.85), (c + 0.85, p1)):
                _windows(s, x0, x1, 0, d, black, rich, True)
        else:
            _windows(s, p0, p1, 0, d, black, rich, True)
    for k in range(1, s.storeys):  # and the floors above
        for p0, p1, d, bl in wall:
            if bl is None or bl.eave > s.eave - 0.5:
                _windows(s, p0, p1, k, d, black, rich, bl is not None)
            else:
                _windows(s, p0, p1, k, s.front, black, rich, False)
    if entry is not None and s.level == 0 and porch < (0.92 if b.town else 0.55):
        c, (p0, p1, d, bl) = entry
        if bl is None:
            x0, x1 = max(p0, c - 1.7), min(p1, c + 1.7)
            ahead = max((q.d for q in blocks if min(abs(q.a0 - x1), abs(q.a1 - x0)) < 0.4),
                        default=d)  # fmt: skip
            out = float(np.clip(ahead - d + 0.5, 1.2, 2.0))
            beside_left = any(abs(q.a1 - x0) < 0.4 and q.d > d + 0.8 for q in blocks)
            beside_right = any(abs(q.a0 - x1) < 0.4 and q.d > d + 0.8 for q in blocks)
            post = None if beside_left and beside_right else x0 if beside_right else x1
            y = min(gy + 2.95, s.eave - 0.5)  # under the eave of a bungalow
            if y - gy > 2.2:
                s.porches.append(Porch(x0, x1, d, d + out, y, post))


# --------------------------------------------------------------------------------------------
# Faces
# --------------------------------------------------------------------------------------------

P3 = tuple[float, float, float]  # (a, y, d)


class _Mesh:
    """Flat faces in the house's frame, each with its own vertices."""

    def __init__(self) -> None:
        self.pos: list[P3] = []
        self.uv: list[tuple[float, float]] = []
        self.nrm: list[P3] = []
        self.idx: list[int] = []

    def face(self, pts: Sequence[P3], uv: Sequence[tuple[float, float]], out: P3) -> None:
        """A convex face seen from `out`: turned around when wound the other way."""
        p, q, r = pts[0], pts[1], pts[2]
        e0 = (q[0] - p[0], q[1] - p[1], q[2] - p[2])
        e1 = (r[0] - p[0], r[1] - p[1], r[2] - p[2])
        n = (e0[1] * e1[2] - e0[2] * e1[1], e0[2] * e1[0] - e0[0] * e1[2],
             e0[0] * e1[1] - e0[1] * e1[0])  # fmt: skip
        ln = math.sqrt(n[0] ** 2 + n[1] ** 2 + n[2] ** 2)
        if ln < 1e-7:
            return
        n = (n[0] / ln, n[1] / ln, n[2] / ln)
        if n[0] * out[0] + n[1] * out[1] + n[2] * out[2] < 0:
            pts, uv, n = pts[::-1], uv[::-1], (-n[0], -n[1], -n[2])
        i = len(self.pos)
        self.pos += pts
        self.uv += uv
        self.nrm += [n] * len(pts)
        for j in range(1, len(pts) - 1):
            self.idx += [i, i + j, i + j + 1]

    def mesh(self, s: Shape, y0: float) -> MeshData:
        p, n = np.asarray(self.pos, np.float64), np.asarray(self.nrm, np.float64)
        xz = s.o + p[:, :1] * s.A + p[:, 2:] * s.D
        nn = n[:, :1] * s.A + n[:, 2:] * s.D
        k = len(p)
        return compute_tangents(MeshData(
            np.stack([xz[:, 0], y0 + p[:, 1], xz[:, 1]], axis=1),
            np.stack([nn[:, 0], n[:, 1], nn[:, 1]], axis=1),
            np.asarray(self.uv, np.float64), np.tile([1.0, 0.0, 0.0], (k, 1)),
            np.asarray(self.idx, np.int64),
        ))  # fmt: skip


@dataclass
class _Skin:
    """Atlas ranges of one house."""

    wall: tuple[float, float]
    ground: tuple[float, float]
    roof: tuple[float, float]
    trim: tuple[float, float]
    windowed: bool
    size: int
    u: float


def _wall(m: _Mesh, sk: _Skin, p: tuple[float, float], q: tuple[float, float], lo: float,
          floors: Sequence[float], hi: float, mode: str, key: float = 0.0,
          ground: bool = False) -> None:  # fmt: skip
    """A wall from `p` to `q` ((a, d), left to right seen from outside), `lo` to `hi`. `mode`:
    "blank" brick, or "windows" from the band's own layout. One row per storey."""
    length = math.dist(p, q)
    if length < 0.05 or hi - lo < 0.05:
        return
    t = ((q[0] - p[0]) / length, (q[1] - p[1]) / length)
    out = (-t[1], 0.0, t[0])
    rows = [(lo, floors[1], 1.0, 0.0, sk.ground if ground else sk.wall)]
    rows += [(floors[k], floors[k + 1], 1.0, 0.0, sk.wall) for k in range(1, len(floors) - 1)]
    if mode == "blank" and length < 1.6 and not ground:  # a return wall: one stretched face
        rows = [(lo, floors[-1], 1.0, 0.0, sk.wall)]
    blank = ATLAS_U_M - WINDOW_ZONE_M - 0.3
    span = blank if mode == "blank" else WINDOW_ZONE_M
    n = max(1, math.ceil(length / span - 1e-6))
    for i in range(n):
        x0, x1 = i * length / n, (i + 1) * length / n
        if mode == "blank" and sk.windowed:
            u = WINDOW_ZONE_M + 0.15 + (blank - (x1 - x0)) * ((key + 0.37 * i) % 1.0)
        elif sk.windowed:
            u = wall_u_start(x1 - x0, (key + 0.37 * i) % 1.0)
        else:
            u = key * ATLAS_U_M
        a, b = (p[0] + t[0] * x0, p[1] + t[1] * x0), (p[0] + t[0] * x1, p[1] + t[1] * x1)
        u0, u1 = u / ATLAS_U_M, (u + x1 - x0) / ATLAS_U_M
        for y0, y1, f0, f1, (vt, vb) in rows:
            top = min(y1, hi)
            if top - y0 < 0.02:
                break
            fr = f0 + (f1 - f0) * (top - y0) / (y1 - y0)
            v0, v1 = vt + f0 * (vb - vt), vt + fr * (vb - vt)
            m.face([(a[0], y0, a[1]), (b[0], y0, b[1]), (b[0], top, b[1]), (a[0], top, a[1])],
                   [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], out)  # fmt: skip


def _gable(m: _Mesh, sk: _Skin, p: tuple[float, float], q: tuple[float, float], y: float,
           rise: float, key: float) -> None:  # fmt: skip
    """The triangle of wall under a roof's end."""
    length = math.dist(p, q)
    if length < 0.3 or rise < 0.05:
        return
    t = ((q[0] - p[0]) / length, (q[1] - p[1]) / length)
    blank = ATLAS_U_M - WINDOW_ZONE_M - 0.3
    k = min(1.0, blank / length)  # wider than the blank wall: squeezed a little
    u = (WINDOW_ZONE_M + 0.15 + (blank - length * k) * key) if sk.windowed else key * ATLAS_U_M
    vt, vb = sk.wall
    top = vb - (vb - vt) * min(1.0, rise / 3.0)
    mid = (0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]))
    m.face([(p[0], y, p[1]), (q[0], y, q[1]), (mid[0], y + rise, mid[1])],
           [(u / ATLAS_U_M, vb), ((u + length * k) / ATLAS_U_M, vb),
            ((u + 0.5 * length * k) / ATLAS_U_M, top)], (-t[1], 0.0, t[0]))  # fmt: skip


def _slope(m: _Mesh, sk: _Skin, pts: Sequence[P3], down: tuple[float, float], y0: float,
           y1: float) -> None:  # fmt: skip
    """A roof face falling towards `down` (a, d), shingles from the ridge (`y1`) to the eave."""
    vt, vb = sk.roof
    right = (-down[1], down[0])
    uv = []
    for a, y, d in pts:
        f = min(1.0, max(0.0, (y1 - y) / max(y1 - y0, 1e-6)))
        uv.append(((a * right[0] + d * right[1] + sk.u) / ATLAS_U_M, vt + f * (vb - vt)))
    # Lettering would not matter on shingles, but the light does: never mirrored.
    m.face(list(pts), uv, (down[0], 1.0, down[1]))


def _plain(m: _Mesh, sk: _Skin, pts: Sequence[P3], out: P3) -> None:
    """A face in the trim colour."""
    u, v = sk.trim
    e, f = 6.0 / 1024, 0.2 / 64
    corner = [(u - e, v + f), (u + e, v + f), (u + e, v - f), (u - e, v - f)]
    m.face(list(pts), corner[: len(pts)], out)


def _under(m: _Mesh, s: Shape, sk: _Skin, a: P3, b: P3, wall_b: P3, wall_a: P3) -> None:
    """The underside of an overhang close to the road, from the trim board's lower edge back to
    the wall: faces show from one side only, so without it the board seems to hang in the air."""
    if s.level > 0:
        return
    _plain(m, sk, [a, b, wall_b, wall_a], (0.0, -1.0, 0.0))


def _body_roof(m: _Mesh, sk: _Skin, s: Shape) -> None:
    """The main roof: two slopes along the ridge, and at each end a hip or a gable's overhang."""
    e, r, k, half = EAVE_OUT_M, RAKE_OUT_M, s.pitch, s.half
    top, low = s.eave + s.rise, s.eave - k * e
    if s.along:
        l0, l1, mid = s.a0, s.a1, 0.5 * (s.front + s.back)
    else:
        l0, l1, mid = s.back, s.front, 0.5 * (s.a0 + s.a1)

    def at(along: float, y: float, across: float) -> P3:
        return (along, y, across) if s.along else (across, y, along)

    def way(along: float, across: float) -> tuple[float, float]:
        return (along, across) if s.along else (across, along)

    run = min(half, 0.5 * (l1 - l0) - 0.05) if all(s.hips) else min(half, 0.8 * (l1 - l0))
    x0, x1 = (l0 - e, l1 + e) if all(s.hips) else (
        l0 - (e if s.hips[0] else r), l1 + (e if s.hips[1] else r))  # fmt: skip
    g0 = l0 + run if s.hips[0] else x0
    g1 = l1 - run if s.hips[1] else x1
    trim = s.level == 0
    front = s.level == 1  # farther away only what faces the street
    h = FASCIA_M
    for sg in (1.0, -1.0):
        c = mid + sg * (half + e)
        _slope(m, sk, [at(x0, low, c), at(x1, low, c), at(g1, top, mid), at(g0, top, mid)],
               way(0.0, sg), low, top)  # fmt: skip
        if trim or (front and s.along and sg > 0):
            w = way(0.0, sg)
            _plain(m, sk, [at(x0, low - h, c), at(x1, low - h, c), at(x1, low, c), at(x0, low, c)],
                   (w[0], 0.0, w[1]))  # fmt: skip
            n = mid + sg * half
            _under(m, s, sk, at(x0, low - h, c), at(x1, low - h, c), at(x1, low - h, n),
                   at(x0, low - h, n))  # fmt: skip
    for x, g, sg, hip in ((x0, g0, -1.0, s.hips[0]), (x1, g1, 1.0, s.hips[1])):
        w = way(sg, 0.0)
        n = l0 if sg < 0 else l1
        c0, c1 = mid - half - e, mid + half + e
        if hip:
            _slope(m, sk, [at(x, low, c0), at(x, low, c1), at(g, top, mid)], w, low, top)
            if trim or (front and not s.along and sg > 0):
                _plain(m, sk, [at(x, low - h, c0), at(x, low - h, c1), at(x, low, c1),
                               at(x, low, c0)], (w[0], 0.0, w[1]))  # fmt: skip
                _under(m, s, sk, at(x, low - h, c0), at(x, low - h, c1), at(n, low - h, c1),
                       at(n, low - h, c0))  # fmt: skip
        elif trim or (front and not s.along and sg > 0):
            for c in (c0, c1):
                _plain(m, sk, [at(x, low - h, c), at(x, top - h, mid), at(x, top, mid),
                               at(x, low, c)], (w[0], 0.0, w[1]))  # fmt: skip
                _under(m, s, sk, at(x, low - h, c), at(x, top - h, mid), at(n, top - h, mid),
                       at(n, low - h, c))  # fmt: skip


def _block(m: _Mesh, sk: _Skin, s: Shape, bl: Block, others: Sequence[Block], lo: float,
           floors: Sequence[float], ground: bool, windows: bool, key: float) -> None:  # fmt: skip
    """A block's walls and roof, of one in front of the body or (`Shape.rear`) behind it."""
    sgn = -1.0 if others is s.rear else 1.0
    fl = [f for f in floors if f < bl.eave - 1.2] + [bl.eave]
    left, right = (bl.a0, bl.a1) if sgn > 0 else (bl.a1, bl.a0)
    _wall(m, sk, (left, bl.d), (right, bl.d), lo, fl, bl.eave,
          "windows" if windows else "blank", key, ground)  # fmt: skip
    touch = {bl.a0: False, bl.a1: False}
    for a, first in ((bl.a0, sgn < 0), (bl.a1, sgn > 0)):  # the two return walls
        near = bl.base
        if (bl.d - near) * sgn < 0.05:  # flush with the body's wall
            continue
        for q in others:
            if q is not bl and min(abs(q.a0 - a), abs(q.a1 - a)) < 0.25 and q.eave >= bl.eave - 0.1:
                near = max(near, q.d) if sgn > 0 else min(near, q.d)
        touch[a] = near != bl.base
        if (bl.d - near) * sgn > 0.05:
            ends = ((a, bl.d), (a, near)) if first else ((a, near), (a, bl.d))
            _wall(m, sk, ends[0], ends[1], lo, fl, bl.eave,
                  "windows" if abs(bl.d - near) > 5.0 else "blank", key + 0.21)  # fmt: skip
    # -- roof
    half = 0.5 * bl.w
    k = bl.rise / half
    top = bl.eave + bl.rise
    mid = 0.5 * (bl.a0 + bl.a1)
    falls = s.falls(sgn > 0)
    deep = max(0.1, (top - s.eave) / max(s.pitch, 0.05) + 0.05)
    deep = min(deep, 0.5 * (s.front - s.back))
    if not falls:
        deep = 0.1  # it ends at the body's gable wall
    end = bl.base - sgn * deep
    e0 = 0.02 if touch[bl.a0] else EAVE_OUT_M
    e1 = 0.02 if touch[bl.a1] else EAVE_OUT_M
    root = bl.base - sgn * (0.05 if bl.eave < s.eave - 0.5 or not falls else 0.0)
    if bl.gable:
        z = bl.d + sgn * RAKE_OUT_M
        for x, ex, dn in ((bl.a0, -e0, -1), (bl.a1, e1, 1)):
            y = bl.eave - k * abs(ex)
            _slope(m, sk, [(x + ex, y, z), (x + ex, y, root), (mid, top, end), (mid, top, z)],
                   (dn, 0), bl.eave - k * EAVE_OUT_M, top)  # fmt: skip
            if s.level < 2:
                h = FASCIA_M
                _plain(m, sk, [(x + ex, y - h, z), (mid, top - h, z), (mid, top, z),
                               (x + ex, y, z)], (0.0, 0.0, sgn))  # fmt: skip
                _under(m, s, sk, (x + ex, y - h, z), (mid, top - h, z), (mid, top - h, bl.d),
                       (x + ex, y - h, bl.d))  # fmt: skip
        _gable(m, sk, (left, bl.d), (right, bl.d), bl.eave, bl.rise, key)
        return
    z = bl.d + sgn * EAVE_OUT_M
    low = bl.eave - k * EAVE_OUT_M
    peak = bl.d - sgn * half
    if (peak - end) * sgn < 0:  # wider than deep: the ridge starts behind the body's wall
        peak = end
    ridge = (mid, top, peak)
    y0, y1 = bl.eave - k * e0, bl.eave - k * e1
    _slope(m, sk, [(bl.a0 - e0, y0, z), (bl.a0 - e0, y0, root), (mid, top, end), ridge], (-1, 0),
           low, top)  # fmt: skip
    _slope(m, sk, [(bl.a1 + e1, y1, z), (bl.a1 + e1, y1, root), (mid, top, end), ridge], (1, 0),
           low, top)  # fmt: skip
    _slope(m, sk, [(bl.a0 - e0, y0, z), (bl.a1 + e1, y1, z), ridge], (0, sgn), low, top)
    if s.level < 2:
        h = FASCIA_M
        _plain(m, sk, [(bl.a0 - e0, y0 - h, z), (bl.a1 + e1, y1 - h, z), (bl.a1 + e1, y1, z),
                       (bl.a0 - e0, y0, z)], (0.0, 0.0, sgn))  # fmt: skip
        _under(m, s, sk, (bl.a0 - e0, y0 - h, z), (bl.a1 + e1, y1 - h, z),
               (bl.a1 + e1, y1 - h, bl.d), (bl.a0 - e0, y0 - h, bl.d))  # fmt: skip


def _porch(m: _Mesh, sk: _Skin, p: Porch) -> None:
    x0, x1, h = p.a0 - 0.12, p.a1 + 0.12, 0.26
    top = p.y + 0.45
    _slope(m, sk, [(x0, p.y, p.d1), (x1, p.y, p.d1), (x1, top, p.d0), (x0, top, p.d0)], (0, 1),
           p.y, top)  # fmt: skip
    _plain(m, sk, [(x0, p.y - h, p.d1), (x1, p.y - h, p.d1), (x1, p.y, p.d1), (x0, p.y, p.d1)],
           (0.0, 0.0, 1.0))  # fmt: skip
    for x, dn in ((x0, -1.0), (x1, 1.0)):
        _plain(m, sk, [(x, p.y - h, p.d1), (x, p.y - h, p.d0), (x, p.y + 0.45, p.d0),
                       (x, p.y, p.d1)], (dn, 0.0, 0.0))  # fmt: skip
    if p.post is None:
        return
    inner = 1.0 if p.post <= p.a0 + 1e-6 else -1.0
    a, b = sorted((p.post, p.post + inner * 0.3))
    z, lo, top = p.d1 - 0.08, p.y - 3.3, p.y - h
    _plain(m, sk, [(a, lo, z), (b, lo, z), (b, top, z), (a, top, z)], (0.0, 0.0, 1.0))
    for x, dn in ((a, -1.0), (b, 1.0)):
        _plain(m, sk, [(x, lo, z), (x, lo, z - 0.3), (x, top, z - 0.3), (x, top, z)],
               (dn, 0.0, 0.0))  # fmt: skip


def _quad(m: _Mesh, q: Quad, size: int) -> None:
    what, name = q.kind.split(":")
    if what == "w":
        u0, u1, vt, vb = house_window_uv(name, size)
    elif what == "d":
        u0, u1, vt, vb = door_uv(name, size)
    elif name in ("brown", "charcoal"):
        u0, u1, vt, vb = house_garage_uv(q.a1 - q.a0 > 3.5, size)
    else:
        u0, u1, vt, vb = door_uv(garage_style(q), size)
    z = q.d + 0.04
    m.face([(q.a0, q.y0, z), (q.a1, q.y0, z), (q.a1, q.y1, z), (q.a0, q.y1, z)],
           [(u0, vb), (u1, vb), (u1, vt), (u0, vt)], (0.0, 0.0, 1.0))  # fmt: skip


def garage_style(q: Quad) -> str:
    """The `DOORS` name of a garage quad (its size, and white or almond)."""
    kind = "white" if q.kind == "g:white" else "almond"
    return f"garage{2 if q.a1 - q.a0 > 3.5 else 1}_{kind}"


def shape_doors(b: Building, s: Shape) -> tuple:
    """The garage and front doors as the plain building's `Door`s: driveways start there."""
    from driftmaps.geometry.buildings import Door

    out = []
    for q in s.quads:
        if q.kind[0] == "w":
            continue
        name = garage_style(q) if q.kind[0] == "g" else q.kind[2:]
        assert name in DOORS
        out.append(Door(name, b.front_edge or 0, s.world(q.a0, q.d), s.world(q.a1, q.d),
                        b.ground_y + q.y0, q.y1 - q.y0))  # fmt: skip
    return tuple(out)


def shape_mesh(b: Building, s: Shape, size: int) -> MeshData:
    """The mesh of a planned house in its present colours."""
    pal = b.palette
    trim = getattr(pal, "trim", "") or "white"
    sk = _Skin(band_v(b.wall_style, size), band_v(b.ground_style or b.wall_style, size),
               band_v(b.roof_style, size), house_trim_uv(trim if trim in (
                   "white", "cream", "brown", "black") else "white", size),
               b.wall_style in WINDOWED, size, b.u_offset)  # fmt: skip
    m = _Mesh()
    lo = b.base_y - b.ground_y
    floors = [k * s.eave / s.storeys for k in range(s.storeys + 1)]
    key = (b.u_offset / ATLAS_U_M) % 1.0
    ground = bool(b.ground_style)
    painted = s.level >= 2  # windows from the wall band instead of their own faces
    for bl in s.blocks:
        _block(m, sk, s, bl, s.blocks, lo, floors, ground, painted and bl.w > 3.0,
               (key + 0.31 * bl.unit) % 1.0)  # fmt: skip
    for bl in s.rear:
        _block(m, sk, s, bl, s.rear, lo, floors, False, True, (key + 0.5) % 1.0)

    def open_wall(blocks: Sequence[Block]) -> list[tuple[float, float]]:
        """The body's wall between full-height blocks."""
        cut = sorted((q.a0, q.a1) for q in blocks if q.eave > s.eave - 0.5)
        out, x = [], s.a0
        for c0, c1 in cut:
            if c0 - x > 0.02:
                out.append((x, c0))
            x = max(x, c1)
        if s.a1 - x > 0.02:
            out.append((x, s.a1))
        return out

    for i, (x0, x1) in enumerate(open_wall(s.blocks)):
        _wall(m, sk, (x0, s.front), (x1, s.front), lo, floors, s.eave,
              "windows" if painted and x1 - x0 > 3.0 else "blank", (key + 0.13 * i) % 1.0,
              ground)  # fmt: skip
    for i, (x0, x1) in enumerate(open_wall(s.rear)):
        _wall(m, sk, (x1, s.back), (x0, s.back), lo, floors, s.eave, "windows",
              (key + 0.41 * i) % 1.0)  # fmt: skip
    _wall(m, sk, (s.a0, s.back), (s.a0, s.front), lo, floors, s.eave, "windows", key)
    _wall(m, sk, (s.a1, s.front), (s.a1, s.back), lo, floors, s.eave, "windows",
          (key + 0.5) % 1.0)  # fmt: skip
    ends = (((s.a0, s.back), (s.a0, s.front)), ((s.a1, s.front), (s.a1, s.back))) if s.along else (
        ((s.a1, s.back), (s.a0, s.back)), ((s.a0, s.front), (s.a1, s.front)))  # fmt: skip
    for (p, q), hip in zip(ends, s.hips, strict=True):
        if not hip:
            _gable(m, sk, p, q, s.eave, s.rise, key)
    _body_roof(m, sk, s)
    for q in s.quads:
        if q.kind[0] == "g" or s.level < 2:
            _quad(m, q, size)
    if s.level == 0:
        for p in s.porches:
            _porch(m, sk, p)
    return m.mesh(s, b.ground_y)
