"""Flat layouts of the recognized places (`geometry.places`), in the AC XZ plane: the line
markings of pitches and tracks at their real dimensions, the parts of a baseball diamond, and
parking stalls along aisles. Shapely geometry only; `geometry.places` drapes it on the terrain.

Dimensions (metres):
- **Soccer** (IFAB Laws of the Game, law 1): penalty area 16.5 x 40.32, goal area 5.5 x
  18.32, penalty mark 11, centre circle and penalty arc 9.15, corner arcs 1, lines 0.12, goals
  7.32 x 2.44. Fields shorter than 105 m (youth, school) scale the area and circle sizes by
  length / 105 (down to 0.55; Ontario Soccer's small-sided fields keep about these ratios).
- **Football** (CFL / NFL): yard lines every 5 yd (4.572 m), end zones 20 yd (CFL, fields of
  125 m and more) or 10 yd, goal posts 5.64 m wide with the crossbar at 3.05 m.
- **Baseball / softball** (MLB Official Rules 2.01, Softball Canada): bases 90 ft (27.43 m)
  or 60 ft (18.29 m) apart, pitching distance 60.5 ft (18.44 m) or 43-46 ft, batter's boxes
  4 x 6 ft, home plate 17 in; the infield arc 95 ft (28.96 m) from the pitcher's plate.
- **Tennis** (ITF): court 23.77 x 10.97 (singles 8.23), service lines 6.40 from the net, net
  posts 0.914 outside the doubles lines, courts 3.66 apart side by side.
- **Basketball** (FIBA): 28 x 15, three-point line 6.75, key 4.9 x 5.8, circles 1.8, the
  ring 1.575 in from the end line; small outdoor courts get a half court.
- **Running track** (World Athletics): inner edge straights 84.39 and radius 36.5 for 400 m,
  lanes 1.22, lines 0.05.
- **Parking** (Town of Oakville zoning by-law 2014-014, part 5: 2.7 x 5.7 m stalls, 6.7 m
  two-way aisles; Burlington 2.75 x 6.0): stalls 2.7 x 5.6 perpendicular to the aisle, lines
  0.10 wide.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import shapely

__all__ = [
    "Diamond",
    "Frame",
    "band_lanes",
    "basketball_lines",
    "corner_candidates",
    "diamond_parts",
    "football_lines",
    "frame_of",
    "home_plate",
    "parking_stalls",
    "soccer_lines",
    "stadium",
    "tennis_lines",
    "track_layout",
]

LINE_W = 0.12
TRACK_LINE_W = 0.05
LANE_W = 1.22
FT = 0.3048
YD = 0.9144


@dataclass(frozen=True)
class Frame:
    """An oriented rectangle: centre `c`, unit long axis `u`, short axis `v` (XZ), length
    `L` along `u` and width `W` along `v`."""

    c: np.ndarray
    u: np.ndarray
    v: np.ndarray
    L: float
    W: float

    def xz(self, local: np.ndarray) -> np.ndarray:
        p = np.asarray(local, float).reshape(-1, 2)
        return self.c + p[:, :1] * self.u + p[:, 1:] * self.v

    def local(self, xz: np.ndarray) -> np.ndarray:
        d = np.asarray(xz, float).reshape(-1, 2) - self.c
        return np.stack([d @ self.u, d @ self.v], axis=1)

    def line(self, pts, width: float = LINE_W) -> shapely.Geometry:
        return shapely.buffer(shapely.LineString(self.xz(pts)), width / 2, cap_style="flat")

    def ring(self, pts, width: float = LINE_W) -> shapely.Geometry:
        p = np.asarray(pts, float)
        return shapely.LinearRing(self.xz(p)).buffer(width / 2, join_style="mitre")

    def rect(self, x0: float, y0: float, x1: float, y1: float) -> shapely.Polygon:
        return shapely.Polygon(self.xz([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))


def frame_of(poly: shapely.Geometry) -> Frame:
    """The polygon's minimum rotated rectangle as a `Frame` (u along the longer side)."""
    rect = shapely.minimum_rotated_rectangle(poly)
    pts = np.asarray(rect.exterior.coords)[:4] if rect.geom_type == "Polygon" else None
    if pts is None:  # degenerate (a line or a point)
        c = np.asarray(poly.centroid.coords[0])
        return Frame(c, np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0, 0.0)
    e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if l2 > l1:
        e1, e2, l1, l2 = e2, e1, l2, l1
    u = e1 / max(l1, 1e-9)
    v = np.array([-u[1], u[0]])
    return Frame(pts.mean(axis=0), u, v, l1, l2)


def _arc(cx: float, cy: float, r: float, a0: float, a1: float, step_m: float = 0.5):
    n = max(4, int(abs(a1 - a0) * r / step_m) + 1)
    a = np.linspace(a0, a1, n)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], axis=1)


def _union(parts) -> shapely.Geometry:
    parts = [p for p in parts if p is not None and not p.is_empty]
    return shapely.union_all(parts) if parts else shapely.Polygon()


# --------------------------------------------------------------------------------------------
# Pitches
# --------------------------------------------------------------------------------------------


def soccer_lines(f: Frame) -> tuple[shapely.Geometry, list[tuple[np.ndarray, float, float]]]:
    """(the line markings, the goals as (centre XZ, width, height) facing +-u)."""
    hl, hw = f.L / 2 - LINE_W / 2, f.W / 2 - LINE_W / 2
    s = float(np.clip(f.L / 105.0, 0.55, 1.0))
    w = LINE_W
    parts = [f.ring([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]]), f.line([[0, -hw], [0, hw]])]
    parts.append(f.ring(_arc(0, 0, 9.15 * s, 0, 2 * math.pi)[:-1]))
    parts.append(shapely.Point(f.xz([[0, 0]])[0]).buffer(0.15))
    goals = []
    for side in (-1.0, 1.0):
        gx = side * hl
        for depth, width in ((16.5 * s, 40.32 * s), (5.5 * s, 18.32 * s)):
            width = min(width, 2 * hw - 2.0)
            x1 = gx - side * depth
            parts.append(f.line([[gx, -width / 2], [x1, -width / 2], [x1, width / 2],
                                 [gx, width / 2]], w))  # fmt: skip
        spot = gx - side * 11.0 * s
        parts.append(shapely.Point(f.xz([[spot, 0]])[0]).buffer(0.12))
        r = 9.15 * s
        cos0 = float(np.clip((16.5 * s - 11.0 * s) / r, -1, 1))
        a = math.acos(cos0)
        mid = 0.0 if side < 0 else math.pi
        parts.append(f.line(_arc(spot, 0, r, mid - a, mid + a), w))
        for sy in (-1.0, 1.0):  # corner arcs
            a0 = math.pi if side > 0 else 0.0
            a1 = a0 - sy * side * math.pi / 2
            parts.append(f.line(_arc(gx, sy * hw, 1.0, min(a0, a1), max(a0, a1)), w))
        gw, gh = (7.32, 2.44) if s > 0.8 else ((5.5, 1.83) if s > 0.62 else (3.66, 1.83))
        goals.append((f.xz([[side * f.L / 2, 0]])[0], gw, gh))
    return _union(parts), goals


def football_lines(f: Frame, canadian: bool | None = None):
    """(the line markings, the goal posts as (centre XZ, width, crossbar height))."""
    hl, hw = f.L / 2 - LINE_W / 2, f.W / 2 - LINE_W / 2
    if canadian is None:
        canadian = f.L >= 125.0
    zone = (20 * YD if canadian else 10 * YD) * min(1.0, f.L / (150 * YD if canadian else 120 * YD))
    goal = hl - zone
    parts = [f.ring([[-hl, -hw], [hl, -hw], [hl, hw], [-hl, hw]], 0.1)]
    step = 5 * YD * min(1.0, 2 * goal / ((110 if canadian else 100) * YD))
    n = int(round(2 * goal / step)) if step > 0 else 0
    for k in range(n + 1):
        x = -goal + k * (2 * goal / max(n, 1))
        parts.append(f.line([[x, -hw], [x, hw]], 0.1))
    post_x = goal if canadian else hl
    posts = [(f.xz([[sx * post_x, 0]])[0], 5.64, 3.05) for sx in (-1.0, 1.0)]
    return _union(parts), posts


def tennis_lines(f: Frame):
    """(line markings, nets as (centre XZ, length, unit direction along the net), the courts'
    rectangles, number of courts)."""
    cl, cw, sw = 23.77, 10.97, 8.23
    gap = 3.66
    n_across = max(1, int((f.W - 2.0 + gap) // (cw + gap)))
    n_along = max(1, int(f.L // (cl + 6.0)))
    parts, nets, courts = [], [], []
    for i in range(n_along):
        cx = -f.L / 2 + f.L * (i + 0.5) / n_along
        for j in range(n_across):
            cy = (j - (n_across - 1) / 2) * (cw + gap)
            x0, x1, y0, y1 = cx - cl / 2, cx + cl / 2, cy - cw / 2, cy + cw / 2
            courts.append(f.rect(x0, y0, x1, y1))
            parts.append(f.ring([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], 0.05))
            for sy in (-1, 1):
                parts.append(f.line([[x0, cy + sy * sw / 2], [x1, cy + sy * sw / 2]], 0.05))
            for sx in (-1, 1):
                parts.append(f.line([[cx + sx * 6.40, cy - sw / 2], [cx + sx * 6.40, cy + sw / 2]],
                                    0.05))  # fmt: skip
                parts.append(f.line([[cx + sx * cl / 2, cy], [cx + sx * (cl / 2 - 0.1), cy]],
                                    0.05))  # fmt: skip
            parts.append(f.line([[cx - 6.40, cy], [cx + 6.40, cy]], 0.05))
            nets.append((f.xz([[cx, cy]])[0], cw + 2 * 0.914, f.v.copy()))
    return _union(parts), nets, courts, n_along * n_across


def basketball_lines(f: Frame):
    """(line markings, hoops as (base of the pole XZ, unit direction into the court), the
    court rectangle)."""
    full = f.L >= 24.0
    cl = min(28.0, f.L - 1.0) if full else min(14.0, f.L - 0.5)
    cw = min(15.0, f.W - 1.0)
    s = float(np.clip(cw / 15.0, 0.6, 1.0))
    x0 = -cl / 2
    x1 = cl / 2
    parts = [f.ring([[x0, -cw / 2], [x1, -cw / 2], [x1, cw / 2], [x0, cw / 2]], 0.05)]
    ends = (-1.0, 1.0) if full else (-1.0,)
    if full:
        parts.append(f.line([[0, -cw / 2], [0, cw / 2]], 0.05))
        parts.append(f.ring(_arc(0, 0, 1.8 * s, 0, 2 * math.pi)[:-1], 0.05))
    hoops = []
    for side in ends:
        ex = side * cl / 2 if full else x0
        into = -side if full else 1.0
        rx = ex + into * 1.575 * s
        kx = ex + into * 5.8 * s
        kw = 4.9 * s / 2
        parts.append(f.line([[ex, -kw], [kx, -kw], [kx, kw], [ex, kw]], 0.05))
        parts.append(f.ring(_arc(kx, 0, 1.8 * s, 0, 2 * math.pi)[:-1], 0.05))
        r3 = 6.75 * s
        side_y = min(6.6 * s, cw / 2 - 0.5)
        a = math.asin(min(1.0, side_y / r3))
        mid = 0.0 if into > 0 else math.pi
        arc = _arc(rx, 0, r3, mid - a, mid + a)
        pts = np.concatenate([[[ex, arc[0, 1]]], arc, [[ex, arc[-1, 1]]]])
        parts.append(f.line(pts, 0.05))
        hoops.append((f.xz([[ex - into * 1.0, 0]])[0], into * f.u))
    return _union(parts), hoops, f.rect(x0, -cw / 2, x1, cw / 2)


# --------------------------------------------------------------------------------------------
# Baseball
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Diamond:
    home: np.ndarray  # XZ
    b: np.ndarray  # unit, home -> second base
    base_m: float
    pitch_m: float

    def at(self, along: float, across: float = 0.0) -> np.ndarray:
        n = np.array([-self.b[1], self.b[0]])
        return self.home + along * self.b + across * n

    def base(self, k: int) -> np.ndarray:
        """1, 2, 3: the bases."""
        a = self.base_m / math.sqrt(2)
        return self.at(a * (2 if k == 2 else 1), {1: -a, 2: 0.0, 3: a}[k])

    def foul_dir(self, side: int) -> np.ndarray:
        n = np.array([-self.b[1], self.b[0]])
        d = self.b - side * n
        return d / np.linalg.norm(d)


def home_plate(poly: shapely.Geometry) -> tuple[np.ndarray, np.ndarray, float] | None:
    """(home XZ, unit direction to centre field, reach of the polygon from home) when the
    polygon has one corner of 70-110 degrees whose two sides it lies between and are its
    longest (the fan of a mapped diamond: home plate at the apex, the foul lines its sides);
    None otherwise (a rectangle has four such corners)."""
    if poly.geom_type != "Polygon":
        return None
    ring = np.asarray(poly.simplify(1.5).exterior.coords)[:-1]
    if len(ring) < 3:
        return None
    cands = []
    allpts = np.asarray(poly.exterior.coords)
    for i in range(len(ring)):
        p, a, c = ring[i], ring[i - 1], ring[(i + 1) % len(ring)]
        d1, d2 = a - p, c - p
        n1, n2 = np.linalg.norm(d1), np.linalg.norm(d2)
        if n1 < 10.0 or n2 < 10.0:
            continue
        cosang = float(d1 @ d2 / (n1 * n2))
        ang = math.degrees(math.acos(np.clip(cosang, -1, 1)))
        if not 70.0 <= ang <= 110.0:
            continue
        bis = d1 / n1 + d2 / n2
        bis /= np.linalg.norm(bis)
        rel = allpts - p
        dist = np.linalg.norm(rel, axis=1)
        far = dist > 1.0
        cos_to = (rel[far] @ bis) / dist[far]
        if not len(cos_to) or cos_to.min() < math.cos(math.radians(ang / 2 + 12.0)):
            continue  # the polygon does not lie in this corner's wedge
        reach = float(dist.max())
        foul = min(n1, n2)  # home's two sides are the long foul lines
        if foul < 0.3 * reach:
            continue
        cands.append((foul, p.copy(), bis, reach))
    if not cands:
        return None
    cands.sort(key=lambda c: -c[0])
    if len(cands) > 1 and cands[1][0] > 0.77 * cands[0][0]:
        return None  # two or more corners alike (a rectangle): no clear home plate
    _, p, bis, reach = cands[0]
    return p, bis, reach


def corner_candidates(poly: shapely.Geometry) -> list[tuple[np.ndarray, np.ndarray]]:
    """(corner XZ, unit bisector into the polygon) of the polygon's minimum rotated
    rectangle: where home plate may be when the shape does not say."""
    f = frame_of(poly)
    out = []
    for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        corner = f.c + su * f.L / 2 * f.u + sv * f.W / 2 * f.v
        b = -(su * f.u + sv * f.v)
        out.append((corner, b / np.linalg.norm(b)))
    return out


def diamond_parts(d: Diamond, skinned: bool, foul_m: float):
    """(lines, dirt area, white bases/plate/rubber polygons) of a diamond. `skinned`: a dirt
    infield (else only the home circle, the mound and base cutouts)."""
    a = d.base_m
    big = a > 22.0
    parts = []
    for side in (-1, 1):
        end = d.home + d.foul_dir(side) * max(foul_m, a + 3.0)
        parts.append(shapely.buffer(shapely.LineString([d.home, end]), 0.05, cap_style="flat"))
    # batter's boxes 4 x 6 ft, 6 in off the plate
    bw, bl, gap = 4 * FT, 6 * FT, 0.15 + 0.43 / 2
    n = np.array([-d.b[1], d.b[0]])
    for side in (-1, 1):
        c = d.home + side * n * (gap + bw / 2)
        cs = [c + sx * n * bw / 2 + sy * d.b * bl / 2 for sx, sy in ((-1, -1), (1, -1), (1, 1),
                                                                      (-1, 1))]  # fmt: skip
        parts.append(shapely.LinearRing(cs).buffer(0.04, join_style="mitre"))
    lines = _union(parts)
    mound = d.at(d.pitch_m)
    home_r = 13 * FT if big else 3.0
    mound_r = 9 * FT if big else 2.4
    dirt = [shapely.Point(d.home).buffer(home_r), shapely.Point(mound).buffer(mound_r)]
    if skinned:
        if big:
            arc = shapely.Point(mound).buffer(95 * FT)
            wedge = shapely.Polygon([d.home, d.home + d.foul_dir(1) * 60 + d.b * 0,
                                     d.home + d.b * 60, d.home + d.foul_dir(-1) * 60])  # fmt: skip
            wedge = wedge.buffer(3 * FT)
            grass = shapely.Polygon([d.home, d.base(1), d.base(2), d.base(3)]).buffer(-3 * FT)
            infield = arc.intersection(wedge).difference(grass)
        else:
            infield = (
                shapely.Point(mound)
                .buffer(a * 1.05)
                .intersection(
                    shapely.Polygon(
                        [
                            d.home,
                            d.home + d.foul_dir(1) * 40,
                            d.home + d.b * 40,
                            d.home + d.foul_dir(-1) * 40,
                        ]
                    ).buffer(1.0)  # fmt: skip
                )
            )
        dirt.append(infield)
    else:
        for k in (1, 2, 3):
            dirt.append(shapely.Point(d.base(k)).buffer(1.8 if big else 1.2))
    whites = []
    for k in (1, 2, 3):
        p = d.base(k)
        whites.append(shapely.Point(p).buffer(0.19, cap_style="square"))
    pl = 0.43
    whites.append(shapely.Polygon([d.home + n * pl / 2, d.home - n * pl / 2,
                                   d.home - n * pl / 2 + d.b * pl / 2, d.home + d.b * pl,
                                   d.home + n * pl / 2 + d.b * pl / 2]))  # fmt: skip
    rub = d.at(d.pitch_m)
    whites.append(shapely.Polygon([rub + n * 0.3, rub - n * 0.3, rub - n * 0.3 + d.b * 0.15,
                                   rub + n * 0.3 + d.b * 0.15]))  # fmt: skip
    return lines, _union(dirt), _union(whites)


# --------------------------------------------------------------------------------------------
# Running tracks
# --------------------------------------------------------------------------------------------


def stadium(f: Frame, straight: float, r: float, n: int = 64) -> shapely.Polygon:
    """A stadium (two semicircles of radius `r` joined by straights of `straight`) in `f`."""
    a1 = np.linspace(-math.pi / 2, math.pi / 2, n)
    a2 = np.linspace(math.pi / 2, 3 * math.pi / 2, n)
    right = np.stack([straight / 2 + r * np.cos(a1), r * np.sin(a1)], axis=1)
    left = np.stack([-straight / 2 + r * np.cos(a2), r * np.sin(a2)], axis=1)
    return shapely.Polygon(f.xz(np.concatenate([right, left])))


def track_layout(f: Frame, centreline: bool = False):
    """A running track fitted to `f` (the track's outer edge, or with `centreline` its middle
    line): (band, infield, lane lines, lanes, standard 400 m?) or None if it is no oval."""
    if f.W < 30.0 or f.L < f.W * 1.1:
        return None
    standard = 160.0 <= f.L <= 200.0 and 80.0 <= f.W <= 100.0
    if standard:
        r_in, straight = 36.5, 84.39
        r_out = f.W / 2 if not centreline else None
        lanes = int(np.clip(round(((r_out or f.W / 2 + 3.6) - r_in) / LANE_W), 4, 8))
    else:
        lanes = 6 if f.W > 60 else 4
        r_mid = f.W / 2 - (0 if centreline else lanes * LANE_W / 2)
        r_in = r_mid - lanes * LANE_W / 2
        straight = f.L - f.W
        if r_in < 10.0:
            return None
    r_out = r_in + lanes * LANE_W
    inner = stadium(f, straight, r_in)
    outer = stadium(f, straight, r_out)
    band = outer.difference(inner)
    lines = []
    for k in range(lanes + 1):
        ring = stadium(f, straight, r_in + k * LANE_W).exterior
        lines.append(ring.buffer(TRACK_LINE_W / 2))
    # finish line across the lanes at the end of the home straight
    p0 = f.xz([[straight / 2, -r_in]])[0]
    p1 = f.xz([[straight / 2, -r_out]])[0]
    lines.append(shapely.buffer(shapely.LineString([p0, p1]), 0.025, cap_style="flat"))
    return band, inner, _union(lines), lanes, standard


def band_lanes(band: shapely.Geometry, inner: shapely.Geometry, width_m: float):
    """Lane lines for a photo-found track band: offsets of the infield's edge every lane width
    across the band (None when the band is narrower than two lanes)."""
    lanes = int(width_m // LANE_W)
    if lanes < 2:
        return None, 0
    lines = []
    edge = inner.exterior if inner.geom_type == "Polygon" else inner.boundary
    for k in range(lanes + 1):
        ring = shapely.buffer(shapely.Polygon(edge.coords), k * LANE_W, join_style="round")
        lines.append(ring.exterior.buffer(TRACK_LINE_W / 2))
    return _union(lines).intersection(band.buffer(0.05)), lanes


# --------------------------------------------------------------------------------------------
# Parking
# --------------------------------------------------------------------------------------------

STALL_W = 2.7
STALL_D = 5.6
AISLE_HALF = 3.35


def parking_stalls(
    lot: shapely.Geometry, aisles: list[np.ndarray], keep_out: shapely.Geometry | None = None,
    placed: list | None = None,
) -> tuple[shapely.Geometry, int]:  # fmt: skip
    """Stall lines along the aisles (XZ polylines) inside the lot: perpendicular to each
    aisle on both sides, every `STALL_W`, from the aisle's edge `STALL_D` deep, wherever the
    stall lies in the lot and off the other aisles, `keep_out` and stalls already laid out
    (aisles closer than two stall rows, bends). (lines, stall count). `placed` receives the
    stalls' rectangles (for parked cars, geometry.detail)."""
    if not aisles:
        return shapely.Polygon(), 0
    grid: dict[tuple[int, int], list] = {}

    def free(stall: shapely.Polygon) -> bool:
        c = np.asarray(stall.centroid.coords[0]) // 8.0
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for other in grid.get((int(c[0]) + dx, int(c[1]) + dz), ()):
                    if stall.intersection(other).area > 0.1 * stall.area:
                        return False
        grid.setdefault((int(c[0]), int(c[1])), []).append(stall)
        return True

    lanes = _union([shapely.buffer(shapely.LineString(a), AISLE_HALF - 0.05) for a in aisles])
    room = lot.buffer(-0.2)
    if keep_out is not None and not keep_out.is_empty:
        room = room.difference(keep_out)
    shapely.prepare(room)
    shapely.prepare(lanes)
    lines, stalls = [], 0
    for a in aisles:
        a = np.asarray(a, float)
        for p, q in zip(a[:-1], a[1:], strict=True):
            seg = q - p
            ln = float(np.linalg.norm(seg))
            if ln < STALL_W + 2.0:
                continue
            t = seg / ln
            n = np.array([-t[1], t[0]])
            k = int((ln - 2.0) // STALL_W)
            s0 = (ln - k * STALL_W) / 2
            for side in (-1.0, 1.0):
                ok_prev = False
                for i in range(k + 1):
                    s = s0 + i * STALL_W
                    base = p + t * s + side * n * AISLE_HALF
                    tip = base + side * n * STALL_D
                    stall = shapely.Polygon([base, tip, tip + t * STALL_W, base + t * STALL_W])
                    ok = (i < k and room.contains(stall)
                          and not lanes.intersects(stall.buffer(-0.3)) and free(stall))  # fmt: skip
                    if ok:
                        stalls += 1
                        if placed is not None:
                            placed.append(stall)
                    if ok or ok_prev:
                        lines.append(shapely.buffer(shapely.LineString([base, tip]), 0.05,
                                                    cap_style="flat"))  # fmt: skip
                    ok_prev = ok
    return _union(lines), stalls


ROW_MODULE = 2 * STALL_D + 2 * AISLE_HALF  # two rows nose to nose with their aisle: 17.9 m
ROW_SINGLE = STALL_D + 2 * AISLE_HALF  # one row and its aisle: 12.3 m
END_LANE_M = 7.0  # the cross lane left free at both ends of the rows


def lot_aisles(lot: shapely.Geometry, along: np.ndarray | None = None) -> list[np.ndarray]:
    """Aisle centrelines for a lot whose aisles are not mapped: straight lines along `along`
    (a unit XZ vector, e.g. from the photo; None: the lot's long side), one every `ROW_MODULE`
    across the lot so that `parking_stalls` puts a row on both sides of each, back to back
    with the next aisle's. A strip too narrow for that gets one aisle with a single row. The
    aisles stop `END_LANE_M` short of the lot's edge (the cross lanes)."""
    out: list[np.ndarray] = []
    for poly in (g for g in shapely.get_parts(lot) if g.geom_type == "Polygon"):
        if poly.area < 150.0:
            continue
        u = frame_of(poly).u if along is None else np.asarray(along, float)
        u = u / max(float(np.linalg.norm(u)), 1e-9)
        v = np.array([-u[1], u[0]])
        c = np.asarray(poly.centroid.coords[0])
        loc = (np.asarray(poly.exterior.coords) - c) @ np.stack([u, v], axis=1)
        (u0, v0), (u1, v1) = loc.min(axis=0), loc.max(axis=0)
        width = v1 - v0
        n = int(width // ROW_MODULE)
        rest = width - n * ROW_MODULE
        if n == 0 and width < ROW_SINGLE:
            continue
        if n == 0:  # one row along the first edge, the aisle beside it
            at = [v0 + STALL_D + AISLE_HALF + 0.3]
        elif rest >= ROW_SINGLE + 0.5:  # and a last single row backing on the last module
            s = v0 + (rest - ROW_SINGLE) / 2
            at = [s + ROW_MODULE * (k + 0.5) for k in range(n)]
            at.append(s + n * ROW_MODULE + STALL_D + AISLE_HALF)
        else:
            at = [v0 + rest / 2 + ROW_MODULE * (k + 0.5) for k in range(n)]
        room = poly.buffer(-END_LANE_M if n else -1.0)
        for a in at:
            ln = shapely.LineString([c + u * (u0 - 1.0) + v * a, c + u * (u1 + 1.0) + v * a])
            for part in shapely.get_parts(ln.intersection(room)):
                if part.geom_type == "LineString" and part.length >= 3 * STALL_W + 2.0:
                    out.append(np.asarray(part.coords))
    return out
