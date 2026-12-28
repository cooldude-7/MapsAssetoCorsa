"""Parked cars: plain, unbranded shapes on driveways and in parking lots.

`build_car` makes one of five kinds (`KINDS`) from a few numbers: a smooth lower body lofted
through cross-sections, a cabin with its glass, wheels and lights; about 290 triangles. No real
car was measured or copied; the sizes are the middle of each class.

`driveway_spots` and `lot_spots` say where cars stand. A spot leaves room for a real car of its
class (`ROOM`: 5.0 x 2.0 m, pickups 5.9 x 2.1 m) wholly on the driveway or in the painted
stall, off the road, the sidewalk and every other thing it is told to avoid. The shares are
ASSUMED: what one sees on a weekday afternoon, not a count.

**data/acmg_parked.json** lists every parked car, so that a script can hide ours and put others
in their places:

    {"version": 1, "cars": [{"x", "y", "z", "heading_deg", "pitch_deg", "roll_deg",
                             "kind", "place", "mesh"}]}

- `x, y, z`: AC world metres, on the ground under the middle of the car.
- `heading_deg`: where its front points, 0 = -Z (north), clockwise seen from above (90 = +X).
- `pitch_deg`: positive nose up. `roll_deg`: positive right side down.
- `kind`: sedan, suv, pickup, minivan or hatchback. `place`: driveway, lot or street.
- `mesh`: the KN5 mesh that holds this car, always named `acmg_parked_<nnnn>`. Such a mesh has
  only parked cars in it, so hiding every `acmg_parked_` mesh hides all of them and nothing
  else (`acmg_parked_far_<nnn>` are the simple shapes seen from far away,
  `geometry.parked_cars`). Their hidden collision boxes are the `1WALL_parked_<nnn>` meshes.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import shapely

from driftmaps.geometry.buildings import _u01
from driftmaps.geometry.detail.kit import PARTS, Frame, Kit
from driftmaps.geometry.primitives import MeshData

__all__ = [
    "COLOURS",
    "KINDS",
    "MESH_PREFIX",
    "ROOM",
    "Spot",
    "build_car",
    "car_mesh",
    "collision_box",
    "driveway_spots",
    "lot_spots",
    "parked_json",
]

MESH_PREFIX = "acmg_parked_"
FAR_PREFIX = "acmg_parked_far_"
WALL_PREFIX = "1WALL_parked_"
PARKED_FILE = "acmg_parked.json"


@dataclass(frozen=True)
class CarShape:
    """Metres; x along the car from the front (0) to the rear (`length`)."""

    length: float
    width: float
    height: float
    hood: float  # height of the front edge of the hood
    belt: float  # height of the body under the side windows
    tail: float  # height of the trunk lid or tailgate
    screen: tuple[float, float]  # windshield: foot and top
    back: tuple[float, float]  # rear window: top and foot
    axles: tuple[float, float]
    wheel: float  # wheel radius
    clearance: float = 0.2
    pillars: tuple[float, ...] = ()  # between the side windows
    bed: float = 0.0  # a pickup's box starts here


KINDS: dict[str, CarShape] = {
    "sedan": CarShape(4.75, 1.82, 1.45, 0.81, 0.98, 1.07, (1.35, 2.15), (3.45, 4.2),
                      (0.92, 3.68), 0.33, 0.17, (2.75,)),
    "hatchback": CarShape(4.25, 1.79, 1.49, 0.84, 1.00, 1.04, (1.2, 1.95), (3.6, 4.12),
                          (0.86, 3.46), 0.32, 0.17, (2.6,)),
    "suv": CarShape(4.65, 1.88, 1.70, 1.00, 1.13, 1.14, (1.25, 1.95), (4.05, 4.5),
                    (0.9, 3.62), 0.36, 0.21, (2.7, 3.55)),
    "minivan": CarShape(4.95, 1.95, 1.76, 0.94, 1.09, 1.12, (0.95, 2.0), (4.55, 4.85),
                        (0.95, 3.98), 0.35, 0.18, (2.75, 3.75)),
    "pickup": CarShape(5.75, 2.0, 1.95, 1.17, 1.28, 1.30, (1.55, 2.2), (3.72, 3.95),
                       (1.0, 4.65), 0.41, 0.27, (3.0,), 4.0),
}  # fmt: skip
ROOM = {k: ((5.9, 2.1) if k == "pickup" else (5.0, 2.0)) for k in KINDS}
# ASSUMED: what stands on an Ontario suburban street, and the colours cars are sold in.
_KIND_SHARE = (("suv", 42), ("sedan", 26), ("pickup", 12), ("hatchback", 11), ("minivan", 9))
COLOURS = (("car_white", 27), ("car_black", 21), ("car_grey", 20), ("car_silver", 11),
           ("car_blue", 9), ("car_red", 7), ("car_green", 2), ("car_brown", 2),
           ("car_beige", 1))  # fmt: skip
DRIVEWAY_SHARE = 0.42
LOT_SHARE = 0.34


def _pick(table, u: float) -> str:
    total = sum(w for _, w in table)
    for name, w in table:
        u -= w / total
        if u < 0:
            return name
    return table[-1][0]


def _body_rows(c: CarShape) -> list[list[tuple[float, float, float]]]:
    """Cross-sections of the lower body as rows from the sill to the middle of the top, for
    the right-hand side; each row runs from the front of the car to its rear."""
    ln, w = c.length, 0.5 * c.width
    s0, s1 = c.screen[0], c.back[1]
    if c.bed:
        s1 = c.bed
    s1 = min(s1, ln - 0.15)
    s2 = max(ln - 0.28, 0.5 * (s1 + ln - 0.07))
    # (x, half width factor, height of the top there)
    st = [
        (0.0, 0.80, c.hood - 0.14), (0.10, 0.90, c.hood - 0.03), (0.38, 0.985, c.hood + 0.04),
        (s0, 1.0, c.belt - 0.02), (0.5 * (s0 + s1), 1.0, c.belt), (s1, 1.0, max(c.belt, c.tail)),
        (s2, 0.985, c.tail), (ln - 0.07, 0.93, c.tail - 0.04), (ln, 0.86, c.tail - 0.16),
    ]  # fmt: skip
    if c.bed:
        st[5] = (s1, 1.0, c.tail)
    levels = []
    for x, f, top in st:
        hw = w * f
        y0 = c.clearance + (0.10 if x in (0.0, ln) else 0.0)
        shoulder = top - 0.10
        levels.append([(x, y0, hw - 0.07), (x, y0 + 0.42 * (shoulder - y0), hw),
                       (x, shoulder, hw - 0.025), (x, top, hw - 0.14), (x, top + 0.02, 0.0)])
    return [[s[k] for s in levels] for k in range(5)]


def build_car(kind: str, colour: str) -> Kit:
    """A car around the origin: front towards -Z, right side towards +X, y = 0 the ground."""
    c = KINDS[kind]
    kit = Kit()
    half = 0.5 * c.length

    def at(x: float, y: float, side: float):
        return (side, y, x - half)

    # Lower body: the right-hand skin, the same mirrored, and the closed ends.
    rows = _body_rows(c)
    right = [[at(x, y, z) for x, y, z in reversed(r)] for r in rows]
    left = [[at(x, y, -z) for x, y, z in r] for r in rows]
    kit.shell(right, colour)
    kit.shell(left, colour)
    for end in (0, -1):
        prof = [r[end] for r in rows]
        ring = [at(x, y, z) for x, y, z in prof] + [at(x, y, -z) for x, y, z in prof[-2::-1]]
        kit.flat(ring if end else ring[::-1], colour)
    under = [r for r in rows[0]]
    kit.flat([at(under[0][0], c.clearance + 0.02, -0.8), at(under[0][0], c.clearance + 0.02, 0.8),
              at(under[-1][0], c.clearance + 0.02, 0.8),
              at(under[-1][0], c.clearance + 0.02, -0.8)], "underbody")  # fmt: skip

    # Cabin: windshield, roof, rear window and sides, glass a little proud of the paint.
    lo = 0.5 * c.width - 0.13
    hi = lo - (0.20 if kind != "pickup" else 0.15)
    yb, yt = c.belt - 0.03, c.height
    s0, s1, b0, b1 = c.screen[0], c.screen[1], c.back[0], c.back[1]
    foot = [(s0, yb, lo), (b1, max(yb, (c.tail - 0.03) if not c.bed else yb), lo)]
    top = [(s1, yt - 0.06, hi), (b0, yt - 0.06, hi)]
    mid = 0.5 * (s1 + b0)
    # Roof: two smooth rows from the drip rail to the centre.
    r_rows = [[at(b0, yt - 0.06, hi), at(mid, yt - 0.04, hi + 0.01), at(s1, yt - 0.06, hi)],
              [at(b0, yt - 0.01, hi - 0.16), at(mid, yt, hi - 0.16), at(s1, yt - 0.01, hi - 0.16)],
              [at(b0, yt, 0.0), at(mid, yt + 0.015, 0.0), at(s1, yt, 0.0)]]  # fmt: skip
    kit.shell(r_rows, colour)
    kit.shell([[(-x, y, z) for x, y, z in r[::-1]] for r in r_rows], colour)

    def glazed(a, b, d, e, margins, tile: str = "glass") -> None:
        """A flat panel a-b-d-e (counter-clockwise from outside) of paint with glass on it."""
        q = [np.array(v, float) for v in (a, b, d, e)]
        kit.flat([tuple(v) for v in q], colour)
        n = np.cross(q[1] - q[0], q[3] - q[0])
        n /= np.linalg.norm(n)
        (u0, u1), (v0, v1) = margins

        def on(u, v):
            p = (1 - v) * ((1 - u) * q[0] + u * q[1]) + v * ((1 - u) * q[3] + u * q[2])
            return tuple(p + 0.006 * n)

        kit.flat([on(u0, v0), on(u1, v0), on(u1, v1), on(u0, v1)], tile)

    fa, fb = foot
    ta, tb = top
    # Windshield (outside is the front) and rear window.
    glazed(at(fa[0], fa[1], lo), at(fa[0], fa[1], -lo), at(ta[0], ta[1], -hi), at(ta[0], ta[1], hi),
           ((0.05, 0.95), (0.06, 0.95)))  # fmt: skip
    glazed(at(fb[0], fb[1], -lo), at(fb[0], fb[1], lo), at(tb[0], tb[1], hi), at(tb[0], tb[1], -hi),
           ((0.07, 0.93), (0.15, 0.92)))  # fmt: skip
    # Close the small steps between the sloped screens and the roof crown.
    for t, sgn in ((ta, 1), (tb, -1)):
        q = [at(t[0], t[1], sgn * hi), at(t[0], t[1], -sgn * hi),
             at(t[0], yt - 0.01, -sgn * (hi - 0.16)), at(t[0], yt, 0.0),
             at(t[0], yt - 0.01, sgn * (hi - 0.16))]  # fmt: skip
        kit.flat(q, colour)
    # Sides: a painted panel, then one pane per door.
    for sgn in (1, -1):
        a, b = at(fb[0], fb[1], sgn * lo), at(fa[0], fa[1], sgn * lo)
        d, e = at(ta[0], ta[1], sgn * hi), at(tb[0], tb[1], sgn * hi)
        kit.flat([a, b, d, e] if sgn > 0 else [b, a, e, d], colour)
        cuts = [None, *c.pillars, None]
        for i in range(len(cuts) - 1):
            def edge(v: float, x_lo, x_hi, k: float) -> float:
                return x_lo + (x_hi - x_lo) * v if k == 0 else k

            pts = []
            for v in (0.10, 0.88):
                front = edge(v, fa[0], ta[0], 0) + 0.13 if cuts[i] is None else cuts[i] + 0.045
                rear = (edge(v, fb[0], tb[0], 0) - 0.14 if cuts[i + 1] is None
                        else cuts[i + 1] - 0.045)  # fmt: skip
                y = (1 - v) * yb + v * ta[1]
                off = (1 - v) * lo + v * hi + 0.012
                pts.append((at(rear, y, sgn * off), at(front, y, sgn * off)))
            q = [pts[0][0], pts[0][1], pts[1][1], pts[1][0]]
            kit.flat(q if sgn > 0 else [q[1], q[0], q[3], q[2]], "glass")

    if c.bed:  # the box: a dark well behind the cab with painted rails around it
        w = 0.5 * c.width - 0.16
        y = c.tail + 0.026
        kit.flat([at(c.length - 0.12, y, -w), at(c.length - 0.12, y, w), at(c.bed + 0.08, y, w),
                  at(c.bed + 0.08, y, -w)], "trim_black")  # fmt: skip

    # Wheels: a dark arch on the body and the wheel's face just outside it.
    for ax in c.axles:
        for sgn in (1, -1):
            f = Frame(sgn * (0.5 * c.width - 0.005), ax - half, (0.0, -float(sgn)),
                      (float(sgn), 0.0))  # fmt: skip
            r = c.wheel
            _disc(kit, f, r + 0.02, r + 0.065, 0.004, None, flat_below=c.clearance + 0.02)
            _disc(kit, f, r, r, 0.02, "wheel")
            _tread(kit, f, r, 0.02, -0.2)

    fittings(kit, kind, colour)
    return kit


def fittings(kit: Kit, kind: str, colour: str) -> None:
    """Lights, grille, plate, bumpers and mirrors."""
    c = KINDS[kind]
    half, lo, s0 = 0.5 * c.length, 0.5 * c.width - 0.13, c.screen[0]
    front, rear = Frame(0.0, -half, (-1.0, 0.0), (0.0, -1.0)), Frame(0.0, half, (1.0, 0.0),
                                                                     (0.0, 1.0))  # fmt: skip
    wf, wr = 0.40 * c.width, 0.43 * c.width
    yh = c.hood - 0.27
    for sgn in (1, -1):
        x0, x1 = sorted((sgn * (wf - 0.36), sgn * (wf - 0.03)))
        kit.rect(front, x0, yh - 0.02, x1, yh + 0.11, 0.01, "chrome")
        x0, x1 = sorted((sgn * (wr - 0.30 if not c.bed else wr - 0.16), sgn * (wr - 0.03)))
        kit.rect(rear, x0, c.tail - 0.46, x1, c.tail - 0.28, 0.01, "tail")
    kit.rect(front, -wf + 0.42, yh - 0.10, wf - 0.42, yh + 0.09, 0.01, "trim_black")
    kit.rect(front, -wf + 0.12, c.clearance + 0.12, wf - 0.12, yh - 0.17, 0.01, "trim_black")
    kit.rect(rear, -wr + 0.06, c.clearance + 0.12, wr - 0.06, c.clearance + 0.26, 0.01,
             "trim_black")  # fmt: skip
    kit.rect(rear, -0.16, c.tail - 0.50, 0.16, c.tail - 0.34, 0.012, "white")
    # Mirrors.
    for sgn in (1, -1):
        f = Frame(0.0, 0.0, (1.0, 0.0), (0.0, 1.0))
        x0, x1 = sorted((sgn * (lo + 0.02), sgn * (lo + 0.22)))
        z = s0 + 0.42 - half
        kit.box(f, x0, x1, c.belt + 0.03, c.belt + 0.16, z - 0.07, z + 0.05, colour, "fkrlt")


_SIDES = 10


def _disc(kit: Kit, f: Frame, y: float, r: float, z: float, tile: str | None,
          flat_below: float | None = None) -> None:  # fmt: skip
    """A disc facing outwards with its middle `y` up: a wheel's face or, dark, its arch."""
    from driftmaps.ac.model_textures import tile_uv

    pts, uvs = [], []
    if tile is None:  # the arch: only its upper half shows around the wheel
        for k in range(7):
            a = math.pi * k / 6
            pts.append(f.at(r * math.cos(a), y + r * math.sin(a), z))
        pts += [f.at(-r, flat_below or y, z), f.at(r, flat_below or y, z)]
        kit.flat(pts, "underbody")
        return
    u0, v0, u1, v1 = tile_uv(tile)
    for k in range(_SIDES):
        a = 2 * math.pi * (k + 0.5) / _SIDES
        cx, cy = math.cos(a), math.sin(a)
        pts.append(f.at(r * cx, y + r * cy, z))
        uvs.append((0.5 * (u0 + u1) + 0.49 * (u1 - u0) * cx,
                    0.5 * (v0 + v1) - 0.49 * (v1 - v0) * cy))  # fmt: skip
    kit.poly(PARTS, pts, uvs)


def _tread(kit: Kit, f: Frame, r: float, z0: float, z1: float) -> None:
    """The part of the tyre seen below the body."""
    ang = [math.pi * v for v in (1.2, 1.5, 1.8)]
    for a, b in zip(ang[:-1], ang[1:], strict=True):
        p, q = (r * math.cos(a), r + r * math.sin(a)), (r * math.cos(b), r + r * math.sin(b))
        kit.flat([f.at(p[0], p[1], z1), f.at(q[0], q[1], z1), f.at(q[0], q[1], z0),
                  f.at(p[0], p[1], z0)], "tire")  # fmt: skip


# --------------------------------------------------------------------------------------------
# Where they stand
# --------------------------------------------------------------------------------------------


@dataclass
class Spot:
    """One parked car. Angles as in data/acmg_parked.json (module notes)."""

    x: float
    y: float
    z: float
    heading_deg: float
    pitch_deg: float
    roll_deg: float
    kind: str
    colour: str
    place: str
    mesh: str = ""

    def rotation(self) -> np.ndarray:
        """Row-vector rotation from the car's frame (front -Z, right +X) to the world."""
        h, p, r = (math.radians(v) for v in (self.heading_deg, self.pitch_deg, self.roll_deg))
        ch, sh, cp, sp, cr, sr = (f(a) for a in (h, p, r) for f in (math.cos, math.sin))
        roll = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]])  # right side down
        pitch = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])  # nose (-Z) up
        yaw = np.array([[ch, 0.0, sh], [0.0, 1.0, 0.0], [-sh, 0.0, ch]])
        return roll @ pitch @ yaw

    def footprint(self) -> shapely.Polygon:
        return room_polygon(np.array([self.x, self.z]), self.heading_deg, self.kind)


def room_polygon(xz: np.ndarray, heading_deg: float, kind: str) -> shapely.Polygon:
    """The ground a real car of that kind needs (`ROOM`)."""
    h = math.radians(heading_deg)
    f, r = np.array([math.sin(h), -math.cos(h)]), np.array([math.cos(h), math.sin(h)])
    ln, w = ROOM[kind]
    return shapely.Polygon([xz + a * ln / 2 * f + b * w / 2 * r
                            for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])  # fmt: skip


def pavement_height(meshes: Sequence[MeshData], ground: Callable[[np.ndarray], np.ndarray]
                    ) -> Callable[[np.ndarray], np.ndarray]:  # fmt: skip
    """`ground`, or the top of the pavement `meshes` where they cover a point: driveways and
    lots lie several centimetres above the terrain, and a car stands on them."""
    tris = [np.asarray(m.positions, np.float64)[np.asarray(m.triangles)] for m in meshes]
    t = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
    tree = shapely.STRtree(shapely.polygons(t[:, :, [0, 2]])) if len(t) else None

    def height(xz: np.ndarray) -> np.ndarray:
        xz = np.atleast_2d(xz)
        y = np.array(ground(xz), np.float64)
        if tree is None:
            return y
        top = np.full(len(xz), -np.inf)
        i, j = tree.query(shapely.points(xz), predicate="intersects")
        a, u, v = t[j, 0], t[j, 1] - t[j, 0], t[j, 2] - t[j, 0]
        det = u[:, 0] * v[:, 2] - v[:, 0] * u[:, 2]
        ok = np.abs(det) > 1e-9
        i, a, u, v, det = i[ok], a[ok], u[ok], v[ok], det[ok]
        dx, dz = xz[i, 0] - a[:, 0], xz[i, 1] - a[:, 2]
        s, r = (dx * v[:, 2] - dz * v[:, 0]) / det, (dz * u[:, 0] - dx * u[:, 2]) / det
        h = a[:, 1] + s * u[:, 1] + r * v[:, 1]
        ok = np.abs(h - y[i]) < 0.8  # not a deck or another level
        np.maximum.at(top, i[ok], h[ok])
        return np.where(np.isfinite(top), top, y)

    return height


def _settle(xz: np.ndarray, heading: float, kind: str, ground) -> tuple[float, float, float] | None:
    """(y, pitch, roll) of a car standing on the ground, or None on uneven ground."""
    h = math.radians(heading)
    f, r = np.array([math.sin(h), -math.cos(h)]), np.array([math.cos(h), math.sin(h)])
    a, b = 0.29 * KINDS[kind].length, 0.42 * KINDS[kind].width
    pts = np.array([xz + s * a * f + t * b * r for s in (1, -1) for t in (1, -1)])
    y = np.asarray(ground(pts), np.float64)
    if not np.all(np.isfinite(y)):
        return None
    fr, fl, rr, rl = y
    pitch = math.degrees(math.atan2(0.5 * (fr + fl - rr - rl), 2 * a))
    roll = math.degrees(math.atan2(0.5 * (fl + rl - fr - rr), 2 * b))
    if abs(pitch) > 9.0 or abs(roll) > 6.0 or abs(fr + rl - fl - rr) > 0.2:
        return None
    return float(y.mean()), pitch, roll


def _spot(xz, heading, key, place, ground) -> Spot | None:
    kind = _pick(_KIND_SHARE, _u01(*key, "kind"))
    s = _settle(xz, heading, kind, ground)
    if s is None:
        return None
    return Spot(float(xz[0]), s[0], float(xz[1]), heading % 360.0, s[1], s[2], kind,
                _pick(COLOURS, _u01(*key, "colour")), place)  # fmt: skip


def heading_of(d: np.ndarray) -> float:
    return math.degrees(math.atan2(float(d[0]), -float(d[1]))) % 360.0


def driveway_spots(garages: Iterable[tuple[str, np.ndarray, np.ndarray, float]],
                   driveways: shapely.Geometry, avoid: shapely.Geometry,
                   ground: Callable[[np.ndarray], np.ndarray], seed: object
                   ) -> list[Spot]:  # fmt: skip
    """Cars in front of garage doors: (key, middle of the door XZ, direction out, door width).
    `driveways`: their pavement; `avoid`: roads, sidewalks, porches, buildings."""
    out: list[Spot] = []
    shapely.prepare(driveways)
    shapely.prepare(avoid)
    for key, door, n, width in garages:
        across = np.array([-n[1], n[0]])
        lanes = (-1.28, 1.28) if width > 4.0 else (0.0,)
        for i, off in enumerate(lanes):
            k = (seed, key, i)
            if _u01(*k, "parked") >= DRIVEWAY_SHARE * (1.0 if len(lanes) == 1 else 0.8):
                continue
            nose_in = _u01(*k, "in") < 0.8
            for back in (0.9 + 1.2 * _u01(*k, "back"), 0.7):
                kind = _pick(_KIND_SHARE, _u01(*k, "kind"))
                c = door + n * (back + ROOM[kind][0] / 2) + across * off
                h = heading_of(-n if nose_in else n) + 3.0 * (_u01(*k, "skew") - 0.5)
                room = room_polygon(c, h, kind)
                if not driveways.contains(room.buffer(-0.12)) or avoid.intersects(room):
                    continue
                s = _spot(c, h, k, "driveway", ground)
                if s is not None and all(not s.footprint().intersects(o.footprint())
                                         for o in out[-3:]):  # fmt: skip
                    out.append(s)
                    break
    return out


def lot_spots(stalls: Sequence[shapely.Polygon], avoid: shapely.Geometry,
              ground: Callable[[np.ndarray], np.ndarray], seed: object,
              share: float = LOT_SHARE) -> list[Spot]:  # fmt: skip
    """Cars in painted stalls (base, tip, tip, base: the aisle side first). Fuller towards
    one end of a lot, as near a shop's door."""
    out: list[Spot] = []
    shapely.prepare(avoid)
    for st in stalls:
        q = np.asarray(st.exterior.coords)[:4]
        c = q.mean(axis=0)
        key = (seed, round(float(c[0]), 1), round(float(c[1]), 1))
        wave = 0.5 + 0.5 * math.sin(c[0] / 23.0 + 1.7 * math.sin(c[1] / 31.0))
        if _u01(*key, "stall") >= share * (0.45 + 1.1 * wave):
            continue
        d = 0.5 * (q[1] + q[2]) - 0.5 * (q[0] + q[3])
        d /= max(float(np.hypot(*d)), 1e-9)
        nose_in = _u01(*key, "in") < 0.82
        kind = _pick(_KIND_SHARE, _u01(*key, "kind"))
        depth = float(np.hypot(*(0.5 * (q[1] + q[2]) - 0.5 * (q[0] + q[3]))))
        shift = 0.5 * (depth - ROOM[kind][0]) - 0.15  # up to the end of the stall
        p = c + d * min(0.25, shift)
        h = heading_of(d if nose_in else -d) + 2.0 * (_u01(*key, "skew") - 0.5)
        s = _spot(p, h, key, "lot", ground)
        if s is not None and not avoid.intersects(s.footprint()):
            out.append(s)
    return out


# --------------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------------

_CACHE: dict[tuple[str, str], MeshData] = {}


def car_mesh(s: Spot) -> MeshData:
    """The car of a spot in world space."""
    key = (s.kind, s.colour)
    if key not in _CACHE:
        _CACHE[key] = build_car(*key).mesh(PARTS)
    m = _CACHE[key]
    r = s.rotation()
    return MeshData(m.positions @ r + (s.x, s.y, s.z), m.normals @ r, m.uvs, m.tangents @ r,
                    m.indices)  # fmt: skip


def collision_box(s: Spot) -> MeshData:
    """A simple closed box a car can hit: the body without the cabin's slope."""
    c = KINDS[s.kind]
    kit = Kit()
    w, h = 0.5 * c.width, 0.5 * c.length
    kit.box(Frame(0.0, 0.0, (1.0, 0.0), (0.0, 1.0)), -w, w, 0.02, c.height, -h, h, "black",
            "rltfk")  # fmt: skip
    m = kit.mesh(PARTS)
    r = s.rotation()
    return MeshData(m.positions @ r + (s.x, s.y, s.z), m.normals @ r, m.uvs, m.tangents @ r,
                    m.indices)  # fmt: skip


def parked_json(spots: Sequence[Spot]) -> dict:
    """The content of data/acmg_parked.json (module notes)."""
    return {
        "version": 1,
        "cars": [
            {"x": round(s.x, 3), "y": round(s.y, 3), "z": round(s.z, 3),
             "heading_deg": round(s.heading_deg, 2), "pitch_deg": round(s.pitch_deg, 2),
             "roll_deg": round(s.roll_deg, 2), "kind": s.kind, "place": s.place, "mesh": s.mesh}
            for s in spots
        ],
    }  # fmt: skip
