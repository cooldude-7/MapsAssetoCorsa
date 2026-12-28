"""The parked car seen from close by: `cars.CarShape` with a rounded body, a curved cabin with
fitted panes, round wheels and door seams, about 1,400 triangles. `cars.build_car` (300) is the
same car from farther away: both have the same size, colours and lights in the same places."""

from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from driftmaps.ac.model_textures import tile_uv
from driftmaps.geometry.detail import cars as C
from driftmaps.geometry.detail.kit import PARTS, Frame, Kit

__all__ = ["fine_car"]

_WHEEL_SIDES = 18
# From the front end: (metres back, half width factor, height of the hood's edge there).
_NOSE = ((0.0, 0.80, -0.16), (0.03, 0.865, -0.10), (0.08, 0.905, -0.055), (0.17, 0.945, -0.02),
         (0.34, 0.98, 0.02), (0.62, 0.997, 0.055))  # fmt: skip
_TAIL = ((0.0, 0.86, -0.16), (0.025, 0.90, -0.09), (0.07, 0.93, -0.045), (0.15, 0.962, -0.015),
         (0.30, 0.985, 0.0))  # fmt: skip


def _stations(c: C.CarShape) -> list[tuple[float, float, float]]:
    """(x, half width factor, height of the lower body's top) from front to rear."""
    ln = c.length
    s0, s1 = c.screen[0], min(c.bed or c.back[1], ln - 0.4)
    keys = [(x, f, c.hood + h) for x, f, h in _NOSE if x < s0 - 0.1]
    keys += [(s0, 1.0, c.belt - 0.02), (0.5 * (s0 + s1), 1.0, c.belt),
             (s1, 1.0, c.tail if c.bed else max(c.belt, c.tail))]  # fmt: skip
    keys += [(ln - x, f, c.tail + h) for x, f, h in reversed(_TAIL) if ln - x > s1 + 0.05]
    k = np.array(keys)
    xs = sorted({round(float(v), 3) for v in [*k[:, 0], *np.linspace(0.62, ln - 0.3, 9)]})
    width, top = PchipInterpolator(k[:, 0], k[:, 1]), PchipInterpolator(k[:, 0], k[:, 2])
    return [(x, float(width(x)), float(top(x))) for x in xs]


def _skin(c: C.CarShape, x: float, f: float, top: float) -> list[tuple[float, float]]:
    """(height, half width) from the sill up over the shoulder to the middle of the top."""
    w = 0.5 * c.width * f
    y0 = c.clearance + 0.10 * max(0.0, 1.0 - min(x, c.length - x) / 0.25)
    h = top - 0.09 - y0
    side = [(y0 + k * h, w - d) for k, d in ((0.0, 0.075), (0.16, 0.022), (0.45, 0.0),
                                             (0.78, 0.006), (1.0, 0.03))]  # fmt: skip
    return [*side, (top - 0.03, w - 0.075), (top - 0.004, w - 0.15), (top + 0.02, 0.0)]


def _cabin(c: C.CarShape, pickup: bool):
    """S(u, t): the cabin's skin around (u 0-4: windshield, left side, rear, right side) and up
    (t 0-1), points of the car's own frame."""
    half = 0.5 * c.length
    lo = 0.5 * c.width - 0.125
    hi = lo - (0.15 if pickup else 0.20)
    yb, yt = c.belt - 0.035, c.height - 0.055
    s0, s1, b0, b1 = c.screen[0], c.screen[1], c.back[0], c.back[1]
    yr = yb if c.bed else max(yb, c.tail - 0.035)
    round_m = 0.10  # the screens are curved: the pillars stand this far behind their middles

    def point(u: float, t: float) -> np.ndarray:
        bow = 0.035 * math.sin(math.pi * t)
        w = lo + (hi - lo) * t + 0.4 * bow
        front, rear = s0 + (s1 - s0) * t - bow, b1 + (b0 - b1) * t + (0.3 if pickup else 1.0) * bow
        k, v = int(u) % 4, u - math.floor(u)
        if k in (0, 2):
            z = 1.0 - 2.0 * v
            x = front + round_m * z * z if k == 0 else rear - round_m * z * z
            side = w * z * (1.0 - 0.05 * z * z) * (1 if k == 0 else -1)
            back = k == 2
        else:
            s = v if k == 1 else 1.0 - v
            x = (front + round_m) + (rear - front - 2.0 * round_m) * s
            side = (-1 if k == 1 else 1) * w * (0.95 + 0.05 * math.sin(math.pi * s) ** 0.5)
            back = s > 0.6
        foot = yr if back and k == 2 else yb + (yr - yb) * max(0.0, (x - 0.5 * (s0 + b1)) / (
            0.5 * (b1 - s0)))  # fmt: skip
        return np.array([side, foot + (yt - foot) * t, x - half])

    return point


def _pane(kit: Kit, skin, us, ts, colour: str = "glass", out: float = 0.007) -> None:
    """A piece of the cabin's skin a little proud of it."""
    rows = []
    for t in ts:
        row = []
        for u in us:
            e = 0.01
            n = np.cross(skin(min(u + e, 3.9999), t) - skin(max(u - e, 0.0), t),
                         skin(u, min(t + e, 1.0)) - skin(u, max(t - e, 0.0)))  # fmt: skip
            row.append(tuple(skin(u, t) + out * n / max(float(np.linalg.norm(n)), 1e-9)))
        rows.append(row)
    kit.shell(rows, colour)


def _wheel(kit: Kit, f: Frame, r: float, sill: float) -> None:
    arch = [f.at(1.17 * r * math.cos(a), r + 1.17 * r * math.sin(a), 0.004)
            for a in np.linspace(0.0, math.pi, 13)]  # fmt: skip
    arch += [f.at(-1.17 * r, min(sill, r), 0.004), f.at(1.17 * r, min(sill, r), 0.004)]
    kit.flat(arch, "underbody")
    u0, v0, u1, v1 = tile_uv("wheel")
    ring = [2 * math.pi * (k + 0.5) / _WHEEL_SIDES for k in range(_WHEEL_SIDES)]
    kit.poly(PARTS, [f.at(r * math.cos(a), r + r * math.sin(a), 0.02) for a in ring],
             [(0.5 * (u0 + u1) + 0.49 * (u1 - u0) * math.cos(a),
               0.5 * (v0 + v1) - 0.49 * (v1 - v0) * math.sin(a)) for a in ring])  # fmt: skip
    low = np.linspace(1.08 * math.pi, 1.92 * math.pi, 7)
    kit.shell([[f.at(r * math.cos(a), r + r * math.sin(a), z) for a in low] for z in (-0.2, 0.02)],
              "tire")  # fmt: skip


def fine_car(kind: str, colour: str) -> Kit:
    """Around the origin: front towards -Z, right side towards +X, y = 0 the ground."""
    c = C.KINDS[kind]
    kit = Kit()
    half = 0.5 * c.length
    st = _stations(c)
    skins = [[(x, y, w) for y, w in _skin(c, x, f, top)] for x, f, top in st]
    rows = [[s[k] for s in skins] for k in range(len(skins[0]))]
    kit.shell([[(w, y, x - half) for x, y, w in reversed(r)] for r in rows], colour)
    kit.shell([[(-w, y, x - half) for x, y, w in r] for r in rows], colour)
    for end in (0, -1):
        prof = [r[end] for r in rows]
        ring = [(w, y, x - half) for x, y, w in prof]
        ring += [(-w, y, x - half) for x, y, w in prof[-2::-1]]
        kit.flat(ring if end else ring[::-1], colour)
    y = c.clearance + 0.02
    a, b = 0.05 - half, half - 0.05
    kit.flat([(-0.8, y, a), (0.8, y, a), (0.8, y, b), (-0.8, y, b)], "underbody")

    # Cabin and roof in one skin, then the glass.
    skin = _cabin(c, bool(c.bed))
    across, along = np.linspace(0.0, 1.0, 9)[:-1], np.linspace(0.0, 1.0, 8)[:-1]
    us = [*across, *(1 + along), *(2 + across), *(3 + along), 3.9999]
    levels = [[skin(u, t) for u in us] for t in (0.0, 0.33, 0.67, 1.0)]
    mid = np.mean(levels[-1][:-1], axis=0)
    for k, up in ((0.955, 0.026), (0.86, 0.042), (0.6, 0.052), (0.0, 0.055)):
        levels.append([mid + (p - mid) * (k, 1.0, k) + (0.0, up, 0.0) for p in levels[3]])
    kit.shell([[tuple(p) for p in row] for row in levels], colour)
    _pane(kit, skin, np.linspace(0.05, 0.95, 9), (0.05, 0.35, 0.65, 0.95))
    _pane(kit, skin, np.linspace(2.07, 2.93, 7), (0.13, 0.5, 0.92))
    x0 = c.screen[0] + 0.5 * (c.screen[1] - c.screen[0]) + 0.1
    x1 = c.back[1] + 0.5 * (c.back[0] - c.back[1]) - 0.1
    cuts = [0.045, *((p - x0) / (x1 - x0) for p in c.pillars), 0.955]
    for i in range(len(cuts) - 1):
        lo = cuts[i] + (0.018 if i else 0.0)
        hi = cuts[i + 1] - (0.018 if i < len(cuts) - 2 else 0.0)
        s = np.linspace(lo, hi, 4)
        _pane(kit, skin, 1 + s, (0.12, 0.5, 0.88))
        _pane(kit, skin, 4 - s[::-1], (0.12, 0.5, 0.88))

    # Door seams and handles.
    width = PchipInterpolator([s[0] for s in st], [s[1] for s in st])
    top = PchipInterpolator([s[0] for s in st], [s[2] for s in st])
    doors = [c.screen[0] + 0.12, *c.pillars[:1], min(c.back[0] + 0.05, c.axles[1] - 0.42)]
    if c.bed:
        doors[-1] = c.bed - 0.12
    for x in doors:
        prof = _skin(c, x, float(width(x)), float(top(x)))[1:6]
        for sgn in (1, -1):
            e = [(sgn * (w + 0.003), y, x - half - sgn * 0.006) for y, w in prof]
            g = [(sgn * (w + 0.003), y, x - half + sgn * 0.006) for y, w in prof]
            kit.shell([[q, p] for p, q in zip(e, g, strict=True)], "trim_black")
    for x in doors[1:]:
        y, w = _skin(c, x, float(width(x)), float(top(x)))[3]
        for sgn in (1, -1):
            f = Frame(sgn * (w - 0.004), x - 0.17 - half, (0.0, -float(sgn)), (float(sgn), 0.0))
            kit.rect(f, -0.08, y - 0.012, 0.08, y + 0.02, 0.012, "trim_black")
    if c.bed:
        w, y = 0.5 * c.width - 0.16, c.tail + 0.026
        kit.flat([(-w, y, half - 0.12), (w, y, half - 0.12), (w, y, c.bed + 0.08 - half),
                  (-w, y, c.bed + 0.08 - half)], "trim_black")  # fmt: skip
    for ax in c.axles:
        for sgn in (1, -1):
            f = Frame(sgn * (0.5 * c.width - 0.002), ax - half, (0.0, -float(sgn)),
                      (float(sgn), 0.0))  # fmt: skip
            _wheel(kit, f, c.wheel, c.clearance + 0.02)
    C.fittings(kit, kind, colour)
    return kit
