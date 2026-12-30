"""Detailed street objects and what stands around houses.

Each function adds one object to a `Kit` in world space (`base`: XYZ on the ground, directions
as unit XZ vectors). `scene.DetailScene` decides where they go:

- *Measured or mapped* items come from the furniture plan (hydro poles and their wires, street
  lights, hydrants, rural mailboxes): the same places as in the simple setting, better models.
- *Rule-made* items have no data behind them and are ASSUMED typical of Ontario suburbs: green
  pad-mounted transformers and community mailboxes on the boulevard side of the lot lines,
  wheeled bins beside garages, shrubs under front windows, and board fences around back yards.
  They keep off roads, sidewalks, driveways, houses and each other.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from driftmaps.geometry.buildings import _u01
from driftmaps.geometry.detail.kit import Frame, Kit
from driftmaps.geometry.pole_lines import pair_wires

__all__ = [
    "bin_cart",
    "community_mailbox",
    "fence",
    "fence_runs",
    "hydrant",
    "lantern_light",
    "led_light",
    "pad_transformer",
    "rural_mailbox",
    "shrubs",
    "signal_base",
    "signal_cabinet",
    "utility_pole",
    "wire",
    "wires",
]

P2 = tuple[float, float]


class Lifted:
    """A `Frame` with its own ground height, so that objects are drawn from y = 0."""

    def __init__(self, base: Sequence[float], out: Sequence[float]) -> None:
        o = np.asarray(out, float)
        o = o / max(float(np.hypot(*o)), 1e-9)
        # right x up = out: right = (out_z, -out_x)
        self.f = Frame(float(base[0]), float(base[2]), (float(o[1]), float(-o[0])),
                       (float(o[0]), float(o[1])))  # fmt: skip
        self.y = float(base[1])


def _put(kit: Kit, part: Kit, y: float) -> None:
    for m in part.pos:
        part.pos[m] = [(p[0], p[1] + y, p[2]) for p in part.pos[m]]
    kit.add(part)


def _at(base, out) -> tuple[Frame, float, Kit]:
    b = Lifted(base, out)
    return b.f, b.y, Kit()


LOW_POLE_M, TALL_POLE_M = 8.6, 13.5  # as in `geometry.street_lamps`


def utility_pole(kit: Kit, base, along, height: float = 11.0, transformer: bool = False
                 ) -> list[np.ndarray]:  # fmt: skip
    """A wooden pole with a crossarm on braces, pin insulators, the neutral on a bracket and,
    on some, a can transformer with its cutout. Returns five wire points: three phases on the
    arm and the pole top, then neutral and telephone cable. As in `street_lamps`, a pole over
    `TALL_POLE_M` carries its phases one above the other on post insulators, and one under
    `LOW_POLE_M` has no arm and only two wires."""
    a = np.asarray(along, float)
    a = a / max(float(np.hypot(*a)), 1e-9)
    f, y, k = _at(base, a)  # frame: out = along the line, right = across it
    r0, r1 = 0.16 + 0.004 * max(0.0, height - 11.0), 0.11
    k.prism(f, 0.0, 0.0, -0.5, height, r0, r1, 8, "pole_wood", tile="pole")
    phone = min(6.2, height - 1.0)
    if height < LOW_POLE_M or height > TALL_POLE_M:
        out = [f.at(r1, height - 0.15, 0.0)]
        if height > TALL_POLE_M:
            out = []
            for i, s in enumerate((1.0, -1.0, 1.0)):
                y0 = height - 0.25 - 1.25 * i
                k.box(f, *sorted((s * r1, s * 0.62)), y0 - 0.045, y0 + 0.045, -0.045, 0.045,
                      "insulator", "rltbfk")  # fmt: skip
                out.append(f.at(s * 0.64, y0, 0.0))
            y0 = max(8.0, height - 6.0)
            k.box(f, r1, r0 + 0.1, y0 - 0.05, y0 + 0.05, -0.04, 0.04, "galvanized", "rltbfk")
            out.append(f.at(r0 + 0.1, y0, 0.0))
        k.box(f, -r0 - 0.1, -r1, phone - 0.05, phone + 0.05, -0.04, 0.04, "galvanized", "rltbfk")
        out.append(f.at(-r0 - 0.08, phone, 0.0))
        _put(kit, k, y)
        return [np.array(p) + (0.0, y, 0.0) for p in out]
    arm = height - 0.55
    k.box(f, -1.2, 1.2, arm - 0.06, arm + 0.06, 0.12, 0.22, "deck", "rltbfk")
    for s in (-1, 1):  # braces from the arm down to the pole
        p = [f.at(s * 0.75, arm - 0.05, 0.13), f.at(s * 0.69, arm - 0.05, 0.13),
             f.at(s * 0.05, arm - 0.66, 0.13), f.at(s * 0.10, arm - 0.66, 0.13)]  # fmt: skip
        k.flat(p if s < 0 else p[::-1], "galvanized")
        k.flat(p[::-1] if s < 0 else p, "galvanized")
    out = []
    for x in (-1.08, 1.08):
        k.prism(f, x, 0.17, arm + 0.06, arm + 0.24, 0.055, 0.035, 6, "insulator")
        out.append(np.array(f.at(x, arm + 0.24, 0.17)))
    k.prism(f, 0.0, 0.0, height, height + 0.2, 0.055, 0.035, 6, "insulator")
    out.append(np.array(f.at(0.0, height + 0.2, 0.0)))
    k.box(f, r1, r1 + 0.12, height - 1.9, height - 1.8, -0.04, 0.04, "galvanized", "rltbfk")
    out.append(np.array(f.at(r1 + 0.1, height - 1.8, 0.0)))
    k.box(f, -r0 - 0.1, -r1, phone - 0.1, phone, -0.04, 0.04, "galvanized", "rltbfk")
    out.append(np.array(f.at(-r0 - 0.08, phone, 0.0)))
    if transformer:
        x = r0 + 0.33
        k.prism(f, x, 0.0, height - 3.3, height - 2.35, 0.24, 0.24, 10, "can_grey")
        k.flat([f.at(x + 0.24 * math.cos(t), height - 3.3, 0.24 * math.sin(t))
                for t in np.linspace(2 * math.pi, 0.0, 11)[:-1]][::-1], "dark_metal")  # fmt: skip
        k.box(f, r1, x - 0.2, height - 2.7, height - 2.6, -0.05, 0.05, "galvanized", "tbfk")
        k.prism(f, x - 0.08, 0.0, height - 2.35, height - 2.1, 0.045, 0.03, 6, "insulator")
        k.box(f, r1, r1 + 0.1, height - 1.45, height - 1.1, -0.05, 0.05, "insulator", "rltbfk")
    _put(kit, k, y)
    return [p + (0.0, y, 0.0) for p in out]


def wire(kit: Kit, a, b, sag: float = 0.02, r: float = 0.014, n: int = 8) -> None:
    """A sagging wire between two points: a thin upright ribbon seen from both sides and one
    lying flat, so it never disappears edge-on."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a)[[0, 2]]
    span = float(np.hypot(*d))
    if span < 0.5:
        return
    s = np.array([-d[1], d[0]]) / span * r
    t = np.linspace(0.0, 1.0, n + 1)
    p = a + (b - a) * t[:, None]
    p[:, 1] -= 4 * sag * span * t * (1 - t)
    for i in range(n):
        u, v = p[i], p[i + 1]
        q = [(u[0], u[1] - r, u[2]), (v[0], v[1] - r, v[2]), (v[0], v[1] + r, v[2]),
             (u[0], u[1] + r, u[2])]  # fmt: skip
        kit.flat(q, "wire")
        kit.flat(q[::-1], "wire")
        kit.flat([(u[0] - s[0], u[1], u[2] - s[1]), (v[0] - s[0], v[1], v[2] - s[1]),
                  (v[0] + s[0], v[1], v[2] + s[1]), (u[0] + s[0], u[1], u[2] + s[1])],
                 "wire")  # fmt: skip


def wires(kit: Kit, a: Sequence[np.ndarray], b: Sequence[np.ndarray]) -> None:
    """The wires between the attachment points of two poles (`geometry.pole_lines`)."""
    for p, q in pair_wires(a, b):
        wire(kit, p, q)


def _bar(k, f, pts, w: float, colour: str) -> None:
    """A flat iron bar along (z, y) points in the frame's upright plane, seen from both sides
    and from above and below."""
    for (z0, h0), (z1, h1) in zip(pts[:-1], pts[1:], strict=True):
        d = math.hypot(z1 - z0, h1 - h0)
        if d < 1e-6:
            continue
        nz, nh = -(h1 - h0) / d * w, (z1 - z0) / d * w  # across the bar, in its plane
        for s in (1, -1):
            q = [f.at(s * 0.025, h0 - nh, z0 - nz), f.at(s * 0.025, h1 - nh, z1 - nz),
                 f.at(s * 0.025, h1 + nh, z1 + nz), f.at(s * 0.025, h0 + nh, z0 + nz)]
            k.flat(q[::-1] if s > 0 else q, colour)
        for s in (1, -1):
            q = [f.at(-0.025, h0 + s * nh, z0 + s * nz), f.at(0.025, h0 + s * nh, z0 + s * nz),
                 f.at(0.025, h1 + s * nh, z1 + s * nz), f.at(-0.025, h1 + s * nh, z1 + s * nz)]
            k.flat(q[::-1] if s > 0 else q, colour)


def lantern_light(kit: Kit, base, toward, height: float, reach: float) -> None:
    """The black four-sided lantern of the newer house streets, hanging from the crook of a
    concrete pole with a thicker base (`reach` > 0; the same shape as
    `geometry.street_lamps`), or on top of its own black post."""
    f, y, k = _at(base, toward)
    z, top = 0.0, height + 0.05
    if reach > 0.0:
        reach = float(np.clip(reach, 0.9, 1.7))
        k.prism(f, 0.0, 0.0, -0.4, 1.1, 0.2, 0.18, 8, "concrete", top=False)
        k.prism(f, 0.0, 0.0, 1.1, 1.24, 0.18, 0.125, 8, "concrete", top=False)
        k.prism(f, 0.0, 0.0, 1.24, height + 0.15, 0.125, 0.075, 8, "concrete")
        y0 = height - 0.25
        k.prism(f, 0.0, 0.0, y0 - 0.07, y0 + 0.07, 0.1, 0.1, 8, "iron", top=False)
        # The crook rises over the pole's top and comes down to the tip the lantern hangs from.
        t = np.linspace(0.0, 1.0, 9)
        arc = [(float(a * reach), float(y0 + 0.75 * math.sin(math.radians(138.0) * a))) for a in t]
        _bar(k, f, arc, 0.03, "iron")
        z, top = reach, arc[-1][1] - 0.16
        _bar(k, f, [(reach, top - 0.02), (reach, arc[-1][1])], 0.015, "iron")
        # The scroll under it, curling back at both ends, and its stay.
        lo = [(0.16 + 0.07 * math.cos(a), y0 - 0.62 + 0.07 * math.sin(a))
              for a in np.radians(np.linspace(-200.0, 60.0, 7))]
        cx = 0.48 * reach - 0.02
        hi = [(cx + 0.08 * math.cos(a), y0 + 0.48 + 0.08 * math.sin(a))
              for a in np.radians(np.linspace(150.0, -120.0, 7))]
        sweep = [(0.30, y0 - 0.50), (0.18 + 0.25 * reach, y0 - 0.12), (0.48 * reach, y0 + 0.36)]
        _bar(k, f, [*lo, *sweep, *hi], 0.02, "iron")
        _bar(k, f, [(0.0, y0 - 0.5), (0.3, y0 - 0.5)], 0.02, "iron")
    else:
        k.prism(f, 0.0, 0.0, -0.4, height - 0.55, 0.085, 0.05, 8, "iron")
    k.prism(f, 0.0, z, top - 0.02, top + 0.07, 0.035, 0.0, 4, "iron", top=False, phase=0.5)
    k.prism(f, 0.0, z, top - 0.16, top - 0.02, 0.29, 0.05, 4, "iron", phase=0.5)
    k.prism(f, 0.0, z, top - 0.58, top - 0.16, 0.13, 0.23, 4, "lamp", top=False, phase=0.5)
    a0, a1, yb, yt = 0.13 * 0.7071 + 0.004, 0.23 * 0.7071 + 0.004, top - 0.58, top - 0.16
    for sx, sz in ((1, 1), (1, -1), (-1, -1), (-1, 1)):  # the corner bars of the frame
        x0, x1, z0, z1 = sx * a0, sx * a1, z + sz * a0, z + sz * a1
        q = [f.at(x0, yb, z0), f.at(x0 - sx * 0.035, yb, z0), f.at(x1 - sx * 0.035, yt, z1),
             f.at(x1, yt, z1)]  # on the face looking along the arm
        k.flat(q if sx * sz > 0 else q[::-1], "iron")
        q = [f.at(x0, yb, z0), f.at(x0, yb, z0 - sz * 0.035), f.at(x1, yt, z1 - sz * 0.035),
             f.at(x1, yt, z1)]  # on the face looking across it
        k.flat(q[::-1] if sx * sz > 0 else q, "iron")
    k.prism(f, 0.0, z, top - 0.64, top - 0.58, 0.15, 0.15, 4, "iron", phase=0.5)
    h = top - 0.645  # the lens the night lights look for
    k.flat([f.at(-0.1, h, z - 0.1), f.at(0.1, h, z - 0.1), f.at(0.1, h, z + 0.1),
            f.at(-0.1, h, z + 0.1)], "led")  # fmt: skip
    _put(kit, k, y)


def led_light(kit: Kit, base, toward, on_pole: bool = False, mount: float = 8.2,
              reach: float = 2.225, double: bool = False) -> None:  # fmt: skip
    """A street light: tapered galvanized pole on a flange, curved arm, flat LED head `reach`
    from the pole and 0.47 m over `mount`; `double`: a second arm the other way."""
    if double:
        led_light(kit, base, (-toward[0], -toward[1]), True, mount, reach)
    f, y, k = _at(base, toward)
    if not on_pole:
        k.box(f, -0.16, 0.16, -0.05, 0.05, -0.16, 0.16, "galvanized", "rltfk")
        k.prism(f, 0.0, 0.0, 0.0, mount + 0.25, 0.10, 0.055, 8, "galvanized")
        k.box(f, -0.05, 0.05, 0.55, 0.85, 0.05, 0.105, "aluminium", "frltb")
    # The arm rises in an arc from the pole to the head.
    end = max(reach, 0.8) - 0.325  # where the head begins
    pts = [(0.05, mount - 0.1), (0.26 * end, mount + 0.28), (0.6 * end, mount + 0.47),
           (end, mount + 0.52)]  # fmt: skip
    w = 0.03
    for (z0, y0), (z1, y1) in zip(pts[:-1], pts[1:], strict=True):
        for s in (1, -1):
            q = [f.at(s * w, y0 - w, z1 * 0 + z0), f.at(s * w, y1 - w, z1),
                 f.at(s * w, y1 + w, z1), f.at(s * w, y0 + w, z0)]  # fmt: skip
            k.flat(q[::-1] if s > 0 else q, "galvanized")
        k.flat([f.at(-w, y0 + w, z0), f.at(w, y0 + w, z0), f.at(w, y1 + w, z1),
                f.at(-w, y1 + w, z1)][::-1], "galvanized")  # fmt: skip
        k.flat([f.at(-w, y0 - w, z0), f.at(w, y0 - w, z0), f.at(w, y1 - w, z1),
                f.at(-w, y1 - w, z1)], "galvanized")  # fmt: skip
    h = mount + 0.47
    z = end - 0.05
    k.box(f, -0.15, 0.15, h, h + 0.08, z, z + 0.65, "aluminium", "rltfk")
    k.box(f, -0.07, 0.07, h + 0.08, h + 0.12, z + 0.1, z + 0.4, "aluminium", "rltfk")
    k.flat([f.at(-0.15, h, z), f.at(0.15, h, z), f.at(0.15, h, z + 0.65),
            f.at(-0.15, h, z + 0.65)], "aluminium")  # fmt: skip
    k.flat([f.at(-0.10, h - 0.004, z + 0.15), f.at(0.10, h - 0.004, z + 0.15),
            f.at(0.10, h - 0.004, z + 0.6), f.at(-0.10, h - 0.004, z + 0.6)], "led")  # fmt: skip
    _put(kit, k, y)


def hydrant(kit: Kit, base, toward, colour: str = "hydrant_red") -> None:
    """A dry-barrel hydrant with its bonnet, two hose nozzles and the pumper nozzle."""
    f, y, k = _at(base, toward)
    k.prism(f, 0, 0, -0.1, 0.07, 0.16, 0.16, 8, colour)
    k.prism(f, 0, 0, 0.07, 0.56, 0.105, 0.10, 8, colour, top=False)
    k.prism(f, 0, 0, 0.56, 0.62, 0.145, 0.145, 8, "white")
    k.prism(f, 0, 0, 0.62, 0.76, 0.12, 0.045, 8, "white")
    k.prism(f, 0, 0, 0.76, 0.81, 0.03, 0.03, 5, "white")
    k.box(f, -0.07, 0.07, 0.36, 0.50, 0.08, 0.19, "white", "frltb")
    for s in (1, -1):
        g = f.turned(s)
        k.box(g, -0.05, 0.05, 0.40, 0.50, 0.08, 0.17, "white", "frltb")
    k.prism(f, 0.0, -0.16, -0.1, 1.35, 0.012, 0.012, 4, "hydrant_yellow")  # the marker rod
    _put(kit, k, y)


def rural_mailbox(kit: Kit, base, toward) -> None:
    """A box with a rounded lid on a cedar post, with its flag."""
    f, y, k = _at(base, toward)
    k.box(f, -0.05, 0.05, -0.3, 1.02, -0.05, 0.05, "wood", "rlfk")
    k.box(f, -0.09, 0.09, 1.02, 1.06, -0.24, 0.24, "wood", "rlfkb")
    prof = [(0.09, 1.06), (0.09, 1.16), (0.055, 1.225), (0.0, 1.25), (-0.055, 1.225),
            (-0.09, 1.16), (-0.09, 1.06)]  # fmt: skip
    for (x0, y0), (x1, y1) in zip(prof[:-1], prof[1:], strict=True):
        k.flat([f.at(x0, y0, 0.25), f.at(x0, y0, -0.25), f.at(x1, y1, -0.25), f.at(x1, y1, 0.25)],
               "can_grey")  # fmt: skip
    k.flat([f.at(x, v, 0.25) for x, v in prof], "mailbox_grey")
    k.flat([f.at(x, v, -0.25) for x, v in prof[::-1]], "mailbox_grey")
    k.box(f, 0.09, 0.105, 1.12, 1.30, 0.0, 0.04, "hydrant_red", "rltfk")
    _put(kit, k, y)


def community_mailbox(kit: Kit, base, toward, modules: int = 2) -> None:
    """Grey steel modules of locked compartments on a pedestal and a concrete pad."""
    f, y, k = _at(base, toward)
    w = 0.52
    half = 0.5 * modules * w
    k.box(f, -half - 0.25, half + 0.25, -0.25, 0.06, -0.45, 0.65, "concrete", "tfrlk")
    k.box(f, -half + 0.1, half - 0.1, 0.06, 0.42, -0.12, 0.12, "dark_metal", "frlk")
    k.box(f, -half, half, 0.40, 1.52, -0.24, 0.24, "mailbox_grey", "tfrlkb")
    k.box(f, -half - 0.03, half + 0.03, 1.52, 1.57, -0.28, 0.30, "dark_metal", "tfrlkb")
    for i in range(modules):
        x = -half + i * w
        k.tile(f, x + 0.02, 0.44, x + w - 0.02, 1.49, 0.245, "cmb")
    _put(kit, k, y)


def pad_transformer(kit: Kit, base, toward) -> None:
    """The green steel box that feeds a dozen houses, on its pad."""
    f, y, k = _at(base, toward)
    k.box(f, -0.62, 0.62, -0.25, 0.08, -0.62, 0.62, "concrete", "tfrlk")
    k.box(f, -0.5, 0.5, 0.08, 0.72, -0.5, 0.45, "transformer", "frlk")
    # The lid slopes to the front, over the doors.
    lid = "transformer"
    a = f.at
    k.flat([a(-0.53, 0.72, 0.5), a(0.53, 0.72, 0.5), a(0.53, 0.90, -0.05), a(-0.53, 0.90, -0.05)],
           lid)  # fmt: skip
    k.flat([a(-0.53, 0.90, -0.05), a(0.53, 0.90, -0.05), a(0.53, 0.90, -0.53),
            a(-0.53, 0.90, -0.53)], lid)  # fmt: skip
    for s in (1, -1):
        q = [a(s * 0.53, 0.72, 0.5), a(s * 0.53, 0.72, -0.53), a(s * 0.53, 0.90, -0.53),
             a(s * 0.53, 0.90, -0.05)]  # fmt: skip
        k.flat(q if s > 0 else q[::-1], lid)
    k.flat([a(0.53, 0.72, -0.53), a(-0.53, 0.72, -0.53), a(-0.53, 0.90, -0.53),
            a(0.53, 0.90, -0.53)], lid)  # fmt: skip
    k.flat([a(-0.53, 0.72, -0.53), a(0.53, 0.72, -0.53), a(0.53, 0.72, 0.5), a(-0.53, 0.72, 0.5)],
           "dark_metal")  # fmt: skip
    k.rect(f, -0.008, 0.10, 0.008, 0.70, 0.455, "dark_metal")
    k.rect(f, 0.12, 0.44, 0.30, 0.60, 0.456, "hydrant_yellow")
    _put(kit, k, y)


def bin_cart(kit: Kit, base, toward, colour: str) -> None:
    """A wheeled cart: tapered body, sloping lid, two wheels."""
    f, y, k = _at(base, toward)
    a = f.at
    lo, hi, top = 0.21, 0.28, 0.92
    c0 = [(-lo, lo + 0.03), (lo, lo + 0.03), (lo, -lo), (-lo, -lo)]
    c1 = [(-hi, hi + 0.06), (hi, hi + 0.06), (hi, -hi), (-hi, -hi)]
    for i in range(4):
        j = (i + 1) % 4
        k.flat([a(c0[i][0], 0.04, c0[i][1]), a(c0[j][0], 0.04, c0[j][1]),
                a(c1[j][0], top, c1[j][1]), a(c1[i][0], top, c1[i][1])], colour)  # fmt: skip
    k.flat([a(-0.31, top, 0.38), a(0.31, top, 0.38), a(0.31, top + 0.1, -0.33),
            a(-0.31, top + 0.1, -0.33)], colour)  # fmt: skip
    k.box(f, -0.31, 0.31, top - 0.03, top, -0.33, 0.38, colour, "fbrl")
    for s in (1, -1):
        q = [a(s * 0.31, top, 0.38), a(s * 0.31, top, -0.33), a(s * 0.31, top + 0.1, -0.33)]
        k.flat(q if s > 0 else q[::-1], colour)
    k.flat([a(0.31, top, -0.33), a(-0.31, top, -0.33), a(-0.31, top + 0.1, -0.33),
            a(0.31, top + 0.1, -0.33)], colour)  # fmt: skip
    for s in (1, -1):
        k.box(f, *sorted((s * 0.22, s * 0.28)), 0.0, 0.2, -0.33, -0.13, "tire", "rlfkt")
    _put(kit, k, y)


def signal_base(kit: Kit, base, toward) -> None:
    """The concrete footing, flange and anchor bolts at the foot of a signal pole."""
    f, y, k = _at(base, toward)
    k.prism(f, 0, 0, -0.4, 0.10, 0.36, 0.36, 10, "concrete")
    k.box(f, -0.24, 0.24, 0.10, 0.14, -0.24, 0.24, "galvanized", "rltfk")
    for x in (-0.19, 0.19):
        for z in (-0.19, 0.19):
            k.box(f, x - 0.025, x + 0.025, 0.14, 0.20, z - 0.025, z + 0.025, "dark_metal", "rltfk")
    k.box(f, -0.06, 0.06, 0.6, 0.95, 0.13, 0.185, "aluminium", "frltb")
    _put(kit, k, y)


def signal_cabinet(kit: Kit, base, toward) -> None:
    """The traffic signal controller's cabinet on its pad."""
    f, y, k = _at(base, toward)
    k.box(f, -0.5, 0.5, -0.25, 0.12, -0.36, 0.36, "concrete", "tfrlk")
    k.box(f, -0.38, 0.38, 0.12, 1.55, -0.24, 0.24, "aluminium", "frlk")
    k.box(f, -0.41, 0.41, 1.55, 1.62, -0.28, 0.28, "aluminium", "tfrlkb")
    k.rect(f, -0.33, 0.2, 0.33, 1.48, 0.245, "cabinet")
    k.tile(f, -0.2, 0.3, 0.2, 0.55, 0.25, "louvre")
    k.box(f, 0.26, 0.29, 0.85, 1.0, 0.245, 0.28, "dark_metal", "frltb")
    _put(kit, k, y)


FENCE_PANEL_M = 2.44
FENCE_H = 1.78


def fence(kit: Kit, a, b, ground: Callable[[np.ndarray], np.ndarray], tile: str = "fence",
          h: float = FENCE_H) -> None:  # fmt: skip
    """A board fence between two XZ points: panels stepping with the ground, a post at each
    end of each."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ln = float(np.hypot(*(b - a)))
    if ln < 0.4:
        return
    n = max(1, round(ln / (1.25 * FENCE_PANEL_M)))
    pts = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]
    ys = np.asarray(ground(pts), float)
    if not np.all(np.isfinite(ys)):
        return
    f = Frame.along(tuple(a), tuple(b))
    step = ln / n
    for i in range(n):
        y = float(max(ys[i], ys[i + 1])) + 0.04
        x0, x1 = i * step, (i + 1) * step
        k = Kit()
        k.tile(f, x0, 0.0, x1, h, 0.02, tile)
        g = f.turned(1).turned(1)
        # The back, from the other side: its x runs the other way.
        k.tile(g, -x1, 0.0, -x0, h, 0.02, tile)
        low = float(min(ys[i], ys[i + 1])) - y
        if low < -0.12:  # the gap a slope leaves under the panel
            for q, s0, s1 in ((f, x0, x1), (g, -x1, -x0)):
                k.rect(q, s0, low - 0.05, s1, 0.01, 0.015, "wood")
        _put(kit, k, y)
    for i in range(n + 1):
        y = float(ys[i])
        x = min(max(i * step, 0.05), ln - 0.05)
        kit.box(f, x - 0.05, x + 0.05, y - 0.15, y + h + 0.12, -0.05, 0.05, "wood", "tfk")


def shrubs(kit: Kit, f: Frame, x0: float, x1: float, y: float, depth: float, h: float,
           seed: object) -> None:  # fmt: skip
    """A row of clipped evergreens along a wall: rounded blocks of leaf texture."""
    n = max(1, round((x1 - x0) / 1.15))
    w = (x1 - x0) / n
    for i in range(n):
        hh = h * (0.8 + 0.4 * _u01(seed, "shrub", i))
        a, b = x0 + i * w + 0.03, x0 + (i + 1) * w - 0.03
        z0, z1 = 0.25, 0.25 + depth * (0.85 + 0.3 * _u01(seed, "shrubd", i))
        m = 0.16
        rows = [((a, b, z0, z1), y - 0.15), ((a - 0.02, b + 0.02, z0, z1 + 0.03), y + 0.55 * hh),
                ((a + m, b - m, z0 + m, z1 - m), y + hh)]  # fmt: skip
        for (r0, y0), (r1, y1) in zip(rows[:-1], rows[1:], strict=True):
            c0 = [(r0[0], r0[3]), (r0[1], r0[3]), (r0[1], r0[2]), (r0[0], r0[2])]
            c1 = [(r1[0], r1[3]), (r1[1], r1[3]), (r1[1], r1[2]), (r1[0], r1[2])]
            for q in range(3 if r0[2] < 0.4 else 4):
                if q == 2:
                    continue  # against the wall
                j = (q + 1) % 4
                _leaf(kit, [f.at(c0[q][0], y0, c0[q][1]), f.at(c0[j][0], y0, c0[j][1]),
                            f.at(c1[j][0], y1, c1[j][1]), f.at(c1[q][0], y1, c1[q][1])])
            q, j = 3, 0
            _leaf(kit, [f.at(c0[q][0], y0, c0[q][1]), f.at(c0[j][0], y0, c0[j][1]),
                        f.at(c1[j][0], y1, c1[j][1]), f.at(c1[q][0], y1, c1[q][1])])  # fmt: skip
        r, yt = rows[-1]
        _leaf(kit, [f.at(r[0], yt, r[3]), f.at(r[1], yt, r[3]), f.at(r[1], yt, r[2]),
                    f.at(r[0], yt, r[2])])  # fmt: skip


def _leaf(kit: Kit, q) -> None:
    from driftmaps.ac.model_textures import tile_uv
    from driftmaps.geometry.detail.kit import PARTS

    u0, v0, u1, v1 = tile_uv("hedge")
    w = min(1.0, math.dist(q[0], q[1]) / 1.8)
    h = min(1.0, math.dist(q[1], q[2]) / 1.8)
    ue, ve = u0 + (u1 - u0) * w, v1 + (v0 - v1) * h
    kit.poly(PARTS, q, [(u0, v1), (ue, v1), (ue, ve), (u0, ve)])


# --------------------------------------------------------------------------------------------
# Back yard fences
# --------------------------------------------------------------------------------------------


@dataclass
class Yard:
    """What the fences need of a house: its outline's bounds in a frame with +z to the street
    (`right` = the viewer's right there)."""

    key: str
    centre: np.ndarray
    front: np.ndarray  # unit XZ to the street
    x0: float
    x1: float
    z0: float  # rear wall
    z1: float  # front wall
    tile: str = "fence"

    def world(self, x: float, z: float) -> np.ndarray:
        r = np.array([self.front[1], -self.front[0]])
        return self.centre + x * r + z * self.front


@dataclass
class _Lines:
    segs: list[shapely.LineString] = field(default_factory=list)

    def near(self, s: shapely.LineString) -> bool:
        """Most of this line already has a fence beside it."""
        for o in self.segs:
            if o.distance(s) < 1.1 and s.intersection(o.buffer(1.3)).length > 0.5 * s.length:
                return True
        return False


def fence_runs(yards: Sequence[Yard], solid: shapely.Geometry, clear: shapely.Geometry,
               gap: Callable[[np.ndarray, np.ndarray], float], count: Counter,
               seen: Callable[[np.ndarray], bool] = lambda p: True
               ) -> list[tuple[np.ndarray, np.ndarray, str]]:  # fmt: skip
    """Board fences around back yards, as XZ segments.

    A gate panel joins each side of a house to the lot line, set back from its front; the lot
    line runs from there to the back of the yard, and the back closes it. A lot line lies
    halfway to the neighbour (at most 2.4 m from the wall). `solid`: buildings, `clear`:
    roads, sidewalks, lots and driveways, which no fence crosses. `seen(p)`: can a driver see
    this point? Runs nobody sees are left out."""
    out: list[tuple[np.ndarray, np.ndarray, str]] = []
    done = _Lines()
    shapely.prepare(solid)
    shapely.prepare(clear)

    def put(a, b, tile: str) -> bool:
        s = shapely.LineString([a, b])
        if s.length < 0.5 or clear.intersects(s.buffer(0.35)) or done.near(s):
            return False
        inner = shapely.LineString([a + (b - a) * 0.03, b - (b - a) * 0.03])
        if solid.intersects(inner):
            return False
        if not any(seen(a + (b - a) * t) for t in (0.1, 0.5, 0.9)):
            return True
        out.append((a, b, tile))
        done.segs.append(s)
        count["fence metres"] += round(s.length)
        return True

    for y in yards:
        r = y.world(1.0, 0.0) - y.world(0.0, 0.0)
        depth = y.z1 - y.z0
        gate = y.z0 + 0.35 * depth
        back = gap(y.world(0.5 * (y.x0 + y.x1), y.z0 - 0.1), -y.front)
        deep = float(np.clip(0.5 * back if back < 40 else 11.0, 0.0, 11.0))
        lots = []
        for x, s in ((y.x0, -1.0), (y.x1, 1.0)):
            g = min(gap(y.world(x + 0.05 * s, z), r * s) for z in (gate, y.z0 + 0.5))
            lots.append(x + s * float(np.clip(0.5 * g, 0.0, 2.4)))
            if g < 0.7:
                continue
            put(y.world(x, gate), y.world(lots[-1], gate), y.tile)
        if deep < 3.0:
            continue
        for x in lots:
            if not put(y.world(x, gate), y.world(x, y.z0 - deep), y.tile):
                put(y.world(x, y.z0 - 0.6), y.world(x, y.z0 - deep), y.tile)
        put(y.world(lots[0], y.z0 - deep), y.world(lots[1], y.z0 - deep), y.tile)
    return out
