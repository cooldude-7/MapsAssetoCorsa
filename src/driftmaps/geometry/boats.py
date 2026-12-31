"""Plain, unbranded boats made of a few hundred triangles, for `geometry.harbour`.

Kinds: `sail` (keel, mast, boom with its sail cover, stays), `cruiser` (cabin boat, some with a
flying bridge), `runabout` (open bow, windscreen, outboard motor), `pontoon` (a deck with a
fence and a sun roof on two tubes) and `wrapped` (stored under a tight white or blue cover).

A model's frame: the bow to -Z, right to +X, y = 0 at the waterline, so a boat afloat stands at
the water's level and one ashore `ashore(length, kind)` metres above the ground, on its stands.
`boat_mesh(spec, far)`: `far` is the version for a distance, with the same mast and colours.
Everything uses one small texture of flat colours, `BOAT_TEXTURE`.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from driftmaps.ac.model import Texture
from driftmaps.ac.model_textures import SWATCHES, swatch_uv
from driftmaps.ac.textures import kn5_texture
from driftmaps.geometry.detail.kit import PARTS, Frame, Kit
from driftmaps.geometry.primitives import MeshData

__all__ = ["BOAT_TEXTURE", "KINDS", "Boat", "ashore", "beam_of", "boat_mesh", "boat_texture"]

KINDS = ("sail", "cruiser", "runabout", "pontoon", "wrapped")
BOAT_TEXTURE = "dm_boats.dds"
HULLS = (("white", 66), ("cream", 9), ("navy", 11), ("car_red", 3), ("forest", 3), ("car_grey", 4),
         ("black", 4))  # fmt: skip
COVERS = (("bin_blue", 30), ("navy", 24), ("forest", 16), ("burgundy", 10), ("taupe", 10),
          ("black", 10))  # fmt: skip
BOTTOMS = (("burgundy", 40), ("navy", 30), ("black", 20), ("forest", 10))
_USED = ("white", "cream", "navy", "car_red", "forest", "car_grey", "black", "bin_blue",
         "burgundy", "taupe", "glass", "aluminium", "wood", "deck", "dark_metal", "tire",
         "car_silver", "soffit", "signal_yellow")  # fmt: skip
_F = Frame(0.0, 0.0, (1.0, 0.0), (0.0, 1.0))  # x right, z towards the stern


@dataclass(frozen=True)
class Boat:
    """What a boat is; where it is, `geometry.harbour` knows."""

    kind: str
    length: float  # metres
    hull: str = "white"
    cover: str = "bin_blue"
    bottom: str = "burgundy"
    mast: bool = True  # sailing boats ashore often have it taken down
    ashore: bool = False  # on stands: with a keel, and stands under it
    variant: int = 0


def pick(table, u: float) -> str:
    total = sum(w for _, w in table) * u
    for name, w in table:
        total -= w
        if total < 0:
            return name
    return table[-1][0]


def beam_of(kind: str, length: float) -> float:
    return {"sail": 0.31, "cruiser": 0.33, "runabout": 0.37, "pontoon": 0.36,
            "wrapped": 0.32}[kind] * length  # fmt: skip


def draft_of(kind: str, length: float) -> float:
    return {"sail": 0.17, "cruiser": 0.08, "runabout": 0.07, "pontoon": 0.05,
            "wrapped": 0.08}[kind] * length  # fmt: skip


def ashore(kind: str, length: float) -> float:
    """How high the waterline of a boat on stands or a trailer is above the ground."""
    return draft_of(kind, length) + 0.25


def _hull(k: Kit, b: Boat, free: float, body: float, far: bool, stern: float = 0.78) -> tuple:
    """The skin of the hull: `free` metres of freeboard amidships, `body` below the waterline;
    `stern`: the transom's width as a share of the beam. Returns its (z, half beam, sheer) rows."""
    ln, half = b.length, beam_of(b.kind, b.length) / 2
    ts = np.array([0.0, 0.45, 0.8, 1.0]) if far else np.array(
        [0.0, 0.18, 0.36, 0.52, 0.66, 0.79, 0.9, 0.97, 1.0])  # fmt: skip  # stern .. bow
    wide = np.where(ts < 0.4, stern + (1 - stern) * np.sin(ts / 0.4 * math.pi / 2),
                    np.clip(1.0 - np.maximum((ts - 0.4) / 0.6, 0.0) ** 2.3, 0.0, 1.0))  # fmt: skip
    z = ln / 2 - ts * ln
    sheer = free * (1.0 + 0.42 * np.maximum(ts - 0.3, 0.0) ** 1.6 / 0.56)
    deep = body * np.clip(1.15 - ts**3, 0.15, 1.0)
    rake = np.where(ts > 0.85, (ts - 0.85) / 0.15, 0.0) * ln * 0.055  # the stem leans forward

    def loop(w: float, y: np.ndarray, back: float) -> list:
        right = [(half * w * a, float(q), float(c + back * r)) for a, q, c, r in
                 zip(wide, y, z, rake, strict=True)]  # fmt: skip
        return right + [(-x, y0, c) for x, y0, c in right[::-1]]

    zero = np.zeros(len(ts))
    k.shell([loop(0.08, -deep, 1.2), loop(0.72, -deep * 0.55, 1.1), loop(0.9, zero + 0.06, 0.9)],
            b.bottom)  # fmt: skip
    k.shell([loop(0.9, zero + 0.06, 0.9), loop(0.985, sheer * 0.55, 0.5), loop(1.0, sheer, 0.0)],
            b.hull)  # fmt: skip
    s0, w0 = float(sheer[0]), half * stern
    k.flat([(-w0 * 0.9, 0.0, ln / 2), (w0 * 0.9, 0.0, ln / 2), (w0, s0, ln / 2),
            (-w0, s0, ln / 2)], b.hull)  # fmt: skip
    return z, half * wide, sheer


def _deck(k: Kit, rows: tuple, colour: str, drop: float = 0.03, upto: float = 1.0) -> None:
    z, w, y = rows
    for i in range(len(z) - 1):
        if 1.0 - (i + 1) / len(z) < 1.0 - upto:
            break
        a, b = float(w[i]) * 0.985, float(w[i + 1]) * 0.985
        ya, yb = float(y[i]) - drop, float(y[i + 1]) - drop
        k.flat([(-a, ya, float(z[i])), (a, ya, float(z[i])), (b, yb, float(z[i + 1])),
                (-b, yb, float(z[i + 1]))], colour)  # fmt: skip


def _house(k: Kit, x: float, y0: float, y1: float, z0: float, z1: float, colour: str,
           lean: float = 0.5, tuck: float = 0.12, glass: bool = True) -> None:  # fmt: skip
    """A deck house from z0 (its front) to z1, with a leaning front and a band of glass."""
    a, b = x, x - tuck
    zf, zb = z0 + lean, z1 - 0.1
    lo = [(-a, y0, z1), (a, y0, z1), (a, y0, z0), (-a, y0, z0)]
    hi = [(-b, y1, zb), (b, y1, zb), (b, y1, zf), (-b, y1, zf)]
    for i in range(4):
        j = (i + 1) % 4
        k.flat([lo[i], lo[j], hi[j], hi[i]], colour)
    k.flat([hi[0], hi[1], hi[2], hi[3]], colour)
    if not glass:
        return
    e = 0.012

    for i in range(4):
        j = (i + 1) % 4
        p, q, r, s = (np.array(v) for v in (lo[i], lo[j], hi[j], hi[i]))
        n = np.cross(q - p, s - p)
        n = n / max(np.linalg.norm(n), 1e-9) * e

        def at(u, v, p=p, q=q, r=r, s=s, n=n):
            return tuple((p + (q - p) * u) * (1 - v) + (s + (r - s) * u) * v + n)

        k.flat([at(0.07, 0.38), at(0.93, 0.38), at(0.93, 0.86), at(0.07, 0.86)], "glass")


def _bar(k: Kit, p, q, r: float, colour: str) -> None:
    """A thin round bar from p to q (three sides)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    ln = float(np.linalg.norm(d))
    if ln < 1e-6:
        return
    d /= ln
    a = np.cross(d, (0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0))
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    c = [a * math.cos(t) * r + b * math.sin(t) * r for t in (0.0, 2.0944, 4.18879)]
    for i in range(3):
        u, v = c[i], c[(i + 1) % 3]
        k.flat([tuple(p + u), tuple(p + v), tuple(q + v), tuple(q + u)], colour)


def _sail(k: Kit, b: Boat, far: bool) -> None:
    ln = b.length
    free = 0.075 * ln + 0.28
    rows = _hull(k, b, free, 0.045 * ln, far, stern=0.66)
    _deck(k, rows, "soffit")
    half = beam_of("sail", ln) / 2
    top = free + 0.05 * ln
    _house(k, half * 0.62, free - 0.05, top, -0.2 * ln, 0.13 * ln, "white", 0.09 * ln, 0.14)
    if not far:  # the cockpit, its spray hood and wheel
        k.box(_F, -half * 0.42, half * 0.42, free - 0.03, free + 0.015, 0.17 * ln, 0.4 * ln, "deck",
              "t")  # fmt: skip
        for s in (-1, 1):
            k.box(_F, min(s * half * 0.42, s * half * 0.55), max(s * half * 0.42, s * half * 0.55),
                  free - 0.03, free + 0.24, 0.15 * ln, 0.42 * ln, "white")  # fmt: skip
        if b.variant % 3:
            _house(k, half * 0.6, top - 0.05, top + 0.55, 0.06 * ln, 0.17 * ln, b.cover, 0.35, 0.1,
                   False)  # fmt: skip
        k.prism(_F, 0.0, 0.33 * ln, free, free + 0.95, 0.05, 0.04, 5, "aluminium")
        # Rails at the bow and the stern.
        for s in (-1, 1):
            w = [(s * half * 0.93, free + 0.62, 0.42 * ln),
                 (s * half * 0.98, free + 0.62, 0.1 * ln),
                 (s * half * 0.8, free + 0.72, -0.2 * ln), (0.0, free + 0.95, -0.47 * ln)]
            for p, q in zip(w[:-1], w[1:], strict=True):
                _bar(k, p, q, 0.014, "aluminium")
            for x, y, z in w[:-1]:
                _bar(k, (x, y - 0.66, z), (x, y, z), 0.014, "aluminium")
    if b.mast:
        z, up = -0.1 * ln, free + 1.22 * ln
        r = 0.055 + 0.004 * ln
        if far:
            k.prism(_F, 0.0, z, top - 0.1, up, r * 1.5, r * 1.2, 3, "aluminium", top=False)
        else:
            k.prism(_F, 0.0, z, top - 0.1, up, r, r * 0.8, 6, "aluminium")
            y = top + (up - top) * 0.52
            k.box(_F, -half * 0.62, half * 0.62, y, y + 0.05, z - 0.05, z + 0.05, "aluminium")
            for p in ((0.0, free * 1.35, -0.5 * ln), (0.0, free, 0.49 * ln),
                      (half * 0.9, free, z + 0.1), (-half * 0.9, free, z + 0.1)):  # fmt: skip
                _bar(k, p, (0.0, up - 0.1, z), 0.011, "dark_metal")
            # The furled foresail round its stay.
            _bar(k, (0.0, free * 1.35 + 0.4, -0.485 * ln), (0.0, free + 1.0 * ln, -0.175 * ln),
                 0.06, "white" if b.variant % 2 else b.cover)  # fmt: skip
        # The boom with the mainsail folded under its cover.
        yb, zb = top + 0.75, 0.32 * ln
        lo, w = yb - 0.06, 0.13
        k.box(_F, -w, w, lo, lo + 0.34, z + 0.1, zb, b.cover, "rltf")
    if b.ashore:
        d = draft_of("sail", ln)
        k.box(_F, -0.09, 0.09, -d, -0.03 * ln, -0.1 * ln, 0.1 * ln, b.bottom, "rlfkb")
        if not far:
            k.box(_F, -0.04, 0.04, -d * 0.75, 0.05, 0.4 * ln, 0.46 * ln, b.bottom, "rlfkb")


def _cruiser(k: Kit, b: Boat, far: bool) -> None:
    ln = b.length
    free = 0.1 * ln + 0.25
    rows = _hull(k, b, free, 0.07 * ln, far, stern=0.9)
    _deck(k, rows, "white")
    half = beam_of("cruiser", ln) / 2
    top = free + 0.5 + 0.07 * ln
    _house(k, half * 0.78, free - 0.05, top, -0.22 * ln, 0.17 * ln, "white", 0.11 * ln, 0.18)
    fly = ln > 9.5 and b.variant % 2 == 0
    if fly:
        _house(k, half * 0.62, top, top + 0.75, -0.06 * ln, 0.15 * ln, "white", 0.25, 0.05, False)
        k.box(_F, -half * 0.66, half * 0.66, top + 2.0, top + 2.07, -0.05 * ln, 0.17 * ln, b.cover)
        for x in (-half * 0.6, half * 0.6):
            for z in (-0.03 * ln, 0.15 * ln):
                _bar(k, (x, top + 0.1, z), (x, top + 2.0, z), 0.025, "aluminium")
    else:  # canvas over the cockpit
        _house(k, half * 0.72, top - 0.35, top + 0.35, 0.1 * ln, 0.36 * ln, b.cover, 0.4, 0.15,
               False)  # fmt: skip
    if far:
        return
    k.box(_F, -half * 0.86, half * 0.86, 0.12, 0.2, 0.5 * ln, 0.5 * ln + 0.7, "deck", "rltbf")
    arch = top + (0.9 if not fly else 2.4)
    for x in (-half * 0.7, half * 0.7):
        _bar(k, (x, free, 0.3 * ln), (x * 0.85, arch, 0.2 * ln), 0.05, "white")
    _bar(k, (-half * 0.6, arch, 0.2 * ln), (half * 0.6, arch, 0.2 * ln), 0.06, "white")
    k.prism(_F, 0.0, 0.2 * ln, arch, arch + 0.2, 0.24, 0.22, 8, "white")
    w = [(half * 0.95, free + 0.65, -0.02 * ln), (half * 0.78, free + 0.75, -0.24 * ln),
         (half * 0.42, free + 0.9, -0.4 * ln), (0.0, free + 1.0, -0.51 * ln)]  # fmt: skip
    for s in (-1, 1):
        for p, q in zip(w[:-1], w[1:], strict=True):
            _bar(k, (s * p[0], *p[1:]), (s * q[0], *q[1:]), 0.016, "aluminium")
        for p in w[:-1]:
            _bar(k, (s * p[0], p[1] - 0.6, p[2]), (s * p[0], *p[1:]), 0.014, "aluminium")


def _outboard(k: Kit, z: float, y: float, colour: str, size: float = 1.0) -> None:
    k.box(_F, -0.2 * size, 0.2 * size, y, y + 0.62 * size, z + 0.05, z + 0.6 * size, colour)
    k.box(_F, -0.08, 0.08, y - 0.85 * size, y, z + 0.18, z + 0.4 * size, "car_grey", "rlfk")


def _runabout(k: Kit, b: Boat, far: bool) -> None:
    ln = b.length
    free = 0.07 * ln + 0.2
    rows = _hull(k, b, free, 0.06 * ln, far, stern=0.92)
    half = beam_of("runabout", ln) / 2
    if b.variant % 3 == 0:  # under its cover
        z, w, y = rows
        ridge = [float(v) + 0.35 for v in y]
        for i in range(len(z) - 1):
            for s in (-1, 1):
                p = [(s * float(w[i]), float(y[i]), float(z[i])),
                     (s * float(w[i + 1]), float(y[i + 1]), float(z[i + 1])),
                     (0.0, ridge[i + 1], float(z[i + 1])), (0.0, ridge[i], float(z[i]))]
                k.flat(p if s > 0 else p[::-1], b.cover)
        k.flat([(-float(w[0]), float(y[0]), float(z[0])), (float(w[0]), float(y[0]), float(z[0])),
                (0.0, ridge[0], float(z[0]))], b.cover)  # fmt: skip
    else:
        _deck(k, rows, "white")
        k.box(_F, -half * 0.72, half * 0.72, free - 0.03, free + 0.01, -0.02 * ln, 0.42 * ln,
              "taupe", "t")  # fmt: skip
        y0 = free - 0.02
        for zf in (-0.1 * ln,):  # the windscreen: seen from both sides
            p = [(-half * 0.8, y0, zf + 0.35), (half * 0.8, y0, zf + 0.35),
                 (half * 0.68, y0 + 0.5, zf + 0.75), (-half * 0.68, y0 + 0.5, zf + 0.75)]
            k.flat(p, "glass")
            k.flat(p[::-1], "glass")
        if not far:
            for x in (-half * 0.4, half * 0.4):
                k.box(_F, x - 0.25, x + 0.25, free, free + 0.35, 0.07 * ln, 0.07 * ln + 0.5,
                      "cream")  # fmt: skip
                k.box(_F, x - 0.25, x + 0.25, free + 0.3, free + 0.75, 0.07 * ln + 0.42,
                      0.07 * ln + 0.55, "cream")  # fmt: skip
            k.box(_F, -half * 0.7, half * 0.7, free, free + 0.38, 0.33 * ln, 0.42 * ln, "cream")
    _outboard(k, ln / 2, free - 0.1, "black" if b.variant % 2 else "white", 1.0)


def _pontoon(k: Kit, b: Boat, far: bool) -> None:
    ln = b.length
    half = beam_of("pontoon", ln) / 2
    y = 0.62
    for s in (-1, 1):
        x = s * half * 0.72
        r, z0, z1 = 0.32, -ln / 2 + 0.7, ln / 2 - 0.1
        sides = 4 if far else 8
        ring = [(x + r * math.cos(a), 0.18 + r * math.sin(a)) for a in
                (2 * math.pi * i / sides for i in range(sides))]  # fmt: skip
        for i in range(sides):
            (xa, ya), (xb, yb) = ring[i], ring[(i + 1) % sides]
            k.flat([(xa, ya, z1), (xa, ya, z0), (xb, yb, z0), (xb, yb, z1)][::-1], "aluminium")
            k.flat([(xa, ya, z0), (x, 0.3, -ln / 2), (xb, yb, z0)][::-1], "aluminium")
    k.box(_F, -half, half, y - 0.12, y, -ln / 2 + 0.2, ln / 2, "taupe")
    c = b.hull if b.hull != "white" else "car_silver"
    for x0, x1, z0, z1 in ((-half + 0.05, -half + 0.1, -0.42 * ln, 0.46 * ln),
                           (half - 0.1, half - 0.05, -0.42 * ln, 0.46 * ln),
                           (-half + 0.1, -0.4, -0.42 * ln, -0.42 * ln + 0.05),
                           (0.4, half - 0.1, -0.42 * ln, -0.42 * ln + 0.05),
                           (-half + 0.1, half * 0.5, 0.46 * ln - 0.05, 0.46 * ln)):  # fmt: skip
        k.box(_F, x0, x1, y + 0.06, y + 0.72, z0, z1, c, "rltbfk")
    for x in (-half * 0.62, half * 0.62):
        k.box(_F, x - 0.35, x + 0.35, y, y + 0.45, -0.38 * ln, -0.12 * ln, "cream")
    k.box(_F, half * 0.2, half * 0.75, y, y + 1.0, 0.02 * ln, 0.09 * ln, c)
    roof = y + 2.05
    k.box(_F, -half * 0.95, half * 0.95, roof, roof + 0.08, 0.0, 0.42 * ln, b.cover)
    for x in (-half * 0.92, half * 0.92):
        for z in (0.03 * ln, 0.4 * ln):
            _bar(k, (x, y, 0.21 * ln), (x, roof, z), 0.02, "aluminium")
    _outboard(k, ln / 2 - 0.15, 0.45, "black", 1.0)


def _wrapped(k: Kit, b: Boat, far: bool) -> None:
    """Stored for the winter: a tight cover from the gunwale up to a ridge."""
    ln = b.length
    free = 0.09 * ln + 0.2
    z, w, y = _hull(k, b, free, 0.07 * ln, far, stern=0.88)
    high = 0.35 + 0.075 * ln
    t = (z.max() - z) / ln
    ridge = y + high * np.clip(np.interp(t, [0.0, 0.25, 0.6, 1.0], [0.75, 1.0, 0.9, 0.12]), 0, 1)
    for i in range(len(z) - 1):
        for s in (-1, 1):
            a = [(s * float(w[i]) * 1.01, float(y[i]) - 0.12, float(z[i])),
                 (s * float(w[i + 1]) * 1.01, float(y[i + 1]) - 0.12, float(z[i + 1]))]
            m = [(s * float(w[i + 1]) * 0.62, float(y[i + 1] * 0.35 + ridge[i + 1] * 0.65),
                  float(z[i + 1])), (s * float(w[i]) * 0.62,
                  float(y[i] * 0.35 + ridge[i] * 0.65), float(z[i]))]  # fmt: skip
            r = [(0.0, float(ridge[i]), float(z[i])), (0.0, float(ridge[i + 1]), float(z[i + 1]))]
            for p in ([*a, *m], [m[1], m[0], r[1], r[0]]):
                k.flat(p if s > 0 else p[::-1], b.cover)
    y0, r0, w0, z0 = float(y[0]), float(ridge[0]), float(w[0]), float(z[0])
    k.flat([(-w0, y0 - 0.12, z0), (w0, y0 - 0.12, z0), (w0 * 0.62, y0 * 0.35 + r0 * 0.65, z0),
            (0.0, r0, z0), (-w0 * 0.62, y0 * 0.35 + r0 * 0.65, z0)], b.cover)  # fmt: skip


def _stands(k: Kit, b: Boat) -> None:
    """Jack stands beside the hull and blocks under the keel."""
    ln, half = b.length, beam_of(b.kind, b.length) / 2
    low = -ashore(b.kind, ln)
    up = -0.02 * ln
    for z in (-0.18 * ln, 0.25 * ln):
        for s in (-1, 1):
            foot = s * half * 1.0
            _bar(k, (foot, low, z), (s * half * 0.74, up, z), 0.04, "signal_yellow")
            _bar(k, (foot, low + 0.02, z - 0.3), (foot, low + 0.02, z + 0.3), 0.035,
                 "signal_yellow")  # fmt: skip
        k.box(_F, -0.2, 0.2, low, low + 0.25, z - 0.15, z + 0.15, "wood")


_MAKE = {"sail": _sail, "cruiser": _cruiser, "runabout": _runabout, "pontoon": _pontoon,
         "wrapped": _wrapped}  # fmt: skip


@functools.lru_cache(maxsize=1024)
def boat_mesh(b: Boat, far: bool = False) -> MeshData:
    """The boat in its own frame (module notes)."""
    k = Kit()
    _MAKE[b.kind](k, b, far)
    if b.ashore and not far:
        _stands(k, b)
    m = k.mesh(PARTS)
    return MeshData(m.positions, m.normals, _own_uvs(m.uvs), m.tangents, m.indices)


def room(x: float, z: float, heading: float, kind: str, length: float,
         pad: float = 0.0) -> shapely.Polygon:  # fmt: skip
    """The water or ground a boat needs; `heading` as `harbour.Moored.heading`."""
    c, s = math.cos(heading), math.sin(heading)
    a, b = length / 2 + pad, beam_of(kind, length) / 2 + pad
    return shapely.Polygon([(x + c * u - s * v, z + s * u + c * v)
                            for u, v in ((a, b), (-a, b), (-a, -b), (a, -b))])  # fmt: skip


# --------------------------------------------------------------------------------------------
# Texture
# --------------------------------------------------------------------------------------------

_CELL, _COLS = 16, 8


def _own_uvs(uvs: np.ndarray) -> np.ndarray:
    """Coordinates on the parts atlas -> on `BOAT_TEXTURE`."""
    at = np.array([swatch_uv(n) for n in _USED])
    _, k = cKDTree(at).query(np.asarray(uvs, np.float64))
    return np.stack([(k % _COLS + 0.5) / _COLS, (k // _COLS + 0.5) / 4.0], axis=1)


@functools.lru_cache(maxsize=1)
def boat_texture() -> Texture:
    img = Image.new("RGB", (_CELL * _COLS, _CELL * 4), (128, 128, 128))
    for i, n in enumerate(_USED):
        x, y = i % _COLS * _CELL, i // _COLS * _CELL
        img.paste(SWATCHES[n], (x, y, x + _CELL, y + _CELL))
    return kn5_texture(BOAT_TEXTURE, img, "BC1")
