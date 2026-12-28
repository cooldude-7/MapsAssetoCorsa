"""Footprints for detailed houses: squared up, taken apart into rectangles, chimneys found.

Real house outlines are almost always square-cornered, drawn with a few centimetres of noise.
`square_up` turns one into clean right angles without moving a wall by more than `MAX_MOVE_M`
(45 degree bays are kept as cut corners). `rectangles` covers it with overlapping rectangles:
the main body, then a wing for every part that sticks out. Anything it cannot do faithfully
returns None, and the building keeps its plain shape.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from driftmaps.geometry.detail.kit import P2

__all__ = ["Bump", "Outline", "Rect", "main_axis", "rectangles", "square_up"]

MAX_MOVE_M = 0.6
MERGE_M = 0.35  # wall lines this close together become one


@dataclass(frozen=True)
class Rect:
    x0: float
    z0: float
    x1: float
    z1: float

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def d(self) -> float:
        return self.z1 - self.z0


@dataclass
class Bump:
    """A small box on a wall: a chimney chase. `a` -> `b` is its foot along the wall (ring
    direction), `depth` how far it stands out."""

    a: P2
    b: P2
    depth: float


@dataclass
class Outline:
    """A squared-up footprint in the house's frame. `ring` runs clockwise in (x, z) with the
    outside on the left of each edge; `square` is the same outline with its cut corners
    filled; `cuts` are the cut corners as lines (nx, nz, c): inside where nx x + nz z <= c."""

    ring: list[P2]
    square: list[P2]
    cuts: list[tuple[float, float, float, P2]] = field(default_factory=list)
    bumps: list[Bump] = field(default_factory=list)

    @property
    def polygon(self) -> shapely.Polygon:
        return shapely.Polygon(self.ring)


def _cluster(vals: list[tuple[float, float]], tol: float) -> list[tuple[float, float, float]]:
    """(low, high, weighted mean) groups of (value, weight) closer than `tol` together."""
    out: list[list[float]] = []
    for v, w in sorted(vals):
        if out and v - out[-1][2] / out[-1][3] <= tol:
            g = out[-1]
            g[1], g[2], g[3] = v, g[2] + v * w, g[3] + w
        else:
            out.append([v, v, v * w, w])
    return [(g[0], g[1], g[2] / g[3]) for g in out]


def _snap(groups, v: float) -> float:
    return min(groups, key=lambda g: abs(g[2] - v))[2]


def _clean(ring: list[P2], tol: float = 0.02) -> list[P2]:
    """Without repeated points and points in the middle of a straight wall."""
    changed = True
    pts = list(ring)
    while changed and len(pts) > 3:
        changed = False
        for i in range(len(pts)):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            ux, uz, vx, vz = b[0] - a[0], b[1] - a[1], c[0] - b[0], c[1] - b[1]
            if math.hypot(ux, uz) < tol or (
                abs(ux * vz - uz * vx) < 1e-3 * max(1.0, math.hypot(ux, uz) * math.hypot(vx, vz))
            ):
                pts.pop(i)
                changed = True
                break
    return pts


def _is_axis(a: P2, b: P2) -> str:
    dx, dz = abs(b[0] - a[0]), abs(b[1] - a[1])
    if dz <= 0.22 * dx:
        return "h"
    if dx <= 0.22 * dz:
        return "v"
    return "d"


def main_axis(ring: np.ndarray, near: np.ndarray) -> np.ndarray:
    """The direction (unit XZ) most of the walls follow, picked nearest to `near`."""
    d = np.roll(ring, -1, axis=0) - ring
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.arctan2(d[:, 1], d[:, 0])
    ref = math.atan2(float(near[1]), float(near[0]))
    q = math.pi / 2
    rel = (ang - ref + q / 2) % q - q / 2  # angle from the reference, a quarter turn at most
    best, a = -1.0, 0.0
    for r in rel:
        close = np.abs((rel - r + q / 2) % q - q / 2) < math.radians(4)
        w = float(ln[close].sum())
        if w > best + 1e-6:
            off = (rel[close] - r + q / 2) % q - q / 2
            best, a = w, float(r + np.average(off, weights=ln[close]))
    t = ref + a
    return np.array([math.cos(t), math.sin(t)])


def square_up(ring: Sequence[P2]) -> Outline | None:
    """The outline with true right angles, or None when it is not that kind of building."""
    pts = _clean([(float(x), float(z)) for x, z in ring], 0.05)
    n = len(pts)
    if n < 4 or n > 72:
        return None
    kinds = [_is_axis(pts[i], pts[(i + 1) % n]) for i in range(n)]
    ln = [math.dist(pts[i], pts[(i + 1) % n]) for i in range(n)]
    slanted = sum(v for v, k in zip(ln, kinds, strict=True) if k == "d")
    if slanted > 0.22 * sum(ln):
        return None
    vs = [(0.5 * (pts[i][0] + pts[(i + 1) % n][0]), ln[i]) for i in range(n) if kinds[i] == "v"]
    hs = [(0.5 * (pts[i][1] + pts[(i + 1) % n][1]), ln[i]) for i in range(n) if kinds[i] == "h"]
    if len(vs) < 2 or len(hs) < 2:
        return None
    gx, gz = _cluster(vs, MERGE_M), _cluster(hs, MERGE_M)
    out: list[P2] = []
    for i in range(n):
        prev, nxt = kinds[i - 1], kinds[i]
        x, z = pts[i]
        for k, j in ((prev, i - 1), (nxt, i)):
            a, b = pts[j], pts[(j + 1) % n]
            if k == "v":
                x = _snap(gx, 0.5 * (a[0] + b[0]))
            elif k == "h":
                z = _snap(gz, 0.5 * (a[1] + b[1]))
        if prev == nxt and prev in "hv" and out:
            # Two walls in line but offset (a step too small to have been drawn): join them
            # with a corner so the ring stays square.
            j = i - 1
            a, b = pts[j], pts[i]
            if prev == "h":
                z0 = _snap(gz, 0.5 * (a[1] + b[1]))
                if abs(z0 - z) > 1e-9:
                    out.append((x, z0))
            else:
                x0 = _snap(gx, 0.5 * (a[0] + b[0]))
                if abs(x0 - x) > 1e-9:
                    out.append((x0, z))
        out.append((x, z))
    out = _clean(out)
    if len(out) < 4:
        return None
    src, got = shapely.Polygon(pts), shapely.Polygon(out)
    if not got.is_valid or got.area < 1e-6 or not src.is_valid:
        return None
    inter = src.intersection(got).area
    if inter / src.union(got).area < 0.9:
        return None
    if shapely.hausdorff_distance(src.exterior, got.exterior) > MAX_MOVE_M:
        return None
    if got.exterior.is_ccw:
        out.reverse()
    o = _fill_corners(out)
    if o is not None:
        _take_bumps(o)
    return o


def _fill_corners(ring: list[P2]) -> Outline | None:
    n = len(ring)
    square: list[P2] = []
    cuts = []
    poly = shapely.Polygon(ring)
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        square.append(a)
        if _is_axis(a, b) == "d":
            corners = [(a[0], b[1]), (b[0], a[1])]
            m = [(0.7 * c[0] + 0.15 * (a[0] + b[0]), 0.7 * c[1] + 0.15 * (a[1] + b[1]))
                 for c in corners]  # fmt: skip
            free = [c for c, q in zip(corners, m, strict=True)
                    if not poly.contains(shapely.Point(q))]  # fmt: skip
            if not free:
                return None
            square.append(free[0])
            dx, dz = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dz)
            nx, nz = -dz / ln, dx / ln
            cuts.append((nx, nz, nx * a[0] + nz * a[1], free[0]))
    square = _clean(square)
    sq = shapely.Polygon(square)
    if not sq.is_valid or any(
        _is_axis(square[i], square[(i + 1) % len(square)]) == "d" for i in range(len(square))
    ):
        return None
    return Outline(ring, square, cuts)


def _take_bumps(o: Outline) -> None:
    """Cut chimney chases (0.35-1.1 m deep, 0.8-2.4 m wide boxes) off the outline."""
    if o.cuts:
        return
    again = True
    while again and len(o.ring) > 6:
        again = False
        n = len(o.ring)
        for i in range(n):
            p = [o.ring[(i + k) % n] for k in range(-1, 5)]
            # wall p0 -> p1, out p1 -> p2, along p2 -> p3, back p3 -> p4, wall p4 -> p5
            out = (p[2][0] - p[1][0], p[2][1] - p[1][1])
            back = (p[4][0] - p[3][0], p[4][1] - p[3][1])
            depth, w = math.hypot(*out), math.dist(p[2], p[3])
            if not (0.35 <= depth <= 1.1 and 0.8 <= w <= 2.4):
                continue
            if abs(out[0] + back[0]) + abs(out[1] + back[1]) > 0.02:
                continue
            d1 = (p[1][0] - p[0][0], p[1][1] - p[0][1])
            d2 = (p[5][0] - p[4][0], p[5][1] - p[4][1])
            if d1[0] * d2[0] + d1[1] * d2[1] <= 0:
                continue
            nrm = (-d1[1], d1[0])
            if nrm[0] * out[0] + nrm[1] * out[1] <= 0:  # a notch, not a bump
                continue
            o.bumps.append(Bump(p[1], p[4], depth))
            drop = {(i + k) % n for k in (0, 1, 2, 3)}
            o.ring = _clean([q for k, q in enumerate(o.ring) if k not in drop])
            o.square = list(o.ring)
            again = True
            break


def rectangles(o: Outline, limit: int = 16) -> list[Rect] | None:
    """The main rectangle first, then wings, together covering the filled-in outline."""
    ring = o.square
    poly = shapely.Polygon(ring)
    xs = sorted({round(p[0], 6) for p in ring})
    zs = sorted({round(p[1], 6) for p in ring})
    nx, nz = len(xs) - 1, len(zs) - 1
    if nx < 1 or nz < 1 or nx > 30 or nz > 30:
        return None
    mx = np.array([0.5 * (xs[i] + xs[i + 1]) for i in range(nx)])
    mz = np.array([0.5 * (zs[j] + zs[j + 1]) for j in range(nz)])
    gx, gz = np.meshgrid(mx, mz, indexing="ij")
    inside = shapely.contains_xy(poly, gx.ravel(), gz.ravel()).reshape(nx, nz)
    if not inside.any():
        return None
    best = []
    for i0 in range(nx):
        for j0 in range(nz):
            for i1 in range(i0 + 1, nx + 1):
                if not inside[i1 - 1, j0]:
                    break
                for j1 in range(j0 + 1, nz + 1):
                    if not inside[i0:i1, j0:j1].all():
                        break
                    best.append((i0, j0, i1, j1))

    def rect(c) -> Rect:
        return Rect(xs[c[0]], zs[c[1]], xs[c[2]], zs[c[3]])

    main = max(best, key=lambda c: (round(min(rect(c).w, rect(c).d) * math.sqrt(
        rect(c).w * rect(c).d), 6), c))  # fmt: skip
    out = [main]
    left = inside.copy()
    left[main[0] : main[2], main[1] : main[3]] = False
    cell = np.outer(np.diff(xs), np.diff(zs))
    while left.any():
        if len(out) >= limit:
            return None

        def gain(c) -> tuple[float, float]:
            new = float((cell * left)[c[0] : c[2], c[1] : c[3]].sum())
            return (round(new, 6), min(rect(c).w, rect(c).d))

        c = max(best, key=gain)
        if gain(c)[0] <= 0:
            return None
        out.append(c)
        left[c[0] : c[2], c[1] : c[3]] = False
    return [rect(c) for c in out]
