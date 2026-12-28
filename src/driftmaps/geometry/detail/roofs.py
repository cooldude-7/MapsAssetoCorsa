"""Roofs with overhangs, wings, gables and dormers.

A roof is a set of `Part`s. A part is a convex footprint polygon whose edges are either eaves
(a plane rises inwards from the edge at `pitch`) or gable ends (no plane: the roof stops there
in a triangle). Its height over a point is `z0 + min(pitch x distance from each eave edge)`.
The whole roof is the highest part at every point, so hips, valleys, cross gables over a garage
and dormers all come out of the same few lines: a wing simply runs into the main roof and
disappears under it, and no hole can open between them.

Every part reaches `eave` metres past its eave edges and `rake` metres past its gable ends. The
mesh has the shingled top, a fascia `thick` deep around the edge, and a soffit under the
overhang. `profile` gives the height of the roof along a wall line, for the walls below.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely

from driftmaps.ac.model_textures import MODULE_M
from driftmaps.geometry.detail.kit import P2, Kit

__all__ = ["Part", "RoofShape", "rect_part"]

EPS = 1e-7


def clip(poly: list[P2], a: float, b: float, c: float) -> list[P2]:
    """The part of a convex polygon where a x + b z + c >= 0."""
    out: list[P2] = []
    n = len(poly)
    d = [a * p[0] + b * p[1] + c for p in poly]
    for i in range(n):
        j = (i + 1) % n
        if d[i] >= -EPS:
            out.append(poly[i])
        if (d[i] > EPS and d[j] < -EPS) or (d[i] < -EPS and d[j] > EPS):
            t = d[i] / (d[i] - d[j])
            p, q = poly[i], poly[j]
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out if len(out) >= 3 else []


def area(poly: Sequence[P2]) -> float:
    s = 0.0
    x0, z0 = poly[-1]
    for x1, z1 in poly:
        s += x0 * z1 - x1 * z0
        x0, z0 = x1, z1
    return 0.5 * s


@dataclass
class Part:
    """A convex roof part. `pts` run clockwise in the (x, z) plane like building rings (outside
    is on the left of each edge); `pitch[i]` is the rise per metre from edge i -> i + 1, or 0
    for a gable end. `z0` is the height at the eave edges."""

    pts: list[P2]
    pitch: list[float]
    z0: float
    eave: float = 0.45
    rake: float = 0.3
    kind: str = "main"  # "main", "wing", "gable", "dormer", "porch", "bay"
    over: list[float] | None = None  # overhang per edge (None: `eave` or `rake`)
    wall: str | None = None  # wall band of the faces between this part and a lower one
    # filled by __post_init__: (plane a, b, c with height = a x + b z + c), cells
    planes: list[tuple[float, float, float] | None] = field(default_factory=list, repr=False)
    outer: list[P2] = field(default_factory=list, repr=False)
    cells: list[tuple[list[P2], tuple[float, float, float]]] = field(
        default_factory=list, repr=False)  # fmt: skip
    inner_cells: list = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        n = len(self.pts)
        lines = []
        self.planes = []
        for i in range(n):
            p, q = self.pts[i], self.pts[(i + 1) % n]
            dx, dz = q[0] - p[0], q[1] - p[1]
            ln = math.hypot(dx, dz)
            nx, nz = -dz / ln, dx / ln  # outward
            lines.append((nx, nz, nx * p[0] + nz * p[1]))
            k = self.pitch[i]
            self.planes.append(
                (-k * nx, -k * nz, self.z0 + k * lines[-1][2]) if k > 0 else None
            )
        self.lines = lines
        if self.over is None:
            self.over = [self.eave if k > 0 else self.rake for k in self.pitch]
        off = self.over
        self.outer = []
        for i in range(n):  # the corner between edge i - 1 and edge i, moved out
            (a0, b0, c0), (a1, b1, c1) = lines[i - 1], lines[i]
            c0, c1 = c0 + off[i - 1], c1 + off[i]
            det = a0 * b1 - a1 * b0
            if abs(det) < 1e-9:
                self.outer.append((self.pts[i][0] + a1 * off[i], self.pts[i][1] + b1 * off[i]))
            else:
                self.outer.append(((c0 * b1 - c1 * b0) / det, (a0 * c1 - a1 * c0) / det))
        self.cells = self._cells(self.outer)
        self.inner_cells = self._cells(list(self.pts))
        self.shape = shapely.Polygon(self.pts)

    def _cells(self, poly: list[P2]):
        out = []
        for i, pl in enumerate(self.planes):
            if pl is None:
                continue
            cell = list(poly)
            for j, other in enumerate(self.planes):
                if j == i or other is None or not cell:
                    continue
                cell = clip(cell, other[0] - pl[0], other[1] - pl[1], other[2] - pl[2])
            if cell and abs(area(cell)) > 1e-6:
                out.append((cell, pl))
        return out

    def height(self, x: float, z: float) -> float:
        return min(p[0] * x + p[1] * z + p[2] for p in self.planes if p is not None)

    def inside(self, x: float, z: float, grow: bool = False, tol: float = 1e-6) -> bool:
        for i, (a, b, c) in enumerate(self.lines):
            off = self.over[i] if grow else 0.0
            if a * x + b * z - c > off + tol:
                return False
        return True

    @property
    def top(self) -> float:
        return max((self.height(x, z) for c, _ in self.cells for x, z in c), default=self.z0)


def rect_part(x0: float, z0: float, x1: float, z1: float, eave_y: float, pitch: float,
              gables: str = "", **kw) -> Part:  # fmt: skip
    """A rectangular part. `gables` names its gable ends: "n" (low z), "s" (high z), "w"
    (low x), "e" (high x); the other edges are eaves."""
    # Clockwise in (x, z) with the outside on the left: north edge first, west to east? The
    # building rings' rule (outward = (-dz, dx)) gives: south edge towards +x.
    pts = [(x0, z1), (x1, z1), (x1, z0), (x0, z0)]
    names = "senw"
    return Part(pts, [0.0 if c in gables else pitch for c in names], eave_y, **kw)


class RoofShape:
    """The upper envelope of a roof's parts."""

    def __init__(self, parts: Sequence[Part], thick: float = 0.17) -> None:
        self.parts = list(parts)
        self.thick = thick
        # Rectangles in front of a wall (first edge on the wall, then outwards) where a gable
        # breaks the eave line: the main roof and the wings do not overhang there.
        self.notches: list[list[P2]] = []
        # Per part: overhangs left sticking out of a higher part's wall (`_find_buried`).
        self.buried: list[list[list[P2]]] = [[] for _ in self.parts]
        self.cut_ends: list[list[tuple[P2, P2]]] = [[] for _ in self.parts]

    # -- heights ----------------------------------------------------------------------------

    def height(self, x: float, z: float, skip: int = -1) -> float:
        """The roof over a point inside the walls (-inf outside every part)."""
        return max((p.height(x, z) for i, p in enumerate(self.parts)
                    if i != skip and p.inside(x, z)), default=-math.inf)  # fmt: skip

    def _breaks(self, a: P2, b: P2, grow: bool) -> list[float]:
        """Where along a -> b (0..1) any part starts, ends, changes plane or crosses another."""
        ts = {0.0, 1.0}
        dx, dz = b[0] - a[0], b[1] - a[1]
        lin = []
        for p in self.parts:
            for i, (nx, nz, c) in enumerate(p.lines):
                den = nx * dx + nz * dz
                if abs(den) > 1e-9:
                    for off in (0.0, p.over[i]) if grow else (0.0,):
                        ts.add((c + off - nx * a[0] - nz * a[1]) / den)
            for pl in p.planes:
                if pl is not None:
                    lin.append((pl[0] * a[0] + pl[1] * a[1] + pl[2], pl[0] * dx + pl[1] * dz))
        if grow:
            for q in self.notches:
                for i in range(4):
                    (px, pz), (qx, qz) = q[i], q[(i + 1) % 4]
                    nx, nz = -(qz - pz), qx - px
                    den = nx * dx + nz * dz
                    if abs(den) > 1e-9:
                        ts.add((nx * px + nz * pz - nx * a[0] - nz * a[1]) / den)
        for i in range(len(lin)):
            for j in range(i):
                den = lin[i][1] - lin[j][1]
                if abs(den) > 1e-9:
                    for off in (0.0, self.thick, -self.thick) if grow else (0.0,):
                        ts.add((lin[j][0] - lin[i][0] + off) / den)
        t = sorted(v for v in ts if 0.0 <= v <= 1.0)
        ln = math.hypot(dx, dz)
        out = [t[0]]
        for v in t[1:]:
            if (v - out[-1]) * ln > 1e-4:
                out.append(v)
        out[-1] = 1.0
        return out

    def profile(self, a: P2, b: P2, inward: float = 1e-3
                ) -> list[tuple[float, float, float, float]]:  # fmt: skip
        """The roof height along the wall a -> b: pieces (t0, y0, t1, y1), t in 0..1, linear
        in between, taken `inward` inside the wall. Pieces without a roof are left out."""
        dx, dz = b[0] - a[0], b[1] - a[1]
        ln = math.hypot(dx, dz)
        ix, iz = dz / ln * inward, -dx / ln * inward
        pieces: list[tuple[float, float, float, float]] = []
        ts = self._breaks(a, b, False)
        for t0, t1 in zip(ts[:-1], ts[1:], strict=True):
            tm = 0.5 * (t0 + t1)
            mx, mz = a[0] + dx * tm + ix, a[1] + dz * tm + iz
            best, val = None, -math.inf
            for p in self.parts:
                if p.inside(mx, mz):
                    h = p.height(mx, mz)
                    if h > val:
                        best, val = p, h
            if best is None:
                continue
            y0 = best.height(a[0] + dx * t0, a[1] + dz * t0)
            y1 = best.height(a[0] + dx * t1, a[1] + dz * t1)
            if pieces and abs(pieces[-1][2] - t0) < 1e-9 and abs(pieces[-1][3] - y0) < 1e-6:
                q = pieces[-1]
                s0 = (q[3] - q[1]) / max(q[2] - q[0], 1e-9)
                s1 = (y1 - y0) / max(t1 - t0, 1e-9)
                if abs(s0 - s1) < 1e-6:
                    pieces[-1] = (q[0], q[1], t1, y1)
                    continue
            pieces.append((t0, y0, t1, y1))
        return pieces

    # -- faces ------------------------------------------------------------------------------

    def _visible(self, i: int, cell: list[P2], pl):
        """What of part i's cell shows: minus where another part is higher, inside that part's
        walls or, under its overhang, close enough to touch it."""
        cuts = []
        for j, q in enumerate(self.parts):
            if j == i:
                continue
            for other, op in q.cells:
                d = (op[0] - pl[0], op[1] - pl[1], op[2] - pl[2])
                if abs(d[0]) < 1e-9 and abs(d[1]) < 1e-9 and abs(d[2]) < 1e-6:
                    if j > i:
                        continue  # the same plane: drawn once, by the later part
                    piece = list(other)
                else:
                    piece = clip(list(other), d[0], d[1], d[2])
                    if piece:
                        piece = clip(piece, -d[0], -d[1], self.thick - d[2])
                if piece:
                    cuts.append(piece)
            for other, op in q.inner_cells:
                piece = clip(list(other), op[0] - pl[0], op[1] - pl[1], op[2] - pl[2] - 1e-6)
                if piece:
                    cuts.append(piece)
        if self.parts[i].kind in ("main", "wing"):
            cuts += self.notches
        return _difference(cell, cuts + self.buried[i])

    def _notched(self, i: int, x: float, z: float) -> bool:
        if self.parts[i].kind not in ("main", "wing"):
            return False
        for q in self.notches:
            s = [(b[0] - a[0]) * (z - a[1]) - (b[1] - a[1]) * (x - a[0])
                 for a, b in zip(q, q[1:] + q[:1], strict=True)]  # fmt: skip
            if min(s) > 0 or max(s) < 0:
                return True
        return False

    def emit(self, kit: Kit, band: str, fascia: str, soffit: str | None = "soffit",
             u0: float = 0.0, gutter: str | None = None, near: Kit | None = None,
             street: P2 | None = None, under: Kit | None = None) -> None:  # fmt: skip
        """Add the shingles, fascia and soffit (and gutters along the eaves) to a kit; the
        soffit and gutters to `near` instead, when given. `under` takes the soffit.
        Gutters only on the eaves that face `street`, when that direction is given."""
        t = self.thick
        near = near or kit
        under = under or near
        self._find_buried()
        planes: dict[tuple[int, int, int], list] = {}
        for i, p in enumerate(self.parts):
            for cell, pl in p.cells:
                seen = self._visible(i, cell, pl)
                if not seen.is_empty:  # parts in one plane become one face
                    key = (round(pl[0] * 1e6), round(pl[1] * 1e6), round(pl[2] * 1e4))
                    planes.setdefault(key, [pl, p.z0]).append(seen)
        for pl, z0, *seen in planes.values():
            face = shapely.union_all(seen, grid_size=1e-5) if len(seen) > 1 else seen[0]
            for strip in _strips(face, pl, z0):
                for tri in _convex_pieces(strip):
                    pts = [(x, pl[0] * x + pl[1] * z + pl[2], z) for x, z in tri]
                    kit.slope(pts, (pl[0], pl[1]), z0, band, u0)
        for i, p in enumerate(self.parts):
            for cell, pl in p.cells:
                if soffit and max(p.over) > 0:
                    for tri in self._under(i, cell, pl):
                        pts = [(x, pl[0] * x + pl[1] * z + pl[2] - t, z) for x, z in tri]
                        under.flat(pts[::-1], soffit)
            self._edges(kit, i, p, fascia, gutter, near, street)
        for q in self.notches:
            self._caps(kit, q, fascia)

    def _caps(self, kit: Kit, q: list[P2], colour: str) -> None:
        """Close the cut ends of the eaves on both sides of a notch."""
        t = self.thick
        for a, d, side in ((q[0], q[3], 1), (q[1], q[2], -1)):
            along = (q[1][0] - q[0][0], q[1][1] - q[0][1])
            ln = math.hypot(*along)
            e = 1e-3 * side
            px, pz = a[0] - along[0] / ln * e, a[1] - along[1] / ln * e  # just beside the notch
            out = (d[0] - a[0], d[1] - a[1])
            w = math.hypot(*out)
            for p in self.parts:
                if p.kind not in ("main", "wing") or not p.inside(px, pz, False, 0.01):
                    continue
                for i, (nx, nz, _) in enumerate(p.lines):
                    if p.pitch[i] <= 0 or (nx * out[0] + nz * out[1]) < 0.99 * w:
                        continue
                    r = p.over[i]
                    bx, bz = a[0] + out[0] / w * r, a[1] + out[1] / w * r
                    y0, y1 = p.height(px, pz), p.height(bx, bz)
                    pts = [(a[0], y0 - t, a[1]), (bx, y1 - t, bz), (bx, y1, bz), (a[0], y0, a[1])]
                    kit.flat(pts if side > 0 else pts[::-1], colour)
                break

    def _under(self, i: int, cell: list[P2], pl) -> list[list[P2]]:
        """The overhang of part i seen from below: outside its walls and not inside or under
        a part that is higher there."""
        cuts = [list(self.parts[i].pts)]
        for j, q in enumerate(self.parts):
            if j == i:
                continue
            if j < i:  # the same plane: drawn by the earlier part
                cuts += [list(c) for c, op in q.cells
                         if max(abs(op[k] - pl[k]) for k in range(3)) < 1e-6]  # fmt: skip
            for other, op in q.inner_cells:
                d = (op[0] - pl[0], op[1] - pl[1], op[2] - pl[2] + self.thick)
                piece = clip(list(other), *d)
                if piece:
                    cuts.append(piece)
        if self.parts[i].kind in ("main", "wing"):
            cuts += self.notches
        return _subtract(cell, cuts + self.buried[i])

    def _covered(self, i: int, own: float, mx: float, mz: float, ox: float, oz: float) -> bool:
        """Is part i's edge at (mx, mz), `own` high and facing (ox, oz), behind another part?"""
        if self._notched(i, mx - ox * 0.02, mz - oz * 0.02):
            return True
        px, pz = mx + ox * 2e-3, mz + oz * 2e-3
        for j, q in enumerate(self.parts):
            if j != i and q.inside(px, pz, True):
                h = q.height(mx, mz)
                if own - 1e-4 < h and (h < own + self.thick or q.inside(px, pz, tol=0.05)):
                    return True
            if j < i and q.inside(mx - ox * 2e-3, mz - oz * 2e-3, True) and not q.inside(
                    px, pz, True) and abs(q.height(mx, mz) - own) < 1e-4:  # fmt: skip
                return True  # the same edge of an earlier part
        return False

    def _find_buried(self) -> None:
        """Overhangs of a part whose wall there lies in or behind the wall of a higher part: its
        roof is inside that part, and only a strip of the overhang would stick out of the
        wall. Dropped along a gable's slopes as far as that holds (the cut ends are closed by
        `_edges`), along an eave only where it holds for all of it."""
        self.buried = [[] for _ in self.parts]
        self.cut_ends = [[] for _ in self.parts]
        for i, p in enumerate(self.parts):
            n = len(p.outer)
            for e in range(n):
                a, b, r = p.outer[e], p.outer[(e + 1) % n], p.over[e]
                dx, dz = b[0] - a[0], b[1] - a[1]
                ln = math.hypot(dx, dz)
                if ln < 1e-3 or r < 0.02:
                    continue
                ox, oz = -dz / ln, dx / ln
                ts = self._breaks(a, b, True)
                slopes: dict[int, list[tuple[float, float, str]]] = {}
                for t0, t1 in zip(ts[:-1], ts[1:], strict=True):
                    tm = 0.5 * (t0 + t1)
                    mx, mz = a[0] + dx * tm, a[1] + dz * tm
                    own = p.height(mx, mz)
                    wx, wz = mx - ox * (r + 2e-3), mz - oz * (r + 2e-3)  # just inside the wall
                    at = p.height(wx, wz)
                    k = min((pl[0] * mx + pl[1] * mz + pl[2], j)
                            for j, pl in enumerate(p.planes) if pl is not None)[1]  # fmt: skip
                    inside = any(j != i and q.inside(wx, wz) and q.height(wx, wz) > at + self.thick
                                 for j, q in enumerate(self.parts)) and not any(
                        j != i and q.inside(mx, mz, True) and q.height(mx, mz) < own + 1e-4
                        for j, q in enumerate(self.parts))  # a lower roof there counts on it
                    state = "b" if inside else "c" if self._covered(
                        i, own, mx, mz, ox, oz) else "o"  # fmt: skip
                    slopes.setdefault(k, []).append((t0, t1, state))
                spans: list[tuple[float, float]] = []
                for run in slopes.values():
                    shown = sum(t1 - t0 for t0, t1, s in run if s == "o") * ln
                    if shown <= 0.05 and any(s == "b" for _, _, s in run):
                        spans.append((run[0][0], run[-1][1]))
                    elif p.pitch[e] <= 0:
                        spans += [(t0, t1) for t0, t1, s in run if s == "b"]
                spans.sort()
                joined: list[tuple[float, float]] = []
                for t0, t1 in spans:
                    if joined and t0 - joined[-1][1] < 1e-9:
                        joined[-1] = (joined[-1][0], t1)
                    else:
                        joined.append((t0, t1))
                shows = [(t0, t1) for run in slopes.values() for t0, t1, s in run if s == "o"]
                for t0, t1 in joined:
                    for t, first in ((t0, True), (t1, False)):
                        if any(abs(t - u[first]) < 1e-9 for u in shows):
                            out = (a[0] + dx * t, a[1] + dz * t)
                            wall = (out[0] - ox * r, out[1] - oz * r)
                            self.cut_ends[i].append((wall, out) if first else (out, wall))
                    q0 = (a[0] + dx * t0 + ox * 0.01, a[1] + dz * t0 + oz * 0.01)
                    q1 = (a[0] + dx * t1 + ox * 0.01, a[1] + dz * t1 + oz * 0.01)
                    w = r + 0.01
                    self.buried[i].append([q0, q1, (q1[0] - ox * w, q1[1] - oz * w),
                                           (q0[0] - ox * w, q0[1] - oz * w)])  # fmt: skip

    def _edges(self, kit: Kit, i: int, p: Part, colour: str, gutter: str | None,
               near: Kit, street: P2 | None) -> None:  # fmt: skip
        """The fascia around part i, where no other part covers it, and the gutters."""
        n = len(p.outer)
        t = self.thick
        for a, b in self.cut_ends[i]:
            y0, y1 = p.height(*a), p.height(*b)
            kit.flat([(a[0], y0 - t, a[1]), (b[0], y1 - t, b[1]), (b[0], y1, b[1]),
                      (a[0], y0, a[1])], colour)  # fmt: skip
        for e in range(n):
            a, b = p.outer[e], p.outer[(e + 1) % n]
            dx, dz = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(dx, dz)
            if ln < 1e-3:
                continue
            ox, oz = -dz / ln, dx / ln  # outward
            runs: list[tuple[float, float]] = []
            ts = self._breaks(a, b, True)
            for t0, t1 in zip(ts[:-1], ts[1:], strict=True):
                tm = 0.5 * (t0 + t1)
                mx, mz = a[0] + dx * tm, a[1] + dz * tm
                own = p.height(mx, mz)
                if self._covered(i, own, mx, mz, ox, oz) or any(
                        _in_quad(q, mx - ox * 2e-3, mz - oz * 2e-3) for q in self.buried[i]):
                    continue
                # One quad per straight stretch of the edge (cut where its own plane turns).
                y0, y1 = p.height(a[0] + dx * t0, a[1] + dz * t0), p.height(
                    a[0] + dx * t1, a[1] + dz * t1)  # fmt: skip
                s0, h0, s1, h1 = runs[-1] if runs else (0.0, 0.0, -1.0, 0.0)
                if abs(s1 - t0) < 1e-9 and abs(h1 - y0) < 1e-6 and abs(
                        (h1 - h0) * (t1 - t0) - (y1 - y0) * (s1 - s0)) < 1e-7:  # fmt: skip
                    runs[-1] = (s0, h0, t1, y1)
                else:
                    runs.append((t0, y0, t1, y1))
            for t0, y0, t1, y1 in runs:
                pa = (a[0] + dx * t0, a[1] + dz * t0)
                pb = (a[0] + dx * t1, a[1] + dz * t1)
                kit.flat([(pa[0], y0 - t, pa[1]), (pb[0], y1 - t, pb[1]), (pb[0], y1, pb[1]),
                          (pa[0], y0, pa[1])], colour)  # fmt: skip
                seen = street is None or ox * street[0] + oz * street[1] > 0.5
                if gutter and seen and p.pitch[e] > 0 and (t1 - t0) * ln > 0.6:
                    _gutter(near, pa, pb, y0, (ox, oz), gutter)


def _gutter(kit: Kit, a: P2, b: P2, y: float, out: P2, colour: str) -> None:
    """An eavestrough on the fascia: its front and bottom, all that shows from below."""
    w, h, d = 0.11, 0.11, 0.015
    qa = (a[0] + out[0] * w, a[1] + out[1] * w)
    qb = (b[0] + out[0] * w, b[1] + out[1] * w)
    y1, y0 = y - d, y - d - h
    kit.flat([(qa[0], y0, qa[1]), (qb[0], y0, qb[1]), (qb[0], y1, qb[1]), (qa[0], y1, qa[1])],
             colour)  # fmt: skip
    kit.flat([(a[0], y0, a[1]), (b[0], y0, b[1]), (qb[0], y0, qb[1]), (qa[0], y0, qa[1])], colour)


def _in_quad(q: Sequence[P2], x: float, z: float) -> bool:
    s = [(b[0] - a[0]) * (z - a[1]) - (b[1] - a[1]) * (x - a[0])
         for a, b in zip(q, [*q[1:], q[0]], strict=True)]  # fmt: skip
    return min(s) >= -1e-9 or max(s) <= 1e-9


def _difference(cell: list[P2], cuts: list[list[P2]]):
    """A convex polygon minus others."""
    base = shapely.Polygon(cell)
    if not base.is_valid:
        base = base.buffer(0)
    x0, z0, x1, z1 = base.bounds
    cuts = [c for c in cuts if min(p[0] for p in c) < x1 and max(p[0] for p in c) > x0
            and min(p[1] for p in c) < z1 and max(p[1] for p in c) > z0 and abs(area(c)) > 1e-8]
    if cuts:
        polys = [shapely.Polygon(c) for c in cuts]
        polys = [c if c.is_valid else c.buffer(0) for c in polys]
        hit = [c for c in polys if c.area > 1e-8 and c.intersects(base)]
        if hit:
            base = shapely.difference(base, shapely.union_all(hit, grid_size=1e-6), grid_size=1e-6)
    return base


def _strips(face, pl, z0: float):
    """A roof plane cut along the level lines every 3 m of slope, where the shingle texture
    starts again (`Kit.slope` cuts there too: this way the pieces share their corners)."""
    g = math.hypot(pl[0], pl[1])
    if g < 1e-6:
        return [face]
    step = MODULE_M / math.sqrt(1.0 + g * g)  # metres along the ground
    ux, uz = pl[0] / g, pl[1] / g
    q = shapely.get_coordinates(face)
    if not len(q):
        return []
    s = (q[:, 0] * pl[0] + q[:, 1] * pl[1] + pl[2] - z0) / g  # ground metres above the eave line
    k0, k1 = math.floor(s.min() / step + 1e-6), math.ceil(s.max() / step - 1e-6)
    if k1 - k0 <= 1:
        return [face]
    off = (z0 - pl[2]) / g
    out = []
    for k in range(k0, k1):
        lo, hi = off + k * step, off + (k + 1) * step
        far = 1e3
        box = shapely.Polygon([(ux * d - uz * e, uz * d + ux * e)
                               for d, e in ((lo, -far), (hi, -far), (hi, far), (lo, far))])
        out.append(shapely.intersection(face, box))
    return out


def _subtract(cell: list[P2], cuts: list[list[P2]]) -> list[list[P2]]:
    return _convex_pieces(_difference(cell, cuts))


def _convex_pieces(face) -> list[list[P2]]:
    """Convex pieces of a polygon, wound for upward faces."""
    # From above (looking down -y) with x right and z towards the viewer, our clockwise rings
    # ("outside on the left") already run counter-clockwise.
    out: list[list[P2]] = []
    for g in shapely.get_parts(face):
        if not isinstance(g, shapely.Polygon) or g.area < 1e-5:
            continue
        g = shapely.simplify(g, 1e-4)
        ring = list(g.exterior.coords)[:-1]
        if not g.interiors and _convex(ring):
            out.append(_wind([(float(x), float(z)) for x, z in ring]))
            continue
        out.extend(_wind([(float(x), float(z)) for x, z in tri.exterior.coords[:-1]])
                   for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(g))
                   if tri.area > 1e-6)  # fmt: skip
    return out


def _convex(ring) -> bool:
    n = len(ring)
    s = np.sign(shapely.Polygon(ring).exterior.is_ccw - 0.5)
    for i in range(n):
        a, b, c = ring[i], ring[(i + 1) % n], ring[(i + 2) % n]
        if s * ((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])) < -1e-9:
            return False
    return True


def _wind(ring: list[P2]) -> list[P2]:
    """Counter-clockwise seen from above (AC: x right, z towards the viewer)."""
    return ring if area(ring) < 0 else ring[::-1]
