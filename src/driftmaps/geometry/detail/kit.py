"""Faces and boxes in a model's own frame, collected per material.

A model is built in local coordinates: x and z on the ground, y up, y = 0 at the model's ground
level; the same handedness as AC's (X east, Y up, Z south), so a model only has to be turned
about y and moved (`Kit.mesh`). Points of a face run counter-clockwise seen from its visible
side. A `Frame` is an upright plane, such as a wall: `right` runs to the viewer's right when
looking at the wall from outside, `out` points at the viewer.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from driftmaps.ac.model_textures import (
    BAND_U_M,
    MODULE_M,
    band_uv,
    swatch_uv,
    tile_uv,
)
from driftmaps.geometry.primitives import MeshData

__all__ = ["HOUSE", "PARTS", "Frame", "Kit"]

HOUSE = "house"  # the band texture (walls, roofs)
PARTS = "parts"  # the tile texture (windows, doors, trim, cars, street objects)

P3 = tuple[float, float, float]
P2 = tuple[float, float]


@dataclass(frozen=True)
class Frame:
    """An upright plane through (ox, oz): `right` and `out` are unit XZ vectors."""

    ox: float
    oz: float
    right: P2
    out: P2

    @classmethod
    def along(cls, a: Sequence[float], b: Sequence[float]) -> Frame:
        """The wall from `a` to `b` (XZ), seen with `a` on the left; outside is the viewer's
        side (the left of a -> b in the (x, z) plane, as for clockwise building rings)."""
        dx, dz = float(b[0] - a[0]), float(b[1] - a[1])
        n = math.hypot(dx, dz) or 1.0
        r = (dx / n, dz / n)
        return cls(float(a[0]), float(a[1]), r, (-r[1], r[0]))

    def at(self, x: float, y: float, z: float = 0.0) -> P3:
        return (self.ox + self.right[0] * x + self.out[0] * z, y,
                self.oz + self.right[1] * x + self.out[1] * z)  # fmt: skip

    def shifted(self, x: float = 0.0, z: float = 0.0) -> Frame:
        p = self.at(x, 0.0, z)
        return Frame(p[0], p[2], self.right, self.out)

    def turned(self, sign: int) -> Frame:
        """The plane at right angles facing `right` (`sign` 1) or the other way (-1)."""
        s = float(sign)
        out = (self.right[0] * s, self.right[1] * s)
        return Frame(self.ox, self.oz, (out[1], -out[0]), out)


def _normal(pts: Sequence[P3]) -> P3 | None:
    nx = ny = nz = 0.0
    x0, y0, z0 = pts[-1]
    for x1, y1, z1 in pts:
        nx += (y0 - y1) * (z0 + z1)
        ny += (z0 - z1) * (x0 + x1)
        nz += (x0 - x1) * (y0 + y1)
        x0, y0, z0 = x1, y1, z1
    ln = math.sqrt(nx * nx + ny * ny + nz * nz)
    if ln < 1e-7:
        return None
    return nx / ln, ny / ln, nz / ln


def clip_y(poly: list[P2], y: float, above: bool) -> list[P2]:
    """The part of a convex (x, y) polygon above or below the line y."""
    out: list[P2] = []
    s = 1.0 if above else -1.0
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        da, db = s * (a[1] - y), s * (b[1] - y)
        if da >= -1e-9:
            out.append(a)
        if (da > 1e-9 and db < -1e-9) or (da < -1e-9 and db > 1e-9):
            t = da / (da - db)
            out.append((a[0] + t * (b[0] - a[0]), y))
    return out


SOFT_BOX_M = 0.45
# Corners (indices into the x, y and z ranges) and normal of each face of a box.
_BOX_FACES = {
    "f": (((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), (0, 0, 1)),
    "k": (((1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)), (0, 0, -1)),
    "r": (((1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)), (1, 0, 0)),
    "l": (((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)), (-1, 0, 0)),
    "t": (((0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)), (0, 1, 0)),
    "b": (((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), (0, -1, 0)),
}


class Kit:
    """Collects faces; `mesh` turns one material's faces into a `MeshData`."""

    def __init__(self) -> None:
        self.pos: dict[str, list[P3]] = {HOUSE: [], PARTS: []}
        self.nrm: dict[str, list[P3]] = {HOUSE: [], PARTS: []}
        self.uv: dict[str, list[P2]] = {HOUSE: [], PARTS: []}
        self.idx: dict[str, list[int]] = {HOUSE: [], PARTS: []}

    @property
    def triangles(self) -> int:
        return sum(len(v) for v in self.idx.values()) // 3

    @property
    def vertices(self) -> int:
        return sum(len(v) for v in self.pos.values())

    def add(self, other: Kit) -> Kit:
        """Append another kit's faces."""
        for m in self.pos:
            base = len(self.pos[m])
            self.pos[m] += other.pos[m]
            self.nrm[m] += other.nrm[m]
            self.uv[m] += other.uv[m]
            self.idx[m] += [base + i for i in other.idx[m]]
        return self

    # -- faces ------------------------------------------------------------------------------

    def poly(self, mat: str, pts: Sequence[P3], uvs: Sequence[P2], normals=None) -> None:
        """A flat convex polygon, counter-clockwise from its visible side."""
        n = _normal(pts)
        if n is None:
            return
        base = len(self.pos[mat])
        self.pos[mat].extend(pts)
        self.nrm[mat].extend([n] * len(pts) if normals is None else normals)
        self.uv[mat].extend(uvs)
        idx = self.idx[mat]
        for k in range(1, len(pts) - 1):
            idx.extend((base, base + k, base + k + 1))

    def flat(self, pts: Sequence[P3], colour: str) -> None:
        """A polygon in one flat colour (a swatch of the parts texture)."""
        self.poly(PARTS, pts, [swatch_uv(colour)] * len(pts))

    def rect(self, f: Frame, x0, y0, x1, y1, z, colour: str) -> None:
        """An upright rectangle on a frame, `z` in front of it, in one colour."""
        self.flat([f.at(x0, y0, z), f.at(x1, y0, z), f.at(x1, y1, z), f.at(x0, y1, z)], colour)

    def tile(self, f: Frame, x0, y0, x1, y1, z, name: str, flip: bool = False) -> None:
        """An upright rectangle showing one tile of the parts texture."""
        u0, v0, u1, v1 = tile_uv(name)
        if flip:
            u0, u1 = u1, u0
        self.poly(PARTS, [f.at(x0, y0, z), f.at(x1, y0, z), f.at(x1, y1, z), f.at(x0, y1, z)],
                  [(u0, v1), (u1, v1), (u1, v0), (u0, v0)])  # fmt: skip

    def box(self, f: Frame, x0, x1, y0, y1, z0, z1, colour: str, faces: str = "rltbf") -> None:
        """A box on a frame. Faces: r / l (the frame's right / left), t / b, f (front, away
        from the wall), k (back, against the wall)."""
        if x1 - x0 < 1e-4 or y1 - y0 < 1e-4 or z1 - z0 < 1e-4:
            return
        if len(faces) > 1 and sorted((x1 - x0, y1 - y0, z1 - z0))[1] < SOFT_BOX_M:
            self._soft_box(f, (x0, x1), (y0, y1), (z0, z1), colour, faces)
            return
        a = f.at
        for c in faces:
            if c == "f":
                p = [a(x0, y0, z1), a(x1, y0, z1), a(x1, y1, z1), a(x0, y1, z1)]
            elif c == "k":
                p = [a(x1, y0, z0), a(x0, y0, z0), a(x0, y1, z0), a(x1, y1, z0)]
            elif c == "r":
                p = [a(x1, y0, z1), a(x1, y0, z0), a(x1, y1, z0), a(x1, y1, z1)]
            elif c == "l":
                p = [a(x0, y0, z0), a(x0, y0, z1), a(x0, y1, z1), a(x0, y1, z0)]
            elif c == "t":
                p = [a(x0, y1, z1), a(x1, y1, z1), a(x1, y1, z0), a(x0, y1, z0)]
            else:
                p = [a(x0, y0, z0), a(x1, y0, z0), a(x1, y0, z1), a(x0, y0, z1)]
            self.flat(p, colour)

    def _soft_box(self, f: Frame, xs: P2, ys: P2, zs: P2, colour: str, faces: str) -> None:
        """A thin bar whose faces share their corners (a third fewer vertices): the averaged
        normals round its edges, which nobody sees on trim of a few centimetres."""
        uses: dict[tuple[int, int, int], list[str]] = {}
        for c in faces:
            for q in _BOX_FACES[c][0]:
                uses.setdefault(q, []).append(c)
        base = len(self.pos[PARTS])
        at = {}
        uv = swatch_uv(colour)
        (rx, rz), (ox, oz) = f.right, f.out
        for i, (q, cs) in enumerate(uses.items()):
            at[q] = base + i
            v = [sum(_BOX_FACES[c][1][k] for c in cs) for k in range(3)]
            ln = math.sqrt(sum(t * t for t in v)) or 1.0
            x, y, z = (t / ln for t in v)
            self.pos[PARTS].append(f.at(xs[q[0]], ys[q[1]], zs[q[2]]))
            self.nrm[PARTS].append((x * rx + z * ox, y, x * rz + z * oz))
            self.uv[PARTS].append(uv)
        for c in faces:
            a, b, d, e = (at[q] for q in _BOX_FACES[c][0])
            self.idx[PARTS].extend((a, b, d, a, d, e))

    def wall(self, f: Frame, poly: Sequence[P2], z: float, band: str, u0: float = 0.0,
             y0: float = 0.0) -> None:  # fmt: skip
        """A convex (x, y) wall polygon in a wall band at true scale: cut at every 3 m above
        `y0`, so the texture never leaves its band."""
        vt, vb = band_uv(band)
        ys = [p[1] for p in poly]
        lo, hi = min(ys), max(ys)
        k0 = math.floor((lo - y0) / MODULE_M + 1e-6)
        k1 = math.ceil((hi - y0) / MODULE_M - 1e-6)
        for k in range(k0, max(k1, k0 + 1)):
            base = y0 + k * MODULE_M
            part = list(poly)
            if lo < base - 1e-6:
                part = clip_y(part, base, True)
            if hi > base + MODULE_M + 1e-6:
                part = clip_y(part, base + MODULE_M, False)
            if len(part) < 3:
                continue
            self.poly(HOUSE, [f.at(x, y, z) for x, y in part],
                      [((u0 + x) / BAND_U_M, vb + (y - base) / MODULE_M * (vt - vb))
                       for x, y in part])  # fmt: skip

    def slope(self, pts: Sequence[P3], grad: P2, base_y: float, band: str, u0: float = 0.0
              ) -> None:  # fmt: skip
        """A roof polygon (counter-clockwise from above) on a plane with ground gradient
        `grad`: courses run level, cut every 3 m of slope above `base_y`."""
        g = math.hypot(*grad)
        vt, vb = band_uv(band)
        if g < 1e-6:  # flat: v along z
            zs = [p[2] for p in pts]
            z0 = min(zs)
            span = max(max(zs) - z0, 1e-6)
            self.poly(HOUSE, pts, [((u0 + p[0]) / BAND_U_M, vt + (p[2] - z0) / span * (vb - vt))
                                   for p in pts])  # fmt: skip
            return
        gx, gz = grad[0] / g, grad[1] / g
        k = math.sqrt(1.0 + g * g) / g  # slope metres per metre of height
        flat = [(p[0] * -gz + p[2] * gx, (p[1] - base_y) * k) for p in pts]
        back = {}
        for q, p in zip(flat, pts, strict=True):
            back[(round(q[0], 7), round(q[1], 7))] = p
        # A point of the plane from its (contour, slope) coordinates.
        o = pts[0]
        o2 = flat[0]

        def lift(c: float, s: float) -> P3:
            hit = back.get((round(c, 7), round(s, 7)))
            if hit is not None:
                return hit
            dh = (s - o2[1]) / k
            dc = c - o2[0]
            return (o[0] + dc * -gz + gx * dh / g, o[1] + dh, o[2] + dc * gx + gz * dh / g)

        lo, hi = min(q[1] for q in flat), max(q[1] for q in flat)
        for m in range(math.floor(lo / MODULE_M + 1e-6), math.ceil(hi / MODULE_M - 1e-6)):
            base = m * MODULE_M
            part = list(flat)
            if lo < base - 1e-6:
                part = clip_y(part, base, True)
            if hi > base + MODULE_M + 1e-6:
                part = clip_y(part, base + MODULE_M, False)
            if len(part) >= 3:
                # Every other strip runs the other way, so neighbours share their corners.
                w0, w1 = (vt, vb) if m % 2 else (vb, vt)
                self.poly(HOUSE, [lift(c, s) for c, s in part],
                          [((u0 + c) / BAND_U_M, w0 + (s - base) / MODULE_M * (w1 - w0))
                           for c, s in part])  # fmt: skip

    def prism(self, f: Frame, x, z, y0, y1, r0, r1, sides: int, colour: str, top=True,
              tile: str | None = None, phase: float = 0.0) -> None:  # fmt: skip
        """An upright round post with smooth sides (`tile`: wrapped once around)."""
        ang = [2 * math.pi * (k + phase) / sides for k in range(sides + 1)]
        ring = [(math.cos(a), math.sin(a)) for a in ang]
        lo = [f.at(x + c * r0, y0, z + s * r0) for c, s in ring]
        hi = [f.at(x + c * r1, y1, z + s * r1) for c, s in ring]
        r, o = f.right, f.out
        nn = [(r[0] * c + o[0] * s, 0.0, r[1] * c + o[1] * s) for c, s in ring]
        if tile:
            u0, v0, u1, v1 = tile_uv(tile)
            us = [u0 + (u1 - u0) * k / sides for k in range(sides + 1)]
            uvs = [(u, v1) for u in us] + [(u, v0) for u in us]
        else:
            uvs = [swatch_uv(colour)] * (2 * sides + 2)
        b = len(self.pos[PARTS])
        self.pos[PARTS].extend(lo + hi)
        self.nrm[PARTS].extend(nn + nn)
        self.uv[PARTS].extend(uvs)
        m = sides + 1
        for k in range(sides):  # right x up = out, so angles run clockwise from above
            self.idx[PARTS].extend((b + k, b + m + k, b + m + k + 1,
                                    b + k, b + m + k + 1, b + k + 1))  # fmt: skip
        if top and r1 > 0:
            self.flat(hi[-2::-1], colour)

    def shell(self, rows: Sequence[Sequence[P3]], colour: str) -> None:
        """A smooth skin through rows of points in one colour. Seen from outside, each next
        row lies above the one before and points run to the right."""
        p = np.asarray(rows, np.float64)
        m, n = p.shape[:2]
        a, b, c, d = p[:-1, :-1], p[:-1, 1:], p[1:, 1:], p[1:, :-1]
        f = np.cross(c - a, d - b)  # twice the area, outwards
        nn = np.zeros_like(p)
        for i, j in ((0, 0), (0, 1), (1, 0), (1, 1)):
            nn[i : m - 1 + i, j : n - 1 + j] += f
        nn /= np.maximum(np.linalg.norm(nn, axis=2, keepdims=True), 1e-12)
        base = len(self.pos[PARTS])
        self.pos[PARTS] += [tuple(q) for q in p.reshape(-1, 3).tolist()]
        self.nrm[PARTS] += [tuple(q) for q in nn.reshape(-1, 3).tolist()]
        self.uv[PARTS] += [swatch_uv(colour)] * (m * n)
        for i in range(m - 1):
            for j in range(n - 1):
                k = base + i * n + j
                quad = p[i, j], p[i, j + 1], p[i + 1, j + 1], p[i + 1, j]
                if np.linalg.norm(np.cross(quad[1] - quad[0], quad[2] - quad[0])) > 1e-9:
                    self.idx[PARTS] += [k, k + 1, k + n + 1]
                if np.linalg.norm(np.cross(quad[2] - quad[0], quad[3] - quad[0])) > 1e-9:
                    self.idx[PARTS] += [k, k + n + 1, k + n]

    # -- output -----------------------------------------------------------------------------

    def mesh(self, mat: str, origin=(0.0, 0.0, 0.0), axis: P2 = (1.0, 0.0)) -> MeshData | None:
        """One material's faces in world space: local x along `axis` (XZ), moved to `origin`."""
        if not self.idx[mat]:
            return None
        p = np.asarray(self.pos[mat], np.float64)
        n = np.asarray(self.nrm[mat], np.float64)
        ax, az = float(axis[0]), float(axis[1])
        rot = np.array([[ax, 0.0, az], [0.0, 1.0, 0.0], [-az, 0.0, ax]])  # row vectors
        p = p @ rot + np.asarray(origin, np.float64)
        n = n @ rot
        # Tangents along the level direction of each face (u runs that way on every wall).
        t = np.stack([n[:, 2], np.zeros(len(n)), -n[:, 0]], axis=1)
        ln = np.linalg.norm(t, axis=1)
        flat = ln < 1e-6
        t[flat] = [1.0, 0.0, 0.0]
        t /= np.where(flat, 1.0, ln)[:, None]
        uv = np.asarray(self.uv[mat], np.float64)
        # Pieces of one face cut into triangles share their corners.
        key = np.column_stack([np.round(np.asarray(self.pos[mat]) * 1e4), np.round(
            np.asarray(self.nrm[mat]) * 1e3), np.round(uv * 1e6)])  # fmt: skip
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        idx = inv.reshape(-1)[np.asarray(self.idx[mat], np.int64)].reshape(-1, 3)
        ok = (idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 0] != idx[:, 2])
        return MeshData(p[first], n[first], uv[first], t[first], idx[ok].reshape(-1))
