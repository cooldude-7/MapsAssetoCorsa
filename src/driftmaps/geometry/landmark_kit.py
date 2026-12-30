"""Low-poly parts for the railways and landmarks (`geometry.railway`, `geometry.landmarks`):
round and square bars, turned shapes, panels and wires, gathered per material, map cell and
viewing distance. Coordinates: AC world (X east, Y up, Z south); plan points are (x, z)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from driftmaps.ac.landmark_textures import RECTS, swatch_uv
from driftmaps.ac.scene import HIDDEN_WALL_FLAGS
from driftmaps.geometry.primitives import MeshData, box, merge

UP = np.array([0.0, 1.0, 0.0])
CELL_M = 250.0


@dataclass
class LandmarkMesh:
    name: str
    material: str  # "atlas", "bright", "track", "lattice" or "hidden"
    mesh: MeshData
    flags: dict


def v3(xz, y: float) -> np.ndarray:
    return np.array([float(xz[0]), float(y), float(xz[1])])


def heading(d) -> float:
    """The compass heading (degrees) of the plan direction `d`."""
    return math.degrees(math.atan2(d[0], -d[1]))


def grid(p: np.ndarray, uv: np.ndarray, normals: np.ndarray | None = None) -> MeshData:
    """A mesh over a (rows, cols, 3) lattice of points, its front where
    (next column - this) x (next row - this) points."""
    r, c = p.shape[:2]
    i = (np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None]).ravel()
    tri = np.stack([i, i + 1, i + c + 1, i, i + c + 1, i + c], 1).ravel()
    if normals is None:
        n = np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0))
        normals = n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    tangent = np.tile([1.0, 0.0, 0.0], (r * c, 1))
    return MeshData(p.reshape(-1, 3), normals.reshape(-1, 3), uv.reshape(-1, 2), tangent, tri)


@dataclass
class Kit:
    """The parts so far: `(material, cell, viewing distance)` -> meshes. `lod` is the distance
    the next parts are seen from; `at` the plan point that picks their cell."""

    lod: float = 600.0
    at: tuple[float, float] = (0.0, 0.0)
    parts: dict[tuple, list[MeshData]] = field(default_factory=dict)

    def put(self, m: MeshData, material: str = "atlas") -> None:
        cell = (math.floor(self.at[0] / CELL_M), math.floor(self.at[1] / CELL_M))
        self.parts.setdefault((material, cell, self.lod), []).append(m)

    def flat(self, m: MeshData, colour: str) -> None:
        m.uvs[:] = swatch_uv(colour)
        self.put(m)

    def block(self, c, size, fwd, colour: str) -> None:
        """A box centred at the 3D point `c`, size (across, height, along `fwd`)."""
        self.flat(box(c, size, heading(fwd)), colour)

    def hidden(self, c, size, fwd) -> None:
        self.put(box(c, size, heading(fwd)), "hidden")

    def tube(self, a, b, r0: float, r1: float, colour: str, sides: int = 8,
             cap: bool = True) -> None:  # fmt: skip
        """A round bar from the 3D point `a` (radius `r0`) to `b` (radius `r1`)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 1e-6:
            return
        d = d / length
        e1 = np.cross(d, [1.0, 0.0, 0.0] if abs(d[1]) > 0.9 else UP)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        t = np.linspace(0, 2 * math.pi, sides + 1)[:, None]
        ring = np.cos(t) * e1 + np.sin(t) * e2
        self.flat(grid(np.stack([a + ring * r0, b + ring * r1]), np.zeros((2, sides + 1, 2)),
                       np.stack([ring, ring])), colour)  # fmt: skip
        if cap and r1 > 0.02:
            self.disc(b, ring[:-1] * r1, d, colour)

    def disc(self, c: np.ndarray, rim: np.ndarray, n: np.ndarray, colour: str) -> None:
        k = len(rim)
        i = np.arange(k)
        tri = np.stack([np.zeros(k, int), i + 1, (i + 1) % k + 1], 1).ravel()
        p = np.vstack([c, c + rim])
        self.flat(MeshData(p, np.tile(n, (k + 1, 1)), np.zeros((k + 1, 2)),
                           np.tile([1.0, 0.0, 0.0], (k + 1, 1)), tri), colour)  # fmt: skip

    def two_sided(self, q: Sequence[np.ndarray], colour: str) -> None:
        """A flat polygon of 3 or 4 points, seen from both sides."""
        p = np.asarray(q, float)
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n /= max(float(np.linalg.norm(n)), 1e-9)
        tri = np.array([0, 1, 2] if len(p) == 3 else [0, 1, 2, 0, 2, 3])
        for order, way in ((tri, n), (tri[::-1], -n)):
            self.flat(MeshData(p.copy(), np.tile(way, (len(p), 1)), np.zeros((len(p), 2)),
                               np.tile([1.0, 0.0, 0.0], (len(p), 1)), order.copy()), colour)

    def turned(self, xz, y: float, profile: Sequence[tuple[float, float]], colour: str,
               sides: int = 20) -> None:  # fmt: skip
        """A turned shape standing at `xz`: `profile` (radius, height above `y`) going up."""
        pr = np.asarray(profile, float)
        t = np.linspace(0, 2 * math.pi, sides + 1)
        ring = np.stack([np.cos(t), np.zeros_like(t), -np.sin(t)], 1)
        p = pr[:, None, :1] * ring[None] + np.stack(
            [np.zeros(len(pr)), y + pr[:, 1], np.zeros(len(pr))], 1)[:, None]  # fmt: skip
        p += v3(xz, 0.0)
        d = np.gradient(pr, axis=0)
        n = np.stack([d[:, 1], -d[:, 0]], 1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        normals = n[:, None, :1] * ring[None] + n[:, None, 1:] * UP
        self.flat(grid(p, np.zeros((*p.shape[:2], 2)), normals), colour)

    def panel(self, c, right, up, w: float, h: float, picture: str, double: bool = True) -> None:
        """A picture of the atlas (`RECTS`) on a `w` x `h` plate centred at `c`."""
        r, u = np.asarray(right, float), np.asarray(up, float)
        r, u = r / np.linalg.norm(r) * w / 2, u / np.linalg.norm(u) * h / 2
        x0, y0, x1, y1 = RECTS[picture]
        n = np.cross(r, u)
        n /= np.linalg.norm(n)
        for side in (1.0, -1.0) if double else (1.0,):
            r_ = r * side
            q = np.array([c - r_ - u, c + r_ - u, c + r_ + u, c - r_ + u]) + n * side * 0.012
            uv = np.array([[x0, y1], [x1, y1], [x1, y0], [x0, y0]])
            self.put(MeshData(q, np.tile(n * side, (4, 1)), uv, np.tile([1.0, 0.0, 0.0], (4, 1)),
                              np.array([0, 1, 2, 0, 2, 3])), "bright")  # fmt: skip

    def lattice(self, p: np.ndarray, bays: int) -> None:
        """Steel bracing on the quad `p` (bottom left, bottom right, top right, top left), both
        sides, `bays` crosses up."""
        t = np.linspace(0, 1, bays + 1)[:, None]
        left, right = p[0] + (p[3] - p[0]) * t, p[1] + (p[2] - p[1]) * t
        rows = np.stack([left, right], 1)
        uv = np.stack([np.stack([np.zeros(bays + 1), -t[:, 0] * bays], 1),
                       np.stack([np.ones(bays + 1), -t[:, 0] * bays], 1)], 1)  # fmt: skip
        self.put(grid(rows, uv), "lattice")
        self.put(grid(rows[:, ::-1], uv[:, ::-1]), "lattice")

    def tower(self, xz, y: float, fwd, sections: Sequence[tuple[float, float]], leg: float,
              bay: float = 1.0) -> None:  # fmt: skip
        """A square lattice tower: `sections` (width, height above `y`) going up; its legs are
        `leg` thick, a bay `bay` times as tall as it is wide."""
        f = np.asarray(fwd, float)
        corners = [np.array([f[0], 0, f[1]]) * a + np.array([-f[1], 0, f[0]]) * b
                   for a, b in ((0.5, 0.5), (0.5, -0.5), (-0.5, -0.5), (-0.5, 0.5))]  # fmt: skip
        for (w0, h0), (w1, h1) in zip(sections[:-1], sections[1:], strict=True):
            lo = [v3(xz, y + h0) + c * w0 for c in corners]
            hi = [v3(xz, y + h1) + c * w1 for c in corners]
            n = max(1, round((h1 - h0) / max(0.5 * (w0 + w1) * bay, 0.4)))
            for k in range(4):
                j = (k + 1) % 4
                self.tube(lo[k], hi[k], leg, leg, "galv", 4, cap=False)
                self.lattice(np.array([lo[k], lo[j], hi[j], hi[k]]), n)

    def wire(self, a, b, sag: float, width: float = 0.05, colour: str = "steel") -> None:
        """A hanging wire: two crossed ribbons, seen from every side."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = np.linspace(0, 1, 9)[:, None]
        p = a + (b - a) * t - UP * (4 * sag * t * (1 - t))
        d = b - a
        side = np.array([-d[2], 0.0, d[0]])
        side /= max(np.linalg.norm(side), 1e-9)
        for e in (side, UP):
            rows = np.stack([p - e * width / 2, p + e * width / 2], 1)
            m = grid(rows, np.zeros((9, 2, 2)))
            m.normals[:] = UP
            back = MeshData(m.positions, m.normals, m.uvs, m.tangents, m.indices[::-1])
            self.flat(merge([m, back]), colour)

    def meshes(self) -> list[LandmarkMesh]:
        out = []
        for k, ((mat, _cell, lod), ms) in enumerate(sorted(self.parts.items())):
            if mat == "hidden":
                out.append(LandmarkMesh(f"1WALL_landmark_{k:03d}", mat, merge(ms),
                                        dict(HIDDEN_WALL_FLAGS)))  # fmt: skip
                continue
            flags = {"lod_out": lod, "cast_shadows": mat in ("atlas", "bright") and lod >= 400.0}
            out.append(LandmarkMesh(f"landmark_{mat}_{k:03d}", mat, merge(ms), flags))
        return out
