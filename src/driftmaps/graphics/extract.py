"""Finds the things that light up in a finished KN5: street light lenses, traffic signal lenses
and windows.

Working from the KN5 instead of the builders' plans keeps this independent of how signs,
signals and buildings are made: a lens is a small quad painted with a known swatch of the
furniture atlas, a window is a known rectangle of the building atlas.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from driftmaps.ac.building_textures import ATLAS_U_M, BAND_COUNT
from driftmaps.ac.furniture_textures import ATLAS_H, ATLAS_SIZE, sign_tile, swatch_uv
from driftmaps.ac.model import Kn5, Mesh
from driftmaps.geometry.primitives import MeshData

_UV_EPS = 2e-4
HEAD_XZ_M = 0.12  # the three lenses of a head are this close in plan ...
HEAD_GAP_M = (0.25, 0.45)  # ... and this far apart in height
AXIS_TOL_DEG = 35.0  # approaches within this of a street's axis belong to that street
LONE_JUNCTION_M = 45.0  # heads this close to each other share a junction


@dataclass
class Quad:
    """A flat rectangle: centre, unit normal, width along `right`, height along `up`."""

    centre: np.ndarray
    normal: np.ndarray
    right: np.ndarray
    up: np.ndarray
    width: float
    height: float


@dataclass
class Head:
    """One 3-section signal head: its lenses top to bottom, the way it faces (XZ), and what
    it was drawn as (`go`: green showing; `left`: a left-arrow head)."""

    lenses: tuple[Quad, Quad, Quad]
    go: bool
    left: bool

    @property
    def xz(self) -> np.ndarray:
        return self.lenses[1].centre[[0, 2]]

    @property
    def facing(self) -> np.ndarray:
        n = self.lenses[1].normal[[0, 2]]
        return n / max(float(np.hypot(*n)), 1e-9)


@dataclass
class SignalJunction:
    """A signalised junction: heads per street, `streets[0]` the one the route is on."""

    centre: np.ndarray
    streets: list[list[Head]] = field(default_factory=list)


def visible_meshes(kn5: Kn5, materials: Sequence[str]) -> list[Mesh]:
    ids = {i for i, m in enumerate(kn5.materials) if m.name in materials}
    return [
        n
        for n in kn5.iter_nodes()
        if isinstance(n, Mesh) and n.is_renderable and n.material_id in ids
    ]


def _uv_box(name: str) -> tuple[float, float, float, float]:
    """The UV box of an atlas swatch or tile, a hair larger."""
    try:
        u, v = swatch_uv(name)
        return u - _UV_EPS, v - _UV_EPS, u + _UV_EPS, v + _UV_EPS
    except ValueError:
        t = sign_tile(name)
        return (t.x / ATLAS_SIZE - _UV_EPS, t.y / ATLAS_H - _UV_EPS,
                (t.x + t.w) / ATLAS_SIZE + _UV_EPS, (t.y + t.h) / ATLAS_H + _UV_EPS)  # fmt: skip


def around(uv: tuple[float, float]) -> tuple[float, float, float, float]:
    """The UV box of a flat colour sampled at `uv`."""
    return uv[0] - _UV_EPS, uv[1] - _UV_EPS, uv[0] + _UV_EPS, uv[1] + _UV_EPS


def tile_quads(
    kn5: Kn5, material: str, tiles: Sequence[tuple[float, float, float, float]]
) -> list[tuple[Mesh, MeshData]]:
    """Every flat quad that shows one of `tiles` (UV boxes) whole, with the mesh it is in."""
    out = []
    want = np.array(tiles)
    for mesh in visible_meshes(kn5, (material,)):
        tris = mesh.indices.reshape(-1, 3).astype(np.int64)
        if len(tris) < 2:
            continue
        # A quad is two triangles in a row on four vertices.
        pair = np.concatenate([tris[:-1], tris[1:]], axis=1)
        ids = np.sort(pair, axis=1)
        ok = (np.diff(ids, axis=1) > 0).sum(axis=1) == 3
        uv = mesh.uvs[pair]
        box = np.concatenate([uv.min(axis=1), uv.max(axis=1)], axis=1)
        hit = np.zeros(len(pair), bool)
        for t in want:
            hit |= np.abs(box - t).max(axis=1) < _UV_EPS
        for k in np.flatnonzero(ok & hit):
            used, idx = np.unique(pair[k], return_inverse=True)
            out.append((mesh, MeshData(
                mesh.positions[used].astype(np.float64), mesh.normals[used].astype(np.float64),
                mesh.uvs[used].astype(np.float64), np.zeros((4, 3)), idx.ravel())))  # fmt: skip
    return out


def quads_with(meshes: Sequence[Mesh], tile: str) -> list[Quad]:
    """Every separate rectangle painted wholly with atlas swatch or tile `tile`."""
    return quads_in(meshes, _uv_box(tile))


def quads_in(meshes: Sequence[Mesh], box: tuple[float, float, float, float]) -> list[Quad]:
    """Every separate rectangle whose UVs all lie in `box`."""
    u0, v0, u1, v1 = box
    out: list[Quad] = []
    for mesh in meshes:
        uv = mesh.uvs
        inside = (uv[:, 0] >= u0) & (uv[:, 0] <= u1) & (uv[:, 1] >= v0) & (uv[:, 1] <= v1)
        tris = mesh.indices.reshape(-1, 3).astype(np.int64)
        tris = tris[inside[tris].all(axis=1)]
        if not len(tris):
            continue
        used, idx = np.unique(tris, return_inverse=True)
        idx = idx.reshape(-1, 3)
        a, b = idx[:, [0, 1]].ravel(), idx[:, [1, 2]].ravel()
        n = len(used)
        _, label = connected_components(
            coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False
        )
        for k in range(label.max() + 1):
            q = _quad(mesh.positions[used[label == k]].astype(np.float64),
                      mesh.normals[used[label == k]].astype(np.float64))  # fmt: skip
            if q is not None:
                out.append(q)
    return out


def _quad(pts: np.ndarray, normals: np.ndarray) -> Quad | None:
    if len(pts) < 4:
        return None
    n = normals.mean(axis=0)
    ln = float(np.linalg.norm(n))
    if ln < 1e-6:
        return None
    n = n / ln
    if abs(n[1]) < 0.9:  # upright: its own sides are level and vertical
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, n)
        right /= np.linalg.norm(right)
    else:  # lying flat: along its longest edge
        d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
        right = d[int(np.argmax(np.linalg.norm(d, axis=1)))]
        right = right - n * (right @ n)
        right /= np.linalg.norm(right)
        up = np.cross(n, right)
    a, b = pts @ right, pts @ up
    c = right * (a.max() + a.min()) / 2 + up * (b.max() + b.min()) / 2 + n * float((pts @ n).mean())
    return Quad(c, n, right, up, float(np.ptp(a)), float(np.ptp(b)))


# --------------------------------------------------------------------------------------------
# Traffic signals
# --------------------------------------------------------------------------------------------

_LENSES = ("lens_red", "lens_amber", "lens_green", "lens_arrow_left", "lens_off")


def signal_heads(kn5: Kn5) -> list[Head]:
    """Every 3-section head in the KN5, from its lenses."""
    meshes = visible_meshes(kn5, ("dm_furniture", "dm_signs"))
    found = [(name, q) for name in _LENSES for q in quads_with(meshes, name)]
    found = [(n, q) for n, q in found if abs(q.normal[1]) < 0.2]
    if not found:
        return []
    order = sorted(range(len(found)), key=lambda i: -found[i][1].centre[1])
    free = set(order)
    pts = np.array([q.centre for _, q in found])
    nrm = np.array([q.normal for _, q in found])
    heads: list[Head] = []
    for i in order:  # from the top: the first free lens is a head's red one
        if i not in free:
            continue
        chain = [i]
        while len(chain) < 3:
            j = chain[-1]
            drop = pts[j, 1] - pts[:, 1]
            near = np.flatnonzero(
                (np.hypot(*(pts[:, [0, 2]] - pts[j, [0, 2]]).T) < HEAD_XZ_M)
                & (drop > HEAD_GAP_M[0]) & (drop < HEAD_GAP_M[1]) & (nrm @ nrm[j] > 0.98)
            )  # fmt: skip
            near = [int(k) for k in near if k in free]
            if not near:
                break
            chain.append(min(near, key=lambda k: drop[k]))
        if len(chain) < 3:
            continue
        free -= set(chain)
        names = [found[k][0] for k in chain]
        lit = [n for n in names if n != "lens_off"]
        go = len(lit) == 1 and names[2] != "lens_off"
        heads.append(Head(tuple(found[k][1] for k in chain), go, names[2] == "lens_arrow_left"))
    return heads


def group_heads(
    heads: Sequence[Head],
    centres: Sequence[tuple[np.ndarray, float]] = (),
) -> list[SignalJunction]:
    """Heads by junction and street. `centres`: (XZ, reach) of the known signalised
    junctions; heads near none of them are grouped by distance. A street is a direction of
    travel, both ways; the route's (whose heads were drawn green) comes first."""
    members: dict[int, list[Head]] = {}
    loose: list[Head] = []
    known = [np.asarray(c, np.float64)[:2] for c, _ in centres]
    for h in heads:
        d = [float(np.hypot(*(h.xz - c))) for c in known]
        k = int(np.argmin(d)) if d else -1
        if k >= 0 and d[k] <= centres[k][1] + 25.0:
            members.setdefault(k, []).append(h)
        else:
            loose.append(h)
    groups = list(members.values())
    while loose:
        cluster, rest = [loose.pop(0)], loose
        grew = True
        while grew:
            near = [h for h in rest if any(np.hypot(*(h.xz - c.xz)) < LONE_JUNCTION_M
                                           for c in cluster)]  # fmt: skip
            grew = bool(near)
            cluster += near
            rest = [h for h in rest if not any(h is n for n in near)]
        loose = rest
        groups.append(cluster)
    out = []
    for group in groups:
        axes: list[tuple[np.ndarray, list[Head]]] = []
        for h in sorted(group, key=lambda h: not h.go):
            best = max(axes, key=lambda a: abs(float(a[0] @ h.facing)), default=None)
            if best is not None and abs(float(best[0] @ h.facing)) > math.cos(
                math.radians(AXIS_TOL_DEG)
            ):
                best[1].append(h)
            else:
                axes.append((h.facing, [h]))
        centre = np.mean([h.xz for h in group], axis=0)
        out.append(SignalJunction(centre, [a[1] for a in axes]))
    return sorted(out, key=lambda j: (round(float(j.centre[0]), 1), round(float(j.centre[1]), 1)))


# --------------------------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------------------------


@dataclass
class WallQuad:
    """A rectangular piece of wall inside one band of the building atlas."""

    band: int
    origin: np.ndarray  # XYZ at UV (0, 0) of the affine map
    du: np.ndarray  # metres per unit u
    dv: np.ndarray
    box: tuple[float, float, float, float]  # u0, v0, u1, v1
    normal: np.ndarray

    def at(self, u: float, v: float) -> np.ndarray:
        return self.origin + self.du * u + self.dv * v

    @property
    def centre(self) -> np.ndarray:
        u0, v0, u1, v1 = self.box
        return self.at((u0 + u1) / 2, (v0 + v1) / 2)


def wall_quads(kn5: Kn5, bands: frozenset[int], material: str = "dm_buildings") -> list[WallQuad]:
    """The upright rectangles painted with one of `bands` of the building atlas (gable
    triangles and cut corners are left out: they carry no whole windows)."""
    out: list[WallQuad] = []
    for mesh in visible_meshes(kn5, (material,)):
        tris = mesh.indices.reshape(-1, 3).astype(np.int64)
        uv, pos = mesh.uvs.astype(np.float64), mesh.positions.astype(np.float64)
        band = np.floor(uv[tris][:, :, 1].mean(axis=1) * BAND_COUNT).astype(int)
        ok = np.isin(band, list(bands)) & (np.abs(mesh.normals[tris[:, 0], 1]) < 0.1)
        fans = np.flatnonzero(ok)
        fans = fans[np.argsort(tris[fans, 0], kind="stable")]
        cuts = np.flatnonzero(np.diff(tris[fans, 0])) + 1
        for rows in np.split(fans, cuts) if len(fans) else ():
            fan = tris[rows]
            ids = np.unique(fan)
            t = uv[fan]
            area = 0.5 * np.abs(
                (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
            ).sum()
            (u0, v0), (u1, v1) = uv[ids].min(axis=0), uv[ids].max(axis=0)
            if (u1 - u0) * (v1 - v0) < 1e-9 or area < 0.995 * (u1 - u0) * (v1 - v0):
                continue
            a = np.column_stack([np.ones(len(ids)), uv[ids]])
            fit, *_ = np.linalg.lstsq(a, pos[ids], rcond=None)
            if np.abs(a @ fit - pos[ids]).max() > 0.02:
                continue
            n = mesh.normals[fan[0, 0]].astype(np.float64)
            box = (float(u0), float(v0), float(u1), float(v1))
            out.append(WallQuad(int(band[rows[0]]), fit[0], fit[1], fit[2], box, n))
    return out


def windows_on(
    quad: WallQuad, rects: Sequence[tuple[float, float, float, float]], min_m: float = 0.3
) -> list[tuple[float, float, float, float]]:
    """The parts of the atlas window rectangles `rects` (UV, one atlas width) that show on a
    wall quad, repeating with the atlas; slivers under `min_m` are dropped."""
    u0, v0, u1, v1 = quad.box
    out = []
    for shift in range(math.floor(u0), math.ceil(u1)):
        for r0, s0, r1, s1 in rects:
            a, b = max(u0, r0 + shift), min(u1, r1 + shift)
            c, d = max(v0, s0), min(v1, s1)
            if (b - a) * ATLAS_U_M >= min_m and (d - c) > 0.6 * (s1 - s0):
                out.append((a, c, b, d))
    return out
