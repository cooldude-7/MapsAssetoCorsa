"""Closing the seams between the ground's meshes, so the sky never shows between them.

The road, its curb, the boulevard, the sidewalk, driveways and the terrain are separate meshes.
Two ways a gap opens where they meet:

- **From above** the outlines do not coincide: the terrain's triangulation cuts a corner of the
  road network's outline. `terrain_patches` fills what is left of the triangles taken out.
- **From the side** the outlines coincide but the heights do not: a curb's cut end, a boulevard
  next to a gravel shoulder. A surface seen at a flat angle from the low side then shows the
  sky under its edge. `step_faces` hangs a vertical face from every such edge down to the
  lower surface.

`drape_paint` keeps the painted lines on the road: where the asphalt between two roads of
different height is not flat, a crosswalk bar's own two triangles would cut through it.

Everything is in the AC frame (Y up), arrays of world positions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.clip import local_parts
from driftmaps.geometry.primitives import MeshData, compute_normals, compute_tangents, merge

__all__ = ["drape_paint", "step_faces", "terrain_patches"]

STEP_MIN_M = 0.01  # a lower step than this is not seen
STEP_MAX_M = 1.5  # a higher one is a bridge deck's edge or a wall, not a seam
PROBE_M = 0.006  # the neighbour is looked up this far outside the edge
TUCK_M = 0.05  # the face goes on below the lower surface
GAP_MIN_M2 = 0.0005
DRAPE_TOL_M = 0.006  # paint this much off its lift above the asphalt is laid on it again
CELL_M = 2.0


class _Triangles:
    """Heights of a triangle soup (T, 3, 3) at XZ points, by a hashed grid."""

    def __init__(self, tris: np.ndarray):
        self.a = tris[:, 0]
        self.u = tris[:, 1] - tris[:, 0]
        self.v = tris[:, 2] - tris[:, 0]
        xz = tris[:, :, [0, 2]]
        lo = np.floor(xz.min(axis=1) / CELL_M).astype(np.int64)
        hi = np.floor(xz.max(axis=1) / CELL_M).astype(np.int64)
        self.origin = lo.min(axis=0) - 1
        self.width = int((hi.max(axis=0) - self.origin).max()) + 3
        n = hi - lo + 1
        count = n[:, 0] * n[:, 1]
        tid = np.repeat(np.arange(len(tris)), count)
        k = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
        cell = lo[tid] + np.stack([k % n[tid, 0], k // n[tid, 0]], axis=1)
        key = self._key(cell)
        order = np.argsort(key, kind="stable")
        self.keys, self.tid = key[order], tid[order]

    def _key(self, cell: np.ndarray) -> np.ndarray:
        return (cell[:, 0] - self.origin[0]) * self.width + (cell[:, 1] - self.origin[1])

    def hits(self, xz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(point index, height) of every triangle over or under every point."""
        out_p, out_y = [], []
        for s in range(0, len(xz), 200_000):
            p = xz[s : s + 200_000]
            key = self._key(np.floor(p / CELL_M).astype(np.int64))
            a, b = np.searchsorted(self.keys, key), np.searchsorted(self.keys, key, "right")
            n = b - a
            pid = np.repeat(np.arange(len(p)), n)
            t = self.tid[np.repeat(a, n) + np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)]
            d = p[pid] - self.a[t][:, [0, 2]]
            u, v = self.u[t], self.v[t]
            den = u[:, 0] * v[:, 2] - v[:, 0] * u[:, 2]
            safe = np.where(np.abs(den) > 1e-12, den, np.inf)
            g = (d[:, 0] * v[:, 2] - v[:, 0] * d[:, 1]) / safe
            h = (u[:, 0] * d[:, 1] - d[:, 0] * u[:, 2]) / safe
            ok = (g >= -1e-6) & (h >= -1e-6) & (g + h <= 1 + 1e-6) & np.isfinite(safe)
            out_p.append(pid[ok] + s)
            out_y.append((self.a[t, 1] + g * u[:, 1] + h * v[:, 1])[ok])
        if not out_p:
            return np.zeros(0, np.int64), np.zeros(0)
        return np.concatenate(out_p), np.concatenate(out_y)


def _open_edges(tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(triangle, corner) of every edge that only one triangle has (vertices to 1 mm)."""
    q = np.round((tris - tris.reshape(-1, 3).min(axis=0)) * 1000.0).astype(np.uint64)
    mix = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9], np.uint64)
    with np.errstate(over="ignore"):
        h = (q * mix).sum(axis=2, dtype=np.uint64)  # (T, 3) vertex hashes
        h ^= h >> np.uint64(29)
        h *= np.uint64(0xBF58476D1CE4E5B9)
        a, b = h, np.roll(h, -1, axis=1)
        e = (a + b) ^ (a * b)
    flat = e.reshape(-1)
    _, inv, cnt = np.unique(flat, return_inverse=True, return_counts=True)
    k = np.flatnonzero(cnt[inv.reshape(-1)] == 1)
    return k // 3, k % 3


def step_faces(
    surfaces: Mapping[str, Sequence[MeshData]], passive: Sequence[np.ndarray] = ()
) -> dict[str, MeshData]:
    """{group: vertical faces} closing the open steps along the edges of `surfaces` (group ->
    its meshes), one-sided, seen from the low side. `passive`: more triangles (T, 3, 3) of the
    ground (the terrain) that count as neighbours but get no faces of their own."""
    names, parts, group = list(surfaces), [], []
    for g, name in enumerate(names):
        for m in surfaces[name]:
            if m is not None and len(m.triangles):
                parts.append(m.positions[m.triangles])
                group.append(np.full(len(m.triangles), g))
    if not parts:
        return {}
    own = sum(len(p) for p in parts)
    tris = np.concatenate([*parts, *passive])
    group = np.concatenate(group)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9
    up = ok & (n[:, 1] > 0.02 * ln)
    t, c = _open_edges(tris[ok])
    t = np.flatnonzero(ok)[t]
    sel = (t < own) & up[t]
    t, c = t[sel], c[sel]
    p, q = tris[t, c], tris[t, (c + 1) % 3]
    d = (q - p)[:, [0, 2]]
    length = np.linalg.norm(d, axis=1)
    sel = length > 0.02
    t, p, q, d, length = t[sel], p[sel], q[sel], d[sel], length[sel]
    if not len(t):
        return {}
    out = np.stack([d[:, 1], -d[:, 0]], axis=1) / length[:, None]
    inward = (tris[t].mean(axis=1) - 0.5 * (p + q))[:, [0, 2]]
    side = -np.sign((out * inward).sum(axis=1))
    out *= side[:, None]
    ground = _Triangles(tris[up])
    drop = np.zeros(len(t))
    for f in (0.04, 0.5, 0.96):
        at = p + f * (q - p)
        base = at[:, [0, 2]]
        i, y = ground.hits(base + out * PROBE_M)
        below = at[i, 1] - y
        gap = np.full(len(t), np.inf)  # to the neighbour next to it; higher ones close the view
        np.minimum.at(gap, i, np.maximum(below, 0.0))
        i, y = ground.hits(base - out * 0.03)  # a surface that carries on under the edge
        below = at[i, 1] - y
        under = np.zeros(len(t), bool)
        under[i[(below > STEP_MIN_M) & (below < STEP_MAX_M)]] = True
        good = (gap > STEP_MIN_M) & (gap < STEP_MAX_M) & ~under
        drop = np.maximum(drop, np.where(good, gap, 0.0))
    sel = drop > 0.0
    t, p, q, out, drop, length, side = (x[sel] for x in (t, p, q, out, drop, length, side))
    result = {}
    down = np.zeros((len(t), 3))
    down[:, 1] = drop + TUCK_M
    for g, name in enumerate(names):
        k = np.flatnonzero(group[t] == g)
        if not len(k):
            continue
        quad = np.stack([p[k], q[k], q[k] - down[k], p[k] - down[k]], axis=1)
        nrm = np.stack([out[k, 0], np.zeros(len(k)), out[k, 1]], axis=1)
        face = np.cross(quad[:, 1] - quad[:, 0], quad[:, 2] - quad[:, 0])
        flip = np.einsum("ij,ij->i", face, nrm) < 0
        quad[flip] = quad[flip][:, [1, 0, 3, 2]]
        tan = quad[:, 1] - quad[:, 0]
        tan /= np.maximum(np.linalg.norm(tan, axis=1), 1e-9)[:, None]
        uv = np.zeros((len(k), 4, 2))
        uv[:, 1:3, 0] = length[k, None] / 2.0
        uv[:, 2:, 1] = down[k, 1, None] / 2.0
        base = 4 * np.arange(len(k))[:, None]
        idx = np.concatenate([base + [0, 1, 2], base + [0, 2, 3]], axis=1)
        result[name] = MeshData(
            quad.reshape(-1, 3), np.repeat(nrm, 4, axis=0), uv.reshape(-1, 2),
            np.repeat(tan, 4, axis=0), idx.reshape(-1),
        )  # fmt: skip
    return result


def terrain_patches(
    hole: shapely.Geometry, points: np.ndarray, heights: np.ndarray, removed: np.ndarray,
    edge: np.ndarray, outline: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:  # fmt: skip
    """The ground missing round the roads: the `removed` triangles (over `points` (M, 2) with
    `heights`) lay partly on the area the road meshes cover (`hole`), and this is the rest of
    them. Without it a triangle that crosses a corner of the outline is either a flap over the
    road or a sliver of sky. `edge` (M,): the points on the outline.

    Returns (new points (K, 2), their heights, triangles (T, 3)); the triangles index the
    old points and, from M on, the new ones. `outline` (K, 3): more points of the outline
    with their heights (x, y, z), where it has none of `points` (the end of a bridge)."""
    if hole.is_empty or not len(removed):
        return None
    lost = shapely.polygons(points[removed])
    rest = shapely.get_parts(shapely.difference(lost, local_parts(hole, lost)))
    rest = rest[(shapely.get_type_id(rest) == 3) & (shapely.area(rest) > GAP_MIN_M2)]
    if not len(rest):
        return None
    pieces = shapely.get_parts(shapely.constrained_delaunay_triangles(rest))
    if not len(pieces):
        return None
    xz = np.array([np.asarray(g.exterior.coords)[:3] for g in pieces]).reshape(-1, 2)
    used = np.unique(removed)
    d, i = cKDTree(points[used]).query(xz)
    index = np.where(d < 1e-3, used[i], -1)
    fresh = np.flatnonzero(index < 0)
    new, inv = np.unique(np.round(xz[fresh], 4), axis=0, return_inverse=True)
    index[fresh] = len(points) + inv.reshape(-1)
    known = np.flatnonzero(edge) if edge.any() else used
    at, at_y = points[known], heights[known]
    if outline is not None and len(outline):
        at = np.concatenate([at, outline[:, [0, 2]]])
        at_y = np.concatenate([at_y, outline[:, 1]])
    d, i = cKDTree(at).query(new, k=min(2, len(at)))
    d, i = d.reshape(len(new), -1), i.reshape(len(new), -1)
    w = 1.0 / np.maximum(d, 1e-4)
    y = (at_y[i] * w).sum(axis=1) / w.sum(axis=1)
    tris = index.reshape(-1, 3)
    ok = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 0] != tris[:, 2])
    return new, y, tris[ok]


def drape_paint(mesh: MeshData, road: np.ndarray, lift: float) -> MeshData:
    """The painted `mesh` with every triangle that is not `lift` above the asphalt under it
    (`road`: (T, 3, 3) triangles) cut along the asphalt's triangles and laid on them. Paint
    beyond that asphalt (on the route's own) stays as it is."""
    tri = mesh.triangles
    if not len(tri) or not len(road):
        return mesh
    p = mesh.positions[tri]
    flat = shapely.polygons(p[:, :, [0, 2]])
    ground = shapely.polygons(road[:, :, [0, 2]])
    a, b = shapely.STRtree(ground).query(flat, predicate="intersects")
    part = shapely.intersection(flat[a], ground[b])
    ok = (shapely.get_type_id(part) == 3) & (shapely.area(part) > 1e-7)
    a, b, part = a[ok], b[ok], part[ok]
    if not len(a):
        return mesh
    xz, k = shapely.get_coordinates(part, return_index=True)
    y_road = _plane(road[b], xz, k) + lift
    y_paint = _plane(p[a], xz, k)
    off = np.zeros(len(tri), bool)
    off[a[k[np.abs(y_paint - y_road) > DRAPE_TOL_M]]] = True
    if not off.any():
        return mesh
    uv_tri = mesh.uvs[tri]
    out = [_soup(p[~off], uv_tri[~off])] if (~off).any() else []
    pos, uv = [], []

    def uv_at(i: int, q: np.ndarray) -> np.ndarray:
        """The texture coordinates of paint triangle i at the points q."""
        t = np.stack([np.column_stack([p[i, :, 0], uv_tri[i, :, j], p[i, :, 2]]) for j in (0, 1)])
        return np.stack([_plane(t, q, np.full(len(q), j)) for j in (0, 1)], axis=1)

    first = np.searchsorted(k, np.arange(len(part) + 1))
    for i in np.flatnonzero(off[a]).tolist():
        ring = np.arange(first[i], first[i + 1] - 1)  # a convex piece: a fan
        c = np.column_stack([xz[ring, 0], y_road[ring], xz[ring, 1]])
        t = uv_at(a[i], xz[ring])
        for j in range(1, len(ring) - 1):
            pos.append(c[[0, j, j + 1]])
            uv.append(t[[0, j, j + 1]])
    covered = shapely.STRtree(part)
    for i in np.flatnonzero(off).tolist():  # what lies beyond this asphalt
        near = covered.query(flat[i])
        rest = flat[i].difference(shapely.union_all(part[near[a[near] == i]]).buffer(1e-5))
        for q in shapely.get_parts(shapely.constrained_delaunay_triangles(rest)):
            if q.area > GAP_MIN_M2:
                c = shapely.get_coordinates(q)[:3]
                y = _plane(p[i][None], c, np.zeros(3, int))
                pos.append(np.column_stack([c[:, 0], y, c[:, 1]]))
                uv.append(uv_at(i, c))
    if pos:
        out.append(_soup(np.array(pos), np.array(uv)))
    return merge(out)


def _plane(tris: np.ndarray, xz: np.ndarray, k: np.ndarray) -> np.ndarray:
    """The height of the plane of triangle `tris[k]` at every point."""
    o, u, v = tris[k, 0], tris[k, 1] - tris[k, 0], tris[k, 2] - tris[k, 0]
    d = xz - o[:, [0, 2]]
    den = u[:, 0] * v[:, 2] - v[:, 0] * u[:, 2]
    den = np.where(np.abs(den) > 1e-9, den, np.inf)
    g = (d[:, 0] * v[:, 2] - v[:, 0] * d[:, 1]) / den
    h = (u[:, 0] * d[:, 1] - d[:, 0] * u[:, 2]) / den
    return o[:, 1] + g * u[:, 1] + h * v[:, 1]


def _soup(pos: np.ndarray, uv: np.ndarray) -> MeshData:
    """Up-facing triangles (T, 3, 3) with their own vertices."""
    n = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    down = n[:, 1] < 0
    pos, uv = pos.copy(), np.array(uv, float)
    pos[down], uv[down] = pos[down][:, [0, 2, 1]], uv[down][:, [0, 2, 1]]
    m = len(pos) * 3
    flat = pos.reshape(m, 3)
    data = MeshData(flat, np.tile([0.0, 1.0, 0.0], (m, 1)), uv.reshape(m, 2),
                    np.zeros_like(flat), np.arange(m))  # fmt: skip
    return compute_tangents(compute_normals(data))
