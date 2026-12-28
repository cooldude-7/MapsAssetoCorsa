"""KN5 surfaces and a bucketed point -> triangle height locator."""

import re

import numpy as np

from driftmaps.ac.kn5 import read_kn5
from driftmaps.ac.model import Mesh


def kn5_tris(path):
    """{mesh name: (T, 3, 3) float64 world triangles} (identity transforms assumed, checked)."""
    k = read_kn5(path)
    out = {}
    for n in k.iter_nodes():
        if isinstance(n, Mesh):
            p = np.asarray(n.positions, np.float64)
            idx = np.asarray(n.indices, np.int64).reshape(-1, 3)
            out[n.name] = p[idx]
    return out


def pick(tris, pattern, up_only=True, min_up=0.5):
    """Concatenate meshes whose name matches; returns (tris, mesh index per tri, names)."""
    rx = re.compile(pattern)
    names = [n for n in tris if rx.search(n)]
    parts, ids = [], []
    for i, n in enumerate(names):
        t = tris[n]
        if up_only and len(t):
            nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ln = np.linalg.norm(nrm, axis=1)
            ok = (ln > 1e-9) & (nrm[:, 1] / np.maximum(ln, 1e-12) > min_up)
            t = t[ok]
        parts.append(t)
        ids.append(np.full(len(t), i))
    if not parts:
        return np.zeros((0, 3, 3)), np.zeros(0, int), names
    return np.concatenate(parts), np.concatenate(ids), names


class Locator:
    """Heights of triangles (T,3,3) at XZ points, all hits (pairs)."""

    def __init__(self, tris, cell=2.0):
        self.t = tris
        self.cell = cell
        xz = tris[:, :, [0, 2]]
        lo = np.floor(xz.min(1) / cell).astype(np.int64)
        hi = np.floor(xz.max(1) / cell).astype(np.int64)
        self.off = lo.min(0) - 1 if len(lo) else np.zeros(2, np.int64)
        self.K = int((hi.max(0) - self.off).max() + 3) if len(lo) else 1
        nx = hi[:, 0] - lo[:, 0] + 1
        nz = hi[:, 1] - lo[:, 1] + 1
        cnt = nx * nz
        tid = np.repeat(np.arange(len(tris)), cnt)
        start = np.cumsum(cnt) - cnt
        local = np.arange(int(cnt.sum())) - np.repeat(start, cnt)
        cx = lo[tid, 0] + local % nx[tid]
        cz = lo[tid, 1] + local // nx[tid]
        key = self._key(cx, cz)
        order = np.argsort(key, kind="stable")
        self.keys = key[order]
        self.tid = tid[order]
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
        self.a = a
        self.v0 = (b - a)[:, [0, 2]]
        self.v1 = (c - a)[:, [0, 2]]
        self.den = self.v0[:, 0] * self.v1[:, 1] - self.v1[:, 0] * self.v0[:, 1]
        self.dy1 = b[:, 1] - a[:, 1]
        self.dy2 = c[:, 1] - a[:, 1]

    def _key(self, cx, cz):
        return (cx - self.off[0]) * self.K + (cz - self.off[1])

    def hits(self, p, eps=1e-6, chunk=400000):
        """(point idx, tri idx, height) for every triangle containing XZ point p (M, 2)."""
        P, T, Z = [], [], []
        for s0 in range(0, len(p), chunk):
            q = p[s0 : s0 + chunk]
            c = np.floor(q / self.cell).astype(np.int64)
            k = self._key(c[:, 0], c[:, 1])
            lo = np.searchsorted(self.keys, k, "left")
            r = np.searchsorted(self.keys, k, "right")
            n = r - lo
            pid = np.repeat(np.arange(len(q)), n)
            st = np.cumsum(n) - n
            loc = np.arange(int(n.sum())) - np.repeat(st, n)
            tid = self.tid[np.repeat(lo, n) + loc]
            d = q[pid] - self.a[tid][:, [0, 2]]
            den = self.den[tid]
            ok = np.abs(den) > 1e-12
            u = np.where(
                ok,
                (d[:, 0] * self.v1[tid, 1] - self.v1[tid, 0] * d[:, 1]) / np.where(ok, den, 1),
                -1,
            )
            v = np.where(
                ok,
                (self.v0[tid, 0] * d[:, 1] - d[:, 0] * self.v0[tid, 1]) / np.where(ok, den, 1),
                -1,
            )
            inside = (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
            pid, tid, u, v = pid[inside], tid[inside], u[inside], v[inside]
            z = self.a[tid, 1] + u * self.dy1[tid] + v * self.dy2[tid]
            P.append(pid + s0)
            T.append(tid)
            Z.append(z)
        if not P:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        return np.concatenate(P), np.concatenate(T), np.concatenate(Z)

    def reduce(self, p, how="max"):
        pid, _, z = self.hits(p)
        out = np.full(len(p), np.nan)
        if how == "max":
            o = np.full(len(p), -np.inf)
            np.maximum.at(o, pid, z)
        else:
            o = np.full(len(p), np.inf)
            np.minimum.at(o, pid, z)
        ok = np.isfinite(o)
        out[ok] = o[ok]
        return out


def samples(tris, inset=0.15):
    """Centroids + vertices pulled `inset` of the way to the centroid: (S, 3), tri idx (S,)."""
    c = tris.mean(1)
    v = tris + inset * (c[:, None, :] - tris)
    pts = np.concatenate([c, v.reshape(-1, 3)])
    tid = np.concatenate([np.arange(len(tris)), np.repeat(np.arange(len(tris)), 3)])
    return pts, tid


def clusters(xz, r=4.0):
    """Connected components of points closer than r; labels (N,)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if len(xz) == 0:
        return np.zeros(0, int)
    pairs = cKDTree(xz).query_pairs(r, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(xz), len(xz)))
    return connected_components(g, directed=False)[1]
