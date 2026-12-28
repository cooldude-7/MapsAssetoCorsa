"""Hydro poles, their wires and street lights measured in the lidar point cloud.

The 2023 GTA survey (`geo.lidar`) leaves everything that is not ground, building or water in
class 1. At 3-13 points/m2 a wire, a lamp arm and a pole are still easy to tell from a tree:

1. **Thin points**: points more than `min_h` above the ground whose 3 x 3 x 3 m surroundings
   are nearly empty. The inside of a crown is not.
2. **Straight pieces**: a thin point with at least `line_pts` others on one line through it
   (`line_rad` off at most, `line_reach` m around) and few off it. Pieces that continue each
   other are chained.
3. **Hydro lines**: chained pieces in line with each other (crossarm conductors, the neutral
   and the telecom cable of one line count together) over `run_min_m` or more. A tree row
   never does that: its points are not on lines.
4. **Poles**: where such a line hangs from something, by two independent signs: a *column*
   (points above each other under the wires with nothing around them) and a *peak* (wires sag
   between poles, so the conductors' height has a kink at every pole and nowhere else). A
   strong column or a clear peak is enough; a weak column needs a peak. The rest is dropped:
   no pole is better than a wrong one.
5. **Street lights**: small clusters of thin points `lamp_h` above the ground with nothing
   below them but one column, in a straight, nearly level row: the arm and its head. The
   column (or the end farther from the road) is the post; an arm on both sides of it is a
   double lamp. Clusters longer than `lamp_max_m` are signal arms and sign gantries.

`StreetObjects.thin` are the wire, pole and lamp points: `objects_from_scene` takes them out of
the vegetation tops, so a hydro line no longer grows a row of "poplars". What is left beside the
roads becomes `crowns` (`find_crowns`): also the 1-3 m wide crowns of young street trees, which
the tree-top search on the 1 m canopy grid takes for noise.

Heights are metres above the lidar ground; positions AC XZ (X east, Z south).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = [
    "Crowns",
    "Lamp",
    "ObjectOptions",
    "Pole",
    "StreetObjects",
    "find_crowns",
    "find_objects",
    "objects_from_scene",
]


@dataclass(frozen=True)
class ObjectOptions:
    min_h: float = 4.5
    max_h: float = 32.0  # subtransmission poles along arterials reach 20 m and more
    max_near: int = 40  # points in the 3 x 3 x 3 m block around a thin point, at most
    # Straight pieces
    line_reach: float = 8.0
    line_rad: float = 0.22
    line_pts: int = 4
    line_share: float = 0.2  # of the neighbours, at least, on the line
    # Hydro lines
    run_gap_m: float = 40.0
    run_min_m: float = 45.0
    run_min_pts: int = 18
    run_half_m: float = 2.6  # conductors stand this far from the line's middle, at most
    max_peak_m: float = 1.8  # the wires cannot rise more to a pole over 14 m
    max_span_m: float = 95.0
    min_span_m: float = 18.0
    # Street lights
    lamp_h: tuple[float, float] = (5.0, 14.5)
    lamp_max_m: float = 9.0  # a double arm over a median, head to head
    arm_low_m: float = 8.3  # a level arm longer than `arm_low_max_m` below this: a signal's
    arm_low_max_m: float = 3.6
    lamp_wide_m: float = 0.55


@dataclass(frozen=True)
class Pole:
    xz: tuple[float, float]
    height: float  # of the highest wire on it
    line: int  # its hydro line
    column: int = 0  # clean 1 m slices of the column seen
    peak: float = 0.0  # m the wires rise to it


@dataclass(frozen=True)
class Lamp:
    xz: tuple[float, float]  # the post
    toward: tuple[float, float]  # unit XZ, from the post to the head
    height: float  # of the head
    reach: float  # post to head
    double: bool = False
    points: int = 0
    post_seen: bool = False


@dataclass
class Crowns:
    """Tree crowns beside the roads, one row each."""

    xz: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    height: np.ndarray = field(default_factory=lambda: np.zeros(0))
    radius: np.ndarray = field(default_factory=lambda: np.zeros(0))
    base: np.ndarray = field(default_factory=lambda: np.zeros(0))  # lowest leaves seen
    points: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def __len__(self) -> int:
        return len(self.xz)


@dataclass
class StreetObjects:
    poles: list[Pole] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)  # pole index pairs
    lamps: list[Lamp] = field(default_factory=list)
    thin: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))  # x, z, height
    crowns: Crowns = field(default_factory=Crowns)
    stats: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# Thin points and straight pieces
# ---------------------------------------------------------------------------------------------

_O, _A, _B = 1 << 19, 1 << 42, 1 << 21


def _voxels(p: np.ndarray) -> np.ndarray:
    i = np.floor(p).astype(np.int64) + _O
    return i[:, 0] * _A + i[:, 1] * _B + i[:, 2]


def _block_counts(p: np.ndarray) -> np.ndarray:
    """Points in the 3 x 3 x 3 m block of voxels around each point."""
    u, inv, n = np.unique(_voxels(p), return_inverse=True, return_counts=True)
    tot = np.zeros(len(u), np.int64)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                q = u + a * _A + b * _B + c
                j = np.searchsorted(u, q).clip(0, len(u) - 1)
                tot += np.where(u[j] == q, n[j], 0)
    return tot[inv]


def _on_lines(p: np.ndarray, o: ObjectOptions) -> tuple[np.ndarray, np.ndarray]:
    """(mask, unit direction) of the points on a straight, nearly level piece."""
    n, k, kc = len(p), 36, 12
    good = np.zeros(n, bool)
    dirs = np.zeros((n, 3), np.float32)
    if n < o.line_pts + 1:
        return good, dirs
    tree = cKDTree(p)
    pf = p.astype(np.float64)
    pick = np.linspace(2, k - 1, kc).astype(int)
    for s in range(0, n, 8000):
        e = min(n, s + 8000)
        d, i = tree.query(pf[s:e], k=k + 1, distance_upper_bound=o.line_reach, workers=-1)
        d, i = d[:, 1:], i[:, 1:]
        ok = np.isfinite(d)
        d = np.where(ok, d, 0.0).astype(np.float32)
        v = np.where(ok[..., None], pf[np.minimum(i, n - 1)] - pf[s:e, None], 0.0).astype(
            np.float32)  # fmt: skip
        u = v / np.maximum(d, 1e-6)[..., None]
        # The last neighbours are missing where the cloud is sparse: spread the tried ones.
        have = np.maximum(ok.sum(1), 1)
        c = np.minimum(pick[None, :] * have[:, None] // k, have[:, None] - 1)
        uc = np.take_along_axis(u, c[..., None], 1)
        usable = np.take_along_axis(ok & (d > 0.7), c, 1) & (np.abs(uc[..., 2]) < 0.35)
        along = np.einsum("nac,nbc->nab", uc, v)
        off2 = (d * d)[:, None, :] - along**2
        hit = (off2 < o.line_rad**2) & ok[:, None, :]
        cnt = np.where(usable, hit.sum(-1), 0)
        a = cnt.argmax(1)
        r = np.arange(e - s)
        run = np.where(hit[r, a], along[r, a], 0.0)
        best = cnt[r, a]
        good[s:e] = (
            (best >= o.line_pts) & (best >= o.line_share * ok.sum(1)) & (np.ptp(run, axis=1) > 2.0)
        )
        dirs[s:e] = uc[r, a]
    return good, dirs


def _chain(p: np.ndarray, d: np.ndarray, reach: float) -> tuple[int, np.ndarray]:
    """Label the points whose lines continue each other."""
    if len(p) < 2:
        return len(p), np.arange(len(p))
    pr = cKDTree(p).query_pairs(reach, output_type="ndarray")
    v = p[pr[:, 1]] - p[pr[:, 0]]
    dl = np.linalg.norm(v, axis=1)
    a, b = d[pr[:, 0]], d[pr[:, 1]]

    def off(t: np.ndarray) -> np.ndarray:
        return np.sqrt(np.maximum(dl**2 - (v * t).sum(1) ** 2, 0.0))

    tol = 0.2 + 0.04 * dl
    ok = (np.abs((a * b).sum(1)) > 0.985) & (off(a) < tol) & (off(b) < tol)
    return _components(len(p), pr[ok])


def _components(n: int, pairs: np.ndarray) -> tuple[int, np.ndarray]:
    m = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(m, directed=False)


# ---------------------------------------------------------------------------------------------
# Hydro lines
# ---------------------------------------------------------------------------------------------


def _pieces(p: np.ndarray, lab: np.ndarray, nc: int) -> dict[str, np.ndarray]:
    """Plan centre, direction, half length, height and size of every chained piece."""
    n = np.bincount(lab, minlength=nc).astype(float)
    c = np.stack([np.bincount(lab, p[:, k], nc) / n for k in range(3)], 1)
    q = p - c[lab]
    xx, zz, xz = (np.bincount(lab, w, nc) for w in (
        q[:, 0] ** 2, q[:, 1] ** 2, q[:, 0] * q[:, 1]))  # fmt: skip
    t = 0.5 * np.arctan2(2 * xz, xx - zz)
    d = np.stack([np.cos(t), np.sin(t)], 1)
    s = (q[:, :2] * d[lab]).sum(1)
    lo, hi = np.full(nc, np.inf), np.full(nc, -np.inf)
    np.minimum.at(lo, lab, s)
    np.maximum.at(hi, lab, s)
    return {"c": c[:, :2] + d * ((lo + hi) / 2)[:, None], "d": d, "half": (hi - lo) / 2,
            "h": c[:, 2], "n": n}  # fmt: skip


def _runs(pc: dict[str, np.ndarray], o: ObjectOptions) -> list[np.ndarray]:
    """Groups of pieces that make one hydro line (indices into `pc`)."""
    use = np.flatnonzero((pc["half"] >= 1.2) & (pc["n"] >= 4))
    if len(use) < 2:
        return []
    c, d, half, h = pc["c"][use], pc["d"][use], pc["half"][use], pc["h"][use]
    pairs = cKDTree(c).query_pairs(o.run_gap_m + 2 * 25.0, output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]
    v = c[j] - c[i]
    dist = np.hypot(*v.T)
    gap = dist - half[i] - half[j]
    along = np.abs((d[i] * d[j]).sum(1))
    off_i = np.abs(v[:, 0] * d[i, 1] - v[:, 1] * d[i, 0])
    off_j = np.abs(v[:, 0] * d[j, 1] - v[:, 1] * d[j, 0])
    # Conductors of one line stand up to 2.5 m apart; a line bends a little at its poles.
    lim = np.where(gap < 0, o.run_half_m, 1.6 + 0.05 * dist)
    # A short piece knows its own direction badly: judge by the longer one's.
    longer = np.where(half[i] >= half[j], off_i, off_j)
    ok = (along > np.cos(np.radians(7.0))) & (gap < o.run_gap_m) & (longer < lim)
    ok &= np.abs(h[i] - h[j]) < 7.0
    ok &= (half[i] + half[j]) > 4.0
    nc, lab = _components(len(use), pairs[ok])
    out = []
    for k in range(nc):
        m = np.flatnonzero(lab == k)
        ends = np.concatenate([c[m] - d[m] * half[m, None], c[m] + d[m] * half[m, None]])
        size = float(np.hypot(*np.ptp(ends, axis=0)))
        if size < o.run_min_m or pc["n"][use[m]].sum() < o.run_min_pts:
            continue
        if 2 * half[m].sum() < 0.35 * size:
            continue  # a few aligned scraps far apart
        out.append(use[m])
    return out


def _path(p: np.ndarray, step: float = 6.0) -> np.ndarray:
    """The line's middle through its wire points `p` (plan), as a polyline: medians along the
    main axis, walked in order (a line bends at its poles, never doubles back)."""
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    s, o = (p - c) @ vt[0], (p - c) @ vt[1]
    k = np.floor((s - s.min()) / step).astype(int)
    out = []
    for b in range(k.max() + 1):
        m = np.abs(k - b) <= 1
        if m.sum() >= 3:
            mid = (np.percentile(o[m], 5) + np.percentile(o[m], 95)) / 2
            out.append((s.min() + (b + 0.5) * step, mid))
    if len(out) < 2:
        return np.zeros((0, 2))
    a = np.array(out)
    return c + a[:, :1] * vt[0] + a[:, 1:] * vt[1]


def _along(path: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(station, lateral offset) of plan points on a polyline."""
    seg = np.diff(path, axis=0)
    ln = np.maximum(np.hypot(*seg.T), 1e-9)
    s0 = np.r_[0.0, np.cumsum(ln)]
    d = seg / ln[:, None]
    best = np.full(len(p), np.inf)
    st, off = np.zeros(len(p)), np.zeros(len(p))
    for k in range(len(seg)):
        v = p - path[k]
        t = v @ d[k]
        lo = -20.0 if k == 0 else 0.0
        hi = ln[k] + (20.0 if k == len(seg) - 1 else 0.0)
        tc = np.clip(t, lo, hi)
        side = v[:, 0] * d[k, 1] - v[:, 1] * d[k, 0]
        dist = np.hypot(side, t - tc)
        m = dist < best
        best[m], st[m], off[m] = dist[m], (s0[k] + tc)[m], side[m]
    return st, np.where(np.abs(off) >= best - 1e-6, off, best)


def _columns(
    q: np.ndarray, st: np.ndarray, off: np.ndarray, top_at, o: ObjectOptions
) -> list[tuple[float, float, int, np.ndarray]]:
    """Pole columns among the points `q` (plan x, z, height) under a line: (station, offset,
    clean slices, plan position)."""
    top = top_at(st)
    m = (q[:, 2] < top - 0.8) & (q[:, 2] > 2.0) & (np.abs(off) < o.run_half_m)
    if m.sum() < 3:
        return []
    c, sc, oc = q[m], st[m], off[m]
    tree = cKDTree(c[:, :2])
    # Try the point with the most slices of its own around it, then the next one elsewhere.
    near = tree.query_ball_point(c[:, :2], 0.4)
    score = np.array([len(set(np.floor(c[n, 2]).astype(int).tolist())) for n in near])
    out: list[tuple[float, float, int, np.ndarray]] = []
    for i in np.argsort(-score, kind="stable")[:400]:
        if score[i] < 2:
            break
        if any(abs(sc[i] - s) < 6.0 for s, *_ in out):
            continue
        core = np.asarray(near[i])
        xz = np.median(c[core, :2], axis=0)
        ring = np.asarray(tree.query_ball_point(xz, 2.2))
        r = np.hypot(*(c[ring, :2] - xz).T)
        h_core = c[ring[r <= 0.45], 2]
        # Beside the line only: the telecom cables run past the pole along it.
        h_ring = c[ring[np.abs(oc[ring] - np.median(oc[core])) > 0.7], 2]
        t = float(top_at(np.array([sc[i]]))[0])
        clean = 0
        for z in range(2, int(t)):
            a = int(((h_core >= z) & (h_core < z + 1)).sum())
            b = int(((h_ring >= z - 0.3) & (h_ring < z + 1.3)).sum())
            clean += a > 0 and b <= (a if z < t - 4.5 else 6 * a)
        if clean >= 2:
            out.append((float(sc[i]), float(np.median(oc[core])), clean, xz))
    return out


def _profile(s: np.ndarray, h: np.ndarray, step: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """The top conductor's height along the line, every `step` m (gaps interpolated)."""
    k = np.floor(s / step).astype(int)
    k0 = k.min()
    top = np.full(k.max() - k0 + 1, -np.inf)
    np.maximum.at(top, k - k0, h)
    x = (np.arange(len(top)) + k0 + 0.5) * step
    ok = np.isfinite(top)
    top = np.interp(x, x[ok], top[ok])
    # Stray single returns and conductors missed by the scan: a running median of the tops.
    pad = np.pad(top, 2, mode="edge")
    med = np.median(np.stack([pad[i : i + len(top)] for i in range(5)]), axis=0)
    return x, med


def _peak(x: np.ndarray, z: np.ndarray, s: float, arm: float = 14.0) -> float:
    """How far the wire's height at `s` stands above its neighbours `arm` m away."""
    if s - arm < x[0] - 3 or s + arm > x[-1] + 3:
        return 0.0
    at = np.interp([s - arm, s, s + arm], x, z)
    return float(at[1] - 0.5 * (at[0] + at[2]))


def _beside(path: np.ndarray, p: np.ndarray, reach: float) -> np.ndarray:
    """The points of `p` within `reach` m of the polyline's corners (every 6 m) in plan."""
    lo, hi = path.min(0) - reach, path.max(0) + reach
    p = p[np.all((p[:, :2] > lo) & (p[:, :2] < hi), axis=1)]
    d = cKDTree(path).query(p[:, :2], distance_upper_bound=reach, workers=-1)[0]
    return p[np.isfinite(d)]


def _line_poles(
    wires: np.ndarray, thin: np.ndarray, cloud: np.ndarray, line: int, o: ObjectOptions
) -> tuple[list[Pole], np.ndarray, np.ndarray]:
    """The poles of one hydro line in order: (poles, path, every wire point)."""
    path = _path(wires[:, :2])
    if len(path) < 2:
        return [], path, wires
    # The straight pieces are only part of the wires: take every thin point along them.
    near = _beside(path, thin, 9.0)
    st, off = _along(path, near[:, :2])
    x, z = _profile(*(a[np.abs(off) < 1.5] for a in (st, near[:, 2])))
    wires = near[(np.abs(off) < 3.2) & (np.abs(near[:, 2] - np.interp(st, x, z)) < 5.5)]
    path2 = _path(wires[:, :2])
    path = path2 if len(path2) >= 2 else path
    st, off = _along(path, wires[:, :2])
    on = np.abs(off) < o.run_half_m
    x, z = _profile(st[on], wires[on, 2])

    def top_at(s: np.ndarray) -> np.ndarray:
        return np.interp(s, x, z)

    q = _beside(path, cloud, 12.0)
    sq, oq = _along(path, q[:, :2])
    keep = np.abs(oq) < o.run_half_m + 2.5
    q, sq, oq = q[keep], sq[keep], oq[keep]
    cand: list[list] = []  # [station, offset, clean slices, peak]
    for s, f, clean, xz in _columns(q, sq, oq, top_at, o):
        if not x[0] - 8.0 <= s <= x[-1] + 8.0:
            continue
        pk = min(max(_peak(x, z, s + ds) for ds in (-2.0, 0.0, 2.0)), o.max_peak_m)
        tall = clean >= max(4, 0.35 * (float(top_at(np.array([s]))[0]) - 2.0))
        if (tall and pk > -0.12) or (clean >= 2 and pk >= 0.18):
            cand.append([s, f, clean, pk, xz])
    cand.sort(key=lambda c: (-(c[2] + 4.0 * max(c[3], 0.0)), c[0]))
    got: list[list] = []
    for c in cand:
        if all(abs(c[0] - g[0]) >= o.min_span_m for g in got):
            got.append(c)
    # Peaks with no column (hidden in a tree, or too few points): the wires hang from something.
    # All three of a longer and a shorter comparison must agree (a conductor the scan lost for
    # a few metres is a step, not a kink).
    pks = np.array([min(_peak(x, z, s, a) for a in (8.0, 14.0, 18.0)) for s in x])
    pks[pks > o.max_peak_m] = 0.0
    for k in np.argsort(-pks, kind="stable"):
        if pks[k] < 0.2:
            break
        if all(abs(x[k] - g[0]) >= max(o.min_span_m, 25.0) for g in got):
            mid = np.abs(st - x[k]) < 4.0
            f = float(np.median(off[mid & on])) if (mid & on).any() else 0.0
            got.append([float(x[k]), f, 0, float(pks[k]), None])
    got.sort(key=lambda g: g[0])
    seg = np.diff(path, axis=0)
    ln = np.maximum(np.hypot(*seg.T), 1e-9)
    s0 = np.r_[0.0, np.cumsum(ln)]
    poles = []
    for s, f, clean, pk, xz in got:
        k = int(np.clip(np.searchsorted(s0, s) - 1, 0, len(seg) - 1))
        d = seg[k] / ln[k]
        if xz is None:
            xz = path[k] + d * (s - s0[k]) + f * np.array([d[1], -d[0]])
        by = np.abs(st - s) < 5.0
        high = float(np.percentile(wires[by, 2], 95)) if by.any() else float(np.interp(s, x, z))
        poles.append(Pole((float(xz[0]), float(xz[1])), round(high, 1), line,
                          int(clean), round(float(pk), 2)))  # fmt: skip
    return poles, path, wires[on]


# ---------------------------------------------------------------------------------------------
# Street lights
# ---------------------------------------------------------------------------------------------


def _on_post(
    q: np.ndarray, cloud: np.ndarray, plan: cKDTree, road_tree: cKDTree | None, o: ObjectOptions
) -> Lamp | None:
    """The lamp a cluster `q` is, when its post was scanned too: a clean column of at least
    three 1 m slices with nothing around it below the head."""
    top = float(q[:, 2].max())
    if not o.lamp_h[0] <= top <= o.lamp_h[1]:
        return None
    c = np.median(q[q[:, 2] > top - 1.5, :2], axis=0)
    near = cloud[plan.query_ball_point(c, 7.0)]
    low = near[(near[:, 2] < top - 0.8) & (np.hypot(*(near[:, :2] - c).T) < 5.0)]
    # The post reaches up to its arm; a tree or a sign beside it does not.
    seeds = low[low[:, 2] > top - 2.6, :2]
    if len(low) < 3 or not 0 < len(seeds) <= 60:
        return None
    around = cKDTree(low[:, :2]).query_ball_point(seeds, 0.35)
    slices = [len(np.unique(np.floor(low[n, 2]))) for n in around]
    i = int(np.argmax(slices))
    if slices[i] < 3:
        return None
    post = np.median(low[around[i], :2], axis=0)
    r = np.hypot(*(near[:, :2] - post).T)
    # A tree has a crown: points beside the column well below its top. (Under a tall lamp there
    # may well stand a young tree.)
    trunk = (near[:, 2] > max(2.6, 0.55 * top)) & (near[:, 2] < top - (2.4 if top > 7.5 else 1.0))
    col = int(((r <= 0.55) & trunk).sum())
    if ((r > 0.55) & (r < 1.8) & trunk).sum() > max(1, 0.2 * col) or (col < 1):
        return None
    up = (near[:, 2] >= top - 2.4) & (r < 5.0)
    if math.dist(c, post) > 1.0:  # an arm: only what is in line with it (no tree beside it)
        w = (c - post) / math.dist(c, post)
        up &= np.abs((near[:, :2] - post) @ np.array([-w[1], w[0]])) < 0.9
        up &= (r < 2.0) | (near[:, 2] > top - 1.2)
    v = near[up]
    d = v[:, :2] - post
    rv = np.hypot(*d.T)
    if not 0 < len(v) <= 70 or rv.min() > 1.0 or ((rv < 1.2) & (v[:, 2] < top - 1.4)).sum() > 14:
        return None
    arm = d[rv > 0.6]
    if len(arm) >= 2:
        t = np.linalg.svd(arm, full_matrices=False)[2][0]
        along, off = arm @ t, arm @ np.array([-t[1], t[0]])
        if np.sqrt(np.mean(off**2)) > 0.45:
            return None  # reaches to all sides: a small crown on a stem
        a, b = float(max(along.max(), 0.0)), float(max(-along.min(), 0.0))
        n = np.array([(along > 0.6).sum(), (along < -0.6).sum()])
        double = min(a, b) > 1.1 and max(a, b) < 2.6 * min(a, b) and n.max() <= 3 * n.min() + 2
        first = a >= b
        if not double and math.dist(c, post) > 1.0:  # the head's side, whatever is behind it
            first = float((c - post) @ t) > 0
        t, reach = (t, a) if first else (-t, b)
        if reach > 0.5 * o.lamp_max_m + 0.5:
            return None
    else:
        double, reach, t = False, float(rv.max()), None
    if (t is None or reach < 0.8) and road_tree is not None:  # only a head: over the road
        g = road_tree.data[road_tree.query(post)[1]] - post
        t = g / max(float(np.hypot(*g)), 1e-6)
    if t is None:
        return None
    return Lamp((float(post[0]), float(post[1])), (float(t[0]), float(t[1])), top,
                round(reach, 2), double, len(v), True)  # fmt: skip


def _lamps(
    thin: np.ndarray, cloud: np.ndarray, wire_tree: cKDTree | None, road_tree: cKDTree | None,
    o: ObjectOptions,
) -> tuple[list[Lamp], np.ndarray]:  # fmt: skip
    """Lamps among the thin points, and the thin points of every arm (signals' too)."""
    lo, hi = o.lamp_h
    m = (thin[:, 2] > lo - 0.5) & (thin[:, 2] < hi)
    if wire_tree is not None:
        m &= wire_tree.query(thin, distance_upper_bound=0.9)[0] > 0.9
    idx = np.flatnonzero(m)
    p = thin[idx]
    used = np.zeros(len(thin), bool)
    if len(p) < 2:
        return [], used
    nc, lab = _components(len(p), cKDTree(p).query_pairs(1.5, output_type="ndarray"))
    size = np.bincount(lab, minlength=nc)
    order = np.argsort(lab, kind="stable")
    start = np.r_[0, np.cumsum(size)]
    plan = cKDTree(cloud[:, :2])
    out: list[Lamp] = []
    tops = np.full(nc, -np.inf)
    np.maximum.at(tops, lab, p[:, 2])
    todo = np.flatnonzero((size >= 2) & (size <= 160))
    for k in todo[np.argsort(-tops[todo], kind="stable")]:  # the lamp before a signal below it
        mem = order[start[k] : start[k + 1]]
        q = p[mem]
        middle = q[:, :2].mean(0).tolist()
        if any(math.dist(middle, g.xz) < 3.5 for g in out):
            used[idx[mem]] = True
            continue
        got = _on_post(q, cloud, plan, road_tree, o)
        if got is not None:
            used[idx[mem]] = True
            out.append(got)
            continue
        head = q[q[:, 2] > np.percentile(q[:, 2], 95) - 2.2]
        head = head[head[:, 2] > lo]
        if len(head) < 2 or len(q) > 40 and np.ptp(q[:, 2]) > 5.0:
            continue
        c = np.median(head[:, :2], axis=0)
        v = head[:, :2] - head[:, :2].mean(0)
        _, sv, vt = np.linalg.svd(v, full_matrices=False)
        d = vt[0]
        s, w = v @ d, v @ np.array([-d[1], d[0]])
        length, wide = float(np.ptp(s)), float(np.sqrt(np.mean(w**2)) * 2.0)
        if length > o.lamp_max_m + 6.0 or wide > o.lamp_wide_m or wide > max(0.3, 0.3 * length):
            continue
        h = float(np.percentile(head[:, 2], 80))
        # What stands around and below: nothing but the post.
        near = cloud[plan.query_ball_point(c, 0.5 * length + 2.2)]
        ax = head[:, :2].mean(0)
        sn = (near[:, :2] - ax) @ d
        wn = (near[:, :2] - ax) @ np.array([-d[1], d[0]])
        body = near[:, 2] > float(head[:, 2].min()) - 0.4
        stray = body & (np.abs(wn) > 0.8) & (near[:, 2] > lo - 0.5)
        if stray.sum() > 0.25 * len(head) + 0.5:
            continue  # a crown's edge, not a free-standing arm
        above = near[:, 2] > float(head[:, 2].max()) + 0.6
        if above.sum() > 1 and wire_tree is None:
            continue
        below = (near[:, 2] > 2.6) & ~body & (np.abs(wn) < 2.0)
        post, seen = None, False
        if below.any():
            b = np.stack([sn[below], wn[below]], 1)
            mid = np.median(b, axis=0)
            tight = np.hypot(*(b - mid).T) < 0.5
            if tight.mean() < 0.75:
                continue  # leaves under it
            inside = s.min() - 0.8 <= mid[0] <= s.max() + 0.8 and abs(mid[1]) < 0.8
            if inside:
                post, seen = float(mid[0]), True
        used[idx[mem]] = True
        if length > (o.lamp_max_m if h > o.arm_low_m else o.arm_low_max_m):
            continue  # a signal arm or an overhead sign
        if not seen and len(head) < 3:
            continue
        double = False
        if post is None:
            # The post is the end farther from the road.
            if road_tree is None:
                continue
            e = ax + np.array([[s.min()], [s.max()]]) * d
            r = road_tree.query(e)[0]
            if length >= 4.6 and abs(r[0] - r[1]) < 0.35 * length:
                post, double = 0.5 * (float(s.min()) + float(s.max())), True
            else:
                post = float(s.min() if r[0] > r[1] else s.max())
        arms = (float(s.max()) - post, post - float(s.min()))
        if seen and min(arms) > 1.2 and max(arms) < 2.6 * min(arms):
            double = True
            post = post if abs(arms[0] - arms[1]) < 1.5 else 0.5 * (s.min() + s.max())
        t = d if arms[0] >= arms[1] else -d
        base = ax + d * post
        reach = max(arms)
        if reach < 0.4 and road_tree is not None:  # only a head: it looks at the road
            r = road_tree.data[road_tree.query(base)[1]] - base
            t = r / max(float(np.hypot(*r)), 1e-6)
        out.append(Lamp((float(base[0]), float(base[1])), (float(t[0]), float(t[1])), h,
                        round(reach, 2), double, int(len(head)), seen))  # fmt: skip
    return _apart(out), used


def _apart(lamps: list[Lamp], near_m: float = 4.0) -> list[Lamp]:
    """One lamp per post (an arm and its head can be two clusters)."""
    out: list[Lamp] = []
    for p in sorted(lamps, key=lambda p: (-p.post_seen, -p.points, p.xz)):
        if all(math.dist(p.xz, q.xz) >= near_m for q in out):
            out.append(p)
    return out


# ---------------------------------------------------------------------------------------------
# All together
# ---------------------------------------------------------------------------------------------


def find_objects(
    xz: np.ndarray,
    h: np.ndarray,
    roads: np.ndarray,
    o: ObjectOptions | None = None,
    *,
    reach_m: float = 40.0,
) -> StreetObjects:
    """Poles, wires and lamps among the unclassified points (`xz` (N, 2), `h` metres above the
    ground) within `reach_m` of the road centreline points `roads` (K, 2)."""
    o = o or ObjectOptions()
    if len(h) == 0 or len(roads) == 0:
        return StreetObjects()
    road_tree = cKDTree(roads)
    m = (h > 2.0) & (h < o.max_h)
    xz, h = np.asarray(xz, np.float64)[m], np.asarray(h, np.float64)[m]
    m = np.isfinite(road_tree.query(xz, distance_upper_bound=reach_m, workers=-1)[0])
    cloud = np.column_stack([xz[m], h[m]])
    high = cloud[cloud[:, 2] > o.min_h]
    if len(high) < 4:
        return StreetObjects()
    thin = high[_block_counts(high) <= o.max_near]
    on, dirs = _on_lines(thin, o)
    lp = thin[on]
    nc, lab = _chain(lp, dirs[on].astype(np.float64), o.line_reach)
    pc = _pieces(lp, lab, nc)
    poles: list[Pole] = []
    spans: list[tuple[int, int]] = []
    wire_parts: list[np.ndarray] = []
    lines = 0
    for run in _runs(pc, o):
        w = lp[np.isin(lab, run)]
        got, _, wire = _line_poles(w, thin, cloud, lines, o)
        wire_parts += [w, wire]
        if len(got) < 2:
            continue
        first = len(poles)
        poles += got
        spans += [
            (first + i, first + i + 1)
            for i in range(len(got) - 1)
            if math.dist(got[i].xz, got[i + 1].xz) <= o.max_span_m
        ]
        lines += 1
    poles, spans = _merge(poles, spans)
    # Any long straight piece is wire, too (service drops, spans across a road).
    if nc:
        long_ = pc["half"] >= 5.0
        wire_parts.append(lp[long_[lab]])
    wires = np.concatenate(wire_parts) if wire_parts else np.zeros((0, 3))
    wire_tree = cKDTree(wires) if len(wires) else None
    lamps, used = _lamps(thin, cloud, wire_tree, road_tree, o)
    objects = [wires, thin[used]]
    stands = [(p.xz, 1.0) for p in poles] + [(p.xz, 0.7) for p in lamps]
    if stands:  # and the posts themselves, with what hangs on them
        at = np.array([a for a, _ in stands])
        d, k = cKDTree(at).query(cloud[:, :2], distance_upper_bound=1.0, workers=-1)
        r = np.array([b for _, b in stands] + [0.0])
        objects.append(cloud[d <= r[k]])
    return StreetObjects(
        poles, spans, lamps, np.concatenate(objects),
        stats={"poles": len(poles), "lines": lines, "spans": len(spans), "lamps": len(lamps),
               "double_lamps": sum(p.double for p in lamps), "thin_points": len(thin)},
    )  # fmt: skip


def find_crowns(p: np.ndarray, *, min_h: float = 2.2, max_h: float = 32.0) -> Crowns:
    """Tree crowns in the points `p` (x, z, height above ground, > ~1.3 m), highest first
    within each connected clump: a crown takes the points around its top. Flat tops (vans,
    shelters), single posts and signs, and clumps wider than 40 m (woods) are left out."""
    if len(p) < 3:
        return Crowns()
    cell = 0.6
    ij = np.floor(p[:, :2] / cell).astype(np.int64) + _O
    u, inv = np.unique(ij[:, 0] * _B + ij[:, 1], return_inverse=True)
    grid = np.stack([u // _B, u % _B], 1).astype(np.float64)
    _, lab = _components(len(u), cKDTree(grid).query_pairs(1.5, output_type="ndarray"))
    lab = lab[inv]
    order = np.argsort(lab, kind="stable")
    cut = np.flatnonzero(np.diff(lab[order])) + 1
    out: list[tuple[float, ...]] = []
    for mem in np.split(order, cut):
        if len(mem) < 3:
            continue
        q = p[mem]
        if q[:, 2].max() < min_h or np.ptp(q[:, :2], axis=0).max() > 40.0:
            continue
        left = q[np.argsort(-q[:, 2], kind="stable")]
        while len(left) >= 3 and left[0, 2] >= min_h:
            top = left[0]
            d = np.hypot(*(left[:, :2] - top[:2]).T)
            take = d <= float(np.clip(0.26 * top[2] + 0.5, 1.1, 4.5))
            # Once more from the middle of what it took: the highest leaf is often off-centre.
            mid = np.median(left[take, :2], axis=0)
            take |= np.hypot(*(left[:, :2] - mid).T) <= float(np.clip(0.3 * top[2], 1.0, 4.5))
            # And the lower points round it: a tree's outer branches are not trees of their own.
            r = np.hypot(*(left[take, :2] - mid).T)
            wide = min(1.35 * float(np.percentile(r, 88)) + 0.8, 6.0)
            low = left[:, 2] < 0.85 * top[2]
            take |= low & (np.hypot(*(left[:, :2] - mid).T) <= wide)
            c = left[take]
            left = left[~take]
            if len(c) < 3 or top[2] > max_h:
                continue
            mid = c[:, :2].mean(0)
            r = np.hypot(*(c[:, :2] - mid).T)
            rad = float(np.percentile(r, 88)) + 0.25
            flat = float((c[:, 2] > top[2] - 0.3).mean())
            if top[2] < 2.8 and (len(c) < 6 or rad > 1.6):
                continue  # fences, play sets
            if len(c) >= 8 and flat > 0.6:
                continue
            if rad < max(0.5, 0.11 * top[2]) or np.ptp(c[:, 2]) < 0.5:
                continue
            out.append((*mid, float(top[2]), rad, float(np.percentile(c[:, 2], 8)), len(c)))
    if not out:
        return Crowns()
    a = np.array(out)
    a = a[np.lexsort((a[:, 1], a[:, 0]))]
    return Crowns(a[:, :2], a[:, 2], a[:, 3], a[:, 4], a[:, 5].astype(np.int64))


def objects_from_scene(
    scene, roads: np.ndarray, o: ObjectOptions | None = None, *, reach_m: float = 40.0,
    crown_reach_m: float = 34.0,
) -> StreetObjects | None:  # fmt: skip
    """`find_objects` and `find_crowns` for a `lidar_detail.LidarScene`; its vegetation tops
    are then taken again without the wires, poles and lamps. None without loose points."""
    from driftmaps.geometry.lidar_detail import _cell_ids, _reduce

    if not scene.loose or len(roads) == 0:
        return None
    xz = np.concatenate([a for a, _ in scene.loose]).astype(np.float64)
    y = np.concatenate([b for _, b in scene.loose]).astype(np.float64)
    dist = cKDTree(roads).query(xz, distance_upper_bound=reach_m, workers=-1)[0]
    m = np.isfinite(dist)
    xz, y, dist = xz[m], y[m], dist[m]
    h = y - scene.ground_at(xz)
    m = np.isfinite(h) & (h > 1.3)
    xz, y, h, dist = xz[m], y[m], h[m], dist[m]
    got = find_objects(xz, h, roads, o, reach_m=reach_m)
    rest = np.ones(len(h), bool)
    if len(got.thin):
        tops = np.isin(_cell_ids(xz), np.unique(_cell_ids(got.thin[:, :2])))
        idx = np.flatnonzero(tops)
        d = cKDTree(got.thin).query(np.column_stack([xz[idx], h[idx]]), workers=-1,
                                    distance_upper_bound=0.02)[0]  # fmt: skip
        rest[idx[np.isfinite(d)]] = False
        cells = np.unique(_cell_ids(xz[~rest]))
        keep = ~np.isin(scene.v_id, cells)
        back = rest & tops
        ids, top = _reduce(_cell_ids(xz[back]), y[back], "max")
        same = np.isin(ids, cells)
        ids = np.concatenate([scene.v_id[keep], ids[same]])
        vy = np.concatenate([scene.v_y[keep], top[same]])
        order = np.argsort(ids, kind="stable")
        scene.v_id, scene.v_y = ids[order], vy[order].astype(scene.v_y.dtype)
    near = rest & (dist < crown_reach_m)
    got.crowns = find_crowns(np.column_stack([xz[near], h[near]]))
    got.stats["crowns"] = len(got.crowns)
    return got


def _merge(
    poles: Sequence[Pole], spans: Sequence[tuple[int, int]], near_m: float = 3.5
) -> tuple[list[Pole], list[tuple[int, int]]]:
    """One pole where two lines share one (crossing lines, one line found in two parts)."""
    if len(poles) < 2:
        return list(poles), list(spans)
    pr = cKDTree(np.array([p.xz for p in poles])).query_pairs(near_m, output_type="ndarray")
    _, lab = _components(len(poles), pr.reshape(-1, 2))
    best: dict[int, int] = {}
    for i, k in enumerate(lab.tolist()):
        j = best.get(k)
        if j is None or (poles[i].column, poles[i].height) > (poles[j].column, poles[j].height):
            best[k] = i
    keep = sorted(best.values())
    new = {old: n for n, old in enumerate(keep)}
    to = [new[best[k]] for k in lab.tolist()]
    pairs = {(min(to[a], to[b]), max(to[a], to[b])) for a, b in spans if to[a] != to[b]}
    return [poles[i] for i in keep], sorted(pairs)
