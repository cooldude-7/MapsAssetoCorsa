"""Automatic checks of the detailed models, used by the tests and by hand on real tracks.

`kit_problems` looks at one model on its own: broken numbers, normals that disagree with the
winding, faces lying in one plane on top of each other (z-fighting), and parts that touch
nothing. `house_problems` adds what needs the plan: every wall closed up to the roof around its
openings, the roof covering the whole outline, walls facing away from the house, and nothing
in front of a wall that the plan did not put there.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import shapely

from driftmaps.geometry.detail import houses as H
from driftmaps.geometry.detail.kit import HOUSE, PARTS, Kit

__all__ = ["holes", "house_problems", "inside_house", "kit_problems", "triangles"]


def triangles(kit: Kit) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(corners (N, 3, 3), normals (N, 3, 3), look (N,)) of a kit. The look is 0 for walls and
    roofs, 1 for tiles, and a number of its own for every flat colour."""
    p, n, m = [], [], []
    for k, mat in enumerate((HOUSE, PARTS)):
        if kit.idx[mat]:
            idx = np.asarray(kit.idx[mat]).reshape(-1, 3)
            p.append(np.asarray(kit.pos[mat], float)[idx])
            n.append(np.asarray(kit.nrm[mat], float)[idx])
            uv = np.asarray(kit.uv[mat], float)[idx]
            look = np.full(len(idx), k)
            one = np.ptp(uv, axis=1).max(axis=1) < 1e-9
            look[one] = 2 + np.round(uv[one, 0, 0] * 4096).astype(int) + 5000 * np.round(
                uv[one, 0, 1] * 4096).astype(int)  # fmt: skip
            m.append(look)
    if not p:
        return np.zeros((0, 3, 3)), np.zeros((0, 3, 3)), np.zeros(0, int)
    return np.concatenate(p), np.concatenate(n), np.concatenate(m)


def kit_problems(kit: Kit, overlap_m2: float = 0.002, touch_m: float = 0.04) -> list[str]:
    """What is wrong with a model, as short texts (empty: nothing found)."""
    out: list[str] = []
    p, n, look = triangles(kit)
    if not len(p):
        return ["no faces"]
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(n))):
        return ["numbers that are not finite"]
    if np.abs(np.linalg.norm(n, axis=2) - 1.0).max() > 1e-3:
        out.append("normals that are not unit length")
    g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = 0.5 * np.linalg.norm(g, axis=1)
    big = area > 1e-6
    gn = g[big] / (2 * area[big])[:, None]
    dots = np.einsum("ij,ikj->ik", gn, n[big])
    if dots.min() < 0.2:
        out.append(f"{int((dots.min(axis=1) < 0.2).sum())} faces wound against their normals")
    out += _overlaps(p[big], gn, look[big], overlap_m2)
    loose = _loose(p, touch_m)
    if loose:
        out.append(f"{loose} parts touching nothing")
    return out


def _overlaps(p: np.ndarray, n: np.ndarray, look: np.ndarray, limit: float) -> list[str]:
    """Faces with the same plane and direction that cover each other (in one flat colour that
    cannot be seen, so it does not count)."""
    d = np.einsum("ij,ij->i", n, p[:, 0])
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, key in enumerate(np.round(np.column_stack([n * 200, d * 400])).astype(int).tolist()):
        groups[tuple(key)].append(i)
    total = 0.0
    where = None
    for ids in groups.values():
        if len(ids) < 2:
            continue
        nn = n[ids[0]]
        a = np.cross(nn, [0.0, 1.0, 0.0] if abs(nn[1]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(nn, a)
        polys = shapely.polygons(np.stack([p[ids] @ a, p[ids] @ b], axis=2))
        polys = shapely.make_valid(polys)
        each = 0.0
        for v in np.unique(look[ids]):
            same = polys[look[ids] == v]
            each += float(shapely.area(same).sum() if v < 2 else shapely.union_all(
                same, grid_size=1e-5).area)  # fmt: skip
        both = float(shapely.union_all(polys, grid_size=1e-5).area)
        if each - both > limit:
            total += each - both
            where = np.round(p[ids].mean(axis=(0, 1)), 2).tolist()
    return [f"{total:.3f} m2 of faces on top of each other, near {where}"] if total else []


def _loose(p: np.ndarray, touch: float) -> int:
    """Connected parts whose bounding box stays clear of the rest of the model."""
    key = np.round(p.reshape(-1, 3) / 0.002).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = int(inv.max()) + 1
    e = np.concatenate([inv[:, [0, 1]], inv[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (m, m)), False)
    part = lab[inv[:, 0]]
    ids = np.unique(part)
    lo = np.array([p[part == i].min(axis=(0, 1)) for i in ids]) - touch / 2
    hi = np.array([p[part == i].max(axis=(0, 1)) for i in ids]) + touch / 2
    k = len(ids)
    touching = np.all((lo[:, None] <= hi[None]) & (lo[None] <= hi[:, None]), axis=2)
    count, group = connected_components(coo_matrix(touching), False)
    if count <= 1:
        return 0
    size = np.bincount(group, minlength=count)
    return int(k - size.max())


def holes(kit: Kit, within, rays: int = 1500, seed: int = 0) -> list[list[float]]:
    """Places where a look from outside meets the back of a face first and goes on into the
    model: `within(x, y, z)` says whether a point is inside its walls and under its roof (the
    open backs of gutters and trims do not matter). Rays start around the model, from 1.5 m
    above its base up to well above it, and aim at points on its faces."""
    p, _, _ = triangles(kit)
    rng = np.random.default_rng(seed)
    lo, hi = p.min(axis=(0, 1)), p.max(axis=(0, 1))
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    n = np.cross(e1, e2)
    size = 0.5 * np.linalg.norm(n, axis=1)
    pick = rng.choice(len(p), rays, p=np.sqrt(size) / np.sqrt(size).sum())
    w = rng.dirichlet((1.0, 1.0, 1.0), rays)
    aim = np.einsum("ij,ijk->ik", w, p[pick])
    ang = rng.uniform(0, 2 * math.pi, rays)
    far = 0.5 * float(np.hypot(hi[0] - lo[0], hi[2] - lo[2])) + rng.uniform(3.0, 25.0, rays)
    mid = 0.5 * (lo + hi)
    eye = np.stack([mid[0] + far * np.cos(ang), rng.uniform(lo[1] + 1.5, hi[1] + 6.0, rays),
                    mid[2] + far * np.sin(ang)], axis=1)  # fmt: skip
    bad = []
    for o, d in zip(eye, aim - eye, strict=True):
        h = np.cross(d, e2)
        det = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - p[:, 0]
        u = inv * np.einsum("ij,ij->i", s, h)
        q = np.cross(s, e1)
        v = inv * (q @ d)
        t = inv * np.einsum("ij,ij->i", e2, q)
        hit = ok & (u > 1e-6) & (v > 1e-6) & (u + v < 1 - 1e-6) & (t > 1e-6)
        if hit.any():
            k = int(np.argmin(np.where(hit, t, np.inf)))
            deeper = o + (t[k] + 0.1 / np.linalg.norm(d)) * d
            if n[k] @ d > 0 and within(*deeper):
                bad.append(np.round(o + t[k] * d, 2).tolist())
    return bad


def inside_house(plan: H.HousePlan):
    """Is a point (house frame) inside the walls and under the roof?"""
    inner = plan.outline.polygon.buffer(-0.02)
    shapely.prepare(inner)

    def within(x: float, y: float, z: float) -> bool:
        return bool(plan.base < y < plan.roof.height(x, z) - 0.1
                    and inner.contains(shapely.Point(x, z)))  # fmt: skip

    return within


def house_problems(plan: H.HousePlan, kits: H.HouseKits | None = None) -> list[str]:
    """`kit_problems` of both levels of detail and the checks against the plan."""
    kits = kits or H.build_house(plan)
    out: list[str] = []
    outline = plan.outline.polygon
    for lod in (0, 1):
        kit = kits.level(lod)
        out += [f"level {lod}: {t}" for t in kit_problems(kit)]
        p, n, m = triangles(kit)
        g = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        area = 0.5 * np.linalg.norm(g, axis=1)
        flat = shapely.polygons(p[:, :, [0, 2]])
        up = (n[:, 0, 1] > 0.3) & (p[:, :, 1].min(axis=1) > plan.eave - 1.2) & (area > 1e-6)
        roof = shapely.union_all(shapely.make_valid(flat[up]), grid_size=1e-4)
        hole = outline.buffer(-0.02).difference(roof.buffer(0.01)).area
        if hole > 0.02:
            out.append(f"level {lod}: {hole:.2f} m2 of the house without a roof")
        # Walls: the area on each outline wall against its length times its height.
        for e in plan.edges:
            if e.length < 0.05:
                continue
            nx, nz = e.frame.out
            c = nx * e.a[0] + nz * e.a[1]
            mid = p.mean(axis=1)
            r = e.frame.right
            along = (mid[:, 0] - e.a[0]) * r[0] + (mid[:, 2] - e.a[1]) * r[1]
            on = ((n[:, 0, 0] * nx + n[:, 0, 2] * nz) > 0.999) & (along > 0) & (along < e.length)
            on &= np.abs(p[:, :, 0] * nx + p[:, :, 2] * nz - c).max(axis=1) < 1e-3
            have = float(area[on].sum())
            drop = 0.5 * plan.roof.thick
            want = sum((t1 - t0) * e.length * (0.5 * (y0 + y1) - drop - plan.base)
                       for t0, y0, t1, y1 in plan.roof.profile(e.a, e.b))  # fmt: skip
            if lod == 0 and e.recessed:
                want -= sum((o.x1 - o.x0) * (o.y1 - o.y0) for o in e.openings)
                for o in e.openings:
                    if o.kind == "arch":  # the wall comes back around the curve
                        under = [*H.arch_points(o), (o.x1, o.y0), (o.x0, o.y0)]
                        want += (o.x1 - o.x0) * (o.y1 - o.y0) - shapely.Polygon(under).area
            if abs(have - want) > 0.03 + 0.003 * want:
                out.append(f"level {lod}: a wall of {want:.1f} m2 has {have:.1f} m2")
            back = ((n[:, 0, 0] * nx + n[:, 0, 2] * nz) < -0.999) & (along > 0) & (along < e.length)
            back &= np.abs(p[:, :, 0] * nx + p[:, :, 2] * nz - c).max(axis=1) < 1e-3
            back &= m == 0
            if float(area[back].sum()) > 0.05:
                out.append(f"level {lod}: a wall facing into the house")
    for e in plan.edges:
        for i, o in enumerate(e.openings):
            if o.x0 < -1e-6 or o.x1 > e.length + 1e-6 or o.y1 > plan.eave + 1e-6 or o.y0 >= o.y1:
                out.append(f"a {o.kind} outside its wall")
            for q in e.openings[:i]:
                if min(o.x1, q.x1) - max(o.x0, q.x0) > 1e-6 and min(o.y1, q.y1) - max(
                        o.y0, q.y0) > 1e-6:  # fmt: skip
                    out.append(f"a {o.kind} over a {q.kind}")
    seen = holes(kits.level(0), inside_house(plan))
    if len(seen) > 2:
        out.append(f"{len(seen)} looks through holes, as at {seen[0]}")
    if not math.isfinite(plan.eave):
        out.append("no eave")
    return out
