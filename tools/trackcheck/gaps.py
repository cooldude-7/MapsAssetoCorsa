"""See-through gaps in the ground near the route: where the sky shows between road, curb,
boulevard, sidewalk, driveway and terrain.

Two kinds, measured on the KN5's triangles as the game draws them (front faces only):

- `hole`: a spot no upward-facing ground triangle covers, seen from above;
- `crack`: an open edge whose neighbour lies more than `STEP_M` lower, with no face closing the
  step and no ground carrying on under the edge: seen at a flat angle from the low side, the
  background shows through."""

from __future__ import annotations

import collections

import numpy as np
import shapely

from driftmaps.mapcheck import surf

GROUND = r"^seam_|^1ROAD_|^1KERB|^1GRAVEL|^1GRASS|^1DIRT|^far_|^1ICE|^1SAND"
REACH_M = 22.0  # from the route's centre line
WINDOW_M = 40.0
JOIN_M = 0.002  # surfaces this close touch
MIN_HOLE_M2 = 0.002
MIN_WIDTH_M = 0.006
STEP_M = 0.02
OUT_M = 0.006  # where the neighbour of an edge is looked for


def _kind(name: str) -> str:
    return name.lstrip("1").rstrip("0123456789")


def _faces(tris, names):
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    return n[:, 1] / ln, ln


def _open_edges(t):
    """(E, 2, 3) edges used by one triangle only, and the triangle of each."""
    key = np.round(t.reshape(-1, 3) * 1000.0).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    e = np.concatenate([vid[:, [0, 1]], vid[:, [1, 2]], vid[:, [2, 0]]])
    tid = np.tile(np.arange(len(t)), 3)
    corner = np.repeat(np.arange(3), len(t))
    s = np.sort(e, axis=1)
    _, inv, cnt = np.unique(s, axis=0, return_inverse=True, return_counts=True)
    one = cnt[inv.reshape(-1)] == 1
    tid, corner = tid[one], corner[one]
    return np.stack([t[tid, corner], t[tid, (corner + 1) % 3]], 1), tid


def gaps(ctx):
    all_t, mesh, names = surf.pick(ctx.tris, GROUND, up_only=False)
    names = np.array([_kind(n) for n in names])
    ny, area2 = _faces(all_t, names)
    m = ctx.m
    line = shapely.LineString(m.centre[:, [0, 2]])
    lo = all_t[:, :, [0, 2]].min(1)
    hi = all_t[:, :, [0, 2]].max(1)
    pad = REACH_M + 3.0
    bb = np.array(line.bounds)
    near = np.all(hi > bb[:2] - pad, 1) & np.all(lo < bb[2:] + pad, 1) & (area2 > 1e-9)
    all_t, mesh, ny, lo, hi = all_t[near], mesh[near], ny[near], lo[near], hi[near]
    up = ny > 0.02
    corridor = line.buffer(REACH_M)
    if ctx.net is not None:  # a bridge deck's sides and the ground below are open by design
        flag = np.asarray(m.bridge, bool)
        if flag.any():
            corridor = corridor.difference(
                shapely.MultiPoint(m.centre[flag][:, [0, 2]]).buffer(REACH_M + 8.0, quad_segs=4)
            )
    shapely.prepare(corridor)
    holes, seen = [], set()
    kinds: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    x0, z0, x1, z1 = corridor.bounds
    for gx in np.arange(x0, x1, WINDOW_M):
        for gz in np.arange(z0, z1, WINDOW_M):
            box = shapely.box(gx, gz, gx + WINDOW_M, gz + WINDOW_M)
            if not corridor.intersects(box):
                continue
            zone = corridor.intersection(box)
            sel = up & np.all(hi > (gx - 1, gz - 1), 1)
            sel &= np.all(lo < (gx + WINDOW_M + 1, gz + WINDOW_M + 1), 1)
            polys = shapely.polygons(all_t[sel][:, :, [0, 2]])
            cover = shapely.union_all(shapely.buffer(polys, JOIN_M, quad_segs=1))
            for g in shapely.get_parts(zone.difference(cover)):
                if g.area < MIN_HOLE_M2 or g.buffer(-MIN_WIDTH_M / 2).is_empty:
                    continue
                p = np.array(g.representative_point().coords[0])
                key = tuple(np.round(p, 1))
                if key not in seen:
                    seen.add(key)
                    holes.append((g.area, p, g))
    loc = surf.Locator(all_t[up], cell=2.0)
    up_mesh = mesh[up]
    out_holes = []
    for a, p, g in holes:
        c = np.array(shapely.segmentize(g.buffer(JOIN_M + 0.004), 0.1).exterior.coords)
        P, T, _ = loc.hits(c)
        by = collections.Counter(names[up_mesh[T]].tolist())
        h = ctx.where(p)
        h.update(area=round(float(a), 4), beside=sorted(k for k, _ in by.most_common(3)))
        out_holes.append(h)
        kinds["hole"][" + ".join(h["beside"])] += 1

    # Cracks: open edges of the upward faces near the route.
    t = all_t[up]
    mid_d = shapely.dwithin(line, shapely.points(t.mean(1)[:, [0, 2]]), REACH_M)
    ids = np.flatnonzero(mid_d)
    e, tid = _open_edges(t[ids])
    tid = ids[tid]
    mid = e.mean(1)
    d = (e[:, 1] - e[:, 0])[:, [0, 2]]
    ln = np.linalg.norm(d, axis=1)
    keep = ln > 0.02
    e, tid, mid, d, ln = e[keep], tid[keep], mid[keep], d[keep], ln[keep]
    n = np.stack([d[:, 1], -d[:, 0]], 1) / ln[:, None]
    inward = t[tid].mean(1)[:, [0, 2]] - mid[:, [0, 2]]
    n *= -np.sign((n * inward).sum(1))[:, None]
    q = mid[:, [0, 2]] + n * OUT_M
    inside = shapely.contains_xy(corridor, q[:, 0], q[:, 1])
    P, _, Z = loc.hits(q)
    gap = np.full(len(q), np.inf)
    dz = mid[P, 1] - Z
    np.minimum.at(gap, P, np.where(dz > -STEP_M, np.abs(dz), 0.0))
    # Ground that carries on below the edge (a driveway lying on the terrain) closes the view.
    under = np.zeros(len(q), bool)
    P, _, Z = loc.hits(mid[:, [0, 2]] - n * 0.03)
    dz = mid[P, 1] - Z
    under[P[(dz > 0.012) & (dz < 1.5)]] = True
    # Steep faces close a step: any non-up face passing within 2 cm of the edge's middle.
    steep = all_t[(ny <= 0.3) & (ny > -0.9)]
    steep = np.concatenate([steep, surf.pick(ctx.tris, r"^step_", up_only=False)[0]])
    open_ = np.isfinite(gap) & (gap > STEP_M) & (gap < 1.5) & inside & ~under
    cand = np.flatnonzero(open_)
    if len(steep) and len(cand):
        seg = shapely.linestrings(steep[:, :, [0, 2]][:, [0, 1, 2, 0]])
        tree = shapely.STRtree(seg)
        hit, _ = tree.query(
            shapely.points(mid[cand][:, [0, 2]]), predicate="dwithin", distance=0.02
        )
        closed = np.zeros(len(cand), bool)
        closed[np.unique(hit)] = True
        cand = cand[~closed]
    out_cracks = []
    if len(cand):
        lab = surf.clusters(mid[cand][:, [0, 2]], 1.0)
        for c in np.unique(lab):
            ii = cand[lab == c]
            h = ctx.where(mid[ii[0], [0, 2]])
            h.update(length=round(float(ln[ii].sum()), 2), step=round(float(gap[ii].max()), 3),
                     mesh=str(names[up_mesh[tid[ii[0]]]]))  # fmt: skip
            out_cracks.append(h)
            kinds["crack"][h["mesh"]] += 1
    res = dict(
        hole=dict(count=len(out_holes), area=round(sum(h["area"] for h in out_holes), 3),
                  top=sorted(out_holes, key=lambda h: -h["area"])[:200]),
        crack=dict(count=len(out_cracks), length=round(sum(h["length"] for h in out_cracks), 1),
                   top=sorted(out_cracks, key=lambda h: -h["length"] * h["step"])[:200]),
    )  # fmt: skip
    groups = {f"{a} {k}": n for a, c in kinds.items() for k, n in c.most_common(12)}
    return dict(name="gaps", count=len(out_holes) + len(out_cracks), groups=groups, **res)
