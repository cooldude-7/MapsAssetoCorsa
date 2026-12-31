"""The driving surface as the game gets it: terrain through the road, steps, holes, and paint
that is covered, floating or on nothing."""

from __future__ import annotations

import re

import numpy as np
import shapely

from driftmaps.mapcheck import surf
from driftmaps.mapcheck.context import Ctx

TERRAIN = r"^1(GRASS|DIRT)_t|^far_"
SURFACE = r"^1ROAD_|^1KERB|^1GRAVEL|^1GRASS_(isl|blvd|bv)"
BESIDE = r"^1GRASS_(bv|blvd)|^1KERB_(?!isl)"
ISLAND, ISLAND_CURB_M = r"^1(ROAD|GRASS)_isl", 0.6
COVERED_M2, COVERED_WIDE_M = 3.0, 1.0  # a curb lies over the edge of the asphalt anyway
PAINT = r"^paint_|^marks_"
DRIVE = r"^1ROAD_(c|net|ap_net|apron|apron_c|dw)\d|^1GRAVEL_(c|net|dw)\d"


def kind_of(name: str) -> str:
    # 1ROAD_c013_old -> ROAD_c: the number is the chunk, the word the age of the asphalt.
    return re.sub(r"\d*(_(new|old|tar|a?\d+))*$", "", name.lstrip("1"))


def terrain(ctx: Ctx, tol: float = 0.05) -> dict[str, list[dict]]:
    """The terrain above a road, curb or island it should lie under."""
    st, sid, snames = ctx.pick(SURFACE)
    loc = ctx.locator(TERRAIN, up_only=False, cell=3.0)
    pts, tid = surf.samples(st)
    tz = loc.reduce(pts[:, [0, 2]], "max")
    depth = tz - pts[:, 1]
    bad = np.isfinite(depth) & (depth > tol)
    out = []
    if bad.any():
        xz = pts[bad][:, [0, 2]]
        lab = surf.clusters(xz, 3.0)
        dep = depth[bad]
        names = np.array(snames)[sid[tid[bad]]]
        for c in np.unique(lab):
            k = lab == c
            j = int(np.argmax(np.where(k, dep, -1)))
            h = ctx.where(xz[j])
            h.update(depth=round(float(dep[j]), 2), n=int(k.sum()), surface=str(names[j]))
            out.append(h)
    # bridge ends
    ends = []
    for p in ctx.sc.plans:
        ends += [p.s0 - ctx.geo.s_a, p.s1 - ctx.geo.s_a]
    for h in out:
        h["bridge_end"] = bool(ends and min(abs(h["s"] - e) for e in ends) < 40 and h["off"] < 25)
    sig = [h for h in out if h["depth"] >= 0.10]
    ctx.info["terrain"] = dict(clusters_any=len(out), bridge_end=sum(h["bridge_end"] for h in sig))
    return {"terrain_over_surface": sig}


def deck(ctx: Ctx) -> dict[str, list[dict]]:
    """Terrain above a bridge's road or in the room under its deck."""
    from driftmaps.geometry.bridges import (
        BridgeOptions,
        _across,
        _interp,
        _rows,
        deck_half_width,
    )

    if not ctx.sc.plans:
        return {}
    loc = ctx.locator(TERRAIN, up_only=False, cell=3.0)
    m = ctx.m
    out = []
    for plan in ctx.sc.plans:
        s = _rows(plan.s0 - 15, plan.s1 + 15, 0.5)
        s = s[(s >= m.s[0]) & (s <= m.s[-1])]
        half = _interp(m, deck_half_width(m, BridgeOptions()), s)
        pts = _across(m, s, half, 25)
        g = loc.reduce(pts.reshape(-1, 3)[:, [0, 2]], "max").reshape(pts.shape[:2])
        road = np.interp(s, m.s, m.centre[:, 1])
        lim = np.where(
            (s >= plan.face0) & (s <= plan.face1) & (not plan.solid),
            road - plan.thickness,
            road - 0.05,
        )
        over = g - lim[:, None]
        # Before the deck the ground beside the road lies as high as its sidewalk, as anywhere.
        before = (s < plan.face0) | (s > plan.face1)
        off = np.abs(pts[:, :, [0, 2]] - 0.5 * (pts[:, :1, [0, 2]] + pts[:, -1:, [0, 2]]))
        beside = np.linalg.norm(off, axis=2) > _interp(m, m.half_width, s)[:, None]
        over[before[:, None] & beside] = np.nan
        if not np.isfinite(over).any():  # no ground near it at all
            continue
        k = np.nanargmax(np.where(np.isfinite(over), over, -9).max(1))
        j = int(np.nanargmax(over[k]))
        h = ctx.where(pts[k, j, [0, 2]])
        h.update(
            depth=round(float(over[k, j]), 2),
            s_rel_deck=round(float(s[k] - plan.s0), 1),
            deck_len=round(plan.s1 - plan.s0, 1),
        )
        out.append(h)
    ctx.info["deck"] = dict(all=out)
    return {"terrain_in_bridge": [h for h in out if h["depth"] > 0.05]}


def _intersection_paint(ctx: Ctx) -> shapely.Geometry:
    """Where the network planned crosswalks, stop lines and turn arrows (10 cm around)."""
    from driftmaps.geometry import intersections as ix

    out = []
    for x in getattr(ctx.net, "intersections", ()) or ():
        for arm in x.arms:
            for t, w, lean in ((arm.crosswalk_t, arm.crosswalk_wide, arm.lean),
                               (arm.stop_t, 0.45, arm.stop_lean)):  # fmt: skip
                if t is None:
                    continue
                lat = [
                    float(
                        (lg.at(d)[0] + s * lg.half(d) * lg.at(d)[2] - arm.origin)
                        @ np.array([-arm.axis[1], arm.axis[0]])
                    )
                    for lg in arm.legs
                    for d in (min(t, lg.length),)
                    for s in (-1, 1)
                ]
                out.append(
                    ix._rect(
                        arm.origin, arm.axis, t - w / 2, t + w / 2, min(lat) - 1, max(lat) + 1,
                        lean,
                    ).buffer(0.1)
                )
    return shapely.union_all(out) if out else shapely.Polygon()


def paint(ctx: Ctx) -> dict[str, list[dict]]:
    """Painted triangles without asphalt right under them, under it, or on each other."""
    pt, pid_mesh, pnames = ctx.pick(PAINT, up_only=False)
    if not len(pt):
        return {}
    pnames = np.array(pnames)
    _, sid, snames = ctx.pick(SURFACE)
    snames = np.array(snames)
    loc = ctx.locator(SURFACE)
    c = pt.mean(1)
    P, T, Z = loc.hits(c[:, [0, 2]])
    py = c[P, 1]
    dz = py - Z
    n = len(c)
    below = np.full(n, np.inf)
    np.minimum.at(below, P[dz >= -0.002], dz[dz >= -0.002])
    # what is just below each paint point
    order = np.lexsort((np.where(dz >= -0.002, dz, np.inf), P))
    first = {}
    for k in order:
        if dz[k] >= -0.002 and P[k] not in first:
            first[P[k]] = T[k]
    covered = np.zeros(n, bool)
    cov_by = {}
    m = (dz < -0.003) & (dz > -0.6)
    covered[P[m]] = True
    for p_, t_ in zip(P[m], T[m], strict=False):
        cov_by.setdefault(p_, t_)
    off = ~np.isfinite(below) | (below > 0.3)
    floating = np.isfinite(below) & (below > 0.06) & (below <= 0.3)
    pk = np.array([kind_of(x) for x in pnames])[pid_mesh]
    sup = np.array(["" if i not in first else kind_of(snames[sid[first[i]]]) for i in range(n)])
    route_paint = np.char.endswith(np.char.rstrip(pk, "0123456789"), "_c")
    net_paint = np.char.endswith(pk, "_net")
    wrong_road = (route_paint & ~off & ~np.isin(sup, ["ROAD_c"])) | (
        net_paint & np.isin(sup, ["ROAD_c"])
    )
    # An intersection's crosswalks, stop lines and arrows belong on the route's asphalt too.
    # So does a turn lane's own line: that lane is cut out of the median, or of the route itself.
    lanes = [p.buffer(0.05) for p in getattr(ctx.net, "turn_paint", ()) or ()]
    mine = shapely.union_all([_intersection_paint(ctx), *lanes])
    if not mine.is_empty:
        wrong_road &= ~shapely.contains_xy(mine, c[:, 0], c[:, 2])
    area = 0.5 * np.linalg.norm(np.cross(pt[:, 1] - pt[:, 0], pt[:, 2] - pt[:, 0]), axis=1)
    res = {}
    for label, mask in (
        ("paint_off_pavement", off),
        ("paint_floating", floating),
        ("paint_covered", covered),
        ("paint_on_other_road", wrong_road),
    ):
        hits = []
        if mask.any():
            idx = np.flatnonzero(mask)
            lab = surf.clusters(c[idx][:, [0, 2]], 2.0)
            for q in np.unique(lab):
                ii = idx[lab == q]
                a = float(area[ii].sum())
                if a < 0.05:
                    continue
                h = ctx.where(c[ii[0], [0, 2]])
                h.update(
                    area=round(a, 2),
                    paint=str(pk[ii[0]]),
                    under=str(sup[ii[0]])
                    if label != "paint_covered"
                    else str(kind_of(snames[sid[cov_by[ii[0]]]])),
                )
                hits.append(h)
        res[label] = hits
    # paint on paint (z-fight): another paint triangle containing the centroid within 3 mm
    ploc = surf.Locator(pt, cell=2.0)
    P2, T2, Z2 = ploc.hits(c[:, [0, 2]])
    k = (T2 != P2) & (np.abs(Z2 - c[P2, 1]) < 0.003) & (pid_mesh[T2] != pid_mesh[P2])
    zf = np.zeros(n, bool)
    zf[P2[k]] = True
    hits = []
    if zf.any():
        idx = np.flatnonzero(zf)
        lab = surf.clusters(c[idx][:, [0, 2]], 2.0)
        for q in np.unique(lab):
            ii = idx[lab == q]
            a = float(area[ii].sum())
            if a < 0.05:
                continue
            h = ctx.where(c[ii[0], [0, 2]])
            h.update(area=round(a, 2), paint=str(pk[ii[0]]))
            hits.append(h)
    res["paint_zfight"] = hits
    return res


def covered(ctx: Ctx) -> dict[str, list[dict]]:
    """Grass or concrete of the section beside the streets that lies over the road itself."""
    top, sid, names = ctx.pick(BESIDE)
    road, _, _ = ctx.pick(DRIVE)
    if not len(top) or not len(road):
        return {}
    pts, tid = surf.samples(road, inset=0.4)
    keep = np.linalg.norm(np.cross(road[:, 1] - road[:, 0], road[:, 2] - road[:, 0]), axis=1)
    pts = pts[keep[tid] > 0.1]
    over = ctx.locator(BESIDE).reduce(pts[:, [0, 2]], "max") - pts[:, 1]
    xz = pts[np.isfinite(over) & (over > 0.0) & (over < 0.6)][:, [0, 2]]
    isl, _, _ = ctx.pick(ISLAND)
    if len(isl) and len(xz):  # an island's own curb round it is no strip over the road
        area = shapely.union_all(shapely.polygons(isl[:, :, [0, 2]])).buffer(ISLAND_CURB_M)
        shapely.prepare(area)
        xz = xz[~shapely.contains_xy(area, xz[:, 0], xz[:, 1])]
    hits = []
    for q in np.unique(lab := surf.clusters(xz, 3.0)):
        hull = shapely.convex_hull(shapely.multipoints(xz[lab == q]))
        if hull.area > COVERED_M2 and not hull.buffer(-COVERED_WIDE_M / 2).is_empty:
            hits.append({**ctx.where(xz[lab == q][0]), "area": round(hull.area, 1)})
    return {"road_covered": hits} if hits else {}


def _inside(area: shapely.Geometry, step: float) -> np.ndarray:
    """The points (P, 2) of a `step` lattice inside `area`. Rasterised: a town's box holds
    tens of millions of them, and most lie on no road."""
    from rasterio.features import rasterize
    from rasterio.transform import Affine

    if area.is_empty:
        return np.zeros((0, 2))
    x0, z0, x1, z1 = area.bounds
    shape = (len(np.arange(z0, z1, step)), len(np.arange(x0, x1, step)))
    grid = Affine(step, 0.0, x0 - step / 2, 0.0, step, z0 - step / 2)
    row, col = np.nonzero(rasterize([area], shape, transform=grid, dtype=np.uint8))
    return np.stack([x0 + step * col, z0 + step * row], 1)


def junctions(ctx: Ctx) -> dict[str, list[dict]]:
    """Drivable surfaces of different meshes overlapping at a step or z-fight, and holes."""
    st, sid, names = ctx.pick(DRIVE)
    if not len(st):
        return {}
    kinds = np.array([kind_of(x) for x in names])
    loc = ctx.locator(DRIVE)
    c = st.mean(1)
    P, T, Z = loc.hits(c[:, [0, 2]])
    k = (kinds[sid[P]] != kinds[sid[T]]) & (T != P)
    dz = Z[k] - c[P[k], 1]  # other surface minus this one
    # a step: the other surface pokes 3-40 cm above this one (seen as a lip / clip)
    res = {}
    for label, sel in (
        ("surface_step", (dz > 0.03) & (dz < 0.4)),
        ("surface_zfight", np.abs(dz) <= 0.004),
    ):
        idx = np.unique(P[k][sel])
        hits = []
        if len(idx):
            lab = surf.clusters(c[idx][:, [0, 2]], 2.5)
            area = 0.5 * np.linalg.norm(
                np.cross(st[idx, 1] - st[idx, 0], st[idx, 2] - st[idx, 0]), axis=1
            )
            for q in np.unique(lab):
                ii = lab == q
                a = float(area[ii].sum())
                if a < 0.5:
                    continue
                h = ctx.where(c[idx[ii][0], [0, 2]])
                h.update(area=round(a, 1), mesh=str(kinds[sid[idx[ii][0]]]))
                hits.append(h)
        res[label] = hits
    # holes: paved network area with no drivable surface
    net = ctx.net
    hits = []
    if net is not None and not net.paved.is_empty:
        p = _inside(net.paved.buffer(-0.4), 0.7)
        # A bank between two heights is ground too, however steep: only nothing at all is a hole.
        z = ctx.locator(SURFACE, min_up=0.0).reduce(p, "max")
        hole = ~np.isfinite(z)
        if hole.any():
            q = p[hole]
            lab = surf.clusters(q, 1.5)
            for u in np.unique(lab):
                ii = lab == u
                a = 0.49 * ii.sum()
                if a < 1.0:
                    continue
                h = ctx.where(q[ii][0])
                h.update(area=round(float(a), 1))
                hits.append(h)
    res["surface_hole"] = hits
    return res
