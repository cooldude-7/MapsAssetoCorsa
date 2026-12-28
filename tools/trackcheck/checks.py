"""Detectors over a built track: its KN5 and the geometry `capture.run` kept."""

from __future__ import annotations

import capture
import numpy as np
import shapely
import surf

TERRAIN = r"^1(GRASS|DIRT)_t|^far_"
SURFACE = r"^1ROAD_|^1KERB|^1GRAVEL|^1GRASS_(isl|blvd|bv)"
PAINT = r"^paint_|^marks_"


class Ctx:
    def __init__(self, out, tid):
        self.out, self.tid = out, tid
        self.cap = capture.load(f"{out}/{tid}_cap.pkl")
        self.geo = self.cap["geo"]
        self.sc = self.cap["sc"]
        self.net = self.sc.network
        self.m = self.geo.model
        self._tris = None
        from scipy.spatial import cKDTree

        self.ctree = cKDTree(self.m.centre[:, [0, 2]])

    @property
    def tris(self):
        if self._tris is None:
            self._tris = surf.kn5_tris(f"{self.out}/{self.tid}/{self.tid}.kn5")
        return self._tris

    def where(self, xz):
        xz = np.asarray(xz, float)
        d, i = self.ctree.query(xz)
        lon, lat = self.geo.projection.to_lonlat(xz[0], -xz[1])
        return dict(
            s=round(float(self.m.s[i] - self.geo.s_a), 1),
            off=round(float(d), 1),
            ll=f"{float(lat):.6f},{float(lon):.6f}",
            xz=[round(float(xz[0]), 1), round(float(xz[1]), 1)],
        )


def report(name, hits, top=8, key="depth"):
    hits = sorted(hits, key=lambda h: -abs(h.get(key, 0)))
    return dict(name=name, count=len(hits), top=hits[:top])


# ------------------------------------------------------------------ terrain through surfaces
def terrain(ctx, tol=0.05):
    tt, _, _ = surf.pick(ctx.tris, TERRAIN, up_only=False)
    st, sid, snames = surf.pick(ctx.tris, SURFACE, up_only=True)
    loc = surf.Locator(tt, cell=3.0)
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
    return dict(
        name="terrain_over_surface",
        count=len(sig),
        clusters_any=len(out),
        bridge_end=sum(h["bridge_end"] for h in sig),
        top=sorted(sig, key=lambda h: -h["depth"])[:10],
    )


def deck(ctx):
    """Terrain above the deck underside / road at bridges (pickled plans)."""
    from driftmaps.geometry.bridges import (
        BridgeOptions,
        _across,
        _interp,
        _rows,
        deck_half_width,
    )

    tt, _, _ = surf.pick(ctx.tris, TERRAIN, up_only=False)
    loc = surf.Locator(tt, cell=3.0)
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
        k = np.nanargmax(np.where(np.isfinite(over), over, -9).max(1))
        j = int(np.nanargmax(over[k]))
        h = ctx.where(pts[k, j, [0, 2]])
        h.update(
            depth=round(float(over[k, j]), 2),
            s_rel_deck=round(float(s[k] - plan.s0), 1),
            deck_len=round(plan.s1 - plan.s0, 1),
        )
        # also over the plain road beyond the ends: terrain above road surface?
        out.append(h)
    return dict(name="deck", count=sum(1 for h in out if h["depth"] > 0.05), top=out)


DETECTORS = {"terrain": terrain, "deck": deck}


DRIVE = r"^1ROAD_(c|net|ap_net|apron|apron_c|dw)\d|^1GRAVEL_(c|net|dw)\d"


def _road_locator(ctx, pattern=SURFACE):
    st, sid, names = surf.pick(ctx.tris, pattern, up_only=True)
    return surf.Locator(st, cell=2.0), sid, np.array(names)


def _kind(name):
    import re

    # 1ROAD_c013_old -> ROAD_c: the number is the chunk, the word the age of the asphalt.
    return re.sub(r"\d*(_(new|old|tar|a?\d+))*$", "", name.lstrip("1"))


# ------------------------------------------------------------------ paint
def _intersection_paint(ctx):
    """Where the network planned crosswalks, stop lines and turn arrows (10 cm around)."""
    from driftmaps.geometry import intersections as ix

    out = []
    for x in getattr(ctx.net, "intersections", ()) or ():
        for arm in x.arms:
            for t, w in ((arm.crosswalk_t, ix.CROSSWALK_LEN_M), (arm.stop_t, 0.45)):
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
                        arm.origin, arm.axis, t - w / 2, t + w / 2, min(lat) - 1, max(lat) + 1
                    ).buffer(0.1)
                )
    return shapely.union_all(out) if out else shapely.Polygon()


def paint(ctx):
    pt, pid_mesh, pnames = surf.pick(ctx.tris, PAINT, up_only=False)
    pnames = np.array(pnames)
    loc, sid, snames = _road_locator(ctx)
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
    pk = np.array([_kind(x) for x in pnames])[pid_mesh]
    sup = np.array(["" if i not in first else _kind(snames[sid[first[i]]]) for i in range(n)])
    route_paint = np.char.endswith(np.char.rstrip(pk, "0123456789"), "_c")
    net_paint = np.char.endswith(pk, "_net")
    wrong_road = (route_paint & ~off & ~np.isin(sup, ["ROAD_c"])) | (
        net_paint & np.isin(sup, ["ROAD_c"])
    )
    # An intersection's crosswalks, stop lines and arrows belong on the route's asphalt too.
    mine = _intersection_paint(ctx)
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
                    else str(_kind(snames[sid[cov_by[ii[0]]]])),
                )
                hits.append(h)
        res[label] = dict(
            count=len(hits),
            area=round(sum(h["area"] for h in hits), 1),
            top=sorted(hits, key=lambda h: -h["area"])[:8],
        )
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
    res["paint_zfight"] = dict(
        count=len(hits),
        area=round(sum(h["area"] for h in hits), 1),
        top=sorted(hits, key=lambda h: -h["area"])[:8],
    )
    return dict(name="paint", count=sum(v["count"] for v in res.values()), **res)


# ------------------------------------------------------------------ lane / line offset jumps
def lines(ctx):
    geo, m = ctx.geo, ctx.m
    hits = []
    for ln in geo.paint or []:
        off = np.asarray(ln.offset)
        keep = np.asarray(ln.keep)
        ds = np.diff(m.s)
        jump = np.abs(np.diff(off))
        # painted segment whose lateral slope exceeds 1:4 (a jog, not a taper)
        bad = keep & (jump > 0.25) & (jump > 0.25 * ds)
        for i in np.flatnonzero(bad):
            h = ctx.where(m.centre[i, [0, 2]])
            h.update(role=ln.role, colour=ln.colour, jump=round(float(jump[i]), 2))
            hits.append(h)
    # merge per 10 m
    hits.sort(key=lambda h: h["s"])
    merged = []
    for h in hits:
        if merged and h["s"] - merged[-1]["s"] < 10:
            merged[-1]["jump"] = max(merged[-1]["jump"], h["jump"])
            continue
        merged.append(h)
    return dict(
        name="line_jumps", count=len(merged), top=sorted(merged, key=lambda h: -h["jump"])[:10]
    )


# ------------------------------------------------------------------ junction surfaces
def junctions(ctx):
    """Drivable surfaces of different meshes overlapping at a step or z-fight, and holes."""
    st, sid, names = surf.pick(ctx.tris, DRIVE, up_only=True)
    names = np.array(names)
    kinds = np.array([_kind(x) for x in names])
    loc = surf.Locator(st, cell=2.0)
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
        res[label] = dict(
            count=len(hits),
            area=round(sum(h["area"] for h in hits), 1),
            top=sorted(hits, key=lambda h: -h["area"])[:8],
        )
    # holes: paved network area with no drivable surface
    net = ctx.net
    hits = []
    if net is not None and not net.paved.is_empty:
        g = net.paved.buffer(-0.4)
        x0, z0, x1, z1 = g.bounds
        xs, zs = np.meshgrid(np.arange(x0, x1, 0.7), np.arange(z0, z1, 0.7))
        p = np.stack([xs.ravel(), zs.ravel()], 1)
        inside = shapely.contains_xy(g, p[:, 0], p[:, 1])
        p = p[inside]
        allsurf, _, _ = surf.pick(ctx.tris, SURFACE, up_only=True)
        z = surf.Locator(allsurf, cell=2.0).reduce(p, "max")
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
    res["surface_hole"] = dict(
        count=len(hits),
        area=round(sum(h["area"] for h in hits), 1),
        top=sorted(hits, key=lambda h: -h["area"])[:8],
    )
    return dict(name="junctions", count=sum(v["count"] for v in res.values()), **res)


DETECTORS.update(paint=paint, lines=lines, junctions=junctions)


# ------------------------------------------------------------------ medians
def _aerial(ctx):
    from pathlib import Path

    from driftmaps.geo.aerial import AerialSource
    from driftmaps.geometry.aerial_ground import AerialGround

    src = AerialSource(Path("/home/user/MapsAssetoCorsa/.cache"), offline=True)
    return AerialGround(src, ctx.geo.projection)


def _photo_classes(ag, poly, step=0.5):
    from driftmaps.geometry.aerial_ground import classify

    g = poly.buffer(-0.5)
    if g.is_empty:
        g = poly
    x0, z0, x1, z1 = g.bounds
    xs, zs = np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step))
    p = np.stack([xs.ravel(), zs.ravel()], 1)
    p = p[shapely.contains_xy(g, p[:, 0], p[:, 1])]
    if not len(p):
        return None
    v = ag.sample_at(p, 0.3)
    ok = np.all(np.isfinite(v), 1)
    if not ok.any():
        return None
    v = np.clip(v[ok], 0, 255).astype(np.uint8)
    cls = classify(v)
    lum = (v[:, :3].astype(float) / 255) @ np.array([0.3, 0.59, 0.11])
    pave = cls == 0
    return dict(
        veg=round(float(np.mean(cls == 1)), 2),
        asphalt=round(float(np.mean(pave & (lum < 0.42))), 2),
        light=round(float(np.mean(pave & (lum >= 0.42))), 2),
    )


def medians(ctx):
    from driftmaps.geometry import divided

    net = ctx.net
    if net is None:
        return dict(name="medians", count=0, top=[])
    ag = _aerial(ctx)
    st, sid, names = surf.pick(ctx.tris, DRIVE, up_only=True)
    loc = surf.Locator(st, cell=2.0)
    out = []
    for poly in net.medians:
        w = divided.median_width(poly)
        kind = divided.median_kind(poly)
        hull = shapely.get_coordinates(poly.convex_hull)
        L = (
            float(np.max(np.linalg.norm(hull[:, None] - hull[None], axis=2)))
            if len(hull) > 2
            else 0
        )
        # drivable surface inside the median (median over a road, junction or driveway)
        g = poly.buffer(-0.3)
        x0, z0, x1, z1 = poly.bounds
        xs, zs = np.meshgrid(np.arange(x0, x1, 0.5), np.arange(z0, z1, 0.5))
        p = np.stack([xs.ravel(), zs.ravel()], 1)
        p = p[shapely.contains_xy(g, p[:, 0], p[:, 1])] if not g.is_empty else p[:0]
        on_road = 0.0
        if len(p):
            z = loc.reduce(p, "max")
            on_road = float(np.mean(np.isfinite(z)))
        ph = _photo_classes(ag, poly)
        h = ctx.where(np.array(poly.representative_point().coords[0]))
        h.update(
            kind=kind,
            width=round(w, 1),
            length=round(L, 1),
            area=round(poly.area, 1),
            on_road=round(on_road, 2),
            photo=ph,
        )
        # suspicious: built raised but the photo shows asphalt inside
        h["suspect"] = (
            bool(kind != "grass" and ph is not None and ph["asphalt"] > 0.5) or on_road > 0.05
        )
        out.append(h)
    sus = [h for h in out if h["suspect"]]
    return dict(
        name="medians",
        count=len(sus),
        total=len(out),
        raised=sum(h["kind"] != "grass" for h in out),
        top=sorted(sus, key=lambda h: -h["area"])[:40],
        all=sorted(out, key=lambda h: h["s"]),
    )


DETECTORS.update(medians=medians)


# ------------------------------------------------------------------ signs
FACE_TRAFFIC = (
    "sign:stop",
    "sign:yield",
    "sign:speed_limit",
    "sign:turn",
    "sign:curve",
    "sign:reverse",
    "sign:winding",
    "sign:advisory",
    "sign:lane",
    "sign:no_exit",
    "sign:stop_ahead",
    "sign:roundabout_ahead",
)


def _roads(ctx):
    """[(name, xz (K,2), oneway, side index or -1, half width (K,))]"""
    m, geo = ctx.m, ctx.geo
    ow = np.asarray(geo.oneway if geo.oneway is not None else np.zeros(len(m)))
    out = []
    wid = np.asarray(geo.way_id)
    cut = np.flatnonzero(np.diff(wid) != 0) + 1
    for a, b in zip(np.concatenate([[0], cut]), np.concatenate([cut, [len(wid)]]), strict=False):
        b = min(b + 1, len(wid))
        if b - a < 2:
            continue
        tags = geo.route.ways.get(int(wid[a]), {}) or {}
        out.append(
            (
                str(tags.get("name", "")),
                m.centre[a:b, [0, 2]],
                ow[a:b],
                -1,
                np.asarray(m.half_width[a:b]),
                str(tags.get("highway", "")),
            )
        )
    for sr in ctx.net.side_roads if ctx.net else []:
        out.append(
            (
                str(sr.tags.get("name", "")),
                sr.xz,
                np.full(len(sr.xz), int(sr.oneway)),
                sr.index,
                np.asarray(sr.model.half_width),
                str(sr.tags.get("highway", "")),
            )
        )
    return out


def _foot(xz, p):
    a, b = xz[:-1], xz[1:]
    seg = b - a
    ll = np.maximum((seg * seg).sum(1), 1e-12)
    t = np.clip(((p - a) * seg).sum(1) / ll, 0, 1)
    f = a + t[:, None] * seg
    d = np.linalg.norm(p - f, axis=1)
    i = int(np.argmin(d))
    return float(d[i]), i, seg[i] / np.sqrt(ll[i]), f[i]


def signs(ctx):
    items = [it for it in ctx.sc.furniture.items if it.kind.startswith("sign:")]
    roads = _roads(ctx)
    drive, dsid, dnames = _road_locator(ctx, DRIVE)
    allsurf, _, _ = surf.pick(ctx.tris, SURFACE + "|" + TERRAIN, up_only=True)
    top = surf.Locator(allsurf, cell=3.0)
    xz = np.array([[it.position[0], it.position[2]] for it in items]).reshape(-1, 2)
    y = np.array([it.position[1] for it in items])
    res = {
        k: []
        for k in (
            "on_pavement",
            "too_near",
            "float_or_buried",
            "faces_away",
            "oneway_not_oneway",
            "oneway_short_split",
            "keep_right_off_median",
            "duplicate",
            "name_wrong",
            "name_far",
        )
    }
    # pavement under the post (any drivable surface within 0.5 m vertically)
    P, T, Z = drive.hits(xz)
    onp = np.zeros(len(xz), bool)
    onp[P[np.abs(Z - y[P]) < 0.6]] = True
    ring = np.concatenate(
        [
            xz + 0.5 * np.array([np.cos(a), np.sin(a)])
            for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)
        ]
    )
    P2, _, Z2 = drive.hits(ring)
    near = np.zeros(len(xz), bool)
    near[(P2 % len(xz))[np.abs(Z2 - y[P2 % len(xz)]) < 0.6]] = True
    gz = top.reduce(xz, "max")
    medians = list(ctx.net.medians) + list(ctx.net.islands) if ctx.net else []
    med_u = shapely.union_all(medians) if medians else shapely.Polygon()
    from scipy.spatial import cKDTree

    tree = cKDTree(xz) if len(xz) else None
    for i, it in enumerate(items):
        h = ctx.where(xz[i])
        h.update(kind=it.kind, src=it.source, text=it.text, ref=it.ref)
        if onp[i]:
            res["on_pavement"].append(h)
        elif near[i]:
            res["too_near"].append(h)
        if np.isfinite(gz[i]) and abs(gz[i] - y[i]) > 0.3:
            res["float_or_buried"].append(dict(h, dz=round(float(y[i] - gz[i]), 2)))
        f = np.array(it.facing)
        cands = []
        for name, rx, ow, sidx, hw, _hwy in roads:
            if len(rx) < 2:
                continue
            d, k, t, foot = _foot(rx, xz[i][None])
            if d > hw[min(k, len(hw) - 1)] + 12:
                continue
            left = np.array([t[1], -t[0]])  # AC XZ: left of travel t (x east, z south)
            side = np.sign((xz[i] - foot) @ left)
            o = int(ow[min(k, len(ow) - 1)])
            cands.append((d, name, o, sidx, t, side))
        cands.sort(key=lambda c: c[0])
        if it.kind.startswith(FACE_TRAFFIC) and cands:
            ok = False
            for _d, _name, o, _sidx, t, side in cands[:3]:
                if o != 0:
                    ok |= float(f @ (-t * o)) > 0.3  # faces the one-way's traffic
                else:
                    exp = -t if side < 0 else t  # right side serves +t traffic
                    ok |= float(f @ exp) > 0.3
            if not ok:
                res["faces_away"].append(h)
        if it.kind.startswith(("sign:one_way", "sign:do_not_enter")):
            sidx = (
                int(it.ref.split(":")[-1]) if it.ref.split(":")[-1].lstrip("-").isdigit() else None
            )
            if sidx is not None:
                r = next((r for r in roads if r[3] == sidx), None)
                if r is not None:
                    if sidx >= 0 and int(r[2][0]) == 0:
                        res["oneway_not_oneway"].append(h)
                    L = float(np.sum(np.linalg.norm(np.diff(r[1], axis=0), axis=1)))
                    if sidx >= 0:
                        # the one-way chain: same-name one-way side roads touching it
                        L = _chain_len(ctx, sidx)
                    else:
                        L = _route_ow_run(ctx, xz[i])
                    if L < 120:
                        res["oneway_short_split"].append(dict(h, run=round(L)))
        if it.kind == "sign:keep_right":
            p = shapely.Point(xz[i])
            if med_u.is_empty or med_u.distance(p) > 0.3:
                res["keep_right_off_median"].append(h)
        if it.kind == "sign:street_name":
            def norm(s):
                return "".join(ch for ch in s.lower() if ch.isalnum())
            names = {norm(c[1]) for c in cands if c[0] < 30}
            if norm(it.text) not in names:
                res["name_wrong"].append(dict(h, near=sorted(names)[:4]))
            if ctx.net is not None:
                jd = min(
                    (float(np.hypot(*(np.asarray(j.xz) - xz[i]))) for j in ctx.net.junctions),
                    default=1e9,
                )
                if jd > 30:
                    res["name_far"].append(dict(h, junction_m=round(jd)))
        if tree is not None:
            for k in tree.query_ball_point(xz[i], 2.5):
                if k <= i:
                    continue
                o = items[k]
                if (
                    o.kind == it.kind
                    and o.text == it.text
                    and float(np.dot(o.facing, it.facing)) > 0.7
                ):
                    res["duplicate"].append(h)
                    break
    out = {k: dict(count=len(v), top=v[:8]) for k, v in res.items()}
    import collections

    out["by_kind"] = dict(collections.Counter(it.kind.split(":")[1] for it in items))
    return dict(
        name="signs", count=sum(v["count"] for k, v in out.items() if k != "by_kind"), **out
    )


def _chain_len(ctx, k0):
    sides = {sr.index: sr for sr in ctx.net.side_roads}
    sr = sides[k0]
    key = (sr.tags.get("name"), sr.oneway != 0)
    seen, todo, L = {k0}, [k0], 0.0
    while todo:
        k = todo.pop()
        s = sides[k]
        L += float(s.length) if hasattr(s, "length") else 0.0
        for o in ctx.net.side_roads:
            if o.index in seen or o.oneway == 0 or o.tags.get("name") != key[0]:
                continue
            if {int(o.start_node), int(o.end_node)} & {int(s.start_node), int(s.end_node)}:
                seen.add(o.index)
                todo.append(o.index)
    return L


def _route_ow_run(ctx, p):
    m = ctx.m
    ow = np.asarray(ctx.geo.oneway)
    _, i = ctx.ctree.query(p)
    if ow[i] == 0:
        return 0.0
    a = i
    while a > 0 and ow[a - 1] == ow[i]:
        a -= 1
    b = i
    while b < len(ow) - 1 and ow[b + 1] == ow[i]:
        b += 1
    return float(m.s[b] - m.s[a])


DETECTORS.update(signs=signs)
