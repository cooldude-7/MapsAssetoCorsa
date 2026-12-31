"""Signs: on the road, floating, turned away from their drivers, or with the wrong name."""

from __future__ import annotations

import collections

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.mapcheck.context import Ctx
from driftmaps.mapcheck.surfaces import DRIVE, SURFACE, TERRAIN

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


def _roads(ctx: Ctx) -> list[tuple]:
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


def _lot_lanes(ctx: Ctx) -> list[tuple]:
    """The lanes of the parking lots, as `_roads`: a stop sign on one is for its drivers, not
    for those on the street it leads to."""
    return [("", np.asarray(ln.xz, float), np.full(len(ln.xz), int(ln.oneway)), -1,
             np.full(len(ln.xz), 0.5 * ln.width), "service")
            for ln in getattr(ctx.sc, "lot_lanes", ()) if len(ln.xz) > 1]  # fmt: skip


def _foot(xz, p):
    """(distance, segment, unit direction, point) of the point of a line nearest to `p`."""
    a, b = xz[:-1], xz[1:]
    seg = b - a
    ll = np.maximum((seg * seg).sum(1), 1e-12)
    t = np.clip(((p - a) * seg).sum(1) / ll, 0, 1)
    f = a + t[:, None] * seg
    d = np.linalg.norm(p - f, axis=1)
    i = int(np.argmin(d))
    return float(d[i]), i, seg[i] / np.sqrt(ll[i]), f[i]


NAME_M = 30.0  # a street name sign stands this near the street it names
MEDIAN_ROOM_M = 0.3  # a post on a median this far from its curb stands well


def signs(ctx: Ctx) -> dict[str, list[dict]]:
    items = [it for it in ctx.items if it.kind.startswith("sign:")]
    if not items:
        return {}
    streets, lots = _roads(ctx), _lot_lanes(ctx)
    roads = streets + lots
    drive = ctx.locator(DRIVE)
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
    gz = np.fmax(ctx.locator(SURFACE).reduce(xz, "max"),
                 ctx.locator(TERRAIN, up_only=False, cell=3.0).reduce(xz, "max"))  # fmt: skip
    medians = list(ctx.net.medians) + list(ctx.net.islands) if ctx.net else []
    med_u = shapely.union_all(medians) if medians else shapely.Polygon()
    # A median is a step up from the asphalt it may lie on: there its own curb counts.
    posts = shapely.points(xz)
    on_median = shapely.contains(med_u, posts) & (
        shapely.distance(med_u.boundary, posts) >= MEDIAN_ROOM_M)  # fmt: skip
    onp &= ~on_median
    near &= ~on_median
    tree = cKDTree(xz)
    # A road is asked only about the signs near its box: a town has hundreds of both.
    boxes = [(r[1].min(0) - r[4].max() - 12, r[1].max(0) + r[4].max() + 12) if len(r[1]) > 1
             else (np.full(2, np.inf), np.full(2, -np.inf)) for r in roads]  # fmt: skip
    near_road = np.array([(xz >= lo).all(1) & (xz <= hi).all(1) for lo, hi in boxes])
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
        in_lot = it.ref == "plaza"
        for r in np.flatnonzero(near_road[:, i]):
            if (r >= len(streets)) != in_lot:
                continue
            name, rx, ow, sidx, hw, _hwy = roads[r]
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
            # On the stop sign, that may stand well back from the road it names: not `cands`.
            names = {norm(r[0]) for r in roads
                     if len(r[1]) > 1 and _foot(r[1], xz[i][None])[0] < NAME_M}  # fmt: skip
            if norm(it.text) not in names:
                res["name_wrong"].append(dict(h, near=sorted(names)[:4]))
            if ctx.net is not None:
                jd = min(
                    (float(np.hypot(*(np.asarray(j.xz) - xz[i]))) for j in ctx.net.junctions),
                    default=1e9,
                )
                if jd > 30:
                    res["name_far"].append(dict(h, junction_m=round(jd)))
        for k in tree.query_ball_point(xz[i], 2.5):
            o = items[k]
            if (
                k > i
                and o.kind == it.kind
                and o.text == it.text
                and float(np.dot(o.facing, it.facing)) > 0.7
            ):
                res["duplicate"].append(h)
                break
    by_kind = collections.Counter(it.kind.split(":")[1] for it in items)
    ctx.info["signs"] = dict(by_kind=dict(by_kind))
    return {f"sign_{k}": v for k, v in res.items()}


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
