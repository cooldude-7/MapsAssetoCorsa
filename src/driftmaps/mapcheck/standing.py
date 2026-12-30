"""Things standing where they must not: trees, posts, bus stops, buildings and parking lots on
a road or a sidewalk, and trees through or in front of signs."""

from __future__ import annotations

import collections

import numpy as np
import shapely

from driftmaps.mapcheck import surf
from driftmaps.mapcheck.context import Ctx
from driftmaps.mapcheck.signs import MEDIAN_ROOM_M

ROAD = r"^1ROAD_(c|net)\d"
WALK = r"^1ROAD_(sw_net|walk_c|pt_net|path_c)"
LOT = r"^1ROAD_places|^places_(asphalt|turf|artturf|clay|rubber|water)"
PROPS = r"^places_props"


def standing(ctx: Ctx) -> dict[str, list[dict]]:
    road, walk = ctx.locator(ROAD), ctx.locator(WALK)
    hits = collections.defaultdict(list)

    def flag(kind, xz, **kw):
        hits[kind].append({**ctx.where(np.asarray(xz, float)), **kw})

    def over(loc, xz):
        return np.isfinite(loc.reduce(np.asarray(xz, float).reshape(-1, 2), "max"))

    sc = ctx.sc
    trees = sc.trees.xz if sc.trees is not None and len(sc.trees) else np.zeros((0, 2))
    if len(trees):
        for i in np.flatnonzero(over(road, trees)):
            flag("tree_on_road", trees[i], h=round(float(sc.trees.height[i]), 1))
        for i in np.flatnonzero(over(walk, trees)):
            flag("tree_on_sidewalk", trees[i], h=round(float(sc.trees.height[i]), 1))
    items = ctx.items
    if items:
        xz = ctx.item_xz()
        signs = np.array([it.kind.startswith("sign:") for it in items])
        # A median is a step up from the asphalt it may lie on: a post stands well there.
        medians = [*ctx.net.medians, *ctx.net.islands] if ctx.net is not None else []
        inner = shapely.union_all([m.buffer(-MEDIAN_ROOM_M) for m in medians])
        on_median = shapely.contains_xy(inner, xz)
        for i in np.flatnonzero(over(road, xz) & ~signs & ~on_median):  # (`signs`: the signs)
            flag("post_on_road", xz[i], item=items[i].kind, src=items[i].source)
        for i in np.flatnonzero(signs):
            if not len(trees):
                break
            v = trees - xz[i]
            f = np.asarray(items[i].facing, float)
            along, across = v @ f, np.abs(v @ np.array([-f[1], f[0]]))
            if np.any((np.hypot(*v.T) < 0.8) | ((along > 0) & (along < 12.0) & (across < 0.5))):
                flag("tree_hides_sign", xz[i], item=items[i].kind)
    t, _, _ = surf.pick(ctx.tris, PROPS, up_only=False)
    if len(t):
        c = t.mean(1)
        pid, _, y = road.hits(c[:, [0, 2]])
        dy = c[pid, 1] - y
        bad = c[pid[(dy > 0.1) & (dy < 3.0)]][:, [0, 2]]
        lab = surf.clusters(bad, 3.0) if len(bad) < 20000 else np.zeros(len(bad), int)
        for k in np.unique(lab):
            flag("prop_on_road", bad[lab == k].mean(0), n=int((lab == k).sum()))
    t, m, names = surf.pick(ctx.tris, LOT)
    if len(t):
        s, tid = surf.samples(t)
        pid, _, y = road.hits(s[:, [0, 2]])
        near = np.abs(s[pid, 1] - y) < 0.6
        ids = np.unique(tid[pid[near]])
        if len(ids):
            c = t[ids].mean(1)[:, [0, 2]]
            area = 0.5 * np.abs(np.cross(t[ids, 1] - t[ids, 0], t[ids, 2] - t[ids, 0])[:, 1])
            lab = surf.clusters(c, 6.0)
            for k in np.unique(lab):
                if area[lab == k].sum() > 4.0:
                    flag("lot_on_road", c[lab == k].mean(0), area=round(area[lab == k].sum(), 1),
                         mesh=names[m[ids[lab == k][0]]])  # fmt: skip
    for b in sc.buildings or ():
        ring = np.asarray(shapely.segmentize(shapely.LinearRing(np.asarray(b.ring)), 1.0).coords)
        n = int(over(road, ring[:, :2]).sum())
        if n > 1:
            flag("building_on_road", ring[:, :2].mean(0), n=n, building=str(b.id))
    return dict(hits)
