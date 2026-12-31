"""Where the planned things stand: inside a house, in a driveway, fences through each other or on
their own, and driveways that lead to a garden shed. From the plan, not the meshes."""

from __future__ import annotations

import numpy as np
import shapely
from shapely import STRtree

from driftmaps.geometry.roadside_fences import ALONE_CUT_M
from driftmaps.mapcheck.context import Ctx

IN_DRIVEWAY_M = 0.3  # this far inside it; a light on its very edge is fine
LOT_CORNER_DEG = 60.0  # fences that cross at more than this are the corner of four yards
FENCE_CROSS_M = 1.5  # both fences stick out this far past the crossing: no corner post
FENCE_TOUCH_M = 1.0
WALL_TOUCH_M = 1.5
PIECE_M = 30.0  # a longer one is no piece: school fields and building sites have such fences
DRIVEWAY_END_M = 3.0


def _kind(item: str) -> str:
    """"light", "sign", "signal" or "post": what stands there, in the user's words."""
    head = item.split(":")[0]
    return head if head in ("light", "sign", "signal") else "post"


def in_buildings(ctx: Ctx) -> dict[str, list[dict]]:
    """Signs, lights, signal posts and poles with their foot inside a building."""
    items, buildings = ctx.items, ctx.sc.buildings
    hits: dict[str, list[dict]] = {}
    if not items or not buildings:
        return hits
    xz = ctx.item_xz()
    points = shapely.points(xz)
    tree = STRtree([b.polygon for b in buildings])
    for i, j in zip(*tree.query(points, predicate="within"), strict=True):
        depth = float(buildings[j].polygon.exterior.distance(points[i]))
        hits.setdefault(f"{_kind(items[i].kind)}_in_building", []).append(
            {**ctx.where(xz[i]), "item": items[i].kind, "src": items[i].source,
             "m": round(depth, 1), "building": str(buildings[j].id)}
        )  # fmt: skip
    return hits


def lights_in_driveways(ctx: Ctx) -> dict[str, list[dict]]:
    """Street lights in a driveway or the lowered curb in front of it (`net.driveway_area`)."""
    area = getattr(ctx.net, "driveway_area", None)
    lights = np.array([i.kind == "light:street" for i in ctx.items], bool)
    if area is None or area.is_empty or not lights.any():
        return {}
    xz = ctx.item_xz()[lights]
    points = shapely.points(xz)
    shapely.prepare(area)
    inside = np.flatnonzero(shapely.contains(area, points))
    depth = shapely.distance(points[inside], area.boundary)
    return {"light_in_driveway": [
        {**ctx.where(xz[i]), "m": round(float(d), 1)}
        for i, d in zip(inside, depth, strict=True) if d > IN_DRIVEWAY_M
    ]}  # fmt: skip


def _angle_at(a: shapely.LineString, b: shapely.LineString, p: shapely.Point) -> float:
    """Degrees (0-90) between two lines where they cross."""
    way = []
    for line in (a, b):
        s = line.project(p)
        q = shapely.get_coordinates(line.interpolate([max(s - 1.0, 0.0), s + 1.0]))
        way.append((q[1] - q[0]) / max(float(np.hypot(*(q[1] - q[0]))), 1e-9))
    return float(np.degrees(np.arccos(min(1.0, abs(float(way[0] @ way[1]))))))


def fences(ctx: Ctx) -> dict[str, list[dict]]:
    """Fences that run through each other, and pieces that touch no fence and no building. Four
    back yards meet in one point: there two fences cross rightly, at about a right angle. A hedge
    or a long fence (`PIECE_M`) may stand alone: along a lawn, a field, a site; a measured one
    may be shorter where a sidewalk or a driveway cut it (`roadside_fences.ALONE_CUT_M`)."""
    plan = ctx.sc.roadside.plan if ctx.sc.roadside is not None else None
    built = [f for f in plan.fences if len(f.xz) > 1] if plan is not None else []
    if not built:
        return {}
    lines = np.array([shapely.LineString(f.xz[:, :2]) for f in built])
    tree = STRtree(lines)
    hits: dict[str, list[dict]] = {"fence_crossing": [], "fence_alone": []}
    a, b = tree.query(lines, predicate="crosses")
    for i, j in zip(a[a < b], b[a < b], strict=True):
        p = shapely.get_parts(lines[i].intersection(lines[j]))[0].representative_point()
        # How far the shorter end of either fence carries on past the crossing.
        past = min(min(d, ln.length - d) for ln in (lines[i], lines[j]) for d in [ln.project(p)])
        if past > FENCE_CROSS_M and _angle_at(lines[i], lines[j], p) < LOT_CORNER_DEG:
            hits["fence_crossing"].append(
                {**ctx.where((p.x, p.y)), "m": round(past, 1),
                 "src": f"{built[i].source}, {built[j].source}"}
            )  # fmt: skip
    # Joined: another fence meets it anywhere, or one of its ends is at a wall.
    i, other = tree.query(lines, predicate="dwithin", distance=FENCE_TOUCH_M)
    joined = np.zeros(len(lines), bool)
    joined[i[i != other]] = True
    if ctx.sc.buildings:
        walls = STRtree([b.polygon for b in ctx.sc.buildings])
        ends = shapely.points(np.array([f.xz[k, :2] for f in built for k in (0, -1)], np.float64))
        joined[walls.query(ends, predicate="dwithin", distance=WALL_TOUCH_M)[0] // 2] = True
    piece = np.array([f.kind != "hedge" for f in built]) & (
        shapely.length(lines) < [ALONE_CUT_M if f.source == "lidar" else PIECE_M for f in built]
    )
    for i in np.flatnonzero(~joined & piece):
        hits["fence_alone"].append(
            {**ctx.where(lines[i].interpolate(0.5, normalized=True).coords[0]),
             "m": round(float(lines[i].length), 1), "src": built[i].source}
        )  # fmt: skip
    return hits


def driveways(ctx: Ctx) -> dict[str, list[dict]]:
    """Driveways whose far end is at a shed or a gazebo: nobody parks there."""
    drives, buildings = getattr(ctx.net, "driveways", None), ctx.sc.buildings
    if not drives or not buildings:
        return {}
    tree = STRtree([b.polygon for b in buildings])
    ends = np.array([np.asarray(d.path)[-1] for d in drives], np.float64)
    i, j = tree.query_nearest(shapely.points(ends), max_distance=DRIVEWAY_END_M, all_matches=False)
    return {"driveway_to_shed": [
        {**ctx.where(ends[k]), "building": str(buildings[b].id)}
        for k, b in zip(i, j, strict=True) if buildings[b].category == "shed"
    ]}  # fmt: skip
