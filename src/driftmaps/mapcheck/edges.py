"""The shape of an intersection's curbs.

Round an intersection the edge of the asphalt is straight or bends one way: into the next
street, and on. An edge that bends back is a kink, a sharp corner is a notch or a road's end
that was left open; a spur or a dent narrower than any road is where two pieces do not meet. It
needs no photo, so nothing hides a fault: no tree, shadow or old picture."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.geometry.outline_photo import notches
from driftmaps.mapcheck.context import Ctx
from driftmaps.mapcheck.photo_edge import _solid

NEAR_M = 32.0  # of the intersection's middle
STEP_M = 0.5
SPAN_M = 3.0  # directions are compared over this length
BACK_DEG = 15.0  # the edge bends the wrong way by this much
SHARP_DEG = 60.0  # ... or the right way, tighter than a radius of 2.9 m
SAME_M = 2.0
CORNER_M, CORNER_DEG = 1.0, 48.0  # no curb turns by so much within so short a length
SWING_DEG = (4.0, 25.0)  # an edge that turns this way and that by so much, ...
SWINGS, SWINGS_M = 4, 32.0  # ... so many times over this length, wobbles


def bends(outline: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points every `STEP_M` of a closed outline (K, 2), and the angle (degrees) by which it
    turns at each."""
    line = shapely.LineString(outline)
    n = int(line.length / STEP_M)
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(n) * STEP_M))
    k = int(SPAN_M / STEP_M)
    a, b = p - np.roll(p, k, axis=0), np.roll(p, -k, axis=0) - p
    cross, dot = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)
    return p, np.degrees(np.arctan2(cross, dot))


def wobbles(outline: np.ndarray) -> list[np.ndarray]:
    """Places along a closed outline (K, 2) where it swings to and fro: no curb is laid so. A
    corner is one turn, a bay or a bulge has three."""
    line = shapely.LineString(outline)
    n = int(line.length / STEP_M)
    if n < 4 * SWINGS_M:
        return []
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(n) * STEP_M))
    k = int(SPAN_M / STEP_M / 2)
    d = np.roll(p, -k, axis=0) - np.roll(p, k, axis=0)
    way = np.degrees(np.unwrap(np.arctan2(d[:, 1], d[:, 0])))
    # The turning points of the direction, by swings of at least the least size.
    turns, low, high = [], 0, 0
    up = None
    for i in range(1, n):
        low, high = (i if way[i] < way[low] else low), (i if way[i] > way[high] else high)
        if up is not False and way[high] - way[i] >= SWING_DEG[0]:
            turns.append(high)
            up, low, high = False, i, i
        elif up is not True and way[i] - way[low] >= SWING_DEG[0]:
            turns.append(low)
            up, low, high = True, i, i
    out: list[np.ndarray] = []
    turns = np.array(turns, int)
    for j in range(len(turns) - SWINGS):
        t = turns[j : j + SWINGS + 1]
        if (t[-1] - t[0]) * STEP_M > SWINGS_M or np.abs(np.diff(way[t])).max() > SWING_DEG[1]:
            continue
        at = p[t[len(t) // 2]]
        if all(np.hypot(*(at - q)) > SWINGS_M for q in out):
            out.append(at)
    return out


def odd_corners(pavement: shapely.Geometry, centre) -> list[tuple[np.ndarray, float]]:
    """(place, degrees) where the edge of the `pavement` near `centre` kinks."""
    out: list[tuple[np.ndarray, float]] = []
    centre = np.asarray(centre, float)
    for poly in shapely.get_parts(pavement):
        if poly.geom_type != "Polygon" or poly.length < 4 * SPAN_M:
            continue
        p, turn = bends(np.asarray(shapely.normalize(poly).exterior.coords))
        # (`normalize` turns every outline the same way round: a street's corner is negative)
        near = np.hypot(*(p - centre).T) < NEAR_M
        size = np.where(turn > 0, turn, -turn)
        odd = near & ((turn > BACK_DEG) if _corners_negative(p) else (turn < -BACK_DEG))
        odd |= near & (size > SHARP_DEG)
        for j in np.flatnonzero(odd)[np.argsort(-size[odd])]:
            if all(np.hypot(*(p[j] - q)) > SPAN_M + SAME_M for q, _ in out):
                out.append((p[j], float(turn[j])))
    return out


def breaks(outline: np.ndarray) -> list[np.ndarray]:
    """Places where a closed outline (K, 2) breaks off at an angle. Whatever bends a real curb
    has, it is bent: the tightest nose has a radius of a metre and more."""
    step = 0.25
    line = shapely.LineString(outline)
    n, k = int(line.length / step), int(CORNER_M / step)
    if n < 4 * k:
        return []
    p = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(n) * step))
    a, b = p - np.roll(p, k, axis=0), np.roll(p, -k, axis=0) - p
    cross, dot = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)
    turn = np.degrees(np.abs(np.arctan2(cross, dot)))
    out: list[np.ndarray] = []
    for j in np.flatnonzero(turn > CORNER_DEG)[np.argsort(-turn[turn > CORNER_DEG])]:
        if all(np.hypot(*(p[j] - q)) > SPAN_M + SAME_M for q in out):
            out.append(p[j])
    return out


def _corners_negative(p: np.ndarray) -> bool:
    """Whether the outline runs so that a street's corner (asphalt outside the bend) turns
    negative: anticlockwise ones do."""
    x, z = p.T
    return float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)) > 0


def _cut_ends(net) -> list[tuple[np.ndarray, float]]:
    """Where the map itself ends, a street is cut off square: (XZ, as far as its corners)."""
    left, right = (np.asarray(c)[:, [0, 2]] for c in net.route_columns[:2])
    out = [(0.5 * (left[k] + right[k]), 0.5 * float(np.hypot(*(left[k] - right[k]))) + CUT_ROOM_M)
           for k in (0, -1)]  # fmt: skip
    for sr in net.side_roads:
        for (kind, _), k in ((sr.start, 0), (sr.end, -1)):
            if kind == "cut":
                out.append((sr.xz[k], float(sr.model.half_width[k]) + CUT_ROOM_M))
    return out


CUT_ROOM_M = 2.5


def edges(ctx: Ctx) -> dict[str, list[dict]]:
    net = ctx.net
    if net is None or not net.intersections or "asphalt" not in net.polygons:
        return {}
    left, right = (np.asarray(c)[:, [0, 2]] for c in net.route_columns[:2])
    quads = shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))
    quads = shapely.make_valid(quads[~net.masks.hidden])
    solid = [net.polygons["asphalt"], net.polygons["islands"]]
    hits, curbs = [], getattr(net, "curbs", None)
    swings: list[dict] = []
    cuts = _cut_ends(net)
    for x in net.intersections:
        if not any(a.public for a in x.arms):
            continue  # (parking lots)
        disc = shapely.Point(x.centre).buffer(NEAR_M + 25.0)
        near = quads[shapely.intersects(quads, disc)]
        whole = shapely.union_all([*(g.intersection(disc) for g in solid), *near])
        whole = whole.buffer(0.15).buffer(-0.15)
        # Real curbs have all kinds of bends: where the laser scan shows them `photo_edge` knows
        # whether they are right. But no road has a notch.
        solid_whole = _solid(whole)
        spurs, dents = notches(solid_whole)
        for poly in shapely.get_parts(solid_whole):
            for at in wobbles(np.asarray(poly.exterior.coords)):
                known = any(np.hypot(*(at - h["xz"])) < SWINGS_M for h in swings)
                if np.hypot(*(at - x.centre)) < NEAR_M and not known:
                    swings.append({**ctx.where(at), "node": x.nodes[0]})
        odd = [(shapely.get_coordinates(p.centroid)[0], 0.0) for p in spurs + dents]
        rim = disc.boundary  # (there the streets are cut off)
        odd += [(q, CORNER_DEG) for poly in shapely.get_parts(solid_whole)
                for q in breaks(np.asarray(poly.exterior.coords))
                if rim.distance(shapely.Point(q)) > SPAN_M
                and all(np.hypot(*(q - o[0])) > SAME_M for o in odd)]  # fmt: skip
        odd = [q for q in odd if np.hypot(*(q[0] - x.centre)) < NEAR_M]
        if curbs is None or curbs.patch(x.centre, 10.0) is None:
            odd += odd_corners(whole, x.centre)
        odd = [q for q in odd if not any(np.hypot(*(q[0] - c)) < r for c, r in cuts)]
        for at, deg in odd:
            hits.append({**ctx.where(at), "degrees": round(deg), "node": x.nodes[0]})
    found = {"curb_kink": hits, "curb_wobble": swings}
    return {k: v for k, v in found.items() if v}
