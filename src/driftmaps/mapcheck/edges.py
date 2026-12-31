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


def _corners_negative(p: np.ndarray) -> bool:
    """Whether the outline runs so that a street's corner (asphalt outside the bend) turns
    negative: anticlockwise ones do."""
    x, z = p.T
    return float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)) > 0


def edges(ctx: Ctx) -> dict[str, list[dict]]:
    net = ctx.net
    if net is None or not net.intersections or "asphalt" not in net.polygons:
        return {}
    left, right = (np.asarray(c)[:, [0, 2]] for c in net.route_columns[:2])
    quads = shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))
    quads = shapely.make_valid(quads[~net.masks.hidden])
    solid = [net.polygons["asphalt"], net.polygons["islands"]]
    hits, curbs = [], getattr(net, "curbs", None)
    for x in net.intersections:
        if not any(a.public for a in x.arms):
            continue  # (parking lots)
        disc = shapely.Point(x.centre).buffer(NEAR_M + 25.0)
        near = quads[shapely.intersects(quads, disc)]
        whole = shapely.union_all([*(g.intersection(disc) for g in solid), *near])
        whole = whole.buffer(0.15).buffer(-0.15)
        # Real curbs have all kinds of bends: where the laser scan shows them `photo_edge` knows
        # whether they are right. But no road has a notch.
        spurs, dents = notches(_solid(whole))
        odd = [(shapely.get_coordinates(p.centroid)[0], 0.0) for p in spurs + dents]
        odd = [q for q in odd if np.hypot(*(q[0] - x.centre)) < NEAR_M]
        if curbs is None or curbs.patch(x.centre, 10.0) is None:
            odd += odd_corners(whole, x.centre)
        for at, deg in odd:
            hits.append({**ctx.where(at), "degrees": round(deg), "node": x.nodes[0]})
    return {"curb_kink": hits} if hits else {}
