"""Where the built edge of a road swings out or in and back again although it runs on straight
before and after that, and no real curb swings with it.

`photo_edge` and `street_edge` hold the built edge against the real one where they can read that;
where they cannot (under a tree, beside parked cars) they say nothing. But no road has a dent of
a metre or more without a reason: a real bay or a crossing built out has its curb all along, and
the laser scan shows it. A swing without one is a mistake of the build."""

from __future__ import annotations

import warnings

import numpy as np
import shapely
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from driftmaps.geometry.curb_scan import steps
from driftmaps.geometry.outline_photo import (
    ACROSS_M,
    ALONG_M,
    AVERAGE_M,
    CURB_SURE,
    curb_of_road,
)
from driftmaps.geometry.street_curbs import GRASS_GREEN
from driftmaps.mapcheck.context import Ctx

LONG_M = (6.0, 8.0, 10.0, 13.0, 17.0, 20.0)  # the lengths of a swing looked for
STRAIGHT_M, STRAIGHT_OFF_M = 3.0, 0.5  # so far before and after it the edge runs along the chord
ALONG = 0.96  # cosine between the edge and the chord at both ends
DEEP_M = 1.2
REAL = 0.35  # with a curb along this share of the swing it is a real one
CHORD = 0.5  # a curb along so much of the straight line instead: surely wrong
LAWN, LAWN_LIGHT, LAWN_M = 0.7, 1.12, (0.8, 1.1, 1.4)  # an edge without a curb: grass beside it
NEAR_M = 0.75
REACH_M = 3.0
CUT_M = 15.0  # where the map ends
RING_M = 30.0


def swings(ring: np.ndarray) -> list[tuple[int, int, float]]:
    """(first point, number of steps, metres deep) of the swings of a closed outline `ring`
    (N, 2), a point every `ALONG_M`; the deepest first, none on top of another."""
    n = len(ring)
    at = np.arange(n)
    q = uniform_filter1d(ring, 5, axis=0, mode="wrap")
    t = np.roll(q, -2, axis=0) - np.roll(q, 2, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    few, found = int(STRAIGHT_M / ALONG_M), []
    for w in (int(v / ALONG_M) for v in LONG_M):
        if n < w + 2 * few:
            break
        end = (at + w) % n
        u = q[end] - q[at]
        long = np.hypot(*u.T)
        u /= np.maximum(long, 1e-9)[:, None]
        ok = long > 0.55 * w * ALONG_M
        ok &= ((t * u).sum(axis=1) > ALONG) & ((t[end] * u).sum(axis=1) > ALONG)
        for a, b in ((at, (at - few) % n), (end, (end + few) % n)):
            v = q[b] - q[a]
            ok &= np.abs(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]) < STRAIGHT_OFF_M
        for k in np.flatnonzero(ok):
            v = q[(k + np.arange(w + 1)) % n] - q[k]
            deep = float(np.abs(v[:, 0] * u[k, 1] - v[:, 1] * u[k, 0]).max())
            if deep > DEEP_M:
                found.append((int(k), w, deep))
    used, out = np.zeros(n, bool), []
    for k, w, deep in sorted(found, key=lambda f: (-f[2], f[1])):
        here = (k + np.arange(w + 1)) % n
        if used[here].mean() < 0.3:
            out.append((k, w, deep))
        used[here] = True
    return out


def _curbed(patch, p: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """(N,) whether a real curb stands at the points `p`."""
    across = np.arange(-REACH_M, REACH_M + 0.5 * ACROSS_M, ACROSS_M)
    size = int(AVERAGE_M / ALONG_M)
    rise = steps(patch.heights, p, normal, across,
                 lambda v: uniform_filter1d(v, size, axis=0, mode="nearest"))  # fmt: skip
    return curb_of_road(rise, ACROSS_M)[:, np.abs(across) < NEAR_M].max(axis=1) > CURB_SURE


def _lawn(patch, p: np.ndarray, normal: np.ndarray, green=None) -> np.ndarray:
    """(N,) whether the ground beside the edge is grass: brighter to the laser than the road and,
    with a photo, `green` in that."""
    at = normal[:, None] * np.array(LAWN_M)[:, None]
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        out, road = (np.nanmean(patch.lights(p[:, None] + s * at), axis=1) for s in (1.0, -1.0))
        lawn = out > LAWN_LIGHT * road
        if green is None:
            return lawn
        at = (p[:, None] + at).reshape(-1, 2)
        return lawn & (np.nanmean(green(at).reshape(len(p), -1), axis=1) > GRASS_GREEN)


def real_swing(patch, p: np.ndarray, normal: np.ndarray, deep: float, green=None) -> bool:
    """Whether the edge `p` (N, 2; `normal` away from the road) that swings `deep` metres off
    the line from its first to its last point does so with the real one."""
    u = (p[-1] - p[0]) / np.hypot(*(p[-1] - p[0]))
    off = (p - p[0])[:, 0] * u[1] - (p - p[0])[:, 1] * u[0]
    out = np.abs(off) > 0.4 * deep
    if not out.any() or _curbed(patch, p, normal)[out].mean() >= REAL:
        return True
    side = np.array([u[1], -u[0]])
    chord = p[0] + ((p - p[0]) @ u)[:, None] * u
    side = np.repeat(side[None] * np.sign(side @ (normal[0] + normal[-1])), len(p), axis=0)
    if _curbed(patch, chord, side)[out].mean() > CHORD:
        return False
    return bool(_lawn(patch, p, normal, green)[out].mean() > LAWN)


def _ends(ctx: Ctx) -> np.ndarray:
    """Where the map's roads stop: cut there, not built."""
    xz = ctx.geo.model.centre[:, [0, 2]]
    ends = np.array([xz[0], xz[-1], *(r.xz[k] for r in ctx.net.side_roads for k in (0, -1))])
    joints = [x.centre for x in ctx.net.intersections]
    joints += [j.xz for j in getattr(ctx.net, "junctions", ())]
    if not joints:
        return ends
    return ends[cKDTree(np.asarray(joints, float)).query(ends)[0] > 2.0]


def edge_swing(ctx: Ctx) -> dict[str, list[dict]]:
    from driftmaps.mapcheck.street_edge import _green, _road

    net = ctx.net
    scan = getattr(net, "curbs", None) if net is not None else None
    curbed = net.urban_bands.get("curb") if net is not None else None
    if scan is None or curbed is None or curbed.is_empty:
        return {}
    islands = net.polygons.get("islands")
    road = shapely.union_all([*_road(net), *([] if islands is None else [islands])])
    road = road.buffer(0.15).buffer(-0.15)
    ends, looks = cKDTree(_ends(ctx)), []
    for poly in shapely.get_parts(road):
        for ring in (poly.exterior, *poly.interiors):
            if ring.length < RING_M:
                continue
            line = shapely.LineString(ring.coords)
            n = int(line.length / ALONG_M)
            p = shapely.get_coordinates(
                shapely.line_interpolate_point(line, np.arange(n) * line.length / n))
            t = np.roll(p, -2, axis=0) - np.roll(p, 2, axis=0)
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
            normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
            for k, w, deep in swings(p):
                here = (k + np.arange(w + 1)) % n
                q, out = p[here], normal[here]
                if shapely.contains_xy(poly, *(q + 0.4 * out).T).mean() > 0.5:
                    out = -out
                u = q[-1] - q[0]
                far = np.abs((q - q[0])[:, 0] * u[1] - (q - q[0])[:, 1] * u[0])
                middle = q[int(np.argmax(far))]
                if ends.query(middle)[0] > CUT_M:
                    looks.append((q, out, deep, middle))
    hits, green = [], _green(net)
    patches = scan.patches([(m, len(q) * ALONG_M + deep + REACH_M + 2.0)
                            for q, _, deep, m in looks])  # fmt: skip
    for (q, out, deep, middle), patch in zip(looks, patches, strict=True):
        if patch is not None and not real_swing(patch, q, out, deep, green):
            hits.append({**ctx.where(middle), "metres": round(deep, 1),
                         "length": round(len(q) * ALONG_M, 1)})  # fmt: skip
    return {"edge_swing": hits} if hits else {}
