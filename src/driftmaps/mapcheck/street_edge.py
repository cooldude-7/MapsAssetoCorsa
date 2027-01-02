"""The curbs of the streets between the intersections, measured against the laser scan.

`photo_edge` looks round every intersection; this looks at all the rest: each half metre of the
driven road and of every street beside it, on both sides. A stretch that lies off the real curb
is a finding. (The build reads the same scan, but smooths, joins and widens afterwards; what
counts is where the edge ended up.)"""

from __future__ import annotations

import numpy as np
import shapely
from scipy.ndimage import grey_closing, grey_opening, label, median_filter
from scipy.spatial import cKDTree

from driftmaps.geometry import edge_lines, edge_swings
from driftmaps.geometry.outline_photo import SCAN_REACH_M, read_edges
from driftmaps.geometry.road_fit import (
    BIKE_PAVED_M,
    BIKE_WIDE_M,
    LAWN_MOST_M,
    LAWN_OVER_M,
    SMALL_CLASSES,
    bike_sides,
)
from driftmaps.geometry.street_curbs import (
    ASIDE_M,
    FACE_M,
    ROW_M,
    on_asphalt,
    read_curbs,
    read_lawns,
)
from driftmaps.mapcheck.context import Ctx
from driftmaps.mapcheck.photo_edge import FULL_M, SMALL_M, built

OFF_M = 0.7
RUN_M = 5.0  # (cars at the curb are out of the scan; shorter ones are a driveway's corner)
WOBBLE_M = 0.15  # so far off an even line, and back within a few metres: seen from a car
LINE_RUN_M = 10.0
PINCH_M = 0.6
PINCH_REACH_M = 60.0  # what is wider or narrower for longer than this is a lane more or less
PINCH_LEAST_M = 3.0
GAP_PAVED_M = 3.0
GAP_M = 12.0  # where a curb steps in or out the scan loses it for so long
CUT_M = 14.0
SIDE_REACH_M = 6.0
ON_GRASS, ON_GRASS_M = 0.4, 10.0  # less asphalt than that under a street for so long ...
ON_ROAD = 0.85  # ... and so much a few metres beside it
BESIDE_M = 6.0  # another street this near the edge is open to this one
CURVE_MOST_M, CURVE_LEAST = 15.0, 0.01  # (metres narrower from row to row)
MOUTH_DEEP = 1.5
MOUTH_M = 14.0  # from a junction beyond the street's edge: its corners widen the asphalt
CLEAR_M = 30.0  # from an intersection: `photo_edge` looks there
AGREE_BESIDE_M, AGREE_SEEN, AGREE_M, AGREE_MOST = 6.0, 0.55, 0.5, 0.85
ENDS_SEEN, ENDS_M, ENDS_AGREE, ENDS_OFF_M = 0.4, 0.6, 0.8, (-0.57, 0.9)
CLASSES = frozenset({"trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                     "living_street"})  # fmt: skip


def off_curbs(scan, xz: np.ndarray, half: np.ndarray, green=None,
              small: bool = False) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(points (N, 2) every `ROW_M` along a street, (N, 2) how much further out the real curb is
    than the built one, left and right; NaN where the scan shows none). A `small` street
    without curbs ends at the lawns."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
    r = np.arange(0.0, s[-1], ROW_M)
    p = np.stack([np.interp(r, s, xz[:, k]) for k in (0, 1)], axis=1)
    want = np.interp(r, s, np.broadcast_to(half, s.shape)) + FACE_M
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
    got = read_curbs(scan, p, np.stack([t[:, 1], -t[:, 0]], axis=1), want, want, green, small)
    return p, np.stack([got.left - want, got.right - want], axis=1)


def stretches(off: np.ndarray, free: np.ndarray) -> list[tuple[int, float, float]]:
    """(middle row, how far off, metres long) of the stretches of one side that lie off."""
    out = []
    for sign in (1.0, -1.0):
        with np.errstate(invalid="ignore"):
            bad = free & (sign * off > OFF_M)
            good = free & (sign * off <= OFF_M)
        rows = np.flatnonzero(bad)
        if not len(rows):
            continue
        # A gap (a driveway, a car) does not end a stretch; a good piece of curb does.
        count = np.cumsum(good)
        cut = np.flatnonzero((np.diff(count[rows]) > 2) | (np.diff(rows) > 24)) + 1
        for part in np.split(rows, cut):
            deep = float(np.median(off[part]))
            # (deeper than it is long: a driveway's mouth, between the lawns beside it)
            if len(part) * ROW_M >= max(RUN_M, MOUTH_DEEP * deep):
                out.append((int(part[len(part) // 2]), deep, len(part) * ROW_M))
    return out


def pinches(width: np.ndarray, seen: np.ndarray) -> list[tuple[int, float, float]]:
    """(row, metres too wide (+) or narrow (-), metres long) where a street of `width` (N,)
    every `ROW_M` gets narrower or wider for a short while only. `seen` (N,): the real curbs
    are known to do the same there."""
    n = int(PINCH_REACH_M / ROW_M) | 1
    if len(width) < n:
        return []
    w = np.pad(median_filter(width, 5, mode="nearest"), n, mode="edge")
    out = []
    for off in (w - grey_opening(w, n), w - grey_closing(w, n)):
        off = off[n:-n]
        rows = np.flatnonzero((np.abs(off) > PINCH_M) & ~seen)
        for part in np.split(rows, np.flatnonzero(np.diff(rows) > 8) + 1):
            if len(part) * ROW_M >= PINCH_LEAST_M:
                k = part[np.argmax(np.abs(off[part]))]
                out.append((int(k), float(off[k]), len(part) * ROW_M))
    return out


def _between(off: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least and the most (N,) that both sides `off` (N, 2) add to a street's width: what
    the scan shows, and in a short gap of it anything between the curbs at its two ends."""
    low, high = np.zeros(len(off)), np.zeros(len(off))
    k = np.arange(len(off))
    for v in off.T:
        at = np.flatnonzero(np.isfinite(v))
        if not len(at):
            return np.full(len(off), np.nan), np.full(len(off), np.nan)
        a = at[np.maximum(np.searchsorted(at, k, "right") - 1, 0)]  # the last one before ...
        b = at[np.minimum(np.searchsorted(at, k), len(at) - 1)]  # ... and the next one
        ends = np.stack([v[a], v[b]])
        gone = ((b - a) * ROW_M > GAP_M) | (a > k) | (b < k)
        low += np.where(gone, np.nan, ends.min(axis=0))
        high += np.where(gone, np.nan, ends.max(axis=0))
    return low, high


def _built_width(
    road, islands, p: np.ndarray, normal: np.ndarray, half: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The width (N,) of the asphalt `road` across the points `p` of a street's middle, and how
    much of that is gutter: along a median the asphalt goes right up to the curb."""
    reach = (half + 4.0)[:, None]
    rays = shapely.linestrings(np.stack([p - normal * reach, p + normal * reach], axis=1))
    parts, at = shapely.get_parts(shapely.intersection(rays, road), return_index=True)
    out = np.full(len(p), np.nan)
    mine = shapely.dwithin(parts, shapely.points(p)[at], 0.3)
    out[at[mine]] = shapely.length(parts[mine])
    gutter = np.zeros(len(p))
    if islands is not None and mine.any():
        for k in (0, -1):
            ends = shapely.get_point(parts[mine], k)
            gutter[at[mine]] += FACE_M * shapely.dwithin(islands, ends, 0.1)
    return out, gutter


def _road(net) -> np.ndarray:
    """The asphalt as it was built, in parts."""
    left, right = (np.asarray(c)[:, [0, 2]] for c in net.route_columns[:2])
    quads = shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))
    quads = shapely.make_valid(quads[~net.masks.hidden])
    road = shapely.union_all([net.polygons["asphalt"], *quads], grid_size=0.001)
    if not net.route_cut.is_empty:
        road = road.difference(net.route_cut)
    return shapely.get_parts(road.buffer(0.03))


def _built_sides(parts, tree, p: np.ndarray, normal: np.ndarray, half: np.ndarray) -> np.ndarray:
    """How far (N, 2) the asphalt `parts` go from the points `p` of a street's middle to the
    left and the right; its nominal `half` where they are open there (a side street)."""
    out = np.stack([half, half], axis=1)
    here = parts[tree.query(shapely.LineString(p).buffer(float(half.max()) + SIDE_REACH_M))]
    if not len(here):
        return out
    here = shapely.union_all(here)
    for k, sign in enumerate((1.0, -1.0)):
        far = half + SIDE_REACH_M
        rays = shapely.linestrings(np.stack([p, p + sign * far[:, None] * normal], axis=1))
        got, at = shapely.get_parts(shapely.intersection(rays, here), return_index=True)
        mine = shapely.dwithin(got, shapely.points(p)[at], 0.1)
        long = shapely.length(got[mine]) - 0.03
        at = at[mine]
        closed = long < far[at] - 0.1
        out[at[closed], k] = long[closed]
    return out


def _street_lines(ctx: Ctx) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, int, bool]]:
    """(middle line, half width, on a bridge, number: 0 the route, then the side roads; a small
    street)."""
    m = ctx.geo.model
    xz, bridge = m.centre[:, [0, 2]], np.asarray(m.bridge, bool)
    shown = ~np.asarray(ctx.net.masks.hidden, bool)  # (free roam: part of its route may not be)
    small = np.zeros(len(shown), bool)
    ids = getattr(ctx.geo, "way_id", None)
    if ids is not None and len(ids) == len(xz):
        ways = ctx.geo.route.ways
        small = np.array([ways.get(int(w), {}).get("highway") in SMALL_CLASSES for w in ids[:-1]])
    lines = []
    for kind in (False, True):
        edge = np.diff(np.concatenate([[False], shown & (small == kind), [False]]).astype(int))
        lines += [(xz[a : b + 1], m.half_width[a : b + 1], bridge[a : b + 1], 0, kind)
                  for a, b in zip(np.flatnonzero(edge > 0), np.flatnonzero(edge < 0), strict=True)
                  if b - a > 2]  # fmt: skip
    return lines + [
        (r.xz, r.model.half_width, np.zeros(len(r.xz), bool), k + 1, r.highway in SMALL_CLASSES)
        for k, r in enumerate(ctx.net.side_roads)
        if r.highway in CLASSES and r.paved and r.length > 2 * CLEAR_M]  # fmt: skip


def _green(net):
    return edge_swings.ndvi(getattr(net, "photo_pixels", None))


def _to_the_curve(mouth: np.ndarray, built: np.ndarray) -> np.ndarray:
    """A `mouth` on to where its corners' curves end: as long as the road still gets narrower
    away from it."""
    out = mouth.copy()
    for step in (1, -1):
        for i in np.flatnonzero(mouth[:-1] != mouth[1:]) + (step > 0):
            k = int(i)
            if not mouth[np.clip(k - step, 0, len(mouth) - 1)]:
                continue
            for _ in range(int(CURVE_MOST_M / ROW_M)):
                j = k + step
                if not (0 <= j < len(mouth) and built[k] - built[j] > CURVE_LEAST):
                    break
                out[k] = True
                k = j
    return out


def curbs_agree(net, at: np.ndarray, reach_m: float) -> bool:
    """Whether the road was built on its real curbs all round `at`: then it really is that wide
    there, be it a crossing built out or the circle at a street's end."""
    from driftmaps.geometry.network import CURB_BACK_M

    full = reach_m + AGREE_BESIDE_M
    none = full + AGREE_BESIDE_M
    (patch,) = net.curbs.patches([(at, none + SCAN_REACH_M + 0.5)])
    if patch is None:
        return False
    edges = read_edges(getattr(net, "photo_pixels", None), built(net, at, none + 14.0), at,
                       CURB_BACK_M, full, none, patch, verges=getattr(net, "verges", None))
    off = [e.seen[np.hypot(*(e.ring - at).T) < full] for e in edges]
    off = np.concatenate(off) if off else np.zeros(0)
    seen = off[np.isfinite(off)]
    if len(seen) <= AGREE_SEEN * max(len(off), 1):
        return False
    return bool(np.mean(np.abs(seen) < AGREE_M) > AGREE_MOST)


def asphalt_agrees(net, at: np.ndarray, reach_m: float) -> bool:
    """The same where the street has no curbs: it was built as wide as its asphalt is."""
    full = reach_m + AGREE_BESIDE_M
    (patch,) = net.curbs.patches([(at, full + 2.0 * edge_swings.END_LOOK_M)])
    if patch is None:
        return False
    off, green = [], _green(net)
    for poly in shapely.get_parts(built(net, at, full + 20.0)):
        for ring in (poly.exterior, *poly.interiors):
            p = edge_swings.every(ring, ROW_M) if ring.length > 4.0 else np.zeros((0, 2))
            near = np.hypot(*(p - at).T) < full
            if near.sum() < 3:
                continue
            t = np.roll(p, -2, axis=0) - np.roll(p, 2, axis=0)
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
            normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
            if shapely.contains_xy(poly, *(p + 0.4 * normal).T).mean() > 0.5:
                normal = -normal
            for a, b in _runs(near):
                off.append(edge_swings.asphalt_ends(patch, p[a:b], normal[a:b], green))
    everywhere = np.concatenate(off) if off else np.zeros(0)
    seen = everywhere[np.isfinite(everywhere)]
    if len(seen) < ENDS_SEEN * max(len(everywhere), 1):
        return False
    # (all along a little farther in: worn edges; the swings are what counts, on either side)
    middle = float(np.median(seen))
    if not ENDS_OFF_M[0] < middle < ENDS_OFF_M[1]:
        return False
    fits = [np.abs(v[np.isfinite(v)] - middle) < ENDS_M for v in off]
    return all(v.mean() > ENDS_AGREE for v in fits if len(v) * ROW_M > RUN_M)


def _bike_lanes(ctx: Ctx, own: int, p: np.ndarray) -> np.ndarray:
    """(N, 2) where the map has a bike lane on the left / right of street `own` at `p`."""
    if own:
        side = ctx.net.side_roads[own - 1]
        tags, along = getattr(side, "tags", {}), getattr(side, "along", True)
        return np.repeat(bike_sides([tags], [along]), len(p), axis=0)
    ids, route = getattr(ctx.geo, "way_id", None), getattr(ctx.geo, "route", None)
    xz = ctx.geo.model.centre[:, [0, 2]]
    if ids is None or route is None or len(ids) != len(xz):
        return np.zeros((len(p), 2), bool)
    dirs = {}
    for e in route.edges:
        dirs.setdefault(int(e.way), int(e.dir))
    ids = [int(w) for w in np.asarray(ids)[cKDTree(xz).query(p)[1]]]
    return bike_sides([route.ways.get(w, {}) for w in ids], [dirs.get(w, 1) > 0 for w in ids])


def street_off_line(ctx: Ctx) -> dict[str, list[dict]]:
    """Roads without curbs whose edge is not where their painted edge line is. (Gravel beside
    it looks like more road, or a bank behind that like its curb.) A bike lane lies outside of
    the line: there the edge is a lane farther out."""
    net = ctx.net
    scan = getattr(net, "curbs", None)
    if scan is None:
        return {}
    parts, hits = _road(net), []
    tree = shapely.STRtree(parts)
    mouths = [x.centre for x in net.intersections]
    mouths += [j.xz for j in getattr(net, "junctions", ())]
    near = cKDTree(np.asarray(mouths, float).reshape(-1, 2)) if mouths else None
    for xz, half, bridge, own, small in _street_lines(ctx):
        xz = np.asarray(xz, float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
        r = np.arange(0.0, s[-1], ROW_M)
        if small or s[-1] < 2.0 * edge_lines.LINE_LONG_M:
            continue
        p = np.stack([np.interp(r, s, xz[:, k]) for k in (0, 1)], axis=1)
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
        normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
        h = np.interp(r, s, np.broadcast_to(half, s.shape))
        sides = _built_sides(parts, tree, p, normal, h)
        if near is not None:  # (between its corners a street is as wide as before and after)
            mouth = near.query(p)[0] < MOUTH_M + h
            sides[mouth] = h[mouth, None]
        free = ~(np.interp(r, s, bridge.astype(float)) > 0.0)
        curbs = read_curbs(scan, p, normal, h + FACE_M, h + FACE_M)
        for side, (line, ground), curb, bike in zip(
            sides.T, edge_lines.read(scan, p, normal), (curbs.left, curbs.right),
            _bike_lanes(ctx, own, p).T, strict=True,
        ):  # fmt: skip
            here = edge_lines.ends_there(line, ground, curb - FACE_M)
            off = line + edge_lines.PAVED_M - side
            with np.errstate(invalid="ignore"):
                lane = (side - line > BIKE_WIDE_M[0]) & (side - line < BIKE_WIDE_M[1])
            off = np.where(bike, np.where(lane, 0.0, line + BIKE_PAVED_M - side), off)
            off = np.where(here, off, np.nan)
            hits += [{**ctx.where(p[i]), "metres": round(d, 1), "length": round(n, 1)}
                     for i, d, n in stretches(off, free) if n >= LINE_RUN_M]  # fmt: skip
    return {"street_off_line": hits} if hits else {}


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    edge = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    return list(zip(np.flatnonzero(edge > 0), np.flatnonzero(edge < 0), strict=True))


def street_width(ctx: Ctx) -> dict[str, list[dict]]:
    """Streets that narrow or bulge for a few metres where the real curbs do not."""
    net = ctx.net
    if net is None or net.urban_bands.get("curb") is None:
        return {}
    parts = _road(net)
    islands = net.polygons.get("islands")
    tree = shapely.STRtree(parts)
    mouths = [x.centre for x in net.intersections]
    mouths += [j.xz for j in getattr(net, "junctions", ())]
    near = cKDTree(np.asarray(mouths, float).reshape(-1, 2)) if mouths else None
    scan, hits = getattr(net, "curbs", None), []
    # (round an intersection `photo_edge` holds each curb against the real one)
    held = [(cKDTree(np.array(at)), far) for signal, far in ((True, FULL_M), (False, SMALL_M[0]))
            if scan is not None and (at := [
                x.centre for x in net.intersections
                if (x.kind == "signal") == signal])]  # fmt: skip
    m = ctx.geo.model
    every = [m.centre[:, [0, 2]], *(r.xz for r in net.side_roads)]
    every = [shapely.segmentize(shapely.LineString(q), 2.0) for q in every]
    every, whose = shapely.get_coordinates(every, return_index=True)
    others = cKDTree(every)
    for xz, half, bridge, own, small in _street_lines(ctx):
        xz = np.asarray(xz, float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
        r = np.arange(0.0, s[-1], ROW_M)
        p = np.stack([np.interp(r, s, xz[:, k]) for k in (0, 1)], axis=1)
        if len(p) < 3:
            continue
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
        h = np.interp(r, s, np.broadcast_to(half, s.shape))
        here = shapely.union_all(parts[tree.query(shapely.LineString(p).buffer(float(h.max())))])
        if islands is not None:  # (its own; not the median beside it)
            on = shapely.LineString(p).buffer(0.8 * float(h.min()), cap_style="flat")
            here = here.union(islands.intersection(on).buffer(0.05))
        built, gutter = _built_width(here, islands, p, np.stack([t[:, 1], -t[:, 0]], axis=1), h)
        mouth = np.zeros(len(p), bool) if near is None else near.query(p)[0] < MOUTH_M + h
        for tree_, far in held:
            mouth |= tree_.query(p)[0] < far
        # Nor beside another street: the other half of a divided road, open to it at a gap.
        for k, q in enumerate(others.query_ball_point(p, float(h.max()) + BESIDE_M)):
            mouth[k] |= bool((whose[q] != own).any())
        mouth |= (r < CUT_M) | (r > r[-1] - CUT_M)  # (where the map ends, half a corner)
        mouth = _to_the_curve(mouth, built)
        width = np.where(mouth | np.isnan(built), 2.0 * h, built)
        found = pinches(width, np.zeros(len(p), bool))
        if not found:
            continue
        wide, thin = np.zeros(len(p), bool), np.zeros(len(p), bool)
        if scan is not None:  # a bus bay, a narrowed crossing: the curbs are there
            half = np.broadcast_to(half, s.shape)
            off = off_curbs(scan, xz, half, _green(net), small)[1][: len(p)]
            low, high = _between(off)
            with np.errstate(invalid="ignore"):
                n = len(off)
                beyond = (width - gutter - 2.0 * h)[:n]
                # (Too wide only where it is wider than they are, too narrow where narrower.)
                wide[:n] = beyond < high + 0.6 * PINCH_M
                thin[:n] = beyond > low - 0.6 * PINCH_M
            wide, thin = (median_filter(x.astype(np.uint8), 9, mode="nearest") > 0
                          for x in (wide, thin))  # fmt: skip
        on_deck = np.interp(r, s, bridge.astype(float)) > 0.0
        hits += [{**ctx.where(p[i]), "metres": round(d, 1), "length": round(n, 1)}
                 for sign, real in ((1.0, wide), (-1.0, thin))
                 for i, d, n in pinches(width, real | on_deck | mouth) if d * sign > 0.0
                 if scan is None or not (curbs_agree(net, p[i], 0.5 * n)
                                         or asphalt_agrees(net, p[i], 0.5 * n))]  # fmt: skip
    return {"street_pinch": hits} if hits else {}


def street_gap(ctx: Ctx) -> dict[str, list[dict]]:
    """Streets and lanes that are not paved in their own middle for a few metres."""
    net = ctx.net
    if net is None or not net.side_roads:
        return {}
    parts = [*_road(net), *(shapely.get_parts(net.polygons["islands"])
                            if net.polygons.get("islands") is not None else ())]  # fmt: skip
    parts = np.array([p for p in parts if not p.is_empty], object)
    tree, hits = shapely.STRtree(parts), []
    for r in net.side_roads:
        if not r.paved or r.length < 2 * GAP_PAVED_M:
            continue
        line = shapely.LineString(r.xz)
        s = np.arange(GAP_PAVED_M, r.length - GAP_PAVED_M + 0.01, ROW_M)
        p = shapely.line_interpolate_point(line, s)
        on = np.zeros(len(p), bool)
        on[tree.query(p, predicate="intersects")[0]] = True
        where = shapely.get_coordinates(p)
        runs, count = label(~on)
        for k in range(1, count + 1):
            g = np.flatnonzero(runs == k)
            if len(g) * ROW_M >= GAP_PAVED_M:
                hits.append({**ctx.where(where[g[len(g) // 2]]), "length": len(g) * ROW_M})
    return {"street_gap": hits} if hits else {}


def street_edge(ctx: Ctx) -> dict[str, list[dict]]:
    net = ctx.net
    scan = getattr(net, "curbs", None)
    curbed = net.urban_bands.get("curb") if net is not None else None
    if scan is None or curbed is None or curbed.is_empty:
        return {}
    # `photo_edge` looks round the intersections: all that it leaves is looked at here. (30 m from
    # all of them, half of the curbs near small ones were seen by nobody.)
    at = [([x.centre for x in net.intersections if (x.kind == "signal") == signal], far)
          for signal, far in ((True, FULL_M), (False, SMALL_M[0]))]  # fmt: skip
    trees = [(cKDTree(np.array(p, float)), far) for p, far in at if p]
    lines = _street_lines(ctx)
    hits, metres, lost = [], [], []
    shapely.prepare(curbed)
    green, parts = _green(net), _road(net)
    asphalt = shapely.STRtree(parts)
    verges = getattr(net, "verges", None)
    for xz, half, bridge, _, small in lines:
        xz = np.asarray(xz, float)
        p, off = off_curbs(scan, xz, half, green, small)
        # What counts is where the asphalt ended, not how wide the street was meant to be.
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
        normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
        meant = np.interp(np.arange(len(p)) * ROW_M, s, np.broadcast_to(half, s.shape))
        side = _built_sides(parts, asphalt, p, normal, meant)
        off = off + meant[:, None] - side
        lost += [{**ctx.where(p[i]), "length": n}
                 for i, n in _on_grass(scan, p, normal, meant, green)
                 if not bridge.any() or cKDTree(xz[bridge]).query(p[i])[0] > 15.0]  # fmt: skip
        if verges is not None and not verges.is_empty:
            # (an edge line with a shoulder: what the scan has behind that is the lawn's bank)
            for k, sign in enumerate((1.0, -1.0)):
                edge = shapely.points(p + sign * side[:, k, None] * normal)
                off[shapely.dwithin(verges, edge, OFF_M), k] = 0.0
        if not small and green is not None:  # (a road over the grass, without any curb)
            for k, lawn in enumerate(read_lawns(scan, p, normal, green, LAWN_MOST_M)):
                with np.errstate(invalid="ignore"):
                    over = np.isnan(off[:, k]) & (side[:, k] > lawn + LAWN_OVER_M)
                off[over, k] = (lawn - side[:, k])[over]
        free = np.ones(len(p), bool)
        for tree, far in trees:
            free &= tree.query(p)[0] > far
        if bridge.any():
            free &= cKDTree(xz[bridge]).query(p)[0] > 15.0
        free &= shapely.dwithin(curbed, shapely.points(p), 16.0)
        for k in (0, 1):
            v = off[:, k]
            metres.append(v[free & np.isfinite(v)])
            hits += [{**ctx.where(p[i]), "metres": round(d, 1), "length": n}
                     for i, d, n in stretches(v, free)]  # fmt: skip
    a = np.abs(np.concatenate(metres)) if metres else np.zeros(0)
    if len(a):
        ctx.info["street_edge"] = {"median_m": round(float(np.median(a)), 2),
                                   "within": round(float((a <= 0.5).mean()), 3),
                                   "km": round(len(a) * ROW_M / 1000.0, 2)}  # fmt: skip
    found = {"street_off_curb": hits, "street_on_grass": lost}
    return {k: v for k, v in found.items() if v}


def _on_grass(scan, p, normal, half, green) -> list[tuple[int, float]]:
    """(middle row, metres long) of the stretches of a street that lie beside the real one."""
    step = int(round(2.0 / ROW_M))
    off = np.arange(-ASIDE_M, ASIDE_M + 0.5, 1.0)
    share = on_asphalt(scan, p[::step], normal[::step], half[::step], off, green)
    share = median_filter(np.nan_to_num(share, nan=0.5), (5, 1), mode="nearest")
    # (below a tree nothing looks like asphalt: only where the street is seen beside it)
    rows = np.flatnonzero((share[:, len(off) // 2] < ON_GRASS) & (share.max(axis=1) > ON_ROAD))
    parts = np.split(rows, np.flatnonzero(np.diff(rows) > 2) + 1)
    return [(int(g[len(g) // 2]) * step, len(g) * 2.0)
            for g in parts if len(g) * 2.0 >= ON_GRASS_M]  # fmt: skip


def edge_swing(ctx: Ctx) -> dict[str, list[dict]]:
    """Bulges and dents of the road's edge that no real curb has, and curbs that are not laid
    as curbs are: in straight lines and arcs. Not where the same pavement goes on beyond it."""
    net = ctx.net
    scan = getattr(net, "curbs", None)
    curbed = net.urban_bands.get("curb") if net is not None else None
    if scan is None or curbed is None or curbed.is_empty:
        return {}
    islands = net.polygons.get("islands")
    road = shapely.union_all([*_road(net), *([] if islands is None else [islands])])
    joints = [x.centre for x in net.intersections]
    joints += [j.xz for j in getattr(net, "junctions", ())]
    ends = edge_swings.road_ends(ctx.geo.model.centre[:, [0, 2]], net.side_roads, joints)
    green = _green(net)
    found = [f for f in edge_swings.find(road, scan, green, ends)
             if (patch := scan.patch(f.middle, f.half_m + 5.0)) is None
             or not edge_swings.same_ground(patch, f.p, f.out, green)]  # fmt: skip
    hits = [{**ctx.where(f.middle), "metres": round(f.deep, 1), "length": round(2 * f.half_m, 1)}
            for f in found if not f.jog]  # fmt: skip
    steps = [{**ctx.where(f.middle), "metres": round(f.deep, 1)} for f in found if f.jog]
    uneven = [{**ctx.where(w.at), "metres": round(w.off_m, 2)}
              for w in edge_swings.wobbles(road, ends, islands) if w.off_m > WOBBLE_M]  # fmt: skip
    found = (("edge_swing", hits), ("edge_step", steps), ("edge_wobble", uneven))
    return {k: v for k, v in found if v}
