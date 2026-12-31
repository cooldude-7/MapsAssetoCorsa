"""The outline of an intersection's asphalt, drawn onto the edge the aerial photo shows.

The outline as built (roads of a width, corners of a radius) is within a few metres of the real
one. Every half metre along it the photo is read across: where the ground stops looking like
this road's asphalt is the real edge. The moves are then smoothed along the outline, so a parked
car or a shadow pulls nothing and no kink can come of it; where the photo shows no edge (trees, a
paved lot next to it) the outline goes on between the places where it does."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import shapely
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from driftmaps.geometry.clip import only_areas
from driftmaps.geometry.corner_photo import like_road_here
from driftmaps.geometry.curb_line import as_laid
from driftmaps.geometry.curb_scan import Patch, curbness, steps

ALONG_M = 0.5
HAIR_M = 0.12
ACROSS_M = 0.15
REACH_M = 4.0  # the real edge is this near the built one
FULL_M, NONE_M = 30.0, 46.0  # how far from the middle of a big intersection the edges move ...
SMALL_M = (16.0, 36.0)  # ... and of a small one
INSIDE_M = 3.3
AVERAGE_M = 2.5
SURE = 0.75  # as much of a profile agrees with one edge
UNCLEAR = 0.5  # ... and with this little it says nothing
PHOTO_CELLS = 20.0  # so many cells of the photo weigh as much as one sure curb of the scan
PHOTO_BESIDE_SCAN = 0.15  # the photo's part where there is a scan
PASSED = 1.5  # to lie behind a curb that the scan has
CURB_SURE = 0.2
HOLE_AT = np.arange(-3.0, 0.5, 0.3)  # metres across: a parked car
HOLE_BESIDE_M = 1.5
ISLAND_LESS = 0.6
NOTCH_WIDE_M, NOTCH_DEEP_M = 2.0, 0.45  # (a square corner is 0.41 "deep")
NOTCH_MOST_M2 = 1.5  # bigger: a lane that tapers off, the tip of the grass between two roads
AGAIN_M = 0.3  # edges that moved more are measured again from where they are ...
TIMES = 3  # ... this often at most
CURB_TOP_M = 0.22  # the step is the curb's face, its top is behind it
SCAN_REACH_M = 5.5
SHIFT_COST = 0.15  # per step of `ACROSS_M` sideways within `ALONG_M`
HOME_COST = 0.015  # per metre from the edge as built
HOLD = 0.02  # against moving a curb without a reason
HOLD_END = 30.0  # ... and where the intersection ends
VERGE_M, ALONGSIDE = 1.6, 0.12  # an edge this near a verge, and hardly turning from it
BARE_LONG_M, BARE_IN_M = 30.0, (6.0, 3.5)  # a side without a curb: looked at so far along, inside
CURBED, BARE_SEEN = 0.45, 0.3  # shares of it with a curb (at most), with the ground's edge
SAME_M, UNSURE, GRASS_NEAR = 0.45, 0.1, 0.15
VERGE_BACK_M, VERGE_ON_M, STRAIGHT = 10.0, 30.0, 0.97  # (cosine: 14 degrees)
SOFT = 0.5
ROAD_IN_M, ROAD_LONG_M = (2.5, 5.5), 15.0  # what the road itself looks like, for comparison
OPEN_M = 9.0  # an edge with more road this close behind it is a median's


@dataclass
class Edge:
    """Points along one ring of the outline, their outward normals and moves in metres."""

    ring: np.ndarray
    normal: np.ndarray
    seen: np.ndarray  # where the photo has the edge, along `normal`; NaN unsure
    move: np.ndarray
    soft: np.ndarray  # where that is no curb, but where grass begins
    grassy: np.ndarray  # where the ground just inside the outline is grass: that is no road


def _normals(p: np.ndarray, poly: shapely.Polygon) -> np.ndarray:
    t = np.roll(p, -3, axis=0) - np.roll(p, 3, axis=0)
    t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    inside = shapely.contains_xy(poly, *(p + 0.4 * n).T).mean() > 0.5
    return -n if inside else n


def _back_home(p: np.ndarray, normal: np.ndarray, first: shapely.Geometry, reach: float):
    """(N,) how far from `p` along `normal` the outline `first`, or line, runs; NaN where it
    does not."""
    ray = shapely.linestrings(np.stack([p - reach * normal, p + reach * normal], axis=1))
    cut = shapely.intersection(ray, first.boundary if first.area else first)
    at, k = shapely.get_coordinates(cut, return_index=True)
    out = np.full(len(p), np.nan)
    d = ((at - p[k]) * normal[k]).sum(axis=1)
    for i in np.argsort(-np.abs(d)):  # (the nearest comes last)
        out[k[i]] = d[i]
    return out


def best_path(score: np.ndarray) -> np.ndarray:
    """The column per row of `score` (N, K), rows round a closed ring, that together score most
    while the column changes by at most one from row to row, each change at a price. So the edge
    moves sideways no faster than a real curb does: past a parked car there is no time to swing
    out to its side and back."""
    n, k = score.shape
    twice = np.concatenate([score, score])
    came = np.zeros((2 * n, k), np.int8)
    total = twice[0].copy()
    low = np.full(1, -np.inf)
    for r in range(1, 2 * n):
        from_ = np.stack([np.concatenate([low, total[:-1]]) - SHIFT_COST, total,
                          np.concatenate([total[1:], low]) - SHIFT_COST])  # fmt: skip
        step = from_.argmax(axis=0)
        came[r] = step - 1
        total = from_[step, np.arange(k)] + twice[r]
    at = np.empty(2 * n, int)
    at[-1] = int(total.argmax())
    for r in range(2 * n - 1, 0, -1):
        at[r - 1] = at[r] + came[r, at[r]]
    half = n // 2  # (the middle: its ends know what comes before and after)
    return np.roll(at[half : half + n], half)


def read_edges(
    sample: Callable[[np.ndarray], np.ndarray] | None, asphalt: shapely.Geometry, centre,
    behind_m: float, full_m: float = FULL_M, none_m: float = NONE_M, scan: Patch | None = None,
    first: shapely.Geometry | None = None, verges: shapely.Geometry | None = None,
) -> list[Edge]:  # fmt: skip
    """The outer edges of the `asphalt` round `centre` and how far each has to move.
    `behind_m`: gutter and curb, which the photo's edge includes and the asphalt does not.
    Up to `full_m` from the centre an edge moves all the way, from `none_m` on not at all.
    `first`: the asphalt before it was moved at all; where nothing is seen its edge counts.
    `scan`: the laser's ground there; its curbs count, the photo helps where it has none.
    `verges`: where edges without a curb were seen along the road; built from that, they stay."""
    centre = np.asarray(centre, float)
    alike = _alike_grid(sample, asphalt, centre, full_m, none_m) if sample is not None else None
    if alike is None and scan is None:
        return []
    reach = REACH_M if scan is None else SCAN_REACH_M
    across = np.arange(-reach, reach + 0.5 * ACROSS_M, ACROSS_M)
    out = []
    for poly in shapely.get_parts(asphalt):
        if poly.geom_type != "Polygon" or poly.length < 20.0:
            continue
        ring = shapely.LineString(poly.exterior.coords)
        n = int(ring.length / ALONG_M)
        p = shapely.get_coordinates(
            shapely.line_interpolate_point(ring, np.arange(n) * ring.length / n)
        )
        normal = _normals(p, poly)
        far = np.hypot(*(p - centre).T)
        # A median's edge, or a road's cut end, is not the curb.
        ray = shapely.linestrings(np.stack([p + 0.3 * normal, p + OPEN_M * normal], axis=1))
        shut = shapely.intersects(asphalt, ray) | (far > none_m)
        score, seen, sure = np.zeros((n, len(across))), np.full(n, np.nan), np.zeros(n)
        if alike is not None:
            score, seen, sure = _by_photo(alike, p, normal, centre, none_m, across, shut)
            seen -= behind_m
        if scan is not None:
            # A car leaves a hole in the scan, and in the photo its side looks like the edge.
            hole = np.isnan(scan.heights(p[:, None] + normal[:, None] * HOLE_AT[None, :, None]))
            score *= PHOTO_BESIDE_SCAN * ~_wider(hole.any(axis=1))[:, None]
            rise = steps(scan.heights, p, normal, across, _along)
            curb = curb_of_road(rise)
            curb[shut] = 0.0
            score += curb - PASSED * behind_curb(rise)
        if (sure > 0.0).sum() * ALONG_M < 8.0 and scan is None:
            continue
        known, verge = np.zeros(n, bool), np.full(n, np.nan)
        soft, grassy = np.zeros(n, bool), np.zeros(n, bool)
        if verges is not None and not verges.is_empty:
            verge = _back_home(p, normal, verges, VERGE_M)
            turn = np.abs(np.roll(verge, -2) - np.roll(verge, 2)) / (4 * ALONG_M)
            known = np.nan_to_num(turn, nan=1.0) < ALONGSIDE  # (not a corner that leaves it)
            score[known] = -np.abs(across - behind_m)
        path = best_path(score - HOME_COST * np.abs(across))
        want = across[path] + 0.5 * ACROSS_M - behind_m
        if scan is not None:
            near = curb[
                np.arange(n)[:, None], np.clip(path[:, None] + [-1, 0, 1], 0, len(across) - 1)
            ]
            there = near.max(axis=1) > CURB_SURE
            if there.sum() * ALONG_M < 8.0 and (sure > 0.0).sum() * ALONG_M < 8.0:
                continue
            step = across[path] - (behind_m - CURB_TOP_M)
            there &= ~_grass_before(scan, sample, asphalt, p, normal, step)
            grassy = _grassy(scan, sample, asphalt, p, normal)
            grass, bare = _bare_sides(scan, sample, asphalt, p, normal, shut, there)
            with np.errstate(invalid="ignore"):  # (a wall behind the sidewalk is no curb)
                there &= ~bare | (step - _between(grass) < SAME_M)
            want = np.where(there, step, want)
            sure = np.where(_wider(hole.any(axis=1)), 0.0, 0.3 * sure)
            seen, sure = np.where(there, step, np.nan), np.where(there, 1.0, sure)
            line = _on_to_the_corner(p, normal, verge, known, grass, there)
            soft = bare & np.isfinite(grass) & ~there & np.isnan(line)
            want, seen = (np.where(soft, grass - behind_m, v) for v in (want, seen))
            sure = np.where(soft, SOFT, np.where(bare & ~there, np.minimum(sure, UNSURE), sure))
            on = np.isfinite(line)
            want, seen, sure = (np.where(on, a, v) for a, v in ((line, want), (line, seen),
                                                                (1.0, sure)))  # fmt: skip
        want, seen = np.where(known, 0.0, want), np.where(known, verge, seen)
        sure = np.where(known, 1.0, sure)
        home = np.zeros(n) if first is None else _back_home(p, normal, first, 2 * reach)
        near = np.clip((none_m - far) / (none_m - full_m), 0.0, 1.0)
        hold = np.where(np.isfinite(home), HOLD, 0.0) + HOLD_END * (1.0 - near) ** 5
        move = as_laid(want, np.minimum(2.0 * near, 1.0) * sure, p, normal, ring.length / n,
                       home=np.nan_to_num(home), hold=hold)  # fmt: skip
        move[far > none_m] = 0.0
        out.append(Edge(p, normal, seen, np.clip(move, -reach, reach), soft & ~known, grassy))
    return out


def _grassy(scan, sample, asphalt, p, normal) -> np.ndarray:
    """(N,) whether the ground just inside the outline is grass; also in the middle of a lawn
    that was paved as a whole."""
    from driftmaps.geometry.street_curbs import GRASS, GRASS_GREEN, GRASS_IN

    out = _grass_before(scan, sample, asphalt, p, normal, np.zeros(len(p)))
    if sample is None:
        return out
    x0, z0, x1, z1 = asphalt.bounds
    grid = np.stack(np.meshgrid(np.arange(x0, x1), np.arange(z0, z1)), axis=-1).reshape(-1, 2)
    grid = grid[shapely.contains_xy(asphalt, *grid.T)]
    at = p[:, None] - normal[:, None] * np.linspace(GRASS_IN[1], GRASS_IN[0], 6)[None, :, None]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        light = np.nanmean(scan.lights(at), axis=1) / np.nanmedian(scan.lights(grid))
        leaf = np.nanmean(_green(sample(at.reshape(-1, 2))).reshape(at.shape[:2]), axis=1)
        return out | ((light > GRASS) & (leaf > GRASS_GREEN))


def _grass_before(scan, sample, asphalt, p, normal, step) -> np.ndarray:
    """(N,) whether the ground in front of a step is not the road's: that step is a bank or a
    garden's wall behind the verge, not the curb."""
    from driftmaps.geometry.street_curbs import GRASS, GRASS_ALONE, GRASS_GREEN, GRASS_IN

    inside = np.arange(-GRASS_IN[0], -GRASS_IN[1] + 0.01, 0.2)
    at = p[:, None] + normal[:, None] * (step[:, None] + inside)[..., None]
    road = p[:, None] - normal[:, None] * np.linspace(*ROAD_IN_M, 6)[None, :, None]
    on = shapely.contains_xy(asphalt, road[..., 0], road[..., 1])
    size = int(ROAD_LONG_M / ALONG_M)

    def level(v, k):  # the mean along the edge of what is known
        know = np.isfinite(v)
        few = uniform_filter1d(know.mean(axis=1), k, mode="wrap")
        v = uniform_filter1d(np.where(know, v, 0.0).mean(axis=1), k, mode="wrap")
        return np.where(few > 0.1, v / np.maximum(few, 1e-9), np.nan)

    with np.errstate(invalid="ignore"):
        ratio = level(scan.lights(at), int(AVERAGE_M / ALONG_M))
        ratio /= level(np.where(on, scan.lights(road), np.nan), size)
        out = ratio > GRASS_ALONE
        if sample is not None:
            leaf = level(_green(sample(at.reshape(-1, 2))).reshape(at.shape[:2]),
                         int(AVERAGE_M / ALONG_M))  # fmt: skip
            # (a parking lane of new asphalt or a bus stop's concrete shines as bright, and has
            # its curb; the sidewalk behind a verge has the verge before and after it)
            grass = (ratio > GRASS) & (leaf > GRASS_GREEN)
            many = uniform_filter1d(grass.astype(float), int(BARE_LONG_M / ALONG_M), mode="wrap")
            out = grass | (out & (many > GRASS_NEAR))
    return out


def _bare_sides(scan, sample, asphalt, p, normal, shut, there) -> tuple[np.ndarray, np.ndarray]:
    """Where the asphalt ends without a curb: (how far out the ground beside it begins, NaN: not
    seen; which points of the outline lie on such a side)."""
    from driftmaps.geometry.street_curbs import LAWN_ALONE, LAWN_LIGHT, read_lawn

    n = len(p)
    grass, bare = np.full(n, np.nan), np.zeros(n, bool)
    first = int(np.argmax(shut)) if shut.any() else 0
    order = np.roll(np.arange(n), -first)
    ends = np.flatnonzero(np.diff(np.r_[1, shut[order].astype(int), 1]))
    size = int(BARE_LONG_M / ALONG_M)
    green = None if sample is None else (lambda q: _green(sample(q)))
    for a, b in ends.reshape(-1, 2):
        k = order[a:b]
        share = uniform_filter1d(there[k].astype(float), size, mode="reflect")
        if len(k) < size // 2 or share.min() > CURBED:
            continue
        got = np.full(len(k), np.nan)
        # (from farther in, where the road is that wide; by the scan alone under trees)
        for leaf, deep in product(dict.fromkeys((green, None)), BARE_IN_M):
            light = LAWN_ALONE if leaf is None else LAWN_LIGHT
            at = p[k] - deep * normal[k]
            road = shapely.contains_xy(asphalt, *at.T)
            if road.any():
                now = np.where(road, read_lawn(scan, at, normal[k], leaf, light) - deep, np.nan)
                got = np.where(np.isfinite(got), got, now)
        seen = uniform_filter1d(np.isfinite(got).astype(float), size, mode="reflect")
        grass[k] = got
        bare[k] = (share < CURBED) & (seen > BARE_SEEN)
    return grass, bare


def _on_to_the_corner(p, normal, verge, known, grass, curb) -> np.ndarray:
    """The street's edge can be a line with a flush shoulder up to the grass: where that is no
    longer `known` near an intersection, it goes straight on until the corner begins, a `curb`
    is seen or the `grass` comes nearer. How far out that is (N,), NaN: elsewhere."""
    n, out = len(p), np.full(len(p), np.nan)
    if not known.any() or known.all():
        return out
    at = p + normal * verge[:, None]
    for way in (1, -1):
        for k in np.flatnonzero(known & ~np.roll(known, -way)):
            back = (k - way * np.arange(int(VERGE_BACK_M / ALONG_M))) % n
            back = back[np.cumprod(known[back]) > 0]
            if len(back) * ALONG_M < 0.4 * VERGE_BACK_M:
                continue
            t = at[k] - at[back[-1]]
            t /= max(float(np.hypot(*t)), 1e-9)
            side = np.array([t[1], -t[0]])
            side *= np.sign(side @ normal[k])
            for j in range(1, int(VERGE_ON_M / ALONG_M)):
                i = (k + way * j) % n
                turn = float(normal[i] @ side)
                off = float((at[k] - p[i]) @ side) / max(turn, 0.1)
                if known[i] or curb[i] or turn < STRAIGHT or grass[i] < off - SAME_M:
                    break
                out[i] = off
    return out


def _green(px: np.ndarray) -> np.ndarray:
    px = np.asarray(px, float)
    if px.shape[1] < 4:
        return np.full(len(px), np.nan)
    return (px[:, 3] - px[:, 0]) / (px[:, 3] + px[:, 0] + 1e-3)


def _between(v: np.ndarray) -> np.ndarray:
    on = np.isfinite(v)
    k = np.arange(len(v))
    return np.interp(k, k[on], v[on], period=len(v)) if on.any() else v


def _along(a: np.ndarray) -> np.ndarray:
    return uniform_filter1d(a, int(AVERAGE_M / ALONG_M), axis=0, mode="wrap")


def _wider(mask: np.ndarray) -> np.ndarray:
    k = int(HOLE_BESIDE_M / ALONG_M)
    return maximum_filter1d(mask.astype(np.uint8), 2 * k + 1, mode="wrap") > 0


def curb_of_road(rise: np.ndarray) -> np.ndarray:
    """0-1 per place of `curb_scan.steps`: a curb up from the road. One that the ground comes
    down from again is a median's or an island's far side, and counts for less."""
    down = curbness(-rise)
    later = np.cumsum(down[:, ::-1], axis=1)[:, ::-1]
    return curbness(rise) * (1.0 - ISLAND_LESS * np.minimum(later, 1.0))


def behind_curb(rise: np.ndarray) -> np.ndarray:
    """0-1: whether a place lies up behind a curb, seen from inside the road."""
    up, down = curbness(rise), curbness(-rise)
    out, now = np.zeros(rise.shape), np.zeros(len(rise))
    late = 4  # columns: the step itself is not behind it
    for k in range(late, rise.shape[1]):
        now = np.clip(now + up[:, k - late] - down[:, k - late], 0.0, 1.0)
        out[:, k] = now
    return out


def _alike_grid(sample, asphalt, centre, full_m: float, none_m: float) -> np.ndarray | None:
    """How much the photo looks like this road, on a grid of `ACROSS_M` round `centre`."""
    ax = np.arange(-none_m - REACH_M, none_m + REACH_M, ACROSS_M)
    gx, gz = np.meshgrid(ax + centre[0], ax + centre[1])
    px = np.asarray(sample(np.stack([gx.ravel(), gz.ravel()], axis=1)), float)
    px = px.reshape(len(ax), len(ax), -1)
    if np.isfinite(px[..., 0]).mean() < 0.95:
        return None
    px = np.nan_to_num(px)
    # (well inside: a road built too wide has the sidewalk along its edges)
    core = asphalt.buffer(-INSIDE_M).intersection(shapely.Point(centre).buffer(full_m))
    band = asphalt.boundary.intersection(shapely.Point(centre).buffer(none_m)).buffer(REACH_M + 1.0)
    return like_road_here(px, shapely.contains_xy(core, gx, gz), shapely.contains_xy(band, gx, gz))


def _by_photo(alike, p, normal, centre, none_m, across, shut):
    """For points `p` of the outline: (score per place `across` it, the edge itself or NaN, how
    sure the photo is of it, 0-1)."""
    n = len(alike)
    q = p[:, None] + normal[:, None] * across[None, :, None]
    ij = np.floor((q - centre + none_m + REACH_M) / ACROSS_M).astype(int)
    ok = ((ij >= 0) & (ij < n)).all(axis=2)
    ij = np.clip(ij, 0, n - 1)
    raw = np.where(ok, alike[ij[..., 1], ij[..., 0]], 0.0)
    a = _along(raw)
    c = np.cumsum(a, axis=1)
    score = 2.0 * c - c[:, -1:]
    k = score.argmax(axis=1)
    best = np.take_along_axis(score, k[:, None], 1)[:, 0]
    best /= np.maximum(np.abs(a).sum(axis=1), 1e-6)
    shut = shut | ~ok.all(axis=1)
    sure = (best > SURE) & (k > 3) & (k < len(across) - 4) & ~shut
    seen = np.where(sure, across[k] + 0.5 * ACROSS_M, np.nan)
    c = np.cumsum(raw, axis=1)
    clear = np.where(shut, 0.0, np.clip((best - UNCLEAR) / (SURE - UNCLEAR), 0.0, 1.0))
    clear[(k <= 3) | (k >= len(across) - 4)] = 0.0  # (a paved lot beside it: no edge at all)
    return clear[:, None] * (2.0 * c - c[:, -1:]) / PHOTO_CELLS, seen, clear


def redrawn(
    asphalt: shapely.Geometry, edges: list[Edge]
) -> tuple[shapely.Geometry, shapely.Geometry]:
    """(what is added to the `asphalt`, what is taken off it) by the edges' moves."""
    more, less = [], []
    for e in edges:
        q = e.ring + e.normal * e.move[:, None]
        a, b = np.concatenate([e.ring, e.ring[:1]]), np.concatenate([q, q[:1]])
        m = np.concatenate([e.move, e.move[:1]])
        strips = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))
        strips = shapely.make_valid(strips)
        size = 0.5 * (m[:-1] + m[1:])
        more += list(strips[size > 0.02])
        less += list(strips[size < -0.02])
    grow = shapely.union_all(more).buffer(0.02).buffer(-0.01) if more else shapely.Polygon()
    cut = shapely.union_all(less) if less else shapely.Polygon()
    # On a millimetre grid: the strips' edges all but coincide with the asphalt's.
    asphalt, grow, cut = (_flat(g) for g in (asphalt, grow, cut))
    added = grow.difference(asphalt)
    taken = cut.buffer(0.02).difference(grow).intersection(asphalt)
    # (no hair of the old edge stays behind: the strips cut its corners)
    left = asphalt.intersection(cut.buffer(HAIR_M)).difference(taken)
    if not left.is_empty:
        body = asphalt.difference(taken).buffer(-HAIR_M).buffer(1.2 * HAIR_M)
        taken = taken.union(left.difference(body))
    return _flat(added), only_areas(_flat(taken).buffer(0.01))  # (past the grid's rounding)


def notches(road: shapely.Geometry) -> tuple[list[shapely.Polygon], list[shapely.Polygon]]:
    """(spurs of the `road`, dents in it) too narrow for any road or curb: what is left where
    pieces of an intersection do not meet well. Islands' holes are to be filled before."""
    r = NOTCH_WIDE_M / 2.0
    opened, closed = road.buffer(-r).buffer(r), road.buffer(r).buffer(-r)
    spurs = [p for p in shapely.get_parts(only_areas(road.difference(opened.buffer(0.01))))
             if _deep(p, opened)]  # fmt: skip
    dents = [p for p in shapely.get_parts(only_areas(closed.difference(road.buffer(0.01))))
             if _deep(p, closed.boundary)]  # fmt: skip
    return spurs, dents


def _deep(piece: shapely.Polygon, base: shapely.Geometry) -> bool:
    if piece.area > NOTCH_MOST_M2:
        return False
    at = shapely.points(shapely.get_coordinates(piece.exterior))
    return bool(len(at)) and float(shapely.distance(at, base).max()) > NOTCH_DEEP_M


def _flat(g: shapely.Geometry) -> shapely.Geometry:
    return only_areas(shapely.set_precision(only_areas(shapely.make_valid(g)), 0.001))
