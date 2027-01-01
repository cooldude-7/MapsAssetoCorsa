"""The curbs of a raised median, followed in the laser scan from one end to the other.

Near an intersection `curb_scan.standing` finds what stands on the road as a whole. Along a
street that is too much to ask: a low or planted median falls apart in it. But where a median is
known, each of its curbs is one long step in the ground, clear once averaged along the street,
however low it is. The sides move, and where the ground is flat for a while (a driveway's
opening) the median is cut; it is never taken away as a whole here."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.signal import savgol_filter

from driftmaps.geometry.curb_scan import CurbScan

ROW_M, COL_M = 0.5, 0.1
LONG_M = 14.0  # a shorter one is an island
AVERAGE_M = 2.0  # (sigma) along the street
REACH_M = 1.5  # a curb is so near the side as drawn
INSIDE_M, OUTSIDE_M = (0.1, 0.4), (0.1, 0.4)
STEP_M = 0.045
LANE_STEP_M = 0.07  # a curb farther in than that: a lane was drawn as median
THIN_M = 0.5  # no median is thinner
FAR_COST = 0.012  # metres of step per metre from where the side was drawn
FOOT_M = 0.12  # from the middle of the step to the curb's foot
SEEN_SHARE = 0.4  # of the rows round a place
SEEN_M = 30.0
SMOOTH_M = 12.0
PIECE_M = 60.0
ROUND_M = 0.5
END_ROWS = 4  # metres
NOSE_WIDTHS, NOSE_MORE_M = 1.2, 1.0  # so long an end of a median is round or pointed
NOSE_OFF_M = 0.35
BLEND_M = 6.0
GAP_M, GAP_LEAST_M = 30.0, 0.3  # two medians with no more between them may be one
UP_M = 0.05
FLAT_M, OPEN_LEAST_M, OPEN_MOST = 0.035, 2.5, 0.6  # an opening: so flat, so long; not the most
PART_LEAST_M2 = 2.0
OPEN_MORE_M = 2.0  # the averaging along the street hides that much of each of its ends


def _axis(p: shapely.Polygon) -> np.ndarray | None:
    """The middle line (N, 2) of a long thin shape, every `ROW_M`, from end to end."""
    ring = np.asarray(shapely.segmentize(p.exterior, 1.0).coords)[:-1]
    if len(ring) < 12:
        return None
    a = int(np.argmax(np.hypot(*(ring - ring.mean(axis=0)).T)))
    b = int(np.argmax(np.hypot(*(ring - ring[a]).T)))
    a, b = sorted((a, b))
    one, two = ring[a : b + 1], np.concatenate([ring[b:], ring[: a + 1]])
    if len(one) < 4 or len(two) < 4:
        return None
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(one, axis=0).T))])
    if s[-1] < LONG_M:
        return None
    side = shapely.LineString(two)
    at = np.stack([np.interp(np.arange(0.0, s[-1], 1.0), s, one[:, k]) for k in (0, 1)], axis=1)
    across = shapely.get_coordinates(
        shapely.line_interpolate_point(side, shapely.line_locate_point(side, shapely.points(at))))
    mid = gaussian_filter1d(0.5 * (at + across), 3.0, axis=0, mode="nearest")
    # (`a` and `b` are corners: the last metres go straight on to where the shape ends)
    mid = mid[END_ROWS:-END_ROWS]
    for k, end in ((0, a), (-1, b)):
        way = mid[k] - mid[END_ROWS if k == 0 else -1 - END_ROWS]
        way /= max(np.hypot(*way), 1e-9)
        more = mid[k] + way * max(float((ring[end] - mid[k]) @ way), 0.0)
        mid = np.concatenate([[more], mid] if k == 0 else [mid, [more]])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(mid, axis=0).T))])
    r = np.arange(0.0, s[-1] + 1e-6, ROW_M)
    return np.stack([np.interp(r, s, mid[:, k]) for k in (0, 1)], axis=1)


def _normals(line: np.ndarray) -> np.ndarray:
    t = np.gradient(gaussian_filter1d(line, 4.0, axis=0, mode="nearest"), axis=0)
    t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
    return np.stack([t[:, 1], -t[:, 0]], axis=1)


def _heights(scan: CurbScan, line: np.ndarray, normal: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The ground (N, M) at `d` metres beside every point of the `line`, averaged along it."""
    q = line[:, None] + d[None, :, None] * normal[:, None]
    out = np.full(q.shape[:2], np.nan)
    size = int(PIECE_M / ROW_M)
    for a in range(0, len(line), size):
        part = q[a : a + size]
        lo, hi = part.min(axis=(0, 1)), part.max(axis=(0, 1))
        path = line[a : a + size]
        path = shapely.LineString(path) if len(path) > 1 else shapely.Point(path[0])
        patch = scan.patch(0.5 * (lo + hi), 0.5 * float((hi - lo).max()) + 1.0,
                           path.buffer(float(np.abs(d).max()) + 1.0))  # fmt: skip
        if patch is not None:
            out[a : a + size] = patch.heights(part)
    # (level along the street first: its slope would blur the steps' heights, not their places)
    know = np.isfinite(out)
    sigma = AVERAGE_M / ROW_M
    w = gaussian_filter1d(know.astype(float), sigma, axis=0, mode="nearest")
    v = gaussian_filter1d(np.where(know, out, 0.0), sigma, axis=0, mode="nearest")
    return np.where(w > 0.25, v / np.maximum(w, 1e-9), np.nan)


def _drawn(p: shapely.Polygon, line: np.ndarray, normal: np.ndarray, sign: int) -> np.ndarray:
    """How far (N,) the side `sign` of `p` is from its middle line."""
    rays = shapely.linestrings(np.stack([line, line + sign * 40.0 * normal], axis=1))
    parts = shapely.intersection(rays, p.buffer(0.02))
    return np.minimum(shapely.length(parts), 40.0)


def _side(
    h: np.ndarray, d: np.ndarray, drawn: np.ndarray, other: np.ndarray, sign: int
) -> np.ndarray:
    """(N,) where the curb of one side is, NaN: not seen. (Less than nothing where a whole turn
    lane was drawn as median: it lies beyond the middle, before the `other` side.)"""
    k = np.arange(len(d))

    def mean(lo: float, hi: float) -> np.ndarray:
        steps = np.arange(int(round(lo / COL_M)), int(round(hi / COL_M)) + 1)
        with np.errstate(invalid="ignore"):
            return np.mean([h[:, np.clip(k + sign * j, 0, len(d) - 1)] for j in steps], axis=0)

    step = mean(-INSIDE_M[1], -INSIDE_M[0]) - mean(*OUTSIDE_M)
    out = sign * d[None, :]
    far = np.abs(out - drawn[:, None])
    step = np.where((out > THIN_M - other[:, None]) & np.isfinite(step), step, -1.0)
    near = np.where((far <= REACH_M) & (out > 0.15), step, -1.0)
    j = np.argmax(near - FAR_COST * far, axis=1)
    rows = np.arange(len(h))
    got = np.where(near[rows, j] > STEP_M, out[0, j] + FOOT_M, np.nan)
    # No curb near by: a turn lane was drawn as median. Its curb is the first one in from there.
    curb = (step > LANE_STEP_M) & (out < drawn[:, None] - REACH_M)
    curb &= (step >= np.roll(step, 1, axis=1)) & (step >= np.roll(step, -1, axis=1))
    first = np.max(np.where(curb, out, -np.inf), axis=1)
    return np.where(np.isnan(got) & np.isfinite(first), first + FOOT_M, got)


def _settled(got: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """The side: where it is seen, straight on where it is not, as drawn where it never is."""
    n = max(int(SEEN_M / ROW_M), 3)
    seen = np.isfinite(got)
    if seen.sum() < 8:
        return drawn
    share = gaussian_filter1d(seen.astype(float), n / 4.0, mode="nearest")
    rows = np.arange(len(got))
    move = np.interp(rows, rows[seen], (got - drawn)[seen])
    move = median_filter(move, min(2 * int(3.0 / ROW_M) + 1, len(got)), mode="nearest")
    return drawn + move * np.clip((share - SEEN_SHARE / 2) / (SEEN_SHARE / 2), 0.0, 1.0)


def to_curbs(p: shapely.Polygon, scan: CurbScan, sure=None) -> shapely.Polygon:
    """The raised median `p` with its sides on the curbs the scan has. `sure`: where it is as
    the scan has it already."""
    line = _axis(p)
    if line is None or len(line) * ROW_M < LONG_M:
        return p
    normal = _normals(line)
    drawn = [_drawn(p, line, normal, sign) for sign in (1, -1)]
    most = max(float(v.max()) for v in drawn)
    if most > 0.25 * len(line) * ROW_M or most > 20.0:
        return p
    d = np.arange(-most - REACH_M - 0.6, most + REACH_M + 0.61, COL_M)
    h = _heights(scan, line, normal, d)
    ring, n = [], min(int(SMOOTH_M / ROW_M) | 1, (len(line) - 1) | 1)
    n -= 2 * (n > len(line))
    for sign, was, other in zip((1, -1), drawn, drawn[::-1], strict=True):
        got = _side(h, d, was, other, sign)
        if sure is not None:  # (and over to what is read beyond it in a few metres, no jog)
            had = shapely.contains_xy(sure, line + sign * was[:, None] * normal)
            next_to = maximum_filter1d(had, 2 * int(BLEND_M / ROW_M) + 1)
            got = np.where(had, was, np.where(next_to, np.nan, got))
        v = _settled(got, was)
        v = np.maximum(savgol_filter(v, n, 1), np.minimum(THIN_M - other, 0.1))
        ring.append(line + sign * v[:, None] * normal)
    out = shapely.Polygon(np.concatenate([ring[0], ring[1][::-1]])).buffer(0)
    for first in (True, False):
        out = _with_end(out, p, line, [ring[0], ring[1]], most, first)
    if sure is not None:
        out = shapely.union_all([out.difference(sure), p.intersection(sure)])
        out = out.buffer(NOSE_OFF_M).buffer(-2 * NOSE_OFF_M).buffer(NOSE_OFF_M)
    size = min(ROUND_M, 0.45 * out.area / (len(line) * ROW_M))
    out = out.buffer(-size).buffer(size, quad_segs=6)
    out = max(shapely.get_parts(out), key=lambda g: g.area, default=p)
    if out.is_empty or not 0.4 < out.area / p.area < 2.0:
        return p
    return shapely.Polygon(out.exterior).simplify(0.03)


def _with_end(out, p: shapely.Polygon, line: np.ndarray, sides, most: float, first: bool):
    """`out` with one end of `p`, as it was found: round, not cut off square. Only where the
    sides there lie as they did."""
    n = int((NOSE_WIDTHS * most + NOSE_MORE_M) / ROW_M)
    if len(line) < 3 * n:
        return out
    k = n if first else len(line) - 1 - n
    at = shapely.points([side[k] for side in sides])
    off = shapely.distance(p.exterior, at) * np.where(shapely.contains(p, at), -1.0, 1.0)
    if np.abs(off).max() > NOSE_OFF_M:
        return out
    p = p.buffer(float(off.mean()))  # (no step where the two meet)
    way = line[k] - line[k + (4 if first else -4)]
    way = way / max(np.hypot(*way), 1e-9)
    across = np.array([-way[1], way[0]]) * (most + 3.0)
    far = way * (n * ROW_M + most + 5.0)
    end = shapely.Polygon([line[k] - across, line[k] + across, line[k] + across + far,
                           line[k] - across + far])  # fmt: skip
    whole = shapely.union_all([out.difference(end), p.intersection(end)])
    whole = whole.buffer(NOSE_OFF_M).buffer(-NOSE_OFF_M)
    return max(shapely.get_parts(whole), key=lambda g: g.area, default=out)


def openings(p: shapely.Polygon, scan: CurbScan) -> list[tuple[shapely.Polygon, float]]:
    """Where the median `p` as drawn covers flat road: (what to cut out of it, metres long)."""
    line = _axis(p)
    if line is None:
        return []
    normal = _normals(line)
    half = [_drawn(p, line, normal, sign) for sign in (1, -1)]
    most = max(float(v.max()) for v in half)
    if most > 0.25 * len(line) * ROW_M or most > 20.0:
        return []
    d = np.arange(-most - 1.4, most + 1.41, COL_M)
    h = _heights(scan, line, normal, d)
    beside = [_mean_of(h, (sign * d[None] > v[:, None] + 0.4) & (sign * d[None] < v[:, None] + 1.3))
              for sign, v in zip((1, -1), half, strict=True)]  # fmt: skip
    at = [half[0] + 0.85, -half[1] - 0.85]
    slope = (beside[0] - beside[1]) / (at[0] - at[1])
    bump = h - (beside[1][:, None] + slope[:, None] * (d[None] - at[1][:, None]))
    size = int(0.4 / COL_M)
    bump = np.apply_along_axis(lambda v: np.convolve(v, np.ones(size) / size, "same"), 1, bump)
    bump = np.where((d[None] < half[0][:, None] + 0.2) & (d[None] > -half[1][:, None] - 0.2),
                    bump, np.nan)  # fmt: skip
    known = np.isfinite(bump).mean(axis=1) > 0.5 * np.mean(
        (d[None] < half[0][:, None] + 0.2) & (d[None] > -half[1][:, None] - 0.2), axis=1)
    top = np.max(np.nan_to_num(bump, nan=-1.0), axis=1)
    flat = known & (top < FLAT_M)
    if not flat.any() or flat.sum() > OPEN_MOST * len(flat):
        return []
    out = []
    edge = np.diff(np.concatenate([[0], flat.astype(int), [0]]))
    more = int(OPEN_MORE_M / ROW_M)
    wide = np.array([most + 1.0, -most - 1.0])
    for a, b in zip(np.flatnonzero(edge > 0), np.flatnonzero(edge < 0), strict=True):
        if (b - a) * ROW_M < OPEN_LEAST_M:
            continue
        a, b = max(a - more, 0), min(b - 1 + more, len(line) - 1)
        way = line[[a, b]] + np.stack([normal[a], normal[b]])[:, None] * wide[:, None, None]
        cut = shapely.Polygon(np.concatenate([way[0], way[1][::-1]])).convex_hull
        if a == 0 or b == len(line) - 1:  # (an end: with what lies beyond the middle line's)
            end = line[a if a == 0 else b]
            cut = cut.union(shapely.Point(end).buffer(most + 0.5)).convex_hull
        out.append((cut, (b - a) * ROW_M))
    return out


def as_standing(p: shapely.Polygon, scan: CurbScan, sure=None) -> list[shapely.Polygon]:
    """The median `p` without its `openings`, its sides on the curbs of the scan (`sure`: see
    `to_curbs`)."""
    if sure is not None and not p.intersects(sure):
        sure = None
    cut = [g for g, _ in openings(p, scan)]
    if not cut:
        return [_twice(p, scan, sure)]
    rest = p.difference(shapely.union_all(cut)).buffer(-0.2).buffer(0.2, quad_segs=6)
    return [_twice(q, scan, sure) for q in shapely.get_parts(rest) if q.area > PART_LEAST_M2]


def _twice(p: shapely.Polygon, scan: CurbScan, sure) -> shapely.Polygon:
    """`to_curbs`, and again along the middle it found: the first middle has the jogs that were
    drawn."""
    got = to_curbs(p, scan)
    if sure is not None:
        # A median with straight curbs is straighter from one long reading. But a bed with an edge
        # of its own, or a bus bay, misleads that one.
        known = p.intersection(sure)
        off = known.symmetric_difference(got.intersection(sure))
        if off.buffer(-0.5 * NOSE_OFF_M).is_empty:
            sure = None
        else:
            got = to_curbs(p, scan, sure)
    return got if got is p else to_curbs(got, scan, sure)


def gaps(medians: Sequence[shapely.Polygon], scan: CurbScan) -> list[shapely.Polygon]:
    """What is missing between medians that are one in the scan: in line, near each other, and
    the ground between them as high as they are."""
    out = []
    tree = shapely.STRtree(list(medians))
    for i, p in enumerate(medians):
        for j in tree.query(p, predicate="dwithin", distance=GAP_M):
            if j <= i or not GAP_LEAST_M < p.distance(medians[j]) < GAP_M:
                continue
            a, b = shapely.get_coordinates(shapely.shortest_line(p, medians[j]))
            if (join := _joined(p, medians[j], a, b, scan)) is not None:
                out.append(join)
    return out


def _joined(p, q, a: np.ndarray, b: np.ndarray, scan: CurbScan) -> shapely.Polygon | None:
    ends = []
    for g, at in ((p, a), (q, b)):  # the middle of each end and how wide it is, 2 m in
        near = g.intersection(shapely.Point(at).buffer(4.0))
        far = np.asarray(near.centroid.coords[0])
        width = near.area / max(float(shapely.length(shapely.oriented_envelope(near))) / 4.0, 1.0)
        ends.append((far, min(width, 6.0)))
    (m0, w0), (m1, w1) = ends
    long = float(np.hypot(*(m1 - m0)))
    if long < 1.0:
        return None
    along = (m1 - m0) / long
    normal = np.array([along[1], -along[0]])
    if abs(float((b - a) @ normal)) > max(w0, w1) + 0.5:  # side by side
        return None
    r = np.arange(0.0, long, ROW_M)
    line = m0 + r[:, None] * along
    half = 0.5 * np.interp(r, [0.0, long], [w0, w1])
    d = np.arange(-6.0, 6.01, COL_M)
    h = _heights(scan, line, np.tile(normal, (len(line), 1)), d)
    here = shapely.dwithin(shapely.points(line), shapely.LineString([a, b]), 1.0)
    inner = np.abs(d)[None, :] < 0.6 * half[:, None]
    out = (np.abs(d)[None, :] > half[:, None] + 0.4) & (np.abs(d)[None, :] < half[:, None] + 1.2)
    with np.errstate(invalid="ignore"):
        up = _mean_of(h, inner) - np.maximum(_mean_of(h, out & (d > 0)), _mean_of(h, out & (d < 0)))
        up = up[here]
        if not np.isfinite(up).any() or np.mean(up > UP_M) < 0.85:
            return None
    side = [line + sign * half[:, None] * normal for sign in (1, -1)]
    poly = shapely.Polygon(np.concatenate([side[0], side[1][::-1]])).buffer(0)
    return poly if poly.geom_type == "Polygon" and poly.area > 0.3 else None


def _mean_of(h: np.ndarray, where: np.ndarray) -> np.ndarray:
    k = where & np.isfinite(h)
    return np.where(k.sum(axis=1) > 0, np.where(k, h, 0.0).sum(axis=1) / np.maximum(
        k.sum(axis=1), 1), np.nan)  # fmt: skip


__all__ = ["as_standing", "gaps", "openings", "to_curbs"]
