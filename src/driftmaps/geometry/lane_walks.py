"""The crosswalks over right-turn lanes that swing past a corner island.

The intersection's own crosswalks end at the island; people cross the turn lane on a short one of
its own. Where the photo shows it (white, red brick or in the colours of the rainbow) it is
painted there. Nothing is made up: a lane whose photo shows none has none."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d

from driftmaps.geometry.intersections import Arm, Intersection
from driftmaps.geometry.photo_road import COL_M, Rainbow, read_brick, read_mouth

NEAR_M = 60.0  # the lane's middle from the signal's
LONGEST_M = 130.0
MAPPED_OFF_M = 7.0  # a mapped crosswalk is this near its real place
END_M = 3.0  # nothing is read this close to the lane's ends
RAINBOW_WIDE = (20, 26, 32, 38)  # rows
RAINBOW_SWING = 0.2  # from the reddest to the bluest stripe (0-1) ...
RAINBOW_BLUE = 0.04  # ... which is this much bluer than the asphalt
RAINBOW_NEAR_M = 2.0  # its red half is taken for brick, and is not its middle
BRICK_SURE = 0.03
ISLAND_NEAR_M = 40.0
ISLAND_LEAST_M2, ISLAND_ROUND = 12.0, 0.4
LANE_M = (2.8, 9.0)  # wide, between an island and the curb
BEYOND_M = 3.5  # the lane goes on past the island
SAME_M = 7.0
SLOPES = np.arange(-10, 11) * 0.05


def read_rainbow(px: np.ndarray) -> tuple[float, float, float] | None:
    """(middle row, rows per column, rows it is wide) of a rainbow crosswalk in a strip `px`
    (T, L, 3+) along a lane."""
    f = np.nan_to_num(px[..., :3]) / 255.0
    t, w = f.shape[:2]
    if t < 60 or w < 20:
        return None
    red = f[..., 0] - f[..., 2]
    c, mid = np.arange(w), (w - 1) / 2.0
    best = (RAINBOW_SWING, None)
    blue = float(np.median(red)) - RAINBOW_BLUE
    for slope in SLOPES:
        i = np.clip(np.arange(t)[:, None] + np.round(slope * (c - mid)).astype(int), 0, t - 1)
        row = np.median(red[i, c[None, :]], axis=1)  # a stripe goes all the way over
        for wide in RAINBOW_WIDE:
            v = np.lib.stride_tricks.sliding_window_view(row, wide)
            swing = np.where(v.min(axis=1) < blue, np.ptp(v, axis=1), 0.0)
            k = int(np.argmax(swing))
            if swing[k] > best[0] + 0.004:
                best = (float(swing[k]), (k, float(slope), wide, row))
    if best[1] is None:
        return None
    k, slope, wide, row = best[1]
    # Its ends: where the colours leave the asphalt's.
    base = float(np.median(row))
    a, b = max(k - 12, 0), min(k + wide + 12, t)
    on = np.flatnonzero(np.abs(row[a:b] - base) > 0.03) + a
    if not len(on) or on[-1] - on[0] < 14:
        return None
    return (on[0] + on[-1] + 1) / 2.0, slope, float(np.clip(on[-1] - on[0] + 5, 22, 45))


def red_first(px: np.ndarray, row: float, lean: float, wide: float) -> bool:
    """Whether the rainbow that `read_rainbow` found in the strip `px` starts with red and ends
    with violet along the lane; the other way round otherwise."""
    f = np.nan_to_num(px[..., :3]) / 255.0
    t, w = f.shape[:2]
    c = np.round(lean * (np.arange(w) - (w - 1) / 2.0))
    off = np.arange(t)[:, None] - c[None] - row  # rows from the crosswalk's middle
    red = f[..., 0] - f[..., 2]
    near, far = (off < -1) & (off > -wide / 2), (off > 1) & (off < wide / 2)
    return not (near.any() and far.any()) or red[near].mean() >= red[far].mean()


def rainbow_walk(px: np.ndarray, near: float) -> Rainbow | None:
    """The rainbow crosswalk of a street's mouth, in metres down the strip `px`; it has to lie
    where there is something red across the road (`near`)."""
    got = read_rainbow(px[: int(near / COL_M) + 60])
    if got is None or abs(got[0] * COL_M - near) > RAINBOW_NEAR_M:
        return None
    row, lean, wide = got
    return Rainbow(row * COL_M, lean, wide * COL_M, red_first(px, row, lean, wide))


def find(
    xs: Sequence[Intersection], sides: Sequence, pixels: Callable[[np.ndarray], np.ndarray]
) -> list[tuple[Intersection, Arm]]:
    """(intersection, crosswalk as an `Arm` standing in the lane) for each one the photo shows."""
    signals = [x for x in xs if x.kind == "signal"]
    if not signals:
        return []
    at = np.array([x.centre for x in signals], float)
    out = []
    for sr in sides:
        if not (sr.highway.endswith("_link") and sr.oneway):
            continue
        xz = np.asarray(sr.xz, float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
        far = np.hypot(*(at - np.stack([np.interp(s[-1] / 2, s, xz[:, k]) for k in (0, 1)])).T)
        if s[-1] > LONGEST_M or s[-1] < 2 * END_M + 8.0 or far.min() > NEAR_M:
            continue
        arm = _in_lane(xz, float(np.median(sr.model.half_width)), pixels, END_M)
        if arm is not None:
            out.append((signals[int(far.argmin())], arm))
    return out


def find_beside(
    xs: Sequence[Intersection], islands: Sequence[shapely.Polygon], road: shapely.Geometry,
    pixels: Callable[[np.ndarray], np.ndarray],
) -> list[tuple[Intersection, Arm]]:  # fmt: skip
    """`find` for turn lanes that the map does not have: past every corner island (`islands`, as
    the laser scan has them) there is one, up to the `road`'s outer edge."""
    signals = [x for x in xs if x.kind == "signal"]
    if not signals:
        return []
    at = np.array([x.centre for x in signals], float)
    out: list[tuple[Intersection, Arm]] = []
    for p in islands:
        far = np.hypot(*(at - shapely.get_coordinates(p.centroid)[0]).T)
        x = signals[int(far.argmin())]
        if far.min() > ISLAND_NEAR_M or p.area < ISLAND_LEAST_M2 or roundness(p) < ISLAND_ROUND:
            continue
        got = lane_past(p, road, x.centre)
        if got is None:
            continue
        arm = _in_lane(*got, pixels, 0.0)
        there = [a for _, a in out] + list(x.lane_walks)
        if arm is not None and all(np.hypot(*(arm.origin - a.origin)) > SAME_M for a in there):
            out.append((x, arm))
    return out


def roundness(p: shapely.Polygon) -> float:
    """0-1: a circle has 1, a triangular corner island 0.6, a median hardly any."""
    return float(4.0 * np.pi * p.area / max(p.length, 1e-9) ** 2)


def lane_past(
    island: shapely.Polygon, road: shapely.Geometry, centre
) -> tuple[np.ndarray, float] | None:
    """(line (N, 2), half width) of the lane between an `island` and the outer edge of the
    `road`, on the island's side away from the intersection's `centre`."""
    ring = island.exterior
    n = int(ring.length / 0.5)
    p = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) * 0.5))
    t = np.roll(p, -2, axis=0) - np.roll(p, 2, axis=0)
    t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
    normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
    if shapely.contains_xy(island, *(p + 0.3 * normal).T).mean() > 0.5:
        normal = -normal
    edge = road.boundary
    ray = shapely.linestrings(np.stack([p, p + LANE_M[1] * normal], axis=1))
    hit = shapely.intersection(ray, edge)
    gap = np.where(shapely.is_empty(hit), np.nan, shapely.distance(shapely.points(p), hit))
    away = ((p - np.asarray(centre, float)) * normal).sum(axis=1) > 0
    lane = away & (gap > LANE_M[0])
    k = np.flatnonzero(~lane)
    if not lane.any() or not len(k):
        return None
    order = np.roll(np.arange(n), -int(k[0]))
    runs = np.split(order, np.flatnonzero(np.diff(lane[order].astype(int))) + 1)
    run = max((r for r in runs if lane[r[0]]), key=len)
    if len(run) < 6:
        return None
    line = p[run] + normal[run] * 0.5 * gap[run][:, None]
    line = gaussian_filter1d(line, 2.0, axis=0, mode="nearest")
    ends = [line[0] - line[3], line[-1] - line[-4]]
    a, b = (e / max(float(np.hypot(*e)), 1e-9) * BEYOND_M for e in ends)
    line = np.concatenate([[line[0] + a], line, [line[-1] + b]])
    step = np.hypot(*np.diff(line, axis=0).T)
    return line[np.concatenate([[True], step > 0.05])], float(np.median(gap[run])) / 2.0


def painted_at(xs: Sequence[Intersection], p: np.ndarray) -> bool:
    """Whether a mapped crosswalk at `p` is one of the `lane_walks` of the intersections."""
    return any(np.hypot(*(np.asarray(a.origin) - p)) < SAME_M for x in xs for a in x.lane_walks)


def none_there(p: np.ndarray, way: np.ndarray, half: float, pixels) -> bool:
    """Whether the photo shows bare asphalt where the map has a crosswalk, at `p` on a road that
    runs along `way`, `half` as wide as it."""
    off = np.array([[-MAPPED_OFF_M], [MAPPED_OFF_M]])
    line = np.asarray(p, float) + np.asarray(way, float) * off
    px = _strip(line, half, pixels, 0.0)[0]
    if min(px.shape[:2]) < 20 or np.isfinite(px[..., 0]).mean() < 0.9:
        return False
    return _read(px) is None and bool(read_mouth(px, len(px)).clear)


def _in_lane(xz: np.ndarray, half: float, pixels, end_m: float) -> Arm | None:
    """The crosswalk the photo shows on a lane with the middle line `xz`."""
    px, p, way = _strip(xz, half, pixels, end_m)
    if not px.size or np.isfinite(px[..., 0]).mean() < 0.9:
        return None
    got = _read(px)
    if got is None:
        return None
    kind, row, lean, wide = got
    i = int(np.clip(round(row), 0, len(p) - 1))
    # Painted from the axis' near side on, and there it is red.
    turned = kind == "rainbow" and not red_first(px, row, lean, wide)
    axis = -way[i] if turned else way[i]
    arm = Arm([], axis=axis, origin=p[i], span=(-half, half), lean=(lean, 0.0))
    arm.crosswalk, arm.crosswalk_t, arm.photo = kind, 0.0, "seen"
    arm.crosswalk_wide = wide * COL_M
    return arm


def _strip(xz: np.ndarray, half: float, pixels, end_m: float):
    """The photo along the line `xz` (rows x columns x 4), each row's middle and direction."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
    q = np.arange(end_m, s[-1] - end_m, COL_M)
    p = np.stack([np.interp(q, s, xz[:, k]) for k in (0, 1)], axis=1)
    way = np.stack([np.interp(q + 1.0, s, xz[:, k]) - np.interp(q - 1.0, s, xz[:, k])
                    for k in (0, 1)], axis=1)  # fmt: skip
    way /= np.maximum(np.hypot(*way.T)[:, None], 1e-9)
    side = np.stack([-way[:, 1], way[:, 0]], axis=1)
    c = np.arange(-half + 0.3, half - 0.3, COL_M)
    px = np.asarray(pixels((p[:, None] + side[:, None] * c[None, :, None]).reshape(-1, 2)))
    return px.reshape(len(q), len(c), -1), p, way


def _read(px: np.ndarray) -> tuple[str, float, float, float] | None:
    rainbow = read_rainbow(px)
    if rainbow is not None:
        return ("rainbow", *rainbow)
    brick = read_brick(px)
    if brick is not None and brick.score > BRICK_SURE and brick.parts > 0.7:
        return "brick", brick.row, brick.slope, brick.wide
    best = None
    for a in range(0, max(len(px) - 119, 1), 40):  # `read_mouth` takes one crosswalk at a time
        part = px[a : a + 210]
        got = read_mouth(part, len(part))
        if got.kind is not None and (best is None or max(got.scores[:2]) > best[0]):
            best = (max(got.scores[:2]), got.kind, a + got.at / COL_M, got.lean)
    return None if best is None else (best[1], best[2], best[3], 3.0 / COL_M)
