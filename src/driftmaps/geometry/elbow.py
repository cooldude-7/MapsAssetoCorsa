"""The bulb on the outside of a street's sharp bend (an elbow).

Where a residential street turns a corner, its outer curb often swings out round a bulb, like
half a cul-de-sac. No map has it, and a street of one width cuts it off. The laser scan shows
it: what is as dark as the street, level with it, open to it and wider than any driveway."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label

from driftmaps.geometry.curb_scan import CurbScan
from driftmaps.geometry.street_curbs import GRASS_GREEN

TURN_DEG, TURN_ALONG_M = 45.0, 30.0  # a bend that sharp within so many metres
LOOK_M, STEP_M = 24.0, 0.25  # round its outer edge; cells
SIDE_M = 4.0  # the bulb has to start this near the bend's outer edge
PALE = 1.13  # times as bright as the street: concrete, grass
RAISED_M = 0.07  # above the street: behind a curb
LANE_M = 6.6  # what is narrower is a driveway
HOLE_M = 1.6  # (a parked car is a hole in the scan)
LEAST_M2, DEEP_M = 12.0, 1.0
FILLED, MOST_M = 0.95, 9.0  # so much of it is asphalt; the furthest from the street's edge
CORNER_M, ROUND_M = 5.0, 12.0  # its own radius; where the street's edge goes over into it


def bends(xz: np.ndarray) -> list[tuple[int, int]]:
    """(station, +1 to the left or -1 to the right) of the sharp bends of a street `xz`."""
    d = np.diff(xz, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*d.T))])
    if len(xz) < 5 or s[-1] < TURN_ALONG_M:
        return []
    head = np.unwrap(np.arctan2(d[:, 0], d[:, 1]))
    mid = 0.5 * (s[1:] + s[:-1])
    h = TURN_ALONG_M / 2
    turn = np.interp(mid + h, mid, head) - np.interp(mid - h, mid, head)
    runs, count = label(np.abs(turn) > np.radians(TURN_DEG))
    out = []
    for k in range(1, count + 1):
        rows = np.flatnonzero(runs == k)
        most = rows[np.abs(turn[rows]) > 0.97 * np.abs(turn[rows]).max()]
        i = int(np.argmin(np.abs(s - mid[most].mean())))  # the middle of it
        out.append((i, int(np.sign(turn[most[0]]))))
    return out


def _disc(radius_m: float) -> np.ndarray:
    n = int(round(radius_m / STEP_M))
    y, x = np.mgrid[-n : n + 1, -n : n + 1]
    return x * x + y * y <= (n + 0.5) ** 2


def _level(h: np.ndarray, on: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """How far the ground `h` lies above the street's surface, which goes on beside it (a
    slightly curved one through the cells `on`)."""
    x, y = xy[..., 0] / LOOK_M, xy[..., 1] / LOOK_M
    a = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=-1)
    use = on & np.isfinite(h)
    fit = np.linalg.lstsq(a[use], h[use], rcond=None)[0]
    off = h - a @ fit
    use &= np.abs(off) < 0.1  # (cars)
    fit = np.linalg.lstsq(a[use], h[use], rcond=None)[0]
    return h - a @ fit


def _hull(cells: np.ndarray) -> shapely.Geometry:
    """Round a bulb's `cells` (N, 2): such a curb bulges outward all along, so its outline is
    their hull, without the corners."""
    hull = shapely.convex_hull(shapely.MultiPoint(cells)).buffer(0.5 * STEP_M)
    r = min(CORNER_M, 0.8 * shapely.maximum_inscribed_circle(hull, 0.1).length)
    return hull.buffer(-r, quad_segs=12).buffer(r, quad_segs=24)


def bulb(
    scan: CurbScan, street: shapely.Geometry, xz: np.ndarray, half: np.ndarray, at: tuple[int, int],
    green: Callable[[np.ndarray], np.ndarray] | None = None,
) -> shapely.Geometry | None:  # fmt: skip
    """What the bulb at a bend (`bends`) adds to the `street`'s asphalt; None: there is none."""
    i, side = at
    t = xz[min(i + 1, len(xz) - 1)] - xz[max(i - 1, 0)]
    t = t / max(float(np.hypot(*t)), 1e-9)
    out = -side * np.array([t[1], -t[0]])
    c = xz[i] + out * float(half[i])
    patch = scan.patch(c, LOOK_M + 1.0, shapely.Point(c).buffer(LOOK_M))
    if patch is None:
        return None
    n = int(round(2 * LOOK_M / STEP_M))
    off = (np.arange(n) + 0.5) * STEP_M - LOOK_M
    xy = np.stack(np.meshgrid(off, off), axis=-1)
    q = (xy + c).reshape(-1, 2)
    light = patch.lights(q).reshape(n, n)
    height = patch.heights(q).reshape(n, n)
    on = shapely.contains_xy(street, q[:, 0], q[:, 1]).reshape(n, n)
    seen = on & np.isfinite(light)
    if seen.sum() < 400 or (on & np.isfinite(height)).sum() < 400:
        return None
    dark = float(np.median(light[seen]))
    know = np.isfinite(light)
    fill = np.where(know, light, 0.0)
    many = gaussian_filter(know.astype(float), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        calm = np.where(many > 0.2, gaussian_filter(fill, 1.0) / many, np.nan)
        road = (calm < PALE * dark) & ~(_level(height, on, xy) > RAISED_M)
    if green is not None:
        road &= ~(green(q).reshape(n, n) > GRASS_GREEN) | (calm < dark)
    road = binary_closing(road | on, _disc(HOLE_M / 2)) | on
    road &= np.hypot(xy[..., 0], xy[..., 1]) < LOOK_M - 1.0
    wide = binary_opening(road, _disc(LANE_M / 2)) & ~on
    part, count = label(wide)
    edge = shapely.boundary(street)
    keep = np.zeros_like(wide)
    for k in range(1, count + 1):
        here = part == k
        p = q[here.ravel()]
        deep = shapely.distance(edge, shapely.points(p))
        near = np.hypot(*(p - c).T).min() < SIDE_M
        outside = ((p - c) @ out).mean() > 0.0
        if len(p) * STEP_M**2 >= LEAST_M2 and deep.max() > DEEP_M and near and outside:
            keep |= here
    if not keep.any():
        return None
    hull = _hull(q[keep.ravel()])
    body = shapely.contains_xy(hull, q[:, 0], q[:, 1]).reshape(n, n)
    far = shapely.distance(street, shapely.points(shapely.get_coordinates(hull))).max()
    if (road[body]).mean() < FILLED or far > MOST_M:  # (shade, a yard: no curb goes round that)
        return None
    joined = shapely.union_all([street, hull])
    joined = joined.buffer(ROUND_M, quad_segs=24).buffer(-ROUND_M, quad_segs=24)
    add = joined.difference(street).intersection(hull.buffer(2.0 * ROUND_M))
    parts = [g for g in shapely.get_parts(add) if g.distance(hull) < 0.1 and g.area > 1.0]
    return shapely.make_valid(shapely.union_all(parts)) if parts else None
