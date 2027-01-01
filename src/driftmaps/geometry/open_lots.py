"""Lots that lie open to the street: asphalt that runs on from the road's edge, without a curb.

A corner store's forecourt is often no mapped parking lot. The build put a curb there and the
paving of a main street behind it. `mapcheck.photo_edge.goes_on` tells where a road's edge was
built across asphalt that goes on; `lot_behind` finds how far that reaches: from there over
ground as dark and as even as the road, which is no lawn in the photo.
"""

from __future__ import annotations

import numpy as np
import shapely
from scipy.ndimage import binary_closing, binary_opening, label, median_filter

CELL_M = 0.3
REACH_M = 40.0  # from the road's edge
LIGHT, PALE = 0.09, 1.25  # of the laser, and how much brighter in the photo, than the road
STEP_M = 0.07  # a curb is higher, over two cells
LEAF = 0.12  # near infrared: a lawn
THIN_M = 1.5  # a strip as wide as that leads to the next lot, not to more of this one
LEAST_M2 = 25.0


def _dark_and_even(scan, pixels, xz: np.ndarray, road: float, shine: float) -> np.ndarray:
    """Whether the ground at the grid `xz` (n, n, 2) is asphalt as the road is."""
    h, light = scan.heights(xz), median_filter(scan.lights(xz), 3, mode="nearest")
    with np.errstate(invalid="ignore"):
        ok = np.abs(light - road) < LIGHT
        for axis in (0, 1):
            step = np.roll(h, -1, axis) - np.roll(h, 1, axis)
            flat = median_filter(np.nan_to_num(step), 9, mode="nearest")
            ok &= np.abs(step - flat) < STEP_M
    if pixels is not None:
        px = np.asarray(pixels(xz.reshape(-1, 2)), float).reshape(*xz.shape[:2], -1)
        leaf = (px[..., 3] - px[..., 0]) / (px[..., 3] + px[..., 0] + 1.0)
        ok &= ~(leaf > LEAF) & ~(px[..., :3].mean(axis=2) > PALE * shine)
    return ok


def lot_behind(
    scan, pixels, road: shapely.Geometry, at: np.ndarray, off: shapely.Geometry,
) -> shapely.Geometry:  # fmt: skip
    """The open lot that `at` (just past the edge of `road`) lies on, without `off` (houses, other
    roads); empty where that is no more than a few square metres."""
    at = np.asarray(at, float)
    n = int(REACH_M / CELL_M)
    row = np.arange(-n, n + 1) * CELL_M
    xz = np.stack(np.meshgrid(at[0] + row, at[1] + row), axis=-1)
    shapely.prepare([road, off])
    on_road = shapely.contains_xy(road, xz[..., 0], xz[..., 1])
    near = on_road & (np.hypot(*(xz - at).transpose(2, 0, 1)) < 8.0)
    if not near.any():
        return shapely.Polygon()
    level = float(np.nanmedian(scan.lights(xz[near])))
    shine = 255.0
    if pixels is not None:
        shine = float(np.nanmedian(np.asarray(pixels(xz[near]), float)[:, :3].mean(axis=1)))
    ok = _dark_and_even(scan, pixels, xz, level, shine)
    ok &= ~on_road & ~shapely.contains_xy(off, xz[..., 0], xz[..., 1])
    ok &= np.hypot(*(xz - at).transpose(2, 0, 1)) < REACH_M
    ok = binary_closing(ok, np.ones((5, 5), bool)) & ~on_road  # (a manhole, a painted line)
    k = int(THIN_M / CELL_M)
    ok = binary_opening(ok, np.ones((k, k), bool))
    parts, _ = label(ok)
    mine = parts[n - 4 : n + 5, n - 4 : n + 5]
    if not mine.any():
        return shapely.Polygon()
    mine = np.bincount(mine[mine > 0]).argmax()
    cells = xz[parts == mine]
    half = CELL_M / 2 + 1e-4
    lot = shapely.union_all(shapely.box(*(cells - half).T, *(cells + half).T))
    lot = lot.buffer(0.8).buffer(-1.6).buffer(0.8).simplify(0.25)
    lot = lot.union(_to_the_road(lot, road)).difference(off.union(road))
    lot = max(shapely.get_parts(lot), key=shapely.area, default=shapely.Polygon())
    return lot if lot.area >= LEAST_M2 else shapely.Polygon()


def _to_the_road(lot: shapely.Geometry, road: shapely.Geometry) -> shapely.Geometry:
    """What is left open between a lot and the road's edge."""
    gap = 1.2
    return lot.buffer(gap).intersection(road.buffer(gap)).buffer(-0.05).buffer(0.05)


def open_lots(net) -> list[shapely.Polygon]:
    """The open lots at the intersections of `net`, each once. (No house stands on one: the scan
    has no ground below a roof.)"""
    from driftmaps.geometry.outline_photo import FULL_M, NONE_M, SCAN_REACH_M, SMALL_M
    from driftmaps.mapcheck.photo_edge import KINDS, built, goes_on, paved_by

    scan, pixels = getattr(net, "curbs", None), getattr(net, "photo_pixels", None)
    if scan is None:
        return []
    todo = [x for x in net.intersections if x.kind in KINDS and any(a.public for a in x.arms)]
    found: list[shapely.Polygon] = []
    paved = paved_by(net)
    patches = scan.patches([(x.centre, NONE_M + SCAN_REACH_M + 0.5) for x in todo])
    for x, patch in zip(todo, patches, strict=True):
        if patch is None:
            continue
        whole = built(net, x.centre, NONE_M + 14.0)
        reach = FULL_M if x.kind == "signal" else SMALL_M[0]
        near = shapely.Point(x.centre).buffer(NONE_M + 14.0)
        by = paved.intersection(near)
        for s in goes_on(whole, by, patch, x.centre, reach, pixels):
            if any(p.contains(shapely.Point(s.at)) for p in found):
                continue
            lot = lot_behind(patch, pixels, whole, s.at, by)
            if not lot.is_empty:
                found.append(lot)
    return found
