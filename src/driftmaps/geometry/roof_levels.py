"""The storeys of a large flat-roofed building: its low wings, its main block and its tower.

One outline with one height makes a hospital a white slab: the real one is a tower on low
wings. The lidar heights (DSM - DTM, 1 m) inside the outline show the levels. `roof_levels`
samples them on a grid along the walls, groups the cells into a few levels at least `STEP_M`
apart, and returns the outline at the lowest level and, on it, one polygon per higher part.

`split_levels` turns these into buildings standing on each other (`Building.levels`), which
`geometry.buildings.extrude_building` meshes together: every part has its own walls, window
rows, parapet and roof. Small rooftop units, stair heads and noise are left out (`MIN_PART_M2`,
`MIN_WIDTH_M`). Without lidar, or on a building of one level, nothing changes.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import shapely
from scipy import ndimage

if TYPE_CHECKING:
    from driftmaps.geometry.buildings import Building

__all__ = ["roof_levels", "split_levels"]

MIN_AREA_M2 = 500.0  # smaller buildings keep one roof
STEP_M = 2.4  # a part this much higher is a level of its own
MIN_PART_M2 = 60.0
MIN_WIDTH_M = 6.0
MAX_LEVELS = 6
MIN_H_M = 2.6  # lower: a courtyard, a canopy over a door, no data
COVER = 0.9  # a level this large a share of the one below replaces it
HEALTH_WING_M = 23.0
EDGE_M = 1.6  # DSM cells this close to a wall mix roof and ground


INSET_M = 0.08


def _group(h: np.ndarray) -> np.ndarray:
    """Level heights (ascending) of the cell heights `h`: k-medians in one dimension, merged
    until neighbours are at least `STEP_M` apart."""
    hist, edges = np.histogram(h, bins=np.arange(MIN_H_M, float(h.max()) + 1.0, 0.5))
    mid = 0.5 * (edges[:-1] + edges[1:])
    keep = hist > 0
    groups = [[float(m), float(n)] for m, n in zip(mid[keep], hist[keep], strict=True)]
    while len(groups) > 1:
        gaps = [b[0] - a[0] for a, b in zip(groups[:-1], groups[1:], strict=True)]
        # Join the pair that costs least: close in height, or one of them tiny.
        cost = [g * math.sqrt(min(a[1], b[1]) / len(h) + 1e-3) for g, a, b in
                zip(gaps, groups[:-1], groups[1:], strict=True)]  # fmt: skip
        small = [i for i, g in enumerate(gaps) if g < STEP_M]
        if small:
            i = min(small, key=lambda j: cost[j])
        elif len(groups) > MAX_LEVELS:
            i = int(np.argmin(cost))
        else:
            break
        a, b = groups[i], groups[i + 1]
        n = a[1] + b[1]
        groups[i : i + 2] = [[(a[0] * a[1] + b[0] * b[1]) / n, n]]
    return np.array([g[0] for g in groups])


def roof_levels(
    poly: shapely.Polygon, axis: np.ndarray, canopy: Callable[[np.ndarray], np.ndarray]
) -> list[tuple[shapely.Polygon, float]]:
    """[(polygon, roof height above the ground)]: the whole outline at its lowest level, then
    the higher parts, lowest first, each inside the parts below it. Empty when the lidar shows
    one level (or nothing). `axis`: the walls' main direction (unit XZ)."""
    if poly.area < MIN_AREA_M2:
        return []
    ax = np.asarray(axis, np.float64)
    sx = np.array([-ax[1], ax[0]])
    ring = np.asarray(poly.exterior.coords)[:-1]
    o = ring.mean(axis=0)
    loc = np.stack([(ring - o) @ ax, (ring - o) @ sx], axis=1)
    lp = shapely.Polygon(loc)
    step = 1.0 if poly.area < 12_000.0 else 1.5
    lo = np.floor(loc.min(axis=0)) - 2 * step
    n = np.ceil((loc.max(axis=0) + 2 * step - lo) / step).astype(int)
    gu, gv = np.meshgrid(*(lo[k] + (np.arange(n[k]) + 0.5) * step for k in (0, 1)), indexing="ij")
    uv = np.stack([gu.ravel(), gv.ravel()], axis=1)
    inside = shapely.contains_xy(lp, uv[:, 0], uv[:, 1])
    core = shapely.contains_xy(lp.buffer(-EDGE_M), uv[:, 0], uv[:, 1])
    if core.sum() < 60:
        return []
    h = np.full(len(uv), np.nan)
    h[core] = np.asarray(canopy(o + uv[core] @ np.stack([ax, sx])), np.float64).reshape(-1)
    known = np.isfinite(h)
    if known.sum() < 0.7 * core.sum():
        return []
    # Every cell takes the nearest known height, so a part next to a wall ends at the wall.
    shape = gu.shape
    near = ndimage.distance_transform_edt(~known.reshape(shape), return_distances=False,
                                          return_indices=True)  # fmt: skip
    grid = ndimage.median_filter(h.reshape(shape)[tuple(near)], size=5)
    ins = inside.reshape(shape)
    roof = grid[ins & (grid >= MIN_H_M)]
    if roof.size < 0.5 * ins.sum():
        return []
    tops = _group(roof)
    if len(tops) < 2:
        return []
    label = np.abs(grid[..., None] - tops).argmin(axis=2)
    for i in range(len(tops)):  # each at the middle height of its own cells
        cells = grid[ins & (label == i) & (grid >= MIN_H_M)]
        tops[i] = np.median(cells) if cells.size else tops[i]
    k = max(3, int(round(MIN_WIDTH_M / step)) | 1)
    square = np.ones((k, k), bool)
    out = [(poly, float(tops[0]))]
    below = lp
    for i in range(1, len(tops)):
        m = ndimage.binary_closing(label >= i, np.ones((3, 3), bool))
        m = ndimage.binary_opening(m, square)
        comps, count = ndimage.label(m)
        parts = []
        for c in range(1, count + 1):
            cells = np.argwhere(comps == c)
            if len(cells) * step * step < MIN_PART_M2:
                continue
            # One box per run of cells (`argwhere` gives them row by row), then their union.
            new = np.r_[True, (np.diff(cells[:, 0]) != 0) | (np.diff(cells[:, 1]) != 1)]
            first, last = cells[new], cells[np.r_[new[1:], True]]
            c0, c1 = lo + first * step, lo + (last + 1) * step
            boxes = shapely.box(c0[:, 0], c0[:, 1], c1[:, 0], c1[:, 1])
            p = shapely.union_all(boxes, grid_size=1e-3)
            if p.geom_type != "Polygon":
                p = max(shapely.get_parts(p), key=lambda q: q.area)
            p = shapely.Polygon(p.exterior).simplify(1.45 * step)
            parts += [q for q in shapely.get_parts(p.intersection(below)) if q.area >= MIN_PART_M2]
        nxt = []
        for p in parts:
            # A hand's breadth inside the wall below: signs and shop fronts hang on that one.
            q = shapely.Polygon(p.exterior).simplify(0.3).intersection(lp.buffer(-INSET_M))
            if q.geom_type == "Polygon" and q.is_valid and q.area >= MIN_PART_M2:
                nxt.append(q)
                r = np.asarray(q.exterior.coords)[:-1]
                w = shapely.orient_polygons(shapely.Polygon(o + r @ np.stack([ax, sx])),
                                            exterior_cw=True)  # fmt: skip
                out.append((w, float(tops[i])))
        if not nxt:
            continue
        # The next level covers all but a rim: that is the roof, not a part standing on it.
        if len(out) >= 2 and len(nxt) == 1 and nxt[0].area > COVER * below.area:
            p, y = out.pop()
            out[-1] = (out[-1][0], y)
            nxt = [below]
        below = shapely.union_all(nxt)
    return out


def split_levels(b: Building, canopy: Callable[[np.ndarray], np.ndarray]) -> None:
    """Give the large flat-roofed building `b` its `levels` where the lidar shows some; `b`
    itself keeps its outline and gets the lowest level's height."""
    from driftmaps.geometry.buildings import ROOF_FLAT, _min_rect
    from driftmaps.geometry.detail.footprint import main_axis

    if b.roof.shape != ROOF_FLAT or b.use in ("", "parking"):
        return
    got = roof_levels(b.polygon, main_axis(b.ring, b.roof.long_axis), canopy)
    if not got:
        return
    if len(got) == 1:
        b.eave_h = got[0][1] + b.parapet_m
        return
    b.eave_h = got[0][1] + b.parapet_m
    done = [(b.polygon, got[0][1])]
    parts = []
    for i, (p, top) in enumerate(got[1:]):
        under = max((y for q, y in done if q.intersection(p).area > 0.5 * p.area),
                    default=got[0][1])  # fmt: skip
        done.append((p, top))
        ring = np.asarray(p.exterior.coords)[:-1].copy()
        c, la, sa, hl, hw = _min_rect(p)
        parts.append(replace(
            b, id=f"{b.id}/{i + 1}", ring=ring, doors=(), front_edge=None, ground_style=None,
            ground_edges=None, wall_u0=None, mesh=None, collide=False, levels=(),
            roof=replace(b.roof, centre=c, long_axis=la, short_axis=sa, half_length=hl,
                         half_width=hw),
            ground_y=b.ground_y + under, base_y=b.ground_y + under - 0.05,
            eave_h=top - under + b.parapet_m,
        ))  # fmt: skip
    if b.use == "health":  # brown brick wings, light towers (the photos of Ontario's newest)
        b.wall_style = "ribbon_brown"
        for q in parts:
            low = q.base_y - b.ground_y + q.eave_h < HEALTH_WING_M
            q.wall_style = "ribbon_brown" if low else "ribbon_buff"
    whole = b.area_m2
    for q in parts:  # what stands on top of everything else holds machines, not rooms
        if q.eave_h < 7.5 and q.area_m2 < 0.2 * whole and not any(
            r is not q and r.polygon.intersects(q.polygon) and r.base_y > q.base_y for r in parts
        ):
            q.wall_style = "eifs_light" if b.use == "retail" else "metal_panel"
    b.levels = tuple(parts)
