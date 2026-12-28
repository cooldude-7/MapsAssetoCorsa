"""Cutting polygons to a box, quickly and without the crash of the quick way."""

from __future__ import annotations

import numpy as np
import shapely
from shapely.errors import GEOSException


def clip_box(geom: shapely.Geometry, x0: float, y0: float, x1: float, y1: float):
    """`geom` inside a box, valid. `shapely.clip_by_rect` is many times faster than an
    intersection, but on a corner that only touches the box it can raise "Invalid number of
    points in LinearRing" (GEOS): then the box is intersected the slow way."""
    try:
        out = shapely.clip_by_rect(geom, x0, y0, x1, y1)
    except GEOSException:
        if not shapely.is_valid(geom):
            geom = shapely.make_valid(geom)
        out = shapely.intersection(geom, shapely.box(x0, y0, x1, y1))
    return out if out.is_valid else shapely.make_valid(out)


def only_areas(geom: shapely.Geometry) -> shapely.Geometry:
    """Only the polygons of `geom`. An overlay can leave a stray line or point beside them where
    two edges all but coincide: it has no surface, no boundary to measure to, and GEOS (3.14)
    fails on such a mixed collection against an empty geometry."""
    if geom.geom_type != "GeometryCollection":
        return geom
    return shapely.union_all([p for p in shapely.get_parts(geom) if p.area > 0.0])


def local_parts(geom: shapely.Geometry, polys: np.ndarray, cell_m: float = 100.0) -> np.ndarray:
    """For each of the small `polys` the part of `geom` round it, prepared: what overlaps with a
    whole town's roads would take a minute takes a second against the streets near by. A polygon
    too big for that gets `geom` itself."""
    out = np.full(len(polys), geom, object)
    box = shapely.bounds(polys)
    margin = 0.4 * cell_m
    at = np.floor(0.5 * (box[:, :2] + box[:, 2:]) / cell_m)
    lo, hi = at * cell_m - margin, (at + 1.0) * cell_m + margin
    fits = np.all((box[:, :2] > lo + 0.01) & (box[:, 2:] < hi - 0.01), axis=1)
    order = np.flatnonzero(fits)
    order = order[np.lexsort((at[order, 1], at[order, 0]))]
    ends = np.flatnonzero(np.any(np.diff(at[order], axis=0) != 0, axis=1)) + 1
    whole = shapely.bounds(geom)
    row, strip = None, geom
    for idx in np.split(order, ends) if len(order) else ():
        i = idx[0]
        if at[i, 0] != row:
            row = at[i, 0]
            strip = clip_box(geom, lo[i, 0], whole[1] - 1.0, hi[i, 0], whole[3] + 1.0)
        part = clip_box(strip, *lo[i], *hi[i])
        shapely.prepare(part)
        out[idx] = part
    return out
