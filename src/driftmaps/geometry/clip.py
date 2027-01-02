"""Cutting polygons to a box, quickly and without the crash of the quick way."""

from __future__ import annotations

import functools

import numpy as np
import shapely
from shapely.errors import GEOSException
from shapely.geometry.base import BaseGeometry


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


OVERLAYS = ("intersection", "difference", "union", "union_all")
RETRY_GRID_M = 0.001


def sturdy_overlays() -> None:
    """From here on no overlay of this program stops a build: where GEOS gives up (outlines that
    cross themselves, or run a rounding error apart: "TopologyException", "Ring edge missing"),
    it is done once more with the outlines made valid, on a millimetre grid. There are hundreds
    of overlays in a map, and one that failed used to cost the whole map."""
    for name in OVERLAYS:
        for owner in (shapely, BaseGeometry):
            op = getattr(owner, name, None)
            if op is not None and not hasattr(op, "sturdy"):
                setattr(owner, name, _sturdy(op, getattr(shapely, name)))


def _sturdy(op, plain):
    plain = getattr(plain, "sturdy", plain)

    @functools.wraps(op)
    def again(*args, **how):
        try:
            return op(*args, **how)
        except GEOSException:
            if len(args) == 2 and any(np.ndim(a) for a in args):
                return _one_by_one(again, plain, *args, **how)
            args = [_sound(a) for a in args]
            return plain(*args, **{**how, "grid_size": how.get("grid_size") or RETRY_GRID_M})

    again.sturdy = plain
    return again


def _one_by_one(again, plain, a, b, **how):
    """An overlay of whole arrays that failed, in halves, down to the pair that fails: only that
    is made valid. (A town's ground is hundreds of thousands of triangles, each with the roads
    round it: made valid one and all, those copies took all the memory there is.)"""
    a, b = (np.array(v, object) for v in np.broadcast_arrays(a, b))
    shape = a.shape
    a, b = a.ravel(), b.ravel()
    out = np.empty(len(a), object)
    todo = [(0, len(a))]
    while todo:
        lo, hi = todo.pop()
        try:
            out[lo:hi] = plain(a[lo:hi], b[lo:hi], **how)
        except GEOSException:
            if hi - lo == 1:
                out[lo] = again(a[lo], b[lo], **how)
            else:
                half = (lo + hi) // 2
                todo += [(lo, half), (half, hi)]
    return out.reshape(shape)


def _sound(a):
    """`a` valid and on the grid, if it is a geometry or several."""
    if a is None or np.ndim(a) == 0 and not isinstance(a, BaseGeometry):
        return a
    a = shapely.set_precision(shapely.make_valid(a), RETRY_GRID_M)
    return only_areas(a) if isinstance(a, BaseGeometry) and _has_area(a) else a


def _has_area(a: BaseGeometry) -> bool:
    return shapely.get_dimensions(a) == 2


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
