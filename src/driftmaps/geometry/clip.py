"""Cutting polygons to a box, quickly and without the crash of the quick way."""

from __future__ import annotations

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
