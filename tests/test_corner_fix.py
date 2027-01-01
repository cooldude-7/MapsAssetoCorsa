"""An intersection's edge that the inspection fails is put right while the map is built."""

import numpy as np
import shapely

from driftmaps.geometry import corner_fix
from driftmaps.geometry.outline_photo import ALONG_M, Edge, _normals

REAL = (
    shapely.box(-60, -4, 60, 4).union(shapely.box(-4, -60, 4, 60)).buffer(8.0).buffer(-8.0)
    .intersection(shapely.box(-50, -50, 50, 50))
)  # fmt: skip


def reading(real, blind=None):
    """What `read_edges` gives for a road: how far out of its edge the `real` one is."""

    def read(road, steep=2):
        out = []
        for poly in shapely.get_parts(road):
            if poly.geom_type != "Polygon" or poly.length < 20.0:
                continue
            n = int(poly.exterior.length / ALONG_M)
            p = shapely.get_coordinates(
                shapely.line_interpolate_point(poly.exterior, np.arange(n) / n, normalized=True))
            normal = _normals(p, poly)
            off = np.arange(-3.0, 3.01, 0.05)
            at = p[:, None] + normal[:, None] * off[None, :, None]
            inside = shapely.contains_xy(real, *np.moveaxis(at, 2, 0))
            seen = off[0] + 0.05 * inside.sum(axis=1)
            far = np.hypot(*p.T)
            seen = np.where(far > 40.0, np.nan, seen)
            if blind is not None:
                seen[shapely.contains_xy(blind, *p.T)] = np.nan
            no = np.zeros(n, bool)
            out.append(Edge(p, normal, seen, np.zeros(n), no, no, None, (far < 30.0) * 1.0))
        return out

    return read


def wrong(road, real):
    near = shapely.Point(0, 0).buffer(25.0)
    return road.symmetric_difference(real).intersection(near).area


def test_a_corner_drawn_too_far_in_is_laid_on_the_real_curb():
    dent = shapely.Point(11.0, 11.0).buffer(8.5).intersection(REAL)
    drawn = REAL.difference(dent.difference(shapely.box(-50, -50, 5.0, 50))).buffer(-1).buffer(1)
    assert wrong(drawn, REAL) > 5.0
    now = corner_fix.put_right(drawn, reading(REAL))
    assert now.geom_type in ("Polygon", "MultiPolygon")
    assert wrong(now, REAL) < 0.35 * wrong(drawn, REAL)
    assert corner_fix._how_wrong(corner_fix.inspected(now, reading(REAL))) == 0.0


def test_a_street_that_bulges_out_runs_straight_again():
    bulge = shapely.LineString([(14, 4), (19, 4.2), (24, 4)]).buffer(1.2).buffer(4).buffer(-4)
    drawn = REAL.union(bulge)
    now = corner_fix.put_right(drawn, reading(REAL))
    assert wrong(now, REAL) < 0.35 * wrong(drawn, REAL)


def test_what_fits_stays_as_it_is():
    assert corner_fix.put_right(REAL, reading(REAL)) is REAL


def test_no_kink_is_laid_to_follow_a_reading():
    """An edge read 2.5 m farther out for 3 m only: that is a driveway's mouth or a mistake."""
    notch = REAL.union(shapely.box(18.0, 3.0, 21.5, 6.5))
    now = corner_fix.put_right(REAL, reading(notch))
    ring = shapely.get_coordinates(shapely.segmentize(now.exterior, 0.5))
    beside = ring[(np.abs(ring[:, 0] - 20) < 10) & (ring[:, 1] > 0)]
    slope = np.abs(np.diff(beside[:, 1]) / np.where(np.diff(beside[:, 0]) == 0, 1e-9,
                                                    np.diff(beside[:, 0])))  # fmt: skip
    assert slope.max() < 0.8


def test_a_narrow_gap_between_two_streets_is_road_and_a_curve_gets_no_hairs():
    from driftmaps.geometry.network import _clefts

    assert _clefts(REAL).is_empty
    gap = shapely.box(20.0, -4.0, 20.6, 1.0)
    shut = _clefts(REAL.difference(gap))
    assert abs(shut.area - gap.area) < 0.3
    assert shapely.get_num_coordinates(shut) < 40
    assert _clefts(REAL.difference(shapely.box(20.0, -4.0, 21.5, 1.0))).is_empty
