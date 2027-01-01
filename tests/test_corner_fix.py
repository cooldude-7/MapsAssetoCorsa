"""An intersection's edge that the inspection fails is put right while the map is built."""

from dataclasses import replace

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


def _pushed(mid, length, deep):
    """`REAL` with its edge at y = 4 swung out by `deep` metres (in: negative) round x = `mid`."""
    x = np.arange(mid - 12.0, mid + 12.01, 0.25)
    y = 4.0 + deep * np.clip((0.5 * length + 1.0 - np.abs(x - mid)) / 1.5, 0.0, 1.0)
    low = 4.0 - max(-deep, 0.0) - 0.5
    strip = shapely.box(x[0], low, x[-1], 9.0)
    return REAL.difference(strip).union(
        shapely.Polygon([(x[0], low), *zip(x, y, strict=True), (x[-1], low)]))  # fmt: skip


def test_an_edge_is_not_swung_out_and_back_to_follow_a_few_metres_of_a_bank():
    """A straight edge, and for 3.5 m the foot of a bank 1.1 m behind it is taken for a curb."""
    read = reading(_pushed(21.0, 3.5, 1.1))
    found = corner_fix.inspected(REAL, read)
    assert not any(spots for _, spots in found)
    assert corner_fix.put_right(REAL, read) is REAL


def test_a_short_dent_in_a_straight_curb_still_fails_and_is_put_right():
    for deep in (-1.1, 1.1):
        drawn = _pushed(21.0, 3.5, deep)
        assert corner_fix._how_wrong(corner_fix.inspected(drawn, reading(REAL))) > 0.0, deep
        now = corner_fix.put_right(drawn, reading(REAL))
        assert wrong(now, REAL) < 0.5 * wrong(drawn, REAL), deep


def test_a_real_bay_that_was_not_built_still_fails():
    """Long enough for a car: no bank's foot, whatever it bends."""
    found = corner_fix.inspected(REAL, reading(_pushed(21.0, 9.0, 2.0)))
    assert corner_fix._how_wrong(found) > 0.0


def test_a_corner_far_out_in_the_street_is_drawn_through_where_its_curb_was_seen():
    """Grass built 3 m out into an intersection; the real curb was seen only behind it."""
    nose = shapely.Point(7.0, 7.0).buffer(5.5).union(shapely.box(5.0, 5.0, 12.0, 12.0))
    drawn = REAL.difference(nose.buffer(-1).buffer(1)).buffer(-0.5).buffer(0.5)
    assert wrong(drawn, REAL) > 15.0

    def read(road, steep=2):
        (e,) = reading(REAL)(road, steep)
        return [replace(e, seen=np.where(e.seen > 1.2, np.nan, e.seen),
                        missed=np.where(e.seen > 1.2, e.seen, np.nan))]  # fmt: skip

    assert corner_fix._how_wrong(corner_fix.inspected(drawn, read)) > 0.0
    now = corner_fix.put_right(drawn, read)
    assert wrong(now, REAL) < 0.25 * wrong(drawn, REAL)


def test_points_that_crowd_are_no_kink():
    u = np.linspace(0.0, np.pi, 60)
    bunched = 6.0 * np.stack([np.cos(u**2 / np.pi), np.sin(u**2 / np.pi)], axis=1)
    even = corner_fix._even(bunched)
    gaps = np.hypot(*np.diff(even, axis=0).T)
    assert np.allclose(gaps, ALONG_M, atol=0.05)
    assert np.abs(corner_fix._turning(even)).max() < 0.45
    assert np.allclose(even[[0, -1]], bunched[[0, -1]])
