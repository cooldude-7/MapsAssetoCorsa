"""The curb round an intersection: no kinks (`mapcheck.edges`), one line across from a T's stem
(`intersections.through_sides`), and no turning circle over another road."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import shapely
import shapely.affinity

from driftmaps.geometry.intersections import through_sides
from driftmaps.geometry.network import _slits
from driftmaps.mapcheck.edges import odd_corners, wobbles


def tee(step=0.0, radius=9.0):
    """A road along x with a street coming in from +z; the far curb jumps by `step` metres
    within four metres."""
    far = [(-80, -5), (-2, -5), (2, -5 - step), (80, -5 - step)]
    main = shapely.Polygon([*far, (80, 5), (-80, 5)])
    both = main.union(shapely.box(-4, 0, 4, 80))
    return both.union(both.buffer(radius).buffer(-radius).intersection(shapely.box(-25, 0, 25, 25)))


@pytest.mark.parametrize("mirror", (1.0, -1.0))
def test_a_kink_in_the_curb_is_found_and_a_good_corner_is_not(mirror):
    flip = [1, 0, 0, mirror, 0, 0]
    assert odd_corners(shapely.affinity.affine_transform(tee(), flip), (0, 0)) == []
    found = odd_corners(shapely.affinity.affine_transform(tee(1.5), flip), (0, 0))
    assert found and all(abs(p[0]) < 5 and p[1] * mirror < 0 for p, _ in found)


def test_a_notch_in_the_curb_is_found():
    cut = tee().difference(shapely.box(-14, -6, -12, -3))
    assert any(-16 < p[0] < -10 for p, _ in odd_corners(cut, (0, 0)))


def arm(axis, span, clear=10.0):
    return SimpleNamespace(axis=np.array(axis, float), origin=np.zeros(2), clear_t=clear,
                           crosswalk_t=None, span=span)  # fmt: skip


def test_the_curb_across_from_a_stem_is_one_line_between_the_built_edges():
    # `span`: across, + to the right of the axis (x east, z south).
    x = SimpleNamespace(arms=[arm((1, 0), (-6.5, 5)), arm((-1, 0), (-5, 5)), arm((0, 1), (-4, 4))])
    (line,) = through_sides(x, tee(1.5))
    assert line[0] == pytest.approx((-13, -5), abs=0.1)
    assert line[-1] == pytest.approx((13, -6.5), abs=0.1)
    assert np.all(np.diff(line[:, 1]) < 0.02)  # no bulge either way
    assert np.abs(np.diff(line[:, 1]) / np.diff(line[:, 0])).max() < 0.12


def test_a_big_change_of_width_is_a_long_taper():
    x = SimpleNamespace(arms=[arm((1, 0), (-9.5, 5), 1.0), arm((-1, 0), (-5, 5), 1.0)])
    lines = through_sides(x, tee(4.5))
    line = min(lines, key=lambda q: q[:, 1].min())
    assert abs(line[-1][0] - line[0][0]) > 20.0
    assert np.abs(np.diff(line[:, 1]) / np.diff(line[:, 0])).max() < 0.45


def test_hairlines_between_road_pieces_are_closed_and_real_gaps_are_not():
    x = SimpleNamespace(centre=np.zeros(2))
    paved = shapely.union_all([shapely.box(-20, 0, 20, 5), shapely.box(-20, 5.02, 20, 10),
                               shapely.box(-20, 11.5, 20, 15)])  # fmt: skip
    route = np.array([shapely.box(-20, -5, 20, -0.03)], object)
    whole = shapely.union_all([paved, *route, _slits([x], paved, route, shapely.Polygon())])
    assert sorted(round(p.area) for p in shapely.get_parts(whole)) == [140, 600]


def test_notches_are_found_and_real_corners_are_not():
    from driftmaps.geometry.outline_photo import notches

    road = shapely.union_all([shapely.box(-60, -4, 60, 4), shapely.box(-4, 0, 4, 60)])
    assert notches(road) == ([], [])  # square corners
    spur, dent = shapely.box(20, 4, 21, 4.8), shapely.box(-30, 3, -29, 4)
    spurs, dents = notches(road.union(spur).difference(dent))
    assert len(spurs) == len(dents) == 1
    assert spurs[0].intersects(spur) and dents[0].intersects(dent)


def test_an_outline_is_moved_until_it_fits():
    from driftmaps.geometry.network import _until_it_fits

    class Edge:
        """Sees a straight curb 2 m further out, but moves only half of the way at a time."""

        def __init__(self, road):
            ring = shapely.get_coordinates(road.exterior.segmentize(0.5))[:-1]
            top = (ring[:, 1] > 0) & (np.abs(ring[:, 0]) < 30)
            self.ring, self.normal = ring, np.tile([0.0, 1.0], (len(ring), 1))
            self.move = np.where(top, 0.5 * (6.0 - ring[:, 1]), 0.0)
            self.wrong = float(np.abs(self.move).sum())
            self.seen, self.soft = np.full(len(ring), np.nan), np.zeros(len(ring), bool)
            self.missed, self.near = None, 1.0

    road = shapely.box(-40, -4, 40, 4)
    more, less = _until_it_fits(road, [Edge(road)], shapely.Point(0, 0).buffer(60),
                                lambda now, steep=2: [Edge(now)])  # fmt: skip
    assert less.area < 0.1
    top = more.bounds[3]
    assert 5.7 < top <= 6.01


def test_a_curb_that_swings_to_and_fro_is_found_and_corners_and_bays_are_not():
    assert wobbles(np.asarray(tee().exterior.coords)) == []
    bay = tee().union(shapely.Polygon([(20, 4), (32, 7.5), (45, 7.5), (57, 4)]))
    assert wobbles(np.asarray(bay.exterior.coords)) == []
    x = np.arange(-80.0, 80.0, 0.5)
    far = np.stack([x, -5 + 0.35 * np.sin(2 * np.pi * x / 12.0)], axis=1)
    wavy = shapely.Polygon([*far, (80, 5), (-80, 5)])
    assert wobbles(np.asarray(wavy.exterior.coords))


def test_no_strip_of_nothing_is_left_round_an_island():
    """A bulb's road was drawn round a circle, the island that stands there is a drop: thin
    crescents between them are road. A lawn between two roads stays, and so does a wide gap."""
    from driftmaps.geometry.network import _beside_islands

    ring = shapely.Point(0, 0).buffer(13.0).difference(shapely.Point(0, 0).buffer(6.0))
    drop = shapely.affinity.scale(shapely.Point(0, 0).buffer(6.0), 0.85, 1.0)
    none = np.zeros(0, object)
    whole = shapely.union_all([ring, drop, _beside_islands(ring, drop, none)])
    assert shapely.Point(0, 0).buffer(12.9).difference(whole).area < 0.05
    assert _beside_islands(ring, drop, none).intersection(drop).area < 0.05
    small = shapely.Point(0, 0).buffer(3.0)
    assert _beside_islands(ring, small, none).is_empty


def test_a_thin_hole_between_two_pieces_of_road_is_road_and_a_real_island_is_not():
    from driftmaps.geometry.network import _thin_holes

    route = shapely.box(np.arange(-50, 50, 5.0), -4, np.arange(-45, 55, 5.0), 4)
    cut = shapely.box(-50, 3.5, 50, 9)  # the photo's curb, 0.5 m in from the route's edge
    paved = shapely.box(-50, 3.5, 50, 9).difference(shapely.box(0, 3.4, 4, 3.9))
    paved = paved.difference(shapely.box(20, 5, 24, 7))  # two metres wide: something stands there
    got = _thin_holes(paved, shapely.Polygon(), route, cut)
    assert abs(got.area - 1.6) < 0.5 and got.bounds[0] > -0.1 and got.bounds[2] < 4.1
    thin = shapely.box(-30, 5, -20, 5.4)  # a narrow median of concrete
    assert _thin_holes(paved.difference(thin), thin, route, cut).intersection(thin).is_empty


def test_intersections_are_read_side_by_side_only_where_they_do_not_meet():
    from driftmaps.geometry.network import _waves

    discs = [shapely.Point(x, 0).buffer(10.0) for x in (0, 15, 100, 30, 115, 200)]
    waves = _waves(discs)
    assert waves == [[0, 2, 5], [1, 4], [3]]
    assert _waves([]) == []
    for wave in waves:  # none of a group meets another of it
        assert not any(discs[a].intersects(discs[b]) for a in wave for b in wave if a != b)


def test_a_road_beyond_the_routes_end_is_joined_to_that_end():
    """The pin lies between two nodes of the street and the street bends at the second."""
    from driftmaps.geometry.network import _back_to_the_route

    p, d, end = np.zeros(2), np.array([-0.91, -0.41]), np.array([20.0, 19.0])
    got = _back_to_the_route(p, d, 4.0, end, True)
    assert shapely.LineString([end, p]).buffer(3.9, cap_style="flat").difference(got).area < 0.2
    assert not got.intersects(shapely.Point(-d * 28.0).buffer(4.0))
    # A road that turns off along the route goes straight back through its node, as ever.
    got = _back_to_the_route(p, d, 4.0, np.array([3.0, 2.0]), True)
    assert got.contains(shapely.Point(-d * 4.5))
    got = _back_to_the_route(p, d, 4.0, end, False)
    assert got.contains(shapely.Point(-d * 28.0))
