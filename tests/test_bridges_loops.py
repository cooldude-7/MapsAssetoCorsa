"""Bridges and turning loops have the curbs the laser scan shows."""

import numpy as np
import shapely

from driftmaps.geometry.road_fit import RoadFit, _unread_decks


def _fit(left, right):
    n = len(left)
    yes = np.ones(n, bool)
    return RoadFit(np.full(n, 4.5), np.zeros(n), yes, yes, edge_left=left, edge_right=right)


def test_a_bridge_whose_curbs_are_seen_is_no_fixed_deck():
    deck = np.zeros(200, bool)
    deck[40:80] = deck[120:160] = True
    left, right = np.full(200, 6.0), np.full(200, 5.5)
    left[120:145] = np.nan  # most of the second one is hidden
    unread, seen = _unread_decks(deck, _fit(left, right))
    assert np.flatnonzero(seen).tolist() == list(range(40, 80))
    assert np.flatnonzero(unread).tolist() == list(range(120, 160))


def test_railings_seen_here_and_there_are_no_curbs():
    deck = np.zeros(200, bool)
    deck[40:80] = True
    left = 6.0 + 1.5 * np.sin(np.arange(200) / 4.0)
    unread, seen = _unread_decks(deck, _fit(left, np.full(200, 5.5)))
    assert not seen.any() and (unread == deck).all()
    unread, seen = _unread_decks(deck, _fit(np.full(200, np.nan), np.full(200, np.nan)))
    assert not seen.any() and (unread == deck).all()


def test_a_turning_loops_island_is_as_the_laser_scan_has_it():
    from driftmaps.geometry.network import _loops_as_scanned

    drawn, far = shapely.Point(0, 0).buffer(8.0), shapely.Point(60, 0).buffer(8.0)
    real = shapely.Point(1.0, 0.5).buffer(8.3)
    pole, disc = shapely.Point(3, 3).buffer(0.8), shapely.Point(0, 0).buffer(30.0)
    assert _loops_as_scanned([drawn, far], [(disc, [pole, real])]) == [real, far]
    assert _loops_as_scanned([drawn], [(disc, [pole])]) == [drawn]


def test_a_median_that_was_begun_too_late_goes_on_into_the_intersection():
    from driftmaps.geometry.network import _islands_as_scanned

    none, disc = shapely.Polygon(), shapely.Point(0, 0).buffer(16.0)
    late = shapely.box(27, -2, 90, 2)
    real = shapely.box(9, -2, 45, 2)  # as far as the scan was read round there
    other = shapely.box(-14, 6, -10, 8)
    got = _islands_as_scanned([(late, "raised_grass")], [(disc, [real, other])], none, none, None)
    whole = max((p for p, _ in got), key=lambda p: p.area)
    assert whole.symmetric_difference(shapely.box(9, -2, 90, 2)).area < 1.0
    assert len(got) == 2
    # One beside another road, which the scan does not join to it, stays as it is.
    got = _islands_as_scanned([(late, "raised_grass")], [(disc, [other])], none, none, None)
    assert got[0][0].equals(late)


def test_the_lawn_inside_a_small_loop_is_no_missing_island():
    from types import SimpleNamespace

    from driftmaps.mapcheck import photo_edge

    lawn = shapely.box(-8, -5, 8, 5)
    loop = shapely.box(-16, -13, 16, 13).difference(lawn)

    class Scan:
        def heights(self, at):
            return np.zeros(np.shape(at)[:-1])

    net = SimpleNamespace(polygons={"islands": None})
    found = photo_edge.standing, photo_edge.with_noses, photo_edge.with_holes
    try:
        photo_edge.standing = lambda scan, road, area: ([lawn.buffer(-1)], [])
        photo_edge.with_noses = lambda scan, got, road: got
        photo_edge.with_holes = lambda scan, got, medians: got
        assert photo_edge.islands_off(net, loop, Scan(), (0, 0), 30.0) == ([], [])
        paved = loop.union(lawn)
        assert len(photo_edge.islands_off(net, paved, Scan(), (0, 0), 30.0)[0]) == 1
    finally:
        photo_edge.standing, photo_edge.with_noses, photo_edge.with_holes = found


def test_a_medians_end_just_beyond_the_intersection_is_as_the_scan_has_it():
    from driftmaps.geometry.network import _islands_as_scanned

    none, disc = shapely.Polygon(), shapely.Point(0, 0).buffer(16.0)
    drawn = shapely.box(17, -2, 90, 2.6)  # square, and too wide
    real = shapely.LineString([(20, 0), (27, 0)]).buffer(2.0).union(shapely.box(20, -2, 28, 2))
    sure = []
    got = _islands_as_scanned([(drawn, "raised_grass")], [(disc, [real])], none, none, None, sure)
    (p, _), = got
    assert p.intersection(shapely.box(0, -9, 25, 9)).symmetric_difference(
        real.intersection(shapely.box(0, -9, 25, 9))).area < 1.5  # fmt: skip
    assert p.bounds[2] > 89.9 and shapely.union_all(sure).area > 15.0
    # A piece of it only, where a planted one falls apart in the scan: as it was.
    bit = shapely.box(22, -1, 24, 1)
    got = _islands_as_scanned([(drawn, "raised_grass")], [(disc, [bit])], none, none, None)
    assert got[0][0].equals(drawn)


def test_a_long_median_that_two_intersections_share_stays_whole():
    """The first one's scan shows its west half, which the drawn one only just touches: it was
    left out as a second island on the same spot."""
    from driftmaps.geometry.network import _islands_as_scanned

    none = shapely.Polygon()
    drawn = shapely.box(-2, -1, 100, 1)
    west, east = shapely.box(-32, -1, 1, 1), shapely.box(18, -1, 100, 1)
    stand = [(shapely.Point(-38, 0).buffer(30.0), [west]),
             (shapely.Point(60, 0).buffer(30.0), [east])]  # fmt: skip
    for places in (stand, stand[::-1]):
        ((got, kind),) = _islands_as_scanned([(drawn, "raised_concrete")], places, none, none, None)
        assert kind == "raised_concrete"
        got = got.intersection(shapely.box(-99, -9, 85, 9))  # (its far end is another place's)
        assert got.symmetric_difference(shapely.box(-32, -1, 85, 1)).area < 1.0
