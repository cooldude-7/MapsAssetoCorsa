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
