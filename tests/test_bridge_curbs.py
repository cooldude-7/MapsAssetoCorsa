"""A bridge goes as wide as its own curbs in the laser scan are apart."""

import numpy as np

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
