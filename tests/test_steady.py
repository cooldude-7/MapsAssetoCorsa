"""A street keeps its width (`geometry.steady`)."""

import numpy as np

from driftmaps.geometry.road_fit import _over_bridges
from driftmaps.geometry.steady import hold, steady, steady_edge

S = np.arange(600.0)


def _bump(at, length, height):
    return np.where(np.abs(S - at) < length / 2, height, 0.0)


def test_a_hidden_curb_does_not_pinch_the_street():
    seen = np.full(600, 1.5)
    seen[200:300] = np.nan
    assert np.allclose(hold(seen, S), 1.5)
    seen[200:] = np.nan  # never seen again: the map's width, but not at once
    out = hold(seen, S)
    assert np.allclose(out[:340], 1.5) and np.allclose(out[460:], 0.0)
    assert np.abs(np.diff(out)).max() < 0.03
    assert not hold(np.full(600, np.nan), S).any()


def test_small_short_swings_are_flattened_and_lanes_stay():
    base = 4.5 + np.where(S > 450, 0.8, 0.0)  # wider for good from there on
    assert np.allclose(steady(base, S), base)
    assert np.allclose(steady(base + _bump(150, 50, 0.7), S), base)
    assert np.allclose(steady(base - _bump(250, 60, 2.0), S), base)
    lane = base + _bump(150, 60, 3.0)
    assert np.allclose(steady(lane, S), lane)
    long = base + _bump(250, 150, 0.7)
    assert np.allclose(steady(long, S), long)


def test_a_bridge_is_as_wide_as_its_road():
    half = np.full(600, 5.5)
    deck = (S > 290) & (S < 310)
    sure = (S < 270) | (S > 330)
    half[~sure] = 3.3
    assert np.allclose(_over_bridges(half, S, deck, sure), 5.5)
    assert np.allclose(_over_bridges(half, S, deck, S < 270), half)  # one side unknown


def test_half_a_street_beside_an_island_is_not_as_wide_as_the_whole():
    seen = np.where((S < 200) | (S >= 300), 1.1, np.nan)
    island = (S >= 200) & (S < 300)
    whole = np.full(600, 3.0)
    assert np.allclose(steady_edge(seen, whole, S, np.zeros(600)), 4.1)
    assert np.allclose(steady_edge(seen, whole, S, island), np.where(island, 3.0, 4.1))
