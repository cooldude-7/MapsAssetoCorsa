"""The game crashes where one of its three rays per AI point finds no solid ground."""

from __future__ import annotations

import numpy as np
import pytest

from driftmaps.ac.ai_line import build_ai_line
from driftmaps.geometry.ai_ground import HALF_M, UNDER_M, rays_that_miss, rest_on_ground


def _slab(x0, x1, y=0.0, z0=-4.0, z1=4.0):
    a, b, c, d = ([x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1])
    return np.array([[a, c, b], [a, d, c]], np.float64)


def _line(y=0.0, x1=100.0, climb=0.0):
    x = np.arange(0.5, x1, 1.0)
    pts = np.stack([x, y + climb * x, np.zeros_like(x)], axis=1)
    return build_ai_line(pts, 3.0, 3.0, closed=False)


def _with(tris, road):
    return {**tris, "1ROAD_ai": road.positions[road.indices.reshape(-1, 3)]}


def test_a_good_line_stays_as_it_is_and_the_hidden_road_is_under_the_visible_one():
    tris = {"1ROAD_a": _slab(-5.0, 105.0), "grass": _slab(-5.0, 105.0, 0.3)}
    ai = _line()
    got, road, wrong = rest_on_ground(ai, tris)
    assert got is ai and wrong == 0 and not rays_that_miss(ai, tris).any()
    assert road.positions[:, 1] == pytest.approx(-UNDER_M, abs=1e-4)
    assert np.abs(road.positions[:, 2]).max() == pytest.approx(HALF_M)


def test_the_hidden_road_stays_under_a_steep_one():
    climb = 0.15
    hill = _slab(-5.0, 105.0)
    hill[..., 1] = climb * hill[..., 0]
    _, road, _ = rest_on_ground(_line(climb=climb), {"1ROAD_a": hill})
    under = climb * road.positions[:, 0] - road.positions[:, 1]
    assert under == pytest.approx(UNDER_M, abs=1e-3)


@pytest.mark.parametrize("crack", [(0.55, 0.65), (-0.6001, -0.5999)])
def test_a_crack_beside_the_line_like_in_the_crash_report(crack):
    """The middle has road, 0.6 m beside it there is none."""
    tris = {"1ROAD_a": _slab(-5.0, 105.0, z1=crack[0]), "1ROAD_b": _slab(-5.0, 105.0, z0=crack[1]),
            "1WALL_c": _slab(-5.0, 105.0), "decal": _slab(-5.0, 105.0)}  # fmt: skip
    ai = _line()
    miss = rays_that_miss(ai, tris)
    assert not miss[:, 1].any() and miss.any()
    got, road, wrong = rest_on_ground(ai, tris)
    assert got is ai and wrong == 0
    assert not rays_that_miss(got, _with(tris, road)).any()


def test_a_line_under_the_road_is_lifted_onto_it():
    tris = {"1ROAD_a": _slab(-5.0, 105.0, 0.9)}
    got, _, wrong = rest_on_ground(_line(), tris)
    assert wrong == len(got.positions)
    assert np.asarray(got.positions)[:, 1] == pytest.approx(1.4, abs=1e-4)


@pytest.mark.parametrize("gap", [(40.2, 41.3), (30.0, 60.0), (-5.0, 12.0), (90.0, 105.0)])
def test_a_gap_is_filled_level_with_the_road(gap):
    tris = {"1ROAD_a": _slab(-5.0, gap[0]) if gap[0] > -5 else _slab(gap[1], 105.0),
            "1ROAD_b": _slab(gap[1], 105.0) if gap[1] < 105 else _slab(-5.0, gap[0])}  # fmt: skip
    ai = _line()
    assert rays_that_miss(ai, tris).any()
    got, road, wrong = rest_on_ground(ai, tris)
    assert wrong > 0 and not rays_that_miss(got, _with(tris, road)).any()
    x = np.asarray(got.positions)[:, 0]
    over = (road.positions[:, 1].reshape(-1, 4) > -1e-3).all(axis=1)
    assert (over == ((x > gap[0]) & (x < gap[1]))).all()  # level there, hidden elsewhere


def test_a_road_far_below_is_not_the_lines_own():
    """A bridge deck that is missing: the line stays up there, on its own road."""
    tris = {"1ROAD_a": _slab(-5.0, 45.0, 8.0), "1ROAD_b": _slab(55.0, 105.0, 8.0),
            "1ROAD_under": _slab(-5.0, 105.0, 0.0)}  # fmt: skip
    got, road, _ = rest_on_ground(_line(8.0), tris)
    assert np.asarray(got.positions)[:, 1] == pytest.approx(8.5, abs=1e-3)
    assert road.positions[:, 1].min() > 7.8
