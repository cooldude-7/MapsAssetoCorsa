"""The game crashes where the AI line has no solid ground below it."""

from __future__ import annotations

import numpy as np
import pytest

from driftmaps.ac.ai_line import build_ai_line
from driftmaps.geometry.ai_ground import ground_below, rest_on_ground


def _slab(x0, x1, y=0.0, half=4.0):
    a, b, c, d = ([x0, y, -half], [x1, y, -half], [x1, y, half], [x0, y, half])
    return np.array([[a, c, b], [a, d, c]], np.float64)


def _line(y=0.0, x1=100.0):
    x = np.arange(0.5, x1, 1.0)
    pts = np.stack([x, np.broadcast_to(y, x.shape), np.zeros_like(x)], axis=1)
    return build_ai_line(pts, 3.0, 3.0, closed=False)


def _with(tris, patch):
    q = patch.positions[patch.indices.reshape(-1, 3)]
    return {**tris, "1ROAD_ai": q}


def test_a_good_line_stays_as_it_is():
    tris = {"1ROAD_a": _slab(-5.0, 105.0), "grass": _slab(-5.0, 105.0, 0.3)}
    ai = _line()
    got, patch, wrong = rest_on_ground(ai, tris)
    assert got is ai and patch is None and wrong == 0
    assert ground_below(ai, tris) == pytest.approx(0.5, abs=1e-4)


def test_a_line_under_the_road_is_lifted_onto_it():
    tris = {"1ROAD_a": _slab(-5.0, 105.0, 0.9)}
    ai = _line()
    assert np.isnan(ground_below(ai, tris)).all()  # the game finds nothing: a crash
    got, patch, wrong = rest_on_ground(ai, tris)
    assert patch is None and wrong == len(ai.positions)
    assert ground_below(got, tris) == pytest.approx(0.5, abs=1e-4)


@pytest.mark.parametrize("gap", [(40.2, 41.3), (30.0, 60.0), (-5.0, 12.0), (90.0, 105.0)])
def test_a_gap_gets_a_strip_of_road(gap):
    tris = {"1ROAD_a": _slab(-5.0, gap[0]) if gap[0] > -5 else _slab(gap[1], 105.0),
            "1ROAD_b": _slab(gap[1], 105.0) if gap[1] < 105 else _slab(-5.0, gap[0]),
            "1WALL_c": _slab(-5.0, 105.0), "decal": _slab(-5.0, 105.0)}  # fmt: skip
    ai = _line()
    assert np.isnan(ground_below(ai, tris)).any()
    got, patch, wrong = rest_on_ground(ai, tris)
    assert wrong > 0 and patch is not None
    below = ground_below(got, _with(tris, patch))
    assert np.isfinite(below).all() and below == pytest.approx(0.5, abs=0.06)
    assert patch.positions[:, 1] == pytest.approx(0.0, abs=0.06)  # no step to drive over


def test_a_road_far_below_is_not_the_lines_own():
    """A bridge deck that is missing: the line stays up there, on a strip."""
    tris = {"1ROAD_a": _slab(-5.0, 45.0, 8.0), "1ROAD_b": _slab(55.0, 105.0, 8.0),
            "1ROAD_under": _slab(-5.0, 105.0, 0.0)}  # fmt: skip
    got, patch, _ = rest_on_ground(_line(8.0), tris)
    assert np.asarray(got.positions)[:, 1] == pytest.approx(8.5, abs=1e-3)
    assert ground_below(got, _with(tris, patch)) == pytest.approx(0.5, abs=0.06)
