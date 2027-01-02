"""Painted lines of whole streets: through turn lanes, solid where Ontario's rules say so."""

import numpy as np
import pytest
import shapely

from driftmaps.geometry.network import BEYOND_ISLAND_M2, _up_to_islands
from driftmaps.geometry.road_fit import PaintLine, RoadFit, _no_passing, _take_lines

S = np.arange(0.0, 101.0)
N = len(S)
DASHED = (S[:-1] % 9.0) < 3.0


def _fit(half=7.0, lines=(), use=True):
    layout = (np.full(N, v) for v in (-half, half, -half + 1, half - 1))
    return RoadFit(np.full(N, half), np.zeros(N), np.ones(N, bool), np.full(N, use), list(lines),
                   *layout, np.full(N, 2), np.full(N, 1))  # fmt: skip


def _line(colour, offset, keep=DASHED):
    return PaintLine(colour, np.full(N, offset), 0.12, keep.copy(), "lane")


@pytest.mark.parametrize(
    "half, white, solid",
    [
        (7.0, [3.5, -3.5], True),  # two lanes each way: no passing
        (4.6, [3.9, -3.9], False),  # edge lines of a two-lane road
        (7.0, [], False),
    ],
)
def test_a_yellow_line_beside_two_lanes_is_solid(half, white, solid):
    lines = [_line("yellow", 0.0), *(_line("white", o) for o in white)]
    out = _no_passing(lines, _fit(half), S)
    assert out[0].keep[10:90].all() == solid
    assert all((p.keep == DASHED).all() for p in out[1:])
    assert solid or (out[0].keep == DASHED).all()


def test_the_lines_of_a_middle_turn_lane_stay_broken():
    lines = [_line("yellow", 1.8), _line("yellow", -1.8), _line("white", 5.3), _line("white", -5.3)]
    for p in _no_passing(lines, _fit(8.8), S):
        assert (p.keep == DASHED).all()


@pytest.mark.parametrize("turned", [False, True])
def test_a_short_piece_gets_the_lines_of_its_street(turned):
    """A street along x = 0 read whole; the piece's own line lies 0.8 m beside it."""
    line = np.stack([np.zeros(N), S], axis=1)
    left = np.tile([1.0, 0.0], (N, 1))
    whole = _fit(lines=[_line("yellow", 0.5), _line("white", 3.5)])
    z = np.arange(30.0, 61.0)
    z = z[::-1] if turned else z
    way = -1.0 if turned else 1.0
    geo = (np.arange(31.0), np.stack([np.full(31, 0.8), z], axis=1),
           np.tile([0.0, way], (31, 1)), np.tile([way, 0.0], (31, 1)))  # fmt: skip
    piece = RoadFit(np.full(31, 7.0), np.zeros(31), np.ones(31, bool), np.zeros(31, bool), [])
    assert _take_lines(piece, geo, whole, line, left)
    assert piece.use.all()
    at = [float(geo[1][15, 0] + geo[3][15, 0] * p.offset[15]) for p in piece.lines]
    assert at == pytest.approx([0.5, 3.5])
    assert (int(piece.n_right[0]), int(piece.n_left[0])) == ((1, 2) if turned else (2, 1))
    nothing = _fit(use=False)
    assert not _take_lines(piece, geo, nothing, line, left)


def test_a_stop_line_ends_at_the_island_of_a_turn_lane():
    bar, island = shapely.box(0, 0, 9, 0.45), shapely.box(6, -1, 7.5, 1)
    (left,) = _up_to_islands([bar], island)
    assert left.bounds == pytest.approx((0, 0, 6, 0.45))
    assert len(_up_to_islands([shapely.box(0, 0, 12, 0.45)], island)) == 2  # a lane behind it
    assert _up_to_islands([bar], shapely.Polygon())[0].equals(bar)
    assert BEYOND_ISLAND_M2 > 1.0
