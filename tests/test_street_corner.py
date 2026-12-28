import numpy as np
import pytest
import shapely

from driftmaps.geometry.road import road_columns
from driftmaps.geometry.street_corner import CORNER_RADIUS_M


class Bend:
    """A level street of 1 m stations that turns left by `turn` degrees on a 4 m radius."""

    closed = False

    def __init__(self, turn=90.0, half=7.0, radius=4.0):
        k = np.zeros(160)
        n = max(round(np.radians(turn) * radius), 1)
        k[80 : 80 + n] = np.radians(turn) / n
        a = np.cumsum(k)
        self.forward = np.c_[np.cos(a), np.zeros(160), -np.sin(a)]
        self.left = np.c_[-np.sin(a), np.zeros(160), -np.cos(a)]
        self.centre = np.cumsum(self.forward, axis=0)
        self.curvature = k
        self.half_width = np.full(160, half)

    def __len__(self):
        return len(self.centre)


def from_centre(m, edge):
    return shapely.distance(shapely.LineString(m.centre[:, [0, 2]]), shapely.points(edge))


@pytest.mark.parametrize("radius", [3.0, 4.0, 6.0, 7.4])
def test_inside_edge_turns_a_rounded_corner(radius):
    m = Bend(radius=radius)
    if radius > 7.0:  # just wide enough, but for one station: the edge does not cross itself
        m.curvature = m.curvature.copy()
        m.curvature[85] = 1 / 4.0
    edge = road_columns(m, m.half_width)[:, [0, 2]]
    # Nowhere nearer to the centre line than the road is wide, and rounded, not a point.
    assert from_centre(m, edge).min() > 6.6
    assert np.hypot(*np.diff(edge, axis=0).T).max() < 1.5
    bend = np.unwrap(np.arctan2(*np.diff(edge, axis=0).T))
    assert np.abs(np.diff(bend)).max() < 1.5 / CORNER_RADIUS_M


def test_columns_of_a_corner_do_not_cross():
    m = Bend()
    lines = [
        shapely.LineString(road_columns(m, m.half_width + o)[:, [0, 2]]) for o in (0, 0.6, 2.4, 4.4)
    ]
    for a, b in zip(lines[:-1], lines[1:], strict=True):
        assert a.is_simple and not a.crosses(b)


@pytest.mark.parametrize("turn, radius", [(30.0, 30.0), (170.0, 12.0)])
def test_ordinary_bends_are_left_alone(turn, radius):
    m = Bend(turn, half=4.0, radius=radius)
    want = m.centre + m.left * 4.0
    assert road_columns(m, 4.0) == pytest.approx(want, abs=0.02)
