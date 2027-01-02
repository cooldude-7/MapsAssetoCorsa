"""The bulb on the outside of a street's sharp bend (`geometry.elbow`)."""

import numpy as np
import pytest
import shapely

from driftmaps.geometry import elbow

HALF = 4.0


class Scan:
    """Asphalt (0.6) where `road` is, 12 cm below the lawns (0.85) round it."""

    def __init__(self, road):
        self.road = road

    def patch(self, *_a):
        return self

    def _on(self, p):
        return shapely.contains_xy(self.road, p[:, 0], p[:, 1])

    def lights(self, p):
        return np.where(self._on(p), 0.6, 0.85)

    def heights(self, p):
        return 0.02 * p[:, 0] + np.where(self._on(p), 0.0, 0.12)


def corner():
    """(points of a street that turns right at the origin, its asphalt)"""
    u = np.linspace(0.0, np.pi / 2, 20)[1:-1]
    bend = np.stack([-10.0 + 10.0 * np.sin(u), 10.0 - 10.0 * np.cos(u)], axis=1)
    xz = np.concatenate([np.stack([np.arange(-60.0, -9.0), np.zeros(51)], axis=1), bend,
                         np.stack([np.zeros(51), np.arange(10.0, 61.0)], axis=1)])  # fmt: skip
    return xz, shapely.LineString(xz).buffer(HALF, cap_style="flat")


def added(extra):
    xz, street = corner()
    (at,) = elbow.bends(xz)
    scan = Scan(shapely.union_all([street, extra]))
    return street, elbow.bulb(scan, street, xz, np.full(len(xz), HALF), at)


def test_the_bulb_at_an_elbow_belongs_to_the_street():
    real = shapely.Point(-1.0, 1.0).buffer(8.5)
    street, got = added(real)
    whole, real = street.union(got), street.union(real)
    assert whole.symmetric_difference(real).area < 0.25 * real.difference(street).area
    line = shapely.segmentize(whole.exterior, 0.5)  # no step where the two meet
    q = shapely.get_coordinates(shapely.line_interpolate_point(line, np.arange(5, 150, 2.0)))
    turn = np.abs(np.diff(np.unwrap(np.arctan2(*np.diff(q, axis=0).T))))
    assert np.sort(turn)[-5] < 0.6  # (the street's two square ends have corners)


def test_a_lane_that_is_only_two_metres_wider_in_its_bend():
    """Its outer curb goes round at 9 m, the inner one at 6 m and not at 1 m."""
    inner = shapely.Point(-10.0, 10.0).buffer(6.0)
    real = shapely.Point(-5.0, 5.0).buffer(9.0).difference(shapely.box(-20, 5, -5, 20) | inner)
    street, got = added(real)
    want = real.difference(street).area
    assert got is not None and got.area == pytest.approx(want, rel=0.5), want


@pytest.mark.parametrize("extra", [
    shapely.Point(99.0, 99.0).buffer(1.0),  # nothing there
    shapely.box(-3.0, -30.0, 2.5, 0.0),  # a driveway
    shapely.box(-60.0, -40.0, 60.0, 0.0),  # a yard
])  # fmt: skip
def test_no_bulb_where_there_is_none(extra):
    assert added(extra)[1] is None


def test_only_sharp_bends():
    u = np.linspace(0.0, 1.5, 200)
    assert elbow.bends(80.0 * np.stack([np.sin(u), np.cos(u)], axis=1)) == []
    assert [k for _, k in elbow.bends(corner()[0])] in ([1], [-1])
