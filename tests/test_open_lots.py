"""Asphalt that lies open to the street, and the paint at the intersections beside it."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry import curb_scan
from driftmaps.geometry import intersections as ix
from driftmaps.geometry.network import _into_forks, _lane_goes_on, level_lots
from driftmaps.geometry.open_lots import lot_behind

ROAD = shapely.box(-40, -4, 40, 4)
LOT = shapely.box(-12, 4, 10, 18)  # a store's forecourt, level with the road


class Reader:
    """Asphalt (dark to the laser) on the road and the lot, a raised bright verge elsewhere."""

    def points(self, areas):
        x0, z0, x1, z1 = areas[0][0].bounds
        rng = np.random.default_rng(int(abs(x0) * 7 + abs(z0) * 13))
        xz = rng.uniform((x0, z0), (x1, z1), (int((x1 - x0) * (z1 - z0) * 20), 2))
        on = shapely.contains_xy(ROAD.union(LOT), xz)
        y = 50.0 + rng.normal(0.0, 0.01, len(xz)) + 0.15 * ~on
        light = np.where(on, 12000, 30000)
        return SimpleNamespace(xz=xz, y=y, cls=np.full(len(xz), 2), intensity=light)


def _scan():
    return curb_scan.CurbScan(Reader()).patch((0.0, 5.0), 45.0)


def test_an_open_lot_is_found_as_far_as_its_asphalt_goes():
    lot = lot_behind(_scan(), None, ROAD, (0.0, 6.0), shapely.Polygon())
    assert lot.symmetric_difference(LOT).area < 0.1 * LOT.area
    house = shapely.box(-12, 12, 10, 30)
    less = lot_behind(_scan(), None, ROAD, (0.0, 6.0), house)
    assert less.intersection(house).area < 0.01 and less.area > 0.85 * LOT.difference(house).area


def test_a_lawn_beside_the_road_is_no_lot():
    assert lot_behind(_scan(), None, ROAD, (25.0, 6.0), shapely.Polygon()).is_empty


def test_the_ground_joins_an_open_lot_level_with_the_road():
    net = SimpleNamespace(lot_edge=shapely.box(-10, 4, 10, 9), height=lambda xz: 50 + 0 * xz[:, 0])
    edge = np.array([[-20.0, 50.3, 9.0], [0.0, 50.3, 9.0], [20.0, 50.3, 9.0]])
    assert level_lots(net, edge)[:, 1].tolist() == [50.3, 50.0, 50.3]


def _piece(index, a, b, nodes, oneway=0):
    n = 31
    xz = np.linspace(a, b, n)
    s = np.hypot(*(xz - xz[0]).T)
    t = (xz[-1] - xz[0]) / s[-1]
    centre = np.stack([xz[:, 0], 0 * s, xz[:, 1]], axis=1)
    left = np.tile([t[1], 0.0, -t[0]], (n, 1))

    class Model(SimpleNamespace):
        def __len__(self):
            return n

    model = Model(s=s, centre=centre, left=left, half_width=np.full(n, 4.0),
                  bank=np.zeros(n), up=np.tile([0.0, 1.0, 0.0], (n, 1)))  # fmt: skip
    return SimpleNamespace(index=index, model=model, xz=xz, highway="residential", oneway=oneway,
                           start_node=nodes[0], end_node=nodes[1], length=float(s[-1]))  # fmt: skip


@pytest.mark.parametrize("turned", [False, True])
def test_the_yellow_line_runs_on_between_the_two_branches_of_a_street(turned):
    """A street mapped as a fork before an intersection: one branch in, one out."""
    street = _piece(0, (50, 0), (0, 0), (9, 1)) if turned else _piece(0, (0, 0), (50, 0), (1, 9))
    sides = [street, _piece(1, (0, 0), (-20, 4), (1, 2), 1),
             _piece(2, (-20, -4), (0, 0), (3, 1), 1)]  # fmt: skip
    line = SimpleNamespace(colour="yellow", offset=0.0, width=0.1, keep=np.ones(30, bool))
    nose = shapely.box(-15, -1, -12, 1)
    (got,) = _into_forks(sides, {0: [(street, [line])]}, nose)
    x0, z0, x1, z1 = got.bounds
    assert x0 == pytest.approx(-12.0, abs=0.6) and x1 > 0.0  # from its own end to the island
    assert max(abs(z0), abs(z1)) < 0.2
    sides[2].oneway = -1  # both lead away: that is no street going on
    assert _into_forks(sides, {0: [(street, [line])]}, nose) == []


def test_a_lane_goes_on_between_its_lines():
    def line(offset):
        return SimpleNamespace(colour="white", offset=np.full(60, offset), keep=np.ones(59, bool))

    class Lanes(SimpleNamespace):
        def __len__(self):
            return 60

    assert _lane_goes_on(Lanes(lines=[line(-1.1), line(1.4)]), 30, 0.3) == pytest.approx(0.15)
    assert np.isnan(_lane_goes_on(Lanes(lines=[line(1.4)]), 30, 0.3))


def test_the_stop_line_reaches_the_centre_line_the_photo_shows():
    """In the last metres there are no lines to read: the middle of the road is no centre line."""
    leg = SimpleNamespace(
        lanes=SimpleNamespace(lines=[1]), oneway=False, sgn=-1.0, length=80.0,
        approach_span=lambda d, right=True: (-5.0, 1.8 if d > 11 else -0.2),
    )  # fmt: skip
    assert ix._to_the_centre(leg, 10.0, (-5.0, -0.2), True) == (-5.0, 1.8)
    leg.lanes.lines = []
    assert ix._to_the_centre(leg, 10.0, (-5.0, -0.2), True) == (-5.0, -0.2)
