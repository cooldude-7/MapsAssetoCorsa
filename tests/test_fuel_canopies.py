"""Gas station canopies found among plain buildings (`geometry.fuel_canopies`): made-up
outlines, heights and photo."""

from __future__ import annotations

import numpy as np
import pytest
import shapely

from driftmaps.geo.buildings import Footprint
from driftmaps.geometry.fuel_canopies import split_canopies

BAR, KIOSK = shapely.box(-15, 0, 15, 8), shapely.box(-5, 8, 5, 24)


def _fp(fid, g, **tags):
    return Footprint(fid, "osm", shapely.get_coordinates(g.exterior), tags or {"building": "yes"})


class Photo:
    def __init__(self, rgbn=(120, 120, 118, 105)):
        self.rgbn = rgbn

    def square(self, x0, z0, size, px):
        return np.tile(np.array(self.rgbn, np.float32), (px, px, 1))


def _height(top):
    return lambda xz: np.where(shapely.contains_xy(BAR, xz[:, 0], xz[:, 1]), top, 4.0)


def _split(fps, stations=((0.0, 10.0),), top=5.2, photo=None):
    return split_canopies(fps, [np.array(p) for p in stations], lambda a: a, lambda a: a,
                          _height(top), photo or Photo())  # fmt: skip


def test_a_canopy_joined_to_its_kiosk_is_cut_off():
    out = _split(
        [_fp("osm:w1", shapely.union(BAR, KIOSK)), _fp("osm:w2", shapely.box(60, 60, 80, 80))]
    )
    assert [f.id for f in out] == ["osm:w1:canopy", "osm:w1", "osm:w2"]
    roof, kiosk = (shapely.Polygon(f.lonlat) for f in out[:2])
    assert out[0].kind == "roof" and out[1].kind == "yes"
    assert roof.area == pytest.approx(BAR.area, rel=0.02)
    assert kiosk.area == pytest.approx(KIOSK.area, rel=0.02)


def test_a_canopy_of_its_own_becomes_a_roof():
    apart = [_fp("osm:w1", BAR), _fp("osm:w2", shapely.box(-8, 14, 8, 22))]
    assert [f.kind for f in _split(apart)] == ["roof", "yes"]


def test_what_is_no_canopy_stays_a_building():
    apart = [_fp("osm:w1", BAR), _fp("osm:w2", shapely.box(-8, 14, 8, 22))]
    same = ["yes", "yes"]
    assert [f.kind for f in _split(apart, stations=())] == same
    assert [f.kind for f in _split(apart, stations=((200.0, 0.0),))] == same
    assert [f.kind for f in _split(apart, top=4.0)] == same  # as low as a kiosk
    lawn = Photo((90, 110, 70, 190))
    assert [f.kind for f in _split(apart, photo=lawn)] == same
    assert [f.kind for f in _split(apart[:1])] == ["yes"]  # no kiosk: the shop itself
    mapped = [*apart, _fp("osm:w3", shapely.box(20, 14, 30, 22), building="roof")]
    assert [f.kind for f in _split(mapped)] == ["yes", "yes", "roof"]
