"""Sidewalks lie where the town surveyed them, not at one standard distance from the curb."""

import numpy as np
import pytest
import shapely

from driftmaps.geometry import streetscape as sts

S = np.arange(0.0, 200.0, 1.0)
XZ = np.stack([S, np.zeros(len(S))], axis=1)
LEFT = np.tile([0.0, -1.0], (len(S), 1))
HALF = np.full(len(S), 4.0)
STANDARD = float(sts.section_offsets(0.0)[0][4])
CURB = float(sts.section_offsets(0.0)[0][3])


def line(beyond):
    return np.array([[-5.0, -4.0 - beyond], [205.0, -4.0 - beyond]])


@pytest.mark.parametrize("beyond", [CURB + 0.75, STANDARD + 0.75, 5.5])
def test_how_far_from_the_curb(beyond):
    walks = sts.SidewalkIndex([line(beyond)])
    left, right = walks.shifts(XZ, LEFT, HALF, S, np.full(len(S), 1.5))
    assert np.allclose(left, beyond - STANDARD - 0.75, atol=0.05)
    assert not right.any()


@pytest.mark.parametrize("beyond", [CURB + 0.6, CURB + 1.0, 3.0, 5.5])
def test_the_bands_of_a_street(beyond):
    base = shapely.box(0, -4, 200, 4)
    bands = sts.urban_bands(base, shapely.Polygon())
    outer = 4.0 + beyond + 0.75
    beside = shapely.box(0, -outer, 199, 0)
    sts.surveyed_walks(bands, base, [line(beyond)], None, beside, shapely.Polygon())
    across = shapely.LineString([(100, -4), (100, -14)])
    walk, grass = (bands[k].intersection(across) for k in ("walk", "boulevard"))
    assert walk.length > 1.35 and walk.geom_type == "LineString"
    assert shapely.Point(100, -4 - beyond).distance(walk) < 0.01
    if beyond < CURB + 1.2:  # right at the curb: no slit of grass
        assert walk.distance(shapely.Point(100, -4 - CURB)) < 0.06
    else:  # grass all the way to it
        gap = shapely.LineString([(100, -4 - CURB), (100, -4 - beyond + 0.75)])
        assert gap.difference(grass.buffer(0.02)).length < 0.1
    # The other side has no line and keeps the standard one.
    there = bands["walk"].intersection(shapely.LineString([(100, 4), (100, 14)]))
    assert there.distance(shapely.Point(100, 4 + STANDARD)) < 0.06


def test_the_routes_own_section():
    on = np.ones(len(S), bool)
    shifts = [np.full(len(S), -sts.BOULEVARD_M), np.zeros(len(S))]
    sec = sts.RouteSection(on, on, ~on, np.full(len(S), 1.8), None, S, shifts)
    assert np.allclose(sec.shift_left, -sts.BOULEVARD_M) and not sec.shift_right.any()
