"""A street corner's radius from the photo (`geometry.corner_photo`), and signals that were
mapped at their stop lines (`network._signals_at_stop_lines`)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry import corner_photo as cp
from driftmaps.geometry.network import _signals_at_stop_lines

ROADS = shapely.box(-60, -5, 60, 5).union(shapely.box(-4, 0, 4, 60))
GREY, LAWN, WHITE = (112.0, 111.0, 108.0), (92.0, 104.0, 70.0), (225.0, 225.0, 222.0)


def swung(r):
    return ROADS.buffer(r, quad_segs=12).buffer(-r, quad_segs=12).difference(ROADS)


def right_of(g):
    return max(shapely.get_parts(g), key=lambda p: p.centroid.x)


def photo(radius, ground=LAWN, ladder=False):
    """A photo of the junction whose corners swing by `radius` metres."""
    paved = ROADS.union(swung(radius))
    noise = np.random.default_rng(1)

    def sample(xz):
        on = shapely.contains_xy(paved, xz[:, 0], xz[:, 1])
        px = np.where(on[:, None], GREY, ground)
        if ladder:  # a crosswalk's bars over the side street's mouth and half the corner
            bar = on & (np.abs(xz[:, 1] - 9) < 1.5) & (np.mod(xz[:, 0], 1.2) < 0.6)
            px[bar] = WHITE
        return px + noise.normal(0, 3, (len(xz), 1))

    return sample


@pytest.mark.parametrize("ladder", (False, True))
@pytest.mark.parametrize("real, rule", ((14.0, 7.5), (6.0, 12.0)))
def test_the_photo_gives_the_corner_its_radius(real, rule, ladder):
    g, r, score = cp.measure(photo(real, ladder=ladder), ROADS, right_of(swung(rule)), [])
    assert r == pytest.approx(real, abs=2.0) and score > 0.8
    want = right_of(swung(real))
    assert g.symmetric_difference(want).area < 0.25 * want.area + 1.0


def test_a_right_corner_a_paved_lot_and_a_missing_photo_keep_the_rule():
    corner = right_of(swung(9.0))
    assert cp.measure(photo(9.0), ROADS, corner, []) is None  # nothing better
    assert cp.measure(photo(9.0, ground=GREY), ROADS, right_of(swung(20.0)), []) is None
    assert cp.measure(lambda xz: np.full((len(xz), 4), np.nan), ROADS, corner, []) is None


def group(nodes, *arms):
    return SimpleNamespace(
        nodes=nodes, arms=[SimpleNamespace(public=p, link=k) for p, k in arms]
    ), []


STREET, RAMP, DRIVEWAY = (True, False), (True, True), (False, False)


def piece(a, b, length):
    return SimpleNamespace(start=("road", a), end=("road", b), length=length)


def test_a_signal_at_its_stop_line_is_the_crossings():
    groups = [group((1,), STREET, STREET, STREET, STREET), group((2,), STREET, STREET, RAMP),
              group((3,), STREET, STREET, DRIVEWAY), group((4,), STREET, STREET, STREET),
              group((5,), STREET, STREET, DRIVEWAY)]  # fmt: skip
    mapped = {(n, -1): {"signal"} for n in (2, 3, 4, 5)}
    sides = [piece(1, 2, 37), piece(3, 1, 27), piece(1, 4, 30), piece(1, 5, 120)]
    assert _signals_at_stop_lines(mapped, groups, sides) == {1, 2}
    assert [n for n in range(1, 6) if "signal" in mapped.get((n, -1), ())] == [1, 4, 5]
    # The same when a camera or the laser saw the lights.
    assert _signals_at_stop_lines({}, groups, sides, {0, 1, 2}) == {1, 2}
