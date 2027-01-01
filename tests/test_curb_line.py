"""Curbs are laid as straights and arcs, whatever noise the measurements have (`curb_line`)."""

import numpy as np
import pytest
import shapely

from driftmaps.geometry.curb_line import as_laid, middle_of, steady_width, wider_in_bends
from driftmaps.mapcheck.edges import wobbles


def corner(radius):
    """A block's outline, 60 by 50 m, with corners of one `radius`: points, normals, step."""
    block = shapely.box(0, 0, 60, 50).buffer(-radius).buffer(radius, quad_segs=64)
    n = int(block.exterior.length / 0.5)
    step = block.exterior.length / n
    p = shapely.get_coordinates(shapely.line_interpolate_point(block.exterior, np.arange(n) * step))
    t = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return p, np.stack([t[:, 1], -t[:, 0]], axis=1), step


def turning(q, step):
    """The curvature (1/m) at the points of a closed curve, over 3 m."""
    a, b = q - np.roll(q, 3, axis=0), np.roll(q, -3, axis=0) - q
    return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)) / (3 * step)


@pytest.mark.parametrize("radius", [6.0, 9.0, 14.0])
def test_a_noisy_corner_has_one_radius_and_its_sides_are_straight(radius):
    p, normal, step = corner(radius)
    rng = np.random.default_rng(4)
    slow = np.convolve(rng.normal(0, 1, len(p) + 12), np.ones(13) / 13, "valid")
    seen = 0.05 * rng.normal(0, 1, len(p)) + 0.10 * slow / slow.std()
    seen[20:34] = np.nan  # a tree
    seen[60:66] += 1.2  # a parked car
    move = as_laid(seen, np.ones(len(p)), p, normal, step)
    assert np.abs(move).max() < 0.35
    q = p + normal * move[:, None]
    bend = np.abs(turning(q, step))
    real = np.abs(turning(p, step))
    inside = real > 0.98 / radius
    straight = real < 1e-3
    assert np.median(bend[inside]) == pytest.approx(1.0 / radius, rel=0.15)
    assert np.quantile(bend[straight], 0.8) < 0.02
    assert wobbles(q) == []


def street(width, hidden=None):
    """(xz, left, s, edge left, edge right) of a straight street seen with the usual noise."""
    s = np.arange(0.0, 301.0, 1.0)
    xz, left = np.stack([s, 0 * s], axis=1), np.tile([0.0, -1.0], (len(s), 1))
    rng = np.random.default_rng(7)
    edges = [0.5 * width(s) + rng.normal(0, 0.06, len(s)) + 0.1 * np.sin(2 * np.pi * s / 16.0)
             for _ in range(2)]  # fmt: skip
    return xz, left, s, *edges


def test_a_street_keeps_one_width_through_a_junction_where_nothing_is_seen():
    _, _, s, a, b = street(lambda s: 12.8 + 0 * s)
    sure = np.where(np.abs(s - 150) < 25, 0.02, 1.0)
    seen = np.where(np.abs(s - 150) < 25, 10.7, a + b)  # (what the map says)
    width = steady_width(seen, sure, 1.0)
    assert np.ptp(width) < 0.05 and np.median(width) == pytest.approx(12.8, abs=0.05)


def test_a_turn_lane_is_one_straight_taper():
    real = lambda s: 8.0 + 3.5 * np.clip((s - 120.0) / 35.0, 0.0, 1.0)  # noqa: E731
    _, _, s, a, b = street(real)
    width = steady_width(a + b, np.ones(len(s)), 1.0)
    assert np.abs(width - real(s)).max() < 0.35
    slope = np.diff(width)
    assert np.abs(slope[:110]).max() < 0.005 and np.abs(slope[165:]).max() < 0.005
    assert slope.min() > -0.005  # never back in between


def test_one_curb_and_the_width_are_enough_for_the_middle():
    xz, left, s, a, b = street(lambda s: 10.0 + 0 * s)
    a = a + 0.6  # the street lies 0.6 m further to the left than mapped
    b = b - 0.6
    a[200:] = np.nan  # flush concrete: no edge to be seen there
    known = np.isfinite(a)
    width = steady_width(np.where(known, a + b, 12.0), np.where(known, 1.0, 0.02), 1.0)
    side = middle_of(xz, left, s, width, a, b, np.zeros(len(s), bool))
    assert np.abs(side[12:-12] - 0.6).max() < 0.12
    assert np.abs(side[[0, -1]]).max() < 0.01  # the ends stay


def test_what_is_smooth_stays():
    p, normal, step = corner(10.0)
    assert np.abs(as_laid(np.zeros(len(p)), np.ones(len(p)), p, normal, step)).max() < 0.12


def test_a_street_is_wider_in_a_tight_bend_where_both_curbs_say_so():
    s = np.arange(0.0, 200.0)
    way = np.interp(s, [90, 110], [0.0, np.pi / 2])  # a corner of 13 m radius
    seen = 8.4 + 1.8 * np.exp(-(((s - 100) / 7.0) ** 2))
    seen += 1.8 * ((s > 40) & (s < 46))  # a reading gone wrong on the straight
    sure = np.ones(len(s))
    sure[97:101] = 0.02  # a parked car
    steady = steady_width(seen, sure, 1.0)
    got = wider_in_bends(steady, seen, sure, way, 1.0)
    assert 9.6 < got[95:106].max() < 10.4
    straight = abs(s - 100) > 25
    assert np.abs(got - 8.4)[straight].max() < 0.1
    assert np.abs(np.diff(got)).max() < 0.25
    unsure = np.full(len(s), 0.02)
    assert np.array_equal(wider_in_bends(steady, seen, unsure, way, 1.0), steady)


def test_a_corner_tighter_than_the_smooth_curve_is_followed():
    """A bay 5 m long and 0.9 m deep: smoothed over at first, then the curve goes into it."""
    step, n = 0.25, 320
    s = np.arange(n) * step
    line, normal = np.stack([s, 0 * s], axis=1), np.tile([0.0, 1.0], (n, 1))
    want = 0.9 * ((s > 37.5) & (s < 42.5)) + np.random.default_rng(1).normal(0.0, 0.05, n)
    plain, drawn = (
        as_laid(want, np.ones(n), line, normal, step, closed=False, pulls=k)
        for k in (0, 8)
    )
    bay = (s > 38.5) & (s < 41.5)
    assert np.abs(drawn - want)[bay].mean() < 0.25 < np.abs(plain - want)[bay].mean()
    assert np.abs(drawn[(s < 30) | (s > 50)]).max() < 0.12  # and is as calm as before elsewhere


def test_where_grass_begins_moves_the_edge_all_the_way_too():
    """Half as sure as a curb, but 32 m of it: the corner goes there, not halfway."""
    p, normal, step = corner(9.0)
    seen, weight = np.zeros(len(p)), np.ones(len(p))
    off = np.hypot(*(p - p[40]).T) < 16.0
    seen[off], weight[off] = 2.0, 0.5
    move = as_laid(seen, weight, p, normal, step, home=np.zeros(len(p)),
                   hold=np.full(len(p), 0.02), pulls=8)  # fmt: skip
    assert move[np.hypot(*(p - p[40]).T) < 8.0].min() > 1.6
