"""Curbs are laid as straights and arcs, whatever noise the measurements have (`curb_line`)."""

import numpy as np
import pytest
import shapely

from driftmaps.geometry.curb_line import as_laid, street_sides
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


def test_a_street_keeps_its_ends_and_its_widening_and_loses_the_wobble():
    s = np.arange(0.0, 201.0, 2.0)
    xz, left = np.stack([s, 0 * s], axis=1), np.tile([0.0, -1.0], (len(s), 1))
    plain = 4.0 + 1.75 * np.clip((s - 90.0) / 30.0, 0.0, 1.0)
    half = plain + 0.12 * np.sin(2 * np.pi * s / 16.0)
    ends = (s < 3.0) | (s > 197.0)
    now, side = street_sides(xz, left, s, half, ends)
    assert np.allclose(now[ends], half[ends], atol=0.01) and np.allclose(side, 0.0, atol=1e-6)
    off = now - plain
    assert np.abs(off[6:-6]).max() < 0.2 and off[6:-6].std() < 0.05


def test_what_is_smooth_stays():
    p, normal, step = corner(10.0)
    assert np.abs(as_laid(np.zeros(len(p)), np.ones(len(p)), p, normal, step)).max() < 0.12
