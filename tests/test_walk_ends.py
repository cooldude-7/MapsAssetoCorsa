"""The curb at the end of a crosswalk's bars, where a tree hides it (`geometry.walk_ends`)."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry import outline_photo as op
from driftmaps.geometry import walk_ends

ASPHALT, BAR, WALK, TREE = 110.0, 215.0, 180.0, 70.0


def _photo(left: float, right: float, beyond: float, tree_from: float = 1e9):
    """Bars every 1.2 m from `left` to `right` across a street running north."""

    def look(xz):
        x, z = np.asarray(xz, float).T
        v = np.full(len(x), ASPHALT)
        v[((x - left) % 1.2 < 0.6) & (np.abs(z - 12) < 1.5)] = BAR
        v[(x < left) | (x > right)] = beyond
        v[x > tree_from] = TREE
        return np.stack([v, v, v, v], axis=1)

    return look


def _arm(**kw):
    have = dict(photo="seen", crosswalk="ladder", crosswalk_t=12.0, span=(-6.0, 6.0),
                lean=(0.0, 0.0), axis=np.array([0.0, 1.0]), origin=np.zeros(2))  # fmt: skip
    return SimpleNamespace(**{**have, **kw})


def test_the_bars_end_at_the_curb():
    ends = walk_ends.of([_arm()], _photo(-5.4, 3.6, WALK))
    assert sorted(ends[:, 0]) == pytest.approx([-5.4, 3.6], abs=0.3)
    assert ends[:, 2].all()
    dark = walk_ends.of([_arm()], _photo(-5.4, 3.6, WALK, tree_from=3.2))
    assert dark[np.argmax(dark[:, 0]), 2] == 0.0  # a tree stands there: not sure by itself
    assert len(walk_ends.of([_arm(crosswalk="lines")], _photo(-5.4, 3.6, WALK))) == 0
    guessed = walk_ends.of([_arm(photo=None)], _photo(-5.4, 3.6, WALK))
    assert len(guessed) == 2  # the bars are there, whatever the crosswalk was known from
    plain = walk_ends.of([_arm()], lambda q: np.full((len(q), 4), ASPHALT))
    assert len(plain) == 0


def test_a_corner_hidden_by_a_tree_comes_out_to_the_bars():
    """Built 3 m behind the curb of a corner that juts out, where the scan has nothing."""
    road = shapely.box(-40, -6, 40, 6).union(shapely.box(-6, -40, 6, 40))
    ring = road.exterior
    n = int(ring.length / 0.5)
    p = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) * 0.5))
    normal = op._normals(p, road)
    want = np.zeros(n)
    pair = np.array([[2.6, 9.0, 0.0], [9.0, 2.6, 0.0]])

    def read(ends):
        return walk_ends.short_of(ends, p, normal, want, 0.5, 5.0)

    at, behind = read(pair)
    on = np.isfinite(at)
    assert at[on] == pytest.approx(-3.0, abs=0.01)
    assert np.hypot(*(p[on] - [6.0, 6.0]).T).max() < 4.1  # at this corner, not at the others
    between = np.hypot(*(p - [6.0, 6.0]).T) < 2.0
    assert behind[between].all() and not behind[np.hypot(*(p - [6.0, 6.0]).T) > 8.0].any()
    one, behind = read(pair[:1])  # alone in the dark it says nothing ...
    assert np.isnan(one).all() and not behind.any()
    assert np.isfinite(read(np.array([[2.6, 9.0, 1.0]]))[0]).any()  # ... but before a sidewalk
    near = np.array([[5.2, 9.0, 1.0], [9.0, 5.2, 1.0]])  # bars right up to the built curb
    assert np.isnan(read(near)[0]).all()
