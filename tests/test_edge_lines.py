"""The painted edge lines of roads without curbs, as the laser scan has them."""

import numpy as np

from driftmaps.geometry import edge_lines as el
from driftmaps.geometry.curb_line import middle_of

ROWS = 400  # 200 m
OFF = np.arange(0.0, 9.5, el.ACROSS_M)


def side(line, beyond=0.75, lane=0.6):
    """The light beside a road whose edge line lies `line` (N,) metres out: asphalt up to half a
    metre behind it, then the ground."""
    rng = np.random.default_rng(1)
    d = OFF[None] - np.broadcast_to(line, ROWS)[:, None]
    light = np.where(d < 0.5, lane, beyond)
    light = np.where(np.abs(d) < 0.09, 0.85, light)
    return light + rng.normal(0.0, 0.015, light.shape)


def test_the_edge_line_is_found_where_it_lies_and_the_gravel_behind_it():
    want = 3.4 + 0.6 * np.sin(np.arange(ROWS) / 60.0)  # (the map's road wanders beside it)
    line, ground = el.read_side(side(want))
    seen = np.isfinite(line)
    assert seen.mean() > 0.9
    assert np.nanmax(np.abs(line - want)) < 0.16
    assert ground[seen].mean() > 0.95


def test_asphalt_behind_the_line_is_no_gravel_and_no_line_is_seen_behind_grass():
    line, ground = el.read_side(side(3.4, beyond=0.6))
    assert np.isfinite(line).mean() > 0.9 and not ground.any()
    light = side(3.4, beyond=0.9)
    light[:, np.abs(OFF - 7.0) < 0.09] = 1.0  # a sidewalk's edge, or a hedge
    line, _ = el.read_side(light)
    assert np.nanmax(line) < 3.7


def test_a_road_with_a_curb_right_behind_its_line_does_not_end_at_the_line():
    line, ground = np.full(ROWS, 3.4), np.ones(ROWS, bool)
    none = np.full(ROWS, np.nan)
    assert el.ends_there(line, ground, none).all()
    assert not el.ends_there(line, ground, line + 0.7).any()
    assert el.ends_there(line, ground, line + 3.5).all()  # the bank behind the gravel
    assert not el.ends_there(line, ~ground, none).any()


def test_the_curve_of_a_corner_does_not_pull_the_middle_of_the_street():
    x = np.arange(0.0, 200.0, 2.0)
    xz = np.stack([x, 0.4 * np.sin(x / 15.0)], axis=1)  # the map's line wanders
    left = np.tile([0.0, 1.0], (len(x), 1))
    width = np.full(len(x), 9.0)
    edge_left, edge_right = 4.5 - xz[:, 1], 4.5 + xz[:, 1]
    flare = np.clip(1.0 - np.abs(x - 100.0) / 20.0, 0.0, 1.0)
    edge_left += 5.0 * flare
    edge_right[np.abs(x - 110.0) < 8.0] = np.nan
    edge_left[np.abs(x - 50.0) < 25.0] = edge_right[np.abs(x - 50.0) < 25.0] = np.nan
    move = middle_of(xz, left, x, width, edge_left, edge_right, np.zeros(len(x), bool))
    inside = (x > 15.0) & (x < 185.0)
    assert np.abs(xz[inside, 1] + move[inside]).max() < 0.15


def test_a_curb_behind_the_line_is_told_from_a_bank_and_a_ditch():
    off = np.arange(-2.0, 4.61, 0.2)
    rng = np.random.default_rng(2)

    def rows(shape):
        return -0.02 * off + shape + rng.normal(0.0, 0.02, (160, len(off)))

    assert el.steps_up(rows(np.where(off > 2.3, 0.1, 0.0)), off)  # behind a parking lane
    assert not el.steps_up(rows(np.zeros(len(off))), off)  # gravel
    assert not el.steps_up(rows(np.clip(off - 2.0, 0.0, 9.0) * 0.08), off)  # a bank
    ditch = np.interp(off, [1.5, 2.5, 3.0, 3.6], [0.0, -0.3, -0.3, 0.1])
    assert not el.steps_up(rows(ditch), off)


def test_an_old_paved_shoulder_is_no_gravel():
    line, ground = el.read_side(side(3.4, beyond=0.5, lane=0.42))
    assert np.isfinite(line).mean() > 0.9 and not ground.any()
