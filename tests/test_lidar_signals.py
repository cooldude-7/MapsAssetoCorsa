"""Traffic lights from the laser scan (geometry.lidar_signals) and the user's corrections."""

from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
from test_intersections import NORTH, _build, _only, _road, _stops

from driftmaps import corrections as co
from driftmaps.geometry.lidar_signals import SignalArms
from driftmaps.geometry.network import ControlFix

RNG = np.random.default_rng(5)
PLUS = shapely.union_all([shapely.box(-40, -5, 40, 5), shapely.box(-5, -40, 5, 40)])


def _arm(post, tip, h=5.9, n=40):
    """An arm from its post to its tip, with the heads hanging from it."""
    t = RNG.random(n)[:, None]
    xz = np.asarray(post, float) + t * (np.asarray(tip, float) - np.asarray(post, float))
    return np.column_stack([xz + RNG.normal(0, 0.12, (n, 2)), h + RNG.normal(0, 0.15, n)])


def _tree(at, r=3.0, n=900):
    p = RNG.uniform(-1, 1, (n * 3, 3))
    p = p[np.linalg.norm(p, axis=1) < 1][:n]
    return p * r + [*at, 6.0]


def _arms(*parts):
    return SignalArms(np.concatenate(parts), lambda c: 8.0)


FOUR = [_arm((-8, -7), (0, -7)), _arm((8, 7), (0, 7)), _arm((7, -8), (7, 0))]


def test_arms_over_the_road_are_signals():
    got = _arms(*FOUR).signalized([np.zeros(2)], [PLUS])
    assert got.tolist() == [True]


def test_one_arm_trees_and_wires_are_not():
    wire = np.column_stack([np.linspace(-30, 30, 200), np.full(200, 3.0), np.full(200, 6.0)])
    for parts in ([FOUR[0]], [_tree((0, 0)), _tree((6, 6))], [wire, wire + [0, 1.9, 0.2]]):
        assert not _arms(*parts).signalized([np.zeros(2)], [PLUS]).any()


def test_arms_beside_the_road_or_too_high_do_not_count():
    beside = [a + [20.0, 20.0, 0.0] for a in FOUR]
    lamps = [a + [0.0, 0.0, 2.0] for a in FOUR]
    for parts in (beside, lamps):
        assert not _arms(*parts).signalized([np.zeros(2)], [PLUS]).any()


def test_an_arm_belongs_to_the_nearest_junction():
    road = shapely.union(PLUS, shapely.box(10, -40, 20, 40))
    got = _arms(*FOUR).signalized([np.zeros(2), np.array([22.0, 0.0])], [road, road])
    assert got.tolist() == [True, False]
    assert _arms(*FOUR).signalized([], []).shape == (0,)


CROSS = [_road(2, 90, 100.0, NORTH), _road(3, 91, -100.0, NORTH)]


def test_scanned_lights_signalize_an_unmapped_junction():
    assert _only(_build(CROSS)).kind == "stop"
    x = _only(_build(CROSS, lights=_arms(*FOUR)))
    assert (x.kind, x.found) == ("signal", "lidar")
    assert {a.ctrl for a in x.arms} == {"signal"}


@pytest.mark.parametrize(
    "at", [ControlFix((6.0, 5.0), "none"), ControlFix((900.0, 0.0), "none", 13)]
)
def test_the_user_knows_better_than_the_scan(at):
    node = _only(_build(CROSS)).nodes[0]
    fix = ControlFix(at.xz, at.control, node if at.node else 0)
    net = _build(CROSS, lights=_arms(*FOUR), fixes=[fix])
    x = _only(net)
    assert (x.kind, x.found) == ("stop", "user")
    assert len(_stops(net)) == 2


def test_the_user_can_give_lights_or_an_all_way_stop():
    x = _only(_build(CROSS, fixes=[ControlFix((0.0, 0.0), "signal")]))
    assert x.kind == "signal"
    net = _build(CROSS, fixes=[ControlFix((0.0, 0.0), "all_way")])
    assert _only(net).kind == "all_way" and len(_stops(net)) == 4
    far = _build(CROSS, fixes=[ControlFix((0.0, 60.0), "signal")])
    assert _only(far).kind == "stop" and _only(far).found == ""


# -- corrections.json ------------------------------------------------------------------------


def test_corrections_are_kept_and_replaced(tmp_path):
    assert co.load(tmp_path) == []
    a = co.Correction(45.0, -75.0, "signal", 7, "A St / B St")
    b = co.Correction(45.01, -75.0, "none")
    fixes = co.with_fix(co.with_fix([], a), b)
    co.save(tmp_path, fixes)
    assert co.load(tmp_path) == [a, b]
    again = co.Correction(45.0001, -75.0, "all_way", 7)  # 11 m away: the same one
    assert co.with_fix(fixes, again) == [b, again]
    assert co.without(fixes, 45.01, -75.0) == [a]


def test_bad_corrections_are_left_out(tmp_path):
    good = {"lat": 45.0, "lon": -75.0, "control": "signal"}
    rows = [good, {**good, "control": "party"}, {**good, "lat": 145.0}, {"lat": 1}, 5, None]
    (tmp_path / co.FILE).write_text(json.dumps({"intersections": rows}), encoding="utf-8")
    assert co.load(tmp_path) == [co.Correction(45.0, -75.0, "signal")]
    (tmp_path / co.FILE).write_text("{not json", encoding="utf-8")
    assert co.load(tmp_path) == []
    with pytest.raises(ValueError, match="control"):
        co.Correction(45.0, -75.0, "party")


def test_the_network_counts_who_knew():
    net = _build(CROSS, lights=_arms(*FOUR))
    assert (net.stats["signals"], net.stats["signals_from_lidar"]) == (1, 1)
    net = _build(CROSS, lights=_arms(*FOUR), fixes=[ControlFix((0.0, 0.0), "all_way")])
    assert (net.stats["signals_from_lidar"], net.stats["controls_from_user"]) == (0, 1)
