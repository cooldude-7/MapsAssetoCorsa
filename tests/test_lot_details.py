"""Parking lots beyond their lines: rows where no aisle is mapped, what the photo says about
rows and cars, islands, light poles and cart corrals (synthetic lots and photos)."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.geometry import lot_details as lots
from driftmaps.geometry import place_layouts as lay
from driftmaps.geometry import place_photo as photo
from driftmaps.geometry.place_props import PropSet


class LotPhoto:
    """Asphalt with cars (light rectangles): `cars` are (x0, z0, x1, z1) boxes."""

    def __init__(self, cars=(), lines=(), paint=(176, 176, 173, 115)):
        self.cars = [shapely.box(*c) for c in cars]
        self.lines, self.paint = [shapely.box(*c) for c in lines], paint

    def square(self, x0, z0, size, px):
        c = x0 + (np.arange(px) + 0.5) * size / px
        r = z0 + (np.arange(px) + 0.5) * size / px
        gx, gz = np.meshgrid(c, r)
        out = np.tile(np.array([125, 125, 122, 110], np.uint8), (px, px, 1))
        for line in self.lines:
            out[shapely.contains_xy(line, gx, gz)] = self.paint
        for car in self.cars:
            out[shapely.contains_xy(car, gx, gz)] = (230, 230, 228, 120)
        return out


def _stalls(lot, along=None):
    placed: list = []
    lay.parking_stalls(lot, lay.lot_aisles(lot, along), None, placed)
    return placed


def test_a_lot_without_aisles_gets_rows_along_its_long_side():
    lot = shapely.box(0, 0, 90, 40)
    aisles = lay.lot_aisles(lot)
    assert len(aisles) == 2
    for a in aisles:  # along X, a cross lane left free at both ends
        assert abs(a[0][1] - a[-1][1]) < 1e-6
        assert min(a[:, 0]) >= lay.END_LANE_M - 0.01 and max(a[:, 0]) <= 90 - lay.END_LANE_M + 0.01
    assert abs(aisles[1][0][1] - aisles[0][0][1]) == lay.ROW_MODULE
    stalls = _stalls(lot)
    per_row = int((90 - 2 * lay.END_LANE_M - 2.0) // lay.STALL_W)
    assert len(stalls) == 4 * per_row  # two aisles, a row on both sides of each
    assert all(lot.contains(s) for s in stalls)


def test_rows_follow_the_given_direction_and_narrow_strips():
    lot = shapely.box(0, 0, 90, 40)
    across = lay.lot_aisles(lot, np.array([0.0, 1.0]))
    assert len(across) == 5 and all(abs(a[0][0] - a[-1][0]) < 1e-6 for a in across)
    strip = shapely.box(0, 0, 60, 13)  # one row and its aisle
    (one,) = lay.lot_aisles(strip)
    assert len(_stalls(strip)) == int((one[:, 0].max() - one[:, 0].min() - 2.0) // lay.STALL_W)
    assert lay.lot_aisles(shapely.box(0, 0, 60, 9)) == []  # too narrow for any
    assert lay.lot_aisles(shapely.box(0, 0, 10, 10)) == []  # too small


def test_the_photo_tells_the_rows_direction():
    lot = shapely.box(0, 0, 100, 60)
    # cars parked nose in along rows that run in Z (aisles along Z), although the lot is long in X
    cars = [(x, z, x + 4.6, z + 1.8) for x in (10, 16, 34, 40, 58, 64) for z in range(6, 54, 3)]
    d = photo.aisle_direction(LotPhoto(cars), lot)
    assert d is not None and abs(d[1]) > 0.98
    assert photo.aisle_direction(LotPhoto(), lot) is None  # bare asphalt says nothing
    assert photo.aisle_direction(None, lot) is None


def test_the_photo_tells_which_stalls_have_a_car():
    lot = shapely.box(0, 0, 60, 24)
    stalls = _stalls(lot)
    full = [stalls[i] for i in (0, 3, 4, 9)]
    cars = [s.buffer(-0.45).bounds for s in full]
    seen = photo.stall_cars(LotPhoto(cars), lot, stalls)
    assert [i for i, v in enumerate(seen) if v] == [0, 3, 4, 9]
    assert photo.stall_cars(None, lot, stalls) is None
    assert photo.stall_cars(LotPhoto(), lot, []) == []


def test_the_photo_tells_yellow_lines_from_white():
    lot = shapely.box(0, 0, 60, 40)
    lines = [(x, z, x + 0.3, z + 5.6) for x in np.arange(4, 56, 2.7) for z in (2, 14, 26)]
    cars = [(10, 2.5, 11.8, 7.0), (20.8, 14.5, 22.6, 19.0)]
    assert photo.line_colour(LotPhoto(cars, lines), lot) == "white"
    assert photo.line_colour(LotPhoto(cars, lines, (188, 178, 108, 110)), lot) == "yellow"
    assert photo.line_colour(LotPhoto(cars), lot) is None  # cars are no lines
    assert photo.line_colour(None, lot) is None


def test_the_photo_finds_lone_cars_on_unmapped_pavement():
    ground = shapely.box(0, 0, 60, 40)
    cars = [(10, 10, 14.6, 11.9), (30, 20, 31.9, 24.6), (40, 5, 52, 8)]  # the last: a truck
    found = photo.cars_seen(LotPhoto(cars), ground)
    assert len(found) == 2
    at = sorted((round(float(c[0])), round(float(c[1])), abs(float(d[0])) > 0.9) for c, d in found)
    assert at == [(12, 11, True), (31, 22, False)]
    assert photo.cars_seen(None, ground) == []


def test_islands_poles_and_corrals():
    lot = shapely.box(0, 0, 120, 58)
    stalls = _stalls(lot)
    rows = lots.rows_of(stalls)
    assert len(rows) == 6 and all(r.n == rows[0].n for r in rows)
    plan = lots.plan_lot(stalls)
    assert len(plan.gone) == 12 + len(plan.corrals)  # both ends of every row, and the corrals
    # rows back to back share their end islands: 2 single and 2 double ones at each end
    assert len(plan.islands) == 8
    assert sorted(round(i.area / (lay.STALL_W * lay.STALL_D)) for i in plan.islands) == [1] * 4 + [
        2] * 4  # fmt: skip
    assert len(plan.poles) >= 6
    for xz, _ in plan.poles:  # on the line at the back of the stalls, never in an aisle
        assert min(abs(float(xz[1]) - z) for z in (0.0, 58.0, 29.0 - 8.95 + 8.95, 29.0)) < 9.0
        assert not any(s.buffer(-0.3).contains(shapely.Point(xz)) for s in stalls)
    gaps = [float(np.hypot(*(a[0] - b[0]))) for i, a in enumerate(plan.poles)
            for b in plan.poles[:i]]  # fmt: skip
    assert min(gaps) >= lots.POLE_APART_M
    assert len(plan.corrals) >= 1 and len(stalls) >= lots.CORRAL_LOT
    small = lots.plan_lot(_stalls(shapely.box(0, 0, 30, 24)))  # short rows: nothing
    assert not small.islands and not small.poles and not small.corrals and not small.gone


def test_light_and_corral_meshes_stand_on_the_ground_with_collision():
    props = PropSet(lambda q: np.full(len(q), 50.0))
    props.lot_light(np.array([10.0, 20.0]), np.array([1.0, 0.0]))
    light = len(props.parts["atlas"])
    props.cart_corral(np.array([30.0, 20.0]), np.array([0.0, 1.0]), 2.7, 5.6)
    assert props.count == {"lot_light": 1, "cart_corral": 1}
    y = np.concatenate([m.positions[:, 1] for m in props.parts["atlas"]])
    assert 49.5 < y.min() < 50.1 and 58.9 < y.max() < 59.2  # a 9 m pole
    assert len(props.parts["hidden"]) == 3  # the pole's base and the corral's two rails
    x = np.concatenate([m.positions[:, 0] for m in props.parts["atlas"][light:]])
    assert 28.6 < x.min() and x.max() < 31.4  # the corral stays in its stall
