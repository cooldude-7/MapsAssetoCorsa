"""Curbs, islands and whole streets from a laser scan with a known ground."""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry import curb_scan, street_curbs
from driftmaps.geometry.network import _until_it_fits
from driftmaps.geometry.outline_photo import read_edges, redrawn

HALF = 4.0  # the made-up street: curbs at x = -4 and 4, along z
CURB = 0.14
DARK, BRIGHT = 12000, 18000


class Reader:
    """A survey of a ground `height(x, z)` with 20 points per square metre."""

    def __init__(self, height, light=None, gone=None):
        self.height, self.light, self.gone = height, light, gone
        self.reads = 0

    def points(self, areas):
        self.reads += 1
        area = areas[0][0]
        x0, z0, x1, z1 = area.bounds
        rng = np.random.default_rng(int(abs(x0) * 7 + abs(z0) * 13))
        xz = rng.uniform((x0, z0), (x1, z1), (int((x1 - x0) * (z1 - z0) * 20), 2))
        xz = xz[shapely.contains_xy(area, xz)]
        if self.gone is not None:
            xz = xz[~self.gone(*xz.T)]
        y = self.height(*xz.T) + rng.normal(0.0, 0.015, len(xz)) + 100.0
        light = np.full(len(xz), DARK) if self.light is None else self.light(*xz.T)
        return SimpleNamespace(xz=xz, y=y, cls=np.full(len(xz), 2), intensity=light)


def street(x, z):
    """Curbs either side, a crown, a slope along it and a lowered curb at a driveway."""
    kerb = np.where((x > 0) & (np.abs(z - 40) < 3), 0.0, CURB)
    return 0.02 * z - 0.01 * np.abs(x) + np.where(np.abs(x) > HALF, kerb, 0.0)


def along(n=240, x=0.0):
    z = np.arange(n) * street_curbs.ROW_M
    p = np.stack([np.full(n, x), z], axis=1)
    return p, np.tile([-1.0, 0.0], (n, 1)), np.full(n, 3.3)


def test_blocks_are_read_once_and_a_patch_is_their_sum():
    reader = Reader(street)
    scan = curb_scan.CurbScan(reader)
    scan.load(shapely.box(-20, -20, 20, 40))
    n = reader.reads
    patch = scan.patch((1.0, 7.0), 15.0)
    assert reader.reads == n
    h = patch.heights(np.array([[0.0, 0.0], [0.0, 10.0], [6.0, 10.0]]))
    assert np.allclose(h, [100.0, 100.2, 100.28], atol=0.03)


def test_no_scan_there():
    scan = curb_scan.CurbScan(Reader(street, gone=lambda x, z: np.ones(len(x), bool)))
    assert scan.patch((0.0, 0.0), 20.0) is None
    assert not scan.failed


def test_street_between_its_curbs_though_the_map_is_off():
    p, left, want = along(x=1.7)  # the map's line is 1.7 m beside the real one
    got = street_curbs.read_curbs(curb_scan.CurbScan(Reader(street)), p, left, want, want)
    assert np.nanmax(np.abs(got.left - (HALF + 1.7))) < 0.25
    assert np.nanmax(np.abs(got.right - (HALF - 1.7))) < 0.25
    assert np.isfinite(got.left).mean() > 0.95
    drive = np.abs(p[:, 1] - 40) < 1.5
    assert np.isnan(got.right[drive]).all()  # a driveway: a gap, no bay
    assert np.isfinite(got.right[np.abs(p[:, 1] - 40) > 7]).mean() > 0.95


def test_a_parked_car_hides_the_curb_but_moves_nothing():
    car = lambda x, z: (x > 2.0) & (x < 4.3) & (np.abs(z - 70) < 2.4)  # noqa: E731
    p, left, want = along()
    got = street_curbs.read_curbs(curb_scan.CurbScan(Reader(street, gone=car)), p, left, want, want)
    assert np.nanmax(np.abs(got.right - HALF)) < 0.3


def test_the_outline_goes_straight_on_behind_a_parked_car():
    """The photo sees the car's side as the edge; the scan has a hole there."""
    car = lambda x, z: (x > 1.9) & (x < 3.7) & (np.abs(z - 4) < 2.4)  # noqa: E731
    foot = lambda x, z: 0.2 * ((x > 1.8) & (x <= 1.9) & (np.abs(z - 4) < 2.4))  # noqa: E731
    reader = Reader(lambda x, z: street(x, z) + foot(x, z), gone=car)
    patch = curb_scan.CurbScan(reader).patch((0.0, 0.0), 40.0)
    built = shapely.box(-3.7, -60, 3.7, 60)

    def photo(q):
        road = (np.abs(q[:, 0]) < HALF) & ~car(q[:, 0], q[:, 1])
        return np.where(road[:, None], [90.0, 92, 95, 80], [120.0, 150, 80, 220])

    edges = read_edges(photo, built, (0, 0), 0.55, 20.0, 34.0, patch)
    e = edges[0]
    assert np.abs(e.move[np.abs(e.ring[:, 1]) < 18]).max() < 0.25


def test_a_bank_behind_grass_is_no_curb():
    bank = lambda x, z: np.where(np.abs(x) > 6.0, CURB, 0.0)  # noqa: E731
    grass = lambda x, z: np.where(np.abs(x) > 3.5, BRIGHT, DARK)  # noqa: E731
    p, left, want = along()
    scan = curb_scan.CurbScan(Reader(bank, grass))
    got = street_curbs.read_curbs(scan, p, left, want, want)
    assert np.isnan(got.left).all() and np.isnan(got.right).all()
    # In the photo too it has to be green: a new parking lane shines as bright.
    grey = lambda q: np.full(len(q), 0.05)  # noqa: E731
    got = street_curbs.read_curbs(scan, p, left, want, want, grey)
    assert np.isfinite(got.left).mean() > 0.8


def test_a_street_between_ditches_ends_at_the_grass():
    """No curbs, a bank beyond each ditch; a driveway and the scan's gap under a tree."""
    def ground(x, z):
        ditch = np.exp(-(((np.abs(x) - 5.0) / 0.5) ** 2))
        return np.where((x > 0) & (np.abs(z - 40) < 3), 0.0, -0.4 * ditch)

    drive = lambda x, z: (x > 0) & (np.abs(z - 40) < 3)  # noqa: E731
    lawn = lambda x, z: (np.abs(x) > 3.4) & ~drive(x, z)  # noqa: E731
    light = lambda x, z: np.where(lawn(x, z), 1.6 * DARK, DARK)  # noqa: E731
    green = lambda q: np.where(lawn(*q.T), 0.3, 0.05)  # noqa: E731
    p, left, want = along()
    scan = curb_scan.CurbScan(Reader(ground, light, lambda x, z: np.hypot(x + 4, z - 20) < 4))
    got = street_curbs.read_curbs(scan, p, left, want + 1.0, want + 1.0, green, lawns=True)
    for side in (got.left, got.right):
        assert np.isfinite(side).mean() > 0.7
        assert abs(np.nanmedian(side) - street_curbs.FACE_M - 3.4) < 0.15
        assert np.nanstd(side) < 0.2
    # A street with curbs has its lawn behind them, and keeps to the curbs.
    scan = curb_scan.CurbScan(Reader(street))
    green = lambda q: np.where(np.abs(q[:, 0]) > HALF + 0.6, 0.3, 0.05)  # noqa: E731
    a, b = (street_curbs.read_curbs(scan, p, left, want, want, green, lawns=k) for k in (0, 1))
    assert np.array_equal(a.left, b.left, equal_nan=True)


def test_a_street_ends_before_a_ditch_lined_with_stone():
    """The stones are as grey as the asphalt, and the grass begins only behind the ditch."""
    ground = lambda x, z: -0.35 * np.exp(-(((np.abs(x) - 5.0) / 0.8) ** 2))  # noqa: E731
    lawn = lambda x, z: np.abs(x) > 6.0  # noqa: E731
    light = lambda x, z: np.where(lawn(x, z), 1.6 * DARK, DARK)  # noqa: E731
    green = lambda q: np.where(lawn(*q.T), 0.3, 0.05)  # noqa: E731
    p, left, want = along()
    scan = curb_scan.CurbScan(Reader(ground, light))
    got = street_curbs.read_curbs(scan, p, left, want + 2.0, want + 2.0, green, lawns=True)
    for side in (got.left, got.right):
        assert np.isfinite(side).mean() > 0.7
        assert 3.2 < np.nanmedian(side) - street_curbs.FACE_M < 4.4
    # Without the ditch the same grey ground is a wide street's asphalt.
    flat = curb_scan.CurbScan(Reader(lambda x, z: 0.0 * x, light))
    got = street_curbs.read_curbs(flat, p, left, want + 2.0, want + 2.0, green, lawns=True)
    assert abs(np.nanmedian(got.left) - street_curbs.FACE_M - 6.0) < 0.2


def test_the_islands_that_stand_and_no_other():
    def height(x, z):
        median = (np.abs(x) < 0.9) & (z > 5) & (z < 25)
        hump = 0.09 * np.exp(-((z + 15) ** 2) / 40.0)  # a rise of the road is no island
        return street(x, z) + CURB * median + hump

    patch = curb_scan.CurbScan(Reader(height)).patch((0.0, 0.0), 40.0)
    found, land = curb_scan.standing(patch, shapely.box(-HALF, -38, HALF, 38))
    assert len(found) == 1
    real = shapely.box(-0.9, 5, 0.9, 25)
    assert found[0].intersection(real).area > 0.9 * real.area
    assert found[0].difference(real.buffer(0.3)).area < 0.5
    assert not land


def test_an_islands_ends_that_slope_down_belong_to_it_and_paint_does_not():
    def height(x, z):
        rise = np.clip((10.0 - np.abs(z)) / 4.0, 0.0, 1.0)  # 20 m long, its middle 12 m level
        return street(x, z) + 0.16 * rise * (np.abs(x) < 1.0)

    concrete = lambda x, z: (np.abs(x) < 1.0) & (np.abs(z) < 10)  # noqa: E731
    paint = lambda x, z: (np.abs(x) < 1.0) & (z >= 10) & (z < 14)  # noqa: E731
    light = lambda x, z: np.where(concrete(x, z) | paint(x, z), 1.6 * DARK, DARK)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(height, light)).patch((0.0, 0.0), 40.0)
    road = shapely.box(-HALF, -38, HALF, 38)
    (short,), _ = curb_scan.standing(patch, road)
    (got,) = curb_scan.with_noses(patch, [short], road)
    assert got.area > short.area + 2.0
    assert 18.0 < got.bounds[3] - got.bounds[1] < 20.8
    assert abs(got.bounds[1] + 10) < 1.0 and abs(got.bounds[3] - 10) < 1.0
    # One with an upright curb all round has nothing to add.
    upright = lambda x, z: street(x, z) + CURB * concrete(x, z)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(upright, light)).patch((0.0, 0.0), 40.0)
    found, _ = curb_scan.standing(patch, road)
    (got,) = curb_scan.with_noses(patch, found, road)
    assert got.bounds[3] - got.bounds[1] < 20.6


def test_land_beside_a_road_drawn_too_wide_is_no_island():
    patch = curb_scan.CurbScan(Reader(street)).patch((0.0, 0.0), 40.0)
    found, land = curb_scan.standing(patch, shapely.box(-HALF, -38, HALF + 1.8, 38))
    assert not found
    assert land and abs(shapely.union_all(land).bounds[0] - HALF) < 0.4


def test_outline_onto_the_curb_past_a_median():
    def height(x, z):
        return street(x, z) + CURB * ((np.abs(x - 1.0) < 0.6) & (np.abs(z) < 14))

    patch = curb_scan.CurbScan(Reader(height)).patch((0.0, 0.0), 40.0)
    built = shapely.box(-2.6, -60, 5.6, 60)  # 1.4 m too narrow on one side, 1.6 too wide
    more, less = redrawn(built, read_edges(None, built, (0, 0), 0.55, 20.0, 34.0, patch))
    now = built.union(more).difference(less).intersection(shapely.box(-9, -18, 9, 18))
    x0, _, x1, _ = now.bounds
    face = 0.55 - 0.22  # the asphalt ends at the gutter
    assert abs(x0 + HALF - face) < 0.3 and abs(x1 - HALF + face) < 0.3


def test_the_check_finds_a_street_off_its_curbs():
    from driftmaps.mapcheck import street_edge

    scan = curb_scan.CurbScan(Reader(street))
    z = np.arange(0.0, 121.0, 5.0)
    xz = np.stack([np.where(z < 60, 1.2, 0.0), z], axis=1)  # jumps aside halfway
    p, off = street_edge.off_curbs(scan, xz, np.full(len(z), HALF - street_curbs.FACE_M))
    free = np.abs(p[:, 1] - 60) > 6
    found = [street_edge.stretches(off[:, k], free) for k in (0, 1)]
    assert [len(f) for f in found] == [1, 1]
    # Too far east (the left, heading south): the left curb is nearer, the right one further.
    assert abs(found[0][0][1] + 1.2) < 0.2 and abs(found[1][0][1] - 1.2) < 0.2
    assert all(p[f[0][0], 1] < 60 for f in found)


def test_a_small_street_goes_between_its_curbs_in_a_bend_too():
    """The map's line cuts the bend by 2 m; the street widens and has one wide driveway."""
    from driftmaps.geometry.photo_road import RoadRead
    from driftmaps.geometry.road_fit import CURB_BACK_M, fit_road

    s = np.arange(0.0, 151.0, 1.0)
    r = np.arange(0.0, 150.0, 0.5)
    bulge = 2.0 * np.exp(-(((r - 80.0) / 14.0) ** 2))
    left, right = 3.6 + bulge, 3.6 - 0.8 * bulge
    drive = right + 2.5 * (np.abs(r - 30.0) < 4.0)
    seen = np.ones(len(r), bool)
    seen[100:112] = False  # a parked car
    read = RoadRead(r, np.where(seen, left, np.nan) + CURB_BACK_M, drive + CURB_BACK_M,
                    np.zeros(len(r), bool))  # fmt: skip
    read.curb_left, read.curb_right = seen, np.ones(len(r), bool)
    yes = np.ones(len(s), bool)
    fit = fit_road(read, s, np.full(len(s), 3.6), curbed=yes, oneway=~yes, clear=yes,
                   highway=["residential"] * len(s))  # fmt: skip
    built_l = np.interp(r, s, fit.half + fit.shift)
    built_r = np.interp(r, s, fit.half - fit.shift)
    assert np.abs(built_l - left).max() < 0.3
    assert np.abs(built_r - right).max() < 0.3  # the driveway is no part of it


def test_a_median_seen_in_one_row_only_is_no_ground():
    from driftmaps.geometry.divided import Strip

    z = np.arange(5.0)
    st = Strip(0, 1, np.stack([0 * z, z], axis=1), np.tile([1.0, 0.0], (5, 1)), 0 * z + 4.0)
    one = np.ones(5)
    assert st.band(one, -one, 2, 3).is_empty and st.band(one, -one, 1, 4).area == 4.0


def test_curbs_count_where_the_photo_is_not_trusted():
    """A one-way road without a line in the photo ("a building site") between clear curbs."""
    from driftmaps.geometry.photo_road import RoadRead
    from driftmaps.geometry.road_fit import CURB_BACK_M, fit_road

    s, r = np.arange(0.0, 201.0, 1.0), np.arange(0.0, 200.0, 0.5)
    yes = np.ones(len(s), bool)

    def fitted(curbs):
        read = RoadRead(r, np.full(len(r), 3.3 + CURB_BACK_M), np.full(len(r), 5.6 + CURB_BACK_M),
                        np.ones(len(r), bool))  # fmt: skip
        read.curb_left = read.curb_right = np.full(len(r), curbs)
        return fit_road(read, s, np.full(len(s), 4.1), curbed=yes, oneway=yes.astype(int),
                        clear=yes, highway=["secondary"] * len(s))  # fmt: skip

    fit = fitted(True)
    assert fit.measured.all()
    assert np.allclose(fit.half + fit.shift, 3.3, atol=0.1)
    assert np.allclose(fit.half - fit.shift, 5.6, atol=0.1)
    assert not fitted(False).measured.any()  # the photo alone: as before


def test_a_long_low_median_is_one_piece():
    """Eight centimetres high at its curbs, five in its dished middle."""
    n = int(60.0 / curb_scan.CELL_M)
    at = (np.arange(n) + 0.5) * curb_scan.CELL_M - 30.0
    across = np.abs(at)[:, None]
    height = np.where(across < 1.1, 0.05 + 0.03 * np.clip(across / 1.1, 0, 1) ** 2, 0.0)
    height = np.repeat(height, n, axis=1) + np.random.default_rng(1).normal(0, 0.004, (n, n))
    patch = SimpleNamespace(height=height, origin=np.array([-30.0, -30.0]),
                            cells=lambda: np.meshgrid(at, at))  # fmt: skip
    disc = shapely.Point(0, 0).buffer(26)
    found, land = curb_scan.standing(patch, shapely.box(-40, -9, 40, 9).intersection(disc), disc)
    assert len(found) == 1 and not land
    assert found[0].area > 0.8 * 2.2 * 50


def test_a_hole_on_a_medians_nose_is_part_of_it_and_a_car_beside_it_is_not():
    n = 200
    patch = curb_scan.Patch(np.zeros(2), np.zeros((n, n)), np.ones((n, n)))
    x, z = patch.cells()
    patch.height[(abs(x - 15) < 0.5) & (abs(z - 21.9) < 1.9)] = np.nan  # a signal's foot
    patch.height[(abs(x - 17.2) < 0.95) & (abs(z - 10) < 2.3)] = np.nan  # a car in the lane
    median = shapely.box(14.2, 3, 15.8, 20)
    (got,) = curb_scan.with_holes(patch, [median], shapely.Polygon())
    assert got.bounds[3] > 23.5 and got.bounds[2] < 16.0
    assert curb_scan.with_holes(patch, [], median) == []


def test_signs_in_a_row_on_a_narrow_median_do_not_shorten_it():
    n = 260
    patch = curb_scan.Patch(np.zeros(2), np.zeros((n, n)), np.ones((n, n)))
    x, z = patch.cells()
    for lo, hi in ((15.2, 17.6), (18.5, 20.0)):  # what stands on it, thinner than the median
        patch.height[(abs(x - 15) < 0.25) & (z > lo) & (z < hi)] = np.nan
    (got,) = curb_scan.with_holes(patch, [shapely.box(14.5, 3, 15.5, 15)], shapely.Polygon())
    assert got.bounds[1] < 3.4 and got.bounds[3] > 19.6
    end = got.intersection(shapely.box(0, 16, 30, 17))
    assert 0.8 < end.area < 1.2


def test_what_a_post_cut_off_a_median_is_joined_to_it_again():
    """The nose of a median before a crosswalk, with a light's foot and its shadow between."""
    n = 260
    patch = curb_scan.Patch(np.zeros(2), np.zeros((n, n)), np.ones((n, n)))
    x, z = patch.cells()
    patch.height[(abs(x - 15) < 0.4) & (z > 14.8) & (z < 16.4)] = np.nan
    parts = [shapely.box(14.2, 3, 15.8, 14.9), shapely.box(14.2, 16.3, 15.8, 20)]
    (got,) = curb_scan.with_holes(patch, parts, shapely.Polygon())
    assert got.bounds[1] < 3.4 and got.bounds[3] > 19.6
    assert got.intersection(shapely.box(0, 15, 30, 16)).area > 1.2


def test_an_island_with_a_narrow_end_keeps_it():
    wedge = shapely.Polygon([(0, 0), (10, 0.8), (10, 1.2), (0, 2)])
    got = curb_scan.tidy(wedge)
    assert got.bounds[2] > 9.5 and got.area > 0.9 * wedge.area


def test_an_intersections_side_without_a_curb_ends_at_the_grass_not_at_the_wall_behind():
    """East: no curb, a verge, the sidewalk in it for a while, and a garden's bank behind. West:
    a curb behind a parking lane of new, brighter asphalt."""
    def ground(x, z):
        bank = 0.4 * np.clip((x - HALF - 2.5) / 0.4, 0.0, 1.0)
        return 0.02 * z + np.where(x < -HALF, CURB, 0.0) + bank

    light = lambda x, z: np.where((x > HALF) | (x < -HALF + 2.0), 1.5 * DARK, DARK)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 40.0)

    def photo(q):
        walk = (q[:, 0] > HALF) & (abs(q[:, 1]) < 5)
        green = ((q[:, 0] > HALF) & ~walk) | (q[:, 0] < -HALF - 0.4)
        out = np.where(green[:, None], [90.0, 100, 70, 160], [90.0, 92, 95, 100])
        return np.where(walk[:, None], [150.0, 148, 140, 165], out)

    z = np.arange(-60.0, 61.0)
    wavy = np.stack([HALF + 1.2 * np.sin(z / 9.0), z], axis=1)  # as the map's lines had it
    built = shapely.Polygon([(-HALF + 0.5, -60), *wavy, (-HALF + 0.5, 60)])
    read = partial(read_edges, photo, centre=(0, 0), behind_m=0.5, full_m=20.0, none_m=34.0,
                   scan=patch, first=built)  # fmt: skip
    disc = shapely.Point(0, 0).buffer(48.0)
    more, less = _until_it_fits(built, read(built), disc, read)
    now = max(shapely.get_parts(built.union(more).difference(less)), key=lambda g: g.area)
    at = shapely.get_coordinates(shapely.segmentize(now.exterior, 0.5))
    at = at[abs(at[:, 1]) < 18]
    east, west = at[at[:, 0] > 0, 0], at[at[:, 0] < 0, 0]
    assert abs(east - (HALF - 0.5)).max() < 0.4
    assert abs(west + HALF - 0.5).max() < 0.4


def _lawn_beside(shoulder_m):
    """A road without curbs; on its east side a flush, lighter shoulder and then grass."""
    ground = lambda x, z: 0.02 * z  # noqa: E731
    light = lambda x, z: DARK * np.where(  # noqa: E731
        (x > HALF + shoulder_m) | (x < -HALF), 1.45, np.where(x > HALF, 1.2, 1.0))

    def photo(q):
        green = (q[:, 0] > HALF + shoulder_m) | (q[:, 0] < -HALF)
        return np.where(green[:, None], [90.0, 100, 70, 160], [90.0, 92, 95, 100])

    return photo, curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 40.0)


def test_the_streets_edge_goes_on_along_a_shoulder_up_to_the_corner():
    photo, patch = _lawn_beside(3.0)
    built = shapely.box(-HALF, -60, HALF, 60)
    verges = shapely.MultiLineString([[(HALF, -60), (HALF, -6)]])  # (known up to there)
    read = partial(read_edges, photo, built, (0, 0), 0.0, 20.0, 34.0, patch)
    for known, off in ((verges, 0.0), (None, 3.0)):
        (e,) = read(verges=known)
        east = (e.ring[:, 0] > HALF - 0.1) & (abs(e.ring[:, 1]) < 15)
        assert abs(np.nanmedian(e.seen[east]) - off) < 0.4
        assert np.isfinite(e.seen[east]).mean() > 0.8


def test_grass_on_the_road_is_found_also_where_nothing_shows_the_right_edge():
    from driftmaps.mapcheck.photo_edge import measure

    photo, patch = _lawn_beside(0.0)
    right = shapely.box(-HALF, -60, HALF, 60)
    wrong = right.union(shapely.box(0, -12, HALF + 11.0, 12))  # (too far off to be read)
    assert measure(photo, right, (0, 0), 0.0, True, patch).spots == []
    spots = measure(photo, wrong, (0, 0), 0.0, True, patch).spots
    assert any(s.at[0] > HALF + 9.0 and s.off < -1.0 for s in spots)


def test_a_lane_as_bright_as_the_grass_beside_it_stays_open():
    from driftmaps.geometry.outline_photo import open_lanes

    photo, patch = _lawn_beside(0.0)
    line = np.array([(0.0, 0.0), (40.0, 0.0)])
    arm = shapely.LineString(line).buffer(2.5, cap_style="flat")
    built = shapely.box(-HALF, -60, HALF, 60).union(arm)
    disc = shapely.Point(0, 0).buffer(48.0)
    lane = open_lanes([(line, np.full(2, 2.5))], disc)
    for open_, still in ((None, False), (lane, True)):
        read = partial(read_edges, photo, centre=(0, 0), behind_m=0.0, full_m=20.0, none_m=34.0,
                       scan=patch, first=built, open_=open_)  # fmt: skip
        more, less = _until_it_fits(built, read(built), disc, read)
        now = built.union(more).difference(less)
        assert now.buffer(0.05).contains(shapely.LineString([(0, 0), (30, 0)])) == still


def test_a_corner_level_with_the_road_is_where_its_concrete_begins():
    """Four corners, each a quarter circle of 5 m. One of them has no step at all: ramps all
    round. It was drawn 2.5 m too far back; paint on the road is not its edge."""
    cross = shapely.box(-60, -4, 60, 4).union(shapely.box(-4, -60, 4, 60))
    real = cross.buffer(5.0).buffer(-5.0).intersection(shapely.box(-50, -50, 50, 50))
    flush = shapely.box(4, 4, 16, 16)
    shapely.prepare([real, flush])

    def ground(x, z):
        out = ~shapely.contains_xy(real, x, z)
        return 0.01 * x + CURB * (out & ~shapely.contains_xy(flush, x, z))

    def light(x, z):
        stripe = (np.abs(x) < 4) & (np.abs(z - 9.5) < 1.5) & (np.floor(x / 0.5) % 2 == 0)
        return np.where(~shapely.contains_xy(real, x, z) | stripe, 1.5 * DARK, DARK)

    patch = curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 40.0)
    wide = cross.buffer(11.0).buffer(-11.0).intersection(shapely.box(-50, -50, 50, 50))
    corner = shapely.box(4.01, 4.01, 20, 20)
    built = real.union(wide.intersection(corner)).buffer(-0.3)
    read = partial(read_edges, None, centre=(0, 0), behind_m=0.52, full_m=24.0, none_m=36.0,
                   scan=patch, first=built)  # fmt: skip
    disc = shapely.Point(0, 0).buffer(50.0)
    more, less = _until_it_fits(built, read(built), disc, read)
    now = built.union(more).difference(less)
    want = real.buffer(-0.3)
    before, after = (g.symmetric_difference(want).intersection(shapely.box(3, 3, 14, 14)).area
                     for g in (built, now))  # fmt: skip
    assert before > 6.0 and after < 0.3 * before


def test_a_corner_that_juts_far_out_is_found_and_never_passes_unseen(monkeypatch):
    """The real corner reaches 4 m further into the road than the one drawn. The reading
    followed the edge too slowly to get there, saw nothing, and the check had no complaint."""
    from driftmaps.geometry import outline_photo
    from driftmaps.mapcheck import photo_edge

    wide, slim = (shapely.box(-60, -h, 60, h).union(shapely.box(-h, -60, h, 60))
                  for h in (7.0, 4.0))  # fmt: skip
    middle = shapely.box(-13, -13, 13, 13)  # (the parking lanes end before the crossing)
    real = slim.buffer(5.0).buffer(-5.0).union(wide.difference(middle))
    real = real.buffer(1.5).buffer(-3.0).buffer(1.5)
    shapely.prepare(real)

    def ground(x, z):  # a curb along the streets, but ramps all round the corners
        flush = np.maximum(np.abs(x), np.abs(z)) < 13.0
        return 0.01 * x + CURB * (~shapely.contains_xy(real, x, z) & ~flush)

    light = lambda x, z: np.where(shapely.contains_xy(real, x, z), DARK, 1.5 * DARK)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 45.0)
    built = wide.buffer(5.0).buffer(-5.0).intersection(shapely.box(-50, -50, 50, 50))
    read = partial(read_edges, None, centre=(0, 0), behind_m=0.52, full_m=24.0, none_m=36.0,
                   scan=patch, first=built)  # fmt: skip
    more, less = _until_it_fits(built, read(built), shapely.Point(0, 0).buffer(50.0), read,
                                outline_photo.TIMES)  # fmt: skip
    now = built.union(more).difference(less)
    here = shapely.box(3, 3, 14, 14)
    before, after = (g.symmetric_difference(real.buffer(-0.3)).intersection(here).area
                     for g in (built, now))  # fmt: skip
    assert before > 15.0 and after < 0.3 * before

    slow = outline_photo.best_path
    monkeypatch.setattr(outline_photo, "best_path", lambda score, *_: slow(score, 1))
    spots = photo_edge.measure(None, built, (0, 0), 0.52, True, patch).spots
    assert any(s.off < -2.0 and np.hypot(*(s.at - 7.0)) < 5.0 for s in spots)


def test_a_wall_behind_the_sidewalk_is_no_missed_curb():
    """Corners level with the road, a wall 2.5 m behind them: the curb is where it was drawn."""
    from driftmaps.mapcheck import photo_edge

    cross = shapely.box(-60, -4, 60, 4).union(shapely.box(-4, -60, 4, 60))
    real = cross.buffer(6.0).buffer(-6.0).intersection(shapely.box(-50, -50, 50, 50))
    garden = shapely.box(-50, -50, 50, 50).difference(real.buffer(2.5))
    shapely.prepare([real, garden])
    ground = lambda x, z: 0.01 * x + 0.5 * shapely.contains_xy(garden, x, z)  # noqa: E731
    light = lambda x, z: np.where(shapely.contains_xy(real, x, z), DARK, 1.5 * DARK)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 45.0)
    assert photo_edge.measure(None, real.buffer(-0.3), (0, 0), 0.52, True, patch).spots == []


def _crossing_with(ground, light, drawn):
    """The outline `drawn` of a crossing of two streets, fitted to a survey."""
    patch = curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 45.0)
    view = shapely.Point(0, 0).buffer(50.0)
    read = partial(read_edges, None, centre=(0, 0), behind_m=0.52, scan=patch, first=drawn)
    more, less = _until_it_fits(drawn, read(drawn), view, read, 6)
    return drawn.union(more).difference(less)


def _crossing():
    cross = shapely.box(-60, -4, 60, 4).union(shapely.box(-4, -60, 4, 60))
    return cross.buffer(6.0).buffer(-6.0).intersection(shapely.box(-50, -50, 50, 50))


@pytest.mark.parametrize("drawn_too_wide", [0.5, 1.0, 1.5])
def test_an_outline_on_the_sidewalk_goes_back_to_the_road_not_on_to_the_wall(drawn_too_wide):
    """The sidewalk is level with the road, 1.6 m wide, and a garden's wall stands behind it."""
    real = _crossing()
    garden = shapely.box(-50, -50, 50, 50).difference(real.buffer(1.6))
    shapely.prepare([real, garden])
    now = _crossing_with(
        lambda x, z: 0.01 * x + 0.5 * shapely.contains_xy(garden, x, z),
        lambda x, z: np.where(shapely.contains_xy(real, x, z), DARK, 1.5 * DARK),
        real.buffer(drawn_too_wide))  # fmt: skip
    near = shapely.Point(0, 0).buffer(20.0)
    assert now.intersection(near).difference(real.buffer(0.5)).area < 2.0


def test_a_real_curb_behind_a_pale_gutter_keeps_the_road_up_to_it():
    """Dust in the gutter shines like a sidewalk; the road falls to it, and the curb is low."""
    real = _crossing()
    shapely.prepare(real)
    clean = real.buffer(-1.4)
    shapely.prepare(clean)
    edge = real.exterior

    def ground(x, z):
        far = shapely.distance(edge, shapely.points(x, z))
        inside = shapely.contains_xy(real, x, z)
        return np.where(inside, -0.05 * np.clip(1.5 - far, 0.0, 1.5) / 1.5, 0.08)

    light = lambda x, z: np.where(shapely.contains_xy(clean, x, z), DARK, 1.5 * DARK)  # noqa: E731
    now = _crossing_with(ground, light, real.buffer(-0.3))
    near = shapely.Point(0, 0).buffer(20.0)
    assert real.buffer(-0.5).intersection(near).difference(now).area < 2.0


def test_no_lawn_begins_before_a_painted_line():
    """East: a dusty shoulder, brighter than the lane, with the edge line on it."""
    from driftmaps.geometry.outline_photo import _before_a_line

    def light(x, z):
        line = np.abs(x - 1.0) < 0.1
        return np.where(x > 3.0, 1.8 * DARK, np.where(line, 2.2 * DARK, 1.35 * DARK))

    patch = curb_scan.CurbScan(Reader(lambda x, z: 0.0 * x, light)).patch((0.0, 10.0), 25.0)
    z = np.arange(0.0, 20.0, 0.5)
    p, normal = np.stack([np.zeros(40), z], axis=1), np.tile([1.0, 0.0], (40, 1))
    assert _before_a_line(patch, p, normal, np.zeros(40)).all()
    assert not _before_a_line(patch, p, normal, np.full(40, 3.0)).any()
    assert not _before_a_line(patch, p, normal, np.full(40, np.nan)).any()


def test_a_road_laid_over_the_grass_is_drawn_back_to_where_it_ends():
    """A side street drawn 4 m too wide on one side, over a lawn without any curb or step."""
    from driftmaps.mapcheck import photo_edge

    real = shapely.box(-50, -4, 50, 4).union(shapely.box(-3, -50, 3, 0)).buffer(3).buffer(-3)
    real = real.buffer(-3).buffer(3)
    shapely.prepare(real)
    ground = lambda x, z: 0.01 * x + 0.0 * z  # noqa: E731
    light = lambda x, z: np.where(shapely.contains_xy(real, x, z), DARK, 1.35 * DARK)  # noqa: E731

    def photo(q):  # grass is green
        on = shapely.contains_xy(real, *np.asarray(q, float).T)
        return np.where(on[:, None], (110, 110, 110, 125), (90, 110, 70, 190)).astype(float)

    patch = curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 45.0)
    built = real.union(shapely.box(0, -50, 7, 0)).buffer(-0.3)
    read = partial(read_edges, photo, centre=(0, 0), behind_m=0.52, full_m=24.0, none_m=36.0,
                   scan=patch, first=built)  # fmt: skip
    more, less = _until_it_fits(built, read(built), shapely.Point(0, 0).buffer(50.0), read)
    now = built.union(more).difference(less)
    here = shapely.box(2, -20, 9, -6)
    before, after = (g.difference(real).intersection(here).area for g in (built, now))
    assert before > 45.0 and after < 0.25 * before
    assert photo_edge.measure(photo, built, (0, 0), 0.52, True, patch).spots


def test_a_street_the_map_has_on_the_lawns_is_found_beside():
    """A street 7 m wide; on the map its line runs up to 7 m beside it, over the lawns."""
    z = np.arange(-70.0, 70.0, street_curbs.ROW_M)
    ground = lambda x, z: 0.01 * z + CURB * (np.abs(x) > 3.5)  # noqa: E731
    light = lambda x, z: np.where(np.abs(x) > 3.5, 1.5 * DARK, DARK)  # noqa: E731
    scan = curb_scan.CurbScan(Reader(ground, light))
    aside = 7.0 * np.exp(-((z / 45.0) ** 2))
    left, half = np.tile([1.0, 0.0], (len(z), 1)), np.full(len(z), 3.5)
    move = street_curbs.beside_the_map(scan, np.stack([aside, z], axis=1), left, half)
    assert np.abs(aside + move).max() < 1.6 and np.abs(aside + move).mean() < 0.7
    there = np.stack([0 * z + 1.0, z], axis=1)
    assert street_curbs.beside_the_map(scan, there, left, half) is None  # (the curbs do that)

    from driftmaps.mapcheck.street_edge import _on_grass

    (row, long), = _on_grass(scan, np.stack([aside, z], axis=1), left, half, None)
    assert abs(z[row]) < 6.0 and long > 20.0
    assert _on_grass(scan, there, left, half, None) == []


def test_a_street_whose_curb_is_level_with_it_ends_at_the_concrete():
    """Dropped curbs all along: no step, only a strip of pale concrete, with driveways behind it
    here and there. A painted line with asphalt behind it is no such edge."""
    z = np.arange(0.0, 60.0, street_curbs.ROW_M)
    p, left = np.stack([0 * z, z], axis=1), np.tile([1.0, 0.0], (len(z), 1))
    want = np.full(len(z), 4.0)

    def light(x, z):
        drive = (np.abs(z - 30.0) < 4.0) & (x < 9.0)
        pale = (x > 2.0) & ((x < 2.5) | ~drive)
        line = (x > -3.3) & (x < -2.9)
        return np.where(pale, 1.3 * DARK, np.where(line, 1.5 * DARK, DARK))

    scan = curb_scan.CurbScan(Reader(lambda x, z: 0.0 * x, light))
    grey = lambda q: np.full(len(q), 0.05)  # noqa: E731
    got = street_curbs.read_curbs(scan, p, left, want, want, grey, lawns=True)
    assert np.isfinite(got.left).mean() > 0.9
    assert np.nanmedian(got.left) == pytest.approx(2.0 + street_curbs.FACE_M, abs=0.2)
    assert np.isnan(got.right).all()


def test_a_walk_level_with_the_asphalt_is_no_part_of_the_road():
    """The only step is behind the walk. Right paler asphalt reaches the curb: a parking lane."""
    z = np.arange(0.0, 60.0, street_curbs.ROW_M)
    p, left = np.stack([0 * z, z], axis=1), np.tile([1.0, 0.0], (len(z), 1))
    want = np.full(len(z), 4.0)
    ground = lambda x, z: CURB * ((x > 4.5) | (x < -4.5))  # noqa: E731
    light = lambda x, z: np.select([x > 2.6, x < -2.6], [1.25 * DARK, 1.14 * DARK], DARK)  # noqa: E731
    scan = curb_scan.CurbScan(Reader(ground, light))
    grey = lambda q: np.full(len(q), 0.05)  # noqa: E731
    got = street_curbs.read_curbs(scan, p, left, want, want, grey, lawns=True)
    assert np.nanmedian(got.left) == pytest.approx(2.6 + street_curbs.FACE_M, abs=0.2)
    assert np.nanmedian(got.right) == pytest.approx(4.5, abs=0.3)



def test_a_parking_lane_of_concrete_belongs_to_the_street():
    """As bright as a walk, but 3.8 m wide and with the real curb behind it: the street bulged in
    to where its asphalt ends."""
    z = np.arange(0.0, 60.0, street_curbs.ROW_M)
    p, left = np.stack([0 * z, z], axis=1), np.tile([1.0, 0.0], (len(z), 1))
    want = np.full(len(z), 3.0)
    ground = lambda x, z: CURB * (np.abs(x) > 6.5)  # noqa: E731
    light = lambda x, z: np.where(x > 2.7, 1.28 * DARK, DARK)  # noqa: E731
    scan = curb_scan.CurbScan(Reader(ground, light))
    grey = lambda q: np.full(len(q), 0.04)  # noqa: E731
    got = street_curbs.read_curbs(scan, p, left, want, want, grey, lawns=True)
    assert np.nanmedian(got.left) == pytest.approx(6.5, abs=0.3)
    assert np.nanmedian(got.right) == pytest.approx(6.5, abs=0.3)

def test_a_road_ends_at_the_grass_also_in_the_shade_of_trees():
    """Right the asphalt ends at 4.5 m without any step; the scan is dim there, only the photo
    shows green. A curb seems to be 8.5 m out: the foot of a slope. Left a real curb, and a
    parking lane of paler asphalt that is no lawn."""
    z = np.arange(0.0, 80.0, street_curbs.ROW_M)
    p, left = np.stack([0 * z, z], axis=1), np.tile([-1.0, 0.0], (len(z), 1))
    ground = lambda x, z: CURB * (x < -7.0) + 0.3 * np.clip(x - 8.5, 0.0, 1.5)  # noqa: E731
    light = lambda x, z: np.where((x < -4.8) & (x > -7.0), 1.3 * DARK, DARK)  # noqa: E731
    green = lambda q: np.where(np.asarray(q)[:, 0] > 4.5, 0.32, 0.07)  # noqa: E731
    scan = curb_scan.CurbScan(Reader(ground, light))
    west, east = street_curbs.read_lawns(scan, p, left, green, 11.0)
    middle = slice(20, -20)
    assert np.isnan(west[middle]).all()
    assert np.abs(east[middle] - 4.5).max() < 0.5
    want = np.full(len(z), 7.3)
    got = street_curbs.read_curbs(scan, p, left, want, want, green)
    assert np.isnan(got.right[middle]).all() and np.isfinite(got.left[middle]).mean() > 0.9


def test_no_corner_squeezes_a_street_for_a_few_metres():
    """In the shade a lip crosses half the side street, where its own curb is flush: the corner
    went out to it, and left a gap that no car gets through."""
    from driftmaps.geometry import outline_photo

    cross = shapely.box(-60, -4, 60, 4).union(shapely.box(-3.2, -4, 3.2, 60))
    real = cross.buffer(5.0).buffer(-5.0).intersection(shapely.box(-50, -50, 50, 50))
    turn = np.linspace(-0.5, 0.5, 40) * np.pi
    lip = shapely.Polygon(np.stack([3.6 * np.cos(turn) - 3.2, 6.0 * np.sin(turn) + 16.0], axis=1))
    shapely.prepare([real, lip])

    def ground(x, z):
        flush = (x < 0.0) & (np.abs(z - 16.0) < 10.0)
        curb = ~shapely.contains_xy(real, x, z) & ~flush
        return 0.01 * x + CURB * (curb | shapely.contains_xy(lip, x, z))

    patch = curb_scan.CurbScan(Reader(ground, lambda x, z: 0 * x + DARK)).patch((0.0, 0.0), 45.0)
    disc = shapely.Point(0, 0).buffer(50.0)
    lanes = outline_photo.middles([(np.array([[0.0, 0.0], [0.0, 60.0]]), np.full(2, 3.2))], disc)
    slim = {}
    for name, keep in (("before", None), ("after", lanes)):
        read = partial(read_edges, None, centre=(0, 0), behind_m=0.52, full_m=24.0, none_m=36.0,
                       scan=patch, first=real, lanes=keep)  # fmt: skip
        more, less = _until_it_fits(real, read(real), disc, read, outline_photo.TIMES)
        now = real.union(more).difference(less)
        across = shapely.LineString([(-4.0, 16.0), (4.0, 16.0)])
        slim[name] = now.intersection(across).length
    assert slim["before"] < 4.5
    assert slim["after"] > 6.4 - outline_photo.LANE_IN_M[0]


def test_a_bush_at_the_corner_puts_no_kink_in_its_curb():
    """The corner's curb is flush but for a bush of 1.5 m in front of it: that is no curb, and
    the outline has no angle there. Drawn with one, the check finds it."""
    from driftmaps.geometry import outline_photo
    from driftmaps.mapcheck.edges import breaks

    cross = shapely.box(-60, -5, 60, 5).union(shapely.box(-5, -60, 5, 60))
    real = cross.buffer(8.0).buffer(-8.0).intersection(shapely.box(-50, -50, 50, 50))
    bush = shapely.box(4.2, 11.0, 7.0, 13.0)
    shapely.prepare([real, bush])

    def ground(x, z):
        flush = (x > 0.0) & (z > 0.0) & (x + z < 26.0)
        curb = ~shapely.contains_xy(real, x, z) & ~flush
        return 0.01 * x + CURB * (curb | shapely.contains_xy(bush, x, z))

    patch = curb_scan.CurbScan(Reader(ground, lambda x, z: 0 * x + DARK)).patch((0.0, 0.0), 45.0)
    read = partial(read_edges, None, centre=(0, 0), behind_m=0.52, full_m=24.0, none_m=36.0,
                   scan=patch, first=real)  # fmt: skip
    more, less = _until_it_fits(real, read(real), shapely.Point(0, 0).buffer(50.0), read,
                                outline_photo.TIMES)  # fmt: skip
    now = real.union(more).difference(less).intersection(shapely.Point(0, 0).buffer(30.0))
    inner = [q for q in breaks(shapely.get_coordinates(now.exterior)) if np.hypot(*q) < 25.0]
    assert inner == []
    notched = now.difference(shapely.box(3.0, 11.0, 9.0, 20.0))
    assert any(np.hypot(*q) < 25.0 for q in breaks(shapely.get_coordinates(notched.exterior)))


def _forked_arm():
    """A street whose side road forks behind an island, with a gatehouse in the wedge: the
    real asphalt (two lanes' width each way), the island, and the two lanes' middle lines."""
    road = shapely.LineString([(-70, 0), (70, 0)]).buffer(5.0, cap_style="flat")
    down = shapely.LineString([(0, 0), (1, 16), (-2, 34), (-4, 70)])
    off = shapely.LineString([(0, 0), (3, 15), (14, 24), (34, 28), (70, 29)])
    arm = shapely.union_all([
        shapely.LineString([(0, 0), (1.5, 14)]).buffer(6.0, cap_style="flat"),
        down.buffer(3.0), off.buffer(3.0)])  # fmt: skip
    real = road.union(arm).buffer(4.0).buffer(-7.0).buffer(3.0)
    real = road.union(arm).union(real).buffer(2.5).buffer(-2.5)
    island = shapely.LineString([(0.6, 9), (1.4, 15)]).buffer(0.9)
    return real, island, down, off


def test_a_side_road_that_forks_behind_an_island_keeps_both_its_lanes():
    """Once built as one blob with a dead end and the sidewalk across the second lane."""
    from driftmaps.geometry import outline_photo
    from driftmaps.mapcheck.edges import breaks
    from driftmaps.mapcheck.photo_edge import goes_on, measure

    real, island, down, off = _forked_arm()
    wedge = shapely.Point(8.0, 36.0)
    assert not real.buffer(1.0).contains(wedge)
    shapely.prepare([real, island])

    def ground(x, z):
        up = ~shapely.contains_xy(real, x, z) | shapely.contains_xy(island, x, z)
        return 0.005 * x + CURB * up

    scan = curb_scan.CurbScan(Reader(ground, lambda x, z: 0 * x + DARK))
    patch = scan.patch((0.0, 15.0), 60.0)
    view = shapely.Point(0, 15).buffer(50.0)
    # What the map says: lanes of one width on lines a little off, and round corners.
    lanes = [shapely.transform(v, lambda q: q + [0.6, 0.4]).buffer(3.4) for v in (down, off)]
    road = shapely.box(-70, -4.5, 70, 5.4)
    first = shapely.union_all([road, *lanes]).buffer(5.0).buffer(-5.0).intersection(view)
    read = partial(read_edges, None, centre=(0, 15), behind_m=0.52, full_m=24.0, none_m=36.0,
                   scan=patch, first=first)  # fmt: skip
    more, less = _until_it_fits(first, read(first), view, read, outline_photo.TIMES)
    now = max(shapely.get_parts(first.union(more).difference(less)), key=lambda g: g.area)
    near = shapely.Point(0, 15).buffer(22.0)
    gutter = real.buffer(-0.5)
    assert now.symmetric_difference(gutter).intersection(near).area < 0.055 * real.intersection(
        near).area  # fmt: skip
    for lane in (down, off):  # both are roads, from the street to the end
        assert now.buffer(0.1).covers(lane.intersection(near).buffer(1.5))
    assert not now.intersects(wedge.buffer(2.0))  # the gatehouse's place
    assert not [q for q in breaks(shapely.get_coordinates(now.exterior))
                if near.contains(shapely.Point(q))]  # fmt: skip
    assert measure(None, now, (0, 15), 0.52, True, patch).spots == []

    assert goes_on(now, now, patch, (0, 15), 24.0) == []

    # The blob: the second lane is a stump. The inspection has to say so.
    blob = now.difference(off.intersection(shapely.box(9, 0, 99, 60)).buffer(4.5))
    blob = max(shapely.get_parts(blob.buffer(-1.0).buffer(1.0)), key=lambda p: p.area)
    (spot,) = goes_on(blob, blob, patch, (0, 15), 24.0)
    assert np.hypot(*(spot.at - [8.0, 19.0])) < 4.0


def test_a_ditchs_far_bank_is_no_curb():
    """The asphalt ends, the ground falls 20 cm over a metre and comes up again behind: a road
    without a curb. The same rise across a whole lane from a median's edge is one."""
    from driftmaps.geometry.outline_photo import ACROSS_M, curb_of_road

    across = np.arange(-6.0, 6.0, ACROSS_M)
    rise = np.zeros((3, len(across)))
    at = lambda x: int(np.argmin(np.abs(across - x)))  # noqa: E731
    rise[0, at(0.3)], rise[0, at(1.8)] = -0.12, 0.12
    rise[1, at(-3.4)], rise[1, at(0.3)] = -0.12, 0.12
    rise[2, at(-0.3)], rise[2, at(0.3)] = -0.03, 0.12  # (a gutter)
    got = curb_of_road(rise, ACROSS_M)
    assert got[0].max() < 0.01
    assert got[1, at(0.3)] > 0.9 and got[2, at(0.3)] > 0.9


def test_a_low_curb_beside_a_banked_road():
    """The road falls 5 cm a step towards a curb of 7 cm, which then rises 2 cm only. The foot
    of a bank, as the ground before it is no road's, is none."""
    from driftmaps.geometry.outline_photo import ACROSS_M, CURB_SURE, banked, curb_of_road

    across = np.arange(-6.0, 6.0, ACROSS_M)
    k = int(np.argmin(np.abs(across - 0.3)))
    rise = np.zeros((3, len(across)))
    rise[0, : k - 1], rise[0, k] = -0.05, 0.02
    rise[1, : k - 1], rise[1, k] = -0.12, 0.02
    rise[2, k] = 0.02
    got = curb_of_road(rise, ACROSS_M)
    assert got[0, k] > CURB_SURE and got[1:].max() < 0.01
    assert banked(rise, ACROSS_M)[2].max() == 0.0


def test_a_lane_over_a_raised_sidewalk_stays_a_lane():
    from driftmaps.geometry.network import _no_crossing

    walk, lawn = shapely.box(-10, 4, 10, 6), shapely.box(5, 6, 20, 30)
    assert _no_crossing([walk, lawn], [np.array([[0.0, 0.0], [0.0, 40.0]])]) == [lawn]


def test_a_low_curb_behind_a_corner_built_out_into_the_street_is_found():
    """A curb of 6 cm is hardly one, but it runs steadily round the whole corner; the corner was
    built so far out that its edge lies in the middle of the street."""
    from driftmaps.geometry.outline_photo import _steady, middles
    from driftmaps.mapcheck.photo_edge import measure

    cross = shapely.union(shapely.box(-HALF, -60, HALF, 60), shapely.box(-60, -HALF, 60, HALF))
    cross = cross.buffer(7).buffer(-7)
    ground = lambda x, z: np.where(shapely.contains_xy(cross, x, z), 0.0, 0.065)  # noqa: E731
    light = lambda x, z: np.full(np.shape(x), 0.4)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(ground, light)).patch((0.0, 0.0), 40.0)
    nose = shapely.Point(6, 6).buffer(4.0).union(shapely.box(5, 5, 12, 12))
    built = cross.difference(nose).buffer(-0.5).buffer(0.5)
    streets = [(np.array([(0.0, -60.0), (0.0, 60.0)]), np.full(2, HALF)),
               (np.array([(-60.0, 0.0), (60.0, 0.0)]), np.full(2, HALF))]  # fmt: skip
    lanes = middles(streets, shapely.Point(0, 0).buffer(46.0))
    look = lambda road: measure(None, road, (0, 0), 0.0, False, patch, lanes=lanes)  # noqa: E731
    assert look(cross).spots == []
    assert any(s.off > 2.0 and np.hypot(*(s.at - 3.0)) < 6.0 for s in look(built).spots)

    at = np.r_[np.full(20, 4.0), np.linspace(-5, 5, 20), np.full(5, 1.0)]
    assert _steady(np.ones(45, bool), at).tolist() == [True] * 20 + [False] * 25


def test_a_median_on_a_steeply_domed_road_is_found():
    """In each round more of such a road seemed high, and the median drowned in it."""
    def height(x, z):
        across = np.abs(x)
        road = 100.0 + 0.04 * (HALF - np.minimum(across, HALF))
        land = np.where(across > HALF, CURB + 0.05 * (across - HALF), 0.0)
        on = np.hypot(x - 0.6, np.maximum(np.abs(z) - 9.0, 0.0)) < 1.4
        return road + land + CURB * on

    patch = curb_scan.CurbScan(Reader(height)).patch((0.0, 0.0), 40.0)
    found, land = curb_scan.standing(patch, shapely.box(-HALF, -38, HALF, 38))
    real = shapely.LineString([(0.6, -9), (0.6, 9)]).buffer(1.4)
    assert len(found) == 1 and not land
    assert found[0].intersection(real).area > 0.9 * real.area
    assert found[0].difference(real.buffer(0.3)).area < 1.5


def test_level_ground_inside_a_low_rim_is_no_island():
    rim = lambda x, z: 100.0 + 0.15 * (np.abs(np.hypot(x, z) - 3.0) < 0.4)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(rim)).patch((0.0, 0.0), 40.0)
    f = np.nan_to_num(patch.height - 100.0)
    dz, dx = np.gradient(f, curb_scan.CELL_M)
    ringed = curb_scan._ringed(f, np.hypot(dx, dz) < curb_scan.CURB_SLOPE)
    assert not ringed[np.hypot(*patch.cells()) < 2.0].any()


def test_an_island_cut_in_two_by_a_signs_foot_is_one_and_two_with_a_way_through_are_two():
    lane = [shapely.box(0, 0, 1.4, 5), shapely.box(0.1, 5.5, 1.4, 12)]
    (got,) = curb_scan._in_one(lane)
    assert got.symmetric_difference(shapely.box(0, 0, 1.4, 12)).area < 2.0
    way = [shapely.box(0, 0, 2, 5), shapely.box(0, 6.5, 2, 12)]
    assert curb_scan._in_one(way) == way
    beside = [shapely.box(0, 0, 1.4, 12), shapely.box(2.0, 0, 3.4, 12)]  # a narrow slot
    assert curb_scan._in_one(beside) == beside


def test_asphalt_in_a_trees_shade_is_no_lawn():
    """What the photo has there, as it was in the one where a curb went 3 m out into the road."""
    from driftmaps.geometry.aerial_ground import leafiness

    road, shade, lawn, lawn_in_shade = leafiness(np.array(
        [[119, 113, 100, 139], [43, 50, 52, 63], [79, 83, 68, 192], [36, 41, 45, 75]]
    ))  # fmt: skip
    assert road < 0.12 and shade < 0.12
    assert lawn > 0.3 and lawn_in_shade > 0.15


def test_the_island_of_a_loop_far_from_any_intersection_is_read_too():
    from driftmaps.geometry.network import _loops_apart, _loops_as_scanned

    real = shapely.Point(0, 0).buffer(6.5).union(shapely.Polygon([(-4, 5), (0, 9), (4, 5)]))
    drawn = shapely.Polygon([(0, 10), (-5, 2), (-4, -4), (0, -6), (4, -4), (5, 2)])

    def ground(x, z):
        return np.where(shapely.contains_xy(real, x, z), CURB, 0.0)

    scan = curb_scan.CurbScan(Reader(ground))
    paved = [shapely.Point(0, 0).buffer(15.0).difference(drawn), shapely.Polygon()]
    stand = _loops_apart([drawn], [], paved, scan)
    (got,) = _loops_as_scanned([drawn], stand)
    assert got.symmetric_difference(real).area < 0.1 * real.area
    assert not _loops_apart([drawn], [(shapely.box(-30, -30, 30, 30), [])], paved, scan)


def test_no_round_of_the_fit_takes_the_edge_off_a_real_curb():
    """A later round fitted better elsewhere, and bowed a corner 1.5 m out into the road."""
    from driftmaps.geometry import edge_swings

    patch = curb_scan.CurbScan(Reader(street)).patch((0.0, 0.0), 30.0)
    road = shapely.box(-HALF, -25, HALF, 25)
    bow = shapely.Polygon([(HALF + 0.1, z) for z in (-6, 6)]
                          + [(HALF - 1.5 * np.cos(z / 12 * np.pi), z) for z in range(6, -7, -1)])
    bowed = road.difference(bow)
    (gone,) = edge_swings.off_their_curbs(road, bowed, patch)
    assert gone.area == pytest.approx(road.difference(bowed).area, rel=0.05)
    assert edge_swings.off_their_curbs(bowed, road, patch) == []  # onto the curb: that is right
    wide = shapely.box(-HALF, -25, HALF + 1.5, 25)
    assert edge_swings.off_their_curbs(wide, road, patch) == []

    class Edge:
        """A reader that finds the bow right, and wants the edge there."""

        def __init__(self, now):
            off = now.symmetric_difference(bowed).area
            self.ring = shapely.get_coordinates(shapely.segmentize(now.exterior, 0.5))[:-1]
            self.normal = np.tile([1.0, 0.0], (len(self.ring), 1))
            on = (self.ring[:, 0] > 0) & (abs(self.ring[:, 1]) < 6)
            to = HALF - 1.5 * np.cos(self.ring[:, 1] / 12 * np.pi) - self.ring[:, 0]
            self.move = self.seen = np.where(on, to, 0.0)
            self.missed, self.near, self.wrong, self.sure = None, 1.0, off, np.ones(len(self.ring))
            self.soft = np.zeros(len(self.ring), bool)

    def read(now, steep=None):
        return [Edge(max(shapely.get_parts(now), key=lambda g: g.area))]

    def fitted(scan):
        more, less = _until_it_fits(road, read(road), road.buffer(20), read, 3, (), scan)
        return road.union(more).difference(less)

    assert fitted(None).symmetric_difference(road).area > 5.0
    assert fitted(patch).symmetric_difference(road).area < 0.5


def test_a_clear_curb_near_the_maps_line_of_a_street_counts():
    """A one-way street's line in the map cuts the corner, 1.5 m from the real curb, and the
    corner was built round that line: the curb was "in the middle of a street", and left alone."""
    from driftmaps.geometry import outline_photo

    real = shapely.box(-60, -4, 60, 4).union(shapely.box(-4, -4, 4, 60))
    real = real.buffer(6.0).buffer(-6.0).intersection(shapely.box(-50, -50, 50, 50))
    bite = real.buffer(13.0).buffer(-13.0).intersection(shapely.box(0, 0, 30, 30))
    built = real.union(bite)  # wider by 3 m of lawn
    shapely.prepare(real)
    ground = lambda x, z: 0.01 * x + CURB * ~shapely.contains_xy(real, x, z)  # noqa: E731
    patch = curb_scan.CurbScan(Reader(ground, lambda x, z: 0 * x + DARK)).patch((0.0, 0.0), 45.0)
    disc = shapely.Point(0, 0).buffer(50.0)
    line = np.array([[0.0, 40.0], [0.0, 13.0], [4.4, 4.4], [13.0, 0.0], [40.0, 0.0]])
    lanes = outline_photo.middles([(line, np.full(5, 3.5))], disc)
    read = partial(read_edges, None, centre=(0, 0), behind_m=0.52, full_m=24.0, none_m=36.0,
                   scan=patch, first=built, lanes=lanes)  # fmt: skip
    more, less = _until_it_fits(built, read(built), disc, read, outline_photo.TIMES, (), patch)
    now = built.union(more).difference(less)
    left = now.intersection(bite).difference(real.buffer(0.3)).area
    assert left < 1.0


def test_a_round_island_is_whole_though_its_trees_hide_the_middle():
    """Seen was a C: the ring round a spruce, open where its branches hang out over the curb."""
    real = shapely.Point(0, 0).buffer(6.5)

    def hidden(x, z):
        return (np.hypot(x, z) < 4.3) | ((np.abs(x) < 1.5) & (z < 0) & (z > -8))

    def ground(x, z):
        return np.where(shapely.contains_xy(real, x, z), CURB, 0.0)

    scan = curb_scan.CurbScan(Reader(ground, gone=hidden))
    patch = scan.patch((0.0, 0.0), 20.0)
    road = shapely.Point(0, 0).buffer(15.0)
    found = curb_scan.standing(patch, road)[0]
    (got,) = curb_scan.with_holes(patch, found, shapely.Polygon())
    assert got.symmetric_difference(real).area < 0.15 * real.area
    # The inspection misses what a C leaves out.
    from driftmaps.mapcheck import photo_edge

    (c,) = found
    for built, missing in ((c, 1), (got, 0)):
        net = SimpleNamespace(polygons={"islands": built})
        assert len(photo_edge.islands_off(net, road, patch, (0.0, 0.0), 14.0)[0]) == missing
    # Ground hidden beside a long median is a parked car's, and stays road.
    median = shapely.Polygon([(-9, -1), (9, -1), (9, 1), (-9, 1)])
    (same,) = curb_scan.with_holes(patch, [median], shapely.Polygon())
    assert same.area < 1.3 * median.area
