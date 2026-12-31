"""Curbs, islands and whole streets from a laser scan with a known ground."""

from types import SimpleNamespace

import numpy as np
import shapely

from driftmaps.geometry import curb_scan, street_curbs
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


def test_a_median_is_as_scanned_all_the_way_between_the_intersections():
    from driftmaps.geometry.network import _along_medians, _islands_as_scanned

    def height(x, z):
        return 0.02 * z + CURB * ((np.abs(x) < 1.0) | (np.abs(x) > 9.0))

    real = shapely.box(-1.0, -400, 1.0, 400)
    halves = [shapely.box(-9.0, -90, -1.0, 90), shapely.box(1.9, -90, 9.0, 90)]
    # What the two halves leave: 0.9 m too wide, and nothing at all for 14 m.
    drawn = [shapely.box(-1.0, -90, 1.9, 0), shapely.box(-1.0, 14, 1.9, 90)]
    ends = [(shapely.Point(0, z).buffer(20.0), [real.intersection(shapely.box(-9, z - 34, 9, 90))])
            for z in (-90.0, 90.0)]
    scan = curb_scan.CurbScan(Reader(height))
    more = _along_medians(drawn, ends, halves, [], np.zeros(0, object), scan)
    assert 4 <= len(more) <= 12
    got = _islands_as_scanned([(p, "raised_grass") for p in drawn], ends + more,
                              shapely.Polygon(), shapely.union_all(halves), None)
    built = shapely.union_all([p for p, _ in got])
    x = np.array([shapely.LineString([(-9, z), (9, z)]).intersection(built).length
                  for z in np.arange(-70.0, 70.0, 1.0)])
    assert 1.9 < x.min() and x.max() < 2.7, x.round(2)  # (to the foot of its sloping curbs)
