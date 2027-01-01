"""The sides of a street's median, followed in a made-up laser scan."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry import median_sides
from driftmaps.geometry.curb_scan import CurbScan


class Reader:
    """20 points per square metre of ground: `real` stands `up` metres above the road."""

    def __init__(self, real, up=0.14, plants=None):
        self.real, self.up, self.plants = real, up, plants

    def points(self, areas):
        area = areas[0][0]
        x0, z0, x1, z1 = area.bounds
        rng = np.random.default_rng(int(abs(x0) * 7 + abs(z0) * 13))
        xz = rng.uniform((x0, z0), (x1, z1), (int((x1 - x0) * (z1 - z0) * 20), 2))
        xz = xz[shapely.contains_xy(area, xz)]
        on = shapely.contains_xy(self.real, xz)
        y = 0.02 * xz[:, 1] + self.up * on + rng.normal(0.0, 0.015, len(xz)) + 100.0
        if self.plants is not None:
            y += 0.3 * rng.random(len(xz)) * shapely.contains_xy(self.plants, xz)
        return SimpleNamespace(xz=xz, y=y, cls=np.full(len(xz), 2),
                               intensity=np.full(len(xz), 12000))  # fmt: skip


def widths(p, at):
    return np.array([shapely.LineString([(-12, z), (12, z)]).intersection(p).length for z in at])


ALONG = np.arange(-75.0, 76.0, 1.0)


@pytest.mark.parametrize("up", [0.14, 0.07])  # (a low one too)
def test_a_median_drawn_too_wide_goes_back_onto_its_curbs(up):
    real = shapely.box(-1.0, -200, 1.0, 200)
    drawn = shapely.box(-1.0, -80, 1.9, 80)
    got = median_sides.to_curbs(drawn, CurbScan(Reader(real, up)))
    w = widths(got, ALONG)
    assert abs(w - 2.2).max() < 0.2 and abs(np.diff(w)).max() < 0.08
    assert got.bounds[3] - got.bounds[1] > 157.0  # no shorter


def test_a_whole_turn_lane_drawn_as_median_is_road_again():
    """The real curb then lies beyond the middle of what was drawn."""
    real = shapely.box(1.0, -200, 2.0, 200)
    lane = shapely.Polygon([(1.0, -40), (-2.6, -20), (-2.6, 20), (1.0, 40)])
    drawn = shapely.box(1.0, -80, 2.0, 80).union(lane)
    got = median_sides.to_curbs(drawn, CurbScan(Reader(real)))
    assert abs(widths(got, ALONG) - 1.2).max() < 0.35
    assert shapely.hausdorff_distance(got.boundary, drawn.boundary) > 3.0


def test_plants_and_a_wider_part_and_a_bend():
    line = shapely.LineString([(8.0 * (z / 80.0) ** 2, z) for z in np.arange(-200, 201, 2.0)])
    real = line.buffer(1.5, cap_style="flat")
    drawn = shapely.LineString([(8.0 * (z / 80.0) ** 2 + 0.5, z) for z in np.arange(-80, 81, 2.0)])
    beds = shapely.union_all([shapely.Point(8.0 * (z / 80.0) ** 2, z).buffer(1.0)
                              for z in range(-60, 61, 7)])  # fmt: skip
    got = median_sides.to_curbs(drawn.buffer(1.9, cap_style="flat"),
                                CurbScan(Reader(real, plants=beds)))
    mid = got.intersection(shapely.box(-30, -70, 30, 70))
    off = shapely.distance(real.boundary, shapely.points(shapely.get_coordinates(
        shapely.segmentize(mid.exterior, 0.5))))
    ends = np.abs(shapely.get_coordinates(shapely.segmentize(mid.exterior, 0.5))[:, 1]) > 69.0
    assert off[~ends].max() < 0.35


def test_no_curb_in_the_scan_leaves_it_as_drawn():
    drawn = shapely.box(-1.0, -80, 1.9, 80)
    flat = CurbScan(Reader(shapely.box(50, 50, 51, 51)))
    w = widths(median_sides.to_curbs(drawn, flat), ALONG)
    assert abs(w - 2.9).max() < 0.12  # (its ends are rounded)
    small = shapely.box(-1, -4, 1, 4)
    assert median_sides.to_curbs(small, flat) is small


def test_a_gap_that_is_none_is_closed_and_a_real_one_stays():
    parts = [shapely.box(-1.0, -80, 1.0, -7), shapely.box(-1.0, 7, 1.0, 80)]
    whole = CurbScan(Reader(shapely.box(-1.0, -200, 1.0, 200)))
    (fill,) = median_sides.gaps(parts, whole)
    assert widths(shapely.union_all([*parts, fill]), np.arange(-20.0, 21.0)).min() > 1.7
    open_ = CurbScan(Reader(shapely.box(-1.0, -200, 1.0, 200).difference(
        shapely.box(-2, -7, 2, 7))))
    assert median_sides.gaps(parts, open_) == []


def test_pieces_that_touch_become_one_even_median():
    from driftmaps.geometry.network import _whole_medians

    pieces = [(shapely.box(-1.6, -80, 0.6, -20), "raised_concrete"),
              (shapely.box(-0.7, -20, 1.7, 30), "raised_concrete"),
              (shapely.box(-1.9, 30.2, 0.9, 80), "raised_concrete")]  # fmt: skip
    curbs = CurbScan(Reader(shapely.box(-1.0, -200, 1.0, 200)))
    ((whole, kind),) = _whole_medians(pieces, curbs)
    w = widths(median_sides.to_curbs(whole, curbs), ALONG)
    assert kind == "raised_concrete"
    assert abs(w - 2.2).max() < 0.25 and abs(np.diff(w)).max() < 0.1


def test_a_median_is_cut_where_the_road_is_flat():
    real = shapely.box(-1, -200, 1, -5).union(shapely.box(-1, 4, 1, 200))  # a driveway's way in
    scan = CurbScan(Reader(real))
    drawn = shapely.box(-1.1, -80, 1.1, 80)
    ((_, long),) = median_sides.openings(drawn, scan)
    assert abs(long - 9.0) < 1.5
    got = sorted(median_sides.as_standing(drawn, scan), key=lambda q: q.bounds[1])
    assert len(got) == 2
    assert abs(got[0].bounds[3] + 5) < 0.9 and abs(got[1].bounds[1] - 4) < 0.9
    assert all(median_sides.openings(q, scan) == [] for q in got)
    # A low, dished or planted one is whole; and a scan that shows nothing takes nothing.
    whole = shapely.box(-1, -200, 1, 200)
    dished = whole.difference(shapely.box(-0.5, -200, 0.5, 200))
    for ground in (Reader(whole, 0.07), Reader(dished, 0.1), Reader(shapely.box(500, 0, 501, 1))):
        assert median_sides.openings(drawn, CurbScan(ground)) == []


def test_a_jog_that_was_drawn_is_gone_after_the_second_reading():
    real = shapely.box(-2.5, -200, 2.5, 200)
    drawn = shapely.box(-2.5, -80, 2.5, 80).difference(
        shapely.Polygon([(2.6, 0), (1.5, 8), (1.5, 10), (2.6, 12)]))  # fmt: skip
    (got,) = median_sides.as_standing(drawn, CurbScan(Reader(real)))
    w = widths(got, ALONG)
    assert abs(w - 5.2).max() < 0.2 and abs(np.diff(w[5:-5])).max() < 0.05


def test_the_edge_of_a_bed_is_not_taken_for_the_curb_where_the_island_is_known():
    """A bed of mulch on a wide median has a higher edge than the curb round the median."""
    real = shapely.LineString([(0, -60), (0, 60)]).buffer(3.0)
    bed = shapely.LineString([(0, -60), (0, 60)]).buffer(1.8)

    class Bed(Reader):
        def points(self, areas):
            got = super().points(areas)
            got.y += 0.25 * shapely.contains_xy(bed, got.xz)
            return got

    sure = shapely.Point(0, -60).buffer(20.0)
    scan = CurbScan(Bed(real, 0.10))
    (got,) = median_sides.as_standing(real, scan, sure)
    near = sure.buffer(-2.0)
    assert got.intersection(near).symmetric_difference(real.intersection(near)).area < 1.5
