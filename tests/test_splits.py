"""Short splits of a two-way street (`geo.splits`) and the islands in them (`geometry.refuges`)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import shapely

from driftmaps.geo.overpass import NetworkData, OsmNode, Way
from driftmaps.geo.project import LocalProjection
from driftmaps.geo.router import Route, RouteEdge
from driftmaps.geo.splits import APART_M, MOST_M, ClosedSplit, close_route, close_splits
from driftmaps.geometry.refuges import (
    COL_M,
    REACH_M,
    corner_islands,
    islands_of,
    read_island,
)

PROJ = LocalProjection(45.0, -80.0)
MAIN = {"highway": "primary", "name": "Main Street"}


def way(wid, nodes, xy, **tags):
    lon, lat = PROJ.to_lonlat(*np.asarray(xy, float).T)
    return Way(wid, tuple(nodes), np.stack([lon, lat], axis=1), tags)


def town(length=60.0, apart=5.0, **more):
    """A street along x, split for `length` metres with a cross street through the middle."""
    h, m = apart / 2, length / 2
    one = {**MAIN, "oneway": "yes"}
    return NetworkData((
        way(1, [1, 2], [(-100, 0), (0, 0)], **MAIN, lanes="2"),
        way(2, [2, 3, 4, 5], [(0, 0), (8, -h), (m, -h), (length, 0)], **one, lanes="2",
            **{"turn:lanes": "left|through"}),
        way(3, [5, 6, 7, 2], [(length, 0), (m, h), (8, h), (0, 0)], **one, **more),
        way(4, [5, 8], [(length, 0), (length + 100, 0)], **MAIN, lanes="2"),
        way(5, [9, 4, 6, 10], [(m, -80), (m, -h), (m, h), (m, 80)], highway="residential"),
    ), (OsmNode(4, tuple(PROJ.to_lonlat(m, -h)), {"highway": "traffic_signals"}),
        OsmNode(6, tuple(PROJ.to_lonlat(m, h)), {"highway": "traffic_signals"})))  # fmt: skip


def test_a_short_split_becomes_one_two_way_street():
    net, done = close_splits(town(), PROJ)
    ways = {w.id: w for w in net.ways}
    assert set(ways) == {1, 2, 4, 5} and len(done.splits) == 1
    w = ways[2]
    assert w.nodes[0] == 2 and w.nodes[-1] == 5 and "oneway" not in w.tags
    assert w.tags["lanes"] == "3"  # two one way, one the other
    assert w.tags["lanes:forward"] == "2" and w.tags["lanes:backward"] == "1"
    assert w.tags["turn:lanes:forward"] == "left|through" and "turn:lanes" not in w.tags
    assert np.abs(PROJ.to_xy(w.lonlat)[:, 1]).max() < 0.05  # straight on
    assert np.all(np.diff(PROJ.to_xy(w.lonlat)[:, 0]) > 0)


def test_the_cross_street_and_its_signal_meet_it_once():
    net, done = close_splits(town(), PROJ)
    cross = next(w for w in net.ways if w.id == 5)
    assert cross.nodes == (9, 4, 10) and done.alias[6] == 4
    assert [n.id for n in net.nodes] == [4]
    assert abs(PROJ.to_xy(np.array([net.nodes[0].lonlat]))[0][1]) < 0.05
    assert len(done.moved(town().nodes)) == 1


def test_real_divided_roads_and_long_ones_stay():
    for t in (town(apart=APART_M + 1.0), town(length=MOST_M + 5.0)):
        net, done = close_splits(t, PROJ)
        assert net is t and not done.paths
    assert close_splits(town(), PROJ, keep=[3])[1].paths == ()
    assert close_splits(town(apart=8.0), PROJ)[1].paths == ()  # a median beside a turn lane
    # Two streets that only meet: another name on the way back.
    t = town()
    ways = tuple(w if w.id != 3 else Way(3, w.nodes, w.lonlat, {**w.tags, "name": "Side Street"})
                 for w in t.ways)  # fmt: skip
    assert not close_splits(NetworkData(ways), PROJ)[1].paths


def _route(net, legs):
    where = {int(n): tuple(map(float, p)) for w in net.ways
             for n, p in zip(w.nodes, w.lonlat, strict=True)}  # fmt: skip
    edges = tuple(RouteEdge(*e) for e in legs)
    on = {e.u for e in edges} | {e.v for e in edges}
    return Route((45.0, -80.0), (), edges, 0.0, 1.0, 1.0, {n: where[n] for n in where},
                 {w.id: dict(w.tags) for w in net.ways}, ((4, 5, 9), (4, 5, 6), (5, 3, 6))
                 if 4 in on else ((6, 5, 10), (6, 5, 4), (5, 2, 4)))  # fmt: skip


def test_a_route_along_either_half_follows_the_street():
    t = town()
    net, done = close_splits(t, PROJ)
    there = _route(t, [(1, 1, 2, 1), (2, 2, 3, 1), (2, 3, 4, 1), (2, 4, 5, 1), (4, 5, 8, 1)])
    back = _route(t, [(4, 8, 5, -1), (3, 5, 6, 1), (3, 6, 7, 1), (3, 7, 2, 1), (1, 2, 1, -1)])
    for r, dirs in ((there, 1), (back, -1)):
        got = close_route(r, done)
        path = [got.edges[0].u, *(e.v for e in got.edges)]
        assert all(a.v == b.u for a, b in zip(got.edges[:-1], got.edges[1:], strict=True))
        assert path[0] == r.edges[0].u and path[-1] == r.edges[-1].v
        assert {e.dir for e in got.edges} == {dirs} and {e.way for e in got.edges} == {1, 2, 4}
        assert np.abs(PROJ.to_xy(np.array([got.nodes[n] for n in path]))[:, 1]).max() < 0.05
        assert "oneway" not in got.ways[2] and 3 not in got.ways
        assert {(n, w, o) for n, w, o in got.stubs} == {(4, 5, 9), (4, 5, 10)} & set(got.stubs)
        assert got.stubs


def test_a_route_that_turns_off_in_the_split():
    t = town()
    _, done = close_splits(t, PROJ)
    r = _route(t, [(4, 8, 5, -1), (3, 5, 6, 1), (5, 6, 4, -1), (5, 4, 9, -1)])
    got = close_route(r, done)
    assert [(e.way, e.u, e.v) for e in got.edges][-1] == (5, 4, 9)
    assert all(a.v == b.u for a, b in zip(got.edges[:-1], got.edges[1:], strict=True))
    assert any(w == 2 for _, w, _ in got.stubs)  # the rest of the street is a side road


def _strip(n=100, island=None, colour=(190, 186, 176), lines=True):
    off = np.arange(-REACH_M, REACH_M + 0.5 * COL_M, COL_M)
    px = np.full((n, len(off), 3), 120.0) + np.random.default_rng(1).normal(0, 3, (n, len(off), 1))
    if lines:
        px[:, np.abs(np.abs(off) - 1.3) < 0.08] = (200, 170, 90)
    if island is not None:
        a, b, at, wide = island
        px[a:b, np.abs(off - at) < wide / 2] = colour
    return px


def test_islands_are_read_from_the_photo():
    ((a, b, at, wide),) = read_island(_strip(island=(30, 80, 0.4, 2.0)))
    assert abs(a - 30) < 5 and abs(b - 80) < 5 and abs(at - 0.4) < 0.2 and abs(wide - 2.0) < 0.4
    assert len(read_island(_strip(island=(30, 80, 0.0, 2.0), colour=(90, 130, 70)))) == 1  # grass
    assert read_island(_strip()) == []
    assert read_island(_strip(island=(30, 80, 0.0, 2.0), colour=(210, 180, 90))) == []  # paint
    assert read_island(_strip(island=(30, 36, 0.0, 2.0))) == []  # a car


def test_without_a_photo_an_island_needs_the_room():
    x = np.linspace(0, 40, 41)
    lon, lat = PROJ.to_lonlat(x, np.zeros(41))
    ll = np.stack([lon, lat], axis=1)
    assert islands_of([ClosedSplit(ll, np.full(41, 5.0))], PROJ) == []
    (isl,) = islands_of([ClosedSplit(ll, np.interp(x, [0, 8, 32, 40], [0, 7.2, 7.2, 0]))], PROJ)
    assert isl.is_valid and 20 < isl.bounds[2] - isl.bounds[0] < 28
    assert isl.contains(shapely.Point(20, 0))


class _Photo:
    """Asphalt, with `colour` inside `area`."""

    def __init__(self, area=None, colour=(200, 196, 186)):
        self.area, self.colour = area, colour

    def sample_at(self, xz, res):
        px = np.full((len(xz), 4), 120.0)
        if self.area is not None:
            px[shapely.contains_xy(self.area, xz), :3] = self.colour
        return px


def test_a_right_turn_lane_leaves_an_island_at_the_corner():
    def street(kind, *xz, **tags):
        nodes = tuple(range(len(xz)))
        return SimpleNamespace(id=0, nodes=nodes, xz=np.array(xz, float),
                               tags={"highway": kind, **tags})  # fmt: skip

    corner = [(-30, 0), (-22, 5), (-5, 22), (0, 30)]
    ways = [street("primary", (-90, 0), (-30, 0), (0, 0), (90, 0)),
            street("secondary", (0, -90), (0, 0), (0, 30), (0, 90)),
            street("primary_link", *corner)]  # fmt: skip
    lanes = shapely.union_all([shapely.LineString(w.xz).buffer(h, cap_style="flat")
                               for w, h in zip(ways, (4.0, 4.0, 2.2), strict=True)])  # fmt: skip
    ((isl, kind),) = corner_islands(ways, lanes)
    assert isl.contains(shapely.Point(-7, 7)) and not isl.intersects(lanes)
    assert isl.area > 40 and kind.startswith("raised")
    # As large as the photo shows it, and of what it shows; paint on bare asphalt is no island.
    real = isl.buffer(-1.0)
    ((seen, kind),) = corner_islands(ways, lanes, _Photo(real))
    assert kind == "raised_concrete" and 0.8 < seen.intersection(real).area / real.area <= 1.0
    assert seen.area < 1.25 * real.area
    assert corner_islands(ways, lanes, _Photo(real, (110, 140, 80)))[0][1] == "raised_grass"
    assert corner_islands(ways, lanes, _Photo()) == []
    assert corner_islands(ways[:2], lanes) == []


def test_a_painted_taper_is_not_part_of_the_island():
    """Two yellow lines run up to an island; the asphalt between them is a bit paler."""
    n, m = 80, 2 * int(REACH_M / COL_M) + 1
    off = (np.arange(m) - m // 2) * COL_M
    px = np.full((n, m, 3), (112.0, 110.0, 106.0))
    px[:, np.abs(off) < 1.4] = (125.0, 123.0, 117.0)
    island = np.ix_(np.arange(40, 70), np.flatnonzero(np.abs(off) < 1.4))
    px[island] = (152.0, 150.0, 143.0)
    ((a, b, at, wide),) = read_island(px)
    assert abs(a - 40) <= 3 and abs(b - 69) <= 3 and abs(at) < 0.2 and 2.2 < wide < 3.2
