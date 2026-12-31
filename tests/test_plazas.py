"""Plazas (`geometry.plazas`, `geo.plaza_osm`, `ac.plaza_textures`): made-up lanes, lots and
shops, no network."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace

import numpy as np
import pytest
import shapely

from driftmaps.ac.plaza_textures import FACES, plaza_atlas, text_cells
from driftmaps.geo import plaza_osm as po
from driftmaps.geometry import place_photo as photo
from driftmaps.geometry import plazas as pz
from driftmaps.geometry.network import NetWay, NetworkOptions, build_driveways, build_network
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.streetscape import section_width

STREET = shapely.box(-200, -6, 200, 6)  # a street along X
SECTION = shapely.box(-200, -10, 200, 10)  # with its sidewalks
LOT = shapely.box(-40, 20, 40, 80)


def _way(wid, xz, **tags):
    return wid, np.asarray(xz, float), {"highway": "service", **tags}


AISLE = _way(1, [(0, 0), (0, 70)], service="parking_aisle")
THROUGH = _way(2, [(20, 30), (20, 75), (60, 75), (60, 30)], service="drive-through")
HOUSE = _way(3, [(150, 0), (150, 30)], service="driveway")
BACK = _way(4, [(-45, 50), (-70, 50), (-70, 0)], access="private")


def test_lanes_leave_a_houses_driveway_out():
    lanes = pz.plaza_lanes([AISLE, THROUGH, HOUSE, BACK], [LOT])
    assert [ln.id for ln in lanes] == [1, 2]  # BACK starts 5 m off the lot
    near = _way(4, [(-40, 50), (-70, 50), (-70, 0)], access="private")
    on = _way(5, [(-70, 50), (-90, 50)], service="driveway")  # leads on from that one
    lanes = pz.plaza_lanes([AISLE, HOUSE, near, on], [LOT])
    assert [(ln.id, ln.kind) for ln in lanes] == [(1, "aisle"), (4, "driveway"), (5, "driveway")]
    back = _way(6, [(0, 30), (0, 60)], service="parking_aisle", oneway="-1")
    ln = pz.plaza_lanes([back], [])[0]
    assert ln.oneway and ln.xz[0][1] == 60  # in its driving direction
    assert pz.plaza_lanes([HOUSE], []) == []


def test_zone_joins_what_hangs_together_with_the_street():
    lanes = pz.plaza_lanes([AISLE], [LOT])
    region = shapely.box(-300, -300, 300, 300)
    far = shapely.box(-40, 150, 40, 190)
    zone = pz.drive_zone([LOT, far], lanes, region, SECTION)
    whole = zone.union(SECTION)
    assert whole.geom_type == "Polygon"  # no gap for a hidden wall
    assert zone.contains(shapely.Point(0, 15)) and zone.contains(shapely.Point(30, 70))
    assert not zone.intersects(far)
    assert pz.drive_zone([far], [], region, SECTION).is_empty


def test_entrance_faces_away_from_the_street():
    lanes = pz.plaza_lanes([AISLE], [LOT])
    doors = pz.entrances(lanes, STREET, SECTION)
    assert len(doors) == 1
    e = doors[0]
    assert e.edge == pytest.approx([0, 6], abs=0.1) and e.out == pytest.approx([0, 1], abs=1e-6)
    assert e.back_m == pytest.approx(4.0, abs=0.2) and e.exits
    m = e.mouth()
    assert m.contains(shapely.Point(0, 9)) and m.bounds[3] == pytest.approx(10.5, abs=0.2)
    # one-way in: nobody leaves there; mapped a little short of the street: still an entrance
    into = _way(7, [(0, 9), (0, 70)], service="parking_aisle", oneway="yes")
    e = pz.entrances(pz.plaza_lanes([into], [LOT]), STREET, SECTION)[0]
    assert not e.exits and e.edge == pytest.approx([0, 6], abs=0.1)


def test_level_has_no_step_at_the_street():
    level = pz.Level(SECTION, 0.05)
    down = level(np.array([[0, 10.0], [0, 11.5], [0, 13.5], [0, 60]]))
    assert 0.05 - down[0] == pytest.approx(pz.EDGE_LIFT_M)
    assert down[0] > down[1] > down[2] == down[3] == 0.0


def test_stop_bar_lies_across_the_half_that_leaves():
    lanes = pz.plaza_lanes([AISLE], [LOT])
    doors = pz.entrances(lanes, STREET, SECTION)
    (mark,) = pz.stop_marks(lanes, [], doors)
    # leaving means driving to -Z (north): the right half is at +X
    assert mark.sign is None and mark.bar.bounds[0] > 0.1 and mark.bar.bounds[1] > 10.0
    # a mapped stop sign takes its place, on the right, facing the drivers
    (mark,) = pz.stop_marks(lanes, [(np.array([0.0, 14.0]), {"highway": "stop"})], doors)
    assert mark.sign[0] > 3.3 and mark.facing == pytest.approx([0, 1])
    assert pz.stop_marks(lanes, [(np.array([90.0, 14.0]), {})], []) == []


def test_paint_shapes():
    lane = replace(pz.plaza_lanes([THROUGH], [])[0], tags={"oneway": "yes"})
    arrows = pz.lane_arrows(lane)
    assert len(arrows) >= 3 and all(lane.area().contains(a) for a in arrows)
    assert pz.lane_arrows(pz.plaza_lanes([AISLE], [])[0]) == []  # two-way
    bars = pz.crossing_bars(np.array([[0.0, 0.0], [7.0, 0.0]]))
    assert 6 <= len(bars) <= 7
    x0, z0, x1, z1 = bars[0].bounds
    assert z1 - z0 > 2.0 > 4 * (x1 - x0) / 2.0  # each lies along the traffic
    assert pz.crossing_bars(np.array([[0.0, 0.0], [1.0, 0.0]])) == []


def test_accessible_stalls():
    assert [pz.accessible_need(n) for n in (0, 10, 13, 100, 150, 300)] == [0, 1, 1, 4, 6, 8]
    stalls = [shapely.box(3 * k, 0, 3 * k + 2.7, 5.6) for k in range(30)]
    door = [np.array([90.0, 12.0])]
    assert pz.accessible_stalls(stalls, [], door, [(0, 30)]) == [28, 29]
    assert pz.accessible_stalls(stalls, [np.array([4.0, 2.0])], door, [(0, 30)]) == [1]
    assert pz.accessible_stalls(stalls, [], [], [(0, 30)]) == []  # no store: no rule


def test_pylon_stands_beside_the_main_entrance():
    lanes = pz.plaza_lanes([AISLE, _way(8, [(38, 0), (38, 40)], service="parking_aisle")], [LOT])
    doors = pz.entrances(lanes, STREET, SECTION)
    shops = [(np.array([10.0 * k, 60.0]), f"Shop {k}", 100.0 + k) for k in range(4)]
    paved = shapely.union_all([SECTION, LOT, *(ln.area() for ln in lanes)])

    def clear(g):
        return not paved.intersects(g)

    ranked = list(zip(doors, [3, 5], strict=True))
    (sign,) = pz.pylons([(LOT, "Maple Corner")], ranked, shops, clear)
    assert sign.title == "Maple Corner" and sign.names == ("Shop 3", "Shop 2", "Shop 1", "Shop 0")
    assert abs(sign.xz[0] - 38) < 12 and 10 < sign.xz[1] < 20  # behind the sidewalk
    assert abs(sign.along[0]) == pytest.approx(1.0)
    assert pz.pylons([(LOT, "")], ranked, shops[:3], clear) == []  # three shops: none
    (price,) = pz.price_signs([(np.array([0.0, 30.0]), "Fuel", True)], ranked, clear)
    assert price.title == "Fuel" and len(price.names) == 2 and price.names[0].startswith("#")


def test_drive_through_window_is_on_the_building():
    house = shapely.box(23, 40, 57, 72)
    parts = [_way(1, [(20, 30), (20, 75)], service="drive-through"),
             _way(2, [(20, 75), (60, 75)], service="drive-through"),
             _way(3, [(60, 75), (60, 30)], service="drive-through")]  # fmt: skip
    (lane,) = pz.joined_drive_throughs(pz.plaza_lanes(parts, []))
    assert lane.line.length == pytest.approx(130.0)
    d = pz.drive_through(lane, [house])
    wall, out = d.window
    assert house.boundary.distance(shapely.Point(wall)) < 1e-6
    assert d.menu is not None and d.bar is not None
    s = [lane.line.project(shapely.Point(p)) for p in (d.bar[0], d.menu[0], wall)]
    assert s[0] < s[1] < s[2]
    assert pz.drive_through(lane, [shapely.box(200, 200, 210, 210)]) is None


def test_the_pick_up_window_is_on_the_drivers_side():
    way = [(0, 30), (40, 30), (40, 80), (0, 80)]
    inside, outside = shapely.box(5, 35, 36, 74), shapely.box(43, 20, 60, 90)
    (lane,) = pz.plaza_lanes([_way(1, way, service="drive-through", oneway="yes")], [])
    got = pz.drive_through(lane, [inside, outside])  # going round to the right: left is outside
    assert got.window[0][0] == pytest.approx(43.0) and got.window[1][0] < 0 and got.side == -1.0
    assert pz.drive_through(lane, [inside]) is None and pz.lane_arrows(lane)
    # no direction on the map: the way round with the shop at the driver's side, no arrows
    (lane,) = pz.plaza_lanes([_way(1, way, service="drive-through")], [])
    assert pz.drive_through(lane, [inside]) is not None and not pz.lane_arrows(lane)
    # under a roof the lane is inside the outline: the window is on the wall beside it
    notched = shapely.box(5, 35, 36, 74).union(shapely.box(5, 70, 15, 84))
    (lane,) = pz.plaza_lanes([_way(1, way[::-1], service="drive-through", oneway="yes")], [])
    wall, out = pz.drive_through(lane, [notched]).window
    assert notched.boundary.distance(shapely.Point(wall)) < 1e-6 and abs(out).max() > 0.95


def test_atlas_has_a_cell_per_text():
    texts = ["=Maple Corner", "Noodle House", "#158.9", "Noodle House", ""]
    cells, height = text_cells(texts)
    assert list(cells) == ["=Maple Corner", "Noodle House", "#158.9"]
    img = plaza_atlas(texts)
    assert img.size == (1024, height) and height == 512
    x, y, w, h = FACES["stop"]
    assert img.getpixel((x + 4, y + 4))[0] > 150


def test_osm_things(tmp_path):
    node = {"type": "node", "lat": 43.5, "lon": -79.5}
    line = [{"lat": 43.5, "lon": -79.5}, {"lat": 43.5001, "lon": -79.5}]
    payload = {"elements": [
        {**node, "id": 1, "tags": {"highway": "stop"}},
        {**node, "id": 2, "tags": {"amenity": "parking_space", "parking_space": "disabled"}},
        {**node, "id": 3, "tags": {"highway": "crossing"}},
        {"type": "way", "id": 4, "geometry": line, "tags": {"footway": "crossing"}},
        {"type": "way", "id": 5, "geometry": line, "tags": {"landuse": "retail", "name": "M"}},
    ]}  # fmt: skip
    got = po.parse_plaza_things(json.dumps(payload))
    assert [(t.id, t.kind) for t in got] == [(1, "stop"), (2, "accessible"), (4, "crossing"),
                                             (5, "plaza")]  # fmt: skip
    ll = np.array([[-79.5, 43.5], [-79.49, 43.5]])
    with pytest.raises(po.OverpassError):
        po.fetch_plaza_things(ll, cache_dir=tmp_path, offline=True)
    query = po.build_plaza_query(po.route_boxes(ll, 225.0))
    path = tmp_path / "overpass" / f"{po.query_cache_key(query)}.json.gz"
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(payload).encode()))
    assert len(po.fetch_plaza_things(ll, cache_dir=tmp_path, offline=True)) == 4


class LotPhoto:
    """Grey asphalt with a mulch island, a red car, a yellow bar and a blue square."""

    THINGS = ((shapely.box(10, 10, 13, 22), (124, 113, 101, 150)),
              (shapely.box(30, 10, 32, 14.5), (150, 40, 40, 90)),
              (shapely.box(20, 40, 28, 41.6), (195, 170, 95, 180)),
              (shapely.box(40, 40, 41.5, 41.5), (150, 165, 185, 160)),
              *((shapely.box(10 + 1.1 * k, 50, 10.5 + 1.1 * k, 53), (200, 200, 196, 160))
                for k in range(6)))  # a zebra crossing  # fmt: skip

    def square(self, x0, z0, size, px):
        r = size / px
        x, z = np.meshgrid(x0 + (np.arange(px) + 0.5) * r, z0 + (np.arange(px) + 0.5) * r)
        out = np.empty((px, px, 4), np.float32)
        out[:] = (128, 126, 118, 112)
        for g, c in self.THINGS:
            out[shapely.contains_xy(g, x, z)] = c
        return out


def test_the_photo_shows_islands_symbols_and_bars():
    lot = shapely.box(0, 0, 60, 60)
    ((bed, green),) = photo.planted(LotPhoto(), lot)
    assert bed.intersection(LotPhoto.THINGS[0][0]).area > 0.8 * 36.0 and green < 0.35
    paint = photo.paint_seen(LotPhoto(), lot)
    assert len(paint.bars) == 6 and all(b.area == pytest.approx(1.5, abs=0.5) for b in paint.bars)
    (spot,), (bar,) = paint.accessible, paint.yellow
    assert spot == pytest.approx([40.75, 40.75], abs=0.2)
    assert bar.centroid.x == pytest.approx(24.0, abs=0.3) and bar.area < 16.0
    assert photo.planted(None, lot) == []
    assert photo.paint_seen(None, lot).yellow == []


def test_the_shade_of_a_bare_tree_is_not_mulch():
    class Shade(LotPhoto):
        THINGS = ((shapely.box(10, 10, 16, 22), (106, 98, 86, 134)),)  # as warm, only darker

        def square(self, x0, z0, size, px):
            out = super().square(x0, z0, size, px)
            out[out[..., 0] == 128] = (138, 130, 116, 146)
            return out

    lot = shapely.box(0, 0, 60, 60)
    assert photo.planted(Shade(), lot) == []


def test_pavement_is_not_mulch_where_a_photo_reads_all_ground_warmer():
    class Warm(LotPhoto):
        def square(self, x0, z0, size, px):
            out = super().square(x0, z0, size, px)
            out[..., 2] -= 10.0
            out[..., 3] *= 1.36  # more infrared from everything
            return out

    lot = shapely.box(0, 0, 60, 60)
    beds = [g for g, _ in photo.planted(Warm(), lot)]
    assert sum(g.area for g in beds) < 60.0
    assert any(g.intersects(LotPhoto.THINGS[0][0]) for g in beds)


def _network(bare=None, more=()):
    """A curbed street along X and a service road off it at x = 100."""
    n = 201
    centre = np.stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)], axis=1)
    model = RoadModel(s=np.arange(n, dtype=float), centre=centre, half_width=np.full(n, 4.0),
                      shoulder=np.full(n, float(section_width(1.5))), centre_line=True,
                      bridge=np.zeros(n, bool))  # fmt: skip
    xz = np.stack([np.linspace(0, 200, 21), np.zeros(21)], 1)
    side = np.array([[100.0, 0.0], [100.0, 60.0], [100.0, 120.0]])
    ways = [NetWay(1, tuple(range(1, 22)), xz, {"highway": "tertiary"}),
            NetWay(2, (11, 100, 101), side, {"highway": "service"}), *more]  # fmt: skip

    class Ctx:
        def urban(self, xz, tags, hw=4.0, s=None):
            return np.ones(len(np.asarray(xz).reshape(-1, 2)), bool)

    return build_network(
        model, ways, route_nodes=list(range(1, 22)),
        route_segments={(a, a + 1) for a in range(1, 21)}, route_highway=["tertiary"] * n,
        dtm=lambda p: np.zeros(len(p)), options=NetworkOptions(radius_m=120.0), urban=Ctx(),
        route_urban=np.ones(n, bool), bare=bare,
    )  # fmt: skip


def test_a_plazas_own_road_has_no_boulevard():
    grass = _network().urban_bands["boulevard"].intersection(shapely.box(90, 40, 110, 110))
    assert grass.area > 50.0
    net = _network(lambda xz, half: True)
    assert not net.side_roads[0].urban.any() and net.side_roads[0].shoulder == 0.0
    deep = shapely.box(90, 40, 110, 110)
    assert net.urban_bands["boulevard"].intersection(deep).area == 0.0


def test_the_curb_stops_where_a_service_road_opens_on_a_plaza():
    """No sidewalk round the end of a curbed road that goes on as pavement."""
    ahead, along = shapely.box(85, 60.2, 115, 75), shapely.box(90, 20, 110, 50)

    def section(net, where):
        return sum(g.intersection(where).area for g in net.urban_bands.values())

    # a dead end at z = 60 (the rest of it belongs to a way that is not built)
    way = [NetWay(3, (100, 102), np.array([[100.0, 60.0], [160.0, 60.0]]), {"highway": "service"})]
    net = _network(lambda xz, half: np.ptp(xz[:, 0]) > 5 or xz[:, 1].max() > 61, way)
    by_level = [sr for sr in net.side_roads if not sr.urban.any()]
    assert by_level and section(net, along) > 50.0 and section(net, ahead) < 0.5
    lawn = _network(lambda xz, half: False)
    assert section(lawn, shapely.box(85, 120.2, 115, 135)) > 20.0  # a real end keeps its curb
    end = _network(lambda xz, half: xz[:, 1].min() > 119.0)
    assert section(end, shapely.box(85, 120.2, 115, 135)) < 0.5
    assert section(end, along) > 50.0


def test_bare_sides_reads_the_photo():
    class Street:
        def square(self, x0, z0, size, px):
            z = z0 + (np.arange(px) + 0.5) * size / px
            out = np.empty((px, px, 4), np.float32)
            out[:] = (128, 128, 124, 112)
            out[z > 3.0] = (100, 115, 80, 190)  # lawn on one side
            return out

    bare = pz.bare_sides(Street())
    along = np.array([[0.0, 0.0], [80.0, 0.0]])
    assert not bare(along, np.array([3.0, 3.0]))
    assert bare(along - [0.0, 12.0], np.array([3.0, 3.0]))
    assert not pz.bare_sides(None)(along, np.array([3.0]))


def test_the_curb_drops_at_a_lots_entrance():
    net = _network()

    def flat(xz):
        return np.zeros(len(np.asarray(xz).reshape(-1, 2)))

    mouth = shapely.box(50, 3.5, 57, 10)  # off the route, whose own section is lowered
    assert not net.masks.cut_right.any() if net.masks.cut_right is not None else True
    build_driveways(net, [], flat, NetworkOptions(radius_m=120.0), mouths=[mouth])
    cut = net.masks.cut_right if net.masks.cut_right is not None else np.zeros(1, bool)
    other = net.masks.cut_left if net.masks.cut_left is not None else np.zeros(1, bool)
    on = np.flatnonzero(cut if cut.any() else other)
    assert len(on) and 48 <= on.min() <= 52 and 54 <= on.max() <= 58
    assert not (cut.any() and other.any())


def test_the_ground_behind_an_entrance_is_no_step():
    from scipy.spatial import Delaunay

    from driftmaps.geometry.terrain import Terrain

    x, z = np.meshgrid(np.arange(-30.0, 31.0, 2.0), np.arange(10.0, 61.0, 2.0))
    pts = np.stack([x.ravel(), z.ravel()], axis=1)
    edge = pts[:, 1] == 10.0
    tri = Delaunay(pts)
    y = np.where(edge, 0.0, -0.8)  # a drop right behind the sidewalk
    t = Terrain(pts, y, tri.simplices, np.ones(len(tri.simplices), bool),
                np.zeros(len(tri.simplices), bool), np.zeros((len(pts), 3)), edge, tri,
                np.ones(len(tri.simplices), bool))  # fmt: skip
    lanes = pz.plaza_lanes([AISLE], [LOT])
    plan = pz.PlazaPlan(lanes=lanes)
    plan.doors = pz.entrances(lanes, STREET, SECTION)
    out = pz.ease_ground(t, plan)
    h = out.height_at(np.array([[0.0, 10.0], [0.0, 12.0], [0.0, 14.0], [0.0, 30.0], [28.0, 12.0]]))
    assert h[1] == pytest.approx(-0.2, abs=0.05) and h[2] == pytest.approx(-0.4, abs=0.05)
    assert h[0] == 0.0 and h[3] == pytest.approx(-0.8) and h[4] == pytest.approx(-0.8)
    assert pz.ease_ground(t, pz.PlazaPlan()) is t


def test_a_plaza_is_built_and_named():
    """Lanes, arrows, bars, signs and a drive-through through `plan_places`."""
    from scipy.spatial import Delaunay

    from driftmaps.ac.model import Texture
    from driftmaps.ac.scene import Scene
    from driftmaps.geo.places import Places
    from driftmaps.geo.project import LocalProjection
    from driftmaps.geometry.places import PlaceContext, add_places, plan_places
    from driftmaps.geometry.terrain import Terrain

    x, z = np.meshgrid(np.arange(-150.0, 151.0, 10.0), np.arange(-150.0, 151.0, 10.0))
    pts = np.stack([x.ravel(), z.ravel()], axis=1)
    tri = Delaunay(pts)
    n = len(tri.simplices)
    ground = Terrain(pts, np.zeros(len(pts)), tri.simplices[:, [0, 2, 1]], np.ones(n, bool),
                     np.zeros(n, bool), np.tile([0.0, 1.0, 0.0], (len(pts), 1)),
                     np.zeros(len(pts), bool), tri, np.ones(n, bool))  # fmt: skip
    ways = [_way(1, [(0, 0), (0, 85)], service="parking_aisle"),
            _way(2, [(0, 30), (40, 30), (40, 80), (0, 80)][::-1], service="drive-through",
                 oneway="yes")]  # fmt: skip
    lanes = pz.plaza_lanes(ways, [])
    plan = pz.PlazaPlan(lanes=lanes, zone=shapely.box(-60, 8, 60, 90), section=SECTION)
    plan.doors = pz.entrances(lanes, STREET, SECTION)
    plan.door_rank = [3] * len(plan.doors)
    plan.stops = pz.stop_marks(lanes, [], plan.doors)
    plan.fuel = [(np.array([10.0, 20.0]), "Fuel", False)]
    plan.things = [("crossing", np.array([[-3.3, 50.0], [3.3, 50.0]]), {"crossing": "marked"})]
    house = shapely.box(8, 38, 37, 72)
    shops = tuple((np.array([12.0 + 5 * k, 50.0]), f"Shop {k}", {}) for k in range(5))
    ctx = PlaceContext(
        projection=LocalProjection(43.0, -79.0), terrain=ground,
        ground=lambda p: np.zeros(len(np.asarray(p).reshape(-1, 2))),
        route_xz=np.array([[-150.0, 0.0], [150.0, 0.0]]), paved=SECTION, plaza=plan,
        buildings=[shapely.get_coordinates(house)[:4]], stores=[pz.Store(house, shops)],
    )  # fmt: skip
    out = plan_places(Places(), ctx)
    b = out.built
    assert b["parking:lanes"] == 2 and b["plaza:arrow"] >= 1 and b["plaza:stop_bar"] == 1
    assert b["plaza:crosswalk"] == 1 and b["plaza:pylon"] == 1 and b["plaza:price_sign"] == 1
    assert b["drive_through"] == b["drive_through:menu"] == b["drive_through:clearance"] == 1
    assert {"Shop 0", "Shop 4", "=Fuel"} <= set(out.texts)
    # a car can drive on it from the street on: no step at the edge, no prop in the way
    road = [m.mesh for m in out.meshes if m.name.startswith("1ROAD_places")]
    edge = np.concatenate([m.positions[np.abs(m.positions[:, 2] - 10.0) < 0.02] for m in road])
    assert len(edge) and edge[:, 1].max() < 0.02
    walls = [m.mesh.positions[:, [0, 2]] for m in out.meshes if m.name.startswith("1WALL")]
    lane = shapely.union_all([ln.line.buffer(1.2) for ln in lanes])
    assert not shapely.contains_xy(lane, np.concatenate(walls)).any()
    scene = Scene("t", lambda name: Texture(name, b"x"))
    add_places(scene, out, ".png", lambda mesh, name, material, key, **kw: None)
    assert any(t.startswith("dm_plaza") for t in scene.textures)


def test_a_lane_across_the_end_of_a_street_opens_it_both_ways():
    """A lane that passes the end of a curbed service road: no sidewalk stays across it."""
    street = shapely.box(-40, -3.5, 0, 3.5)
    lane = pz.plaza_lanes([_way(1, [(0, -30), (0, 30)], service="parking_aisle"),
                           _way(2, [(0, 0), (40, 0)], service="parking_aisle")], [])  # fmt: skip
    doors = pz.entrances(lane, street, street.buffer(4.0))
    ways = {tuple(np.round(d.out).astype(int)) for d in doors}
    assert ways == {(1, 0), (0, 1), (0, -1)}
    mouth = shapely.union_all([d.mouth() for d in doors])
    assert mouth.covers(lane[0].line.intersection(street.buffer(4.0)))
