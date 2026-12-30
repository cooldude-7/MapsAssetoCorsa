"""Plazas (`geometry.plazas`, `geo.plaza_osm`, `ac.plaza_textures`): made-up lanes, lots and
shops, no network."""

from __future__ import annotations

import gzip
import json

import numpy as np
import pytest
import shapely

from driftmaps.ac.plaza_textures import FACES, plaza_atlas, text_cells
from driftmaps.geo import plaza_osm as po
from driftmaps.geometry import place_photo as photo
from driftmaps.geometry import plazas as pz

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
    lane = pz.plaza_lanes([THROUGH], [])[0]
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

    THINGS = ((shapely.box(10, 10, 13, 22), (120, 108, 92, 150)),
              (shapely.box(30, 10, 32, 14.5), (150, 40, 40, 90)),
              (shapely.box(20, 40, 28, 41.6), (195, 170, 95, 180)),
              (shapely.box(40, 40, 41.5, 41.5), (150, 165, 185, 160)),
              *((shapely.box(10 + 1.1 * k, 50, 10.5 + 1.1 * k, 53), (200, 200, 196, 160))
                for k in range(6)))  # a zebra crossing  # fmt: skip

    def square(self, x0, z0, size, px):
        r = size / px
        x, z = np.meshgrid(x0 + (np.arange(px) + 0.5) * r, z0 + (np.arange(px) + 0.5) * r)
        out = np.empty((px, px, 4), np.float32)
        out[:] = (128, 128, 124, 112)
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
