"""Paths, squares, shop fronts, golf and pools (geo.open_ground, geometry.open_ground) and the
paved strip of a main street (geometry.paved_front): made-up places, no network."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import shapely
from scipy.spatial import Delaunay

from driftmaps.ac.model import Texture
from driftmaps.ac.scene import Scene
from driftmaps.geo import open_ground as osm
from driftmaps.geo.overpass import OverpassError
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry import open_ground as og
from driftmaps.geometry.aerial_ground import classify
from driftmaps.geometry.paved_front import PavedFront, _strip_points
from driftmaps.geometry.terrain import Terrain

PROJ = LocalProjection(44.0, -80.0)
LAWN = (90, 110, 80, 190)
GREY = (120, 120, 118, 118)
WATER = (60, 150, 165, 45)


def _ll(xz) -> list[dict]:
    xz = np.asarray(xz, float)
    lon, lat = PROJ.to_lonlat(xz[:, 0], -xz[:, 1])
    return [{"lat": float(a), "lon": float(o)} for a, o in zip(lat, lon, strict=True)]


def _box(x0, z0, x1, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0)]


def _way(wid, xz, **tags):
    return {"type": "way", "id": wid, "tags": tags, "geometry": _ll(xz)}


def _data(*ways) -> osm.OpenGround:
    return osm.parse({"elements": list(ways)})


def _terrain(size=120.0, step=4.0, slope=0.02) -> Terrain:
    g = np.arange(-size, size + 0.1, step)
    gx, gz = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
    h = 50.0 + slope * pts[:, 0]
    d = Delaunay(pts)
    kept = np.abs(pts[d.simplices].mean(axis=1)[:, 1]) > 5.0  # a hole under the road
    tris = d.simplices.copy()
    pos = np.stack([pts[:, 0], h, pts[:, 1]], axis=1)
    n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    tris[n[:, 1] < 0] = tris[n[:, 1] < 0][:, [0, 2, 1]]
    return Terrain(pts, h, tris[kept], np.ones(kept.sum(), bool), np.zeros(kept.sum(), bool),
                   np.tile([0.0, 1.0, 0.0], (len(pts), 1)), np.zeros(len(pts), bool), d,
                   kept)  # fmt: skip


class _Photo:
    """An aerial photo painted by a function of XZ."""

    def __init__(self, paint):
        self.paint = paint

    def prefetch(self, xz, res):
        pass

    def sample_at(self, xz, res):
        return np.asarray(self.paint(np.asarray(xz, float)), float)

    def patch(self, x0, z0, size, px):
        at = (np.arange(px) + 0.5) * size / px
        gx, gz = np.meshgrid(x0 + at, z0 + at)
        return self.sample_at(np.stack([gx.ravel(), gz.ravel()], 1), 0.4).reshape(px, px, 4)


def _ctx(photo=None, **kw) -> og.GroundContext:
    road = shapely.box(-110, -5, 110, 5)
    return og.GroundContext(
        projection=PROJ, terrain=_terrain(), ground=lambda p: 50.0 + 0.02 * np.asarray(p)[:, 0],
        route_xz=np.array([[-110.0, 0.0], [110.0, 0.0]]), paved=road,
        corridor=road.buffer(4.0), aerial=photo, **kw,
    )  # fmt: skip


def _area(build, material: str, prefix: str = "") -> shapely.Geometry:
    parts = [shapely.polygons(m.mesh.positions[:, [0, 2]][m.mesh.triangles])
             for m in build.meshes if m.material == material and m.name.startswith(prefix)]
    return shapely.union_all(np.concatenate(parts), grid_size=1e-4) if parts else shapely.Polygon()


# -- the map data ------------------------------------------------------------------------------


def test_kinds_of_areas_and_paths():
    assert osm.area_kind({"golf": "green"}) == "green"
    assert osm.area_kind({"leisure": "swimming_pool"}) == "pool"
    assert osm.area_kind({"leisure": "swimming_pool", "location": "indoor"}) is None
    assert osm.area_kind({"highway": "footway"}) is None
    assert osm.area_kind({"highway": "footway", "area": "yes"}) == "square"
    assert osm.area_kind({"place": "square"}) is None  # it can be a lawn
    assert osm.area_kind({"leisure": "garden", "access": "private"}) is None
    assert osm.path_kind({"highway": "footway", "footway": "sidewalk"}) == "walk"
    assert osm.path_kind({"highway": "footway", "footway": "crossing"}) == "crossing"
    assert osm.path_kind({"highway": "footway", "tunnel": "yes"}) is None
    assert osm.path_kind({"highway": "service", "golf": "cartpath"}) == "cart"
    assert osm.path_kind({"highway": "residential"}) is None


def test_the_same_way_in_two_tiles_counts_once():
    way = _way(1, [(0, 20), (30, 20)], highway="footway")
    got = osm.parse({"elements": [way]}, {"elements": [way]})
    assert len(got.paths) == 1 and got.counts == {"path": 1}


def test_a_square_mapped_as_an_area_is_no_path():
    got = _data(_way(1, _box(0, 10, 20, 30), highway="pedestrian", area="yes"))
    assert [a.kind for a in got.areas] == ["square"] and not got.paths


def test_the_data_is_cached_and_soft(tmp_path, monkeypatch):
    with pytest.raises(OverpassError):
        osm.fetch_open_ground([(-80.0, 44.0)], cache_dir=tmp_path, offline=True)
    body = json.dumps({"elements": [_way(1, [(0, 0), (9, 0)], highway="path")]}).encode()
    monkeypatch.setattr(osm, "post_query", lambda *a, **k: body)
    assert len(osm.fetch_open_ground([(-80.0, 44.0)], cache_dir=tmp_path).paths) == 1
    monkeypatch.undo()
    assert len(osm.fetch_open_ground([(-80.0, 44.0)], cache_dir=tmp_path, offline=True).paths) == 1


# -- paths -------------------------------------------------------------------------------------


def test_a_path_is_as_wide_as_tagged_and_lies_on_the_ground():
    b = og.plan_open_ground(
        _data(_way(1, [(-40, 30), (40, 30)], highway="cycleway", surface="asphalt", width="3")),
        _ctx(),
    )
    got = _area(b, "asphalt")
    assert got.area == pytest.approx(80 * 3, rel=0.05)
    m = next(m for m in b.meshes if m.material == "asphalt").mesh
    up = m.positions[:, 1] - (50.0 + 0.02 * m.positions[:, 0])
    assert np.allclose(up, og.LIFT_M, atol=1e-3)


def test_a_path_ends_at_the_road_without_a_step():
    b = og.plan_open_ground(
        _data(_way(1, [(0, 9), (0, 40)], highway="footway", surface="concrete")), _ctx()
    )
    got = _area(b, "concrete")
    assert got.distance(shapely.box(-110, -5, 110, 5)) < 0.01
    ms = [m for m in b.meshes if m.material == "concrete"]
    assert {m.name.startswith("1ROAD_ground") for m in ms} == {True, False}  # drivable at the road
    p = np.concatenate([m.mesh.positions for m in ms])
    at_road = p[p[:, 2] < 5.05]
    assert len(at_road)
    assert np.all(at_road[:, 1] - (50.0 + 0.02 * at_road[:, 0]) < 0.02)


def test_a_sidewalk_the_road_already_has_is_not_built_twice():
    along = _way(1, [(-60, 8), (60, 8)], highway="footway", footway="sidewalk")
    beside = _way(2, [(-60, 6), (60, 6)], highway="footway")
    b = og.plan_open_ground(_data(along, beside), _ctx(walks=shapely.box(-110, 3.4, 110, 5)))
    assert not b.meshes
    assert b.skipped["walk:beside_a_road"] == 1 and b.skipped["path:beside_a_road"] == 1


def test_a_street_without_curbs_keeps_its_sidewalk():
    walk = np.array([[-60.0, 8.0], [60.0, 8.0]])
    b = og.plan_open_ground(_data(), _ctx(lawn_walks=[walk]))
    assert _area(b, "concrete").area == pytest.approx(120 * 1.6, rel=0.05)
    near = np.array([[-60.0, 6.0], [60.0, 6.0]])  # right beside the road
    b = og.plan_open_ground(_data(), _ctx(lawn_walks=[near]))
    assert _area(b, "concrete").area == pytest.approx(120 * 1.6, rel=0.05)
    # ... once: not beside the one the map has, nor beside one that is built already
    mapped = _way(1, [(-60, 9), (60, 9)], highway="footway", footway="sidewalk")
    b = og.plan_open_ground(_data(mapped), _ctx(lawn_walks=[walk]))
    assert _area(b, "concrete").area == pytest.approx(120 * 1.6, rel=0.05)
    b = og.plan_open_ground(_data(), _ctx(lawn_walks=[walk], walks=shapely.box(-110, 3.4, 110, 5)))
    assert not b.meshes


def test_a_path_moves_onto_the_photos():
    def paint(p):  # the real path is 1.5 m further out than the mapped one
        on = np.abs(p[:, 1] - 31.5) < 1.2
        return np.where(on[:, None], GREY, LAWN)

    b = og.plan_open_ground(
        _data(_way(1, [(-60, 30), (60, 30)], highway="footway")), _ctx(_Photo(paint))
    )
    got = _area(b, "asphalt")
    assert got.centroid.y == pytest.approx(31.5, abs=0.4)
    assert b.moved[0] == pytest.approx(1.5, abs=0.4)


def test_a_mapped_line_over_plain_lawn_is_left_out():
    b = og.plan_open_ground(
        _data(_way(1, [(-60, 30), (60, 30)], highway="footway")),
        _ctx(_Photo(lambda p: np.tile(LAWN, (len(p), 1)))),
    )
    assert not b.meshes and b.skipped["path:lawn_in_photo"] == 1


def test_a_footbridge_spans_the_creek_level_but_none_is_guessed_over_the_road():
    over = {"highway": "footway", "surface": "wood", "bridge": "yes", "layer": "1"}
    b = og.plan_open_ground(
        _data(_way(1, [(-10, 30), (10, 30)], **over), _way(2, [(50, -20), (50, 20)], **over)),
        _ctx(),
    )
    assert b.built["footbridge"] == 1 and b.skipped["path:bridge"] == 1
    (m,) = b.meshes
    p = m.mesh.positions
    deck = p[np.abs(p[:, 2] - 30) < 0.5]
    assert m.name.startswith("ground_bridge") and np.ptp(p[:, 0]) == pytest.approx(20.6, abs=0.2)
    assert deck[:, 1].max() == pytest.approx(50.2 + og.LIFT_M + 0.02, abs=0.05)


# -- golf, pools, beds ---------------------------------------------------------------------------


def test_golf_surfaces_lie_beside_each_other():
    b = og.plan_open_ground(_data(
        _way(1, _box(-60, 20, 60, 60), golf="fairway"),
        _way(2, _box(30, 30, 50, 50), golf="green"),
        _way(3, _box(10, 30, 20, 40), golf="bunker"),
        _way(4, _box(-50, 35, -40, 45), golf="tee"),
    ), _ctx())  # fmt: skip
    assert {"golf:fairway", "golf:green", "golf:bunker", "golf:tee"} <= set(b.built)
    green, fairway, sand = (_area(b, k) for k in ("green", "fairway", "sand"))
    assert green.area == pytest.approx(400, rel=0.02)
    assert green.intersection(fairway).area < 0.5 and sand.intersection(fairway).area < 0.5
    assert any(m.material == "atlas" for m in b.meshes)  # the flag


def test_a_pool_has_water_and_a_deck_and_no_trees():
    b = og.plan_open_ground(_data(_way(1, _box(0, 30, 10, 35), leisure="swimming_pool")), _ctx())
    assert _area(b, "pool").area == pytest.approx(50, rel=0.02)
    assert _area(b, "concrete").area > 30
    assert b.solid.contains(shapely.box(0, 30, 10, 35))


def _yard(blob, colour=WATER, res=0.4, n=100):
    px = np.tile(np.array(LAWN, float), (n, n, 1))
    x = (np.arange(n) + 0.5) * res
    gx, gz = np.meshgrid(x, x)
    px[shapely.contains_xy(blob, gx, gz)] = colour
    return px


def test_a_pool_in_the_photo():
    blob = shapely.box(10, 10, 18, 14)
    house = shapely.box(10, 18, 22, 28)
    (got,) = og.photo_pools(_yard(blob), 0.0, 0.0, 0.4, None, house)
    assert got.intersection(blob).area / got.union(blob).area > 0.8


@pytest.mark.parametrize(("blob", "colour"), [
    (shapely.box(10, 10, 12, 11.5), WATER),  # a hot tub, a child's pool
    (shapely.box(4, 10, 36, 13), WATER),  # a canal, a roof's edge
    (shapely.box(5, 5, 30, 30), WATER),  # a pond
    (shapely.box(10, 10, 18, 14), (70, 90, 150, 90)),  # a blue lorry
    (shapely.box(10, 10, 18, 14), (90, 150, 140, 160)),  # a copper roof
])  # fmt: skip
def test_what_is_no_pool(blob, colour):
    assert og.photo_pools(_yard(blob, colour), 0.0, 0.0, 0.4, None, shapely.box(10, 18, 22, 28)) \
        == []


def test_no_pool_far_from_houses_or_on_a_road():
    px, blob = _yard(shapely.box(10, 10, 18, 14)), shapely.box(12, 11, 30, 12)
    assert og.photo_pools(px, 0, 0, 0.4, None, shapely.box(100, 100, 110, 110)) == []
    assert og.photo_pools(px, 0, 0, 0.4, blob, shapely.box(10, 18, 22, 28)) == []


# -- shop fronts ---------------------------------------------------------------------------------


def _front(photo, shops):
    seen = lambda p: classify(np.asarray(photo(p), np.uint8))  # noqa: E731
    return PavedFront(shops, None, seen)


ROW = [(x, 14.0) for x in range(-50, 51, 10)]
STRIP = shapely.box(-60, 5.6, 60, 7.4)


def test_a_main_street_is_paved_to_the_curb():
    area = _front(lambda p: np.tile(GREY, (len(p), 1)), ROW).area([STRIP])
    assert area.intersection(STRIP).area > 0.95 * STRIP.area


def test_a_lawn_between_curb_and_shops_stays():
    area = _front(lambda p: np.tile(LAWN, (len(p), 1)), ROW).area([STRIP])
    assert area.is_empty


def test_a_house_street_keeps_its_grass_whatever_the_photo_shows():
    area = _front(lambda p: np.tile(GREY, (len(p), 1)), []).area([STRIP])
    assert area.is_empty


def test_only_the_paved_half_and_no_scraps():
    def paint(p):  # paved from x = 0 on, and 4 m of it at -40
        on = (p[:, 0] > 0) | (np.abs(p[:, 0] + 40) < 2)
        return np.where(on[:, None], GREY, LAWN)

    got = _front(paint, ROW).area([STRIP]).intersection(STRIP)
    assert got.bounds[0] == pytest.approx(0.0, abs=6.0)
    assert got.bounds[2] == pytest.approx(60.0, abs=1.0)


def test_without_a_photo_only_a_dense_row_of_shops():
    assert not PavedFront(ROW).area([STRIP]).is_empty
    assert PavedFront([(0.0, 14.0), (5.0, 14.0)]).area([STRIP]).is_empty


@pytest.mark.parametrize("stray", [False, True])
def test_the_pavement_goes_on_to_the_shops(stray):
    shops = shapely.box(-50, 10, 50, 30)
    ctx = dict(fronts=shapely.box(-50, 1.6, 50, 3.0), walks=shapely.box(-110, 3.0, 110, 5.0),
               buildings=[shops])  # fmt: skip
    if stray:  # as left between the roads of a long map
        road = shapely.GeometryCollection(
            [shapely.box(-110, -5, 110, 5), shapely.LineString([(0, 90), (1, 90)])])
        ctx = {**vars(_ctx(**ctx)), "paved": road}
        b = og.plan_open_ground(osm.OpenGround(), og.GroundContext(**ctx))
    else:
        b = og.plan_open_ground(osm.OpenGround(), _ctx(**ctx))
    got = _area(b, "concrete")
    assert got.contains(shapely.box(-50, 5.1, 50, 9.9))
    assert got.bounds[1] > 4.9  # not across the street
    assert got.intersection(shops).area < 0.5


def test_a_strip_round_a_whole_quarter_is_looked_at_everywhere():
    ring = shapely.box(0, 0, 640, 430)
    ring = ring.difference(ring.buffer(-1.8, join_style="mitre"))
    spike = shapely.Polygon([(640, 100), (800, 100.4), (640, 101.8)])  # ends in a cell's corner
    got = _strip_points(shapely.union(ring, spike))
    assert len(got) == pytest.approx(ring.area + spike.area, rel=0.25)
    assert shapely.contains_xy(shapely.union(ring, spike), got[:, 0], got[:, 1]).all()


# -- the KN5 -------------------------------------------------------------------------------------


def test_materials_are_made_once():
    b = og.plan_open_ground(_data(
        _way(1, _box(0, 30, 10, 35), leisure="swimming_pool"),
        _way(2, _box(-40, 30, -20, 45), leisure="swimming_pool"),
        _way(3, [(-60, 50), (60, 50)], highway="path", surface="gravel"),
        _way(4, _box(40, 20, 45, 25), landuse="flowerbed"),
    ), _ctx())  # fmt: skip
    scene = Scene("t", lambda name: Texture(name, b""))
    added = []
    og.add_open_ground(scene, b, ".dds", lambda m, n, mat, key, **f: added.append((n, mat)))
    names = [m.name for m in scene.materials]
    assert len(names) == len(set(names)) and len(added) == len(b.meshes)
    assert {"dm_og_pool", "dm_og_slabs", "dm_og_screenings", "dm_og_flowers"} <= set(names)
    assert all(t.data[:4] == b"DDS " for n, t in scene.textures.items() if n.startswith("dm_og"))
    assert "none" not in og.summary(b.stats())
    assert math.isfinite(b.seconds)


def test_a_street_tree_stands_in_an_opening_in_the_pavement():
    b = og.plan_open_ground(_data(_way(1, _box(0, 20, 30, 40), highway="pedestrian",
                                       area="yes", surface="concrete")), _ctx())  # fmt: skip
    paving = [m.mesh for m in b.meshes]
    (pit,) = og.tree_pits(np.array([[10.0, 30.0], [80.0, 60.0]]), paving)  # one on the lawn
    p = pit.mesh.positions
    assert np.ptp(p[:, 0]) >= og.PIT_M - 0.01 and p[:, 0].mean() == pytest.approx(10.0, abs=0.3)
    up = p[:, 1] - (50.0 + 0.02 * p[:, 0])
    assert np.allclose(up, og.LIFT_M + og.PIT_LIFT_M, atol=2e-3)


def test_benches_stand_beside_the_walk_and_not_in_a_tree():
    lon, lat = PROJ.to_lonlat(np.array([0.0, 40.0, 0.0]), np.array([-6.0, -30.0, 30.0]))
    kinds = ("bench", "waste_basket", "picnic_table")
    nodes = [{"type": "node", "id": k, "lon": float(a), "lat": float(b),
              "tags": {"leisure" if t == "picnic_table" else "amenity": t}}
             for k, (a, b, t) in enumerate(zip(lon, lat, kinds, strict=True))]  # fmt: skip
    things = osm.parse_things({"elements": nodes}, {"elements": nodes})
    assert [t.kind for t in things] == list(kinds)
    walk = shapely.box(-110, 5.0, 110, 6.8)

    def ground(p):
        return 50.0 + 0.02 * np.asarray(p)[:, 0]

    meshes, made = og.stand_things(things, PROJ, [], ground, walk, [], np.array([[40.1, 30.0]]),
                                   shapely.box(-100, -100, 100, 100))  # fmt: skip
    assert made == {"bench": 1, "picnic_table": 1, "left_out": 1}  # the bin is in a tree
    wall = next(m for m in meshes if m.name.startswith("1WALL_ground"))
    assert wall.material == "hidden" and wall.flags["is_renderable"] is False
    seen = [m.mesh.positions for m in meshes if m.material == "atlas"]
    z = np.concatenate(seen)[:, 2]
    bench = z[z > 0]
    assert bench.min() > 6.8 and bench.max() < 8.2  # moved off the walk it was mapped on
