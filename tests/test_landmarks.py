"""Railways, level crossings, towers, steeples and the rest (`geo.landmarks`,
`geometry.landmarks`, `geometry.railway`): made-up places on flat or simple ground."""

import json

import numpy as np
import pytest
import shapely

from driftmaps.ac.landmark_textures import ATLAS, LATTICE, TRACK, landmark_texture, swatch_uv
from driftmaps.geo import landmarks as osm_mod
from driftmaps.geo.landmarks import Landmark, Landmarks, kind_of
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry.landmark_kit import Kit, v3
from driftmaps.geometry.landmarks import plan_landmarks, street_rest, without_own
from driftmaps.geometry.railway import CLEAR_M, join_ways, lay_track

PROJ = LocalProjection(45.0, -80.0)
ROAD = shapely.box(-200.0, -4.0, 200.0, 4.0)  # an east-west road, 8 m wide
CENTRES = np.stack([np.arange(-200.0, 201.0, 2.0), np.zeros(201)], 1)


def flat(xz):
    return np.zeros(len(xz))


def mark(n, kind, xz, tags=None, nodes=()):
    xz = np.asarray(xz, float).reshape(-1, 2)
    lon, lat = PROJ.to_lonlat(xz[:, 0], -xz[:, 1])
    return Landmark(n, kind, np.stack([lon, lat], 1), tags or {}, nodes)


def plan(items, supports=None, ground=flat, road_y=None, **kw):
    return plan_landmarks(
        Landmarks(items, supports or {}), PROJ, ground=ground, road_y=road_y or ground,
        paved=ROAD, walks=shapely.Polygon(), centres=CENTRES, **kw,
    )  # fmt: skip


def points(build, material=None, lod=None):
    ms = [m for m in build.meshes if m.material != "hidden" and material in (None, m.material)]
    ms = [m for m in ms if lod is None or m.flags["lod_out"] == lod]
    return np.concatenate([m.mesh.positions for m in ms]) if ms else np.zeros((0, 3))


def check_fronts(build):
    """Every triangle is wound the way its normals point."""
    for m in build.meshes:
        p, t = m.mesh.positions, m.mesh.indices.reshape(-1, 3)
        n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        big = np.linalg.norm(n, axis=1) > 1e-7
        dot = (n * m.mesh.normals[t].mean(axis=1)).sum(axis=1)[big]
        assert np.isfinite(p).all()
        if not np.allclose(m.mesh.normals[t].mean(axis=1)[:, 1], 1.0):
            assert (dot > 0).mean() > 0.9, m.name


def square(x, z, half):
    return [(x - half, z - half), (x + half, z - half), (x + half, z + half), (x - half, z + half),
            (x - half, z - half)]  # fmt: skip


def test_osm_elements_are_sorted_into_kinds():
    assert kind_of({"railway": "rail"}, "way") == "rail"
    assert kind_of({"railway": "rail", "tunnel": "yes"}, "way") is None
    assert kind_of({"railway": "abandoned"}, "way") is None
    assert kind_of({"man_made": "storage_tank", "location": "underground"}, "way") is None
    assert kind_of({"building": "silo"}, "way") == "silo"
    assert kind_of({"man_made": "tower", "tower:type": "cooling"}, "node") is None
    assert kind_of({"power": "generator", "generator:source": "solar"}, "way") is None
    assert kind_of({"power": "generator", "generator:source": "wind"}, "node") == "turbine"
    assert kind_of({"man_made": "storage_tank", "content": "silage"}, "node") == "silo"
    assert kind_of({"building": "yes"}, "way") is None


def test_answers_are_parsed_and_cached(tmp_path, monkeypatch):
    body = json.dumps({"elements": [
        {"type": "node", "id": 7, "lat": 45.0, "lon": -80.0, "tags": {"power": "tower"}},
        {"type": "way", "id": 3, "nodes": [7, 8], "tags": {"power": "line"},
         "geometry": [{"lat": 45.0, "lon": -80.0}, {"lat": 45.001, "lon": -80.0}]},
    ]}).encode()  # fmt: skip
    asked = []
    monkeypatch.setattr(osm_mod, "post_query", lambda q, *a, **k: asked.append(q) or body)
    route = np.array([[-80.05, 45.05], [-80.049, 45.05]])
    got = osm_mod.fetch_landmarks(route, cache_dir=tmp_path)
    assert got.counts() == {"power_line": 1} and got.supports == {7: "tower"}
    n = len(asked)
    assert osm_mod.fetch_landmarks(route, cache_dir=tmp_path, offline=True).counts() == got.counts()
    assert len(asked) == n
    with pytest.raises(osm_mod.OverpassError):
        osm_mod.fetch_landmarks(route, cache_dir=tmp_path / "empty", offline=True)


def test_a_track_crosses_the_road_flush_and_gets_its_signs():
    line = [(0.0, -150.0), (0.0, 150.0)]
    tags = {"crossing:barrier": "full", "crossing:light": "yes"}
    b = plan([mark(1, "rail", line, {}, (1, 2)), mark(5, "level_crossing", (0.0, 0.0), tags)],
             ground=lambda xz: 0.01 * xz[:, 1])  # fmt: skip
    check_fronts(b)
    assert b.count["level_crossing"] == 1 and b.count["crossing_mast"] == 2
    p = points(b)
    on = shapely.contains_xy(ROAD.buffer(-0.3), p[:, 0], p[:, 2]) & (np.abs(p[:, 0]) < 1.6)
    assert on.any() and np.abs(p[on, 1] - 0.01 * p[on, 2]).max() < 0.03  # nothing to trip over
    away = np.abs(p[:, 2]) > 60
    assert np.median(p[away, 1] - 0.01 * p[away, 2]) > 0.1  # up on its ballast
    for m in b.meshes:  # nothing solid on the road
        if m.material == "hidden":
            assert not shapely.contains_xy(ROAD, m.mesh.positions[:, 0],
                                           m.mesh.positions[:, 2]).any()  # fmt: skip
    # Each mast stands on the right of the traffic it stops.
    boards = points(b, "bright", 500.0)
    boards = boards[boards[:, 1] > 3.0]
    assert np.sign(boards[boards[:, 0] < -3, 2]).min() > 0 > np.sign(
        boards[boards[:, 0] > 3, 2]).max()  # fmt: skip


def test_the_rails_stay_on_top_of_curb_and_sidewalk():
    """They ran on at the road's height, under a sidewalk a curb higher."""

    def cover(xz):  # a curb slanting across the tracks, a sidewalk with a crossfall behind it
        z = np.abs(xz[:, 1]) - 4.0 - 0.4 * xz[:, 0]
        y = np.where(z < 0.0, 0.0, 0.24 + 0.02 * z)
        return np.where(shapely.contains_xy(hard, xz[:, 0], xz[:, 1]), y, np.nan)

    paved, walks = shapely.box(-200, -4.8, 200, 4.8), shapely.box(-200, -9, 200, 9)
    hard = shapely.union(paved, walks)
    b = plan_landmarks(
        Landmarks([mark(1, "rail", [(0.0, -80.0), (0.0, 80.0)], {}, (1, 2)),
                   mark(5, "level_crossing", (0.0, 0.0))]), PROJ,
        ground=lambda xz: np.full(len(xz), 0.1), road_y=flat, paved=paved,
        walks=walks.difference(paved), centres=CENTRES, cover=cover,
    )  # fmt: skip
    u = np.array(swatch_uv("rail"))
    tops = []
    for m in b.meshes:
        t = np.asarray(m.mesh.triangles)
        rail = np.abs(np.asarray(m.mesh.uvs)[t] - u).max(axis=(1, 2)) < 1e-6
        tops.append(np.asarray(m.mesh.positions)[t[rail]])
    p = np.concatenate(tops)
    w = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]])
    p = np.einsum("kj,tjc->ktc", w / w.sum(axis=1, keepdims=True), p).reshape(-1, 3)
    over = p[:, 1] - cover(p[:, [0, 2]])
    on = np.isfinite(over)
    assert on.sum() > 100 and over[on].min() > 0.005  # nowhere under it
    assert np.median(over[on]) < 0.03  # and flush with it
    assert np.ptp(p[np.abs(p[:, 2]) < 9.0, 2]) > 17.5  # all the way across


def test_an_untagged_crossing_has_boards_only_on_a_narrow_road():
    rail = mark(1, "rail", [(0.0, -80.0), (0.0, 80.0)])
    wide = plan([rail, mark(5, "level_crossing", (0.0, 0.0))])
    narrow = plan_landmarks(
        Landmarks([rail, mark(5, "level_crossing", (0.0, 0.0))]), PROJ, ground=flat, road_y=flat,
        paved=shapely.box(-200, -3, 200, 3), walks=shapely.Polygon(), centres=CENTRES,
    )  # fmt: skip
    assert narrow.count["crossing_mast"] == wide.count["crossing_mast"] == 2
    assert len(points(narrow)) < len(points(wide))


def test_a_railway_bridge_clears_the_road():
    def ground(xz):  # the road in a cut, 5 m deep
        return np.where(np.abs(xz[:, 1]) < 12.0, 0.0, 5.0)

    ways = [mark(1, "rail", [(0, -150), (0, -14)], {}, (1, 2)),
            mark(2, "rail", [(0, -14), (0, 14)], {"bridge": "yes"}, (2, 3)),
            mark(3, "rail", [(0, 14), (0, 150)], {}, (3, 4))]  # fmt: skip
    b = plan(ways, ground=ground)
    check_fronts(b)
    assert b.count["rail_bridge"] == 1 and not b.count["level_crossing"]
    p = points(b)
    over = shapely.contains_xy(ROAD, p[:, 0], p[:, 2])
    assert over.any() and p[over, 1].min() > CLEAR_M - 0.6


def test_a_track_under_a_road_bridge_keeps_to_the_ground():
    t = lay_track(np.array([[0.0, -100.0], [0.0, 100.0]]), np.array([False]), flat,
                  lambda xz: np.full(len(xz), 7.0), ROAD, None)  # fmt: skip
    assert not t.road.any() and t.y.max() < 0.6


def test_ways_join_at_the_straightest_end():
    a = (np.array([[0.0, 0.0], [10.0, 0.0]]), False, (1, 2))
    b = (np.array([[20.0, 0.0], [10.0, 0.0]]), True, (3, 2))
    c = (np.array([[10.0, 0.0], [19.0, 4.0]]), False, (2, 4))
    got = join_ways([a, b, c])
    assert sorted(len(p) for p, _ in got) == [2, 3]
    long = max(got, key=lambda g: len(g[0]))
    assert sorted(long[1].tolist()) == [False, True]


@pytest.mark.parametrize("kind, tags, high", [
    ("water_tower", {"height": "40"}, 40), ("silo", {"height": "20 m"}, 20),
    ("tank", {"height": "9"}, 9), ("chimney", {"height": "50"}, 50),
    ("mast", {"height": "60"}, 62), ("mast", {"height": "100 ft"}, 33),
])  # fmt: skip
def test_tall_things_have_their_mapped_height(kind, tags, high):
    b = plan([mark(9, kind, (60.0, 80.0), tags)])
    check_fronts(b)
    assert b.count[kind] == 1
    assert points(b)[:, 1].max() == pytest.approx(high, abs=high * 0.1)


def test_a_silo_measured_by_the_lidar_and_not_twice():
    ring = square(50.0, 40.0, 3.0)
    m = mark(9, "silo", ring)
    b = plan([m], canopy=lambda xz: np.full(len(xz), 23.0))
    assert points(b)[:, 1].max() == pytest.approx(23.0, abs=0.5)

    class House:
        def __init__(self, ring):
            self.ring = np.array(ring[:-1])

    other = House(square(90.0, 40.0, 5.0))
    assert without_own([House(ring), other], Landmarks([m]), PROJ) == [other]
    assert plan([mark(9, "silo", square(0.0, 0.0, 3.0))]).count["silo"] == 0  # on the road


def test_a_turbine_and_a_hydro_line():
    line = mark(4, "power_line", [(-150, 60), (0, 60), (150, 60)], {"voltage": "230000"}, (1, 2, 3))
    b = plan([mark(9, "turbine", (0.0, 300.0)), line], {1: "tower", 2: "tower", 3: "tower"})
    check_fronts(b)
    assert b.count["turbine"] == 1 and b.count["hydro_tower"] == 3
    assert points(b)[:, 1].max() > 110
    wires = points(b, lod=900.0)
    assert 5.0 < wires[:, 1].min() and wires[:, 2].min() > 50
    assert not b.keep_clear.is_empty


def test_the_street_layer_leaves_the_big_lines():
    from driftmaps.geo.street_features import OsmLine, OsmNode, StreetFeatures

    ll = np.array([[-80.0, 45.0], [-80.0, 45.001]])
    feats = StreetFeatures((OsmNode(1, -80.0, 45.0, {"power": "pole"}),
                            OsmNode(8, -80.0, 45.0, {"power": "pole"})),
                           (OsmLine(4, ll, {"power": "line"}),
                            OsmLine(5, ll, {"power": "minor_line"})))  # fmt: skip
    marks = Landmarks([mark(4, "power_line", [(0, 60), (90, 60)], {}, (1, 2))])
    rest = street_rest(feats, marks)
    assert [n.id for n in rest.nodes] == [8] and [ln.id for ln in rest.power_lines] == [5]
    assert street_rest(feats, None) is feats


def test_a_steeple_only_where_the_lidar_shows_one():
    church = mark(6, "church", square(50.0, 40.0, 9.0), {"building": "church"})

    def spire(xz):
        d = np.hypot(xz[:, 0] - 44.0, xz[:, 1] - 40.0)
        return np.where(d < 2.2, 26.0 - 4 * d, 8.0)

    b = plan([church], canopy=spire)
    check_fronts(b)
    assert b.count["steeple"] == 1
    assert points(b)[:, 1].max() == pytest.approx(27.0, abs=2.5)
    assert plan([church], canopy=lambda xz: np.full(len(xz), 8.0)).count["steeple"] == 0
    assert plan([church]).count["steeple"] == 0


def test_grave_stones_stand_where_the_photo_is_not_plain_lawn():
    yard = mark(6, "cemetery", square(60.0, 50.0, 30.0))
    assert plan([yard]).count["grave"] > 100

    def photo(xz):  # stones east of x = 60 only
        speck = (np.floor(xz[:, 0]).astype(int) % 3 == 0) & (xz[:, 0] > 60)
        return np.where(speck[:, None], 200.0, 90.0) * np.ones((1, 4))

    b = plan([yard], photo=photo)
    p = points(b)
    assert len(p) and p[:, 0].min() > 55 and not shapely.contains_xy(ROAD, p[:, 0], p[:, 2]).any()


def test_a_school_flies_a_flag_beside_its_drive():
    school = mark(6, "public", square(60.0, 60.0, 40.0), {"amenity": "school"})
    house = shapely.box(40, 50, 80, 80)
    b = plan([school], buildings=[house], lots=[shapely.box(50, 20, 60, 50)])
    assert b.count["flag"] == 1
    p = points(b, "bright")
    assert not shapely.contains_xy(shapely.box(40, 50, 80, 80), p[:, 0], p[:, 2]).any()


def test_kit_shapes_face_outwards_and_textures_encode():
    kit = Kit()
    kit.tube(v3((0, 0), 0), v3((0, 0), 3), 0.5, 0.2, "white")
    kit.turned((0, 0), 0.0, [(1, 0), (1, 2), (0, 3)], "white")
    for m in kit.meshes():
        p = m.mesh.positions[m.mesh.indices.reshape(-1, 3)]
        n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        c = p.mean(axis=1) - (0, 1.0, 0)
        big = np.linalg.norm(n, axis=1) > 1e-7
        assert ((n * c).sum(axis=1)[big] > 0).all()
    for stem in (ATLAS, TRACK, LATTICE):
        assert len(landmark_texture(f"{stem}.dds").data) > 1000


def test_park_items_a_substation_and_a_platform():
    kinds = ["bench", "bin", "bike_rack", "picnic_table", "bollard", "statue", "stele"]
    items = [mark(100 + k, kind, (10.0 * k, 9.0)) for k, kind in enumerate(kinds)]
    items += [mark(200, "golf_pin", square(30, 40, 6)), mark(201, "floodlight", (0.0, 40.0)),
              mark(202, "substation", square(-80, 45, 25)),
              mark(203, "bench", (50.0, 0.0)),  # mapped on the road: left out
              mark(204, "rail", [(120.0, 20.0), (120.0, 160.0)]),
              mark(205, "platform", [(123, 40), (127, 40), (127, 110), (123, 110), (123, 40)],
                   {"railway": "platform"})]  # fmt: skip
    b = plan(items)
    check_fronts(b)
    for kind in (*kinds, "golf_pin", "floodlight", "substation", "platform"):
        assert b.count[kind] == 1, kind
    p = points(b)
    assert not shapely.contains_xy(ROAD, p[:, 0], p[:, 2]).any()


def test_small_things_from_the_map():
    assert kind_of({"amenity": "bench"}, "node") == "bench"
    assert kind_of({"historic": "memorial", "memorial": "plaque"}, "node") is None
    assert kind_of({"tourism": "artwork", "artwork_type": "mural"}, "node") is None
    assert kind_of({"golf": "green"}, "way") == "golf_pin"
    assert kind_of({"man_made": "mast", "tower:type": "lighting"}, "node") == "floodlight"


def test_a_church_is_not_as_tall_as_its_steeple():
    from driftmaps.geo.buildings import Footprint
    from driftmaps.geometry.buildings import BuildingOptions, _heights

    ring = np.array([[-80.0, 45.0], [-80.0, 45.0003], [-79.9998, 45.0003], [-80.0, 45.0]])

    def top(tags):
        fp = Footprint("osm:w1", "osm", ring, tags, peak_m=24.0)
        got = _heights(fp, "commercial", 800.0, 120.0, 10.0, 1.5, (8.0, 12.0), 0.0,
                       BuildingOptions(), "s", True)  # fmt: skip
        return got[1] + got[2]

    assert top({"building": "church"}) < 13.0 < 20.0 < top({"building": "yes", "office": "yes"})


def test_track_lies_above_a_bump_between_its_stations():
    from driftmaps.geometry.railway import lay_track

    xz = np.stack([np.linspace(0.0, 100.0, 11), np.zeros(11)], 1)

    def ground(p):
        return 0.8 * np.exp(-(((p[:, 0] - 52.5) / 1.5) ** 2))

    t = lay_track(xz, np.zeros(10, bool), ground, ground, shapely.Polygon(), None)
    at = np.linspace(45.0, 60.0, 61)
    assert (np.interp(at, t.s, t.y) > ground(np.stack([at, 0 * at], 1))).all()


def test_a_track_crosses_curb_grass_and_sidewalk_in_one_go():
    xz = np.stack([np.linspace(-50.0, 50.0, 11), np.zeros(11)], 1)
    road, walk = shapely.box(-4, -50, 4, 50), shapely.box(5.5, -50, 7, 50)

    def ground(p):
        return np.where(np.abs(p[:, 0]) > 4.0, 0.15, 0.0)

    t = lay_track(xz, np.zeros(10, bool), ground, lambda p: np.zeros(len(p)),
                  shapely.union(road, walk), None, road)  # fmt: skip
    on = (t.xz[:, 0] > -3.9) & (t.xz[:, 0] < 6.9)
    assert t.road[on].all() and not t.road[t.xz[:, 0] > 7.1].any()
    assert (t.y[on] >= ground(t.xz[on]) - 1e-9).all()
