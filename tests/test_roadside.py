"""The strip beside the road (`geometry.roadside*`, `geometry.fence_lidar`, `geo.roadside_osm`,
`ac.roadside_textures`), all on made-up data: a straight road along x, 8 m wide."""

from __future__ import annotations

import json
import types
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.ac import roadside_textures as art
from driftmaps.ac.scene import Scene
from driftmaps.geo import roadside_osm as osm_mod
from driftmaps.geo.overpass import OverpassError
from driftmaps.geometry import roadside as rs
from driftmaps.geometry.fence_lidar import find_fences
from driftmaps.geometry.primitives import MeshData
from driftmaps.geometry.roadside_fences import (
    EdgeDistance,
    Fence,
    FenceSite,
    _off_fronts,
    finish_yards,
    front_yards,
    osm_kind,
    plan_fences,
    rule_fences,
    undrawn_outlines,
    whiteness,
)
from driftmaps.geometry.roadside_items import small_items
from driftmaps.geometry.roadside_plan import low_points, roadside_summary, span_lines
from driftmaps.geometry.street_items import BOX_GREEN, BOX_GREY, HYDRANT

ROAD = shapely.box(-100.0, -4.0, 100.0, 4.0)
ROAD_XZ = np.stack([np.arange(-100.0, 101.0, 2.0), np.zeros(101)], axis=1)


def flat(p):
    return np.zeros(len(np.asarray(p).reshape(-1, 2)))


def site(town=True, **kw) -> FenceSite:
    n = len(ROAD_XZ)
    base = {
        "hard": ROAD, "road_xz": ROAD_XZ, "road_dir": np.tile([1.0, 0.0], (n, 1)),
        "road_main": np.ones(n, bool), "town": lambda p: np.full(len(p), town),
    }  # fmt: skip
    return FenceSite(**{**base, **kw})


def board_points(x0, x1, z, top=1.8, per_m=4.0, seed=0):
    """Returns from the boards of a fence along x."""
    rng = np.random.default_rng(seed)
    n = int((x1 - x0) * per_m)
    xz = np.stack([rng.uniform(x0, x1, n), rng.normal(z, 0.05, n)], axis=1)
    return xz, np.where(rng.uniform(size=n) < 0.7, top + rng.normal(0, 0.03, n),
                        rng.uniform(0.6, top, n))  # fmt: skip


# -- lidar ---------------------------------------------------------------------------------------


def test_a_straight_row_of_points_is_a_fence_and_a_bush_is_not():
    xz, h = board_points(0, 40, 7.0)
    rng = np.random.default_rng(1)
    bush = np.stack([rng.normal(-40, 0.9, 300), rng.normal(20, 0.9, 300)], axis=1)
    lines = find_fences(np.concatenate([xz, bush]), np.concatenate([h, rng.uniform(0.5, 2.5, 300)]))
    assert len(lines) == 1
    f = lines[0]
    assert f.length == pytest.approx(40.0, abs=2.0)
    assert f.top == pytest.approx(1.8, abs=0.1)
    assert np.abs(f.xz[:, 1] - 7.0).max() < 0.15


def test_low_points_reads_the_loose_lidar_points_near_the_road():
    xz = np.array([[0.0, 6.0], [0.0, 6.0], [0.0, 90.0]])
    scene = types.SimpleNamespace(
        loose=[(xz, np.array([101.8, 100.02, 101.0]))], ground_at=lambda p: np.full(len(p), 100.0)
    )
    got, h = low_points(types.SimpleNamespace(scene=scene), ROAD_XZ)
    assert got.tolist() == [[0.0, 6.0]] and h == pytest.approx([1.8])
    assert low_points(None, ROAD_XZ) is None


# -- fences --------------------------------------------------------------------------------------


def test_a_measured_fence_is_cut_at_driveways_and_sign_views():
    drive = shapely.box(-2.0, 4.0, 2.0, 30.0)
    view = shapely.LineString([(20.0, 3.0), (30.0, 9.0)])  # crosses the fence near x = 27
    fences, metres = plan_fences(site(drives=drive, views=view), board_points(-40, 40, 7.0))
    assert {f.kind for f in fences} == {"wood"} and metres["lidar"] > 60
    lines = shapely.union_all([shapely.LineString(f.xz) for f in fences])
    assert lines.distance(drive) >= 0.3
    assert lines.distance(view) >= 0.5
    assert lines.distance(ROAD) > 2.0


def test_country_fences_wire_board_guide_rail_and_brush():
    low = board_points(-40, 40, 12.0, top=1.25, per_m=2.0)

    def white_line(p):
        v = np.where(np.abs(p[:, 1] - 12.0) < 0.15, 200.0, 90.0)
        return np.stack([v] * 4, axis=1)

    assert {f.kind for f in plan_fences(site(town=False), low)[0]} == {"wire"}
    assert {f.kind for f in plan_fences(site(town=False, photo=white_line), low)[0]} == {"board"}
    assert plan_fences(site(town=False), board_points(-40, 40, 5.0, 1.05, 2.0))[0] == []
    # A tall line far from any house is a row of brush.
    assert plan_fences(site(town=False), board_points(-40, 40, 12.0, 2.2))[0] == []


def test_a_row_of_cars_on_the_driveways_is_no_fence():
    row = board_points(0, 14, 9.0, top=1.6)
    paved = lambda p: np.tile([100.0, 100.0, 100.0, 101.0], (len(p), 1))  # noqa: E731
    lawn = lambda p: np.tile([80.0, 90.0, 60.0, 130.0], (len(p), 1))  # noqa: E731
    house = shapely.box(-5.0, 12.0, 20.0, 22.0)
    assert plan_fences(site(solid=house, photo=paved), row)[0] == []
    assert plan_fences(site(solid=house, photo=lawn), row)[0]


def test_a_short_tall_line_alone_must_run_from_a_house():
    beside = shapely.box(-14.0, 5.0, -1.0, 22.0)  # the line starts at its side wall
    assert {f.kind for f in plan_fences(site(solid=beside), board_points(0, 8, 7.0))[0]} == {"wood"}
    assert plan_fences(site(), board_points(0, 12, 7.0))[0] == []  # brush, a sign
    garage = shapely.box(-2.0, 9.0, 10.0, 22.0)  # two cars side by side before it
    assert plan_fences(site(solid=garage), board_points(1, 8, 7.0))[0] == []


def test_whiteness_needs_a_line_brighter_than_both_sides():
    line = np.array([[0.0, 0.0], [20.0, 0.0]])

    def edge_of_field(p):
        return np.stack([np.where(p[:, 1] > 0, 180.0, 60.0)] * 4, axis=1)

    assert whiteness(line, edge_of_field) < 5.0
    assert whiteness(line, lambda p: np.full((len(p), 4), np.nan)) == 0.0


def test_osm_fences_fill_what_the_cloud_does_not_show():
    line = np.array([[-30.0, 9.0], [30.0, 9.0]])
    fences, metres = plan_fences(site(), None, [(line, {"barrier": "fence",
                                                        "fence_type": "chain_link"})])  # fmt: skip
    assert [f.kind for f in fences] == ["link"] and metres["osm"] == 60
    # Where the cloud shows the same fence it is drawn once, of the mapped kind.
    tags = {"barrier": "fence", "fence_type": "chain_link"}
    fences, metres = plan_fences(site(), board_points(-30, 30, 9.2), [(line, tags)])
    assert {f.kind for f in fences} == {"link"} and "osm" not in metres
    assert osm_kind({"barrier": "wall"}) == "concrete"
    assert osm_kind({"barrier": "fence"}) is None


def _house(front):
    ring = np.array([[-6.0, 14.0], [6.0, 14.0], [6.0, 24.0], [-6.0, 24.0]])
    return types.SimpleNamespace(ring=ring, front_normal=np.array(front), category="house",
                                 town=True, polygon=shapely.Polygon(ring))  # fmt: skip


def test_the_rule_fences_only_backs_and_only_where_nothing_was_seen():
    street = np.stack([np.arange(-100.0, 101.0, 2.0), np.full(101, 33.0)], axis=1)
    roads = np.concatenate([ROAD_XZ, street])
    kw = {
        "road_xz": roads, "road_dir": np.tile([1.0, 0.0], (len(roads), 1)),
        "road_main": np.arange(len(roads)) < len(ROAD_XZ),
    }  # fmt: skip
    unseen = lambda p: np.zeros(len(p), bool)  # noqa: E731
    back = rule_fences(site(houses=[_house([0.0, 1.0])], **kw), unseen)
    assert len(back) == 1 and back[0].kind == "wood"
    assert 4.0 < back[0].xz[:, 1].min() < 6.0
    assert rule_fences(site(houses=[_house([0.0, -1.0])], **kw), unseen) == []
    assert rule_fences(site(houses=[_house([0.0, 1.0])], **kw), lambda p: ~unseen(p)) == []


def test_edge_distance():
    d = EdgeDistance(ROAD)(np.array([[0.0, 0.0], [0.0, 10.0], [0.0, 60.0]]), 30.0)
    assert d[0] == 0.0 and d[1] == pytest.approx(6.0, abs=0.1) and np.isinf(d[2])


# -- meshes --------------------------------------------------------------------------------------


def _face_normals(m: MeshData) -> np.ndarray:
    p = m.positions[m.triangles]
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])


@pytest.mark.parametrize("kind", ["wood", "brick", "iron"])
def test_fence_meshes_face_both_ways_and_only_the_corridor_is_solid(kind):
    fence = Fence(np.array([[0.0, 6.0], [20.0, 6.0]]), kind, 1.8, "lidar")
    seen, hidden = rs.fence_meshes([fence], flat, shapely.box(-5.0, -8.0, 10.0, 8.0))
    (name, mesh), = seen  # fmt: skip
    assert name == "fences_000" and mesh.positions[:, 1].max() == pytest.approx(1.8, abs=0.01)
    assert ((_face_normals(mesh) * mesh.normals[mesh.triangles[:, 0]]).sum(axis=1) > 0).all()
    assert set(np.sign(_face_normals(mesh)[:, 2]).astype(int)) >= {-1, 1}
    (name, wall), = hidden  # fmt: skip
    assert name.startswith("1WALL_fence_") and wall.positions[:, 0].max() < 13.0


def test_hedges_become_cards():
    hedge = Fence(np.array([[0.0, 6.0], [20.0, 6.0]]), "hedge", 1.6, "lidar")
    assert rs.fence_meshes([hedge], flat)[0] == []
    assert len(rs.hedge_cards([hedge])) > 5


def rough(**kw) -> rs.Rough:
    base = {"hard": ROAD, "road_xz": ROAD_XZ, "road_urban": np.zeros(len(ROAD_XZ), bool),
            "keep_off": None}  # fmt: skip
    return rs.Rough(**{**base, **kw})


def test_long_grass_stands_beside_country_roads_only():
    cards, zone, stats = rs.rough_cards(rough(), "seed")
    assert stats["cards"] == len(cards) > 100 and len(zone)
    for s in (-1.0, 1.0):  # no blade over the road
        q = cards.xz + s * cards.half
        assert not shapely.contains_xy(ROAD.buffer(-0.3), q[:, 0], q[:, 1]).any()
    assert (np.abs(cards.xz[:, 1]) < 4.0 + rs.COUNTRY_M + 0.1).all()
    again = rs.rough_cards(rough(), "seed")[0]
    assert np.array_equal(again.xz, cards.xz)
    curbed = rough(road_urban=np.ones(len(ROAD_XZ), bool))
    assert not len(rs.rough_cards(curbed, "seed")[0])


def test_lawns_gravel_and_driveways_stay_clear():
    def photo(rgbn):
        return lambda p: np.tile(np.array(rgbn, float), (len(p), 1))

    lawn = rough(
        photo=photo([60, 90, 50, 180]), houses=np.array([[x, 20.0] for x in range(-100, 101, 20)])
    )
    assert not len(rs.rough_cards(lawn, "s")[0])
    assert not len(rs.rough_cards(rough(photo=photo([135, 130, 115, 150])), "s")[0])
    drive = shapely.box(-20.0, -30.0, 20.0, 30.0)
    cards = rs.rough_cards(rough(keep_off=drive), "s")[0]
    assert len(cards) and not shapely.contains_xy(drive, *cards.xz.T).any()


def test_grass_near_a_corner_is_short():
    cards = rs.rough_cards(rough(junctions=np.array([[0.0, 0.0]])), "s")[0]
    near = np.hypot(*cards.xz.T) < 27.0
    assert near.any() and cards.height[near].max() <= 0.35 < cards.height[~near].max()


def test_mats_lie_on_the_terrain_and_cards_follow_it():
    pts = np.array([[0.0, 5.0], [3.0, 5.0], [0.0, 8.0], [40.0, 5.0], [43.0, 5.0], [40.0, 8.0]])
    tri = np.array([[0, 2, 1], [3, 5, 4]])
    mats = rs.grass_mats(pts, np.full(6, 2.0), np.tile([0.0, 1.0, 0.0], (6, 1)), tri,
                         np.array([[1.0, 6.0]]))  # fmt: skip
    assert len(mats) == 1 and len(mats[0].triangles) == 1
    assert mats[0].positions[:, 1] == pytest.approx(2.0 + rs.MAT_LIFT_M)
    cards = rs.rough_cards(rough(), "s")[0]
    mesh = rs.card_meshes(cards, lambda p: 0.1 * np.asarray(p)[:, 0])
    assert sum(len(m.triangles) for m in mesh) == 4 * len(cards)


def test_matted_grass_runs_out_under_the_ground_but_not_at_the_pavement():
    x, z = np.meshgrid(np.arange(6.0), np.arange(8.0))
    pts = np.stack([x.ravel(), z.ravel()], axis=1)
    a = np.array([r * 6 + c for r in range(7) for c in range(5)])
    tri = np.concatenate([np.stack([a, a + 6, a + 1], 1), np.stack([a + 1, a + 6, a + 7], 1)])
    zone = np.stack([np.arange(0.0, 5.1, 0.5), np.full(11, 0.5)], axis=1)
    up = np.tile([0.0, 1.0, 0.0], (len(pts), 1))
    mat = rs.grass_mats(pts, np.zeros(len(pts)), up, tri, zone)[0].positions
    assert (mat[mat[:, 2] == 0.0, 1] > 0.0).all()  # the ground ends here: the pavement
    assert (mat[mat[:, 2] == mat[:, 2].max(), 1] < 0.0).all()


def test_undergrowth_only_where_the_cloud_shows_leaves():
    edge = np.stack([np.arange(0.0, 100.0, 5.0), np.full(20, 15.0)], axis=1)
    out = np.tile([0.0, -1.0], (20, 1))
    anywhere = lambda p: np.ones(len(p), bool)  # noqa: E731
    assert len(rs.brush_cards(None, edge, out, anywhere, "s")) == 20
    rng = np.random.default_rng(0)
    leaves = np.stack([rng.uniform(0, 30, 800), rng.uniform(11, 16, 800)], axis=1)
    some = rs.brush_cards((leaves, np.ones(800)), edge, out, anywhere, "s")
    assert 0 < len(some) < 12 and some.xz[:, 0].max() < 36.0


def test_the_horizon_follows_the_land_cover():
    far = rs.horizon_cards(ROAD_XZ, lambda p: np.where(p[:, 1] > 0, 1, 15), flat, "s")
    assert len(far) and (far.xz[:, 1] > 0.0).all()
    assert shapely.distance(shapely.LineString(ROAD_XZ), shapely.points(far.xz)).min() > 399.0
    assert rs.horizon_cards(ROAD_XZ, lambda p: np.full(len(p), 15), flat, "s") is None


def test_add_roadside_makes_its_materials_once():
    scene = Scene("t", lambda name: None)
    fence = Fence(np.array([[0.0, 6.0], [20.0, 6.0]]), "wood", 1.8, "lidar")
    names = []
    plan = rs.RoadsidePlan([fence], [rs.rough_cards(rough(), "s")[0]], ground=flat)
    got = rs.add_roadside(scene, plan, 0, lambda mesh, name, *a, **k: names.append(name))
    assert got["triangles"] > 400 and "fences_000" in names and "verge_000" in names
    assert [m.name for m in scene.materials] == ["dm_fences", "dm_verge"]
    assert all(m.alpha_tested for m in scene.materials)
    assert rs.add_roadside(scene, rs.RoadsidePlan(), 0, None) == {}


# -- textures ------------------------------------------------------------------------------------


def test_the_atlas_bands_are_apart_and_filled():
    a = np.asarray(art.roadside_atlas())[..., 3] > 127
    last = 0
    for b in art.BANDS.values():
        assert b.y0 >= last
        last = b.y1
        share = a[b.y0 : b.y1].mean()
        assert share > (0.95 if b.name in ("wood", "wood_grey", "brick", "concrete") else 0.04)
    assert last <= art.SIZE[1]
    assert 0.7 < (np.asarray(art.mat_image())[..., 3] > 127).mean() < 0.97


# -- OSM -----------------------------------------------------------------------------------------


def _answer():
    ring = [{"lon": x, "lat": y} for x, y in ((0, 0), (0.01, 0), (0.01, 0.01), (0, 0.01), (0, 0))]
    return {"elements": [
        {"type": "way", "id": 1, "tags": {"barrier": "fence"}, "geometry": ring[:2]},
        {"type": "way", "id": 2, "tags": {"landuse": "farmland"}, "geometry": ring},
        {"type": "node", "id": 3, "lon": 0.001, "lat": 0.002,
         "tags": {"man_made": "street_cabinet"}},
    ]}  # fmt: skip


def test_roadside_osm_is_parsed_cached_and_soft(tmp_path, monkeypatch):
    calls = []

    def post(query, mirrors, **kw):
        calls.append(query)
        return json.dumps(_answer()).encode()

    route = np.array([[0.005, 0.005]])
    with pytest.raises(OverpassError):
        osm_mod.fetch_roadside_osm(route, cache_dir=tmp_path, offline=True)
    monkeypatch.setattr(osm_mod, "post_query", post)
    got = osm_mod.fetch_roadside_osm(route, cache_dir=tmp_path)
    assert len(got.lines) == 1 and got.land[0][1] == "farm" and len(got.nodes) == 1
    n = len(calls)
    assert len(osm_mod.fetch_roadside_osm(route, cache_dir=tmp_path, offline=True).land) == 1
    assert len(calls) == n
    assert osm_mod.land_kind({"leisure": "park"}) == "mown"
    assert osm_mod.land_kind({"highway": "service"}) is None


# -- small items ---------------------------------------------------------------------------------


class _Plane:
    def to_enu(self, lon, lat):
        return np.asarray(lon, float), np.asarray(lat, float)


def test_boxes_and_hydrants_stand_beside_the_pavement():
    def seen(value, x, z, k):
        return types.SimpleNamespace(value=value, lon=x, lat=-z, id=k)

    items = small_items(
        _Plane(), flat, ROAD,
        features=[seen("object--junction-box", 0.0, 3.0, 1),
                  seen("object--junction-box", 60.0, 9.0, 2),
                  seen("object--junction-box", 0.0, 80.0, 3),
                  seen("object--fire-hydrant", 30.0, 7.0, 4),
                  seen("object--bench", 10.0, 7.0, 5)],
        signals=np.array([[5.0, 0.0]]), blocked=shapely.box(55.0, 7.0, 65.0, 10.0),
    )  # fmt: skip
    assert [i.kind for i in items] == [BOX_GREY, BOX_GREEN, HYDRANT]
    for i in items:
        assert ROAD.distance(shapely.Point(i.position[0], i.position[2])) >= 0.95
        assert i.facing[1] == pytest.approx(-1.0, abs=1e-6)  # towards the road
    route = np.array([[30.0, 0.0]])  # there the furniture step has the hydrant already
    assert not small_items(_Plane(), flat, ROAD, centre_xz=route,
                           features=[seen("object--fire-hydrant", 30, 7, 4)])  # fmt: skip


def test_span_lines_and_summary():
    model = types.SimpleNamespace(
        centre=np.insert(ROAD_XZ, 1, 0.0, axis=1), s=ROAD_XZ[:, 0] + 100.0, outer=np.full(101, 5.0)
    )
    span = types.SimpleNamespace(s0=20.0, s1=60.0, side="right", offset_m=None)
    line, = span_lines(model, [span])  # fmt: skip
    assert line[:, 1] == pytest.approx(5.0)  # driving east (+x), right is south (+z)
    assert "12 m of fence by lidar" in roadside_summary({"fence_m": {"lidar": 12, "wood": 12}})


def _yards():
    """Three houses in a row (10 m wide, 3 m apart), the fences between their yards behind."""
    houses = [shapely.box(x, 0.0, x + 10.0, 12.0) for x in (0.0, 13.0, 26.0)]
    lines = [[(11.5, 8.0), (11.5, 24.0)], [(24.5, 10.0), (24.5, 23.4)]]
    return houses, [Fence(np.array(q, float), "wood", 1.8, "lidar") for q in lines]


def test_yards_are_closed_by_a_back_fence_and_gates():
    houses, fences = _yards()
    out = finish_yards(fences, shapely.Polygon(), site(solid=shapely.union_all(houses)))
    walls = shapely.union_all(houses)
    lines = [shapely.LineString(f.xz) for f in out]
    for i, line in enumerate(lines):
        others = shapely.union_all([*(q for j, q in enumerate(lines) if j != i), walls])
        for p in (line.coords[0], line.coords[-1]):
            assert others.distance(shapely.Point(p)) < 0.36
        assert line.intersection(walls.buffer(-0.2)).length == 0.0
    back = [q for q in lines if min(q.coords[0][1], q.coords[-1][1]) > 23.0]
    assert len(back) == 1 and back[0].length == pytest.approx(13.0, abs=0.1)
    assert sum(q.length < 2.0 for q in lines) == 4  # a gate on both sides of each fence


def test_no_yard_fence_across_a_driveway_and_no_lonely_piece():
    houses, fences = _yards()
    fences.append(Fence(np.array([(80.0, 5.0), (89.0, 5.0)]), "wood", 1.8, "lidar"))
    drive = shapely.box(16.0, 12.0, 20.0, 60.0)
    out = finish_yards(fences, drive, site(solid=shapely.union_all(houses)))
    assert all(not shapely.LineString(f.xz).intersects(drive) for f in out)
    assert all(f.xz[:, 0].max() < 40.0 for f in out)


def test_no_fence_in_a_front_yard():
    """Before a house, where its paved driveway is, a measured line is a rail or shrubs; the fence
    beside the house stays, and so does the one along the side yard of a corner house, where
    the photo shows lawn under the guessed driveway."""
    def home(x0, x1, z0=12.0, z1=22.0):
        ring = np.array([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])
        return SimpleNamespace(category="house", town=True, ring=ring)

    def drive(x):
        return SimpleNamespace(path=np.array([(x, 4.0), (x, 12.0)]), source="inferred",
                               normal=np.array([0.0, 1.0]), mouth=np.array([x, 4.0]))  # fmt: skip

    def photo(p):  # lawn from x = 40 on
        green = np.asarray(p)[:, 0] > 40.0
        return np.stack([np.full(len(p), 80.0)] * 3 + [np.where(green, 160.0, 82.0)], axis=1)

    homes, drives = [home(0.0, 10.0), home(50.0, 60.0)], [drive(8.0), drive(55.0)]
    fronts = front_yards(homes, drives, photo)
    assert fronts.bounds == pytest.approx((-1.0, 4.0, 11.0, 13.5))
    behind = [home(0.0, 10.0, 30.0, 40.0), home(0.0, 10.0)]
    far = drive(5.0)
    far.path = np.array([(5.0, 4.0), (5.0, 30.0)])
    assert front_yards(behind, [far], photo).is_empty  # another house stands before it
    lines = {"rail": [(1.0, 9.0), (9.0, 9.0)], "beside": [(10.5, 12.0), (10.5, 30.0)],
             "side yard": [(48.0, 9.0), (62.0, 9.0)]}  # fmt: skip
    kept = _off_fronts([Fence(np.array(q), "wood", 1.8, "lidar") for q in lines.values()], fronts)
    assert [f.xz[0].tolist() for f in kept] == [[10.5, 12.0], [48.0, 9.0]]
    mapped = Fence(np.array(lines["rail"]), "iron", 1.0, "osm")
    assert _off_fronts([mapped], fronts) == [mapped]


def test_a_fence_goes_on_to_the_wall_ahead():
    wall = shapely.box(0.0, 0.0, 10.0, 10.0)
    f = Fence(np.array([(5.0, 14.0), (5.0, 30.0)]), "iron", 1.4, "lidar")
    out = finish_yards([f], shapely.Polygon(), site(solid=wall))
    assert out[0].xz[0] == pytest.approx([5.0, 10.0], abs=0.01) and len(out) == 1


# -- fences finished by what the cloud still shows -------------------------------------------------


def few_points(p, q, n, top=1.8):
    """`n` returns from the top of a fence from `p` to `q`: too few to be found on their own."""
    t = (np.arange(n) + 0.5)[:, None] / n
    p, q = np.array(p, float), np.array(q, float)
    return p + t * (q - p), np.full(n, top)


def ends_joined(fences, walls=None, reach=0.4) -> int:
    """How many fence ends meet another fence or a wall."""
    lines = [shapely.LineString(f.xz) for f in fences]
    n = 0
    for i, f in enumerate(fences):
        rest = shapely.union_all([*lines[:i], *lines[i + 1 :], *([walls] if walls else [])])
        n += sum(rest.distance(shapely.Point(p)) < reach for p in f.xz[[0, -1]])
    return n


def test_a_fence_goes_on_where_the_cloud_has_a_few_points():
    f = Fence(np.array([(0.0, 20.0), (40.0, 20.0)]), "wood", 1.8, "lidar")
    low = few_points((40.0, 20.0), (62.0, 20.4), 24)
    other = Fence(np.array([(62.0, 10.0), (62.0, 45.0)]), "wood", 1.8, "lidar")
    out = finish_yards([f, other], shapely.Polygon(), site(), low)
    assert ends_joined(out) >= 1 and out[0].xz[:, 0].max() == pytest.approx(62.0, abs=0.3)
    # Nothing in the cloud, nothing drawn on; and never across a driveway.
    f.xz = np.array([(0.0, 20.0), (40.0, 20.0)])
    bare = finish_yards([f], shapely.Polygon(), site(), few_points((0.0, 50.0), (9.0, 50.0), 9))
    assert bare[0].xz[:, 0].max() == 40.0
    drive = shapely.box(50.0, 0.0, 54.0, 40.0)
    out = finish_yards([f], drive, site(), low)
    assert 45.0 < out[0].xz[:, 0].max() <= 50.0


def test_two_pieces_that_look_at_each_other_are_one_fence():
    def pieces(gap):
        ends = [((0.0, 20.0), (35.0, 20.0)), ((35.0 + gap, 20.5), (70.0 + gap, 20.5))]
        return [Fence(np.array(q), "wood", 1.8, "lidar") for q in ends]

    assert ends_joined(finish_yards(pieces(8.0), shapely.Polygon(), site())) == 2
    assert ends_joined(finish_yards(pieces(18.0), shapely.Polygon(), site())) == 0  # no sign of one
    seen = few_points((35.0, 20.0), (53.0, 20.5), 9)  # too thin to follow, enough to join
    assert ends_joined(finish_yards(pieces(18.0), shapely.Polygon(), site(), seen)) == 2


def test_a_fence_behind_shrubs_goes_round_the_corner_to_the_house():
    wall = shapely.box(-20.0, 0.0, -5.0, 12.0)
    f = Fence(np.array([(10.0, 0.0), (10.0, 14.0)]), "wood", 1.8, "lidar")
    rows = [few_points((10.0, 14.0), (10.0, 20.0), 3), few_points((10.0, 20.0), (-10.0, 20.0), 11)]
    low = tuple(np.concatenate(v) for v in zip(*rows, strict=True))
    back = Fence(np.array([(-10.0, 12.0), (-10.0, 28.0)]), "wood", 1.8, "lidar")
    out = finish_yards([f, back], shapely.Polygon(), site(solid=wall), low)
    corner = max(out, key=lambda g: g.length)
    assert corner.xz[:, 1].max() == pytest.approx(20.0, abs=1.1)
    assert corner.xz[-1] == pytest.approx([-10.0, corner.xz[-2][1]], abs=0.1)


def test_fences_do_not_run_through_each_other():
    long = Fence(np.array([(0.0, 20.0), (60.0, 20.0)]), "wood", 1.8, "lidar")
    flat = Fence(np.array([(10.0, 40.0), (37.0, 16.0)]), "wood", 1.8, "lidar")
    out = finish_yards([long, flat], shapely.Polygon(), site())
    assert len(out) == 2 and out[1].xz[:, 1].min() == pytest.approx(20.0, abs=0.01)
    yards = Fence(np.array([(30.0, 5.0), (30.0, 40.0)]), "wood", 1.8, "lidar")  # four yards
    long.xz = np.array([(0.0, 20.0), (60.0, 20.0)])
    assert finish_yards([long, yards], shapely.Polygon(), site())[1].length == 35.0


def test_lone_rows_of_shrubs_only_by_a_house_and_mapped_fences_always():
    row = Fence(np.array([(0.0, 20.0), (15.0, 20.0)]), "hedge", 1.6, "lidar")
    home = shapely.box(0.0, 25.0, 12.0, 35.0)
    assert finish_yards([row], shapely.Polygon(), site(solid=home)) == [row]
    assert finish_yards([row], shapely.Polygon(), site()) == []
    mapped = Fence(np.array([(0.0, 20.0), (15.0, 20.0)]), "iron", 1.2, "osm")
    assert finish_yards([mapped], shapely.Polygon(), site()) == [mapped]


def test_no_yard_fence_round_a_house_that_is_not_drawn():
    drawn, bare = shapely.box(-60.0, 12.0, -48.0, 22.0), shapely.box(20.0, 12.0, 32.0, 22.0)
    b = SimpleNamespace(polygon=drawn)
    undrawn = undrawn_outlines([drawn, bare, None], [b])
    assert undrawn.equals(bare)
    clouds = [board_points(-80, -38, 26.0), board_points(5, 47, 26.0, seed=1)]
    low = tuple(np.concatenate(v) for v in zip(*clouds, strict=True))
    both = shapely.union_all([drawn, bare])
    every = plan_fences(site(solid=both), low)[0]
    assert min(f.xz[:, 0].min() for f in every) < 0.0 < max(f.xz[:, 0].max() for f in every)
    out = plan_fences(site(solid=both, undrawn=undrawn), low)[0]
    assert out and all(f.xz[:, 0].max() < 0.0 for f in out)


def test_gravestones_are_no_fence():
    yard = (shapely.box(-60.0, 6.0, 60.0, 60.0), "graves")
    row = board_points(-20, 20, 30.0, top=1.1)
    assert plan_fences(site(land=[yard], town=False), row)[0] == []
    edge = board_points(-20, 20, 7.5, top=1.3)  # the cemetery's own fence
    assert plan_fences(site(land=[yard], town=False), edge)[0]


def test_the_front_of_a_row_of_units_is_known_by_its_driveways():
    ring = np.array([(0.0, 12.0), (30.0, 12.0), (30.0, 22.0), (0.0, 22.0)])
    row = SimpleNamespace(category="townhouse", town=True, ring=ring)
    drives = [SimpleNamespace(path=np.array([(x, 4.0), (x, 12.0)]), source="inferred",
                              normal=np.array([0.0, 1.0]), mouth=np.array([x, 4.0]))
              for x in (4.0, 14.0)]  # fmt: skip
    lawn = lambda p: np.tile([80.0, 90.0, 60.0, 160.0], (len(p), 1))  # noqa: E731
    assert front_yards([row], drives, lawn).bounds == pytest.approx((-1.0, 4.0, 31.0, 13.5))
    assert front_yards([row], drives[:1], lawn).is_empty


def test_a_short_fence_stays_where_others_end_at_it():
    short = Fence(np.array([(0.0, 20.0), (15.0, 20.0)]), "wood", 1.8, "lidar")
    assert finish_yards([short], shapely.Polygon(), site()) == []
    long = Fence(np.array([(7.0, 20.0), (7.0, 60.0)]), "wood", 1.8, "lidar")
    out = finish_yards([short, long], shapely.Polygon(), site())
    assert sorted(f.length for f in out) == pytest.approx([15.0, 40.0], abs=0.4)


def test_points_as_dense_beside_the_line_as_on_it_do_not_join_two_fences():
    ends = [((0.0, 20.0), (35.0, 20.0)), ((53.0, 20.5), (88.0, 20.5))]
    pieces = [Fence(np.array(q), "wood", 1.8, "lidar") for q in ends]
    rows = [few_points((35.0, 20.0 + dz), (53.0, 20.5 + dz), 9) for dz in (-0.9, -0.6, 0, 0.6, 0.9)]
    shrubs = tuple(np.concatenate(v) for v in zip(*rows, strict=True))
    out = finish_yards(pieces, shapely.Polygon(), site(), shrubs)
    assert ends_joined(out) == 0


def test_a_guessed_fence_does_not_stand_alone():
    def left(source, length, *others):
        f = Fence(np.array([[0.0, 60.0], [length, 60.0]]), "wood", 1.8, source)
        out = finish_yards([f, *others], shapely.Polygon(), site())
        return any(o.source == source for o in out)

    assert not left("rule", 34.0)
    assert left("lidar", 34.0) and left("rule", 45.0)  # it was seen; it runs along a field
    other = Fence(np.array([[34.0, 60.0], [34.0, 100.0]]), "wood", 1.8, "osm")
    assert left("rule", 34.0, other)
