"""Water (geo.water, geometry.water, geometry.shores): made-up lakes, rivers and creeks, no
network."""

from __future__ import annotations

import dataclasses
import gzip
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.ac.place_textures import _lake, _mouth, _water
from driftmaps.geo import water as gw
from driftmaps.geo.overpass import _cache_path, query_cache_key
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry import shores
from driftmaps.geometry.road import RoadModel, build_road_meshes
from driftmaps.geometry.terrain import TerrainExtra, TerrainOptions, build_terrain
from driftmaps.geometry.water import HORIZON_M, _falling, plan_water
from driftmaps.geometry.water_bridges import open_ground, water_decks

PROJ = LocalProjection(45.0, -80.0)
LAKE_Z = 120.0  # the shore runs along Z = 120, the lake south of it
RIVER_X = 200.0
CREEK_X = 60.0


def _ll(xz) -> list[dict]:
    xz = np.asarray(xz, float)
    lon, lat = PROJ.to_lonlat(xz[:, 0], -xz[:, 1])
    return [{"lat": float(a), "lon": float(o)} for a, o in zip(lat, lon, strict=True)]


def _box(x0, z0, x1, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0)]


def _way(wid, xz, **tags):
    return {"type": "way", "id": wid, "tags": tags, "geometry": _ll(xz)}


def _payload() -> dict:
    lake = {
        "type": "relation", "id": 1, "tags": {"type": "multipolygon", "natural": "water",
                                              "water": "lake"},
        "members": [
            {"type": "way", "role": "outer",
             "geometry": _ll([(-40e3, LAKE_Z), (40e3, LAKE_Z), (40e3, 40e3)])},
            {"type": "way", "role": "outer",
             "geometry": _ll([(40e3, 40e3), (-40e3, 40e3), (-40e3, LAKE_Z)])},
            {"type": "way", "role": "inner", "geometry": _ll(_box(-60, 300, -20, 340))},
        ],
    }  # fmt: skip
    return {"elements": [
        lake,
        _way(2, _box(RIVER_X - 10, -200, RIVER_X + 10, LAKE_Z), natural="water", water="river"),
        _way(3, [(RIVER_X, -200), (RIVER_X, 0), (RIVER_X, LAKE_Z)], waterway="river"),
        _way(4, [(CREEK_X, -150), (CREEK_X, 110)], waterway="stream"),
        _way(5, [(-120, -150), (-120, 110)], waterway="stream"),  # nothing there in the ground
        _way(6, [(-40, -150), (-40, 110)], waterway="stream", tunnel="culvert"),
        _way(7, _box(-300, 100, -200, 125), natural="beach"),
        _way(8, [(100, LAKE_Z + 1), (150, LAKE_Z + 1)], man_made="quay"),
        _way(9, _box(300, -90, 330, -60), natural="water", water="wastewater"),
    ]}  # fmt: skip


def _ground(xz: np.ndarray) -> np.ndarray:
    """Land 3 m above the lake (level 0), falling 1 % towards it; the river 2 m below the land
    beside it, a creek in a ditch 1 m deep; the lake's bottom unknown (noise around 0)."""
    x, z = np.asarray(xz, float).T
    y = 3.0 + 0.01 * (LAKE_Z - z)
    y = np.where(np.abs(x - RIVER_X) < 10, 0.01 * (LAKE_Z - z), y)
    y = np.where(np.abs(x - CREEK_X) < 3, y - 1.0, y)
    wet = 0.05 * np.sin(x / 7.0) * np.cos(z / 5.0)
    return np.where(z > LAKE_Z, wet, y)


ROUTE = np.stack([np.linspace(-300, 300, 121), np.zeros(121)], axis=1)


@pytest.fixture(scope="module")
def plan():
    return plan_water(gw.parse_water(_payload()), PROJ, _ground, ROUTE)


def test_kinds_of_water():
    osm = gw.parse_water(_payload())
    assert {a.id: a.kind for a in osm.areas} == {-1: "lake", 2: "river"}
    assert len(osm.areas[0].inners) == 1  # the island
    assert [p.id for p in osm.lines] == [3, 4, 5]  # not the one in a pipe
    assert sorted(p.id for p in osm.shores) == [7, 8]
    assert gw.water_kind({"natural": "water"}) == "pond"
    assert gw.water_kind({"natural": "water", "intermittent": "yes"}) is None
    assert gw.water_kind({"natural": "water", "water": "harbour"}) == "harbour"
    assert gw.water_kind({"landuse": "basin"}) == "pond"
    assert gw.water_kind({"landuse": "grass"}) is None


def test_fetch_offline_fails_soft_then_reads_the_cache(tmp_path):
    ll = np.array([[-80.0, 45.0], [-79.99, 45.0]])
    with pytest.raises(gw.WaterUnavailable):
        gw.fetch_water(ll, cache_dir=tmp_path, offline=True)
    got = {}

    def opener(req, timeout):
        got["query"] = req.data
        import json

        return json.dumps(_payload()).encode()

    osm = gw.fetch_water(ll, cache_dir=tmp_path, mirrors=["http://localhost/"], opener=opener)
    assert len(osm.areas) == 2 and b"riverbank" in got["query"]
    assert len(gw.fetch_water(ll, cache_dir=tmp_path, offline=True).areas) == 2
    query = gw.build_water_query([(45.0, -80.0)])
    assert query_cache_key(query) and _cache_path(tmp_path, "x").parent.is_dir()
    files = list((tmp_path / "overpass").glob("*.gz"))
    assert len(files) == 1 and gzip.decompress(files[0].read_bytes())


def test_levels_fall_down_the_river_and_meet_the_lake(plan):
    kinds = [b.kind for b in plan.bodies]
    assert kinds == ["lake", "river", "creek"]
    lake, river, creek = plan.bodies
    assert abs(lake.level) < 0.1
    at = np.stack([np.full(8, RIVER_X), np.linspace(-190, 118, 8)], axis=1)
    y = plan.level_at(at)
    assert np.all(np.diff(y) <= 1e-9) and y[0] > 1.5 and abs(y[-1] - lake.level) < 0.01
    dry = plan.level_at([[0.0, 0.0], [-120.0, 0.0], [-40.0, 320.0]])  # street, field, island
    assert np.isnan(dry).all()
    assert plan.level_at([[-40.0, 200.0]])[0] == lake.level
    # the creek runs in the bottom of its ditch
    c = plan.level_at([[CREEK_X, 0.0]])[0]
    assert _ground([[CREEK_X, 0.0]])[0] <= c < _ground([[CREEK_X + 8, 0.0]])[0]
    assert plan.skipped == {"no_open_creek": 1}


def test_a_creek_out_of_a_pond_falls_away_from_it():
    data = {"elements": [
        _way(1, _box(CREEK_X - 20, -190, CREEK_X + 20, -150), natural="water", water="pond"),
        _way(2, [(CREEK_X, -150), (CREEK_X, 60)], waterway="stream"),
    ]}  # fmt: skip
    p = plan_water(gw.parse_water(data), PROJ, _ground, ROUTE)
    pond = p.level_at([[CREEK_X, -170.0]])[0]
    foot = p.level_at([[CREEK_X, 50.0]])[0]
    assert foot == pytest.approx(_ground(np.array([[CREEK_X, 50.0]]))[0], abs=0.4)
    assert pond > foot + 1.0


def test_falling_never_rises():
    y = np.array([5.0, 4.0, 4.6, 3.0, 3.5, 1.0])
    out = _falling(y, np.ones(6))
    assert np.all(np.diff(out) <= 0) and abs(out.sum() - y.sum()) < 1e-9


def _terrain(plan, bridge_at=None):
    n = 601
    xz = np.stack([np.linspace(-300, 300, n), np.zeros(n)], axis=1)
    bridge = np.zeros(n, bool) if bridge_at is None else np.abs(xz[:, 0] - bridge_at) < 25
    m = RoadModel(s=np.linspace(0, 600, n), centre=np.stack([xz[:, 0], np.full(n, 4.2), xz[:, 1]],
                                                            axis=1),
                  half_width=3.5, shoulder=1.0, centre_line=True, bridge=bridge)  # fmt: skip
    rm = build_road_meshes(m)
    ground = shores.WaterGround(plan, shapely.LineString(xz))
    opts = TerrainOptions(rings=((15.0, 2.0), (60.0, 6.0), (400.0, 20.0)), near_m=60.0)
    t = build_terrain(m, rm.left_outer, rm.right_outer, lambda p, far: _ground(p), opts,
                      water=ground)  # fmt: skip
    return t, ground


def test_the_ground_dips_below_the_water_and_never_through_it(plan):
    t, ground = _terrain(plan, bridge_at=RIVER_X)
    gx, gz = np.meshgrid(np.arange(-290, 290, 3.1), np.arange(-180, 380, 3.1))
    xz = np.stack([gx.ravel(), gz.ravel()], axis=1)
    # ... and closely along the lake's shore, where one point of land is a peak in the water
    gx, gz = np.meshgrid(np.arange(-290, 180, 0.5), LAKE_Z + np.arange(0.8, 6.0, 0.5))
    xz = np.concatenate([xz, np.stack([gx.ravel(), gz.ravel()], axis=1),
                         [(RIVER_X, z) for z in np.arange(110.0, 119.8, 0.5)]])  # the mouth
    h, lev = t.height_at(xz), plan.level_at(xz)
    off_shore = shapely.distance(shapely.boundary(plan.polygon), shapely.points(xz))
    clear = np.abs(xz[:, 1]) > 20.0  # (a street on the ground keeps its bank)
    wet = np.isfinite(h) & np.isfinite(lev) & (off_shore > 0.7) & clear
    assert wet.sum() > 5000 and (h[wet] < lev[wet] - 0.04).all()
    deep = wet & (off_shore > 60)
    assert (h[deep] < lev[deep] - 3.0).all()
    land = np.isfinite(h) & np.isnan(lev) & (off_shore > 1.5) & (np.abs(xz[:, 1] - 90) < 30)
    assert land.sum() > 500 and h[land].min() > plan.bodies[0].level
    assert np.allclose(t.heights[t.is_edge], 4.2)  # the road's edge is untouched


def test_the_surface_reaches_the_horizon_and_passes_under_a_bridge(plan):
    for bridge_at, wet in ((RIVER_X, True), (None, False)):
        _, ground = _terrain(plan, bridge_at)
        sheets = shores.water_surface(ground, 32.0, 16.0)
        tris = np.concatenate([m.positions[m.indices.reshape(-1, 3)] for _, m in sheets])
        area = shapely.union_all(shapely.polygons(tris[:, :, [0, 2]]), grid_size=0.01)
        assert area.contains(shapely.Point(RIVER_X, 0.0)) is wet
        assert area.contains(shapely.Point(RIVER_X, 30.0))
        assert area.bounds[3] > HORIZON_M - 1.0
        assert not area.contains(shapely.Point(-40.0, 320.0))  # the island
        lake = np.concatenate([m.positions[:, 1] for k, m in sheets if k == "lake"])
        assert np.ptp(lake) == 0.0
        for _, m in sheets:
            p = m.positions[m.indices.reshape(-1, 3)]
            assert (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1] > 0).all()


def test_a_river_takes_on_the_lakes_colour_at_its_mouth(plan):
    """Two sheets of two colours met in a straight line across the mouth."""
    _, ground = _terrain(plan, RIVER_X)
    sheets = shores.water_surface(ground, 32.0, 16.0)
    lake = shapely.union_all([b.polygon for b in plan.bodies if b.kind == "lake"])
    mouth = [m for k, m in sheets if k == "mouth"]
    assert len(mouth) == 1  # the creek ends short of the lake
    xz, v = mouth[0].positions[:, [0, 2]], mouth[0].uvs[:, 1]
    d = shapely.distance(lake, shapely.points(xz))
    assert np.allclose(v, d / shores.MOUTH_M, atol=1e-6) and v.min() < 0.01 and v.max() > 0.99
    tris = [m.positions[m.indices.reshape(-1, 3)][:, :, [0, 2]] for k, m in sheets if k == "river"]
    river = shapely.union_all(shapely.polygons(np.concatenate(tris)), grid_size=0.01)
    assert river.distance(lake) > shores.MOUTH_M - 0.5
    # The texture is the lake's at one end and the river's at the other.
    img = np.asarray(_mouth().convert("RGB"), float).mean(axis=1)
    for end, other in ((img[:30], _lake()), (img[-30:], _water())):
        want = np.asarray(other.convert("RGB"), float).mean(axis=(0, 1))
        assert np.abs(end.mean(axis=0) - want).max() < 3.0
    assert np.abs(np.diff(img, axis=0)).max() < 4.0  # and no line in between


def test_shores_go_by_the_map(plan):
    t, ground = _terrain(plan)
    s = ground.shore

    def kind_at(x, z):
        return shores.KINDS[s.kind[np.linalg.norm(s.xz - [x, z], axis=1).argmin()]]

    assert kind_at(-250, LAKE_Z) == "sand" and kind_at(125, LAKE_Z) == "wall"
    assert kind_at(0, LAKE_Z) == "rock" and kind_at(RIVER_X + 10, -100) == "bank"
    assert (plan.contains(s.xz + 0.3 * s.into) & ~plan.contains(s.xz - 0.3 * s.into)).all()
    wall = shores.wall_mesh(s, ground.wall_top, 500.0, (0.5, 0.5), ground.dry)
    x = wall.positions[:, 0]
    assert 90 < x.min() < x.max() < 160
    top = wall.positions[:, 1].max()
    assert shores.WALL_TOP_M[0] <= top <= shores.WALL_TOP_M[1] + 0.3
    stones = shores.boulders(ground, t.height_at, 200.0)
    c = np.concatenate([m.positions for m in stones])
    assert len(c) and (np.abs(c[:, 2] - LAKE_Z)[c[:, 0] < 90] < 5.0).all()
    assert not ((c[:, 0] > 105) & (c[:, 0] < 145) & (c[:, 2] > 110)).any()  # none on the quay


def test_a_straight_sharp_edge_in_the_photo_is_a_wall(plan):
    """Concrete to the water's edge west of x = -80, armour stone east of it, whatever the map
    says there; the lawn on the river stays a bank."""

    class Photo:
        def sample_at(self, xz, res):
            x, z = np.asarray(xz, float).T
            ragged = np.where(x < -80, 0.0, 1.6 * np.sin(x * 2.3) + 1.2 * np.sin(x * 5.1))
            wet = (z > LAKE_Z + ragged) | (np.abs(x - RIVER_X) < 10)
            out = np.where(wet[:, None], (50.0, 55.0, 45.0, 30.0), (150.0, 148.0, 140.0, 160.0))
            lawn = ~wet & (np.abs(x - RIVER_X) < 30)
            out[lawn] = (70.0, 110.0, 60.0, 190.0)
            return out

        def square(self, x0, z0, size, px):
            g = (np.arange(px) + 0.5) * size / px
            gx, gz = np.meshgrid(x0 + g, z0 + g)
            v = self.sample_at(np.stack([gx.ravel(), gz.ravel()], axis=1), 0.25)
            return v.reshape(px, px, 4).astype(np.uint8)

    s = shores.trace_shores(plan, shapely.LineString(ROUTE), Photo())
    kind = np.array(shores.KINDS)[s.kind]
    lake = np.abs(s.xz[:, 1] - LAKE_Z) < 0.5
    assert (kind[lake & (s.xz[:, 0] > -190) & (s.xz[:, 0] < -95)] == "wall").all()
    assert not (kind[lake & (s.xz[:, 0] > -65) & (s.xz[:, 0] < 90)] == "wall").any()
    river = (np.abs(s.xz[:, 0] - RIVER_X) < 11) & (s.xz[:, 1] < 90) & (s.xz[:, 1] > -150)
    assert river.sum() > 20 and (kind[river] == "bank").all()


def test_no_water_changes_nothing():
    empty = plan_water(gw.OsmWater(), PROJ, _ground, ROUTE)
    assert len(empty) == 0 and np.isnan(empty.level_at([[0.0, 0.0]])).all()
    t, ground = _terrain(empty)
    assert len(ground.shore) == 0 and shores.water_surface(ground, 32.0, 16.0) == []


def test_a_free_roam_bridge_over_the_river_is_open_underneath(plan):
    n = 121
    xz = np.stack([np.linspace(140, 260, n), np.full(n, -60.0)], axis=1)
    kw = dict(half_width=3.5, shoulder=0.0, centre_line=True, bridge=False)
    street = RoadModel(s=np.linspace(0, 120, n),
                       centre=np.stack([xz[:, 0], np.full(n, 6.0), xz[:, 1]], axis=1), **kw)
    ways = np.where(np.abs(xz[:, 0] - RIVER_X) < 18, 7, 1)
    foot = shapely.box(140, -66.0, 260, -54.0)  # 6 m to the sidewalk's back, either side
    route = RoadModel(s=np.linspace(0, 120, n), centre=street.centre + [0, 0, 400.0], **kw)
    net = SimpleNamespace(model=route, footprint=foot,
                          side_roads=[SimpleNamespace(model=street, way_ids=ways)])
    assert water_decks(net, plan, set()) == []  # not a bridge
    decks = water_decks(net, plan, {7})
    assert len(decks) == 1 and not decks[0].spine
    m = decks[0].model
    assert np.array_equal(m.bridge, ways == 7)
    assert np.allclose(m.outer[m.bridge], 6.0, atol=0.3)
    low = SimpleNamespace(model=RoadModel(s=street.s, centre=street.centre - [0, 3.5, 0], **kw),
                          way_ids=ways)  # fmt: skip
    assert water_decks(SimpleNamespace(**{**vars(net), "side_roads": [low]}), plan, {7}) == []

    edge = np.concatenate([np.stack([xz[:, 0], np.full(n, 6.0), np.full(n, z)], axis=1)
                           for z in (-66.0, -54.0)])
    extra = TerrainExtra(foot, edge, edge, np.zeros(len(edge)))
    stations = SimpleNamespace(centre=street.centre, bridge=np.zeros(n, bool))
    wide = np.tile([0.0, 0.0, 3.5], (n, 1))
    args = (stations, street.centre - wide, street.centre + wide, None, None, extra)
    _, left, right, _, _, got = open_ground(args, decks)
    assert np.allclose(np.abs(left - right)[n // 2], [0.0, 0.0, 12.0], atol=0.6)
    assert np.allclose(np.abs(left - right)[0], [0.0, 0.0, 7.0])
    assert not got.footprint.contains(shapely.Point(RIVER_X, -60.0))
    assert got.footprint.contains(shapely.Point(150.0, -60.0))
    assert np.abs(got.edge_points[:, 0] - RIVER_X).min() > 16.0
    assert stations.bridge[n // 2] and not stations.bridge[0]
    assert open_ground(args, []) is args


def test_the_bank_stays_under_the_street_where_its_bridge_begins(plan):
    """The sidewalk's back is 0.25 m above the road: the ground cut off across the street took
    that height there, and came up through the lanes."""
    n = 121
    xz = np.stack([np.linspace(140, 260, n), np.full(n, -60.0)], axis=1)
    street = RoadModel(s=np.linspace(0, 120, n), half_width=3.5, shoulder=0.0, centre_line=True,
                       centre=np.stack([xz[:, 0], np.full(n, 6.0), xz[:, 1]], axis=1),
                       bridge=False)  # fmt: skip
    ways = np.where(np.abs(xz[:, 0] - RIVER_X) < 18, 7, 1)
    foot = shapely.box(140, -66.0, 260, -54.0)
    route = np.stack([np.linspace(100, 300, 201), np.full(201, 4.2), np.zeros(201)], axis=1)
    m = RoadModel(s=np.linspace(0, 200, 201), centre=route, half_width=3.5, shoulder=1.0,
                  centre_line=True, bridge=np.abs(route[:, 0] - RIVER_X) < 25)  # fmt: skip
    net = SimpleNamespace(model=dataclasses.replace(m, bridge=np.zeros(201, bool)), footprint=foot,
                          side_roads=[SimpleNamespace(model=street, way_ids=ways)])  # fmt: skip
    decks = water_decks(net, plan, {7})
    edge = np.concatenate([np.stack([xz[:, 0], np.full(n, 6.25), np.full(n, z)], axis=1)
                           for z in (-66.0, -54.0)])  # fmt: skip
    extra = TerrainExtra(foot, edge, street.centre, np.full(n, 6.0))
    rm = build_road_meshes(m)
    opts = TerrainOptions(rings=((15.0, 2.0), (60.0, 6.0), (200.0, 20.0)), near_m=60.0)
    args = (m, rm.left_outer, rm.right_outer, lambda p, far: _ground(p), opts, extra)
    ground = shores.WaterGround(plan, shapely.LineString(route[:, [0, 2]]))
    t = build_terrain(*open_ground(args, decks), water=ground)
    # (Further out the build clamps the ground under the deck.)
    x, z = np.meshgrid([182.71, 182.75, 182.8, 217.2, 217.25, 217.29], np.arange(-65, -54.9, 0.25))
    h = t.height_at(np.stack([x.ravel(), z.ravel()], axis=1))
    assert np.isfinite(h).sum() > 100 and np.nanmax(h) < 5.95
