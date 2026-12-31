"""A free roam area: every street of a box built alike (docs/FREE_ROAM.md).

The town is made up (a grid with a divided avenue, a roundabout, a cul-de-sac, a signalled
crossing and a street that leaves the box), on made-up rolling ground. One module-wide build
goes through the real pipeline without any download and the written folder is read back."""

from __future__ import annotations

import dataclasses
import json
import math
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin
from rasterio.warp import transform

from driftmaps import cli
from driftmaps.ac.ai_line import read_ai
from driftmaps.ac.kn5 import read_kn5, validate
from driftmaps.ac.model import Dummy, Mesh
from driftmaps.app.server import ApiError, _parse_area
from driftmaps.area import build_area
from driftmaps.build import BuildOptions
from driftmaps.elevation.sources import CogSource, SourceInfo
from driftmaps.geo.area import AreaError, AreaSpec, parse_area, plan_area, plan_grown_area
from driftmaps.geo.named_places import parse_named_places
from driftmaps.geo.overpass import NetworkData, OsmNode, Way, paved_within
from driftmaps.geo.project import LocalProjection
from driftmaps.geo.roadside_osm import RoadsideOsm
from driftmaps.geometry import area as area_mod
from driftmaps.geometry.area import AreaBuild, join_driveways
from driftmaps.geometry.area_network import AreaNetwork
from driftmaps.geometry.lidar_objects import Crowns, Lamp, Pole, StreetObjects
from driftmaps.geometry.primitives import MeshData
from driftmaps.geometry.surface_check import Street, check_streets

ORIGIN = (43.8075, -79.9870)
PROJ = LocalProjection(*ORIGIN)
TRACK_ID = "dm_area_test"


def town() -> NetworkData:
    at: dict[int, tuple[float, float]] = {}
    ids: dict[tuple[float, float], int] = {}

    def node(x: float, y: float) -> int:
        key = (round(x, 2), round(y, 2))
        if key not in ids:
            ids[key] = 100 + len(ids)
            at[ids[key]] = key
        return ids[key]

    ways: list[Way] = []

    def way(points, name: str, highway: str = "residential", **tags) -> list[int]:
        nids = [p if isinstance(p, int) else node(*p) for p in points]
        xy = np.array([at[n] for n in nids])
        lon, lat = PROJ.to_lonlat(xy[:, 0], xy[:, 1])
        tags = {"highway": highway, "name": name, "surface": "asphalt", **tags}
        ways.append(Way(1000 + len(ways), tuple(nids), np.stack([lon, lat], -1), tags))
        return nids

    xs = (-600, -450, -200, -100, 0, 100, 200, 450, 600)
    way([(x, 0) for x in xs], "Main Street", "tertiary", maxspeed="50", lanes="2")
    way([(x, 186) for x in xs], "Twin Avenue", "secondary", oneway="yes", lanes="2")
    way([(x, 200) for x in reversed(xs)], "Twin Avenue", "secondary", oneway="yes", lanes="2")
    for x, name in ((-200, "West Street"), (0, "Middle Street")):
        way([(x, -200), (x, -100), (x, 0), (x, 100), (x, 186), (x, 200)], name)
    # A roundabout at the south east corner of the grid.
    ring = [(200 + 18 * math.cos(a), -200 + 18 * math.sin(a))
            for a in np.linspace(0.0, 2.0 * math.pi, 25)[:-1]]  # fmt: skip
    way([*ring, ring[0]], "", "residential", junction="roundabout", oneway="yes")
    way([(-200, -200), (0, -200), ring[12]], "Bottom Street")
    way([ring[6], (200, -100), (200, 0), (200, 100), (200, 186), (200, 200)], "East Street")
    way([(0, -100), (60, -100), (110, -110)], "Short Court")
    way([(-100, 0), (-100, 40)], "", "service", access="private")
    tagged = {node(0, 0): {"highway": "traffic_signals"},
              node(110, -110): {"highway": "turning_circle"}}  # fmt: skip
    nodes = []
    for n, tags in tagged.items():
        lon, lat = PROJ.to_lonlat(*at[n])
        nodes.append(OsmNode(n, (float(lon), float(lat)), tags))
    return NetworkData(tuple(ways), tuple(nodes), "2026-01-01T00:00:00Z")


SPEC = AreaSpec.around(*ORIGIN, 640.0)


def roadside() -> RoadsideOsm:
    """Two street cabinets, the second one just past the area's edge, and a fence."""
    lon, lat = PROJ.to_lonlat(
        np.array([60.0, 323.0, 30.0, 80.0]), np.array([-9.0, -9.0, 22.0, 22.0])
    )
    box = {"man_made": "street_cabinet"}
    return RoadsideOsm(
        lines=[(np.stack([lon[2:], lat[2:]], axis=1), {"barrier": "fence", "fence_type": "wood"})],
        nodes=[(float(lon[k]), float(lat[k]), box) for k in (0, 1)],
    )


@pytest.fixture(scope="module")
def dem(tmp_path_factory) -> CogSource:
    path = tmp_path_factory.mktemp("dem") / "hills.tif"
    (x0,), (y0,) = transform("EPSG:4326", "EPSG:32617", [ORIGIN[1]], [ORIGIN[0]])
    a = np.arange(-1500.0, 1500.0, 5.0)
    e, n = np.meshgrid(a, -a)
    z = 100.0 + 4.0 * np.sin(e / 130.0) + 3.0 * np.cos(n / 110.0)
    with rasterio.open(
        path, "w", driver="GTiff", height=len(a), width=len(a), count=1, dtype="float32",
        crs="EPSG:32617", transform=from_origin(x0 - 1502.5, y0 + 1502.5, 5.0, 5.0),
    ) as dst:  # fmt: skip
        dst.write(z.astype(np.float32), 1)
    return CogSource(SourceInfo("hills", "Made-up hills", 5.0, "DTM", "none", "none"), str(path))


@pytest.fixture(scope="module")
def built(dem, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(area_mod, "AREA_RINGS", ((8.0, 3.0), (60.0, 10.0), (200.0, 40.0)))
    options = BuildOptions(
        name="Area Test", track_id=TRACK_ID, cache_dir=tmp_path_factory.mktemp("cache"),
        elevation_sources={"hills": dem}, elevation_chain=["hills"], trees=False,
        buildings=False, places=False, osm_barriers=(), offline=True, roadside_osm=roadside(),
    )  # fmt: skip
    with warnings.catch_warnings():  # no photos, lidar ... offline
        warnings.simplefilter("ignore")
        result = build_area(SPEC, tmp_path_factory.mktemp("out"), options, osm=town())
    mp.undo()
    return result


# --------------------------------------------------------------------------------------------
# The box and the plan
# --------------------------------------------------------------------------------------------


def test_parse_area():
    s = parse_area("43.80,-79.99,43.82,-79.96")
    assert (s.south, s.west, s.north, s.east) == (43.80, -79.99, 43.82, -79.96)
    assert parse_area("43.82,-79.96,43.80,-79.99") == s  # any two opposite corners
    for text in ("43.81,-79.98,2km", "43.81,-79.98,2000m", "43.81,-79.98,2000"):
        assert parse_area(text).size_m == pytest.approx((2000.0, 2000.0), rel=0.01)
    for bad in ("43.81", "a,b,c", "43.81,-79.98,-2km", "1,2,3,4,5"):
        with pytest.raises(AreaError):
            parse_area(bad)


def test_size_limits():
    assert AreaSpec.around(*ORIGIN, 2000.0).check() is None
    assert "heavy" in AreaSpec.around(*ORIGIN, 2400.0).check()
    for side in (300.0, 2600.0):
        with pytest.raises(AreaError):
            AreaSpec.around(*ORIGIN, side).check()


def test_sweep_leaves_nothing_out():
    xy = PROJ.to_xy(SPEC.sweep(50.0))
    step = np.linspace(-320.0, 320.0, 33)
    q = np.stack(np.meshgrid(step, step), -1).reshape(-1, 2)
    a, b = xy[:-1], xy[1:]
    d = b - a
    t = np.clip(((q[:, None] - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0.0, 1.0)
    assert np.linalg.norm(q[:, None] - a - t[..., None] * d, axis=-1).min(axis=1).max() < 26.0


def test_a_box_without_a_street_for_the_start_line_grows():
    lon, lat = PROJ.to_lonlat(600.0, 300.0)
    small = AreaSpec.around(float(lat), float(lon), 400.0)
    for plan in (plan_area, lambda *a, **kw: plan_grown_area(*a, grow_m=0.0, **kw)):
        with pytest.raises(AreaError, match="long enough"):
            plan(small, behind_m=150.0, osm=town())
    plan = plan_grown_area(small, behind_m=150.0, osm=town())
    assert 599.0 < plan.spec.size_m[0] < 1201.0
    assert plan.spec.centre == pytest.approx(small.centre)
    assert "made bigger" in plan.warning
    same = plan_grown_area(SPEC, behind_m=150.0, osm=town())
    assert same.spec == SPEC and not same.warning  # a box that works stays as it is


def _streets(*lines) -> NetworkData:
    """Straight streets ((x0, y0), (x1, y1), highway), joined where their ends are the same."""
    ids: dict[tuple[float, float], int] = {}
    ways = []
    for k, (a, b, highway) in enumerate(lines):
        xy = np.linspace(a, b, 2 + int(math.dist(a, b) // 50.0))
        lon, lat = PROJ.to_lonlat(xy[:, 0], xy[:, 1])
        nodes = tuple(ids.setdefault(tuple(p), 1 + len(ids)) for p in np.round(xy, 1).tolist())
        ways.append(Way(1 + k, nodes, np.stack([lon, lat], -1),
                        {"highway": highway, "name": f"S{k}", "surface": "asphalt"}))  # fmt: skip
    return replace(town(), ways=ways)


def test_the_start_street_leads_to_the_main_road():
    """A longer street of its own beside the main road's block is not the start."""
    box = AreaSpec.around(*ORIGIN, 800.0)
    osm = _streets(((-390, -300), (390, -300), "residential"),  # on its own
                   ((-600, 100), (0, 100), "secondary"), ((0, 100), (600, 100), "secondary"),
                   ((0, 100), (0, 390), "residential"))  # fmt: skip
    plan = plan_area(box, behind_m=150.0, osm=osm)
    assert plan.spine_name in ("S1", "S2") and plan.reached > 0.6
    assert "S0" in plan.unreachable


def test_a_box_whose_main_road_cannot_be_reached_grows():
    # The block's own street meets the (one-way, so no start) main road 450 m from the middle.
    osm = _streets(((0, -300), (0, 100), "residential"), ((0, 100), (450, 100), "residential"),
                   ((450, 100), (450, 0), "residential"), ((450, 0), (450, -150), "residential"),
                   ((450, -150), (-600, -150), "primary"))  # fmt: skip
    for w in osm.ways[4:]:
        w.tags["oneway"] = "yes"
    small = AreaSpec.around(*ORIGIN, 640.0)
    assert plan_area(small, behind_m=150.0, osm=osm).reached < 0.6
    plan = plan_grown_area(small, behind_m=150.0, osm=osm)
    assert plan.reached > 0.9 and plan.spec.size_m[0] > 900.0
    assert "main roads" in plan.warning


def test_the_smallest_box_is_not_refused_for_its_rounding():
    for lat in np.linspace(43.0, 46.0, 40):
        AreaSpec.around(float(lat), -80.0, 400.0).check()


def test_plan():
    plan = plan_area(SPEC, behind_m=150.0, osm=town())
    assert plan.spine_name == "Main Street"
    assert plan.loop_nodes[0] != 0 and plan.loop_lonlat is not None
    assert plan.run_up_m >= 150.0
    assert plan.street_km > 2.5


def test_stale_unpaved_tags_in_a_town():
    def surfaces(surface, keep=lambda name: True):
        ways = [dataclasses.replace(w, tags={**w.tags, "surface": surface}) for w in town().ways
                if keep(w.tags["name"])]  # fmt: skip
        got = paved_within(ways, shapely.box(-320, -320, 320, 320), PROJ)
        return {w.tags["name"]: w.tags["surface"] for w in got}

    dense = surfaces("unpaved")
    assert dense["West Street"] == "asphalt" and dense["Main Street"] == "unpaved"
    assert surfaces("unpaved", lambda n: n == "West Street") == {"West Street": "unpaved"}
    assert surfaces("gravel")["West Street"] == "gravel"


# --------------------------------------------------------------------------------------------
# The built track
# --------------------------------------------------------------------------------------------


def test_files(built):
    d = built.track_dir
    kn5 = read_kn5(d / f"{TRACK_ID}.kn5")
    assert validate(kn5) == []
    ui = json.loads((d / "ui" / "ui_track.json").read_text(encoding="utf-8"))
    assert "free roam" in ui["tags"] and "touge" not in ui["tags"]
    assert int(ui["pitboxes"]) >= 1
    assert not (d / "data" / "acmg_touge.json").exists()
    dummies = {n.name for n in kn5.iter_nodes() if isinstance(n, Dummy)}
    for name in ("AC_START_0", "AC_PIT_0", "AC_TIME_0_L", "AC_TIME_1_R", "AC_TIME_2_L"):
        assert name in dummies
    assert not any(n.startswith("AC_AB_") for n in dummies)


def test_every_street_is_built(built):
    nav = json.loads((built.track_dir / "data" / "acmg_nav.json").read_text(encoding="utf-8"))
    names = {e["name"] for e in nav["edges"]}
    assert {"Main Street", "Twin Avenue", "West Street", "Middle Street", "Bottom Street",
            "East Street", "Short Court"} <= names  # fmt: skip
    total = sum(math.dist(p[::2], q[::2]) for e in nav["edges"]
                for p, q in zip(e["pts"][:-1], e["pts"][1:], strict=True))  # fmt: skip
    assert total > 2500.0
    assert not any(e["class"] == "service" for e in nav["edges"])  # the private lane
    assert all(e["oneway"] for e in nav["edges"] if e["name"] == "Twin Avenue")


def test_roadside_boxes_and_fences_stay_in_the_area(built):
    side = built.stats["scenery"]["roadside"]
    assert side["fence_m"]["osm"] == pytest.approx(50, abs=3)
    assert built.stats["scenery"]["furniture"]["by_kind"]["box:green"] == {"osm": 1}


def test_surface_is_whole(built):
    check = built.stats["area"]["surface_check"]
    assert "0 gaps, 0 steps" in check and "0 with terrain" in check and "0 holes" in check, check


def test_streets_end_at_barriers(built):
    kn5 = read_kn5(built.track_dir / f"{TRACK_ID}.kn5")
    walls = [n for n in kn5.iter_nodes() if isinstance(n, Mesh) and n.name.startswith("edge_block")]
    # Main Street and both carriageways of Twin Avenue leave the box at both ends.
    assert len(walls) == 6 and all(w.is_renderable for w in walls)
    names = {n.name for n in kn5.iter_nodes() if isinstance(n, Mesh)}
    assert sum(n.startswith("1WALL_edge") for n in names) == 6
    for w in walls:
        x, z = np.abs(w.positions[:, [0, 2]].mean(axis=0) - _centre(built))
        assert max(x, z) == pytest.approx(320.0, abs=8.0)


def test_cut_street_ends_are_written_for_the_neighbouring_square(built):
    """`data/acmg_edges.json` (read by `driftmaps.town`): one entry per barrier, on the
    square's edge, in degrees and metres above sea level, not in this map's own frame."""
    text = (built.track_dir / "data" / "acmg_edges.json").read_text(encoding="utf-8")
    ends = json.loads(text)["ends"]
    kn5 = read_kn5(built.track_dir / f"{TRACK_ID}.kn5")
    blocks = [n for n in kn5.iter_nodes() if n.name.startswith("edge_block")]
    assert len(ends) == len(blocks) >= 4
    assert sum(e["spine"] for e in ends) == 2
    half = 320.0
    for e in ends:
        x, y = PROJ.to_xy(np.array([e["lon"], e["lat"]]))
        assert max(abs(x), abs(y)) == pytest.approx(half, abs=3.0), e  # 1-2 m inside
        out = np.radians(e["heading_deg"])  # points out of the square
        assert x * np.sin(out) + y * np.cos(out) > 0.8 * half
        assert 3.0 <= e["half_width_m"] <= e["outer_m"] and abs(e["slope"]) < 0.2
        assert np.isfinite(e["height_m"])


def test_two_neighbouring_squares_cut_the_same_streets(dem, tmp_path):
    """Two squares of a grid (`driftmaps.town`), each built on its own: the edge report finds
    Main Street and both halves of Twin Avenue on both sides of the shared edge, a few metres
    apart at most. They do not meet exactly yet (docs/OPEN_WORLD.md); when they do, tighten."""
    from driftmaps import town as tw

    lon, lat = PROJ.to_lonlat(np.array([-550.0]), np.array([-300.0]))
    grid = tw.TownGrid(float(lat[0]), float(lon[0]), 600.0, 2, 1)

    def run(sq, track, log):
        options = BuildOptions(
            name=track, track_id=track, cache_dir=tmp_path / "cache",
            elevation_sources={"hills": dem}, elevation_chain=["hills"], trees=False,
            buildings=False, places=False, osm_barriers=(), offline=True,
        )  # fmt: skip
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            build_area(sq.spec, tmp_path, options, osm=town())
        return tw.SquareRun(0, 1.0)

    mp = pytest.MonkeyPatch()
    mp.setattr(area_mod, "AREA_RINGS", ((8.0, 3.0), (60.0, 10.0), (200.0, 40.0)))
    try:
        state = tw.build_town(grid, tmp_path, name="Pair", town_id="dm_pair", runner=run,
                              say=lambda text: None)  # fmt: skip
    finally:
        mp.undo()
    assert [r["status"] for r in state["squares"].values()] == ["built", "built"]
    (edge,) = tw.edge_report(tmp_path, state)
    print("\nEDGE", edge)
    assert (edge["a"], edge["b"]) == ("r0c0", "r0c1")
    assert edge["streets_a"] == edge["streets_b"] == edge["on_both"] >= 3
    assert edge["worst_plan_m"] < 4.5 and edge["worst_height_m"] < 0.5
    assert edge["worst_width_m"] < 0.6


def _centre(built) -> np.ndarray:
    p = built.geometry.projection.to_xy(np.array([[ORIGIN[1], ORIGIN[0]]]))[0]
    return np.array([p[0], -p[1]])


def test_ai_line_is_a_lap_on_the_streets(built):
    ai = read_ai(built.track_dir / "ai" / "fast_lane.ai")
    p = np.asarray(ai.positions, np.float64)
    assert np.linalg.norm(p[0] - p[-1]) < 5.0
    kn5 = read_kn5(built.track_dir / f"{TRACK_ID}.kn5")
    from driftmaps.geometry.surface_check import _field, mesh_list

    road = _field(mesh_list(kn5), ("1ROAD",))
    y = road.heights(p[:, [0, 2]], p[:, 1], 1.0, 1.0)
    assert np.isfinite(y).mean() > 0.995
    from driftmaps.geometry.ai_ground import rays_that_miss
    from driftmaps.mapcheck import Tris

    assert not rays_that_miss(ai, Tris(kn5)).any()  # one that finds nothing crashes the game
    hidden = [m for m in kn5.iter_nodes() if m.name.startswith("1ROAD_ai_")]
    assert hidden and not any(m.is_renderable for m in hidden)
    above = p[:, 1] - y  # the game's own height over the road
    assert np.nanmax(np.abs(above - np.nanmedian(above))) < 0.1


def test_lots_without_a_built_way_in_are_two_way_for_the_gps():
    def edge(a, b, cls, oneway):
        return {"a": a, "b": b, "class": cls, "oneway": oneway}

    nav = {"nodes": [[0, 0, 0]] * 6, "edges": [
        edge(0, 1, "residential", False), edge(1, 2, "service", True), edge(2, 0, "service", True),
        edge(3, 0, "service", True),  # only out: its entrance is an aisle
        edge(4, 1, "secondary", True),  # a carriageway coming in from outside the area
        edge(1, 5, "residential", False),
    ]}  # fmt: skip
    assert area_mod.open_lots(nav) == 1
    assert [e["oneway"] for e in nav["edges"]] == [False, True, True, False, True, False]


def test_gps_finds_its_way_round_the_area(built):
    from gps_lua import Game

    nav = json.loads((built.track_dir / "data" / "acmg_nav.json").read_text(encoding="utf-8"))
    game = Game(nav).ready()
    e = next(e for e in nav["edges"] if e["name"] == "Bottom Street")
    a, b = e["pts"][:2]
    d = math.dist(a[::2], b[::2])
    game.car(a[0], a[2], (b[0] - a[0]) / d, (b[2] - a[2]) / d, 0, a[1])
    game.frames(2)
    assert game.search("Short Court")[0].startswith("Short Court")
    game.stub.clicks["row1"] = True
    game.frame()
    game.frames(60)
    assert game.nav.state == "driving"
    game.drive(game.nav.route.length + 200)
    assert game.nav.state == "arrived" and not game.errors()


def test_gps_keeps_a_bridge_apart_from_the_road_under_it():
    from gps_lua import Game

    # High Road runs west to east 7 m above Low Road; a ramp joins them 200 m east.
    def edge(a, b, name, pts):
        return {"a": a, "b": b, "name": name, "class": "residential", "oneway": False,
                "speed_kmh": 50, "pts": pts}  # fmt: skip

    high = [[x, 7.0, 0.0] for x in range(-200, 201, 10)]
    low = [[0.0, 0.0, z] for z in range(200, -201, -10)]
    ramp = [[0.0, 0.0, -200.0], [200.0, 3.0, -200.0], [200.0, 7.0, 0.0]]
    nodes = [high[0], high[-1], low[0], low[-1]]
    nav = {"version": 1, "nodes": nodes, "places": [], "edges": [
        edge(0, 1, "High Road", high), edge(2, 3, "Low Road", low), edge(3, 1, "Ramp Road", ramp),
    ]}  # fmt: skip
    game = Game(nav).ready()
    graph = game.app.graph
    # The last car is under the bridge, turned the way the bridge runs.
    for y, hx, hz, road in ((7.0, 1.0, 0.0, "High Road"), (0.0, 0.0, -1.0, "Low Road"),
                            (0.0, 1.0, 0.0, "Low Road")):  # fmt: skip
        here = graph.snapCar(graph, 0.0, y, 0.0, hx, hz, 30)[1]
        assert graph.edges[here.edge].name == road
    game.car(0.0, 100.0, 0.0, -1.0, 0.0, 0.0)
    game.frames(2)
    game.go("High Road")
    assert game.nav.state == "driving"
    assert game.nav.route.length > 400.0  # by the ramp, not up through the bridge


# --------------------------------------------------------------------------------------------
# The surface check itself
# --------------------------------------------------------------------------------------------


def _slab(name, x0, x1, y0, y1, half=4.0):
    p = np.array([[x0, y0, -half], [x1, y1, -half], [x1, y1, half], [x0, y0, half]], float)
    return name, p, np.array([[0, 1, 2], [0, 2, 3]])


def _street():
    x = np.linspace(1.0, 99.0, 99)
    return Street(np.stack([x, 0 * x, 0 * x], 1), np.full(99, 3.0), "test")


def test_check_finds_each_fault():
    ok = [_slab("1ROAD_a", 0, 50, 0, 0), _slab("1ROAD_b", 50, 100, 0, 0)]
    assert check_streets(ok, [_street()]).clean
    gap = check_streets([ok[0], _slab("1ROAD_b", 51.2, 100, 0, 0)], [_street()])
    assert gap.gaps and not gap.steps
    step = check_streets([ok[0], _slab("1ROAD_b", 50, 100, 0.1, 0.1)], [_street()])
    assert len(step.steps) == 5 and step.steps[0][2] == pytest.approx(0.1)
    poke = check_streets([*ok, _slab("1GRASS_x", 20, 22, 0.05, 0.05)], [_street()])
    assert poke.pokes and not poke.gaps and poke.pokes[0][2] == pytest.approx(0.05)
    ground = [*ok, _slab("1GRASS_x", 0, 60, -0.1, -0.1, half=8.0)]
    beside = np.array([[30.0, 0.0, 6.0], [80.0, 0.0, 6.0]])
    assert check_streets(ground, [_street()], None, beside).holes == [(80.0, 6.0)]


def test_raised_islands_are_no_fault():
    ok = [_slab("1ROAD_a", 0, 100, 0, 0), _slab("1ROAD_isl", 40, 50, 0.15, 0.15, half=0.5)]
    assert check_streets(ok, [_street()]).clean


# --------------------------------------------------------------------------------------------
# Places, app, command line
# --------------------------------------------------------------------------------------------


def test_measured_street_objects_are_clipped_to_the_area():
    area = AreaBuild(None)
    area.network = AreaNetwork((0.0, 0.0, 100.0, 100.0))
    poles = [Pole((x, 50.0), 10.0, 0) for x in (-60.0, -10.0, 30.0, 70.0)]
    got = area.clip_objects(StreetObjects(
        poles, [(0, 1), (1, 2), (2, 3)],
        [Lamp((50.0, z), (0.0, 1.0), 9.0, 2.0) for z in (50.0, 120.0)],
        crowns=Crowns(np.array([[5.0, 5.0], [400.0, 5.0]]), *(np.ones(2) for _ in range(4))),
    ))  # fmt: skip
    assert got.poles == poles[1:] and got.spans == [(0, 1), (1, 2)]
    assert len(got.lamps) == 1 and len(got.crowns) == 1 == len(got.crowns.height)
    assert area.clip_objects(None) is None


def test_named_places():
    def el(name, lat, **tags):
        return {"type": "node", "lat": lat, "lon": -79.9, "tags": {"name": name, **tags}}

    got = parse_named_places(json.dumps({"elements": [
        el("Oak School", 43.8, amenity="school"), el("Oak School", 43.8001, building="school"),
        el("Lot 3", 43.8, amenity="parking"), el("Corner Mall", 43.81, shop="mall"),
        el("Fresh Bread", 43.81, shop="bakery"), el("Elm House", 43.8, building="house"),
        {"type": "way", "center": {"lat": 43.82, "lon": -79.9},
         "tags": {"name": "Hill Park", "leisure": "park"}},
    ]}))  # fmt: skip
    assert [(n, k) for n, k, _, _ in got] == [
        ("Corner Mall", "plaza"), ("Fresh Bread", "shop"), ("Hill Park", "park"),
        ("Oak School", "school"),
    ]  # fmt: skip


def test_app_checks_the_box():
    assert _parse_area(None) is None
    assert _parse_area([SPEC.south, SPEC.west, SPEC.north, SPEC.east]) == SPEC
    for bad in ("43", [1, 2, 3], [1, 2, 3, "x"], [43.0, -80.0, 43.5, -79.5]):
        with pytest.raises(ApiError):
            _parse_area(bad)


def test_cli(monkeypatch, tmp_path: Path):
    from typer.testing import CliRunner

    seen = []

    def fake(spec, out, options, **kw):
        seen.append((spec, options.name))
        raise AreaError("No streets there.")

    monkeypatch.setattr("driftmaps.area.build_area", fake)
    base = ["build", "--name", "Town", "--out", str(tmp_path)]
    res = CliRunner().invoke(cli.app, [*base, "--area", "43.8075,-79.987,1km"])
    assert res.exit_code == 1 and "No streets there." in res.output
    assert seen[0][0].size_m == pytest.approx((1000.0, 1000.0), rel=0.01)
    res = CliRunner().invoke(cli.app, [*base, "--area", "43.8,-79.9,9km"])
    assert res.exit_code == 2 and len(seen) == 1
    res = CliRunner().invoke(cli.app, [*base, "--area", "43.8,-79.9,1km", "--loop"])
    assert res.exit_code == 2 and len(seen) == 1


def test_a_driveway_across_a_gravel_shoulder_stays_above_it():
    def plate(x0, x1, y, step):
        x, z = np.meshgrid(np.arange(x0, x1 + 1e-6, step), np.arange(0.0, 4.1, step))
        n, m = x.shape
        k = (np.arange(n - 1)[:, None] * m + np.arange(m - 1)).ravel()
        tri = np.stack([k, k + m, k + 1, k + 1, k + m, k + m + 1], 1).ravel()
        pos = np.stack([x.ravel(), np.full(x.size, y), z.ravel()], 1)
        up, along = (np.tile(v, (len(pos), 1)) for v in ([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]))
        return MeshData(pos, up, pos[:, [0, 2]], along, tri)

    shoulder = plate(0.0, 1.0, 0.0, 0.5)
    drive = SimpleNamespace(name="1ROAD_dw000", mesh=plate(0.0, 6.0, 0.06, 0.5))
    assert join_driveways([drive], [shoulder]) > 0
    p = drive.mesh.positions
    assert p[p[:, 0] <= 1.0, 1].min() >= 0.0079 and p[p[:, 0] == 0.5, 1][1:-1].min() >= 0.0129
