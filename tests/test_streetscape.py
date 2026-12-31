"""The urban cross-section (`geometry.streetscape`): urban or rural, sidewalk sides, the
section's profile on the route ribbon and round the network's curbed side roads, curb cuts,
and the municipal sidewalk fetcher (`geo.sidewalks`)."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geo.building_sources import SourceError
from driftmaps.geo.sidewalks import OAKVILLE_SIDEWALKS, fetch_sidewalks
from driftmaps.geometry.aerial_ground import classify
from driftmaps.geometry.network import (
    NetWay,
    NetworkOptions,
    build_driveways,
    build_network,
    urban_section_meshes,
)
from driftmaps.geometry.paved_front import PavedFront
from driftmaps.geometry.road import RoadModel, build_road_meshes
from driftmaps.geometry.streetscape import (
    CURB_FACE_RUN_M,
    CURB_REVEAL_M,
    DEPRESSED_CURB_M,
    GUTTER_M,
    PATH_BESIDE_M,
    PATH_M,
    PathSide,
    RouteSection,
    SidewalkIndex,
    UrbanContext,
    route_fronts,
    route_walks,
    section_lift,
    section_offsets,
    section_width,
    sidewalk_sides,
    smooth_runs,
    tag_context,
    urban_bands,
    walk_sides,
)


def test_urban_or_rural_from_tags():
    assert tag_context({"highway": "residential", "sidewalk": "both"}) == "urban"
    assert tag_context({"highway": "secondary", "lit": "yes", "maxspeed": "60"}) == "urban"
    assert tag_context({"highway": "primary", "lanes": "4", "maxspeed": "70"}) == "urban"
    assert tag_context({"highway": "secondary", "oneway": "yes", "lanes": "2",
                        "maxspeed": "60"}) == "urban"  # fmt: skip
    # Rural Ontario: Appleby Line (70 km/h, unlit, no sidewalk), a 2-lane concession road.
    assert tag_context({"highway": "primary", "lanes": "2", "maxspeed": "70", "lit": "no",
                        "sidewalk": "no"}) == "rural"  # fmt: skip
    assert tag_context({"highway": "tertiary", "maxspeed": "80", "lanes": "4"}) == ""
    assert tag_context({"highway": "tertiary", "maxspeed": "50"}) == ""  # the context decides
    assert sidewalk_sides({"sidewalk": "left"}) == (True, False)
    assert sidewalk_sides({"sidewalk:both": "separate"}) == (True, True)
    assert sidewalk_sides({"sidewalk": "both", "sidewalk:right": "no"}) == (True, False)
    assert sidewalk_sides({}) == (None, None)


def _grid_streets(n: int = 8, step: float = 80.0) -> list:
    out = []
    for k in range(n):
        x = (k - n / 2) * step
        out.append((np.array([[x, -300.0], [x, 300.0]]), {"highway": "residential"}))
    return out


def test_subdivision_context():
    ctx = UrbanContext(_grid_streets())
    xz = np.zeros((3, 2))
    tags = [{"highway": "tertiary", "maxspeed": "50"}] * 3
    assert ctx.urban(xz, tags).all()  # a street grid around: a subdivision
    far = xz + 5000.0
    assert not ctx.urban(far, tags).any()
    fast = [{"highway": "tertiary", "maxspeed": "80"}] * 3
    assert not ctx.urban(xz, fast).any()  # 80 km/h through it: still rural
    # A municipal sidewalk line beside the road makes it urban too.
    walk = UrbanContext((), [np.array([[-50.0, 6.0], [50.0, 6.0]])])
    assert walk.urban(far * 0, tags).all()


def test_section_profile():
    offs, lifts = section_offsets(1.5)
    assert offs[1] == GUTTER_M and lifts[1] == 0.0  # the gutter is at road level
    assert offs[2] - offs[1] == pytest.approx(CURB_FACE_RUN_M)  # a sloped curb face ...
    assert lifts[2] == pytest.approx(CURB_REVEAL_M)  # ... 150 mm high
    assert 1.5 < offs[5] - offs[4] + 0.01 and lifts[5] > lifts[4] > CURB_REVEAL_M
    assert float(section_width(1.5)) == pytest.approx(offs[-1])
    assert section_lift(np.array([0.1, 0.39, 1.0]), 1.5) == pytest.approx(
        [0.0, CURB_REVEAL_M / 2, CURB_REVEAL_M + (1.0 - offs[3]) * 0.02], abs=0.01
    )


def test_walk_sides_precedence():
    n = 30
    s = np.arange(n, dtype=float)
    urban = np.ones(n, bool)
    collector = [{"highway": "tertiary"}] * n
    left, right = walk_sides(collector, np.ones(n, bool), urban, None, s)
    assert left.all() and right.all()  # rule: urban collectors on both sides
    local = [{"highway": "residential"}] * n
    left, right = walk_sides(local, np.ones(n, bool), urban, None, s)
    assert not left.any() and not right.any()  # local streets: per OSM / town data only
    municipal = (np.ones(n, bool), np.zeros(n, bool))
    left, right = walk_sides(local, np.ones(n, bool), urban, municipal, s)
    assert left.all() and not right.any()
    tagged = [{"highway": "residential", "sidewalk": "right"}] * n
    left, right = walk_sides(tagged, np.ones(n, bool), urban, municipal, s)
    assert not left.any() and right.all()  # OSM wins
    left, right = walk_sides(tagged, np.zeros(n, bool), urban, None, s)
    assert left.all() and not right.any()  # driven against the way: its right is our left
    assert not walk_sides(collector, np.ones(n, bool), ~urban, None, s)[0].any()
    # One half of a divided road has it on the right of its traffic, driven against it too.
    half = [{"highway": "secondary", "oneway": "yes"}] * n
    left, right = walk_sides(half, np.ones(n, bool), urban, None, s)
    assert right.all() and not left.any()
    left, right = walk_sides(half, np.zeros(n, bool), urban, None, s)
    assert left.all() and not right.any()


def test_sidewalk_index_sides():
    idx = SidewalkIndex([np.array([[0.0, 7.0], [100.0, 7.0]])])  # 7 m from the centreline
    xz = np.stack([np.arange(10.0, 90.0, 10.0), np.zeros(8)], axis=1)
    left = np.tile([0.0, 1.0], (8, 1))  # left = +z here
    lt, rt = idx.sides(xz, left, np.full(8, 3.5))
    assert lt.all() and not rt.any()


def test_an_asphalt_path_is_told_from_the_sidewalk_beside_it():
    xz = np.stack([np.arange(0.0, 300.0, 2.0), np.zeros(150)], axis=1)
    left, hw, s = np.tile([0.0, 1.0], (150, 1)), np.full(150, 4.0), xz[:, 0]
    path = np.array([[60.0, 8.0], [300.0, 8.0]])
    walk = np.array([[180.0, 10.0], [300.0, 10.0]])
    crossing = np.array([[20.0, -7.0], [20.0, -60.0]])  # another street's path
    lt, rt = SidewalkIndex([walk], [path, crossing]).path_sides(xz, left, hw, s)
    assert lt.alone[(s > 70) & (s < 170)].all() and lt.beside[s > 190].all()
    assert not lt.shift.any()
    wide = [np.array([[60.0, 12.0], [300.0, 12.0]])]  # its middle 8 m off the curb
    assert SidewalkIndex([], wide).path_sides(xz, left, hw, s)[0].shift[-1] == 4.5
    assert not (lt.alone | lt.beside)[s < 50].any() and not (rt.alone | rt.beside).any()
    # A walkway that wanders off, one far away, and one behind a sidewalk are not the road's.
    cases = (([[60.0, 6.0], [140.0, 25.0]], []), ([[60.0, 15.0], [300.0, 15.0]], []),
             ([[60.0, 13.0], [300.0, 13.0]], [walk + [-120.0, -3.0]]))  # fmt: skip
    for line, near in cases:
        got = SidewalkIndex(near, [np.array(line)]).path_sides(xz, left, hw, s)[0]
        assert not (got.alone | got.beside)[s < 178].any(), line
    # The strip widens for the path, the same on both sides, and the sidewalk moves outwards.
    no = np.zeros(150, bool)
    sec = RouteSection(~no, s > 100, no, np.full(150, 1.5), (lt, rt), s)
    assert not sec.walk_left[(s > 70) & (s < 170)].any() and sec.walk_left[s > 190].all()
    assert sec.path_left[s > 190] == pytest.approx(PATH_BESIDE_M) and not sec.path_right.any()
    assert sec.width()[0] == pytest.approx(section_width(1.5))
    assert sec.width()[-1] == pytest.approx(section_width(1.5) + PATH_BESIDE_M)


def test_bands_with_a_path():
    base = shapely.box(0, 0, 200, 8)
    beside, alone = shapely.box(100, 8, 200, 20), shapely.box(0, -20, 100, 0)
    out = urban_bands(base, shapely.Polygon(), paths={0.0: (beside, alone)})
    at = {k: (shapely.contains_xy(out[k], 150.0, 8 + 2.38 + 1.0),
              shapely.contains_xy(out[k], 150.0, 8 + 2.38 + PATH_BESIDE_M + 0.7),
              shapely.contains_xy(out[k], 50.0, -(2.38 + PATH_M - 0.2)),
              shapely.contains_xy(out[k], 50.0, 8 + 2.38 + 0.7))
          for k in ("walk", "path")}  # fmt: skip
    assert at == {"walk": (False, True, False, True), "path": (True, False, True, False)}
    for a, b in itertools.combinations(out.values(), 2):
        assert a.intersection(b).area < 0.05
    out = urban_bands(base, shapely.Polygon(), paths={3.0: (beside, alone)})  # a wide boulevard
    y = 8 + 2.38 + 3.0
    assert shapely.contains_xy(out["boulevard"], 150.0, y - 0.1)
    assert shapely.contains_xy(out["path"], 150.0, y + 0.1)
    for a, b in itertools.combinations(out.values(), 2):
        assert a.intersection(b).area < 0.05


def _straight(n: int = 120, hw: float = 4.0, shoulder: float = 1.0) -> RoadModel:
    s = np.arange(n, dtype=float)
    centre = np.stack([s, np.zeros(n), np.zeros(n)], axis=1)
    return RoadModel(s=s, centre=centre, half_width=hw, shoulder=shoulder, centre_line=False,
                     bridge=False)  # fmt: skip


def test_route_urban_section_meshes():
    n = 120
    urban = np.zeros(n, bool)
    urban[40:] = True
    walk_w = np.full(n, 1.5)
    model = _straight(n)
    model.shoulder = np.where(urban, section_width(walk_w), model.shoulder)
    sec = RouteSection(urban, urban, np.zeros(n, bool), walk_w)

    class Keep:  # the network's masks: a driveway curb cut at x = 80..86 on the left
        cut_left = np.zeros(n - 1, bool)
        cut_left[80:86] = True
        hard_right = np.zeros(n - 1, bool)  # concrete to the curb at a corner, x = 100..110
        hard_right[100:110] = True

    meshes = build_road_meshes(model, chunk_m=50.0, section=sec, keep=Keep())
    for key in ("curb", "boulevard", "sidewalk", "apron"):
        assert any(m is not None for m in meshes.urban[key]), key
    assert not any(m is not None for m in meshes.urban["path"])
    curb = np.concatenate([m.positions for m in meshes.urban["curb"] if m is not None])
    # The curb rises 150 mm over its sloped face, and only on the urban stretch.
    assert curb[:, 0].min() >= 39.0 and curb[:, 1].max() == pytest.approx(CURB_REVEAL_M)
    in_cut = (curb[:, 0] > 81.5) & (curb[:, 0] < 84.5) & (curb[:, 2] < 0)  # left = -z here
    assert in_cut.any() and curb[in_cut, 1].max() == pytest.approx(DEPRESSED_CURB_M)
    walk = np.concatenate([m.positions for m in meshes.urban["sidewalk"] if m is not None])
    corner = walk[walk[:, 2] > 0]  # a sidewalk on the left (-z) only, but for the corner
    assert corner[:, 0].min() == 100.0 and corner[:, 0].max() == 110.0
    grass = [m for m in meshes.urban["boulevard"] if m is not None]
    mid = [m.positions[m.triangles].mean(axis=1) for m in grass]
    mid = np.concatenate(mid)
    o = section_offsets(1.5)[0]
    strip = (mid[:, 2] > 4.0 + o[3]) & (mid[:, 2] < 4.0 + o[4])
    assert strip.any() and not ((mid[strip, 0] > 100) & (mid[strip, 0] < 110)).any()
    # No gravel on the urban stretch; the terrain meets the lifted outer edge.
    gravel = np.concatenate([m.positions for m in meshes.gravel if m is not None])
    assert gravel[:, 0].max() <= 41.0
    assert meshes.left_outer[60, 1] == pytest.approx(section_offsets(1.5)[1][-1])
    assert meshes.left_outer[10, 1] == pytest.approx(0.0)


def test_network_side_road_gets_curbs_and_sidewalks():
    """An urban residential street (sidewalks both sides) leaves an urban route at x = 100;
    the curb wraps round both corners (curb returns) and the sidewalk follows."""
    model = _straight(201, hw=4.0)
    urban = np.ones(len(model), bool)
    model.shoulder = np.full(len(model), float(section_width(1.5)))
    ways = [
        NetWay(
            1,
            tuple(range(1, 22)),
            np.stack([np.linspace(0, 200, 21), np.zeros(21)], 1),
            {"highway": "tertiary"},
        ),  # fmt: skip
        NetWay(
            2,
            (11, 100, 101),
            np.array([[100.0, 0.0], [100.0, -60.0], [100.0, -120.0]]),
            {"highway": "residential", "sidewalk": "both"},
        ),  # fmt: skip
    ]
    segs = {(a, a + 1) for a in range(1, 21)}

    class Ctx:
        def urban(self, xz, tags, hw=4.0, s=None):
            return np.ones(len(np.asarray(xz).reshape(-1, 2)), bool)

    net = build_network(
        model, ways, route_nodes=list(range(1, 22)), route_segments=segs,
        route_highway=["tertiary"] * len(model), dtm=lambda xz: np.zeros(len(xz)),
        options=NetworkOptions(radius_m=120.0), urban=Ctx(), route_urban=urban,
    )  # fmt: skip
    side = net.side_roads[0]
    assert side.shoulder == 0.0 and side.urban.all()
    assert {"gutter", "curb", "boulevard", "walk"} <= set(net.urban_bands)
    walk = net.urban_bands["walk"]
    assert walk.area > 2 * 1.4 * 80.0  # both sides of the street
    # Curb returns: the curb top reaches round the corner towards the route's edge.
    top = net.urban_bands["curb"]
    corner = shapely.Point(100.0 + 4.0 + 9.0, -4.0 - 9.0).buffer(9.0)
    assert top.intersects(corner)
    # The section is part of the paved (drivable, walled) area; its meshes come separately.
    assert net.paved.contains(walk.representative_point())
    names = {p.name for p in net.urban_pieces}
    assert any(n.startswith("1KERB_net") for n in names)
    assert any(n.startswith("1ROAD_sw_net") for n in names)
    ys = np.concatenate([p.mesh.positions[:, 1] for p in net.urban_pieces])
    assert ys.max() == pytest.approx(section_offsets(1.5)[1][-1], abs=0.01)
    assert not any(math.isnan(v) for v in ys)

    # A driveway's curb cut on the side road: every band is as high as the next one along
    # their shared edge, also where the curb starts and ends to drop (else: a hole there).
    mouth = shapely.box(95.0, -63.0, 98.5, -60.0)
    _, meshes = urban_section_meshes(net, mouth, NetworkOptions(radius_m=120.0))
    tri = np.concatenate([m.positions[m.triangles] for m in meshes])
    tri = tri[(np.abs(tri.mean(1) - [94.0, 0, -61.5]) < [5.0, 9.0, 9.0]).all(1)]
    polys = shapely.polygons(tri[:, :, [0, 2]])

    def height(x, z):
        k = int(np.flatnonzero(shapely.intersects_xy(polys, x, z))[0])
        a, b, c = tri[k]
        u = np.linalg.solve(np.array([(b - a)[[0, 2]], (c - a)[[0, 2]]]).T, [x - a[0], z - a[2]])
        return float(a[1] + u @ [b[1] - a[1], c[1] - a[1]])

    zs = np.arange(-65.0, -58.0, 0.05) + 0.003
    for o in section_offsets(1.5)[0][1:5]:
        x = 100.0 - side.model.half_width[0] - o
        step = [height(x - 1e-3, z) - height(x + 1e-3, z) for z in zs]
        assert np.abs(step).max() < 0.004, o
    top = 100.0 - side.model.half_width[0] - section_offsets(1.5)[0][2] - 0.05
    assert min(height(top, z) for z in zs) == pytest.approx(DEPRESSED_CURB_M, abs=0.005)

    # A sign on the boulevard stands on it, not on the terrain sunk under it.
    deep = net.on_islands(lambda xz: np.full(len(xz), -0.4))
    spot = net.urban_bands["boulevard"].representative_point()
    base = float(net.height(np.array([[spot.x, spot.y]]))[0])
    assert base < deep(np.array([[spot.x, spot.y]]))[0] < base + 0.3
    # Its driveway begins at the sidewalk's height, not in a dip down to the road's.
    house = shapely.box(76.0, -66.0, 86.0, -56.0)
    door = (np.array([86.05, -61.5]), np.array([1.0, 0.0]), 3.0)

    def ground(xz):
        inside = shapely.contains_xy(net.paved, xz[:, 0], xz[:, 1])
        return np.where(inside, 0.0, 0.2)

    res = build_driveways(net, [(house, "house", (door,))], ground, NetworkOptions(radius_m=120.0))
    assert len(res.driveways) == 1
    ys = np.concatenate([p.mesh.positions[:, 1] for p in res.pieces])
    assert ys.min() > 0.2


def test_oakville_sidewalks_fetch_filters_and_caches(tmp_path):
    calls = []

    def fake(url, params):
        calls.append(params)
        return {"features": [
            {"attributes": {"OBJECTID": 1, "ASSET_TYPE": "Sidewalk"},
             "geometry": {"paths": [[[-79.762, 43.4317], [-79.7623, 43.4319]]]}},
            {"attributes": {"OBJECTID": 3, "ASSET_TYPE": "Multi-use", "SURFACE_TYPE": "Asphalt"},
             "geometry": {"paths": [[[-79.761, 43.4317], [-79.7613, 43.4319]]]}},
            # "Concrete", but with a sidewalk (1) beside it: asphalt as well; alone it is not.
            {"attributes": {"OBJECTID": 4, "ASSET_TYPE": "Multi-use", "SURFACE_TYPE": "Concrete"},
             "geometry": {"paths": [[[-79.76198, 43.4317], [-79.76228, 43.4319]]]}},
            {"attributes": {"OBJECTID": 5, "ASSET_TYPE": "Multi-use", "SURFACE_TYPE": "Concrete"},
             "geometry": {"paths": [[[-79.7605, 43.4317], [-79.7608, 43.4319]]]}},
            {"attributes": {"OBJECTID": 2, "ASSET_TYPE": "Road Crossing"},
             "geometry": {"paths": [[[-79.762, 43.4317], [-79.7621, 43.4318]]]}},
        ]}  # fmt: skip

    box = (-79.7625, 43.4310, -79.7600, 43.4330)
    lines = fetch_sidewalks(OAKVILLE_SIDEWALKS, [box], cache_dir=tmp_path, get_json=fake)
    assert len(lines) == 4 and lines[0].shape == (2, 2)  # the road crossing is left out
    paths = []  # the path paved for bicycles, on its own
    assert len(fetch_sidewalks(OAKVILLE_SIDEWALKS, [box], cache_dir=tmp_path, offline=True,
                               paths=paths)) == 2  # fmt: skip
    assert [p[0, 0] for p in paths] == [-79.761, -79.76198]
    again = fetch_sidewalks(OAKVILLE_SIDEWALKS, [box], cache_dir=tmp_path, offline=True)
    assert len(calls) == 1 and np.allclose(again[0], lines[0])
    outside = (-80.5, 43.0, -80.4, 43.1)  # outside Oakville: never asked
    assert fetch_sidewalks(OAKVILLE_SIDEWALKS, [outside], cache_dir=tmp_path, get_json=fake) == []
    with pytest.raises(SourceError):
        fetch_sidewalks(OAKVILLE_SIDEWALKS, [(-79.70, 43.45, -79.69, 43.46)],
                        cache_dir=tmp_path, offline=True)  # fmt: skip
    assert "Open Government Licence - Town of Oakville" in OAKVILLE_SIDEWALKS.attribution


def test_sidewalks_and_urban_stretches_are_continuous():
    # Stations every 10 m over 1 km: gaps under 150 m between sidewalk runs are filled (the
    # user's Oakville check: "some sidewalks breaking/stopping"), unless OSM says there is
    # none there; stretches under 150 m that reach neither end are dropped; the ends stay.
    s = np.arange(0.0, 2000.0, 10.0)
    m = np.zeros(len(s), bool)
    m[0:30] = True  # 0-290 m, from the start
    m[40:70] = True  # a 100 m gap (300-390 m) before it: filled
    m[100:105] = True  # 50 m alone between long gaps: dropped
    m[197:] = True  # the last 30 m: reaches the end, kept
    out = smooth_runs(m, s, 150.0)
    assert out[:70].all() and not out[70:197].any() and out[197:].all()
    no = np.zeros(len(s), bool)
    no[33] = True  # sidewalk=no at 330 m: the gap stays
    held = smooth_runs(m, s, 150.0, fixed=no)
    assert not held[30:40].any() and held[40:70].all()
    # walk_sides: municipal lines found in pieces along an urban arterial -> one sidewalk.
    n = len(s)
    tags = [{"highway": "secondary"}] * n
    right = np.zeros(n, bool)
    for a in range(0, n, 12):
        right[a : a + 8] = True  # 80 m found, 40 m missed (a wide boulevard, a driveway)
    left, rr = walk_sides(tags, np.ones(n, bool), np.ones(n, bool), (np.zeros(n, bool), right), s)
    assert rr.all() and not left.any()
    # A short rural gap in a town road is filled; a short urban blip on a rural road dropped.
    urban = np.ones(n, bool)
    urban[50:58] = False
    assert smooth_runs(urban, s).all()
    assert not smooth_runs(~urban, s).any()


def test_far_probe_finds_a_sidewalk_behind_a_wide_boulevard_but_not_across_a_median():
    # A road along +X (half width 5 m), a municipal sidewalk 11 m beyond each edge.
    xs = np.arange(0.0, 200.0, 5.0)
    idx = SidewalkIndex([np.array([[0.0, 16.0], [200.0, 16.0]]),
                         np.array([[0.0, -16.0], [200.0, -16.0]])])  # fmt: skip
    xz = np.stack([xs, 0 * xs], 1)
    left_dir = np.tile([0.0, -1.0], (len(xs), 1))  # +X travel: left is -Z (north)
    hw = np.full(len(xs), 5.0)
    left, right = idx.sides(xz, left_dir, hw)
    assert left.all() and right.all()
    left, right = idx.sides(xz, left_dir, hw, far=(False, True))  # left is the median
    assert not left.any() and right.all()


def test_route_meshes_with_a_path():
    """Asphalt next to the boulevard, concrete outside it, and no gap or overlap up to the
    outer edge, also where the path begins (s = 60) and the sidewalk ends (s = 90)."""
    n = 120
    model = _straight(n)
    on = np.arange(n) >= 60
    walk = np.arange(n) < 90
    no = np.zeros(n, bool)
    paths = (PathSide(on & walk, on & ~walk, np.where(on, 3.0, 0.0)),
             PathSide(no, no, np.zeros(n)))  # fmt: skip
    sec = RouteSection(~no, walk, no, np.full(n, 1.5), paths, model.s)
    model.shoulder = sec.width()
    masks = SimpleNamespace()  # a curbed road has no gravel, which only a masked one may lack
    masks.hard_right = np.arange(n - 1) < 10  # a corner's boulevard is paved
    urban = build_road_meshes(model, chunk_m=50.0, section=sec, keep=masks).urban

    def area(key: str) -> shapely.Geometry:
        return shapely.union_all(np.concatenate([
            shapely.polygons(m.positions[:, [0, 2]][m.triangles])
            for m in urban[key] if m is not None]))  # fmt: skip

    def width(geom, x: float) -> float:  # on the left (-z)
        return geom.intersection(shapely.LineString([(x, 0), (x, -30)])).length

    path, concrete = area("path"), area("sidewalk")
    assert width(path, 30.5) == 0 and width(concrete, 30.5) == pytest.approx(1.5, abs=0.01)
    assert width(path, 75.5) == pytest.approx(PATH_BESIDE_M, abs=0.01)
    assert width(concrete, 75.5) == pytest.approx(1.5, abs=0.01)
    assert width(path, 110.5) == pytest.approx(PATH_M, abs=0.01) and width(concrete, 110.5) == 0
    # What trees and lamps keep off is what is paved there.
    paved, off = path.union(concrete), shapely.union_all(route_walks(model, sec, masks))
    assert off.symmetric_difference(paved).area < 0.02 * paved.area
    everything = [area(k) for k in ("curb", "boulevard", "sidewalk", "path")]
    for x in (30.5, 59.5, 61.5, 75.5, 88.5, 89.5, 90.5, 110.5):
        outer = float(np.interp(x, model.s, model.shoulder))
        assert sum(width(g, x) for g in everything) == pytest.approx(outer, abs=0.02), x


def test_a_main_street_is_paved_from_the_curb_and_its_side_street_keeps_the_grass():
    """Shops along the first half of the route (its left, -z): there the boulevard is concrete
    in the route's ribbon; the residential side street away from them has its grass."""
    model = _straight(201)
    model.shoulder = np.full(len(model), float(section_width(1.5)))
    every = np.ones(len(model), bool)
    ways = [
        NetWay(1, tuple(range(1, 22)), np.stack([np.linspace(0, 200, 21), np.zeros(21)], 1),
               {"highway": "tertiary"}),
        NetWay(2, (18, 100, 101), np.array([[170.0, 0.0], [170.0, -60.0], [170.0, -120.0]]),
               {"highway": "residential", "sidewalk": "both"}),
    ]  # fmt: skip

    class Ctx:
        def urban(self, xz, tags, hw=4.0, s=None):
            return np.ones(len(np.asarray(xz).reshape(-1, 2)), bool)

    grey = np.array([120, 120, 118, 118], np.uint8)
    front = PavedFront([(x, -14.0) for x in range(0, 101, 9)], None,
                       lambda p: classify(np.tile(grey, (len(p), 1))))  # fmt: skip
    net = build_network(
        model, ways, route_nodes=list(range(1, 22)),
        route_segments={(a, a + 1) for a in range(1, 21)},
        route_highway=["tertiary"] * len(model), dtm=lambda xz: np.zeros(len(xz)),
        options=NetworkOptions(radius_m=120.0), urban=Ctx(), route_urban=every, front=front,
    )  # fmt: skip
    left = np.asarray(net.masks.front_left)
    assert left[10:95].all() and not left[145:].any()
    assert net.urban_bands["boulevard"].area > 2 * 1.5 * 60  # the side street's
    sec = RouteSection(every, every, every, np.full(len(model), 1.5))
    urban = build_road_meshes(model, chunk_m=50.0, section=sec, keep=net.masks).urban

    def shows(key: str, x: float, z: float) -> bool:
        return any(shapely.intersects_xy(shapely.polygons(m.positions[:, [0, 2]][m.triangles]),
                                         x, z).any() for m in urban[key] if m is not None)

    z = -(4.0 + float(np.mean(section_offsets(1.5)[0][3:5])))
    assert shows("front", 50.0, z) and not shows("boulevard", 50.0, z)
    assert shows("boulevard", 150.0, z) and not shows("front", 150.0, z)
    (strip,) = route_fronts(model, net.masks)[:1]
    assert strip.contains(shapely.Point(50.0, z))
