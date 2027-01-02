"""The road network around the route (geometry.network, geometry.roundabouts): meshing, the
height field, Ontario widths and corner radii, junction control, roundabouts, driveways,
the real run-up / run-off and the terrain and wall hooks."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import shapely

from driftmaps.build import _bridge_beyond
from driftmaps.geo.project import LocalProjection
from driftmaps.geo.router import Route, RouteEdge, SnappedPin, route_continuations
from driftmaps.geometry import network
from driftmaps.geometry.barriers import ScenePiece
from driftmaps.geometry.network import (
    CORNER_RADIUS_M,
    CentreLine,
    HeightField,
    NetNode,
    NetWay,
    NetworkOptions,
    PlaneZone,
    _corner_fill,
    _over_ground,
    _own_crossings,
    build_driveways,
    build_network,
    corner_radius,
    mesh_polygon,
    side_road_width,
    triangulate,
    way_kind,
)
from driftmaps.geometry.road import RoadModel, build_road_meshes
from driftmaps.geometry.street_items import (
    MAILBOX,
    SIGN_CHEVRON_RIGHT,
    SIGN_KEEP_RIGHT,
    SIGN_ROUNDABOUT_AHEAD,
    SIGN_STOP,
    SIGN_YIELD,
)
from driftmaps.geometry.surface_check import TriangleField
from driftmaps.geometry.terrain import TerrainExtra, TerrainOptions, build_terrain
from driftmaps.geometry.walls import wall_lines

OPTS = NetworkOptions(radius_m=120.0)


def _model(xz: np.ndarray, hw: float = 3.5, y=None) -> RoadModel:
    seg = np.linalg.norm(np.diff(xz, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = int(math.ceil(s[-1]))
    t = np.linspace(0.0, s[-1], n + 1)
    pts = np.stack([np.interp(t, s, xz[:, 0]), np.interp(t, s, xz[:, 1])], axis=1)
    yy = np.zeros(len(t)) if y is None else y(pts)
    centre = np.stack([pts[:, 0], yy, pts[:, 1]], axis=1)
    return RoadModel(
        s=t, centre=centre, half_width=hw, shoulder=1.0, centre_line=True, bridge=False
    )


def flat(xz: np.ndarray) -> np.ndarray:
    return np.zeros(len(np.asarray(xz).reshape(-1, 2)))


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def test_way_kinds_and_widths():
    assert way_kind({"highway": "residential"}) == "road"
    assert way_kind({"highway": "service", "service": "driveway"}) == "driveway"
    assert way_kind({"highway": "service", "access": "private"}) == "driveway"
    assert way_kind({"highway": "service", "service": "parking_aisle"}) == ""
    assert way_kind({"highway": "track", "surface": "gravel"}) == ""
    assert way_kind({"highway": "secondary", "junction": "roundabout"}) == "ring"
    assert way_kind({"highway": "footway"}) == ""
    # OSM width wins, then lanes x the North American lane width, then the Ontario default.
    assert side_road_width({"highway": "tertiary", "width": "8"}) == 8.0
    assert side_road_width({"highway": "secondary", "lanes": "2"}) == pytest.approx(6.8)
    assert side_road_width({"highway": "tertiary"}) == pytest.approx(6.7)
    assert side_road_width({"highway": "tertiary", "oneway": "yes"}) == pytest.approx(4.8)
    # Corner radius: that of the lower class at the corner.
    assert corner_radius("primary", "residential") == CORNER_RADIUS_M["residential"]
    assert corner_radius("service", "primary") == CORNER_RADIUS_M["service"]


def test_triangulate_covers_polygons_and_shares_edges():
    a = shapely.Polygon([(0, 0), (10.3, 0), (10.3, 7.1), (0, 7.1)])
    b = shapely.Point(10.3, 3.5).buffer(4.0).difference(a)  # shares a's right edge
    for poly in (a, b):
        v, t = triangulate(poly, 3.0)
        e1, e2 = v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]
        area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum()
        assert area == pytest.approx(poly.area, rel=1e-6)
    # Vertices on the shared edge are the same on both sides (no T-junction cracks).
    va, _ = triangulate(a, 3.0)
    vb, _ = triangulate(b, 3.0)
    on_a = {tuple(np.round(p, 6)) for p in va if abs(p[0] - 10.3) < 1e-9 and 0.0 < p[1] < 7.1}
    on_b = {tuple(np.round(p, 6)) for p in vb if abs(p[0] - 10.3) < 1e-9 and 0.0 < p[1] < 7.1}
    assert on_a == on_b and len(on_a) >= 4


def test_mesh_polygon_faces_up_on_the_height_field():
    poly = shapely.Polygon([(0, 0), (12, 0), (12, 6), (0, 6)])
    mesh = mesh_polygon(poly, lambda xz: 0.1 * np.asarray(xz)[:, 0], cell_m=3.0, lift=0.02)
    p = mesh.positions
    assert np.allclose(p[:, 1], 0.1 * p[:, 0] + 0.02)
    tri = mesh.triangles
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    assert (n[:, 1] > 0).all()


def test_height_field_meets_the_route_and_blends_out():
    route = CentreLine(np.array([[-50.0, 0.0], [50.0, 0.0]]), np.array([2.0, 2.0]), 4.5)
    side = CentreLine(np.array([[0.0, 0.0], [0.0, 60.0]]), np.array([2.0, 5.0]), 3.0)
    h = HeightField([route], [side])
    # On the route's footprint (asphalt + shoulder): exactly the route's height.
    assert h(np.array([[10.0, 4.4], [-30.0, -4.0]])) == pytest.approx([2.0, 2.0])
    # Far out on the side road: its own profile.
    assert h(np.array([[0.0, 60.0]]))[0] == pytest.approx(5.0, abs=1e-6)
    # Continuous in between (no step at the blend's edge).
    zs = np.linspace(4.5, 12.0, 200)
    y = h(np.stack([np.zeros_like(zs), zs], axis=1))
    assert np.abs(np.diff(y)).max() < 0.05
    # A roundabout plane rules inside its disc.
    z = PlaneZone(np.array([200.0, 0.0]), 25.0, 7.0, np.array([0.02, 0.0]))
    hp = HeightField([], [], [z])
    assert hp(np.array([[210.0, 5.0]]))[0] == pytest.approx(7.2)


@pytest.mark.parametrize(
    ("route", "side", "court"),
    [
        # Made-up streets, found by building thousands at random. The strips under the joints:
        # a neck of no width in them, and corners a rounding error apart.
        ([(-100, 0), (0, 0), (100, 0)], [(0, 0), (-35, 37), (-77, 44)], True),
        ([(-100, 0), (0, 0), (100, 0)], [(0, 0), (12, 34), (22, 54)], True),
        ([(95.48, 29.74), (0, 0), (-95.48, -29.74)], [(0, 0), (-4.48, -38.74), (-8.97, -77.48)],
         False),
        # The corner's curb return against the roads it rounds off.
        ([(-100, 0), (0, 0), (100, 0)], [(0, 0), (17, 16), (32, 20)], True),
    ],
)  # fmt: skip
def test_near_coincident_outlines_do_not_stop_the_build(route, side, court):
    tags = {"highway": "residential", "name": "Main Street"}
    route, side = np.array(route, float), np.array(side, float)
    model = _model(route)
    net = build_network(
        model,
        [NetWay(1, (1, 2, 3), route, tags), NetWay(2, (2, 4, 5), side, {**tags, "name": "Court"})],
        nodes=[NetNode(5, tuple(side[-1]), {"highway": "turning_circle"})] if court else [],
        route_nodes=[1, 2, 3], route_segments={(1, 2), (2, 3)},
        route_highway=["residential"] * len(model), dtm=flat, options=OPTS,
    )  # fmt: skip
    # 6 cm of asphalt under the outlines, not all of the street (a strip that crosses itself).
    seam = [p.mesh for p in net.pieces if p.name.startswith("seam_net")]
    t = np.concatenate([m.positions[m.triangles][:, :, [0, 2]] for m in seam])
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    assert 5.0 < 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() < 40.0


# --------------------------------------------------------------------------------------------
# A T-junction: a residential street off a tertiary route
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def t_junction():
    model = _model(np.array([[-200.0, 0.0], [200.0, 0.0]]))
    ways = [
        NetWay(
            1,
            (1, 2, 3, 4, 5),
            np.array([[-200, 0], [-100, 0], [0, 0], [100, 0], [200, 0.0]]),
            {"highway": "tertiary", "lanes": "2"},
        ),  # fmt: skip
        NetWay(
            2,
            (3, 10, 11),
            np.array([[0, 0], [0, 60], [0, 110.0]]),
            {"highway": "residential", "lanes": "2"},
        ),  # fmt: skip
    ]
    net = build_network(
        model,
        ways,
        [],
        route_nodes={1, 2, 3, 4, 5},
        route_segments={(1, 2), (2, 3), (3, 4), (4, 5)},
        route_highway=["tertiary"] * len(model),
        dtm=lambda xz: 0.03 * np.asarray(xz).reshape(-1, 2)[:, 1],
        options=OPTS,
    )
    return model, net


def test_side_road_is_built_with_its_own_profile(t_junction):
    model, net = t_junction
    assert len(net.side_roads) == 1
    sr = net.side_roads[0]
    assert sr.start == ("route", 3) and sr.end[0] == "end"
    assert sr.length == pytest.approx(110.0, abs=1.0)
    # Pinned to the route at the junction, then climbing the 3 % DTM slope.
    assert sr.model.centre[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert sr.model.centre[-1, 1] == pytest.approx(3.3, abs=0.2)
    assert sr.model.half_width[50] == pytest.approx(3.0)  # 2 lanes x 3.0 m (residential)
    assert net.stats["side_road_km"] == pytest.approx(0.11, abs=0.002)


def test_junction_mouth_fillets_and_route_masks(t_junction):
    model, net = t_junction
    (j,) = net.junctions
    assert j.radius == CORNER_RADIUS_M["residential"]
    # Two corner fillets of radius R: area 2 (R^2 - pi R^2 / 4).
    r = j.radius
    assert j.fillets.area == pytest.approx(2 * (r * r - math.pi * r * r / 4), rel=0.08)
    # The route's right shoulder (z > 0 is its right: it runs east) is gone across the mouth,
    # the left one stays; its right edge line too. Nothing is hidden.
    i = model.index_at(200.0)
    assert not net.masks.shoulder_right[i] and net.masks.shoulder_left[i]
    assert not net.masks.edge_right[i] and net.masks.edge_left[i]
    assert net.masks.shoulder_right[model.index_at(150.0)]
    assert not net.masks.hidden.any()
    # The mouth is paved: the fillets and the removed shoulder are in the network's area.
    assert net.paved.contains(shapely.Point(4.0, 5.0))


def test_stop_bar_and_sign_on_the_minor_approach(t_junction):
    _, net = t_junction
    stops = [it for it in net.planned_items if it.kind == SIGN_STOP]
    assert len(stops) == 1  # the route (tertiary) has the right of way
    (stop,) = stops
    x, z = stop.xz
    # Drivers come up the street northwards (-z): the sign is on their right (east, +x),
    # beyond the asphalt edge, near the mouth, and faces them (south, +z).
    assert x > 3.0 + 2.0 and 5.0 < z < 20.0
    assert stop.facing == pytest.approx((0.0, 1.0), abs=1e-3)
    paint = [p for p in net.pieces if p.material == "paint_white"]
    assert paint, "a stop bar"


def test_network_footprint_and_terrain_hole(t_junction):
    model, net = t_junction
    roads = build_road_meshes(model, keep=net.masks)
    st, outer = net.terrain_stations()
    extra = TerrainExtra(net.footprint, net.edge_points, st, outer, net.masks.hidden)
    opts = TerrainOptions(rings=((25.0, 2.0), (150.0, 6.0)), near_m=150.0)
    ter = build_terrain(
        model, roads.left_outer, roads.right_outer, lambda p, far: flat(p), opts, extra
    )
    cent = ter.points[ter.triangles].mean(axis=1)
    inside = shapely.contains_xy(net.footprint.buffer(-0.05), cent[:, 0], cent[:, 1])
    assert not inside.any()
    # The network's edge points are in the terrain (it joins the side road exactly).
    pts = {tuple(np.round(p, 4)) for p in ter.points[ter.is_edge]}
    assert sum(tuple(np.round(p[[0, 2]], 4)) in pts for p in net.edge_points) > 0.9 * len(
        net.edge_points
    )


def test_wall_corridor_includes_the_side_road(t_junction):
    _, net = t_junction
    corridor = net.corridor(4.0)
    assert corridor.contains(shapely.Point(0.0, 100.0))
    assert not corridor.contains(shapely.Point(0.0, 120.0))  # a wall closes its far end


# --------------------------------------------------------------------------------------------
# A roundabout with four two-way legs
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def roundabout():
    r = 18.0
    ang = np.radians(np.arange(0, 360, 22.5))  # 16 ring nodes, CCW seen from above (north up)
    ring = np.stack([r * np.cos(ang), -r * np.sin(ang)], axis=1)  # AC: z = -north
    ring_ids = list(range(100, 116))
    west, south, east, north = 108, 112, 100, 104  # 180, 270, 0, 90 degrees
    path = [108, 109, 110, 111, 112, 113, 114, 115, 100]  # west -> south -> east (CCW)
    ways = [
        NetWay(1, (1, west), np.array([[-160.0, 0.0], ring[8]]), {"highway": "secondary"}),
        NetWay(2, (east, 2), np.array([ring[0], [160.0, 0.0]]), {"highway": "secondary"}),
        NetWay(3, (north, 3), np.array([ring[4], [0.0, -140.0]]), {"highway": "tertiary"}),
        NetWay(4, (south, 4), np.array([ring[12], [0.0, 140.0]]), {"highway": "tertiary"}),
        NetWay(
            9,
            (*ring_ids, ring_ids[0]),
            np.vstack([ring, ring[:1]]),
            {"highway": "secondary", "junction": "roundabout"},
        ),  # fmt: skip
    ]
    arc = np.array([ring[k - 100] for k in path])
    xz = np.vstack([[[-160.0, 0.0]], arc, [[160.0, 0.0]]])
    model = _model(xz, hw=3.5, y=lambda p: 0.01 * p[:, 0])
    route_nodes = {1, 2, *path}
    segs = {
        tuple(sorted(p)) for p in [(1, west), (east, 2), *zip(path[:-1], path[1:], strict=True)]
    }
    net = build_network(
        model,
        ways,
        [],
        route_nodes=route_nodes,
        route_segments=segs,
        route_highway=["secondary"] * len(model),
        dtm=lambda p: 0.01 * np.asarray(p).reshape(-1, 2)[:, 0],
        options=OPTS,
    )
    return model, net


def test_roundabout_is_found_and_the_route_settles_on_its_plane(roundabout):
    model, net = roundabout
    (rb,) = net.roundabouts
    assert rb.radius == pytest.approx(18.0, abs=0.1)
    assert np.allclose(rb.centre, 0.0, atol=0.1)
    assert rb.island_r < rb.inner_r < rb.radius < rb.outer_r < rb.zone_r
    # The route's ribbon is replaced inside the zone, and sits on the plane there.
    m = net.model
    assert net.masks.hidden.any()
    inside = np.linalg.norm(m.centre[:, [0, 2]] - rb.centre, axis=1) < rb.zone_r - 1.0
    assert np.allclose(m.centre[inside, 1], rb.zone.height(m.centre[inside][:, [0, 2]]), atol=1e-6)


def test_roundabout_islands_signs_and_markings(roundabout):
    _, net = roundabout
    # Central island (with its apron) + one teardrop splitter per two-way leg.
    assert len(net.islands) == 5
    kinds = [it.kind for it in net.planned_items]
    assert kinds.count(SIGN_YIELD) >= 4
    assert kinds.count(SIGN_CHEVRON_RIGHT) == 4
    assert kinds.count(SIGN_KEEP_RIGHT) == 4
    assert kinds.count(SIGN_ROUNDABOUT_AHEAD) >= 2
    # Chevron boards stand on the central island and face out towards their entry.
    (rb,) = net.roundabouts
    for it in net.planned_items:
        if it.kind == SIGN_CHEVRON_RIGHT:
            v = np.asarray(it.xz) - rb.centre
            assert np.linalg.norm(v) < rb.island_r
            assert float(np.dot(v / np.linalg.norm(v), it.facing)) > 0.99
    # They stand on the raised island's top, not in it on the terrain hidden under it.
    on_top = net.on_islands(lambda xz: np.full(len(xz), -0.4))
    for it in net.street_items(on_top):
        if it.kind in (SIGN_CHEVRON_RIGHT, SIGN_KEEP_RIGHT):
            road = float(net.height(np.array([[it.position[0], it.position[2]]]))[0])
            assert it.position[1] >= road + 0.14, it
    c = np.array([[rb.centre[0], rb.centre[1]]])
    assert on_top(c)[0] > float(net.height(c)[0]) + 1.0  # the mound
    assert on_top(c + [200.0, 0.0])[0] == -0.4
    names = {p.name[:9] for p in net.pieces}
    assert {"1ROAD_apr", "1GRASS_is", "1KERB_cur", "paint_whi"} <= names  # curbs: KERB
    # Hidden walls inside every island.
    assert len(net.island_walls) == 5


# --------------------------------------------------------------------------------------------
# Driveways
# --------------------------------------------------------------------------------------------


def test_inferred_rural_driveway_with_mailbox(t_junction):
    model, net = t_junction
    house = shapely.Polygon([(60, -40), (75, -40), (75, -30), (60, -30)])  # north of the road
    res = build_driveways(net, [(house, "house")], flat, OPTS)
    assert res.stats["driveways_inferred"] == 1
    (d,) = res.driveways
    assert d.rural and d.road == -1
    assert d.normal == pytest.approx((0.0, -1.0), abs=1e-6)  # away from the road, north
    assert d.polygon.distance(house) < 0.1 and not d.polygon.intersects(house.buffer(-0.1))
    (mb,) = res.items
    assert mb.kind == MAILBOX
    # Right of the mouth seen from the road looking up the driveway (north): east.
    assert mb.xz[0] > d.mouth[0] + 2.0
    assert mb.facing == pytest.approx((0.0, 1.0), abs=1e-6)  # facing the road
    i = model.index_at(200.0 + float(d.mouth[0]))
    assert not net.masks.edge_left[i]  # the edge line is cut across the mouth
    assert res.masks_changed
    # A house that already has a driveway gets no second one.
    again = build_driveways(net, [(house, "house"), (house.buffer(-2), "house")], flat, OPTS)
    assert again.stats["driveways_inferred"] == 1


def test_a_bigger_roads_centre_line_runs_across_the_route_and_past_a_parking_lot():
    model = _model(np.array([[-150.0, 0.0], [150.0, 0.0]]))
    ways = [
        NetWay(1, (1, 2, 3), np.array([[-150, 0], [0, 0], [150, 0.0]]),
               {"highway": "residential", "lanes": "2"}),
        NetWay(2, (8, 7, 2, 10, 11), np.array([[0, -110], [0, -55], [0, 0], [0, 55], [0, 110.0]]),
               {"highway": "secondary", "lanes": "2"}),
        # A parking lot's entrance and a street.
        NetWay(3, (10, 20), np.array([[0, 55], [40, 62.0]]), {"highway": "service"}),
        NetWay(4, (7, 21), np.array([[0, -55], [10, -100.0]]), {"highway": "residential"}),
    ]  # fmt: skip
    net = build_network(
        model, ways, [], route_nodes={1, 2, 3}, route_segments={(1, 2), (2, 3)},
        route_highway=["residential"] * len(model), dtm=flat, options=OPTS,
    )  # fmt: skip
    across = shapely.union_all(net.turn_paint)  # (the map check's: it belongs there)
    assert across.contains(shapely.Point(0.0, 0.0)) and across.bounds[2] < 1.0
    yellow = [p.mesh for p in net.pieces if p.material == "paint_yellow"]
    mid = np.concatenate([m.positions[m.triangles].mean(axis=1) for m in yellow])

    def longest_gap(z0, z1):
        z = np.sort(mid[(np.abs(mid[:, 0]) < 1.0) & (mid[:, 2] > z0) & (mid[:, 2] < z1)][:, 2])
        return np.diff([z0, *z, z1]).max()

    assert longest_gap(-5, 5) < 3.0
    assert longest_gap(45, 100) < 3.0  # past the entrance too
    assert longest_gap(-70, -45) > 3.0  # a street's mouth interrupts it


def test_a_driveway_lies_on_the_gravel_it_crosses(t_junction):
    """Also where the shoulder is wider than the road's own (a junction's corner, a cul-de-sac):
    it hung over the gravel there, a step for the wheels."""
    _, net = t_junction
    wide = shapely.box(55, -7.5, 85, -4.0)
    net = dataclasses.replace(net, polygons={**net.polygons, "gravel": wide})
    house = shapely.Polygon([(60, -40), (75, -40), (75, -30), (60, -30)])

    def slope(xz):
        return -0.15 * np.asarray(xz)[:, 1]  # up from the road

    res = build_driveways(net, [(house, "house")], slope, OPTS)
    p = np.concatenate([q.mesh.positions[q.mesh.triangles] for q in res.pieces])
    mid = p.mean(axis=1)
    over = mid[shapely.contains_xy(wide, mid[:, 0], mid[:, 2])]
    assert len(over) and np.abs(over[:, 1] - slope(over[:, [0, 2]])).max() < 0.03
    far = p.reshape(-1, 3)[p.reshape(-1, 3)[:, 2] < -10]
    assert (far[:, 1] > slope(far[:, [0, 2]]) + 0.05).all()


def test_a_driveway_lies_over_the_gravel_as_built(t_junction):
    """The gravel's triangles are coarser than the ground: it came through the asphalt. Also
    right beside the end of a sidewalk, where the driveway stood 0.2 m over it."""
    _, net = t_junction
    wide = shapely.box(55, -7.5, 85, -4.0)
    built = mesh_polygon(wide, lambda xz: np.full(len(xz), 0.05), cell_m=6.0, seg_m=4.0)
    walk = shapely.box(55, -9.5, 66.5, -7.5)
    net = dataclasses.replace(net, polygons={**net.polygons, "gravel": wide},
                              urban_bands={"walk": walk},
                              pieces=[ScenePiece("1GRAVEL_net000", "gravel", built)])  # fmt: skip
    house = shapely.Polygon([(60, -40), (75, -40), (75, -30), (60, -30)])

    def ground(xz):  # the sidewalk lies 0.2 m higher
        return np.where(shapely.contains_xy(walk, *np.asarray(xz)[:, :2].T), 0.2, 0.0)

    res = build_driveways(net, [(house, "house")], ground, OPTS)
    p = np.concatenate([q.mesh.positions[q.mesh.triangles] for q in res.pieces])
    mid = p.mean(axis=1)
    over = mid[shapely.contains_xy(wide, mid[:, 0], mid[:, 2])][:, 1]
    assert len(over) and over.min() > 0.05 + 0.005 and over.max() < 0.05 + 0.03


def test_a_driveway_lies_flat_on_a_narrow_shoulder_too(t_junction):
    """A small street's shoulder is no wider than the slivers beside a sidewalk, and may begin
    where one ends: the driveway hung up to 0.1 m over it."""
    _, net = t_junction
    strip = shapely.box(30, -4.35, 85, -4.0)
    built = mesh_polygon(strip, flat, cell_m=6.0, seg_m=4.0)
    net = dataclasses.replace(net, polygons={**net.polygons, "gravel": strip},
                              urban_bands={"walk": shapely.box(25, -6.0, 45, -4.2)},
                              pieces=[ScenePiece("1GRAVEL_net000", "gravel", built)])  # fmt: skip
    house = shapely.Polygon([(60, -40), (75, -40), (75, -30), (60, -30)])

    def ground(xz):  # up from the road, steeply
        return np.clip(-0.4 * (np.asarray(xz)[:, 1] + 4.35), 0.0, 1.0)

    res = build_driveways(net, [(house, "house")], ground, OPTS)
    t = np.concatenate([q.mesh.positions[q.mesh.triangles] for q in res.pieces])
    field = TriangleField(t.reshape(-1, 3), np.arange(len(t) * 3).reshape(-1, 3))
    x, z = np.meshgrid(np.arange(55, 85, 0.1), np.arange(-4.33, -4.0, 0.05))
    y = field.heights(np.c_[x.ravel(), z.ravel()], np.zeros(x.size), 1.0, 1.0)
    y = y[np.isfinite(y)]
    assert len(y) > 50 and y.min() > 0.005 and y.max() < 0.03


def test_two_driveways_never_lie_in_each_other(t_junction):
    _, net = t_junction
    xz = [[(60, -4), (60, -30)], [(63, -4), (63, -30)]]
    ways = [NetWay(90 + i, (), np.array(p, float), {"highway": "service", "service": "driveway"})
            for i, p in enumerate(xz)]  # fmt: skip
    res = build_driveways(dataclasses.replace(net, driveway_ways=ways), [], flat, OPTS)
    a, b = (d.polygon for d in res.driveways)
    assert a.intersection(b).area > 5.0
    p = np.concatenate([q.mesh.positions[q.mesh.triangles] for q in res.pieces])[:, :, [0, 2]]
    u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    built = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    assert built == pytest.approx(a.union(b).area, abs=0.2)


def test_no_ground_comes_through_a_driveway():
    def ridge(xz):  # 25 cm high, 1 m wide, between the vertices of a 3 m grid
        return 0.25 * np.clip(1.0 - np.abs(np.asarray(xz)[:, 0] - 4.5) / 0.5, 0.0, 1.0)

    poly = shapely.box(0, 0, 9, 9)
    mesh = mesh_polygon(poly, flat, cell_m=3.0, seg_m=3.0, lift=0.06)
    (none, up) = _over_ground([None, mesh], ridge, lambda xz: np.ones(len(xz)))
    assert none is None and np.array_equal(up.triangles, mesh.triangles)
    tri = up.positions[up.triangles]
    for w in ([1, 1, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]):
        q = np.einsum("j,tjc->tc", np.array(w) / sum(w), tri)
        assert (q[:, 1] > ridge(q[:, [0, 2]])).all()
    # What lies on a road's shoulder stays where it is.
    (same,) = _over_ground([mesh], ridge, lambda xz: np.zeros(len(xz)))
    assert np.allclose(same.positions, mesh.positions)


def test_no_driveway_opens_the_side_of_a_bridge(t_junction):
    model, net = t_junction
    xz = net.model.centre[:, [0, 2]]
    house = shapely.Polygon([(60, -40), (75, -40), (75, -30), (60, -30)])
    span = (xz[:, 0] > 40) & (xz[:, 0] < 100)
    over = dataclasses.replace(net, model=dataclasses.replace(net.model, bridge=span))
    res = build_driveways(over, [(house, "house")], flat, OPTS)
    assert res.driveways == [] and res.skipped["bridge"] == 1
    # Nor a mapped one: it passes below, or its end is a little off.
    way = NetWay(9, (90, 91), np.array([[70.0, -4.0], [70.0, -40.0]]), {"highway": "service"})
    for n, count in ((net, 1), (over, 0)):
        with_way = dataclasses.replace(n, driveway_ways=[way])
        assert len(build_driveways(with_way, [], flat, OPTS).driveways) == count


def test_two_widths_of_one_street_meet_without_a_jog():
    model = _model(np.array([[-200.0, 0.0], [200.0, 0.0]]))
    street = {"highway": "residential", "name": "Bend Street"}
    ways = [
        NetWay(1, (1, 2, 3), np.array([[-200, 0], [0, 0], [200, 0.0]]), {"highway": "tertiary"}),
        NetWay(2, (2, 10), np.array([[0, 0], [0, 80.0]]), {**street, "width": "6"}),
        NetWay(3, (10, 11), np.array([[0, 80], [0, 160.0]]), {**street, "width": "9"}),
        NetWay(4, (10, 12), np.array([[0, 80], [70, 80.0]]), {"highway": "residential"}),
    ]
    net = build_network(model, ways, route_nodes={1, 2, 3}, route_segments={(1, 2), (2, 3)},
                        dtm=flat, options=OPTS)  # fmt: skip
    a, b = (next(r for r in net.side_roads if set(r.way_ids.tolist()) == {k}) for k in (2, 3))
    at_a, at_b = (r.model.half_width[-1 if r.end == ("road", 10) else 0] for r in (a, b))
    assert at_a == pytest.approx(at_b) == pytest.approx(3.75, abs=0.05)
    for r in (a, b):
        assert np.abs(np.diff(r.model.half_width) / np.diff(r.model.s)).max() < 0.12
    assert a.model.half_width.min() == pytest.approx(3.0)
    assert b.model.half_width.max() == pytest.approx(4.5)


def test_the_strip_beside_a_window_street_is_not_paved():
    """A narrow street that leaves an intersection and runs on beside the main road."""
    main = shapely.LineString([(-60, 0), (60, 0)]).buffer(5.9, cap_style="flat")
    lane = shapely.LineString([(0, 0), (6, 14), (12, 18), (45, 18)]).buffer(2.2, cap_style="flat")
    roads = main.union(lane)
    fill = _corner_fill(roads, np.zeros(2), 12.0, True)
    assert not fill.intersects(shapely.box(18, 9, 40, 13))  # the grass between them stays
    assert fill.area < 60
    # A plain crossroads keeps its full corner radius.
    cross = main.union(shapely.LineString([(0, -60), (0, 60)]).buffer(4, cap_style="flat"))
    fill = _corner_fill(cross, np.zeros(2), 12.0, True)
    assert fill.area == pytest.approx(4 * (1 - math.pi / 4) * 144, rel=0.05)


# --------------------------------------------------------------------------------------------
# Run-up and run-off on the real roads
# --------------------------------------------------------------------------------------------


def test_route_continuations_follow_the_road_and_turn_at_a_t():
    proj = LocalProjection(43.0, -80.0)
    xy = {
        1: (0.0, 0.0), 2: (100.0, 0.0), 3: (200.0, 0.0),  # the route, eastwards
        4: (300.0, 5.0), 5: (400.0, 10.0), 6: (300.0, 100.0),  # beyond B: on, or a side road
        7: (0.0, 80.0), 8: (0.0, -80.0),  # behind A: a T, bigger road to the north
    }  # fmt: skip

    def ll(*ids):
        return proj.from_xy(np.array([xy[i] for i in ids]))

    class W:
        def __init__(self, wid, nodes, tags):
            self.id, self.nodes, self.tags = wid, nodes, tags
            self.lonlat = ll(*nodes)

    ways = [
        W(1, (1, 2, 3, 4, 5), {"highway": "tertiary", "name": "Main"}),
        W(2, (4, 6), {"highway": "secondary", "name": "Side"}),
        W(3, (7, 1), {"highway": "secondary", "name": "North"}),
        W(4, (1, 8), {"highway": "residential", "name": "South"}),
    ]
    nodes = {i: tuple(ll(i)[0]) for i in xy}
    pin = SnappedPin(43.0, -80.0, 43.0, -80.0, 0.0, 1, 1, 2, 0.0)
    route = Route(
        origin=(43.0, -80.0),
        pins=(pin, pin),
        edges=(RouteEdge(1, 1, 2, 1), RouteEdge(1, 2, 3, 1)),
        start_t=0.0,
        end_t=1.0,
        length_m=200.0,
        nodes=nodes,
        ways={1: {"highway": "tertiary", "name": "Main"}},
    )
    before, after = route_continuations(route, ways, 70.0, 150.0)
    assert after.nodes[:3] == (3, 4, 5)  # straight on along the same road, not the side road
    assert after.length_m == pytest.approx(150.0, abs=0.5)
    assert before.nodes[:2] == (1, 7)  # the T: onto the bigger road
    assert before.length_m == pytest.approx(70.0, abs=0.5)
    assert before.bridges == after.bridges == ()
    ways[2].tags["bridge"] = "yes"
    before, after = route_continuations(route, ways, 70.0, 150.0)
    (deck,) = before.bridges  # the run-up lies on a bridge: it is built as one
    np.testing.assert_allclose(proj.to_xy(deck), [xy[7], xy[1]], atol=0.01)
    assert after.bridges == ()
    param = np.linspace(-70.0, 270.0, 341)
    xz = np.stack([np.maximum(param, 0.0), np.minimum(param, 0.0)], axis=1)
    on = _bridge_beyond(xz, param, 200.0, proj, (before, after))
    np.testing.assert_array_equal(on, param <= 0.0)


# --------------------------------------------------------------------------------------------
# Walls
# --------------------------------------------------------------------------------------------


def test_wall_lines_thin_out_away_from_the_route():
    corridor = shapely.box(0, 0, 200, 20)
    fine = shapely.box(-1, -1, 50, 21)
    plain = wall_lines(corridor)
    thin = wall_lines(corridor, fine_zone=fine)
    assert len(thin.rings[0]) < 0.7 * len(plain.rings[0])
    assert thin.length == pytest.approx(plain.length, rel=1e-9)
    ring = thin.rings[0]
    assert np.allclose(ring[0], ring[-1])
    gaps = np.linalg.norm(np.diff(ring, axis=0), axis=1)
    near = (ring[:-1, 0] < 48.0) & (ring[1:, 0] < 48.0)
    assert gaps[near].max() <= 2.0 + 1e-6 and gaps.max() <= 4.0 + 1e-6


def test_turning_circle_bulb_and_stop_from_osm_nodes():
    model = _model(np.array([[-150.0, 0.0], [150.0, 0.0]]))
    ways = [
        NetWay(1, (1, 2, 3), np.array([[-150, 0], [0, 0], [150, 0.0]]), {"highway": "tertiary"}),
        NetWay(2, (2, 10), np.array([[0, 0], [0, -80.0]]), {"highway": "residential"}),
    ]
    nodes = [
        NetNode(10, np.array([0.0, -80.0]), {"highway": "turning_circle"}),
        NetNode(11, np.array([0.0, 12.0]), {"highway": "stop"}),  # wrong side: no effect
    ]
    net = build_network(
        model, ways, nodes, route_nodes={1, 2, 3}, route_segments={(1, 2), (2, 3)},
        route_highway=["tertiary"] * len(model), dtm=flat, options=OPTS,
    )  # fmt: skip
    assert net.stats["turning_circles"] == 1
    # The bulb: a 12 m disc at the dead end is paved and drivable.
    assert net.paved.contains(shapely.Point(10.0, -80.0))
    assert net.corridor(4.0).contains(shapely.Point(0.0, -91.0))


def test_cul_de_sac_reaching_into_the_radius_is_built_whole():
    """A residential dead end 190 m from the route (radius 120 m): the street is built to its
    end, with the rule-made bulb (OSM nodes unknown, as with the map-tile fallback)."""
    model = _model(np.array([[-200.0, 0.0], [200.0, 0.0]]))
    ways = [
        NetWay(1, (1, 2, 3), np.array([[-200, 0], [0, 0], [200, 0.0]]), {"highway": "tertiary"}),
        NetWay(
            2, (2, 10, 11), np.array([[0, 0], [0, 100], [0, 190.0]]), {"highway": "residential"}
        ),  # fmt: skip
        NetWay(
            3,
            (3, 20, 21),
            np.array([[200, 0], [200, 150], [200, 400.0]]),
            {"highway": "residential"},
        ),  # fmt: skip
    ]
    net = build_network(
        model, ways, [], route_nodes={1, 2, 3}, route_segments={(1, 2), (2, 3)},
        route_highway=["tertiary"] * len(model), dtm=lambda xz: np.zeros(len(xz)),
        options=OPTS, nodes_known=False,
    )  # fmt: skip
    culdesac = [sr for sr in net.side_roads if 2 in sr.way_ids.tolist()]
    assert len(culdesac) == 1 and culdesac[0].length > 185.0 and culdesac[0].end[0] == "end"
    assert net.paved.contains(shapely.Point(10.0, 190.0))  # the bulb is wider than the street
    # A dead end too far beyond the radius is still cut at it.
    far = [sr for sr in net.side_roads if 3 in sr.way_ids.tolist()]
    assert far and max(sr.length for sr in far) < 130.0


def test_cul_de_sac_mapped_as_a_loop_gets_its_island():
    """A street ending in a 68 m closed loop (a bulb mapped round its island): the loop is
    paved, its middle is a curbed island, not asphalt."""
    model = _model(np.array([[-200.0, 0.0], [200.0, 0.0]]))
    ang = np.linspace(-np.pi / 2, 1.5 * np.pi, 11)[:-1]
    loop = np.stack([np.cos(ang), np.sin(ang)], axis=1) * 10.8 + [0.0, 70.8]
    ways = [
        NetWay(1, (1, 2, 3), np.array([[-200, 0], [0, 0], [200, 0.0]]), {"highway": "tertiary"}),
        NetWay(2, (2, 30), np.array([[0, 0], [0, 60.0]]), {"highway": "residential"}),
        NetWay(
            3,
            (30, *range(31, 40), 30),
            np.concatenate([loop, loop[:1]]),
            {"highway": "residential"},
        ),  # fmt: skip
    ]
    net = build_network(
        model, ways, [], route_nodes={1, 2, 3}, route_segments={(1, 2), (2, 3)},
        route_highway=["tertiary"] * len(model), dtm=lambda xz: np.zeros(len(xz)),
        options=OPTS, nodes_known=False,
    )  # fmt: skip
    centre = shapely.Point(0.0, 70.8)
    assert any(isl.contains(centre) for isl in net.islands)
    assert not net.polygons["asphalt"].contains(centre)
    assert net.paved.contains(shapely.Point(0.0, 81.5))  # the loop's carriageway


def test_every_town_garage_door_facing_a_built_road_gets_a_driveway():
    # A subdivision street (x = 0, z 0..110) off the route, its houses 12 m apart on the east
    # side, each with a garage door on its front wall facing the street; one more house whose
    # garage faces away from every road, and one behind a neighbour.
    model = _model(np.array([[-200.0, 0.0], [200.0, 0.0]]))
    ways = [
        NetWay(1, (1, 2, 3, 4, 5), np.array([[-200, 0], [-100, 0], [0, 0], [100, 0], [200, 0.0]]),
               {"highway": "tertiary", "lanes": "2"}),
        NetWay(2, (3, 10, 11), np.array([[0, 0], [0, 60], [0, 110.0]]),
               {"highway": "residential", "lanes": "2"}),
    ]  # fmt: skip
    net = build_network(
        model, ways, [], route_nodes={1, 2, 3, 4, 5},
        route_segments={(1, 2), (2, 3), (3, 4), (4, 5)}, route_highway=["tertiary"] * len(model),
        dtm=flat, options=OPTS,
    )  # fmt: skip
    west = np.array([-1.0, 0.0])
    fps = []
    for k in range(6):
        z0 = 30.0 + 12.0 * k
        house = shapely.Polygon([(14, z0), (26, z0), (26, z0 + 10), (14, z0 + 10)])
        fps.append((house, "house", ((np.array([13.95, z0 + 2.5]), west, 3.0),)))
    away = shapely.Polygon([(60, 40), (72, 40), (72, 50), (60, 50)])  # garage faces east
    fps.append((away, "house", ((np.array([72.05, 45.0]), -west, 3.0),)))
    behind = shapely.Polygon([(32, 54), (44, 54), (44, 64), (32, 64)])  # a house in the way
    fps.append((behind, "house", ((np.array([31.95, 56.5]), west, 3.0),)))
    past = shapely.Polygon([(204, 14), (214, 14), (214, 26), (204, 26)])  # where the road ends
    fps.append((past, "house", ((np.array([207.0, 13.95]), np.array([0.0, -1.0]), 3.0),)))
    res = build_driveways(net, fps, flat, OPTS)
    assert res.skipped.get("past_the_end") == 1
    inferred = [d for d in res.driveways if d.source == "inferred"]
    served = [any(d.polygon.distance(fp[0]) < 0.5 for d in inferred) for fp in fps]
    assert served[:6] == [True] * 6  # 12 m lots: every house, not every other one
    assert not served[6] and not served[7]
    sk = res.skipped
    assert sk.get("faces_no_road", 0) + sk.get("too_far", 0) >= 1 and sk.get("building", 0) >= 1
    for d in inferred:
        assert d.road != -1 and d.normal == pytest.approx((1.0, 0.0), abs=1e-6)  # square
        assert d.polygon.area >= 3.0 * 8.0  # door width + margin, from the curb to the door


def test_no_guessed_driveway_crosses_a_mapped_one(t_junction):
    _, net = t_junction
    house = shapely.box(60, -40, 75, -30)
    fp = [(house, "house", ((np.array([66.0, -29.95]), np.array([0.0, 1.0]), 3.0),))]
    lane = NetWay(90, (90, 91, 92), np.array([[45.0, -4.0], [47.0, -16.0], [100.0, -16.0]]),
                  {"highway": "service", "service": "driveway"})  # fmt: skip

    def guessed(ways):
        res = build_driveways(dataclasses.replace(net, driveway_ways=ways), fp, flat, OPTS)
        return [d for d in res.driveways if d.source == "inferred"]

    assert len(guessed([])) == 1
    assert not guessed([lane])


def test_a_row_of_homes_on_its_own_gets_all_its_driveways():
    # One building, six homes: no lone farm house with a single drive.
    model = _model(np.array([[-200.0, 0.0], [200.0, 0.0]]))
    ways = [NetWay(1, (1, 2), np.array([[-200, 0], [200, 0.0]]), {"highway": "tertiary"})]
    net = build_network(model, ways, [], route_nodes={1, 2}, route_segments={(1, 2)}, options=OPTS,
                        route_highway=["tertiary"] * len(model), dtm=flat)  # fmt: skip
    up = np.array([0.0, -1.0])
    row = shapely.box(-18.0, 14.0, 18.0, 26.0)
    doors = tuple((np.array([-15.0 + 6.0 * k, 13.95]), up, 2.7) for k in range(6))
    res = build_driveways(net, [(row, "yes", doors)], flat, OPTS)
    assert len([d for d in res.driveways if not d.rural]) == 6


# --------------------------------------------------------------------------------------------
# Divided roads' junctions, medians, a side road under a route bridge
# --------------------------------------------------------------------------------------------


def _side_road(index, xz, tags, oneway=0, start=("cut", 0), end=("cut", 0), hw=3.5):
    from driftmaps.geometry.network import SideRoad

    m = _model(np.asarray(xz, float), hw)
    return SideRoad(index, m, tags, np.zeros(len(m), np.int64), oneway, True, 1.0, start, end,
                    start[1], end[1])  # fmt: skip


def test_junction_clusters_follow_the_connectors():
    from types import SimpleNamespace

    from driftmaps.geometry.network import _junction_clusters

    sides = [
        SimpleNamespace(start=("route", 1), end=("road", 2)),
        SimpleNamespace(start=("road", 2), end=("road", 3)),
        SimpleNamespace(start=("route", 7), end=("road", 8)),
        SimpleNamespace(start=("road", 3), end=("cut", 0)),  # an arm, not a connector
    ]
    cl = _junction_clusters(sides, frozenset({0, 1, 2}))
    assert cl[1] == cl[2] == cl[3] == frozenset({1, 2, 3})
    assert cl[7] == frozenset({7, 8}) and 0 not in cl


def test_medians_skip_islands_connectors_and_scraps():
    """Two one-way carriageways of one road 10 m apart: a median between them, but not
    where an island is already built, not between a connector and anything, and no scrap
    shorter than `divided.MIN_MEDIAN_LEN_M`."""
    from driftmaps.geometry import divided
    from driftmaps.geometry.network import _medians

    tags = {"highway": "primary", "name": "Dundas Street West", "oneway": "yes"}
    east = _side_road(0, [[0.0, 0.0], [100.0, 0.0]], tags, oneway=1)
    west = _side_road(1, [[100.0, -10.0], [0.0, -10.0]], tags, oneway=1)
    route = _model(np.array([[0.0, 200.0], [100.0, 200.0]]))
    hidden = np.zeros(len(route) - 1, bool)
    quads = np.array([shapely.Polygon()] * (len(route) - 1), dtype=object)
    paved = shapely.union_all([shapely.LineString(sr.xz).buffer(3.5, cap_style="flat")
                               for sr in (east, west)])  # fmt: skip

    def medians(**kw):
        return _medians(route, hidden, np.zeros(len(route), np.int64), None, None,
                        [east, west], quads, paved, **kw)  # fmt: skip

    (only,) = medians()
    assert only[0].area > 250.0
    assert medians(islands=shapely.box(-5.0, -8.0, 105.0, -2.0)) == []
    assert medians(connectors=frozenset({1})) == []
    left = shapely.box(-5.0, -8.0, 97.0, -2.0)  # leaves a 3 m x 3 m scrap at the east end
    assert medians(islands=left) == []
    assert divided.median_length(shapely.box(0.0, 0.0, 4.0, 2.0)) == pytest.approx(math.hypot(4, 2))


def test_a_side_road_under_a_route_bridge_keeps_to_the_valley():
    """The route crosses a valley road on a bridge 6 m up: the valley road passes beneath it
    at its own height, not lifted to the deck where it runs under it."""
    xz = np.stack([np.arange(0.0, 201.0), np.zeros(201)], axis=1)
    model = _model(xz, 3.5, y=lambda p: np.full(len(p), 6.0))
    model = RoadModel(s=model.s, centre=model.centre, half_width=3.5, shoulder=1.0,
                      centre_line=True, bridge=(xz[:, 0] > 80.0) & (xz[:, 0] < 120.0))  # fmt: skip
    ways = [NetWay(1, (11, 12), np.array([[100.0, 80.0], [100.0, -80.0]]),
                   {"highway": "residential", "name": "Valley Road"})]  # fmt: skip
    net = build_network(model, ways, route_nodes=list(range(1, 202)), route_segments=set(),
                        dtm=flat, options=OPTS)  # fmt: skip
    (sr,) = [sr for sr in net.side_roads if sr.tags.get("name") == "Valley Road"]
    under = np.abs(sr.model.centre[:, 2]) < 6.0
    assert under.any()
    assert np.all(np.abs(sr.model.centre[under, 1]) < 0.5)
    # It opens nothing in the bridge's edges, which a road at the same height does.
    for name in ("shoulder_left", "shoulder_right", "edge_left", "edge_right"):
        assert getattr(net.masks, name)[85:115].all()
    level = RoadModel(s=model.s, centre=model.centre * (1, 0, 1), half_width=3.5, shoulder=1.0,
                      centre_line=True, bridge=np.zeros(201, bool))  # fmt: skip
    net = build_network(level, ways, route_nodes=list(range(1, 202)), route_segments=set(),
                        dtm=flat, options=OPTS)  # fmt: skip
    assert not net.masks.shoulder_left[99] and not net.masks.shoulder_right[99]


def test_the_middle_of_a_divided_roads_junction_box_is_paved():
    """Four connectors round a 20 m box (both carriageways of two divided roads): the ground
    they enclose is asphalt, not a scrap of verge or a median."""
    from driftmaps.geometry.network import Junction, _box_fill

    corners = {1: (0.0, 0.0), 2: (20.0, 0.0), 3: (20.0, -20.0), 4: (0.0, -20.0)}
    tags = {"highway": "primary", "oneway": "yes"}
    sides, carriage = [], []
    for k, (a, b) in enumerate([(1, 2), (2, 3), (3, 4), (4, 1)]):
        xz = np.array([corners[a], corners[b]])
        sides.append(_side_road(k, xz, tags, 1, ("road", a), ("road", b)))
        carriage.append(shapely.LineString(xz).buffer(3.5, cap_style="square"))
    junctions = [Junction(n, np.array(xz), None, []) for n, xz in corners.items()]
    fill = _box_fill(sides, carriage, junctions, frozenset(range(4)), [])
    assert fill.area == pytest.approx(13.0 * 13.0, rel=0.01)
    assert fill.contains(shapely.Point(10.0, -10.0))
    assert _box_fill(sides, carriage, junctions, frozenset(), []).is_empty  # no connectors


def test_a_replaced_urban_shoulder_leaves_no_hole_at_a_corner():
    """The network took the route's urban shoulder at a junction corner, but its bands cover
    only part of it: the rest becomes boulevard instead of a hole to the sky."""
    from driftmaps.geometry.network import _urban_gap

    left = np.array([shapely.box(x, 3.5, x + 1.0, 8.0) for x in range(10)], dtype=object)
    right = np.array([shapely.box(x, -8.0, x + 1.0, -3.5) for x in range(10)], dtype=object)
    removed = {"left": np.arange(10) >= 5, "right": np.zeros(10, bool)}
    covered = shapely.box(0.0, 3.5, 8.0, 6.0)  # the bands around the corner
    gap = _urban_gap(left, right, removed, np.arange(10), covered)
    assert gap.area == pytest.approx(2.0 * 4.5 + 3.0 * 2.0, rel=0.02)
    assert gap.contains(shapely.Point(9.5, 5.0)) and gap.contains(shapely.Point(6.0, 7.0))
    assert _urban_gap(left, right, removed, np.arange(5), covered).is_empty  # not replaced


def test_a_mapped_crosswalk_belongs_to_the_nearest_intersection_only():
    centres = [np.array([0.0, 0.0]), np.array([25.0, 0.0])]
    marks = [(1, np.array([10.0, 0.0]), "lines"), (2, np.array([-9.0, 0.0]), "zebra"),
             (3, np.array([33.0, 1.0]), "lines")]  # fmt: skip
    own = _own_crossings(centres, marks)
    assert [[n for n, _, _ in c] for c in own] == [[1, 2], [3]]
    assert _own_crossings([], marks) == []


def test_an_intersection_at_the_edge_of_the_map_keeps_all_its_streets():
    """A street 60 m long whose first 10 m are on the map, one that starts outside it."""
    line = np.stack([np.arange(0.0, 61.0, 2.0), np.zeros(31)], axis=1)
    inside = line[:, 0] <= 10.0
    network._whole_arms(inside, line, (True, True))
    assert line[inside][-1, 0] == pytest.approx(network.ARM_LEAST_M, abs=2.0)
    inside = line[:, 0] <= 10.0
    network._whole_arms(inside, line, (False, True))
    assert line[inside][-1, 0] == 10.0


def test_seam_strips_lie_under_every_outline_whatever_square_they_are_in():
    from driftmaps.geometry.network import SEAM_CELL_M, SEAM_HALF_M, _polygons, _seam_strips

    road = shapely.box(-130.0, -4.0, 2.4 * SEAM_CELL_M, 4.0)
    island = shapely.Point(SEAM_CELL_M, 0.0).buffer(2.0)
    got = _polygons(_seam_strips([road, island], road), 0.0)
    want = shapely.union(road.boundary, island.boundary).buffer(SEAM_HALF_M, quad_segs=1)
    want = want.intersection(road)
    union = shapely.union_all(got)
    assert union.symmetric_difference(want).area < 0.01
    assert sum(p.area for p in got) == pytest.approx(union.area, abs=1e-6)  # none twice
    assert _seam_strips([shapely.Polygon()], road).is_empty


def test_a_crosswalk_where_a_street_is_cut_in_two_belongs_to_the_corner_it_leads_to():
    """The map's own line can begin on a street's last metres, just beside its crosswalk."""
    corner, cut, far = np.zeros(2), np.array([0.0, 13.0]), np.array([0.0, 200.0])
    near = (1, np.array([0.0, 10.0]), "zebra", None)
    alone = (2, np.array([0.0, 199.0]), "zebra", None)
    own = network._own_crossings([corner, cut, far], [near, alone], [True, False, False])
    assert [[c[0] for c in cs] for cs in own] == [[1], [], [2]]
