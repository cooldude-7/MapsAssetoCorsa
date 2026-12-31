"""Standard Ontario signs filled in by rule (`geometry.standard_signs`): street names, alignment
warnings, lane designation, one way / do not enter / keep right, no exit, yield at links; the
de-duplication against measured signs and the clearance off the drivable surface."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from test_furniture import (
    PROJ,
    STRAIGHT,
    Edge,
    FakeRoute,
    _curve_model,
    _feature,
    _model,
    ground,
)

from driftmaps.ac.furniture_textures import furniture_atlas, sign_tile
from driftmaps.geometry import furniture as fu
from driftmaps.geometry.clearance import CLEARANCE_M, DrivableSurface
from driftmaps.geometry.network import Junction, SideRoad
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.street_items import (
    SIGN_ADVISORY,
    SIGN_DO_NOT_ENTER,
    SIGN_KEEP_RIGHT,
    SIGN_NO_EXIT,
    SIGN_ONE_WAY_LEFT,
    SIGN_ONE_WAY_RIGHT,
    SIGN_STOP,
    SIGN_STREET_NAME,
    StreetItem,
    approach_stops,
)

ROUTE = FakeRoute(
    {1: (0, 0), 2: (500, 0), 3: (1000, 0)},
    [Edge(11, 1, 2), Edge(12, 2, 3)],
    {11: {"highway": "secondary", "name": "Dundas Street", "maxspeed": "60"},
     12: {"highway": "secondary", "name": "Dundas Street", "maxspeed": "60"}},
)  # fmt: skip
WAY_ID = np.where(STRAIGHT.s < 500.0, 11, 12)


def _side(index, xz, tags, start=("route", 2), end=("cut", 0), oneway=0, start_node=2,
          end_node=99, half=3.0) -> SideRoad:  # fmt: skip
    xz = np.asarray(xz, float)
    c = np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    m = RoadModel(s, c, half, 0.5, True, False)
    return SideRoad(index, m, tags, np.zeros(len(s), np.int64), oneway, True, 0.5, start, end,
                    start_node, end_node)  # fmt: skip


NORTH = np.column_stack([np.full(200, 500.0), -np.arange(0.0, 200.0)])  # from the route, -Z


def _net(sides, junctions, medians=()):
    paved = [shapely.LineString(sr.xz).buffer(sr.model.half_width[0], cap_style="flat")
             for sr in sides]  # fmt: skip
    foot = [shapely.LineString(sr.xz).buffer(sr.model.half_width[0] + 0.5, cap_style="flat")
            for sr in sides]  # fmt: skip
    return SimpleNamespace(
        side_roads=list(sides), junctions=list(junctions), roundabouts=[], islands=[],
        driveways=[], medians=list(medians), paved=shapely.union_all(paved or [shapely.Polygon()]),
        footprint=shapely.union_all(foot or [shapely.Polygon()]),
    )  # fmt: skip


def _plan(net, items=(), model=STRAIGHT, route=ROUTE, way_id=WAY_ID, **kw):
    surface = DrivableSurface.build(model, net=net)
    plan = fu.plan_furniture(
        model, PROJ, route, ground, s_range=(0.0, float(model.s[-1])), way_id=way_id,
        items=items, surface=surface, network=net, route_oneway=np.zeros(len(model)), **kw,
    )  # fmt: skip
    return plan, surface


def _of(plan, kind):
    return [it for it in plan.items if it.kind == kind]


def _assert_off_surface(plan, surface):
    for it in plan.items:
        if it.source == "rule":
            d = surface.distance(np.array([it.position[0], it.position[2]]))[0]
            assert d > CLEARANCE_M - 0.05, (it, d)


# --------------------------------------------------------------------------------------------


def test_street_name_blades_on_the_stop_sign_post_one_per_street():
    side = _side(0, NORTH, {"highway": "residential", "name": "Maple Street"})
    j = Junction(2, np.array([500.0, 0.0]), 500.0, [(0, "start")],
                 controls=[("route_in", "secondary", None), ("route_out", "secondary", None),
                           ("side", "residential", "stop")])  # fmt: skip
    stop = StreetItem(SIGN_STOP, (503.5, 0.0, -9.0), (0.0, -1.0), "rule", ref="junction:2")
    plan, surface = _plan(_net([side], [j]), items=[stop])
    blades = _of(plan, SIGN_STREET_NAME)
    assert sorted(b.text for b in blades) == ["Dundas Street", "Maple Street"]
    host = _of(plan, SIGN_STOP)[0]
    for b in blades:  # on the stop sign's post
        assert math.hypot(b.position[0] - host.position[0], b.position[2] - host.position[2]) < 0.3
    by = {b.text: np.array(b.facing) for b in blades}
    assert abs(by["Dundas Street"][0]) < 0.05  # the blade runs along X: faces +-Z
    assert abs(by["Maple Street"][1]) < 0.05
    assert plan.standard[SIGN_STREET_NAME] == 2
    # Driveways and service roads get none; a corner post where nothing stops.
    svc = _side(0, NORTH, {"highway": "service", "name": "Plaza Entrance"})
    plan, _ = _plan(_net([svc], [Junction(2, np.array([500.0, 0.0]), 500.0, [(0, "start")])]))
    assert not _of(plan, SIGN_STREET_NAME)
    plan, surface = _plan(_net([side], [Junction(2, np.array([500.0, 0.0]), 500.0,
                                                 [(0, "start")])]))  # fmt: skip
    blades = _of(plan, SIGN_STREET_NAME)
    assert len(blades) == 2 and len({b.position for b in blades}) == 1
    _assert_off_surface(plan, surface)
    # The names make the atlas (meshes draw them).
    names = fu.street_names(plan.items)
    assert set(names) == {"Dundas Street", "Maple Street"}


def _curve_route(model, speed="80", hw="secondary"):
    route = FakeRoute({1: (-200, 0), 2: (0, -400)}, [Edge(11, 1, 2)],
                      {11: {"highway": hw, "maxspeed": speed, "name": "Appleby Line"}})  # fmt: skip
    return route, np.full(len(model), 11)


def test_turn_warning_with_advisory_tab_before_a_sharp_bend_both_ways():
    m = _curve_model(radius=60.0, turn_deg=90.0, left=True)
    route, way_id = _curve_route(m)
    plan, surface = _plan(_net([], []), model=m, route=route, way_id=way_id)
    frame = fu._Frame(m, (m.s[0], m.s[-1]))
    turns = [it for it in plan.items if it.kind.startswith("sign:turn_")]
    assert sorted(it.kind for it in turns) == ["sign:turn_left", "sign:turn_right"]
    s_curve = 200.0
    for it in turns:
        st, off, _ = frame.project(np.array([[it.position[0], it.position[2]]]))
        _, fwd, _ = frame.at(float(st[0]))
        if it.kind == "sign:turn_left":  # ours: before the bend, on the right, facing us
            assert st[0] < s_curve - 30.0 and off[0] < -3.0
            assert float(np.dot(it.facing, fwd)) < -0.9
        else:  # theirs: beyond the bend on their right (our left), facing them
            assert st[0] > s_curve + 94.0 and off[0] > 3.0
            assert float(np.dot(it.facing, fwd)) > 0.9
    tabs = [it for it in plan.items if it.kind.startswith(SIGN_ADVISORY)]
    assert sorted(it.kind for it in tabs) == ["sign:advisory:40"] * 2  # ~40.9 km/h rounds down
    for t in tabs:  # on its sign's post
        assert min(math.hypot(t.position[0] - s.position[0], t.position[2] - s.position[2])
                   for s in turns) < 0.05  # fmt: skip
    # A gentle bend gets none; a 50 km/h town street none either.
    gentle = _curve_model(radius=400.0, turn_deg=40.0)
    route, way_id = _curve_route(gentle)
    plan, _ = _plan(_net([], []), model=gentle, route=route, way_id=way_id)
    assert not [it for it in plan.items if it.kind.startswith("sign:turn_")]
    route, way_id = _curve_route(m, speed="40", hw="residential")
    plan, _ = _plan(_net([], []), model=m, route=route, way_id=way_id)
    assert not [it for it in plan.items if it.kind.startswith(("sign:turn_", "sign:curve_"))]


def test_reverse_turn_for_two_opposite_bends_close_together():
    # Left 90 then right 90 within 60 m: an S.
    t = np.arange(0.0, 200.0)
    straight = np.column_stack([t - 200.0, np.zeros(200)])
    r = 60.0
    a1 = np.radians(np.arange(0.0, 90.0, 180.0 / (math.pi * r)))
    arc1 = np.column_stack([r * np.sin(a1), -r * (1 - np.cos(a1))])
    mid = arc1[-1] + np.column_stack([np.zeros(60), -np.arange(1.0, 61.0)])
    c2 = mid[-1] + np.array([r, 0.0])
    a2 = np.radians(np.arange(0.0, 90.0, 180.0 / (math.pi * r)))[1:]
    arc2 = np.column_stack([c2[0] - r * np.cos(a2), c2[1] - r * np.sin(a2)])
    out = arc2[-1] + np.column_stack([np.arange(1.0, 200.0), np.zeros(199)])
    m = _model(np.concatenate([straight, arc1, mid, arc2, out]))
    route, way_id = _curve_route(m)
    plan, _ = _plan(_net([], []), model=m, route=route, way_id=way_id)
    kinds = sorted(it.kind for it in plan.items if it.kind.startswith("sign:reverse_turn"))
    assert kinds == ["sign:reverse_turn_left", "sign:reverse_turn_left"]  # both ways: first left
    assert not [it for it in plan.items if it.kind.startswith("sign:turn_")]


def test_a_photographed_curve_sign_replaces_the_rule_one():
    m = _curve_model(radius=60.0, turn_deg=90.0, left=True)
    route, way_id = _curve_route(m)
    frame = fu._Frame(m, (m.s[0], m.s[-1]))
    p = frame.point(150.0, -6.5)  # our side, 50 m before the bend, facing us (heading west)
    mly = [_feature("c1", "warning--curve-left--g1", float(p[0]), float(p[1]), heading=270.0)]
    plan, _ = _plan(_net([], []), model=m, route=route, way_id=way_id, mapillary=mly)
    ours = [it for it in plan.items if it.kind.startswith(("sign:turn_left", "sign:curve_left"))]
    assert [it.source for it in ours] == ["mapillary"]
    assert plan.standard.get("replaced:sign:alignment", 0) == 1
    assert len([it for it in plan.items if it.kind.startswith(SIGN_ADVISORY)]) == 1  # theirs


def test_one_way_and_do_not_enter_at_a_one_way_street():
    # A one-way street leaving the junction northwards... and one arriving from the south.
    out = _side(0, NORTH, {"highway": "residential", "name": "Out Street", "oneway": "yes"},
                oneway=1)  # fmt: skip
    south = np.column_stack([np.full(200, 500.0), np.arange(0.0, 200.0)])
    into = _side(1, south[::-1], {"highway": "residential", "name": "In Street",
                                  "oneway": "yes"}, start=("cut", 0), end=("route", 2),
                 oneway=1, start_node=98, end_node=2)  # fmt: skip
    j = Junction(2, np.array([500.0, 0.0]), 500.0, [(0, "start"), (1, "end")])
    plan, surface = _plan(_net([out, into], [j]))
    ow = _of(plan, SIGN_ONE_WAY_LEFT) + _of(plan, SIGN_ONE_WAY_RIGHT)
    assert len(ow) == 4  # a post per one-way street, plates back to back
    for it in ow:
        f = np.array(it.facing)
        assert abs(f[1]) < 0.05  # faces the cross traffic along X
        arrow = np.array([0.0, -1.0])  # both streets flow north (-Z)
        viewer_right = np.array([f[1], -f[0]])
        want = SIGN_ONE_WAY_RIGHT if arrow @ viewer_right > 0 else SIGN_ONE_WAY_LEFT
        assert it.kind == want
    dne = _of(plan, SIGN_DO_NOT_ENTER)
    assert len(dne) == 2  # both sides of In Street's wrong-way entry
    for it in dne:
        assert it.position[2] > 3.0 and it.facing[1] < -0.9  # south of the route, facing north
    _assert_off_surface(plan, surface)


def test_no_exit_at_a_dead_end_street_and_mapillary_dead_end_wins():
    dead = _side(0, NORTH, {"highway": "residential", "name": "Court Lane"}, end=("end", 99))
    j = Junction(2, np.array([500.0, 0.0]), 500.0, [(0, "start")])
    plan, surface = _plan(_net([dead], [j]))
    signs = _of(plan, SIGN_NO_EXIT)
    assert len(signs) == 1
    it = signs[0]
    assert -20.0 < it.position[2] < -10.0 and it.position[0] > 503.0  # drivers' right
    assert it.facing[1] > 0.9  # faces drivers turning in (going north, -Z)
    _assert_off_surface(plan, surface)
    lon_lat = it.position[0], it.position[2]
    mly = [_feature("d1", "warning--dead-end--g1", lon_lat[0] - 1.0, lon_lat[1], heading=180.0)]
    plan, _ = _plan(_net([dead], [j]), mapillary=mly)
    assert not _of(plan, SIGN_NO_EXIT)
    # A through street (cut by the scenery radius) gets none; nor does a short stub.
    plan, _ = _plan(_net([_side(0, NORTH, {"highway": "residential"})], [j]))
    assert not _of(plan, SIGN_NO_EXIT)
    stub = _side(0, NORTH[:40], {"highway": "residential"}, end=("end", 99))
    plan, _ = _plan(_net([stub], [j]))
    assert not _of(plan, SIGN_NO_EXIT)


def test_no_exit_stands_beside_a_driveway_not_on_it():
    dead = _side(0, NORTH, {"highway": "residential", "name": "Court Lane"}, end=("end", 99))
    net = _net([dead], [Junction(2, np.array([500.0, 0.0]), 500.0, [(0, "start")])])
    x, _, z = _of(_plan(net)[0], SIGN_NO_EXIT)[0].position
    net.driveway_area = shapely.box(503.0, z - 1.5, 530.0, z + 2.0)
    net.urban_base, net.polygons = net.paved, {"asphalt": shapely.Polygon()}
    it = _of(_plan(net)[0], SIGN_NO_EXIT)[0]
    at = shapely.Point(it.position[0], it.position[2])
    assert net.driveway_area.distance(at) > 0.5
    assert abs(it.position[0] - x) < 0.1 and abs(it.position[2] - z) < 4.0  # along the street


def test_keep_right_on_both_noses_of_a_median():
    med = shapely.box(300.0, 6.0, 420.0, 9.0)  # a 3 m median beside the route (off its asphalt)
    plan, surface = _plan(_net([], [], medians=[med]))
    kr = _of(plan, SIGN_KEEP_RIGHT)
    assert len(kr) == 2
    for it in kr:
        x = it.position[0]
        assert med.contains(shapely.Point(x, it.position[2]))
        if x < 360.0:
            assert x < 305.0 and it.facing[0] < -0.9  # west nose faces the drivers from the west
        else:
            assert x > 415.0 and it.facing[0] > 0.9


def test_one_lane_sign_for_two_side_roads_along_one_turn_lane():
    from driftmaps.geometry.standard_signs import _Ctx

    n = len(STRAIGHT)
    turns = [("left", "through") if 420.0 < s < 560.0 else () for s in STRAIGHT.s]
    put = []
    ctx = SimpleNamespace(
        m=STRAIGHT, ow=np.zeros(n, int), arms=lambda j: [], signalized=lambda j, a: False,
        net=SimpleNamespace(junctions=[SimpleNamespace(route_s=v, node=k)
                                       for k, v in enumerate((520.0, 550.0))]),
        pl=SimpleNamespace(lanes=SimpleNamespace(turn_fwd=turns, turn_bwd=[()] * n),
                           frame=SimpleNamespace(s0=0.0, s1=float(STRAIGHT.s[-1]))),
        _side=lambda kind, s, *a: put.append(kind),
    )  # fmt: skip
    _Ctx.lane_signs(ctx)
    assert put == ["sign:lane:left"]


def test_links_yield_and_every_new_face_is_in_the_atlas():
    assert approach_stops("secondary_link", ["primary"]) == "yield"
    assert approach_stops("residential", ["primary"]) == "stop"
    assert approach_stops("primary_link", ["primary"], mapped="stop") == "stop"
    atlas = furniture_atlas()
    kinds = [f"sign:{b}_{d}" for b in ("turn", "curve", "reverse_turn", "reverse_curve",
                                       "winding") for d in ("left", "right")]  # fmt: skip
    kinds += [SIGN_ONE_WAY_LEFT, SIGN_ONE_WAY_RIGHT, SIGN_DO_NOT_ENTER, SIGN_NO_EXIT,
              "sign:advisory:30", "sign:lane:left", "sign:lane:through_right"]  # fmt: skip
    for k in kinds:
        face = fu._face(k)
        assert face is not None, k
        t = sign_tile(face[0])
        px = np.asarray(atlas.crop((t.x, t.y, t.x + t.w, t.y + t.h)), float)
        assert px.std() > 20.0, k  # drawn, not the grey background
    assert fu._plate_size(SIGN_ONE_WAY_LEFT, 50) == (0.9, 0.3)
    assert fu._plate_size("sign:curve_left", 80) == (0.75, 0.75)


def test_one_way_plates_once_per_spot_and_none_pointing_into_a_junction_box():
    """A divided road's junction has a node per carriageway; two nodes on one spot with the
    same arms put up one set of plates, not two."""
    from driftmaps.geometry.standard_signs import _into

    out = _side(0, NORTH, {"highway": "residential", "name": "Out Street", "oneway": "yes"},
                oneway=1)  # fmt: skip
    south = np.column_stack([np.full(200, 500.0), np.arange(0.0, 200.0)])
    into = _side(1, south[::-1], {"highway": "residential", "name": "In Street",
                                  "oneway": "yes"}, start=("cut", 0), end=("route", 2),
                 oneway=1, start_node=98, end_node=2)  # fmt: skip
    legs = [(0, "start"), (1, "end")]
    j = Junction(2, np.array([500.0, 0.0]), 500.0, legs)
    twin = Junction(7, np.array([500.3, 0.0]), 500.3, list(legs))
    plan, _ = _plan(_net([out, into], [j, twin]))
    assert len(_of(plan, SIGN_ONE_WAY_LEFT) + _of(plan, SIGN_ONE_WAY_RIGHT)) == 4
    assert len(_of(plan, SIGN_DO_NOT_ENTER)) == 2
    # An arm with another node of its junction just ahead leads into the box, not out.
    d = np.array([1.0, 0.0])
    assert _into(d, np.array([20.0, 1.0])) and not _into(d, np.array([0.0, 20.0]))
    assert not _into(d, np.array([60.0, 0.0])) and not _into(d, np.array([-20.0, 0.0]))


def test_one_way_signs_at_a_divided_road_only_across_a_wide_median():
    """A divided road crosses the route at x = 500: with a narrow median its keep right signs
    do; ONE WAY and DO NOT ENTER stand only where the carriageways are 9 m apart or more."""

    def signs(gap):
        tags = {"highway": "secondary", "name": "Wide Road", "oneway": "yes"}
        x1, x2 = 500.0 - 3.0 - gap / 2, 500.0 + 3.0 + gap / 2
        z = np.arange(-150.0, 1.0, 1.0)
        south = _side(0, np.column_stack([np.full(len(z), x1), z]), tags, start=("cut", 0),
                      end=("route", 2), oneway=1, start_node=98, end_node=2)  # fmt: skip
        north = _side(1, np.column_stack([np.full(len(z), x2), z[::-1]]), tags,
                      start=("route", 5), oneway=1, start_node=5)  # fmt: skip
        juncs = [Junction(2, np.array([x1, 0.0]), x1, [(0, "end")]),
                 Junction(5, np.array([x2, 0.0]), x2, [(1, "start")])]  # fmt: skip
        plan, _ = _plan(_net([south, north], juncs))
        return sum(len(_of(plan, k)) for k in
                   (SIGN_ONE_WAY_LEFT, SIGN_ONE_WAY_RIGHT, SIGN_DO_NOT_ENTER))  # fmt: skip

    assert signs(4.0) == 0
    assert signs(14.0) > 0


def test_a_photographed_keep_right_sign_needs_a_median():
    med = shapely.box(300.0, 6.0, 420.0, 9.0)
    on = StreetItem(SIGN_KEEP_RIGHT, (310.0, 0.0, 7.5), (-1.0, 0.0), "mapillary")
    off = StreetItem(SIGN_KEEP_RIGHT, (310.0, 0.0, -12.0), (-1.0, 0.0), "mapillary")
    keep, n = fu._keep_right_on_medians([on, off], _net([], [], medians=[med]))
    assert keep == [on] and n == 1


def test_a_stray_line_in_the_surface_does_not_hide_its_edge():
    road = shapely.box(0.0, -4.0, 50.0, 4.0)
    messy = shapely.GeometryCollection([road, shapely.LineString([(0, 9), (5, 9)])])
    surface = DrivableSurface(messy, messy, [], [])
    assert surface.distance(np.array([[25.0, 6.0]]))[0] == pytest.approx(2.0, abs=0.05)
    assert surface.distance(np.array([[25.0, 1.0]]))[0] <= 0.0


def test_no_one_way_signs_where_a_street_only_divides_round_an_island():
    """A side street's last 40 m are two one-way pieces: nobody can mistake its direction."""
    name = {"highway": "residential", "name": "Island Street"}
    one = {**name, "oneway": "yes"}

    def pieces(length):
        a = np.array([[500.0, 0.0], [514.0, length / 2], [500.0, length]])
        b = np.array([[500.0, length], [486.0, length / 2], [500.0, 0.0]])
        on = np.array([[500.0, length], [500.0, length + 80.0]])
        return [
            _side(0, a, one, end=("road", 60), oneway=1, start_node=2, end_node=60),
            _side(1, b, one, start=("road", 60), end=("route", 2), oneway=1, start_node=60,
                  end_node=2),
            _side(2, on, name, start=("road", 60), start_node=60, end_node=61),
        ]  # fmt: skip

    kinds = (SIGN_ONE_WAY_LEFT, SIGN_ONE_WAY_RIGHT, SIGN_DO_NOT_ENTER)

    def signs(sides):
        j = Junction(2, np.array([500.0, 0.0]), 500.0, [(0, "start"), (1, "end")])
        plan, _ = _plan(_net(sides, [j]))
        return [it for k in kinds for it in _of(plan, k)]

    assert not signs(pieces(40.0))
    assert signs(pieces(150.0))  # a long one-way pair is one
