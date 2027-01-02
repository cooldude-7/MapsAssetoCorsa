"""Intersections (geometry.intersections and its use in geometry.network): one control
decision per intersection, the same signs and paint on every leg, straight crosswalks."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import shapely

from driftmaps.geometry import intersections as ix
from driftmaps.geometry.junction_rules import ArmRules, arm_rules, junction_type
from driftmaps.geometry.network import NetNode, NetWay, NetworkOptions, _beside, build_network
from driftmaps.geometry.photo_road import Brick, Mouth, StopLine
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.street_items import SIGN_ALL_WAY, SIGN_STOP

XS = np.arange(-120.0, 121.0, 10.0)
MID = len(XS) // 2  # the route's node at x = 0
R = list(range(1, len(XS) + 1))
HERE = R[MID]


def _model(hw=3.5, z=0.0, bridge=False, y=0.0) -> RoadModel:
    x = np.arange(XS[0], XS[-1] + 0.5)
    centre = np.stack([x, np.full(len(x), y), np.full(len(x), z)], axis=1)
    return RoadModel(s=x - x[0], centre=centre, half_width=hw, shoulder=1.0,
                     centre_line=True, bridge=bridge)  # fmt: skip


def _road(wid, end_node, dz, tags, start=HERE, mid=None):
    """A road from the route's node at x = 0 to (0, dz), with a node 8 m out (`mid`)."""
    k = math.copysign(1.0, dz)
    mid = mid if mid is not None else end_node + 500
    return NetWay(wid, (start, mid, end_node), np.array([[0, 0], [0, 8 * k], [0, dz]], float),
                  tags)  # fmt: skip


def _build(sides, nodes=(), route=None, seen=(), **kw):
    route = route or {"highway": "residential", "name": "Main Street"}
    ways = [NetWay(1, tuple(R), np.stack([XS, 0 * XS], 1), route), *sides]
    model = kw.pop("model", None) or _model()
    return build_network(
        model, ways, route_nodes=R, nodes=nodes, signs_seen=seen,
        route_segments={(a, a + 1) for a in R[:-1]},
        route_highway=[route["highway"]] * len(model),
        dtm=lambda xz: np.zeros(len(np.asarray(xz).reshape(-1, 2))),
        options=NetworkOptions(radius_m=130.0),
        route_way_id=np.ones(len(model), np.int64), route_way_tags={1: route}, **kw,
    )  # fmt: skip


RES = {"highway": "residential"}
NORTH = {**RES, "name": "Side Street"}


def _stops(net):
    return [it for it in net.planned_items if it.kind == SIGN_STOP]


def _only(net) -> ix.Intersection:
    (x,) = [x for x in net.intersections if len(x.arms) >= 3]
    return x


# -- control -------------------------------------------------------------------------------


def test_the_stem_of_a_t_always_stops_also_between_two_residential_streets():
    net = _build([_road(2, 90, 100.0, NORTH)])
    x = _only(net)
    assert x.kind == "stop"
    assert [a.ctrl for a in x.arms if "name:side street" in a.key] == ["stop"]
    assert len(_stops(net)) == 1
    arm = next(a for a in x.arms if a.ctrl == "stop")
    assert arm.stop_t == pytest.approx(3.5 + ix.STOP_BAR_SETBACK_M, abs=0.3)


def test_the_photo_places_the_stop_line_at_a_stop_sign_or_shows_that_there_is_none():
    x = _only(_build([_road(2, 90, 100.0, NORTH)]))
    k = next(k for k, a in enumerate(x.arms) if a.ctrl == "stop")
    main = shapely.box(-120, -3.5, 120, 3.5)
    roads = {j: shapely.box(-3, 3, 3, 100) if j != k else main for j in range(len(x.arms))}

    def laid(**read):
        ix.lay_out(x, roads, seen=lambda arm: Mouth(**read) if arm is x.arms[k] else None)
        return ix.stop_line_polygons(x.arms[k])

    far = 3.5 + ix.STOP_BAR_SETBACK_M + 1.6
    (line,) = laid(line=StopLine(far, strength=0.15))
    assert line.centroid.y == pytest.approx(far, abs=0.1)
    assert laid(line=StopLine()) == []
    assert laid() == []  # under a tree: hardly any has one between two local streets ...
    x.arms[1 if k == 0 else 0].legs[0].highway = "secondary"
    assert len(laid()) == 1  # ... but at a bigger road they do
    laid(line=StopLine(far, colour="yellow", strength=0.15))
    assert x.arms[k].stop_colour == "yellow"
    # A crosswalk is not painted at a stop sign because something there looks like one.
    laid(kind="lines", at=6.0)
    assert x.arms[k].crosswalk is None
    laid(kind="ladder", at=6.0, stop=8.8, scores=(0.08, 2.7, 0.0, 0.2), line=StopLine(8.8))  # a car
    assert x.arms[k].crosswalk is None
    # One with a clear stop line right behind it is: most such streets in Oakville have one.
    for kind, bars in (("lines", 0.008), ("ladder", 0.13)):
        laid(kind=kind, at=6.4, stop=9.2, lean=0.1, stop_lean=0.1, scores=(bars, 5.0, 0.01, 0.2),
             line=StopLine(9.2, strength=0.2))  # fmt: skip
        arm = x.arms[k]
        assert (arm.crosswalk, arm.photo) == (kind, "seen")
        assert arm.crosswalk_t == pytest.approx(6.4, abs=0.1)
        assert arm.stop_t == pytest.approx(9.2, abs=0.1)
        assert arm.lean[0] == pytest.approx(0.1)


def test_the_paint_of_the_photo_may_lie_past_the_end_of_a_short_piece_of_street():
    """Where the map's own line begins, the side street is cut off 12 m from the corner."""
    x = _only(_build([_road(2, 90, 12.0, NORTH)]))
    k = next(k for k, a in enumerate(x.arms) if a.ctrl == "stop")
    main = shapely.box(-120, -3.5, 120, 3.5)
    roads = {j: shapely.box(-3, 3, 3, 100) if j != k else main for j in range(len(x.arms))}
    read = Mouth(kind="ladder", at=11.5, stop=14.3, lean=0.2, stop_lean=0.2,
                 scores=(0.13, 2.0, 0.0, 0.2), line=StopLine(14.3, strength=0.2))  # fmt: skip
    ix.lay_out(x, roads, seen=lambda arm: read if arm is x.arms[k] else None)
    arm = x.arms[k]
    assert arm.crosswalk == "ladder" and arm.crosswalk_t == pytest.approx(11.5)
    assert arm.lean[0] == pytest.approx(0.2) and arm.stop_t == pytest.approx(14.3)
    (bar,) = ix.stop_line_polygons(arm)
    assert bar.centroid.y == pytest.approx(14.3, abs=0.8)


def _at_the_stem(read):
    """A T intersection's stem, laid out with what the photo shows there."""
    x = _only(_build([_road(2, 90, 100.0, NORTH)]))
    k = next(k for k, a in enumerate(x.arms) if a.ctrl == "stop")
    main = shapely.box(-120, -3.5, 120, 3.5)
    roads = {j: shapely.box(-3, 3, 3, 100) if j != k else main for j in range(len(x.arms))}
    x.kind = "signal" if read.kind in ix.PAVED_WALKS or read.brick else x.kind
    ix.lay_out(x, roads, seen=lambda arm: read if arm is x.arms[k] else None)
    return x.arms[k]


def test_a_stop_line_lies_parallel_to_its_crosswalk_and_clear_of_it():
    def read(stop, lean):
        return Mouth(kind="ladder", at=7.0, stop=stop, lean=0.05, stop_lean=lean,
                     scores=(0.13, 2.0, 0.0, 0.14),
                     line=StopLine(stop, lean, strength=0.2))  # fmt: skip

    crooked = _at_the_stem(read(9.9, -0.2))  # a car at its end
    assert crooked.stop_lean[0] == pytest.approx(0.05)
    assert _at_the_stem(read(9.9, 0.1)).stop_lean[0] == pytest.approx(0.1)  # as it really is
    near = _at_the_stem(read(8.95, 0.05))
    (bar,), walk = ix.stop_line_polygons(near), ix.crosswalk_polygons(
        near, shapely.box(-20, 0, 20, 60))
    assert bar.distance(shapely.union_all(walk)) > 0.3


def test_a_stop_line_and_an_arrow_stay_on_their_side_of_the_median():
    """The lanes as mapped can reach past the real median."""
    from driftmaps.geometry.network import _over_median

    arm = ix.Arm([], axis=np.array([0.0, 1.0]), origin=np.zeros(2))  # they arrive going north
    median, corner = shapely.box(-1.5, 11, 0, 40), shapely.box(-8, 8, 3, 16)
    bar = shapely.box(-4, 12, 5, 12.45)  # their right is east
    (one,) = ix.medians_of(shapely.union_all([median, shapely.box(20, 0, 32, 12)]))
    assert one.equals(median)
    assert ix.medians_of(corner) == []  # a corner's island: they turn past it
    (left,) = ix.this_side([bar], arm, [median])
    assert left.bounds == pytest.approx((0.1, 12, 5, 12.45), abs=0.01)
    (other,) = ix.this_side([bar], arm, [median], right_hand=False)
    assert other.bounds[2] < -1.5
    assert ix.this_side([bar], arm, []) == [bar]
    north = np.array([0.0, -1.0])
    assert _over_median(np.array([-3.0, 20.0]), north, [median], True) == pytest.approx(
        [1.7, 20.0])
    kept = np.array([2.0, 20.0])
    assert _over_median(kept, north, [median], True) is kept


def test_a_mapped_pattern_wins_over_a_photo_that_shows_nothing():
    cw = NetNode(77, (0.0, 10.0), {"highway": "crossing", "crossing:markings": "lines"})
    x = _only(_signalised_divided(crossings=[cw]))
    roads = {k: shapely.Polygon() for k in range(len(x.arms))}
    k = next(k for k, a in enumerate(x.arms) if a.crosswalk == "lines" and a.photo is None)
    arm, bare = x.arms[k], Mouth(clear=True, likely_clear=True, scores=(0.05, 2.0, 0.0, 0.0))
    ix.lay_out(x, roads)
    lg = arm.legs[0]
    there = lg.at((lg.clear_s - lg.s0) * lg.sgn)[0] + arm.axis * 2.0
    ix.lay_out(x, roads, [(77, there, "lines", "lines")],
               seen=lambda a: bare if a is arm else Mouth(kind="lines", at=8.0))
    assert arm.crosswalk == "lines" and arm.photo == "map"


def test_a_rainbow_crosswalk_of_an_intersection_is_no_brick():
    """Its red half stands out like brick. Red lies where it does in the photo."""
    from driftmaps.geometry import network
    from driftmaps.geometry.lane_walks import rainbow_walk

    stripes = [(200, 60, 60), (220, 130, 60), (220, 200, 70), (70, 160, 80), (60, 90, 190),
               (120, 60, 160)]  # fmt: skip
    for order in (1, -1):
        px = np.tile([105.0, 104, 102, 95], (200, 100, 1))
        px[100:130, :, :3] = np.repeat(np.array(stripes[::order], float), 5, 0)[:, None]
        got = rainbow_walk(px, 11.0)
        assert got.at == pytest.approx(11.5, abs=0.3) and got.red_first == (order == 1)
        assert rainbow_walk(px, 5.0) is None  # the red thing is somewhere else
        read = Mouth(brick=Brick(7.0, 0.0, 26.0, (150, 110, 90), 0.05, 1.0),
                     rainbow=dataclasses.replace(got, at=7.3))  # fmt: skip
        arm = _at_the_stem(read)
        assert arm.crosswalk == "rainbow" and arm.crosswalk_t == pytest.approx(7.3)
        assert arm.crosswalk_wide == pytest.approx(got.wide)
        start, _, across, _ = network._walk_axes(arm)
        assert (across @ arm.axis) * order > 0.9  # from the red side to the violet one
        middle = arm.origin + arm.axis * 7.3
        assert (start - middle) @ across == pytest.approx(-got.wide / 2, abs=0.01)


def test_a_crossing_minor_road_stops_on_both_sides_when_one_sign_is_mapped():
    """The sign's direction decides whose it is: `backward` on a way drawn away from the
    junction faces the traffic arriving there."""
    n = NetNode(590, (0.0, 8.0), {"highway": "stop", "direction": "backward"})
    net = _build([_road(2, 90, 100.0, NORTH), _road(3, 91, -100.0, NORTH)], nodes=[n])
    assert _only(net).kind == "stop"
    f = sorted(round(it.facing[1]) for it in _stops(net))
    assert f == [-1, 1]  # one for each side's drivers


def test_a_stop_on_the_through_road_makes_an_all_way_stop_with_a_tab_on_every_leg():
    stop = NetNode(HERE - 1, (-10.0, 0.0), {"highway": "stop", "direction": "forward"})
    other = NetNode(590, (0.0, 8.0), {"highway": "stop", "direction": "backward"})
    net = _build([_road(2, 90, 100.0, NORTH), _road(3, 91, -100.0, NORTH)], nodes=[stop, other])
    x = _only(net)
    assert x.kind == "all_way"
    assert all(a.ctrl == "stop" and a.all_way for a in x.arms)
    kinds = [it.kind for it in net.planned_items]
    assert kinds.count(SIGN_STOP) == kinds.count(SIGN_ALL_WAY) == 4


def test_a_photographed_stop_sign_counts_for_the_drivers_it_faces():
    east = ix.SignSeen("stop", (-6.0, 6.0), (-1.0, 0.0))  # faces drivers going east
    north = ix.SignSeen("stop", (-6.0, -8.0), (0.0, -1.0))  # faces drivers coming from -z
    sides = [_road(2, 90, 100.0, NORTH), _road(3, 91, -100.0, NORTH)]
    assert _only(_build(sides, seen=[east, north])).kind == "all_way"
    assert _only(_build(sides, seen=[north])).kind == "stop"


def test_a_commercial_entrance_gets_no_public_control():
    net = _build([_road(2, 90, 60.0, {"highway": "service"})])
    assert not _stops(net)
    assert all(a.ctrl is None for x in net.intersections for a in x.arms)


def _leg(d, oneway=False, approach=True, key="a", highway="residential"):
    d = np.asarray(d, float) / np.linalg.norm(d)
    return ix.Leg(d, highway, "side", approach=approach, oneway=oneway,
                  key=frozenset([f"name:{key}"] if key else []))  # fmt: skip


def test_a_road_that_only_divides_is_not_an_intersection():
    split = [_leg((-1, 0)), _leg((1, 0.8), True, True), _leg((1, -0.8), True, False)]
    arms = [ix.Arm([lg]) for lg in split]
    assert ix.road_divides(arms) and ix.decide_control(arms) == "none"
    # A one-way street passing a side street is one.
    past = [_leg((-1, 0), True, True), _leg((1, 0), True, False), _leg((0, 1), key="b")]
    arms = [ix.Arm([lg]) for lg in past]
    assert not ix.road_divides(arms) and ix.decide_control(arms) == "stop"


# -- paint ---------------------------------------------------------------------------------


DIV = {"highway": "primary", "name": "Big Road", "oneway": "yes", "lanes": "2"}


def _signalised_divided(skew=6.0, crossings=(), extra=()):
    """The route on one carriageway of a divided road, the other 14 m north of it; the cross
    street's two halves meet them `skew` m apart, so its nodes are not square to the road."""
    w = list(range(101, 101 + len(XS)))
    cross = {"highway": "secondary", "name": "Cross Road"}
    xs2 = XS + skew
    ways = [
        NetWay(2, tuple(reversed(w)), np.stack([xs2[::-1], np.full(len(XS), -14.0)], 1), DIV),
        NetWay(3, (201, HERE), np.array([[0.0, 100.0], [0.0, 0.0]]), cross),
        NetWay(4, (HERE, w[MID]), np.array([[0.0, 0.0], [skew, -14.0]]), cross),
        NetWay(5, (w[MID], 202), np.array([[skew, -14.0], [skew, -100.0]]), cross),
        *extra,
    ]
    sig = [NetNode(HERE, (0.0, 0.0), {"highway": "traffic_signals"}), *crossings]
    return _build(ways, nodes=sig, route=DIV, model=_model(3.6),
                  route_oneway=np.ones(len(_model()), np.int64))  # fmt: skip


def test_a_divided_roads_crosswalk_is_one_straight_line_with_the_stop_line_behind():
    net = _signalised_divided()
    x = _only(net)
    assert x.kind == "signal" and len(x.nodes) == 2 and len(x.arms) == 4
    for arm in x.arms:
        assert arm.crosswalk == "ladder" and arm.crosswalk_t is not None
        assert arm.divided == ("name:big road" in arm.key)
        # Both carriageways cross at the same distance along the arm.
        t = [float((lg.at(abs(lg.crosswalk_s - lg.s0))[0] - arm.origin) @ arm.axis)
             for lg in arm.legs]  # fmt: skip
        assert t == pytest.approx([arm.crosswalk_t] * len(t), abs=0.05)
        if any(lg.approach for lg in arm.legs):
            back = arm.stop_t - ix.STOP_BAR_WIDTH_M / 2 - arm.crosswalk_t
            assert back == pytest.approx(ix.CROSSWALK_LEN_M / 2 + ix.STOP_LINE_SETBACK_M)
    # No raised median stands in a crosswalk.
    walk = shapely.union_all([
        g for a in x.arms for g in ix.crosswalk_polygons(a, shapely.box(-150, -150, 150, 150))
    ])  # fmt: skip
    assert walk.area > 50.0
    assert not any(isl.intersects(walk) for isl in net.islands)


def test_corners_with_traffic_lights_are_concrete_between_the_crosswalks():
    x = _only(_signalised_divided())
    ground = ix.corner_ground(x)
    road = shapely.union_all([lg.poly for a in x.arms for lg in a.legs])
    road = road.union(shapely.box(-150, -14, 150, 0))  # with the median
    corners = [p for p in shapely.get_parts(ground.difference(road.buffer(0.5))) if p.area > 20]
    assert len(corners) == 4  # every corner, each in one piece
    # Not on along the road past the corner, and only landings without traffic lights.
    for a in x.arms:
        end = a.origin + a.axis * (a.crosswalk_t + ix.CORNER_R_M + 0.5)
        side = np.array([-a.axis[1], a.axis[0]])
        assert not ground.intersects(shapely.LineString([end - side * 14, end + side * 14]))
    x.kind = "stop"
    assert ix.corner_ground(x).area < 0.8 * ground.area
    for a in x.arms:
        a.crosswalk_t = None
    assert ix.corner_ground(x).is_empty


def test_a_stop_line_reaches_the_curb_where_the_corner_widens_the_road():
    arm = next(a for a in _only(_signalised_divided()).arms if a.stop_t and not a.divided)
    plain = shapely.union_all(ix.stop_line_polygons(arm))
    wide = shapely.union_all(
        ix.stop_line_polygons(arm, pavement=shapely.box(-150, -150, 150, 150))
    )
    side = np.array([-arm.axis[1], arm.axis[0]])

    def span(g):
        v = (shapely.get_coordinates(g) - arm.origin) @ side
        return float(v.min()), float(v.max())

    # The arriving drivers' right only (- on the way out), never over the centre line.
    assert span(wide)[0] == pytest.approx(span(plain)[0] - ix.CORNER_WIDENS_M, abs=0.1)
    assert span(wide)[1] == pytest.approx(span(plain)[1], abs=0.01)


def test_a_stop_line_goes_on_over_a_turn_lane_to_the_median():
    arm = next(a for a in _only(_signalised_divided()).arms if a.stop_t and a.divided)
    everywhere = shapely.box(-150, -150, 150, 150)
    plain = shapely.union_all(ix.stop_line_polygons(arm, pavement=everywhere))
    side = np.array([-arm.axis[1], arm.axis[0]])
    v = (shapely.get_coordinates(plain) - arm.origin) @ side
    inner = float(v.max())  # the median is on the arriving drivers' left
    p = arm.origin + side * (inner + 1.75)
    bay = shapely.LineString([p, p + arm.axis * 60]).buffer(1.75, cap_style="flat")
    over = shapely.union_all(ix.stop_line_polygons(arm, pavement=everywhere, bays=bay))
    u = (shapely.get_coordinates(over) - arm.origin) @ side
    assert float(u.min()) == pytest.approx(float(v.min()), abs=0.01)
    assert float(u.max()) == pytest.approx(inner + 3.4, abs=0.05)


def test_a_crosswalk_mapped_farther_out_is_painted_there():
    p = (float(XS[MID] + 20.0), 0.0)
    a = _signalised_divided()
    cw = NetNode(900, p, {"highway": "crossing", "crossing": "marked"})
    b = _signalised_divided(crossings=[cw])

    def east(net):
        return max(_only(net).arms, key=lambda arm: arm.direction[0])

    assert east(a).crosswalk_t < 14.0
    d = 20.0 - _only(b).centre[0]
    assert east(b).crosswalk_t == pytest.approx(d, abs=0.5)
    assert 900 in _only(b).crossings


def test_a_divided_entrance_without_a_name_is_one_arm():
    out, back = _leg((0.0, 1.0), True, False, key=""), _leg((0.08, 1.0), True, True, key="")
    other = _leg((1.0, 0.0), key="b")
    assert sorted(len(a.legs) for a in ix.make_arms([out, other, back])) == [1, 2]
    named = _leg((0.08, 1.0), True, True, key="c")
    assert len(ix.make_arms([out, other, named])) == 3


def test_no_lane_line_inside_a_divided_roads_intersection():
    """The crossing road's short piece between the two carriageways has two lanes one way."""
    net = _signalised_divided()
    inside = shapely.Point(*_only(net).centre).buffer(6.0)
    for p in net.pieces:
        if p.name.startswith("paint_"):
            tri = p.mesh.positions[p.mesh.indices.reshape(-1, 3)][:, :, [0, 2]]
            assert not shapely.intersects(shapely.polygons(tri), inside).any()


def test_a_turn_lane_mapped_as_its_own_way_belongs_to_the_road_beside_it():
    bay = NetWay(6, (301, 302, HERE), np.array([[7.5, 90.0], [7.0, 20.0], [0.0, 0.0]]),
                 {"highway": "secondary_link", "oneway": "yes"})  # fmt: skip
    x = _only(_signalised_divided(extra=[bay]))
    assert len(x.arms) == 4
    south = max(x.arms, key=lambda a: a.direction[1])
    assert len(south.legs) == 2 and not south.link


def test_stop_signs_stand_right_of_their_drivers_and_just_behind_the_line():
    net = _build([_road(2, 90, 100.0, NORTH)])
    (it,) = _stops(net)
    arm = next(a for a in _only(net).arms if a.ctrl == "stop")
    assert it.facing == pytest.approx((0.0, 1.0), abs=1e-6)  # drivers go -z
    assert it.xz[0] > 3.0  # ... and their right is +x
    assert 0.5 <= it.xz[1] - arm.stop_t <= 7.5


# -- the opposite carriageway's bridge ------------------------------------------------------


def test_the_other_carriageways_bridge_is_built_beside_the_routes():
    on = np.abs(np.arange(XS[0], XS[-1] + 0.5)) <= 30.0
    w = list(range(101, 101 + len(XS)))
    xs = XS[::-1]
    w = w[::-1]
    a, b = int(np.flatnonzero(xs == 30.0)[0]), int(np.flatnonzero(xs == -30.0)[0])

    def way(i, lo, hi, **tags):
        return NetWay(i, tuple(w[lo : hi + 1]),
                      np.stack([xs[lo : hi + 1], np.full(hi + 1 - lo, -20.0)], 1),
                      {**DIV, **tags})  # fmt: skip

    ways = [way(2, 0, a), way(3, a, b, bridge="yes"), way(4, b, len(xs) - 1)]
    kw = dict(route=DIV, route_oneway=np.ones(len(on), np.int64))
    net = _build(ways, model=_model(3.6, bridge=on), **kw)
    (deck,) = net.decks
    assert deck.model.s[-1] == pytest.approx(60.0, abs=3.0)
    assert np.all(np.asarray(deck.model.bridge))
    ends = [p for sr in net.side_roads for p in sr.model.centre[[0, -1]]]
    for p in deck.model.centre[[0, -1]]:  # it joins the road at both abutments
        assert min(float(np.linalg.norm(p - q)) for q in ends) < 0.02
    assert not net.paved.contains(shapely.Point(0.0, -20.0))  # not ground: the valley shows
    assert net.corridor(3.0).contains(shapely.Point(0.0, -20.0))  # but inside the walls
    # A bridge with no route bridge beside it (a street over a creek) still ends there.
    assert not _build(ways, model=_model(3.6), **kw).decks


def test_a_window_street_joins_its_road_without_a_stop():
    """A short loop in front of houses, off a road and back onto it under the same name: no
    stop sign or line, and the ground between it and the road is not paved over."""
    b = MID + 8
    end = float(XS[b])
    loop = np.array([[0, 0], [2, 14], [10, 19], [end - 10, 19], [end - 2, 14], [end, 0]], float)

    def build(name):
        way = NetWay(2, (HERE, 21, 22, 23, 24, R[b]), loop, {**RES, "name": name})
        return _build([way], route={"highway": "tertiary", "name": "Main Street"})

    net = build("Main Street")
    assert {x.kind for x in net.intersections} == {"none"} and not _stops(net)
    asphalt = net.polygons["asphalt"]
    assert not asphalt.contains(shapely.Point(end / 2, 9.0))
    # The same loop under a name of its own is a side street: it stops at both ends.
    assert {x.kind for x in build("Loop Court").intersections} == {"stop"}


def test_the_loop_at_the_end_of_a_court_has_no_stop():
    """A court off the main road ending in a loop round an island: its foot is no junction."""
    loop = np.array([[0, 60], [14, 68], [18, 82], [10, 94], [-10, 94], [-18, 82], [-14, 68],
                     [0, 60]], float)  # fmt: skip
    name = {**RES, "name": "Small Court"}
    ways = [NetWay(2, (HERE, 40), np.array([[0, 0], [0, 60]], float), name),
            NetWay(3, (40, 41, 42, 43, 44, 45, 46, 40), loop, name)]  # fmt: skip
    net = _build(ways)
    kind = {n: x.kind for x in net.intersections for n in x.nodes}
    assert kind[HERE] == "stop" and kind.get(40, "none") == "none"
    assert len(_stops(net)) == 1


def test_a_strip_of_asphalt_lies_under_every_joint_of_a_median():
    """The curb of a median and the asphalt beside it have vertices of their own along the
    joint: the sky showed through in a dotted line."""
    net = _signalised_divided()
    strips = [p.mesh for p in net.pieces if p.name.startswith("seam_net")]
    tris = shapely.polygons(np.concatenate(
        [m.positions[m.triangles][:, :, [0, 2]] for m in strips]))  # fmt: skip
    under = shapely.union_all(tris)
    assert net.islands
    for isl in net.islands:
        joint = isl.boundary.buffer(0.01)
        assert joint.difference(under).area < 0.02 * joint.area
    top = net.height(np.concatenate([m.positions[:, [0, 2]] for m in strips]))
    y = np.concatenate([m.positions[:, 1] for m in strips])
    assert (y < top - 0.004).all() and (y > top - 0.01).all()


# -- the rulebook (geometry.junction_rules) ------------------------------------------------


def test_the_rulebook_gives_every_type_its_complete_set():
    def arm(d, ctrl, **kw):
        a = ix.Arm([_leg(d, key=str(d))], ctrl=ctrl)
        for k, v in kw.items():
            setattr(a, k, v)
        return a

    sig = arm((1, 0), "signal")
    assert arm_rules(sig, "signal") == ArmRules(heads=2, crosswalk=True, stop_line=True)
    assert arm_rules(sig, "signal", left_lanes=2).left_heads == 1
    leaving = ix.Arm([_leg((1, 0), True, False)])  # one-way, away: nobody arrives
    assert arm_rules(leaving, "signal") == ArmRules(crosswalk=True)
    assert arm_rules(arm((1, 0), "stop"), "stop") == ArmRules(sign="stop", stop_line=True)
    assert arm_rules(arm((1, 0), "stop", all_way=True), "all_way").all_way
    assert arm_rules(arm((1, 0), "yield"), "stop") == ArmRules(sign="yield")
    assert arm_rules(arm((1, 0), None), "none") == ArmRules()


def test_the_type_of_an_intersection_is_its_public_roads_and_control():
    net = _signalised_divided()
    t = junction_type(_only(net))
    assert (t.arms, t.control, t.divided) == (4, "signal", True)
    t = junction_type(_only(_build([_road(2, 90, 100.0, NORTH)])))
    assert (t.arms, t.control, t.name) == (3, "stop", "T stop")


# -- crosswalk patterns, bends and short streets --------------------------------------------


def _crossed(tags):
    cw = NetNode(900, (0.0, 9.0), {"highway": "crossing", **tags})
    return _only(_signalised_divided(crossings=[cw]))


def test_all_crosswalks_of_a_signal_take_the_one_pattern_the_map_names():
    assert {a.crosswalk for a in _crossed({"crossing:markings": "lines"}).arms} == {"lines"}
    assert {a.crosswalk for a in _crossed({"crossing:markings": "ladder"}).arms} == {"ladder"}
    # Mappers call bars with and without border lines a zebra: at signals they have them.
    assert {a.crosswalk for a in _crossed({"crossing:markings": "zebra"}).arms} == {"ladder"}


def test_a_street_that_rejoins_its_own_one_way_piece_has_no_control():
    """The far side of an island: the street goes on as one, nobody crosses."""
    legs = [_leg((-1, 0)), _leg((1, 0)), _leg((0.3, 1), True, True)]
    arms = [ix.Arm([lg]) for lg in legs]
    assert ix.decide_control(arms) == "none"
    # Another street there is a side street.
    legs[2] = _leg((0.3, 1), True, True, key="b")
    assert ix.decide_control([ix.Arm([lg]) for lg in legs]) == "stop"
    # And a mapped stop sign wins.
    arms = [ix.Arm([_leg((-1, 0))]), ix.Arm([_leg((1, 0))]), ix.Arm([_leg((0.3, 1), True, True)])]
    arms[2].evidence.add("stop")
    assert ix.decide_control(arms) == "stop"


def test_a_very_short_street_still_gets_its_stop_line():
    """A street cut off 6 m from the middle of a 10 m road, before its stop line would be."""
    stub = NetWay(2, (HERE, 90), np.array([[0.0, 0.0], [0.0, 6.0]]), NORTH)
    net = _build([stub], model=_model(5.0))
    x = next(x for x in net.intersections if HERE in x.nodes)
    stop = [a for a in x.arms if a.ctrl == "stop"]
    assert len(stop) == 1 and stop[0].stop_t is not None
    assert len(_stops(net)) == 1


def test_a_road_that_divides_well_before_the_crossing_is_not_part_of_it():
    """The two-way street divides 24 m before the lights: its split has no signs or lines, and
    the signal mapped there belongs to the crossing."""
    cross = {"highway": "secondary", "name": "Cross Road"}
    one = {**cross, "oneway": "yes"}
    ways = [
        NetWay(2, (50, 60), np.array([[0.0, 100.0], [0.0, 30.0]]), cross),
        NetWay(3, (60, 61, HERE), np.array([[0.0, 30.0], [4.0, 20.0], [0.0, 0.0]]), one),
        NetWay(4, (HERE, 62, 60), np.array([[0.0, 0.0], [-4.0, 20.0], [0.0, 30.0]]), one),
        NetWay(5, (HERE, 70), np.array([[0.0, 0.0], [0.0, -100.0]]), cross),
    ]
    net = _build(ways, nodes=[NetNode(60, (0.0, 30.0), {"highway": "traffic_signals"})])
    kind = {n: x.kind for x in net.intersections for n in x.nodes}
    assert kind[HERE] == "signal" and kind.get(60, "none") == "none"
    assert not _stops(net)


def test_a_crossing_mapped_without_its_paint_adds_no_lines_at_a_stop():
    """`highway=crossing` alone: the intersection claims it (the furniture would paint it, over
    the stop line) and paints nothing; with its paint known, it is a crosswalk."""
    for tags, want in (({}, None), ({"crossing": "uncontrolled"}, "lines")):
        node = NetNode(700, (0.0, 7.0), {"highway": "crossing", **tags})
        x = _only(_build([_road(2, 90, 100.0, NORTH, mid=91)], nodes=[node]))
        stem = next(a for a in x.arms if a.ctrl == "stop")
        assert 700 in x.crossings and stem.crosswalk == want and stem.stop_t is not None


def test_no_stop_line_lies_over_another_roads_crosswalk():
    line = shapely.box(0, 0, 7, 0.45)
    walks = [shapely.box(-1, -1, 2, 3), shapely.box(2.6, -1, 4, 3)]
    (left,) = _beside([line], walks)  # nor does a scrap stay between two crosswalks
    assert left.bounds == pytest.approx((4.0, 0.0, 7.0, 0.45))
    assert _beside([line], [])[0].equals(line)


def test_a_worn_brick_crosswalk_beside_two_others_is_one_too():
    from driftmaps.geometry.photo_road import Mouth

    brick, bare = Mouth(kind="brick"), Mouth(clear=True, likely_clear=True)
    assert ix._no_crosswalk([bare, brick, brick, brick]) == [False] * 4
    assert ix._no_crosswalk([bare, Mouth(kind="lines"), brick]) == [True, False, False]


def test_a_car_on_a_crosswalk_is_no_bars():
    from driftmaps.geometry.photo_road import Mouth

    plain, car = Mouth(scores=(0.026, 2.0, 0.0, 0.1)), Mouth(scores=(0.059, 3.4, 0.0, 0.1))
    assert ix._no_bars([plain, plain, car, plain]) == [True] * 4
    assert ix._no_bars([plain, car, car, None]) == [True, False, False, False]
    bars = Mouth(kind="ladder", scores=(0.2, 3.0, 0.0, 0.0))
    assert ix._no_bars([bars, plain, plain, car]) == [False, True, True, False]
