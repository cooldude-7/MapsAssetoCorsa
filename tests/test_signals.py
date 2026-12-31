"""Ontario traffic signals: every approach of a signalised junction, two heads each, no stop sign
under a signal, poles off the road with their arms over it."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geo.mapillary import MapFeature
from driftmaps.geo.project import LocalProjection
from driftmaps.geo.street_features import OsmNode, StreetFeatures
from driftmaps.geometry import furniture as fu
from driftmaps.geometry.clearance import BOULEVARD, CLEARANCE_M, DrivableSurface, clear_items
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.signals import (
    ARM_Y_M,
    HEAD_CLEAR_M,
    MAX_ARM_M,
    SIDE_ARM_M,
    STANDARD_ARM_M,
    SignalApproach,
    SignalPlan,
    SignalPole,
    approach_lanes,
    arm_reach,
    draw_pole,
    head_places,
    plan_junction,
    signalised,
)
from driftmaps.geometry.street_items import (
    LIGHT_STREET,
    SIGN_STOP,
    SIGN_YIELD,
    SIGNAL_TRAFFIC,
    StreetItem,
)

PROJ = LocalProjection(43.44, -79.82)


@dataclass
class Edge:
    way: int
    u: int
    v: int
    dir: int = 1


class FakeRoute:
    def __init__(self, nodes_xz, edges, ways, stubs=()):
        self.nodes = {k: tuple(_lonlat(xz)) for k, xz in nodes_xz.items()}
        self.edges = tuple(edges)
        self.ways = ways
        self.stubs = tuple(stubs)

    def node_path(self):
        return [self.edges[0].u] + [e.v for e in self.edges]


def _lonlat(xz) -> np.ndarray:
    x, z = xz
    return PROJ.from_xy(np.array([x, -z]))


def ground(xz):
    return np.zeros(len(np.asarray(xz).reshape(-1, 2)))


def _model() -> RoadModel:
    x = np.arange(0.0, 1001.0)
    c = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    return RoadModel(x.copy(), c, 7.0, 0.0, True, False)  # a 4-lane road, 14 m wide


ARTERIAL = {"highway": "secondary", "name": "Brant Street", "lanes": "4",
            "turn:lanes:forward": "left|through|through;right",
            "turn:lanes:backward": "left|through|through;right"}  # fmt: skip
SIDE = {"highway": "tertiary", "name": "Caroline Street", "lanes": "2"}
# The route (an arterial along +X) crosses a tertiary at x = 500, signalised.
ROUTE = FakeRoute(
    {1: (0, 0), 2: (500, 0), 3: (1000, 0), 4: (500, -100), 5: (500, 100)},
    [Edge(11, 1, 2), Edge(12, 2, 3)],
    {11: ARTERIAL, 12: ARTERIAL, 13: SIDE},
    [(2, 13, 4), (2, 13, 5)],
)
SIGNAL = OsmNode(99, *_lonlat((500.0, 0.0)), {"highway": "traffic_signals"})


def _plan(route=ROUTE, nodes=(SIGNAL,), **kw):
    m = _model()
    feats = StreetFeatures(tuple(nodes), ())
    args = dict(s_range=(0.0, 1000.0), way_id=np.where(m.s < 500.0, 11, 12), osm=feats)
    return fu.plan_furniture(m, PROJ, route, ground, **(args | kw)), m


def test_approach_lanes_from_osm_tags():
    assert approach_lanes(ARTERIAL, True) == (2, 1)  # left | through | through;right
    assert approach_lanes({"lanes": "4"}, None) == (2, 0)
    assert approach_lanes({"lanes": "2"}, False) == (1, 0)
    assert approach_lanes({"lanes:forward": "3", "lanes:backward": "1"}, True) == (3, 0)
    assert approach_lanes({"lanes:forward": "3", "lanes:backward": "1"}, False) == (1, 0)
    assert approach_lanes({"oneway": "yes", "turn:lanes": "left|left|through|right"}, True) == (
        1,
        2,
    )
    assert approach_lanes({}, None) == (1, 0)


def test_two_heads_on_every_approach():
    plan, m = _plan()
    sig = plan.signals
    assert len(sig.junctions) == 1 and sig.approaches == 4
    arms = [p for p in sig.poles if p.heads]
    assert len(arms) == 4  # one corner pole per approach, side streets included
    by_axis = {tuple(np.round(p.axis).astype(int)): p for p in arms}
    for axis, go, name in (((1, 0), True, "Caroline Street"), ((-1, 0), True, "Caroline Street"),
                           ((0, 1), False, "Brant Street"), ((0, -1), False, "Brant Street")):
        p = by_axis[axis]
        assert len(p.heads) == 1 and p.go == go and p.name == name
    stats = sig.stats()
    assert stats["heads"] == 8  # on the far right's arm and on the far left's pole
    # Each corner pole carries the second head of the approach from its left, not its own's.
    assert all(len(p.side) == 1 for p in arms)
    assert all(abs(float(p.side[0] @ p.axis)) < 0.1 for p in arms)  # a crossing approach
    # ... and shows that approach's colour: green when it is the route's (it travels along X).
    assert all(p.side_go == [abs(float(p.side[0][0])) > 0.5] for p in arms)
    assert stats["ped_heads"] == 8 and stats["push_buttons"] == 8
    items = [it for it in plan.items if it.kind == SIGNAL_TRAFFIC]
    assert len(items) == len(sig.poles)
    assert sum(1 for it in plan.items if it.kind == LIGHT_STREET and it.text == "on_pole") == 4


def test_no_stop_sign_on_a_signalised_approach():
    # Without the signal the tertiary-class side street would stop; the network's (wrongly
    # facing) stop sign on the side street's approach is dropped too.
    wrong = StreetItem(SIGN_STOP, (494.0, 0.0, 12.0), (0.0, -1.0), "rule", ref="junction:2")
    yield_ = StreetItem(SIGN_YIELD, (507.0, 0.0, -14.0), (0.0, -1.0), "osm")
    far = StreetItem(SIGN_STOP, (800.0, 0.0, 12.0), (-1.0, 0.0), "osm")
    plan, _ = _plan(items=[wrong, yield_, far])
    stops = [it for it in plan.items if it.kind in (SIGN_STOP, SIGN_YIELD)]
    assert stops == [far] and plan.stops_under_signals == 2
    # The same junction without signals keeps its stop signs.
    plan, _ = _plan(nodes=(), items=[wrong])
    assert any(it.kind == SIGN_STOP for it in plan.items) and not plan.signals.junctions
    # A signalised junction this layer does not plan (in the run-off, beyond B): the
    # network's stop sign by its OSM signal node goes too; a photographed one stays.
    node = OsmNode(98, *_lonlat((960.0, 0.0)), {"highway": "traffic_signals"})
    runoff = StreetItem(SIGN_STOP, (975.0, 0.0, 12.0), (0.0, 1.0), "rule", ref="junction:77")
    seen = StreetItem(SIGN_STOP, (975.0, 0.0, -12.0), (0.0, -1.0), "mapillary")
    plan, _ = _plan(nodes=(SIGNAL, node), items=[runoff, seen], s_range=(0.0, 900.0))
    stops = [it for it in plan.items if it.kind == SIGN_STOP]
    assert [it.source for it in stops] == ["mapillary"]


def test_signal_poles_stay_off_the_road_and_arms_reach_over_it():
    plan, m = _plan()
    surf = DrivableSurface.build(m)
    poles = {p.ref: p for p in plan.signals.poles}
    for it in plan.items:
        if it.kind != SIGNAL_TRAFFIC:
            continue
        xz = np.array([[it.position[0], it.position[2]]])
        assert surf.distance(xz)[0] >= CLEARANCE_M - 0.02
        p = poles[it.ref]
        if p.post or abs(p.axis[1]) > 0.5:
            continue  # posts; side-street arms reach over the side street (not built here)
        # A route approach's arm spans from its pole to beyond the leftmost head.
        lat = abs(it.position[2])
        assert arm_reach(p, xz[0]) > lat - min(off for off, _ in p.heads)
        assert arm_reach(p, xz[0]) < 15.5


def test_signal_meshes_have_heads_at_ontario_heights():
    plan, m = _plan()
    meshes = fu.furniture_meshes(plan, m, names=fu.street_names(plan.items, plan.signals))
    signs = np.concatenate([fm.mesh.positions for fm in meshes if fm.name.startswith("signs_")])
    near = np.hypot(signs[:, 0] - 500.0, signs[:, 2]) < 30.0
    ys = signs[near, 1]
    over = ys[(ys > 4.5) & (ys < 8.0)]  # overhead heads and name signs (not the luminaire)
    assert len(over) and over.min() >= HEAD_CLEAR_M - 0.01  # lenses of the overhead heads
    assert over.max() <= ARM_Y_M  # under the arm
    names = fu.street_names(plan.items, plan.signals)
    assert {"Brant Street", "Caroline Street"} <= set(names)


def test_signalised_by_osm_node_or_mapillary_light():
    j = np.array([0.0, 0.0])
    assert signalised(j, np.array([[25.0, 3.0]]), np.zeros((0, 2)), np.zeros((0, 2)))
    assert not signalised(j, np.array([[60.0, 0.0]]), np.zeros((0, 2)), np.zeros((0, 2)))
    # a signal node nearer another junction belongs to it
    assert not signalised(j, np.array([[30.0, 0.0]]), np.zeros((0, 2)), np.array([[45.0, 0.0]]))
    assert signalised(j, np.zeros((0, 2)), np.array([[10.0, 12.0]]), np.zeros((0, 2)))
    lon, lat = _lonlat((500.0, 8.0))
    light = MapFeature("t1", "object--traffic-light--general-upright", float(lon), float(lat),
                       90.0, "2023-06-01T00:00:00Z", "2023-06-01T00:00:00Z")  # fmt: skip
    plan, _ = _plan(nodes=(), mapillary=[light])
    assert len(plan.signals.junctions) == 1
    # ... or by the network's junction control (mapped or inferred signals).
    plan, _ = _plan(nodes=(), signal_nodes={2})
    assert len(plan.signals.junctions) == 1 and plan.signals.nodes == {2}
    assert not _plan(nodes=())[0].signals.junctions


def test_t_junction_gets_poles_for_all_three_approaches():
    legs = [
        SignalApproach(np.array([-1.0, 0.0]), 7.0, ARTERIAL, True, on_route=True),
        SignalApproach(np.array([1.0, 0.0]), 7.0, ARTERIAL, False, on_route=True),
        SignalApproach(np.array([0.0, 1.0]), 3.5, SIDE),
    ]
    poles, reach = plan_junction(7, np.array([0.0, 0.0]), legs)
    arms = [p for p in poles if p.heads]
    assert len(arms) == 3 and reach > 0
    side = next(p for p in arms if p.axis[1] < -0.5)  # the side street's approach (going -Z)
    # its far-right pole stands across the arterial (z < -7) on the driver's right (x > 0)
    assert side.xz[1] < -7.0 and side.xz[0] > 0.0
    assert all(p.ped for p in poles)
    with pytest.raises(StopIteration):
        next(p for p in arms if p.axis[1] > 0.5)  # nobody arrives from the missing leg


def test_a_divided_road_crossing_is_one_intersection():
    # The route (+X) crosses a divided road: its southbound carriageway at x = 492, the
    # northbound one at x = 508, one OSM signal node between them.
    sb = {"highway": "primary", "oneway": "yes", "lanes": "2", "name": "Dundas Street"}
    route = FakeRoute(
        {1: (0, 0), 2: (492, 0), 3: (508, 0), 4: (1000, 0), 5: (492, -100), 6: (492, 100),
         7: (508, -100), 8: (508, 100)},
        [Edge(11, 1, 2), Edge(11, 2, 3), Edge(11, 3, 4)],
        {11: SIDE | {"name": "Caroline Street"}, 21: sb, 22: sb},
        [(2, 21, 5), (2, 21, 6), (3, 22, 7), (3, 22, 8)],
    )  # fmt: skip
    m = _model()
    feats = StreetFeatures((SIGNAL,), ())
    plan = fu.plan_furniture(m, PROJ, route, ground, s_range=(0.0, 1000.0),
                             way_id=np.full(len(m), 11), osm=feats)  # fmt: skip
    sig = plan.signals
    assert len(sig.junctions) == 1 and sig.nodes == {2, 3}
    arms = [p for p in sig.poles if p.heads]
    assert len(arms) == 4  # EB, WB on the route; NB, SB on the divided road
    for p in arms:
        if abs(p.axis[1]) < 0.5:
            continue
        r = np.array([-p.axis[1], p.axis[0]])
        xs = [float((p.origin + r * off)[0]) for off, _ in p.heads]
        # Southbound (+Z) traffic keeps right, on the west carriageway; northbound on the east.
        want = 492.0 if p.axis[1] > 0 else 508.0
        assert len(xs) == 1 and abs(xs[0] - want) <= 3.6
        assert p.name == "Caroline Street"


DIVIDED = {"highway": "primary", "lanes": "4", "oneway": "yes", "name": "Dundas Street"}


def _wide(median=(-2.0, 1.0)):
    """A divided arterial along X (34 m of pavement, four lanes each way) and a side road."""
    side = {"highway": "secondary", "lanes": "2", "name": "Third Line"}
    wide = dict(extent=(-16.0, 18.0), span=(1.0, 15.0), median=median)
    return [
        SignalApproach(np.array([-1.0, 0.0]), 18.0, DIVIDED, None, 0, True, **wide),
        SignalApproach(np.array([1.0, 0.0]), 18.0, DIVIDED, None, 0, True, **wide),
        SignalApproach(np.array([0.0, 1.0]), 3.5, side),
        SignalApproach(np.array([0.0, -1.0]), 3.5, side),
    ]


def test_a_divided_road_has_its_second_head_in_the_far_median():
    poles, _ = plan_junction(7, np.zeros(2), _wide())
    for axis in ((1.0, 0.0), (-1.0, 0.0)):
        t = np.array(axis)
        r = np.array([-t[1], t[0]])
        arm = next(p for p in poles if p.heads and np.allclose(p.axis, t))
        ((along, _),) = arm.arm_heads(arm.xz)
        assert along <= STANDARD_ARM_M  # never "stretched super far" across the road
        assert 1.0 < float(arm.xz @ r) - along < 15.0  # over the arriving lanes
        second = next(p for p in poles if p.median and np.allclose(p.axis, t))
        assert float(second.xz @ t) > 3.5 and -1.0 <= float(second.xz @ r) <= 2.0
        assert np.allclose(second.side[0], -t) and second.side_arm(0, second.xz) == 0.0


def test_no_head_goes_to_a_corner_a_driver_does_not_look_at():
    """Without a median the far-left corner is 18 m from the lanes: both on the right pole."""
    poles, _ = plan_junction(7, np.zeros(2), _wide(None))
    for p in (p for p in poles if p.heads and abs(p.axis[0]) > 0.5):
        assert [np.allclose(f, -p.axis) for f in p.side].count(True) == 1


def test_a_far_left_head_hangs_from_a_short_arm():
    pole = SignalPole("sig:1:0", np.array([20.0, -12.0]), np.zeros(2), axis=np.array([0.0, -1.0]),
                      side=[np.array([-1.0, 0.0])], side_go=[True], side_lat=[-1.0])  # fmt: skip
    assert pole.side_arm(0, pole.xz) == SIDE_ARM_M[1]
    assert pole.side_arm(0, np.array([20.0, -5.0])) == 4.0
    assert pole.side_arm(0, np.array([20.0, -2.0])) == 0.0


def test_a_head_hangs_over_its_lanes_or_at_the_end_of_the_longest_arm():
    pole = SignalPole("sig:1:0", np.zeros(2), np.zeros(2), axis=np.array([1.0, 0.0]),
                      heads=[(5.0, "through")], edge=6.0)  # fmt: skip
    assert pole.arm_heads(np.array([20.0, 9.0])) == [(4.0, "through")]
    assert pole.arm_heads(np.array([20.0, 15.0])) == [(9.0, "through")]
    assert pole.arm_heads(np.array([20.0, 30.0])) == [(MAX_ARM_M, "through")]


def test_a_median_pole_without_room_goes_to_the_corner():
    def fit(road):
        pole = SignalPole("sig:1:0m", np.array([12.0, 0.0]), np.zeros(2), np.array([1.0, 0.0]),
                          side=[np.array([-1.0, 0.0])], side_go=[True], side_lat=[1.0],
                          median=True, corner=np.array([12.0, -14.0]))  # fmt: skip
        plan = SignalPlan([pole])
        fu._fit_poles(plan, DrivableSurface(road, road, [], []))
        return plan.poles[0]

    road = shapely.box(-50, -12, 60, 12)
    inside = fit(road.difference(shapely.box(18, -1, 60, 1)))
    assert inside.median and inside.xz[0] > 18.0 and abs(inside.xz[1]) < 1.0
    corner = fit(road)
    assert not corner.median and corner.xz[1] < -12.0


def test_side_roads_that_leave_along_the_road_keep_its_signals():
    legs = _wide()[:2] + [SignalApproach(np.array([0.95, 0.31]), 3.5, SIDE)]
    poles, _ = plan_junction(7, np.zeros(2), legs)
    assert sum(bool(p.heads) for p in poles) == 3


def test_one_pole_on_a_median_nose():
    far = SignalPole("sig:1:0m", np.array([0.0, 0.0]), np.zeros(2), axis=np.array([1.0, 0.0]),
                     side=[np.array([-1.0, 0.0])], median=True)  # fmt: skip
    posts = [SignalPole(f"sig:1:p{k}", np.array([0.5 + k, 0.3]), np.zeros(2), post=True,
                        ped=[np.array([0.0, 1.0])], buttons=[np.array([0.0, 1.0])])
             for k in range(2)]  # fmt: skip
    plan = SignalPlan([*posts, far])
    fu._fit_poles(plan, None)
    (one,) = plan.poles
    assert one is far and len(one.ped) == 2 and len(one.buttons) == 2


def _off_x(poles):
    """{ref: (metres right of the approach's axis, along it)} of an eastbound approach's poles."""
    return {p.ref: (float(p.xz[1]), float(p.xz[0])) for p in poles}


def _pole(ref, xz, **kw):
    east = np.array([1.0, 0.0])
    return SignalPole(ref, np.array(xz, float), np.zeros(2), east, **kw)


def _left_pole(xz=(12.0, -8.5), lat=0.0):
    return _pole("sig:1:0s", xz, side=[np.array([-1.0, 0.0])], side_go=[True], side_lat=[lat],
                 corner=np.array(xz, float))  # fmt: skip


def _right_pole(xz=(12.0, 8.5), head=5.0):
    return _pole("sig:1:0", xz, heads=[(head, "through")], edge=6.0)


def test_a_far_left_pole_moves_away_from_the_lanes_not_over_them():
    road = shapely.box(-60, -7, 60, 7).union(shapely.box(-7, -60, 7, 60))
    wide = road.union(shapely.box(-60, -12, 60, 7))  # the left side reaches 5 m farther out
    plan = SignalPlan([_right_pole(), _left_pole()])
    fu._fit_poles(plan, DrivableSurface(wide, wide, [], []))
    at = _off_x(plan.poles)
    assert at["sig:1:0s"][0] < -12.5 and at["sig:1:0s"][1] == pytest.approx(12.0, abs=2.0)
    assert at["sig:1:0"] == (8.5, 12.0)


@pytest.mark.parametrize("full", ["left", "right"])
def test_an_approach_keeps_two_heads_when_a_corner_has_no_room(full):
    """Asphalt all over one far corner: its head goes on the other corner's pole."""
    road = shapely.box(-60, -7, 60, 7)
    side = shapely.box(-60, -60, 60, 0) if full == "left" else shapely.box(-60, 0, 60, 60)
    ground = road.union(side)
    plan = SignalPlan([_right_pole(), _left_pole()])
    fu._fit_poles(plan, DrivableSurface(ground, ground, [], []))
    (pole,) = plan.poles
    heads = [h for h, t in head_places(pole, pole.xz) if t[0] > 0.9]
    assert len(heads) == 2 and abs(heads[0][1] - heads[1][1]) >= 3.0


def test_a_head_on_a_crossing_streets_pole_out_of_sight_goes_to_the_right():
    """The far-left corner is so wide that the pole there stands far beside the lanes."""

    def heads(z):
        host = _pole("sig:1:1", (12.0, z), heads=[(-20.0, "through")],
                     side=[np.array([-1.0, 0.0])], side_go=[True], side_lat=[0.0])  # fmt: skip
        host.axis, host.edge = np.array([0.0, -1.0]), -20.0
        poles = [_right_pole(), host]
        fu._side_heads_in_sight(poles)
        return [float(h[1]) for p in poles for h, t in head_places(p, p.xz) if t[0] > 0.9]

    assert min(heads(-10.0)) < -3.0  # near enough: it stays
    assert len(heads(-24.0)) == 2 and min(heads(-24.0)) > 0.0


def test_the_two_heads_of_an_approach_do_not_hide_each_other():
    """The far median lies right of the approach's own: in line with the primary head, that one
    moves out along its arm; right of the pole's arm, the second head goes to the corner."""
    road = shapely.box(-60, -20, 60, 20)
    kw = dict(side=[np.array([-1.0, 0.0])], side_go=[True], side_lat=[1.0], median=True)

    def fit(median_z):
        ground = road.difference(shapely.box(14, median_z - 1, 60, median_z + 1))
        median = _pole("sig:1:0m", (16.0, median_z), corner=np.array([16.0, -21.5]), **kw)
        plan = SignalPlan([_right_pole((16.0, 21.5), head=13.0), median])
        plan.poles[0].edge = 16.0
        fu._fit_poles(plan, DrivableSurface(ground, ground, [], []))
        return plan.poles

    lat = {p.ref: head_places(p, p.xz)[0][0][1] for p in fit(12.0)}
    assert lat["sig:1:0"] - lat["sig:1:0m"] >= 3.0
    assert not any(p.median for p in fit(17.0))


def test_two_left_turn_lanes_get_a_head_of_their_own_on_the_median():
    """OTM Book 12, fully protected left turns; it hangs left of the pole and shows red."""
    pole = _pole("sig:1:0m", (16.0, 1.0), side=[np.array([-1.0, 0.0])], side_go=[True],
                 side_lat=[0.0], median=True)  # fmt: skip

    def boxes(turn):
        """Where the parts of the drawn pole are (Z), from a builder that only notes them."""
        z = []
        note = type("Note", (), {"__getattr__": lambda _, name: (
            lambda c, *a, **k: z.append(float(np.asarray(c, float).reshape(-1, 3)[0, 2])))})()
        pole.turn = turn
        draw_pole(SimpleNamespace(furn=note, signs=note), pole, np.array([16.0, 0.0, 1.0]),
                  lambda xz: np.zeros(len(np.reshape(xz, (-1, 2)))), {}, (0.0, 0.0))
        return z

    alone, both = boxes([]), boxes([np.array([-1.0, 0.0])])
    assert len(both) > len(alone)
    assert min(both) < min(alone) - 0.8  # north of it: left of eastbound drivers


def test_the_second_head_is_not_nearer_than_the_first_when_the_crosswalk_is_close():
    """A T junction: the side street's pole carries the main street's second head. With the
    main street's crosswalk close to the junction the stop line is close too, and that pole
    stands farther along the street: both heads 12 m and more past the stop line."""
    main = {"highway": "secondary", "lanes": "2", "name": "Elm Street"}
    side = {"highway": "residential", "name": "Fir Lane"}

    def legs(crosswalk):
        return [SignalApproach(np.array([-1.0, 0.0]), 5.5, main, crosswalk=crosswalk),
                SignalApproach(np.array([1.0, 0.0]), 5.5, main, crosswalk=12.0),
                SignalApproach(np.array([0.0, 1.0]), 3.0, side, crosswalk=10.0)]  # fmt: skip

    t = np.array([1.0, 0.0])  # the traffic that arrives on leg 0
    for crosswalk, moved in ((12.0, False), (5.5, True)):
        poles, _ = plan_junction(7, np.zeros(2), legs(crosswalk))
        stop = -(crosswalk + 2.7)
        past = [float(h @ t) - stop for p in poles for h, ht in head_places(p, p.xz)
                if float(ht @ t) > 0.9]  # fmt: skip
        assert len(past) == 2 and min(past) >= (13.0 if moved else 12.0)
        host = next(p for p in poles if p.heads and abs(p.axis[1]) > 0.9)  # the side street's
        assert any(np.allclose(f, -t) for f in host.side)  # carries it, no pole beside it
        assert (float(host.xz @ t) > 4.6) == moved
        assert len([p for p in poles if not p.post]) == 4


def _service_road():
    """6 m of grass beside an eastbound street, then a service road: behind that road an arm
    would end 9 m beside the lanes."""
    road = shapely.box(-60, -7, 60, 7).union(shapely.box(-7, -60, 7, 7))
    grass, service = shapely.box(-60, 7, 60, 13), shapely.box(-60, 13, 60, 20)
    whole = shapely.union_all([road, grass, service])
    return DrivableSurface(whole, road.union(service), [], [], "right", grass)


def test_a_pole_stands_on_the_boulevard_where_a_service_road_runs_along_the_street():
    plan, surface = SignalPlan([_right_pole(), _left_pole()]), _service_road()
    fu._fit_poles(plan, surface)
    pole = next(p for p in plan.poles if p.heads)
    assert pole.boulevard and 8.0 < pole.xz[1] < 12.0
    ((arm, _),) = pole.arm_heads(pole.xz)
    assert pole.xz[1] - arm == pytest.approx(5.0)  # the head hangs over its lane
    # The later pass that keeps things off the pavement leaves it there.
    item = fu._item(fu.SIGNAL_TRAFFIC, pole.xz, np.array([-1.0, 0.0]), lambda xz: np.zeros(len(xz)),
                    "rule", BOULEVARD, pole.ref)  # fmt: skip
    sizes = dict(plate_width=lambda kind: 0.0, sign_gap_m=0.3, pole_edge_m=1.5)
    (kept,) = clear_items([item], surface, lambda xz: np.zeros(len(xz)), **sizes).items
    assert kept.position[2] == pytest.approx(pole.xz[1], abs=0.05)


def test_both_heads_hang_on_the_arm_at_a_very_wide_corner():
    pole = _right_pole(xz=(12.0, 17.0))  # 11 m beside the lanes' edge
    assert fu._second_on_arm(pole) and len(pole.arm_heads(pole.xz)) == 2
    a, b = (along for along, _ in pole.arm_heads(pole.xz))
    assert abs(a - b) == pytest.approx(fu.HEADS_APART_M, abs=0.1)
    assert not fu._second_on_arm(_right_pole())  # an ordinary corner


def test_the_far_median_head_stands_where_the_road_beyond_runs():
    """The road bends 10 degrees at the junction: its median is not straight ahead."""
    legs = _wide()
    a = np.radians(10.0)
    legs[1].direction, legs[1].crosswalk = np.array([np.cos(a), np.sin(a)]), 12.0
    poles, _ = plan_junction(7, np.zeros(2), legs)
    pole = next(p for p in poles if p.median and np.allclose(p.axis, (1.0, 0.0)))
    on = legs[1].direction
    assert float(pole.xz @ on) >= 15.0  # behind its crosswalk
    assert abs(float(pole.xz @ [-on[1], on[0]]) - 1.0) < 0.05  # 1 m from the median's right edge
