"""Lane layout from OSM lane tags and the lines Ontario paints (`geometry.lanes`), the town
signal rule (`street_items.approach_stops`) and turn arrows (`furniture.arrow_kind`)."""

from __future__ import annotations

import numpy as np
import pytest
import shapely

from driftmaps.geometry.furniture import arrow_kind
from driftmaps.geometry.intersections import (
    ARROW_LEN_M,
    Arm,
    Intersection,
    Leg,
    arrow_pieces,
    arrow_polygons,
    seen_turns,
    turn_mids,
)
from driftmaps.geometry.lanes import (
    BROKEN_GAP_M,
    BROKEN_LINE_M,
    PaintLine,
    WayLanes,
    line_tag,
    paint_lines,
    road_lanes,
    way_lanes,
)
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.street_items import approach_stops, signalized


def test_way_lanes_from_tags():
    assert way_lanes({"highway": "residential"}) == WayLanes(1, 1, tagged=False)
    two = way_lanes({"highway": "primary", "lanes": "4"})
    assert (two.forward, two.backward, two.tagged) == (2, 2, True)
    tags = {"highway": "secondary", "lanes": "3", "lanes:forward": "2", "lanes:backward": "1",
            "turn:lanes:forward": "left|through"}  # fmt: skip
    along = way_lanes(tags)
    assert (along.forward, along.backward, along.turn_forward) == (2, 1, ("left", "through"))
    against = way_lanes(tags, along=False)  # driven against the way: the directions swap
    assert (against.forward, against.backward, against.turn_backward) == (1, 2, ("left", "through"))
    one = way_lanes({"highway": "primary", "oneway": "yes", "lanes": "4",
                     "turn:lanes": "left|through|through|through"})  # fmt: skip
    assert (one.forward, one.backward) == (4, 0)
    assert one.turn_forward == ("left", "through", "through", "through")
    # turn:lanes that does not match the lane count is ignored; "none" means no arrow.
    assert way_lanes({"oneway": "yes", "lanes": "2", "turn:lanes": "left|"}).turn_forward == (
        "left",
        "",
    )
    assert way_lanes({"oneway": "yes", "lanes": "3", "turn:lanes": "left|"}).turn_forward == ()


def test_lane_layout_spans_and_centres():
    n = 5
    hw = np.full(n, 7.2)  # 3 lanes of 4.8 m: two forward (right), one back (left)
    lanes = road_lanes(hw, [WayLanes(2, 1)] * n)
    assert lanes.lane_w[0] == pytest.approx(4.8)
    assert lanes.centre[0] == pytest.approx(2.4)  # 2.4 m left of the centreline
    assert lanes.span(0, True) == pytest.approx((-7.2, 2.4))
    assert lanes.span(0, False) == pytest.approx((2.4, 7.2))
    assert lanes.lane_centres(0, True) == pytest.approx([0.0, -4.8])  # left to right
    one = road_lanes(np.full(n, 5.4), [WayLanes(3, 0)] * n)
    assert one.span(0, False) is None  # a one-way: no lane the other way
    assert one.lane_centres(0, True) == pytest.approx([3.6, 0.0, -3.6])
    # Left-hand traffic mirrors it.
    lh = road_lanes(hw, [WayLanes(2, 1)] * n, right_hand=False)
    assert lh.centre[0] == pytest.approx(-2.4) and lh.span(0, True) == pytest.approx((-2.4, 7.2))


def _lines(lanes, n, *, urban, highway, oneway=0, centre_ok=True, tags=()):
    s = np.arange(n, dtype=float)
    return paint_lines(
        s, lanes, urban=np.full(n, urban), highway=[highway] * n, centre_ok=np.full(n, centre_ok),
        edge_ok=np.ones(n, bool), oneway=np.full(n, oneway),
        lined=np.full(n, line_tag(dict(tags))),
    )  # fmt: skip


def test_rural_main_road_has_its_lines_and_a_small_one_none():
    n = 40
    lanes = road_lanes(np.full(n, 3.4), [WayLanes(1, 1)] * n)
    assert not _lines(lanes, n, urban=False, highway="tertiary")
    assert _lines(lanes, n, urban=False, highway="tertiary", tags={"lane_markings": "yes"})
    assert _lines(lanes, n, urban=False, highway="tertiary", tags={"maxspeed": "80"})
    unmarked = _lines(lanes, n, urban=False, highway="secondary", tags={"lane_markings": "no"})
    assert not [ln for ln in unmarked if ln.role == "centre"]
    lines = _lines(lanes, n, urban=False, highway="secondary")
    centre = [ln for ln in lines if ln.role == "centre"]
    edges = [ln for ln in lines if ln.role == "edge"]
    assert len(centre) == 2 and all(ln.colour == "yellow" and ln.keep.all() for ln in centre)
    assert sorted(float(ln.offset[0]) for ln in centre) == pytest.approx([-0.12, 0.12])
    assert {ln.colour for ln in edges} == {"white"}
    assert sorted(float(ln.offset[0]) for ln in edges) == pytest.approx([-3.2, 3.2])
    assert not [ln for ln in lines if ln.role == "lane"]


def test_urban_one_way_lanes_and_turn_lane_line():
    n = 60
    turns = ("left", "", "")
    lanes = road_lanes(np.full(n, 5.4), [WayLanes(3, 0, turns)] * n)
    lines = _lines(lanes, n, urban=True, highway="primary", oneway=1)
    assert not [ln for ln in lines if ln.role in ("edge", "centre")]  # curbs, no centre
    lane = sorted((ln for ln in lines if ln.role == "lane"), key=lambda ln: -ln.offset[0])
    assert len(lane) == 2 and all(ln.colour == "white" for ln in lane)
    assert [float(ln.offset[0]) for ln in lane] == pytest.approx([1.8, -1.8])
    assert lane[0].keep.all()  # beside the left-turn lane: solid
    period = BROKEN_LINE_M + BROKEN_GAP_M
    assert lane[1].keep.mean() == pytest.approx(BROKEN_LINE_M / period, abs=0.05)  # 3 m / 6 m


def test_urban_centre_lines_by_class():
    n = 30
    two = road_lanes(np.full(n, 3.3), [WayLanes(1, 1)] * n)
    assert not _lines(two, n, urban=True, highway="residential")  # local street: no lines
    collector = [ln for ln in _lines(two, n, urban=True, highway="tertiary") if ln.role == "centre"]
    assert len(collector) == 1 and collector[0].keep.all()  # a single solid yellow
    assert not _lines(two, n, urban=True, highway="tertiary", tags={"lane_markings": "no"})
    four = road_lanes(np.full(n, 7.0), [WayLanes(2, 2)] * n)
    arterial = [ln for ln in _lines(four, n, urban=True, highway="secondary")]
    assert len([ln for ln in arterial if ln.role == "centre"]) == 2  # double solid
    assert len([ln for ln in arterial if ln.role == "lane"]) == 2  # one per direction


def test_no_lane_line_on_a_residential_street():
    n = 60
    two = road_lanes(np.full(n, 3.6), [WayLanes(2, 0)] * n)
    assert not _lines(two, n, urban=True, highway="residential", oneway=1)
    assert _lines(two, n, urban=True, highway="tertiary", oneway=1)
    marked = {"lane_markings": "yes"}
    assert _lines(two, n, urban=True, highway="residential", oneway=1, tags=marked)
    turn = road_lanes(np.full(n, 3.6), [WayLanes(2, 0, ("left", "through"))] * n)
    assert _lines(turn, n, urban=True, highway="residential", oneway=1)


def test_one_way_rural_edges_yellow_left():
    n = 20
    lanes = road_lanes(np.full(n, 3.6), [WayLanes(2, 0)] * n)
    edges = [ln for ln in _lines(lanes, n, urban=False, highway="primary", oneway=1)
             if ln.role == "edge"]  # fmt: skip
    left = [ln for ln in edges if ln.offset[0] > 0]
    right = [ln for ln in edges if ln.offset[0] < 0]
    assert [ln.colour for ln in left] == ["yellow"] and [ln.colour for ln in right] == ["white"]


def test_town_signals_rule():
    assert signalized("secondary", ["primary"]) and signalized("tertiary", ["primary"])
    assert not signalized("residential", ["primary"])  # a local street stops
    assert not signalized("tertiary", ["tertiary"])  # two collectors: no rule-made signal
    assert not signalized("primary_link", ["primary"])
    assert approach_stops("secondary", ["primary", "secondary"], urban=True,
                          crossing=["primary"]) == "signal"  # fmt: skip
    assert approach_stops("secondary", ["primary"]) == "stop"  # rural: the old rule
    assert approach_stops("residential", ["primary"], urban=True) == "stop"
    assert approach_stops("secondary", ["primary"], urban=True, mapped="stop") == "stop"


def test_arrow_kinds():
    assert arrow_kind("left") == "arrow:left"
    assert arrow_kind("through;right") == "arrow:straight_right"
    assert arrow_kind("left;through") == "arrow:left_straight"
    assert arrow_kind("") is None and arrow_kind("none") is None


def test_turn_arrows_curve_to_their_side():
    left, right = np.vstack(arrow_pieces("left")), np.vstack(arrow_pieces("right"))
    assert left[:, 0].min() == 0.0 and left[:, 0].max() == pytest.approx(ARROW_LEN_M)
    assert left[np.argmax(left[:, 1]), 0] == pytest.approx(ARROW_LEN_M - 0.5)  # the head's tip
    assert left[:, 1].min() == pytest.approx(-left[:, 1].max(), abs=0.05)  # in the lane's middle
    assert np.sort(right[:, 1]) == pytest.approx(np.sort(-left[:, 1]))
    both = shapely.union_all(arrow_polygons("left_straight", np.zeros(2), np.array([1.0, 0.0])))
    assert both.geom_type == "Polygon" and both.is_valid  # one shaft, two heads
    for turn in ("left", "right", "straight", "straight_right"):
        assert all(shapely.Polygon(p).is_valid for p in arrow_pieces(turn))


def _photo_lanes(n, count, solids):
    """`count` lanes 3.5 m wide one way; `solids`: per line, left to right, how far it is solid
    back from the end of the road."""
    lanes = road_lanes(np.full(n, 1.75 * count), [WayLanes(count, 0)] * n)
    m = np.arange(n - 1) + 0.5
    for k, far in enumerate(solids):
        keep = (m % 9.0 < 3.0) | (n - 1 - m < far)
        off = np.full(n, 1.75 * count - 3.5 * (k + 1))
        lanes.lines += (PaintLine("white", off, 0.1, keep, "lane"),)
    return lanes


def _approach(count, solids, sides, ahead):
    """The turn lanes seen at the end of a 200 m road along +X that meets `sides` ("left",
    "right": roads leading off) and goes on with `ahead` lanes (0: it does not)."""
    n = 201
    x = np.arange(n) * 1.0
    line = np.column_stack([x, 0 * x, 0 * x])
    here = Leg(np.array([-1.0, 0.0]), "primary", "side", oneway=True, length=200.0, s0=200.0,
               sgn=-1.0, model=RoadModel(x, line, 1.75 * count, 1.0, True, False),
               lanes=_photo_lanes(n, count, solids))  # fmt: skip
    arms = [Arm([here])]
    if ahead:
        arms.append(Arm([Leg(
            np.array([1.0, 0.0]), "primary", "side", approach=False, oneway=True, length=200.0,
            model=RoadModel(x, line + [200, 0, 0], 1.75 * ahead, 1.0, True, False),
            lanes=road_lanes(np.full(n, 1.75 * ahead), [WayLanes(ahead, 0)] * n))]))  # fmt: skip
    for k in sides:  # Z is south: left of +X is -Z
        arms.append(Arm([Leg(np.array([0.0, -1.0 if k == "left" else 1.0]), "tertiary", "side")]))
    return seen_turns(Intersection((1,), arms), here, 198.0)[0]


def test_a_turn_lane_is_known_by_its_solid_line():
    both = ("left", "right")
    assert _approach(4, (60, 0, 0), both, 3) == ("left", "", "", "")
    assert _approach(3, (30, 30), both, 2) == ("left", "", "")  # both lines, one lane less ahead
    assert _approach(4, (0, 0, 60), both, 3) == ("", "", "", "right")
    assert _approach(5, (60, 15, 15, 80), both, 3) == ("left", "", "", "", "right")


def test_no_turn_arrow_is_invented():
    both = ("left", "right")
    assert _approach(4, (0, 0, 0), both, 3) == ()  # dashed
    assert _approach(4, (30, 30, 30), both, 4) == ()  # solid before the stop line, all go on
    assert _approach(4, (0, 0, 60), ("left",), 3) == ()  # no road to the right
    assert _approach(4, (0, 0, 60), both, 4) == ()  # that lane goes on as well
    assert _approach(4, (0, 0, 199), both, 3) == ()  # a bus lane's line has no beginning


def test_of_two_lanes_the_road_that_leads_off_says_which_one_turns():
    assert _approach(2, (50,), ("left",), 1) == ("left", "")
    assert _approach(2, (50,), ("right",), 1) == ("", "right")
    assert _approach(2, (50,), ("left", "right"), 1) == ()  # it may be either
    assert _approach(2, (50,), ("left", "right"), 0) == ("left", "")  # the stem of a T


def test_a_turn_lane_is_found_again_where_the_road_has_a_lane_less():
    turns, near = ("left", "", "", ""), [5.4, 1.8, -1.8, -5.4]
    out = turn_mids(turns, near, [5.0, 1.6, -2.0])
    assert out[0] == 5.0 and np.isnan(out[1:]).all()
    assert np.isnan(turn_mids(turns, near, [3.6, 0.0, -3.6])).all()  # not there yet
    assert turn_mids(turns, near, near) == near
