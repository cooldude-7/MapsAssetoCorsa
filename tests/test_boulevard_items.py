"""Green hydro boxes and hydrants by rule (`geometry.boulevard_items`). Made-up streets, no
network."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.geometry.boulevard_items import BOX_EVERY_M, rule_boxes, rule_hydrants
from driftmaps.geometry.clearance import DrivableSurface, _Road
from driftmaps.geometry.furniture import FurniturePlan
from driftmaps.geometry.street_items import BOX_GREEN, HYDRANT, POLE_UTILITY, StreetItem
from driftmaps.geometry.street_plan import Street, plan_street_objects

ROAD = np.stack([np.arange(0.0, 401.0, 2.0), np.zeros(201)], 1)


def street(highway="residential", lit=True, half=4.0):
    n = len(ROAD)
    return Street(ROAD.copy(), np.full(n, half), np.full(n, lit), np.full(n, highway))


def surface(st):
    area = shapely.LineString(st.xz).buffer(st.edge[0], cap_style="flat")
    return DrivableSurface(area, area, [], [_Road(st.xz, np.zeros(len(st.xz), int), True)])


def flat(xz):
    return np.zeros(len(np.asarray(xz).reshape(-1, 2)))


# A 3 m driveway every 11 m on both sides, a sidewalk 2.5-4 m behind the curb on one side.
DRIVES = shapely.union_all([shapely.box(x, -14.0, x + 3.0, 14.0) for x in np.arange(6.0, 395, 11)])
WALK = shapely.box(0.0, 6.5, 400.0, 8.0)


def xz(items):
    return np.array([(i.position[0], i.position[2]) for i in items]).reshape(-1, 2)


def test_boxes_stand_on_the_grass_between_driveways_on_alternate_sides():
    st = street()
    got = rule_boxes([st], surface(st), flat, [], walks=WALK, keep_off=DRIVES)
    p = xz(got)
    assert 4 <= len(got) <= 400 / BOX_EVERY_M + 1 and {i.kind for i in got} == {BOX_GREEN}
    assert (np.abs(p[:, 1]) >= 4.0 + 1.1).all() and (np.abs(p[:, 1]) < 9.0).all()
    pts = shapely.points(p)
    assert shapely.distance(DRIVES, pts).min() >= 1.3 and shapely.distance(WALK, pts).min() >= 0.9
    assert (np.diff(np.sort(p[:, 0])) > 45.0).all()
    assert (p[:, 1] > 0).any() and (p[:, 1] < 0).any()
    for i in got:  # facing the road
        assert i.facing[1] * i.position[2] < 0 and i.source == "rule"
    again = rule_boxes([st], surface(st), flat, [], walks=WALK, keep_off=DRIVES)
    assert np.allclose(xz(again), p)  # the same in every build


def test_no_box_without_house_fronts_under_a_hydro_line_or_beside_a_real_one():
    st = street()
    assert rule_boxes([st], surface(st), flat, [], walks=WALK, keep_off=None) == []
    far = shapely.box(0.0, 60.0, 400.0, 70.0)  # driveways of another street
    assert rule_boxes([st], surface(st), flat, [], keep_off=far) == []
    assert rule_boxes([street("secondary")], surface(st), flat, [], keep_off=DRIVES) == []
    assert rule_boxes([street(lit=False)], surface(st), flat, [], keep_off=DRIVES) == []
    poles = [StreetItem(POLE_UTILITY, (float(x), 0.0, 6.0), (0.0, -1.0)) for x in range(0, 200, 40)]
    got = xz(rule_boxes([st], surface(st), flat, poles, keep_off=DRIVES))
    assert len(got) and got[:, 0].min() > 160.0 + 30.0
    free = xz(rule_boxes([st], surface(st), flat, [], keep_off=DRIVES))
    at = (float(free[0, 0]) + 8.0, 0.0, float(free[0, 1]))
    seen = StreetItem(BOX_GREEN, at, (0.0, 1.0), "osm")
    got = xz(rule_boxes([st], surface(st), flat, [seen], keep_off=DRIVES))
    assert np.hypot(*(got - [seen.position[0], seen.position[2]]).T).min() >= 45.0
    corners = np.array([[x, 0.0] for x in np.arange(0.0, 401.0, 25.0)])
    assert rule_boxes([st], surface(st), flat, [], keep_off=DRIVES, junctions=corners) == []


def test_the_street_planner_adds_them_only_when_asked():
    st = street()
    for on in (False, True):
        plan = FurniturePlan()
        stats = plan_street_objects(plan, [st], surface(st), flat, keep_off=DRIVES, boxes=on,
                                    hydrants=on)  # fmt: skip
        made = [i for i in plan.items if i.kind == BOX_GREEN]
        assert bool(made) == on and stats.get("boxes_rule", 0) == len(made)
        assert any(i.kind == HYDRANT for i in plan.items) == on
    assert all(shapely.distance(DRIVES, shapely.Point(i.position[0], i.position[2])) >= 1.3
               for i in made)  # fmt: skip


def test_hydrants_follow_one_side_and_keep_off_real_ones():
    st = street("tertiary")
    got = rule_hydrants([st], surface(st), flat, [], walks=WALK, keep_off=DRIVES)
    p = xz(got)
    assert 2 <= len(got) <= 3 and {i.kind for i in got} == {HYDRANT}
    assert len(set(np.sign(p[:, 1]))) == 1 and (np.diff(np.sort(p[:, 0])) > 120.0).all()
    assert (np.abs(p[:, 1]) >= 4.0 + 0.9).all() and (np.abs(p[:, 1]) < 7.5).all()
    pts = shapely.points(p)
    assert shapely.distance(DRIVES, pts).min() >= 1.0 and shapely.distance(WALK, pts).min() >= 0.5
    assert len(rule_hydrants([st], surface(st), flat, [])) >= 2  # no driveways needed
    seen = [StreetItem(HYDRANT, (float(x), 0.0, 6.0), (0.0, -1.0), "mapillary")
            for x in range(0, 401, 80)]  # fmt: skip
    assert rule_hydrants([st], surface(st), flat, seen, keep_off=DRIVES) == []
    assert rule_hydrants([street("primary")], surface(st), flat, []) == []


def test_nothing_stands_on_the_median_of_a_divided_street():
    st = street()
    # The other carriageway 3 m beyond each edge: grass strips with pavement behind them.
    both = shapely.union_all([shapely.LineString(ROAD + (0.0, dy)).buffer(4.0, cap_style="flat")
                              for dy in (-11.0, 0.0, 11.0)])  # fmt: skip
    divided = DrivableSurface(both, both, [], [_Road(st.xz, np.zeros(len(st.xz), int), True)])
    assert rule_hydrants([st], divided, flat, []) == []
    assert rule_boxes([st], divided, flat, [], keep_off=DRIVES.difference(both)) == []
    assert rule_hydrants([st], surface(st), flat, [])  # the same street with boulevards
