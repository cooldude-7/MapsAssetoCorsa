"""Hydro poles, wires, street lights and street trees: found in a synthetic point cloud
(`geometry.lidar_objects`), placed (`street_plan`), drawn (`street_lamps`), planted
(`street_trees`). No network, no real places."""

from __future__ import annotations

import math

import numpy as np
import pytest
import shapely

from driftmaps.ac.tree_textures import BUSH, CONIFER, DECIDUOUS, TREE_TILES
from driftmaps.geometry.clearance import DrivableSurface
from driftmaps.geometry.furniture import FurniturePlan, _Cell
from driftmaps.geometry.lidar_detail import LidarScene, _cell_ids, _reduce
from driftmaps.geometry.lidar_objects import (
    Lamp,
    Pole,
    StreetObjects,
    find_crowns,
    find_objects,
    objects_from_scene,
)
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.street_items import LIGHT_STREET, POLE_UTILITY, SIGN_STOP, StreetItem
from driftmaps.geometry.street_lamps import draw_hydro_pole, draw_lamp
from driftmaps.geometry.street_plan import (
    Street,
    lamp_ref,
    parse_ref,
    plan_street_objects,
    street_surface,
    streets_of,
)
from driftmaps.geometry.street_trees import refine_trees, trunk_colliders
from driftmaps.geometry.streetscape import RouteSection
from driftmaps.geometry.vegetation import TreeSet, _choose_tiles

ROAD = np.stack([np.arange(0.0, 301.0, 2.0), np.zeros(151)], 1)
POLES_X = (20.0, 65.0, 110.0, 160.0, 205.0, 250.0)


def wires(rng, z=9.0, top=11.0):
    """Three conductors, a neutral and a telecom cable sagging between POLES_X."""
    out = []
    for a, b in zip(POLES_X[:-1], POLES_X[1:], strict=True):
        for dz, h in ((-1.0, top), (0.0, top + 0.4), (1.0, top), (0.1, top - 1.6), (-0.1, 6.3)):
            x = np.arange(a, b, 0.9) + rng.uniform(0, 0.4)
            t = (x - a) / (b - a)
            out.append(np.stack([x, np.full_like(x, z + dz), h - 0.9 * 4 * t * (1 - t)], 1))
    p = np.concatenate(out)
    return p + rng.normal(0, 0.03, p.shape)


def column(rng, x, z, top, n):
    p = np.stack([np.full(n, x), np.full(n, z), rng.uniform(1.5, top, n)], 1)
    return p + rng.normal(0, 0.07, p.shape)


def crown(rng, x, z, h, r, n, base=0.35):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    half = 0.5 * h * (1 - base)
    return np.array([x, z, h - half]) + d * [r, r, half] * rng.uniform(0.6, 1.0, (n, 1))


def lamp(rng, x, z, h=9.0, arm=2.5, toward=-1.0):
    a = np.linspace(0.3, arm, 7)
    k = np.stack([np.full(7, x), z + toward * a, h - 0.8 + 0.8 * a / arm], 1)
    return np.concatenate([column(rng, x, z, h - 0.9, 12), k + rng.normal(0, 0.04, k.shape)])


def cloud(rng, *, line=True):
    parts = [crown(rng, x, -12.0, 9.0, 3.5, 420) for x in np.arange(10.0, 290.0, 9.0)]
    if line:
        parts += [wires(rng)] + [column(rng, x, 9.0, 11.2, 22) for x in POLES_X]
    parts += [lamp(rng, x, -6.0, toward=1.0) for x in (40.0, 130.0, 220.0)]
    return np.concatenate(parts)


def test_poles_and_wires_are_found_and_a_tree_row_is_not_a_line():
    rng = np.random.default_rng(1)
    p = cloud(rng)
    got = find_objects(p[:, :2], p[:, 2], ROAD)
    xs = sorted(q.xz[0] for q in got.poles)
    assert len(xs) == len(POLES_X)
    assert np.allclose(xs, POLES_X, atol=1.0)
    assert all(abs(q.xz[1] - 9.0) < 0.6 and 10.5 < q.height < 12.2 for q in got.poles)
    assert len(got.spans) == len(POLES_X) - 1
    assert got.thin[:, 1].min() > -9.0  # nothing of the tree row
    p = cloud(rng, line=False)
    assert find_objects(p[:, :2], p[:, 2], ROAD).poles == []


def test_lamps_have_a_post_an_arm_and_a_direction():
    rng = np.random.default_rng(2)
    p = cloud(rng)
    got = [q for q in find_objects(p[:, :2], p[:, 2], ROAD).lamps if q.xz[1] < 0]
    assert sorted(round(q.xz[0] / 10) for q in got) == [4, 13, 22]
    for q in got:
        assert abs(q.xz[1] + 6.0) < 0.5 and q.toward[1] > 0.9
        assert q.height == pytest.approx(9.0, abs=0.4) and q.reach == pytest.approx(2.5, abs=0.5)
        assert not q.double and q.post_seen


def test_a_double_lamp_and_no_lamp_in_a_young_tree():
    rng = np.random.default_rng(3)
    a, b = lamp(rng, 50.0, 3.0, h=11.0, arm=3.4), lamp(rng, 50.0, 3.0, h=11.0, arm=3.4, toward=1.0)
    p = np.concatenate([a, b, crown(rng, 90.0, 6.0, 6.0, 1.2, 60)])
    got = find_objects(p[:, :2], p[:, 2], ROAD).lamps
    assert [q.double for q in got] == [True]
    assert got[0].xz[0] == pytest.approx(50.0, abs=0.5)


def test_small_crowns_are_trees_but_vans_and_posts_are_not():
    rng = np.random.default_rng(4)
    van = np.stack([rng.uniform(0, 5, 80), rng.uniform(20, 22, 80), rng.normal(2.6, 0.03, 80)], 1)
    p = np.concatenate([crown(rng, 0.0, 0.0, 4.5, 1.0, 25), crown(rng, 8.0, 0.0, 8.0, 2.5, 200),
                        van, column(rng, 30.0, 0.0, 4.0, 12)])  # fmt: skip
    got = find_crowns(p)
    assert len(got) == 2
    assert np.allclose(got.xz, [[0, 0], [8, 0]], atol=0.5)
    assert got.height == pytest.approx([4.5, 8.0], abs=0.6)
    assert 0.7 < got.radius[0] < 1.5 < 2.0 < got.radius[1] < 3.2


def test_the_scene_loses_its_wires_and_keeps_its_trees():
    rng = np.random.default_rng(5)
    p = cloud(rng)
    gx, gz = np.meshgrid(np.arange(-20.0, 321.0), np.arange(-40.0, 41.0))
    g = np.stack([gx.ravel(), gz.ravel()], 1)
    ids, top = _reduce(_cell_ids(p[:, :2]), p[:, 2] + 100.0, "max")
    gid, gy = _reduce(_cell_ids(g), np.full(len(g), 100.0), "mean")
    z = np.zeros(0)
    scene = LidarScene(gid, gy, ids, top, np.unique(_cell_ids(g, 4.0)), np.zeros((0, 2)), z,
                       np.zeros(0, np.int64), loose=[(p[:, :2], p[:, 2] + 100.0)])  # fmt: skip
    under = np.stack([np.arange(25.0, 245.0, 5.0), np.full(44, 9.0)], 1)
    row = np.stack([np.arange(10.0, 290.0, 9.0), np.full(32, -12.0)], 1)[:31]
    assert (scene.chm(under) > 4.0).mean() > 0.6
    got = objects_from_scene(scene, ROAD)
    assert len(got.poles) == len(POLES_X)
    assert (scene.chm(under) > 4.0).mean() < 0.05
    assert (scene.chm(row) > 4.0).mean() > 0.9


# -- placement --------------------------------------------------------------------------------


def flat(xz):
    return np.zeros(len(np.asarray(xz).reshape(-1, 2)))


def street(z=0.0, half=4.0, lit=True, highway="residential", oneway=False):
    xz = ROAD + [0.0, z]
    n = len(xz)
    return Street(xz, np.full(n, half), np.full(n, lit), np.full(n, highway), oneway)


def surface(*streets):
    from driftmaps.geometry.clearance import _Road

    area = shapely.union_all([shapely.LineString(s.xz).buffer(s.edge[0], cap_style="flat")
                              for s in streets])  # fmt: skip
    roads = [_Road(s.xz, np.full(len(s.xz), int(s.oneway)), True) for s in streets]
    return DrivableSurface(area, area, [], roads)


def seen(xz):
    return np.ones(len(xz), bool)


def lights(plan):
    return [it for it in plan.items if it.kind == LIGHT_STREET]


def test_measured_poles_replace_guessed_ones_and_carry_the_wires():
    guess = [StreetItem(POLE_UTILITY, (x, 0.0, 9.0), (0.0, -1.0), "mapillary") for x in (30, 90)]
    sign = StreetItem(SIGN_STOP, (5.0, 0.0, 6.0), (1.0, 0.0))
    plan = FurniturePlan(items=[*guess, sign],
                         wires=[np.array([g.position for g in guess])])  # fmt: skip
    ob = StreetObjects([Pole((x, 8.0), 12.0, 0) for x in (20.0, 60.0, 100.0)], [(0, 1), (1, 2)])
    ob.poles.append(Pole((200.0, 8.0), 12.0, 1))  # no neighbour: not trusted
    st = street(lit=False)
    stats = plan_street_objects(plan, [st], surface(st), flat, objects=ob, covered=seen)
    poles = [it for it in plan.items if it.kind == POLE_UTILITY]
    assert [it.source for it in poles] == ["lidar"] * 3 and poles[0].ref == "pole:12.0"
    assert sign in plan.items and len(plan.wires) == 2 and lights(plan) == []
    assert stats["guessed_poles_dropped"] == 2 and stats["lone_poles_dropped"] == 1


def test_guessed_poles_stay_where_no_survey_was():
    guess = StreetItem(POLE_UTILITY, (30.0, 0.0, 9.0), (0.0, -1.0), "osm")
    plan = FurniturePlan(items=[guess])
    st = street(lit=False)
    plan_street_objects(plan, [st], surface(st), flat)
    assert plan.items == [guess]


def test_rule_lamps_light_side_roads_and_both_sides_of_wide_roads():
    side, wide, dark = street(), street(60.0, 9.0, highway="secondary"), street(120.0, lit=False)
    plan = FurniturePlan()
    surf = surface(side, wide, dark)
    plan_street_objects(plan, [side, wide, dark], surf, flat)
    z = np.array([it.position[2] for it in lights(plan)])
    assert 5 <= (np.abs(z) < 20).sum() <= 7
    assert 4 <= ((z > 40) & (z < 60)).sum() <= 7 and 4 <= ((z > 60) & (z < 80)).sum() <= 7
    assert not (z > 90).any()
    for it in lights(plan):  # over their road, off it
        road_z = 0.0 if it.position[2] < 20 else 60.0
        assert it.facing[1] * (road_z - it.position[2]) > 0
        assert surf.distance(np.array([[it.position[0], it.position[2]]]))[0] >= 0.59


def test_a_divided_road_gets_double_lamps_in_its_median():
    a = street(-6.0, 4.0, highway="primary", oneway=True)
    b = street(6.0, 4.0, highway="primary", oneway=True)
    plan = FurniturePlan()
    plan_street_objects(plan, [a, b], surface(a, b), flat, medians=[shapely.box(0, -2, 300, 2)])
    got = lights(plan)
    assert 4 <= len(got) <= 8
    assert all(parse_ref(it.ref)[0] == "double" and abs(it.position[2]) < 2 for it in got)


def test_measured_lamps_set_the_style_and_an_empty_dense_survey_stays_dark():
    ob = StreetObjects(lamps=[Lamp((x, 6.0), (0.0, -1.0), 8.5, 1.2, points=8, post_seen=True)
                              for x in (30.0, 80.0, 180.0, 230.0)])  # fmt: skip
    st, dark = street(), street(100.0)
    plan = FurniturePlan()
    plan_street_objects(plan, [st, dark], surface(st, dark), flat, objects=ob, covered=seen,
                        dense=seen)  # fmt: skip
    got = lights(plan)
    assert {parse_ref(it.ref)[0] for it in got} == {"lantern"}
    assert [it.source for it in got].count("lidar") == 4
    rule = [it for it in got if it.source == "rule"]  # the hole between 80 and 180
    assert len(rule) == 1 and 100 < rule[0].position[0] < 160 and rule[0].position[2] > 0
    assert all(it.position[2] < 50 for it in got)


def test_a_long_hole_in_a_staggered_row_is_filled_on_alternate_sides():
    at = [(10, 1), (50, -1), (90, 1), (210, -1), (250, 1), (290, -1)]  # 130 and 170 missed
    ob = StreetObjects(lamps=[Lamp((float(x), 6.0 * g), (0.0, -float(g)), 9.5, 3.0, points=8,
                                   post_seen=True) for x, g in at])  # fmt: skip
    st = street(half=4.5, highway="tertiary")
    plan = FurniturePlan()
    plan_street_objects(plan, [st], surface(st), flat, objects=ob, covered=seen, dense=seen)
    new = sorted((it.position[0], np.sign(it.position[2])) for it in lights(plan)
                 if it.source == "rule")  # fmt: skip
    assert len(new) == 2 and new[0][1] == -new[1][1]
    assert abs(new[0][0] - 130) < 20 and abs(new[1][0] - 170) < 20


def test_a_low_head_on_a_short_arm_is_a_lantern_on_a_collector_too():
    def styles(highway, at, lane=None):
        ob = StreetObjects(lamps=[Lamp((float(x), z), (0.0, -1.0), h, r, points=5, post_seen=True)
                                  for x, z, h, r in at])  # fmt: skip
        sts = [street(half=4.5, highway=highway), *([lane] if lane is not None else [])]
        plan = FurniturePlan()
        plan_street_objects(plan, sts, surface(*sts), flat, objects=ob, covered=seen, dense=seen)
        return sorted((it.position[0], parse_ref(it.ref)[0]) for it in lights(plan)
                      if it.source == "lidar")  # fmt: skip

    low, tall = [(50.0, 6.0, 6.1, 1.0), (100.0, 6.0, 5.9, 0.9)], [(160.0, 6.0, 9.6, 2.6)]
    got = styles("tertiary", [*low, *tall])
    assert [k for _, k in got] == ["lantern", "lantern", "cobra"]
    # Beside a lane or a lot aisle: only with a lantern street near by.
    lane = street(z=60.0, half=3.0, lit=False, highway="service")
    back = [(60.0, 64.5, 6.0, 0.8)]
    assert [k for _, k in styles("tertiary", [*tall, *back], lane)] == ["cobra"] * 2
    assert [k for _, k in styles("tertiary", [*low, *back], lane)] == ["lantern"] * 3


def test_refs():
    assert parse_ref(lamp_ref("double", 11.04, 3.4)) == ("double", 11.0, 3.4)
    assert parse_ref("mly:123") is None and parse_ref("") is None


@pytest.mark.parametrize("style", ["cobra", "double", "lantern", "post"])
def test_lamps_reach_their_height_with_one_lens_per_head(style):
    c = _Cell()
    draw_lamp(c, np.zeros(3), np.array([1.0, 0.0]), style, 9.0, 2.5 if style != "lantern" else 1.2)
    furn, lens = c.furn.mesh(), c.signs.mesh()
    assert 8.6 < furn.positions[:, 1].max() < 9.8 and furn.positions[:, 1].min() < 0
    heads = 2 if style == "double" else 1
    assert len(lens.positions) in (4 * heads, 8 * heads)
    assert lens.normals[:, 1].min() == pytest.approx(-1.0)


def test_the_lantern_hangs_from_a_crook_on_a_thick_based_pole():
    from driftmaps.ac.furniture_textures import swatch_uv

    c = _Cell()
    draw_lamp(c, np.zeros(3), np.array([1.0, 0.0]), "lantern", 7.0, 1.4)
    m, lens = c.furn.mesh(), c.signs.mesh().positions
    p = m.positions
    pole = np.abs(p[:, 2]) > 0.05  # off the arm's plane: only the pole is that thick
    low, high = pole & (p[:, 1] < 1.0), pole & (p[:, 1] > 3.0) & (p[:, 0] < 0.5)
    assert np.hypot(p[low, 0], p[low, 2]).max() > np.hypot(p[high, 0], p[high, 2]).max() + 0.05
    top = p[np.argmax(p[:, 1])]  # the crook's highest point: between the pole and the lantern
    assert 0.4 < top[0] < 1.2 and 7.3 < top[1] < 7.7
    assert lens[:, 0].mean() == pytest.approx(1.4, abs=0.02) and lens[:, 1].max() < 6.7
    glass = np.all(np.isclose(m.uvs, swatch_uv("lantern_glass")), axis=1)
    assert glass.any() and p[glass, 1].max() < 7.0 and p[glass, 0].min() > 1.1


@pytest.mark.parametrize(("h", "n"), [(7.5, 2), (11.0, 5), (17.0, 5)])
def test_hydro_poles_carry_wires_for_their_height(h, n):
    c = _Cell()
    att = np.array(draw_hydro_pole(c, np.zeros(3), np.array([1.0, 0.0]), h))
    assert len(att) == n and att[:, 1].max() <= h + 0.3 and att[-1, 1] < 6.6
    assert np.ptp(c.furn.mesh().positions[:, 1]) > h


# -- trees ------------------------------------------------------------------------------------


class Measured:
    def __init__(self, rows):
        a = np.array(rows, float)
        self.xz, self.height, self.radius, self.base = a[:, :2], a[:, 2], a[:, 3], a[:, 4]
        self.points = a[:, 5] if a.shape[1] > 5 else np.full(len(a), 40.0)

    def __len__(self):
        return len(self.xz)


def test_measured_street_trees_stand_off_the_road_walk_and_posts():
    st = street()
    surf = surface(st)
    rows = [(20, 6.0, 5, 1.1, 2), (40, 4.6, 5, 1.1, 2), (60, 1.0, 5, 1.1, 2), (80, 7.6, 5, 1.1, 2),
            (100, 6.0, 5, 1.1, 2)]  # fmt: skip
    post = StreetItem(LIGHT_STREET, (100.0, 0.0, 6.0), (0.0, -1.0))
    got, stats = refine_trees(
        TreeSet.empty(), [], surf, [post], crowns=Measured(rows), covered=seen,
        walks=shapely.box(0, 7.2, 300, 8.7),
    )  # fmt: skip
    assert stats["measured"] == 4 and stats["in_the_way"] == 1  # the one over the road
    assert surf.distance(got.xz).min() >= 1.0
    assert not shapely.contains_xy(shapely.box(0, 7.2, 300, 8.7), *got.xz.T).any()
    assert np.hypot(*(got.xz - [100, 6]).T).min() >= 1.3
    assert (got.reach <= got.distance + 0.41).all()  # small crowns keep out of the lanes
    walls = trunk_colliders(got, surf, flat)
    assert [n for n, _ in walls] == ["1WALL_trunks_000"]
    assert len(walls[0][1].positions) == 40


def test_no_street_tree_hides_a_sign():
    st = street()
    sign = StreetItem("sign:stop", (60.0, 0.0, 6.0), (1.0, 0.0))  # read by drivers from +x
    rows = [(68, 6.0, 5, 1.1, 2), (50, 6.0, 5, 1.1, 2)]
    got, _ = refine_trees(TreeSet.empty(), [], surface(st), [sign], crowns=Measured(rows),
                          covered=seen)  # fmt: skip
    ahead = got.xz[:, 0] > 60
    assert (~ahead).sum() == 1 and (np.abs(got.xz[ahead, 1] - 6.0) >= 0.8).all()


def test_a_few_points_are_a_tree_on_a_lawn_but_not_in_a_median():
    st = street()
    rows = [(40, 8, 4, 1, 2, 6), (80, 8, 6, 1, 2, 6), (120, 8, 6, 1, 2, 12), (200, 12, 6, 1, 2, 12),
            (230, 12, 6, 2, 2, 60)]  # fmt: skip
    got, stats = refine_trees(TreeSet.empty(), [], surface(st), [], crowns=Measured(rows),
                              covered=seen, medians=[shapely.box(190, 9, 260, 15)])  # fmt: skip
    assert got.xz[:, 0].tolist() == [40.0, 120.0, 230.0] and stats["too_few_points"] == 2


def test_posts_stand_in_the_boulevard_not_on_the_walk():
    st = street(half=4.0)
    curb = surface(st)
    town = surface(street(half=8.0))  # the drivable surface runs to the back of the walk
    bands = {"boulevard": shapely.box(0, 4.6, 300, 6.2), "walk": shapely.box(0, 6.2, 300, 8.0)}
    kerb = street_surface(town, bands)
    assert kerb.distance(np.array([[50.0, 5.6]]))[0] == pytest.approx(1.0, abs=0.1)
    assert town.distance(np.array([[50.0, 5.6]]))[0] == 0.0
    assert street_surface(curb, {}) is curb
    plan = FurniturePlan()
    plan_street_objects(plan, [st], kerb, flat, walks=bands["walk"])
    z = np.array([it.position[2] for it in lights(plan)])
    assert len(z) >= 4 and (np.abs(z) < 6.2).sum() + (z < 0).sum() >= len(z)


def test_lamps_and_poles_move_out_of_driveways():
    """Measured ones a little along the road, none lost; where driveway follows driveway a
    measured one stays."""
    st = street()
    drives = shapely.box(48.0, 4.0, 53.0, 20.0)
    on = [Lamp((50.0, 6.0), (0.0, -1.0), 9.0, 2.5), Lamp((100.0, 6.0), (0.0, -1.0), 9.0, 2.5)]
    ob = StreetObjects([Pole((x, 9.0), 12.0, 0) for x in (10.0, 52.0, 90.0)], [(0, 1), (1, 2)],
                       lamps=on)  # fmt: skip
    plan = FurniturePlan()
    plan_street_objects(plan, [st], surface(st), flat, objects=ob, covered=seen, dense=seen,
                        keep_off=drives)  # fmt: skip
    at = np.array([(it.position[0], it.position[2]) for it in plan.items])
    assert len(lights(plan)) == 2 and len(at) == 5 and len(plan.wires) == 2
    assert shapely.distance(drives, shapely.points(at)).min() >= 0.5
    moved = min(lights(plan), key=lambda it: abs(it.position[0] - 50.0))
    assert abs(moved.position[0] - 50.0) < 4.0 and abs(moved.position[2] - 6.0) < 1.0
    plan = FurniturePlan()
    plan_street_objects(plan, [st], surface(st), flat, objects=StreetObjects([], [], lamps=on),
                        covered=seen, dense=seen,
                        keep_off=shapely.box(0.0, 4.0, 300.0, 20.0))  # fmt: skip
    assert sorted(it.position[0] for it in lights(plan)) == [50.0, 100.0]


def test_lamps_stay_in_front_of_the_sidewalk_and_out_of_houses():
    """On the driven road too, and a house by the road leaves no room for a post."""
    n = len(ROAD)
    model = RoadModel(s=ROAD[:, 0], centre=np.insert(ROAD, 1, 0.0, axis=1), half_width=4.0,
                      shoulder=1.0, centre_line=False, bridge=False)  # fmt: skip
    yes = np.ones(n, bool)
    section = RouteSection(yes, yes, yes, np.full(n, 1.5))
    model.shoulder = section.width()
    streets = streets_of(model, {}, np.zeros(0), urban=yes, section=section)
    kerb = street_surface(DrivableSurface.build(model, section=section), {})
    plan = FurniturePlan()
    plan_street_objects(plan, streets, kerb, flat)
    z = np.array([abs(it.position[2]) for it in plan.items if it.kind == LIGHT_STREET])
    assert len(z) >= 4 and (z > 4.63).all() and (z < 4.63 + 1.75).all()
    house = [shapely.box(0, -20, 300, -4.7), shapely.box(0, 4.7, 300, 20)]
    plan = FurniturePlan()
    plan_street_objects(plan, streets, kerb, flat, houses=house)
    assert not [it for it in plan.items if it.kind == LIGHT_STREET]


def test_boulevard_trees_by_rule_only_without_a_survey():
    st = street()
    surf = surface(st)
    drive = shapely.box(48, 4, 56, 20)
    junctions = np.array([[0.0, 0.0]])
    got, stats = refine_trees(TreeSet.empty(), [st], surf, [], driveways=drive, junctions=junctions)
    assert 14 <= stats["by_rule"] <= 34
    assert (np.hypot(*got.xz.T) > 16).all() and shapely.distance(
        shapely.points(got.xz), drive).min() > 1.5  # fmt: skip
    assert (np.abs(got.xz[:, 1]) > 5.0).all() and set(np.sign(got.xz[:, 1])) == {-1.0, 1.0}
    again, _ = refine_trees(TreeSet.empty(), [st], surf, [], driveways=drive, junctions=junctions)
    assert np.array_equal(got.xz, again.xz)
    none, stats = refine_trees(TreeSet.empty(), [st], surf, [], covered=seen)
    assert len(none) == 0 and stats["by_rule"] == 0


def test_wood_edges_are_leafy_with_bushes():
    x, z = np.meshgrid(np.arange(50.0, 200.0, 5.0), np.arange(14.0, 60.0, 5.0))
    n = x.size
    xz = np.stack([x.ravel(), z.ravel()], 1)
    one, zero = np.ones(n), np.zeros(n)
    t = TreeSet(xz, 15 * one, 3 * one, zero.astype(np.int16), zero.astype(np.int16),
                xz[:, 1] - 4, zero.astype(np.int16), zero.astype(np.int16), zero, zero > 0,
                zero)  # fmt: skip
    got, stats = refine_trees(t, [], surface(street()), [])
    edge = np.array([TREE_TILES[i].name == "edge" for i in got.tile])
    assert stats["edge_trees"] == edge.sum() > 15 and got.xz[edge, 1].max() < 20
    bush = got.kind == BUSH
    assert stats["edge_bushes"] == bush.sum() > 10
    assert (got.distance[bush] >= 5.0).all() and got.xz[bush, 1].max() < 20


def test_species_fit_the_measured_shape():
    n = 4000
    u = (np.arange(n) + 0.5) / n

    def names(kind, r, h):
        k = np.full(n, kind, np.int16)
        t = _choose_tiles(k, np.full(n, r), np.full(n, h), u)
        v, c = np.unique([TREE_TILES[i].name for i in t], return_counts=True)
        return dict(zip(v.tolist(), (c / n).tolist(), strict=True))

    wood = names(DECIDUOUS, 1.5, 16.0)  # crowded crowns look narrow to the canopy grid
    assert wood.get("poplar", 0.0) < 0.08 and wood["maple"] + wood["oak"] + wood["linden"] > 0.5
    assert names(DECIDUOUS, 1.0, 4.5)["young"] > 0.5
    assert names(DECIDUOUS, 6.0, 16.0)["oak"] > 0.3
    assert names(CONIFER, 0.9, 4.0)["cedar"] > 0.5
    assert math.isclose(sum(names(CONIFER, 3.0, 18.0).values()), 1.0)
    assert "cedar" not in names(CONIFER, 3.0, 18.0)


def test_no_tree_grows_through_another():
    st = street()
    # A narrow cedar inside a broad maple, a neighbour at a fair distance, a clash of equals.
    rows = [(40, 14, 12, 5, 2), (42, 15, 4, 0.8, 0.5), (49, 14, 9, 3, 2), (90, 14, 9, 3, 2),
            (92, 14, 8, 3, 2)]  # fmt: skip
    got, stats = refine_trees(TreeSet.empty(), [], surface(st), [], crowns=Measured(rows),
                              covered=seen)  # fmt: skip
    assert got.xz[:, 0].tolist() == [40.0, 49.0, 90.0] and stats["inside_another"] == 2
