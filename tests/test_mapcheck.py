"""The map check (`driftmaps.mapcheck`): every check against a tiny scene with the fault and the
same scene without it, and that a broken check costs a build nothing."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps import mapcheck
from driftmaps.geometry.lanes import PaintLine
from driftmaps.geometry.network import NetWay, NetworkOptions, build_network
from driftmaps.geometry.road import RoadModel
from driftmaps.mapcheck import intersections, lines, placement, signs, standing, surfaces
from driftmaps.mapcheck.wording import KINDS, headline, place

N = 201  # stations, 1 m apart, along +x: "left" is -z


def quad(x0, z0, x1, z1, y=0.0) -> np.ndarray:
    """Two triangles facing up."""
    a, b, c, d = (x0, y, z0), (x0, y, z1), (x1, y, z1), (x1, y, z0)
    return np.array([[a, b, c], [a, c, d]], float)


def road(bridge=False) -> RoadModel:
    x = np.arange(N, dtype=float)
    return RoadModel(s=x, centre=np.stack([x, 0 * x, 0 * x], 1), half_width=4.0, shoulder=1.0,
                     centre_line=True, bridge=bridge)  # fmt: skip


def item(kind, x, z, y=0.0, facing=(1.0, 0.0), **kw):
    base = dict(source="rule", text="", ref="")
    return SimpleNamespace(kind=kind, position=(x, y, z), facing=facing, **(base | kw))


def house(x0, z0, x1, z1, category="house"):
    p = shapely.box(x0, z0, x1, z1)
    return SimpleNamespace(id="osm:1", polygon=p, category=category,
                           ring=np.array(p.exterior.coords)[:-1])  # fmt: skip


def fence(*points, source="lidar"):
    return SimpleNamespace(xz=np.array(points, float), kind="wood", source=source)


ASPHALT = {"1ROAD_c000": quad(0, -4, 200, 4)}
LAWN = {"1GRASS_t000": np.concatenate([quad(0, 4, 200, 30, -0.02), quad(0, -30, 200, -4, -0.02)])}


def scene(tris=None, items=(), paint=None, net=None, fences=(), buildings=(), trees=None,
          plans=(), model=None) -> mapcheck.Ctx:  # fmt: skip
    m = model or road()
    projection = SimpleNamespace(to_lonlat=lambda e, n: (-79.0 + e / 8e4, 43.0 + n / 1.1e5))
    way = {"highway": "residential", "name": "Main Street"}
    geo = SimpleNamespace(
        model=m, projection=projection, s_a=0.0, paint=paint, oneway=np.zeros(len(m), int),
        way_id=np.ones(len(m), int), route=SimpleNamespace(ways={1: way}, edges=[]), area=None,
        lane_layout=None,
    )  # fmt: skip
    sc = SimpleNamespace(
        network=net, trees=trees, buildings=list(buildings), plans=list(plans),
        furniture=SimpleNamespace(items=list(items), signals=SimpleNamespace(poles=[])),
        roadside=SimpleNamespace(plan=SimpleNamespace(fences=list(fences))),
    )  # fmt: skip
    return mapcheck.Ctx(geo, sc, {**ASPHALT, **LAWN} if tris is None else tris)


def kinds(hits) -> dict[str, int]:
    return {k: len(v) for k, v in hits.items() if v}


# -- the road ------------------------------------------------------------------------------


def test_ground_above_the_road():
    assert kinds(surfaces.terrain(scene())) == {}
    bump = {**ASPHALT, "1GRASS_t000": quad(90, 2, 110, 30, 0.2)}
    # (found at the road's own corners and centres: a strip this coarse has few of them)
    fine = {"1ROAD_c000": np.concatenate([quad(x, -4, x + 2, 4) for x in range(0, 200, 2)])}
    hits = surfaces.terrain(scene({**bump, **fine}))
    assert kinds(hits) == {"terrain_over_surface": 1}
    assert hits["terrain_over_surface"][0]["depth"] == pytest.approx(0.2)


def test_grass_over_the_road():
    curb = {**ASPHALT, "1KERB_net000": quad(0, 3.7, 200, 4.4, 0.1)}
    assert kinds(surfaces.covered(scene(curb))) == {}  # (its own curb)
    fine = {"1ROAD_c000": np.concatenate([quad(x, -4, x + 2, 4) for x in range(0, 200, 2)])}
    grass = {**curb, **fine, "1GRASS_bv_net000": quad(60, -6, 90, 6, 0.1)}
    assert kinds(surfaces.covered(scene(grass))) == {"road_covered": 1}
    ring = [quad(60, -1, 80, -0.8, 0.1), quad(60, 0.8, 80, 1, 0.1), quad(60, -1, 60.2, 1, 0.1),
            quad(79.8, -1, 80, 1, 0.1)]  # fmt: skip
    island = {**fine, "1KERB_net000": np.concatenate(ring),
              "1ROAD_isl000": quad(60.2, -0.8, 79.8, 0.8, 0.1)}  # fmt: skip
    assert kinds(surfaces.covered(scene(island))) == {}


def test_ground_in_a_bridge():
    deck = SimpleNamespace(s0=80.0, s1=120.0, face0=81.0, face1=119.0, solid=False, thickness=1.0)
    for ground, want in ((-5.0, {}), (-0.4, {"terrain_in_bridge": 1})):
        tris = {**ASPHALT, "1GRASS_t000": quad(82, -30, 118, 30, ground)}
        assert kinds(surfaces.deck(scene(tris, plans=[deck]))) == want


def test_ground_as_high_as_the_sidewalk_before_a_bridge():
    deck = SimpleNamespace(s0=80.0, s1=120.0, face0=81.0, face1=119.0, solid=False, thickness=1.0)
    beside = {**ASPHALT, "1GRASS_t000": quad(60, 4.1, 79, 30, 0.3)}
    assert kinds(surfaces.deck(scene(beside, plans=[deck]))) == {}
    on_it = {**ASPHALT, "1GRASS_t000": quad(60, 3.0, 79, 30, 0.3)}
    assert kinds(surfaces.deck(scene(on_it, plans=[deck]))) == {"terrain_in_bridge": 1}


def test_paint_on_the_road_only():
    def with_paint(*q):
        return scene({**ASPHALT, **{f"paint_white_c{i:03d}": p for i, p in enumerate(q)}})

    good = quad(10, 0, 13, 0.1, 0.01)
    assert kinds(surfaces.paint(with_paint(good))) == {}
    for bad, kind in (
        (quad(10, 9, 13, 9.1, 0.01), "paint_off_pavement"),
        (quad(10, 0, 13, 0.1, 0.15), "paint_floating"),
        (quad(10, 0, 13, 0.1, -0.05), "paint_covered"),
    ):
        assert kind in kinds(surfaces.paint(with_paint(bad))), kind
    twice = with_paint(good, quad(10, 0, 13, 0.1, 0.011))
    assert kinds(surfaces.paint(twice)) == {"paint_zfight": 1}
    side = {"1ROAD_net000": quad(50, -40, 56, -4), "paint_white_c000": quad(52, -20, 53, -19, 0.01)}
    assert kinds(surfaces.paint(scene({**ASPHALT, **side}))) == {"paint_on_other_road": 1}


def test_a_turn_lanes_own_line_belongs_on_the_route():
    tris = {**ASPHALT, "paint_white_net000": quad(50, 2, 53, 2.1, 0.01)}
    net = SimpleNamespace(turn_paint=[shapely.box(50, 2, 53, 2.1)], side_roads=[])
    assert kinds(surfaces.paint(scene(tris, net=net))) == {}
    # ... any other line of a side road over it does not.
    net.turn_paint = [shapely.box(80, 2, 83, 2.1)]
    assert kinds(surfaces.paint(scene(tris, net=net))) == {"paint_on_other_road": 1}


def test_steps_and_holes_between_road_surfaces():
    net = SimpleNamespace(paved=shapely.box(50, 4, 56, 40))
    flush = {**ASPHALT, "1ROAD_net000": quad(50, 4, 56, 40)}
    assert kinds(surfaces.junctions(scene(flush, net=net))) == {}
    lip = {**ASPHALT, "1ROAD_net000": quad(50, 0, 56, 40, 0.06)}
    small = {"1ROAD_c000": np.concatenate([quad(x, -4, x + 2, 4) for x in range(0, 200, 2)])}
    assert "surface_step" in kinds(surfaces.junctions(scene({**lip, **small}, net=net)))
    same = {**small, "1ROAD_net000": quad(50, 0, 56, 40)}
    assert "surface_zfight" in kinds(surfaces.junctions(scene(same, net=net)))
    short = {**ASPHALT, "1ROAD_net000": quad(50, 4, 56, 30)}
    assert kinds(surfaces.junctions(scene(short, net=net))) == {"surface_hole": 1}


def test_a_steep_bank_is_no_hole():
    net = SimpleNamespace(paved=shapely.box(50, 4, 56, 40))
    bank = quad(53, 4, 54.05, 40)
    bank[:, :, 1] = np.where(bank[:, :, 0] > 53.5, 0.0, 2.5)  # 67 degrees
    tris = {**ASPHALT, "1ROAD_net000": quad(50, 4, 53, 40, 2.5), "1GRASS_bv_net000": bank,
            "1ROAD_net001": quad(54.05, 4, 56, 40)}  # fmt: skip
    assert kinds(surfaces.junctions(scene(tris, net=net))) == {}
    del tris["1GRASS_bv_net000"]
    assert kinds(surfaces.junctions(scene(tris, net=net))) == {"surface_hole": 1}


# -- things in the way ---------------------------------------------------------------------


def test_nothing_stands_on_the_road_or_hides_a_sign():
    class Trees(SimpleNamespace):
        def __len__(self):
            return len(self.xz)

    def planted(x, z):
        return Trees(xz=np.array([[x, z]], float), height=np.array([8.0]))

    sign = item("sign:stop", 50, 6)
    good = scene(items=[sign, item("pole:hydro", 80, 7)], trees=planted(120, 9),
                 buildings=[house(20, 10, 30, 20)])  # fmt: skip
    assert kinds(standing.standing(good)) == {}
    bad = scene(items=[item("pole:hydro", 80, 2)], trees=planted(120, 1),
                buildings=[house(20, 1, 30, 20)])  # fmt: skip
    assert kinds(standing.standing(bad)) == {
        "tree_on_road": 1, "post_on_road": 1, "building_on_road": 1}  # fmt: skip
    # A lamp on a median stands above the asphalt the median was laid on.
    net = SimpleNamespace(medians=[shapely.box(60, -1, 100, 1)], islands=[], side_roads=[])
    lamps = [item("light:street", 80, 0), item("light:street", 80, 0.9)]
    assert kinds(standing.standing(scene(items=lamps[:1], net=net))) == {}
    assert kinds(standing.standing(scene(items=lamps[1:], net=net))) == {"post_on_road": 1}
    hidden = scene(items=[sign], trees=planted(55, 6.2))
    assert kinds(standing.standing(hidden)) == {"tree_hides_sign": 1}


def test_a_sign_stands_beside_the_road_on_the_ground_and_faces_its_drivers():
    # Drivers going +x keep right, at +z, and look towards +x: their sign faces -x.
    good = item("sign:stop", 50, 6, facing=(-1.0, 0.0))
    assert kinds(signs.signs(scene(items=[good]))) == {}
    for bad, kind in (
        (item("sign:stop", 50, 2, facing=(-1.0, 0.0)), "sign_on_pavement"),
        (item("sign:stop", 50, 4.3, facing=(-1.0, 0.0)), "sign_too_near"),
        (item("sign:stop", 50, 6, y=1.0, facing=(-1.0, 0.0)), "sign_float_or_buried"),
        (item("sign:stop", 50, 6, facing=(1.0, 0.0)), "sign_faces_away"),
        (item("sign:street_name", 50, 6, text="Oak Lane"), "sign_name_wrong"),
    ):
        assert kinds(signs.signs(scene(items=[bad]))) == {kind: 1}
    assert kinds(signs.signs(scene(items=[good, good]))) == {"sign_duplicate": 1}
    # At the exit of a parking lot, for the lane's drivers (they go -z), not the street's.
    lane = SimpleNamespace(xz=np.array([(50.0, 30.0), (50.0, 5.0)]), oneway=False, width=6.0)
    for facing, want in (((0.0, 1.0), {}), ((0.0, -1.0), {"sign_faces_away": 1})):
        ctx = scene(items=[item("sign:stop", 54, 8, facing=facing, ref="plaza")])
        ctx.sc.lot_lanes = [lane]
        assert kinds(signs.signs(ctx)) == want
    named = item("sign:street_name", 50, 6, text="MAIN STREET")
    assert kinds(signs.signs(scene(items=[named]))) == {}
    # On the stop sign of a side street, well back from the street it names.
    back = item("sign:street_name", 50, 21, text="Main Street")
    assert kinds(signs.signs(scene(items=[back]))) == {}
    far = item("sign:street_name", 50, 36, text="Main Street")
    assert kinds(signs.signs(scene(items=[far]))) == {"sign_name_wrong": 1}


# -- junctions -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corner():
    """A street that ends on the route at x = 100: (network, its arm)."""
    model = road()
    xs = np.arange(0.0, N, 10.0)
    ids = tuple(range(1, len(xs) + 1))
    main = {"highway": "residential", "name": "Main Street"}
    ways = [NetWay(1, ids, np.stack([xs, 0 * xs], 1), main),
            NetWay(2, (11, 501, 500), np.array([[100, 0], [100, 8], [100, 90]], float),
                   {**main, "name": "Side Street"})]  # fmt: skip
    net = build_network(
        model, ways, route_nodes=list(ids), route_segments={(a, a + 1) for a in ids[:-1]},
        route_highway=["residential"] * N, dtm=lambda xz: np.zeros(len(np.reshape(xz, (-1, 2)))),
        options=NetworkOptions(radius_m=130.0), route_way_id=np.ones(N, np.int64),
        route_way_tags={1: main},
    )  # fmt: skip
    (x,) = [x for x in net.intersections if len(x.arms) >= 3]
    return net, next(a for a in x.arms if a.ctrl == "stop")


def _at_corner(net, items, paint=None) -> mapcheck.Ctx:
    tris = {**ASPHALT, "paint_white_net000": np.zeros((0, 3, 3)) if paint is None else paint}
    ctx = scene(tris, items=items, net=net)
    ctx.geo.route.edges = [SimpleNamespace(u=a, v=a + 1) for a in range(1, 21)]
    return ctx


def test_a_side_street_has_its_stop_sign_and_line(corner):
    net, arm = corner
    stop = next(i for i in net.planned_items if i.kind == "sign:stop")
    f = np.asarray(stop.facing, float)
    sign = item("sign:stop", *np.asarray(stop.xz, float)[:2], facing=f / np.linalg.norm(f))
    n = np.array([-arm.axis[1], arm.axis[0]])
    corners = [arm.origin + arm.axis * (arm.stop_t + a) + n * b
               for a, b in ((-0.22, -5), (-0.22, 5), (0.22, 5), (0.22, -5))]  # fmt: skip
    p = np.array([(x, 0.01, z) for x, z in corners])
    line = p[[[0, 1, 2], [0, 2, 3]]]
    check = intersections.intersections
    assert kinds(check(_at_corner(net, [sign], line))) == {}
    assert kinds(check(_at_corner(net, [sign]))) == {"stop_without_line": 1}
    # A yellow line counts where the photo shows a yellow one (the exit of a lot), nowhere else.
    for colour, found in (("yellow", {}), ("white", {"stop_without_line": 1})):
        arm.stop_colour = colour
        ctx = _at_corner(net, [sign])
        ctx.tris = {**ASPHALT, "paint_yellow_net000": line}
        assert kinds(check(ctx)) == found
    for a in net.intersections[0].arms:  # (the photo is clear there, and shows none)
        a.unlined = True
    assert kinds(check(_at_corner(net, [sign]))) == {}
    for a in net.intersections[0].arms:
        a.unlined = False
    assert kinds(check(_at_corner(net, [], line))) == {"no_control": 1, "line_without_stop": 1}


def test_a_stop_line_behind_a_slanted_crosswalk_is_seen(corner):
    """A ladder and its stop line 12 degrees off square: looked at square, the ladder is so deep
    that the line seems to be a part of it."""
    net, arm = corner
    (leg,) = arm.legs
    n = np.array([-arm.axis[1], arm.axis[0]])
    h = leg.half(arm.stop_t)

    def strip(t0, t1, b0, b1):
        q = [arm.origin + arm.axis * (arm.stop_t + t + 0.21 * b) + n * b
             for t, b in ((t0, b0), (t0, b1), (t1, b1), (t1, b0))]  # fmt: skip
        p = np.array([(x, 0.01, z) for x, z in q])
        return p[[[0, 1, 2], [0, 2, 3]]]

    ladder = [strip(0.0, 0.2, -h, h), strip(2.8, 3.0, -h, h)]
    ladder += [strip(0.0, 3.0, b, b + 0.5) for b in np.arange(-h, h - 0.5, 1.1)]
    for paint, seen in ((ladder, False), ([*ladder, strip(3.5, 3.9, -h, h)], True)):
        ctx = _at_corner(net, [], np.concatenate(paint))
        r = intersections.measure(
            leg, ctx.locator(intersections.WHITE, up_only=False), arm.clear_t
        )
        assert r["crosswalk"] is not None and (r["bar"] is not None) == seen
        if seen:  # (0.7 m behind it, not over it)
            assert 0.4 < r["bar"] - r["ends"] < 1.0


@pytest.mark.parametrize("slant", [0.7, -0.7])
def test_a_crosswalk_far_off_square_is_found_along_its_slant(corner, slant):
    """Two lines and their stop line 35 degrees off square, where a street comes in at an angle."""
    net, arm = corner
    (leg,) = arm.legs
    n = np.array([-arm.axis[1], arm.axis[0]])
    h, lines = leg.half(arm.stop_t), []
    for t0, t1 in ((4.0, 4.2), (6.8, 7.0), (7.8, 8.2)):
        q = [arm.origin + arm.axis * (arm.clear_t + t + slant * b) + n * b
             for t, b in ((t0, -h), (t0, h), (t1, h), (t1, -h))]  # fmt: skip
        lines.append(np.array([(x, 0.01, z) for x, z in q])[[[0, 1, 2], [0, 2, 3]]])
    paint = _at_corner(net, [], np.concatenate(lines)).locator(intersections.WHITE, up_only=False)
    assert intersections.measure(leg, paint, arm.clear_t)["crosswalk"] is None
    r = intersections.measure(leg, paint, arm.clear_t, lean=0.68)
    assert r["crosswalk"] is not None and r["bar"] is not None


def test_two_junctions_a_few_metres_apart_are_one_crossing():
    a, b, c = (SimpleNamespace(nodes=(n,), centre=np.array(at, float))
               for n, at in ((1, (0, 0)), (2, (3, 1)), (3, (14, 0))))  # fmt: skip
    assert intersections._one_crossing(a, [a, b, c]) == (1, 2)
    assert intersections._one_crossing(c, [a, b, c]) == (3,)


def test_a_stop_line_beside_a_built_out_corner_is_seen(corner):
    """It may end before the road of the model does, as long as no lane is left beside it."""
    net, arm = corner
    (leg,) = arm.legs
    n = np.array([-arm.axis[1], arm.axis[0]])
    lo, hi = sorted(float((leg.at(arm.stop_t)[0] + leg.at(arm.stop_t)[2] * v - arm.origin) @ n)
                    for v in leg.approach_span(arm.stop_t))  # fmt: skip
    for left, seen in ((0.35 * (hi - lo), True), (0.6 * (hi - lo), False)):
        q = [arm.origin + arm.axis * (arm.stop_t + t) + n * b
             for t, b in ((0, lo + left), (0, hi), (0.45, hi), (0.45, lo + left))]  # fmt: skip
        bar = np.array([(x, 0.01, z) for x, z in q])[[[0, 1, 2], [0, 2, 3]]]
        ctx = _at_corner(net, [], bar)
        r = intersections.measure(
            leg, ctx.locator(intersections.WHITE, up_only=False), arm.clear_t
        )
        assert (r["bar"] is not None) == seen


def test_a_street_cut_off_by_the_maps_end_has_no_kinked_curb(corner):
    import copy

    from driftmaps.mapcheck import edges

    net, arm = corner
    short = copy.copy(net)  # the side street, cut off square 20 m from the intersection
    past = shapely.box(80.0, 20.0, 120.0, 200.0)
    short.polygons = {**net.polygons, "asphalt": net.polygons["asphalt"].difference(past)}
    short.curbs = None
    (sr,) = net.side_roads
    k = int(np.argmin(np.abs(sr.xz[:, 1] - 20.0)))
    model = sr.model
    model = copy.copy(model)
    for name in ("s", "centre", "half_width"):
        setattr(model, name, getattr(model, name)[: k + 1])
    for kind, kinked in (("end", True), ("cut", False)):
        end = copy.copy(sr)
        end.model, end.end = model, (kind, -1)
        short.side_roads = [end]
        found = edges.edges(_at_corner(short, [])).get("curb_kink", [])
        assert any(abs(h["xz"][1] - 20.0) < 2.0 for h in found) == kinked


def test_a_crosswalk_of_brick_is_one(corner):
    net, arm = corner
    n = np.array([-arm.axis[1], arm.axis[0]])
    q = [arm.origin + arm.axis * (arm.clear_t + a) + n * b
         for a, b in ((1, -5), (1, 5), (4, 5), (4, -5))]  # fmt: skip
    band = np.array([(x, 0.01, z) for x, z in q])[[[0, 1, 2], [0, 2, 3]]]
    arm.photo = "seen"
    try:
        for name, missing in (("paint_brick_net000", 0), ("paint_yellow_net000", 1)):
            ctx = _at_corner(net, [])
            ctx.tris = {**ASPHALT, name: band}
            found = kinds(intersections.intersections(ctx))
            assert found.get("crosswalk_only_in_photo", 0) == missing
    finally:
        arm.photo = None


def test_a_stop_sign_beside_a_wide_corner_belongs_to_its_street(corner):
    net, arm = corner
    (leg,) = arm.legs
    p, t, _ = leg.at(arm.stop_t + 1.0)
    right = np.array([t[1], -t[0]])  # of the drivers who arrive
    off = leg.half(arm.stop_t) + 9.5
    sign = [item("sign:stop", *(p + right * off), facing=t)]
    xz = np.array([p + right * off])
    wide = shapely.LineString([p, p + right * (off - 1.5)]).buffer(0.5)
    narrow = shapely.Point(p).buffer(1.0)
    found = intersections._signs(leg, sign, xz, 30.0, wide)
    assert [s["edge"] < 2.0 for s in found] == [True]
    assert intersections._signs(leg, sign, xz, 30.0, narrow) == []
    sign[0].ref = "junction:7"  # the next intersection's
    assert len(intersections._signs(leg, sign, xz, 30.0, wide, [7])) == 1
    assert intersections._signs(leg, sign, xz, 30.0, wide, [8]) == []


def test_a_stop_line_ends_at_the_real_curb_where_the_street_narrows(corner):
    """The corner is built out into the street: the line does not cover the map's whole lane."""
    import copy

    net, arm = corner
    stop = next(i for i in net.planned_items if i.kind == "sign:stop")
    f = np.asarray(stop.facing, float)
    sign = item("sign:stop", *np.asarray(stop.xz, float)[:2], facing=f / np.linalg.norm(f))
    n = np.array([-arm.axis[1], arm.axis[0]])
    half = float(arm.legs[0].model.half_width[0]) - 1.5

    def strip(d0, d1, a, b):
        return shapely.Polygon([arm.origin + arm.axis * d + n * w
                                for d, w in ((d0, a), (d0, b), (d1, b), (d1, a))])  # fmt: skip

    line = shapely.get_coordinates(strip(arm.stop_t - 0.22, arm.stop_t + 0.22, -half, half))[:4]
    line = np.array([(x, 0.01, z) for x, z in line])[[[0, 1, 2], [0, 2, 3]]]
    assert "stop_without_line" in kinds(intersections.intersections(_at_corner(net, [sign], line)))
    narrow = copy.copy(net)
    beside = shapely.union_all([strip(arm.stop_t - 3, arm.stop_t + 3, *w)
                                for w in ((-9, -half), (half, 9))])  # fmt: skip
    narrow.polygons = {**net.polygons, "asphalt": net.polygons["asphalt"].difference(beside)}
    assert kinds(intersections.intersections(_at_corner(narrow, [sign], line))) == {}


def test_a_crosswalk_of_the_photo_has_to_be_there_at_a_stop_sign_too(corner, monkeypatch):
    net, arm = corner
    missing = "crosswalk_only_in_photo"
    assert missing not in kinds(intersections.intersections(_at_corner(net, [])))
    monkeypatch.setattr(arm, "photo", "seen")
    assert kinds(intersections.intersections(_at_corner(net, [])))[missing] == 1


def test_every_approach_at_signals_needs_two_heads_of_its_own(corner):
    """Heads count for the junction in their pole's name, past the stop line, facing the
    approach; those of the next street's lights do not make this corner a signal."""
    from driftmaps.geometry.signals import SignalPole

    net, arm = corner

    def lights(node, drop=()):
        poles = []
        for a, t in enumerate(((1.0, 0.0), (-1.0, 0.0), (0.0, -1.0))):  # travel directions
            t = np.array(t)
            for k, off in enumerate((-6.0, 6.0)):
                xz = np.array([100.0, 0.0]) + t * 14.0 + off * np.array([-t[1], t[0]])
                if (a, k) not in drop:
                    side = dict(side=[-t], side_go=[True], side_lat=[-np.inf])
                    poles.append(SignalPole(f"sig:{node}:{a}{'s' * k}", xz, np.zeros(2), t, **side))
        items = [item("signal:traffic", *p.xz, ref=p.ref) for p in poles]
        ctx = _at_corner(net, items)
        ctx.sc.furniture.signals.poles = poles
        return kinds(intersections.intersections(ctx))

    assert "approach_without_signal_head" not in lights(11)
    assert lights(11, drop=[(2, 1)])["approach_without_signal_head"] == 1
    other = lights(9999)
    assert other.get("no_control") == 1 and "signals_without_crosswalk" not in other


# -- lines ---------------------------------------------------------------------------------


def _line(offset, a=0, b=N - 1, colour="white"):
    keep = np.zeros(N - 1, bool)
    keep[a:b] = True
    return PaintLine(colour, np.broadcast_to(np.asarray(offset, float), N).copy(), 0.1, keep,
                     "lane")  # fmt: skip


def _lines(*paint, **kw):
    return kinds(lines.lines(scene(paint=list(paint), **kw)))


def test_a_line_that_goes_on_beside_itself():
    assert _lines(_line(1.0, 0, 100), _line(1.0, 102)) == {}
    assert _lines(_line(1.0, 0, 100), _line(1.6, 102)) == {"line_step": 1}
    assert _lines(_line(1.0, 0, 100), _line(4.5, 102)) == {}  # the next lane's line
    assert _lines(_line(1.0, 0, 100), _line(1.6, 120)) == {}  # across a junction
    # Dashes: the end of the last one counts, not every gap.
    dashes = _line(1.0, 0, 100)
    dashes.keep[np.arange(N - 1) % 12 > 2] = False
    assert _lines(dashes, _line(1.6, 99)) == {"line_step": 1}
    # Hidden under a junction's own surface, nobody sees it.
    clear = np.ones(N - 1, bool)
    hidden = ~clear
    hidden[80:125] = True
    net = SimpleNamespace(masks=SimpleNamespace(hidden=hidden, centre=clear))
    assert _lines(_line(1.0, 0, 100), _line(1.6, 102), net=net) == {}


def test_a_line_that_jumps_and_lines_on_top_of_each_other():
    jog = np.where(np.arange(N) < 100, 1.0, 1.5)
    assert _lines(_line(jog)) == {"line_jump": 1}
    assert _lines(_line(np.linspace(1.0, 4.0, N))) == {}  # a taper
    assert _lines(_line(1.0), _line(4.5)) == {}
    assert _lines(_line(1.0), _line(1.4, 50, 70)) == {"line_doubled": 1}
    yellow = [_line(0.12, colour="yellow"), _line(-0.12, colour="yellow")]
    assert _lines(*yellow) == {}
    assert _lines(_line(1.0), _line(1.4, 50, 70, colour="green")) == {}  # a bike lane's area


# -- where things stand --------------------------------------------------------------------


def test_nothing_stands_inside_a_house():
    home = [house(20, 10, 30, 20)]
    beside = [item("light:street", 19, 12), item("sign:stop", 31, 12)]
    assert placement.in_buildings(scene(items=beside, buildings=home)) == {}
    inside = [item(k, 22, 12) for k in ("light:street", "sign:stop", "signal:traffic", "pole:x")]
    assert kinds(placement.in_buildings(scene(items=inside, buildings=home))) == {
        "light_in_building": 1, "sign_in_building": 1, "signal_in_building": 1,
        "post_in_building": 1}  # fmt: skip


def test_no_street_light_in_a_driveway():
    net = SimpleNamespace(driveway_area=shapely.box(40, 4, 46, 20))
    beside = item("light:street", 39.8, 6)
    edge = item("light:street", 40.2, 6)
    assert kinds(placement.lights_in_driveways(scene(items=[beside, edge], net=net))) == {}
    hits = placement.lights_in_driveways(scene(items=[item("light:street", 41, 6)], net=net))
    assert kinds(hits) == {"light_in_driveway": 1} and hits["light_in_driveway"][0]["m"] == 1.0


def test_fences_meet_and_do_not_cross():
    corner = [fence((0, 10), (10, 10)), fence((10, 10), (10, 20))]
    assert kinds(placement.fences(scene(fences=corner))) == {}
    # A little past the corner post is how the lidar's lines meet; far past it is a fault.
    near = [fence((0, 10), (11, 10)), fence((10, 9), (10, 20))]
    assert kinds(placement.fences(scene(fences=near))) == {}
    lots = [fence((0, 10), (10, 10)), fence((5, 5), (5, 20))]  # four back yards meet there
    assert kinds(placement.fences(scene(fences=lots))) == {}
    across = [fence((0, 10), (10, 10)), fence((0, 7), (10, 13))]
    assert kinds(placement.fences(scene(fences=across))) == {"fence_crossing": 1}


def test_a_fence_belongs_to_something():
    alone = fence((50, 10), (60, 10))
    assert kinds(placement.fences(scene(fences=[alone]))) == {"fence_alone": 1}
    at_house = scene(fences=[alone], buildings=[house(61, 5, 70, 15)])
    assert kinds(placement.fences(at_house)) == {}
    # It may end anywhere along the other fence, not only at its end.
    t = [alone, fence((60.5, 0), (60.5, 30)), fence((60.5, 30), (70, 30))]
    assert kinds(placement.fences(scene(fences=t))) == {}
    # The laser saw this one along an empty lot; a guessed one of its length is a stray piece.
    seen, guessed = (fence((50, 10), (74, 10), source=q) for q in ("lidar", "rule"))
    assert kinds(placement.fences(scene(fences=[seen]))) == {}
    assert kinds(placement.fences(scene(fences=[guessed]))) == {"fence_alone": 1}
    # A school field's fence and a hedge along a lawn stand alone in the real town too.
    hedge = SimpleNamespace(xz=alone.xz, kind="hedge", source="lidar")
    assert kinds(placement.fences(scene(fences=[fence((50, 10), (105, 10)), hedge]))) == {}


def test_no_driveway_to_a_shed():
    net = SimpleNamespace(driveways=[SimpleNamespace(path=np.array([[25.0, 4], [25, 10]]))])
    for category, want in (("house", {}), ("shed", {"driveway_to_shed": 1})):
        ctx = scene(net=net, buildings=[house(20, 10, 30, 20, category)])
        assert kinds(placement.driveways(ctx)) == want


# -- the whole -----------------------------------------------------------------------------


def test_the_report_names_each_place_once_and_in_plain_words(tmp_path, monkeypatch):
    items = [item("light:street", 41, 6), item("light:street", 41, 6), item("light:street", 42, 9)]
    ctx = scene(items=items, net=SimpleNamespace(driveway_area=shapely.box(40, 4, 46, 20)))
    only = {"lights_in_driveways": placement.lights_in_driveways}
    got = mapcheck.run(ctx, only)
    assert got.counts == {"light_in_driveway": 2}  # two of them at one place are one thing
    report = got.report()
    assert report["headline"] == "Map check: 2 things to look at"
    assert report["list"][0]["places"] == ["41 m after the start", "42 m after the start"]
    data = json.loads(got.to_json())
    first = data["findings"][0]
    assert (first["x"], first["z"], first["lon"]) == (41.0, 6.0, pytest.approx(-79.0, abs=0.01))
    assert first["text"] == KINDS["light_in_driveway"] and "seconds" not in got.to_json()
    assert "2 x A street light" in "\n".join(mapcheck.summary_lines(report))


def test_a_broken_check_never_stops_a_build(tmp_path, monkeypatch, caplog):
    def broken(ctx):
        raise RuntimeError("no such thing")

    monkeypatch.setattr(mapcheck, "CHECKS", {"broken": broken})
    with caplog.at_level(logging.WARNING, "driftmaps"):
        got = mapcheck.run(scene(), mapcheck.CHECKS)
    assert got.failed == ["broken"] and "broken" in caplog.text
    assert got.headline == "Map check: nothing to look at (1 check could not run)"
    assert mapcheck.for_build(tmp_path, None, None, None) == {}  # not even without a build


def test_every_kind_has_its_sentence():
    source = "".join(p.read_text(encoding="utf-8") for p in Path(mapcheck.__file__).parent.glob(
        "*.py") if p.name != "wording.py")  # fmt: skip
    flagged = set(re.findall(r'flag\(\s*"(\w+)"', source))
    named = r'"((?:surface|paint|line|fence|light|terrain|driveway)_\w+)"'
    flagged |= set(re.findall(named, source))
    flagged |= {f"sign_{k}" for k in re.findall(r'^            "(\w+)",$', source, re.M)}
    flagged.discard("driveway_area")
    assert len(flagged) > 40 and flagged <= set(KINDS), flagged - set(KINDS)
    assert all(t.endswith(".") and len(t) < 80 for t in KINDS.values())


def test_places_and_headlines():
    where = {"s": 2140.0, "off": 3.0, "ll": "43.380000,-79.810000"}
    assert place(where) == "2.1 km after the start"
    assert place({**where, "s": -12.0, "off": 80.0}) == "12 m before the start, 80 m off the route"
    assert place(where, area=True) == "at 43.380000, -79.810000"
    assert headline(0) == "Map check: nothing to look at"
    assert headline(1, 2) == "Map check: 1 thing to look at (2 checks could not run)"
