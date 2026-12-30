"""Parked cars (geometry.parked_cars): where they may stand, how many, and their meshes. All on
made-up streets; no network, no real place."""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest
import shapely

from driftmaps.geometry import parked_cars as P
from driftmaps.geometry.detail import cars as C
from driftmaps.geometry.network import Driveway

LONG = 600.0
ROAD = shapely.box(0, -4, LONG, 4)
WALK = shapely.box(0, 6, LONG, 7.5)
HOUSES = [shapely.box(x, 17, x + 11, 28) for x in range(10, 580, 16)]


def flat(q):
    return np.full(len(q), 5.0)


def driveway(x: float, width: float = 5.4, end: float = 17.0) -> Driveway:
    """From the road (z = 4, going up in z) to a garage door at `end`; paved past the sidewalk."""
    return Driveway(shapely.box(x - width / 2, 7.5, x + width / 2, end),
                    np.array([[x, 4.0], [x, end]]), "inferred", False, -1,
                    np.array([x, 4.0]), np.array([0.0, 1.0]))  # fmt: skip


def street(**kw) -> P.KerbStreet:
    xz = np.column_stack([np.arange(0, LONG + 1, 5.0), np.zeros(121)])
    return P.KerbStreet("a", xz, np.full(121, kw.pop("half", 4.0)), np.full(121, 5.0),
                        kw.pop("highway", "residential"), **kw)  # fmt: skip


def plan(**kw) -> P.ParkedCars:
    args = dict(
        seed="t", driveways=[], stalls=[], streets=[], street_km=100.0,
        roads_xz=np.column_stack([np.arange(0, LONG, 5.0), np.zeros(120)]),
        homes=shapely.union_all(HOUSES), solid=shapely.union_all(HOUSES),
        no_parking=shapely.union(ROAD, WALK), asphalt=ROAD,
        kerb_keep_off=shapely.Polygon(), ground=flat, reachable=ROAD.buffer(4),
    )  # fmt: skip
    return P.plan_parked(**{**args, **kw})


@pytest.fixture
def full(monkeypatch):
    for name in ("SHARE", "EMPTY"):
        monkeypatch.setattr(P, name, {k: 1.0 for k in P.SHARE})


DRIVES = [driveway(x + 5.5, end=17.0) for x in range(10, 580, 16)]


def apart(spots) -> bool:
    return not any(a.footprint().intersects(b.footprint())
                   for a, b in itertools.combinations(spots, 2))  # fmt: skip


def test_driveway_cars_stand_on_the_driveway_only(full):
    out = plan(driveways=DRIVES)
    assert len(out.spots) > 1.5 * len(DRIVES)  # two abreast on a double one
    paved = shapely.union_all([d.polygon for d in DRIVES])
    keep_off = shapely.union_all([ROAD, WALK, *HOUSES])
    for s in out.spots:
        assert paved.contains(s.footprint()) and not keep_off.intersects(s.footprint())
        off = (s.heading_deg - 180.0 + 90.0) % 180.0 - 90.0  # along the driveway, either way
        assert abs(off) < 2.0
    assert apart(out.spots)
    assert len({s.heading_deg // 90 for s in out.spots}) > 1  # some stand tail in


def test_no_car_where_it_would_not_fit(full):
    assert not plan(driveways=[driveway(50, width=1.6)]).spots  # too narrow
    assert not plan(driveways=[driveway(50, end=12.0)]).spots  # would stand on the sidewalk
    assert len(plan(driveways=[driveway(50, width=2.7)]).spots) == 1


def test_not_every_driveway_and_no_twins():
    out = plan(driveways=DRIVES)
    assert 0.2 < len(out.spots) / (2 * len(DRIVES)) < 0.6
    assert out.spots == plan(driveways=DRIVES).spots  # the same every time
    for a, b in itertools.combinations(out.spots, 2):
        if math.hypot(a.x - b.x, a.z - b.z) < P.ALIKE_M:
            assert (a.kind, a.colour) != (b.kind, b.colour)


def seen(cars: list[tuple[float, float]], height: float = 1.4) -> P.SeenCars:
    """A survey that saw cars of 4.4 x 1.7 m at these places."""
    pts = [(x + a, z + b, height if abs(b) < 1.2 else 0.8)
           for x, z in cars for a in np.arange(-0.8, 0.9, 0.3) for b in np.arange(-2.2, 2.3, 0.3)]
    q = np.array(pts).reshape(-1, 3)
    return P.SeenCars(q[:, :2], q[:, 2], lambda xz: np.ones(len(np.reshape(xz, (-1, 2))), bool))


def test_a_car_the_survey_saw_is_there(monkeypatch):
    monkeypatch.setattr(P, "EMPTY", {k: 0.0 for k in P.EMPTY})
    drives = [driveway(x, width=3.0) for x in (50, 80, 110)]
    first = plan(driveways=drives, seen=seen([(80, 13.5)]))
    assert [round(s.x) for s in first.spots] == [80]
    assert first.spots[0].kind in ("sedan", "hatchback")
    tall = plan(driveways=drives, seen=seen([(80, 13.5)], height=1.95))
    assert tall.spots[0].kind in ("pickup", "minivan", "sedan", "hatchback")
    # A hedge or shed as high as a house is no car; an area the survey missed uses the share.
    q = np.random.default_rng(1).uniform((78, 10, 0.5), (82, 17, 4.0), (900, 3))
    shed = P.SeenCars(q[:, :2], q[:, 2], lambda xz: np.ones(len(np.reshape(xz, (-1, 2))), bool))
    assert shed.at(np.array([80.0, 13.5]), 0.0) == (False, 0.0)
    shed.covered = lambda xz: np.zeros(len(np.reshape(xz, (-1, 2))), bool)
    assert shed.at(np.array([80.0, 13.5]), 0.0) is None


def test_lot_cars_stand_in_the_stalls(full):
    stalls = [shapely.Polygon([(x, 50), (x, 55.5), (x + 2.7, 55.5), (x + 2.7, 50)])
              for x in np.arange(10, 90, 2.7)]  # fmt: skip
    far = shapely.Polygon([(10, 900), (10, 905.5), (12.7, 905.5), (12.7, 900)])
    out = plan(stalls=[*stalls, far], solid=shapely.box(20, 49, 26, 56))
    assert 20 < len(out.spots) < len(stalls)  # not in the building
    grown = shapely.union_all(stalls).buffer(0.5)
    assert all(grown.contains(s.footprint()) and s.place == "lot" for s in out.spots)
    assert apart(out.spots)


def test_lot_cars_stand_where_the_photo_shows_them_and_have_their_own_limit(monkeypatch):
    stalls = [shapely.Polygon([(x, 50), (x, 55.5), (x + 2.7, 55.5), (x + 2.7, 50)])
              for x in np.arange(10, 90, 2.7)]  # fmt: skip
    shown = [i % 3 == 0 for i in range(len(stalls))]
    monkeypatch.setattr(P, "PHOTO_EMPTY", 0.0)
    out = plan(stalls=stalls, stall_photo=shown)
    taken = shapely.union_all([s for s, v in zip(stalls, shown, strict=True) if v]).buffer(0.5)
    assert len(out.spots) >= sum(shown) - 2
    assert all(taken.contains(s.footprint()) for s in out.spots)
    assert out.stats["lot cars in the photo"] == sum(shown)
    # the lots never push the driveways' cars out, and have a limit of their own
    monkeypatch.setattr(P, "MIN_CARS", 0)
    monkeypatch.setattr(P, "MAX_LOT_CARS", 4)
    monkeypatch.setattr(P, "SHARE", {k: 1.0 for k in P.SHARE})
    both = plan(stalls=stalls, stall_photo=[True] * len(stalls), driveways=DRIVES, street_km=1.0)
    assert sum(s.place == "lot" for s in both.spots) == 4
    assert sum(s.place != "lot" for s in both.spots) == P.MAX_PER_KM - 3  # a fifth less
    assert apart(both.spots)


def test_kerb_cars_are_on_the_right_and_clear(monkeypatch):
    monkeypatch.setattr(P, "SHARE", {**P.SHARE, "street": 0.35})
    keep = P.junction_zone([np.array([300.0, 0.0])], [6.0])
    out = plan(streets=[street()], kerb_keep_off=keep)
    assert len(out.spots) > 20
    for a, b in itertools.combinations(out.spots, 2):  # always a way past
        if (a.z > 0) != (b.z > 0):
            assert math.hypot(a.x - b.x, a.z - b.z) > P.KERB_ACROSS_M
    for s in out.spots:
        room = s.footprint()
        assert ROAD.contains(room) and not keep.intersects(room)
        east = abs((s.heading_deg - 90 + 180) % 360 - 180) < 3
        assert (s.z > 0) == east  # z points south: eastbound cars keep to the south side
        assert min(abs(room.bounds[1]), abs(room.bounds[3])) > 1.4  # the middle stays free
    assert len({s.z > 0 for s in out.spots}) == 2


@pytest.mark.parametrize(
    "kw", [{"half": 3.0}, {"highway": "secondary"}, {"parking": {1: False, -1: False}}]
)
def test_no_kerb_parking_there(full, kw):
    assert not plan(streets=[street(**kw)]).spots
    assert not plan(streets=[street()], homes=shapely.box(0, 40, 600, 50)).spots


def test_one_way_and_tagged_sides(full):
    assert all(s.z > 0 for s in plan(streets=[street(oneway=1)]).spots)
    assert all(s.z < 0 for s in plan(streets=[street(parking={1: False})]).spots)
    assert P.tagged_parking({"parking:both": "no"}) == {1: False, -1: False}
    assert P.tagged_parking({"parking:lane:left": "parallel"}) == {-1: True}
    assert P.tagged_parking({}) == {}


def test_a_drivers_mouth_stays_free():
    zone = P._mouth(driveway(50))
    assert zone.contains(shapely.box(47.3, 0.5, 52.7, 3.9)) and zone.area < 60


def test_the_limit_keeps_the_route_and_the_survey(full, monkeypatch):
    monkeypatch.setattr(P, "MIN_CARS", 0)
    out = plan(driveways=DRIVES, street_km=1.0, route_xz=np.array([[0.0, 0.0], [100.0, 0.0]]))
    assert len(out.spots) == P.MAX_PER_KM and out.stats["over the limit"] > 40
    assert sum(s.x < 220 for s in out.spots) > sum(s.x > 380 for s in out.spots)


def test_no_car_under_a_tree(full):
    out = plan(driveways=DRIVES[:3])
    n = len(out.spots)
    out.finish(np.array([[out.spots[0].x, out.spots[0].z]]))
    assert len(out.spots) == n - 1 and out.stats["under a tree"] == 1


def test_no_car_through_a_fence(full):
    out = plan(driveways=DRIVES[:3])
    n, s = len(out.spots), out.spots[0]
    fence = shapely.LineString([(s.x - 6, s.z), (s.x + 6, s.z)]).buffer(0.1)
    out.finish(None, [fence])
    assert len(out.spots) < n and out.stats["in a fence"] == n - len(out.spots)
    assert not any(fence.intersects(c.footprint()) for c in out.spots)


# -- meshes ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("single", [False, True])
def test_meshes_swap_together_and_can_be_hidden_alone(full, single):
    out = plan(driveways=DRIVES)
    out.single = single
    out.finish()
    near = [(n, m, f) for n, m, f in out.meshes if n.startswith(C.MESH_PREFIX) and "far" not in n]
    far = [(n, m, f) for n, m, f in out.meshes if n.startswith(C.FAR_PREFIX)]
    assert len({n for n, _, _ in out.meshes}) == len(out.meshes)
    assert {f["lod_out"] for _, _, f in near} == {f["lod_in"] for _, _, f in far} == {P.NEAR_M}
    assert {f["bounding_sphere"] for _, _, f in near} == {f["bounding_sphere"] for _, _, f in far}
    assert (len(near) == len(out.spots)) == single
    assert {s.mesh for s in out.spots} == {n for n, _, _ in near}
    for _, m, f in near:  # the full shape holds from every car for 55 m at least
        c, r = f["bounding_sphere"]
        assert np.linalg.norm(m.positions - c, axis=1).max() <= r
        assert P.NEAR_M - r > 50
    for _, m, _ in out.meshes:
        assert m.positions[:, 1].min() > 4.7  # on the ground at 5 m


def test_only_cars_in_reach_can_be_hit(full):
    out = plan(driveways=DRIVES, reachable=shapely.box(0, -8, 300, 14))
    out.finish()
    walls = [m for n, m, _ in out.meshes if n.startswith(C.WALL_PREFIX)]
    assert 0 < out.stats["cars to hit"] < len(out.spots)
    assert max(m.positions[:, 0].max() for m in walls) < 306
    # Far from every place to drive only the simple shape is left.
    lonely = plan(driveways=DRIVES, reachable=shapely.box(0, -500, 10, -490))
    lonely.finish()
    assert all(n.startswith(C.FAR_PREFIX) for n, _, _ in lonely.meshes)


@pytest.mark.parametrize("kind", sorted(C.KINDS))
def test_the_near_car_is_round_closed_and_as_big_as_the_far_one(kind):
    near, far = P._model(kind, "car_red", False), P._model(kind, "car_red", True)
    assert far.triangle_count < 420 < 1000 < near.triangle_count < 1800
    assert len(near.positions) * P.MESH_CARS < 65535
    assert np.allclose(np.ptp(near.positions, axis=0), np.ptp(far.positions, axis=0), atol=0.12)
    assert np.isfinite(near.positions).all() and np.isfinite(near.normals).all()
    assert np.allclose(np.linalg.norm(near.normals, axis=1), 1.0, atol=1e-3)
    # Every side faces outwards: the paint's area as seen from left, right, front, back, above.
    p = near.positions[near.triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]) / 2
    for axis, sign in ((0, 1), (0, -1), (2, 1), (2, -1), (1, 1)):
        out = np.maximum(sign * n[:, axis], 0).sum()
        assert out > {0: 3.0, 2: 1.5, 1: 6.0}[axis]
    assert np.all((n * near.normals[near.triangles].mean(axis=1)).sum(axis=1) > -1e-6)
    assert near.uvs.min() > 0 and near.uvs.max() < 1


def test_data_file(full, tmp_path):
    out = plan(driveways=DRIVES)
    out.finish()
    out.write_data(tmp_path)
    data = json.loads((tmp_path / C.PARKED_FILE).read_text(encoding="utf-8"))
    assert data["version"] == 1 and len(data["cars"]) == len(out.spots)
    line = P.summary_line(out.summary())
    assert f"{len(out.spots)} cars" in line and "0 at the kerb" in line
