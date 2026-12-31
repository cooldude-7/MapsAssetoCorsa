"""Harbours (geo.waterfront, geometry.harbour_photo, geometry.boats, geometry.harbour): a made-up
shore with docks and boats painted into a made-up aerial photo, no network."""

from __future__ import annotations

import gzip
import math

import numpy as np
import pytest
import shapely

from driftmaps.ac.scene import Scene
from driftmaps.geo import waterfront as wf
from driftmaps.geo.overpass import _cache_path, query_cache_key
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry import boats as B
from driftmaps.geometry import harbour as H
from driftmaps.geometry import harbour_photo as hp
from driftmaps.geometry.primitives import face_normals, split
from driftmaps.geometry.water import WaterBody, WaterPlan

PROJ = LocalProjection(45.0, -80.0)
LEVEL = -2.0  # the lake lies south of Z = 40, two metres below the land
LAKE = shapely.box(-300, 40, 300, 400)
ROUTE = np.array([[-100.0, 0.0], [100.0, 0.0]])
# A dock out from the shore with three fingers on one side, off the grid's directions.
_D = np.array([math.sin(0.2), math.cos(0.2)])
_N = np.array([_D[1], -_D[0]])
_A = np.array([0.0, 41.0])


def _bar(a, b, w) -> hp.Bar:
    return hp.Bar(tuple(np.asarray(a, float).tolist()), tuple(np.asarray(b, float).tolist()), w)


MAIN = _bar(_A, _A + _D * 48, 2.4)
FINGERS = [_bar(_A + _D * t + _N * 1.2, _A + _D * t + _N * 9.2, 1.0) for t in (15, 27, 39)]
YARD = [(-60 + 4.2 * i, 22.0, 1.25 + 0.02 * i, 9.0) for i in range(8)]
CAR = (40.0, 20.0, 0.3)


def _hull(x, z, t, long, px, pz):
    u = (px - x) * math.cos(t) + (pz - z) * math.sin(t)
    v = (pz - z) * math.cos(t) - (px - x) * math.sin(t)
    return (np.abs(u) < long / 2) & (np.abs(v) < long * 0.165 * (1 - np.abs(2 * u / long) ** 2.6))


class Photo:
    """`AerialGround.square` of the made-up shore: dark water, grey land, docks and boats."""

    def __init__(self, docks=True, boats=()):
        self.docks, self.boats = docks, boats

    def square(self, x0, z0, size, px):
        r = size / px
        gx, gz = np.meshgrid(x0 + (np.arange(px) + 0.5) * r, z0 + (np.arange(px) + 0.5) * r)
        rng = np.random.default_rng(3)
        img = np.empty((px, px, 4))
        img[:] = (105, 104, 100, 118)
        img[gz > 40] = (58, 56, 44, 34)
        if self.docks:
            for b in (MAIN, *FINGERS):
                img[shapely.contains_xy(b.polygon, gx, gz)] = (125, 118, 105, 128)
        for x, z, t, long in (*YARD, *self.boats):
            img[_hull(x, z, t, long, gx, gz)] = (212, 208, 200, 215)
        img[shapely.contains_xy(hp.oriented(*CAR, 4.6, 1.8), gx, gz)] = (215, 215, 215, 220)
        return np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def _plan() -> WaterPlan:
    return WaterPlan([WaterBody(1, "lake", LAKE, LEVEL)])


def _ll(xz) -> list[dict]:
    xz = np.asarray(xz, float).reshape(-1, 2)
    lon, lat = PROJ.to_lonlat(xz[:, 0], -xz[:, 1])
    return [{"lat": float(a), "lon": float(o)} for a, o in zip(lat, lon, strict=True)]


def _node(i, x, z, **tags):
    return {"type": "node", "id": i, "tags": tags, **_ll([(x, z)])[0]}


def _way(i, xz, tags):
    return {"type": "way", "id": i, "tags": tags, "geometry": _ll(xz)}


def _box(x0, z0, x1, z1):
    return [(x0, z0), (x1, z0), (x1, z1), (x0, z1), (x0, z0)]


SHORE = {"elements": [
    _node(1, -40, 35, leisure="marina"),
    _node(2, 80, 38, leisure="slipway"),
    _node(3, 120, 100, man_made="lighthouse", height="9"),
    _way(4, [(-120, 38), (-120, 80)], {"man_made": "pier"}),
    _way(5, _box(150, 90, 190, 100), {"man_made": "breakwater"}),
    _way(6, _box(110, 38, 130, 105), {"man_made": "pier", "surface": "concrete", "area": "yes"}),
    _node(7, 0, 0, highway="bus_stop"),
    _node(8, 200, 200, **{"seamark:type": "mooring"}),
]}  # fmt: skip


def _harbour(photo=None, features=SHORE, **kw):
    kw = {"route_xz": ROUTE, "aerial": photo, "seed": "test", **kw}
    return H.plan_harbour(wf.parse_waterfront(features), _plan(), PROJ,
                          lambda q: np.zeros(len(q)), **kw)  # fmt: skip


@pytest.fixture(scope="module")
def seen():
    return _harbour(Photo())


# -- map data ----------------------------------------------------------------------------------


def test_shore_features_by_kind():
    got = {f.id: f for f in wf.parse_waterfront(SHORE)}
    assert {i: f.kind for i, f in got.items()} == {
        1: "marina", 2: "slipway", 3: "lighthouse", 4: "pier", 5: "breakwater", 6: "pier",
        8: "mooring"}  # fmt: skip
    assert got[6].area and not got[4].area
    assert got[6].shape(H._xz_of(PROJ)).area == pytest.approx(20 * 67, rel=0.01)
    assert wf.shore_kind({"disused:man_made": "pier"}) is None


def test_waterfront_cache_and_offline(tmp_path):
    import json

    ll = [(-80.0, 45.0), (-79.999, 45.0)]
    with pytest.raises(wf.WaterfrontUnavailable):
        wf.fetch_waterfront(ll, cache_dir=tmp_path, offline=True)
    q = wf.build_waterfront_query([(b, a) for a, b in ll], wf.AROUND_M + 25.0)
    path = _cache_path(tmp_path, query_cache_key(q))
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(SHORE).encode()))
    assert len(wf.fetch_waterfront(ll, cache_dir=tmp_path, offline=True)) == 7


# -- the photo ---------------------------------------------------------------------------------


def test_docks_are_read_from_the_photo():
    bars = hp.docks_seen(Photo(), LAKE.intersection(shapely.box(-60, 0, 60, 130)))
    assert len(bars) == 4
    main = max(bars, key=lambda b: b.length)
    assert main.length == pytest.approx(MAIN.length, abs=1.5)
    assert main.width == pytest.approx(MAIN.width, abs=0.6)
    for b in FINGERS:
        best = max(bars, key=lambda q: q.polygon.intersection(b.polygon).area)
        assert best.polygon.intersection(b.polygon).area > 0.7 * b.polygon.area


def test_boats_ashore_are_read_and_a_car_is_not():
    got = hp.boats_seen(Photo(), shapely.box(-100, 0, 100, 38))
    assert len(got) == len(YARD)
    for x, z, t, long in YARD:
        b = min(got, key=lambda q: math.hypot(q.x - x, q.z - z))
        assert math.hypot(b.x - x, b.z - z) < 0.8
        assert abs((b.angle - t + math.pi / 2) % math.pi - math.pi / 2) < 0.15
        assert abs(b.length - long) <= 2.0


# -- the models --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", B.KINDS)
@pytest.mark.parametrize("far", [False, True])
def test_boat_models(kind, far):
    for variant in range(6):
        b = B.Boat(kind, 9.0, variant=variant, ashore=variant % 2 == 0)
        m = B.boat_mesh(b, far)
        assert m.triangle_count < (200 if far else 600)
        assert np.isfinite(m.positions).all() and (m.uvs >= 0).all() and (m.uvs <= 1).all()
        x, z = np.abs(m.positions[:, 0]).max(), m.positions[:, 2]
        assert 2 * x < B.beam_of(kind, 9.0) * 1.25
        assert 8.5 < z.max() - z.min() < 10.6
        if kind == "sail":
            assert m.positions[:, 1].max() > 10.0  # the mast, in both versions
        n = face_normals(m)
        up = m.normals[m.triangles].mean(axis=1)
        assert (np.einsum("ij,ij->i", n, up) > 0).mean() > 0.97


# -- the plan ----------------------------------------------------------------------------------


def test_boats_lie_in_the_slips_on_the_water(seen):
    slips = [b for b in seen.boats if b.place == "slip"]
    assert slips
    solid = shapely.union_all([d.bar.polygon for d in seen.docks])
    for b in slips:
        assert b.y == LEVEL
        room = b.footprint()
        assert LAKE.contains(room) and not solid.intersects(room)
        # Beside a finger, along it.
        f = min(FINGERS, key=lambda q: q.polygon.distance(room))
        d = np.array(f.b) - f.a
        assert abs(math.cos(b.heading) * d[0] + math.sin(b.heading) * d[1]) > 0.98 * f.length
    for i, b in enumerate(seen.boats):
        for c in seen.boats[:i]:
            if "yard" not in (b.place, c.place):
                assert not b.footprint().intersects(c.footprint())


def test_yard_boats_stand_on_the_land(seen):
    yard = [b for b in seen.boats if b.place == "yard"]
    assert len(yard) == len(YARD)
    for b in yard:
        assert b.boat.ashore
        low = B.boat_mesh(b.boat).positions[:, 1].min() + b.y
        assert low == pytest.approx(0.0, abs=0.06)


def test_docks_float_piers_stand(seen):
    assert all(d.top == pytest.approx(LEVEL + H.FLOAT_M) for d in seen.docks)
    ((g, top, level, stone),) = seen.piers
    assert stone and level == LEVEL and top == pytest.approx(0.0)
    # The mapped line the photo does not show is built all the same.
    assert seen.stats["docks from the map"] == 1


def test_ramp_lighthouse_breakwater(seen):
    st = seen.summary()
    assert (st["ramps"], st["lighthouses"], st["breakwaters"], st["moorings"]) == (1, 1, 1, 1)
    by = {n: m for n, _, m, _ in seen.meshes}
    y = by["harbour_ramps"].positions[:, 1]
    assert y.max() < 0.2 and y.min() < LEVEL - 0.5
    top = by["harbour_mound_000"].positions[:, 1].max()
    assert top == pytest.approx(LEVEL + 1.6)
    lamp = by["harbour_lights"].positions
    assert lamp[:, 1].max() == pytest.approx(9.0, abs=0.1)  # on the pier, whose deck is at 0


def test_meshes_go_into_a_scene(seen):
    scene = Scene("t", H._texture)
    hidden = scene.material("wall_hidden", B.BOAT_TEXTURE)

    def add(mesh, name, material, key, **flags):
        for p in split(mesh):
            scene.mesh(p, name, material, **flags)

    seen.add(scene, hidden, add)
    assert len(scene.nodes) == len(seen.meshes)
    for name, _, m, _ in seen.meshes:
        if name.startswith(("harbour_deck", "harbour_pier", "harbour_mound", "harbour_rocks")):
            n = face_normals(m)
            assert n[:, 1].max() > 0.9 and n[:, 1].min() > -0.5, name  # nothing faces down


def test_near_and_far_boats_swap_together(seen):
    near = [f for n, _, _, f in seen.meshes if n.startswith("harbour_boats_0")]
    far = [f for n, _, _, f in seen.meshes if n.startswith("harbour_boats_far")]
    assert near and len(near) == len(far)
    for a, b in zip(near, far, strict=True):
        assert a["lod_out"] == b["lod_in"] and a["bounding_sphere"] == b["bounding_sphere"]


def test_a_boat_a_car_can_reach_has_a_box():
    hb = _harbour(Photo(), reachable=shapely.box(-70, 0, 70, 39))
    walls = [m for n, _, m, _ in hb.meshes if n.startswith("1WALL_harbour")]
    assert walls and hb.stats["boats to hit"] == len(YARD)


def test_without_a_photo_the_map_is_built():
    hb = _harbour(None)
    assert hb.stats["docks from the map"] == 1 and len(hb.docks) == 1
    assert not [b for b in hb.boats if b.place in ("yard", "seen")]


def test_an_unmapped_dock_near_the_road_is_found():
    hb = _harbour(Photo(), features={"elements": []})
    assert any(d.bar.length > 40 for d in hb.docks)
    assert not [b for b in hb.boats if b.place == "yard"]  # nothing says there is a yard


def test_no_water_no_harbour():
    hb = H.plan_harbour(wf.parse_waterfront(SHORE), WaterPlan(), PROJ, lambda q: np.zeros(len(q)),
                        route_xz=ROUTE)  # fmt: skip
    assert not hb


def test_a_pond_too_small_for_docks():
    pond = WaterPlan([WaterBody(1, "pond", shapely.box(-3, 20, 3, 26), LEVEL)])
    hb = H.plan_harbour([], pond, PROJ, lambda q: np.zeros(len(q)), route_xz=ROUTE,
                        aerial=Photo())  # fmt: skip
    assert not hb.docks and not hb.boats


def test_inside_a_shape_pixel_by_pixel():
    zone = shapely.MultiPolygon([
        shapely.Point(20, 18).buffer(14).difference(shapely.box(15, 10, 22.3, 30)),
        shapely.Polygon([(30, 30), (75, 33), (41, 61)])])  # fmt: skip
    res = 0.25
    got = hp._within(zone, (200, 220), 3.1, -2.2, res)
    gx, gz = np.meshgrid(3.1 + (np.arange(220) + 0.5) * res, -2.2 + (np.arange(200) + 0.5) * res)
    assert got.any() and (got == shapely.contains_xy(zone, gx, gz)).all()


def test_the_time_limit_keeps_what_was_found():
    """The harbour is built with what the photo had shown by then, and says so."""
    now = iter(np.arange(0.0, 1e6, 1.0))
    clock = hp.Clock(10.0, now=lambda: float(next(now)))
    assert not clock.over(0.5, "docks") and not clock.stopped
    for _ in range(5):
        clock.over()
    assert clock.over(0.5, "docks") and clock.stopped == ["docks"]
    hb = _harbour(Photo(), limit_s=0.0)
    assert hb.cut_short == ["boats afloat", "docks", "boats ashore"]
    assert hb.stats["docks from the map"] == 1 and hb.meshes  # the map's own dock
    assert "time limit reached" in H.summary_line(hb.summary())
    assert "time limit" not in H.summary_line(_harbour(Photo()).summary())


def test_quick_photo_squares_match_the_exact_ones():
    from driftmaps.geo.aerial import AerialSource
    from driftmaps.geometry.aerial_ground import AerialGround

    class Smooth(AerialGround):
        def _get(self, level, bx, by):
            x0, y0, x1, y1 = self._bbox(level, bx, by)
            n = self.block_px(level)
            gx, gy = np.meshgrid(x0 + (np.arange(n) + 0.5) * (x1 - x0) / n,
                                 y1 - (np.arange(n) + 0.5) * (y1 - y0) / n)  # fmt: skip
            wave = [127 + 90 * np.sin(gx / a + gy / b) for a, b in ((4, 9), (7, -5), (30, 6))]
            return np.stack([*wave, np.full((n, n), 40.0)], axis=2).astype(np.uint8)

    ag = Smooth(AerialSource(None), PROJ)
    a, b = ag.square(-60.0, 35.0, 196.0, 612), ag.quick_square(-60.0, 35.0, 196.0, 612)
    assert a.shape == b.shape and np.abs(a.astype(int) - b.astype(int)).max() <= 4


def test_boats_on_a_yard_lane():
    """One boat on a lane is in the way; a row of them closes it. The street stays free."""
    row = [(-55.0 + 4.2 * i, 22.0) for i in range(6)]
    across = shapely.LineString([(-120, 22), (0, 22)])
    end = shapely.LineString([(row[0][0] - 1.0, 5), (row[0][0] - 1.0, 39)])
    boats = [hp.SeenBoat(x, z, math.pi / 2, 9.0, (210, 210, 210), 0.8) for x, z in row]
    st = H.Counter()
    assert H._off_lanes(boats, [across], st) == boats and st["lanes closed by boats"] == 1
    assert H._off_lanes(boats, [end], st) == boats[1:]
    street = shapely.box(-300, 10, 300, 30)
    kw = {"lanes": [across]}
    n = {k: len([b for b in _harbour(Photo(), paved=p, **kw).boats if b.place == "yard"])
         for k, p in (("street", street), ("lane", shapely.Polygon()))}  # fmt: skip
    assert n == {"street": 0, "lane": len(YARD)}


def test_sun_glitter_is_no_dock_and_a_path_no_boat():
    class Glitter(Photo):
        def square(self, x0, z0, size, px):
            img = super().square(x0, z0, size, px).astype(float)
            r = size / px
            gx, gz = np.meshgrid(x0 + (np.arange(px) + 0.5) * r, z0 + (np.arange(px) + 0.5) * r)
            k = np.random.default_rng(int(abs(x0) + 7 * abs(z0)))
            light = k.gamma(1.2, 45.0, (px, px, 1))  # every wave another brightness
            img = np.where((gz > 95)[..., None], np.minimum(img + light, 255), img)
            img[(np.abs(gz - 28) < 1.2) & (gx > 0)] = (200, 196, 188, 205)  # a pale footpath
            return img.astype(np.uint8)

    hb = _harbour(Glitter())
    assert any(d.bar.length > 40 for d in hb.docks)
    assert not [d for d in hb.docks if d.bar.a[1] > 96 and d.bar.b[1] > 96]
    assert not [b for b in hb.boats if b.place == "yard" and b.x > 0]
