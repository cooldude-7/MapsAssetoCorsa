"""The aerial photo (`geo.aerial`, `geometry.aerial_ground`): request URLs and bboxes, the tile
cache, fail-soft without a network, the NIR summer colour fix, roof colours, the photo-measured
road edges and their bounds, and the draped terrain in a built track. No test touches the
network (conftest blocks it; these bring their own fake server)."""

from __future__ import annotations

import io
import math
import threading
import time
import urllib.parse
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from PIL import Image

from driftmaps.geo import aerial as ae
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry import aerial_ground as ag

REAL_OPEN = ae._open  # conftest blocks the network by replacing it
PROJ = LocalProjection(43.4790, -79.7620)  # King's Christian Collegiate, Oakville


def _tiff(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8), "RGBA").save(buf, format="TIFF")
    return buf.getvalue()


class FakeServer:
    """Answers exportImage requests with a gradient image (R = column, G = row)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, req, timeout):
        self.calls += 1
        q = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        w, h = (int(v) for v in q["size"][0].split(","))
        arr = np.zeros((h, w, 4), np.uint8)
        arr[..., 0] = (np.arange(w) % 256)[None, :]
        arr[..., 1] = (np.arange(h) % 256)[:, None]
        arr[..., 2] = 90
        arr[..., 3] = 200
        return _tiff(arr)


def test_mercator_and_the_export_url():
    x, y = ae.to_mercator(-79.7620, 43.4790)
    lon, lat = ae.from_mercator(x, y)
    assert lon == pytest.approx(-79.7620) and lat == pytest.approx(43.4790)
    assert x == pytest.approx(-8879065.2, abs=1.0)
    url = ae.export_url((x - 100, y - 50, x + 100, y + 50), 1000, 500)
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    assert q["bboxSR"] == ["3857"] and q["imageSR"] == ["3857"] and q["size"] == ["1000,500"]
    assert q["bandIds"] == ["0,1,2,3"] and q["format"] == ["tiff"] and q["f"] == ["image"]
    assert url.startswith(ae.AERIAL_URL + "/exportImage?")
    assert ae.covers(-79.76, 43.48) and not ae.covers(-73.5, 45.5)  # Oakville yes, Montreal no


def test_tiles_are_cached_and_large_requests_split(tmp_path, monkeypatch):
    server = FakeServer()
    src = ae.AerialSource(tmp_path, opener=server)
    x, y = ae.to_mercator(-79.7620, 43.4790)
    bbox = (float(x), float(y), float(x) + 300.0, float(y) + 200.0)
    a = src.fetch(bbox, 300, 200)
    assert a.shape == (200, 300, 4) and server.calls == 1
    b = ae.AerialSource(tmp_path, opener=server).fetch(bbox, 300, 200)  # a new build
    assert server.calls == 1 and np.array_equal(a, b)
    assert len(list((tmp_path / "aerial").glob("*.tif"))) == 1
    monkeypatch.setattr(ae, "MAX_REQUEST_PX", 128)
    c = ae.AerialSource(tmp_path, opener=server).fetch(bbox, 300, 200)
    assert server.calls == 1 + 6  # 3 x 2 chunks
    assert c.shape == (200, 300, 4) and c[0, 200, 0] == (200 - 200) % 256  # third column chunk


def test_fail_soft_offline_blocked_or_outside_ontario(tmp_path):
    x, y = ae.to_mercator(-79.7620, 43.4790)
    bbox = (float(x), float(y), float(x) + 100.0, float(y) + 100.0)
    with pytest.raises(ae.AerialError):
        ae.AerialSource(tmp_path, offline=True).fetch(bbox, 100, 100)
    blocked = ae.AerialSource(tmp_path)  # conftest: the network is blocked
    with pytest.raises(ae.AerialError):
        blocked.fetch(bbox, 100, 100)
    assert blocked.dead  # later requests fail at once
    mx, my = ae.to_mercator(-73.5, 45.5)
    with pytest.raises(ae.AerialError, match="outside"):
        ae.AerialSource(tmp_path, opener=FakeServer()).fetch((mx, my, mx + 50, my + 50), 50, 50)
    ground = ag.AerialGround(ae.AerialSource(tmp_path, offline=True), PROJ)
    assert np.isnan(ground.sample(np.array([[0.0, 0.0]]))).all()
    assert ground.squares([(0.0, 0.0, 10.0, 16)]) == [None]

    def junk(req, timeout):
        return b'{"error": {"code": 500}}'

    with pytest.raises(ae.AerialError):
        ae.AerialSource(tmp_path / "j", opener=junk, retries=0).fetch(bbox, 100, 100)


def test_summer_colours_green_only_vegetation():
    px = np.array(
        [
            [140, 130, 95, 230],  # dormant grass: brownish, high NIR
            [110, 110, 112, 115],  # asphalt
            [160, 60, 50, 70],  # red roof
            [140, 115, 90, 150],  # bare field (NDVI 0.03)
            [40, 70, 90, 20],  # water
        ],
        np.uint8,
    )
    out = summer = ag.summer_colours(px).astype(int)
    g, r, b = summer[0, 1], summer[0, 0], summer[0, 2]
    assert g > r + 12 and g > b + 40  # green now
    lum = lambda c: 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]  # noqa: E731
    assert abs(lum(out[0]) - lum(px[0].astype(int))) < 8  # luminance kept
    for k in (1, 2, 3, 4):
        assert np.abs(out[k] - px[k, :3].astype(int)).max() <= 3, k  # untouched
    cls = ag.classify(px)
    assert cls[0] == ag.VEG and cls[1] == ag.PAVE and cls[2] == ag.UNCLEAR


class FakeGround:
    """Answers `sample` from a function of XZ; `squares` from the same function."""

    def __init__(self, fn, options=None):
        self.fn = fn
        self.o = options or ag.AerialOptions()

    def sample(self, xz):
        return self.fn(np.asarray(xz, float).reshape(-1, 2)).astype(float)

    def rects(self, jobs):
        out = []
        for r in jobs:
            cu = r.u0 + (np.arange(r.pw) + 0.5) * (r.u1 - r.u0) / r.pw
            cv = r.v0 + (np.arange(r.ph) + 0.5) * (r.v1 - r.v0) / r.ph
            gu, gv = np.meshgrid(cu, cv)
            pts = r.o + gu.reshape(-1, 1) * r.t + gv.reshape(-1, 1) * r.n
            out.append(self.fn(pts).reshape(r.ph, r.pw, 4).astype(np.uint8))
        return out


ASPHALT = np.array([95, 95, 98, 100])
GRASS = np.array([110, 140, 80, 230])


def _road(half_left, half_right=None, offset=0.0, flare=(-1e9, 1e9)):
    """A straight road along +X: asphalt from z = offset - half_left (left of +X is -Z) to
    offset + half_right, grass beyond; outside x in `flare` both halves are `half_right`."""
    hr = half_left if half_right is None else half_right

    def fn(xz):
        z = xz[:, 1] - offset
        inside = (xz[:, 0] >= flare[0]) & (xz[:, 0] <= flare[1])
        hl = np.where(inside, half_left, hr)
        road = (z > -hl) & (z < hr)
        return np.where(road[:, None], ASPHALT, GRASS)

    return fn


def _fix(fn, half=3.5, n=200):
    s = np.arange(float(n))
    xz = np.stack([s, np.zeros(n)], 1)
    left = np.tile([0.0, -1.0], (n, 1))
    fix = ag.EdgeFix()
    hw = np.full(n, half)
    new, shift = ag.fix_route(FakeGround(fn), s, xz, left, hw, hw, np.zeros(n, bool), fix)
    return new, shift, fix


def test_route_edges_from_the_photo_within_bounds():
    new, shift, fix = _fix(_road(5.0))  # the photo: 10 m of asphalt, the map: 7 m
    mid = slice(40, 160)
    assert np.allclose(new[mid], 5.0, atol=0.25) and np.allclose(shift[mid], 0.0, atol=0.05)
    assert fix.route_m > 100.0 and fix.stats()["median_correction_m"] == pytest.approx(1.5, abs=0.3)
    new, _, _ = _fix(_road(9.0))  # far wider than the map: at most 2 m per edge
    assert new.max() <= 3.5 + ag.MAX_EDGE_MOVE_M + 1e-6
    new, shift, fix = _fix(_road(3.6))  # within 0.3 m: unchanged
    assert np.allclose(new, 3.5) and fix.route_m == 0.0
    # The map 0.8 m off the road (OSM traces often are): the centre moves onto the photo's
    # road (right, -), not at a junction; 3 m off: at most 2 m.
    new, shift, fix = _fix(_road(3.5, offset=0.8))
    assert np.allclose(new, 3.5, atol=0.05) and np.allclose(shift[mid], -0.8, atol=0.15)
    assert fix.bias_m == pytest.approx(-0.8, abs=0.15)
    n = 200
    s = np.arange(float(n))
    fixed = np.zeros(n, bool)
    fixed[100] = True
    _, shift_j = ag.fix_route(FakeGround(_road(3.5, offset=0.8)), s, np.stack([s, 0 * s], 1),
                              np.tile([0.0, -1.0], (n, 1)), np.full(n, 3.5), np.full(n, 3.5),
                              np.zeros(n, bool), ag.EdgeFix(), fixed)  # fmt: skip
    assert np.allclose(shift_j[90:111], 0.0) and shift_j[50] < -0.6
    _, shift, _ = _fix(_road(3.5, offset=3.0))
    assert shift.min() >= -ag.MAX_SHIFT_M - 1e-9
    # A left-turn flare: the median side 1.5 m wider for 60 m, the curb side as mapped: the
    # centre moves left there by half of it (the rest of the road shows no offset).
    new, shift, fix = _fix(_road(5.0, 3.5, flare=(70.0, 130.0)))
    flare = slice(90, 110)
    assert np.allclose(new[flare], 4.25, atol=0.3) and np.allclose(shift[flare], 0.75, atol=0.2)
    assert np.allclose(new[:40], 3.5) and np.allclose(shift[:40], 0.0)

    def shade(xz):  # trees over the road: nothing clear, nothing changes
        rng = np.random.default_rng(int(abs(xz[:, 0].sum())) % 1000)
        return rng.integers(10, 60, (len(xz), 4))

    new, shift, fix = _fix(shade)
    assert np.allclose(new, 3.5) and np.allclose(shift, 0.0) and fix.skipped


def test_side_road_width_one_correction_per_piece():
    fix = ag.EdgeFix()
    fn = ag.side_width_fn(FakeGround(_road(4.5)), fix)
    xz = np.stack([np.arange(100.0), np.zeros(100)], 1)
    out = fn(xz, np.full(100, 3.0), 0.5, False)
    assert np.allclose(out, 4.5, atol=0.25) and fix.side_fixed == 1
    out = ag.side_width_fn(FakeGround(_road(3.1)), fix)(xz, np.full(100, 3.0), 0.5, False)
    assert np.allclose(out, 3.0)
    # A stub shorter than two junction mouths is as wide as its rule says.
    assert np.allclose(fn(xz[:26], np.full(26, 3.0), 0.5, False), 3.0)


def test_roof_colour_from_the_photo():
    poly = shapely.box(10.0, 10.0, 22.0, 20.0)

    def fn(xz):
        inside = shapely.contains_xy(poly.buffer(-0.5), xz[:, 0], xz[:, 1])
        return np.where(inside[:, None], [170, 50, 40, 60], [110, 140, 80, 230])

    b = SimpleNamespace(roof_style="shingle_grey", polygon=poly)
    flat = SimpleNamespace(roof_style="flat_membrane", polygon=poly)
    palette = {"shingle_grey": np.array([120, 120, 118]), "metal_red": np.array([150, 50, 45]),
               "shingle_brown": np.array([110, 85, 60])}  # fmt: skip
    stats = ag.roof_styles([b, flat], FakeGround(fn), palette)
    assert b.roof_style == "metal_red" and flat.roof_style == "flat_membrane"
    assert stats == {"sampled": 1, "changed": 1, "no_photo": 0}


def test_flat_roof_colour_without_trees_and_shadow():
    poly = shapely.box(10.0, 10.0, 30.0, 26.0)

    def fn(xz):  # a white roof: a tree over the west third, a tower's shadow over the next
        third = (xz[:, :1] - 10.0) / 20.0
        return np.where(third < 0.3, [60, 90, 50, 200],
                        np.where(third < 0.6, [70, 72, 80, 75], [214, 214, 210, 205]))  # fmt: skip

    part = SimpleNamespace(roof_style="flat_membrane")
    b = SimpleNamespace(roof_style="flat_membrane", polygon=poly, levels=(part,), mesh=1)
    pitched = SimpleNamespace(roof_style="shingle_grey", polygon=poly)
    palette = {"flat_membrane": np.array([120, 120, 120]), "flat_white": np.array([205, 205, 200]),
               "flat_dark": np.array([70, 70, 72]), "shingle_grey": np.array([120, 120, 118]),
               "metal_grey": np.array([170, 172, 172])}  # fmt: skip
    ag.roof_styles([b, pitched], FakeGround(fn), palette)
    assert b.roof_style == part.roof_style == "flat_white"
    assert pitched.roof_style == "metal_grey"  # never a flat roof's membrane


def test_drape_bands_tiles_and_uvs():
    x, z = np.meshgrid(np.arange(-300.0, 301.0, 10.0), np.arange(-300.0, 301.0, 10.0))
    pts = np.stack([x.ravel(), z.ravel()], 1)
    from scipy.spatial import Delaunay

    tris = Delaunay(pts).simplices
    cent = pts[tris].mean(axis=1)
    near = np.abs(cent[:, 1]) < 150.0
    route = np.stack([np.arange(-300.0, 301.0), np.zeros(601)], 1)
    plan = ag.plan_drape(FakeGround(_road(3.5)), pts, tris, near, route, np.full(601, 4.0))
    bands = {t.band for t in plan.tiles}
    assert bands == {"A", "B", "C"}
    covered = np.zeros(len(tris), int)
    for t in plan.tiles:
        covered[t.triangles] += 1
        p3 = np.stack([pts[:, 0], np.zeros(len(pts)), pts[:, 1]], 1)[np.unique(tris[t.triangles])]
        uv = ag.tile_uvs(t, p3)
        assert uv.min() >= 0.0 and uv.max() <= 1.0  # no wrap at tile edges
        r = t.rect
        assert t.rgb.shape == (r.ph, r.pw, 3) and math.log2(r.pw * r.ph).is_integer()
        # the photo lies where its UVs say: a texel's colour matches the photo there
        q = uv[len(uv) // 2]
        xz = r.o + (r.u0 + q[0] * (r.u1 - r.u0)) * r.t + (r.v0 + q[1] * (r.v1 - r.v0)) * r.n
        want = _road(3.5)(xz[None, :])[0, :3]
        col, row = min(int(q[0] * r.pw), r.pw - 1), min(int(q[1] * r.ph), r.ph - 1)
        if abs(abs(xz[1]) - 3.5) > 1.0:  # not on the road's edge
            assert np.abs(t.raw[row, col, :3].astype(int) - want).max() <= 1
        assert (t.mask is not None) == (t.band != "C")
    assert np.all(covered == 1)  # every triangle in exactly one tile
    a = [t for t in plan.tiles if t.band == "A"]
    assert all(t.rect.res < 0.5 for t in a)  # ~0.4 m/px near the road at "normal"
    assert all(abs(t.rect.t[0]) > 0.99 for t in a)  # along the route (+X)
    assert sum(t.rect.pw * t.rect.ph for t in a) < 1.3 * 600 * 2 * 47 / 0.16  # little waste
    assert plan.texture_bytes() > 0


def test_ghost_road_beside_the_built_one_is_erased():
    # The photo's road is 3 m north (-Z) of the built one: its northern strip would show.
    r = ag.Rect(np.array([0.0, -20.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0, 0.0,
                40.0, 40.0, 128, 128)  # fmt: skip
    cu = (np.arange(128) + 0.5) * 40 / 128
    gx, gz = np.meshgrid(cu, cu - 20.0)
    photo = _road(3.5, offset=-3.0)(np.stack([gx.ravel(), gz.ravel()], 1))
    img = photo.reshape(128, 128, 4).astype(np.uint8)
    built = shapely.box(-10.0, -4.5, 50.0, 4.5)  # 7 m + 1 m shoulders, centred on z = 0
    out = ag.erase_ghosts(img, r, built)
    row = int((-6.0 + 20.0) / 40 * 128)  # z = -6: the photo's road, beyond the built edge
    assert np.abs(out[row, 64, :3].astype(int) - ASPHALT[:3]).max() > 20  # erased
    assert np.abs(out[row, 64, :3].astype(int) - GRASS[:3]).max() < 25  # now ground colour
    far = int((-15.0 + 20.0) / 40 * 128)
    assert np.array_equal(out[far], img[far])  # grass far away untouched


def _spots(n: int) -> list[tuple[np.ndarray, float]]:
    return [(np.array([[900.0 * k, 0.0]]), 0.4) for k in range(n)]


def test_photos_come_side_by_side_and_only_once(tmp_path):
    server, busy, most, lock = FakeServer(), [0], [0], threading.Lock()

    def slow(req, timeout):
        with lock:
            busy[0] += 1
            most[0] = max(most[0], busy[0])
        time.sleep(0.05)
        with lock:
            busy[0] -= 1
        return server(req, timeout)

    src = ae.AerialSource(tmp_path, opener=slow)
    ground, ticks = ag.AerialGround(src, PROJ), []
    assert ground.prefetch_within(_spots(6), 30.0, lambda n, of: ticks.append((n, of))) == 0
    calls = server.calls
    assert calls >= 6 and most[0] > 1 and ticks[0] == (0, calls) and len(ticks) == calls
    assert ground.prefetch_within(_spots(6), 30.0) == 0 and server.calls == calls


def test_a_slow_photo_server_is_not_waited_for(tmp_path):
    gate = threading.Event()

    def stuck(req, timeout):
        gate.wait(20)
        raise OSError("gone")

    src = ae.AerialSource(tmp_path, opener=stuck, retries=0)
    ground = ag.AerialGround(src, PROJ)
    t0 = time.monotonic()
    assert ground.prefetch_within(_spots(5), 0.3) >= 5
    src.hold = "slow"  # what the build does then: no more waiting in this step
    assert np.isnan(ground.sample_at(np.array([[0.0, 0.0]]), 0.4)).all()
    assert time.monotonic() - t0 < 5
    gate.set()


def test_a_trickling_answer_ends_at_the_time_limit(monkeypatch):
    class Trickle(io.BytesIO):
        headers = {"Content-Length": "9999"}

        def read1(self, n=-1):
            time.sleep(0.02)
            return b"x"

    monkeypatch.setattr(ae.urllib.request, "urlopen", lambda req, timeout: Trickle())
    with pytest.raises(TimeoutError):
        REAL_OPEN(None, 0.2)


def test_a_cut_off_answer_is_an_error(monkeypatch):
    class Short(io.BytesIO):
        headers = {"Content-Length": "9999"}

    monkeypatch.setattr(ae.urllib.request, "urlopen", lambda req, timeout: Short(b"II*"))
    with pytest.raises(OSError):
        REAL_OPEN(None, 5)


def test_all_photos_of_a_build_share_one_time_limit(tmp_path, monkeypatch):
    server = FakeServer()

    def slow(req, timeout):
        time.sleep(0.2)
        return server(req, timeout)

    monkeypatch.setattr(ag, "PATIENCE_S", 1.3)
    ground = ag.AerialGround(ae.AerialSource(tmp_path, opener=slow), PROJ)
    ground.prefetch(np.concatenate([xz for xz, _ in _spots(3)]), 0.4)
    assert not ground.src.hold and 0 < ground.waited < 1.3
    for k in range(10, 20):  # one by one, as a step without a prefetch does
        ground.sample_at(np.array([[900.0 * k, 0.0]]), 0.4)
    assert ground.src.hold and server.calls < 13
    assert np.isfinite(ground.sample_at(np.array([[0.0, 0.0]]), 0.4)).all()  # the cache goes on


def test_many_points_near_each_other_find_the_same_pixels(tmp_path):
    """They are turned into the photo's coordinates by a polynomial, not one by one."""
    ground = ag.AerialGround(ae.AerialSource(tmp_path, offline=True), PROJ)
    for middle in ((0.0, 0.0), (9000.0, -15000.0)):
        xz = np.random.default_rng(1).uniform(-150, 150, (5000, 2)) + middle
        slow = ae.to_mercator(*PROJ.to_lonlat(xz[:, 0], -xz[:, 1]))
        assert np.abs(np.stack(ground._merc(xz)) - np.stack(slow)).max() < 1e-4
