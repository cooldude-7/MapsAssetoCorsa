"""Recognized places (geo.places, geometry.places and its layouts, photo checks and props):
small fixtures, no network."""

from __future__ import annotations

import gzip
import io
import json
import math
import urllib.parse
from dataclasses import replace

import numpy as np
import pytest
import shapely
from PIL import Image
from scipy.spatial import Delaunay

from driftmaps.ac.model import Texture
from driftmaps.ac.place_textures import ATLAS, GLASS, MESH, place_texture, swatch_uv
from driftmaps.ac.scene import Scene
from driftmaps.geo import places as gp
from driftmaps.geo.aerial import AerialSource
from driftmaps.geo.overpass import _cache_path, query_cache_key
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry import place_layouts as lay
from driftmaps.geometry import place_photo as photo
from driftmaps.geometry import plazas
from driftmaps.geometry.aerial_ground import AerialGround, Rect
from driftmaps.geometry.clearance import DrivableSurface, _Road
from driftmaps.geometry.places import (
    Drape,
    PlaceContext,
    PlaceOptions,
    add_places,
    area_polygons,
    drivable_corridor,
    photo_jobs,
    plan_places,
)
from driftmaps.geometry.terrain import Terrain

LAT0, LON0 = 43.4790, -79.7625
PROJ = LocalProjection(LAT0, LON0)


def _ll(xz: np.ndarray) -> list[dict]:
    """AC XZ points -> Overpass geometry dicts."""
    xz = np.asarray(xz, float)
    lon, lat = PROJ.to_lonlat(xz[:, 0], -xz[:, 1])
    return [{"lat": float(a), "lon": float(o)} for a, o in zip(lat, lon, strict=True)]


def _rect(cx, cz, length, width, ang_deg=0.0) -> np.ndarray:
    a = math.radians(ang_deg)
    u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = np.array([cx, cz])
    pts = [c + su * length / 2 * u + sv * width / 2 * v for su, sv in ((-1, -1), (1, -1), (1, 1),
                                                                       (-1, 1))]  # fmt: skip
    return np.array(pts + pts[:1])


def _way(wid, xz, tags):
    return {"type": "way", "id": wid, "tags": tags, "geometry": _ll(xz)}


def _node(nid, x, z, tags):
    (g,) = _ll(np.array([[x, z]]))
    return {"type": "node", "id": nid, "tags": tags, **g}


def _payload() -> dict:
    """A road along X (z = 0); beside it a soccer pitch, a lot with an aisle, a pond, a
    playground, a bus stop with a shelter; a river and an underground garage to skip."""
    lot = _rect(60, 30, 50, 30)
    hole = _rect(60, 40, 6, 3)[::-1]
    els = [
        _way(1, _rect(-80, 70, 100, 64), {"leisure": "pitch", "sport": "soccer"}),
        _way(2, lot, {"amenity": "parking", "parking": "surface", "surface": "asphalt"}),
        _way(3, np.array([[38, 24], [82, 24]]), {"highway": "service", "service": "parking_aisle"}),
        _way(4, _rect(140, 60, 30, 20), {"natural": "water", "water": "pond"}),
        _way(5, _rect(0, 60, 16, 10), {"leisure": "playground"}),
        _way(6, _rect(0, 160, 200, 20), {"natural": "water", "water": "river"}),
        _way(7, _rect(-150, 30, 30, 30), {"amenity": "parking", "parking": "underground"}),
        _node(10, -20.0, 9.0, {"highway": "bus_stop", "shelter": "yes", "bench": "yes",
                                "public_transport": "platform"}),  # fmt: skip
        {"type": "relation", "id": 20, "tags": {"type": "multipolygon", "amenity": "parking"},
         "members": [{"type": "way", "role": "outer", "geometry": _ll(lot + [0, -200])},
                     {"type": "way", "role": "inner", "geometry": _ll(hole + [0, -200])}]},
    ]  # fmt: skip
    return {"elements": els, "osm3s": {"timestamp_osm_base": "2026-12-01T00:00:00Z"}}


def _terrain(size=260.0, step=4.0, slope=0.02) -> Terrain:
    g = np.arange(-size, size + 0.1, step)
    gx, gz = np.meshgrid(g, g)
    pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
    h = 100.0 + slope * pts[:, 0]
    d = Delaunay(pts)
    tris = d.simplices.copy()
    pos = np.stack([pts[:, 0], h, pts[:, 1]], axis=1)
    n = np.cross(pos[tris[:, 1]] - pos[tris[:, 0]], pos[tris[:, 2]] - pos[tris[:, 0]])
    flip = n[:, 1] < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    # a hole under the road (z within 6 m of 0), like the real terrain
    cz = pts[tris].mean(axis=1)[:, 1]
    kept = np.abs(cz) > 6.0
    normals = np.tile([0.0, 1.0, 0.0], (len(pts), 1))
    full = np.ones(len(d.simplices), bool)
    full[:] = True
    # Delaunay simplices and `tris` share indices; drop the road triangles from both views
    kept_all = np.abs(pts[d.simplices].mean(axis=1)[:, 1]) > 6.0
    return Terrain(pts, h, tris[kept], np.ones(kept.sum(), bool), np.zeros(kept.sum(), bool),
                   normals, np.zeros(len(pts), bool), d, kept_all)  # fmt: skip


def _surface() -> DrivableSurface:
    road = shapely.box(-300, -5, 300, 5)
    xz = np.stack([np.linspace(-300, 300, 61), np.zeros(61)], axis=1)
    return DrivableSurface(road, shapely.box(-300, -3.5, 300, 3.5), [], [_Road(xz, np.zeros(61))])


def _ctx(aerial=None, reachable=frozenset()) -> PlaceContext:
    t = _terrain()
    xz = np.stack([np.linspace(-250, 250, 51), np.zeros(51)], axis=1)

    def ground(p):
        h = t.height_at(p)
        return np.where(np.isfinite(h), h, 100.0)

    return PlaceContext(PROJ, t, ground, xz, shapely.box(-300, -5, 300, 5), _surface(), aerial,
                        reachable=reachable)  # fmt: skip


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------


def test_parse_places_kinds_and_skips():
    p = gp.parse_places(json.dumps(_payload()))
    kinds = sorted(a.kind for a in p.areas)
    assert kinds == ["parking", "parking", "pitch", "playground", "water"]
    assert p.counts["parking"] == 2 and p.counts["bus_stop"] == 1
    assert len(p.aisles) == 1 and p.osm_base.startswith("2026")
    rel = next(a for a in p.areas if a.id == -20)
    assert len(rel.inners) == 1  # the island
    assert gp.area_kind({"natural": "water", "water": "river"}) is None
    assert gp.area_kind({"landuse": "basin"}) == "water"
    assert gp.area_kind({"amenity": "parking", "parking": "multi-storey"}) is None


def test_query_has_every_kind():
    q = gp.build_places_query([(43.0, -79.0), (43.01, -79.0)])
    for frag in ('"leisure"~"^(pitch|track|playground)$"', '"amenity"="parking"',
                 '"service"="parking_aisle"', '"natural"="water"', '"highway"="bus_stop"',
                 '"landuse"="basin"'):  # fmt: skip
        assert frag in q


def test_fetch_offline_fails_soft_then_reads_cache(tmp_path):
    line = np.array([[-79.7625, 43.4790], [-79.7625, 43.4800]])
    with pytest.raises(gp.PlacesUnavailable):
        gp.fetch_places(line, cache_dir=tmp_path, offline=True)
    q = gp.build_places_query(
        gp._simplified_latlon(line, 10.0), gp.AROUND_M + 10.0, gp.STOP_AROUND_M + 10.0
    )
    path = _cache_path(tmp_path, query_cache_key(q))
    path.parent.mkdir(parents=True)
    path.write_bytes(gzip.compress(json.dumps(_payload()).encode()))
    got = gp.fetch_places(line, cache_dir=tmp_path, offline=True)
    assert got.counts["pitch"] == 1


# --------------------------------------------------------------------------------------------
# Layouts
# --------------------------------------------------------------------------------------------


def test_frame_and_soccer_dimensions():
    f = lay.frame_of(shapely.Polygon(_rect(0, 0, 105, 68, 30)[:-1]))
    assert f.L == pytest.approx(105, abs=0.01) and f.W == pytest.approx(68, abs=0.01)
    lines, goals = lay.soccer_lines(f)
    assert len(goals) == 2 and all(w == 7.32 and h == 2.44 for _, w, h in goals)
    loc = f.local(np.asarray(shapely.get_coordinates(lines)))
    # the penalty areas reach 16.5 m in from each goal line
    inner = loc[(np.abs(loc[:, 1]) < 19) & (np.abs(loc[:, 0]) < 52.4)]
    assert np.abs(loc[:, 0]).max() == pytest.approx(52.5, abs=0.05)
    assert np.isclose(np.abs(inner[:, 0]), 52.44 - 16.5, atol=0.15).any()
    # the centre circle: 9.15 m
    r = np.hypot(loc[:, 0], loc[:, 1])
    assert np.isclose(r, 9.15, atol=0.1).any()


def test_youth_field_scales_and_smaller_goals():
    f = lay.frame_of(shapely.Polygon(_rect(0, 0, 60, 40)[:-1]))
    _, goals = lay.soccer_lines(f)
    assert goals[0][1] < 7.32


def test_football_and_courts():
    f = lay.frame_of(shapely.Polygon(_rect(0, 0, 137, 59)[:-1]))
    lines, posts = lay.football_lines(f)
    assert len(posts) == 2 and posts[0][1] == 5.64
    f = lay.frame_of(shapely.Polygon(_rect(0, 0, 36, 34)[:-1]))
    _, nets, courts, n = lay.tennis_lines(f)
    assert n == 2 and len(nets) == 2
    assert courts[0].area == pytest.approx(23.77 * 10.97, rel=1e-6)
    f = lay.frame_of(shapely.Polygon(_rect(0, 0, 30, 16)[:-1]))
    lines, hoops, court = lay.basketball_lines(f)
    assert len(hoops) == 2 and court.area == pytest.approx(28 * 15)
    f = lay.frame_of(shapely.Polygon(_rect(0, 0, 16, 15)[:-1]))
    assert len(lay.basketball_lines(f)[1]) == 1  # a half court


def test_home_plate_and_diamond():
    home = np.array([10.0, 20.0])
    fan = [home] + [home + 90 * np.array([math.cos(a), math.sin(a)])
                    for a in np.radians(np.linspace(0, 90, 10))]  # fmt: skip
    hp = lay.home_plate(shapely.Polygon(fan))
    assert hp is not None
    got, b, reach = hp
    assert np.allclose(got, home)
    assert np.allclose(b, [math.sqrt(0.5), math.sqrt(0.5)], atol=1e-6)
    assert reach == pytest.approx(90, abs=0.1)
    d = lay.Diamond(home, b, 27.43, 18.44)
    assert np.linalg.norm(d.base(1) - home) == pytest.approx(27.43)
    assert np.linalg.norm(d.base(2) - d.base(1)) == pytest.approx(27.43)
    lines, dirt, whites = lay.diamond_parts(d, True, 90)
    assert dirt.contains(shapely.Point(d.at(43)))  # the skinned infield behind second base
    assert not dirt.contains(shapely.Point(d.at(9)))  # the grass infield
    assert lay.home_plate(shapely.Polygon(_rect(0, 0, 60, 40)[:-1])) is None


def test_track_layout_standard_400m():
    f = lay.frame_of(shapely.Polygon(_rect(0, 0, 84.39 + 2 * (36.5 + 8 * 1.22), 2 *
                                           (36.5 + 8 * 1.22))[:-1]))  # fmt: skip
    band, inner, lines, lanes, standard = lay.track_layout(f)
    assert standard and lanes == 8
    # lane 1 measured 0.30 m from the kerb: 400 m
    assert 2 * 84.39 + 2 * math.pi * (36.5 + 0.3) == pytest.approx(400.0, abs=0.2)
    assert inner.exterior.length == pytest.approx(2 * 84.39 + 2 * math.pi * 36.5, rel=0.01)
    assert lay.track_layout(lay.frame_of(shapely.box(0, 0, 40, 38))) is None


def test_parking_stalls_along_aisle():
    lot = shapely.box(0, 0, 60, 24)
    aisle = np.array([[0.0, 12.0], [60.0, 12.0]])
    lines, n = lay.parking_stalls(lot, [aisle])
    per_side = int((60 - 2.0) // lay.STALL_W)
    assert n == 2 * per_side  # both sides of the aisle
    assert lines.bounds[1] >= 12 - lay.AISLE_HALF - lay.STALL_D - 0.1
    narrow = shapely.box(0, 6, 60, 18)  # no room for stalls on either side
    assert lay.parking_stalls(narrow, [aisle])[1] == 0
    # aisles 12 m apart share the one row between them; a doubled aisle adds nothing
    big = shapely.box(0, 0, 60, 40)
    a1, a2 = np.array([[0.0, 14.0], [60.0, 14.0]]), np.array([[0.0, 26.0], [60.0, 26.0]])
    assert lay.parking_stalls(big, [a1, a2])[1] == 3 * per_side
    assert lay.parking_stalls(big, [a1, a1])[1] == 2 * per_side


# --------------------------------------------------------------------------------------------
# Photo
# --------------------------------------------------------------------------------------------


class FakeAerial:
    """A synthetic photo: grass, a turf field with a red band around it, a pond, asphalt."""

    def __init__(self, band=True, pond=True):
        self.band, self.pond = band, pond

    def colour(self, xz):
        p = np.asarray(xz, float).reshape(-1, 2)
        out = np.tile(np.array([100, 105, 80, 190], float), (len(p), 1))  # lawn, NDVI 0.31
        field = shapely.box(-130, 38, -30, 102)
        ring = shapely.box(-136, 32, -24, 108).difference(field)
        if self.band:
            m = shapely.contains_xy(ring, p[:, 0], p[:, 1])
            out[m] = (110, 78, 66, 127)
        m = shapely.contains_xy(field, p[:, 0], p[:, 1])
        out[m] = (73, 82, 70, 91)  # artificial turf
        if self.pond:
            m = shapely.contains_xy(shapely.box(125, 50, 155, 70), p[:, 0], p[:, 1])
            out[m] = (72, 77, 61, 41)
        m = shapely.contains_xy(shapely.box(35, 15, 85, 45), p[:, 0], p[:, 1])
        out[m] = (154, 154, 136, 164)  # asphalt
        return out

    def square(self, x0, z0, size, px):
        c = x0 + (np.arange(px) + 0.5) * size / px
        r = z0 + (np.arange(px) + 0.5) * size / px
        gx, gz = np.meshgrid(c, r)
        return (
            self.colour(np.stack([gx.ravel(), gz.ravel()], 1)).reshape(px, px, 4).astype(np.uint8)
        )

    def sample_at(self, xz, res):
        return self.colour(xz)


def test_photo_classes_and_band_detection():
    pitch = shapely.Polygon(_rect(-80, 70, 100, 64)[:-1])
    fr = photo.fractions(FakeAerial(), pitch)
    assert fr["turf"] > 0.9 and fr["veg"] < 0.05
    b = photo.detect_band(FakeAerial(), pitch)
    assert b is not None and 4.0 <= b.width_m <= 8.0
    assert b.inner.contains(pitch.buffer(-1.0))
    assert photo.detect_band(FakeAerial(band=False), pitch) is None
    assert photo.fractions(FakeAerial(), shapely.box(126, 51, 154, 69))["water"] > 0.9
    assert photo.detect_band(None, pitch) is None


def test_band_mask_polygon():
    m = np.zeros((10, 10), bool)
    m[2:5, 3:8] = True
    g = photo.band_mask_polygon(m, 100.0, 200.0, 0.5)
    assert g.area == pytest.approx(15 * 0.25)
    assert g.bounds == pytest.approx((101.5, 201.0, 104.0, 202.5))


# --------------------------------------------------------------------------------------------
# Planning and the KN5
# --------------------------------------------------------------------------------------------


def test_drape_follows_terrain_and_skips_holes():
    ctx = _ctx()
    d = Drape(ctx.terrain)
    geom = shapely.box(-20, -20, 20, 20)  # crosses the road hole (|z| < 6)
    m = d.mesh(geom, 0.05, lambda xz: np.zeros((len(xz), 2)))
    assert m is not None
    want = 100.0 + 0.02 * m.positions[:, 0] + 0.05
    assert np.allclose(m.positions[:, 1], want, atol=1e-6)
    tri = m.triangles
    p = m.positions
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    assert (n[:, 1] > 0).all()  # all face up
    area = 0.5 * np.linalg.norm(n, axis=1).sum()
    assert 40 * 40 - 40 * 12 - 40 * 8 < area < 40 * 40 - 40 * 4  # the hole stays a hole


def test_plan_places_end_to_end_with_photo():
    places = gp.parse_places(_payload())
    out = plan_places(places, _ctx(FakeAerial()))
    b = out.built
    assert b["pitch:soccer"] == 1 and b["parking"] == 1 and b["water"] == 1
    assert out.skipped["parking:green_in_photo"] == 1  # the island lot is lawn in the photo
    assert b["playground"] == 1 and b["bus_stop"] == 1
    assert b["track:photo"] == 1 and out.detected[0]["kind"] == "running_track"
    assert b["photo:artificial_turf"] >= 1
    assert out.stalls > 10
    assert out.props["goal"] == 2 and out.props["bus_shelter"] == 1
    assert out.props["bus_stop_sign"] == 1 and out.props["swings"] == 1
    names = [m.name for m in out.meshes]
    assert any(n.startswith("places_turf") or n.startswith("places_artturf") for n in names)
    assert any(n.startswith("places_rubber") for n in names)
    assert any(n.startswith("1WALL_places") for n in names)  # the shelter's collision
    assert not any(n.startswith("1ROAD") for n in names)  # no lot joined the walls here
    # props stay off the road
    for m in out.meshes:
        if m.name.startswith(("places_props", "1WALL")):
            z = m.mesh.positions[:, 2]
            assert (np.abs(z) > 5.0).all()


class PlazaPhoto(FakeAerial):
    """Lawn with a paved plaza (the lot and 15 m around it) and one car beside the lot."""

    def colour(self, xz):
        p = np.asarray(xz, float).reshape(-1, 2)
        out = np.tile(np.array([100, 105, 80, 190], float), (len(p), 1))
        x, z = p[:, 0], p[:, 1]
        out[shapely.contains_xy(shapely.box(5, 25, 115, 115), x, z)] = (128, 128, 124, 112)
        out[shapely.contains_xy(shapely.box(9, 60, 10.9, 64.6), x, z)] = (232, 232, 230, 120)
        return out


def test_a_plaza_lot_without_aisles_gets_rows_lights_and_its_ground():
    lot = _way(2, _rect(60, 70, 80, 60), {"amenity": "parking"})
    places = gp.parse_places({"elements": [lot]})
    store = np.array([[0.0, 40.0], [6.0, 40.0], [6.0, 100.0], [0.0, 100.0]])
    out = plan_places(places, replace(_ctx(PlazaPhoto()), buildings=[store]))
    b = out.built
    assert b["parking"] == 1 and b["parking:rows_by_shape"] == 1
    assert out.stalls > 60 and out.props["lot_light"] >= 2
    assert "curb_island" not in out.props  # none in the photo: none made up
    # the pavement between the lot and the store is paved too (the car the photo shows there
    # stands there); around the plaza only a rim is: a street there keeps its photo
    assert b["parking:photo_pavement"] >= 1 and b["parking:cars_in_photo"] == 1
    assert len(out.stall_rects) == len(out.stall_cars) == out.stalls + 1
    assert out.stall_cars[-1] is True and not any(out.stall_cars[:-1])
    car = out.stall_rects[-1].centroid
    assert abs(car.x - 10.0) < 0.6 and abs(car.y - 62.3) < 0.6
    asphalt = [m.mesh for m in out.meshes if m.name.startswith("places_asphalt")]
    x = np.concatenate([m.positions[:, 0] for m in asphalt])
    assert x.min() < 8.0 and x.max() < 104.0  # the mapped lot is 20..100
    assert not any(m.name.startswith("places_grass") for m in out.meshes)
    # without a photo: the rows all the same, their end islands by rule, no ground beyond the lot
    plain = plan_places(places, _ctx())
    assert plain.props["curb_island"] >= 4
    assert any(m.name.startswith("places_grass") for m in plain.meshes)
    assert 60 < plain.stalls < out.stalls and plain.built["parking:photo_pavement"] == 0
    assert plain.stall_cars == [None] * plain.stalls


def test_the_photos_are_downloaded_before_the_planning(tmp_path):
    """Everything `plan_places` looks at is in `photo_jobs`, so nothing is fetched one by one."""
    calls = []

    def server(req, timeout):
        calls.append(req.full_url)
        q = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        w, h = (int(v) for v in q["size"][0].split(","))
        rgbn = np.random.default_rng(len(calls)).integers(40, 160, (h, w, 4), np.uint8)
        buf = io.BytesIO()
        Image.fromarray(rgbn, "RGBA").save(buf, format="TIFF")
        return buf.getvalue()

    aerial = AerialGround(AerialSource(tmp_path, opener=server), PROJ)
    places, ctx = gp.parse_places(_payload()), _ctx(aerial)
    assert aerial.prefetch_within(photo_jobs(places, ctx), 60.0) == 0
    n = len(calls)
    assert n > 0
    plan_places(places, ctx)
    assert len(calls) == n


@pytest.mark.parametrize("size,turn", [(12.0, 0.7), (90.0, -2.1), (400.0, 0.3)])
def test_photo_pixels_lie_where_the_projection_puts_them(size, turn):
    """The grid between a few exact nodes is the projection's own, to a micrometre."""
    ag = AerialGround(None, PROJ)
    t = np.array([np.cos(turn), np.sin(turn)])
    r = Rect(np.array([812.0, -455.0]), t, np.array([-t[1], t[0]]), -size, size, 0.0, size, 40, 30)
    cu = r.u0 + (np.arange(r.pw) + 0.5) * (r.u1 - r.u0) / r.pw
    cv = r.v0 + (np.arange(r.ph) + 0.5) * (r.v1 - r.v0) / r.ph
    u, v = np.meshgrid(cu, cv)
    exact = ag._merc((r.o + u[..., None] * r.t + v[..., None] * r.n).reshape(-1, 2))
    for got, want in zip(ag._merc_grid(r, cu, cv), exact, strict=True):
        assert np.abs(got - want).max() < 1e-6


def test_plan_places_skips_what_the_photo_contradicts():
    places = gp.parse_places(_payload())
    out = plan_places(places, _ctx(FakeAerial(band=False, pond=False)))
    assert out.built["water"] == 0 and out.skipped["water:dry_in_photo"] == 1
    assert out.built["track:photo"] == 0
    off = plan_places(places, _ctx(), PlaceOptions(parking=False, water=False, bus_stops=False))
    assert off.built["parking"] == 0 and off.built["bus_stop"] == 0
    assert off.built["pitch:soccer"] == 1


def test_bus_stop_moves_along_the_road_when_blocked():
    """A stop whose straight-out spot is taken (a building) gets its sign a few metres along."""
    stop = {"elements": [_node(1, 30.0, 0.0, {"highway": "bus_stop"})]}
    places = gp.parse_places(stop)
    ctx = _ctx()
    ctx.buildings = [np.array([[28, -8], [32, -8], [32, -5.3], [28, -5.3], [28, -8.0]])]
    out = plan_places(places, ctx)
    assert out.built["bus_stop"] == 1 and out.props["bus_stop_sign"] == 1
    ctx.buildings = [np.array([[0, -8], [60, -8], [60, -5.3], [0, -5.3], [0, -8.0]])]
    out = plan_places(places, ctx)
    assert out.built["bus_stop"] == 0 and out.skipped["bus_stop:no_room"] == 1


class DirtAerial(FakeAerial):
    """Bare pale ground everywhere: a horse track's band."""

    def colour(self, xz):
        return np.tile(np.array([160, 150, 130, 150], float), (len(np.reshape(xz, (-1, 2))), 1))


def test_non_running_oval_is_a_gravel_band():
    oval = shapely.Point(0, 0).buffer(40.0).union(shapely.box(-120, -40, 0, 40))
    oval = shapely.affinity.translate(oval.union(shapely.Point(-120, 0).buffer(40.0)), 60, 120)
    ring = np.asarray(oval.exterior.coords)
    places = gp.parse_places({"elements": [_way(5, ring, {"leisure": "track", "sport": "multi"})]})
    out = plan_places(places, _ctx(DirtAerial()))
    assert out.built["track:dirt_oval"] == 1 and out.built["track:400m"] == 0
    assert any(m.material == "dirt" for m in out.meshes)
    grass = plan_places(places, _ctx(FakeAerial()))  # lawn: nothing to build
    assert grass.built["track:dirt_oval"] == 0


def test_drivable_corridor_joins_the_plazas_ground():
    places = gp.parse_places(_payload())
    corridor = shapely.box(-300, -12, 300, 12)
    lots = [p for a, p in area_polygons(places, PROJ) if a.kind == "parking"]
    region = shapely.box(-250, -140, 250, 140)
    zone = plazas.drive_zone(lots, [], region, corridor)
    new, ids = drivable_corridor(places, PROJ, corridor, zone)
    assert ids == frozenset({2})  # the lot 3 m off the corridor's edge; not the far ones
    assert new.contains(shapely.Point(60, 30)) and new.contains(shapely.Point(60, 13.5))
    far = plazas.drive_zone(lots, [], region, shapely.box(-300, -8, 300, 8))
    assert far.is_empty and drivable_corridor(places, PROJ, corridor, far)[1] == frozenset()
    out = plan_places(places, _ctx(reachable=ids))
    assert out.drivable_lots == 1
    assert any(m.name.startswith("1ROAD_places") for m in out.meshes)


def test_add_places_to_scene(tmp_path):
    out = plan_places(gp.parse_places(_payload()), _ctx(FakeAerial()))
    scene = Scene("t", lambda name: place_texture(name) if name.startswith("dm_") else
                  Texture(name, b"x"))  # fmt: skip
    added = []

    def add(mesh, name, material, key, **flags):
        added.append((name, material, key, flags))

    add_places(scene, out, ".dds", add)
    assert len(added) == len(out.meshes)
    mats = {m.name: m for m in scene.materials}
    assert mats["dm_pl_mesh"].alpha_tested and mats["dm_pl_glass"].blend_mode == 1
    assert f"{ATLAS}.dds" in scene.textures and f"{MESH}.dds" in scene.textures
    assert f"{GLASS}.dds" in scene.textures
    lods = {name: flags.get("lod_out") for name, _, _, flags in added}
    assert all(v is not None for n, v in lods.items() if not n.startswith("1WALL"))
    total = sum(len(t.data) for n, t in scene.textures.items() if n.startswith("dm_"))
    assert total < 400_000


def test_textures_png_and_swatches():
    for name in ("dm_pl_turf.png", "dm_places.png", "dm_pl_mesh.png", "dm_pl_water.dds"):
        assert len(place_texture(name).data) > 100
    u, v = swatch_uv("white")
    assert 0 < u < 1 and 0 < v < 1


def test_area_polygons_project_and_validate():
    polys = area_polygons(gp.parse_places(_payload()), PROJ)
    pitch = next(p for a, p in polys if a.kind == "pitch")
    assert pitch.area == pytest.approx(100 * 64, rel=1e-3)


def test_a_great_lake_is_only_built_near_the_road():
    """A lakeshore road in Oakville: the app wanted 34,422 photos of Lake Ontario."""
    lon, lat = PROJ.to_lonlat(np.array([-150e3, 150e3]), np.array([-100.0, -100e3]))
    ring = np.array([[lon[i], lat[j]] for i, j in ((0, 0), (1, 0), (1, 1), (0, 1), (0, 0))])
    places, ctx = gp.parse_places(_payload()), _ctx(None)
    before = plan_places(places, ctx)
    small = photo_jobs(places, ctx)
    water = next(a for a in places.areas if a.kind != "pitch")
    lake = replace(water, id=999, kind="water", tags={"natural": "water"}, outer=ring, inners=())
    places = replace(places, areas=[*places.areas, lake])
    assert sum(len(xz) for xz, _ in photo_jobs(places, ctx)) < sum(len(q) for q, _ in small) + 2000
    got = plan_places(places, ctx)
    assert got.built["water"] == before.built["water"] + 1
    reach = max(float(np.abs(m.mesh.positions[:, [0, 2]]).max()) for m in got.meshes)
    assert reach < np.abs(ctx.route_xz).max() + 1600.0
