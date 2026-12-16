"""Lidar point-cloud detail (geo.lidar, geometry.lidar_detail) on tiny synthetic clouds."""

from __future__ import annotations

import json
import urllib.request
import warnings

import numpy as np
import pytest
import shapely

from driftmaps.geo import lidar as gl
from driftmaps.geo.buildings import Footprint
from driftmaps.geo.lidar import LidarError, LidarPoints, LidarReader, LidarTile
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry import lidar_detail as ld
from driftmaps.geometry.buildings import ROOF_FLAT, ROOF_GABLED, ROOF_HIPPED, place_buildings
from driftmaps.geometry.lidar_detail import (
    LIDAR_HEIGHT_SOURCE,
    LidarOptions,
    LidarScene,
    open_lidar,
    roof_fit_fn,
)
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.vegetation import VegetationOptions, place_trees

PROJ = LocalProjection(43.45, -79.80)
RNG = np.random.default_rng(7)
TILE = LidarTile(
    "ON_TEST2023_20230511_NAD83CSRS_UTMZ17_1km_E6000_N48140_CLASS",
    "https://example.invalid/t.copc.laz",
    "GTA 2023",
    "20230511",
    17,
    6000,
    48140,
)


def _road(length: float = 400.0) -> RoadModel:
    x = np.arange(-length / 2, length / 2 + 1e-9, 2.0)
    centre = np.stack([x, np.zeros_like(x), np.zeros_like(x)], 1)
    return RoadModel(x - x[0], centre, 3.0, 1.0, True, False)


def _scatter(x0, z0, x1, z1, density=4.0):
    n = int((x1 - x0) * (z1 - z0) * density)
    return np.stack([RNG.uniform(x0, x1, n), RNG.uniform(z0, z1, n)], 1)


def _cloud(parts, classes=frozenset({1, 2, 6})) -> LidarPoints:
    xz = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts]).astype(np.float32)
    cls = np.concatenate([np.full(len(p[1]), p[2], np.uint8) for p in parts])
    return LidarPoints(xz, y, cls, np.zeros(len(y), np.int16), [TILE], [frozenset(classes)])


GROUND_Y = 180.0


def _ground(x0=-60.0, z0=-60.0, x1=60.0, z1=60.0, hole=None):
    xz = _scatter(x0, z0, x1, z1, 2.0)
    if hole is not None:
        xz = xz[~shapely.contains_xy(hole, xz[:, 0], xz[:, 1])]
    return xz, GROUND_Y + 0.02 * RNG.standard_normal(len(xz)), 2


def _frame(poly):
    from driftmaps.geometry.buildings import _min_rect

    return _min_rect(poly)


def _house(poly, shape, eave, rise, across=False, noise=0.05):
    """Roof points (class 6) of a gable / hip / flat roof over a rectangular `poly`."""
    centre, la, sa, hl, hw = _frame(poly)
    xz = _scatter(*poly.bounds, 4.0)
    xz = xz[shapely.contains_xy(poly, xz[:, 0], xz[:, 1])]
    u, v = (xz - centre) @ la, (xz - centre) @ sa
    if shape == ROOF_FLAT:
        h = np.full(len(xz), eave)
    elif shape == ROOF_GABLED and not across:
        h = eave + rise * (1 - np.abs(v) / hw)
    elif shape == ROOF_GABLED:
        h = eave + rise * (1 - np.abs(u) / hl)
    else:
        k = rise / hw
        h = eave + k * np.minimum(hw - np.abs(v), hl - np.abs(u))
    return xz, GROUND_Y + h + noise * RNG.standard_normal(len(xz)), 6


def _fit(points, poly, o=None):
    scene = LidarScene.from_points(_cloud([_ground(hole=poly.buffer(0.5)), points]))
    stats: dict = {}
    return roof_fit_fn(scene, o, stats)(None, poly, _frame(poly)), stats


# -- tile index ---------------------------------------------------------------------------------


def _row(name, project, host="canelevation-lidar-point-clouds.s3.ca-central-1.amazonaws.com"):
    url = f"https://{host}/pointclouds_nuagespoints/x/{name}.copc.laz"
    return {
        "attributes": {
            "FederalTileName": name,
            "Project": project,
            "Download": f'<a href="{url}" target="_blank">Click here</a>',
        }
    }


def test_index_keeps_the_newest_survey_of_each_cell():
    data = {"features": [
        _row("ON_Halton_20180424_NAD83CSRS_UTMZ17_1km_E6000_N48140_CQL1_CLASS", "GTA 2014-18"),
        _row("ON_TRCA2023_20230511_NAD83CSRS_UTMZ17_1km_E6000_N48140_CLASS", "GTA 2023"),
        _row("ON_Halton_20180424_NAD83CSRS_UTMZ17_1km_E5990_N48140_CQL1_CLASS", "GTA 2014-18"),
        _row("ON_TRCA2023_20230511_NAD83CSRS_UTMZ17_1km_E5980_N48140_CLASS", "x", "evil.example"),
        {"attributes": {"FederalTileName": "junk"}},
    ]}  # fmt: skip
    tiles = gl.choose_tiles(gl.parse_index(data))
    assert [(t.e100, t.year) for t in tiles] == [(5990, 2018), (6000, 2023)]
    assert all(t.url.endswith(".copc.laz") and t.zone == 17 for t in tiles)


def test_ranges_are_cached_and_fail_soft(tmp_path):
    blob = bytes(range(256)) * 4096  # 1 MiB "file"
    calls = []

    def opener(req: urllib.request.Request, timeout: float) -> bytes:
        a, b = req.get_header("Range").split("=")[1].split("-")
        calls.append((int(a), int(b)))
        return blob[int(a) : int(b) + 1]

    rd = LidarReader(PROJ, tmp_path, opener=opener)
    assert rd.range("https://h/t", 1000, 5000, tmp_path / "c", "r1") == blob[1000:6000]
    again = LidarReader(PROJ, tmp_path, opener=opener)
    assert again.range("https://h/t", 1000, 5000, tmp_path / "c", "r1") == blob[1000:6000]
    assert len(calls) == 1 and again.cached == 1 and rd.bytes == 5000
    off = LidarReader(PROJ, tmp_path, offline=True)
    with pytest.raises(LidarError):
        off.range("https://h/t", 0, 10, tmp_path / "c", "other")
    whole = LidarReader(PROJ, tmp_path, opener=lambda req, t: blob, retries=0)
    with pytest.raises(LidarError, match="range"):  # a server ignoring Range: never cached
        whole.range("https://h/t", 0, 10, tmp_path / "c", "r2")
    assert not (tmp_path / "c" / "r2.bin").exists()


def test_index_query_is_cached(tmp_path):
    answer = json.dumps(
        {
            "features": [
                _row("ON_TRCA2023_20230511_NAD83CSRS_UTMZ17_1km_E6000_N48140_CLASS", "GTA 2023")
            ]
        }
    )
    n = []

    def opener(req, timeout):
        n.append(req.full_url)
        return answer.encode()

    for _ in range(2):
        tiles = LidarReader(PROJ, tmp_path, opener=opener).tiles((-79.8, 43.4, -79.7, 43.5))
        assert len(tiles) == 1
    assert len(n) == 1 and "returnGeometry=false" in n[0]


# -- roofs --------------------------------------------------------------------------------------

HOUSE = shapely.Polygon([(10, 20), (23, 20), (23, 29.5), (10, 29.5)])  # 13 x 9.5 m


@pytest.mark.parametrize(
    ("shape", "across", "eave", "rise"),
    [(ROOF_FLAT, False, 7.5, 0.0), (ROOF_GABLED, False, 5.4, 2.6), (ROOF_GABLED, True, 5.0, 3.2),
     (ROOF_HIPPED, False, 5.8, 2.2)],
)  # fmt: skip
def test_roofs_are_measured(shape, across, eave, rise):
    fit, _ = _fit(_house(HOUSE, shape, eave, rise, across), HOUSE)
    assert fit is not None and fit.shape == shape and fit.across == across
    assert abs(fit.eave_h - eave) < 0.25 and abs(fit.rise - rise) < 0.3


def test_roof_fit_falls_back_when_unclear():
    xz, y, c = _house(HOUSE, ROOF_FLAT, 6.0, 0.0)
    noisy = (xz, GROUND_Y + RNG.uniform(2.0, 12.0, len(xz)), c)  # a tree over the roof
    fit, st = _fit(noisy, HOUSE)
    assert fit is None and st.get("unclear") == 1
    few = (xz[:5], y[:5], c)
    fit, st = _fit(few, HOUSE)
    assert fit is None and st.get("few_points") == 1


def test_unclassified_survey_roofs_come_from_class_1_and_give_no_trees():
    xz, y, _ = _house(HOUSE, ROOF_GABLED, 5.4, 2.6)
    pts = _cloud([_ground(hole=HOUSE.buffer(0.5)), (xz, y, 1)], classes={1, 2})
    scene = LidarScene.from_points(pts)
    assert len(scene.v_id) == 0 and len(scene.cov_id) == 0  # roofs hide in class 1: HRDEM
    fit = roof_fit_fn(scene)(None, HOUSE, _frame(HOUSE))
    assert fit is not None and fit.shape == ROOF_GABLED and abs(fit.eave_h - 5.4) < 0.3


def test_place_buildings_takes_the_measured_roof():
    poly = shapely.Polygon([(20, 30), (33, 30), (33, 39.5), (20, 39.5)])
    ring = np.asarray(poly.exterior.coords)
    lon, lat = PROJ.to_lonlat(ring[:, 0], -ring[:, 1])
    fp = Footprint("osm:w1", "osm", np.stack([lon, lat], 1), {"building": "house"}, None)
    scene = LidarScene.from_points(
        _cloud([_ground(hole=poly.buffer(0.5)), _house(poly, ROOF_GABLED, 5.0, 3.2, across=True)])
    )
    flat = lambda xz: np.full(len(xz), 0.0)  # noqa: E731
    plain = place_buildings([fp], PROJ, _road(), flat)
    got = place_buildings([fp], PROJ, _road(), flat, roof_fit=roof_fit_fn(scene))
    assert len(plain) == len(got) == 1
    b = got[0]
    assert b.height_source == LIDAR_HEIGHT_SOURCE and b.roof.shape == ROOF_GABLED
    assert abs(b.eave_h - 5.0) < 0.3 and abs(b.roof.rise - 3.2) < 0.3
    # The ridge runs across the footprint: north-south here, its long axis is east-west.
    assert abs(b.roof.long_axis[1]) > 0.99 and b.roof.half_length < b.roof.half_width
    assert b.mesh is not None and len(b.mesh.positions) > 0


# -- trees --------------------------------------------------------------------------------------

TREE = (40.0, 30.0, 12.0, 4.0)  # x, z, height, crown radius


def _tree(x, z, h, r):
    xz = _scatter(x - r, z - r, x + r, z + r, 6.0)
    d2 = ((xz - [x, z]) ** 2).sum(1) / r**2
    xz = xz[d2 < 1]
    return xz, GROUND_Y + h * (1 - ((xz - [x, z]) ** 2).sum(1) / r**2) ** 0.5, 1


def test_vegetation_chm_skips_roofs_and_measures_crowns():
    scene = LidarScene.from_points(
        _cloud([_ground(), _tree(*TREE), _house(HOUSE, ROOF_FLAT, 8.0, 0.0)])
    )
    chm = scene.chm(np.array([[40.5, 30.5], [17.5, 24.5], [-40.5, -40.5], [500.0, 500.0]]))
    assert 10.5 < chm[0] < 12.5  # the tree top
    assert chm[1] == 0.0 and chm[2] == 0.0  # the roof and the lawn: no vegetation
    assert np.isnan(chm[3])  # outside the survey: the HRDEM canopy decides
    r = scene.crowns(np.array([[40.0, 30.0], [500.0, 500.0]]), np.array([12.0, 12.0]))
    assert 2.5 <= r[0] <= 4.5 and np.isnan(r[1])
    fallback = lambda xz: np.full(len(xz), 7.0)  # noqa: E731
    both = ld.canopy_fn(scene, fallback)(np.array([[17.5, 24.5], [500.0, 500.0]]))
    assert both[0] == 0.0 and both[1] == 7.0


def test_a_lone_pole_does_not_grow_into_a_crown():
    pole = (np.array([[60.2, 10.3], [60.7, 10.6]]), np.full(2, GROUND_Y + 10.0), 1)
    scene = LidarScene.from_points(_cloud([_ground(), pole]))
    around = scene.chm(np.array([[59.5, 10.5], [61.5, 10.5], [60.5, 9.5], [60.5, 11.5]]))
    assert np.all(around < 1.0)


def test_place_trees_uses_measured_crowns():
    scene = LidarScene.from_points(_cloud([_ground(), _tree(*TREE)]))
    o = VegetationOptions(near_m=60.0, far_m=60.0)
    trees = place_trees(_road(), ld.canopy_fn(scene, None), options=o, crowns=scene.crowns)
    d = np.hypot(trees.xz[:, 0] - TREE[0], trees.xz[:, 1] - TREE[1])
    k = int(np.argmin(d))
    assert d[k] < 1.5 and abs(trees.height[k] - TREE[2]) < 1.5
    assert 2.5 <= trees.radius[k] <= 4.5
    # One crown (and the gap fill inside it), not a forest of trees on the lawn.
    assert np.all(d < TREE[3] + 1.0)


# -- ground -------------------------------------------------------------------------------------


def test_ground_follows_the_lidar_near_the_road_only():
    # A ditch 1 m deep from 6 to 9 m off the road edge; the DEM is flat and 2.0 m off in datum.
    xz = _scatter(-60, 2, 60, 80, 3.0)
    off = xz[:, 1] - 4.0
    y = GROUND_Y - np.where((off > 6) & (off < 9), 1.0, 0.0)
    scene = LidarScene.from_points(_cloud([(xz, y, 2)]))
    dem = lambda q, far: np.full(len(q), GROUND_Y - 2.0)  # noqa: E731
    stats: dict = {}
    fn = ld.ground_fn(scene, dem, lambda q: np.abs(q[:, 1]) - 4.0, LidarOptions(), stats)
    lattice = np.stack(np.meshgrid(np.arange(-50, 50, 2.0), np.arange(5, 60, 2.0)), -1)
    fn(lattice.reshape(-1, 2), False)  # the terrain's first call sets the datum offset
    q = np.array([[0.0, 4.0 + 7.5], [0.0, 4.0 + 2.0], [0.0, 4.0 + 60.0], [0.0, -20.0]])
    z = fn(q, False)
    assert abs(z[0] - (GROUND_Y - 3.0)) < 0.2  # in the ditch, in the DEM's datum
    assert abs(z[1] - (GROUND_Y - 2.0)) < 0.2
    assert z[2] == GROUND_Y - 2.0 and z[3] == GROUND_Y - 2.0  # beyond the band, no data
    assert np.all(fn(q, True) == GROUND_Y - 2.0)  # far terrain untouched
    assert stats["datum_offset_m"] == pytest.approx(-2.0, abs=0.1)


# -- fail soft ----------------------------------------------------------------------------------


class _Broken:
    requests = cached = bytes = 0

    def __init__(self, exc):
        self.exc = exc

    def iter_tiles(self, areas):
        raise self.exc
        yield  # pragma: no cover


def test_open_lidar_fails_soft():
    road = _road()
    assert open_lidar(road, PROJ, None, LidarOptions(on=False)) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert open_lidar(road, PROJ, None, reader=_Broken(gl.LidarNoCoverage("none"))) is None
        assert open_lidar(road, PROJ, None) is None  # tests: the network is blocked, quietly
    with pytest.warns(UserWarning, match="lidar point clouds unavailable"):
        assert open_lidar(road, PROJ, None, reader=_Broken(LidarError("down"))) is None


@pytest.mark.network
def test_live_tile_window(tmp_path):
    proj = LocalProjection(43.479, -79.762)
    line = shapely.LineString([(-30.0, 0.0), (30.0, 0.0)])
    pts = LidarReader(proj, tmp_path).points([(line.buffer(30.0), 1)])
    assert len(pts) > 1000 and {2}.issubset(set(np.unique(pts.cls).tolist()))


def test_a_long_row_is_never_one_roof_across():
    row = shapely.Polygon([(0, 40), (32, 40), (32, 48), (0, 48)])  # 32 x 8 m townhouse row
    fit, _ = _fit(_house(row, ROOF_GABLED, 5.5, 2.5, across=True), row)
    assert fit is None or not fit.across
