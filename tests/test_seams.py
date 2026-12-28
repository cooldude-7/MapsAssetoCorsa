"""Seams between the ground's meshes (geometry.seams) and the gaps they used to leave."""

from __future__ import annotations

import numpy as np
import pytest
import shapely

from driftmaps.geometry import divided
from driftmaps.geometry.lanes import paint_lines, road_lanes, way_lanes
from driftmaps.geometry.network import triangulate
from driftmaps.geometry.primitives import MeshData
from driftmaps.geometry.seams import drape_paint, step_faces, terrain_patches
from driftmaps.geometry.streetscape import urban_bands


def _sheet(x0, x1, z0, z1, y) -> MeshData:
    p = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], float)
    up = np.tile([0.0, 1.0, 0.0], (4, 1))
    return MeshData(p, up, p[:, [0, 2]], np.tile([1.0, 0.0, 0.0], (4, 1)), [0, 2, 1, 0, 3, 2])


def test_a_step_between_two_surfaces_gets_a_face_seen_from_the_low_side():
    curb, gravel = _sheet(0, 5, 0, 5, 0.15), _sheet(5, 10, 0, 5, 0.0)
    faces = step_faces({"step_concrete": [curb], "step_grass": [gravel]})
    assert set(faces) == {"step_concrete"}  # from the higher one only, on the shared edge only
    m = faces["step_concrete"]
    assert np.allclose(m.positions[:, 0], 5.0)
    assert m.positions[:, 1].max() == pytest.approx(0.15) and m.positions[:, 1].min() < 0.0
    p = m.positions[m.triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert (n[:, 0] > 0).all()  # faces +x: the gravel's side


def test_no_faces_where_surfaces_meet_or_lie_on_the_ground():
    flat = {"step_concrete": [_sheet(0, 5, 0, 5, 0.0)], "step_grass": [_sheet(5, 10, 0, 5, 0.0)]}
    assert step_faces(flat) == {}
    ground = _sheet(-20, 20, -20, 20, 0.0)
    drive = {"step_concrete": [_sheet(0, 5, 0, 5, 0.04)]}  # a driveway laid on the terrain
    assert step_faces(drive, [ground.positions[ground.triangles]]) == {}


def test_terrain_patches_fill_what_is_left_of_the_triangles_on_the_road():
    hole = shapely.Point(0, 0).buffer(3.0).union(shapely.box(0, -1, 10, 1))
    pts = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], float)
    old = np.array([[0, 1, 2], [0, 2, 3]])
    new, y, tris = terrain_patches(hole, pts, np.full(4, 2.0), old, np.zeros(4, bool))
    p = np.concatenate([pts, new])
    polys = shapely.polygons(p[tris])
    want = shapely.box(-10, -10, 10, 10).difference(hole)
    assert shapely.area(shapely.union_all(polys)) == pytest.approx(want.area, rel=1e-6)
    assert shapely.area(polys).sum() == pytest.approx(want.area, rel=1e-6)  # nothing twice
    assert np.allclose(y, 2.0)


def test_the_gutter_touches_the_asphalt():
    base = shapely.Point(0, 0).buffer(12.0).union(shapely.box(0, -4, 60, 4))
    bands = urban_bands(base, base)
    whole = shapely.union_all([base, *bands.values()])
    assert sum(len(g.interiors) for g in shapely.get_parts(whole)) == 0
    outline = shapely.Polygon(shapely.get_parts(whole)[0].exterior)
    assert outline.difference(whole).area < 1e-6


def test_lane_lines_stop_where_a_lane_begins():
    n = 101
    s = np.arange(n, dtype=float)
    two, three = (way_lanes({"lanes": k, "oneway": "yes", "highway": "secondary"}) for k in "23")
    hw = np.where(s < 50, 3.6, 5.4)
    lanes = road_lanes(hw, [two] * 50 + [three] * 51)
    lines = paint_lines(
        s, lanes, urban=np.ones(n, bool), highway=["secondary"] * n,
        centre_ok=np.zeros(n, bool), edge_ok=np.zeros(n, bool), oneway=np.ones(n, int),
    )  # fmt: skip
    for ln in lines:
        assert np.abs(np.diff(ln.offset))[ln.keep].max() < 0.3


def test_overlapping_carriageways_make_room_for_a_median():
    x = np.arange(0.0, 200.0, 1.0)
    a = np.stack([x, np.zeros_like(x)], axis=1)
    b = np.stack([x[::-1], np.full_like(x, -13.0)], axis=1)
    tags = {"name": "Dual Road", "lanes": "4"}
    ways = [(tags, a, 1, 7.2), (tags, b, 1, 7.2)]
    room = divided.MedianRoom(ways)
    ha, hb = room.fit(a, np.full(len(a), 7.2)), room.fit(b, np.full(len(b), 7.2))
    assert ha.min() >= 6.0 and 13.0 - ha[100] - hb[100] == pytest.approx(1.0, abs=0.05)
    cws = [divided.carriageway(a, ha, 1, tags), divided.carriageway(b, hb, 1, tags)]
    assert sum(p.area for p in divided.median_polygons(cws)) > 150.0
    # Too close for any lanes: left as it is.
    near = divided.MedianRoom([(tags, a, 1, 7.2), (tags, b + [0.0, 6.0], 1, 7.2)])
    assert np.allclose(near.fit(a, np.full(len(a), 7.2)), 7.2)


def test_paint_follows_asphalt_that_is_not_flat():
    # A ridge across the road: 0.1 m high at x = 0, down to 0 at x = +-2 m.
    ridge = [_sheet(-2, 0, 0, 5, 0.0), _sheet(0, 2, 0, 5, 0.0)]
    for m in ridge:
        m.positions[np.abs(m.positions[:, 0]) < 1e-9, 1] = 0.1
    road = np.concatenate([m.positions[m.triangles] for m in ridge])
    bar = _sheet(-1.5, 3.0, 1, 2, 0.045)  # flat, through the ridge; half a metre on other ground
    out = drape_paint(bar, road, 0.02)
    p = out.positions
    want = np.where(np.abs(p[:, 0]) <= 2.0, 0.12 - 0.05 * np.abs(p[:, 0]), 0.045)
    inner = np.abs(np.abs(p[:, 0]) - 2.0) > 1e-3
    assert np.allclose(p[inner, 1], want[inner], atol=1e-6)
    t = p[out.triangles]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert (n[:, 1] > 0).all() and n[:, 1].sum() / 2 == pytest.approx(4.5, rel=1e-3)
    assert np.allclose(out.uvs, p[:, [0, 2]], atol=1e-6)  # the texture has not moved
    flat = drape_paint(_sheet(3, 4, 0, 1, 0.02), road, 0.02)
    assert len(flat.triangles) == 2


def test_a_pinched_polygon_is_meshed_whole():
    """A corner's fill with a hair-thin spike along the road's edge: GEOS drops almost all of
    it when its edges get new vertices, and the corner was a hole in the road."""
    corner = [(-150.3, 68.2), (-134.06052170658378, 71.1205041957962),
              (-158.17368644529273, 66.78399796567457), (-157.26726635971363, 73.04326330822546),
              (-151.53900178003477, 75.08947563963113)]  # fmt: skip
    poly = shapely.Polygon(corner)
    assert poly.is_valid
    verts, tri = triangulate(poly)
    got = float(shapely.area(shapely.polygons(verts[tri])).sum())
    assert got == pytest.approx(45.0, rel=1e-3)
