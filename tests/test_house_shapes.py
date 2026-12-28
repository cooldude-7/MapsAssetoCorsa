"""Houses with garages, gables and units, and the levels of large buildings (synthetic)."""

import numpy as np
import pytest
import shapely

from driftmaps.ac.building_textures import (
    ATLAS_SIZE,
    HOUSE_TRIM,
    HOUSE_WINDOWS,
    band_v,
    building_atlas,
    house_garage_uv,
    house_trim_uv,
    house_window_uv,
)
from driftmaps.geometry.buildings import ROOF_FLAT, Building, Roof, extrude_building
from driftmaps.geometry.house_shapes import (
    house_heights,
    house_storeys,
    plan_shape,
    row_front,
    row_units,
    shape_doors,
    shape_mesh,
)
from driftmaps.geometry.roof_levels import split_levels

G = 100.0


def building(ring, front, shape="gabled", eave=6.0, rise=3.0, **kw) -> Building:
    """A house whose street lies on the +z side; `front`: index of its front edge."""
    ring = np.asarray(ring, float)
    poly = shapely.orient_polygons(shapely.Polygon(ring), exterior_cw=True)
    x0, z0, x1, z1 = poly.bounds
    w, d = (x1 - x0) / 2, (z1 - z0) / 2
    long, short = (np.array([1.0, 0]), np.array([0.0, 1])) if w >= d else (
        np.array([0.0, 1]), np.array([1.0, 0]))  # fmt: skip
    roof = Roof(shape, np.array([(x0 + x1) / 2, (z0 + z1) / 2]), long, short, max(w, d),
                min(w, d), 0.0 if shape == "flat" else rise)  # fmt: skip
    b = Building(
        id=kw.pop("id", "way/1"), source="osm", kind="house",
        category=kw.pop("category", "house"), ring=np.asarray(poly.exterior.coords)[:-1],
        roof=roof, ground_y=G, base_y=G - 0.5, eave_h=eave, height_source="tag",
        wall_style="brick_tan", roof_style="shingle_grey", u_offset=7.0,
        road_distance_m=kw.pop("road", 15.0), collide=True, town=kw.pop("town", True), **kw,
    )  # fmt: skip
    r, q = b.ring, np.roll(b.ring, -1, axis=0)
    best = max(range(len(r)), key=lambda i: (0.5 * (r[i] + q[i]) @ [0, 1] if abs(
        r[i][1] - q[i][1]) < 1e-6 else -99, abs(r[i][0] - q[i][0])))  # fmt: skip
    b.front_edge = best if front is None else front
    return b


def box(w, d, x=0.0, z=0.0):
    return [(x, z), (x + w, z), (x + w, z + d), (x, z + d)]


def test_the_shared_storey_rules():
    assert [house_storeys(e, 0.45) for e in (3.0, 5.5, 6.2, 7.6, 9.2)] == [1, 2, 2, 2, 3]
    b = building(box(12, 14), None, eave=4.2, rise=4.6)
    eave, rise = house_heights(b)  # a two-storey ridge over a low fitted eave
    assert eave == pytest.approx(5.5) and eave + rise == pytest.approx(8.8)
    b.town = False
    assert house_heights(b) == (4.2, 4.6)


def test_units_of_a_row():
    assert len(row_units(34.0)) == 6  # five units
    steps = [8.5, 17.0, 25.5]
    walls = row_units(34.0, steps)
    assert np.allclose(walls, [0, 8.5, 17, 25.5, 34])


def test_a_row_has_a_garage_a_door_and_a_gable_per_unit():
    b = building(box(34, 13), None, category="townhouse")
    s = plan_shape(b)
    assert s is not None and s.units == 5 and s.along
    kinds = [q.kind[0] for q in s.quads]
    assert kinds.count("g") in (0, 5) and kinds.count("d") == 5
    assert len(s.blocks) >= 5 and len(s.rear) == 5
    assert s.front < 13 - 6.5  # set back behind the blocks, which reach the outline
    assert max(bl.d for bl in s.blocks) == pytest.approx(6.5)
    doors = shape_doors(b, s)
    assert len(doors) == len([k for k in kinds if k != "w"])
    for d in doors:  # on the street side, inside the outline
        assert d.a[1] > 11 and 0 <= min(d.a[0], d.b[0]) and max(d.a[0], d.b[0]) <= 34


def outside(b, s, xz):
    """How far each point is from the outline, and how far it may be: eaves, or a porch."""
    return shapely.distance(shapely.points(xz), b.polygon), 2.1 if s.porches else 0.6


@pytest.mark.parametrize("road", [15.0, 110.0, 300.0])
@pytest.mark.parametrize("ring", [
    box(11, 13), box(34, 13), box(9, 17),
    [(0, 0), (12, 0), (12, 16), (6, 16), (6, 11), (0, 11)],  # a wing in front
    [(0, 0), (4, 0), (4, -3), (12, -3), (12, 12), (0, 12)],  # and one behind
])  # fmt: skip
@pytest.mark.parametrize("roof", ["gabled", "hipped"])
def test_meshes_are_sound(ring, road, roof):
    b = building(ring, None, roof, road=road)
    b.shape = s = plan_shape(b)
    assert s is not None
    m = extrude_building(b)
    p, t = m.positions, m.triangles
    assert np.isfinite(p).all() and np.isfinite(m.tangents).all()
    out, most = outside(b, s, p[:, [0, 2]])
    assert out.max() <= most + 1e-6
    assert p[:, 1].max() == pytest.approx(G + s.eave + s.rise, abs=0.02)
    # Faces are wound to be seen from the side their normals point to.
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    area = np.linalg.norm(n, axis=1)
    assert (np.einsum("ij,ij->i", n, m.normals[t[:, 0]])[area > 1e-6] > 0).all()
    assert m.uvs[:, 0].max() < 3 and 0 <= m.uvs[:, 1].min() and m.uvs[:, 1].max() <= 1
    assert m.vertex_count < 750
    # Looking in from every side, the walls hide the inside: rays at half height hit a face.
    y = G + 1.2
    tri = p[t]
    side = np.abs(n[:, 1]) < 1e-6 * np.maximum(area, 1e-9)
    c = np.array(b.polygon.representative_point().coords[0])
    for a in np.linspace(0, 2 * np.pi, 48, endpoint=False) + 0.03:
        d = np.array([np.cos(a), np.sin(a)])
        assert _hits(tri[side], n[side], c, d, y), a


def test_roof_overhangs_have_an_underside():
    """Seen from the street, a trim board with nothing behind it hangs loose in the air."""
    b = building(box(20, 12), 0)
    b.shape = s = plan_shape(b)
    assert s.level == 0
    m = shape_mesh(b, s, 1024)
    down = m.normals[:, 1] < -0.5
    assert down.sum() >= 4 * 2
    far = shapely.distance(b.polygon, shapely.points(m.positions[down][:, [0, 2]]))
    assert 0.2 < far.max() < 0.6


def _hits(tri, n, c, d, y) -> bool:
    """Whether a level ray from `c` along `d` leaves through a wall facing outwards."""
    o, v = np.array([c[0], y, c[1]]), np.array([d[0], 0.0, d[1]])
    for (a, b, e), m in zip(tri, n, strict=True):
        den = m @ v
        if den <= 1e-9:
            continue
        k = (a - o) @ m / den
        q = o + k * v
        if k < 0:
            continue
        s = [np.cross(j - i, q - i) @ m for i, j in ((a, b), (b, e), (e, a))]
        if min(s) >= -1e-9:
            return True
    return False


def test_lidar_decides_low_garages_and_hips():
    ring = [(0, 0), (12, 0), (12, 16), (6, 16), (6, 11), (0, 11)]
    b = building(ring, None, "gabled")

    def heights(area):
        x, z = np.asarray(area.centroid.coords[0])
        if z > 11.5:
            return np.full(40, 3.6)  # the wing in front is a garage
        edge = min(x, 12 - x, z, 11 - z)
        return np.full(40, 6.0 + min(edge, 5.0) * 0.6)

    s = plan_shape(b, heights=heights)
    assert s is not None and all(s.hips)
    assert [bl.eave < 3.5 for bl in s.blocks] == [True]
    high = plan_shape(b, heights=lambda area: np.full(40, 9.0))
    assert not any(high.hips) and high.blocks[0].eave == pytest.approx(6.0)


def test_what_keeps_its_one_roof():
    wedge = [(0, 0), (16, 0), (8, 16)]
    assert plan_shape(building(wedge, None)) is None
    assert plan_shape(building(box(12, 14), None, "flat")) is None
    assert plan_shape(building(box(5, 6), None)) is None
    country = plan_shape(building(box(12, 14), None, town=False))
    assert country is not None and country.blocks == []  # nothing invented


def test_a_row_faces_a_street_lengthwise():
    poly = shapely.box(0, 0, 34, 13)
    frame = (np.array([17, 6.5]), np.array([1.0, 0]), np.array([0, 1.0]), 17.0, 6.5)
    lines = [shapely.LineString([(-9, -90), (-9, 90)]), shapely.LineString([(-90, 28), (90, 28)])]
    west = np.array([-1.0, 0.0])
    got = row_front(poly, frame, lines, shapely.STRtree(lines), west)
    assert np.allclose(got, [0, 1])
    short = (*frame[:3], 8.0, 6.5)
    assert row_front(poly, short, lines, shapely.STRtree(lines), west) is west


def test_levels_of_a_large_building():
    def canopy(xz):
        x, z = xz[:, 0], xz[:, 1]
        h = np.full(len(xz), 6.0)
        h[(x > 20) & (x < 45) & (z > 10)] = 26.0
        return h

    b = building(box(80, 40), None, ROOF_FLAT, eave=27.0, category="commercial")
    b.use, b.parapet_m = "health", 1.0
    split_levels(b, canopy)
    assert b.eave_h == pytest.approx(7.0, abs=0.3) and len(b.levels) == 1
    tower = b.levels[0]
    assert tower.ground_y + tower.eave_h == pytest.approx(G + 27.0, abs=0.3)
    assert tower.polygon.area == pytest.approx(25 * 30, rel=0.15)
    m = extrude_building(b)
    assert m.positions[:, 1].max() == pytest.approx(G + 27.0, abs=0.3)
    flat = building(box(80, 40), None, ROOF_FLAT, eave=9.0, category="commercial")
    flat.use = "retail"
    split_levels(flat, lambda xz: np.full(len(xz), 8.0))
    assert flat.levels == () and flat.eave_h == 9.0


def test_window_band():
    for size in (ATLAS_SIZE, 512):
        v0, v1 = band_v("house_windows", size)
        for name in HOUSE_WINDOWS:
            u0, u1, a, b = house_window_uv(name, size)
            assert 0 < u0 < u1 < 1 and (a, b) == (v0, v1)
        assert house_garage_uv(True, size)[1] > house_garage_uv(False, size)[1]
    spans = sorted((w.x0, w.x1) for w in HOUSE_WINDOWS.values())
    assert all(p[1] < q[0] for p, q in zip(spans[:-1], spans[1:], strict=True))
    im = np.asarray(building_atlas().convert("RGB"))
    for name, (_, rgb) in HOUSE_TRIM.items():
        u, v = house_trim_uv(name)
        got = im[int(v * im.shape[0]), int(u * im.shape[1])]
        assert np.abs(got.astype(int) - rgb).max() < 6


def test_a_sign_with_no_free_place_takes_the_best_there_is():
    import shapely

    from driftmaps.geometry.driveway_clearance import free_spot, on_driveway

    road = shapely.box(-50, -4, 50, 0)
    lanes = shapely.box(-20, 0, 20, 20).difference(shapely.box(2.0, 0, 3.0, 20))
    assert on_driveway((0.0, 2.0), lanes) and not on_driveway((25.0, 2.0), lanes)
    x, _ = free_spot((0.0, 2.0), (1.0, 0.0), lanes, road)
    assert x == 2.5  # the middle of the strip between two driveways
    # A stop sign may move up its road, never past its line.
    _, z = free_spot((0.0, 1.0), (0.0, 1.0), shapely.box(-20, 0.9, 20, 1.2), road, (0.5, 3.0))
    assert z >= 1.0
