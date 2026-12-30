"""Shop fronts, awnings, cornices and the details of bare walls (`geometry.facades`)."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.ac.building_textures import WINDOW_PERIOD_M, WINDOW_ZONE_M, band_v
from driftmaps.ac.facade_textures import FACADE_ATLAS, FRONTS, SIZE, cell_uv, facade_atlas
from driftmaps.ac.model import Texture
from driftmaps.ac.scene import Scene
from driftmaps.geo.buildings import Footprint
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry import facades as fa
from driftmaps.geometry.buildings import extrude_building, place_buildings
from driftmaps.geometry.primitives import face_normals
from driftmaps.geometry.road import RoadModel

PROJ = LocalProjection(43.43, -79.85)


def _fp(fid, x0, z0, w, d, tags=None, **kw) -> Footprint:
    r = np.array([(x0, z0), (x0 + w, z0), (x0 + w, z0 + d), (x0, z0 + d), (x0, z0)], np.float64)
    lon, lat = PROJ.to_lonlat(r[:, 0], -r[:, 1])
    return Footprint(fid, "townsville", np.stack([lon, lat], 1), tags or {}, **kw)


def _place(fps, ground=lambda xz: np.full(len(xz), 100.0), **kw):
    x = np.arange(-400.0, 400.1, 2.0)
    road = RoadModel(x - x[0], np.stack([x, 0 * x, 0 * x], 1), 3.0, 1.0, True, False)
    got = place_buildings(fps, PROJ, road, ground, seed="t", **kw)
    return {b.id: b for b in got}


def _row(n=6, width=9.0, peak=8.4):
    """A main street: shops wall to wall, their fronts at z = 12 towards the road at z = 0."""
    fps = [_fp(f"t:{i}", -30 + i * width, 12, width, 16, peak_m=peak) for i in range(n)]
    shops = [(np.array([-30 + (i + 0.5) * width, 14.0]), {"shop": "books", "name": f"Shop {i}"})
             for i in range(n)]  # fmt: skip
    return _place(fps, shops=shops)


def _cells(mesh, name):
    """The quads of `mesh` that show the cell `name`: (N, 4, 3)."""
    u0, u1, v0, v1 = cell_uv(name)
    uv, p = mesh.uvs.reshape(-1, 4, 2), mesh.positions.reshape(-1, 4, 3)
    mid = uv.mean(axis=1)
    return p[(mid[:, 0] > u0) & (mid[:, 0] < u1) & (mid[:, 1] > v0) & (mid[:, 1] < v1)]


def test_every_shop_of_a_row_gets_a_front_and_neighbours_differ():
    row = _row()
    mesh = fa.facade_mesh(list(row.values()))
    styles = {n: _cells(mesh, n) for n in FRONTS}
    assert sum(len(q) for q in styles.values()) == 6
    assert sum(len(q) > 0 for q in styles.values()) >= 3
    for q in styles.values():
        assert np.all((q[:, :, 2] < 12.0) & (q[:, :, 2] > 11.8))  # just in front of the wall
        assert np.all((q[:, :, 1] > 99.8) & (q[:, :, 1] < 103.4))
    again = fa.facade_mesh(list(_row().values()))
    assert np.array_equal(mesh.positions, again.positions)  # the same on every build


def _block(z=12, n=6):
    """A main street's block that the map draws as one building, 8 m high, with `n` shops."""
    shops = [(np.array([-24.0 + 8 * i, z + 2.0]), {"shop": "books", "name": f"Shop {i}"})
             for i in range(n)]  # fmt: skip
    return _place([_fp("t:b", -28, z, 8 * n, 18, peak_m=8.0)], shops=shops)["t:b"]


def test_a_block_drawn_as_one_building_is_a_row_of_different_shops():
    b = _block()
    styles = [s for _, _, s in b.row]
    assert len(styles) == 6 and all(p != q for p, q in zip(styles[:-1], styles[1:], strict=True))
    wall = extrude_building(b)
    tri = wall.positions[wall.indices.reshape(-1, 3)]
    v = wall.uvs[wall.indices.reshape(-1, 3)][..., 1].mean(axis=1)
    front = np.all(np.abs(tri[..., 2] - 12.0) < 0.01, axis=1) & (tri[..., 1].min(axis=1) > 103.0)
    for p, q, style in b.row:  # each shop's wall upstairs is its own band of the atlas
        lo, hi = sorted((p[0], q[0]))
        here = front & (tri[..., 0].min(axis=1) > lo - 0.01) & (tri[..., 0].max(axis=1) < hi + 0.01)
        v0, v1 = band_v(style)
        assert here.any() and np.all((v[here] > v0) & (v[here] < v1))
    mesh = fa.facade_mesh([b])
    assert sum(len(_cells(mesh, n)) for n in ("sash", "sash_dark", "arched")) >= 12
    assert not _block(z=40).row  # a plaza behind its lot stays one building
    assert not _block(n=1).row


def test_the_roofs_of_a_block_differ_where_the_photo_says_so():
    from driftmaps.geometry.aerial_ground import roof_styles

    b = _block()

    class Photo:
        def sample(self, xz):  # the western half is white, the eastern half black
            west = xz[:, :1] < -4.0
            return np.where(west, [212, 212, 206, 200], [80, 78, 78, 70]).astype(float)

    palette = {"flat_white": np.array([210, 210, 204]), "flat_dark": np.array([81, 79, 79]),
               "flat_membrane": np.array([148, 146, 140])}  # fmt: skip
    roof_styles([b], Photo(), palette)
    assert {n for _, n in b.roof_parts} == {"flat_white", "flat_dark"}
    mesh = extrude_building(b)
    tri = mesh.positions[mesh.indices.reshape(-1, 3)]
    up = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 1] / 2
    v = mesh.uvs[mesh.indices.reshape(-1, 3)][..., 1].mean(axis=1)
    area = {}
    for n in palette:
        v0, v1 = band_v(n)
        area[n] = up[(v > v0) & (v < v1) & (up > 1e-6)].sum()
    assert abs(sum(area.values()) - b.area_m2) < 2.0  # no hole, no overlap
    assert abs(area["flat_white"] - 24 * 18) < 40 and area["flat_membrane"] == 0


def test_quads_face_out_of_the_wall_and_read_the_right_way_round():
    b = _row(1)["t:0"]
    mesh = fa.facade_mesh([b])
    tri = mesh.positions.reshape(-1, 4, 3)
    for name in FRONTS:
        for q in _cells(mesh, name):
            n = np.cross(q[1] - q[0], q[2] - q[0])
            assert n[2] < 0 and abs(n[0]) < 1e-6  # towards the road
    assert np.all(np.isfinite(tri)) and np.all(np.isfinite(face_normals(mesh)))
    # Seen from the road (looking +z, x runs to the left): u grows with -x.
    uv = mesh.uvs.reshape(-1, 4, 2)
    front = [k for k in range(len(tri)) if abs(np.ptp(tri[k, :, 0]) - 8.96) < 0.02]
    for k in front:
        assert (tri[k, 1, 0] - tri[k, 0, 0]) * (uv[k, 1, 0] - uv[k, 0, 0]) < 0


def test_windows_upstairs_replace_the_painted_ones():
    b = _row(1)["t:0"]
    b.wall_style, b.mesh = "brick_red", None
    wall = extrude_building(b)
    v0, v1 = band_v("brick_red")
    q = wall.positions[wall.indices.reshape(-1, 3)].mean(axis=1)
    uv = wall.uvs[wall.indices.reshape(-1, 3)].mean(axis=1)
    up = (np.abs(q[:, 2] - 12.0) < 0.01) & (q[:, 1] > 103.4) & (uv[:, 1] > v0) & (uv[:, 1] < v1)
    assert up.any() and np.all(uv[up, 0] % 1.0 >= WINDOW_ZONE_M / 48.0)  # the windowless end
    mesh = fa.facade_mesh([b])
    panes = np.concatenate([_cells(mesh, n) for n in ("sash", "sash_dark", "arched")])
    assert len(panes) >= 3 and panes[..., 1].min() > 103.3 and panes[..., 1].max() < 108.4


def test_a_shop_on_a_slope_stands_level_with_its_sidewalk():
    def hill(xz):  # falls towards the road, and along it
        return 100.0 + 0.1 * (xz[:, 1] - 12.0) + 0.02 * xz[:, 0]

    fps = [_fp("t:1", 0, 12, 24, 20, peak_m=9.0)]
    shops = [(np.array([4.0 + 8 * i, 14.0]), {"shop": "books", "name": f"Shop {i}"})
             for i in range(3)]  # fmt: skip
    b = _place(fps, ground=hill, shops=shops)["t:1"]
    assert abs(b.ground_y - 100.2) < 0.1  # the ground under the middle is a metre higher
    assert abs(b.eave_y - 110.2) < 0.3  # where the roof was
    mesh = fa.facade_mesh([b])
    lows = sorted(float(q[:, 1].min()) for n in FRONTS for q in _cells(mesh, n))
    assert len(lows) == 3 and np.allclose(np.diff(lows), 0.16, atol=0.02)
    assert b.base_y < 99.6


def test_walls_that_touch_stay_bare_and_free_ones_get_doors_and_downspouts():
    row = list(_row(3).values())
    polys = [b.polygon for b in row]
    tree = shapely.STRtree(polys)
    middle = next(b for b in row if b.id == "t:1")
    edges = fa.bare_walls(middle, tree, polys)
    ring = middle.ring
    mids = [0.5 * (ring[i] + ring[(i + 1) % 4]) for i in edges]
    assert len(edges) == 1 and abs(mids[0][1] - 28.0) < 0.1  # only its back can be seen
    mesh = fa.facade_mesh([middle], row)
    doors = [q for n in ("door_grey", "door_brown", "door_white") for q in _cells(mesh, n)]
    assert len(doors) == 1 and doors[0][:, 2].min() > 28.0  # a service door at the back
    assert len(fa.bare_walls(middle, None, [])) == 3


def test_a_service_door_stands_between_the_windows():
    b = _row(1)["t:0"]
    b.wall_style, b.wall_u0 = "brick_red", (0.0, 1.5, 0.0, 3.0)
    for i, length in enumerate((9.0, 16.0, 9.0, 16.0)):
        for s in fa._between_windows(b, i, length, True):
            u = (b.wall_u0[i] + s) % WINDOW_PERIOD_M
            assert min(u, WINDOW_PERIOD_M - u) < 1e-6 and 0.8 <= s <= length - 0.8


def test_houses_get_nothing_and_a_plaza_store_no_cornice():
    house = _place([_fp("t:h", 0, 20, 12, 9, peak_m=7.0)])
    assert fa.facade_mesh(list(house.values())) is None
    tags = {"building": "retail", "shop": "hardware", "name": "Nuts and Bolts"}
    store = _place([_fp("t:s", 0, 30, 60, 40, tags, peak_m=5.6)])["t:s"]
    mesh = fa.facade_mesh([store])
    used = [n for n in FRONTS if len(_cells(mesh, n))]
    assert len(used) == 1 and not FRONTS[used[0]].heritage  # one store, one front


def test_scene_has_one_material_for_all_of_it():
    scene = Scene("t", lambda n: Texture(n, b"x"))
    scene.textures[FACADE_ATLAS] = Texture(FACADE_ATLAS, b"x")
    stats = fa.add_facades(scene, list(_row().values()))
    assert stats["meshes"] >= 1 and [m.name for m in scene.materials] == ["dm_facades"]
    assert all(n.name.startswith("facades_") for n in scene.nodes)
    assert not fa.add_facades(Scene("e", lambda n: Texture(n, b"x")), [])["meshes"]


def test_the_atlas_has_a_different_picture_in_every_front():
    img = np.asarray(facade_atlas(), np.float64)
    assert img.shape == (SIZE, SIZE, 3)
    means = []
    for name in FRONTS:
        u0, u1, v0, v1 = (np.array(cell_uv(name)) * SIZE).astype(int)
        cell = img[v0:v1, u0:u1]
        assert cell.std() > 15.0
        means.append(cell.mean(axis=(0, 1)))
    d = np.linalg.norm(np.array(means)[:, None] - np.array(means)[None], axis=2)
    assert np.median(d) > 12.0
