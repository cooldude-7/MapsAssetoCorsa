"""Ground surfaces: cutting road meshes by asphalt age, section UVs, curbside grass."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.ac import surface_textures as st
from driftmaps.geometry.aerial_ground import DrapePlan, DrapeTile, Rect
from driftmaps.geometry.barriers import ScenePiece
from driftmaps.geometry.network import mesh_polygon
from driftmaps.geometry.surface_look import (
    EdgeUV,
    LawnDrape,
    Street,
    SurfaceLook,
    _regions,
    _without_wedges,
    cut_mesh,
    intersection_middles,
    lawn_fill,
    street_ages,
    wear,
)


def slope(xz):
    xz = np.asarray(xz).reshape(-1, 2)
    return 0.05 * xz[:, 0] - 0.03 * xz[:, 1]


def plan_area(mesh):
    p = mesh.positions[mesh.triangles][:, :, [0, 2]]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    return 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()


def up(mesh):
    p = mesh.positions[mesh.triangles]
    return np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1]


def test_cut_mesh_keeps_the_surface():
    mesh = mesh_polygon(shapely.box(0, 0, 60, 40), slope)
    ring = shapely.Point(25, 20).buffer(12).difference(shapely.Point(25, 20).buffer(5))
    region = shapely.union_all([ring, shapely.box(40, -5, 40.05, 50)])  # and a 5 cm line
    inside, rest = cut_mesh(mesh, region)
    want = region.intersection(shapely.box(0, 0, 60, 40)).area
    assert plan_area(inside) == pytest.approx(want, abs=1e-3)
    assert plan_area(inside) + plan_area(rest) == pytest.approx(2400.0, abs=1e-3)
    for part in (inside, rest):
        assert np.allclose(part.positions[:, 1], slope(part.positions[:, [0, 2]]), atol=1e-9)
        assert np.allclose(part.uvs, part.positions[:, [0, 2]] / 4.0, atol=1e-9)
        assert np.sign(up(part)).min() == np.sign(up(mesh)).min()
    cent = inside.positions[inside.triangles].mean(1)[:, [0, 2]]
    assert shapely.contains_xy(region.buffer(1e-6), cent[:, 0], cent[:, 1]).all()


def test_cut_mesh_without_overlap():
    mesh = mesh_polygon(shapely.box(0, 0, 10, 10), slope)
    assert cut_mesh(mesh, shapely.box(50, 50, 60, 60)) == (None, mesh)
    assert cut_mesh(mesh, shapely.Polygon()) == (None, mesh)
    inside, rest = cut_mesh(mesh, shapely.box(-5, -5, 20, 20))
    assert rest is None and plan_area(inside) == pytest.approx(100.0)


def straight(key, z, highway, x1=400.0, half=4.0):
    x = np.linspace(0, x1, 41)
    return Street(key, np.stack([x, np.full(41, z)], 1), np.full(41, half), highway)


def test_street_ages_from_the_photo():
    streets = [straight(f"Street {i}", 50.0 * i, "residential") for i in range(6)]
    grey = {0: 130, 1: 135, 2: 136, 3: 137, 4: 160, 5: 105}

    def sample(xz):
        v = np.array([grey[int(round(z / 50.0))] for z in xz[:, 1]], float)
        return np.stack([v, v, v * 0.95, v], 1)

    ages = street_ages(streets, sample)
    assert ages["Street 4"] == "old" and ages["Street 5"] == "new"
    assert ages["Street 1"] == ages["Street 2"] == "worn"


def test_street_ages_without_a_photo():
    streets = [straight("Main Road", 0, "secondary"), straight("Side Street", 90, "residential")]
    assert street_ages(streets) == {"Main Road": "worn", "Side Street": "old"}
    none = street_ages(streets, lambda xz: np.full((len(xz), 4), np.nan))
    assert none == {"Main Road": "worn", "Side Street": "old"}


def test_wear_is_sparse_stable_and_off_junctions():
    streets = [straight("Old Street", 0, "residential"), straight("New Road", 60, "secondary")]
    ages = {"Old Street": "old", "New Road": "new"}
    junction = np.array([[200.0, 0.0]])
    cracks, patches = wear(streets, ages, junction)
    assert not cracks.is_empty
    assert cracks.bounds[3] < 10  # nothing on the new road
    assert cracks.distance(shapely.Point(200, 0)) > 8
    assert cracks.area + sum(p.area for p in patches.values()) < 0.03 * 400 * 8
    again, _ = wear(streets, ages, junction)
    assert again.equals(cracks)


def test_the_bigger_road_runs_through_a_junction():
    big = straight("Main Road", 0, "secondary")
    z = np.linspace(-80, 80, 41)
    small = Street("Side Street", np.stack([np.full(41, 100.0), z], 1), np.full(41, 3.5))
    asphalt = shapely.union(shapely.box(0, -4, 400, 4), shapely.box(96.5, -80, 103.5, 80))
    look = SurfaceLook.plan([big, small], asphalt)
    area = dict(look.cuts)
    assert look.ages == {"Main Road": "worn", "Side Street": "old"}
    assert not area["old"].buffer(-0.05).intersects(shapely.box(90, -3.9, 110, 3.9))
    assert area["old"].intersects(shapely.Point(100, 40))


def test_edge_uv_measures_from_the_edge():
    base = shapely.box(0, 0, 80, 60)
    band = base.buffer(0.63, join_style="mitre").difference(base)
    mesh = mesh_polygon(band, slope)
    out = EdgeUV(base).apply(mesh, 1.0, 3.0, snap=(0.0, 0.63))
    d = shapely.distance(base.exterior, shapely.points(out.positions[:, [0, 2]]))
    side = d < 0.64  # the mitred corners are farther out
    assert np.allclose(out.uvs[side, 0], d[side], atol=1e-6)
    v = out.uvs[out.triangles, 1]  # no triangle spans the ring's start
    assert np.ptp(v, axis=1).max() * 3.0 < 4.0
    assert plan_area(out) == pytest.approx(plan_area(mesh))


def tile_plan(rgb=(90, 100, 60)):
    rect = Rect.square(0.0, 0.0, 100.0, 128)
    img = np.zeros((128, 128, 3), np.uint8) + np.array(rgb, np.uint8)
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    pts = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    return DrapePlan([DrapeTile("A", (0, 0), np.arange(2), rect, rgb=img)]), pts, tri


def test_lawn_drape_wears_the_tile_behind():
    plan, pts, tri = tile_plan()
    mesh = mesh_polygon(shapely.box(40, 40, 60, 42), slope)
    [(tile, part)] = LawnDrape(plan, pts, tri).split(mesh)
    assert tile == 0
    assert np.allclose(part.uvs, part.positions[:, [0, 2]] / 100.0)
    outside = mesh_polygon(shapely.box(140, 40, 160, 42), slope)
    assert [t for t, _ in LawnDrape(plan, pts, tri).split(outside)] == [None]


def test_lawn_fill_paints_over_the_photos_curb():
    img = np.zeros((128, 128, 4), np.uint8)
    img[...] = (80, 100, 70, 150)  # grass: high infrared
    img[60:70] = (160, 160, 155, 160)  # a sidewalk
    zone = shapely.box(0, 40, 100, 60)
    out = lawn_fill(img, Rect.square(0.0, 0.0, 100.0, 128), zone)
    assert np.abs(out[60:70, 10:-10, :3].astype(int) - (80, 100, 70)).max() < 12
    assert (out[90:] == img[90:]).all()


def test_pieces_get_their_materials():
    look = SurfaceLook.plan(
        [straight("Side Street", 0, "residential")], shapely.box(0, -4, 400, 4),
        outer=shapely.box(0, -5, 400, 5), curb_base=shapely.box(0, -4, 400, 4),
    )  # fmt: skip
    mesh = mesh_polygon(shapely.box(10, -4, 60, 4), slope)
    got = look.pieces(ScenePiece("1ROAD_net000", "road", mesh, texture="asphalt"))
    assert {p.texture for p in got} >= {"asphalt_old"}
    assert all(p.name.startswith("1ROAD_net000") for p in got)
    tris = np.concatenate([p.mesh.positions[p.mesh.triangles] for p in got])
    cover = shapely.union_all(shapely.polygons(tris[:, :, [0, 2]]))
    assert cover.area == pytest.approx(400.0, abs=1e-3)  # cut, but whole
    [g] = look.pieces(ScenePiece("1GRAVEL_net000", "gravel", mesh))
    assert g.texture == "shoulder"
    [k] = look.pieces(ScenePiece("1KERB_net000", "concrete", mesh))
    assert k.texture == "curb"
    [w] = look.pieces(ScenePiece("1WALL_x", "wall_hidden", mesh))
    assert w.mesh is mesh


def test_the_brick_bed_of_an_island_stays_brick():
    look = SurfaceLook.plan([], shapely.box(-50, -4, 50, 4))
    for name, material, now in (("1ROAD_islb000", "pavers", "pavers"),
                                ("1ROAD_isl000", "concrete", "concrete_flat")):  # fmt: skip
        (got,) = look.pieces(ScenePiece(name, material, None))
        assert got.material == now


def test_surface_colours():
    grey = {a: np.asarray(st.asphalt(a, 256).convert("L"), float) for a in st.ROAD_GREY}
    assert 95 < grey["new"].mean() < grey["worn"].mean() < grey["old"].mean() < 130
    for g in grey.values():  # tileable: the seam is no bigger a step than any other row
        rows = np.abs(np.diff(g.mean(1))).max()
        assert abs(g[0].mean() - g[-1].mean()) < 2.0 * rows + 1.0
    old = np.asarray(st.asphalt("old", 256), float).reshape(-1, 3).mean(0)
    assert old[0] > old[2] + 5  # warmer with age
    curb = np.asarray(st.curb().convert("L"), float).mean(0)
    assert curb[20:60].mean() < curb[125:150].mean() - 20  # gutter darker than the top
    verge = np.asarray(st.shoulder(), float)
    assert verge[:, :15, 1].mean() > verge[:, :15, 0].mean() + 4  # grass at the outer edge
    stone = verge[:, 500:].mean((0, 1))
    assert stone[0] >= stone[1] > stone[2]  # stone inside: a warm grey




def test_cut_mesh_leaves_no_slivers():
    """Triangles thinner than 32-bit coordinates hold would fold over in the KN5."""
    mesh = mesh_polygon(shapely.box(0, 0, 60, 40), slope)
    x = mesh.positions[:, 0].max()
    region = shapely.box(-5, -5, x - 1e-4, 50)  # leaves 0.1 mm over
    inside, rest = cut_mesh(mesh, region)
    assert rest is None and plan_area(inside) == pytest.approx(2400.0, abs=0.01)


def test_a_sliver_leaves_no_hole():
    mesh = mesh_polygon(shapely.box(0, 0, 60, 40), slope)
    region = shapely.box(-5, -5, 59.999, 50)  # leaves 1 mm over: too thin to keep, not to see
    inside, rest = cut_mesh(mesh, region)
    parts = [m for m in (inside, rest) if m is not None]
    tris = np.concatenate([m.positions[m.triangles] for m in parts])
    cover = shapely.union_all(shapely.polygons(tris[:, :, [0, 2]]))
    assert cover.area == pytest.approx(2400.0, abs=1e-6)
    xz = np.concatenate([m.positions[:, [0, 2]] for m in parts])
    y = np.concatenate([m.positions[:, 1] for m in parts])
    assert ((slope(xz) - y) < 0.0021).all() and ((slope(xz) - y) > -1e-9).all()


def test_a_box_that_the_fast_clip_refuses_is_cut_the_slow_way(monkeypatch):
    from driftmaps.geometry.clip import clip_box

    ring = shapely.Point(0.0, 0.0).buffer(5.0)
    fast = clip_box(ring, 0.0, 0.0, 9.0, 9.0)

    def refuse(*a, **k):
        raise shapely.errors.GEOSException("Invalid number of points in LinearRing found 3")

    monkeypatch.setattr(shapely, "clip_by_rect", refuse)
    assert clip_box(ring, 0.0, 0.0, 9.0, 9.0).symmetric_difference(fast).area < 1e-9


def test_a_wide_blur_from_a_smaller_copy_is_the_same_blur():
    from scipy.ndimage import gaussian_filter

    from driftmaps.geometry.surface_look import _wide_blur

    layers = np.random.default_rng(5).random((203, 251, 2))
    layers[:, 120:, 0] = 0.0
    fast = _wide_blur(layers, 24.0)
    assert np.abs(fast - gaussian_filter(layers, (24.0, 24.0, 0))).max() < 0.02


def test_two_ages_meet_square_to_the_road_at_an_intersection():
    """The through street bends off at the junction: without the intersection's middle its
    asphalt would end along the bend, across the other road."""
    t = np.linspace(0, np.pi / 2, 30)
    bend = np.stack([20 * np.sin(t) - 20, 20 * np.cos(t) - 20], axis=1)
    big = np.concatenate([[[-80.0, 0.0]], bend, [[0.0, -80.0]]])
    streets = [
        Street("A", big, np.full(len(big), 5.0), "secondary"),
        Street("B", np.array([[-20.0, 0.0], [80.0, 0.0]]), np.full(2, 5.0), "tertiary"),
    ]
    asphalt = shapely.union_all([s.polygon() for s in streets] + [shapely.box(-14, -14, 5, 5)])
    arms = [
        SimpleNamespace(axis=np.array(u, float), origin=np.zeros(2), clear_t=c)
        for u, c in (((-1, 0), 12.0), ((1, 0), 10.0), ((0, -1), 14.0))
    ]
    middles = intersection_middles([SimpleNamespace(arms=arms), SimpleNamespace(arms=arms[:2])])
    assert len(middles) == 1
    got = _regions(streets, {"A": "new", "B": "old"}, asphalt, middles)
    assert got["new"].intersection(got["old"]).area < 0.5
    old = got["old"].intersection(shapely.box(0, -5, 79, 5))
    assert old.bounds[0] == pytest.approx(10.3, abs=0.1)  # one straight cut across road B
    assert old.area == pytest.approx((79 - 10.3) * 10, rel=0.02)


def test_no_wedges_or_scraps_of_another_age():
    road = shapely.box(-40, -4, 40, 4)
    wedge = shapely.Polygon([(-8, -4), (8, -4), (8, -1.2)])
    scrap, street = shapely.box(20, 0, 24, 4), shapely.box(-3, 4, 3, 60)
    old = shapely.union_all([wedge, scrap, street])
    got = _without_wedges({"new": shapely.Polygon(), "worn": road.difference(old), "old": old})
    assert got["old"].symmetric_difference(street).area < 0.5
    assert got["worn"].symmetric_difference(road).area < 0.5
