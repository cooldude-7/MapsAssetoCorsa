"""Stores read as stores: which footprints are stores, their sign bands, rooftop units and
fuel canopies (`geometry.storefronts`, `place_buildings(shops=...)`). Made-up names only."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.ac.model import Texture
from driftmaps.ac.scene import Scene
from driftmaps.ac.storefront_textures import CELL_PX, sign_atlas, sign_cells
from driftmaps.geo.buildings import Footprint, build_shops_query, parse_shops
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry.buildings import (
    ROOF_FLAT,
    BuildingOptions,
    building_meshes,
    building_scene,
    place_buildings,
)
from driftmaps.geometry.primitives import face_normals
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.storefronts import (
    DECK_M,
    add_storefronts,
    canopy_collision,
    pilasters,
    rooftop_units,
    shop_name,
    sign_names,
    store_signs,
)

PROJ = LocalProjection(43.43, -79.85)


def _fp(fid, xz, tags=None, **kw) -> Footprint:
    r = np.asarray(xz, np.float64)
    r = np.vstack([r, r[:1]])
    lon, lat = PROJ.to_lonlat(r[:, 0], -r[:, 1])
    return Footprint(fid, "townsville", np.stack([lon, lat], 1), tags or {}, **kw)


def _rect(x0, z0, w, d):
    return [(x0, z0), (x0 + w, z0), (x0 + w, z0 + d), (x0, z0 + d)]


def _road(length=800.0) -> RoadModel:
    x = np.arange(-length / 2, length / 2 + 1e-9, 2.0)
    return RoadModel(x - x[0], np.stack([x, 0 * x, 0 * x], 1), 3.0, 1.0, True, False)


def _flat(xz):
    return np.full(len(xz), 100.0)


def _place(fps, **kw):
    return {b.id: b for b in place_buildings(fps, PROJ, _road(), _flat, seed="t", **kw)}


SHOPS = [
    (np.array([-22.0, 44.0]), {"shop": "bakery", "name": "Maple Bakery"}),
    (np.array([-8.0, 44.0]), {"amenity": "restaurant", "name": "Pho Ninety Nine"}),
    (np.array([6.0, 44.0]), {"shop": "hairdresser", "name": "Cuts"}),
    (np.array([20.0, 44.0]), {"shop": "convenience"}),  # no name: no sign
]


def test_an_untyped_footprint_with_shops_is_a_store_not_a_house():
    strip, house = _rect(-30, 40, 60, 9), _rect(60, 40, 12, 9)
    fps = [_fp("t:1", strip, peak_m=5.6), _fp("t:2", house, peak_m=7.0)]
    plain = _place(fps)
    assert plain["t:1"].use == ""  # nothing says what it is: as before
    got = _place(fps, shops=SHOPS)
    s = got["t:1"]
    assert s.category == "commercial" and s.use == "retail" and s.roof.shape == ROOF_FLAT
    assert s.ground_style == "storefront" and s.parapet_m > 0 and s.landmark
    assert len(s.shops) == 4
    assert got["t:2"].category == "house" and not got["t:2"].shops


def test_retail_land_makes_a_store_and_stores_beat_the_budget():
    land = [(shapely.box(-200, 20, 200, 260), {"landuse": "retail"})]
    pad = _rect(-10, 200, 16, 12)  # far from the road: the budget would drop it
    fps = [_fp("t:pad", pad, peak_m=5.0), _fp("t:bin", _rect(30, 200, 4, 4), peak_m=2.5),
           _fp("t:tower", _rect(60, 180, 40, 30), peak_m=30.0)]  # fmt: skip
    o = BuildingOptions(budget_bytes=1, town_budget_bytes=1)
    rep: dict[str, int] = {}
    got = _place(fps, areas=land, options=o, report=rep)
    assert got["t:pad"].use == "retail" and got["t:pad"].roof.shape == ROOF_FLAT
    assert "t:bin" not in got  # a bin enclosure is no store: it falls to the budget
    assert got["t:tower"].use == "apartments"  # flats over shops, not a 30 m storefront
    assert rep["stores"] >= 1
    assert "t:pad" not in _place(fps, options=o)  # without the land use: dropped as before


def test_a_shop_point_in_a_house_with_a_pitched_roof_stays_a_house():
    class Fit:
        eave_h, rise, shape, across = 3.0, 2.0, "gabled", False

    house = _fp("t:h", _rect(-6, 40, 12, 9), peak_m=6.0)
    shop = [(np.array([0.0, 44.0]), {"office": "lawyer", "name": "Birch Law"})]
    got = _place([house], shops=shop, roof_fit=lambda *a: Fit())
    assert got["t:h"].category == "house" and got["t:h"].roof.shape != ROOF_FLAT
    assert _place([house], shops=shop)["t:h"].use == "retail"  # nothing says pitched


def test_sign_bands_carry_each_shops_name_along_the_front():
    s = _place([_fp("t:1", _rect(-30, 40, 60, 9), peak_m=5.6)], shops=SHOPS)["t:1"]
    names = sign_names([s])
    assert names == ("Cuts", "Maple Bakery", "Pho Ninety Nine")
    mesh = store_signs([s], names)
    assert mesh.vertex_count == 12 and mesh.triangle_count == 6
    quads = mesh.positions.reshape(3, 4, 3)
    # On the front wall (z = 40, facing the road at z = 0), just off it, above the storefront.
    assert np.allclose(quads[..., 2], 40.0 - 0.06)
    assert np.allclose(face_normals(mesh), [0.0, 0.0, -1.0])
    assert quads[..., 1].min() >= 100.0 + 3.3 and quads[..., 1].max() <= 100.0 + s.eave_h
    # In the order of the shops along the wall, each over its own shop, none overlapping.
    cx = quads[..., 0].mean(axis=1)
    by_name = dict(zip(sorted(names, key=lambda n: -[t.get("name") for _, t in SHOPS].index(n)),
                       sorted(cx), strict=True))  # fmt: skip
    assert by_name["Maple Bakery"] > by_name["Pho Ninety Nine"] > by_name["Cuts"] or (
        by_name["Maple Bakery"] < by_name["Pho Ninety Nine"] < by_name["Cuts"])
    spans = sorted((q[:, 0].min(), q[:, 0].max()) for q in quads)
    assert all(a[1] <= b[0] for a, b in zip(spans[:-1], spans[1:], strict=True))
    # Not mirrored: u grows to the reader's right (towards -x when facing the wall from z < 40).
    q = quads[0]
    assert (mesh.uvs[1, 0] - mesh.uvs[0, 0]) * (q[1, 0] - q[0, 0]) < 0
    assert shop_name({"brand": "Acme Tools"}) == "Acme Tools" and shop_name({}) == ""


def test_a_named_store_mapped_as_its_building_gets_one_sign():
    tags = {"building": "retail", "shop": "supermarket", "name": "Fresh Acres"}
    s = _place([_fp("t:big", _rect(-40, 60, 80, 50), tags, peak_m=8.0)])["t:big"]
    assert [shop_name(t) for _, t in s.shops] == ["Fresh Acres"]
    mesh = store_signs([s], sign_names([s]))
    q = mesh.positions
    assert mesh.vertex_count == 4 and abs(q[:, 0].mean()) < 1.0  # centred on the front
    assert q[:, 1].max() - q[:, 1].min() > 1.0  # a big store's big sign


def test_sign_atlas_has_a_cell_per_name():
    names = ["Maple Bakery", "Cuts", "Pho Ninety Nine", "Cuts", ""]
    cells, w, h = sign_cells(names)
    assert set(cells) == {"Maple Bakery", "Cuts", "Pho Ninety Nine"}
    assert cells["Cuts"][2] == 4 * CELL_PX and cells["Maple Bakery"][2] == 8 * CELL_PX
    img = sign_atlas(names)
    assert img.size == (w, h) and w % 4 == 0 and h & (h - 1) == 0
    x, y, cw, ch = cells["Cuts"]
    cell = np.asarray(img.crop((x, y, x + cw, y + ch)), np.int32)
    assert np.ptp(cell.sum(axis=2)) > 150  # letters on a panel
    many, _, tall = sign_cells([f"Shop number {i}" for i in range(400)])
    assert len(many) == 400 and tall <= 4096


def test_rooftop_units_stand_on_large_flat_store_roofs_only():
    tags = {"building": "retail"}
    fps = [_fp("t:box", _rect(-40, 60, 80, 50), tags, peak_m=8.0),
           _fp("t:hut", _rect(60, 60, 8, 8), tags, peak_m=4.0),
           _fp("t:house", _rect(90, 40, 12, 9), {"building": "house"}, peak_m=7.0)]  # fmt: skip
    got = _place(fps)
    units = rooftop_units(got["t:box"])
    assert units is not None and units.vertex_count % 24 == 0
    assert 12 <= units.vertex_count // 24 <= 40
    p = units.positions
    inside = shapely.Polygon(_rect(-40, 60, 80, 50))
    assert all(inside.contains(shapely.Point(x, z)) for x, _, z in p)
    roof_y = got["t:box"].eave_y - got["t:box"].parapet_m
    assert p[:, 1].min() >= roof_y - 0.05 and p[:, 1].max() <= roof_y + 2.5
    assert rooftop_units(got["t:hut"]) is None and rooftop_units(got["t:house"]) is None
    again = rooftop_units(_place(fps)["t:box"])
    assert np.array_equal(again.positions, units.positions)  # the same on every build


def test_a_mapped_roof_is_a_canopy_on_columns_over_pump_islands():
    lane = shapely.LineString([(-4.0, 20.0), (-4.0, 80.0)]).buffer(2.5)  # under the canopy
    roof = _fp("t:roof", _rect(-17, 40, 34, 12), {"building": "roof"})
    rep: dict[str, int] = {}
    fuel = [(np.array([0.0, 60.0]), {"amenity": "fuel", "name": "Gas and Go"})]
    got = _place([roof], paved=lane, report=rep, shops=fuel)
    b = got["t:roof"]  # not dropped for the lane under it
    assert rep["canopies"] == 1 and b.canopy is not None and not b.collide and not b.doors
    cn = b.canopy
    assert len(cn.islands) == 3 and len(cn.columns) == 6 and len(cn.pumps) == 3  # 4 less 1
    assert not any(lane.buffer(0.3).contains(shapely.Point(c[0], c[2])) for c in cn.columns)
    m = b.mesh
    assert m is not None and m.vertex_count > 0
    y = m.positions[:, 1]
    assert y.max() == b.eave_y and b.eave_h >= 4.9
    # Open underneath: no wall between the ground and the deck except columns and pumps.
    wide = np.ptp(m.positions[m.triangles][..., 0], axis=1) > 3.0
    assert m.positions[m.triangles][wide][..., 1].min() >= b.eave_y - DECK_M - 1e-6
    walls = canopy_collision(b)
    assert walls.vertex_count == 24 * 9
    hidden = [bm for bm in building_meshes([b]) if bm.collision]
    assert len(hidden) == 1 and hidden[0].name.startswith("1WALL_bld_")
    assert rooftop_units(b) is None


def test_scene_gets_sign_and_rooftop_meshes():
    fps = [_fp("t:1", _rect(-30, 40, 60, 9), peak_m=5.6)]
    b = list(_place(fps, shops=SHOPS).values())
    scene = Scene("t", texture_factory=lambda n: Texture(n, b"x"))
    scene.textures["dm_buildings.dds"] = Texture("dm_buildings.dds", b"x")
    building_scene(scene, b)
    got = add_storefronts(scene, b)
    names = [n.name for n in scene.nodes]
    assert got["signs"] == 3 and got["units"] >= 1
    assert "storesigns_000" in names and "rooftops_000" in names
    assert not any(n[0].isdigit() for n in names if n.startswith(("storesigns", "rooftops")))
    assert "dm_storesigns.dds" in scene.textures
    assert [m.name for m in scene.materials].count("dm_storesigns") == 1
    assert add_storefronts(Scene("e", texture_factory=lambda n: Texture(n, b"x")), []) == {
        "signs": 0, "units": 0, "vertices": 0}  # fmt: skip


def test_shops_query_and_parse():
    q = build_shops_query([(43.0, -80.0, 43.1, -79.9)])
    assert 'nwr["shop"]' in q and "fuel" in q and "out center tags" in q
    payload = {"elements": [
        {"type": "node", "lat": 43.05, "lon": -79.95, "tags": {"shop": "bakery", "name": "A"}},
        {"type": "way", "center": {"lat": 43.06, "lon": -79.96}, "tags": {"amenity": "fuel"}},
        {"type": "node", "lat": 43.05, "lon": -79.95, "tags": {"shop": "vacant"}},
        {"type": "node", "lat": 43.05, "lon": -79.95, "tags": {"highway": "bus_stop"}},
        {"type": "way", "tags": {"shop": "bakery"}},
    ]}  # fmt: skip
    got = parse_shops(payload)
    assert [(round(lon, 2), round(lat, 2)) for lon, lat, _ in got] == [(-79.95, 43.05),
                                                                       (-79.96, 43.06)]
    assert got[1][2] == {"amenity": "fuel"}


def test_inside_a_free_roam_box_nothing_is_too_far():
    far = _fp("t:far", _rect(-10, 500, 20, 15), {"building": "retail"}, peak_m=5.0)
    assert not _place([far])
    assert "t:far" in _place([far], inside=shapely.box(-600, -600, 600, 600))


def test_a_strip_plaza_front_is_cut_into_units_by_piers():
    s = _place([_fp("t:1", _rect(-30, 40, 60, 9), peak_m=5.6)], shops=SHOPS)["t:1"]
    piers = pilasters(s)
    assert piers is not None
    # 60 m: eight units, a stack of blocks (storeys) at each of the seven walls between them.
    cx = np.unique(piers.positions.reshape(-1, 24, 3)[..., 0].mean(axis=1).round(3))
    assert np.allclose(sorted(cx), np.arange(-22.5, 23, 7.5), atol=0.01)
    assert piers.positions[:, 2].min() < 40.0 < piers.positions[:, 2].max() + 0.05  # proud
    # Each sign hangs inside one unit, between two piers.
    q = store_signs([s], sign_names([s])).positions.reshape(-1, 4, 3)
    for quad in q:
        lo, hi = quad[:, 0].min(), quad[:, 0].max()
        assert not any(lo < x < hi for x in cx)
    one = {"building": "retail", "shop": "supermarket", "name": "Fresh Acres"}
    assert pilasters(_place([_fp("t:b", _rect(-40, 60, 80, 50), one, peak_m=8.0)])["t:b"]) is None


def test_a_store_opens_on_its_parking_lot_not_on_the_nearer_street():
    tags = {"building": "retail", "shop": "hardware", "name": "Nuts and Bolts"}
    box_ = _fp("t:box", _rect(-20, 30, 40, 30), tags, peak_m=7.0)  # the road is at z = 0
    street = _place([box_])["t:box"]
    assert street.front_normal[1] < -0.9  # towards the road
    lot = shapely.box(-40, 61, 40, 120)  # behind it
    b = _place([box_], lots=[lot])["t:box"]
    assert b.front_normal[1] > 0.9 and sum(b.ground_edges) == 1
    q = store_signs([b], sign_names([b])).positions
    assert np.allclose(q[:, 2], 60.0 + 0.06)  # the sign hangs on the lot side
    away = shapely.box(70, 30, 120, 60)  # somebody else's: unchanged
    assert _place([box_], lots=[away])["t:box"].front_normal[1] < -0.9


def test_a_big_store_opens_on_the_big_lot_beyond_its_fire_lane():
    tags = {"building": "retail", "shop": "supermarket", "name": "Fresh Acres"}
    store = _fp("t:big", _rect(-40, 60, 80, 50), tags, peak_m=8.0)
    behind = shapely.box(-30, 113, 30, 119)  # a row of stalls right at the back wall
    main = shapely.box(55, 40, 160, 130)  # 15 m of walk and fire lane, then the lot
    b = _place([store], lots=[behind, main])["t:big"]
    assert b.front_normal[0] > 0.9 and sum(b.ground_edges) == 1
    # A main street's shop, its back on a lot: the street stays the front.
    shop = _fp("t:s", _rect(-6, 9, 12, 20), {"building": "retail", "shop": "books"}, peak_m=7.0)
    assert _place([shop], lots=[shapely.box(-30, 30, 30, 80)])["t:s"].front_normal[1] < -0.9


def test_a_roof_away_from_any_fuel_station_is_a_shelter_without_pumps():
    roof = _fp("t:roof", _rect(-6, 40, 12, 8), {"building": "roof"})
    b = _place([roof], shops=[(np.array([300.0, 300.0]), {"amenity": "fuel"})])["t:roof"]
    assert len(b.canopy.pumps) == 0 and not b.canopy.islands and len(b.canopy.columns) == 4
    assert b.eave_h < 4.0 and b.canopy.deck_m < DECK_M
    near = _place([roof], shops=[(np.array([0.0, 60.0]), {"amenity": "fuel"})])["t:roof"]
    assert len(near.canopy.pumps) >= 1 and near.eave_h >= 4.9


def test_a_two_storey_shop_has_brick_and_windows_upstairs():
    from driftmaps.ac.building_textures import WINDOWED

    tags = {"building": "retail"}
    for k in range(12):
        row = _place([_fp(f"t:r{k}", _rect(-8, 30, 16, 20), tags, peak_m=7.5)])[f"t:r{k}"]
        assert row.wall_style in WINDOWED and row.ground_style == "storefront"
    low = {_place([_fp(f"t:l{k}", _rect(-8, 30, 16, 20), tags, peak_m=5.0)])[f"t:l{k}"].wall_style
           for k in range(30)}  # fmt: skip
    assert low & {"eifs_light", "eifs_tan"}  # single-storey plazas keep their plain fronts


def test_stores_take_no_house_out_of_the_budget():
    houses = [_fp(f"t:h{k}", _rect(-150 + 20 * k, 100, 12, 9), {"building": "house"}, peak_m=7.0)
              for k in range(12)]  # fmt: skip
    store = _fp("t:s", _rect(-30, 150, 60, 40), {"building": "retail"}, peak_m=6.0)
    probe = place_buildings(houses, PROJ, _road(), _flat, seed="t")
    o = BuildingOptions(budget_bytes=sum(b.mesh.vertex_count * 44 + b.mesh.triangle_count * 6
                                         for b in probe[:6]) + 200)  # fmt: skip
    alone = _place(houses, options=o)
    both = _place([*houses, store], options=o)
    assert "t:s" in both and 0 < len(alone) < 12
    assert set(alone) == set(both) - {"t:s"}


def test_a_small_nameless_building_inside_a_parking_lot_is_an_open_shelter():
    lot = shapely.box(-60, 30, 60, 120)
    corral = _fp("t:c", _rect(-6, 70, 12, 5), peak_m=2.8)
    fuel = [(np.array([0.0, 60.0]), {"amenity": "fuel"})]
    b = _place([corral], lots=[lot], shops=fuel)["t:c"]
    assert b.canopy is not None and len(b.canopy.columns) == 4 and len(b.canopy.pumps) == 0
    assert b.eave_h <= 3.0 and not b.collide
    assert _place([corral])["t:c"].canopy is None  # no lot around it: as before
    kiosk = [(np.array([0.0, 72.0]), {"shop": "kiosk", "name": "Keys"})]
    assert _place([corral], lots=[lot], shops=kiosk)["t:c"].canopy is None
    edge = _fp("t:e", _rect(-6, 122, 12, 5), peak_m=2.8)  # beside the lot, not in it
    assert _place([edge], lots=[lot])["t:e"].canopy is None


def test_shops_under_flats_have_a_storefront_with_their_names():
    fps = [_fp("t:flats", _rect(-30, 10, 60, 14), peak_m=24.0)]
    bare = _place(fps, areas=[(shapely.box(-200, 5, 200, 60), {"landuse": "retail"})])["t:flats"]
    assert bare.use == "apartments" and bare.ground_style is None  # no shop known: none invented
    shops = [(p - [0.0, 28.0], t) for p, t in SHOPS]
    b = _place(fps, shops=shops)["t:flats"]
    assert b.use == "apartments" and b.ground_style == "storefront" and sum(b.ground_edges) == 1
    assert sign_names([b]) == ("Cuts", "Maple Bakery", "Pho Ninety Nine")
    assert pilasters(b) is None


def test_a_corner_shop_opens_on_both_streets():
    tags = {"building": "retail", "shop": "books", "name": "Second Story"}
    shop = _fp("t:c", _rect(-8, 9, 16, 14), tags, peak_m=7.0)  # the road is at z = 0
    assert sum(_place([shop])["t:c"].ground_edges) == 1
    side = np.array([[18.0, 0.0], [18.0, 120.0]])
    assert sum(_place([shop], roads=[side])["t:c"].ground_edges) == 2


def test_a_store_is_as_tall_as_most_of_its_roof_not_its_highest_point():
    row = _fp("t:1", _rect(-30, 40, 60, 15), peak_m=22.0)
    low = lambda xz: np.where(xz[:, 0] > 25.0, 21.0, 7.5)  # noqa: E731  (a lift shaft)
    got = _place([row], shops=SHOPS, canopy=low)["t:1"]
    assert got.use == "retail" and got.eave_h < 9.0
    tall = lambda xz: np.where(xz[:, 0] > 0.0, 21.0, 7.5)  # noqa: E731  (half of it flats)
    assert _place([row], shops=SHOPS, canopy=tall)["t:1"].use == "apartments"


def test_a_large_nameless_block_four_storeys_high_is_no_house():
    from driftmaps.geometry.buildings import BuildingOptions, _by_roof

    o = BuildingOptions()
    fp = _fp("t:1", _rect(0, 40, 30, 20))
    flat, gable = np.full(200, 12.5), np.linspace(5.0, 11.0, 200)
    assert _by_roof(fp, 600.0, True, flat, o).kind == "apartments"
    assert _by_roof(fp, 600.0, True, np.full(200, 9.0), o).kind == "apartments"  # a flat top
    assert _by_roof(fp, 600.0, True, gable, o) is fp  # a big house
    assert _by_roof(fp, 600.0, True, np.full(200, 6.5), o).roof_shape == "flat"
    assert _by_roof(fp, 600.0, False, flat, o) is fp  # in the country: a barn or silo
    assert _by_roof(fp, 200.0, True, flat, o) is fp
    club = _fp("t:2", _rect(0, 40, 30, 20), {"name": "Old Mill Club"})
    assert _by_roof(club, 600.0, True, flat, o) is club


def test_shops_side_by_side_wear_different_walls():
    fps = [_fp(f"t:{i}", _rect(-60 + 9 * i, 12, 9, 15), peak_m=8.0) for i in range(12)]
    shops = [(np.array([-55.5 + 9 * i, 14.0]), {"shop": "books", "name": f"Shop {i}"})
             for i in range(12)]  # fmt: skip
    got = _place(fps, shops=shops)
    walls = [got[f"t:{i}"].wall_style for i in range(12)]
    assert all(a != b for a, b in zip(walls[:-1], walls[1:], strict=True)) and len(set(walls)) >= 4
    fps[3].tags.update({"building": "retail", "building:colour": "red"})
    fps[4].tags.update({"building": "retail", "building:colour": "red"})
    got = _place(fps, shops=shops)
    assert got["t:3"].wall_style == got["t:4"].wall_style  # as mapped


def test_piers_stop_at_the_shop_floor_of_a_tall_store():
    def pier_top(peak_m):
        tags = {"building": "retail"}
        b = _place([_fp("t:s", _rect(-30, 40, 60, 9), tags, peak_m=peak_m)], shops=SHOPS)["t:s"]
        got = pilasters(b)  # none under upper floors: each shop has a drawn front of its own
        return 0.0 if got is None else got.positions[:, 1].max() - b.ground_y

    assert pier_top(6.0) > 5.0
    assert pier_top(12.0) < 4.0


def test_a_building_reaching_a_little_into_the_street_is_trimmed_not_lost():
    # The drivable edge is at z = 4: a small house 0.6 m into it, one half on the road.
    near, on = _rect(-6, 3.4, 12, 10), _rect(40, -4, 12, 12)
    around = [_fp(f"t:{i}", _rect(-150 + 14 * i, 40, 10, 9), peak_m=7.0) for i in range(20)]
    got = _place([_fp("t:near", near, peak_m=7.0), _fp("t:on", on, peak_m=7.0), *around])
    assert "t:on" not in got
    ring = got["t:near"].ring
    assert ring[:, 1].min() >= 4.0 + BuildingOptions().town_clearance_m - 1e-6
    assert shapely.Polygon(ring).area > 0.75 * 120.0


def _garages(b) -> int:
    return sum(d.style.startswith("garage") for d in b.doors)


def test_an_untyped_row_at_the_sidewalk_among_shops_is_a_main_streets_building():
    # The pavement ends at z = 4; shops across the road, none in the row itself.
    town = [_fp(f"t:{i}", _rect(-150 + 14 * i, 60, 10, 9), peak_m=7.0) for i in range(20)]
    across = [(np.array([x, -10.0]), {"shop": "books", "name": "Books"}) for x in (-9.0, 3.0)]
    far = [(p + [0.0, 150.0], t) for p, t in SHOPS]
    row = _fp("t:row", _rect(-15, 6.5, 30, 11), peak_m=7.5)
    got = _place([row, *town], shops=across)["t:row"]
    assert (got.use, got.ground_style, got.roof.shape) == ("retail", "storefront", "flat")
    assert not got.shops and not _garages(got)  # plain shop windows, no invented name
    tall = lambda xz: np.full(len(xz), 12.5)  # noqa: E731
    big = _fp("t:row", _rect(-20, 6.5, 40, 14))
    got = _place([big, *town], shops=across, canopy=tall)["t:row"]
    assert (got.use, got.ground_style) == ("apartments", "storefront")  # flats over shops
    # Homes: the same row far from any shop, behind front yards, or typed as terrace houses.
    for fp, shops in (
        (row, far),
        (_fp("t:row", _rect(-15, 12, 30, 11), peak_m=7.5), across),
        (_fp("t:row", _rect(-15, 6.5, 30, 11), {"building": "terrace"}, peak_m=7.5), across),
    ):
        home = _place([fp, *town], shops=shops)["t:row"]
        assert home.category in ("house", "townhouse") and home.ground_style is None


def test_a_garage_needs_room_for_a_car_before_it():
    from driftmaps.geometry.drive_photo import Drives

    town = [_fp(f"t:{i}", _rect(-150 + 14 * i, 60, 10, 9), peak_m=7.0) for i in range(20)]

    def row(gap, strips=None):
        def drives(bs):
            return {i: Drives(b.front_normal, strips) for i, b in enumerate(bs)
                    if b.id.startswith("t:r")}  # fmt: skip

        fps = [_fp(f"t:r{i}", _rect(-120 + 40 * i, 4.0 + gap, 30, 11),
                   {"building": "terrace"}, peak_m=7.5) for i in range(6)]  # fmt: skip
        got = _place([*fps, *town], drives=None if strips is None else drives)
        return sum(_garages(got[f.id]) for f in fps)

    assert row(8.0) > 0 and row(2.5) == 0
    wide = tuple((-40.0 * i - 20.0, -40.0 * i + 20.0) for i in range(-4, 5))
    assert row(8.0, wide) > 0 and row(2.5, wide) == 0  # the sidewalk, seen as one wide strip
    lane = ((-106.5, -103.5),)  # a driveway between lawns
    assert row(4.0, lane) > 0 and row(2.5, lane) == 0
    church = _fp("t:ch", _rect(-15, 14, 30, 14), {"building": "church"}, peak_m=9.0)
    assert not _garages(_place([church, *town])["t:ch"])
