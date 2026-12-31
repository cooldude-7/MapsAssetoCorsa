"""Wall colours read off street photos (`geometry.wall_photos`): made-up cameras and pictures."""

from __future__ import annotations

import math

import numpy as np
import shapely

from driftmaps.geo.street_photos import StreetPhoto, project
from driftmaps.geometry.buildings import ROOF_FLAT, Building, Roof
from driftmaps.geometry.wall_photos import (
    WallColour,
    _choose,
    _even_out,
    nearest_style,
    paint_walls,
    pick_points,
    to_lab,
    wall_colours,
)

RED, WHITE = (140, 72, 60), (225, 224, 218)
RGB = {"brick_red": np.array([138.0, 74, 62]), "brick_buff": np.array([190.0, 165, 125]),
       "render_white": np.array([222.0, 221, 214]), "render_grey": np.array([140.0, 142, 143]),
       "render_charcoal": np.array([62.0, 63, 66])}  # fmt: skip


def _shop(bid: str, x0: float, x1: float, style: str = "brick_buff") -> Building:
    """A two-storey shop north of the camera, its front 12 m away."""
    ring = np.asarray(shapely.orient_polygons(
        shapely.box(x0, -24.0, x1, -12.0), exterior_cw=True).exterior.coords)[:-1]  # fmt: skip
    if shapely.LinearRing(ring).is_ccw:
        ring = ring[::-1]
    roof = Roof(ROOF_FLAT, np.array([0.5 * (x0 + x1), -18.0]), np.array([1.0, 0.0]),
                np.array([0.0, 1.0]), 0.5 * (x1 - x0), 6.0, 0.0)  # fmt: skip
    return Building(id=bid, source="t", kind="retail", ring=ring, roof=roof, eave_h=8.0,
                    ground_y=100.0, base_y=99.5, height_source="t", wall_style=style,
                    roof_style="flat_membrane", road_distance_m=8.0, collide=False,
                    category="commercial", use="retail", ground_style="storefront")  # fmt: skip


def _photo(pid: str, drive: str) -> StreetPhoto:
    """Level, looking north (camera x = east, y = down)."""
    return StreetPhoto(pid, 0.0, 0.0, "perspective", (0.6, 0.0, 0.0), 1024, 768,
                       (math.pi / 2, 0.0, 0.0), drive)  # fmt: skip


def _picture(left, right, road: float = 120.0) -> np.ndarray:
    img = np.empty((768, 1024, 3), np.uint8)
    img[:, :512], img[:, 512:] = left, right
    img[400:] = road
    return img


def test_a_level_camera_sees_straight_ahead_in_the_middle():
    x, y, ok = project(_photo("a", "d"), np.array([[0.0, 10.0, 0.0], [2.0, 10.0, 1.0],
                                                  [0.0, -10.0, 0.0]]))  # fmt: skip
    assert ok[:2].all() and not ok[2]  # nothing behind it
    assert np.allclose((x[0], y[0]), 0.5) and x[1] > 0.5 and y[1] < 0.5


def test_walls_take_the_colour_two_photos_agree_on():
    shops = [_shop("t:l", -9.0, -0.5), _shop("t:r", 0.5, 9.0)]
    photos = [_photo("a", "one"), _photo("b", "one"), _photo("c", "two")]
    at = np.array([[-0.4, 0.0], [0.4, 0.0], [0.0, 0.5]])
    pics = {"a": _picture(RED, WHITE), "b": _picture(RED, WHITE), "c": _picture(RED, WHITE)}
    got = wall_colours(shops, photos, at, lambda ps: {p.id: pics[p.id] for p in ps})
    assert set(got) == {0, 1} and got[0].photos >= 2
    assert got[0].lab[1] > 8 > abs(got[1].lab[1])  # red and neutral
    assert got[1].lab[0] > got[0].lab[0] + 20  # and much lighter
    stats = paint_walls(shops, got, RGB)
    assert shops[0].wall_style == "brick_red" and shops[1].wall_style == "render_white"
    assert stats == {"measured": 2, "changed": 2}
    assert shops[1].mesh is None and len(shops[1].wall_u0) == 4  # its windows fit the new wall


def test_the_shops_of_a_row_are_measured_one_by_one():
    b = _shop("t:row", -9.0, 9.0)
    b.ground_edges = tuple(bool(np.allclose(b.ring[[i, (i + 1) % 4], 1], -12.0)) for i in range(4))
    i = b.ground_edges.index(True)
    p, q = b.ring[i], b.ring[(i + 1) % 4]
    mid = 0.5 * (p + q)
    b.row = ((p, mid, "brick_tan"), (mid, q, "brick_tan"))
    photos, at = [_photo("a", "one"), _photo("b", "two")], np.array([[-0.4, 0.0], [0.4, 0.0]])
    got = wall_colours([b], photos, at, lambda ps: {p.id: _picture(RED, WHITE) for p in ps})
    assert set(got) == {1, 2}
    paint_walls([b], got, RGB)
    west = {min(p[0], q[0]): s for p, q, s in b.row}
    assert west == {-9.0: "brick_red", 0.0: "render_white"}


def test_a_wall_the_map_describes_keeps_its_style():
    shop = _shop("t:l", -9.0, 9.0)
    shop.wall_tagged = True
    got = {0: WallColour(to_lab(RED), 3, 0.6)}
    assert paint_walls([shop], got, RGB)["changed"] == 0 and shop.wall_style == "brick_buff"


def test_a_wall_brighter_than_any_paint_is_not_believed():
    shops = [_shop("t:l", -9.0, -0.5), _shop("t:r", 0.5, 9.0)]
    photos, at = [_photo("a", "one"), _photo("b", "one")], np.array([[-0.4, 0.0], [0.4, 0.0]])
    pic = _picture((60, 60, 60), (250, 250, 250), road=50.0)  # against the light
    got = wall_colours(shops, photos, at, lambda ps: {p.id: pic for p in ps})
    assert 1 not in got


def test_the_sky_where_a_wall_should_be_is_not_its_colour():
    shops = [_shop("t:l", -9.0, 9.0)]
    photos, at = [_photo("a", "one"), _photo("b", "one")], np.array([[-0.4, 14.0], [0.4, 14.0]])
    wall = _picture(RED, RED)
    wall[:200] = WHITE  # the sky, seen above the eaves
    got = wall_colours(shops, photos, at, lambda ps: {p.id: wall for p in ps})
    assert nearest_style(got[0].lab, tuple(RGB), RGB) == "brick_red"
    # The building is lower than the map says, or a tree stands in front: one colour all over.
    sky = _picture(WHITE, WHITE)
    assert not wall_colours(shops, photos, at, lambda ps: {p.id: sky for p in ps})


def test_no_picture_and_a_wall_behind_another_building_tell_nothing():
    front, hidden = _shop("t:f", -9.0, 9.0), _shop("t:h", -4.0, 4.0)
    hidden.ring = hidden.ring - np.array([0.0, 14.0])
    photos, at = [_photo("a", "one"), _photo("b", "one")], np.array([[0.0, 0.0], [0.5, 0.0]])
    assert wall_colours([front, hidden], photos, at, lambda ps: {}) == {}
    got = wall_colours([front, hidden], photos, at,
                       lambda ps: {p.id: _picture(RED, RED) for p in ps})  # fmt: skip
    assert set(got) == {0}


def test_photos_asked_for_stand_near_buildings():
    pts = [(f"p{i}", 0.0, 0.0, 0.0) for i in range(40)]
    xz = np.concatenate([np.zeros((20, 2)) + 1.0, np.full((20, 2), 900.0)])
    ids = pick_points(pts, xz, [_shop("t:1", -9.0, 9.0)])
    assert ids and all(int(i[1:]) < 20 for i in ids) and len(ids) <= 12  # not all of one spot


def test_a_dark_neutral_wall_is_charcoal_not_brick():
    assert nearest_style(to_lab((60, 62, 66)), list(RGB), RGB) == "render_charcoal"
    assert nearest_style(to_lab((150, 78, 62)), list(RGB), RGB) == "brick_red"


def test_the_build_paints_the_walls_and_credits_the_photos(monkeypatch):
    from types import SimpleNamespace

    import driftmaps.build as build
    from driftmaps.geo.mapillary import MAPILLARY_ATTRIBUTION, MapillaryError
    from driftmaps.geo.project import LocalProjection

    proj = LocalProjection(43.0, -79.0)
    geo = SimpleNamespace(projection=proj)
    photos = [_photo("a", "one"), _photo("b", "two")]
    photos = [StreetPhoto(p.id, -79.0, 43.0, *list(vars(p).values())[3:]) for p in photos]

    def scenery():
        return SimpleNamespace(buildings=[_shop("t:l", -9.0, 9.0)], building_report={},
                               attributions=[])  # fmt: skip

    options = build.BuildOptions(mapillary_token="made-up")
    monkeypatch.setattr(build, "_route_lonlat", lambda g: np.zeros((2, 2)))
    monkeypatch.setattr(build, "_roof_palette", lambda s: RGB)
    monkeypatch.setattr(build, "photo_points", lambda ll, **k: [(p.id, p.lon, p.lat, 0.0)
                                                                for p in photos])  # fmt: skip
    monkeypatch.setattr(build, "fetch_cameras", lambda ids, **k: photos)
    monkeypatch.setattr(build, "fetch_images", lambda ps, **k: {p.id: _picture(RED, RED)
                                                                for p in ps})  # fmt: skip
    sc = scenery()
    build._wall_colours(geo, options, sc)
    assert sc.buildings[0].wall_style == "brick_red" and sc.building_report["wall_photos"] == 1
    assert sc.attributions == [MAPILLARY_ATTRIBUTION]

    def broken(*a, **k):
        raise MapillaryError("no network")

    monkeypatch.setattr(build, "photo_points", broken)
    sc = scenery()
    build._wall_colours(geo, options, sc)  # the build goes on with the colours it had
    assert sc.buildings[0].wall_style == "brick_buff" and not sc.attributions


def test_a_house_taller_than_the_map_says_is_still_measured():
    """The wall going on above the eave looked like the sky in front of it."""
    shops = [_shop("t:l", -9.0, 9.0)]
    photos, at = [_photo("a", "one"), _photo("b", "one")], np.array([[-0.4, 14.0], [0.4, 14.0]])
    wall = _picture(RED, RED)
    wall[:110] = WHITE  # the sky, 5 m above where the map has the eave
    got = wall_colours(shops, photos, at, lambda ps: {p.id: wall for p in ps})
    assert nearest_style(got[0].lab, tuple(RGB), RGB) == "brick_red"


def test_one_drive_off_its_place_does_not_outvote_two_others():
    """Its photos both show the neighbour's wall: they are hardly more than one witness."""
    shops = [_shop("t:l", -9.0, 9.0)]
    drives = {"a": "off", "b": "off", "c": "two", "d": "three"}
    photos = [_photo(k, d) for k, d in drives.items()]
    at = np.array([[0.1 * i, 0.0] for i in range(4)])
    pics = {k: _picture(*((RED, RED) if d == "off" else (WHITE, WHITE)))
            for k, d in drives.items()}  # fmt: skip
    got = wall_colours(shops, photos, at, lambda ps: {p.id: pics[p.id] for p in ps})
    assert nearest_style(got[0].lab, ("brick_red", "render_white"), RGB) == "render_white"


def test_few_photos_show_many_buildings():
    big, small = [(i, 0, 0, 1.0) for i in range(4)], [(4, 1, 1, 0.2)]
    assert 4 in _choose(big + small, np.ones(2), 3)


def test_red_in_the_shade_is_not_charcoal_and_hardly_any_house_is():
    assert nearest_style(np.array([29.0, 14.0, 3.0]), tuple(RGB), RGB) == "brick_red"
    rgb = {"brick_charcoal": np.array([117, 106, 103]), "brick_taupe": np.array([150, 134, 115])}
    lab = to_lab(0.55 * rgb["brick_charcoal"] + 0.45 * rgb["brick_taupe"])
    assert nearest_style(lab, tuple(rgb), rgb) == "brick_charcoal"
    assert nearest_style(lab, tuple(rgb), rgb, {"brick_charcoal"}) == "brick_taupe"


def test_wet_roads_and_a_snowy_one_leave_the_walls_as_bright_as_they_are():
    """All roads shone, so all walls were dark; and one photo's road was under snow."""
    brick, white = np.array([0.30, 0.24, 0.17]), np.array([0.72, 0.71, 0.66])
    wall = [white if k % 5 == 0 else brick for k in range(40)]
    seen = [
        (k, "one" if i % 2 else "two", i, wall[k] * (0.2 if i == 7 else 0.4), 0.5)
        for i in range(20)
        for k in (2 * i, 2 * i + 1, (2 * i + 2) % 40, (2 * i + 3) % 40)
    ]
    out = _even_out(seen)
    for (k, *_), (_, lab, _) in zip(seen, out, strict=True):
        light = ((lab[0] + 16.0) / 116.0) ** 3 / float(wall[k] @ (0.2126, 0.7152, 0.0722))
        assert abs(math.log(light)) < math.log(1.75)  # as photographed: 2.5, and 5 in the snow
