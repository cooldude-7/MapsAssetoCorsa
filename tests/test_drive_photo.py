"""Driveways read from the aerial photo: where they are, and the garages that follow."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry.buildings import ROOF_GABLED, Building, Door, Roof
from driftmaps.geometry.drive_photo import Drives, find_drives
from driftmaps.geometry.house_shapes import plan_shape

HOUSE = shapely.box(-6.0, -20.0, 6.0, -8.0)  # north of a street along X, facing south (+Z)
STREET = (np.array([[-60.0, 4.0], [60.0, 4.0]]), 4.0)
SOUTH = np.array([0.0, 1.0])


def _ring(p: shapely.Polygon) -> np.ndarray:
    return np.asarray(shapely.geometry.polygon.orient(p).exterior.coords)[:-1]


def _photo(*paved: shapely.Geometry):
    """Lawn everywhere but on `paved`."""
    grey = shapely.union_all(paved) if paved else shapely.Polygon()

    def photo(xz: np.ndarray) -> np.ndarray:
        on = shapely.contains_xy(grey, xz[:, 0], xz[:, 1])
        return np.where(on[:, None], [100.0, 100, 100, 108], [80.0, 95, 70, 140])

    return photo


def _find(photo, ring=None, streets=(STREET,), front=SOUTH, walls=None):
    return find_drives([_ring(HOUSE) if ring is None else ring], [front], streets, photo, walls)


def test_the_driveway_is_where_the_photo_is_paved():
    got = _find(_photo(shapely.box(2.0, -9.0, 5.0, 1.0)))[0]
    assert got.out @ SOUTH > 0.99
    mid, width = got.spot(np.zeros(2), np.array([1.0, 0.0]), -6.0, 6.0)
    assert mid == pytest.approx(3.5, abs=0.4) and width == pytest.approx(3.0, abs=0.9)
    mid, _ = got.spot(np.zeros(2), np.array([-1.0, 0.0]), -6.0, 6.0)  # seen from the other end
    assert mid == pytest.approx(-3.5, abs=0.4)
    assert got.spot(np.zeros(2), np.array([1.0, 0.0]), -6.0, 0.0) is None  # the next unit's


def test_a_front_walk_or_a_patio_is_no_driveway():
    walk = shapely.box(-0.5, -9.0, 0.5, 1.0)
    patio = shapely.box(-6.0, -8.0, 6.0, -5.5)
    assert _find(_photo())[0].strips == ()
    assert _find(_photo(walk))[0].strips == ()
    assert _find(_photo(patio))[0].strips == ()


def test_a_corner_house_may_have_its_driveway_on_the_other_street():
    side = (np.array([[20.0, -60.0], [20.0, 60.0]]), 4.0)
    photo = _photo(shapely.box(5.0, -18.0, 17.0, -13.0))
    got = _find(photo, streets=(STREET, side))[0]
    assert got.out @ np.array([1.0, 0.0]) > 0.99 and len(got.strips) == 1
    # Not through the house next door.
    walls = [_ring(HOUSE), _ring(shapely.box(8.0, -20.0, 14.0, -8.0))]
    assert _find(photo, streets=(STREET, side), walls=walls)[0].strips == ()


def test_the_laser_tells_a_driveway_from_a_worn_lawn():
    drive = shapely.box(2.0, -9.0, 5.0, 1.0)
    car = shapely.box(2.5, -6.0, 4.5, -3.2)

    def spring(xz):  # the lawn is hardly green, the old asphalt not quite grey
        on = shapely.contains_xy(drive, xz[:, 0], xz[:, 1])
        return np.where(on[:, None], [100.0, 100, 100, 125], [100.0, 98, 90, 120])

    def lights(xz):
        on = shapely.contains_xy(drive, xz[:, 0], xz[:, 1])
        under = shapely.contains_xy(car, xz[:, 0], xz[:, 1])
        return np.where(under, np.nan, np.where(on, 0.4, 0.9))

    def found(scan):
        return find_drives([_ring(HOUSE)], [SOUTH], (STREET,), spring, scan=scan).get(0)

    scan = SimpleNamespace(patches=lambda places: [SimpleNamespace(lights=lights)] * len(places))
    mid, width = found(scan).spot(np.zeros(2), np.array([1.0, 0.0]), -6.0, 6.0)
    assert mid == pytest.approx(3.5, abs=0.4) and width == pytest.approx(3.0, abs=0.9)
    wrong = found(None).strips  # the photo alone takes the whole lawn for it
    assert sum(b - a for a, b in wrong) > 8.0
    # Without a scan there the photo decides, as before.
    none = SimpleNamespace(patches=lambda places: [None] * len(places))
    assert found(none).strips == wrong


def test_without_a_photo_or_a_street_nothing_is_said():
    assert not _find(lambda xz: np.full((len(xz), 4), np.nan))
    assert not _find(_photo(), streets=())
    assert not _find(_photo(), streets=((np.array([[-60.0, 90.0], [60.0, 90.0]]), 4.0),))


def test_under_a_tree_the_photo_knows_nothing():
    """Leaves read as lawn: no verdict where they may hide a driveway, one where they do not."""

    def crown(x0, x1):
        return lambda xz: np.where((xz[:, 0] > x0) & (xz[:, 0] < x1) & (xz[:, 1] > -7.0), 9.0, 0.0)

    def look(photo, canopy):
        return find_drives([_ring(HOUSE)], [SOUTH], (STREET,), photo, canopy=canopy)

    assert look(_photo(), None)[0].strips == ()
    assert look(_photo(), crown(1.0, 5.0)) == {}  # wide enough for one
    assert look(_photo(), crown(-1.0, 0.2))[0].strips == ()  # too narrow
    eaves = look(_photo(), lambda xz: np.where(xz[:, 1] < -6.5, 5.0, 0.0))
    assert eaves[0].strips == ()  # the house's own height hides nothing
    seen = look(_photo(shapely.box(-5.0, -9.0, -2.0, 1.0)), crown(1.0, 5.0))[0]
    assert len(seen.strips) == 1  # the driveway beside the tree
    seen = look(_photo(shapely.box(1.0, -9.0, 4.0, 1.0)), crown(1.0, 5.0))[0]
    assert len(seen.strips) == 1  # seen between the bare branches


def _house(drives: Drives | None) -> Building:
    ring = _ring(HOUSE)
    out = ring + np.roll(ring, -1, axis=0) - 2 * np.array([0.0, -14.0])
    roof = Roof(ROOF_GABLED, np.array([0.0, -14.0]), np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                6.0, 6.0, 2.5)  # fmt: skip
    return Building(id="way/1", source="osm", kind="house", ring=ring, roof=roof, eave_h=5.5,
                    ground_y=0.0, base_y=-0.3, height_source="", wall_style="brick",
                    roof_style="shingle", road_distance_m=8.0, collide=True, u_offset=0.0,
                    category="house", town=True, front_edge=int(np.argmax(out[:, 1])),
                    drives=drives)  # fmt: skip


@pytest.mark.parametrize("x", [-3.5, 3.5])
def test_the_garage_stands_at_the_driveway(x):
    drives = _find(_photo(shapely.box(x - 1.5, -9.0, x + 1.5, 1.0)))[0]
    for seed in range(6):
        shape = plan_shape(_house(drives), seed=seed)
        gates = [q for q in shape.quads if q.kind.startswith("g:")]
        assert len(gates) == 1
        at = shape.world(0.5 * (gates[0].a0 + gates[0].a1), gates[0].d)
        assert at[0] == pytest.approx(x, abs=1.0)


def test_no_garage_before_a_lawn():
    from driftmaps.build import _garage_fronts

    lawn = _find(_photo())[0]
    for seed in range(6):
        b = _house(lawn)
        shape = plan_shape(b, seed=seed)
        assert not [q for q in shape.quads if q.kind.startswith("g:")]
        assert _garage_fronts(b) == ()


def test_a_double_driveway_is_built_double():
    from driftmaps.build import _garage_fronts

    b = _house(_find(_photo(shapely.box(0.0, -9.0, 5.6, 1.0)))[0])
    b.doors = (Door("garage1_white", 0, np.array([4.4, -8.0]), np.array([2.0, -8.0]), 0.0, 2.3),)
    ((mid, n, width),) = _garage_fronts(b)
    assert n @ SOUTH > 0.99 and mid[1] == pytest.approx(-8.0, abs=0.3)
    assert 4.0 < width < 6.5 and mid[0] == pytest.approx(2.8, abs=0.6)


def test_each_home_of_a_row_has_its_own_driveway_or_none():
    row = _ring(shapely.box(-16.0, -20.0, 16.0, -8.0))
    cars = [shapely.box(9.0, -7.5, 11.6, z) for z in (-5.0,)] + [shapely.box(9.0, -4.0, 11.6, 0.5)]
    got = _find(_photo(shapely.box(-14.0, -9.0, -11.0, 1.0), *cars), ring=row)[0]
    axis = np.array([1.0, 0.0])
    spots = [got.spot(np.zeros(2), axis, a, a + 8.0) for a in (-16.0, -8.0, 0.0, 8.0)]
    assert spots[1] is None and spots[2] is None
    assert spots[0][0] == pytest.approx(-12.5, abs=0.5)
    assert spots[3][0] == pytest.approx(10.3, abs=0.6)


def test_no_driveway_is_inferred_to_a_shed_or_pavilion():
    """Its outline may be tagged like a house's ("yes")."""
    from driftmaps.build import _driveway_footprints

    def house(category, drives=None):
        return SimpleNamespace(polygon=shapely.box(0, 0, 9, 9), kind="yes", category=category,
                               drives=drives, front_normal=None, doors=())  # fmt: skip

    bare = SimpleNamespace(strips=())
    rows = _driveway_footprints([house("house"), house("shed"), house("house", bare)])
    assert [r[1] for r in rows] == ["yes", "shed", "lawn"]
