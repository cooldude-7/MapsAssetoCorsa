"""Street palettes for houses, and what large buildings are and wear (synthetic fixtures)."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.ac.building_textures import STYLES
from driftmaps.geometry import building_colours as bc

NAMES = {s.name for s in STYLES}


def test_every_style_exists():
    walls = {n for f in [*bc.FAMILIES.values(), bc._COUNTRY] for n, _ in f.walls}
    grounds = {n for f in bc.FAMILIES.values() for n, _ in f.grounds if n}
    roofs = {n for f in [*bc.FAMILIES.values(), bc._COUNTRY] for n, _ in f.roofs}
    large = {n for t in [*bc.USE_WALLS.values(), bc.TOWER_WALLS] for n, _ in t}
    assert walls | grounds | roofs | large | set(bc.WALL_RGB) <= NAMES


def test_a_street_is_one_family():
    for era in bc.ERAS:
        for i in range(20):
            street = [bc.house_palette(f"Street {i}", f"way/{k}", era) for k in range(30)]
            assert len({p.family for p in street}) == 1
            assert 1 < len({p.wall for p in street}) <= 4  # varied, but slightly
    streets = {bc.house_palette(f"Street {i}", "way/1").family for i in range(40)}
    assert len(streets) >= 4  # not every street alike


def test_the_palette_is_stable():
    a = bc.house_palette("Example Crescent", "way/7", "new")
    assert a == bc.house_palette("Example Crescent", "way/7", "new")
    row = {bc.house_palette("Example Crescent", f"way/{k}", group="row/1") for k in range(8)}
    assert len(row) == 1


def test_street_era():
    assert bc.street_era([6.0, 5.8, 6.2], 0, True) == "new"
    assert bc.street_era([3.0, 3.2, 5.5], 0, True) == "older"
    assert bc.street_era([3.0], 4, True) == "new"
    assert bc.street_era([6.0], 0, False) == "country"


def house(k, x, z, eave=6.0, town=True):
    ring = np.array([[x, z], [x, z + 10], [x + 12, z + 10], [x + 12, z]], float)
    return SimpleNamespace(
        id=f"way/{k}", category="house", kind="house", town=town, eave_h=eave, ring=ring,
        polygon=shapely.Polygon(ring), front_edge=3, wall_style="", roof_style="shingle_grey",
        ground_style=None, ground_edges=None,
    )  # fmt: skip


def test_colour_houses_by_the_street_in_front():
    streets = [("North Street", np.array([[0, -15], [400, -15]], float)),
               ("South Street", np.array([[0, 30], [400, 30]], float))]  # fmt: skip
    houses = [house(k, 20.0 * k, 0.0) for k in range(15)]
    pal = bc.colour_houses(houses, streets)
    want = {h.id: bc.house_palette("North Street", h.id, "new") for h in houses}
    assert pal == want
    for h in houses:
        assert h.wall_style == pal[h.id].wall and h.roof_style == pal[h.id].roof
        assert (h.ground_style or "") == pal[h.id].ground
        if h.ground_style:
            assert h.ground_edges == (False, False, False, True)


@pytest.mark.parametrize(
    "tags, kind, around, want",
    [
        ({}, "hospital", None, "health"),
        ({"amenity": "clinic"}, "yes", None, "health"),
        ({}, "yes", {"amenity": "hospital"}, "health"),
        ({"name": "Example Treatment Centre"}, "yes", None, "health"),
        ({"amenity": "parking"}, "yes", {"amenity": "hospital"}, "parking"),
        ({"amenity": "place_of_worship"}, "yes", None, "worship"),
        ({"leisure": "sports_centre"}, "yes", None, "hall"),
        ({"amenity": "social_facility"}, "yes", None, "care"),
        ({}, "yes", None, "office"),
        ({}, "warehouse", None, ""),
        ({}, "retail", {"landuse": "retail"}, ""),
        ({}, "school", {"amenity": "school"}, ""),
    ],
)
def test_large_use(tags, kind, around, want):
    assert bc.large_use(tags, kind, around, 5000.0, 45.0, 9.0) == want


def test_large_wall_follows_osm():
    offices = bc.USE_WALLS["office"]
    assert bc.large_wall("office", {"building:material": "glass"}, "a", 12, offices) in (
        "curtain_wall", "panel_glass")  # fmt: skip
    beige = bc.large_wall("retail", {"building:colour": "beige"}, "a", 6,
                          (("eifs_light", 1), ("brick_red", 1)))  # fmt: skip
    assert beige == "eifs_light"
    towers = {bc.large_wall("apartments", {}, str(k), 40.0, bc.USE_WALLS["apartments"])
              for k in range(20)}  # fmt: skip
    assert towers == {"apartment_light", "apartment_brick"}
    health = {bc.large_wall("health", {}, str(k), 20.0, bc.USE_WALLS["health"]) for k in range(40)}
    assert not any(w.startswith(("brick", "barn")) for w in health)


def test_barns_need_a_field_and_a_barns_shape():
    barn = shapely.box(0, 0, 40, 15)
    assert bc.farm_like(barn, 40, 15, None, 0.8)
    assert bc.farm_like(barn, 40, 15, None, None)  # land unknown: the old rule
    assert bc.farm_like(barn, 40, 15, {"landuse": "farmyard"}, 0.0)
    assert not bc.farm_like(barn, 40, 15, None, 0.05)  # no fields around
    assert not bc.farm_like(barn, 40, 15, {"amenity": "hospital"}, 0.8)
    assert not bc.farm_like(barn, 40, 15, None, 0.8, named=True)
    wings = shapely.union(shapely.box(0, 0, 60, 12), shapely.box(0, 0, 12, 30))
    assert not bc.farm_like(wings, 60, 30, None, 0.8)
    assert not bc.farm_like(shapely.box(0, 0, 90, 40), 90, 40, None, 0.8)


def test_red_brick_is_rare_on_new_streets_only():
    red = {"brick_red", "brick_pale_red", "brick_orange", "brick_brown"}

    def reds(era):
        """The share of red or red-brown houses on each of 300 streets."""
        return np.array([np.mean([bc.house_palette(f"Street {i}", f"way/{j}", era).wall in red
                                  for j in range(20)]) for i in range(300)])  # fmt: skip

    new, older = reds("new"), reds("older")
    assert new.mean() < 0.07 and older.mean() > 0.3
    assert np.mean(new > 0.7) < 0.01  # no newer street is all red
    for f, _ in bc.ERAS["new"]:
        for n, _ in bc.FAMILIES[f].walls:  # the others are tan, beige, grey or grey-brown
            if n in bc.WALL_RGB and n not in red:
                r, g, _ = bc.WALL_RGB[n]
                assert r / g < 1.2, n
