"""Which colours and materials a building wears.

**Houses** (`house_palette`, `colour_houses`): a street is one family. Builders put up a street
together from two or three bricks, so every house of a street draws from the same short list,
and the list comes from a hash of the STREET'S NAME: never of the track's name, so a street
looks the same on every map. An `era` steers the draw. No open data gives the building years
here, so the era is read off the street itself: rows of houses or tall two-storey ones close
together are recent ("new"), low ones "older", and houses outside towns "country", where each
was built on its own and there is no street family. ASSUMED mixes, set against street photos of
the test routes (tan and brown brick, stone ground floors, brown-grey roofs).

Street photos are not used for the brick colour: the map service gives points for signs and
poles, not outlines of house walls, and the same wall differs by 60 grey levels between two
cameras (docs/COLOURS.md).

**Large buildings** (`large_use`, `large_wall`, `farm_like`): from the building's OSM tags, then
its name, then the land it stands on, then its shape. OSM's `building:colour` and
`building:material` win where a mapper filled them in.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import shapely

__all__ = [
    "ERAS",
    "HousePalette",
    "USE_WALLS",
    "colour_houses",
    "farm_like",
    "house_palette",
    "large_use",
    "large_wall",
    "street_era",
]


def _u01(*keys: object) -> float:
    h = hashlib.blake2b("|".join(map(str, ("colour", *keys))).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0**64


def _pick(table: Sequence[tuple[str, float]], u: float) -> str:
    acc, total = 0.0, sum(w for _, w in table)
    for name, w in table:
        acc += w / total
        if u < acc:
            return name
    return table[-1][0]


# --------------------------------------------------------------------------------------------
# Houses
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class HousePalette:
    """One house's outside. `wall`, `ground` (the front's ground storey, "" = like the wall) and
    `roof` are styles of `ac.building_textures`; `trim` (window and door trim, eaves), `garage`
    and `door` are plain colour names; `family` names the street's list."""

    family: str
    era: str
    wall: str
    ground: str
    roof: str
    trim: str
    garage: str
    door: str


@dataclass(frozen=True)
class _Family:
    walls: tuple[tuple[str, float], ...]
    grounds: tuple[tuple[str, float], ...]  # "" = the wall goes down to the ground
    roofs: tuple[tuple[str, float], ...]
    trims: tuple[tuple[str, float], ...] = (("cream", 55), ("white", 45))
    garages: tuple[tuple[str, float], ...] = (("white", 40), ("almond", 60))


_BROWN_ROOFS = (("shingle_brown", 60), ("shingle_grey", 25), ("shingle_charcoal", 15))
_GREY_ROOFS = (("shingle_charcoal", 50), ("shingle_grey", 25), ("shingle_black", 25))
FAMILIES: dict[str, _Family] = {
    # The bricks of recent subdivisions: tan, beige and grey-brown on nearly every street.
    "beige": _Family((("brick_buff", 45), ("brick_tan", 35), ("brick_grey", 20)),
                     (("stone_tan", 55), ("", 45)), _BROWN_ROOFS),
    "tan": _Family((("brick_tan", 60), ("brick_taupe", 25), ("brick_buff", 15)),
                   (("stone_tan", 60), ("", 40)), _BROWN_ROOFS),
    "brown": _Family((("brick_umber", 45), ("brick_taupe", 40), ("brick_tan", 15)),
                     (("stone_tan", 40), ("stone", 15), ("", 45)), _BROWN_ROOFS,
                     garages=(("almond", 50), ("brown", 50))),
    # Red brick on a newer street stands among tan and grey-brown neighbours: never all red.
    "red": _Family((("brick_tan", 40), ("brick_red", 25), ("brick_umber", 25),
                    ("brick_pale_red", 10)),
                   (("", 80), ("stone_tan", 20)), _GREY_ROOFS, garages=(("white", 70),
                   ("almond", 30))),
    "grey": _Family((("brick_taupe", 40), ("brick_grey", 38), ("brick_charcoal", 12),
                     ("stucco", 10)), (("stone", 50), ("", 50)), _GREY_ROOFS,
                    trims=(("white", 60), ("black", 40)), garages=(("white", 50),
                    ("charcoal", 50))),
    # Older subdivisions: brick on the front's ground floor under siding, or brick all around.
    "older_brown": _Family((("brick_brown", 45), ("brick_orange", 25), ("siding_cream", 15),
                            ("siding_tan", 15)), (("", 70), ("brick_brown", 30)), _BROWN_ROOFS,
                           trims=(("white", 60), ("brown", 40))),
    "older_red": _Family((("brick_red", 45), ("brick_pale_red", 20), ("siding_white", 20),
                          ("siding_grey", 15)), (("", 60), ("brick_red", 40)), _GREY_ROOFS,
                         trims=(("white", 100),), garages=(("white", 100),)),
    "older_buff": _Family((("brick_buff", 45), ("brick_tan", 25), ("siding_white", 15),
                           ("siding_tan", 15)), (("", 70), ("brick_buff", 30)), _GREY_ROOFS),
}  # fmt: skip
ERAS: dict[str, tuple[tuple[str, float], ...]] = {
    "new": (("tan", 42), ("brown", 26), ("beige", 18), ("grey", 4), ("red", 10)),
    "older": (("older_brown", 38), ("older_red", 34), ("older_buff", 28)),
}
_COUNTRY = _Family(
    (("siding_white", 20), ("brick_red", 20), ("siding_cream", 12), ("siding_grey", 12),
     ("brick_brown", 12), ("brick_buff", 8), ("stone", 8), ("siding_tan", 5),
     ("board_white", 3)), (("", 100),),
    (("shingle_charcoal", 36), ("shingle_grey", 22), ("shingle_brown", 20), ("shingle_black", 14),
     ("metal_charcoal", 4), ("metal_grey", 2), ("metal_green", 2)),
)  # fmt: skip
_DOORS = (("black", 35), ("brown", 25), ("white", 25), ("burgundy", 15))


def house_palette(street: str, house: str, era: str = "new", group: str = "") -> HousePalette:
    """The palette of the house `house` (a stable id) on `street` (its name, or any stable
    block id when it has none). `era`: "new", "older" or "country". Houses of one `group` (a
    row, semi-detached halves) get the same colours. The same arguments always give the same
    palette, on any track."""
    who = group or house
    if era in ERAS:
        name = _pick(ERAS[era], _u01(street, "family"))
        fam = FAMILIES[name]
        roof = _pick(fam.roofs, _u01(street, "roof"))  # a street is roofed alike
        if _u01(street, who, "own roof") < 0.25:
            roof = _pick(fam.roofs, _u01(street, who, "roof"))
    else:
        name, fam = "country", _COUNTRY
        roof = _pick(fam.roofs, _u01(street, who, "roof"))
    wall = _pick(fam.walls, _u01(street, who, "wall"))
    ground = _pick(fam.grounds, _u01(street, who, "ground"))
    if wall.startswith("brick") and ground.startswith("brick"):
        ground = ""  # brick over another brick is not a thing
    return HousePalette(name, era, wall, "" if ground == wall else ground, roof,
                        _pick(fam.trims, _u01(street, who, "trim")),
                        _pick(fam.garages, _u01(street, who, "garage")),
                        _pick(_DOORS, _u01(street, who, "door")))  # fmt: skip


def street_era(eaves: Sequence[float], rows: int, town: bool) -> str:
    """The era of a street from its houses' wall heights (m) and its number of row houses."""
    if not town:
        return "country"
    if rows or not len(eaves):
        return "new"
    return "older" if float(np.median(eaves)) < 4.4 else "new"


def colour_houses(
    buildings: Sequence, streets: Sequence[tuple[str, np.ndarray]], front_m: float = 60.0
) -> dict[str, HousePalette]:
    """Give the houses among `buildings` (`geometry.buildings.Building`: `wall_style`,
    `roof_style`, `ground_style`, `ground_edges`, `palette` are set) their street's colours.
    `streets`: (name, XZ polyline). Returns each house's palette by its id."""
    houses = [b for b in buildings if b.category in ("house", "townhouse") and b.kind not in
              ("church", "chapel")]  # fmt: skip
    lines = [(k, shapely.LineString(xz)) for k, xz in streets if len(xz) >= 2]
    tree = shapely.STRtree([ln for _, ln in lines]) if lines else None
    at: dict[str, list] = {}
    for b in houses:
        key = ""
        if tree is not None:
            p = _before_front(b)  # the street it faces, not one it backs onto
            i = int(tree.nearest(p))
            if lines[i][1].distance(p) <= front_m:
                key = lines[i][0]
        at.setdefault(key, []).append(b)
    out: dict[str, HousePalette] = {}
    for key, group in at.items():
        for town in (True, False):
            some = [b for b in group if b.town == town]
            if not some:
                continue
            rows = sum(b.category == "townhouse" for b in some)
            era = street_era([b.eave_h for b in some], rows, town)
            for b in some:
                p = house_palette(key or b.id, b.id, era)
                out[b.id] = b.palette = p
                b.wall_style = p.wall
                if b.roof_style != "flat_membrane":
                    b.roof_style = p.roof
                b.ground_style, b.ground_edges = None, None
                if p.ground and b.eave_h >= 4.6 and b.front_edge is not None:
                    b.ground_style = p.ground
                    b.ground_edges = _front_walls(b)
    return out


def _before_front(b) -> shapely.Point:
    """A point 8 m in front of the front wall (the centroid of a house without one)."""
    if b.front_edge is None:
        return b.polygon.centroid
    p, q = b.ring[b.front_edge], b.ring[(b.front_edge + 1) % len(b.ring)]
    d = (q - p) / max(float(np.linalg.norm(q - p)), 1e-9)
    return shapely.Point(0.5 * (p + q) + 8.0 * np.array([-d[1], d[0]]))


def _front_walls(b) -> tuple[bool, ...]:
    """The walls that face the street, bays and recesses included."""
    d = np.roll(b.ring, -1, axis=0) - b.ring
    n = np.stack([-d[:, 1], d[:, 0]], axis=1)
    n /= np.maximum(np.linalg.norm(d, axis=1), 1e-12)[:, None]
    return tuple(bool(v) for v in n @ n[b.front_edge] >= 0.8)


# --------------------------------------------------------------------------------------------
# Large buildings
# --------------------------------------------------------------------------------------------

_HEALTH = frozenset({"hospital", "clinic", "doctors", "dentist", "health_post"})
_HEALTH_NAME = re.compile(r"\b(hospital|medical|clinic|health|treatment|rehab\w*)\b", re.I)
_CARE = frozenset({"social_facility", "nursing_home", "retirement_home"})
_HALLS = frozenset({"sports_centre", "ice_rink", "stadium", "swimming_pool", "fitness_centre"})
_STATIONS = frozenset({"fire_station", "police", "ambulance_station"})
# Use -> wall styles. "health", "worship", "hall", "parking" and "care" are decided here; the
# others also by `geometry.buildings._use`.
USE_WALLS: dict[str, tuple[tuple[str, float], ...]] = {
    "health": (("panel_glass", 45), ("precast_ribbon", 40), ("curtain_wall", 15)),
    "care": (("brick_taupe", 40), ("brick_tan", 40), ("brick_brown", 20)),
    "worship": (("brick_brown", 35), ("brick_tan", 35), ("stone", 30)),
    "hall": (("metal_panel", 50), ("precast", 30), ("steel_white", 20)),
    "parking": (("parking_deck", 100),),
    "office": (("precast_ribbon", 45), ("panel_glass", 35), ("curtain_wall", 20)),
    "institutional": (("institutional_buff", 55), ("institutional_red", 35),
                      ("precast_ribbon", 10)),
    "apartments": (("brick_tan", 28), ("brick_taupe", 28), ("brick_grey", 24),
                   ("brick_red", 10), ("brick_brown", 10)),
}  # fmt: skip
TOWER_WALLS = (("apartment_light", 60), ("apartment_brick", 40))  # apartments of 6+ storeys
TOWER_M = 17.0


def large_use(
    tags: Mapping[str, str], kind: str, around: Mapping[str, str] | None, area: float,
    depth_m: float, eave_h: float,
) -> str:  # fmt: skip
    """The use of a large building where its tags, name, land or shape settle it, else ""
    (`geometry.buildings._use` goes on with its own rules)."""
    a = around or {}
    amenity, name = tags.get("amenity", ""), tags.get("name", "")
    if amenity == "parking" or kind in ("parking", "garages") or tags.get("parking"):
        return "parking"
    if kind == "hospital" or amenity in _HEALTH or tags.get("healthcare"):
        return "health"
    if amenity in _CARE or tags.get("social_facility"):
        return "care"
    if amenity == "place_of_worship" or kind in ("church", "cathedral", "mosque", "temple",
                                                  "synagogue", "chapel"):  # fmt: skip
        return "worship"
    if tags.get("leisure") in _HALLS or kind in ("sports_hall", "sports_centre", "stadium"):
        return "hall"
    if amenity in _STATIONS or kind == "fire_station":
        return "institutional"
    if _HEALTH_NAME.search(name):
        return "health"
    typed = kind not in ("yes", "public", "civic", "commercial", "") or tags.get("shop")
    if typed or tags.get("office"):
        return ""
    if a.get("amenity") in _HEALTH or a.get("healthcare"):
        return "health"
    # Nothing says what it is, nor what it stands on: deep, several storeys and big is an
    # office or public building (apartment blocks are 18-25 m deep).
    if not a and not amenity and area >= 2000.0 and depth_m >= 30.0 and eave_h >= 7.5:
        return "office"
    return ""


# Mean wall colours to match OSM's `building:colour` against (sRGB).
_COLOURS = {
    "white": (236, 236, 232), "beige": (205, 190, 160), "tan": (190, 165, 130),
    "cream": (225, 214, 186), "brown": (120, 84, 62), "red": (150, 72, 58),
    "maroon": (110, 40, 40), "grey": (150, 150, 148), "gray": (150, 150, 148),
    "lightgrey": (205, 205, 202), "silver": (186, 190, 192), "black": (60, 60, 62),
    "blue": (100, 122, 148), "yellow": (205, 180, 120), "orange": (180, 105, 70),
}  # fmt: skip
WALL_RGB = {
    "eifs_light": (222, 214, 196), "eifs_tan": (196, 176, 146), "brick_buff": (190, 164, 122),
    "brick_tan": (178, 154, 122), "brick_taupe": (146, 126, 108), "brick_grey": (172, 161, 144),
    "brick_red": (134, 82, 68), "brick_brown": (114, 82, 64),
    "brick_umber": (116, 99, 85), "metal_panel": (186, 190, 192),
    "metal_panel_blue": (104, 124, 146), "precast": (184, 180, 170),
    "steel_white": (226, 226, 222), "institutional_buff": (190, 164, 124),
    "institutional_red": (140, 74, 58), "precast_ribbon": (196, 190, 178),
    "panel_glass": (206, 210, 210), "curtain_wall": (70, 104, 112), "stone": (150, 142, 130),
    "apartment_light": (200, 194, 182), "apartment_brick": (150, 116, 94),
}  # fmt: skip
_MATERIAL = {
    "brick": ("brick", "institutional", "apartment_brick"), "glass": ("curtain", "panel_glass"),
    "metal": ("metal", "steel", "panel_glass"), "concrete": ("precast", "apartment_light"),
    "stone": ("stone",), "stucco": ("eifs",), "plaster": ("eifs",),
}  # fmt: skip


def _colour(value: str) -> np.ndarray | None:
    v = value.strip().lower().replace(" ", "").replace("_", "")
    if re.fullmatch(r"#[0-9a-f]{6}", v):
        return np.array([int(v[i : i + 2], 16) for i in (1, 3, 5)], float)
    return np.array(_COLOURS[v], float) if v in _COLOURS else None


def large_wall(
    use: str, tags: Mapping[str, str], key: str, eave_h: float,
    table: Sequence[tuple[str, float]],
) -> str:  # fmt: skip
    """The wall style of a large building: from `table` (its use's styles) by a hash of its
    id, or the nearest to its OSM colour among those that fit its OSM material."""
    if use == "apartments" and eave_h >= TOWER_M:
        table = TOWER_WALLS
    colour = _colour(tags.get("building:colour", "") or tags.get("building:color", ""))
    material = _MATERIAL.get(tags.get("building:material", "").strip().lower())
    names = [n for n, _ in table]
    if material:
        fits = [n for n in WALL_RGB if n.startswith(material)]
        names = [n for n in names if n in fits] or fits
        table = [(n, w) for n, w in table if n in names] or [(n, 1.0) for n in names]
    if colour is not None:
        pool = [n for n in names if n in WALL_RGB] or list(WALL_RGB)
        return min(pool, key=lambda n: float(np.linalg.norm(np.array(WALL_RGB[n]) - colour)))
    return _pick(table, _u01(key, "wall"))


# --------------------------------------------------------------------------------------------
# Barns
# --------------------------------------------------------------------------------------------

_FARM_LAND = frozenset({"farmland", "farmyard", "meadow", "orchard", "vineyard",
                        "greenhouse_horticulture", "animal_keeping"})  # fmt: skip


def farm_like(
    poly: shapely.Polygon, length_m: float, depth_m: float, around: Mapping[str, str] | None,
    farm_share: float | None, named: bool = False,
) -> bool:  # fmt: skip
    """Whether an untyped building in the country can be a barn: open farmland around it
    (`farm_share` of the land cover, None = unknown), a plain rectangle of a barn's size, and no
    name. A hospital or a school at the edge of town passes neither the shape nor the size."""
    if named or not 80.0 <= poly.area <= 2000.0 or depth_m > 32.0:
        return False
    if around and around.get("landuse") not in _FARM_LAND:
        return False  # it stands on a campus, a plaza, an industrial lot
    if poly.area < 0.80 * length_m * depth_m:
        return False
    if around:
        return True
    return farm_share is None or farm_share >= 0.25
