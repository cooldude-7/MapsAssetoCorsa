"""House colours chosen elsewhere, as a style of the detailed models.

`style_of` turns a palette, any object with the attributes `wall`, `ground` ("" = like the
wall), `roof`, `trim`, `garage`, `door`, `era` and `family`, into a `HouseStyle`. Materials are
looked up by NAME: the detailed models have their own atlas (`ac.model_textures`), which holds
most of the plain atlas' materials; one it lacks becomes the closest it has, so a new name never
breaks a build.

To use one palette per street, give `HOUSE_PALETTE_OF` in `build.py` a function from a building
to its palette. That is the only place to change.
"""

from __future__ import annotations

from collections.abc import Callable

from driftmaps.ac.model_textures import BANDS, DOOR_DESIGNS, GARAGE_DESIGNS, SWATCHES
from driftmaps.geometry.buildings import Building
from driftmaps.geometry.detail.houses import HouseStyle, PaletteFn

__all__ = ["material", "palette_fn", "style_of"]

_CLOSEST = {
    "stone_tan": "stone_light",
    "siding_brown": "siding_tan",
}
_KIND = {"brick": "brick_tan", "stone": "stone_light", "siding": "siding_cream",
         "board": "board_white", "shingle": "shingle_grey", "metal": "metal_grey"}  # fmt: skip
_TRIM = {"black": "trim_black"}
_DOOR = {"brown": "wood"}
# What the family stands for in the models' own terms: entrances, piers, chimneys, dormers.
# (families of `building_colours.FAMILIES`; the others are "brick00")
_ERA = {"older": "older", "country": "country"}
_ESTATE = ("tan", "brown")  # recent streets of tan or brown brick have the stone entrances


def material(name: str) -> str:
    """The wall band of the detailed atlas for a material name of the plain one."""
    if name in BANDS:
        return name
    return _CLOSEST.get(name) or _KIND.get(name.split("_")[0], "stucco")


def style_of(p: object) -> HouseStyle:
    """The house style of a palette."""
    wall = material(p.wall)
    ground = material(p.ground) if p.ground else wall
    era = _ERA.get(p.era) or ("estate" if p.family in _ESTATE else "brick00")
    trim = p.trim if p.trim in SWATCHES else "white"
    dark = p.trim == "black"
    door = _DOOR.get(p.door, p.door)
    return HouseStyle(
        front=ground,
        front_upper=wall,
        side=wall,
        side_upper=wall,
        gable=wall,
        trim=trim,
        frame="black" if dark else "white",
        fascia=_TRIM.get(trim, trim) if _TRIM.get(trim, trim) in SWATCHES else trim,
        garage=p.garage if p.garage in GARAGE_DESIGNS else "white",
        door=door if door in DOOR_DESIGNS else "black",
        era=era,
        tower=(ground if ground.startswith("stone") else "stone_light") if era == "estate" else "",
    )


def palette_fn(palette_of: Callable[[Building], object | None] | None) -> PaletteFn | None:
    """`palette_of` for `houses.street_styles`: a function from a building to its palette
    (None: the models choose) made into one that gives styles."""
    if palette_of is None:
        return None

    def style(b: Building) -> HouseStyle | None:
        p = palette_of(b)
        return None if p is None else style_of(p)

    return style
