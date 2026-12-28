"""The two textures of the detailed models (`geometry.detail`): houses, cars, street objects.

Everything is painted here with numpy and Pillow from seeded noise: no photographs, brands or
downloaded art, and the same code always gives the same bytes.

**`dm_house.dds`** (2048 x 4096, BC1): horizontal bands that repeat along u, like the plain
building atlas but four times as sharp: `BAND_U_M` (12 m) across, 85 px a metre. A band holds
`MODULE_M` (3 m) of wall height or roof slope; meshes cut their walls and roofs at 3 m lines so
that v never leaves a band. No windows are painted: they are geometry.

**`dm_parts.dds`** (2048 x 2048, BC1): tiles used once each: windows, doors, garage doors,
fence panels, car faces, and `SWATCHES`, flat colours sampled at their centre.

`band_uv(name)` and `tile_uv(name)` / `swatch_uv(name)` give the texture coordinates.
"""

from __future__ import annotations

import functools

import numpy as np
from PIL import Image, ImageDraw

from driftmaps.ac.building_textures import _BRICK as PLAIN_BRICK
from driftmaps.ac.building_textures import _noise
from driftmaps.ac.model import Texture
from driftmaps.ac.textures import kn5_texture

__all__ = [
    "BANDS",
    "BAND_U_M",
    "HOUSE_TEXTURE",
    "MODULE_M",
    "PARTS_TEXTURE",
    "SWATCHES",
    "TILES",
    "band_uv",
    "house_atlas",
    "model_texture",
    "parts_atlas",
    "swatch_uv",
    "tile_uv",
]

HOUSE_TEXTURE = "dm_house.dds"
PARTS_TEXTURE = "dm_parts.dds"
SEED = 20261228
HOUSE_W, HOUSE_H = 1024, 4096
BAND_U_M = 12.0
MODULE_M = 3.0
PX_M = HOUSE_W / BAND_U_M
PARTS = 2048

# (name, height px, inset px at the top and the bottom), stacked from the top.
_BAND_LIST: tuple[tuple[str, int, int], ...] = (
    *((n, 256, 8) for n in ("brick_red", "brick_brown", "brick_buff", "brick_tan",
                            "stone_light")),
    *((n, 192, 8) for n in ("brick_umber", "brick_grey", "stone")),
    ("brick_taupe", 224, 8),
    *((n, 128, 4) for n in ("brick_charcoal", "brick_orange", "brick_pale_red", "siding_white",
                            "siding_cream", "siding_grey", "siding_tan")),
    *((n, 64, 4) for n in ("siding_blue", "board_white")),
    *((n, 128, 4) for n in ("shingle_charcoal", "shingle_grey", "shingle_brown",
                            "shingle_wood")),
    ("shingle_black", 64, 4),
    ("stucco", 32, 4),
    *((n, 32, 4) for n in ("metal_grey", "metal_charcoal", "metal_green", "metal_red",
                           "metal_blue", "barn_red", "barn_grey", "shed_wood", "steel_white")),
    ("concrete", 32, 4),
)  # fmt: skip
BANDS: dict[str, tuple[int, int, int]] = {}  # name -> (y0, height, inset)
_y = 0
for _n, _h, _i in _BAND_LIST:
    BANDS[_n] = (_y, _h, _i)
    _y += _h
if _y > HOUSE_H:
    raise AssertionError(f"house atlas bands need {_y} px")


def band_uv(name: str) -> tuple[float, float]:
    """(v at the top, v at the bottom) of a band's 3 m; u = metres / `BAND_U_M`."""
    y, h, i = BANDS[name]
    return (y + i) / HOUSE_H, (y + h - i) / HOUSE_H


# --------------------------------------------------------------------------------------------
# Walls and roofs
# --------------------------------------------------------------------------------------------


def _c(*rgb: float) -> np.ndarray:
    return np.array(rgb, np.float64)


def _brick(shape, rng, colours, joint, spread=0.06, inset=8) -> np.ndarray:
    """Running bond: 10 cm courses (30 in 3 m), 18.75 cm bricks, each brick one of `colours`
    with its own tone; light raked joints."""
    h, w = shape
    span = h - 2 * inset
    y = (np.arange(h) - inset + 0.5)[:, None]
    x = (np.arange(w) + 0.5)[None, :]
    course = span / 30.0
    row = np.floor(y / course).astype(int)
    fy = y / course - row
    length = w / 128.0
    xs = x + (row % 2) * length / 2
    col = np.floor(xs / length).astype(int) % 128
    fx = xs / length - np.floor(xs / length)
    r = row % 30
    tone = rng.normal(0.0, spread, (30, 128))
    pick = rng.random((30, 128))
    weights = np.cumsum([c[0] for c in colours])
    which = np.searchsorted(weights / weights[-1], pick)
    cols = np.stack([c[1] for c in colours])
    rgb = cols[np.minimum(which, len(cols) - 1)][r, col] * (1.0 + tone[r, col])[..., None]
    lum = 1.0 + 0.05 * _noise(shape, rng, 0.6) + 0.025 * _noise(shape, rng, 2.4)
    lum = lum - 0.10 * (fy > 0.75)  # the brick's lower edge in shadow
    rgb = rgb * lum[..., None]
    mortar = np.maximum(np.clip((0.16 - fy) / 0.08, 0, 1), np.clip((0.07 - fx) / 0.03, 0, 1))
    mortar = np.broadcast_to(mortar, shape)[..., None] * 0.85
    return rgb * (1 - mortar) + joint * mortar


def _stone(shape, rng, tones, joint, inset=8) -> np.ndarray:
    """Ledgestone veneer: courses of 10, 20 or 30 cm, stones 20-70 cm long."""
    h, w = shape
    span = h - 2 * inset
    unit = span / 30.0
    rgb = np.empty((h, w, 3))
    rows = []
    k = 0
    while k < 30:
        n = int(rng.choice([1, 2, 2, 3]))
        n = min(n, 30 - k)
        rows.append((k, n))
        k += n
    rows = [(rows[-1][0] - 30, rows[-1][1]), *rows, (30, rows[0][1])]
    for k, n in rows:
        y0, y1 = int(round(inset + k * unit)), int(round(inset + (k + n) * unit))
        a, b = max(0, y0), min(h, y1)
        if b <= a:
            continue
        x = 0
        shift = int(rng.integers(0, w))
        while x < w:
            ln = int(rng.uniform(0.2, 0.7) * PX_M)
            if w - x - ln < 16:
                ln = w - x
            c = tones[int(rng.integers(len(tones)))] * (1 + rng.normal(0, 0.09))
            cols = (np.arange(x, x + ln) + shift) % w
            rgb[a:b, cols] = c
            yy = np.arange(a, b) - y0
            shade = 1.0 + 0.10 * np.clip(1 - yy / 4.0, 0, 1) - 0.20 * np.clip(
                (yy - (y1 - y0 - 4)) / 3.0, 0, 1)  # fmt: skip
            rgb[a:b, cols] *= shade[:, None, None]
            rgb[a:b, cols[:2]] = joint
            x += ln
        if y0 >= 0:
            rgb[a : a + 1] = joint
    return rgb * (1.0 + 0.06 * _noise(shape, rng, 0.8))[..., None]


def _siding(shape, rng, colour, inset=4) -> np.ndarray:
    """Vinyl lap siding: 20 courses of 15 cm in 3 m, a shadow line under each lap."""
    h, w = shape
    y = (np.arange(h) - inset + 0.5)[:, None]
    course = (h - 2 * inset) / 20.0
    f = (y / course) % 1.0
    lum = 1.02 - 0.05 * f - 0.20 * (f > 0.84)
    lum = np.broadcast_to(lum, shape) + 0.012 * _noise(shape, rng, 1.0)
    return lum[..., None] * colour


def _board(shape, rng, colour, spacing=0.4, dark=0.22) -> np.ndarray:
    """Vertical board and batten."""
    h, w = shape
    n = int(round(BAND_U_M / spacing))
    f = ((np.arange(w) + 0.5) * n / w) % 1.0
    lum = 1.0 + 0.03 * (f < 0.13) - dark * ((f > 0.13) & (f < 0.17)) - 0.06 * (f > 0.97)
    lum = np.broadcast_to(lum[None, :], shape) + 0.012 * _noise(shape, rng, 1.2)
    return lum[..., None] * colour


def _shingle(shape, rng, colour, blend, inset=4) -> np.ndarray:
    """Laminated asphalt shingles: 20 courses of 15 cm, random tabs in blended tones."""
    h, w = shape
    course = (h - 2 * inset) / 20.0
    y = np.arange(h) - inset + 0.5
    row = np.floor(y / course).astype(int)
    f = y / course - row
    rgb = np.empty((h, w, 3))
    lum_rows = {}
    for r in np.unique(row):
        rr = int(r) % 20
        if rr not in lum_rows:
            g = np.random.default_rng([SEED, rr, int(colour.sum())])
            tabs = []
            x = 0
            while x < w:
                ln = int(g.uniform(0.10, 0.34) * PX_M)
                tabs.append((x, min(w, x + ln), g.normal(0, blend), g.random() < 0.45))
                x += ln
            t = np.zeros(w)
            for a, b, v, low in tabs:
                t[a:b] = v - (0.05 if low else 0.0)
            lum_rows[rr] = t
        sel = row == r
        shade = 1.0 + 0.05 * (f[sel] < 0.3) - 0.24 * (f[sel] > 0.82)
        rgb[sel] = ((1.0 + lum_rows[rr])[None, :] * shade[:, None])[..., None] * colour
    speck = 1.0 + 0.05 * rng.standard_normal(shape) + 0.03 * _noise(shape, rng, 2.2)
    return rgb * speck[..., None]


def _ribs(shape, rng, colour, spacing, depth=0.16) -> np.ndarray:
    h, w = shape
    n = int(round(BAND_U_M / spacing))
    f = ((np.arange(w) + 0.5) * n / w) % 1.0
    lum = 1.0 + depth * 0.5 * (f < 0.12) - depth * ((f > 0.12) & (f < 0.24))
    lum = np.broadcast_to(lum[None, :], shape) + 0.02 * _noise(shape, rng, 1.5)
    return lum[..., None] * colour


def _planks(shape, rng, colour, spacing=0.2) -> np.ndarray:
    h, w = shape
    n = int(round(BAND_U_M / spacing))
    k = np.arange(w) * n // w
    f = ((np.arange(w) + 0.5) * n / w) % 1.0
    lum = 1.0 + rng.normal(0, 0.09, n)[k] - 0.35 * (f < 0.07)
    lum = np.broadcast_to(lum[None, :], shape) + 0.04 * _noise(shape, rng, 1.2)
    return lum[..., None] * colour


def _plain(shape, rng, colour, amount=0.03) -> np.ndarray:
    lum = 1.0 + amount * _noise(shape, rng, 1.4) + 0.5 * amount * rng.standard_normal(shape)
    return lum[..., None] * colour


def _like_plain(name: str, mix, joint):
    """A brick's shades and joint moved so that their mean is the plain atlas' colour of the same
    name (docs/COLOURS.md): one street, one brick, whatever a house's level of detail."""
    mean = sum(w * c for w, c in mix) / sum(w for w, _ in mix)
    gain = PLAIN_BRICK[name] / mean
    return [(w, c * gain) for w, c in mix], joint * float(gain.mean())


_LIGHT_JOINT, _GREY_JOINT = _c(196, 188, 176), _c(168, 163, 156)
_BRICKS = {
    "brick_red": ([(5, _c(142, 66, 52)), (3, _c(156, 78, 60)), (2, _c(118, 54, 46))],
                  _GREY_JOINT),
    "brick_brown": ([(5, _c(118, 82, 64)), (3, _c(134, 96, 74)), (2, _c(94, 66, 54))],
                    _GREY_JOINT),
    "brick_buff": ([(6, _c(208, 188, 154)), (3, _c(216, 198, 166)), (1, _c(192, 170, 136))],
                   _LIGHT_JOINT),
    "brick_tan": ([(6, _c(198, 172, 136)), (3, _c(204, 180, 146)), (1, _c(184, 156, 120))],
                  _c(188, 174, 150)),
    "brick_taupe": ([(6, _c(150, 130, 112)), (3, _c(162, 142, 122)), (1, _c(128, 108, 92))],
                    _c(170, 162, 150)),
    "brick_charcoal": ([(5, _c(84, 80, 80)), (3, _c(100, 95, 92)), (2, _c(66, 64, 66))],
                       _c(136, 132, 128)),
    "brick_grey": ([(5, _c(176, 170, 162)), (3, _c(190, 184, 174)), (2, _c(154, 146, 140))],
                   _LIGHT_JOINT),
    "brick_pale_red": ([(5, _c(168, 116, 98)), (3, _c(184, 136, 116)), (2, _c(146, 94, 80))],
                       _LIGHT_JOINT),
    "brick_orange": ([(5, _c(158, 96, 68)), (3, _c(176, 112, 82)), (2, _c(132, 78, 58))],
                     _GREY_JOINT),
    "brick_umber": ([(6, _c(116, 99, 85)), (3, _c(130, 112, 97)), (1, _c(96, 82, 71))],
                    _c(140, 132, 122)),
}  # fmt: skip
_BRICKS = {n: _like_plain(n, *v) for n, v in _BRICKS.items()}
_SIDINGS = {
    "siding_white": _c(226, 226, 220), "siding_cream": _c(214, 204, 178),
    "siding_grey": _c(158, 160, 158), "siding_blue": _c(118, 134, 148),
    "siding_tan": _c(180, 164, 138),
}  # fmt: skip
# Roof colours: the same means as the plain atlas' bands, so a house's roof keeps the colour
# picked from the aerial photo when its level of detail changes.
_SHINGLES = {
    "shingle_charcoal": (_c(74, 74, 78), 0.09), "shingle_grey": (_c(124, 122, 118), 0.09),
    "shingle_brown": (_c(106, 88, 72), 0.12), "shingle_black": (_c(50, 50, 53), 0.09),
    "shingle_wood": (_c(132, 117, 99), 0.11),  # "weathered wood", the 2000s' favourite
}  # fmt: skip


def _paint_band(name: str, shape, rng) -> np.ndarray:
    inset = BANDS[name][2]
    if name in _BRICKS:
        return _brick(shape, rng, *_BRICKS[name], inset=inset)
    if name == "stone":
        tones = [_c(150, 142, 130), _c(128, 122, 114), _c(168, 154, 134), _c(112, 108, 104)]
        return _stone(shape, rng, tones, _c(92, 88, 82), inset)
    if name == "stone_light":
        tones = [_c(190, 171, 137), _c(177, 156, 122), _c(199, 184, 153), _c(165, 146, 115)]
        return _stone(shape, rng, tones, _c(150, 138, 118), inset)
    if name in _SIDINGS:
        return _siding(shape, rng, _SIDINGS[name], inset)
    if name == "board_white":
        return _board(shape, rng, _c(226, 225, 218))
    if name in _SHINGLES:
        return _shingle(shape, rng, *_SHINGLES[name], inset=inset)
    if name == "stucco":
        return _plain(shape, rng, _c(204, 194, 176))
    if name == "concrete":
        return _plain(shape, rng, _c(172, 169, 162), 0.035)
    if name in ("barn_red", "barn_grey", "shed_wood"):
        colour = {"barn_red": _c(134, 42, 36), "barn_grey": _c(136, 130, 122),
                  "shed_wood": _c(120, 90, 62)}[name]  # fmt: skip
        return _planks(shape, rng, colour)
    colour = {"metal_grey": _c(158, 162, 164), "metal_charcoal": _c(70, 72, 76),
              "metal_green": _c(52, 88, 68), "metal_red": _c(128, 46, 40),
              "metal_blue": _c(62, 84, 116), "steel_white": _c(214, 215, 210)}[name]  # fmt: skip
    return _ribs(shape, rng, colour, 0.23)


@functools.lru_cache(maxsize=1)
def house_atlas() -> Image.Image:
    """The wall and roof bands."""
    img = np.zeros((HOUSE_H, HOUSE_W, 3))
    for k, (name, (y, h, _)) in enumerate(BANDS.items()):
        img[y : y + h] = _paint_band(name, (h, HOUSE_W), np.random.default_rng([SEED, k]))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


# --------------------------------------------------------------------------------------------
# Parts
# --------------------------------------------------------------------------------------------

SWATCHES: dict[str, tuple[int, int, int]] = {
    # trim, frames, fascia, metal
    "white": (232, 231, 225), "cream": (216, 206, 184), "taupe": (150, 138, 122),
    "brown": (84, 66, 52), "black": (36, 36, 38), "grey": (140, 142, 142),
    "slate": (82, 86, 92), "sage": (124, 134, 116), "navy": (44, 56, 78),
    "burgundy": (104, 36, 38), "forest": (38, 66, 52), "precast": (190, 184, 170),
    "concrete": (170, 167, 160), "parging": (150, 148, 142), "soffit": (206, 205, 198),
    "aluminium": (178, 181, 182), "galvanized": (160, 164, 163), "dark_metal": (66, 68, 70),
    "recess": (30, 30, 32), "flue": (92, 60, 46), "wood": (128, 98, 66), "deck": (146, 112, 78),
    "iron": (24, 24, 25), "lamp": (246, 238, 206), "led": (250, 250, 240),
    # street objects
    "hydrant_red": (186, 34, 30), "hydrant_yellow": (226, 178, 32), "transformer": (64, 92, 74),
    "cabinet": (150, 156, 150), "mailbox_grey": (154, 158, 160), "bin_blue": (34, 78, 146),
    "bin_green": (40, 92, 56), "bin_grey": (84, 88, 90), "pole_wood": (112, 96, 78),
    "insulator": (150, 160, 166), "can_grey": (166, 172, 174), "wire": (26, 26, 26),
    "hvac": (186, 188, 184), "membrane": (150, 150, 146), "signal_yellow": (230, 184, 24),
    "stucco_light": (222, 216, 202), "leaf": (52, 82, 38),
    # cars
    "car_white": (232, 233, 232), "car_black": (22, 23, 25), "car_grey": (98, 101, 105),
    "car_silver": (176, 179, 182), "car_red": (142, 22, 24), "car_blue": (28, 58, 116),
    "car_green": (40, 62, 50), "car_brown": (92, 70, 54), "car_beige": (178, 166, 144),
    "tire": (28, 28, 29), "underbody": (18, 18, 19), "glass": (24, 30, 36),
    "chrome": (190, 193, 196), "tail": (150, 12, 14), "trim_black": (30, 31, 33),
}  # fmt: skip
_SW = 32
_SW_Y = PARTS - 2 * _SW  # two rows along the bottom edge
_SW_COLS = PARTS // _SW

# name -> (x, y, w, h) px; filled by `_layout`.
TILES: dict[str, tuple[int, int, int, int]] = {}
# Window tiles: width, height (metres), panes across, extras. Px per metre: 130.
WINDOW_SIZES: dict[str, tuple[float, float]] = {
    "slider": (1.5, 1.2), "sash": (0.9, 1.5), "pair": (1.6, 1.5), "triple": (2.4, 1.5),
    "transom": (1.8, 1.9), "tall": (0.7, 1.7), "small": (0.7, 0.7), "basement": (0.9, 0.45),
    "patio": (1.8, 2.1), "arch": (1.6, 1.9),
}  # fmt: skip
WINDOW_FRAMES = ("white", "black")
GARAGE_DESIGNS = ("white", "almond", "brown", "charcoal", "wood")
DOOR_DESIGNS = ("white", "black", "burgundy", "navy", "wood", "forest")
WINDOW_PX = 124
GARAGE_PX = 100
DOOR_PX = 130
GARAGE_SIZES = {"double": (4.88, 2.13), "single": (2.6, 2.13)}
DOOR_SIZE = (1.0, 2.1)


def _layout() -> None:
    items: list[tuple[str, int, int]] = []
    for f in WINDOW_FRAMES:
        for n, (w, h) in WINDOW_SIZES.items():
            for v in range(2 if n in ("slider", "sash", "pair", "triple") else 1):
                items.append((f"win:{f}:{n}:{v}", int(w * WINDOW_PX), int(h * WINDOW_PX)))
    for d in GARAGE_DESIGNS:
        for s, (w, h) in GARAGE_SIZES.items():
            items.append((f"garage:{d}:{s}", int(w * GARAGE_PX), int(h * GARAGE_PX)))
    for d in DOOR_DESIGNS:
        items.append((f"door:{d}", int(DOOR_SIZE[0] * DOOR_PX), int(DOOR_SIZE[1] * DOOR_PX)))
    items += [("sidelight", 48, 273), ("fence", 240, 184), ("fence_grey", 240, 184),
              ("hedge", 256, 256), ("car_front", 256, 96), ("car_rear", 256, 96),
              ("wheel", 96, 96), ("cmb", 220, 160), ("vent", 64, 64), ("steel_door", 128, 270),
              ("dock_door", 300, 300), ("storefront", 384, 300), ("louvre", 128, 96),
              ("shutter", 48, 180), ("pole", 64, 256), ("car_front_truck", 256, 128),
              ("car_rear_truck", 256, 128)]  # fmt: skip
    x = y = row = 0
    gap = 4
    for name, w, h in sorted(items, key=lambda t: (-t[2], -t[1], t[0])):
        if x + w > PARTS:
            x, y, row = 0, y + row + gap, 0
        TILES[name] = (x, y, w, h)
        x += w + gap
        row = max(row, h)
    if y + row > _SW_Y:
        raise AssertionError(f"parts atlas is full: {y + row} px")


_layout()


def tile_uv(name: str) -> tuple[float, float, float, float]:
    """(u0, v0, u1, v1) of a tile, half a texel inside; v0 is its top."""
    x, y, w, h = TILES[name]
    return (x + 0.5) / PARTS, (y + 0.5) / PARTS, (x + w - 0.5) / PARTS, (y + h - 0.5) / PARTS


def swatch_uv(name: str) -> tuple[float, float]:
    k = list(SWATCHES).index(name) if name not in _SWATCH_INDEX else _SWATCH_INDEX[name]
    return ((k % _SW_COLS + 0.5) * _SW / PARTS, (_SW_Y + (k // _SW_COLS + 0.5) * _SW) / PARTS)


_SWATCH_INDEX = {n: k for k, n in enumerate(SWATCHES)}


def _rgb8(c) -> tuple[int, int, int]:
    return tuple(int(np.clip(v, 0, 255)) for v in c)


def _glass(w: int, h: int, rng, cover: float = 0.0) -> Image.Image:
    """Dark glass: sky reflected towards the top, a hint of the room, maybe a blind."""
    y = np.linspace(0.0, 1.0, max(1, h))[:, None]
    x = np.linspace(0.0, 1.0, max(1, w))[None, :]
    top, bottom = _c(112, 130, 146), _c(34, 40, 46)
    t = np.clip(1.15 * y + 0.18 * (x - 0.5) + rng.normal(0, 0.05), 0, 1)[..., None] ** 0.8
    rgb = top * (1 - t) + bottom * t
    if cover > 0:  # a blind or curtain behind the upper part
        k = int(h * cover)
        lines = 1.0 - 0.10 * ((np.arange(k) // 3) % 2)[:, None, None]
        rgb[:k] = 0.45 * rgb[:k] + 0.55 * _c(196, 190, 178) * lines
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def _window(name: str, frame: str, variant: int, w: int, h: int, rng) -> Image.Image:
    fc = _rgb8(SWATCHES["white"] if frame == "white" else (44, 44, 46))
    edge = _rgb8(np.array(fc) * (0.82 if frame == "white" else 0.6))
    img = Image.new("RGB", (w, h), fc)
    d = ImageDraw.Draw(img)
    f = max(4, int(0.055 * WINDOW_PX))
    m = max(3, int(0.045 * WINDOW_PX))
    cols = {"slider": 2, "sash": 1, "pair": 2, "triple": 3, "transom": 2, "tall": 1, "small": 1,
            "basement": 2, "patio": 2, "arch": 2}[name]  # fmt: skip
    rows = [1.0]
    if name == "sash":
        rows = [0.5, 0.5]
    elif name in ("transom", "arch"):
        rows = [0.26, 0.74]
    cover = {0: 0.0, 1: 0.45}.get(variant, 0.0)
    x_in, y_in = w - 2 * f, h - 2 * f
    y = f
    for r, share in enumerate(rows):
        ph = int(round(share * (y_in - m * (len(rows) - 1))))
        x = f
        for c in range(cols):
            pw = int(round((x_in - m * (cols - 1)) / cols))
            x1 = w - f if c == cols - 1 else x + pw
            y1 = h - f if r == len(rows) - 1 else y + ph
            g = _glass(x1 - x, y1 - y, rng, cover if r == 0 else 0.0)
            img.paste(g, (x, y))
            d.rectangle((x, y, x1 - 1, y1 - 1), outline=edge)
            if name in ("pair", "triple") and variant == 0 and frame == "black":
                yy = y + (y1 - y) // 4
                d.rectangle((x, yy, x1 - 1, yy + 1), fill=fc)  # a slim grille bar
            if name in ("sash", "pair") and variant == 1 and frame == "white":
                for q in (1, 2):  # white grilles
                    yy = y + (y1 - y) * q // 3
                    d.rectangle((x, yy, x1 - 1, yy + 1), fill=fc)
                xx = (x + x1) // 2
                d.rectangle((xx, y, xx + 1, y1 - 1), fill=fc)
            x = x1 + m
        y += ph + m
    d.rectangle((0, 0, w - 1, h - 1), outline=edge)
    return img


def _garage(design: str, size: str, w: int, h: int, rng) -> Image.Image:
    base = {"white": _c(228, 227, 221), "almond": _c(208, 198, 174), "brown": _c(98, 76, 60),
            "charcoal": _c(62, 63, 66), "wood": _c(134, 92, 58)}[design]  # fmt: skip
    a = np.ones((h, w, 1)) * base
    if design == "wood":
        a *= (1 + 0.07 * _noise((h, w), rng, 1.6))[..., None]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    dark, light = _rgb8(base * 0.74), _rgb8(np.minimum(base * 1.08, 250))
    rows, cols = 4, (8 if size == "double" else 4)
    ph, pw = h / rows, w / cols
    for r in range(rows):
        y0 = r * ph
        d.line((0, y0, w, y0), fill=_rgb8(base * 0.55), width=2)
        for c in range(cols):
            x0 = c * pw
            box = (x0 + 6, y0 + 9, x0 + pw - 6, y0 + ph - 9)
            if r == 0 and design != "wood":
                g = _glass(int(box[2] - box[0]), int(box[3] - box[1]), rng)
                img.paste(g, (int(box[0]), int(box[1])))
                d.rectangle(box, outline=dark, width=2)
            elif design == "charcoal":
                if c == 0:
                    d.line((0, y0 + ph / 2, w, y0 + ph / 2), fill=dark, width=1)
            else:
                d.rectangle(box, outline=dark, width=2)
                d.line((box[0], box[3], box[2], box[3]), fill=light, width=2)
                d.line((box[2], box[1], box[2], box[3]), fill=light, width=2)
    return img


def _door(design: str, w: int, h: int, rng) -> Image.Image:
    base = {"white": _c(226, 225, 219), "black": _c(40, 40, 42), "burgundy": _c(108, 34, 36),
            "navy": _c(40, 54, 78), "wood": _c(122, 78, 48), "forest": _c(36, 64, 50)}[design]
    a = np.ones((h, w, 1)) * base
    if design == "wood":
        a *= (1 + 0.08 * _noise((h, w), rng, 1.6))[..., None]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    dark, light = _rgb8(base * 0.62), _rgb8(np.minimum(base * 1.2 + 8, 250))
    m = int(0.15 * w)
    gh = int(0.42 * h)
    img.paste(_glass(w - 2 * m, gh, rng), (m, m))  # a glass upper light
    d.rectangle((m - 2, m - 2, w - m + 1, m + gh + 1), outline=dark, width=2)
    mid = w // 2
    for k in (1, 2):
        d.line((m, m + gh * k // 3, w - m, m + gh * k // 3), fill=dark, width=2)
    d.line((mid, m, mid, m + gh), fill=dark, width=2)
    y0 = m + gh + int(0.05 * h)
    for x0, x1 in ((m, mid - 5), (mid + 5, w - m)):
        d.rectangle((x0, y0, x1, h - m), outline=dark, width=2)
        d.line((x0, h - m, x1, h - m), fill=light, width=2)
    d.ellipse((w - m + 3, int(0.52 * h), w - m + 11, int(0.52 * h) + 8), fill=(196, 180, 130))
    d.rectangle((0, 0, w - 1, h - 1), outline=dark)
    return img


def _fence(w: int, h: int, rng, grey: bool) -> Image.Image:
    """A wood privacy fence panel (2.4 x 1.83 m): boards between two rails."""
    base = _c(140, 134, 124) if grey else _c(150, 118, 82)
    n = 16
    k = np.arange(w) * n // w
    f = (np.arange(w) * n / w) % 1.0
    lum = 1 + rng.normal(0, 0.07, n)[k] - 0.4 * (f < 0.09)
    a = np.broadcast_to(lum[None, :], (h, w)) + 0.07 * _noise((h, w), rng, 1.5)
    a = a[..., None] * base
    for y in (0.0, 0.93):
        a[int(y * h) : int(y * h) + 12] = base * 0.86
    a[12:15] *= 0.6
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


def _hedge(w: int, h: int, rng) -> Image.Image:
    n = 0.5 * _noise((h, w), rng, 0.7) + 0.5 * _noise((h, w), rng, 1.6)
    a = np.clip(1.0 + 0.30 * n, 0.35, 1.7)[..., None] * _c(56, 86, 40)
    a[..., 0] += 6 * _noise((h, w), rng, 1.0)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")


def _car_face(w: int, h: int, rear: bool, truck: bool) -> Image.Image:
    """The lower front or rear of a car: lamps, grille or plate recess, bumper line. Painted
    on neutral dark trim: the body colour stays outside this tile."""
    img = Image.new("RGB", (w, h), (34, 35, 37))
    d = ImageDraw.Draw(img)
    lw = int(0.20 * w)
    top = int(0.08 * h)
    bot = int((0.62 if truck and rear else 0.42) * h)
    for x0 in (0, w - lw):
        if rear:
            d.rectangle((x0, top, x0 + lw, bot), fill=(142, 14, 16))
            d.rectangle((x0 + 6, top + (bot - top) * 2 // 3, x0 + lw - 6, bot - 3),
                        fill=(206, 198, 190))  # fmt: skip
        else:
            d.rectangle((x0, top, x0 + lw, bot), fill=(206, 212, 216))
            d.rectangle((x0 + 5, top + 5, x0 + lw - 5, bot - 5), fill=(150, 158, 166))
            d.ellipse((x0 + lw // 2 - 8, top + 6, x0 + lw // 2 + 8, bot - 6), fill=(236, 240, 242))
    if rear:
        d.rectangle((int(0.38 * w), int(0.22 * h), int(0.62 * w), int(0.50 * h)),
                    fill=(216, 218, 216))  # fmt: skip
        d.rectangle((0, int(0.74 * h), w, int(0.78 * h)), fill=(58, 60, 62))
    else:
        for k in range(5 if truck else 4):
            y = top + 4 + k * (bot - top + (14 if truck else 4)) // (5 if truck else 4)
            d.rectangle((lw + 8, y, w - lw - 8, y + 2), fill=(96, 99, 102))
        d.rectangle((int(0.18 * w), int(0.72 * h), int(0.82 * w), int(0.90 * h)), fill=(16, 16, 17))
        d.rectangle((int(0.38 * w), int(0.56 * h), int(0.62 * w), int(0.70 * h)),
                    fill=(210, 212, 210))  # fmt: skip
    return img


def _wheel(w: int, h: int) -> Image.Image:
    img = Image.new("RGB", (w, h), SWATCHES["tire"])
    d = ImageDraw.Draw(img)
    c, r = w / 2, 0.36 * w
    d.ellipse((c - r, c - r, c + r, c + r), fill=(150, 153, 156))
    for k in range(5):
        a = 2 * np.pi * k / 5
        b = a + np.pi / 5
        p = [(c + q * np.cos(b + s), c + q * np.sin(b + s)) for q, s in
             ((0.10 * w, -0.35), (0.31 * w, -0.32), (0.31 * w, 0.32), (0.10 * w, 0.35))]
        d.polygon(p, fill=(44, 45, 47))
    d.ellipse((c - 7, c - 7, c + 7, c + 7), fill=(98, 100, 102))
    d.ellipse((c - r, c - r, c + r, c + r), outline=(110, 112, 115), width=2)
    return img


def _cmb(w: int, h: int) -> Image.Image:
    """A community mailbox face: rows of small locked doors over parcel doors."""
    img = Image.new("RGB", (w, h), (158, 162, 164))
    d = ImageDraw.Draw(img)
    for c in range(4):
        for r in range(4):
            x0, y0 = 6 + c * (w - 12) / 4, 6 + r * 26
            d.rectangle((x0 + 2, y0 + 2, x0 + (w - 12) / 4 - 2, y0 + 24), outline=(108, 112, 114))
            d.ellipse((x0 + 8, y0 + 11, x0 + 12, y0 + 15), fill=(80, 82, 84))
    for c in range(2):
        x0 = 6 + c * (w - 12) / 2
        d.rectangle((x0 + 2, 114, x0 + (w - 12) / 2 - 2, h - 8), outline=(108, 112, 114))
    return img


def _storefront(w: int, h: int, rng) -> Image.Image:
    img = _glass(w, h, rng)
    d = ImageDraw.Draw(img)
    fr = (62, 64, 67)
    for k in range(5):
        x = min(w - 5, k * w // 4)
        d.rectangle((x, 0, x + 4, h), fill=fr)
    for y in (0, int(0.24 * h), h - 24):
        d.rectangle((0, y, w, y + (5 if y < h - 30 else 24)), fill=fr)
    return img


def _paint_tile(name: str, w: int, h: int, rng) -> Image.Image:
    kind, _, rest = name.partition(":")
    if kind == "win":
        frame, n, v = rest.split(":")
        return _window(n, frame, int(v), w, h, rng)
    if kind == "garage":
        return _garage(*rest.split(":"), w, h, rng)
    if kind == "door":
        return _door(rest, w, h, rng)
    if name == "sidelight":
        img = Image.new("RGB", (w, h), SWATCHES["white"])
        img.paste(_glass(w - 16, h - 60, rng), (8, 8))
        return img
    if name.startswith("fence"):
        return _fence(w, h, rng, name.endswith("grey"))
    if name == "hedge":
        return _hedge(w, h, rng)
    if name.startswith(("car_front", "car_rear")):
        return _car_face(w, h, "rear" in name, name.endswith("truck"))
    if name == "wheel":
        return _wheel(w, h)
    if name == "cmb":
        return _cmb(w, h)
    if name == "storefront":
        return _storefront(w, h, rng)
    if name == "pole":
        g = _noise((h, w), rng, 1.6) + 1.2 * _noise((1, w), rng, 0.6)
        a = (1 + 0.10 * g)[..., None] * _c(116, 98, 78)
        return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")
    base = {"vent": (120, 122, 122), "steel_door": (112, 116, 118), "dock_door": (196, 198, 196),
            "louvre": (224, 223, 216), "shutter": (244, 244, 244)}[name]  # fmt: skip
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    dark = _rgb8(np.array(base) * 0.62)
    step = {"vent": 8, "steel_door": 400, "dock_door": 50, "louvre": 10, "shutter": 9}[name]
    for y in range(step // 2, h, step):
        d.line((3, y, w - 4, y), fill=dark, width=2)
    d.rectangle((0, 0, w - 1, h - 1), outline=dark, width=2)
    if name == "steel_door":
        d.rectangle((w - 22, h // 2, w - 12, h // 2 + 10), fill=(60, 62, 64))
    return img


@functools.lru_cache(maxsize=1)
def parts_atlas() -> Image.Image:
    """The tiles and swatches."""
    img = Image.new("RGB", (PARTS, PARTS), (128, 128, 126))
    for k, (name, (x, y, w, h)) in enumerate(sorted(TILES.items())):
        t = _paint_tile(name, w, h, np.random.default_rng([SEED, 1000 + k]))
        img.paste(t, (x, y))
        # Repeat the edges into the gap, so smaller mip levels do not pick up a neighbour.
        if x + w + 2 <= PARTS:
            img.paste(t.crop((w - 1, 0, w, h)).resize((2, h)), (x + w, y))
        if x >= 2:
            img.paste(t.crop((0, 0, 1, h)).resize((2, h)), (x - 2, y))
        if y >= 2:
            img.paste(t.crop((0, 0, w, 1)).resize((w, 2)), (x, y - 2))
        img.paste(t.crop((0, h - 1, w, h)).resize((w, 2)), (x, y + h))
    d = ImageDraw.Draw(img)
    for name, k in _SWATCH_INDEX.items():
        x, y = (k % _SW_COLS) * _SW, _SW_Y + (k // _SW_COLS) * _SW
        d.rectangle((x, y, x + _SW - 1, y + _SW - 1), fill=SWATCHES[name])
    return img


@functools.lru_cache(maxsize=2)
def model_texture(name: str) -> Texture:
    """The KN5 texture `HOUSE_TEXTURE` or `PARTS_TEXTURE`."""
    img = {HOUSE_TEXTURE: house_atlas, PARTS_TEXTURE: parts_atlas}[name]()
    return kn5_texture(name, img, "BC1")
