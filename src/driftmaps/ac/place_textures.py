"""Textures of the recognized places (`geometry.places`): tiling ground surfaces, a small
colour atlas for the props, and an alpha-tested wire mesh for fences and nets.

- Tiling surfaces (BC1 with mips, planar UVs, `TILE_M` metres per repeat): `dm_pl_turf`
  natural grass pitch with mowing stripes (two 5 m stripes per tile, laid in the pitch's own
  frame), `dm_pl_artturf` artificial turf, `dm_pl_clay` infield dirt, `dm_pl_dirt` pale
  dirt (horse tracks), `dm_pl_rubber` running track, `dm_pl_brick` brick crossings,
  `dm_pl_water` pond water, `dm_pl_lake` a lake's, `dm_pl_mouth` from the one to the other.
- `dm_places` (256 px, BC1): 32 px colour swatches (`SWATCHES`, painted metal, wood,
  playground colours, court colours, mulch, concrete) and the bus stop sign face
  (`SIGN_RECT`): a white plate with a generic bus pictogram over "BUS STOP" (no transit agency
  logo or name).
- `dm_pl_mesh` (64 px, BC3, alpha-tested): galvanised chain link (diamond wire) for
  backstops, tennis fences and goal nets; `dm_pl_glass` (8 px, BC3): shelter glass, 30 %
  opaque (alpha-blended).

Sizes: about 160 kB of DDS in all.
"""

from __future__ import annotations

import functools

import numpy as np
from PIL import Image, ImageDraw

from driftmaps.ac.model import Texture
from driftmaps.ac.textures import (
    _rng,
    _spectral_noise,
    _to_image,
    encode_png,
    grass_texture,
    kn5_texture,
)
from driftmaps.ac.tree_textures import encode_alpha_tested_dds

__all__ = [
    "ATLAS",
    "GLASS",
    "MESH",
    "SIGN_RECT",
    "SURFACES",
    "SWATCHES",
    "TILE_M",
    "atlas_image",
    "place_texture",
    "swatch_uv",
]

ATLAS = "dm_places"
MESH = "dm_pl_mesh"
GLASS = "dm_pl_glass"
SURFACES = (
    "dm_pl_turf",
    "dm_pl_artturf",
    "dm_pl_clay",
    "dm_pl_dirt",
    "dm_pl_rubber",
    "dm_pl_brick",
    "dm_pl_water",
    "dm_pl_lake",
    "dm_pl_mouth",
    "dm_pl_rock",
    "dm_pl_sand",
)
TILE_M = {  # metres per texture repeat
    "dm_pl_turf": 10.0,
    "dm_pl_artturf": 4.0,
    "dm_pl_clay": 4.0,
    "dm_pl_dirt": 6.0,
    "dm_pl_rubber": 3.0,
    "dm_pl_water": 16.0,
    "dm_pl_lake": 32.0,
    "dm_pl_rock": 3.0,
    "dm_pl_sand": 5.0,
    "dm_pl_brick": 2.0,
    MESH: 0.6,  # 50 mm chain link: 12 diamonds per repeat
}
ATLAS_PX = 256
CELL = 32
# name -> (column, row) of a 32 px swatch, and its sRGB colour
SWATCHES: dict[str, tuple[tuple[int, int], tuple[int, int, int]]] = {
    "white": ((0, 0), (236, 236, 232)),
    "alu": ((1, 0), (176, 180, 184)),
    "galv": ((2, 0), (138, 142, 144)),
    "dark": ((3, 0), (46, 48, 50)),
    "wood": ((4, 0), (128, 92, 58)),
    "red": ((5, 0), (196, 40, 34)),
    "yellow": ((6, 0), (236, 190, 30)),
    "blue": ((7, 0), (34, 92, 176)),
    "green": ((0, 1), (40, 130, 60)),
    "orange": ((1, 1), (226, 104, 30)),
    "court_green": ((2, 1), (62, 112, 78)),
    "court_blue": ((3, 1), (52, 92, 140)),
    "court_red": ((4, 1), (150, 70, 56)),
    "court_grey": ((5, 1), (92, 94, 96)),
    "mulch": ((6, 1), (112, 80, 52)),
    "sand": ((7, 1), (196, 176, 136)),
    "roof": ((0, 2), (70, 74, 78)),
    "glass": ((1, 2), (120, 140, 150)),
    "concrete": ((2, 2), (178, 174, 166)),
    "rubber": ((3, 2), (150, 62, 48)),
    "black": ((4, 2), (22, 22, 24)),
    "shore": ((5, 2), (94, 90, 72)),  # wet earth and stones at a pond edge
}
SIGN_RECT = (0.0, 96 / ATLAS_PX, 64 / ATLAS_PX, 192 / ATLAS_PX)  # (u0, v0, u1, v1), 2:3 plate


def swatch_uv(name: str) -> tuple[float, float]:
    """The atlas UV at the centre of swatch `name`."""
    (c, r), _ = SWATCHES[name]
    return ((c + 0.5) * CELL / ATLAS_PX, (r + 0.5) * CELL / ATLAS_PX)


def _sign_face(w: int, h: int) -> Image.Image:
    """A generic Ontario-style bus stop plate: white, a dark blue border, a bus pictogram (front
    view) and "BUS STOP" below it."""
    from driftmaps.ac.furniture_textures import _font

    s = 4  # supersampled
    img = Image.new("RGB", (w * s, h * s), (240, 240, 236))
    d = ImageDraw.Draw(img)
    blue = (20, 60, 140)
    W, H = w * s, h * s
    d.rectangle([0, 0, W - 1, H - 1], outline=blue, width=3 * s)
    # Bus pictogram (front view): body, windscreen, headlights, wheels.
    bx0, bx1, by0, by1 = int(W * 0.2), int(W * 0.8), int(H * 0.1), int(H * 0.56)
    d.rounded_rectangle([bx0, by0, bx1, by1], radius=4 * s, fill=blue)
    d.rectangle([bx0 + 3 * s, by0 + 4 * s, bx1 - 3 * s, by0 + int((by1 - by0) * 0.5)],
                fill=(240, 240, 236))  # fmt: skip
    ly = by1 - 6 * s
    for x in (bx0 + 5 * s, bx1 - 5 * s):
        d.ellipse([x - 2 * s, ly - 2 * s, x + 2 * s, ly + 2 * s], fill=(240, 240, 236))
    for x in (bx0 + 2 * s, bx1 - 8 * s):
        d.rectangle([x, by1, x + 6 * s, by1 + 5 * s], fill=blue)
    font = _font(int(H * 0.15))
    for k, word in enumerate(("BUS", "STOP")):
        y = int(H * (0.64 + 0.17 * k))
        tw = d.textlength(word, font=font)
        d.text(((W - tw) / 2, y), word, fill=blue, font=font)
    return img.resize((w, h), Image.LANCZOS)


@functools.cache
def atlas_image() -> Image.Image:
    rng = _rng(11)
    img = np.zeros((ATLAS_PX, ATLAS_PX, 3), np.float32)
    grain = _spectral_noise((ATLAS_PX, ATLAS_PX), rng, beta=0.6)
    for (c, r), colour in SWATCHES.values():
        y0, x0 = r * CELL, c * CELL
        img[y0 : y0 + CELL, x0 : x0 + CELL] = colour
    img += grain[..., None] * 3.0
    out = _to_image(img)
    u0, v0, u1, v1 = SIGN_RECT
    box = (round(u0 * ATLAS_PX), round(v0 * ATLAS_PX), round(u1 * ATLAS_PX), round(v1 * ATLAS_PX))
    out.paste(_sign_face(box[2] - box[0], box[3] - box[1]), box[:2])
    return out


def _turf(size: int = 256) -> Image.Image:
    base = np.asarray(grass_texture(size, seed=21), np.float32)
    base = base * np.array([0.92, 1.04, 0.88], np.float32) + np.array([4, 10, 0], np.float32)
    x = np.arange(size)
    stripe = np.where((x // (size // 2)) % 2 == 0, 1.06, 0.94).astype(np.float32)
    return _to_image(base * stripe[None, :, None])


def _plain(size: int, colour, seed: int, beta: float, amp: float, fine: float = 0.0):
    rng = _rng(seed)
    soft = _spectral_noise((size, size), rng, beta=beta, min_cycles=1.5)
    grain = _spectral_noise((size, size), rng, beta=0.3)
    rgb = np.asarray(colour, np.float32) * (1 + amp * soft[..., None] + fine * grain[..., None])
    return _to_image(rgb)


def _artturf(size: int = 128) -> Image.Image:
    img = np.asarray(_plain(size, (52, 104, 50), 22, 2.0, 0.04, 0.10), np.float32)
    x = np.arange(size)
    stripe = np.where((x // (size // 2)) % 2 == 0, 1.03, 0.97).astype(np.float32)
    return _to_image(img * stripe[None, :, None])


def _rock(size: int = 256, stones: int = 42) -> Image.Image:
    """Broken armour stone: grey angular blocks with dark gaps (repeats seamlessly)."""
    from scipy.spatial import cKDTree

    rng = _rng(28)
    at = rng.uniform(0, size, (stones, 2))
    nine = np.concatenate([at + np.array([dx, dy]) * size for dx in (-1, 0, 1)
                           for dy in (-1, 0, 1)])  # fmt: skip
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    d, i = cKDTree(nine).query(np.stack([x.ravel(), y.ravel()], axis=1), k=2)
    gap = np.clip((d[:, 1] - d[:, 0]) / 7.0, 0.0, 1.0).reshape(size, size)
    tone = rng.uniform(0.78, 1.15, stones)[i[:, 0] % stones].reshape(size, size)
    grain = _spectral_noise((size, size), rng, beta=0.9)
    lum = (0.38 + 0.62 * gap) * tone * (1 + 0.07 * grain)
    return _to_image(np.array([142.0, 139.0, 132.0], np.float32) * lum[..., None])


def _water(size: int = 256, colour=(62.0, 83.0, 84.0), seed: int = 25) -> Image.Image:
    rng = _rng(seed)
    ripple = _spectral_noise((size, size), rng, beta=1.6, min_cycles=5.0)
    base = np.array(colour, np.float32)
    rgb = base * (1 + 0.08 * ripple[..., None]) + np.clip(ripple - 1.8, 0.0, None)[..., None] * 9
    return _to_image(rgb)


def _lake() -> Image.Image:
    return _water(512, (70.0, 98.0, 110.0), 27)


def _mouth() -> Image.Image:
    """Where a river meets its lake: the lake's water at the top (V = 0), the river's below."""
    lake = np.asarray(_lake().convert("RGB"), np.float32)
    river = np.asarray(_water().convert("RGB"), np.float32)  # half the lake's tile
    lake, river = np.tile(lake, (2, 1, 1)), np.tile(river, (4, 2, 1))
    # (level at both ends: the smaller mipmaps would mix them in)
    v = np.clip((np.linspace(0.0, 1.0, len(lake)) - 0.04) / 0.92, 0.0, 1.0)[:, None, None]
    v = v * v * (3.0 - 2.0 * v)
    return _to_image(lake * (1.0 - v) + river * v)


def _mesh(size: int = 128) -> Image.Image:
    """Chain link: two diagonal wire families, 12 diamonds across, galvanised grey. The wires
    cover about a fifth of it, as real 50 mm mesh does, so a fence reads as a light haze."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
    period = size / 12.0
    a = np.abs(((x + y) / period) % 1.0 - 0.5)
    b = np.abs(((x - y) / period) % 1.0 - 0.5)
    rgba = np.zeros((size, size, 4), np.float32)
    rgba[..., :3] = (150, 154, 156)
    rgba[..., 3] = np.where(np.minimum(a, b) * period < 0.6, 255, 0)  # ~1.2 px wires
    return _to_image(rgba)


def _brick() -> Image.Image:
    """Worn brick paving of a plaza's crossings: the truck aprons' bricks, greyer."""
    from driftmaps.geometry.roundabouts import pavers_texture

    return _to_image(0.5 * np.asarray(pavers_texture(), np.float32) + (57.0, 53.0, 48.5))


_PAINTERS = {
    "dm_pl_brick": _brick,
    "dm_pl_turf": _turf,
    "dm_pl_artturf": _artturf,
    "dm_pl_clay": lambda: _plain(128, (166, 106, 70), 23, 2.0, 0.06, 0.10),
    "dm_pl_dirt": lambda: _plain(128, (170, 160, 138), 26, 2.0, 0.07, 0.10),
    "dm_pl_rubber": lambda: _plain(128, (150, 62, 48), 24, 1.5, 0.03, 0.08),
    "dm_pl_water": _water,
    "dm_pl_lake": lambda: _lake(),
    "dm_pl_mouth": lambda: _mouth(),
    "dm_pl_rock": _rock,
    "dm_pl_sand": lambda: _plain(256, (190, 174, 142), 29, 1.8, 0.05, 0.08),
    ATLAS: atlas_image,
}


@functools.cache
def place_texture(name: str) -> Texture:
    """The KN5 texture for `name` ("<stem>.dds" or "<stem>.png")."""
    stem, _, ext = name.rpartition(".")
    if stem == GLASS:  # shelter glass: tinted, 30 % opaque
        img = Image.new("RGBA", (8, 8), (150, 170, 180, 80))
        return kn5_texture(name, img, "BC3", mipmaps=True)
    if stem == MESH:
        img = _mesh()
        if ext == "dds":
            return Texture(name=name, data=encode_alpha_tested_dds(img, 0.5))
        return Texture(name=name, data=encode_png(img))
    return kn5_texture(name, _PAINTERS[stem](), "BC1", mipmaps=True)
