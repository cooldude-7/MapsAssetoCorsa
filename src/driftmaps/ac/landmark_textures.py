"""Textures of the railways and landmarks (`geometry.landmarks`), all painted here:

- `dm_landmarks` (256 px, BC1): 32 px colour swatches, and the faces of the railway crossing
  boards, the track-ahead sign, the gate arm and the Canadian flag (`RECTS`);
- `dm_lm_track` (256 px, BC1): ballast with four sleepers, `TRACK_TILE_M` long, the ballast's
  top across;
- `dm_lm_lattice` (128 px, BC3, alpha-tested): one bay of galvanised steel bracing.
"""

from __future__ import annotations

import functools

import numpy as np
from PIL import Image, ImageDraw

from driftmaps.ac.model import Texture
from driftmaps.ac.textures import _rng, _spectral_noise, _to_image, encode_png, kn5_texture
from driftmaps.ac.tree_textures import encode_alpha_tested_dds

ATLAS, TRACK, LATTICE = "dm_landmarks", "dm_lm_track", "dm_lm_lattice"
ATLAS_PX, CELL = 256, 32
TRACK_TILE_M = 2.4  # four sleepers
TRACK_TOP_M = 3.4  # the texture's width across the track
SWATCHES: dict[str, tuple[int, int, int]] = {
    "white": (232, 233, 230), "concrete": (170, 167, 158), "concrete_dark": (128, 125, 118),
    "galv": (150, 155, 158), "steel": (98, 102, 104), "dark": (44, 46, 48), "black": (20, 20, 22),
    "rust": (108, 74, 56), "rail": (142, 136, 130), "red": (190, 30, 34), "lamp": (120, 14, 16),
    "tank_blue": (178, 200, 214), "silo_blue": (38, 62, 96), "granite": (120, 118, 118),
    "granite_dark": (62, 62, 66), "granite_red": (122, 82, 76), "marble": (206, 204, 196),
    "copper": (96, 142, 124), "slate": (74, 78, 84), "wood": (112, 92, 72),
    "ballast": (122, 116, 108), "rubber": (52, 52, 54), "yellow": (232, 184, 28),
    "brick": (134, 78, 62),
}  # fmt: skip
# Pictures on the atlas: (x0, y0, x1, y1) in pixels.
_PICTURES = {"board": (0, 128, 256, 152), "gate": (0, 156, 256, 172), "ahead": (0, 176, 72, 248),
             "flag": (80, 176, 224, 248)}  # fmt: skip
RECTS = {k: tuple(v / ATLAS_PX for v in r) for k, r in _PICTURES.items()}
WHITE, RED = (238, 238, 234), (200, 26, 34)


def swatch_uv(name: str) -> tuple[float, float]:
    """The atlas UV at the centre of swatch `name`."""
    k = list(SWATCHES).index(name)
    return ((k % 8 + 0.5) * CELL / ATLAS_PX, (k // 8 + 0.5) * CELL / ATLAS_PX)


def _board(w: int, h: int) -> Image.Image:
    """One board of a Canadian railway crossing sign: white, red along its edges."""
    img = Image.new("RGB", (w, h), WHITE)
    ImageDraw.Draw(img).rectangle([0, 0, w - 1, h - 1], outline=RED, width=max(3, h // 6))
    return img


def _gate(w: int, h: int) -> Image.Image:
    """A gate arm: slanting red and white bands."""
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    red = ((x + y) // (w // 10)) % 2 == 0
    return Image.fromarray(np.where(red[..., None], RED, WHITE).astype(np.uint8))


def _ahead(w: int, h: int) -> Image.Image:
    """The railway-crossing-ahead sign (yellow; the plate is turned by its mesh, so the picture
    is drawn turned back by 45 degrees): a track crossing a road."""
    s = 4 * w
    img = Image.new("RGB", (s, s), (240, 190, 24))
    d = ImageDraw.Draw(img)
    m, r = s / 2, s * 0.3
    d.rectangle([m - s * 0.035, m - r, m + s * 0.035, m + r], fill=(16, 16, 16))
    for k in (-1, 1):
        d.line([m - r, m + r * 0.35 + k * s * 0.05, m + r, m - r * 0.35 + k * s * 0.05],
               fill=(16, 16, 16), width=int(s * 0.03))  # fmt: skip
    for t in np.linspace(-0.85, 0.85, 7):
        x, y = m + t * r, m - t * r * 0.35
        d.line([x - s * 0.02, y - s * 0.09, x + s * 0.02, y + s * 0.09], fill=(16, 16, 16),
               width=int(s * 0.025))  # fmt: skip
    img = img.rotate(45, resample=Image.BICUBIC, fillcolor=(240, 190, 24))
    d = ImageDraw.Draw(img)
    d.rectangle([s * 0.02, s * 0.02, s * 0.98, s * 0.98], outline=(16, 16, 16), width=s // 50)
    return img.resize((w, h), Image.LANCZOS)


# The leaf's right half, on a unit square around its centre (y down).
_LEAF = ((0, -0.95), (0.17, -0.63), (0.36, -0.73), (0.27, -0.18), (0.53, -0.45), (0.6, -0.3),
         (0.88, -0.35), (0.78, -0.08), (0.9, 0.02), (0.45, 0.38), (0.5, 0.55), (0.04, 0.48),
         (0.05, 0.95))  # fmt: skip


def _flag(w: int, h: int) -> Image.Image:
    img = Image.new("RGB", (4 * w, 4 * h), (240, 240, 238))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 4 * h], fill=RED)
    d.rectangle([3 * w, 0, 4 * w, 4 * h], fill=RED)
    half = np.array(_LEAF)
    pts = np.concatenate([half, (half * (-1, 1))[::-1]]) * h * 1.55 + (2 * w, 2 * h)
    d.polygon([tuple(p) for p in pts], fill=RED)
    return img.resize((w, h), Image.LANCZOS)


@functools.cache
def atlas_image() -> Image.Image:
    img = np.zeros((ATLAS_PX, ATLAS_PX, 3), np.float32)
    for k, colour in enumerate(SWATCHES.values()):
        r, c = k // 8 * CELL, k % 8 * CELL
        img[r : r + CELL, c : c + CELL] = colour
    img += _spectral_noise((ATLAS_PX, ATLAS_PX), _rng(41), beta=0.6)[..., None] * 3.0
    out = _to_image(img)
    for name, paint in (("board", _board), ("gate", _gate), ("ahead", _ahead), ("flag", _flag)):
        x0, y0, x1, y1 = _PICTURES[name]
        out.paste(paint(x1 - x0, y1 - y0), (x0, y0))
    return out


def _track(size: int = 256) -> Image.Image:
    """u across the track, v along it."""
    rng = _rng(42)
    stones = _spectral_noise((size, size), rng, beta=0.2)
    soft = _spectral_noise((size, size), rng, beta=1.6)
    rgb = np.array([124.0, 118.0, 110.0]) * (1 + 0.16 * stones + 0.05 * soft)[..., None]
    x = np.abs((np.arange(size) + 0.5) / size - 0.5) * TRACK_TOP_M
    rust = np.exp(-(((x - 0.72) / 0.22) ** 2))[None, :, None]  # brake dust beside the rails
    rgb = rgb * (1 - 0.28 * rust * np.array([0.7, 1.0, 1.2]))
    tie = x < 1.3
    pitch = size // 4
    grain = _spectral_noise((size, size), rng, beta=1.0)
    for k in range(4):
        y0 = k * pitch + pitch // 2 - int(0.12 / TRACK_TILE_M * size)
        y1 = y0 + int(0.24 / TRACK_TILE_M * size)
        wood = np.array([88.0, 76.0, 66.0]) * (1 + 0.1 * grain[y0:y1, :, None])
        rgb[y0:y1][:, tie] = wood[:, tie]
    return _to_image(rgb)


def _lattice(size: int = 128) -> Image.Image:
    """One bay: an X between two legs and a strut at its foot."""
    s = 4 * size
    img = Image.new("RGBA", (s, s), (150, 154, 156, 0))
    d = ImageDraw.Draw(img)
    steel = (150, 154, 156, 255)
    d.line([0, 0, s, s], fill=steel, width=s // 22)
    d.line([0, s, s, 0], fill=steel, width=s // 22)
    d.rectangle([0, s - s // 26, s, s], fill=steel)
    out = np.asarray(img.resize((size, size), Image.LANCZOS)).copy()
    out[..., :3] = (150, 154, 156)
    return Image.fromarray(out)


@functools.cache
def landmark_texture(name: str) -> Texture:
    """The KN5 texture for `name` ("<stem>.dds" or "<stem>.png")."""
    stem, _, ext = name.rpartition(".")
    if stem == LATTICE:
        img = _lattice()
        data = encode_alpha_tested_dds(img, 0.5) if ext == "dds" else encode_png(img)
        return Texture(name=name, data=data)
    return kn5_texture(name, {ATLAS: atlas_image, TRACK: _track}[stem](), "BC1", mipmaps=True)
