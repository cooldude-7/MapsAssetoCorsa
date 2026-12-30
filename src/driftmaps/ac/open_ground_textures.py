"""Textures of footpaths, squares, golf courses, flower beds and pools (`geometry.open_ground`),
painted here like all others. Tiling, planar UVs, `TILE_M` metres per repeat; BC1 with mips.
"""

from __future__ import annotations

import functools
import math

import numpy as np
from PIL import Image
from scipy import ndimage

from driftmaps.ac.model import Texture
from driftmaps.ac.saved import saved
from driftmaps.ac.surface_textures import CONCRETE_TINT, _concrete_lum
from driftmaps.ac.textures import _rng, _spectral_noise, _to_image, grass_texture, kn5_texture

__all__ = ["TILE_M", "open_ground_texture"]

TILE_M = {
    "dm_og_slabs": 3.0,  # sidewalk concrete in 1.5 m slabs
    "dm_og_pavers": 1.2,
    "dm_og_wood": 1.4,  # a boardwalk: planks across v
    "dm_og_trail": 3.0,  # trodden earth
    "dm_og_screenings": 2.0,  # the fine limestone of park paths
    "dm_og_green": 4.0,
    "dm_og_fairway": 14.0,  # two mowing stripes
    "dm_og_sand": 3.0,
    "dm_og_flowers": 3.0,
    "dm_og_pool": 5.0,
    "dm_og_pit": 1.0,  # a street tree's opening in the pavement, one per tile
}


def _grain(size: int, colour, seed: int, amp: float, fine: float, beta: float = 2.0):
    rng = _rng(seed)
    soft = _spectral_noise((size, size), rng, beta=beta, min_cycles=1.5)
    grain = _spectral_noise((size, size), rng, beta=0.3)
    return np.asarray(colour, np.float32) * (1 + amp * soft[..., None] + fine * grain[..., None])


def _slabs(size: int = 512) -> Image.Image:
    """2 x 2 broom-finished slabs with tooled joints, the colour of the sidewalk beside them."""
    rng = _rng(311)
    lum = 154.0 + _concrete_lum((size, size), rng)
    at = (np.arange(size) + 0.5) / size * 2.0
    y, x = np.meshgrid(at, at, indexing="ij")
    tone = np.array([[1.5, -2.0], [-1.0, 2.5]], np.float32)
    lum += tone[y.astype(int) % 2, x.astype(int) % 2]
    for a in (x, y):
        d = np.abs((a + 0.5) % 1.0 - 0.5) * 1.5  # metres from the joint
        lum -= 30.0 * np.exp(-((d / 0.012) ** 2))
    return _to_image(lum[..., None] * CONCRETE_TINT)


def _pavers(size: int = 512) -> Image.Image:
    """Concrete pavers, 40 x 20 cm in running bond, in three warm greys."""
    rng = _rng(312)
    rows, cols = 8, 4
    at = (np.arange(size) + 0.5) / size
    y, x = np.meshgrid(at * rows, at * cols, indexing="ij")
    r = y.astype(int)
    x = x + 0.5 * (r % 2)
    c = x.astype(int) % cols
    tones = np.array([[158, 146, 130], [142, 130, 116], [168, 152, 134]], np.float32)
    rgb = tones[rng.integers(0, 3, (rows, cols))[r, c]]
    rgb = rgb * (1 + 0.05 * _spectral_noise((size, size), rng, beta=0.4)[..., None])
    dx = np.abs((x + 0.5) % 1.0 - 0.5) * 0.4
    dy = np.abs((y + 0.5) % 1.0 - 0.5) * 0.2
    gap = np.exp(-((np.minimum(dx, dy) / 0.005) ** 2))
    return _to_image(rgb * (1 - 0.4 * gap[..., None]))


def _wood(size: int = 256) -> Image.Image:
    rng = _rng(313)
    n = 10  # 14 cm planks
    k = np.arange(size) * n // size
    tone = (1 + 0.10 * (rng.random(n) - 0.5))[k]
    along = _spectral_noise((size, size), rng, beta=1.2)
    along = 0.5 * (along + np.roll(along, 1, axis=1))
    rgb = np.array([134, 122, 106], np.float32) * (tone[:, None, None] + 0.05 * along[..., None])
    d = np.abs((np.arange(size) / size * n + 0.5) % 1.0 - 0.5) * 0.14
    return _to_image(rgb * (1 - 0.65 * np.exp(-((d / 0.006) ** 2)))[:, None, None])


def _mown(size: int, rgb, seed: int, contrast: float) -> np.ndarray:
    """Short grass: `grass_texture` without its bare spots and wide patches."""
    lum = np.asarray(grass_texture(size, seed=seed), np.float32).mean(axis=2)
    wide = ndimage.gaussian_filter(lum, size / 24, mode="wrap")
    lum = contrast * (lum - wide) / lum.mean() + 0.25 * contrast * (wide / wide.mean() - 1)
    return np.array(rgb, np.float32) * (1 + lum[..., None])


def _green(size: int = 256) -> Image.Image:
    return _to_image(_mown(size, (100, 130, 62), 314, 0.35))


def _fairway(size: int = 512) -> Image.Image:
    at = np.arange(size) / size
    # The mower turns at the ends: a light stripe and a dark one, soft at the joint.
    stripe = 1 + 0.07 * np.clip(6.0 * np.sin(2 * np.pi * at), -1, 1)
    base = _mown(size, (86, 114, 54), 315, 0.5)
    return _to_image(base * stripe[None, :, None].astype(np.float32))


def _flowers(size: int = 512) -> Image.Image:
    """Bark mulch under clumps of low plants, every clump in blossom of one colour."""
    rng = _rng(316)
    rgb = _grain(size, (92, 68, 48), 317, 0.10, 0.22)
    leaf = _grain(size, (62, 96, 42), 318, 0.10, 0.25)
    kinds = np.array([[206, 60, 72], [232, 190, 64], [236, 232, 224], [150, 92, 170],
                      [226, 120, 60]], np.float32)  # fmt: skip
    n = 9  # clumps along a side
    at = np.arange(size)
    y, x = np.meshgrid(at, at, indexing="ij")

    def blob(cx: float, cy: float, r: float) -> np.ndarray:  # 1 in the middle, 0 at the rim
        dx = (x - cx + size / 2) % size - size / 2
        dy = (y - cy + size / 2) % size - size / 2
        return 1.0 - np.hypot(dx, dy) / r

    for row in range(n):
        for col in range(n):
            cx, cy = ((np.array([col, row]) + 0.5 + rng.uniform(-0.18, 0.18, 2)) * size / n)
            r = size / n * rng.uniform(0.46, 0.60)
            b = blob(cx, cy, r)
            rgb[b > 0] = (leaf * (0.75 + 0.4 * np.clip(b, 0, 1))[..., None])[b > 0]
            colour = kinds[(row // 2) % len(kinds)]
            for _ in range(26):
                a, d = rng.uniform(0, 2 * np.pi), r * 0.85 * math.sqrt(rng.random())
                f = blob(cx + d * math.cos(a), cy + d * math.sin(a), size * 0.0075)
                rgb[f > 0] = colour * rng.uniform(0.85, 1.08)
    return _to_image(rgb)


def _pool(size: int = 256) -> Image.Image:
    """Pool water over a pale liner, with the light's net on the bottom."""
    rng = _rng(319)
    ripple = _spectral_noise((size, size), rng, beta=2.0, min_cycles=3.0)
    net = np.exp(-((ripple / 0.16) ** 2))
    rgb = np.array([76, 150, 166], np.float32) * (1 + 0.03 * ripple[..., None])
    return _to_image(rgb + 26.0 * net[..., None])


def _pit(size: int = 128) -> Image.Image:
    """Bark mulch in a dark steel frame."""
    rgb = _grain(size, (84, 64, 46), 323, 0.08, 0.25)
    at = np.minimum(np.arange(size), size - 1 - np.arange(size)) / size
    edge = np.minimum(at[:, None], at[None, :])
    rgb[edge < 0.05] = (58, 58, 58)
    return _to_image(rgb)


_PAINTERS = {
    "dm_og_slabs": _slabs,
    "dm_og_pavers": _pavers,
    "dm_og_wood": _wood,
    "dm_og_trail": lambda: _to_image(_grain(256, (128, 108, 80), 320, 0.10, 0.10)),
    "dm_og_screenings": lambda: _to_image(_grain(256, (158, 148, 130), 321, 0.04, 0.10)),
    "dm_og_green": _green,
    "dm_og_fairway": _fairway,
    "dm_og_sand": lambda: _to_image(_grain(256, (214, 200, 168), 322, 0.03, 0.04)),
    "dm_og_flowers": _flowers,
    "dm_og_pool": _pool,
    "dm_og_pit": _pit,
}


@functools.cache
def open_ground_texture(name: str) -> Texture:
    """The KN5 texture for `name` ("<stem>.dds" or "<stem>.png")."""
    stem = name.rpartition(".")[0]
    return Texture(name, saved(f"open ground {name}", lambda: kn5_texture(
        name, _PAINTERS[stem](), "BC1", mipmaps=True).data))  # fmt: skip
