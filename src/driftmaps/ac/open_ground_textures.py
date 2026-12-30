"""Textures of footpaths, squares, golf courses, flower beds and pools (`geometry.open_ground`),
painted here like all others. Tiling, planar UVs, `TILE_M` metres per repeat; BC1 with mips.
"""

from __future__ import annotations

import functools

import numpy as np
from PIL import Image

from driftmaps.ac.model import Texture
from driftmaps.ac.saved import saved
from driftmaps.ac.surface_textures import CONCRETE_TINT, _concrete_lum
from driftmaps.ac.textures import _rng, _spectral_noise, _to_image, grass_texture, kn5_texture

__all__ = ["TILE_M", "open_ground_texture"]

TILE_M = {
    "dm_og_slabs": 3.0,  # sidewalk concrete in 1.5 m slabs
    "dm_og_pavers": 1.6,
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


def _green(size: int = 256) -> Image.Image:
    base = np.asarray(grass_texture(size, seed=314), np.float32)
    lum = base.mean(axis=2, keepdims=True) / base.mean()
    return _to_image(np.array([100, 130, 62], np.float32) * (1 + 0.35 * (lum - 1)))


def _fairway(size: int = 512) -> Image.Image:
    base = np.asarray(grass_texture(size, seed=315), np.float32)
    lum = base.mean(axis=2, keepdims=True) / base.mean()
    base = np.array([86, 114, 54], np.float32) * (1 + 0.4 * (lum - 1))
    at = np.arange(size) / size
    # The mower turns at the ends: a light stripe and a dark one, soft at the joint.
    stripe = 1 + 0.055 * np.clip(6.0 * np.sin(2 * np.pi * at), -1, 1)
    return _to_image(base * stripe[None, :, None].astype(np.float32))


def _flowers(size: int = 256) -> Image.Image:
    """Bark mulch, half covered by low plants, with blossoms in drifts of one colour."""
    rng = _rng(316)
    mulch = _grain(size, (92, 68, 48), 317, 0.10, 0.22)
    leaf = _grain(size, (62, 92, 42), 318, 0.12, 0.20)
    where = _spectral_noise((size, size), rng, beta=1.6, min_cycles=4.0)
    cover = np.clip(2.5 * (where + 0.35), 0, 1)[..., None]
    rgb = mulch * (1 - cover) + leaf * cover
    kinds = np.array([[206, 60, 72], [232, 190, 64], [236, 232, 224], [150, 92, 170],
                      [226, 120, 60]], np.float32)  # fmt: skip
    drift = _spectral_noise((size, size), rng, beta=2.4, min_cycles=2.0)
    kind = np.clip(((drift + 1.5) / 3.0 * len(kinds)).astype(int), 0, len(kinds) - 1)
    dots = _spectral_noise((size, size), rng, beta=0.6, cutoff=0.35)
    bloom = (dots > 1.15) & (cover[..., 0] > 0.5)
    rgb[bloom] = kinds[kind[bloom]]
    return _to_image(rgb).resize((2 * size, 2 * size), Image.LANCZOS)


def _pool(size: int = 256) -> Image.Image:
    """Pool water over a pale liner, with the light's net on the bottom."""
    rng = _rng(319)
    ripple = _spectral_noise((size, size), rng, beta=2.0, min_cycles=3.0)
    net = np.exp(-((ripple / 0.16) ** 2))
    rgb = np.array([72, 158, 176], np.float32) * (1 + 0.03 * ripple[..., None])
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
