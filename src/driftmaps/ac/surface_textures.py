"""Textures of the ground beside and under the car: asphalt in three ages, crushed-stone
shoulders with a ragged grass edge, curb and gutter, sidewalk concrete, summer lawn.

All painted by our own code (no photos). The colours were set against 48 daytime street photos of
the two test routes (docs/COLOURS.md): asphalt 100-125 grey, warmer and lighter with age;
concrete a little lighter than the road, not white; lawn about 0.8 times the road's lightness
with red nearly as strong as green. Street photos have an unknown exposure, so only the RATIOS
between surfaces are measured; `ROAD_GREY` sets the overall level and is the one number to
change if the road looks too light or too dark in the game.

Layouts (u to the right, v down; metres per repeat in `TILE_M`):
- "asphalt*": 16 m x 16 m. Nothing larger than about 4 m varies in it, so the repeat has no
  pattern to notice; larger variation comes from the map (`geometry.surface_look`).
- "shoulder": u = distance from the shoulder's OUTER edge (0 = grass), 4 m; stone after ~0.4 m.
- "curb": u = distance from the asphalt's edge, 1 m (`geometry.streetscape`: gutter to 0.30 m,
  face to 0.48 m, top to 0.63 m); v = 3 m along it.
- "walk": v along the sidewalk, 1.5 m with one joint; u across.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

from driftmaps.ac.textures import _rng, _spectral_noise, _to_image, _worley

__all__ = [
    "LAWN_RGB",
    "ROAD_GREY",
    "TILE_M",
    "asphalt",
    "crushed_stone",
    "curb",
    "flat_concrete",
    "lawn",
    "shoulder",
    "walk",
]

# Mean grey per asphalt age. Real roads in the street photos: 128-152 (exposure unknown).
ROAD_GREY = {"new": 101.0, "worn": 114.0, "old": 124.0}
_ROAD_TINT = {"new": (1.0, 0.998, 0.99), "worn": (1.015, 1.0, 0.965), "old": (1.025, 1.0, 0.955)}
LAWN_RGB = (88.0, 103.0, 50.0)
TILE_M = {"asphalt": 16.0, "shoulder": 4.0, "curb": (1.0, 3.0), "walk": 1.5, "gravel": 2.0,
          "concrete": 2.0}  # fmt: skip


def _mean(lum: np.ndarray, level: float) -> np.ndarray:
    return lum + (level - float(lum.mean()))


def asphalt(age: str = "worn", size: int = 2048) -> Image.Image:
    """Tileable asphalt, 16 m a side. Older asphalt shows more light aggregate."""
    level = ROAD_GREY[age]
    rng = _rng({"new": 101, "worn": 102, "old": 103}[age])
    shape = (size, size)
    px_m = size / TILE_M["asphalt"]
    grain = _spectral_noise(shape, rng, 0.35, cutoff=0.42)
    stones = _spectral_noise(shape, rng, 0.0, cutoff=0.5)
    # Soft unevenness between 0.4 m and 4 m only: larger patches would show the repeat.
    soft = _spectral_noise(shape, rng, 1.6, cutoff=1.0 / (0.5 * px_m), min_cycles=4.0)
    light = {"new": (2.7, 16.0), "worn": (2.2, 22.0), "old": (1.9, 24.0)}[age]
    lum = 7.0 * grain + 1.7 * soft
    lum = lum + np.where(stones > light[0], light[1], 0.0) - np.where(stones < -2.4, 20.0, 0.0)
    return _to_image(_mean(lum, level)[..., None] * np.array(_ROAD_TINT[age], np.float32))


def _stone_rgb(size: int, tile_m: float, seed: int) -> np.ndarray:
    """Compacted crushed limestone: 1-3 cm chips of light warm grey in stone dust."""
    rng = _rng(seed)
    shape = (size, size)
    cells = int(min(size // 5, tile_m / 0.024))
    f1, _, cell = _worley(size, cells, rng)
    tone = rng.normal(0.0, 1.0, cells * cells).astype(np.float32)[cell]
    warm = rng.random(cells * cells).astype(np.float32)[cell]
    chip = np.clip(1.25 - 1.6 * f1, 0.0, 1.0)  # the chip fades into dust: no dark outlines
    soft = _spectral_noise(shape, rng, 2.0, min_cycles=2.0)
    grain = _spectral_noise(shape, rng, 0.2)
    lum = 141.0 + 13.0 * tone * chip + 3.5 * soft + 6.0 * grain
    tint = np.stack([1.02 + 0.03 * warm, np.ones(shape, np.float32), 0.93 - 0.05 * warm], -1)
    return lum[..., None] * tint


def crushed_stone(size: int = 512) -> Image.Image:
    """Tileable fine crushed stone, 2 m a side (gravel lanes, lots and roads)."""
    return _to_image(_stone_rgb(size, TILE_M["gravel"], 111))


def _grass_rgb(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    patches = _spectral_noise(shape, rng, 3.0, min_cycles=1.5)
    mid = _spectral_noise(shape, rng, 1.8, min_cycles=1.5)
    blades = _spectral_noise(shape, rng, 0.4)
    lum = 1.0 + 0.045 * patches + 0.05 * mid + 0.12 * blades
    rgb = np.array(LAWN_RGB, np.float32) * lum[..., None]
    dry = np.clip((patches + 0.6 * mid - 0.9) / 2.5, 0.0, 1.0)[..., None] * 0.35
    return rgb * (1.0 - dry) + np.array([124.0, 116.0, 70.0], np.float32) * dry


def lawn(size: int = 512) -> Image.Image:
    """Tileable summer lawn: mown grass with a few drier patches."""
    return _to_image(_grass_rgb((size, size), _rng(121)))


def shoulder(size: int = 1024) -> Image.Image:
    """A gravel shoulder, 4 m a side: grass creeping in raggedly at u = 0, crushed stone after."""
    rng = _rng(131)
    tile = TILE_M["shoulder"]
    rgb = _stone_rgb(size, tile, 132)
    # Verge grass is thinner and duller than a lawn, with dust from the stone in it.
    grass = 0.72 * _grass_rgb((size, size), rng) + 0.28 * np.array([104.0, 97.0, 68.0], np.float32)
    grass *= 0.92
    u = (np.arange(size) + 0.5) / size * tile
    along = _spectral_noise((size, size), rng, 2.0, cutoff=0.03)[:, :1]  # one value per row
    tufts = _spectral_noise((size, size), rng, 1.8, cutoff=0.12, min_cycles=8.0)
    blades = _spectral_noise((size, size), rng, 0.3)
    edge = 0.24 + 0.10 * along
    k = (edge - u[None, :]) / 0.10 + 0.9 * tufts * np.exp(-u[None, :] / 0.45) + 0.35 * blades
    # The last pixels before the wrap are stone, so the grass never bleeds in from the far side.
    w = np.clip(k + 0.2, 0.0, 1.0)
    w[:, u > 1.1] = 0.0
    return _to_image(rgb * (1.0 - w[..., None]) + grass * w[..., None])


def _concrete_lum(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    """Clean broom-finished concrete, mean 0: fine grain, hardly any blotches."""
    return (4.0 * _spectral_noise(shape, rng, 0.3) + 2.0 * _spectral_noise(shape, rng, 1.6,
            min_cycles=2.0))  # fmt: skip


CONCRETE_TINT = np.array([1.025, 1.0, 0.935], np.float32)  # pale and warm


def flat_concrete(size: int = 256) -> Image.Image:
    """Tileable plain concrete, 2 m a side (islands, aprons)."""
    lum = 154.0 + _concrete_lum((size, size), _rng(141))
    return _to_image(lum[..., None] * CONCRETE_TINT)


def walk(size: int = 256) -> Image.Image:
    """Sidewalk concrete, 1.5 m a side, with a tooled joint across it at v = 0."""
    lum = 154.0 + _concrete_lum((size, size), _rng(142))
    row = np.minimum(np.arange(size), size - np.arange(size)) / size * TILE_M["walk"]
    lum -= 30.0 * np.exp(-((row / 0.012) ** 2))[:, None]
    return _to_image(lum[..., None] * CONCRETE_TINT)


def brick_walk(size: int = 512) -> Image.Image:
    """A crosswalk of red paving in pale concrete frames, two panels over its width (v): bricks
    of 20 x 10 cm in each, worn by the tyres."""
    rng = _rng(151)
    at = (np.arange(size) + 0.5) / size * 2.0
    y, x = np.meshgrid(at % 1.0, at % 1.0, indexing="ij")
    frame = np.minimum(np.minimum(x, 1.0 - x), np.minimum(y, 1.0 - y)) < 0.055
    rows, cols = 13, 6
    r = (y * rows).astype(int)
    c = x * cols + 0.5 * (r % 2)
    tone = rng.normal(0.0, 7.0, (rows, cols + 1))[r, c.astype(int)]
    joint = (np.abs(c % 1.0 - 0.5) > 0.47) | (np.abs((y * rows) % 1.0 - 0.5) > 0.43)
    rgb = np.array([150.0, 106.0, 90.0]) + tone[..., None] - 16.0 * joint[..., None]
    rgb = np.where(frame[..., None], np.array([172.0, 162.0, 146.0]), rgb)
    wear = _spectral_noise((size, size), rng, 1.6, min_cycles=2.0)
    return _to_image((rgb * (1.0 + 0.05 * wear[..., None])).astype(np.float32))


def rainbow_walk(size: int = 256) -> Image.Image:
    """A crosswalk in the colours of the rainbow, a stripe each along it, between two white
    lines."""
    stripes = [(232, 232, 226), (196, 62, 58), (222, 128, 58), (226, 196, 78), (84, 146, 92),
               (70, 104, 168), (120, 82, 146), (232, 232, 226)]  # fmt: skip
    edge = np.array([0.0, 0.07, *np.linspace(0.07, 0.93, 7)[1:], 1.0])
    v = (np.arange(size) + 0.5) / size
    rgb = np.array(stripes, np.float32)[np.searchsorted(edge, v) - 1][:, None, :]
    wear = _spectral_noise((size, size), _rng(152), 1.6, min_cycles=2.0)
    return _to_image((rgb * (1.0 + 0.05 * wear[..., None])).astype(np.float32))


def curb(width: int = 256, height: int = 512) -> Image.Image:
    """Curb and gutter in section (module notes): a gutter a little darker than the
    rest, a thin shaded foot, then the pale face, a crisp light edge and the top. The steps are
    sharp: the mesh is one ramp with its normals up, so any gradient here looks like a round
    hump."""
    rng = _rng(143)
    u = (np.arange(width) + 0.5) / width
    knots = [0.0, 0.015, 0.03, 0.280, 0.290, 0.305, 0.315, 0.465, 0.475, 0.505, 0.515, 0.66,
             0.88, 0.95, 1.0]  # fmt: skip
    # The end is the gutter's colour again: the texture repeats, and u = 0 blends with u = 1.
    level = [110, 112, 136, 138, 106, 108, 154, 158, 184, 184, 170, 168, 168, 110, 110]
    lum = np.interp(u, knots, level)[None, :] + _concrete_lum((height, width), rng)
    stain = _spectral_noise((height, width), rng, 2.2, min_cycles=2.0)
    lum = lum + 3.0 * stain * (u < 0.3)[None, :]
    row = np.minimum(np.arange(height), height - np.arange(height)) / height * TILE_M["curb"][1]
    lum -= 26.0 * np.exp(-((row / 0.012) ** 2))[:, None]
    return _to_image(lum[..., None] * CONCRETE_TINT)
