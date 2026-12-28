"""The extra textures of the graphics option, all generated: normal maps, reflection maps and
night windows. They are DDS files next to `ext_config.ini`; the KN5's own textures stay as
they are.

Normal maps come from a height field in metres. x to the right is +u; the green channel grows
where the surface tips towards the image's bottom ("DirectX" style, which AC is said to use:
ASSUMED; if bumps look like dents in game, `GREEN_DOWN` is the switch). Alpha is not used.

`building_*` maps share the layout of the building atlas (`ac.building_textures`): bands,
window slots, brick courses and shingle rows are at the same places as in the painted atlas.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import numpy as np
from PIL import Image
from scipy import ndimage

from driftmaps.ac import model_textures as models
from driftmaps.ac import surface_textures as surface
from driftmaps.ac.building_textures import (
    ATLAS_U_M,
    BAND_COUNT,
    STYLES,
    WINDOWED,
    BuildingStyle,
    building_atlas,
)
from driftmaps.ac.textures import _rng, _spectral_noise, encode_dds

GREEN_DOWN = True
CONCRETE_TILE_M = 2.0  # bridges and walls (geometry.barriers)
PAVER_TILE_M = 2.0

ATLAS_PX = 1024  # the painted atlas's width
# Bands whose whole wall is one night picture (shop fronts, glass walls).
FULL_WALL = frozenset({"storefront", "curtain_wall"})
RIBBONS = frozenset({"institutional_buff", "institutional_red"})
OTHER_WINDOWS = frozenset({"commercial", "precast"})
LIT_STYLES = WINDOWED | FULL_WALL | RIBBONS | OTHER_WINDOWS


def normal_map(
    height_m: np.ndarray, texel_m: float, strength: float = 1.0, wrap_y: bool = True
) -> np.ndarray:
    """RGB uint8 normals of a height field that repeats left-right (and up-down)."""
    h = np.asarray(height_m, np.float64)
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * texel_m)
    if wrap_y:
        dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * texel_m)
    else:
        dy = np.gradient(h, texel_m, axis=0)
    nx, ny = -dx * strength, -dy * strength  # ny: towards the image's bottom
    if not GREEN_DOWN:
        ny = -ny
    ln = np.sqrt(nx * nx + ny * ny + 1.0)
    n = np.stack([nx / ln, ny / ln, 1.0 / ln], axis=-1)
    return np.clip(np.rint((n * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)


def _image(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), "RGB")


# --------------------------------------------------------------------------------------------
# Ground surfaces
# --------------------------------------------------------------------------------------------


def relief_normal(
    img: Image.Image, texel_m: tuple[float, float], per_level_m: float, *,
    columns: bool = False, wrap_y: bool = True,
) -> Image.Image:  # fmt: skip
    """Normals that fit a painted texture: what is lighter than its surroundings stands
    `per_level_m` higher per grey level, dark joints lie deeper. Only detail smaller than some
    24 texels counts. `columns`: each column's own level is not relief (painted shading)."""
    lum = np.asarray(img.convert("RGB"), np.float64).mean(axis=2)
    if columns:
        lum = lum - lum.mean(axis=0, keepdims=True)
    mode = ("wrap" if wrap_y else "nearest", "wrap")
    fine = np.clip(lum - ndimage.gaussian_filter(lum, 12, mode=mode), -40, 40) * per_level_m
    tu, tv = texel_m
    # `normal_map` has square texels: stretch the slopes along v afterwards by the ratio.
    n = normal_map(fine, tu, 1.0, wrap_y).astype(np.float64) / 127.5 - 1.0
    n[..., 1] *= tu / tv
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return _image((n * 0.5 + 0.5) * 255)


# The ground textures of `ac.surface_textures`: painter, metres per repeat (u, v), relief per grey
# level, and whether the columns carry painted shading. Their colours are never replaced.
_GROUND: dict[str, tuple[Callable[[], Image.Image], tuple[float, float], float, bool]] = {
    "gfx_asphalt_nm.dds": (lambda: surface.asphalt("worn"), (16.0, 16.0), 1.2e-4, False),
    "gfx_asphalt_new_nm.dds": (lambda: surface.asphalt("new"), (16.0, 16.0), 1.2e-4, False),
    "gfx_asphalt_old_nm.dds": (lambda: surface.asphalt("old"), (16.0, 16.0), 1.2e-4, False),
    "gfx_shoulder_nm.dds": (surface.shoulder, (4.0, 4.0), 1.2e-4, False),
    "gfx_gravel_nm.dds": (surface.crushed_stone, (2.0, 2.0), 1.2e-4, False),
    "gfx_curb_nm.dds": (surface.curb, surface.TILE_M["curb"], 8e-5, True),
    "gfx_walk_nm.dds": (surface.walk, (1.5, 1.5), 8e-5, False),
    "gfx_flat_nm.dds": (surface.flat_concrete, (2.0, 2.0), 8e-5, False),
}


def ground_normal(name: str) -> Image.Image:
    paint, (tu, tv), k, columns = _GROUND[name]
    img = paint()
    return relief_normal(img, (tu / img.width, tv / img.height), k, columns=columns)


def concrete_normal(size: int) -> Image.Image:
    """Broom-finished concrete: fine brush lines, a few pits, and grooves at the joints of the
    painted concrete (`geometry.barriers.concrete_texture`: the top and the middle row)."""
    rng = _rng(72)
    shape = (size, size)
    lines = ndimage.gaussian_filter1d(rng.standard_normal(shape), size / 40, axis=1, mode="wrap")
    lines = lines / lines.std()
    pits = np.clip(_spectral_noise(shape, rng, beta=0.8) - 2.2, 0.0, 1.0)
    height = 0.00035 * lines - 0.0015 * pits
    texel = CONCRETE_TILE_M / size
    row = np.arange(size)
    d = np.minimum(np.abs(row - size // 2), np.minimum(row, size - row)) * texel
    height = height - (0.005 * np.clip(1.0 - d / 0.008, 0.0, 1.0))[:, None]
    return Image.fromarray(normal_map(height, texel), "RGB")


def pavers_normal(size: int) -> Image.Image:
    """The running bond of `geometry.roundabouts.pavers_texture`: 8 rows of 4 bricks."""
    y, x = (np.mgrid[0:size, 0:size] + 0.5) / size
    row = np.floor(y * 8)
    u = (x * 4 + (row % 2) * 0.5) % 1.0
    v = (y * 8) % 1.0
    edge_m = np.minimum(np.minimum(u, 1 - u) * PAVER_TILE_M / 4,
                        np.minimum(v, 1 - v) * PAVER_TILE_M / 8)  # fmt: skip
    height = 0.006 * np.clip(edge_m / 0.012, 0.0, 1.0) ** 0.5
    height = height + 0.0004 * _spectral_noise((size, size), _rng(74), beta=0.8)
    return Image.fromarray(normal_map(height, PAVER_TILE_M / size), "RGB")


# --------------------------------------------------------------------------------------------
# Buildings
# --------------------------------------------------------------------------------------------


def _bands() -> dict[str, np.ndarray]:
    atlas = _atlas_pixels()
    h = ATLAS_PX // 16
    return {s.name: atlas[s.band * h : (s.band + 1) * h] for s in STYLES}


@functools.cache
def _atlas_pixels() -> np.ndarray:
    return np.asarray(building_atlas(ATLAS_PX), np.float32)


@functools.cache
def glass_masks() -> dict[str, np.ndarray]:
    """Where each lit style's band shows glass (bool, one band at the atlas's size)."""
    out = {}
    for name, px in _bands().items():
        if name not in LIT_STYLES:
            continue
        r, g, b = px[..., 0], px[..., 1], px[..., 2]
        h = px.shape[0]
        ppm = ATLAS_PX / ATLAS_U_M
        if name == "curtain_wall":  # vision glass above the spandrel, between the mullions
            m = (b > r + 18) & (np.arange(h)[:, None] < h - round(0.85 * ppm) - 1)
        else:
            m = (b > r + 7) & (b >= g) & (r + g + b < 330)
        # Bluish walls and joints are not glass: keep solid patches only.
        m = ndimage.binary_opening(m, np.ones((3, 3)))
        rows = np.arange(h)[:, None]
        if name == "storefront":  # the glazing sits under the sign fascia
            m &= rows >= h - round(2.3 * ppm)
        elif name != "curtain_wall":
            m &= (rows >= h - round(2.6 * ppm)) & (rows < h - round(0.8 * ppm))
        out[name] = m
    return out


@functools.cache
def window_rects() -> dict[int, tuple[tuple[float, float, float, float], ...]]:
    """Atlas band -> UV boxes (u0, v0, u1, v1) of its windows, frame included; a shop front
    or a glass wall is one box as wide as the atlas."""
    h, total = ATLAS_PX // 16, ATLAS_PX // 16 * BAND_COUNT
    band = {s.name: s.band for s in STYLES}
    out = {}
    for name, m in glass_masks().items():
        top = band[name] * h
        if name in FULL_WALL:
            out[band[name]] = ((0.0, (top + 1.5) / total, 1.0, (top + h - 1.5) / total),)
            continue
        joined = ndimage.binary_closing(np.pad(m, 6), np.ones((5, 5)))[6:-6, 6:-6]
        label, _ = ndimage.label(joined)
        rects = []
        for sy, sx in ndimage.find_objects(label):
            if sy.stop - sy.start < 8 or sx.stop - sx.start < 6:
                continue
            x0, x1 = max(0, sx.start - 2), min(ATLAS_PX, sx.stop + 2)
            y0, y1 = max(2, sy.start - 2), min(h - 2, sy.stop + 2)
            rects.append((x0 / ATLAS_PX, (top + y0) / total, x1 / ATLAS_PX, (top + y1) / total))
        if rects:
            out[band[name]] = tuple(sorted(rects))
    return out


def _upscale(a: np.ndarray, k: int) -> np.ndarray:
    return a if k == 1 else np.repeat(np.repeat(a, k, 0), k, 1)


def _wall_height(s: BuildingStyle, px: np.ndarray, size: int) -> np.ndarray:
    """Height (metres) of one band at `size` texels per atlas width, with the periods of the
    painters in `ac.building_textures`."""
    k = size // ATLAS_PX
    h, w = size // 16, size
    ppm = size / ATLAS_U_M
    y, x = np.arange(h)[:, None] + 0.5, np.arange(w)[None, :] + 0.5
    name = s.name

    def ribs(period_m: float, wide: float, height: float) -> np.ndarray:
        n = max(1, round(w / (period_m * ppm)))
        p = (x * n / w) % 1.0
        ramp = np.clip(np.minimum(p, wide - p) / (0.25 * wide), 0.0, 1.0)
        return np.broadcast_to(height * ramp, (h, w)).copy()

    if name.startswith("siding"):
        return np.broadcast_to(0.011 * ((y / (0.18 * ppm)) % 1.0), (h, w)).copy()
    if name.startswith(("brick", "institutional")):
        course = 0.075 * ppm
        n = max(1, round(w / (0.2 * ppm)))
        row = np.floor(y / course)
        u = ((x + (row % 2) * w / n * 0.5) * n / w) % 1.0
        v = (y / course) % 1.0
        # Soft mortar edges: at this size a course is only 2-3 texels tall.
        joint = np.maximum(np.clip(1.0 - np.minimum(u, 1 - u) * 0.2 / 0.012, 0, 1),
                           np.clip(1.0 - np.minimum(v, 1 - v) * 0.075 / 0.012, 0, 1))  # fmt: skip
        return -0.006 * joint
    if name.startswith("shingle"):
        course = h / 12
        row = np.floor(y / course)
        phase = (y / course) % 1.0
        slot = (((x + (row % 2) * 0.8 * course) / (1.6 * course)) % 1.0 < 0.05) & (phase > 0.4)
        return 0.008 * phase - 0.004 * slot
    if name in ("metal_grey", "metal_green", "metal_red", "metal_charcoal", "metal_blue"):
        return ribs(0.2285, 0.18, 0.012)
    if name == "steel_white":
        return ribs(0.229, 0.24, 0.015)
    if name == "board_white":
        return ribs(0.4, 0.2, 0.012)
    # Everything else: small bumps where the painted band changes tone (joints, stones).
    lum = px.mean(axis=2)
    fine = lum - ndimage.gaussian_filter(lum, (3, 3), mode=("nearest", "wrap"))
    return _upscale(np.clip(fine, -30, 30) * 0.00012, k)


@functools.cache
def building_normal(size: int = ATLAS_PX) -> Image.Image:
    """Normals of the whole building atlas; windows are flat glass set back in the wall."""
    bands, glass = _bands(), glass_masks()
    h = size // 16
    k = size // ATLAS_PX
    out = np.empty((h * BAND_COUNT, size, 3), np.uint8)
    out[:] = (128, 128, 255)
    for s in STYLES:
        height = _wall_height(s, bands[s.name], size)
        m = glass.get(s.name)
        if m is not None:
            pane = _upscale(m, k)
            frame = ndimage.binary_dilation(pane, iterations=2 * k)
            height = np.where(frame, 0.012, height)
            height = np.where(pane, -0.01, height)
        n = normal_map(height, ATLAS_U_M / size, 1.0, wrap_y=False)
        if m is not None:
            n[ndimage.binary_erosion(_upscale(m, k), iterations=k)] = (128, 128, 255)
        out[s.band * h : (s.band + 1) * h] = n
    return Image.fromarray(out, "RGB")


# (specular, gloss, reflection) of a band's wall or roof, 0..255.
_MATTE = (26, 20, 0)
_SHINE = {"metal": (120, 90, 40), "steel": (110, 80, 30), "siding": (60, 40, 8),
          "curtain": (90, 90, 60), "storefront": (60, 60, 10)}  # fmt: skip


@functools.cache
def building_maps() -> Image.Image:
    """txMaps of the building atlas: red = specular, green = gloss, blue = reflection
    (docs/research/ac_format.md §5). Only glass mirrors its surroundings."""
    glass = glass_masks()
    h = ATLAS_PX // 16
    out = np.empty((h * BAND_COUNT, ATLAS_PX, 3), np.uint8)
    out[:] = _MATTE
    for s in STYLES:
        shine = next((v for p, v in _SHINE.items() if s.name.startswith(p)), _MATTE)
        band = np.broadcast_to(np.array(shine, np.uint8), (h, ATLAS_PX, 3)).copy()
        if s.name in glass:
            band[glass[s.name]] = (255, 235, 255)
        out[s.band * h : (s.band + 1) * h] = band
    return Image.fromarray(out, "RGB")


# Lamp light behind curtains and blinds, sRGB; the weights say how common each is.
_ROOM_LIGHT = (((255, 176, 92), 0.40), ((255, 204, 140), 0.30), ((250, 226, 184), 0.18),
               ((214, 132, 60), 0.09), ((120, 160, 230), 0.03))  # fmt: skip
_OFFICE = (236, 240, 232)


@functools.cache
def building_night() -> Image.Image:
    """txEmissive of the building atlas: what a lit window shows at night. Only the lit-window
    meshes use it, so the pattern never decides whether a window is lit."""
    bands, glass = _bands(), glass_masks()
    h = ATLAS_PX // 16
    ppm = ATLAS_PX / ATLAS_U_M
    out = np.zeros((h * BAND_COUNT, ATLAS_PX, 3), np.float32)
    colours = np.array([c for c, _ in _ROOM_LIGHT], np.float32)
    weights = np.array([w for _, w in _ROOM_LIGHT])
    for s in STYLES:
        m = glass.get(s.name)
        if m is None:
            continue
        rng = _rng(9000 + s.band)
        band = np.zeros((h, ATLAS_PX, 3), np.float32)
        x = np.arange(ATLAS_PX)
        fall = np.linspace(1.12, 0.72, h, dtype=np.float32)[:, None]  # lamps hang high
        if s.name in FULL_WALL | RIBBONS:
            pane_m = {"storefront": 6.0, "curtain_wall": 1.5}.get(s.name, 1.2)
            n = math.ceil(ATLAS_U_M / pane_m)
            lit = {"storefront": 1.0, "curtain_wall": 0.55}.get(s.name, 0.7)
            on = np.where(rng.random(n) < lit, rng.uniform(0.6, 1.0, n), 0.06)
            pane = on[np.minimum((x / (pane_m * ppm)).astype(int), n - 1)]
            warm = (255, 236, 206) if s.name == "storefront" else _OFFICE
            band[:] = np.array(warm, np.float32) * pane[None, :, None].astype(np.float32)
        else:
            label, n = ndimage.label(ndimage.binary_closing(m, np.ones((3, 5))))
            pick = colours[rng.choice(len(colours), n + 1, p=weights)]
            pick = pick * rng.uniform(0.65, 1.0, (n + 1, 1)).astype(np.float32)
            if s.name in OTHER_WINDOWS:
                pick[:] = _OFFICE
            band = pick[label]
            folds = 1.0 + 0.12 * np.sin(x * 2 * np.pi / (0.16 * ppm))
            band = band * folds[None, :, None].astype(np.float32)
        band = band * fall[..., None] * m[..., None]
        if s.name == "storefront":  # the lit signs on the fascia, in their own colours
            px = bands[s.name]
            top, bot = h - round(2.93 * ppm), h - round(2.42 * ppm)
            wall = np.array([214, 206, 188], np.float32)
            sign = np.abs(px - wall).max(axis=2) > 45
            sign[:top] = sign[bot:] = False
            sign = ndimage.binary_closing(sign, np.ones((3, 9))) & (
                np.arange(h)[:, None] >= top) & (np.arange(h)[:, None] < bot)  # fmt: skip
            band = np.where(sign[..., None], np.clip(px * 1.1, 0, 255), band)
        out[s.band * h : (s.band + 1) * h] = band
    return _image(out)


# --------------------------------------------------------------------------------------------
# Detailed models (geometry.detail)
# --------------------------------------------------------------------------------------------


def house_normal() -> Image.Image:
    """Normals of the detailed houses' wall and roof atlas: brick joints, laps, shingles."""
    atlas = models.house_atlas()
    texel = (models.BAND_U_M / atlas.width, models.MODULE_M / 240)
    return relief_normal(atlas, texel, 8e-5, wrap_y=False)


def window_tiles() -> dict[str, tuple[float, float, float, float]]:
    """The window pictures of the detailed models' atlas: name -> (u0, v0, u1, v1)."""
    return {n: models.tile_uv(n) for n in models.TILES if n.startswith("win:")}


@functools.cache
def parts_night() -> Image.Image:
    """txEmissive of the detailed models' parts atlas: lit glass in its windows, all else dark."""
    atlas = np.asarray(models.parts_atlas().convert("RGB"), np.float32)
    out = np.zeros_like(atlas)
    colours = np.array([c for c, _ in _ROOM_LIGHT[:4]], np.float32)
    weights = np.array([w for _, w in _ROOM_LIGHT[:4]])
    rng = _rng(9100)
    for name in sorted(window_tiles()):
        x, y, w, h = models.TILES[name]
        px = atlas[y : y + h, x : x + w]
        # Panes are dark or bluish, blinds and curtains warm grey; frames are white or black.
        lum = px.mean(axis=2)
        frame = lum > 205 if ":white:" in name else np.abs(px - (44, 44, 46)).max(axis=2) < 3
        inside = np.zeros((h, w), bool)
        inside[6:-6, 6:-6] = True
        m = ndimage.binary_opening(inside & ~frame, np.ones((3, 3)))
        fall = np.linspace(1.12, 0.72, h, dtype=np.float32)[:, None, None]
        light = colours[rng.choice(len(colours), p=weights / weights.sum())] * rng.uniform(0.8, 1.0)
        shade = 1.0 + 0.10 * np.sin(np.arange(w) * 2 * np.pi / 20)[None, :, None]
        out[y : y + h, x : x + w] = light * fall * shade * m[..., None]
    return _image(out)


# --------------------------------------------------------------------------------------------
# Signal and street light lenses (inside the KN5)
# --------------------------------------------------------------------------------------------

LENS_CELLS = ("red", "amber", "green", "arrow", "lamp")
# Colours of an unlit lens; lit, the emissive value multiplies them.
_LENS_RGB = {"red": (112, 16, 12), "amber": (118, 66, 8), "green": (10, 92, 62),
             "lamp": (206, 204, 190)}  # fmt: skip


def lens_uv(cell: str) -> tuple[float, float, float, float]:
    """(u0, v0, u1, v1) of a lens cell, inset so mips don't bleed."""
    k = LENS_CELLS.index(cell)
    return (k + 0.06) / 8, 0.06, (k + 0.94) / 8, 0.94


def lens_texture() -> Image.Image:
    """Eight 64 px cells: round signal lenses on black visors, a left arrow, a lamp glass."""
    n = 64
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n - 0.5
    out = np.zeros((n, 8 * n, 3), np.float32)
    out[:] = (14, 14, 14)
    disc = np.clip((0.44 - np.hypot(x, y)) * n / 1.5, 0.0, 1.0)[..., None]
    grid = 0.9 + 0.1 * np.cos(x * 2 * np.pi * 9) * np.cos(y * 2 * np.pi * 9)
    for k, cell in enumerate(LENS_CELLS):
        part = out[:, k * n : (k + 1) * n]
        if cell == "lamp":
            part[:] = np.array(_LENS_RGB["lamp"]) * grid[..., None]
        elif cell == "arrow":
            head = (x < -0.05) & (np.abs(y) < (x + 0.38) * 0.95)
            shaft = (x >= -0.05) & (x < 0.34) & (np.abs(y) < 0.085)
            part[head | shaft] = _LENS_RGB["green"]
        else:
            part += disc * (np.array(_LENS_RGB[cell]) * grid[..., None] - part)
    return _image(out)


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def _dds(img: Image.Image, srgb: bool) -> bytes:
    return encode_dds(img, "BC1", True, srgb=srgb)


@functools.lru_cache(maxsize=32)
def texture_file(name: str, high: bool) -> bytes:
    """The DDS bytes of a texture next to the config (cached: building the same maps again
    for the next track would take half a minute)."""
    if name in _GROUND:
        return _dds(ground_normal(name), False)
    big = 2048 if high else 1024
    small = 1024 if high else 512
    return {
        "gfx_concrete_nm.dds": lambda: _dds(concrete_normal(small), False),
        "gfx_pavers_nm.dds": lambda: _dds(pavers_normal(small), False),
        "gfx_buildings_nm.dds": lambda: _dds(building_normal(big), False),
        "gfx_buildings_maps.dds": lambda: _dds(building_maps(), False),
        "gfx_buildings_night.dds": lambda: _dds(building_night(), True),
        "gfx_house_nm.dds": lambda: _dds(house_normal(), False),
        "gfx_parts_night.dds": lambda: _dds(parts_night(), True),
    }[name]()
