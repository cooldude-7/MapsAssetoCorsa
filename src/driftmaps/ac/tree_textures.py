"""Procedural tree atlas for the KN5 card trees (docs/research/scenery.md §4.1, §6, §7).

One RGBA atlas holds every silhouette the vegetation builder (`driftmaps.geometry.vegetation`)
uses: four broadleaf crowns (maple, oak, poplar, birch), three conifers (spruce, white pine,
cedar) and two shrubs. Everything is painted here from seeded noise with numpy, so we own the
pixels outright (no licence work) and the same size + seed always gives the same bytes.

How a tile is painted (at 2x supersampling, then box-filtered down):
- Crowns are built from many small "leaf clusters": blobs whose edges are eaten by fine leaf
  noise, shaded as little spheres lit from the upper left, darker towards the back and the bottom
  of the crown (self-shadowing), with per-cluster colour jitter. Conifers are stacks of drooping
  branch tiers; shrubs are domes that reach the ground.
- Trunks and branches are tapered capsules with a cylinder shading and bark streaks.
- Each tile keeps a transparent margin at its left, right and top edges (so mips don't bleed
  between tiles); the trunk or foliage reaches the bottom edge, which is the ground line.
- The colour of transparent pixels is filled with the blurred colour of nearby foliage, so
  bilinear filtering at the alpha-test edge never pulls in black (no dark halos).

Encoding: `encode_alpha_tested_dds` writes BC3 (DXT5) with a full mip chain whose alpha is
rescaled per level and per tile so the fraction of texels passing the alpha test stays what it is
at the top level. Plain box-filtered mips make alpha-tested foliage thin out and vanish with
distance (the usual "alpha coverage" fix; the scale factor is found by bisection).

Image orientation: row 0 is the top of the image (UV v = 0 in DirectX/AC). In each tile the
ground line is the bottom row; a card maps the tile's bottom edge to the tree base.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from driftmaps.ac import tree_painters as paint
from driftmaps.ac.model import Texture
from driftmaps.ac.textures import _dds_header, encode_bc3, encode_png, mip_chain
from driftmaps.ac.tree_painters import Look

__all__ = [
    "ATLAS_SEED",
    "ATLAS_SIZE",
    "BUSH",
    "CONIFER",
    "DECIDUOUS",
    "KIND_NAMES",
    "TREE_TILES",
    "TreeTile",
    "alpha_coverage",
    "alpha_tested_mips",
    "encode_alpha_tested_dds",
    "tile_pixel_box",
    "tile_uv",
    "tiles_of_kind",
    "tree_atlas",
    "tree_atlas_texture",
]

# Tree kinds (what the land cover decides; docs/research/scenery.md §7 "Tree species").
DECIDUOUS = 0
CONIFER = 1
BUSH = 2
KIND_NAMES = ("deciduous", "conifer", "bush")

ATLAS_SIZE = 2048
ATLAS_SEED = 20261015
_SS = 2  # supersampling factor while painting
_MARGIN = 0.035  # transparent margin at the left/right/top of a tile (fraction of tile width)
_LIGHT = np.array([-0.35, -0.75, 0.56]) / np.linalg.norm([-0.35, -0.75, 0.56])  # image x, y, z


@dataclass(frozen=True)
class TreeTile:
    """One silhouette in the atlas.

    `rect` = (x0, y0, x1, y1) as fractions of the atlas (y down). `fill` = the fraction of the
    tile width the crown spans at its widest (a card is made 2 * crown radius / fill wide so
    the visible crown matches the crown measured in the lidar). `crown_base` = the fraction of
    the tile height, from the bottom, where foliage starts (bare trunk below it).
    """

    name: str
    kind: int
    rect: tuple[float, float, float, float]
    fill: float
    crown_base: float

    @property
    def aspect(self) -> float:
        """Width / height of the tile in pixels (the atlas is square)."""
        x0, y0, x1, y1 = self.rect
        return (x1 - x0) / (y1 - y0)


# Three rows: spreading trees, upright trees, bushes. The first nine keep their places in the list.
TREE_TILES: tuple[TreeTile, ...] = (
    TreeTile("maple", DECIDUOUS, (0.0, 0.0, 0.25, 0.4375), 0.92, 0.20),
    TreeTile("oak", DECIDUOUS, (0.25, 0.0, 0.53125, 0.4375), 0.93, 0.17),
    TreeTile("poplar", DECIDUOUS, (0.875, 0.4375, 1.0, 0.8125), 0.80, 0.13),
    TreeTile("spruce", CONIFER, (0.53125, 0.4375, 0.6875, 0.8125), 0.92, 0.02),
    TreeTile("white_pine", CONIFER, (0.6875, 0.4375, 0.875, 0.8125), 0.92, 0.22),
    TreeTile("birch", DECIDUOUS, (0.21875, 0.4375, 0.375, 0.8125), 0.86, 0.24),
    TreeTile("cedar", CONIFER, (0.5, 0.8125, 0.59375, 1.0), 0.86, 0.0),
    TreeTile("shrub_a", BUSH, (0.0, 0.8125, 0.25, 1.0), 0.92, 0.0),
    TreeTile("shrub_b", BUSH, (0.25, 0.8125, 0.5, 1.0), 0.92, 0.0),
    TreeTile("linden", DECIDUOUS, (0.53125, 0.0, 0.75, 0.4375), 0.92, 0.17),
    TreeTile("ash", DECIDUOUS, (0.0, 0.4375, 0.21875, 0.8125), 0.92, 0.24),
    TreeTile("young", DECIDUOUS, (0.375, 0.4375, 0.53125, 0.8125), 0.90, 0.27),
    TreeTile("edge", DECIDUOUS, (0.75, 0.0, 1.0, 0.4375), 0.93, 0.0),
    TreeTile("thicket", BUSH, (0.59375, 0.8125, 0.84375, 1.0), 0.95, 0.0),
    TreeTile("crab", DECIDUOUS, (0.84375, 0.8125, 1.0, 1.0), 0.90, 0.22),
)


def tiles_of_kind(kind: int) -> tuple[int, ...]:
    """Indices into `TREE_TILES` of every tile of one kind."""
    return tuple(i for i, t in enumerate(TREE_TILES) if t.kind == kind)


def tile_pixel_box(index: int, size: int = ATLAS_SIZE) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) pixel bounds of tile `index` in a `size` x `size` atlas (end-exclusive)."""
    x0, y0, x1, y1 = TREE_TILES[index].rect
    return round(x0 * size), round(y0 * size), round(x1 * size), round(y1 * size)


def tile_uv(index: int, size: int = ATLAS_SIZE) -> tuple[float, float, float, float]:
    """(u0, v0, u1, v1) of tile `index`, inset by half a texel so bilinear filtering at the
    card's edges never reads the neighbouring tile."""
    x0, y0, x1, y1 = tile_pixel_box(index, size)
    h = 0.5
    return (x0 + h) / size, (y0 + h) / size, (x1 - h) / size, (y1 - h) / size


# ---------------------------------------------------------------------------------------------
# Painting
# ---------------------------------------------------------------------------------------------


class _Painter:
    """A supersampled RGBA canvas for one tile (float colours 0..1, binary coverage)."""

    def __init__(self, width: int, height: int, rng: np.random.Generator) -> None:
        self.w, self.h = width * _SS, height * _SS
        self.rng = rng
        self.rgb = np.zeros((self.h, self.w, 3))
        self.a = np.zeros((self.h, self.w))
        self.leaf = paint.smooth_noise((self.h, self.w), rng, 1.3 * _SS)  # leaf-sized grain
        self.mottle = paint.smooth_noise((self.h, self.w), rng, 7.0 * _SS)  # sun patches
        self.margin = _MARGIN * self.w

    def _window(self, cx: float, cy: float, rx: float, ry: float):
        x0 = max(int(cx - rx) - 1, 0)
        x1 = min(int(cx + rx) + 2, self.w)
        y0 = max(int(cy - ry) - 1, 0)
        y1 = min(int(cy + ry) + 2, self.h)
        if x0 >= x1 or y0 >= y1:
            return None
        ys, xs = np.mgrid[y0:y1, x0:x1] + 0.5
        return (slice(y0, y1), slice(x0, x1)), xs, ys

    def _clip_margins(self, xs: np.ndarray, ys: np.ndarray, inside: np.ndarray) -> None:
        inside &= (xs > self.margin) & (xs < self.w - self.margin) & (ys > self.margin)

    def limb(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        r0: float,
        r1: float,
        colour: np.ndarray,
        *,
        marks: float = 0.0,
    ) -> None:
        """A tapered trunk or branch from (x0, y0) radius r0 to (x1, y1) radius r1, shaded as a
        cylinder lit from the left. `marks` > 0 adds dark bark marks (birch)."""
        r = max(r0, r1)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        half = 0.5 * math.hypot(x1 - x0, y1 - y0)
        win = self._window(cx, cy, half + r, half + r)
        if win is None:
            return
        sl, xs, ys = win
        vx, vy = x1 - x0, y1 - y0
        ll = vx * vx + vy * vy + 1e-9
        t = np.clip(((xs - x0) * vx + (ys - y0) * vy) / ll, 0.0, 1.0)
        px, py = x0 + t * vx - xs, y0 + t * vy - ys
        dist = np.sqrt(px * px + py * py)
        rad = r0 + (r1 - r0) * t
        inside = dist < rad
        self._clip_margins(xs, ys, inside)
        if not inside.any():
            return
        # Signed offset across the limb (+ = right of the direction of travel) for shading.
        side = np.sign(px * vy - py * vx) * dist / np.maximum(rad, 1e-6)
        tone = 0.78 - 0.30 * side + 0.08 * self.leaf[sl]
        streak = ndi.gaussian_filter1d(self.leaf[sl], 3.0, axis=0)
        tone = tone * (1.0 + 0.08 * streak)
        col = colour[None, None, :] * tone[..., None]
        if marks > 0:
            dark = (self.mottle[sl] > 1.15 - marks) | (np.abs(streak) > 1.4)
            col = np.where(dark[..., None], col * 0.25, col)
        self.rgb[sl][inside] = col[inside]
        self.a[sl][inside] = 1.0

    def result(self) -> np.ndarray:
        """(h, w, 4) float RGBA at final resolution (box filter, alpha-weighted colour)."""
        s = _SS
        h, w = self.h // s, self.w // s
        a = self.a.reshape(h, s, w, s).mean(axis=(1, 3))
        pre = (self.rgb * self.a[..., None]).reshape(h, s, w, s, 3).sum(axis=(1, 3))
        cnt = self.a.reshape(h, s, w, s).sum(axis=(1, 3))
        rgb = np.where(cnt[..., None] > 0, pre / np.maximum(cnt, 1e-9)[..., None], 0.0)
        return np.concatenate([rgb, a[..., None]], axis=-1)


def _paint_tile(index: int, width: int, height: int, seed: int) -> np.ndarray:
    tile = TREE_TILES[index]
    p = _Painter(width, height, np.random.default_rng([seed, index]))
    at = {"base": tile.crown_base, "fill": tile.fill}
    match tile.name:
        case "maple":
            paint.crown_tree(p, Look((92, 122, 50)), **at, boughs=170, widest=0.58)
        case "oak":
            look = Look((80, 104, 46), (84, 76, 66), gaps=0.4)
            paint.crown_tree(p, look, **at, boughs=170, bough=0.14, power=2.6, trunk=0.024)
        case "linden":
            look = Look((84, 116, 48), (88, 80, 72), gaps=0.12)
            paint.crown_tree(p, look, **at, boughs=180, bough=0.14, power=1.9, widest=0.66)
        case "ash":
            look = Look((98, 124, 56), (112, 104, 92), gaps=0.5)
            paint.crown_tree(p, look, **at, boughs=130, bough=0.13, power=2.2)
        case "young":
            look = Look((94, 126, 52), (104, 92, 80), stroke=0.011, gaps=0.45)
            paint.crown_tree(p, look, **at, boughs=120, bough=0.15, power=1.8, widest=0.62,
                             trunk=0.009)  # fmt: skip
        case "crab":
            look = Look((94, 116, 52), (86, 72, 64), stroke=0.016, gaps=0.3)
            paint.crown_tree(p, look, **at, boughs=110, bough=0.15, trunk=0.014)
        case "edge":
            look = Look((80, 108, 46), gaps=0.15)
            paint.crown_tree(p, look, **at, boughs=220, bough=0.13, power=2.6, widest=0.55,
                             skirt=0.25)  # fmt: skip
        case "poplar":
            look = Look((102, 126, 58), gaps=0.2)
            paint.crown_tree(p, look, **at, boughs=170, bough=0.2, power=1.9, trunk=0.013)
        case "birch":
            look = Look((112, 134, 58), (222, 220, 208), gaps=0.6)
            paint.crown_tree(p, look, **at, boughs=110, bough=0.13, power=1.9, trunk=0.011,
                             marks=0.35, droop=0.05)  # fmt: skip
        case "spruce":
            paint.spruce(p, Look((62, 84, 62), tint=0.02, stroke=0.011, gaps=0.15), **at)
        case "cedar":
            paint.cedar(p, Look((82, 104, 52), tint=0.02, stroke=0.02, gaps=0.0), **at)
        case "white_pine":
            paint.pine(p, Look((74, 98, 66), tint=0.02, stroke=0.011, gaps=0.45), **at)
        case "shrub_a":
            paint.shrub(p, Look((86, 114, 50), stroke=0.022), fill=tile.fill, tall=0.9)
        case "shrub_b":
            look = Look((104, 118, 60), stroke=0.022, gaps=0.35)
            paint.shrub(p, look, fill=tile.fill, tall=0.75, boughs=50)
        case "thicket":
            look = Look((84, 106, 50), stroke=0.022, tint=0.07)
            paint.shrub(p, look, fill=tile.fill, tall=0.92, boughs=150, lumps=5)
        case _:  # pragma: no cover - every tile has a painter
            raise ValueError(f"no painter for tile {tile.name!r}")
    return p.result()


def _fill_transparent(rgba: np.ndarray) -> np.ndarray:
    """Give fully transparent texels the blurred colour of nearby foliage (no dark halos)."""
    a = rgba[..., 3]
    rgb = rgba[..., :3]
    out = rgb.copy()
    todo = a <= 0
    if not todo.any() or not (~todo).any():
        return rgba
    mean = (rgb * a[..., None]).sum(axis=(0, 1)) / a.sum()
    filled = np.broadcast_to(mean, rgb.shape).copy()
    pre = np.concatenate([rgb * a[..., None], a[..., None]], axis=-1).astype(np.float32)
    for sigma, f in ((24.0, 8), (8.0, 4), (2.5, 1)):  # coarse to fine: nearer foliage wins
        h, w = a.shape[0] // f, a.shape[1] // f  # the wide blurs on a coarser grid
        low = pre.reshape(h, f, w, f, 4).mean(axis=(1, 3))
        low = np.stack([ndi.gaussian_filter(low[..., c], sigma / f) for c in range(4)], -1)
        low = np.repeat(np.repeat(low, f, axis=0), f, axis=1)
        ok = low[..., 3] > 1e-3
        filled[ok] = low[ok][:, :3] / low[ok][:, 3:]
    out[todo] = filled[todo]
    return np.concatenate([out, a[..., None]], axis=-1)


def tree_atlas(size: int = ATLAS_SIZE, seed: int = ATLAS_SEED) -> Image.Image:
    """The tree atlas as a `size` x `size` RGBA image (power of two, >= 64).

    Tiles are laid out as in `TREE_TILES`. Deterministic: same size and seed, same pixels.
    """
    if size < 64 or size & (size - 1):
        raise ValueError(f"atlas size must be a power of two >= 64, got {size}")
    atlas = np.zeros((size, size, 4))
    for i in range(len(TREE_TILES)):
        x0, y0, x1, y1 = tile_pixel_box(i, size)
        atlas[y0:y1, x0:x1] = _paint_tile(i, x1 - x0, y1 - y0, seed)
    atlas = _fill_transparent(atlas)
    arr = np.clip(np.rint(atlas * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


# ---------------------------------------------------------------------------------------------
# Alpha-tested mips and encodings
# ---------------------------------------------------------------------------------------------


def alpha_coverage(alpha: np.ndarray, alpha_ref: float = 0.5) -> float:
    """Fraction of texels whose alpha (uint8 0..255 or float 0..1) passes the alpha test."""
    alpha = np.asarray(alpha)
    ref = alpha_ref * 255.0 if alpha.dtype == np.uint8 else alpha_ref
    return float((alpha.astype(np.float64) >= ref).mean()) if alpha.size else 0.0


def _coverage_scale(alpha: np.ndarray, target: float, ref: float) -> float:
    """The factor s (0.25..16) for which coverage(alpha * s) is closest to `target`."""
    lo, hi = 0.25, 16.0
    if target <= 0.0:
        return 1.0
    for _ in range(24):
        mid = math.sqrt(lo * hi)
        if (alpha * mid >= ref).mean() < target:
            lo = mid
        else:
            hi = mid
    return hi


def alpha_tested_mips(
    img: Image.Image,
    alpha_ref: float = 0.5,
    rects: tuple[tuple[float, float, float, float], ...] | None = None,
) -> list[np.ndarray]:
    """The mip chain of an RGBA image (as `textures.mip_chain`), with each level's alpha
    rescaled so the share of texels passing `alpha_ref` matches the top level.

    `rects` (fractions of the image, (x0, y0, x1, y1)) are scaled separately, so every atlas
    tile keeps its own coverage; default = the whole image. Regions smaller than 2 x 2 texels
    at a level are left as filtered.
    """
    img = img.convert("RGBA")
    levels = mip_chain(img, srgb=True)
    rects = rects or ((0.0, 0.0, 1.0, 1.0),)
    ref = alpha_ref * 255.0

    def region(arr: np.ndarray, rect) -> tuple[slice, slice]:
        h, w = arr.shape[:2]
        x0, y0, x1, y1 = rect
        return slice(round(y0 * h), round(y1 * h)), slice(round(x0 * w), round(x1 * w))

    top = levels[0][..., 3].astype(np.float64)
    targets = [float((top[region(top, r)] >= ref).mean()) for r in rects]
    out = [levels[0]]
    for lv in levels[1:]:
        lv = lv.copy()
        a = lv[..., 3].astype(np.float64)
        new = a.copy()
        for rect, target in zip(rects, targets, strict=True):
            sl = region(a, rect)
            sub = a[sl]
            if sub.shape[0] < 2 or sub.shape[1] < 2:
                continue
            new[sl] = np.clip(sub * _coverage_scale(sub, target, ref), 0.0, 255.0)
        lv[..., 3] = np.rint(new).astype(np.uint8)
        out.append(lv)
    return out


def encode_alpha_tested_dds(
    img: Image.Image,
    alpha_ref: float = 0.5,
    rects: tuple[tuple[float, float, float, float], ...] | None = None,
) -> bytes:
    """A BC3 (DXT5) .dds with a full mip chain from `alpha_tested_mips` (same header layout as
    `textures.encode_dds`, so `read_dds_info` / `decode_dds_level` read it)."""
    w, h = img.size
    levels = alpha_tested_mips(img, alpha_ref, rects)
    return _dds_header(w, h, "BC3", len(levels)) + b"".join(encode_bc3(lv) for lv in levels)


def tree_atlas_texture(
    name: str = "dm_trees.dds",
    size: int = ATLAS_SIZE,
    seed: int = ATLAS_SEED,
    alpha_ref: float = 0.5,
) -> Texture:
    """The atlas as a KN5 `Texture`: BC3 DDS with coverage-preserving mips for "*.dds" names,
    PNG for "*.png" names."""
    if not name.isascii():
        raise ValueError(f"texture names must be ASCII: {name!r}")
    img = tree_atlas(size, seed)
    lower = name.lower()
    if lower.endswith(".dds"):
        rects = tuple(t.rect for t in TREE_TILES)
        return Texture(name=name, data=encode_alpha_tested_dds(img, alpha_ref, rects))
    if lower.endswith(".png"):
        return Texture(name=name, data=encode_png(img))
    raise ValueError(f"texture name must end in .png or .dds: {name!r}")
