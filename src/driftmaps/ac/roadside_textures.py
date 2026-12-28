"""The roadside atlas: fences, garden walls, long grass, brush and far tree lines.

One 1024 x 2048 image of horizontal bands. Every band repeats sideways (the material's texture
wraps), so a fence or a hedgerow of any length is a row of quads with a growing u; v picks the
band. Everything is painted here with numpy and PIL: same seed, same pixels.

Colours of the grass bands are those of the summer ground photo beside them (they share the
ground's material settings); the leaves match the tree atlas (`tree_textures`).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from driftmaps.ac import tree_painters as paint
from driftmaps.ac.model import Texture
from driftmaps.ac.saved import saved
from driftmaps.ac.textures import encode_png
from driftmaps.ac.tree_textures import _fill_transparent, _Painter, encode_alpha_tested_dds

__all__ = [
    "ATLAS_NAME",
    "BANDS",
    "MAT_M",
    "MAT_NAME",
    "SIZE",
    "Band",
    "band_v",
    "mat_texture",
    "roadside_atlas",
    "roadside_texture",
]

ATLAS_NAME = "dm_roadside.dds"
SIZE = (1024, 2048)
MAT_NAME = "dm_rough.dds"  # long grass seen from above, lies on the ground between the cards
MAT_M = 3.2  # metres it covers
MAT_PX = 512
MAT_BLADES = 34000
GAP = 16  # rows between bands, for the mipmaps
SEED = 20261228


@dataclass(frozen=True)
class Band:
    """A strip of the atlas: rows y0..y1, `height_m` tall and `length_m` long in the world."""

    name: str
    y0: int
    y1: int
    height_m: float
    length_m: float
    cells: int = 0  # separate clumps side by side, each a card's whole picture (0: continuous)


CELLS = {"grass": 4, "dry": 4, "reed": 4, "brush": 3}


def _stack(*rows: tuple[str, int, float, float]) -> dict[str, Band]:
    out, y = {}, GAP // 2
    for name, px, height, length in rows:
        out[name] = Band(name, y, y + px, height, length, CELLS.get(name, 0))
        y += px + GAP
    if y - GAP // 2 > SIZE[1]:
        raise ValueError("the bands do not fit the atlas")
    return out


BANDS: dict[str, Band] = _stack(
    ("wood", 144, 1.9, 14.64),  # board fence, six panels of 2.44 m
    ("wood_grey", 128, 1.9, 14.64),
    ("brick", 144, 2.0, 13.5),
    ("concrete", 112, 2.6, 18.0),  # precast noise wall, posts every 4.5 m
    ("iron", 160, 1.4, 9.0),  # black ornamental, posts every 2.25 m
    ("link", 160, 1.5, 9.0),  # chain link, posts every 3 m
    ("board", 96, 1.3, 14.4),  # white three-board horse fence
    ("wire", 96, 1.25, 16.0),  # posts and page wire
    ("grass", 160, 0.8, 5.2),  # green, uncut
    ("dry", 176, 1.0, 5.6),  # last year's straw over green
    ("reed", 208, 1.9, 9.6),  # ditch reeds
    ("brush", 176, 2.6, 15.0),  # the undergrowth at a wood's edge
    ("woods", 80, 14.0, 180.0),  # a tree line far away
)


def band_v(name: str) -> tuple[float, float]:
    """(v at the foot, v at the top) of a band."""
    b = BANDS[name]
    return (b.y1 - 0.5) / SIZE[1], (b.y0 + 0.5) / SIZE[1]


# --------------------------------------------------------------------------------------------
# Painting: every painter returns (h, 1024, 4) floats 0..1 that repeat sideways
# --------------------------------------------------------------------------------------------

W = SIZE[0]


def _noise(h: int, rng, sy: float, sx: float) -> np.ndarray:
    """Noise that repeats sideways, unit deviation, blurred by (sy, sx) pixels."""
    from scipy import ndimage as ndi

    n = rng.standard_normal((h, W))
    n = ndi.gaussian_filter(n, (sy, sx), mode=("reflect", "wrap"))
    return (n - n.mean()) / max(float(n.std()), 1e-9)


def _rgba(h: int) -> np.ndarray:
    return np.zeros((h, W, 4))


def _wood(h: int, rng, colour) -> np.ndarray:
    """Vertical boards with narrow gaps in shadow, posts proud of the top, rails behind."""
    out = _rgba(h)
    base = np.array(colour) / 255.0
    panels = 6
    boards = 17  # per panel, 14 cm each
    x = (np.arange(W) + 0.5) * panels * boards / W
    k = np.floor(x).astype(int)
    f = x - k
    tone = 1.0 + 0.10 * rng.standard_normal(panels * boards)[k]
    grain = 0.05 * _noise(h, rng, 14.0, 0.7) + 0.04 * _noise(h, rng, 25.0, 12.0)
    lit = (tone * (1.0 - 0.55 * np.exp(-((np.minimum(f, 1 - f) / 0.07) ** 2))))[None] + grain
    y = (h - np.arange(h) - 0.5) / h  # 0 at the foot
    lit = lit * (0.80 + 0.2 * np.clip(y * 6.0, 0, 1))[:, None]  # damp, dirty foot
    hue = 1.0 + 0.035 * rng.standard_normal((panels * boards, 1)) * np.array([[0.4, 0.0, -0.9]])
    col = base * hue[k]
    out[..., :3] = lit[..., None] * col[None]
    top = np.full(W, 0.955) + 0.004 * rng.standard_normal(panels * boards)[k]
    out[..., 3] = (y[:, None] < top[None]).astype(float)
    cap = (y[:, None] < top) & (y[:, None] > top - 0.045)  # the top rail
    out[..., :3][cap] *= 0.86
    p = (np.arange(W) + 0.5) * panels / W % 1.0
    post = np.minimum(p, 1 - p) < 0.022
    out[:, post, 3] = (y < 0.998)[:, None]
    out[:, post, :3] = (base * 0.88)[None, None] * (1.0 + grain[:, post, None])
    return out


def _brick(h: int, rng) -> np.ndarray:
    """Brown brick with a precast cap and piers."""
    out = _rgba(h)
    out[..., 3] = 1.0
    rows, n = 26, 60
    y = np.arange(h) * rows / h
    r = np.floor(y).astype(int)
    x = (np.arange(W) + 0.5) * n / W
    shift = (r % 2) * 0.5
    xx = (x[None] + shift[:, None]) % n
    k = np.floor(xx).astype(int)
    fx, fy = xx - k, (y - r)[:, None]
    joint = (fx < 0.09) | (fy < 0.2)
    tone = 1.0 + 0.13 * rng.standard_normal((rows, n))[r[:, None], k]
    brick = np.array([142, 104, 82]) / 255.0
    mortar = np.array([158, 148, 134]) / 255.0
    col = brick * tone[..., None]
    out[..., :3] = np.where(joint[..., None], mortar * 0.92, col)
    out[..., :3] *= (1.0 + 0.05 * _noise(h, rng, 9.0, 20.0))[..., None]
    pier = np.abs((np.arange(W) * 3 / W) % 1.0 - 0.5) > 0.465
    out[:, pier, :3] *= 0.9
    cap = np.arange(h) < 0.07 * h
    grain = 1 + 0.03 * _noise(h, rng, 2, 9)[cap, :, None]
    out[cap, :, :3] = np.array([186, 180, 168]) / 255.0 * grain
    out[int(0.07 * h) : int(0.09 * h), :, :3] *= 0.6
    return out


def _concrete(h: int, rng) -> np.ndarray:
    """A precast noise wall: ashlar panels between posts."""
    out = _rgba(h)
    out[..., 3] = 1.0
    base = np.array([168, 160, 146]) / 255.0
    lit = 1.0 + 0.05 * _noise(h, rng, 6.0, 6.0) + 0.04 * _noise(h, rng, 30.0, 4.0)
    rows, n = 9, 44
    y = np.arange(h) * rows / h
    r = np.floor(y).astype(int)
    xx = ((np.arange(W) + 0.5)[None] * n / W + ((r % 2) * 0.5)[:, None]) % n
    k = np.floor(xx).astype(int)
    lit *= 1.0 + 0.06 * rng.standard_normal((rows, n))[r[:, None], k]
    lit[(xx - k < 0.05) | ((y - r)[:, None] < 0.10)] *= 0.78
    p = (np.arange(W) + 0.5) * 4 / W % 1.0
    post = np.minimum(p, 1 - p) < 0.035
    lit[:, post] = 1.06 + 0.03 * _noise(h, rng, 4.0, 4.0)[:, post]
    lit[: int(0.05 * h)] = 1.12
    lit[int(0.05 * h) : int(0.065 * h)] = 0.7
    out[..., :3] = lit[..., None] * base
    return out


def _drawn(h: int, draw) -> np.ndarray:
    """(h, W) coverage of what `draw(ImageDraw, scale)` draws, 4 x supersampled."""
    im = Image.new("L", (W * 4, h * 4), 0)
    draw(ImageDraw.Draw(im), 4)
    return np.asarray(im.resize((W, h), Image.Resampling.BOX), np.float64) / 255.0


def _iron(h: int, rng) -> np.ndarray:
    """Black pickets between two rails, square posts."""
    band = BANDS["iron"]
    ppm = W / band.length_m
    out = _rgba(h)

    def draw(d, s):
        step = band.length_m / 72  # 12.5 cm
        for i in range(73):
            x = i * step * ppm * s
            d.line([(x, 0.05 * h * s), (x, h * s)], fill=255, width=int(2.6 * s))
        for y in (0.13, 0.88):
            d.rectangle([0, y * h * s, W * s, y * h * s + 4.4 * s], fill=255)
        for i in range(5):
            x = i * 2.25 * ppm * s
            d.rectangle([x - 4.2 * s, 0, x + 4.2 * s, h * s], fill=255)

    out[..., 3] = np.clip(_drawn(h, draw) * 1.25, 0, 1)
    out[..., :3] = np.array([30, 31, 33]) / 255.0 * (1 + 0.1 * _noise(h, rng, 2, 2))[..., None]
    return out


def _link(h: int, rng) -> np.ndarray:
    """Galvanised chain link: the mesh (drawn twice its size, or it is a grey sheet) on posts and
    a top rail."""
    band = BANDS["link"]
    ppm = W / band.length_m
    out = _rgba(h)
    n = 72  # diamonds along the band

    def draw(d, s):
        w = W * s / n
        for i in range(-int(h * s / w) - 2, n + 2):
            for a, b in ((i * w, i * w + h * s), (i * w + h * s, i * w)):
                d.line([(a, 0), (b, h * s)], fill=235, width=max(1, int(1.15 * s)))
        d.rectangle([0, 0, W * s, 4.5 * s], fill=255)
        for i in range(4):
            x = i * 3.0 * ppm * s
            d.rectangle([x - 3.2 * s, 0, x + 3.2 * s, h * s], fill=255)

    # The mesh repeats every W / n, so its two ends meet; what leaves on one side enters there.
    cov = _drawn(h, draw)
    out[..., 3] = np.clip(cov * 1.1, 0, 1)
    out[..., :3] = np.array([128, 131, 130]) / 255.0 * (1 + 0.08 * _noise(h, rng, 2, 2))[..., None]
    return out


def _board(h: int, rng) -> np.ndarray:
    """Three white boards on posts."""
    band = BANDS["board"]
    ppm = W / band.length_m
    out = _rgba(h)

    def draw(d, s):
        for y in (0.10, 0.42, 0.74):
            d.rectangle([0, y * h * s, W * s, (y + 0.115) * h * s], fill=255)
        for i in range(7):
            x = i * 2.4 * ppm * s
            d.rectangle([x - 4.6 * s, 0.02 * h * s, x + 4.6 * s, h * s], fill=255)

    out[..., 3] = _drawn(h, draw)
    tone = 0.80 + 0.03 * _noise(h, rng, 1.0, 14.0)
    y = np.arange(h) / h
    for a in (0.10, 0.42, 0.74):  # the board's lower edge in shade
        tone[(y > a + 0.085) & (y < a + 0.115)] *= 0.86
    out[..., :3] = tone[..., None] * np.array([1.0, 0.99, 0.95])
    return out


def _wire(h: int, rng) -> np.ndarray:
    """Weathered cedar posts every 4 m with page wire and one strand on top."""
    band = BANDS["wire"]
    ppm = W / band.length_m
    out = _rgba(h)
    lean = rng.uniform(-0.05, 0.05, 5)
    lean[4] = lean[0]

    def posts(d, s):
        for i in range(5):
            x = i * 4.0 * ppm * s
            t = x + lean[i] * h * s
            d.polygon([(t - 3.4 * s, 0.03 * h * s), (t + 3.4 * s, 0.03 * h * s),
                       (x + 4.0 * s, h * s), (x - 4.0 * s, h * s)], fill=255)  # fmt: skip

    def wires(d, s):
        for y in (0.08, 0.25, 0.42, 0.58, 0.73, 0.87):
            d.line([(0, y * h * s), (W * s, y * h * s)], fill=255, width=6)
        for i in range(0, 129):
            x = i * W * s / 128
            d.line([(x, 0.25 * h * s), (x, 0.87 * h * s)], fill=150, width=2)

    p, w = _drawn(h, posts), _drawn(h, wires)
    wood = np.array([112, 101, 88]) / 255.0 * (1 + 0.14 * _noise(h, rng, 12, 1.0))[..., None]
    metal = np.array([104, 102, 97]) / 255.0
    out[..., :3] = np.where(p[..., None] > 0.4, wood, metal)
    out[..., 3] = np.maximum(p, np.clip(w * 0.95, 0, 1))
    return out


def _blades(
    h: int, rng, layers, *, heads: float = 0.0, wide: float = 1.0, lean: float = 0.22,
    cells: int = 4,
) -> np.ndarray:  # fmt: skip
    """Clumps of grass, `cells` side by side: `layers` of (number, lowest and highest tip as
    shares of the band, colour), the farthest first. Blades are curved triangles, dark at the
    foot; `heads` of them bear seed. Every clump thins out and gets lower towards its ends, so
    that a card shows no upright edges."""
    s = 2
    im = Image.new("RGBA", (W * s, h * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    big_h, cell = h * s, W * s / cells
    patch = [_noise(4, rng, 1.0, 9.0)[0] for _ in range(cells)]
    for number, lo, hi, colour in layers:
        colour = np.array(colour, float)
        for n in range(number):
            c = n % cells
            q = float(np.clip(rng.beta(1.6, 1.6), 0.0, 1.0))
            x = (c + 0.05 + 0.9 * q) * cell
            here = patch[c][int(q * (W - 1))]
            dome = 1.0 - 0.72 * abs(2.0 * q - 1.0 + 0.12 * here) ** 2.6
            t0 = 0.5 + 0.22 * here + rng.normal(0, 0.2)
            tall = (lo + (hi - lo) * float(np.clip(t0, 0, 1))) * max(dome, 0.15) * big_h
            bend = (rng.normal(0, lean) + 0.25 * (2.0 * q - 1.0)) * tall
            bend = float(np.clip(x + bend, (c + 0.02) * cell, (c + 0.98) * cell)) - x
            half = wide * s * rng.uniform(0.7, 1.3)
            tint = colour * math.exp(rng.normal(0, 0.12) + 0.05 * here) + rng.normal(0, 4, 3)
            steps = 4
            pts = [(x + bend * t * t, big_h - tall * t) for t in np.linspace(0, 1, steps + 1)]
            for i in range(steps):
                t = i / steps
                (xa, ya), (xb, yb) = pts[i], pts[i + 1]
                wa, wb = half * (1 - 0.85 * t), half * (1 - 0.85 * (t + 1 / steps))
                shade = 0.6 + 0.45 * (t + 0.5 / steps)
                fill = tuple(int(v) for v in np.clip(tint * shade, 0, 255)) + (255,)
                d.polygon([(xa - wa, ya + 1), (xa + wa, ya + 1), (xb + wb, yb), (xb - wb, yb)],
                          fill=fill)  # fmt: skip
            if rng.uniform() < heads:
                (xa, ya), (xb, yb) = pts[-2], pts[-1]
                fill = tuple(int(v) for v in np.clip(tint * (0.95, 0.9, 0.88), 0, 255)) + (255,)
                for t in np.linspace(0.25, 1.05, 7):
                    r = s * wide * (1.5 - 0.9 * abs(t - 0.6)) * rng.uniform(0.7, 1.3)
                    px, py = xa + (xb - xa) * t, ya + (yb - ya) * t
                    d.ellipse([px - r, py - 1.8 * r, px + r, py + 1.8 * r], fill=fill)
    arr = np.asarray(im, np.float64).reshape(h, s, W, s, 4) / 255.0
    a = arr[..., 3].mean(axis=(1, 3))
    rgb = (arr[..., :3] * arr[..., 3:]).sum(axis=(1, 3)) / np.maximum(
        arr[..., 3].sum(axis=(1, 3)), 1e-9)[..., None]  # fmt: skip
    return np.concatenate([rgb, a[..., None]], axis=-1)


GREEN, DEEP, STRAW, BUFF = (100, 120, 58), (78, 98, 48), (140, 130, 92), (120, 106, 82)


def _grass(h: int, rng) -> np.ndarray:
    return _blades(h, rng, [(1300, 0.45, 1.0, DEEP), (1300, 0.35, 0.95, GREEN),
                            (260, 0.4, 1.0, STRAW), (1100, 0.15, 0.6, GREEN)],
                   heads=0.05, wide=0.9)  # fmt: skip


def _dry(h: int, rng) -> np.ndarray:
    return _blades(h, rng, [(900, 0.5, 0.97, BUFF), (800, 0.35, 0.95, STRAW),
                            (700, 0.3, 0.85, GREEN), (450, 0.45, 1.0, STRAW),
                            (1100, 0.12, 0.5, GREEN)], heads=0.35, wide=0.85)  # fmt: skip


def _reed(h: int, rng) -> np.ndarray:
    return _blades(h, rng, [(700, 0.6, 0.98, BUFF), (500, 0.5, 0.95, STRAW),
                            (600, 0.35, 0.8, GREEN), (400, 0.55, 1.0, BUFF),
                            (900, 0.1, 0.42, DEEP)], heads=0.55, wide=0.9, lean=0.13)  # fmt: skip


def _wrapped(h: int, seed: int, draw) -> np.ndarray:
    """What `draw(painter)` paints on a tile wider than the band, its overhang laid over the
    start so that the two ends meet."""
    extra = 128
    p = _Painter(W + extra, h, np.random.default_rng([SEED, seed]))
    p.margin = -8 * h  # foliage may touch every side
    draw(p)
    img = p.result()
    out = img[:, :W].copy()
    over = img[:, W:]
    keep = over[..., 3] > 0.5
    keep[:, extra // 2 :] = False
    out[:, :extra][keep] = over[keep]
    return out


def _boughs(p, rng, lumps: int, low: float, high: float, per: int, size: float) -> np.ndarray:
    """Bushes of random height side by side: rows (x, y, z, rx, ry) for `paint._foliage`."""
    b = []
    for k in range(lumps):
        mid = (k + 0.5 + rng.uniform(-0.3, 0.3)) * p.w / lumps
        wide, tall = p.w / lumps * rng.uniform(0.55, 0.95), p.h * rng.uniform(low, high)
        for _ in range(per):
            a, q = rng.uniform(0.0, math.pi), rng.uniform(0.0, 1.0) ** 0.6
            r = size * p.h * rng.uniform(0.7, 1.4)
            b.append((mid + math.cos(a) * q * wide, p.h - math.sin(a) * q * max(tall - r, r),
                      rng.uniform(-0.6, 0.9) * wide, r, 0.85 * r))  # fmt: skip
    return np.array(b)


def _brush(h: int, rng) -> np.ndarray:
    """Three clumps of undergrowth, each lower towards its ends."""
    cells = CELLS["brush"]
    w = W // cells
    out = _rgba(h)
    for k in range(cells):
        p = _Painter(w, h, np.random.default_rng([SEED, 11, k]))
        look = paint.Look([(88, 110, 50), (98, 114, 56), (80, 102, 48)][k], stroke=0.024,
                          tint=0.09, gaps=0.75)  # fmt: skip
        b = []
        for _ in range(150):
            q = p.rng.uniform(-0.86, 0.86)
            top = (0.95 - 0.55 * abs(q) ** 2.2) * p.rng.uniform(0.0, 1.0) ** 0.8
            r = p.h * p.rng.uniform(0.06, 0.13)
            y = min(p.h * (1.0 - top) + r, 0.97 * p.h)
            b.append((p.w * (0.5 + 0.47 * q), y, p.rng.uniform(-0.6, 0.9) * p.h, r, 0.85 * r))
        paint._foliage(p, np.array(b), look, (0, 0.05 * p.h, p.w, 1.3 * p.h), density=0.9)
        out[:, k * w : (k + 1) * w] = p.result()
    return out


def _woods(h: int, rng) -> np.ndarray:
    """A far wood: many small crowns, hazier than the near ones, solid at the foot."""

    def draw(p):
        look = paint.Look((82, 102, 58), stroke=0.05, tint=0.06, gaps=0.1)
        b = _boughs(p, rng, 40, 0.55, 0.95, 12, 0.13)
        paint._foliage(p, b, look, (0, 0.05 * p.h, p.w, 1.6 * p.h))

    out = _wrapped(h, 12, draw)
    out[..., :3] = 0.86 * out[..., :3] + 0.14 * np.array([0.42, 0.48, 0.52])
    foot = np.arange(h) > 0.62 * h
    hole = foot[:, None] & (out[..., 3] < 0.5)
    out[hole] = (0.17, 0.21, 0.13, 1.0)
    return out


_PAINTERS = {
    "wood": lambda h, r: _wood(h, r, (158, 128, 94)),
    "wood_grey": lambda h, r: _wood(h, r, (128, 116, 102)),
    "brick": _brick, "concrete": _concrete, "iron": _iron, "link": _link, "board": _board,
    "wire": _wire, "grass": _grass, "dry": _dry, "reed": _reed, "brush": _brush,
    "woods": _woods,
}  # fmt: skip


@functools.cache
def roadside_atlas() -> Image.Image:
    """The atlas as an RGBA image."""
    atlas = np.zeros((SIZE[1], SIZE[0], 4))
    for i, b in enumerate(BANDS.values()):
        band = np.clip(_PAINTERS[b.name](b.y1 - b.y0, np.random.default_rng([SEED, i])), 0, 1)
        atlas[b.y0 : b.y1] = band
        atlas[b.y1 : b.y1 + GAP // 2] = band[-1]  # the foot goes on below, for the mipmaps
    atlas = _fill_transparent(atlas)
    return Image.fromarray(np.rint(np.clip(atlas, 0, 1) * 255.0).astype(np.uint8), "RGBA")


@functools.cache
def roadside_texture(name: str = ATLAS_NAME) -> Texture:
    """The atlas as a KN5 texture: BC3 with mipmaps that keep every band's coverage."""
    if name.lower().endswith(".png"):
        return Texture(name=name, data=encode_png(roadside_atlas()))
    rects = tuple((0.0, b.y0 / SIZE[1], 1.0, b.y1 / SIZE[1]) for b in BANDS.values())
    return Texture(name=name, data=saved(
        "roadside", lambda: encode_alpha_tested_dds(roadside_atlas(), 0.5, rects)))  # fmt: skip


@functools.cache
def mat_image() -> Image.Image:
    """Matted long grass from above, repeating both ways, with the ground showing through."""
    rng = np.random.default_rng([SEED, 99])
    s, n = 2, MAT_PX
    big = n * s
    im = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lumps = paint.smooth_noise((n, n), rng, 16.0)
    lumps = 0.25 * (lumps + np.roll(lumps, n // 2, 0) + np.roll(lumps, n // 2, 1)
                    + np.roll(lumps, (n // 2, n // 2), (0, 1)))  # fmt: skip
    colours = [np.array(c, float) for c in (DEEP, GREEN, GREEN, STRAW, BUFF)]
    for k in range(MAT_BLADES):
        x, y = rng.uniform(0, big, 2)
        here = float(lumps[int(y / s) % n, int(x / s) % n])
        if here < rng.normal(-1.0, 0.35):
            continue  # bare patches between the tufts
        a = rng.uniform(0, 2 * math.pi)
        ln = rng.uniform(14, 40) * s * 0.5
        c = colours[min(int(rng.beta(1.2, 1.9) * 5), 4)]
        c = c * math.exp(rng.normal(-0.08, 0.13)) * (0.78 + 0.25 * k / MAT_BLADES)
        fill = tuple(int(v) for v in np.clip(c, 0, 255)) + (255,)
        ex, ey = x + math.cos(a) * ln, y + math.sin(a) * ln
        for ox in (-big, 0, big):
            for oy in (-big, 0, big):
                if -60 < min(x, ex) + ox < big + 60 and -60 < min(y, ey) + oy < big + 60:
                    d.line([(x + ox, y + oy), (ex + ox, ey + oy)], fill=fill, width=s)
    arr = np.asarray(im, np.float64).reshape(n, s, n, s, 4) / 255.0
    a = arr[..., 3].mean(axis=(1, 3))
    rgb = (arr[..., :3] * arr[..., 3:]).sum(axis=(1, 3)) / np.maximum(
        arr[..., 3].sum(axis=(1, 3)), 1e-9)[..., None]  # fmt: skip
    out = _fill_transparent(np.concatenate([rgb, a[..., None]], axis=-1))
    return Image.fromarray(np.rint(np.clip(out, 0, 1) * 255.0).astype(np.uint8), "RGBA")


@functools.cache
def mat_texture(name: str = MAT_NAME) -> Texture:
    return Texture(name=name, data=encode_alpha_tested_dds(mat_image(), 0.5,
                                                           ((0.0, 0.0, 1.0, 1.0),)))  # fmt: skip
