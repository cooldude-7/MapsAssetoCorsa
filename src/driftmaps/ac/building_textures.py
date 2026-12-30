"""Procedural building atlas for Ontario: vinyl siding, brick, barn boards, steel cladding,
asphalt shingles, metal roofs, and doors.

docs/research/scenery.md §6 ("Buildings: procedural siding, brick and shingle textures from
Pillow, one BC1 atlas") and the builders' buildings.md §7 ("keep procedural for asphalt
shingles and vinyl siding"). Every pixel is generated here from seeded noise with numpy, so we
own the texture outright and the same size + seed gives the same bytes. Colours are ASSUMED
typical Ontario finishes (no cladding statistics exist): vinyl in white, almond, grey, clay,
blue-grey and brown; red, brown, buff, orange and charcoal brick, and the grey-white and pale
red brick of GTA subdivisions and townhouses (the user's Oakville check, 2026-10-16: "a
greyish white brick and pale red brick"), laid with grey mortar; fieldstone; red and grey barn
boards; white ribbed steel for drive sheds; charcoal, grey, weathered-wood and black asphalt
shingles; galvanised, green, red and charcoal steel roofs.

**Layout.** The atlas is `size` wide and 2 x `size` tall (default 1024 x 2048, BC1, 1.4 MB
with mips) and holds `BAND_COUNT` (32) horizontal bands, one per `BuildingStyle`, each the full
atlas width and `size / 16` px tall. A band repeats seamlessly left to right, so a mesh can let
u run past 1 (wrap addressing) while v stays inside the band. One material, one texture and one
draw call per batch carry every building colour:

- **Walls**: one band = one storey (`STOREY_M`, 3 m) tall and `ATLAS_U_M` (48 m) wide, so the
  pixels are square (4.7 cm). u = metres along the wall / 48, v = position inside the storey;
  `geometry.buildings` cuts walls at storey lines so v never leaves the band. Windowed bands
  (siding, brick, stone, stucco) share ONE window layout: a window centred every
  `WINDOW_PERIOD_M` (4 m) over the first `WINDOW_ZONE_M` (36 m), then 12 m of blank wall, so
  the mesh can centre whole windows on any wall (`wall_u_start`) or give a garage side a
  blank wall. Barns have a few small windows, steel and shed bands none.
- **Roofs**: band top = ridge, band bottom = eave; u = metres along the contour / 48.
- **Doors** (`DOORS`): one band holds front doors, single and double garage doors, a sliding
  barn door and a steel overhead door, each a u range (metres) and a painted height from the
  band bottom; `geometry.buildings` maps door quads onto them.
- `band_v(style)` returns the band's v range, inset by `INSET_PX` so bilinear filtering and the
  first mip levels do not bleed in the neighbouring band.

Image orientation: row 0 is the top of the image (UV v = 0 in DirectX/AC).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

from driftmaps.ac.model import Texture
from driftmaps.ac.textures import kn5_texture

__all__ = [
    "ATLAS_SEED",
    "ATLAS_SIZE",
    "ATLAS_U_M",
    "BAND_COUNT",
    "DOORS",
    "HOUSE_TRIM",
    "HOUSE_WINDOWS",
    "INSET_PX",
    "STOREY_M",
    "STYLES",
    "WINDOW_PERIOD_M",
    "WINDOW_ZONE_M",
    "WINDOWED",
    "BuildingStyle",
    "atlas_height",
    "DoorStyle",
    "band_v",
    "building_atlas",
    "building_atlas_texture",
    "door_uv",
    "house_garage_uv",
    "house_trim_uv",
    "house_window_uv",
    "style",
    "styles_for",
    "wall_u_start",
]

ATLAS_SIZE = 1024  # width; the atlas is BAND_COUNT / 16 times as tall
ATLAS_SEED = 20261016
BAND_COUNT = 64  # all used (each is size / 16 px tall)
STOREY_M = 3.0  # a wall band is one storey tall
ATLAS_U_M = 48.0  # metres of wall/roof per atlas width (square pixels at 1024 px: 16 x 3 m)
INSET_PX = 1.5  # v inset at each band edge (texels at the top level)
WINDOW_PERIOD_M = 4.0
WINDOW_ZONE_M = 36.0  # 9 windows, then blank wall to 48 m
_WINDOW_WIDTHS_M = (1.2, 1.5, 1.0, 1.7, 1.2, 1.4, 0.9, 1.8, 1.3)  # one per period
_SILL_M, _HEAD_M = 0.9, 2.2

Surface = Literal["wall", "roof", "detail"]


@dataclass(frozen=True)
class BuildingStyle:
    """One band of the atlas: `name`, its `band` index (0 = top), and what it is for."""

    name: str
    band: int
    surface: Surface


_STYLE_NAMES: tuple[tuple[str, Surface], ...] = (
    ("siding_white", "wall"),
    ("siding_cream", "wall"),  # almond / beige vinyl
    ("siding_grey", "wall"),
    ("siding_blue", "wall"),  # blue-grey vinyl
    ("brick_grey", "wall"),  # grey-white brick (GTA subdivisions, 1990s-2020s)
    ("siding_tan", "wall"),  # clay vinyl
    ("siding_brown", "wall"),  # dark brown vinyl / stained wood
    ("board_white", "wall"),  # white vertical board-and-batten (farmhouse)
    ("brick_red", "wall"),
    ("brick_brown", "wall"),
    ("brick_buff", "wall"),
    ("brick_orange", "wall"),
    ("brick_charcoal", "wall"),
    ("stone", "wall"),  # fieldstone / ledgestone
    ("stucco", "wall"),
    ("barn_red", "wall"),
    ("barn_grey", "wall"),  # weathered grey boards
    ("shed_wood", "wall"),  # brown stained boards, no windows
    ("steel_white", "wall"),  # ribbed steel cladding: drive sheds, pole barns
    ("brick_pale_red", "wall"),  # pale red / rose brick (GTA subdivisions, townhouses)
    ("commercial", "wall"),
    ("shingle_charcoal", "roof"),
    ("shingle_grey", "roof"),  # weathered grey
    ("shingle_brown", "roof"),  # weathered wood
    ("shingle_black", "roof"),
    ("metal_grey", "roof"),  # galvanised / galvalume
    ("metal_green", "roof"),
    ("metal_red", "roof"),
    ("metal_charcoal", "roof"),
    ("metal_blue", "roof"),
    ("flat_membrane", "roof"),
    ("doors", "detail"),
    # Commercial, industrial and institutional walls (the user's Oakville check, 2026-10-16:
    # "for stores/industrial you need a different skin"). `storefront` and `loading_docks`
    # are ground storeys (`geometry.buildings` puts them under another band's upper storeys).
    ("storefront", "wall"),  # plaza / retail ground floor: glazing, mullions, signage fascia
    ("eifs_light", "wall"),  # light EIFS with reveals, no windows (retail upper, parapets)
    ("eifs_tan", "wall"),
    ("metal_panel", "wall"),  # insulated metal panels, silver-grey, few windows
    ("metal_panel_blue", "wall"),
    ("precast", "wall"),  # tilt-up precast concrete panels, few windows
    ("loading_docks", "wall"),  # precast with dock doors and seals (industrial ground floor)
    ("institutional_buff", "wall"),  # buff brick with long ribbon windows (schools, hospitals)
    ("institutional_red", "wall"),
    ("curtain_wall", "wall"),  # office glass curtain wall with spandrels
    # Colours of whole streets and of large buildings (geometry.building_colours).
    ("brick_tan", "wall"),  # tan clay brick (1990s-2010s subdivisions)
    ("brick_taupe", "wall"),  # grey-brown brick
    ("stone_tan", "wall"),  # warm buff ledgestone: ground floors under tan and brown brick
    ("precast_ribbon", "wall"),  # light precast with ribbon windows (hospitals, offices)
    ("panel_glass", "wall"),  # white metal panels and strips of glass (hospitals, clinics)
    ("parking_deck", "wall"),  # open parking levels: a precast spandrel over a dark gap
    ("apartment_light", "wall"),  # tall blocks: light walls, balconies, wide windows
    ("apartment_brick", "wall"),
    ("brick_umber", "wall"),  # dark grey-brown brick
    # Shapes of houses and storeys of large buildings (house_shapes, roof_levels).
    ("house_windows", "detail"),  # `HOUSE_WINDOWS`: single windows and trim colours, drawn large
    ("ribbon_brown", "wall"),  # dark brown brick with dark glass bands (low hospital wings)
    ("ribbon_buff", "wall"),  # beige brick with dark window bands and grey panels (their towers)
    # What photos show and the bands above lack (geometry.wall_photos, aerial_ground.roof_styles).
    ("render_white", "wall"),  # painted brick or render with house windows: main streets
    ("render_grey", "wall"),
    ("render_charcoal", "wall"),
    ("eifs_grey", "wall"),  # plaza walls without windows
    ("eifs_charcoal", "wall"),
    ("apartment_red", "wall"),
    ("apartment_buff", "wall"),
    ("flat_white", "roof"),  # white membrane
    ("flat_dark", "roof"),  # black membrane
    ("flat_gravel", "roof"),  # built-up roof under brownish gravel
)
STYLES: tuple[BuildingStyle, ...] = tuple(
    BuildingStyle(n, i, s) for i, (n, s) in enumerate(_STYLE_NAMES)
)
_BY_NAME = {s.name: s for s in STYLES}
WINDOWED = frozenset({
    "siding_white", "siding_cream", "siding_grey", "siding_blue", "siding_tan", "siding_brown",
    "board_white", "brick_red", "brick_brown", "brick_buff", "brick_orange", "brick_charcoal",
    "brick_grey", "brick_pale_red", "stone", "stucco", "brick_tan", "brick_taupe", "stone_tan",
    "brick_umber", "render_white", "render_grey", "render_charcoal",
})  # fmt: skip
FLAT_ROOFS = ("flat_membrane", "flat_white", "flat_dark", "flat_gravel")


@dataclass(frozen=True)
class DoorStyle:
    """A door on the doors band: u range `u0..u1` (metres, the painted door + its trim) and
    the painted `height_m` from the band bottom; `width_m` = u1 - u0."""

    name: str
    u0: float
    u1: float
    height_m: float

    @property
    def width_m(self) -> float:
        return self.u1 - self.u0


DOORS: dict[str, DoorStyle] = {
    d.name: d
    for d in (
        DoorStyle("door_white", 0.2, 1.4, 2.3),
        DoorStyle("door_dark", 1.8, 3.0, 2.3),
        DoorStyle("door_red", 3.4, 4.6, 2.3),
        DoorStyle("garage1_white", 5.2, 8.2, 2.5),
        DoorStyle("garage2_white", 8.8, 14.4, 2.5),
        DoorStyle("garage1_almond", 15.0, 18.0, 2.5),
        DoorStyle("garage2_almond", 18.6, 24.2, 2.5),
        DoorStyle("barn_door", 25.0, 29.4, 3.0),
        DoorStyle("steel_door", 30.0, 34.0, 3.0),
    )
}


@dataclass(frozen=True)
class WindowStyle:
    """A window on the `house_windows` band, painted over the band's full height: its pixels
    `x0..x1` at an atlas 1024 px wide, and its real size with the trim."""

    x0: int
    x1: int
    width_m: float
    height_m: float
    lights: int  # panes side by side
    bar: float = 0.0  # a transom bar this far down (share of the height)
    black: bool = False


def _window_styles() -> dict[str, WindowStyle]:
    out: dict[str, WindowStyle] = {}
    x = 6
    for frame in ("white", "black"):
        for name, w, h, lights, bar in (("sash", 1.0, 1.55, 1, 0.5), ("pair", 1.8, 1.55, 2, 0.0),
                                        ("triple", 2.6, 1.6, 3, 0.0), ("tall", 0.8, 1.9, 1, 0.3),
                                        ("great", 2.3, 2.1, 3, 0.3)):  # fmt: skip
            px = int(round(64 * w / h))
            out[f"{frame}_{name}"] = WindowStyle(x, x + px, w, h, lights, bar, frame == "black")
            x += px + 10
    return out


HOUSE_WINDOWS: dict[str, WindowStyle] = _window_styles()
# Plain colours on the same band for fascias, posts and trim: name -> (pixel centre, sRGB).
HOUSE_TRIM: dict[str, tuple[int, tuple[int, int, int]]] = {
    "white": (900, (232, 230, 224)), "cream": (924, (214, 204, 184)),
    "brown": (948, (92, 76, 62)), "black": (972, (46, 45, 46)),
}  # fmt: skip


HOUSE_GARAGE = (740, 876)  # a dark brown double garage door on the same band (pixels at 1024)


def house_garage_uv(double: bool, size: int = ATLAS_SIZE) -> tuple[float, float, float, float]:
    """(u0, u1, v_top, v_bottom) of the brown garage door; a single one is half of it."""
    x0, x1 = HOUSE_GARAGE
    v_top, v_bot = band_v("house_windows", size)
    return (x0 + 0.5) / 1024, (x1 if double else 0.5 * (x0 + x1)) / 1024, v_top, v_bot


def house_window_uv(name: str, size: int = ATLAS_SIZE) -> tuple[float, float, float, float]:
    """(u0, u1, v_top, v_bottom) of one of `HOUSE_WINDOWS`."""
    w = HOUSE_WINDOWS[name]
    v_top, v_bot = band_v("house_windows", size)
    return (w.x0 + 0.5) / 1024, (w.x1 - 0.5) / 1024, v_top, v_bot


def house_trim_uv(name: str, size: int = ATLAS_SIZE) -> tuple[float, float]:
    """A (u, v) in the middle of a plain trim colour."""
    v_top, v_bot = band_v("house_windows", size)
    return HOUSE_TRIM[name][0] / 1024, 0.5 * (v_top + v_bot)


def style(name: str) -> BuildingStyle:
    """The style called `name` (KeyError if unknown)."""
    return _BY_NAME[name]


def styles_for(surface: Surface) -> tuple[BuildingStyle, ...]:
    return tuple(s for s in STYLES if s.surface == surface)


def atlas_height(size: int = ATLAS_SIZE) -> int:
    """The atlas height in pixels for a `size` wide atlas: `BAND_COUNT` bands of size / 16."""
    return size * BAND_COUNT // 16


def band_v(which: BuildingStyle | str | int, size: int = ATLAS_SIZE) -> tuple[float, float]:
    """(v_top, v_bottom) of a style's band in UV space, inset by `INSET_PX` texels. `size` is
    the atlas WIDTH (its height is `atlas_height(size)`)."""
    if isinstance(which, str):
        band = style(which).band
    elif isinstance(which, BuildingStyle):
        band = which.band
    else:
        band = int(which)
    if not 0 <= band < BAND_COUNT:
        raise ValueError(f"band must be 0..{BAND_COUNT - 1}, got {band}")
    height = atlas_height(size)
    h = size / 16
    return (band * h + INSET_PX) / height, ((band + 1) * h - INSET_PX) / height


def door_uv(name: str, size: int = ATLAS_SIZE) -> tuple[float, float, float, float]:
    """(u0, u1, v_top, v_bottom) of a door's painted rectangle (`DOORS[name]`)."""
    d = DOORS[name]
    v_top, v_bot = band_v("doors", size)
    span = v_bot - v_top
    return d.u0 / ATLAS_U_M, d.u1 / ATLAS_U_M, v_bot - span * d.height_m / STOREY_M, v_bot


def wall_u_start(length_m: float, key: float, windows: bool = True) -> float:
    """Where (metres along a windowed band) a wall of `length_m` should start so that it
    shows whole windows, centred (`key` in [0, 1) picks which of the band's windows), or,
    with `windows=False` or a wall too short for one (< 2.4 m), only blank wall."""
    if not windows or length_m < 2.4:
        if length_m <= ATLAS_U_M - WINDOW_ZONE_M - 0.4:
            return WINDOW_ZONE_M + 0.5 * (ATLAS_U_M - WINDOW_ZONE_M - length_m)
        return WINDOW_ZONE_M
    slots = int(WINDOW_ZONE_M // WINDOW_PERIOD_M)
    n = max(1, min(slots, int(length_m // WINDOW_PERIOD_M)))
    if length_m > WINDOW_ZONE_M:
        return 0.0
    k0 = min(slots - n, int(key * (slots - n + 1)))
    centre = WINDOW_PERIOD_M * (k0 + 0.5 * n)
    return centre - 0.5 * length_m


# ---------------------------------------------------------------------------------------------
# Painting helpers (all arrays are one band: (h, w) or (h, w, 3), float 0..255)
# ---------------------------------------------------------------------------------------------


def _noise(shape: tuple[int, int], rng: np.random.Generator, beta: float) -> np.ndarray:
    """Periodic 1/f^beta noise (zero mean, unit std): seamless left to right."""
    h, w = shape
    white = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    amp = f ** (-beta / 2.0)
    amp[0, 0] = 0.0
    out = np.fft.ifft2(np.fft.fft2(white) * amp).real
    std = out.std()
    return (out - out.mean()) / (std if std > 0 else 1.0)


def _rgb(*c: float) -> np.ndarray:
    return np.array(c, dtype=np.float64)


def _shade(colour: np.ndarray, lum: np.ndarray) -> np.ndarray:
    """colour (3,) scaled by a luminance factor (h, w) -> (h, w, 3)."""
    return lum[..., None] * colour


def _house_window_spans(px_per_m: float) -> list[tuple[int, int]]:
    """The shared window layout (module docstring): pixel spans [x0, x1)."""
    spans = []
    for k, wm in enumerate(_WINDOW_WIDTHS_M):
        c = (k + 0.5) * WINDOW_PERIOD_M * px_per_m
        spans.append((int(round(c - 0.5 * wm * px_per_m)), int(round(c + 0.5 * wm * px_per_m))))
    return spans


def _random_spans(
    w: int,
    rng: np.random.Generator,
    px_per_m: float,
    gap_m: tuple[float, float],
    width_m: tuple[float, float],
) -> list[tuple[int, int]]:
    """Irregular spans [x0, x1) (none crosses the wrap seam, so the band still tiles)."""
    spans: list[tuple[int, int]] = []
    x = rng.uniform(*gap_m) * px_per_m * 0.5
    while True:
        ww = rng.uniform(*width_m) * px_per_m
        if x + ww > w - 2:
            break
        spans.append((int(round(x)), int(round(x + ww))))
        x += ww + rng.uniform(*gap_m) * px_per_m
    return spans


def _paint_windows(
    rgb: np.ndarray,
    rng: np.random.Generator,
    px_per_m: float,
    spans: list[tuple[int, int]],
    *,
    sill_m: float = _SILL_M,
    head_m: float = _HEAD_M,
    trim: np.ndarray | None = None,
    glass: np.ndarray | None = None,
    skip: float = 0.0,
    grid: bool = False,
) -> None:
    """Paint windows (trim frame, dark glass with a sky reflection, a mullion, a sill) in
    place. Heights are metres above the storey floor (the band's bottom row)."""
    h = rgb.shape[0]
    trim = _rgb(236, 234, 226) if trim is None else trim
    glass = _rgb(42, 50, 60) if glass is None else glass
    y_top = int(round(h - head_m * px_per_m))
    y_bot = int(round(h - sill_m * px_per_m))
    t = max(1, int(round(0.09 * px_per_m)))  # trim width ~9 cm
    for x0, x1 in spans:
        if rng.random() < skip:
            continue
        rgb[y_top:y_bot, x0:x1] = trim
        gy = np.linspace(0.0, 1.0, max(1, y_bot - y_top - 2 * t))[:, None, None]
        pane = glass * (0.75 + 0.6 * (1.0 - gy)) + rng.normal(0.0, 4.0)  # sky glint at the top
        rgb[y_top + t : y_bot - t, x0 + t : x1 - t] = pane
        mid = (x0 + x1) // 2
        rgb[y_top + t : y_bot - t, mid : mid + max(1, t // 2)] = trim
        if grid:  # a transom bar across the upper third
            yy = y_top + (y_bot - y_top) // 3
            rgb[yy : yy + max(1, t // 2), x0 + t : x1 - t] = trim
        rgb[y_bot : y_bot + t, max(0, x0 - t) : x1 + t] = trim * 0.92  # sill


def _siding(shape, rng, colour: np.ndarray, px_per_m: float, *, trim=None) -> np.ndarray:
    """Horizontal vinyl lap siding: ~18 cm boards, each darker at its lower edge."""
    h, w = shape
    board = 0.18 * px_per_m
    y = np.arange(h)[:, None] + 0.5
    phase = (y / board) % 1.0
    lum = 1.0 - 0.14 * phase**3 - 0.09 * (phase < 0.12)
    lum = lum + 0.02 * _noise(shape, rng, 2.5) + 0.012 * _noise(shape, rng, 0.5)
    rgb = _shade(colour, np.broadcast_to(lum, shape))
    _paint_windows(rgb, rng, px_per_m, _house_window_spans(px_per_m), trim=trim)
    return rgb


def _board_batten(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    h, w = shape
    period = 0.4 * px_per_m
    x = np.arange(w)[None, :] + 0.5
    n = max(1, int(round(w / period)))
    phase = (x * n / w) % 1.0
    lum = 1.0 - 0.07 * (phase < 0.12) + 0.04 * ((phase > 0.12) & (phase < 0.2))
    lum = lum + 0.015 * _noise(shape, rng, 2.0)
    rgb = _shade(colour, np.broadcast_to(lum, shape))
    _paint_windows(rgb, rng, px_per_m, _house_window_spans(px_per_m), trim=_rgb(40, 40, 42),
                   glass=_rgb(36, 42, 50), grid=True)  # fmt: skip
    return rgb


def _brick(
    shape,
    rng,
    colour: np.ndarray,
    px_per_m: float,
    *,
    spread: float = 0.07,
    joint_rgb: np.ndarray | None = None,
    windows: bool = True,
):
    """Running-bond brick with light mortar; per-brick tone jitter. Bricks are only ~2 px tall
    at the default size, so the pattern is painted at 4x and box-filtered down (no aliasing)."""
    h, w = shape
    ss = 4
    course = 0.075 * px_per_m * ss
    n_cols = max(1, int(round(w / (0.2 * px_per_m))))  # whole bricks per row: seamless wrap
    length = w * ss / n_cols
    y = np.arange(h * ss)[:, None] + 0.5
    x = np.arange(w * ss)[None, :] + 0.5
    row = np.floor(y / course).astype(np.int64)
    xs = x + (row % 2) * length * 0.5
    col = np.floor(xs / length).astype(np.int64) % n_cols
    tone = rng.normal(0.0, spread, (int(row.max()) + 1, n_cols))
    lum_hi = 1.0 + tone[row, col]
    mortar = ((y / course) % 1.0 < 0.2) | ((xs / length) % 1.0 < 0.05)
    mix = np.where(mortar, 1.0, 0.0)
    lum = lum_hi.reshape(h, ss, w, ss).mean(axis=(1, 3))
    m = mix.reshape(h, ss, w, ss).mean(axis=(1, 3))
    lum = lum + 0.03 * _noise(shape, rng, 1.0)
    joint = _rgb(176, 170, 160) if joint_rgb is None else joint_rgb
    rgb = _shade(colour, lum) * (1.0 - m[..., None]) + joint * m[..., None]
    if windows:
        _paint_windows(rgb, rng, px_per_m, _house_window_spans(px_per_m),
                       trim=_rgb(225, 222, 212))  # fmt: skip
    return rgb


def _stone(shape, rng, px_per_m: float, warm_stone: bool = False) -> np.ndarray:
    """Fieldstone: irregular stones (Voronoi-ish cells from jittered rows) in grey-brown."""
    h, w = shape
    ss = 2
    hh, ww = h * ss, w * ss
    row_h = 0.22 * px_per_m * ss
    n_rows = int(math.ceil(hh / row_h)) + 1
    y = np.arange(hh)[:, None] + 0.5
    x = np.arange(ww)[None, :] + 0.5
    row = np.floor(y / row_h).astype(np.int64)
    n_cols = max(4, int(round(w / (0.45 * px_per_m))))
    cell = ww / n_cols
    jitter = rng.uniform(0.0, 1.0, (n_rows, n_cols))
    xs = (x + jitter[row % n_rows, 0:1].reshape(-1, 1) * cell) % ww
    col = np.floor(xs / cell).astype(np.int64) % n_cols
    tones = rng.normal(0.0, 0.13, (n_rows, n_cols))
    hue = rng.uniform(0.0, 1.0, (n_rows, n_cols))
    lum = 1.0 + tones[row % n_rows, col]
    warm = hue[row % n_rows, col]
    base = _rgb(150, 144, 134)[None, None, :] * (1 - warm[..., None] * 0.25) + _rgb(
        168, 140, 110)[None, None, :] * (warm[..., None] * 0.25)  # fmt: skip
    joint = _rgb(118, 114, 108)
    if warm_stone:  # buff limestone in sand-coloured mortar
        base = _rgb(186, 170, 140) * (1 - warm[..., None]) + _rgb(162, 138, 106) * warm[..., None]
        joint = _rgb(142, 128, 106)
    mortar = ((y / row_h) % 1.0 < 0.12) | ((xs / cell) % 1.0 < 0.06)
    rgb = base * lum[..., None]
    rgb = np.where(mortar[..., None], joint, rgb)
    rgb = rgb.reshape(h, ss, w, ss, 3).mean(axis=(1, 3))
    rgb *= (1.0 + 0.04 * _noise(shape, rng, 1.0))[..., None]
    _paint_windows(rgb, rng, px_per_m, _house_window_spans(px_per_m), trim=_rgb(222, 218, 206))
    return rgb


def _stucco(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    lum = 1.0 + 0.035 * _noise(shape, rng, 2.8) + 0.03 * _noise(shape, rng, 0.2)
    rgb = _shade(colour, lum)
    _paint_windows(rgb, rng, px_per_m, _house_window_spans(px_per_m), trim=_rgb(214, 206, 190))
    return rgb


def _boards(shape, rng, colour: np.ndarray, px_per_m: float, *, windows: bool) -> np.ndarray:
    """Vertical board-and-batten barn siding, weathered."""
    h, w = shape
    board = 0.3 * px_per_m
    x = np.arange(w)[None, :] + 0.5
    phase = (x / board) % 1.0
    n_boards = int(np.ceil(w / board)) + 1
    tone = rng.normal(0.0, 0.06, n_boards)[np.floor(x / board).astype(np.int64) % n_boards]
    lum = 1.0 + tone - 0.22 * (phase < 0.1) + 0.06 * (phase > 0.9)
    streaks = _noise(shape, rng, 1.2) * np.linspace(0.5, 1.0, h)[:, None]
    lum = lum + 0.05 * streaks + 0.02 * _noise(shape, rng, 3.0)
    rgb = _shade(colour, np.broadcast_to(lum, shape))
    if windows:
        spans = _random_spans(w, rng, px_per_m, (7.0, 14.0), (0.6, 0.9))
        _paint_windows(rgb, rng, px_per_m, spans, sill_m=1.4, head_m=2.2,
                       trim=_rgb(228, 224, 214), skip=0.3)  # fmt: skip
    return rgb


def _steel_wall(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    """Ribbed steel cladding (vertical ribs every ~23 cm) with a dark base trim."""
    h, w = shape
    n = max(1, int(round(w / (0.229 * px_per_m))))
    x = np.arange(w)[None, :] + 0.5
    phase = (x * n / w) % 1.0
    lum = 1.0 + 0.08 * (phase < 0.12) - 0.08 * ((phase > 0.12) & (phase < 0.24))
    lum = lum + 0.015 * _noise(shape, rng, 3.0) + 0.012 * _noise(shape, rng, 0.5)
    rgb = _shade(colour, np.broadcast_to(lum, shape))
    rgb[h - max(1, int(0.12 * px_per_m)) :] *= 0.55  # base trim
    return rgb


def _commercial(shape, rng, px_per_m: float) -> np.ndarray:
    """Concrete block / panel wall with a band of wide windows."""
    h, w = shape
    y = np.arange(h)[:, None] + 0.5
    x = np.arange(w)[None, :] + 0.5
    block_h, block_w = 0.2 * px_per_m, 0.4 * px_per_m
    joint = ((y / block_h) % 1.0 < 0.1) | (
        ((x + (np.floor(y / block_h) % 2) * block_w / 2) / block_w) % 1.0 < 0.05
    )
    lum = 1.0 + 0.04 * _noise(shape, rng, 2.0) + 0.02 * _noise(shape, rng, 0.3) - 0.08 * joint
    rgb = _shade(_rgb(178, 176, 170), lum)
    spans = _random_spans(w, rng, px_per_m, (1.0, 4.0), (2.5, 5.0))
    _paint_windows(rgb, rng, px_per_m, spans, sill_m=1.0, head_m=2.5,
                   trim=_rgb(120, 124, 128), glass=_rgb(48, 60, 72))  # fmt: skip
    return rgb


def _shingles(shape, rng, colour: np.ndarray, courses: int = 12, blend: float = 0.06):
    """Asphalt shingle courses (band top = ridge): tab slots offset per course, granule noise
    and a few lighter / darker granule blends."""
    h, w = shape
    course = h / courses
    y = np.arange(h)[:, None] + 0.5
    x = np.arange(w)[None, :] + 0.5
    row = np.floor(y / course)
    tab = 1.6 * course
    slots = ((x + (row % 2) * tab * 0.5) / tab) % 1.0 < 0.05
    phase = (y / course) % 1.0
    lum = 1.0 - 0.16 * phase**2 - 0.15 * slots * (phase > 0.4)
    n_rows = courses + 1
    n_tabs = int(np.ceil(w / tab)) + 2
    tone = rng.normal(0.0, blend, (n_rows, n_tabs))
    lum = (
        lum
        + tone[
            row.astype(np.int64) % n_rows,
            np.floor((x + (row % 2) * tab * 0.5) / tab).astype(np.int64) % n_tabs,
        ]
    )
    lum = lum + 0.05 * _noise(shape, rng, 0.0) + 0.03 * _noise(shape, rng, 2.5)
    return _shade(colour, lum)


def _metal(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    """Ribbed steel roofing: ribs down the slope every ~0.23 m, a major rib every 0.9 m."""
    h, w = shape
    n = max(1, int(round(w / (0.914 * px_per_m))))
    x = np.arange(w)[None, :] + 0.5
    phase = (x * n / w) % 1.0
    lum = 1.0 + 0.12 * (phase < 0.06) - 0.07 * ((phase > 0.06) & (phase < 0.12))
    minor = ((phase * 4.0) % 1.0) < 0.06
    lum = lum + 0.04 * minor
    lum = lum + 0.025 * _noise(shape, rng, 3.0) + 0.012 * _noise(shape, rng, 0.5)
    lum = lum + 0.04 * np.linspace(-1.0, 1.0, h)[:, None]  # brighter towards the eave
    return _shade(colour, np.broadcast_to(lum, shape))


def _membrane(shape, rng, colour: np.ndarray, grain: float = 0.02) -> np.ndarray:
    """Flat roof: a membrane (or gravel: more `grain`) with stains where water stands and the
    seams of its sheets. A band covers the whole width of a roof, whatever that is."""
    h, w = shape
    stain = _noise(shape, rng, 2.6)
    lum = 1.0 + 0.035 * _noise(shape, rng, 1.6) + grain * _noise(shape, rng, 0.0)
    lum = lum - 0.10 * np.clip(stain - 0.9, 0.0, 1.2)
    y = (np.arange(h)[:, None] + 0.5) / h
    lum = lum - 0.05 * (((y * 7.0) % 1.0) < 1.6 * 7.0 / h)
    return _shade(colour, lum)


def _render(shape, rng, colour: np.ndarray, px_per_m: float, trim: np.ndarray) -> np.ndarray:
    """Painted brick or render on a main street: a hint of the courses, house windows."""
    h, w = shape
    y = np.arange(h)[:, None] + 0.5
    lum = 1.0 - 0.035 * (((y / (0.075 * px_per_m)) % 1.0) < 0.25)
    lum = lum + 0.02 * _noise(shape, rng, 2.6) + 0.015 * _noise(shape, rng, 0.4)
    rgb = _shade(colour, np.broadcast_to(lum, shape))
    _paint_windows(rgb, rng, px_per_m, _house_window_spans(px_per_m), trim=trim)
    return rgb


def _doors(shape, rng, px_per_m: float) -> np.ndarray:
    """The doors band (`DOORS`): neutral wall between the painted doors."""
    h, w = shape
    rgb = _shade(_rgb(150, 148, 144), 1.0 + 0.02 * _noise(shape, rng, 2.0))

    def px(m: float) -> int:
        return int(round(m * px_per_m))

    def box(d: DoorStyle) -> tuple[int, int, int, int]:
        return px(d.u0), px(d.u1), h - px(d.height_m), h

    trim_w = max(1, px(0.1))
    for name, colour in (("door_white", _rgb(232, 230, 224)), ("door_dark", _rgb(52, 46, 42)),
                         ("door_red", _rgb(128, 36, 34))):  # fmt: skip
        x0, x1, y0, y1 = box(DOORS[name])
        rgb[y0:y1, x0:x1] = _rgb(238, 236, 230)  # trim
        dx0, dx1, dy0 = x0 + trim_w, x1 - trim_w, y0 + trim_w
        rgb[dy0:y1, dx0:dx1] = colour
        # Four raised panels and a small window at the top.
        pw = (dx1 - dx0) // 2
        for k in range(2):
            for j, (a, b) in enumerate(((0.12, 0.42), (0.52, 0.92))):
                ya, yb = dy0 + int(a * (y1 - dy0)), dy0 + int(b * (y1 - dy0))
                xa, xb = dx0 + k * pw + max(1, pw // 5), dx0 + (k + 1) * pw - max(1, pw // 5)
                if j == 0:
                    rgb[ya:yb, xa:xb] = _rgb(60, 70, 82)  # glass
                else:
                    rgb[ya:yb, xa:xb] = colour * 0.88
        knob_y, knob_x = dy0 + int(0.55 * (y1 - dy0)), dx1 - max(2, pw // 4)
        rgb[knob_y : knob_y + 2, knob_x : knob_x + 2] = _rgb(200, 180, 120)
    for name, colour in (("garage1_white", _rgb(236, 236, 232)),
                         ("garage2_white", _rgb(236, 236, 232)),
                         ("garage1_almond", _rgb(214, 204, 182)),
                         ("garage2_almond", _rgb(214, 204, 182))):  # fmt: skip
        x0, x1, y0, y1 = box(DOORS[name])
        rgb[y0:y1, x0:x1] = _rgb(240, 238, 232)  # trim
        dx0, dx1, dy0 = x0 + trim_w, x1 - trim_w, y0 + trim_w
        door = np.full((y1 - dy0, dx1 - dx0, 3), colour)
        sec = (y1 - dy0) / 4.0
        yy = np.arange(y1 - dy0)[:, None] + 0.5
        joint = (yy % sec) < 1.0
        door *= np.where(joint, 0.78, 1.0)[..., None]
        n_pan = max(2, int(round((dx1 - dx0) / px(0.7))))
        pwid = (dx1 - dx0) / n_pan
        xx = np.arange(dx1 - dx0)[None, :] + 0.5
        inner = (((xx % pwid) > 0.12 * pwid) & ((xx % pwid) < 0.88 * pwid)
                 & ((yy % sec) > 0.2 * sec) & ((yy % sec) < 0.8 * sec))  # fmt: skip
        door *= np.where(inner, 0.94, 1.0)[..., None]
        top = int(sec)  # windows in the top section
        door[2 : max(3, top - 2)] = np.where(
            inner[2 : max(3, top - 2), :, None], _rgb(58, 66, 78), door[2 : max(3, top - 2)]
        )
        rgb[dy0:y1, dx0:dx1] = door
    x0, x1, y0, y1 = box(DOORS["barn_door"])
    bw = _boards((y1 - y0, x1 - x0), rng, _rgb(118, 38, 30), px_per_m, windows=False)
    yy, xx = np.mgrid[0 : y1 - y0, 0 : x1 - x0]
    hh, ww = y1 - y0, x1 - x0
    t = max(1, px(0.12))
    mid = np.abs(xx - ww // 2) < t // 2 + 1
    edge = (yy < t) | (yy >= hh - t) | (xx < t) | (xx >= ww - t) | mid
    diag = (np.abs(yy / hh - (xx % (ww / 2)) / (ww / 2)) < 0.05) | (
        np.abs(yy / hh - 1.0 + (xx % (ww / 2)) / (ww / 2)) < 0.05)  # fmt: skip
    bw[edge | diag] = _rgb(232, 228, 218)
    rgb[y0:y1, x0:x1] = bw
    x0, x1, y0, y1 = box(DOORS["steel_door"])
    sd = np.full((y1 - y0, x1 - x0, 3), _rgb(222, 222, 218))
    yy = np.arange(y1 - y0)[:, None]
    sd *= np.where((yy % max(2, px(0.15))) < 1, 0.8, 1.0)[..., None]
    sd[:t] = sd[:, :t] = sd[:, -t:] = _rgb(70, 70, 72)
    rgb[y0:y1, x0:x1] = sd
    return rgb


# ---------------------------------------------------------------------------------------------
# Commercial, industrial and institutional walls (ASSUMED typical Ontario finishes: plazas of
# storefront glazing under a sign fascia with EIFS or light brick above, warehouses of
# insulated metal panels or tilt-up precast with dock doors, schools and hospitals of brick
# with long ribbon windows, offices of glass curtain wall)
# ---------------------------------------------------------------------------------------------

def _house_windows(shape, rng) -> np.ndarray:
    """The `HOUSE_WINDOWS` side by side, each as tall as the band, and the `HOUSE_TRIM` colours."""
    h, w = shape
    rgb = np.full((h, w, 3), 200.0)
    k = w / 1024.0

    def px(v: float) -> int:
        return int(round(v * k))

    for s in HOUSE_WINDOWS.values():
        frame = _rgb(46, 46, 48) if s.black else _rgb(234, 232, 225)
        surround = _rgb(214, 208, 194)  # precast sill and head
        x0, x1 = px(s.x0), px(s.x1)
        rgb[:, max(0, px(s.x0 - 4)) : px(s.x1 + 4)] = surround
        t = max(1, px(64 * 0.07 / s.height_m))
        top, bot = max(1, px(5)), h - max(1, px(5))
        rgb[top:bot, x0:x1] = frame
        ph = (bot - top - 2 * t) / 1.0
        for i in range(s.lights):
            cell = (x1 - x0 - t) / s.lights
            a, b = int(round(x0 + t + i * cell)), int(round(x0 + (i + 1) * cell))
            rows = max(1, bot - top - 2 * t)
            gy = np.linspace(0.0, 1.0, rows)[:, None, None]
            glass = _rgb(44, 52, 62) * (1.25 - 0.55 * gy) + rng.normal(0.0, 3.0)
            pane = np.broadcast_to(glass, (rows, max(b - a, 0), 3)).copy()
            if rng.random() < 0.45:  # a blind part of the way down
                n = int(rows * rng.uniform(0.25, 0.5))
                pane[:n] = pane[:n] * 0.45 + _rgb(196, 190, 176) * 0.45
            rgb[top + t : bot - t, a:b] = pane
        if s.bar:
            y = top + t + int(ph * s.bar)
            rgb[y : y + max(1, t // 2 + 1), x0:x1] = frame
    x0, x1 = (px(v) for v in HOUSE_GARAGE)
    yy, xx = np.mgrid[0:h, 0 : x1 - x0]
    sec, pan = h / 4.0, (x1 - x0) / 8.0
    inner = (((xx % pan) > 0.14 * pan) & ((xx % pan) < 0.86 * pan)
             & ((yy % sec) > 0.2 * sec) & ((yy % sec) < 0.8 * sec))  # fmt: skip
    door = _shade(_rgb(98, 76, 60), np.where((yy % sec) < 1.0, 0.7, np.where(inner, 0.9, 1.0)))
    door[inner & (yy < sec)] = _rgb(56, 62, 70)
    rgb[:, x0:x1] = door
    for x, colour in HOUSE_TRIM.values():
        rgb[:, px(x - 12) : px(x + 12)] = _rgb(*colour)
    return rgb


def _ribbon_brick(shape, rng, colour: np.ndarray, px_per_m: float, panels: float) -> np.ndarray:
    """Brick with a dark band of windows on every floor, broken by bays of grey metal panels
    and glass: a hospital or office of the 2000s and 2010s."""
    h, w = shape
    rgb = _brick(shape, rng, colour, px_per_m, spread=0.05, windows=False)
    _ribbon_windows(rgb, rng, px_per_m, _random_spans(w, rng, px_per_m, (0.8, 1.6), (4.0, 9.0)),
                    sill_m=1.0, head_m=2.35, frame=_rgb(60, 60, 62), glass=_rgb(42, 50, 58),
                    mullion_m=1.4)  # fmt: skip
    grey = _shade(_rgb(150, 156, 160), 1.0 + 0.015 * _noise(shape, rng, 2.5))
    top, bot = h - int(2.5 * px_per_m), h - int(0.9 * px_per_m)
    grey[top:bot] = _shade(_rgb(72, 88, 98), 1.0 + 0.05 * _noise((bot - top, w), rng, 3.0))
    grey[:, _periodic_x(w, 1.5 * px_per_m)[0] < 0.05] *= 0.8
    x = rng.uniform(4.0, 8.0) * px_per_m
    mean = 7.0 * (1.0 - panels) / max(panels, 0.05)
    while x + 9.0 * px_per_m < w:
        ww = rng.uniform(5.0, 9.0) * px_per_m
        rgb[:, int(x) : int(x + ww)] = grey[:, int(x) : int(x + ww)]
        x += ww + rng.uniform(0.7, 1.3) * mean * px_per_m
    return rgb


def _periodic_x(w: int, period_px: float) -> np.ndarray:
    """Column phase in [0, 1) for a pattern repeating a whole number of times across `w`."""
    n = max(1, int(round(w / period_px)))
    return ((np.arange(w)[None, :] + 0.5) * n / w) % 1.0


def _storefront(shape, rng, px_per_m: float) -> np.ndarray:
    """A plaza's ground storey: units 5-9 m wide between EIFS piers, each with aluminium-framed
    glazing over a dark kick plate, a glass door, and a plain fascia (0.65 m) on top."""
    h, w = shape

    def py(m: float) -> int:  # metres above the storey floor -> row
        return int(round(h - m * px_per_m))

    lum = 1.0 + 0.03 * _noise(shape, rng, 2.5)
    rgb = _shade(_rgb(214, 206, 188), lum)  # EIFS piers and fascia background
    fascia_lo, glass_hi, kick = 2.35, 2.25, 0.35
    t = max(1, int(round(0.06 * px_per_m)))
    x = int(round(rng.uniform(0.4, 0.8) * px_per_m))
    while True:
        unit = int(round(rng.uniform(5.0, 9.0) * px_per_m))
        pier = int(round(rng.uniform(0.45, 0.7) * px_per_m))
        if x + unit > w - pier:
            break
        x0, x1 = x, x + unit
        frame = _rgb(58, 56, 54) if rng.random() < 0.6 else _rgb(176, 178, 180)
        y_top, y_kick = py(glass_hi), py(kick)
        rgb[y_top:h, x0:x1] = frame
        gy = np.linspace(0.0, 1.0, max(1, y_kick - y_top - t))[:, None, None]
        glass = _rgb(46, 58, 66) * (0.8 + 0.55 * (1.0 - gy)) + rng.normal(0.0, 3.0)
        rgb[y_top + t : y_kick, x0 + t : x1 - t] = glass
        rgb[y_kick : h - t, x0 + t : x1 - t] = _rgb(44, 44, 46)  # kick plate
        mull = max(1, int(round(1.5 * px_per_m)))
        for mx in range(x0 + mull, x1 - t, mull):
            rgb[y_top:h, mx : mx + t] = frame
        tr = py(2.0)
        rgb[tr : tr + t, x0:x1] = frame  # transom
        # A glass door (no kick plate) with a push bar.
        dw = int(round(0.95 * px_per_m))
        dx = x0 + t + int(rng.uniform(0.1, 0.8) * max(1, unit - dw - 2 * t))
        rgb[tr + t : h, dx : dx + dw] = _rgb(52, 64, 72) * 1.1
        rgb[tr + t : h, dx : dx + t] = frame
        rgb[tr + t : h, dx + dw - t : dx + dw] = frame
        rgb[py(1.05) : py(1.0), dx : dx + dw] = _rgb(190, 190, 190)
        # The fascia over the glass: a plain panel. The shops' real names hang above it
        # (`geometry.storefronts`); made-up lettering here would show beside them.
        s_top, s_bot = py(fascia_lo + 0.58), py(fascia_lo + 0.08)
        rgb[s_top:s_bot, x0:x1] *= 0.94
        x = x1 + pier
    rgb[: max(1, int(0.08 * px_per_m))] *= 0.8  # coping line at the top
    return rgb


def _eifs(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    """Exterior insulation finish: smooth stucco panels, horizontal reveals every 1.5 m and
    vertical ones every 6 m, a darker cornice reveal at the top; no windows."""
    h, w = shape
    y = np.arange(h)[:, None] + 0.5
    reveal_y = ((y / (1.5 * px_per_m)) % 1.0) < 0.035
    reveal_x = _periodic_x(w, 6.0 * px_per_m) < 0.012
    lum = 1.0 + 0.025 * _noise(shape, rng, 2.8) + 0.02 * _noise(shape, rng, 0.4)
    lum = lum - 0.12 * (reveal_y | reveal_x)
    rgb = _shade(colour, lum)
    rgb[: max(1, int(0.15 * px_per_m))] *= 0.86
    return rgb


def _metal_panel(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    """Insulated metal wall panels: 1 m horizontal panels with shallow striations, a dark base
    trim, and a few small windows and man doors' worth of openings."""
    h, w = shape
    y = np.arange(h)[:, None] + 0.5
    phase = (y / (1.0 * px_per_m)) % 1.0
    lum = 1.0 + 0.05 * (phase < 0.04) - 0.09 * ((phase > 0.04) & (phase < 0.08))
    lum = lum + 0.012 * np.sin(phase * 2 * np.pi * 5.0)
    lum = lum + 0.012 * _noise(shape, rng, 3.0) + 0.02 * _noise(shape, rng, 0.6)
    rgb = _shade(colour, np.broadcast_to(lum, shape))
    rgb[h - max(1, int(0.15 * px_per_m)) :] *= 0.5
    spans = _random_spans(w, rng, px_per_m, (10.0, 22.0), (1.2, 2.4))
    _paint_windows(rgb, rng, px_per_m, spans, sill_m=1.2, head_m=2.2, trim=colour * 0.7,
                   glass=_rgb(40, 48, 56), skip=0.35)  # fmt: skip
    return rgb


def _precast_base(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    h, w = shape
    joint = _periodic_x(w, 9.6 * px_per_m) < 0.004
    lum = 1.0 + 0.03 * _noise(shape, rng, 2.2) + 0.03 * _noise(shape, rng, 0.0)
    lum = lum - 0.16 * joint
    return _shade(colour, lum)


def _precast(shape, rng, px_per_m: float) -> np.ndarray:
    """Tilt-up precast concrete: 9.6 m panels, a painted accent reveal, few windows."""
    h, w = shape
    rgb = _precast_base(shape, rng, _rgb(196, 192, 182), px_per_m)
    y0 = int(round(h - 2.6 * px_per_m))
    rgb[y0 : y0 + max(1, int(0.12 * px_per_m))] = _rgb(92, 104, 118)  # accent reveal
    spans = _random_spans(w, rng, px_per_m, (12.0, 24.0), (1.5, 3.0))
    _paint_windows(rgb, rng, px_per_m, spans, sill_m=0.9, head_m=2.3, trim=_rgb(70, 72, 76),
                   glass=_rgb(38, 46, 54), skip=0.4)  # fmt: skip
    return rgb


def _loading_docks(shape, rng, px_per_m: float) -> np.ndarray:
    """An industrial ground storey of precast: six dock doors (2.7 m, ribbed white steel,
    black dock seals, bumpers) every 4 m over the first 24 m, a steel man door at 33 m, then
    blank wall to the seam."""
    h, w = shape

    def px(m: float) -> int:
        return int(round(m * px_per_m))

    rgb = _precast_base(shape, rng, _rgb(190, 186, 176), px_per_m)
    seal = max(1, px(0.2))
    for k in range(6):
        c = 2.4 + 4.0 * k
        x0, x1 = px(c - 1.35), px(c + 1.35)
        top = h - px(2.85)
        rgb[top - seal : h - px(0.25), x0 - seal : x1 + seal] = _rgb(26, 26, 28)  # seal
        door = np.full((h - px(0.25) - top, x1 - x0, 3), _rgb(214, 216, 214))
        yy = np.arange(door.shape[0])[:, None]
        door *= np.where((yy % max(2, px(0.5))) < 1, 0.78, 1.0)[..., None]
        rgb[top : h - px(0.25), x0:x1] = door
        for bx in (x0 - seal, x1):
            rgb[h - px(0.7) : h - px(0.25), bx : bx + seal] = _rgb(18, 18, 18)  # bumpers
    x0, x1 = px(32.5), px(33.5)
    rgb[h - px(2.2) : h, x0:x1] = _rgb(118, 120, 124)
    rgb[h - px(1.1) : h - px(1.05), x1 - px(0.15) : x1 - px(0.08)] = _rgb(200, 200, 200)
    return rgb


def _ribbon_windows(rgb, rng, px_per_m: float, spans, *, sill_m: float, head_m: float,
                    frame: np.ndarray, glass: np.ndarray, mullion_m: float) -> None:  # fmt: skip
    """Long horizontal window bands with a mullion every `mullion_m`, painted in place."""
    h = rgb.shape[0]
    y_top = int(round(h - head_m * px_per_m))
    y_bot = int(round(h - sill_m * px_per_m))
    t = max(1, int(round(0.07 * px_per_m)))
    mull = max(2, int(round(mullion_m * px_per_m)))
    for x0, x1 in spans:
        rgb[y_top:y_bot, x0:x1] = frame
        gy = np.linspace(0.0, 1.0, max(1, y_bot - y_top - 2 * t))[:, None, None]
        rgb[y_top + t : y_bot - t, x0 + t : x1 - t] = glass * (0.78 + 0.5 * (1.0 - gy))
        for mx in range(x0 + mull, x1 - t, mull):
            rgb[y_top:y_bot, mx : mx + t] = frame
        rgb[y_bot : y_bot + t, x0:x1] = frame * 1.15  # sill


def _institutional(shape, rng, colour: np.ndarray, px_per_m: float) -> np.ndarray:
    """A school's or hospital's brick with long ribbon windows (8-16 m) between short piers."""
    h, w = shape
    rgb = _brick(shape, rng, colour, px_per_m, spread=0.05, windows=False)
    spans = _random_spans(w, rng, px_per_m, (1.2, 3.5), (8.0, 16.0))
    _ribbon_windows(rgb, rng, px_per_m, spans, sill_m=0.9, head_m=2.4, frame=_rgb(70, 72, 74),
                    glass=_rgb(44, 58, 70), mullion_m=1.2)  # fmt: skip
    rgb[h - max(1, int(0.25 * px_per_m)) :] = rgb[h - max(1, int(0.25 * px_per_m)) :] * 0.9
    return rgb


def _curtain_wall(shape, rng, px_per_m: float) -> np.ndarray:
    """Office glass curtain wall: blue-green vision glass with a sky gradient and cloud
    reflections, mullions every 1.5 m, a spandrel panel at each floor line."""
    h, w = shape
    gy = np.linspace(0.0, 1.0, h)[:, None]
    refl = 0.08 * _noise(shape, rng, 3.2)
    lum = 0.85 + 0.35 * (1.0 - gy) + refl
    rgb = _shade(_rgb(68, 94, 104), lum)
    spandrel = h - int(round(0.85 * px_per_m))
    rgb[spandrel:] = _shade(_rgb(46, 60, 66), 1.0 + 0.03 * _noise((h - spandrel, w), rng, 2.0))
    frame = _rgb(150, 156, 160)
    t = max(1, int(round(0.06 * px_per_m)))
    phase = _periodic_x(w, 1.5 * px_per_m)[0]
    cols = phase < t / (1.5 * px_per_m)
    rgb[:, cols] = frame
    rgb[spandrel : spandrel + t] = frame
    rgb[:t] = frame
    return rgb


def _precast_ribbon(shape, rng, px_per_m: float) -> np.ndarray:
    """Light precast spandrels with a ribbon of glass at every floor."""
    h, w = shape
    rgb = _precast_base(shape, rng, _rgb(200, 195, 184), px_per_m)
    cols = _periodic_x(w, 6.0 * px_per_m)[0] < 0.03 / 6.0 * 2.0
    rgb[:, cols] *= 0.86
    _ribbon_windows(rgb, rng, px_per_m, _random_spans(w, rng, px_per_m, (0.8, 1.8), (9.0, 14.0)),
                    sill_m=1.0, head_m=2.5, frame=_rgb(148, 152, 154), glass=_rgb(62, 84, 98),
                    mullion_m=1.5)  # fmt: skip
    return rgb


def _panel_glass(shape, rng, px_per_m: float) -> np.ndarray:
    """White metal panels (1.5 m wide) with glass strips and a few full-height glass bays."""
    h, w = shape
    y = np.arange(h)[:, None] + 0.5
    rgb = _shade(_rgb(208, 212, 213), 1.0 + 0.015 * _noise(shape, rng, 2.5))
    joint = (_periodic_x(w, 1.5 * px_per_m)[0] < 0.03)[None, :] | (np.abs(y - 0.12 * h) < 0.6)
    rgb = np.where(joint[..., None], rgb * 0.84, rgb)
    _ribbon_windows(rgb, rng, px_per_m, _random_spans(w, rng, px_per_m, (1.5, 3.0), (4.5, 9.0)),
                    sill_m=0.8, head_m=2.5, frame=_rgb(168, 174, 178), glass=_rgb(70, 100, 116),
                    mullion_m=1.5)  # fmt: skip
    bay = _curtain_wall(shape, rng, px_per_m)
    for x0, x1 in _random_spans(w, rng, px_per_m, (12.0, 18.0), (3.0, 6.0)):
        rgb[:, x0:x1] = bay[:, x0:x1]
    return rgb


def _parking_deck(shape, rng, px_per_m: float) -> np.ndarray:
    """A parking level: a concrete spandrel, the dark open gap above it, columns every 8 m."""
    h, w = shape
    rgb = _precast_base(shape, rng, _rgb(182, 178, 168), px_per_m)
    top, bottom = int(0.10 * h), h - int(round(1.15 * px_per_m))
    depth = np.linspace(0.55, 1.0, bottom - top)[:, None]
    rgb[top:bottom] = _shade(_rgb(62, 62, 62), np.broadcast_to(depth, (bottom - top, w)))
    cols = _periodic_x(w, 8.0 * px_per_m)[0] < 0.075
    rgb[top:bottom, cols] = _rgb(150, 147, 139)
    rgb[top : top + 1] *= 0.6
    return rgb


def _apartment(shape, rng, base: np.ndarray, px_per_m: float) -> np.ndarray:
    """A storey of a tall apartment block: wide windows and recessed balconies with a slab
    edge and a light glass railing."""
    h, w = shape
    rgb = base
    n = max(1, int(round(w / (8.0 * px_per_m))))
    cell = w / n
    glass, frame = _rgb(54, 66, 78), _rgb(196, 196, 192)
    for k in range(n):
        x = k * cell
        a, b = int(x + 0.9 * px_per_m), int(x + 3.7 * px_per_m)  # balcony
        rgb[int(0.10 * h) : h, a:b] = _shade(glass, 0.62 + 0.25 * np.linspace(
            0, 1, h - int(0.10 * h))[:, None] * np.ones((1, b - a)))  # fmt: skip
        rail = h - int(1.15 * px_per_m)
        rgb[rail:h, a:b] = _rgb(148, 162, 168)
        rgb[rail : rail + 1, a:b] = _rgb(210, 212, 210)
        rgb[h - max(1, int(0.2 * px_per_m)) :, a:b] = _rgb(188, 184, 176)
        c = int(x + 5.0 * px_per_m)
        d = int(c + 1.9 * px_per_m)
        y0, y1 = h - int(2.45 * px_per_m), h - int(0.75 * px_per_m)
        rgb[y0:y1, c:d] = frame
        rgb[y0 + 1 : y1 - 1, c + 1 : d - 1] = glass * (0.9 + 0.2 * rng.random())
        rgb[y0:y1, (c + d) // 2] = frame
    return rgb


_SIDING = {
    "siding_white": _rgb(230, 229, 222),
    "siding_cream": _rgb(216, 204, 174),
    "siding_grey": _rgb(158, 160, 157),
    "siding_blue": _rgb(126, 140, 152),
    "siding_tan": _rgb(182, 164, 136),
    "siding_brown": _rgb(104, 84, 66),
}
_BRICK = {
    "brick_red": _rgb(134, 82, 68),
    "brick_brown": _rgb(114, 82, 64),
    "brick_buff": _rgb(190, 164, 122),
    "brick_tan": _rgb(178, 154, 122),
    "brick_taupe": _rgb(146, 126, 108),
    "brick_umber": _rgb(116, 99, 85),
    "brick_orange": _rgb(158, 96, 68),
    "brick_charcoal": _rgb(92, 84, 82),
    "brick_grey": _rgb(172, 161, 144),
    "brick_pale_red": _rgb(160, 110, 94),
}
# Light bricks are laid with grey mortar, darker than the brick; blends vary more per brick.
_BRICK_MORTAR = {"brick_grey": _rgb(150, 148, 142), "brick_buff": _rgb(168, 160, 146),
                 "brick_tan": _rgb(164, 152, 134), "brick_taupe": _rgb(158, 148, 136),
                 "brick_umber": _rgb(132, 122, 110)}  # fmt: skip
_BRICK_SPREAD = {"brick_grey": 0.06, "brick_pale_red": 0.09}
_SHINGLE = {
    "shingle_charcoal": _rgb(62, 62, 64),
    "shingle_grey": _rgb(108, 108, 106),
    "shingle_brown": _rgb(98, 80, 64),
    "shingle_black": _rgb(40, 40, 42),
}
_FLAT = {
    "flat_membrane": _rgb(150, 148, 142), "flat_white": _rgb(214, 214, 208),
    "flat_dark": _rgb(82, 80, 80), "flat_gravel": _rgb(128, 121, 112),
}  # fmt: skip
_RENDER = {  # wall, window trim
    "render_white": (_rgb(226, 224, 216), _rgb(70, 72, 76)),
    "render_grey": (_rgb(150, 151, 150), _rgb(232, 230, 224)),
    "render_charcoal": (_rgb(74, 75, 80), _rgb(206, 204, 198)),
}  # fmt: skip
_EIFS = {"eifs_grey": _rgb(154, 154, 152), "eifs_charcoal": _rgb(80, 81, 85)}
_APARTMENT = {"apartment_red": _rgb(134, 80, 66), "apartment_buff": _rgb(186, 162, 126)}
_METAL = {
    "metal_grey": _rgb(160, 164, 166),
    "metal_green": _rgb(62, 92, 66),
    "metal_red": _rgb(128, 42, 36),
    "metal_charcoal": _rgb(66, 68, 70),
    "metal_blue": _rgb(64, 84, 112),
}


def _paint_band(s: BuildingStyle, shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
    h, w = shape
    px_per_m = h / STOREY_M
    n = s.name
    if n in _SIDING:
        return _siding(shape, rng, _SIDING[n], px_per_m)
    if n == "board_white":
        return _board_batten(shape, rng, _rgb(232, 232, 228), px_per_m)
    if n in _BRICK:
        return _brick(
            shape,
            rng,
            _BRICK[n],
            px_per_m,
            spread=_BRICK_SPREAD.get(n, 0.07),
            joint_rgb=_BRICK_MORTAR.get(n),
        )
    if n == "stone":
        return _stone(shape, rng, px_per_m)
    if n == "stucco":
        return _stucco(shape, rng, _rgb(206, 194, 170), px_per_m)
    if n == "barn_red":
        return _boards(shape, rng, _rgb(128, 46, 36), px_per_m, windows=True)
    if n == "barn_grey":
        return _boards(shape, rng, _rgb(128, 124, 116), px_per_m, windows=True)
    if n == "shed_wood":
        return _boards(shape, rng, _rgb(120, 96, 72), px_per_m, windows=False)
    if n == "steel_white":
        return _steel_wall(shape, rng, _rgb(226, 226, 222), px_per_m)
    if n == "commercial":
        return _commercial(shape, rng, px_per_m)
    if n in _SHINGLE:
        return _shingles(shape, rng, _SHINGLE[n])
    if n in _METAL:
        return _metal(shape, rng, _METAL[n], px_per_m)
    if n in _FLAT:
        return _membrane(shape, rng, _FLAT[n], 0.06 if n == "flat_gravel" else 0.02)
    if n in _RENDER:
        return _render(shape, rng, _RENDER[n][0], px_per_m, _RENDER[n][1])
    if n in _EIFS:
        return _eifs(shape, rng, _EIFS[n], px_per_m)
    if n in _APARTMENT:
        base = _brick(shape, rng, _APARTMENT[n], px_per_m, windows=False)
        return _apartment(shape, rng, base, px_per_m)
    if n == "doors":
        return _doors(shape, rng, px_per_m)
    if n == "storefront":
        return _storefront(shape, rng, px_per_m)
    if n == "eifs_light":
        return _eifs(shape, rng, _rgb(222, 214, 196), px_per_m)
    if n == "eifs_tan":
        return _eifs(shape, rng, _rgb(196, 176, 146), px_per_m)
    if n == "metal_panel":
        return _metal_panel(shape, rng, _rgb(186, 190, 192), px_per_m)
    if n == "metal_panel_blue":
        return _metal_panel(shape, rng, _rgb(104, 124, 146), px_per_m)
    if n == "precast":
        return _precast(shape, rng, px_per_m)
    if n == "loading_docks":
        return _loading_docks(shape, rng, px_per_m)
    if n == "institutional_buff":
        return _institutional(shape, rng, _rgb(196, 168, 124), px_per_m)
    if n == "institutional_red":
        return _institutional(shape, rng, _rgb(140, 70, 54), px_per_m)
    if n == "curtain_wall":
        return _curtain_wall(shape, rng, px_per_m)
    if n == "stone_tan":
        return _stone(shape, rng, px_per_m, warm_stone=True)
    if n == "precast_ribbon":
        return _precast_ribbon(shape, rng, px_per_m)
    if n == "panel_glass":
        return _panel_glass(shape, rng, px_per_m)
    if n == "parking_deck":
        return _parking_deck(shape, rng, px_per_m)
    if n == "house_windows":
        return _house_windows(shape, rng)
    if n == "ribbon_brown":
        return _ribbon_brick(shape, rng, _rgb(104, 78, 64), px_per_m, panels=0.12)
    if n == "ribbon_buff":
        return _ribbon_brick(shape, rng, _rgb(214, 202, 178), px_per_m, panels=0.45)
    if n == "apartment_light":
        base = _precast_base(shape, rng, _rgb(204, 198, 186), px_per_m)
        return _apartment(shape, rng, base, px_per_m)
    if n == "apartment_brick":
        base = _brick(shape, rng, _rgb(150, 116, 94), px_per_m, windows=False)
        return _apartment(shape, rng, base, px_per_m)
    raise ValueError(f"no painter for style {n!r}")


def building_atlas(size: int = ATLAS_SIZE, seed: int = ATLAS_SEED) -> Image.Image:
    """The RGB atlas, `size` wide and `atlas_height(size)` tall: `BAND_COUNT` horizontal
    bands, one per style (module docstring); the unused ones are mid grey."""
    if size < 64 or size & (size - 1):
        raise ValueError(f"atlas size must be a power of two >= 64, got {size}")
    band_h = size // 16
    out = np.full((atlas_height(size), size, 3), 128.0)
    for s in STYLES:
        rng = np.random.default_rng([seed, s.band])
        out[s.band * band_h : (s.band + 1) * band_h] = _paint_band(s, (band_h, size), rng)
    arr = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def building_atlas_texture(
    name: str = "dm_buildings.dds", size: int = ATLAS_SIZE, seed: int = ATLAS_SEED
) -> Texture:
    """The atlas as a KN5 texture: BC1 DDS with mips for "*.dds" names, PNG for "*.png"."""
    return kn5_texture(name, building_atlas(size, seed), "BC1")
