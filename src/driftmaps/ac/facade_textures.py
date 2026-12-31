"""Shop fronts and wall details, drawn large: 1.3 cm a pixel, for walls seen from the curb.

One atlas (`FACADE_ATLAS`, 2048 x 2048) with cells instead of repeating bands
(`ac.building_textures` holds those):

- `FRONTS`: shop fronts of one unit, `FRONT_M` wide and `FRONT_H_M` high: frames and glazing in
  aluminium or painted wood, bulkheads, transoms, doors flush or set back, something on display
  behind the glass. The `heritage` ones belong to main streets, the others to plazas as well.
- `AWNINGS`: awning cloths, plain and striped, the slope and its valance.
- `DETAILS`: what the sides and backs of such buildings carry: steel doors, louvres, meters, a
  lamp, roller doors, upstairs windows, plain colours for downspouts, cornices and trim.

All of it is drawn here from seeded random choices; no lettering, no brands.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from driftmaps.ac.model import Texture
from driftmaps.ac.textures import encode_dds, encode_png

__all__ = [
    "AWNINGS",
    "DETAILS",
    "FACADE_ATLAS",
    "FRONTS",
    "FRONT_H_M",
    "FRONT_M",
    "Front",
    "cell_uv",
    "facade_atlas",
    "facade_texture",
]

FACADE_ATLAS = "dm_facades.dds"
SIZE = 2048
FRONT_M, FRONT_H_M = 6.6, 3.3
_CW, _CH = 512, 256  # a front's cell
SEED = 20261230

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class Front:
    """One shop front: `frame` and `panel` (bulkhead, fascia) colours, how the glass is divided,
    where the door is (share of the width) and whether it is set back."""

    name: str
    frame: RGB
    panel: RGB
    heritage: bool
    lights: int  # panes on each side of the door, or in all
    door: float
    recessed: bool = False
    transom: bool = True
    grid: bool = False  # small panes in the transom
    kick_m: float = 0.45
    double: bool = False


FRONTS: dict[str, Front] = {f.name: f for f in (
    Front("black_alu", (38, 38, 40), (58, 58, 60), False, 4, 0.72, kick_m=0.2),
    Front("clear_alu", (172, 175, 178), (196, 194, 186), False, 4, 0.30, kick_m=0.35),
    Front("green_wood", (34, 62, 50), (38, 70, 56), True, 2, 0.50, True, grid=True),
    Front("burgundy_wood", (92, 30, 34), (102, 36, 40), True, 2, 0.78, True),
    Front("navy_wood", (30, 42, 66), (34, 48, 76), True, 2, 0.50, True),
    Front("black_wood", (30, 30, 32), (36, 36, 38), True, 3, 0.24, True, grid=True),
    Front("white_wood", (226, 224, 216), (232, 230, 222), True, 2, 0.50, True, grid=True),
    Front("cream_wood", (206, 194, 166), (216, 206, 180), True, 3, 0.80),
    Front("grey_wood", (108, 114, 118), (122, 128, 132), True, 2, 0.24, True),
    Front("bronze_alu", (74, 60, 48), (94, 80, 66), False, 4, 0.55, kick_m=0.5),
    Front("charcoal_panel", (52, 54, 58), (70, 72, 78), False, 3, 0.20, transom=False, kick_m=0.12),
    Front("cedar", (44, 42, 40), (118, 86, 60), True, 3, 0.78, transom=False, kick_m=0.6),
    Front("double_alu", (58, 58, 60), (150, 148, 142), False, 5, 0.50, kick_m=0.3, double=True),
    Front("white_alu", (222, 222, 218), (206, 204, 198), False, 3, 0.68, kick_m=0.6),
    Front("teal_wood", (44, 84, 90), (50, 94, 100), True, 2, 0.50, True),
    Front("stone_base", (46, 46, 48), (146, 138, 126), False, 3, 0.34, kick_m=0.75),
)}  # fmt: skip
_NAMES = tuple(FRONTS)

# name -> (x, y, w, h) px of the atlas' lower half.
AWNINGS: dict[str, tuple[int, int, int, int]] = {
    n: (256 * (i % 8), 1024 + 128 * (i // 8), 256, 128)
    for i, n in enumerate(("black", "navy", "forest", "burgundy", "cream", "grey", "stripe_green",
                           "stripe_navy"))  # fmt: skip
}
_CLOTH: dict[str, tuple[RGB, RGB | None]] = {
    "black": ((36, 36, 38), None), "navy": ((34, 46, 76), None), "forest": ((32, 66, 50), None),
    "burgundy": ((104, 32, 38), None), "cream": ((206, 196, 172), None),
    "grey": ((104, 108, 112), None), "stripe_green": ((44, 88, 66), (222, 218, 206)),
    "stripe_navy": ((40, 54, 88), (222, 218, 206)),
}  # fmt: skip
# name -> (x, y, w, h) px, (width, height) m
DETAILS: dict[str, tuple[tuple[int, int, int, int], tuple[float, float]]] = {
    "door_grey": ((0, 1160, 100, 210), (1.0, 2.1)),
    "door_brown": ((108, 1160, 100, 210), (1.0, 2.1)),
    "door_white": ((216, 1160, 100, 210), (1.0, 2.1)),
    "roller": ((324, 1160, 280, 280), (2.8, 2.8)),
    "louvre": ((612, 1160, 100, 70), (1.0, 0.7)),
    "meters": ((720, 1160, 140, 110), (1.4, 1.1)),
    "lamp": ((868, 1160, 40, 30), (0.4, 0.3)),
    "ac": ((916, 1160, 90, 70), (0.9, 0.7)),
    "sash": ((0, 1460, 160, 260), (1.0, 1.65)),
    "sash_dark": ((168, 1460, 160, 260), (1.0, 1.65)),
    "arched": ((336, 1460, 160, 290), (1.0, 1.8)),
    "wide": ((504, 1460, 300, 230), (2.1, 1.6)),
    "wide_dark": ((812, 1460, 300, 230), (2.1, 1.6)),
}  # fmt: skip
TRIM: dict[str, RGB] = {
    "white": (228, 226, 218), "cream": (206, 196, 172), "stone": (176, 168, 152),
    "brown": (84, 68, 56), "black": (42, 42, 44), "grey": (128, 130, 132), "green": (92, 128, 112),
    "alu": (188, 190, 190),
}  # fmt: skip
for _i, _n in enumerate(TRIM):
    DETAILS[f"trim_{_n}"] = ((1200 + 40 * _i, 1160, 32, 32), (1.0, 1.0))


def cell_uv(name: str) -> tuple[float, float, float, float]:
    """(u0, u1, v_top, v_bottom) of a front, `awning_<name>` or detail, half a pixel inside."""
    if name in FRONTS:
        k = _NAMES.index(name)
        x, y, w, h = _CW * (k % 4), _CH * (k // 4), _CW, _CH
    elif name.startswith("awning_"):
        x, y, w, h = AWNINGS[name[7:]]
    else:
        x, y, w, h = DETAILS[name][0]
    inset = 8 if name.startswith("trim_") else 1
    return (x + inset) / SIZE, (x + w - inset) / SIZE, (y + inset) / SIZE, (y + h - inset) / SIZE


def _mix(a: RGB, k: float) -> RGB:
    """`a` lighter (k > 1) or darker (k < 1)."""
    return tuple(int(min(255, max(0, c * k))) for c in a)  # type: ignore[return-value]


def _glass(size: tuple[int, int], rng: np.random.Generator, warm: float) -> Image.Image:
    """Shop glass by day: dark, the street's bright reflection above, goods and lamps inside."""
    w, h = size
    y = np.linspace(0.0, 1.0, h)[:, None, None]
    base = np.array([44.0, 52.0, 58.0]) * (1.45 - 0.75 * y)
    img = np.broadcast_to(base, (h, w, 3)).copy()
    img += np.array([70.0, 54.0, 32.0]) * warm * np.exp(-(((y - 0.35) / 0.35) ** 2))
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(max(2, w // 34)):  # goods on shelves and stands
        gw, gh = int(rng.uniform(6, 22)), int(rng.uniform(10, 0.45 * h))
        x = int(rng.uniform(0, max(1, w - gw)))
        c = 0.4 * rng.uniform(40, 160, 3) + 0.6 * rng.uniform(50, 140) * np.array([1.05, 1, 0.92])
        d.rectangle((x, h - gh, x + gw, h), fill=tuple(int(v) for v in c))
    for _ in range(max(1, w // 60)):
        x, r = int(rng.uniform(4, w)), 3
        d.ellipse((x - r, int(0.16 * h) - r, x + r, int(0.16 * h) + r), fill=(238, 214, 160))
    im = im.filter(ImageFilter.GaussianBlur(2.2))
    over = Image.new("L", (w, h), 0)  # the sky and the houses across the street
    od = ImageDraw.Draw(over)
    x = -40
    while x < w:
        step = int(rng.uniform(30, 90))
        od.rectangle((x, 0, x + step, int(h * rng.uniform(0.12, 0.42))), fill=46)
        x += step
    over = over.filter(ImageFilter.GaussianBlur(5.0))
    im.paste(Image.new("RGB", (w, h), (168, 186, 200)), (0, 0), over)
    return im


def _front(f: Front, rng: np.random.Generator) -> Image.Image:
    im = Image.new("RGB", (_CW, _CH), f.panel)
    d = ImageDraw.Draw(im)
    px = _CH / FRONT_H_M

    def y(m: float) -> int:  # metres above the sidewalk -> row
        return int(round(_CH - m * px))

    def x(m: float) -> int:
        return int(round(m * px))

    pier = 0.32 if f.heritage else 0.22
    x0, x1 = x(pier), _CW - x(pier)
    top, kick = 2.62, f.kick_m
    light, dark = _mix(f.panel, 1.18), _mix(f.panel, 0.72)
    # Fascia with a cornice line, bulkhead, piers.
    d.rectangle((0, 0, _CW, y(3.2)), fill=dark)
    d.line((0, y(3.2) + 1, _CW, y(3.2) + 1), fill=light, width=2)
    d.rectangle((0, y(top) - 5, _CW, y(top) - 2), fill=light)
    d.rectangle((0, y(top) - 2, _CW, y(top)), fill=dark)
    if f.heritage:
        for a, b in ((4, x0 - 5), (x1 + 5, _CW - 4)):
            d.rectangle((a, y(top) + 6, b, y(0.55)), outline=dark, width=2)
            d.rectangle((a - 2, y(0.45), b + 2, _CH), fill=_mix(f.panel, 0.9))
    if f.name == "cedar":
        for k in range(0, _CH, 7):
            d.line((0, k, _CW, k), fill=_mix(f.panel, 0.72))
    if f.name in ("stone_base", "bronze_alu"):  # stone or tile below the glass
        for r in range(int(kick * px) // 14 + 1):
            for c in range(-1, _CW // 40 + 1):
                k = rng.uniform(0.86, 1.1)
                xx = c * 40 + 20 * (r % 2)
                d.rectangle((xx, y(kick) + r * 14, xx + 38, y(kick) + r * 14 + 12),
                            fill=_mix(f.panel, k))  # fmt: skip
    # The door and the glass on both sides of it.
    dw = x(1.7 if f.double else 0.98)
    dc = int(x0 + f.door * (x1 - x0))
    da = min(max(dc - dw // 2, x0 + 6), x1 - 6 - dw)
    db = da + dw
    out = x(0.45) if f.recessed else 0
    t = 5 if f.heritage else 4
    warm = float(rng.uniform(0.35, 1.0))
    bays = [(x0, da - out - 2), (db + out + 2, x1)]
    wide = sum(max(0, b - a) for a, b in bays)
    tr = 2.12 if f.transom else top - 0.06
    for a, b in bays:
        if b - a < 24:
            continue
        d.rectangle((a, y(top - 0.04), b, y(kick)), fill=f.frame)
        n = max(1, round(f.lights * (b - a) / wide))
        step = (b - a) / n
        for k in range(n):
            p, q = int(a + k * step) + t, int(a + (k + 1) * step) - (t if k == n - 1 else 1)
            im.paste(_glass((q - p, y(kick) - t - y(tr) - t), rng, warm), (p, y(tr) + t))
            if f.transom:
                im.paste(_glass((q - p, y(tr) - y(top - 0.04) - t), rng, 0.5 * warm),
                         (p, y(top - 0.04) + t))  # fmt: skip
        if f.transom and f.grid:
            for g in range(int(a) + t, int(b), 15):
                d.line((g, y(top - 0.04), g, y(tr)), fill=f.frame, width=2)
        if f.heritage and kick > 0.3:  # panels in the bulkhead
            m = max(1, round((b - a) / 70))
            for k in range(m):
                p, q = a + k * (b - a) / m + 6, a + (k + 1) * (b - a) / m - 6
                d.rectangle((p, y(kick - 0.1), q, y(0.08)), outline=dark, width=2)
                d.line((p, y(0.08), q, y(0.08)), fill=light, width=2)
        d.rectangle((a - 2, y(kick), b + 2, y(kick - 0.05)), fill=light)
    if f.recessed:  # the side windows running in, in the shade
        for a, b, c in ((da - out, da, 1), (db, db + out, -1)):
            im.paste(_glass((b - a, y(kick) - y(top - 0.04)), rng, 0.3 * warm).point(
                lambda v: int(v * 0.6)), (a, y(top - 0.04)))  # fmt: skip
            d.rectangle((a, y(kick), b, _CH), fill=_mix(f.panel, 0.55))
            edge = a if c > 0 else b
            d.line((edge, y(top - 0.04), edge, _CH), fill=f.frame, width=4)
        d.rectangle((da, y(top - 0.04), db, y(2.2)), fill=_mix(f.frame, 0.45))
        d.polygon([(da - out, _CH), (db + out, _CH), (db, y(0.1)), (da, y(0.1))],
                  fill=(92, 88, 82))  # fmt: skip
    leaves = 2 if f.double else 1
    door_top, sill = (2.15, 0.1) if f.recessed else (2.12, 0.02)
    if not f.recessed:
        im.paste(_glass((dw, max(4, y(door_top) - y(top - 0.04))), rng, 0.5), (da, y(top - 0.04)))
        d.rectangle((da, y(top - 0.04), db, y(door_top)), outline=f.frame, width=t)
    for k in range(leaves):
        p, q = da + k * dw // leaves, da + (k + 1) * dw // leaves
        colour = f.frame if not f.recessed else _mix(f.frame, 0.85)
        d.rectangle((p, y(door_top), q, y(sill)), fill=colour)
        low = 0.75 if f.heritage else 0.22
        g = 10 if f.heritage else 7
        glass = _glass((q - p - 2 * g, y(low) - y(door_top) - g), rng, 0.7 * warm)
        im.paste(glass, (p + g, y(door_top) + g))
        hx = q - g - 3 if (k == 0 and leaves == 1) or k == 0 else p + g
        d.rectangle((hx, y(1.25), hx + 3, y(0.95)), fill=(200, 196, 184))
    for _ in range(int(rng.integers(0, 3))):  # a poster or opening hours in a window
        a, b = bays[int(rng.integers(0, 2))]
        if b - a > 60:
            p = int(rng.uniform(a + 8, b - 34))
            d.rectangle((p, y(1.5), p + 20, y(1.12)), fill=tuple(
                int(v) for v in rng.uniform(205, 238, 3)))  # fmt: skip
    # Grime along the sidewalk.
    grime = Image.new("L", (_CW, _CH), 0)
    ImageDraw.Draw(grime).rectangle((0, _CH - 12, _CW, _CH), fill=70)
    im.paste(Image.new("RGB", (_CW, _CH), (52, 48, 44)), (0, 0),
             grime.filter(ImageFilter.GaussianBlur(5)))  # fmt: skip
    return im


def _awning(cloth: tuple[RGB, RGB | None], size: tuple[int, int]) -> Image.Image:
    w, h = size
    a, b = cloth
    im = Image.new("RGB", size, a)
    d = ImageDraw.Draw(im)
    if b is not None:
        n = 12
        for k in range(1, n, 2):
            d.rectangle((k * w // n, 0, (k + 1) * w // n - 1, h), fill=b)
    fold = int(0.72 * h)  # the slope above, the valance below
    shade = np.ones((h, w))
    shade[:fold] = np.linspace(1.12, 0.94, fold)[:, None]
    shade[fold:] = 0.82
    shade[fold : fold + 2] = 0.6
    shade[h - 4 :] *= 0.85
    for k in range(0, w, 64):
        shade[:fold, k : k + 2] *= 0.9
    arr = np.asarray(im, np.float64) * shade[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _steel_door(size: tuple[int, int], c: RGB) -> Image.Image:
    w, h = size
    im = Image.new("RGB", size, _mix(c, 0.7))
    d = ImageDraw.Draw(im)
    d.rectangle((7, 7, w - 8, h), fill=c)
    d.rectangle((7, 7, w - 8, h), outline=_mix(c, 0.55))
    d.rectangle((w - 24, int(0.52 * h), w - 14, int(0.55 * h)), fill=(196, 196, 190))
    d.rectangle((7, h - 26, w - 8, h), fill=_mix(c, 0.85))  # kick plate
    d.rectangle((w // 2 - 9, 30, w // 2 + 9, 42), fill=_mix(c, 1.25))  # a number plate
    return im


def _window(size: tuple[int, int], frame: RGB, lights: int, rng, bar: bool) -> Image.Image:
    w, h = size
    im = Image.new("RGB", size, (190, 184, 170))  # the stone head and sill
    d = ImageDraw.Draw(im)
    top, bot = 16, h - 14
    d.rectangle((6, top, w - 7, bot), fill=frame)
    step = (w - 12) / lights
    for k in range(lights):
        a, b = int(6 + k * step) + 7, int(6 + (k + 1) * step) - 7
        rows = [(top + 7, (top + bot) // 2 - 3), ((top + bot) // 2 + 3, bot - 7)] if bar else [
            (top + 7, bot - 7)]  # fmt: skip
        blind = rng.random() < 0.5
        for j, (p, q) in enumerate(rows):
            gy = np.linspace(1.5, 0.8, q - p)[:, None, None]
            g = np.broadcast_to(np.array([50.0, 60.0, 72.0]) * gy, (q - p, b - a, 3)).copy()
            if blind and j == 0:
                g = 0.45 * g + 0.55 * np.array([206.0, 200.0, 184.0])
            im.paste(Image.fromarray(np.clip(g, 0, 255).astype(np.uint8)), (a, p))
    d.line((0, bot + 1, w, bot + 1), fill=(120, 114, 102), width=2)
    return im


def facade_atlas(seed: int = SEED) -> Image.Image:
    """The atlas (RGB, `SIZE` square)."""
    img = Image.new("RGB", (SIZE, SIZE), (120, 118, 114))
    for k, f in enumerate(FRONTS.values()):
        rng = np.random.default_rng([seed, k])
        img.paste(_front(f, rng), (_CW * (k % 4), _CH * (k // 4)))
    for n, (x, y, w, h) in AWNINGS.items():
        img.paste(_awning(_CLOTH[n], (w, h)), (x, y))
    rng = np.random.default_rng([seed, 99])
    d = ImageDraw.Draw(img)
    for n, ((x, y, w, h), _) in DETAILS.items():
        if n.startswith("trim_"):
            d.rectangle((x - 4, y - 4, x + w + 3, y + h + 3), fill=TRIM[n[5:]])
        elif n.startswith("door_"):
            c = {"door_grey": (128, 131, 133), "door_brown": (92, 72, 58),
                 "door_white": (212, 211, 204)}[n]  # fmt: skip
            img.paste(_steel_door((w, h), c), (x, y))
        elif n == "roller":
            d.rectangle((x, y, x + w, y + h), fill=(86, 88, 90))
            for r in range(10, h, 11):
                d.rectangle((x + 10, y + r, x + w - 10, y + r + 9), fill=(196, 198, 196))
                d.line((x + 10, y + r + 9, x + w - 10, y + r + 9), fill=(140, 142, 142))
        elif n in ("louvre", "ac"):
            d.rectangle((x, y, x + w, y + h), fill=(150, 152, 152))
            for r in range(8, h - 6, 8):
                d.rectangle((x + 7, y + r, x + w - 7, y + r + 4), fill=(74, 76, 78))
        elif n == "meters":
            d.rectangle((x, y, x + w, y + h), fill=(150, 146, 138))
            for k in range(3):
                a = x + 8 + 44 * k
                d.rectangle((a, y + 26, a + 34, y + 96), fill=(170, 173, 174), outline=(96, 98, 98))
                d.ellipse((a + 5, y + 34, a + 29, y + 58), fill=(58, 62, 66),
                          outline=(210, 212, 212))  # fmt: skip
                d.rectangle((a + 14, y, a + 20, y + 26), fill=(126, 128, 128))
        elif n == "lamp":
            d.rectangle((x, y, x + w, y + h), fill=(64, 64, 64))
            d.rectangle((x + 5, y + 10, x + w - 5, y + h - 4), fill=(236, 226, 196))
        else:
            frame = (52, 50, 50) if n.endswith("dark") or n == "arched" else (226, 224, 216)
            img.paste(_window((w, h), frame, 2 if n.startswith("wide") else 1, rng,
                              not n.startswith("wide")), (x, y))  # fmt: skip
    return img


def facade_texture(name: str = FACADE_ATLAS) -> Texture:
    """The atlas as a KN5 texture: BC1 with mips, painted once per computer (`ac.saved`)."""
    if name.lower().endswith(".png"):
        return Texture(name=name, data=encode_png(facade_atlas()))
    from driftmaps.ac.saved import saved

    data = saved("facades", lambda: encode_dds(facade_atlas(), "BC1", True))
    return Texture(name=name, data=data)
