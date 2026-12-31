"""The signs of plazas (`geometry.plazas`), one atlas per track: fixed faces in the top band
(stop, accessible parking and its pavement symbol, drive-through arrow, menu board, clearance
bar), below them a cell per text (`text_cells`): plaza and shop names in plain lettering and a
gas station's price numbers. All our own drawing, no logos or company colours; the accessible
symbol is the public one on the signs of every lot in Ontario.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Sequence

from PIL import Image, ImageDraw

from driftmaps.ac.model import Texture
from driftmaps.ac.textures import _draw_text_fit, encode_dds, encode_png

__all__ = ["FACES", "PLAZA_ATLAS", "plaza_atlas", "plaza_texture", "text_cells"]

PLAZA_ATLAS = "dm_plaza"
WIDTH = 1024
BAND_PX = 256  # the fixed faces
CELL_PX = 64  # a text cell's height
MAX_TEXT = 40
MAX_HEIGHT = 4096
# name -> (x, y, w, h) px in the top band
FACES: dict[str, tuple[int, int, int, int]] = {
    "stop": (0, 0, 128, 128),
    "accessible": (128, 0, 128, 192),
    "accessible_paint": (256, 0, 128, 128),
    "menu": (384, 0, 256, 192),
    "drive_through": (640, 0, 256, 64),
    "clearance": (640, 64, 384, 32),
    "exit_only": (640, 96, 128, 64),
    "grey": (0, 192, 32, 32),
    "dark": (32, 192, 32, 32),
    "white": (64, 192, 32, 32),
    "yellow": (96, 192, 32, 32),
}
_RED, _WHITE, _BLUE = (178, 28, 34), (244, 244, 240), (24, 74, 150)
_FLAT = {"grey": (150, 152, 150), "dark": (48, 50, 54), "white": _WHITE, "yellow": (226, 178, 24)}
# (panel, letters) of the shop panels of a pylon: mostly white, as a landlord's pylon is
_PANELS = (
    ((244, 244, 240), (34, 36, 40)), ((244, 244, 240), (150, 30, 32)),
    ((244, 244, 240), (26, 60, 120)), ((244, 244, 240), (26, 92, 62)),
    ((30, 34, 40), (246, 246, 242)),
)  # fmt: skip


def _clean(text: str) -> str:
    return " ".join(str(text).split())[:MAX_TEXT]


def text_cells(texts: Sequence[str]) -> tuple[dict[str, tuple[int, int, int, int]], int]:
    """({text: (x, y, w, h) px}, atlas height): 4:1 cells, four in a row. "=" before a text
    makes it a title (white on dark), "#" a price (light numbers on black). Texts that no
    longer fit are left out."""
    cells: dict[str, tuple[int, int, int, int]] = {}
    w = 4 * CELL_PX
    for k, t in enumerate(dict.fromkeys(c for c in map(_clean, texts) if c)):
        x, y = (k % (WIDTH // w)) * w, BAND_PX + (k // (WIDTH // w)) * CELL_PX
        if y + CELL_PX > MAX_HEIGHT:
            break
        cells[t] = (x, y, w, CELL_PX)
    used = max((y + h for _, y, _, h in cells.values()), default=BAND_PX)
    height = BAND_PX
    while height < used:
        height *= 2
    return cells, height


def _wheelchair(d: ImageDraw.ImageDraw, x: float, y: float, s: float, ink) -> None:
    """The accessible symbol, `s` px high, its top left corner at (x, y)."""

    def p(u: float, v: float) -> tuple[float, float]:
        return x + u * s, y + v * s

    r = 0.075 * s
    cx, cy = p(0.36, 0.09)
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=ink)
    wide = max(2, round(0.09 * s))
    d.line([p(0.37, 0.2), p(0.40, 0.55), p(0.66, 0.55), p(0.78, 0.86), p(0.88, 0.82)],
           fill=ink, width=wide, joint="curve")  # fmt: skip
    d.line([p(0.38, 0.35), p(0.62, 0.35)], fill=ink, width=max(2, round(0.07 * s)))
    cx, cy = p(0.42, 0.68)
    r = 0.27 * s
    d.arc((cx - r, cy - r, cx + r, cy + r), 25, 245, fill=ink, width=max(2, round(0.075 * s)))


def _faces(img: Image.Image) -> None:
    d = ImageDraw.Draw(img)
    for name, colour in _FLAT.items():
        x, y, w, h = FACES[name]
        d.rectangle((x, y, x + w - 1, y + h - 1), fill=colour)
    x, y, w, h = FACES["stop"]
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=_RED)
    _draw_text_fit(img, "STOP", (x + 12, y + 36, x + w - 12, y + h - 36), _WHITE)
    x, y, w, h = FACES["accessible"]  # Ontario's permit parking sign, in our own drawing
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=_WHITE)
    d.rectangle((x + 3, y + 3, x + w - 4, y + h - 4), outline=_BLUE, width=3)
    d.rectangle((x + 24, y + 12, x + w - 24, y + 92), fill=_BLUE)
    _wheelchair(d, x + 32, y + 16, 72, _WHITE)
    for k, t in enumerate(("PERMIT", "PARKING", "ONLY")):
        _draw_text_fit(img, t, (x + 14, y + 100 + 28 * k, x + w - 14, y + 122 + 28 * k), _BLUE)
    x, y, w, h = FACES["accessible_paint"]
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=(38, 88, 160))
    _wheelchair(d, x + 14, y + 12, 104, (232, 232, 228))
    x, y, w, h = FACES["menu"]  # three lit panels of made-up lines: no words, no prices
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=(34, 34, 36))
    for k in range(3):
        px = x + 6 + k * 83
        d.rectangle((px, y + 8, px + 77, y + h - 9), fill=(236, 232, 220))
        d.rectangle((px + 6, y + 14, px + 71, y + 56), fill=((176, 92, 48), (120, 74, 44),
                                                              (190, 140, 60))[k])  # fmt: skip
        for j in range(9):
            yy = y + 66 + j * 13
            d.rectangle((px + 6, yy, px + 40 + (j * 7 + k * 5) % 14, yy + 4), fill=(70, 70, 72))
            d.rectangle((px + 62, yy, px + 71, yy + 4), fill=(120, 60, 40))
    x, y, w, h = FACES["drive_through"]
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=(40, 42, 46))
    _draw_text_fit(img, "DRIVE-THRU", (x + 10, y + 14, x + w - 66, y + h - 14), _WHITE)
    ax, ay = x + w - 58, y + h // 2
    d.rectangle((ax, ay - 5, ax + 26, ay + 5), fill=_WHITE)
    d.polygon([(ax + 24, ay - 16), (ax + 48, ay), (ax + 24, ay + 16)], fill=_WHITE)
    x, y, w, h = FACES["clearance"]
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=(236, 196, 40))
    _draw_text_fit(img, "CLEARANCE 2.7 m", (x + 40, y + 4, x + w - 40, y + h - 4), (24, 24, 26))
    x, y, w, h = FACES["exit_only"]
    d.rectangle((x, y, x + w - 1, y + h - 1), fill=_WHITE)
    _draw_text_fit(img, "EXIT ONLY", (x + 8, y + 12, x + w - 8, y + h - 12), (24, 24, 26))


def plaza_atlas(texts: Sequence[str]) -> Image.Image:
    cells, height = text_cells(texts)
    img = Image.new("RGB", (WIDTH, height), (150, 152, 150))
    _faces(img)
    d = ImageDraw.Draw(img)
    for t, (x, y, w, h) in cells.items():
        if t.startswith("="):
            panel, ink, t = (44, 52, 62), (250, 250, 246), t[1:]
        elif t.startswith("#"):
            panel, ink, t = (18, 18, 20), (250, 214, 96), t[1:]
        else:
            key = hashlib.blake2b(t.encode(), digest_size=4).digest()
            panel, ink = _PANELS[int.from_bytes(key, "little") % len(_PANELS)]
        d.rectangle((x, y, x + w - 1, y + h - 1), fill=panel)
        _draw_text_fit(img, t, (x + 12, y + 10, x + w - 12, y + h - 10), ink)
    return img


@functools.cache
def _texture(name: str, texts: tuple[str, ...]) -> Texture:
    img = plaza_atlas(texts)
    if name.lower().endswith(".png"):
        return Texture(name=name, data=encode_png(img))
    return Texture(name=name, data=encode_dds(img, "BC1", True))


def plaza_texture(texts: Sequence[str], name: str = PLAZA_ATLAS + ".dds") -> Texture:
    """The atlas as a KN5 `Texture`: BC1 DDS with mips ("*.dds") or PNG ("*.png")."""
    return _texture(name, tuple(texts))
