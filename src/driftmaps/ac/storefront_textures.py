"""The sign bands of stores: every shop's name from the map data, in plain lettering.

One atlas per track (`sign_atlas`): a cell per name, 64 px high, 8:1 (512 px) or, for short
names, 4:1. The lettering is Pillow's own font on a plain panel whose colours come from a
hash of the name: our own drawing, never a logo or a company's colours.
"""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Sequence

from PIL import Image, ImageDraw

from driftmaps.ac.model import Texture
from driftmaps.ac.textures import _draw_text_fit, encode_dds, encode_png

__all__ = ["CELL_PX", "SIGN_ATLAS", "sign_atlas", "sign_cells", "sign_texture"]

SIGN_ATLAS = "dm_storesigns.dds"
CELL_PX = 64  # a cell's height
SHORT_CHARS = 9  # names up to this long get a 4:1 cell, longer ones 8:1
MAX_NAME = 40
# (panel, letters): light panels with dark letters and dark panels with white ones.
_PANELS = (
    ((244, 244, 240), (34, 36, 40)), ((244, 244, 240), (150, 30, 32)),
    ((244, 244, 240), (26, 60, 120)), ((30, 34, 40), (246, 246, 242)),
    ((140, 30, 32), (250, 250, 246)), ((24, 58, 112), (250, 250, 246)),
    ((26, 92, 62), (250, 250, 246)), ((70, 46, 30), (250, 244, 228)),
    ((232, 196, 56), (26, 26, 28)), ((98, 100, 104), (250, 250, 246)),
)  # fmt: skip


def _clean(name: str) -> str:
    return " ".join(str(name).split())[:MAX_NAME]


def sign_cells(names: Sequence[str]) -> tuple[dict[str, tuple[int, int, int, int]], int, int]:
    """({name: (x, y, w, h) px}, atlas width, atlas height) for the distinct `names`, in
    their order. Names that no longer fit a 4096 px high atlas are left out."""
    uniq = list(dict.fromkeys(n for n in map(_clean, names) if n))
    width = 1024 if len(uniq) <= 96 else 2048 if len(uniq) <= 250 else 4096
    cells: dict[str, tuple[int, int, int, int]] = {}
    x = y = 0
    for n in uniq:
        w = CELL_PX * (4 if len(n) <= SHORT_CHARS else 8)
        if x + w > width:
            x, y = 0, y + CELL_PX
        if y + CELL_PX > 4096:
            break
        cells[n] = (x, y, w, CELL_PX)
        x += w
    used = y + CELL_PX if cells else CELL_PX
    height = 64
    while height < used:
        height *= 2
    return cells, width, height


def sign_atlas(names: Sequence[str]) -> Image.Image:
    """The sign atlas (RGB) for `names` (`sign_cells` gives each name's cell)."""
    cells, width, height = sign_cells(names)
    img = Image.new("RGB", (width, height), (60, 60, 62))
    draw = ImageDraw.Draw(img)
    for n, (x, y, w, h) in cells.items():
        key = hashlib.blake2b(n.encode(), digest_size=4).digest()
        k = int.from_bytes(key, "little") % len(_PANELS)
        panel, ink = _PANELS[k]
        draw.rectangle((x, y, x + w - 1, y + h - 1), fill=panel)
        draw.rectangle((x + 1, y + 1, x + w - 2, y + h - 2), outline=ink, width=1)
        _draw_text_fit(img, n, (x + 0.6 * h * 0.3, y + 0.16 * h, x + w - 0.18 * h, y + 0.84 * h),
                       ink)  # fmt: skip
    return img


def sign_texture(names: Sequence[str], name: str = SIGN_ATLAS) -> Texture:
    """The atlas as a KN5 `Texture`: BC1 DDS with mips ("*.dds") or PNG ("*.png")."""
    return _texture(name, tuple(names))


@functools.cache
def _texture(name: str, names: tuple[str, ...]) -> Texture:
    img = sign_atlas(names)
    if name.lower().endswith(".png"):
        return Texture(name=name, data=encode_png(img))
    return Texture(name=name, data=encode_dds(img, "BC1", True))
