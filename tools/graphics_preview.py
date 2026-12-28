"""Pictures of what the CSP graphics option put into a built track, without the game.

    uv run python tools/graphics_preview.py TRACK_DIR --out previews/

They are read from the finished KN5 and `extension/ext_config.ini`: where 3D grass may grow,
where the street lights are and how far they reach, what the normal maps do under a moving
light, and the signal timing. They are PREVIEWS of the data. They do not show how Custom
Shaders Patch draws it.
"""

from __future__ import annotations

import argparse
import io
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from driftmaps.ac.ai_line import read_ai
from driftmaps.ac.kn5 import read_kn5
from driftmaps.ac.model import Kn5, Mesh
from driftmaps.ac.textures import decode_dds_level
from driftmaps.graphics import csp, ini

NOTE = "PREVIEW, not a game screenshot"
PAD_M = 110.0


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def _caption(img: Image.Image, lines: list[str]) -> Image.Image:
    font = _font(17)
    head = 12 + 23 * len(lines)
    out = Image.new("RGB", (img.width, img.height + head), (24, 26, 30))
    draw = ImageDraw.Draw(out)
    for k, line in enumerate(lines):
        draw.text((12, 7 + 23 * k), line, font=font, fill=(240, 240, 235) if k else (255, 205, 90))
    out.paste(img, (0, head))
    return out


def _decode(data: bytes) -> np.ndarray:
    img = decode_dds_level(data, 0) if data[:4] == b"DDS " else Image.open(io.BytesIO(data))
    return np.asarray(img.convert("RGB"))


class TopView:
    """A north-up map of the KN5 around the driven line, `px` metres per pixel."""

    def __init__(self, kn5: Kn5, line: np.ndarray, px: float) -> None:
        self.kn5, self.px = kn5, px
        self.lo = line.min(axis=0) - PAD_M
        size = np.ceil((line.max(axis=0) + PAD_M - self.lo) / px).astype(int)
        self.w, self.h = int(size[0]), int(size[1])

    def to_px(self, xz: np.ndarray) -> np.ndarray:
        return (np.asarray(xz, np.float64) - self.lo) / self.px

    def meshes(self, test) -> list[Mesh]:
        return [m for m in self.kn5.iter_nodes() if isinstance(m, Mesh) and m.is_renderable
                and test(m.name, self.kn5.materials[m.material_id].name)]  # fmt: skip

    def cover(self, meshes: list[Mesh]) -> np.ndarray:
        """Bool image of the ground under these meshes (faces seen from above)."""
        img = Image.new("1", (self.w, self.h))
        draw = ImageDraw.Draw(img)
        for m in meshes:
            tri = self.to_px(m.positions[:, [0, 2]])[m.indices.reshape(-1, 3)]
            up = np.abs(m.normals[m.indices.reshape(-1, 3)[:, 0], 1]) > 0.3
            inside = ((tri.max(axis=1) >= 0) & (tri.min(axis=1) < (self.w, self.h))).all(axis=1)
            for t in tri[up & inside]:
                draw.polygon([tuple(p) for p in t], fill=1)
        return np.asarray(img)

    def colour(self, meshes: list[Mesh]) -> np.ndarray:
        """The meshes' diffuse texture seen from above (uint8 RGB, black where nothing is)."""
        out = np.zeros((self.h, self.w, 3), np.uint8)
        textures = {t.name: t.data for t in self.kn5.textures}
        cache: dict[str, np.ndarray] = {}
        for m in meshes:
            name = self.kn5.materials[m.material_id].textures[0].texture_name
            if name not in cache:
                cache[name] = _decode(textures[name])
            tex = cache[name]
            th, tw = tex.shape[:2]
            pos = self.to_px(m.positions[:, [0, 2]])
            for ids in m.indices.reshape(-1, 3):
                p, uv = pos[ids], m.uvs[ids].astype(np.float64)
                x0, y0 = np.maximum(np.ceil(p.min(axis=0) - 0.5), 0).astype(int)
                x1, y1 = np.minimum(np.floor(p.max(axis=0) - 0.5), (self.w - 1, self.h - 1))
                if x1 < x0 or y1 < y0:
                    continue
                e = np.array([p[1] - p[0], p[2] - p[0]]).T
                det = e[0, 0] * e[1, 1] - e[0, 1] * e[1, 0]
                if abs(det) < 1e-9:
                    continue
                gx, gy = np.meshgrid(np.arange(x0, int(x1) + 1), np.arange(y0, int(y1) + 1))
                dx, dy = gx + 0.5 - p[0, 0], gy + 0.5 - p[0, 1]
                a = (dx * e[1, 1] - dy * e[0, 1]) / det
                b = (dy * e[0, 0] - dx * e[1, 0]) / det
                ok = (a >= -1e-6) & (b >= -1e-6) & (a + b <= 1 + 1e-6)
                a, b = a[ok], b[ok]
                t = uv[0] + a[:, None] * (uv[1] - uv[0]) + b[:, None] * (uv[2] - uv[0])
                out[gy[ok], gx[ok]] = tex[(t[:, 1] % 1 * th).astype(int) % th,
                                          (t[:, 0] % 1 * tw).astype(int) % tw]  # fmt: skip
        return out


def green_enough(rgb: np.ndarray, section: ini.Section) -> np.ndarray:
    """My ESTIMATE of CSP's colour test (its exact formula is not documented)."""
    c = rgb.astype(np.float32) / 255
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    lum = 0.2126 * r**2.2 + 0.7152 * g**2.2 + 0.0722 * b**2.2
    sat = (g - b) / np.maximum(g, 0.02)
    lo, hi = (float(section.get(f"MASK_{k}_LUMINANCE")) for k in ("MIN", "MAX"))
    main = float(section.get("MASK_MAIN_THRESHOLD"))
    red = float(section.get("MASK_RED_THRESHOLD"))
    return (sat > main * 0.5) & (g > r * (1 - red)) & (lum > lo) & (lum < hi)


def grass(view: TopView, sections: list[ini.Section], out: Path) -> dict[str, float]:
    base = next(s for s in sections if s.kind == "GRASS_FX")
    occluders = base.list("OCCLUDING_MATERIALS")
    ground = view.meshes(lambda n, m: any(ini.matches(p, n) for p in base.list("GRASS_MESHES")))
    kinds = {"A": set(), "B": set()}
    for s in sections:
        if s.kind == "GRASS_FX_ADJUSTMENT":
            kinds[s.list("MAP")[0]] |= set(s.list("MESHES"))
    photo = view.colour(ground)
    blocked = view.cover(view.meshes(lambda n, m: any(ini.matches(p, m) for p in occluders)))
    everything = view.cover(ground)
    grows = everything & ~blocked & green_enough(photo, base)
    dim = photo // 2 + 20
    dim[blocked] = (70, 70, 76)
    dim[~everything & ~blocked] = (30, 32, 36)
    paint = {"lawn": (120, 235, 110), "ditch": (250, 200, 60), "field": (255, 130, 60)}
    names = {"lawn": set(), "ditch": kinds["A"], "field": kinds["B"]}
    names["lawn"] = {m.name for m in ground} - names["ditch"] - names["field"]
    cell = view.px**2
    areas = {"ground": everything.sum() * cell, "covered": (everything & blocked).sum() * cell}
    for kind, wanted in names.items():
        area = view.cover([m for m in ground if m.name in wanted]) & grows
        areas[kind] = area.sum() * cell
        dim[area] = (dim[area] * 0.35 + np.array(paint[kind]) * 0.65).astype(np.uint8)
    total = areas["lawn"] + areas["ditch"] + areas["field"]
    open_ground = areas["ground"] - areas["covered"]
    img = Image.fromarray(dim)
    _caption(img, [
        f"{NOTE}: where 3D grass may grow, seen from above ({view.px} m per pixel)",
        f"Green {areas['lawn'] / 1e4:.1f} ha short lawn, yellow {areas['ditch'] / 1e4:.1f} ha "
        f"roadside, orange {areas['field'] / 1e4:.1f} ha field",
        f"{100 * total / max(open_ground, 1):.0f}% of the open near ground (colour test is my "
        "estimate). Grey: roads, walks, lots, buildings",
    ]).save(out / "grass_mask.png")  # fmt: skip
    return {k: float(v) for k, v in areas.items()} | {"grows": float(total)}


def lights(view: TopView, sections: list[ini.Section], line: np.ndarray, out: Path) -> int:
    paved = {*csp.ROADS, *csp.WALKS, "concrete", "pavers"}
    roads = view.cover(view.meshes(lambda n, m: m in paved))
    houses = view.cover(view.meshes(lambda n, m: m == "dm_buildings"))
    glow = np.zeros((view.h, view.w, 3), np.float32)
    gy, gx = np.mgrid[0 : view.h, 0 : view.w]
    ground = {}
    for m in view.meshes(lambda n, m: n.startswith("1ROAD")):
        for p in m.positions[::7]:
            ground.setdefault((int(p[0] // 20), int(p[2] // 20)), float(p[1]))
    n, spots = 0, []
    for s in sections:
        if s.kind != "LIGHT_SERIES":
            continue
        rng, cone = float(s.get("RANGE")), math.radians(float(s.get("SPOT")) / 2)
        rgb = np.array(s.floats("COLOR")[:3])
        for key in (k for k in s.values if k.startswith("POSITION_")):
            x, y, z = s.floats(key)
            near = ground.get((int(x // 20), int(z // 20)), y - 8.5)
            high = min(max(y - near, 3.0), 14.0)
            reach = min(high * math.tan(cone), math.sqrt(max(rng**2 - high**2, 0.0)))
            cx, cy = view.to_px(np.array([x, z]))
            r = reach / view.px
            x0, x1 = max(0, int(cx - r)), min(view.w, int(cx + r) + 2)
            y0, y1 = max(0, int(cy - r)), min(view.h, int(cy + r) + 2)
            if x0 < x1 and y0 < y1:
                d = np.hypot(gx[y0:y1, x0:x1] - cx, gy[y0:y1, x0:x1] - cy) * view.px
                level = np.clip(1 - d / reach, 0, 1) * high / np.hypot(d, high)
                glow[y0:y1, x0:x1] += level[..., None] * rgb
            spots.append((cx, cy, r))
            n += 1
    base = np.full((view.h, view.w, 3), 14.0, np.float32)
    base[roads], base[houses] = 46, (44, 34, 34)
    img = Image.fromarray(np.clip(base + glow * np.where(roads[..., None], 190, 90), 0, 255)
                          .astype(np.uint8))  # fmt: skip
    draw = ImageDraw.Draw(img)
    draw.line([tuple(p) for p in view.to_px(line)], fill=(80, 130, 255), width=1)
    for cx, cy, r in spots:
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(120, 120, 90))
        draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=(255, 255, 255))
    _caption(img, [
        f"{NOTE}: street lights and the ground each one reaches",
        f"{n} lights. Circles: edge of the light cone on the ground. Blue: the driven line",
        "Brightness is a sketch, not the game's lighting",
    ]).save(out / "street_lights.png")  # fmt: skip
    return n


def normals(folder: Path, out: Path) -> None:
    """Each surface lit from three low directions, as a light passing by."""
    rows = [("asphalt, 1 m", "gfx_asphalt_nm.dds", (0, 0, 128, 128)),
            ("concrete, 1 m", "gfx_concrete_nm.dds", (0, 128, 256, 384)),
            ("gravel, 1 m", "gfx_gravel_nm.dds", (0, 0, 256, 256)),
            ("siding and window, 3 m", "gfx_buildings_nm.dds", (40, 0, 104, 64)),
            ("brick, 3 m", "gfx_buildings_nm.dds", (40, 512, 104, 576)),
            ("shingles, 3 m", "gfx_buildings_nm.dds", (0, 1344, 64, 1408))]  # fmt: skip
    size = 240
    angles = (0, 60, 120, 180)
    sheet = Image.new("RGB", (size * (len(angles) + 1), size * len(rows)), (24, 26, 30))
    draw = ImageDraw.Draw(sheet)
    for j, (label, name, box) in enumerate(rows):
        path = folder / name
        if not path.is_file():
            continue
        img = decode_dds_level(path.read_bytes(), 0).convert("RGB").crop(box)
        img = img.resize((size, size), Image.Resampling.BICUBIC)
        sheet.paste(img, (0, j * size))
        n = np.asarray(img, np.float32) / 127.5 - 1
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        for i, a in enumerate(angles):
            t = math.radians(a)
            light = np.array([math.cos(t), math.sin(t), 0.7])  # y: the image's down
            light /= np.linalg.norm(light)
            half = light + (0, 0, 1)
            half /= np.linalg.norm(half)
            lit = 0.12 + 0.75 * np.clip(n @ light, 0, 1) + 0.25 * np.clip(n @ half, 0, 1) ** 30
            tile = Image.fromarray((np.clip(lit, 0, 1) * 235).astype(np.uint8)).convert("RGB")
            sheet.paste(tile, ((i + 1) * size, j * size))
        draw.rectangle((0, j * size, 214, j * size + 24), fill=(24, 26, 30))
        draw.text((6, j * size + 3), label, font=_font(15), fill=(255, 255, 255))
    _caption(sheet, [
        f"{NOTE}: the normal maps under a moving light",
        "Left: the map itself. Then the light from the right, bottom right, bottom left and left",
    ]).save(out / "normal_maps.png")  # fmt: skip


def signals(sections: list[ini.Section], out: Path) -> int:
    """One bar per movement over two minutes from noon, worked out from the config itself."""
    names = sorted({s.get("MATERIALS").rsplit("_", 1)[0] for s in sections
                    if s.kind == "MATERIAL_ADJUSTMENT"
                    and s.get("MATERIALS").startswith("dm_gfx_sig_")})  # fmt: skip
    if not names:
        return 0
    link = {s.get("MATERIALS"): s.get("CONDITION") for s in sections
            if s.kind == "MATERIAL_ADJUSTMENT"}  # fmt: skip
    rgb = {"red": (225, 60, 50), "amber": (250, 185, 50), "green": (60, 200, 130)}
    span, scale, row, left = 180, 6, 34, 330
    img = Image.new("RGB", (left + span * scale + 20, row * len(names) + 34), (24, 26, 30))
    draw = ImageDraw.Draw(img)
    for t in range(span * 2):
        on = ini.conditions(sections, {"TIME_SMOOTH": 43200 + t / 2 + 0.1, "SUN": 30.0})
        for j, name in enumerate(names):
            for colour, fill in rgb.items():
                if on[link[f"{name}_{colour}"]] > 0.5:
                    x = left + t * scale // 2
                    draw.rectangle((x, j * row + 5, x + scale // 2, j * row + row - 5), fill=fill)
    for j, name in enumerate(names):
        plan, move = name.removeprefix("dm_gfx_sig_").split("_")
        what = f"plan {plan}: street {move[0]}, " + ("left arrow" if move[1] == "L" else "through")
        draw.text((10, j * row + 8), what, font=_font(15), fill=(235, 235, 230))
    for t in range(0, span + 1, 30):
        draw.text((left + t * scale - 8, row * len(names) + 8), f"{t} s", font=_font(14),
                  fill=(190, 190, 185))  # fmt: skip
    _caption(img, [
        f"{NOTE}: traffic signal timing read from the config, three minutes from noon",
        "Junctions with the same layout share a plan. Every other junction runs half a cycle late",
    ]).save(out / "signal_timing.png")  # fmt: skip
    return len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("track", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metres-per-pixel", type=float, default=0.5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.track / "extension"
    sections = ini.parse((folder / "ext_config.ini").read_text(encoding="utf-8"))
    kn5 = read_kn5(next(args.track.glob("*.kn5")))
    line = np.asarray(read_ai(args.track / "ai" / "fast_lane.ai").positions)[:, [0, 2]]
    view = TopView(kn5, line, args.metres_per_pixel)
    if any(s.kind == "GRASS_FX" for s in sections):
        print("grass m2:", {k: round(v) for k, v in grass(view, sections, args.out).items()})
    print("lights:", lights(view, sections, line, args.out))
    normals(folder, args.out)
    print("signal movements:", signals(sections, args.out))


if __name__ == "__main__":
    main()
