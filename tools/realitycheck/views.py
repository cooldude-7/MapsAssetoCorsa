"""Render a built track from the cameras of real photos (and from straight above) with
tools/kn5view, and lay real and ours side by side."""

from __future__ import annotations

import base64
import io
import math
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kn5view"))
import render as kn5view  # noqa: E402

EYE_M = 1.6  # camera height: unknown for the photos, so one typical dashboard/roof value


def camera_view(ac_xyz: Sequence[float], heading: float, pitch: float, hfov: float,
                size: tuple[int, int], eye_m: float = EYE_M) -> dict:  # fmt: skip
    """A kn5view view from a real camera; `ac_xyz` only needs a rough height (it is snapped
    to the ground under it)."""
    w, h = size
    vfov = 2 * math.degrees(math.atan(math.tan(math.radians(hfov) / 2) * h / w))
    a, t = math.radians(heading), math.radians(pitch)
    look = np.array([math.sin(a) * math.cos(t), math.sin(t), -math.cos(a) * math.cos(t)]) * 100
    return {
        "anchor": [float(v) for v in ac_xyz], "snap": {"up": 4.0, "down": 15.0},
        "eyeOffset": [0.0, eye_m, 0.0], "lookOffset": (look + [0.0, eye_m, 0.0]).tolist(),
        "fov": vfov, "near": 0.1, "far": 8000, "fog": [250.0, 3000.0], "shadowRadius": 200,
        "width": w, "height": h,
    }  # fmt: skip


def plan_view(x: float, z: float, size_m: float, px: int) -> dict:
    return {
        "anchor": [x, 0.0, z], "eyeOffset": [0.0, 3000.0, 0.0], "lookOffset": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, -1.0], "ortho": True, "orthoWidth": size_m, "far": 6000,
        "shadowRadius": size_m * 0.75, "width": px, "height": px,
    }  # fmt: skip


def render(track_dir: Path, views: Sequence[dict], *, shadows: bool = True,
           hide: str | None = None, cache_dir: Path | None = None):  # fmt: skip
    """Yield (image, info) for each view, one browser session."""
    track = kn5view.load_track(Path(track_dir))
    glb, _ = kn5view.kn5glb.cached_glb(track.kn5, cache_dir=cache_dir)
    server = kn5view.serve(glb)
    with kn5view.Chromium(None) as browser:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            browser.open_page(f"http://127.0.0.1:{server.server_address[1]}/viewer/index.html")
            browser.call("load", {
                "glb": "/scene.glb", "width": 1280, "height": 720, "shadows": shadows,
                "hide": hide, "showCollision": False,
                "sunPitch": track.lighting.get("SUN_PITCH_ANGLE", 45.0),
                "sunHeading": track.lighting.get("SUN_HEADING_ANGLE", 135.0),
            }, timeout=900)  # fmt: skip
            for v in views:
                res = browser.call("render", v, timeout=600)
                png = base64.b64decode(res["png"].split(",", 1)[1])
                yield Image.open(io.BytesIO(png)).convert("RGB"), res["info"]
        finally:
            server.shutdown()


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def side_by_side(left: Image.Image, right: Image.Image, title: str, left_note: str,
                 right_note: str) -> Image.Image:  # fmt: skip
    """Two equal pictures with a title above and a credit under each."""
    w, h = left.size
    out = Image.new("RGB", (2 * w + 6, h + 58), (24, 26, 30))
    out.paste(left, (0, 30))
    out.paste(right.resize((w, h)), (w + 6, 30))
    d = ImageDraw.Draw(out)
    d.text((8, 5), title, fill=(255, 255, 255), font=_font(17))
    d.text((8, h + 35), left_note, fill=(205, 210, 220), font=_font(14))
    d.text((w + 14, h + 35), right_note, fill=(205, 210, 220), font=_font(14))
    return out
