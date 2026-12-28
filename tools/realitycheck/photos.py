"""Real street photos for the reality check: find, choose, download and straighten Mapillary
images so our map can be drawn from the same camera.

Mapillary's reconstruction gives each photo a corrected position, a rotation (angle-axis, local
east-north-up world to camera, camera x right / y down / z forward) and a lens model (focal
length over the longer image side, then two radial terms). `straighten` resamples the photo into
an ideal, level pinhole camera with a chosen field of view; `render.camera_view` uses the same.

Images are CC BY-SA 4.0 by their contributors: they live in the work folder (outside any git
checkout) and every picture made from one carries its credit (`Photo.credit`).
"""

from __future__ import annotations

import io
import json
import math
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from driftmaps.geo import mapillary

FIELDS = (
    "id,computed_geometry,geometry,captured_at,camera_type,camera_parameters,width,height,"
    "quality_score,computed_rotation,creator,sequence"
)
MIN_SUN_DEG = 10.0  # lower sun: dusk, night, or glare
MIN_QUALITY = 0.35
MAX_SHIFT_M = 12.0  # GPS and reconstruction disagree by more: the position is doubtful
MAX_PITCH_DEG = 25.0


def rotation_matrix(axis_angle: Sequence[float]) -> np.ndarray:
    """Rodrigues: world-to-camera rotation; its third row is the viewing direction (ENU)."""
    v = np.asarray(axis_angle, np.float64)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    x, y, z = v / a
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def sun_elevation(lat: float, lon: float, epoch_s: float) -> float:
    """Degrees above the horizon (simple formula, good to about a degree)."""
    t = datetime.fromtimestamp(epoch_s, UTC)
    day = t.timetuple().tm_yday
    hour = t.hour + t.minute / 60 + lon / 15
    g = 2 * math.pi * (day - 1 + (hour - 12) / 24) / 365
    dec = 0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
    ha = math.radians(15 * (hour - 12))
    la = math.radians(lat)
    s = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)
    return math.degrees(math.asin(max(-1.0, min(1.0, s))))


@dataclass(frozen=True)
class Photo:
    id: str
    lon: float
    lat: float
    captured: float  # epoch seconds
    camera: str  # perspective | fisheye | spherical
    params: tuple[float, ...]
    width: int
    height: int
    rotation: tuple[float, float, float]
    quality: float = 0.0
    shift_m: float = 0.0
    user: str = "?"
    sequence: str = ""

    @property
    def matrix(self) -> np.ndarray:
        return rotation_matrix(self.rotation)

    @property
    def heading(self) -> float:
        f = self.matrix[2]
        return math.degrees(math.atan2(f[0], f[1])) % 360

    @property
    def pitch(self) -> float:
        return math.degrees(math.asin(max(-1.0, min(1.0, self.matrix[2][2]))))

    @property
    def date(self) -> str:
        return datetime.fromtimestamp(self.captured, UTC).strftime("%Y-%m")

    @property
    def credit(self) -> str:
        return f"Photo: Mapillary / {self.user}, {self.date}, CC BY-SA 4.0 (cropped, straightened)"

    @property
    def url(self) -> str:
        return f"https://www.mapillary.com/app/?pKey={self.id}"


def parse_photos(rows: Sequence[dict]) -> list[Photo]:
    """Photos with everything needed to match their camera; others are dropped."""
    out: dict[str, Photo] = {}
    for r in rows:
        try:
            lon, lat = r["computed_geometry"]["coordinates"][:2]
            rot = tuple(float(v) for v in r["computed_rotation"])
            params = tuple(float(v) for v in r.get("camera_parameters") or ())
            cam = str(r["camera_type"])
            if len(rot) != 3 or cam not in ("perspective", "fisheye", "spherical"):
                continue
            if cam != "spherical" and not params:
                continue
            glon, glat = (r.get("geometry") or r["computed_geometry"])["coordinates"][:2]
            shift = math.hypot(
                (glon - lon) * 111_320 * math.cos(math.radians(lat)), (glat - lat) * 111_320
            )
            out[str(r["id"])] = Photo(
                str(r["id"]), float(lon), float(lat), float(r["captured_at"]) / 1000, cam, params,
                int(r["width"]), int(r["height"]), rot, float(r.get("quality_score") or 0.0),
                shift, str((r.get("creator") or {}).get("username") or "?"),
                str(r.get("sequence") or ""),
            )  # fmt: skip
        except (KeyError, TypeError, ValueError):
            continue
    return [out[k] for k in sorted(out)]


def usable(p: Photo) -> bool:
    """Daytime, sharp enough, position trusted, camera roughly level."""
    return (
        p.quality >= MIN_QUALITY
        and p.shift_m <= MAX_SHIFT_M
        and abs(p.pitch) <= MAX_PITCH_DEG
        and sun_elevation(p.lat, p.lon, p.captured) >= MIN_SUN_DEG
    )


def fetch_photos(lonlat: np.ndarray, pad_m: float, cache: Path) -> list[Photo]:
    """Every matchable photo in the tiles within `pad_m` of the line (cached under `cache`)."""
    endpoint = (mapillary.IMAGES_URL, FIELDS)
    rows = mapillary._fetch(lonlat, endpoint, None, pad_m, cache, False, False,
                            mapillary._urlopen, 90.0, mapillary.WORKERS)  # fmt: skip
    return parse_photos(rows)


def download(p: Photo, folder: Path, opener: Callable = urllib.request.urlopen) -> Image.Image:
    """The 2048 px copy of a photo (cached in `folder`)."""
    path = Path(folder) / f"{p.id}.jpg"
    if not path.is_file():
        token = mapillary.resolve_token()[0] or ""
        head = {"Authorization": f"OAuth {token}", "User-Agent": mapillary.USER_AGENT}
        ask = f"https://graph.mapillary.com/{p.id}?fields=thumb_2048_url"
        with opener(urllib.request.Request(ask, headers=head), timeout=60) as r:
            src = json.load(r)["thumb_2048_url"]
        req = urllib.request.Request(src, headers={"User-Agent": mapillary.USER_AGENT})
        with opener(req, timeout=120) as r:
            data = r.read()
        Image.open(io.BytesIO(data)).verify()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return Image.open(path).convert("RGB")


def level_axes(heading_deg: float, pitch_deg: float) -> np.ndarray:
    """Rows right, down, forward (ENU) of a camera with no roll."""
    h, t = math.radians(heading_deg), math.radians(pitch_deg)
    f = np.array([math.sin(h) * math.cos(t), math.cos(h) * math.cos(t), math.sin(t)])
    r = np.array([math.cos(h), -math.sin(h), 0.0])
    return np.stack([r, np.cross(f, r), f])


def project(p: Photo, rays_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Camera-frame rays (..., 3) -> pixel (x, y) in the original image and a validity mask."""
    x, y, z = np.moveaxis(np.asarray(rays_cam, np.float64), -1, 0)
    w, h, m = p.width, p.height, max(p.width, p.height)
    if p.camera == "spherical":
        n = np.sqrt(x * x + y * y + z * z)
        u = np.arctan2(x, z) / (2 * math.pi) + 0.5
        v = np.arcsin(np.clip(y / n, -1, 1)) / math.pi + 0.5
        return u * w, v * h, np.ones(u.shape, bool)
    f, k1, k2 = (*p.params, 0.0, 0.0)[:3]
    ok = z > 1e-6
    zz = np.where(ok, z, 1.0)
    if p.camera == "fisheye":
        r = np.hypot(x, y)
        th = np.arctan2(r, z)
        d = th * (1 + th**2 * (k1 + th**2 * k2))
        s = np.where(r > 1e-9, d / np.maximum(r, 1e-9), 1.0 / zz)
        u, v, ok = x * s, y * s, th < math.radians(95)
    else:
        u, v = x / zz, y / zz
        r2 = u * u + v * v
        s = 1 + r2 * (k1 + r2 * k2)
        # Past the turning point of the lens polynomial the model folds back on itself.
        ok &= 1 + r2 * (3 * k1 + 5 * r2 * k2) > 0.05
        u, v = u * s, v * s
    px, py = f * m * u + w / 2, f * m * v + h / 2
    return px, py, ok & (px >= 0) & (px <= w) & (py >= 0) & (py <= h)


def straighten(
    p: Photo, img: Image.Image, size: tuple[int, int], hfov: float,
    heading: float | None = None, pitch: float | None = None,
) -> tuple[Image.Image, np.ndarray]:  # fmt: skip
    """The photo as seen by a level pinhole camera with horizontal field of view `hfov`, and
    the mask of pixels the photo really covers."""
    w, h = size
    axes = level_axes(p.heading if heading is None else heading,
                      p.pitch if pitch is None else pitch)  # fmt: skip
    f = w / 2 / math.tan(math.radians(hfov) / 2)
    xs, ys = np.meshgrid(np.arange(w) + 0.5 - w / 2, np.arange(h) + 0.5 - h / 2)
    rays = np.stack([xs / f, ys / f, np.ones_like(xs)], -1) @ axes @ p.matrix.T
    px, py, ok = project(p, rays)
    src = np.asarray(img, np.float32)
    sx = px * src.shape[1] / p.width - 0.5
    sy = py * src.shape[0] / p.height - 0.5
    x0 = np.clip(np.floor(np.where(ok, sx, 0)).astype(int), 0, src.shape[1] - 2)
    y0 = np.clip(np.floor(np.where(ok, sy, 0)).astype(int), 0, src.shape[0] - 2)
    fx = np.clip(sx - x0, 0, 1)[..., None]
    fy = np.clip(sy - y0, 0, 1)[..., None]
    top = src[y0, x0] * (1 - fx) + src[y0, x0 + 1] * fx
    bot = src[y0 + 1, x0] * (1 - fx) + src[y0 + 1, x0 + 1] * fx
    out = np.where(ok[..., None], top * (1 - fy) + bot * fy, 0)
    return Image.fromarray(np.nan_to_num(out).clip(0, 255).astype(np.uint8)), ok
