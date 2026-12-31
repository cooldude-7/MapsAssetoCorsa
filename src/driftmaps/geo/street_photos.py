"""Mapillary's street photos with their cameras, for measuring what stands beside the road
(`geometry.wall_photos`: the colours of house walls).

Which photos exist near the route is known already (`geo.mapillary.fetch_image_points` keeps
their ids and places in the cache). This module asks for the camera of the ones a caller picks
(`fetch_cameras`: position, rotation, lens, `BATCH` photos per request) and for their small
copies (`fetch_images`, 1024 px, a few at a time, within a time limit). Both are cached; nothing
here goes into the track: the photos are only measured. Every failure means fewer photos, never
an exception (except a cancelled build).

A camera: `matrix` turns local east-north-up directions into the camera's (x right, y down, z
forward). `project` maps such directions to pixels with Mapillary's lens models. Photos of a
camera mounted upside down come upright from the service while their rotation is the camera's:
their pixels are turned back by `project`.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from driftmaps.geo import mapillary
from driftmaps.geo.overpass import USER_AGENT, default_cache_dir
from driftmaps.parallel import pool

log = logging.getLogger(__name__)

__all__ = ["StreetPhoto", "fetch_cameras", "fetch_images", "photo_points", "project"]

GRAPH_URL = "https://graph.mapillary.com/"
_FIELDS = "id,computed_geometry,computed_rotation,camera_type,camera_parameters,width,height,quality_score,sequence"  # noqa: E501
BATCH = 50  # photos per request
WORKERS = 6
MIN_QUALITY = 0.35


@dataclass(frozen=True)
class StreetPhoto:
    id: str
    lon: float
    lat: float
    camera: str  # perspective | fisheye | spherical
    params: tuple[float, ...]
    width: int
    height: int
    rotation: tuple[float, float, float]
    sequence: str = ""  # the drive it was taken on: one camera, one weather

    @property
    def matrix(self) -> np.ndarray:
        v = np.asarray(self.rotation, np.float64)
        a = float(np.linalg.norm(v))
        if a < 1e-12:
            return np.eye(3)
        x, y, z = v / a
        k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def photo_points(
    lonlat: np.ndarray, *, cache_dir: Path | str | None = None, token: str | None = None,
    offline: bool = False,
) -> list[tuple[str, float, float, float]]:  # fmt: skip
    """(id, lon, lat, epoch seconds) of the photos near the line, newest first; the same
    request as `mapillary.fetch_image_points`, so usually from the cache."""
    rows = mapillary._fetch(lonlat, mapillary.IMAGES, token, 60.0, cache_dir, offline, False,
                            mapillary._urlopen, 30.0, mapillary.WORKERS)  # fmt: skip
    out: dict[str, tuple[str, float, float, float]] = {}
    for r in rows:
        try:
            lon, lat = r["computed_geometry"]["coordinates"][:2]
            out[str(r["id"])] = (str(r["id"]), float(lon), float(lat),
                                 float(r.get("captured_at") or 0) / 1000.0)  # fmt: skip
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(out.values(), key=lambda t: (-t[3], t[0]))


def _parse(row: dict) -> StreetPhoto | None:
    try:
        lon, lat = row["computed_geometry"]["coordinates"][:2]
        rot = tuple(float(v) for v in row["computed_rotation"])
        cam = str(row["camera_type"])
        params = tuple(float(v) for v in row.get("camera_parameters") or ())
        if len(rot) != 3 or cam not in ("perspective", "fisheye", "spherical"):
            return None
        if (cam != "spherical" and not params) or float(
            row.get("quality_score") or 0.0
        ) < MIN_QUALITY:
            return None
        return StreetPhoto(str(row["id"]), float(lon), float(lat), cam, params,
                           int(row["width"]), int(row["height"]), rot,
                           str(row.get("sequence") or ""))  # fmt: skip
    except (KeyError, TypeError, ValueError):
        return None


def _ask(ids: Sequence[str], fields: str, token: str, timeout: float) -> dict:
    url = f"{GRAPH_URL}?{urllib.parse.urlencode({'ids': ','.join(ids), 'fields': fields})}"
    req = urllib.request.Request(
        url, headers={"Authorization": f"OAuth {token}", "User-Agent": USER_AGENT}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        got = json.load(r)
    return got if isinstance(got, dict) else {}


def fetch_cameras(
    ids: Sequence[str], *, cache_dir: Path | str | None = None, token: str | None = None,
    offline: bool = False, budget_s: float = 15.0,
) -> list[StreetPhoto]:  # fmt: skip
    """The cameras of the photos `ids`, in their order; photos without a good reconstruction
    (or not answered within `budget_s`) are left out."""
    folder = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / "mapillary"
    token = (token or mapillary.resolve_token()[0] or "").strip()
    end = time.monotonic() + budget_s

    def one(part: Sequence[str]) -> list[dict]:
        key = hashlib.sha256(f"cameras|{_FIELDS}|{','.join(part)}".encode()).hexdigest()
        path = folder / f"{key}.json.gz"
        try:
            return list(json.loads(gzip.decompress(path.read_bytes())).values())
        except (OSError, ValueError, AttributeError):
            pass
        left = end - time.monotonic()
        if offline or not token or left < 1.0:
            return []
        try:
            got = _ask(part, _FIELDS, token, min(left, 15.0))
        except (OSError, ValueError) as e:
            log.info("photo cameras unavailable: %s", type(e).__name__)
            return []
        _keep(path, gzip.compress(json.dumps(got).encode("utf-8"), mtime=0))
        return [r for r in got.values() if isinstance(r, dict)]

    parts = [list(ids[k : k + BATCH]) for k in range(0, len(ids), BATCH)]
    with pool(WORKERS) as ex:
        rows = [r for got in ex.map(one, parts) for r in got if isinstance(r, dict)]
    by_id = {p.id: p for r in rows if (p := _parse(r)) is not None}
    return [by_id[i] for i in ids if i in by_id]


def _keep(path: Path, data: bytes) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    except OSError:
        pass


def fetch_images(
    photos: Sequence[StreetPhoto], *, cache_dir: Path | str | None = None,
    token: str | None = None, offline: bool = False, budget_s: float = 20.0,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Photo id -> its 1024 px copy (H, W, 3) uint8, for those cached or downloaded within
    `budget_s` seconds."""
    folder = (Path(cache_dir) if cache_dir is not None else default_cache_dir()) / "street_photos"
    token = (token or mapillary.resolve_token()[0] or "").strip()
    end = time.monotonic() + budget_s
    urls: dict[str, str] = {}
    todo = [p.id for p in photos if not (folder / f"{p.id}.jpg").is_file()]
    if todo and token and not offline:
        parts = [todo[k : k + BATCH] for k in range(0, len(todo), BATCH)]

        def ask(part: Sequence[str]) -> dict:
            try:
                return _ask(part, "id,thumb_1024_url", token, 10.0)
            except (OSError, ValueError):
                return {}

        with pool(WORKERS) as ex:
            for got in ex.map(ask, parts):
                urls.update({k: str(v.get("thumb_1024_url") or "") for k, v in got.items()
                             if isinstance(v, dict)})  # fmt: skip

    def one(p: StreetPhoto) -> np.ndarray | None:
        path = folder / f"{p.id}.jpg"
        try:
            data = path.read_bytes()
        except OSError:
            url, left = urls.get(p.id, ""), end - time.monotonic()
            if not url.startswith("https://") or left < 0.5:
                return None
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=min(left, 8.0)) as r:
                    data = r.read()
            except (OSError, ValueError):
                return None
            _keep(path, data)
        try:
            return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        except (OSError, ValueError):
            return None

    with pool(WORKERS + 2) as ex:
        got = list(ex.map(one, photos))
    return {p.id: img for p, img in zip(photos, got, strict=True) if img is not None}


def project(p: StreetPhoto, rays_enu: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """East-north-up directions (N, 3) from the camera -> (x, y) as shares 0..1 of the photo's
    width and height, and whether the photo shows them."""
    m = p.matrix
    x, y, z = np.moveaxis(np.asarray(rays_enu, np.float64) @ m.T, -1, 0)
    w, h, big = p.width, p.height, max(p.width, p.height)
    if p.camera == "spherical":
        n = np.sqrt(x * x + y * y + z * z)
        u = np.arctan2(x, z) / (2 * math.pi) + 0.5
        v = np.arcsin(np.clip(y / np.maximum(n, 1e-9), -1, 1)) / math.pi + 0.5
        ok = np.ones(u.shape, bool)
    else:
        f, k1, k2 = (*p.params, 0.0, 0.0)[:3]
        ok = z > 1e-6
        zz = np.where(ok, z, 1.0)
        if p.camera == "fisheye":
            r = np.hypot(x, y)
            th = np.arctan2(r, z)
            s = th * (1 + th**2 * (k1 + th**2 * k2)) / np.maximum(r, 1e-9)
            a, b, ok = x * s, y * s, th < math.radians(85)
        else:
            a, b = x / zz, y / zz
            r2 = a * a + b * b
            ok &= 1 + r2 * (3 * k1 + 5 * r2 * k2) > 0.05  # past it the lens folds back
            s = 1 + r2 * (k1 + r2 * k2)
            a, b = a * s, b * s
        u, v = (f * big * a) / w + 0.5, (f * big * b) / h + 0.5
    if m[1, 2] > 0.0:  # an upside-down camera, an upright photo
        u, v = 1.0 - u, 1.0 - v
    return u, v, ok & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
