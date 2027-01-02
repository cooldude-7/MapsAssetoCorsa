"""Aerial photos: the Ontario GEO Imagery Data Service 2023-2027 (Open Government Licence -
Ontario).

The province's ImageServer serves 16 cm orthophotos of southern Ontario (spring 2023 for
Halton, leaf-off) with four bands, red, green, blue and near-infrared, in Web Mercator
(EPSG:3857), at most 30000 px a side per request. `AerialSource.fetch` asks for one bbox in
3857 metres at a given pixel size (the bbox and the size have the same aspect, so the server
keeps the bbox exactly and pixel (col, row) covers x0 + col * dx, y1 - row * dy) as a 4-band
JPEG-compressed TIFF, splits large requests into `MAX_REQUEST_PX` chunks, and caches every
response under `<cache>/aerial/` by its URL. Outside the service's extent, without a network
or a cached copy (`offline`), or on a server error it raises `AerialError`: the build then
keeps its painted ground and warns (fail soft).

Service: https://ws.geoservices.lrc.gov.on.ca/arcgis5/rest/services/AerialImagery/
GEO_Imagery_Data_Service_2023to2027/ImageServer (checked 2026-12-15: pixelSize 0.16, 4 bands,
maxImageWidth/Height 30000, extent -9276480..-8266905 x 5109773..5840795 in 3857).
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

__all__ = [
    "AERIAL_ATTRIBUTION",
    "AERIAL_URL",
    "AerialBlocked",
    "AerialError",
    "AerialSource",
    "covers",
    "export_url",
    "from_mercator",
    "to_mercator",
]

AERIAL_URL = (
    "https://ws.geoservices.lrc.gov.on.ca/arcgis5/rest/services/AerialImagery/"
    "GEO_Imagery_Data_Service_2023to2027/ImageServer"
)
AERIAL_ATTRIBUTION = (
    "Aerial imagery: Ontario GEO Imagery Data Service 2023-2027. Contains information licensed "
    "under the Open Government Licence – Ontario "
    "(https://www.ontario.ca/page/open-government-licence-ontario)"
)
EXTENT_3857 = (-9276480.0, 5109773.0, -8266905.0, 5840795.0)
EARTH_R = 6378137.0
MAX_REQUEST_PX = 4000


class AerialError(RuntimeError):
    """No imagery for this request (outside Ontario, offline, server or network error)."""


class AerialBlocked(AerialError):
    """The network may not be used (tests): fails at once, without retries."""


def to_mercator(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """Degrees -> EPSG:3857 metres."""
    lon = np.asarray(lon, np.float64)
    lat = np.clip(np.asarray(lat, np.float64), -85.0, 85.0)
    x = EARTH_R * np.radians(lon)
    y = EARTH_R * np.log(np.tan(math.pi / 4 + np.radians(lat) / 2))
    return x, y


def from_mercator(x, y) -> tuple[np.ndarray, np.ndarray]:
    """EPSG:3857 metres -> degrees."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    lon = np.degrees(x / EARTH_R)
    lat = np.degrees(2 * np.arctan(np.exp(y / EARTH_R)) - math.pi / 2)
    return lon, lat


def covers(lon: float, lat: float) -> bool:
    """Inside the service's extent (southern Ontario)."""
    x, y = to_mercator(lon, lat)
    x0, y0, x1, y1 = EXTENT_3857
    return bool(x0 <= x <= x1 and y0 <= y <= y1)


def export_url(bbox: tuple[float, float, float, float], width: int, height: int,
               base: str = AERIAL_URL) -> str:  # fmt: skip
    """The exportImage request for `bbox` (x0, y0, x1, y1 in 3857) at width x height px: all
    four bands (R, G, B, NIR) as a JPEG-compressed TIFF."""
    x0, y0, x1, y1 = bbox
    params = {
        "bbox": f"{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}",
        "bboxSR": "3857",
        "imageSR": "3857",
        "size": f"{int(width)},{int(height)}",
        "format": "tiff",
        "compression": "JPEG",
        "compressionQuality": "85",
        "bandIds": "0,1,2,3",
        "interpolation": "RSP_BilinearInterpolation",
        "f": "image",
    }
    return f"{base}/exportImage?{urllib.parse.urlencode(params)}"


def _open(req: urllib.request.Request, timeout: float) -> bytes:
    """The body of the answer within `timeout` seconds in all: urlopen's own limit is per read,
    so a server that sends a few bytes now and then would never run into it."""
    end = time.monotonic() + timeout
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        parts = []
        while part := resp.read1(1 << 16):
            parts.append(part)
            if time.monotonic() > end:
                raise TimeoutError(f"the photo took more than {timeout:.0f} s")
        want = resp.headers.get("Content-Length")
    data = b"".join(parts)
    if want is not None and want.isdigit() and len(data) < int(want):
        raise OSError("the photo arrived incomplete")
    return data


def decode(data: bytes) -> np.ndarray:
    """A 4-band TIFF -> (H, W, 4) uint8 (R, G, B, NIR)."""
    from PIL import Image

    img = Image.open(io.BytesIO(data))
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] < 4:
        raise AerialError(f"expected 4 bands, got {arr.shape}")
    return np.ascontiguousarray(arr[..., :4].astype(np.uint8))


class AerialSource:
    """Cached access to the imagery (module notes). `opener(request, timeout)` -> bytes is a
    hook for tests (default: urllib through the system proxy)."""

    def __init__(
        self,
        cache_dir: Path | None,
        *,
        offline: bool = False,
        opener: Callable[[urllib.request.Request, float], bytes] | None = None,
        timeout_s: float = 120.0,
        retries: int = 2,
        base_url: str = AERIAL_URL,
    ) -> None:
        self.cache = Path(cache_dir) / "aerial" if cache_dir is not None else None
        self.offline = offline
        self.opener = opener or _open
        self.timeout_s = timeout_s
        self.retries = retries
        self.base_url = base_url
        self.requests = 0  # network requests made
        self.cached = 0  # answered from the cache
        self.bytes = 0
        self.dead = ""  # set once the service failed: later requests fail at once
        self.failures = 0
        self.hold = ""  # set for a while: only the cache answers, the rest fails with this
        self.notify: Callable[[int], None] | None = None  # called with the photos got so far

    def _path(self, url: str) -> Path | None:
        if self.cache is None:
            return None
        return self.cache / (hashlib.sha1(url.encode()).hexdigest() + ".tif")

    def get(self, url: str) -> bytes:
        """The response for `url` (cache first)."""
        path = self._path(url)
        if path is not None and path.is_file():
            self.cached += 1
            return path.read_bytes()
        if self.offline:
            raise AerialError("aerial imagery not in the cache (offline)")
        if self.hold:
            raise AerialError(self.hold)
        if self.dead:
            raise AerialError(self.dead)
        err: Exception | None = None
        data: bytes | None = None
        for attempt in range(self.retries + 1):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "drift-maps"})
                got = self.opener(req, self.timeout_s)
                if got[:4] not in (b"II*\x00", b"MM\x00*"):
                    raise AerialError(f"not an image: {got[:120]!r}")
                data = got
                break
            except AerialBlocked as e:
                err = e
                break
            except (urllib.error.URLError, OSError, AerialError, TimeoutError) as e:
                err = e
                if attempt < self.retries:
                    time.sleep(1.0 + attempt)
        if data is None:
            self.failures += 1
            why = f"aerial imagery unavailable: {err}"
            if isinstance(err, AerialBlocked) or self.failures >= 3:
                self.dead = why  # three requests in a row failed: the service is down
            raise AerialError(why)
        self.failures = 0
        self.requests += 1
        self.bytes += len(data)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
            tmp.write_bytes(data)
            tmp.replace(path)
        if self.notify is not None:
            self.notify(self.requests)
        return data

    def _parts(self, bbox: tuple[float, float, float, float], width: int, height: int):
        """The requests `fetch` makes: (url, first and last column, first and last row)."""
        x0, y0, x1, y1 = bbox
        nx = max(1, math.ceil(width / MAX_REQUEST_PX))
        ny = max(1, math.ceil(height / MAX_REQUEST_PX))
        cols = np.linspace(0, width, nx + 1).round().astype(int)
        rows = np.linspace(0, height, ny + 1).round().astype(int)
        dx, dy = (x1 - x0) / width, (y1 - y0) / height
        for r in range(ny):
            for c in range(nx):
                c0, c1, r0, r1 = cols[c], cols[c + 1], rows[r], rows[r + 1]
                part = (x0 + c0 * dx, y1 - r1 * dy, x0 + c1 * dx, y1 - r0 * dy)
                yield export_url(part, c1 - c0, r1 - r0, self.base_url), c0, c1, r0, r1

    def have(self, bbox: tuple[float, float, float, float], width: int, height: int) -> bool:
        """Is all of it in the cache already?"""
        paths = [self._path(url) for url, *_ in self._parts(bbox, width, height)]
        return all(p is not None and p.is_file() for p in paths)

    def fetch(self, bbox: tuple[float, float, float, float], width: int, height: int) -> np.ndarray:
        """(height, width, 4) uint8 R, G, B, NIR covering `bbox` (3857), row 0 at the top."""
        x0, y0, x1, y1 = bbox
        lon0, lat0 = from_mercator(x0, y0)
        lon1, lat1 = from_mercator(x1, y1)
        if not (covers(float(lon0), float(lat0)) and covers(float(lon1), float(lat1))):
            raise AerialError("outside the Ontario imagery")
        out = np.zeros((height, width, 4), np.uint8)
        for url, c0, c1, r0, r1 in self._parts(bbox, width, height):
            arr = decode(self.get(url))
            h, w = min(arr.shape[0], r1 - r0), min(arr.shape[1], c1 - c0)
            out[r0 : r0 + h, c0 : c0 + w] = arr[:h, :w]
        rgb = out[..., :3]
        some = rgb[::16, ::16]  # (every pixel only when a few of them look alike)
        flat = int(some.max()) - int(some.min()) < 3
        if flat and int(rgb.max()) - int(rgb.min()) < 3:  # one flat colour: no data there
            raise AerialError("no imagery in this area")
        return out
