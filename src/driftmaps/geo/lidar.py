"""Laser-scan (lidar) point clouds: the Ontario Classified Point Cloud (Lidar-Derived), read
straight from the cloud-optimised (COPC) LAZ tiles, only where the route needs them.

Data (checked 2026-12-16):

- Tile index: Ontario GeoHub FeatureServer `LIDAR_INDEX_URL` (1 km tiles, OGL-Ontario). Each
  tile has a `FederalTileName` such as `ON_TRCA2023_20230511_NAD83CSRS_UTMZ17_1km_E6000_N48140_
  CLASS` (acquisition date, UTM zone, tile corner in units of 100 m) and a `Download` link to
  the `.copc.laz` on NRCan's CanElevation bucket (canelevation-lidar-point-clouds, ca-central-1).
  Several surveys overlap (Halton: "Halton 2018" and "GTA 2023"): `choose_tiles` keeps the
  newest tile of each 1 km cell.
- Classes seen in Halton: 1 unclassified (vegetation, poles, cars ... and, in the 2018 survey,
  roofs), 2 ground, 6 building (2023 only), 7 / 18 noise, 9 water, 17 bridge deck. There are no
  vegetation classes (3/4/5) in either survey; they are used when present.
- Density: about 35 points/m2 (2023) and 19 (2018) at full depth. A COPC file is an octree:
  level 0 is one node for the whole tile, every level halves the node size (500 m, 250 m,
  125 m ...) and the levels add up to the full density. Levels 0-2 give about 3.4 points/m2
  (2023; 1.4 in 2018) for 26 MB per km2, level 3 another 6.5 points/m2 for 44 MB per km2.

`LidarReader.points` reads only the octree nodes whose square meets the caller's XZ areas,
each area to its own depth, with HTTP range requests (8 in parallel), and returns the points
in the build's AC frame (X east, Z south; Y the survey's orthometric height, not the track's
datum). Every byte range fetched is cached under `<cache>/lidar/` (node data as the server sent
it, LAZ compressed: the most compact form), so a rebuild or a nearby route reads the disk.
No coverage, offline without the cache or any server error raise `LidarError`: the build then
keeps its HRDEM-based heights and trees (fail soft).

Licence: Open Government Licence - Ontario (the tile index item, Ontario GeoHub), distributed
through NRCan's CanElevation series (Open Government Licence - Canada): `LIDAR_ATTRIBUTION`.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from driftmaps.parallel import pool

if TYPE_CHECKING:
    import shapely

    from driftmaps.geo.project import LocalProjection

__all__ = [
    "LIDAR_ATTRIBUTION",
    "LIDAR_INDEX_URL",
    "LidarBlocked",
    "LidarError",
    "LidarNoCoverage",
    "LidarPoints",
    "LidarReader",
    "LidarTile",
    "choose_tiles",
    "parse_index",
]

log = logging.getLogger(__name__)

LIDAR_INDEX_URL = (
    "https://services1.arcgis.com/TJH5KDher0W13Kgo/arcgis/rest/services/"
    "OntarioClassifiedPC_LidarDerived_TileIndex/FeatureServer/0"
)
LIDAR_ATTRIBUTION = (
    "Lidar point clouds (building heights and roofs, trees, ground): Ontario Classified Point "
    "Cloud (Lidar-Derived). Contains information licensed under the Open Government Licence – "
    "Ontario (https://www.ontario.ca/page/open-government-licence-ontario); served by Natural "
    "Resources Canada's CanElevation point clouds, Open Government Licence – Canada "
    "(https://open.canada.ca/en/open-government-licence-canada)"
)
_HOST_OK = ("canelevation-lidar-point-clouds.s3.ca-central-1.amazonaws.com",)
_NAME_RE = re.compile(r"_(\d{8})_.*UTMZ(\d{1,2})_1km_E(\d+)_N(\d+)")
_BLOCK = 1 << 16  # small reads (header, VLRs, hierarchy pages) come in 64 KiB blocks
USER_AGENT = "AssettoCorsaMapGenerator (lidar point clouds; Python urllib)"


class LidarError(RuntimeError):
    """No point cloud for this request (no coverage, offline, server or network error)."""


class LidarNoCoverage(LidarError):
    """No survey covers the route (outside Ontario's lidar): not worth a warning."""


class LidarBlocked(LidarError):
    """The network is switched off (tests): fail at once, no retries."""


def _open(req: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


@dataclass(frozen=True)
class LidarTile:
    """One 1 km tile of the index: its COPC URL, survey, acquisition date and UTM cell."""

    name: str
    url: str
    project: str
    date: str  # YYYYMMDD
    zone: int
    e100: int  # south-west corner, units of 100 m
    n100: int

    @property
    def year(self) -> int:
        return int(self.date[:4])


def parse_index(data: dict) -> list[LidarTile]:
    """The tiles of a FeatureServer query answer (bad or foreign rows are skipped)."""
    out = []
    for feat in data.get("features", []):
        a = feat.get("attributes") or {}
        name = str(a.get("FederalTileName") or "")
        m = _NAME_RE.search(name)
        link = re.search(r'href="([^"]+\.copc\.laz)"', str(a.get("Download") or ""))
        if m is None or link is None:
            continue
        url = link.group(1)
        if urllib.parse.urlparse(url).hostname not in _HOST_OK:
            continue
        out.append(LidarTile(name, url, str(a.get("Project") or ""), m.group(1),
                             int(m.group(2)), int(m.group(3)), int(m.group(4))))  # fmt: skip
    return out


def choose_tiles(tiles: Sequence[LidarTile]) -> list[LidarTile]:
    """The newest tile of every 1 km cell (surveys overlap)."""
    best: dict[tuple[int, int, int], LidarTile] = {}
    for t in tiles:
        k = (t.zone, t.e100, t.n100)
        if k not in best or (t.date, t.name) > (best[k].date, best[k].name):
            best[k] = t
    return [best[k] for k in sorted(best)]


@dataclass
class LidarPoints:
    """Points in the AC frame: `xz` (N, 2) float64, `y` (N,) float32 (survey heights),
    `cls` (N,) uint8 ASPRS class, `tile` (N,) int16 index into `tiles`."""

    xz: np.ndarray
    y: np.ndarray
    cls: np.ndarray
    tile: np.ndarray
    tiles: list[LidarTile] = field(default_factory=list)
    # Per tile: the classes it uses at all (a survey without class 6 leaves roofs in class 1).
    tile_classes: list[frozenset[int]] = field(default_factory=list)
    # (N,) uint16: how much light came back. Asphalt is dark, concrete, paint and grass are not.
    intensity: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint16))

    def __len__(self) -> int:
        return len(self.y)

    @classmethod
    def empty(cls) -> LidarPoints:
        return cls(np.zeros((0, 2)), np.zeros(0, np.float32), np.zeros(0, np.uint8),
                   np.zeros(0, np.int16))  # fmt: skip


class _Stream(io.RawIOBase):
    """A seekable read-only view of one remote file over HTTP range requests, with every
    block / range kept under `cache` (laspy's CopcReader reads the header and hierarchy)."""

    def __init__(self, reader: LidarReader, url: str, cache: Path | None) -> None:
        self.r, self.url, self.cache, self.pos = reader, url, cache, 0
        self.blocks: dict[int, bytes] = {}

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, pos: int, whence: int = io.SEEK_SET) -> int:
        self.pos = pos if whence == io.SEEK_SET else self.pos + pos
        return self.pos

    def tell(self) -> int:
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.blocks:
            self.blocks[i] = self.r.range(self.url, i * _BLOCK, _BLOCK, self.cache, f"b{i}",
                                          short_ok=True)  # fmt: skip
        return self.blocks[i]

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            raise io.UnsupportedOperation("read to the end of a remote file")
        if n > 4 * _BLOCK:  # bulk data: the exact range
            data = self.r.range(self.url, self.pos, n, self.cache, f"r{self.pos}_{n}")
        else:
            parts, p, end = [], self.pos, self.pos + n
            while p < end:
                b = self._block(p // _BLOCK)
                off = p - (p // _BLOCK) * _BLOCK
                chunk = b[off : off + (end - p)]
                if not chunk:
                    break
                parts.append(chunk)
                p += len(chunk)
            data = b"".join(parts)
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def _xz_fit(crs, bounds: tuple[float, float, float, float], projection: LocalProjection):
    """A quadratic map survey (x, y) -> AC (X, Z) over `bounds`, accurate to millimetres over a
    1 km tile (two transverse Mercators differ by a similarity plus tiny curvature)."""
    from rasterio.warp import transform

    x0, y0, x1, y1 = bounds
    gx, gy = np.meshgrid(np.linspace(x0, x1, 7), np.linspace(y0, y1, 7))
    lon, lat = transform(crs, "EPSG:4326", gx.ravel().tolist(), gy.ravel().tolist())
    e, n = projection.to_enu(np.asarray(lon), np.asarray(lat))
    cx, cy, s = 0.5 * (x0 + x1), 0.5 * (y0 + y1), max(x1 - x0, y1 - y0, 1.0)

    def basis(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, v = (x - cx) / s, (y - cy) / s
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], axis=1)

    a = basis(gx.ravel(), gy.ravel())
    target = np.stack([np.asarray(e), -np.asarray(n)], axis=1)
    coef, *_ = np.linalg.lstsq(a, target, rcond=None)
    err = float(np.abs(a @ coef - target).max())
    if err > 0.05:
        raise LidarError(f"survey projection fit off by {err:.2f} m")
    return lambda x, y: basis(x, y) @ coef


class LidarReader:
    """Point clouds for one build (module notes). `opener(request, timeout)` -> bytes is a hook
    for tests (default: urllib through the system proxy)."""

    def __init__(
        self,
        projection: LocalProjection,
        cache_dir: Path | None,
        *,
        offline: bool = False,
        opener: Callable[[urllib.request.Request, float], bytes] | None = None,
        timeout_s: float = 60.0,
        retries: int = 2,
        workers: int = 8,
        index_url: str = LIDAR_INDEX_URL,
    ) -> None:
        self.projection = projection
        self.cache = Path(cache_dir) / "lidar" if cache_dir is not None else None
        self.offline = offline
        self.opener = opener or _open
        self.timeout_s = timeout_s
        self.retries = retries
        self.workers = workers
        self.index_url = index_url
        self.requests = 0  # network requests made
        self.cached = 0  # answered from the cache
        self.bytes = 0  # bytes downloaded
        self.dead = ""

    # -- HTTP ---------------------------------------------------------------------------------

    def _get(self, req: urllib.request.Request) -> bytes:
        if self.offline:
            raise LidarError("lidar not in the cache (offline)")
        if self.dead:
            raise LidarError(self.dead)
        err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                data = self.opener(req, self.timeout_s)
                self.requests += 1
                self.bytes += len(data)
                return data
            except LidarBlocked:
                raise
            except (urllib.error.URLError, OSError, TimeoutError, ValueError) as e:
                err = e
                if attempt < self.retries:
                    time.sleep(1.0 + attempt)
        self.dead = f"lidar unavailable: {err}"
        raise LidarError(self.dead)

    def _cached(self, path: Path | None) -> bytes | None:
        if path is not None and path.is_file():
            self.cached += 1
            return path.read_bytes()
        return None

    def _store(self, path: Path | None, data: bytes) -> None:
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.part")
        tmp.write_bytes(data)
        tmp.replace(path)

    def range(self, url: str, offset: int, size: int, cache: Path | None, key: str,
              short_ok: bool = False) -> bytes:  # fmt: skip
        """Bytes [offset, offset + size) of `url` (cache first)."""
        path = cache / f"{key}.bin" if cache is not None else None
        data = self._cached(path)
        if data is not None:
            return data
        req = urllib.request.Request(url, headers={
            "User-Agent": USER_AGENT, "Range": f"bytes={offset}-{offset + size - 1}"})  # fmt: skip
        data = self._get(req)
        if len(data) > size:  # a server that ignored the Range header: never cache a whole tile
            raise LidarError("the lidar server does not answer range requests")
        if len(data) < size and not short_ok:
            raise LidarError(f"short read from the lidar server ({len(data)} of {size} bytes)")
        self._store(path, data)
        return data

    # -- Tile index ---------------------------------------------------------------------------

    def tiles(self, lonlat_bbox: tuple[float, float, float, float]) -> list[LidarTile]:
        """The newest tile of every 1 km cell meeting the bbox (west, south, east, north)."""
        w, s, e, n = (math.floor(lonlat_bbox[0] * 100) / 100, math.floor(lonlat_bbox[1] * 100)
                      / 100, math.ceil(lonlat_bbox[2] * 100) / 100,
                      math.ceil(lonlat_bbox[3] * 100) / 100)  # fmt: skip
        q = urllib.parse.urlencode({
            "f": "json", "geometry": f"{w},{s},{e},{n}", "geometryType": "esriGeometryEnvelope",
            "inSR": "4326", "spatialRel": "esriSpatialRelIntersects", "returnGeometry": "false",
            "outFields": "FederalTileName,Project,Download", "resultRecordCount": "2000",
        })  # fmt: skip
        url = f"{self.index_url}/query?{q}"
        path = None
        if self.cache is not None:
            path = self.cache / "index" / (hashlib.sha1(url.encode()).hexdigest() + ".json")
        raw = self._cached(path)
        if raw is None:
            raw = self._get(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}))
            try:
                data = json.loads(raw)
            except ValueError as e:
                raise LidarError(f"lidar tile index: not JSON ({e})") from None
            if "error" in data:
                raise LidarError(f"lidar tile index: {data['error']}")
            self._store(path, raw)
        else:
            data = json.loads(raw)
        return choose_tiles(parse_index(data))

    # -- Points -------------------------------------------------------------------------------

    def points(self, areas: Sequence[tuple[shapely.Geometry, int]]) -> LidarPoints:
        """Every point within the XZ `areas`, each (polygon, max octree level) read to its
        level (a point inside several areas is returned once), all tiles together."""
        parts = list(self.iter_tiles(areas))
        if not parts:
            return LidarPoints.empty()
        return LidarPoints(
            xz=np.concatenate([p.xz for p in parts]),
            y=np.concatenate([p.y for p in parts]),
            cls=np.concatenate([p.cls for p in parts]),
            tile=np.concatenate([np.full(len(p), k, np.int16) for k, p in enumerate(parts)]),
            tiles=[p.tiles[0] for p in parts],
            tile_classes=[p.tile_classes[0] for p in parts],
            intensity=np.concatenate([p.intensity for p in parts]),
        )

    def iter_tiles(self, areas: Sequence[tuple[shapely.Geometry, int]]):
        """`points`, one `LidarPoints` per tile (less memory). Raises `LidarNoCoverage` when no
        tile covers the areas, `LidarError` when the data cannot be had."""
        import shapely

        if not areas:
            return
        union = shapely.union_all([a for a, _ in areas])
        x0, z0, x1, z1 = union.bounds
        lon, lat = self.projection.to_lonlat(np.array([x0, x1, x0, x1]),
                                             -np.array([z0, z0, z1, z1]))  # fmt: skip
        tiles = self.tiles((float(np.min(lon)), float(np.min(lat)), float(np.max(lon)),
                            float(np.max(lat))))  # fmt: skip
        if not tiles:
            raise LidarNoCoverage("no lidar point cloud covers this route")
        n = 0
        for tile in tiles:
            got = self._tile_points(tile, areas, union)
            if got is None:
                continue
            xz, y, cls, seen, light = got
            n += 1
            yield LidarPoints(xz, y, cls, np.zeros(len(y), np.int16), [tile], [seen], light)
        if n == 0:
            raise LidarNoCoverage("no lidar point cloud covers this route")

    def _wanted(self, tile: LidarTile, areas, union):
        """The octree nodes of a tile the areas need: (reader, to_xz, prepared areas, nodes, the
        tile's cache folder), or None when it holds nothing there."""
        import shapely
        from laspy import CopcReader
        from laspy.copc import load_octree_for_query
        from rasterio.crs import CRS

        cache = self.cache / "copc" / tile.name if self.cache is not None else None
        stream = _Stream(self, tile.url, cache)
        try:
            reader = CopcReader(stream, close_fd=False)
        except LidarError:
            raise
        except Exception as e:  # laspy: a broken header or VLR
            raise LidarError(f"lidar tile {tile.name}: {e}") from None
        hdr = reader.header
        wkt = next((v.string for v in hdr.vlrs if getattr(v, "record_id", 0) == 2112), None)
        crs = CRS.from_wkt(wkt) if wkt else CRS.from_epsg(_UTM_EPSG.get(tile.zone, 2958))
        bx0, by0 = float(hdr.mins[0]) - 10.0, float(hdr.mins[1]) - 10.0
        bx1, by1 = float(hdr.maxs[0]) + 10.0, float(hdr.maxs[1]) + 10.0
        to_xz = _xz_fit(crs, (bx0, by0, bx1, by1), self.projection)
        corners = to_xz(np.array([bx0, bx1, bx1, bx0]), np.array([by0, by0, by1, by1]))
        if not shapely.intersects(shapely.Polygon(corners), union):
            return None
        nodes = load_octree_for_query(stream, reader.copc_info, reader.root_page)
        prepared = [(a, lv) for a, lv in areas]
        for a, _ in prepared:
            shapely.prepare(a)
        want = []
        for node in nodes:
            if node.point_count <= 0 or node.byte_size <= 0:
                continue
            b = node.bounds
            sq = shapely.Polygon(
                to_xz(
                    np.array([b.mins[0], b.maxs[0], b.maxs[0], b.mins[0]]),
                    np.array([b.mins[1], b.mins[1], b.maxs[1], b.maxs[1]]),
                )
            )
            if any(node.key.level <= lv and shapely.intersects(a, sq) for a, lv in prepared):
                want.append(node)
        return (reader, to_xz, prepared, want, cache) if want else None

    @staticmethod
    def _node_name(node) -> str:
        return f"n{node.key.level}_{node.key.x}_{node.key.y}_{node.key.z}"

    def download(self, tile: LidarTile, areas: Sequence[tuple[shapely.Geometry, int]],
                 stop: Callable[[], bool] = lambda: False) -> None:  # fmt: skip
        """Put what `iter_tiles` would read of this tile into the cache, without reading it."""
        import shapely

        found = self._wanted(tile, areas, shapely.union_all([a for a, _ in areas]))
        if found is None or self.cache is None:
            return
        *_, want, cache = found

        def fetch(node) -> None:
            name = self._node_name(node)
            if not stop() and not (cache / f"{name}.bin").is_file():
                self.range(tile.url, node.offset, node.byte_size, cache, name)

        with pool(max(1, self.workers)) as ex:
            list(ex.map(fetch, want))

    def _tile_points(self, tile: LidarTile, areas, union):
        import lazrs
        import shapely
        from laspy import DecompressionSelection
        from laspy.point.record import PackedPointRecord

        found = self._wanted(tile, areas, union)
        if found is None:
            return None
        reader, to_xz, prepared, want, cache = found
        hdr = reader.header

        def fetch(node) -> bytes:
            return self.range(
                tile.url, node.offset, node.byte_size, cache, self._node_name(node)
            )

        with pool(max(1, self.workers)) as ex:
            blobs = list(ex.map(fetch, want))
        sel = (DecompressionSelection.XY_RETURNS_CHANNEL | DecompressionSelection.Z
               | DecompressionSelection.CLASSIFICATION
               | DecompressionSelection.INTENSITY).to_lazrs()  # fmt: skip
        fmt = hdr.point_format
        out_xz, out_y, out_c, out_i = [], [], [], []
        seen: set[int] = set()
        for node, blob in zip(want, blobs, strict=True):
            buf = np.zeros(node.point_count * fmt.size, np.uint8)
            try:
                lazrs.decompress_points_with_chunk_table(
                    blob, reader.laszip_vlr.record_data, buf,
                    [(node.point_count, node.byte_size)], sel,
                )  # fmt: skip
            except Exception as e:  # lazrs.LazrsError
                raise LidarError(f"lidar tile {tile.name}: {e}") from None
            rec = PackedPointRecord.from_buffer(buf, fmt)
            x = rec["X"] * hdr.scales[0] + hdr.offsets[0]
            y = rec["Y"] * hdr.scales[1] + hdr.offsets[1]
            z = (rec["Z"] * hdr.scales[2] + hdr.offsets[2]).astype(np.float32)
            c = np.asarray(rec["classification"], np.uint8)
            seen.update(int(v) for v in np.unique(c))
            xz = to_xz(np.asarray(x, np.float64), np.asarray(y, np.float64))
            keep = np.zeros(len(xz), bool)
            for a, lv in prepared:
                if node.key.level <= lv:
                    keep |= shapely.contains_xy(a, xz[:, 0], xz[:, 1])
            out_xz.append(xz[keep])
            out_y.append(z[keep])
            out_c.append(c[keep])
            out_i.append(np.asarray(rec["intensity"], np.uint16)[keep])
        return (np.concatenate(out_xz), np.concatenate(out_y), np.concatenate(out_c),
                frozenset(seen), np.concatenate(out_i))  # fmt: skip


# NAD83(CSRS) / UTM zones (when a tile carries no WKT).
_UTM_EPSG = {14: 3158, 15: 3159, 16: 3160, 17: 2958, 18: 2959}
