"""A small real piece of a town for tests: Walkers Line at Constable Henshaw Boulevard in
Burlington, Ontario, a divided road with a signalised junction and houses round it.

`options(cache_dir)` gives build options that read everything from `fixtures/town/` (sources
and licences: fixtures/README.md) and nothing from the network."""

from __future__ import annotations

import gzip
import json
import lzma
import warnings
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

from driftmaps.build import BuildOptions
from driftmaps.elevation.sources import CogSource, SourceInfo
from driftmaps.geo.aerial import AerialSource
from driftmaps.geo.barriers import parse_barriers, parse_roadside
from driftmaps.geo.buildings import parse_buildings
from driftmaps.geo.lidar import LidarNoCoverage, LidarPoints, LidarTile
from driftmaps.geo.overpass import parse_network, parse_overpass
from driftmaps.geo.places import parse_places
from driftmaps.geo.roadside_osm import parse as parse_fences
from driftmaps.geo.router import Route, route_from_pins
from driftmaps.geo.street_features import parse_street_features
from driftmaps.geometry.curb_scan import BLOCK, CELL_M, GROUND
from driftmaps.geometry.terrain import TerrainOptions

HERE = Path(__file__).resolve().parent / "fixtures" / "town"
PINS = [(43.38795, -79.81800), (43.38975, -79.82040)]
INDEX = json.loads((HERE / "index.json").read_text(encoding="utf-8"))


def _osm() -> dict[str, dict]:
    return json.loads(gzip.decompress((HERE / "osm.json.gz").read_bytes()))


class TownPhoto(AerialSource):
    """Any view of the recorded aerial photo: sharp near the route, coarse farther out, and the
    edge repeated beyond that."""

    def __init__(self) -> None:
        super().__init__(None, offline=True)
        self.photos = []
        for name in ("far", "near"):  # the sharp one is laid over the coarse one
            rgb = Image.open(HERE / f"photo_{name}.jpg")
            nir = Image.open(HERE / f"photo_{name}_nir.jpg").resize(rgb.size)
            img = np.dstack([np.asarray(rgb), np.asarray(nir)])
            self.photos.append((INDEX["photo"][name], INDEX["photo_px"][name], img))

    def have(self, bbox, width, height) -> bool:
        return True

    def fetch(self, bbox, width, height) -> np.ndarray:
        x0, y0, x1, y1 = bbox
        x = x0 + (np.arange(width) + 0.5) * (x1 - x0) / width
        y = y1 - (np.arange(height) + 0.5) * (y1 - y0) / height
        out = np.zeros((height, width, 4), np.uint8)
        for k, ((bx0, _, _, by1), px, img) in enumerate(self.photos):
            col, row = np.floor((x - bx0) / px).astype(int), np.floor((by1 - y) / px).astype(int)
            if k == 0:
                col, row = col.clip(0, img.shape[1] - 1), row.clip(0, img.shape[0] - 1)
            c = np.flatnonzero((col >= 0) & (col < img.shape[1]))
            r = np.flatnonzero((row >= 0) & (row < img.shape[0]))
            out[np.ix_(r, c)] = img[np.ix_(row[r], col[c])]
        return out


class TownLidar:
    """The recorded points as a `LidarReader`. They are kept in the build's own frame, so the
    route must start where it did when they were recorded (`origin` in index.json)."""

    requests = cached = bytes = 0

    def __init__(self) -> None:
        about = INDEX["lidar"]
        n = about["points"]
        raw = np.frombuffer(lzma.decompress((HERE / "lidar.xz").read_bytes()), np.uint8)
        # x, z and y as steps from the point before (low bytes, then high bytes), then classes.
        steps = [raw[2 * k * n : (2 * k + 1) * n].astype(np.int32)
                 + 256 * raw[(2 * k + 1) * n : (2 * k + 2) * n].astype(np.int8).astype(np.int32)
                 for k in range(3)]  # fmt: skip
        x, z, y = (np.cumsum(s, dtype=np.int64) * about["step_m"] for s in steps)
        self.xz, self.y, self.cls = np.stack([x, z], 1), y.astype(np.float32), raw[6 * n :]
        self.tile = LidarTile(about["tile"], "", about["project"], about["date"], about["zone"],
                              about["e100"], about["n100"])  # fmt: skip
        self.classes = frozenset(about["classes"])
        self.curbs = self._curbs()

    def _curbs(self) -> dict[tuple[int, int], tuple]:
        """Per block of `curb_scan`: the ground (x and z, height, light) in its cells."""
        about, size = INDEX["curbs"], BLOCK * CELL_M
        keys = [tuple(map(int, k.split(","))) for k in about["blocks"].split()]
        raw = np.frombuffer(lzma.decompress((HERE / "curbs.xz").read_bytes()), np.uint8)
        n, m = about["points"], len(keys) * BLOCK * BLOCK // 8
        there = np.unpackbits(raw[:m]).astype(bool).reshape(len(keys), BLOCK, BLOCK)
        step = raw[m : m + n].astype(int) + 256 * raw[m + n : m + 2 * n].astype(np.int8).astype(int)
        light, out, a = raw[m + 2 * n :].astype(np.uint16) * 257, {}, 0
        for key, cells in zip(keys, there, strict=True):
            j, i = np.nonzero(cells)
            b = a + len(i)
            xz = np.stack([key[0] * size + (i + 0.5) * CELL_M, key[1] * size + (j + 0.5) * CELL_M])
            y = np.cumsum(step[a:b]) * about["step_m"]
            out[key], a = (xz.T, y.astype(np.float32), light[a:b]), b
        return out

    def points(self, areas):
        """What `CurbScan` asks for, whole blocks of it: the ground at every cell of its grid."""
        size = BLOCK * CELL_M
        got = [v for (i, j), v in self.curbs.items()
               if any(a.contains(shapely.Point((i + 0.5) * size, (j + 0.5) * size))
                      for a, _ in areas)]  # fmt: skip
        if not got:
            raise LidarNoCoverage("nothing recorded here")
        xz, y, light = (np.concatenate(v) for v in zip(*got, strict=True))
        return LidarPoints(xz, y, np.full(len(y), GROUND, np.uint8), np.zeros(len(y), np.int16),
                           [self.tile], [self.classes], light)  # fmt: skip

    def iter_tiles(self, areas):
        inside = np.zeros(len(self.y), bool)
        for area, _ in areas:
            shapely.prepare(area)
            inside |= shapely.contains_xy(area, self.xz[:, 0], self.xz[:, 1])
        yield LidarPoints(self.xz[inside], self.y[inside], self.cls[inside],
                          np.zeros(int(inside.sum()), np.int16), [self.tile],
                          [self.classes])  # fmt: skip


def route() -> Route:
    return route_from_pins(PINS, osm=parse_overpass(_osm()["corridor"]))


def options(cache_dir: Path) -> BuildOptions:
    osm = _osm()
    dem = SourceInfo("town", "NRCan HRDEM (2 m test window)", 2.0, "DTM", "OGL-Canada-2.0",
                     "Contains information licensed under the Open Government Licence - Canada.",
                     )  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Pillow and numpy notes about the pictures
        photo = TownPhoto()
    return BuildOptions(
        name="Town piece", track_id="town_piece", cache_dir=cache_dir, offline=True,
        run_off_m=60.0, debug_png=False, terrain=TerrainOptions(rings=((25.0, 2.0), (150.0, 5.0))),
        elevation_sources={"town": CogSource(dem, str(HERE / "hrdem_2m.tif"))},
        elevation_chain=["town"],
        osm_network=parse_network(osm["network"]), osm_barriers=parse_barriers(osm["barriers"]),
        roadside_features=parse_roadside(osm["roadside"]), osm_places=parse_places(osm["places"]),
        street_features=parse_street_features(osm["street"]),
        roadside_osm=parse_fences(osm["fences"]),
        building_footprints=parse_buildings(osm["buildings"]),
        aerial_source=photo, lidar_reader=TownLidar(),
        # Beyond the lidar: nothing known. (The live sources ask a server.)
        canopy_source=lambda projection: lambda xz: np.full(len(xz), np.nan),
        landcover_source=lambda projection: lambda xz: np.zeros(len(xz), int),
        mapillary=False, municipal_buildings=(), municipal_sidewalks=False,
        microsoft_buildings=False, nrcan_buildings=False,
    )  # fmt: skip
