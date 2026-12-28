"""Municipal sidewalk lines (open data), cached: where a town says its sidewalks are.

- **Oakville** (`OAKVILLE_SIDEWALKS`): the Town's Sidewalks layer (23,452 lines; `ASSET_TYPE`
  Sidewalk / Multi-use / Road Crossing; `SURFACE_TYPE` Asphalt / Concrete), Open Government
  Licence - Town of Oakville: free to use with the attribution line below.
- **Burlington** (`BURLINGTON_SIDEWALKS`): the City's Pedestrian Network (4,828 lines, mostly
  1.5 m), under the City's Open Data Terms of Use, which are revocable: used only when the
  build's Burlington switch is on (the same one as its buildings), and the terms travel with
  the data (LICENSE-DATA.txt).

`fetch_sidewalks(src, boxes)` returns the lines (lon/lat) touching the boxes, cached per box
under `<cache>/sidewalks/<source>/`; `offline=True` reads only the cache. Only lines that are
sidewalks or multi-use paths are kept (road crossings are left out). The paths paved for
bicycles (asphalt) are told apart: `fetch_sidewalks(..., paths=[])` collects them.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely

from driftmaps.geo.building_sources import BURLINGTON_TERMS_URL, SourceError, _get_json
from driftmaps.geo.overpass import default_cache_dir

__all__ = [
    "BURLINGTON_SIDEWALKS",
    "OAKVILLE_SIDEWALKS",
    "SIDEWALK_SOURCES",
    "SidewalkSource",
    "fetch_sidewalks",
]

CACHE_VERSION = 3
TWIN_DEG = 4.0 / 111_320.0  # a sidewalk runs beside a path this close to it
Box = tuple[float, float, float, float]  # west, south, east, north (degrees)


@dataclass(frozen=True)
class SidewalkSource:
    name: str
    title: str
    url: str  # the layer (".../MapServer/23")
    bbox: Box  # the layer's extent: boxes outside it are not queried
    attribution: str
    where: str = "1=1"
    out_fields: tuple[str, ...] = ("OBJECTID",)
    keep: Callable[[Mapping[str, object]], bool] | None = None
    # 1: a path of asphalt, for bicycles too; 2: such a path, said to be of concrete.
    path: Callable[[Mapping[str, object]], int] | None = None
    page_size: int = 1000


def _oakville_keep(attrs: Mapping[str, object]) -> bool:
    return str(attrs.get("ASSET_TYPE") or "") in ("Sidewalk", "Multi-use")


def _oakville_path(attrs: Mapping[str, object]) -> int:
    if attrs.get("ASSET_TYPE") != "Multi-use":
        return 0
    return 1 if attrs.get("SURFACE_TYPE") == "Asphalt" else 2


def _has_twin(line: np.ndarray, walks: shapely.STRtree, scale: np.ndarray) -> bool:
    """Whether a sidewalk runs along most of `line` (lon/lat; `scale` as in `walks`). Beside
    a sidewalk of its own a path is asphalt, whatever the town's table says (Third Line, by the
    photo and the user)."""
    ln = shapely.LineString(line * scale)
    at = shapely.line_interpolate_point(ln, np.linspace(0.05, 0.95, 19), normalized=True)
    hit = walks.query(at, predicate="dwithin", distance=TWIN_DEG)[0]
    return len(np.unique(hit)) >= 12


def _burlington_keep(attrs: Mapping[str, object]) -> bool:
    kind = str(attrs.get("PN_TYPE") or "").lower()
    return not kind or "sidewalk" in kind or "multi" in kind or bool(_burlington_path(attrs))


def _burlington_path(attrs: Mapping[str, object]) -> int:
    return int("asphalt" in str(attrs.get("PN_TYPE") or "").lower())


OAKVILLE_SIDEWALKS = SidewalkSource(
    name="oakville",
    title="Town of Oakville Sidewalks",
    url=("https://maps.oakville.ca/oakgis/rest/services/ArcGISOnline/AGO_OpenData/MapServer/23"),
    bbox=(-79.8133, 43.3707, -79.6247, 43.5284),
    attribution=(
        "Sidewalks: contains information licensed under the Open Government Licence - Town of "
        "Oakville (https://www.oakville.ca/getmedia/3cb7902a-2220-433e-8aed-24f326b745b9/"
        "town-hall-oakville-open-data-licence.pdf)."
    ),
    out_fields=("OBJECTID", "ASSET_TYPE", "SURFACE_TYPE"),
    keep=_oakville_keep,
    path=_oakville_path,
)
BURLINGTON_SIDEWALKS = SidewalkSource(
    name="burlington",
    title="City of Burlington Pedestrian Network",
    url="https://mapping.burlington.ca/arcgisweb/rest/services/COB/RoadStructures/MapServer/40",
    bbox=(-79.9584, 43.2857, -79.7229, 43.4742),
    attribution=(
        "Sidewalks: contains City of Burlington data, used under the City of Burlington Open "
        f"Data Terms of Use: {BURLINGTON_TERMS_URL} . These terms apply to anyone receiving "
        "this data, and the City may change or revoke them."
    ),
    out_fields=("OBJECTID", "PN_TYPE"),
    keep=_burlington_keep,
    path=_burlington_path,
)
SIDEWALK_SOURCES: dict[str, SidewalkSource] = {
    s.name: s for s in (OAKVILLE_SIDEWALKS, BURLINGTON_SIDEWALKS)
}


def _round_box(box: Box) -> Box:
    w, s, e, n = box
    return (
        math.floor(w * 1e3) / 1e3,
        math.floor(s * 1e3) / 1e3,
        math.ceil(e * 1e3) / 1e3,
        math.ceil(n * 1e3) / 1e3,
    )


def _cache_path(cache_dir: Path | str | None, src: SidewalkSource, box: Box) -> Path:
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    key = f"v{CACHE_VERSION}|{src.url}|{src.where}|{box}"
    return cache / "sidewalks" / src.name / f"{hashlib.sha256(key.encode()).hexdigest()}.json.gz"


def _touch(a: Box, b: Box) -> bool:
    return a[0] <= b[2] and a[2] >= b[0] and a[1] <= b[3] and a[3] >= b[1]


def fetch_sidewalks(
    src: SidewalkSource,
    boxes: Sequence[Box],
    *,
    cache_dir: Path | str | None = None,
    offline: bool = False,
    get_json: Callable[[str, Mapping[str, object]], dict] = _get_json,
    paths: list[np.ndarray] | None = None,
) -> list[np.ndarray]:
    """The source's sidewalk lines ((K, 2) lon/lat each) touching any of the boxes, each once;
    the asphalt multi-use paths go to `paths` instead when it is given.
    Raises `SourceError` when a box can be had neither from the cache nor the server."""
    found: dict[str, np.ndarray] = {}
    kinds: dict[str, int] = {}
    for box in boxes:
        if not _touch(box, src.bbox):
            continue
        rb = _round_box(box)
        path = _cache_path(cache_dir, src, rb)
        rows = None
        try:
            rows = json.loads(gzip.decompress(path.read_bytes()))
        except (OSError, ValueError, EOFError):
            rows = None
        if rows is None:
            if offline:
                raise SourceError(f"{src.title} for this area are not cached (offline)")
            rows = []
            offset = 0
            while True:
                data = get_json(src.url + "/query", {
                    "where": src.where,
                    "geometry": ",".join(f"{v:.6f}" for v in rb),
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": 4326,
                    "spatialRel": "esriSpatialRelIntersects",
                    "outFields": ",".join(src.out_fields),
                    "returnGeometry": "true",
                    "outSR": 4326,
                    "geometryPrecision": 7,
                    "orderByFields": src.out_fields[0],
                    "resultOffset": offset,
                    "resultRecordCount": src.page_size,
                    "f": "json",
                })  # fmt: skip
                feats = data.get("features") or []
                for f in feats:
                    attrs = f.get("attributes") or {}
                    if src.keep is not None and not src.keep(attrs):
                        continue
                    oid = str(attrs.get("OBJECTID", len(rows)))
                    paved = src.path(attrs) if src.path is not None else 0
                    for k, p in enumerate((f.get("geometry") or {}).get("paths") or []):
                        if len(p) >= 2:
                            pts = [[round(x, 7), round(y, 7)] for x, y in p]
                            rows.append([f"{oid}.{k}", pts, paved])
                offset += len(feats)
                if not feats or not data.get("exceededTransferLimit"):
                    break
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(json.dumps(rows).encode(), mtime=0))
            tmp.replace(path)
        for key, pts, paved in rows:
            found.setdefault(key, np.asarray(pts, np.float64))
            kinds[key] = paved
    if paths is None:
        return [found[k] for k in sorted(found)]
    k_xy = np.array([math.cos(math.radians(0.5 * (src.bbox[1] + src.bbox[3]))), 1.0])
    walks = shapely.STRtree([shapely.LineString(found[k] * k_xy) for k in found if not kinds[k]])
    asphalt = {k for k, kind in kinds.items()
               if kind == 1 or (kind == 2 and _has_twin(found[k], walks, k_xy))}  # fmt: skip
    paths += [found[k] for k in sorted(asphalt)]
    return [found[k] for k in sorted(found) if k not in asphalt]
