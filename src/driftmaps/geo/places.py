"""Recognized places near a route, from OSM: sports pitches, running tracks, parking lots (with
their aisles), bus stops, ponds and playgrounds, for `geometry.places`.

One Overpass `around:` query along the (simplified) route line, cached like
`geo.street_features` (same mirrors and retry policy, `<cache>/overpass/<sha256(query)>.json.gz`):

- areas within `AROUND_M` of the line: `leisure=pitch|track|playground` ways and multipolygon
  relations (a playground mapped as a node too), `amenity=parking` (surface lots: not
  `parking=underground|multi-storey|rooftop`), `natural=water` (not rivers, canals or
  streams) and `landuse=basin` (stormwater ponds);
- `service=parking_aisle` ways within the same distance (the stall rows follow them);
- bus stops within `STOP_AROUND_M`: `highway=bus_stop` nodes and `public_transport=platform`
  nodes with `bus=yes`.

Not in the offline region database (`geo.offline`, FORMAT 3): it keeps roads, buildings,
barriers, deep water and street furniture only. Adding these tags would bump its FORMAT and make
every user rebuild their ~1 GB Ontario download, for a feature that is a nicety: places come
from Overpass (once per route, then the cache) and a build without them (offline, no cache, all
mirrors down) still succeeds, without places (`PlacesUnavailable`, the caller warns).

OSM data is (c) OpenStreetMap contributors, ODbL 1.0 (`overpass.OSM_ATTRIBUTION`).
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import shapely

from driftmaps.geo.barriers import _fmt, _simplified_latlon
from driftmaps.geo.overpass import (
    OverpassError,
    _cache_path,
    default_cache_dir,
    post_query,
    query_cache_key,
)

__all__ = [
    "AROUND_M",
    "STOP_AROUND_M",
    "OsmArea",
    "OsmPath",
    "OsmPoint",
    "Places",
    "PlacesUnavailable",
    "area_kind",
    "build_places_query",
    "fetch_places",
    "parse_places",
]

AROUND_M = 220.0  # areas this close to the route line (seen from the road; buildings: 300 m)
STOP_AROUND_M = 35.0  # bus stops stand at the curb
LEISURE = ("pitch", "track", "playground")
NOT_SURFACE_PARKING = ("underground", "multi-storey", "rooftop", "garage", "carports")
NOT_STANDING_WATER = ("river", "canal", "stream", "ditch", "drain", "rapids", "wastewater")


class PlacesUnavailable(OverpassError):
    """No place data for this route (offline without a cached copy, or every mirror failed)."""


def area_kind(tags: Mapping[str, str]) -> str | None:
    """The place kind of an OSM area's tags: pitch, track, playground, parking or water."""
    leisure = tags.get("leisure")
    if leisure in LEISURE:
        return leisure
    if tags.get("amenity") == "parking":
        if tags.get("parking", "surface") in NOT_SURFACE_PARKING or tags.get("building"):
            return None
        return "parking"
    if tags.get("natural") == "water" or tags.get("landuse") == "basin":
        if tags.get("water") in NOT_STANDING_WATER or tags.get("waterway"):
            return None
        if tags.get("intermittent") == "yes" or tags.get("seasonal") == "yes":
            return None  # a dry basin most of the year
        return "water"
    return None


def is_bus_stop(tags: Mapping[str, str]) -> bool:
    if tags.get("highway") == "bus_stop":
        return True
    return tags.get("public_transport") == "platform" and tags.get("bus") == "yes"


@dataclass(frozen=True)
class OsmArea:
    """One place polygon: `outer` (N, 2) lon/lat ring (closed or not), `inners` its holes."""

    id: int  # way id, or -relation id
    kind: str
    outer: np.ndarray
    tags: dict[str, str]
    inners: tuple[np.ndarray, ...] = ()


@dataclass(frozen=True)
class OsmPoint:
    id: int
    lon: float
    lat: float
    tags: dict[str, str]


@dataclass(frozen=True)
class OsmPath:
    """An open or closed line (parking aisles; a running track mapped as its line)."""

    id: int
    lonlat: np.ndarray
    tags: dict[str, str]


@dataclass(frozen=True)
class Places:
    areas: tuple[OsmArea, ...] = ()
    points: tuple[OsmPoint, ...] = ()  # bus stops, playground nodes
    aisles: tuple[OsmPath, ...] = ()
    tracks: tuple[OsmPath, ...] = ()  # leisure=track mapped as an open line
    osm_base: str | None = None
    counts: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.areas) + len(self.points) + len(self.aisles) + len(self.tracks)


def build_places_query(
    route_latlon: Sequence[tuple[float, float]] | npt.ArrayLike,
    around_m: float = AROUND_M,
    stop_around_m: float = STOP_AROUND_M,
    timeout_s: int = 90,
) -> str:
    """Overpass QL for the place areas, aisles and bus stops near the (lat, lon) route line."""
    pts = np.asarray(route_latlon, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("need at least one route point")
    coords = ",".join(f"{_fmt(lat)},{_fmt(lon)}" for lat, lon in pts)
    near = f"(around:{_fmt(around_m)},{coords})"
    stop = f"(around:{_fmt(stop_around_m)},{coords})"
    lei = "^(" + "|".join(LEISURE) + ")$"
    return (
        f"[out:json][timeout:{int(timeout_s)}];\n"
        "(\n"
        f'  way["leisure"~"{lei}"]{near};\n'
        f'  relation["leisure"~"{lei}"]["type"="multipolygon"]{near};\n'
        f'  node["leisure"="playground"]{near};\n'
        f'  way["amenity"="parking"]{near};\n'
        f'  relation["amenity"="parking"]["type"="multipolygon"]{near};\n'
        f'  way["service"="parking_aisle"]{near};\n'
        f'  way["natural"="water"]{near};\n'
        f'  relation["natural"="water"]["type"="multipolygon"]{near};\n'
        f'  way["landuse"="basin"]{near};\n'
        f'  node["highway"="bus_stop"]{stop};\n'
        f'  node["public_transport"="platform"]["bus"="yes"]{stop};\n'
        ");\n"
        "out body geom;\n"
    )


def _ring(geom) -> np.ndarray | None:
    pts = [g for g in (geom or []) if g is not None]
    if len(pts) < 2:
        return None
    return np.array([[g["lon"], g["lat"]] for g in pts], np.float64)


def _closed(ll: np.ndarray) -> bool:
    return len(ll) >= 4 and bool(np.allclose(ll[0], ll[-1], atol=1e-9))


def _relation_rings(members) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The relation's outer and inner rings, joined from their member ways."""
    lines: dict[str, list] = {"outer": [], "inner": []}
    for m in members or []:
        if m.get("type") != "way":
            continue
        ll = _ring(m.get("geometry"))
        if ll is None:
            continue
        lines["inner" if m.get("role") == "inner" else "outer"].append(shapely.LineString(ll))
    out: dict[str, list[np.ndarray]] = {"outer": [], "inner": []}
    for role, ls in lines.items():
        if not ls:
            continue
        for poly in shapely.get_parts(shapely.polygonize(ls)):
            if poly.area > 0:
                out[role].append(np.asarray(poly.exterior.coords))
    return out["outer"], out["inner"]


def parse_places(payload: bytes | str | Mapping) -> Places:
    """Overpass JSON -> Places (each list sorted by id)."""
    if isinstance(payload, bytes | str):
        try:
            payload = json.loads(payload)
        except ValueError as exc:
            raise OverpassError(f"not an Overpass JSON response: {exc}") from exc
    if not isinstance(payload, Mapping) or "elements" not in payload:
        raise OverpassError("not an Overpass JSON response (no 'elements')")
    remark = payload.get("remark")
    if remark and "error" in str(remark).lower():
        raise OverpassError(f"Overpass reported: {remark}")
    areas: dict[int, list[OsmArea]] = {}
    points: dict[int, OsmPoint] = {}
    aisles: dict[int, OsmPath] = {}
    tracks: dict[int, OsmPath] = {}
    for el in payload["elements"]:
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        typ = el.get("type")
        if typ == "node" and "lat" in el and "lon" in el:
            if is_bus_stop(tags) or tags.get("leisure") == "playground":
                nid = int(el["id"])
                points[nid] = OsmPoint(nid, float(el["lon"]), float(el["lat"]), tags)
            continue
        if typ == "way":
            ll = _ring(el.get("geometry"))
            if ll is None:
                continue
            wid = int(el["id"])
            if tags.get("service") == "parking_aisle" and tags.get("highway") == "service":
                aisles[wid] = OsmPath(wid, ll, tags)
                continue
            kind = area_kind(tags)
            if kind is None:
                continue
            if _closed(ll):
                areas[wid] = [OsmArea(wid, kind, ll, tags)]
            elif kind == "track":
                tracks[wid] = OsmPath(wid, ll, tags)
        elif typ == "relation":
            kind = area_kind(tags)
            if kind is None:
                continue
            outers, inners = _relation_rings(el.get("members"))
            rid = -int(el["id"])
            polys = [shapely.Polygon(o) for o in outers]
            holes = [shapely.Polygon(i) for i in inners]
            got = []
            for o, poly in zip(outers, polys, strict=True):
                mine = tuple(i for i, h in zip(inners, holes, strict=True) if poly.contains(h))
                got.append(OsmArea(rid, kind, o, tags, mine))
            if got:
                areas[rid] = got
    flat = tuple(a for k in sorted(areas) for a in areas[k])
    counts: dict[str, int] = {}
    for a in flat:
        counts[a.kind] = counts.get(a.kind, 0) + 1
    stops = sum(1 for p in points.values() if is_bus_stop(p.tags))
    if stops:
        counts["bus_stop"] = stops
    if aisles:
        counts["parking_aisle"] = len(aisles)
    osm_base = (payload.get("osm3s") or {}).get("timestamp_osm_base")
    return Places(
        flat,
        tuple(points[k] for k in sorted(points)),
        tuple(aisles[k] for k in sorted(aisles)),
        tuple(tracks[k] for k in sorted(tracks)),
        osm_base,
        counts,
    )


def fetch_places(
    route_lonlat: npt.ArrayLike,
    *,
    cache_dir: Path | str | None = None,
    around_m: float = AROUND_M,
    stop_around_m: float = STOP_AROUND_M,
    simplify_m: float = 10.0,
    mirrors: Sequence[str] | None = None,
    refresh: bool = False,
    offline: bool = False,
    **post_kwargs,
) -> Places:
    """Place areas, aisles and bus stops near the (N, 2) lon/lat route line, from the cache or
    Overpass. Raises `PlacesUnavailable` (an `OverpassError`) when neither can answer."""
    ll = np.asarray(route_lonlat, dtype=np.float64).reshape(-1, 2)
    line = _simplified_latlon(ll, simplify_m)
    pad = max(simplify_m, 0.0)
    query = build_places_query(line, around_m + pad, stop_around_m + pad)
    key = query_cache_key(query)
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    path = _cache_path(cache, key)
    if not refresh and path.is_file():
        try:
            return parse_places(gzip.decompress(path.read_bytes()))
        except (OSError, OverpassError):
            pass  # corrupt cache entry: refetch
    if offline:
        raise PlacesUnavailable(f"no cached Overpass place data for this route (key {key[:12]}...)")
    try:
        body = post_query(query, mirrors, **post_kwargs)
    except OverpassError as e:
        raise PlacesUnavailable(str(e)) from e
    places = parse_places(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(body, mtime=0))
    tmp.replace(path)
    return places
