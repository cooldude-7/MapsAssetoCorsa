"""Water near a route, from OSM: lakes, harbours, rivers, creeks, canals and ponds, and what
their shores are made of, for `geometry.water`.

One Overpass query along the (simplified) route line, cached like `geo.places`:

- areas (`natural=water|bay`, `waterway=riverbank|dock`, `landuse=basin|reservoir`): ways within
  `AROUND_M`, multipolygon relations (a big lake, a river) within `BIG_AROUND_M`;
- the lines of open waterways (`waterway=river|stream|canal|ditch|drain`), not those in a pipe;
- shores: `natural=beach|sand|shingle`, `man_made=breakwater|groyne|quay|dyke|pier`,
  `leisure=marina`.

Whether a creek's line or a basin really shows water is for the photo and the lidar to say
(`geometry.water`). OSM data is (c) OpenStreetMap contributors, ODbL 1.0.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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
from driftmaps.geo.places import OsmArea, OsmPath, _closed, _relation_rings, _ring

__all__ = ["OsmWater", "WaterUnavailable", "build_water_query", "fetch_water", "parse_water",
           "water_kind"]  # fmt: skip

AROUND_M = 450.0  # ponds, creeks and shores this close to the route
BIG_AROUND_M = 1500.0  # lakes and rivers mapped as relations: as far as the ground is drawn
SIMPLIFY_M = 40.0
LINES = ("river", "stream", "canal", "ditch", "drain")
SHORES = ("breakwater", "groyne", "quay", "dyke", "pier")
NOT_WATER = ("wastewater", "stream_pool", "fish_pass", "lock_gate", "cooling")


class WaterUnavailable(OverpassError):
    """No water data for this route (offline without a cached copy, or every mirror failed)."""


@dataclass(frozen=True)
class OsmWater:
    areas: tuple[OsmArea, ...] = ()  # kind: lake, harbour, river, creek, pond
    lines: tuple[OsmPath, ...] = ()  # open waterways, in the direction they flow
    shores: tuple[OsmPath, ...] = ()  # beaches, breakwaters, quays, marinas (open or closed)

    def __len__(self) -> int:
        return len(self.areas) + len(self.lines)


def water_kind(tags: Mapping[str, str]) -> str | None:
    """The kind of water an OSM area's tags mean, None for anything else."""
    water, way = tags.get("water", ""), tags.get("waterway", "")
    if water in NOT_WATER or tags.get("basin") in ("waste_water", "wastewater"):
        return None
    if tags.get("intermittent") == "yes" or tags.get("seasonal") == "yes":
        return None  # dry most of the year
    if tags.get("covered") == "yes" or tags.get("tunnel", "no") != "no":
        return None
    natural, use = tags.get("natural"), tags.get("landuse")
    if not (natural in ("water", "bay") or way in ("riverbank", "dock", "river", "canal")
            or use in ("basin", "reservoir")):  # fmt: skip
        return None
    if water in ("harbour", "dock", "marina") or way == "dock" or tags.get("harbour") == "yes":
        return "harbour"
    if water in ("river", "canal", "rapids", "lock", "oxbow") or way in ("riverbank", "river",
                                                                         "canal"):  # fmt: skip
        return "river"
    if water in ("stream", "ditch", "drain"):
        return "creek"
    if water in ("lake", "reservoir", "lagoon") or natural == "bay" or use == "reservoir":
        return "lake"
    return "pond"


def line_kind(tags: Mapping[str, str]) -> str | None:
    """The kind of open waterway a line's tags mean (its `waterway` value), None for a buried,
    dry or other one."""
    way = tags.get("waterway")
    if way not in LINES or tags.get("tunnel", "no") != "no" or tags.get("covered") == "yes":
        return None
    if tags.get("location") == "underground" or tags.get("intermittent") == "yes":
        return None
    if tags.get("seasonal", "no") != "no" or tags.get("layer", "0").startswith("-"):
        return None
    return way


def is_shore(tags: Mapping[str, str]) -> bool:
    return (tags.get("natural") in ("beach", "sand", "shingle") or tags.get("man_made") in SHORES
            or tags.get("leisure") == "marina")  # fmt: skip


def build_water_query(
    route_latlon: Sequence[tuple[float, float]] | npt.ArrayLike,
    around_m: float = AROUND_M,
    big_around_m: float = BIG_AROUND_M,
    timeout_s: int = 120,
) -> str:
    """Overpass QL for the water and its shores near the (lat, lon) route line."""
    pts = np.asarray(route_latlon, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("need at least one route point")
    coords = ",".join(f"{_fmt(lat)},{_fmt(lon)}" for lat, lon in pts)
    near, big = (f"(around:{_fmt(d)},{coords})" for d in (around_m, big_around_m))
    ways = "|".join((*LINES, "riverbank", "dock"))
    return (
        f"[out:json][timeout:{int(timeout_s)}];\n"
        "(\n"
        f'  way["natural"~"^(water|bay|beach|sand|shingle)$"]{near};\n'
        f'  relation["natural"~"^(water|bay|beach)$"]["type"="multipolygon"]{big};\n'
        f'  way["waterway"~"^({ways})$"]{near};\n'
        f'  relation["waterway"="riverbank"]["type"="multipolygon"]{big};\n'
        f'  way["landuse"~"^(basin|reservoir)$"]{near};\n'
        f'  way["man_made"~"^({"|".join(SHORES)})$"]{near};\n'
        f'  way["leisure"="marina"]{near};\n'
        ");\n"
        "out body geom;\n"
    )


def parse_water(payload: bytes | str | Mapping) -> OsmWater:
    """Overpass JSON -> OsmWater (each list sorted by id)."""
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
    lines: dict[int, OsmPath] = {}
    shores: dict[int, OsmPath] = {}
    for el in payload["elements"]:
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        typ, oid = el.get("type"), int(el.get("id", 0))
        if typ == "way":
            ll = _ring(el.get("geometry"))
            if ll is None:
                continue
            closed = _closed(ll)
            kind = water_kind(tags) if closed else None
            if is_shore(tags):
                shores[oid] = OsmPath(oid, ll, tags)
            elif kind is not None and tags.get("waterway") not in LINES:
                areas[oid] = [OsmArea(oid, kind, ll, tags)]
            elif line_kind(tags) is not None:
                if closed and tags.get("area") == "yes":
                    areas[oid] = [OsmArea(oid, "river", ll, tags)]
                else:
                    lines[oid] = OsmPath(oid, ll, tags)
        elif typ == "relation":
            kind = water_kind(tags)
            beach = is_shore(tags)
            if kind is None and not beach:
                continue
            outers, inners = _relation_rings(el.get("members"))
            if beach:
                for k, o in enumerate(outers):
                    shores[-oid * 1000 - k] = OsmPath(-oid, o, tags)
                continue
            holes = np.array([shapely.Polygon(i) for i in inners], object)
            got = []
            for o in outers:
                poly = shapely.Polygon(o)
                shapely.prepare(poly)
                mine = np.flatnonzero(shapely.contains(poly, holes)) if len(holes) else ()
                got.append(OsmArea(-oid, kind, o, tags, tuple(inners[k] for k in mine)))
            if got:
                areas[-oid] = got
    return OsmWater(
        tuple(a for k in sorted(areas) for a in areas[k]),
        tuple(lines[k] for k in sorted(lines)),
        tuple(shores[k] for k in sorted(shores)),
    )


def fetch_water(
    route_lonlat: npt.ArrayLike,
    *,
    cache_dir: Path | str | None = None,
    mirrors: Sequence[str] | None = None,
    refresh: bool = False,
    offline: bool = False,
    **post_kwargs,
) -> OsmWater:
    """The water near the (N, 2) lon/lat route line, from the cache or Overpass. Raises
    `WaterUnavailable` (an `OverpassError`) when neither can answer."""
    ll = np.asarray(route_lonlat, dtype=np.float64).reshape(-1, 2)
    query = build_water_query(_simplified_latlon(ll, SIMPLIFY_M), AROUND_M, BIG_AROUND_M)
    key = query_cache_key(query)
    path = _cache_path(Path(cache_dir) if cache_dir is not None else default_cache_dir(), key)
    if not refresh and path.is_file():
        try:
            return parse_water(gzip.decompress(path.read_bytes()))
        except (OSError, OverpassError):
            pass  # corrupt cache entry: refetch
    if offline:
        raise WaterUnavailable(f"no cached Overpass water data for this route (key {key[:12]}...)")
    try:
        body = post_query(query, mirrors, **post_kwargs)
        water = parse_water(body)
    except OverpassError as e:
        raise WaterUnavailable(str(e)) from e
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(body, mtime=0))
    tmp.replace(path)
    return water
