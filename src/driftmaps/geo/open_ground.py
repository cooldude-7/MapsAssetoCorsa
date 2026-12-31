"""The open ground of an area as OSM maps it, for `geometry.open_ground`: footpaths and cycle
paths, parks and gardens, golf courses, swimming pools.

One Overpass query per `roadside_osm.TILE_DEG` tile, cached like the others
(`<cache>/overpass/<sha256(query)>.json.gz`), so a neighbouring route reuses them:

- ways `highway=footway|path|cycleway|pedestrian|steps|bridleway` and `golf=cartpath|path`;
- areas (ways and multipolygons) of `area_kind`: the golf course's greens, tees, fairways,
  bunkers and roughs, swimming pools, flower beds, gardens, sand and beaches, mown grass, meadows,
  paved squares (`highway=pedestrian` areas), parks and golf courses as a whole.

Not in the offline region database (as `geo.places`): without data the ground keeps its photo.
OSM data is (c) OpenStreetMap contributors, ODbL 1.0 (`overpass.OSM_ATTRIBUTION`).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from driftmaps.geo.buildings import _fmt, _read_gz_json, _ring, _write_gz
from driftmaps.geo.overpass import OverpassError, default_cache_dir, post_query, query_cache_key
from driftmaps.geo.places import _relation_rings
from driftmaps.geo.roadside_osm import TILE_DEG, WORKERS, tiles_near
from driftmaps.parallel import pool

__all__ = ["OpenArea", "OpenGround", "OpenPath", "area_kind", "build_query", "fetch_open_ground",
           "parse", "path_kind"]  # fmt: skip

AROUND_M = 220.0  # as the places
PATHS = ("footway", "path", "cycleway", "pedestrian", "steps", "bridleway")
_AREAS = {
    "golf": ("green", "tee", "fairway", "bunker", "rough", "driving_range"),
    "leisure": ("swimming_pool", "garden", "park", "golf_course", "dog_park", "common"),
    "landuse": ("flowerbed", "grass", "meadow", "village_green", "recreation_ground"),
    "natural": ("sand", "beach", "grassland", "heath"),
    "highway": ("pedestrian", "footway"),
    "place": ("square",),
}
_KIND = {
    "swimming_pool": "pool", "garden": "garden", "flowerbed": "flowers", "sand": "sand",
    "beach": "sand", "meadow": "meadow", "grassland": "meadow", "heath": "meadow",
    "grass": "grass", "village_green": "grass", "recreation_ground": "park", "park": "park",
    "common": "park", "dog_park": "park", "golf_course": "golf", "pedestrian": "square",
    "footway": "square", "square": "square", "driving_range": "fairway",
}  # fmt: skip


def area_kind(tags: Mapping[str, str]) -> str | None:
    """What an OSM area is here (module notes), or None."""
    if tags.get("building", "no") != "no" or tags.get("indoor") == "yes":
        return None
    if tags.get("location") in ("indoor", "roof", "underground", "rooftop"):
        return None
    for key, values in _AREAS.items():
        v = tags.get(key)
        if v not in values:
            continue
        if v == "footway" and tags.get("area") != "yes":
            return None
        if v == "square" and tags.get("surface", "") in ("", "grass"):
            return None  # a square on the map can be a lawn: the photo stays
        if v == "garden" and tags.get("access") == "private":
            return None  # somebody's yard
        return _KIND.get(v, v)
    return None


def path_kind(tags: Mapping[str, str]) -> str | None:
    """ "walk" (a sidewalk mapped as its own way), "crossing", "steps", "cart", "path", or None
    for a way that is no path outdoors on the ground."""
    if tags.get("golf") in ("cartpath", "path"):
        return "cart"
    kind = tags.get("highway")
    if kind not in PATHS or tags.get("area") == "yes":
        return None
    if tags.get("tunnel", "no") != "no" or tags.get("indoor", "no") != "no":
        return None
    if tags.get("covered") == "yes" or tags.get("layer", "0").startswith("-"):
        return None
    for key in ("footway", "path", "cycleway"):
        if tags.get(key) in ("crossing", "traffic_island"):
            return "crossing"
        if tags.get(key) == "sidewalk":
            return "walk"
    return "steps" if kind == "steps" else "path"


@dataclass(frozen=True)
class OpenArea:
    id: int  # way id, or -relation id
    kind: str
    outer: np.ndarray  # (N, 2) lon/lat ring
    tags: dict[str, str]
    inners: tuple[np.ndarray, ...] = ()


@dataclass(frozen=True)
class OpenPath:
    id: int
    kind: str
    lonlat: np.ndarray
    tags: dict[str, str]


@dataclass(frozen=True)
class Thing:
    kind: str  # bench, waste_basket, picnic_table
    lon: float
    lat: float
    tags: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class OpenGround:
    areas: tuple[OpenArea, ...] = ()
    paths: tuple[OpenPath, ...] = ()
    counts: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.areas) + len(self.paths)


def build_query(tile: tuple[int, int], timeout_s: int = 120) -> str:
    """Overpass QL for one tile."""
    w, s_ = tile[0] * TILE_DEG, tile[1] * TILE_DEG
    bb = f"({_fmt(s_)},{_fmt(w)},{_fmt(s_ + TILE_DEG)},{_fmt(w + TILE_DEG)})"
    parts = [f'  way["highway"~"^({"|".join(PATHS)})$"]{bb};',
             f'  way["golf"~"^(cartpath|path)$"]{bb};']  # fmt: skip
    for key, values in _AREAS.items():
        tag = f'"{key}"~"^({"|".join(values)})$"'
        if key != "highway":
            parts.append(f"  way[{tag}]{bb};")
        parts.append(f'  relation[{tag}]["type"="multipolygon"]{bb};')
    head = f"[out:json][timeout:{int(timeout_s)}];\n(\n"
    return head + "\n".join(parts) + "\n);\nout body geom;\n"


def parse(*payloads: Mapping) -> OpenGround:
    """Overpass responses as one `OpenGround`, each element once, sorted by id."""
    elements: dict[tuple, Mapping] = {}
    for payload in payloads:
        if not isinstance(payload, Mapping) or "elements" not in payload:
            raise OverpassError("not an Overpass JSON response (no 'elements')")
        for el in payload["elements"]:
            elements.setdefault((str(el.get("type")), int(el.get("id", 0))), el)
    areas: list[OpenArea] = []
    paths: list[OpenPath] = []
    for (typ, eid), el in sorted(elements.items()):
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        if typ == "way":
            kind = path_kind(tags)
            if kind is not None:
                pts = [(g["lon"], g["lat"]) for g in el.get("geometry") or [] if g]
                closed = len(pts) > 3 and pts[0] == pts[-1]
                if len(pts) >= 2 and not (closed and tags.get("area") == "yes"):
                    paths.append(OpenPath(eid, kind, np.array(pts, float), tags))
                continue
            kind, ring = area_kind(tags), _ring(el.get("geometry") or [])
            if kind is not None and ring is not None:
                areas.append(OpenArea(eid, kind, np.asarray(ring, float), tags))
        elif typ == "relation":
            kind = area_kind(tags)
            if kind is None:
                continue
            import shapely

            outers, inners = _relation_rings(el.get("members") or [])
            holes = [shapely.Polygon(i) for i in inners]
            for o in outers:
                p = shapely.Polygon(o)
                mine = tuple(i for i, h in zip(inners, holes, strict=True) if p.contains(h))
                areas.append(OpenArea(-eid, kind, o, tags, mine))
    counts: dict[str, int] = {}
    for it in (*areas, *paths):
        counts[it.kind] = counts.get(it.kind, 0) + 1
    return OpenGround(tuple(areas), tuple(paths), counts)


def build_things_query(tile: tuple[int, int], timeout_s: int = 60) -> str:
    """Overpass QL for one tile's benches, bins and picnic tables."""
    w, s_ = tile[0] * TILE_DEG, tile[1] * TILE_DEG
    bb = f"({_fmt(s_)},{_fmt(w)},{_fmt(s_ + TILE_DEG)},{_fmt(w + TILE_DEG)})"
    return (f'[out:json][timeout:{int(timeout_s)}];\n(\n'
            f'  node["amenity"~"^(bench|waste_basket)$"]{bb};\n'
            f'  node["leisure"="picnic_table"]{bb};\n);\nout body;\n')  # fmt: skip


def parse_things(*payloads: Mapping) -> tuple[Thing, ...]:
    found: dict[int, Thing] = {}
    for payload in payloads:
        for el in payload.get("elements") or ():
            tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
            kind = tags.get("amenity") or tags.get("leisure") or ""
            if el.get("type") == "node" and kind in ("bench", "waste_basket", "picnic_table"):
                found[int(el["id"])] = Thing(kind, float(el["lon"]), float(el["lat"]), tags)
    return tuple(found[k] for k in sorted(found))


def fetch_things(
    route_lonlat: npt.ArrayLike, *, cache_dir: Path | str | None = None,
    around_m: float = AROUND_M, mirrors: Sequence[str] | None = None, offline: bool = False,
    **post_kwargs,
) -> tuple[Thing, ...]:  # fmt: skip
    """The mapped benches, bins and picnic tables near the line, as `fetch_open_ground`."""
    return parse_things(*_tiles(build_things_query, route_lonlat, cache_dir, around_m, mirrors,
                                offline, post_kwargs))  # fmt: skip


def fetch_open_ground(
    route_lonlat: npt.ArrayLike, *, cache_dir: Path | str | None = None,
    around_m: float = AROUND_M, mirrors: Sequence[str] | None = None, offline: bool = False,
    **post_kwargs,
) -> OpenGround:  # fmt: skip
    """The open ground near the (N, 2) lon/lat route line. `offline=True` reads only the
    cache. A tile that cannot be had is left out; OverpassError when none can."""
    return parse(*_tiles(build_query, route_lonlat, cache_dir, around_m, mirrors, offline,
                         post_kwargs))  # fmt: skip


def _tiles(
    build: Callable[[tuple[int, int]], str], route_lonlat, cache_dir, around_m: float, mirrors,
    offline: bool, post_kwargs: Mapping,
) -> list[Mapping]:  # fmt: skip
    """The answers to `build`'s query for the tiles near the line, from the cache if there."""
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()

    def load(tile: tuple[int, int]) -> Mapping | OverpassError:
        query = build(tile)
        key = query_cache_key(query)
        path = cache / "overpass" / f"{key}.json.gz"
        payload = _read_gz_json(path)
        if payload is None:
            if offline:
                return OverpassError(f"no cached Overpass path data (key {key[:12]}...)")
            try:
                body = post_query(query, mirrors, **post_kwargs)
            except OverpassError as e:
                return e
            payload = json.loads(body)
            _write_gz(path, body)
        return payload

    with pool(WORKERS) as ex:
        got = list(ex.map(load, tiles_near(route_lonlat, around_m)))
    good = [g for g in got if not isinstance(g, OverpassError)]
    if got and not good:
        raise next(g for g in got if isinstance(g, OverpassError))
    return good
