"""What OSM knows about the strip beside the road: fences, walls and hedges, the land behind
them, and boxes, for `geometry.roadside`.

One Overpass query per `TILE_DEG` tile the route touches, cached like every other
(`<cache>/overpass/<sha256(query)>.json.gz`), so a neighbouring route reuses them:

- ways `barrier=fence|wall|city_wall|hedge` (`fence_type`, `material`, `height`);
- areas (ways and multipolygons) whose land decides the kind of a fence and whether the grass is
  mown: farmland, meadow, forest, scrub, wetland, parks, schools, cemeteries, golf courses;
- nodes `man_made=street_cabinet` and `amenity=letter_box`.

OSM data is (c) OpenStreetMap contributors, ODbL 1.0 (`overpass.OSM_ATTRIBUTION`).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from driftmaps.geo.buildings import (
    _fmt,
    _read_gz_json,
    _relation_rings,
    _ring,
    _write_gz,
)
from driftmaps.geo.overpass import OverpassError, default_cache_dir, post_query, query_cache_key
from driftmaps.parallel import pool

__all__ = ["RoadsideOsm", "build_query", "fetch_roadside_osm", "land_kind", "parse", "tiles_near"]

AROUND_M = 80.0
TILE_DEG = 0.02
WORKERS = 3
BARRIERS = ("fence", "wall", "city_wall", "hedge")
_LAND = {
    "landuse": ("farmland", "farmyard", "meadow", "forest", "grass", "cemetery", "orchard",
                "recreation_ground", "village_green", "brownfield", "greenfield", "construction",
                "basin", "vineyard", "quarry"),
    "natural": ("wood", "scrub", "grassland", "heath", "wetland"),
    "leisure": ("park", "pitch", "golf_course", "playground", "sports_centre",
                "nature_reserve"),
    "amenity": ("school", "college", "university", "kindergarten"),
}  # fmt: skip
# mown: short grass; graves: the same with stones on it; wild: long grass and brush;
# farm: fields; wood: trees; school: mown, fenced
_KIND = {
    "farmland": "farm", "farmyard": "farm", "orchard": "farm", "vineyard": "farm",
    "meadow": "wild", "brownfield": "wild", "greenfield": "wild", "construction": "wild",
    "quarry": "wild", "scrub": "wild", "grassland": "wild", "heath": "wild", "wetland": "wild",
    "basin": "wild", "nature_reserve": "wild", "forest": "wood", "wood": "wood",
    "school": "school", "college": "school", "university": "school", "kindergarten": "school",
    "cemetery": "graves",
}  # fmt: skip


def land_kind(tags: Mapping[str, str]) -> str | None:
    """ "farm", "wild", "wood", "school", "graves" or "mown" (parks, lawns, pitches), None for
    others."""
    for key, values in _LAND.items():
        v = tags.get(key)
        if v in values:
            return _KIND.get(v, "mown")
    return None


@dataclass
class RoadsideOsm:
    """Barrier lines, land areas and boxes, in lon/lat with their tags."""

    lines: list[tuple[np.ndarray, dict[str, str]]] = field(default_factory=list)
    land: list[tuple[np.ndarray, str]] = field(default_factory=list)  # (outer ring, land kind)
    nodes: list[tuple[float, float, dict[str, str]]] = field(default_factory=list)


def tiles_near(lonlat: npt.ArrayLike, around_m: float) -> list[tuple[int, int]]:
    """The (column, row) `TILE_DEG` tiles within about `around_m` of the points, sorted."""
    ll = np.asarray(lonlat, float).reshape(-1, 2)
    if not len(ll):
        return []
    dy = around_m / 111_000.0
    dx = dy / max(math.cos(math.radians(float(ll[:, 1].mean()))), 0.1)
    out: set[tuple[int, int]] = set()
    for sx in (-dx, 0.0, dx):
        for sy in (-dy, 0.0, dy):
            t = np.floor((ll + (sx, sy)) / TILE_DEG).astype(int)
            out |= set(map(tuple, np.unique(t, axis=0).tolist()))
    return sorted(out)


def build_query(tile: tuple[int, int], timeout_s: int = 120) -> str:
    """Overpass QL for one tile."""
    w, s_ = tile[0] * TILE_DEG, tile[1] * TILE_DEG
    bb = f"({_fmt(s_)},{_fmt(w)},{_fmt(s_ + TILE_DEG)},{_fmt(w + TILE_DEG)})"
    parts = [f'  way["barrier"~"^({"|".join(BARRIERS)})$"]{bb};',
             f'  node["man_made"="street_cabinet"]{bb};',
             f'  node["amenity"="letter_box"]{bb};']  # fmt: skip
    for key, values in _LAND.items():
        tag = f'"{key}"~"^({"|".join(values)})$"'
        parts.append(f"  way[{tag}]{bb};")
        parts.append(f'  relation[{tag}]["type"="multipolygon"]{bb};')
    head = f"[out:json][timeout:{int(timeout_s)}];\n(\n"
    return head + "\n".join(parts) + "\n);\nout body geom;\n"


def parse(*payloads: Mapping) -> RoadsideOsm:
    """Overpass responses as one `RoadsideOsm` (an element in two of them counts once)."""
    out, elements = RoadsideOsm(), {}
    for payload in payloads:
        if not isinstance(payload, Mapping) or "elements" not in payload:
            raise OverpassError("not an Overpass JSON response (no 'elements')")
        for el in payload["elements"]:
            elements.setdefault((el.get("type"), el.get("id")), el)
    for el in elements.values():
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        if el.get("type") == "node":
            if "lon" in el and "lat" in el:
                out.nodes.append((float(el["lon"]), float(el["lat"]), tags))
            continue
        if el.get("type") == "way" and tags.get("barrier") in BARRIERS:
            pts = [(g["lon"], g["lat"]) for g in el.get("geometry") or [] if g]
            if len(pts) >= 2:
                out.lines.append((np.array(pts, float), tags))
            continue
        kind = land_kind(tags)
        if kind is None:
            continue
        if el.get("type") == "way":
            ring = _ring(el.get("geometry") or [])
            rings = [] if ring is None else [ring]
        else:
            rings = _relation_rings(el.get("members") or [])
        out.land += [(np.asarray(r, float), kind) for r in rings]
    return out


def fetch_roadside_osm(
    route_lonlat: npt.ArrayLike, *, cache_dir: Path | str | None = None,
    around_m: float = AROUND_M, mirrors: Sequence[str] | None = None, offline: bool = False,
    **post_kwargs,
) -> RoadsideOsm:  # fmt: skip
    """The roadside data near the (N, 2) lon/lat route line. `offline=True` reads only the
    cache. A tile that cannot be had is left out; OverpassError when none can."""
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()

    def load(tile: tuple[int, int]) -> Mapping | OverpassError:
        query = build_query(tile)
        key = query_cache_key(query)
        path = cache / "overpass" / f"{key}.json.gz"
        payload = _read_gz_json(path)
        if payload is None:
            if offline:
                return OverpassError(f"no cached Overpass roadside data (key {key[:12]}...)")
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
    return parse(*good)
