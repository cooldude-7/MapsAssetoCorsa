"""What else a driver sees from the road, from OSM, for `geometry.landmarks`: railways and their
level crossings, and what stands out (hydro towers, water towers, silos, tanks, masts, chimneys,
wind turbines, steeples, cemeteries, flag poles).

Two Overpass queries per tile, cached like every other (`<cache>/overpass/<sha256>.json.gz`), so
a neighbouring route reuses them:

- `NEAR_DEG` tiles within `NEAR_M` of the route: railway tracks, level crossings, platforms,
  cemeteries, places of worship, the public buildings that fly a flag, substations, and the
  mapped benches, bins, bike racks, picnic tables, bollards, statues and golf greens;
- `FAR_DEG` tiles within `FAR_M`: the tall things, seen from far away, and the hydro lines on
  towers.

OSM data is (c) OpenStreetMap contributors, ODbL 1.0 (`overpass.OSM_ATTRIBUTION`).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from driftmaps.geo.buildings import _fmt, _read_gz_json, _relation_rings, _ring, _write_gz
from driftmaps.geo.overpass import OverpassError, default_cache_dir, post_query, query_cache_key
from driftmaps.parallel import pool

__all__ = ["Landmark", "Landmarks", "far_query", "fetch_landmarks", "kind_of", "near_query",
           "parse", "tiles"]  # fmt: skip

NEAR_M, FAR_M = 250.0, 1500.0
NEAR_DEG, FAR_DEG = 0.04, 0.1
WORKERS = 3
TRACKS = ("rail", "light_rail", "narrow_gauge")
# man_made=* -> what to build. Underground tanks and covered reservoirs do not show.
MAN_MADE = {
    "water_tower": "water_tower", "silo": "silo", "storage_tank": "tank", "gasometer": "tank",
    "mast": "mast", "communications_tower": "mast", "tower": "mast", "chimney": "chimney",
    "flagpole": "flag",
}  # fmt: skip
SMALL_NODES = (("amenity", "bench", "bench"), ("amenity", "waste_basket", "bin"),
               ("amenity", "bicycle_parking", "bike_rack"), ("barrier", "bollard", "bollard"),
               ("leisure", "picnic_table", "picnic_table"))  # fmt: skip
FLAG_AMENITIES = ("school", "townhall", "fire_station", "police", "post_office", "library",
                  "courthouse", "community_centre")  # fmt: skip

_OTHER_TOWERS = ("cooling", "bell_tower", "observation", "watchtower", "climbing",
                 "monitoring", "siren", "defensive", "minaret", "pagoda", "hose")  # fmt: skip


@dataclass(frozen=True)
class Landmark:
    """One thing: its kind, (N, 2) lon/lat points (one for a node, a ring for an area) and tags.
    `nodes`: a line's node ids."""

    id: int
    kind: str
    lonlat: np.ndarray = field(repr=False)
    tags: Mapping[str, str] = field(default_factory=dict)
    nodes: tuple[int, ...] = ()


@dataclass
class Landmarks:
    items: list[Landmark] = field(default_factory=list)
    supports: dict[int, str] = field(default_factory=dict)  # node id -> "tower" or "pole"

    def of(self, *kinds: str) -> list[Landmark]:
        return [i for i in self.items if i.kind in kinds]

    def counts(self) -> dict[str, int]:
        return dict(Counter(i.kind for i in self.items))


def _small_kind(tags: Mapping[str, str], typ: str) -> str | None:
    """The small things that stand in parks, squares and yards."""
    if tags.get("indoor") == "yes":
        return None
    if typ == "node":
        for key, value, kind in SMALL_NODES:
            if tags.get(key) == value:
                return kind
        art = tags.get("artwork_type")
        if tags.get("tourism") == "artwork" and art in ("statue", "sculpture", "bust", "stone"):
            return "statue"
        if tags.get("historic") in ("memorial", "monument") and tags.get("memorial") not in (
            "plaque", "bench", "tree", "blue_plaque", "stolperstein", "vehicle", "ghost_bike",
        ):  # fmt: skip
            return "statue" if tags.get("memorial") == "statue" else "stele"
        return None
    if tags.get("golf") == "green":
        return "golf_pin"
    if tags.get("power") == "substation" and tags.get("substation") != "minor_distribution":
        return "substation" if tags.get("building") is None else None
    return None


def kind_of(tags: Mapping[str, str], typ: str) -> str | None:
    """What an OSM element (`typ` node, way or relation) is here, or None."""
    if tags.get("railway") in TRACKS:
        return "rail" if typ == "way" and tags.get("tunnel") not in ("yes", "culvert") else None
    if typ == "node" and tags.get("railway") == "level_crossing":
        return "level_crossing"
    if typ != "node" and "platform" in (tags.get("railway"), tags.get("public_transport")):
        return "platform" if tags.get("bus") != "yes" else None
    small = _small_kind(tags, typ)
    if small is not None:
        return small
    if tags.get("location") in ("underground", "indoor", "roof", "rooftop"):
        return None
    made = MAN_MADE.get(tags.get("man_made", "")) or MAN_MADE.get(tags.get("building", ""))
    if made is not None:
        if made == "mast" and "lighting" in tags.get("tower:type", ""):
            return "floodlight"
        if made == "mast" and any(k in tags.get("tower:type", "") for k in _OTHER_TOWERS):
            return None
        if made == "tank" and tags.get("content") in ("silage", "grain", "feed"):
            return "silo"
        return made
    if tags.get("power") == "generator":
        return "turbine" if tags.get("generator:source") == "wind" else None
    if tags.get("power") == "line" and typ == "way":
        return "power_line"
    if typ != "node" and (tags.get("landuse") == "cemetery"
                          or tags.get("amenity") == "grave_yard"):  # fmt: skip
        return "cemetery"
    if typ != "node" and (tags.get("building") in ("church", "chapel", "cathedral")
                          or tags.get("building") and tags.get("amenity") == "place_of_worship"
                          ):  # fmt: skip
        return "church"
    if tags.get("amenity") in FLAG_AMENITIES:
        return "public"
    return None


def tiles(lonlat: npt.ArrayLike, around_m: float, deg: float) -> list[tuple[int, int]]:
    """The (column, row) `deg` tiles within about `around_m` of the points, sorted."""
    ll = np.asarray(lonlat, float).reshape(-1, 2)
    if not len(ll):
        return []
    dy = around_m / 111_000.0
    dx = dy / max(math.cos(math.radians(float(ll[:, 1].mean()))), 0.1)
    out: set[tuple[int, int]] = set()
    for sx in (-dx, 0.0, dx):
        for sy in (-dy, 0.0, dy):
            t = np.floor((ll + (sx, sy)) / deg).astype(int)
            out |= set(map(tuple, np.unique(t, axis=0).tolist()))
    return sorted(out)


def _query(parts: Sequence[str], tile: tuple[int, int], deg: float, timeout_s: int) -> str:
    w, s_ = tile[0] * deg, tile[1] * deg
    bb = f"({_fmt(s_)},{_fmt(w)},{_fmt(s_ + deg)},{_fmt(w + deg)})"
    lines = "\n".join(f"  {p}{bb};" for p in parts)
    return f"[out:json][timeout:{int(timeout_s)}];\n(\n{lines}\n);\nout body geom;\n"


def near_query(tile: tuple[int, int], timeout_s: int = 90) -> str:
    """Overpass QL for one `NEAR_DEG` tile."""
    flags = "|".join(FLAG_AMENITIES)
    return _query((
        f'way["railway"~"^({"|".join(TRACKS)}|platform)$"]',
        'node["railway"="level_crossing"]',
        'way["landuse"="cemetery"]', 'relation["landuse"="cemetery"]["type"="multipolygon"]',
        'way["amenity"="grave_yard"]',
        'way["building"]["amenity"="place_of_worship"]',
        'relation["building"]["amenity"="place_of_worship"]["type"="multipolygon"]',
        'way["building"~"^(church|chapel|cathedral)$"]',
        f'node["amenity"~"^({flags})$"]', f'way["amenity"~"^({flags})$"]',
        'node["man_made"="flagpole"]',
        'node["amenity"~"^(bench|waste_basket|bicycle_parking)$"]',
        'node["leisure"="picnic_table"]', 'node["barrier"="bollard"]',
        'node["tourism"="artwork"]', 'node["historic"~"^(memorial|monument)$"]',
        'way["golf"="green"]', 'way["power"="substation"]',
    ), tile, NEAR_DEG, timeout_s)  # fmt: skip


def far_query(tile: tuple[int, int], timeout_s: int = 90) -> str:
    """Overpass QL for one `FAR_DEG` tile: tall things, and hydro lines with their supports."""
    made = "|".join(k for k in MAN_MADE if k != "flagpole")
    return _query((
        f'node["man_made"~"^({made})$"]', f'way["man_made"~"^({made})$"]',
        'way["building"~"^(silo|storage_tank|water_tower)$"]',
        'node["power"="generator"]["generator:source"="wind"]',
        'way["power"="line"]', 'node["power"="tower"]',
    ), tile, FAR_DEG, timeout_s)  # fmt: skip


def parse(*payloads: Mapping) -> Landmarks:
    """Overpass responses -> Landmarks (an element in two of them counts once), sorted by id."""
    out, elements = Landmarks(), {}
    for payload in payloads:
        if not isinstance(payload, Mapping) or "elements" not in payload:
            raise OverpassError("not an Overpass JSON response (no 'elements')")
        for el in payload["elements"]:
            elements.setdefault((el.get("type"), int(el.get("id", 0))), el)
    for (typ, n), el in sorted(elements.items(), key=lambda kv: kv[0]):
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        if typ == "node" and tags.get("power") in ("tower", "pole"):
            out.supports[n] = tags["power"]
        kind = kind_of(tags, typ)
        if kind is None:
            continue
        if typ == "node":
            if "lon" in el and "lat" in el:
                p = np.array([[float(el["lon"]), float(el["lat"])]])
                out.items.append(Landmark(n, kind, p, tags))
        elif typ == "way":
            if kind in ("rail", "power_line", "platform"):
                pts = [(g["lon"], g["lat"]) for g in el.get("geometry") or [] if g]
                ids = tuple(int(i) for i in el.get("nodes") or ())
                if len(pts) >= 2:
                    out.items.append(Landmark(n, kind, np.array(pts, float), tags,
                                              ids if len(ids) == len(pts) else ()))  # fmt: skip
                continue
            ring = _ring(el.get("geometry") or [])
            if ring is not None:
                out.items.append(Landmark(n, kind, np.asarray(ring, float), tags))
        else:
            for ring in _relation_rings(el.get("members") or []):
                out.items.append(Landmark(-n, kind, np.asarray(ring, float), tags))
    return out


def fetch_landmarks(
    route_lonlat: npt.ArrayLike, *, cache_dir: Path | str | None = None,
    mirrors: Sequence[str] | None = None, offline: bool = False, **post_kwargs,
) -> Landmarks:  # fmt: skip
    """The landmarks near the (N, 2) lon/lat route line, `WORKERS` queries at a time. A tile that
    cannot be had is left out; OverpassError when none can."""
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    queries = [near_query(t) for t in tiles(route_lonlat, NEAR_M, NEAR_DEG)]
    queries += [far_query(t) for t in tiles(route_lonlat, FAR_M, FAR_DEG)]

    def load(query: str) -> Mapping | OverpassError:
        path = cache / "overpass" / f"{query_cache_key(query)}.json.gz"
        payload = _read_gz_json(path)
        if payload is None:
            if offline:
                return OverpassError("no cached Overpass landmark data for this route")
            try:
                body = post_query(query, mirrors, **post_kwargs)
            except OverpassError as e:
                return e
            payload = json.loads(body)
            _write_gz(path, body)
        return payload

    with pool(WORKERS) as ex:
        got = list(ex.map(load, queries))
    good = [g for g in got if not isinstance(g, OverpassError)]
    if got and not good:
        raise next(g for g in got if isinstance(g, OverpassError))
    return parse(*good)
