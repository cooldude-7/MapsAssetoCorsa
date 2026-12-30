"""The small mapped things of plazas and parking lots near a route, from OSM, for
`geometry.plazas`: painted crosswalks, stop signs and accessible stalls in the lots, cart
corrals, speed bumps, height bars, who has a drive-through, the names of plazas.

One Overpass query over boxes along the route (like `geo.buildings.fetch_shops`), cached for
good in `<cache>/overpass/`. Its lanes (aisles, drive-throughs, private driveways) are not
asked for: the street network's query has them (`geo.overpass.fetch_network`). A nicety: a
build without it (offline, every mirror down) has its plazas without these things.

OSM data is (c) OpenStreetMap contributors, ODbL 1.0 (`overpass.OSM_ATTRIBUTION`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from driftmaps.geo.barriers import _fmt
from driftmaps.geo.buildings import _read_gz_json, _write_gz, route_boxes
from driftmaps.geo.overpass import OverpassError, default_cache_dir, post_query, query_cache_key

__all__ = ["PlazaThing", "build_plaza_query", "fetch_plaza_things", "parse_plaza_things"]


@dataclass(frozen=True)
class PlazaThing:
    """One element: `kind` is "crossing", "stop", "accessible", "corral", "bump",
    "height_bar", "drive_through" or "plaza"; `lonlat` (N, 2) its point, line or ring."""

    id: int
    kind: str
    lonlat: np.ndarray
    tags: dict[str, str]


def _kind(tags: Mapping[str, str], typ: str) -> str | None:
    if tags.get("footway") == "crossing" and typ == "way":
        return "crossing"
    if typ == "node" and tags.get("highway") == "stop":
        return "stop"
    if tags.get("parking_space") == "disabled" or tags.get("capacity:disabled") == "1":
        return "accessible"
    if tags.get("amenity") == "trolley_bay":
        return "corral"
    if typ == "node" and tags.get("traffic_calming") in ("bump", "hump", "table"):
        return "bump"
    if tags.get("barrier") == "height_restrictor":
        return "height_bar"
    if tags.get("landuse") == "retail" or tags.get("shop") == "mall":
        return "plaza" if typ == "way" else None
    if tags.get("drive_through") == "yes":
        return "drive_through"
    return None


def build_plaza_query(boxes: Sequence[tuple[float, float, float, float]],
                      timeout_s: int = 90) -> str:  # fmt: skip
    """Overpass QL for the elements of `PlazaThing` in the (south, west, north, east) boxes."""
    if not boxes:
        raise ValueError("need at least one box")
    parts = []
    for s, w, n, e in boxes:
        bb = f"({_fmt(s)},{_fmt(w)},{_fmt(n)},{_fmt(e)})"
        parts += [f'  way["footway"="crossing"]{bb};', f'  node["highway"="stop"]{bb};',
                  f'  nw["parking_space"="disabled"]{bb};', f'  nw["amenity"="trolley_bay"]{bb};',
                  f'  node["traffic_calming"~"^(bump|hump|table)$"]{bb};',
                  f'  nw["barrier"="height_restrictor"]{bb};', f'  way["landuse"="retail"]{bb};',
                  f'  way["shop"="mall"]{bb};', f'  nw["drive_through"="yes"]{bb};']  # fmt: skip
    return (f"[out:json][timeout:{int(timeout_s)}];\n(\n" + "\n".join(parts)
            + "\n);\nout body geom;\n")  # fmt: skip


def parse_plaza_things(payload: bytes | str | Mapping) -> tuple[PlazaThing, ...]:
    """Overpass JSON -> the things, sorted by id."""
    if isinstance(payload, bytes | str):
        try:
            payload = json.loads(payload)
        except ValueError as exc:
            raise OverpassError(f"not an Overpass JSON response: {exc}") from exc
    if not isinstance(payload, Mapping) or "elements" not in payload:
        raise OverpassError("not an Overpass JSON response (no 'elements')")
    out: dict[tuple[str, int], PlazaThing] = {}
    for el in payload["elements"]:
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        typ = str(el.get("type"))
        kind = _kind(tags, typ)
        if kind is None:
            continue
        geom = [el] if typ == "node" else [g for g in el.get("geometry") or [] if g is not None]
        ll = [(float(g["lon"]), float(g["lat"])) for g in geom if "lat" in g]
        if ll:
            key = (typ, int(el["id"]))
            out[key] = PlazaThing(key[1], kind, np.array(ll, np.float64), tags)
    return tuple(out[k] for k in sorted(out))


def fetch_plaza_things(
    route_lonlat: npt.ArrayLike,
    *,
    cache_dir: Path | str | None = None,
    around_m: float = 220.0,
    piece_m: float = 1000.0,
    mirrors: Sequence[str] | None = None,
    offline: bool = False,
    **post_kwargs,
) -> tuple[PlazaThing, ...]:
    """The things near the route line, from the cache or Overpass (`OverpassError` when
    neither can answer)."""
    ll = np.asarray(route_lonlat, dtype=np.float64).reshape(-1, 2)
    query = build_plaza_query(route_boxes(ll, around_m + 5.0, piece_m))
    key = query_cache_key(query)
    cache = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    path = cache / "overpass" / f"{key}.json.gz"
    payload = _read_gz_json(path)
    if payload is None:
        if offline:
            raise OverpassError(f"no cached Overpass plaza data (key {key[:12]}...)")
        body = post_query(query, mirrors, **post_kwargs)
        payload = json.loads(body)
        parse_plaza_things(payload)  # never cache an answer that is none
        _write_gz(path, body)
    return parse_plaza_things(payload)
