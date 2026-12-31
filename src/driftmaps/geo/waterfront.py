"""What OpenStreetMap knows of the shore near a route: piers and docks, breakwaters, boat ramps,
lighthouses, marinas, boatyards, mooring posts and beaches, for `geometry.harbour`.

One Overpass `around:` query along the (simplified) route line, cached like `geo.places` (same
mirrors, same folder). Harbours are seen across the water, so it reaches `AROUND_M`. A build
without the answer goes on without (`WaterfrontUnavailable`, the caller warns).

OSM data is (c) OpenStreetMap contributors, ODbL 1.0 (`overpass.OSM_ATTRIBUTION`).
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
from driftmaps.geo.places import _closed, _relation_rings, _ring

__all__ = [
    "AROUND_M",
    "ShoreFeature",
    "WaterfrontUnavailable",
    "build_waterfront_query",
    "fetch_waterfront",
    "parse_waterfront",
    "shore_kind",
]

AROUND_M = 600.0
_MAN_MADE = {
    "pier": "pier", "quay": "quay", "breakwater": "breakwater", "groyne": "breakwater",
    "lighthouse": "lighthouse", "mooring": "mooring",
}  # fmt: skip
_LEISURE = {"marina": "marina", "slipway": "slipway", "boat_storage": "boatyard"}
_WATERWAY = {"boatyard": "boatyard", "dock": "dock"}
_SEAMARK = {"mooring": "mooring", "light_major": "lighthouse"}


class WaterfrontUnavailable(OverpassError):
    """No shore data for this route (offline without a cached copy, or every mirror failed)."""


def shore_kind(tags: Mapping[str, str]) -> str | None:
    """pier, quay, breakwater, slipway, lighthouse, marina, boatyard, dock (a basin), mooring or
    beach; None for the rest and for what is gone (`disused:`, `abandoned:` keys do not match)."""
    for key, kinds in (("man_made", _MAN_MADE), ("leisure", _LEISURE), ("waterway", _WATERWAY),
                       ("seamark:type", _SEAMARK)):  # fmt: skip
        got = kinds.get(tags.get(key, ""))
        if got:
            return got
    if tags.get("natural") == "beach":
        return "beach"
    if tags.get("floating") == "yes" and tags.get("highway") in ("footway", "path", "pedestrian"):
        return "pier"
    return None


@dataclass(frozen=True)
class ShoreFeature:
    """One thing at the water: a point, a line or a polygon (`area`) in lon/lat."""

    id: int  # node or way id, or -relation id
    kind: str
    lonlat: np.ndarray  # (N, 2); one row for a point
    tags: dict[str, str]
    area: bool = False
    inners: tuple[np.ndarray, ...] = ()

    def shape(self, to_xz) -> shapely.Geometry:
        """The feature in metres; `to_xz` turns (N, 2) lon/lat into (N, 2) coordinates."""
        p = to_xz(self.lonlat)
        if len(p) == 1:
            return shapely.Point(p[0])
        if not self.area:
            return shapely.LineString(p)
        g = shapely.make_valid(shapely.Polygon(p, [to_xz(i) for i in self.inners]))
        return shapely.union_all([q for q in shapely.get_parts(g) if q.geom_type == "Polygon"])


def build_waterfront_query(
    route_latlon: Sequence[tuple[float, float]] | npt.ArrayLike,
    around_m: float = AROUND_M,
    timeout_s: int = 90,
) -> str:
    """Overpass QL for the shore features near the (lat, lon) route line."""
    pts = np.asarray(route_latlon, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        raise ValueError("need at least one route point")
    near = f"(around:{_fmt(around_m)},{','.join(f'{_fmt(a)},{_fmt(b)}' for a, b in pts)})"

    def alt(names) -> str:
        return "^(" + "|".join(sorted(names)) + ")$"

    return (
        f"[out:json][timeout:{int(timeout_s)}];\n"
        "(\n"
        f'  nwr["man_made"~"{alt(_MAN_MADE)}"]{near};\n'
        f'  nwr["leisure"~"{alt(_LEISURE)}"]{near};\n'
        f'  nwr["waterway"~"{alt(_WATERWAY)}"]{near};\n'
        f'  node["seamark:type"~"{alt(_SEAMARK)}"]{near};\n'
        f'  way["highway"]["floating"="yes"]{near};\n'
        f'  way["natural"="beach"]{near};\n'
        f'  relation["natural"="beach"]["type"="multipolygon"]{near};\n'
        ");\n"
        "out body geom;\n"
    )


def _is_area(kind: str, tags: Mapping[str, str], closed: bool) -> bool:
    """A closed pier or breakwater may be a line that comes back to its start: its `area` tag
    decides, and without one it is an area, as nearly all are."""
    return closed and tags.get("area") != "no" and kind != "slipway"


def parse_waterfront(payload: bytes | str | Mapping) -> tuple[ShoreFeature, ...]:
    """Overpass JSON -> the features, sorted by kind and id."""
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
    out: dict[tuple[str, int, int], ShoreFeature] = {}
    for el in payload["elements"]:
        tags = {str(k): str(v) for k, v in (el.get("tags") or {}).items()}
        kind = shore_kind(tags)
        if kind is None:
            continue
        typ, eid = el.get("type"), int(el.get("id", 0))
        if typ == "node" and "lat" in el and "lon" in el:
            ll = np.array([[float(el["lon"]), float(el["lat"])]])
            out[(kind, eid, 0)] = ShoreFeature(eid, kind, ll, tags)
        elif typ == "way":
            ll = _ring(el.get("geometry"))
            if ll is not None:
                area = _is_area(kind, tags, _closed(ll))
                out[(kind, eid, 0)] = ShoreFeature(eid, kind, ll, tags, area)
        elif typ == "relation":
            outers, inners = _relation_rings(el.get("members"))
            holes = [shapely.Polygon(i) for i in inners]
            for n, o in enumerate(outers):
                poly = shapely.Polygon(o)
                mine = tuple(i for i, h in zip(inners, holes, strict=True) if poly.contains(h))
                out[(kind, -eid, n)] = ShoreFeature(-eid, kind, o, tags, True, mine)
    return tuple(out[k] for k in sorted(out))


def fetch_waterfront(
    route_lonlat: npt.ArrayLike,
    *,
    cache_dir: Path | str | None = None,
    around_m: float = AROUND_M,
    simplify_m: float = 25.0,
    mirrors: Sequence[str] | None = None,
    refresh: bool = False,
    offline: bool = False,
    **post_kwargs,
) -> tuple[ShoreFeature, ...]:
    """The shore features near the (N, 2) lon/lat route line, from the cache or Overpass. Raises
    `WaterfrontUnavailable` (an `OverpassError`) when neither can answer."""
    ll = np.asarray(route_lonlat, dtype=np.float64).reshape(-1, 2)
    query = build_waterfront_query(_simplified_latlon(ll, simplify_m), around_m + simplify_m)
    key = query_cache_key(query)
    path = _cache_path(Path(cache_dir) if cache_dir is not None else default_cache_dir(), key)
    if not refresh and path.is_file():
        try:
            return parse_waterfront(gzip.decompress(path.read_bytes()))
        except (OSError, OverpassError):
            pass  # corrupt cache entry: refetch
    if offline:
        raise WaterfrontUnavailable(f"no cached shore data for this route (key {key[:12]}...)")
    try:
        body = post_query(query, mirrors, **post_kwargs)
    except OverpassError as e:
        raise WaterfrontUnavailable(str(e)) from e
    got = parse_waterfront(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(body, mtime=0))
    tmp.replace(path)
    return got
