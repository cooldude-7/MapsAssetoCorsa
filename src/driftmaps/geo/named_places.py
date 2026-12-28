"""The named places of an area (schools, parks, shops, plazas, community centres ...), for the
in-game GPS search of a free roam map (`driftmaps.nav_export`). From Overpass, cached."""

from __future__ import annotations

import json
from pathlib import Path

from driftmaps.geo.overpass import _cached_query

__all__ = ["fetch_named_places", "parse_named_places"]

KEYS = ("amenity", "shop", "leisure", "tourism", "healthcare", "office", "craft", "railway",
        "public_transport", "highway", "landuse", "building")  # fmt: skip
# Keys with many values that are no places to go to: only these.
ONLY = {
    "highway": {"bus_stop"},
    "landuse": {"retail", "commercial", "cemetery", "recreation_ground"},
    "building": {"retail", "commercial", "school", "church", "civic", "hospital", "public"},
    "railway": {"station", "halt"},
    "public_transport": {"station"},
}
SKIP = frozenset(
    "parking parking_space bench waste_basket post_box bicycle_parking vending_machine telephone "
    "toilets drinking_water recycling shelter swimming_pool garden picnic_table atm".split()
)
NAMES = {"place_of_worship": "place of worship", "fast_food": "food", "restaurant": "food",
         "cafe": "food", "pub": "food", "bar": "food", "bus_stop": "stop", "mall": "plaza",
         "retail": "plaza", "commercial": "plaza", "community_centre": "community centre",
         "recreation_ground": "park", "sports_centre": "sports centre"}  # fmt: skip
SAME_DEG = 0.0015  # one place mapped twice (its grounds and its building)


def fetch_named_places(
    south: float, west: float, north: float, east: float, *,
    cache_dir: Path | None = None, offline: bool = False,
) -> list[tuple[str, str, float, float]]:  # fmt: skip
    """(name, kind, lon, lat) in a box; raises `overpass.OverpassError` without data."""
    box = f"({south:.6f},{west:.6f},{north:.6f},{east:.6f})"
    rows = ""
    for k in KEYS:
        only = f'["{k}"~"^({"|".join(sorted(ONLY[k]))})$"]' if k in ONLY else f'["{k}"]'
        rows += f'  nwr["name"]{only}{box};\n'
    query = f"[out:json][timeout:60];\n(\n{rows});\nout center tags;\n"
    return parse_named_places(_cached_query(query, cache_dir, offline, None))


def parse_named_places(payload: bytes | str) -> list[tuple[str, str, float, float]]:
    found: list[tuple[str, str, float, float]] = []
    by_name: dict[str, list[tuple[float, float]]] = {}
    for el in json.loads(payload).get("elements", ()):
        tags = el.get("tags") or {}
        where = el if "lat" in el else el.get("center") or {}
        name = str(tags.get("name", "")).strip()
        if not name or "lat" not in where:
            continue
        for key in KEYS:
            kind = str(tags.get(key, "")).split(";")[0]
            if kind and kind not in SKIP and (key not in ONLY or kind in ONLY[key]):
                break
        else:
            continue
        lon, lat = float(where["lon"]), float(where["lat"])
        near = by_name.setdefault(name, [])
        if any(abs(a - lon) < SAME_DEG and abs(b - lat) < SAME_DEG for a, b in near):
            continue
        near.append((lon, lat))
        shown = "shop" if key == "shop" and kind != "mall" else kind
        found.append((name, NAMES.get(shown, shown.replace("_", " ")), lon, lat))
    return sorted(found)
