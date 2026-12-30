"""What do random places have that the builder does not build?

    python tools/coverage.py --boxes boxes.json --points 40 --seed 5 --out table.md

`boxes.json` (kept out of the repository) lists where to look:
[{"kind": "suburban", "box": [south, west, north, east]}, ...]. The points go round the boxes: a
seeded random spot in the box, moved to the nearest drivable road. For each point OSM is asked
(one query at a time, cached like every other) what stands within `NEAR_M` of it, and what tall
things stand within `FAR_M`. `RULES` says for each class of tag what the builder does with it.
The table ranks what is not built by how often it occurs times how visible it is. No coordinates
in the output. --points-out writes the points (for test builds) to a file of your own.
"""

# ruff: noqa: E501 - the table
from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

from driftmaps.geo.overpass import _cached_query, _fmt

NEAR_M = 250.0
FAR_M = 1500.0
BUILT, PART, DROP, NONE = "built", "partly", "dropped", "ignored"
# (class, key, values or None = any, what the builder does, how visible 1-3, tall, note).
# The first rule that matches an element counts.
RULES: tuple[tuple, ...] = (
    ("water tower, tank", "man_made", "water_tower|storage_tank|reservoir_covered", BUILT, 3, True, ""),
    ("silo", "man_made", "silo|bunker_silo", BUILT, 3, True, ""),
    ("floodlight mast", "tower:type", "lighting", BUILT, 2, True, ""),
    ("mast / telecom tower", "man_made", "mast|tower|communications_tower", BUILT, 3, True, "an untyped tower only where the lidar shows one"),
    ("chimney", "man_made", "chimney", BUILT, 3, True, ""),
    ("wind turbine", "power", "generator", BUILT, 3, True, "generator:source=wind"),
    ("transmission tower", "power", "tower", BUILT, 3, True, ""),
    ("transmission line", "power", "line", BUILT, 2, False, ""),
    ("substation", "power", "substation", BUILT, 2, False, "the layout is a guess"),
    ("level crossing", "railway", "level_crossing", BUILT, 3, False, ""),
    ("railway track", "railway", "rail|light_rail|tram|narrow_gauge", BUILT, 3, False, ""),
    ("railway station", "railway", "station|halt|platform", PART, 2, False, "the platforms only"),
    ("lake, river, harbour", "natural", "bay|beach|coastline", NONE, 3, False, "water work"),
    ("river, creek", "waterway", "river|stream|canal|riverbank|dam|weir", DROP, 2, False,
     "water work"),
    ("pond, lake", "natural", "water", PART, 3, False, "rivers and creeks are dropped"),
    ("pier, breakwater, slipway", "man_made", "pier|breakwater|groyne", NONE, 2, False, "harbour"),
    ("marina, slipway", "leisure", "marina|slipway", NONE, 3, False, "harbour"),
    ("fuel station", "amenity", "fuel", BUILT, 3, False, ""),
    ("church", "amenity", "place_of_worship", BUILT, 3, False, "a steeple where the lidar shows one"),
    ("school", "amenity", "school|college|university|kindergarten", PART, 2, False,
     "no portables"),
    ("cemetery", "landuse", "cemetery", BUILT, 3, False, "stones where the photo is not plain lawn"),
    ("cemetery", "amenity", "grave_yard", BUILT, 3, False, "stones where the photo is not plain lawn"),
    ("golf course", "leisure", "golf_course", NONE, 2, False, "photo only"),
    ("golf hole parts", "golf", None, PART, 1, False, "pins; greens and bunkers: photo only"),
    ("park", "leisure", "park|garden|dog_park|nature_reserve", PART, 1, False, "photo and trees"),
    ("pitch, playground, track", "leisure", "pitch|playground|track", BUILT, 2, False, ""),
    ("swimming pool", "leisure", "swimming_pool", NONE, 1, False, "photo only"),
    ("other leisure", "leisure", None, NONE, 1, False, ""),
    ("footpath", "highway", "footway|path|cycleway|pedestrian|steps|bridleway", PART, 1, False,
     "sidewalks built, other paths photo only"),
    ("bus stop", "highway", "bus_stop", BUILT, 2, False, ""),
    ("street lamp, stop, signal", "highway",
     "street_lamp|stop|give_way|traffic_signals|crossing", BUILT, 2, False, ""),
    ("road", "highway", None, BUILT, 3, False, ""),
    ("parking lot", "amenity", "parking|parking_space|parking_entrance", BUILT, 3, False, ""),
    ("bench, bin, bike rack", "amenity",
     "bench|waste_basket|bicycle_parking|bicycle_rental|drinking_water|recycling|waste_disposal",
     PART, 1, False, "no recycling boxes, fountains"),
    ("shelter", "amenity", "shelter", NONE, 1, False, "but bus shelters"),
    ("fountain", "amenity", "fountain|clock", NONE, 1, False, ""),
    ("shop, restaurant, office", "shop", None, BUILT, 3, False, ""),
    ("other amenity", "amenity", None, PART, 1, False, "its building is built"),
    ("fence, wall, hedge", "barrier", "fence|wall|city_wall|hedge|retaining_wall|guard_rail",
     BUILT, 2, False, ""),
    ("gate, bollard, block", "barrier", None, PART, 1, False, "bollards only"),
    ("hydrant", "emergency", None, BUILT, 1, False, ""),
    ("hydro pole", "power", "pole|minor_line", BUILT, 2, False, ""),
    ("other power", "power", None, NONE, 1, False, ""),
    ("flag pole", "man_made", "flagpole", BUILT, 2, False, ""),
    ("greenhouse", "building", "greenhouse", PART, 2, False, "a plain block"),
    ("silo building", "building", "silo|storage_tank|water_tower", PART, 3, False,
     "a square block"),
    ("building", "building", None, BUILT, 3, False, ""),
    ("statue, artwork", "tourism", "artwork", PART, 2, False, "statues; no murals"),
    ("memorial", "historic", "memorial|monument|statue|locomotive|tank|cannon", BUILT, 2, False, ""),
    ("billboard", "advertising", None, NONE, 2, False, ""),
    ("tree row, tree", "natural", "tree|tree_row", BUILT, 2, False, "from the lidar"),
    ("wood", "natural", "wood|scrub|wetland|grassland|heath", BUILT, 2, False, ""),
    ("wood", "landuse", "forest", BUILT, 2, False, ""),
    ("orchard, vineyard, nursery", "landuse", "orchard|vineyard|plant_nursery", PART, 2, False,
     "photo only, no rows"),
    ("storage yard, quarry, site", "landuse", "quarry|construction|landfill|railway|depot", NONE,
     1, False, "photo only"),
    ("land use", "landuse", None, BUILT, 1, False, ""),
    ("hydro pole", "man_made", "utility_pole", BUILT, 2, False, ""),
    ("other man_made", "man_made", None, NONE, 1, False, ""),
    ("other natural", "natural", None, NONE, 1, False, ""),
)  # fmt: skip
KEYS = tuple(dict.fromkeys(r[1] for r in RULES if ":" not in r[1]))


def classify(tags: dict[str, str]) -> tuple | None:
    """The first of `RULES` that fits the tags (None too for what stands out of sight)."""
    if tags.get("location") in ("underground", "roof", "rooftop", "indoor"):
        return None
    for rule in RULES:
        name, key, values = rule[:3]
        v = tags.get(key)
        if v is None or v == "no" or (values is not None and v not in values.split("|")):
            continue
        if name == "wind turbine" and tags.get("generator:source") != "wind":
            continue
        if key == "waterway" and tags.get("tunnel") in ("culvert", "yes"):
            return None
        return rule
    return None


def near_query(lat: float, lon: float) -> str:
    near = f"(around:{_fmt(NEAR_M)},{_fmt(lat)},{_fmt(lon)})"
    far = f"(around:{_fmt(FAR_M)},{_fmt(lat)},{_fmt(lon)})"
    parts = [f'  nwr["{k}"]{near};' for k in KEYS]
    parts += [f'  nwr["man_made"~"^({"|".join(TALL)})$"]{far};',
              f'  nwr["generator:source"="wind"]{far};',
              f'  node["power"="tower"](around:600,{_fmt(lat)},{_fmt(lon)});']  # fmt: skip
    return "[out:json][timeout:60];\n(\n" + "\n".join(parts) + "\n);\nout tags center;\n"


TALL = [v for r in RULES if r[1] == "man_made" and r[5] for v in r[2].split("|")]


def road_point(rng: random.Random, box, ask) -> tuple[float, float] | None:
    """A random spot in the box, on its nearest road."""
    s, w, n, e = box
    for _ in range(6):
        lat, lon = round(rng.uniform(s, n), 5), round(rng.uniform(w, e), 5)
        cls = "motorway|trunk|primary|secondary|tertiary|unclassified|residential"
        q = (f'[out:json][timeout:60];\nway["highway"~"^({cls})$"]'
             f"(around:900,{_fmt(lat)},{_fmt(lon)});\nout geom;\n")  # fmt: skip
        k = math.cos(math.radians(lat))
        pts = [(g["lat"], g["lon"]) for el in ask(q) for g in el.get("geometry") or [] if g]
        if pts:
            return min(pts, key=lambda p: math.hypot(p[0] - lat, (p[1] - lon) * k))
    return None


def table(found: list[tuple[str, Counter]]) -> str:
    """The Markdown table: one row per class, the not built and most noticeable first."""
    kinds = list(dict.fromkeys(k for k, _ in found))
    info = {}
    for r in RULES:
        info.setdefault(r[0], r)
    rows = []
    for name, r in info.items():
        n = sum(1 for _, c in found if c[name])
        total = sum(c[name] for _, c in found)
        lost = {BUILT: 0.0, PART: 0.5, DROP: 1.0, NONE: 1.0}[r[3]]
        if total:
            per = [f"{sum(1 for k, c in found if k == kind and c[name])}" for kind in kinds]
            rows.append((-lost * r[4] * n, -n, name, r[3], n, total, per, r[6]))
    of = Counter(k for k, _ in found)
    out = [f"{len(found)} random road points, everything within {NEAR_M:.0f} m "
           f"(tall things: {FAR_M:.0f} m; hydro towers: 600 m).", "",
           "| class | the builder | score | points | things | "
           + " | ".join(f"{k} ({of[k]})" for k in kinds) + " | note |",
           "|---" * (6 + len(kinds)) + "|"]  # fmt: skip
    for score, _, name, how, n, total, per, note in sorted(rows):
        out.append(f"| {name} | {how} | {-score:g} | {n} | {total} | {' | '.join(per)} | {note} |")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--points", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--points-out", type=Path)
    ap.add_argument("--pause", type=float, default=1.0, help="seconds between two queries")
    a = ap.parse_args()
    boxes = json.loads(a.boxes.read_text(encoding="utf-8"))
    rng = random.Random(a.seed)

    def ask(q: str) -> list[dict]:
        t = time.monotonic()
        body = json.loads(_cached_query(q, None, False, None))
        if time.monotonic() - t > 0.2:  # it came over the network
            time.sleep(a.pause)
        return body["elements"]

    found, points = [], []
    for i in range(a.points):
        b = boxes[i % len(boxes)]
        try:
            p = road_point(rng, b["box"], ask)
            els = ask(near_query(*p)) if p else None
        except Exception as e:  # noqa: BLE001 - one point less is no reason to stop
            print(f"{i}: {b['kind']}: {str(e)[:120]}", flush=True)
            continue
        if els is None:
            continue
        hits = Counter()
        for el in els:
            r = classify(el.get("tags") or {})
            if r is not None:
                hits[r[0]] += 1
        found.append((b["kind"], hits))
        points.append({"kind": b["kind"], "at": p, "found": dict(hits.most_common())})
        print(f"{i}: {b['kind']}: {sum(hits.values())} things", flush=True)
        if a.points_out:
            a.points_out.write_text(json.dumps(points, indent=1), encoding="utf-8")
    text = table(found)
    print(text)
    if a.out:
        a.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
