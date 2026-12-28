"""Which photos to compare with: a spread of settings along the built roads.

The setting of a photo comes from the OSM roads near the route:

- intersection: a named or numbered road crosses within `JUNCTION_AHEAD_M` ahead of the camera
- shops:        three or more parking aisles / commercial driveways close by
- house street: on a residential street
- rural road:   no residential street within `RURAL_M`
- main road:    any other through road
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

SETTINGS = ("intersection", "house street", "main road", "shops", "rural road")
STREETS = ("residential", "living_street", "unclassified")
THROUGH = ("motorway", "trunk", "primary", "secondary", "tertiary")
ON_ROAD_M = 14.0
ALONG_DEG = 35.0
JUNCTION_AHEAD_M = 38.0
SHOPS_M = 70.0
RURAL_M = 220.0
SAME_ROAD = 0.4


@dataclass
class Roads:
    """The road segments near the route in local metres (x east, y north)."""

    a: np.ndarray
    b: np.ndarray
    way: np.ndarray  # index into `tags`
    tags: list[dict]
    junctions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    def kind(self) -> np.ndarray:
        return np.array([self.tags[w].get("highway", "") for w in self.way])


def roads_from_ways(ways: Sequence, proj) -> Roads:
    """`ways`: objects with `lonlat` (N, 2), `nodes` and `tags` (`geo.overpass.Way`)."""
    a, b, way, tags = [], [], [], []
    at: dict[int, set[str]] = defaultdict(set)
    where: dict[int, np.ndarray] = {}
    for w in ways:
        if not w.tags.get("highway") or len(w.lonlat) < 2:
            continue
        xy = proj.to_xy(np.asarray(w.lonlat, np.float64))
        a.append(xy[:-1])
        b.append(xy[1:])
        way.append(np.full(len(xy) - 1, len(tags)))
        tags.append(dict(w.tags))
        if w.tags["highway"] in STREETS + THROUGH:
            name = w.tags.get("name") or w.tags.get("ref")
            for nid, p in zip(w.nodes, xy, strict=True):
                where[nid] = p
                if name:  # unnamed links and slip lanes do not make an intersection
                    at[nid].add(name)
    if not a:
        raise ValueError("no roads near the route")
    cross = [where[k] for k, v in sorted(at.items()) if len(v) > 1]
    return Roads(np.concatenate(a), np.concatenate(b), np.concatenate(way), tags,
                 np.array(cross).reshape(-1, 2))  # fmt: skip


def segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    t = np.clip(((p - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
    return np.hypot(*(a + d * t[:, None] - p).T)


def setting(xy: np.ndarray, heading: float, roads: Roads) -> tuple[str, str] | None:
    """(setting, road name) of a camera, or None when it is off the road or looks sideways."""
    kind = roads.kind()
    dist = segment_distance(xy, roads.a, roads.b)
    drivable = np.isin(kind, STREETS + THROUGH)
    if not drivable.any():
        return None
    d = roads.b - roads.a
    bearing = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    off = np.abs((bearing - heading + 90) % 180 - 90)
    ok = drivable & (dist <= ON_ROAD_M) & (off <= ALONG_DEG)
    if not ok.any():
        return None
    i = int(np.argmin(np.where(ok, dist, np.inf)))
    name = roads.tags[roads.way[i]].get("name", "unnamed road")
    look = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
    rel = roads.junctions - xy
    ahead = rel @ look
    side = np.abs(rel @ np.array([look[1], -look[0]]))
    if ((ahead > 4) & (ahead < JUNCTION_AHEAD_M) & (side < 15)).any():
        return "intersection", name
    svc = np.array([t.get("service") in ("parking_aisle", "drive-through") for t in roads.tags])
    if len(np.unique(roads.way[(dist < SHOPS_M) & svc[roads.way]])) >= 3:
        return "shops", name
    if kind[i] in STREETS:
        return "house street", name
    if not ((dist < RURAL_M) & np.isin(kind, ("residential", "living_street"))).any():
        return "rural road", name
    return "main road", name


def to_lane(xy: np.ndarray, heading: float, roads: Roads) -> tuple[np.ndarray, float]:
    """Move a camera that photo positioning left off the driving lane back onto it: metres to
    the right of the OSM centreline are clamped to a lane (two-way) or the carriageway
    (one-way). Returns the position and how far it moved."""
    kind = roads.kind()
    d = roads.b - roads.a
    n = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    bearing = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
    off = np.abs((bearing - heading + 90) % 180 - 90)
    dist = segment_distance(xy, roads.a, roads.b)
    dist = np.where(np.isin(kind, STREETS + THROUGH) & (off <= ALONG_DEG), dist, np.inf)
    i = int(np.argmin(dist))
    if not np.isfinite(dist[i]) or dist[i] > ON_ROAD_M:
        return xy, 0.0
    u = d[i] / n[i]
    if u @ [math.sin(math.radians(heading)), math.cos(math.radians(heading))] < 0:
        u = -u
    right = np.array([u[1], -u[0]])
    r = float((xy - roads.a[i]) @ right)
    lanes = roads.tags[roads.way[i]].get("lanes", "2")
    lanes = int(lanes) if lanes.isdigit() else 2
    half = lanes * 3.5 / 2
    if roads.tags[roads.way[i]].get("oneway") == "yes":
        want = min(max(r, 1.5 - half), half - 1.5)
    else:
        want = min(max(r, 1.2), max(half - 1.5, 2.0))
    return xy + right * (want - r), abs(want - r)


def spread(xy: np.ndarray, score: np.ndarray, n: int, gap_m: float,
           road: Sequence[str] | None = None) -> list[int]:  # fmt: skip
    """Up to `n` indices, best score first, at least `gap_m` apart (halved until they fit).
    A road already picked k times costs k * `SAME_ROAD`, so one long road does not fill up."""
    road = list(road) if road is not None else [""] * len(score)
    picked: list[int] = []
    while len(picked) < n and gap_m >= 15:
        used = Counter(road[j] for j in picked)
        best = None
        for i in range(len(score)):
            if i in picked or any(np.hypot(*(xy[i] - xy[j])) < gap_m for j in picked):
                continue
            s = float(score[i]) - SAME_ROAD * used[road[i]]
            if best is None or s > best[0]:
                best = (s, i)
        if best is None:
            gap_m /= 2
        else:
            picked.append(best[1])
    return picked


def choose(
    photos: Sequence, proj, roads: Roads, route_xy: np.ndarray, quota: dict[str, int],
    max_off_m: float = 150.0, gap_m: float = 240.0,
) -> list[dict]:  # fmt: skip
    """Points `{photo, setting, road, xy}`: newest and sharpest first within each setting."""
    if not photos:
        return []
    xy = proj.to_xy(np.array([(p.lon, p.lat) for p in photos]))
    groups: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for i, p in enumerate(photos):
        if segment_distance(xy[i], route_xy[:-1], route_xy[1:]).min() > max_off_m:
            continue
        got = setting(xy[i], p.heading, roads)
        if got:
            groups[got[0]].append((i, got[1]))
    out = []
    for name in SETTINGS:
        rows = groups.get(name, [])
        idx = np.array([i for i, _ in rows], int)
        if not len(idx):
            continue
        # A year newer is worth 0.1 of Mapillary's 0..1 quality score.
        score = np.array([photos[i].quality + photos[i].captured / 3.156e7 * 0.1 for i in idx])
        for k in spread(xy[idx], score, quota.get(name, 0), gap_m,
                        [r for _, r in rows]):
            out.append({"photo": photos[idx[k]], "setting": name, "road": rows[k][1],
                        "xy": xy[idx[k]].tolist()})  # fmt: skip
    return out


def on_route(xy: np.ndarray, heading: float, route_xy: np.ndarray, max_m: float = 25.0) -> bool:
    """Whether a camera drives along the route (either way), not on a side road near it."""
    d = np.hypot(*(route_xy - xy).T)
    i = int(d.argmin())
    if d[i] > max_m:
        return False
    a, b = route_xy[max(0, i - 3)], route_xy[min(len(route_xy) - 1, i + 3)]
    along = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
    off = abs((heading - along + 90.0) % 180.0 - 90.0)
    return off <= 35.0
