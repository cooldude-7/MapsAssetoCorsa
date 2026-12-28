"""`data/acmg_nav.json`: the road network of an A to B (or loop) track for the in-game GPS.

The GPS app (`csp/apps/acmg-gps`, `driftmaps.csp_apps`) searches and routes on this file; the
game and the track don't need it. It holds what the car can drive: the main route and the built
side roads, joined where they meet.

    {"version": 1,
     "nodes": [[x, y, z], ...],
     "edges": [{"a": int, "b": int, "name": str, "class": str, "oneway": bool,
                "speed_kmh": num, "pts": [[x, y, z], ...]}, ...],
     "places": [{"name": str, "kind": str, "x": num, "y": num, "z": num, "edge": int}, ...]}

AC world metres (x east, y up, z south). `a`, `b` and `edge` count from 0; `pts` runs from node a
to node b with both ends included; `oneway` means a to b only; `class` is the OSM highway value.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from driftmaps.geometry.warrants import CLASS_DEFAULT_SPEED, parse_maxspeed

__all__ = ["NAV_FILE", "Place", "build_nav", "nav_places", "write_nav"]

NAV_FILE = "acmg_nav.json"
SIMPLIFY_M = 0.12  # the points left out are this close to the line (sideways and in height)
SAME_NODE_M = 1.5  # junctions closer together than this along the route are one
PLACE_REACH_M = 150.0  # places further from every road are left out


@dataclass(frozen=True)
class Place:
    name: str
    kind: str
    xz: tuple[float, float]


@dataclass
class _Net:
    nodes: list[list[float]] = field(default_factory=list)
    keys: dict[object, int] = field(default_factory=dict)
    edges: list[dict] = field(default_factory=list)

    def node(self, p, key: object = None) -> int:
        """The node for `key`, made at `p` the first time (no key: always a new one)."""
        if key is not None and key in self.keys:
            return self.keys[key]
        self.nodes.append([float(v) for v in p])
        n = len(self.nodes) - 1
        if key is not None:
            self.keys[key] = n
        return n

    def edge(self, a: int, b: int, pts: np.ndarray, tags: Mapping[str, str], oneway: int) -> None:
        """One edge; `oneway` 1: along `pts`, -1: against, 0: both ways."""
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        pa, pb = np.array(self.nodes[a]), np.array(self.nodes[b])
        inner = pts[
            (np.linalg.norm(pts - pa, axis=1) > 0.3) & (np.linalg.norm(pts - pb, axis=1) > 0.3)
        ]
        line = np.concatenate([[pa], inner, [pb]])
        if a == b and len(inner) < 2:
            return
        if oneway < 0:
            a, b, line = b, a, line[::-1]
        line = line[_simplify(line, SIMPLIFY_M)]
        if np.linalg.norm(np.diff(line, axis=0), axis=1).sum() < 0.05:
            return
        highway = tags.get("highway", "")
        speed = parse_maxspeed(tags.get("maxspeed")) or CLASS_DEFAULT_SPEED.get(
            highway.removesuffix("_link"), 50.0
        )
        self.edges.append(
            {
                "a": a,
                "b": b,
                "name": tags.get("name") or tags.get("ref") or "",
                "class": highway,
                "oneway": oneway != 0,
                "speed_kmh": round(speed, 1),
                "pts": line,
            }
        )


def _simplify(p: np.ndarray, tol: float) -> np.ndarray:
    """Mask of the points kept by Douglas-Peucker in 3D."""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        d = p[j] - p[i]
        ll = float(d @ d)
        q = p[i + 1 : j] - p[i]
        t = np.clip(q @ d / ll, 0, 1) if ll > 1e-12 else np.zeros(len(q))
        off = np.linalg.norm(q - t[:, None] * d, axis=1)
        k = int(np.argmax(off))
        if off[k] > tol:
            keep[i + 1 + k] = True
            stack += [(i, i + 1 + k), (i + 1 + k, j)]
    return keep


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) index of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(int)))
    return [(int(a), int(b) - 1) for a, b in zip(edges[::2], edges[1::2], strict=True)]


class _Rings:
    """The roundabouts: nodes where roads meet them, then one-way edges in between."""

    def __init__(self, net: _Net, roundabouts: Iterable, driving_side: str) -> None:
        self.net = net
        self.all = list(roundabouts)
        self.on: list[dict[int, float]] = [{} for _ in self.all]  # node -> angle
        self.sign = 1.0 if driving_side == "left" else -1.0  # angles grow clockwise from above

    def point(self, i: int, angle: float) -> np.ndarray:
        rb = self.all[i]
        xz = np.asarray(rb.centre, np.float64) + rb.radius * np.array(
            [math.cos(angle), math.sin(angle)]
        )
        y = float(np.asarray(rb.zone.height(xz.reshape(1, 2))).reshape(-1)[0]) if rb.zone else 0.0
        return np.array([xz[0], y, xz[1]])

    def join(self, i: int, p, key: object = None) -> int:
        """The ring node nearest to `p` (roads meeting it within 3 m share one)."""
        c = np.asarray(self.all[i].centre, np.float64)
        angle = math.atan2(p[2] - c[1], p[0] - c[0])
        at = self.point(i, angle)
        for n in self.on[i]:
            if math.dist(self.net.nodes[n], at) < 3.0:
                if key is not None:
                    self.net.keys[key] = n
                return n
        n = self.net.node(at, key)
        self.on[i][n] = angle
        return n

    def of_node(self, node: int) -> int | None:
        return next((i for i, rb in enumerate(self.all) if node in rb.nodes), None)

    def build(self) -> None:
        for i, rb in enumerate(self.all):
            tags = {"highway": "unclassified", "maxspeed": "30", "name": rb.name}
            order = sorted(self.on[i], key=lambda n: self.sign * self.on[i][n])
            for k, a in enumerate(order):
                b = order[(k + 1) % len(order)]
                a0, a1 = self.on[i][a], self.on[i][b]
                sweep = (self.sign * (a1 - a0)) % (2 * math.pi) or 2 * math.pi
                steps = max(3, math.ceil(sweep / math.radians(12)))
                angles = a0 + self.sign * np.linspace(0, sweep, steps + 1)
                if a == b:  # a single road: the edge comes back to where it started
                    half = self.net.node(self.point(i, a0 + self.sign * math.pi))
                    mid = len(angles) // 2
                    pts = np.array([self.point(i, t) for t in angles])
                    self.net.edge(a, half, pts[1:mid], tags, 1)
                    self.net.edge(half, a, pts[mid + 1 : -1], tags, 1)
                else:
                    self.net.edge(a, b, np.array([self.point(i, t) for t in angles]), tags, 1)


def _look(tags: Mapping[str, str]) -> tuple:
    return tuple(tags.get(k, "") for k in ("name", "ref", "highway", "maxspeed"))


def build_nav(
    model,
    way_id: np.ndarray,
    ways: Mapping[int, Mapping[str, str]],
    oneway: np.ndarray | None,
    network=None,
    *,
    driving_side: str = "right",
    places: Iterable[Place] = (),
) -> dict:
    """The file's content for a route `model` (`RoadModel`) and its built `RoadNetwork`.

    `way_id` and `oneway` are per route station, `ways` the OSM tags by way id (side road ways
    too, when known)."""
    net = _Net()
    centre = np.asarray(model.centre, np.float64)
    s = np.asarray(model.s, np.float64)
    n = len(centre)
    way_id = np.asarray(way_id) if len(way_id) == n else np.full(n, -1)
    one = np.zeros(n, int) if oneway is None or len(oneway) != n else np.sign(oneway).astype(int)
    closed = bool(getattr(model, "closed", False))
    if closed and np.linalg.norm(centre[0] - centre[-1]) > 0.05:  # come back to the first station
        gap = float(np.linalg.norm(centre[0] - centre[-1]))
        centre, s = np.vstack([centre, centre[:1]]), np.append(s, s[-1] + gap)
        way_id, one, n = np.append(way_id, way_id[-1]), np.append(one, one[-1]), n + 1
    tags_at = [ways.get(int(w)) or {} for w in way_id]
    sides = list(getattr(network, "side_roads", None) or [])
    rings = _Rings(net, getattr(network, "roundabouts", None) or [], driving_side)

    # Where the route is on a roundabout, the ring's own edges stand in for it.
    on_ring = np.full(n, -1)
    for i, rb in enumerate(rings.all):
        d = np.linalg.norm(centre[:, [0, 2]] - np.asarray(rb.centre), axis=1)
        on_ring[d <= rb.radius + 1.0] = i

    # The route is cut at its junctions and where its name, class, speed or direction changes.
    look = [(*_look(t), int(o)) for t, o in zip(tags_at, one, strict=True)]
    cuts: dict[int, list] = {0: [], n - 1: []}
    for i in range(1, n):
        if look[i] != look[i - 1]:
            cuts.setdefault(i, [])
    xz = centre[:, [0, 2]]
    known = {j.node: j.route_s for j in getattr(network, "junctions", None) or []}
    for sr in sides:
        for end, (kind, node) in ((0, sr.start), (-1, sr.end)):
            if kind != "route":
                continue
            at = known.get(node)
            if at is None:
                i = int(np.argmin(np.linalg.norm(xz - sr.model.centre[end, [0, 2]], axis=1)))
            else:
                i = int(np.argmin(np.abs(s - at)))
            cuts.setdefault(i, []).append(node)
    order = sorted(cuts)
    kept: list[int] = []
    for i in order:  # neighbours merge into one node
        if kept and s[i] - s[kept[-1]] < SAME_NODE_M and i != n - 1:
            cuts[kept[-1]] += cuts[i]
        elif kept and s[i] - s[kept[-1]] < SAME_NODE_M and len(kept) > 1:
            cuts[i] += cuts[kept.pop()]
            kept.append(i)
        else:
            kept.append(i)

    def route_node(i: int) -> int:
        key = ("route", 0 if closed and i == n - 1 else i)
        node = net.node(centre[i], key)
        for osm in cuts.get(i, []):
            net.keys.setdefault(("osm", osm), node)
        return node

    runs = [r for k in range(len(rings.all)) for r in _runs(on_ring == k)]
    for i, j in runs:
        ring = int(on_ring[i])
        for at in {i, j}:
            if 0 < at < n - 1 or closed:
                rings.join(ring, centre[at], ("route", at))
        inside = [k for k in kept if i <= k <= j]
        for k in inside:
            for osm in cuts[k]:
                net.keys.setdefault(("osm", osm), rings.join(ring, centre[k]))
            if k not in (0, n - 1):
                kept.remove(k)
        if i == 0 and not closed:  # A or B on the roundabout: start from its ring
            net.keys.setdefault(("route", 0), rings.join(ring, centre[0]))
        if j == n - 1 and not closed:
            net.keys.setdefault(("route", n - 1), rings.join(ring, centre[n - 1]))
        kept += [k for k in (i, j) if k not in kept]
    kept.sort()
    inside_run = {(i, j) for i, j in runs}
    for i, j in zip(kept[:-1], kept[1:], strict=True):
        if (i, j) in inside_run:
            continue
        a, b = route_node(i), route_node(j)
        mid = min(i + max(1, (j - i) // 2), n - 1)
        net.edge(a, b, centre[i : j + 1], tags_at[mid], int(one[mid]))

    # Side roads, cut where their way's name changes.
    for sr in sides:
        pts = np.asarray(sr.model.centre, np.float64)
        ids = np.asarray(sr.way_ids)
        tags = [ways.get(int(w)) or sr.tags for w in ids] if len(ids) == len(pts) else None
        tags = tags or [sr.tags] * len(pts)
        ends = []
        for i, (kind, node) in ((0, sr.start), (len(pts) - 1, sr.end)):
            ring = rings.of_node(node) if kind == "ring" else None
            if ring is not None:
                ends.append(rings.join(ring, pts[i]))
            elif kind in ("route", "road") and node >= 0:
                ends.append(net.node(pts[i], ("osm", node)))
            else:
                ends.append(net.node(pts[i]))
        at = [0]
        for i in range(2, len(pts) - 1):
            if _look(tags[i]) != _look(tags[i - 1]):
                at.append(i)
        at.append(len(pts) - 1)
        nodes = [ends[0], *(net.node(pts[i]) for i in at[1:-1]), ends[1]]
        for k in range(len(at) - 1):
            i, j = at[k], at[k + 1]
            net.edge(nodes[k], nodes[k + 1], pts[i : j + 1], tags[(i + j) // 2], int(sr.oneway))
    rings.build()
    return _finish(net, places)


def _finish(net: _Net, places: Iterable[Place]) -> dict:
    """The JSON object, without unused nodes, and the places put on their nearest edge."""
    used = sorted({n for e in net.edges for n in (e["a"], e["b"])})
    renumber = {old: new for new, old in enumerate(used)}

    def rounded(p) -> list[float]:
        return [round(float(v), 2) + 0.0 for v in p]

    out = []
    if net.edges:
        dense = [_dense(e["pts"]) for e in net.edges]
        xyz = np.concatenate(dense)
        owner = np.repeat(np.arange(len(dense)), [len(d) for d in dense])
        for p in places:
            d = np.linalg.norm(xyz[:, [0, 2]] - np.asarray(p.xz, np.float64), axis=1)
            k = int(np.argmin(d))
            if d[k] <= PLACE_REACH_M:
                x, y, z = rounded((p.xz[0], xyz[k, 1], p.xz[1]))
                out.append(
                    {"name": p.name, "kind": p.kind, "x": x, "y": y, "z": z, "edge": int(owner[k])}
                )
    return {
        "version": 1,
        "nodes": [rounded(net.nodes[i]) for i in used],
        "edges": [
            {
                **e,
                "a": renumber[e["a"]],
                "b": renumber[e["b"]],
                "pts": [rounded(p) for p in e["pts"]],
            }
            for e in net.edges
        ],
        "places": out,
    }


def _dense(pts: np.ndarray, step: float = 5.0) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    q = np.linspace(0, d[-1], max(2, int(d[-1] / step) + 1))
    return np.stack([np.interp(q, d, pts[:, k]) for k in range(3)], axis=1)


def nav_places(
    model,
    s_a: float,
    s_b: float,
    closed: bool,
    osm_places=None,
    to_xz: Callable[[np.ndarray], np.ndarray] | None = None,
) -> list[Place]:
    """The start and finish, and the named OSM areas and stops (`geo.places.Places`)."""
    s = np.asarray(model.s)
    ends = [("Start", s_a)] if closed else [("Start", s_a), ("Finish", s_b)]
    out = []
    for name, at in ends:
        x, _, z = model.centre[int(np.argmin(np.abs(s - at)))]
        out.append(Place(name, name.lower(), (float(x), float(z))))
    if osm_places is None or to_xz is None:
        return out
    seen = set()
    items = [(a.tags, a.kind, np.asarray(a.outer).mean(axis=0)) for a in osm_places.areas]
    items += [(p.tags, "stop", np.array([p.lon, p.lat])) for p in osm_places.points]
    for tags, kind, lonlat in items:
        name = (tags.get("name") or "").strip()
        if name and (name, kind) not in seen:
            seen.add((name, kind))
            x, z = np.asarray(to_xz(np.asarray(lonlat, np.float64).reshape(1, 2))).reshape(2)
            out.append(Place(name, str(kind), (float(x), float(z))))
    return out


def write_nav(path: Path, nav: dict) -> Path:
    """Writes the file: compact JSON, one edge per line."""
    text = json.dumps
    c = (",", ":")
    edges = ",\n".join(text(e, separators=c, ensure_ascii=False) for e in nav["edges"])
    places = ",\n".join(text(p, separators=c, ensure_ascii=False) for p in nav["places"])
    Path(path).write_text(
        f'{{"version":{nav["version"]},\n"nodes":{text(nav["nodes"], separators=c)},\n'
        f'"edges":[\n{edges}\n],\n"places":[\n{places}\n]}}\n',
        encoding="utf-8",
        newline="\n",
    )
    return Path(path)
