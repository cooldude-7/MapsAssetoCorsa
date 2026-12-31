"""Short splits: a two-way street that OSM draws as two one-way halves for a few dozen metres.

Mappers split a street round a pedestrian refuge or a short island at a crossing. The curbs run
straight past it, but two halves that leave one centreline and come back to it, each with its own
width, bulge and pinch. `close_splits` makes one two-way street of them again, along the middle of
the two halves; whether an island stands there is for the aerial photo to say
(`geometry.refuges`), from the `ClosedSplit`s it returns.

What closes: two one-way chains of the same street (name or ref), one each way between the same
two nodes, each at most `MOST_M` long and nowhere more than `APART_M` from each other, where the
street goes on two-way at both ends. Longer or wider ones are real divided roads (their medians:
`geometry.divided`).

- The halves' nodes lie on the middle line, in order; a cross street that passed a node of each
  half passes one (`alias`), and the piece of it between the halves is gone.
- The merged street keeps the halves' way ids, a new piece wherever the tags of either change.
- A side street that splits round an island at its mouth stays split, but its halves often keep
  the `lanes` of the whole street: `_share_lanes` gives each its part.
- `close_route` does the same to a route that drives along a half. A route that begins or ends
  inside a split keeps it (its pins are measured along those very edges): pass its edges as
  `keep`."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
import shapely

from driftmaps.geo.attributes import is_oneway
from driftmaps.geo.overpass import NetworkData, OsmNode, Way
from driftmaps.geo.router import Route, RouteEdge

__all__ = ["ClosedSplit", "Closing", "close_route", "close_splits"]

MOST_M = 110.0  # the longer half
APART_M = 9.0  # between the two halves' lines: two lanes each way and no more than a slim island
CLASSES = frozenset({"primary", "secondary", "tertiary", "unclassified", "residential"})
TURNS_APART_M = 6.0  # ... with turn lanes of its own a half is a carriageway, with a median
SAME_M = 3.0  # nodes of the two halves this near along the street are one
LINK_M = 9.0  # ... or this near, if a cross street joins them
STRAIGHT_M = 1.5  # a middle line this close to straight is straight
MOUTH_M = 45.0  # the longer half of a side street that splits round an island at its mouth
MOUTH_CLASSES = CLASSES | {"living_street", "service"}
APEX_M = 12.0  # its halves come together again within this
FEET_M = 30.0  # ... and meet the main street this near each other


@dataclass(frozen=True)
class ClosedSplit:
    """One split that was closed: the middle line (lon, lat), and how far apart the halves were
    drawn at each of its points (m)."""

    lonlat: np.ndarray
    apart: np.ndarray


@dataclass(frozen=True)
class Closing:
    """What `close_splits` did, for `close_route`."""

    ways: Mapping[int, Way]  # the merged pieces
    gone: frozenset[int]  # way ids of the halves (some are used again in `ways`)
    alias: Mapping[int, int]
    at: Mapping[int, tuple[float, float]]  # new positions of the nodes (lon, lat)
    paths: tuple[tuple[int, ...], ...]  # node order along each merged street
    splits: tuple[ClosedSplit, ...] = ()

    def moved(self, nodes: Sequence[OsmNode]) -> tuple[OsmNode, ...]:
        """Tagged nodes where they are now, one for the two that became one."""
        out: dict[int, OsmNode] = {}
        for q in sorted(nodes, key=lambda q: (q.id in self.alias, q.id)):
            n = self.alias.get(q.id, q.id)
            tags = {**q.tags, **(out[n].tags if n in out else {})}
            out[n] = OsmNode(n, self.at.get(n, q.lonlat), tags)
        return tuple(out[k] for k in sorted(out))


def _key(tags: Mapping[str, str]) -> str:
    return (tags.get("name") or tags.get("ref") or "").strip().lower()


def _along(w: Way) -> tuple[tuple[int, ...], np.ndarray]:
    """A one-way way's nodes and points in its driving direction."""
    ll = np.asarray(w.lonlat, float)
    return (w.nodes, ll) if is_oneway(w.tags) > 0 else (w.nodes[::-1], ll[::-1])


def _length(xy: np.ndarray) -> float:
    return float(np.hypot(*np.diff(xy, axis=0).T).sum())


class _Chain:
    """One half: its ways in driving order as one line."""

    def __init__(self, ways: Sequence[Way], proj) -> None:
        nodes: list[int] = []
        pts: list[np.ndarray] = []
        self.ways = list(ways)
        cuts = [0]
        for w in ways:
            n, ll = _along(w)
            k = 1 if nodes else 0
            nodes += n[k:]
            pts.append(np.asarray(proj.to_xy(ll))[k:])
            cuts.append(len(nodes) - 1)
        self.nodes = nodes
        self.xy = np.concatenate(pts)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(self.xy, axis=0).T))])
        self.at = s / max(s[-1], 1e-9)  # 0..1 along the half
        self.cuts = [float(self.at[c]) for c in cuts]
        self.line = shapely.LineString(self.xy)

    def way_at(self, t: float) -> Way:
        k = int(np.searchsorted(self.cuts[1:-1], t, side="right"))
        return self.ways[k]


def _find(ways: Sequence[Way], proj, keep: frozenset[int]) -> list[tuple[_Chain, _Chain]]:
    out: dict[tuple[int, str], list[Way]] = defaultdict(list)
    two: dict[int, set[str]] = defaultdict(set)
    for w in ways:
        if w.tags.get("highway") not in CLASSES or len(w.nodes) < 2 or not _key(w.tags):
            continue
        if w.tags.get("junction") in ("roundabout", "circular"):
            continue
        if is_oneway(w.tags):
            out[_along(w)[0][0], _key(w.tags)].append(w)
        else:
            for n in w.nodes:
                two[n].add(_key(w.tags))

    def chains(start: int, key: str) -> dict[int, list[Way]]:
        """The one-way chains from `start` to a node where the street is two-way again."""
        found: dict[int, list[Way]] = {}
        todo: list[tuple[int, list[Way], float]] = [(start, [], 0.0)]
        while todo:
            n, c, length = todo.pop()
            if c and key in two[n]:
                if n != start:
                    found.setdefault(n, c)
                continue
            for w in sorted(out[n, key], key=lambda w: w.id):
                far = length + _length(np.asarray(proj.to_xy(w.lonlat)))
                if far <= MOST_M and w not in c and len(c) < 12:
                    todo.append((_along(w)[0][-1], [*c, w], far))
        return found

    done: list[tuple[_Chain, _Chain]] = []
    used: set[int] = set()
    for n, key in sorted(k for k in out if k[1] in two[k[0]]):
        for end, there in sorted(chains(n, key).items()):
            back = chains(end, key).get(n)
            ids = {w.id for w in [*there, *(back or [])]}
            if back is None or ids & used or ids & keep:
                continue
            a, b = _Chain(there, proj), _Chain(back, proj)
            t = np.linspace(0.0, 1.0, 41)
            pa = shapely.line_interpolate_point(a.line, t, normalized=True)
            pb = shapely.line_interpolate_point(b.line, t, normalized=True)
            apart = max(shapely.distance(b.line, pa).max(), shapely.distance(a.line, pb).max())
            turns = any("turn:lanes" in w.tags for w in (*there, *back))
            if apart <= (TURNS_APART_M if turns else APART_M):
                used |= ids
                done.append((a, b))
    return done


def _even(mid: np.ndarray) -> np.ndarray:
    """The middle line without the kinks where the halves leave the street and come back."""
    t = np.linspace(0.0, 1.0, len(mid))[:, None]
    chord = mid[0] + t * (mid[-1] - mid[0])
    if np.hypot(*(mid - chord).T).max() <= STRAIGHT_M:
        return chord
    out = mid - chord
    for _ in range(3):  # (both ends stay where they are)
        k = max(len(mid) // 8, 1)
        pad = np.concatenate([-out[k:0:-1], out, -out[-2 : -k - 2 : -1]])
        out = np.stack([np.convolve(pad[:, j], np.full(2 * k + 1, 1.0 / (2 * k + 1)), "valid")
                        for j in (0, 1)], axis=1)  # fmt: skip
    return chord + out


def _tags(a: Way, b: Way) -> dict[str, str]:
    """One two-way piece's tags: `a` runs along it, `b` against it."""
    out = {k: v for k, v in a.tags.items() if k != "oneway" and not k.startswith("oneway:")}
    n = []
    for w, way in ((a, "forward"), (b, "backward")):
        raw = w.tags.get("lanes") or w.tags.get("lanes:forward") or "1"
        n.append(int(raw) if raw.isdigit() and int(raw) > 0 else 1)
        out[f"lanes:{way}"] = str(n[-1])
        turns = w.tags.get("turn:lanes") or w.tags.get("turn:lanes:forward")
        if turns:
            out[f"turn:lanes:{way}"] = turns
    out.pop("turn:lanes", None)
    out["lanes"] = str(sum(n))
    for k in ("width", "est_width", "width:carriageway"):  # a half's width
        out.pop(k, None)
    return out


def mouth_halves(ways: Sequence, xy_of) -> list[tuple[object, object]]:
    """The pairs of one-way halves, one in and one out, of side streets that split round an
    island at their mouth. `xy_of(way)`: its points in metres."""
    ends: list[tuple[object, tuple[int, ...], np.ndarray]] = []
    for w in ways:
        if w.tags.get("highway") not in MOUTH_CLASSES or len(w.nodes) < 2:
            continue
        if not is_oneway(w.tags) or w.tags.get("junction") in ("roundabout", "circular"):
            continue
        xy = np.asarray(xy_of(w), float)
        if _length(xy) <= MOUTH_M:
            back = str(w.tags.get("oneway")) == "-1"
            ends.append((w, tuple(w.nodes[::-1] if back else w.nodes), xy[::-1] if back else xy))
    out = []
    used: set[int] = set()
    for a, na, pa in ends:  # out of the main street ...
        for b, nb, pb in ends:  # ... and back into it
            if a is b or {a.id, b.id} & used or a.tags.get("highway") != b.tags.get("highway"):
                continue
            if _key(a.tags) != _key(b.tags) or na[0] == nb[-1]:
                continue
            apex, feet = np.hypot(*(pa[-1] - pb[0])), np.hypot(*(pa[0] - pb[-1]))
            meet = bool(set(na[1:]) & set(nb[:-1]))
            # Side by side: two pieces of a big crossing's box meet at a right angle.
            u, v = pa[-1] - pa[0], pb[-1] - pb[0]
            if u @ v > -0.6 * np.hypot(*u) * np.hypot(*v):
                continue
            if meet and apex <= APEX_M and 3.0 <= feet <= FEET_M:
                used |= {a.id, b.id}
                out.append((a, b))
    return out


def _share_lanes(net: NetworkData, proj, keep: frozenset[int]) -> NetworkData:
    """`net`, with the halves of `mouth_halves` that both carry the whole street's lanes
    given their part of them."""
    mine: dict[int, Way] = {}
    for pair in mouth_halves(net.ways, lambda w: proj.to_xy(np.asarray(w.lonlat))):
        lanes = {w.tags.get("lanes", "") for w in pair}
        turns = any(k.startswith("turn:lanes") for w in pair for k in w.tags)
        if len(lanes) != 1 or turns or keep & {w.id for w in pair}:
            continue
        (n,) = lanes
        if n.isdigit() and int(n) >= 2:
            for w in pair:
                mine[w.id] = replace(w, tags={**w.tags, "lanes": str(int(n) // 2)})
    return replace(net, ways=tuple(mine.get(w.id, w) for w in net.ways)) if mine else net


def close_splits(net: NetworkData, proj, keep: Sequence[int] = ()) -> tuple[NetworkData, Closing]:
    """`net` with its short splits closed (module notes), but for those with a way in `keep`."""
    net = _share_lanes(net, proj, frozenset(keep))
    pairs = _find(net.ways, proj, frozenset(keep))
    if not pairs:
        return net, Closing({}, frozenset(), {}, {}, ())
    touch: dict[int, set[int]] = defaultdict(set)  # node -> the neighbours it is joined to
    halves = frozenset(w.id for a, b in pairs for w in (*a.ways, *b.ways))
    for w in net.ways:
        if w.id not in halves:
            for u, v in zip(w.nodes[:-1], w.nodes[1:], strict=True):
                touch[u].add(v)
                touch[v].add(u)
    joined = lambda n, m: m in touch[n] or bool(touch[n] & touch[m])  # noqa: E731
    alias: dict[int, int] = {}
    at: dict[int, tuple[float, float]] = {}
    merged: dict[int, Way] = {}
    paths, splits = [], []
    for a, b in pairs:
        t = np.linspace(0.0, 1.0, 81)
        pa = shapely.get_coordinates(shapely.line_interpolate_point(a.line, t, normalized=True))
        # (across the street, not at the same share of the length: one half may be longer)
        near = shapely.line_locate_point(b.line, shapely.points(pa))
        pb = shapely.get_coordinates(shapely.line_interpolate_point(b.line, near))
        mid = _even(0.5 * (pa + pb))
        line = shapely.LineString(mid)
        total = line.length
        spots = [(shapely.line_locate_point(line, shapely.Point(p)), n, 0)
                 for n, p in zip(a.nodes, a.xy, strict=True)]  # fmt: skip
        ends = {a.nodes[0], a.nodes[-1]}
        for n, p in zip(b.nodes, b.xy, strict=True):
            if n in ends:
                continue
            d = shapely.line_locate_point(line, shapely.Point(p))
            twin = [(abs(d - e), m) for e, m, half in spots
                    if half == 0 and m not in ends and m not in alias.values()
                    and abs(d - e) < (LINK_M if joined(n, m) else SAME_M)]  # fmt: skip
            if twin:
                alias[n] = min(twin)[1]
            else:
                spots.append((d, n, 1))
        lo, hi = 0.01 * total, 0.99 * total
        spots = [((0.0 if n == a.nodes[0] else total if n == a.nodes[-1]
                   else float(np.clip(d, lo, hi))), n) for d, n, _ in spots]  # fmt: skip
        spots.sort()
        order = [n for _, n in spots]
        for d, n in spots:
            if n not in ends:
                q = line.interpolate(d)
                lon, lat = proj.to_lonlat(q.x, q.y)
                at[n] = (float(lon), float(lat))
        lon, lat = proj.to_lonlat(mid[:, 0], mid[:, 1])
        middle = np.stack([np.asarray(lon), np.asarray(lat)], axis=1)
        splits.append(ClosedSplit(middle, np.hypot(*(pa - pb).T)))
        paths.append(tuple(order))
        where = {int(n): tuple(map(float, ll)) for h in (a, b) for w in h.ways
                 for n, ll in zip(w.nodes, np.asarray(w.lonlat), strict=True)}  # fmt: skip
        where |= {n: at[n] for n in order if n in at}
        # A piece per stretch between two changes of tags, cut at the nearest node.
        cuts = [*a.cuts[1:-1], *(1.0 - c for c in b.cuts[1:-1])]
        pos = np.array([d for d, _ in spots]) / max(total, 1e-9)
        inner = {int(np.argmin(np.abs(pos - c))) for c in cuts}
        idx = [0, *sorted(k for k in inner if 0 < k < len(order) - 1), len(order) - 1]
        ids = [w.id for w in (*a.ways, *b.ways)]
        for j, (u, v) in enumerate(zip(idx[:-1], idx[1:], strict=True)):
            c = 0.5 * (pos[u] + pos[v])
            nodes = tuple(order[u : v + 1])
            ll = np.array([where[n] for n in nodes])
            merged[ids[j]] = Way(ids[j], nodes, ll, _tags(a.way_at(c), b.way_at(1.0 - c)))
    ways = [*merged.values()]
    for w in net.ways:
        if w.id in halves:
            continue
        if not any(n in alias or n in at for n in w.nodes):
            ways.append(w)
            continue
        nodes, pts = [], []
        for n, ll in zip(w.nodes, np.asarray(w.lonlat, float), strict=True):
            n = alias.get(n, n)
            if len(nodes) >= 2 and nodes[-2] == n and n in at:  # across the middle and back
                nodes.pop()
                pts.pop()
            elif not nodes or nodes[-1] != n:
                nodes.append(n)
                pts.append(at.get(n, tuple(ll)))
        if len(nodes) >= 2:
            ways.append(replace(w, nodes=tuple(nodes), lonlat=np.array(pts, float)))
    done = Closing(merged, halves, alias, at, tuple(paths), tuple(splits))
    out = replace(net, ways=tuple(sorted(ways, key=lambda w: w.id)),
                  nodes=done.moved(net.nodes), closing=done)  # fmt: skip
    return out, done


def close_route(route: Route, closing: Closing) -> Route:
    """`route` along the merged streets of `closing`."""
    if not closing.paths:
        return route
    on = {frozenset(p): p for p in closing.paths}
    of: dict[tuple[int, int], int] = {}  # neighbours along a merged street -> way
    for w in closing.ways.values():
        for u, v in zip(w.nodes[:-1], w.nodes[1:], strict=True):
            of[u, v] = of[v, u] = w.id
    name = lambda n: closing.alias.get(n, n)  # noqa: E731
    edges: list[RouteEdge] = []
    for e in route.edges:
        u, v = name(e.u), name(e.v)
        if u == v:
            continue
        if e.way not in closing.gone:
            if edges and (edges[-1].u, edges[-1].v) == (v, u) and v in closing.at:
                edges.pop()  # across the middle and back
            else:
                edges.append(RouteEdge(e.way, u, v, e.dir))
            continue
        path = next(p for k, p in on.items() if u in k and v in k)
        i, j = path.index(u), path.index(v)
        step = 1 if j > i else -1
        for k in range(i, j, step):
            x, y = path[k], path[k + step]
            edges.append(RouteEdge(of[x, y], x, y, step))
    nodes = {n: ll for n, ll in route.nodes.items() if n not in closing.alias}
    used = {n for e in edges for n in (e.u, e.v)}
    ends = {n: tuple(map(float, ll)) for w in closing.ways.values()
            for n, ll in zip(w.nodes, w.lonlat, strict=True)}  # fmt: skip
    nodes |= {n: closing.at.get(n, ends.get(n)) for n in used if n in closing.at or n in ends}
    here = {(e.way, frozenset((e.u, e.v))) for e in edges}
    stubs = set()
    for n, w, other in route.stubs:
        n, other = name(n), name(other)
        if w not in closing.gone and n != other:
            stubs.add((n, w, other))
    for (u, v), w in of.items():  # a merged street the route leaves or only crosses
        if u in used and (w, frozenset((u, v))) not in here:
            stubs.add((u, w, v))
    ways = {w: t for w, t in route.ways.items() if w not in closing.gone}
    ways |= {w: dict(closing.ways[w].tags) for w in {e.way for e in edges} & {*closing.ways}}
    out = replace(route, edges=tuple(edges), nodes=nodes, ways=ways, stubs=tuple(sorted(stubs)))
    return out
