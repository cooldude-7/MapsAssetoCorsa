"""Railways: the tracks on their ballast, level crossings, and bridges over the road.

A track's height follows the ground along it, smoothed; at a level crossing it meets the road's
own height, and the rails run across the unchanged road, curb, grass strip and sidewalk, flush
with each (laid on their finished meshes). A `bridge=yes` track runs
straight between the bridge's ends, on steel girders, `CLEAR_M` or more above the road. A track
under a road bridge just follows the ground there.

A level crossing gets what its tags say (`crossing:barrier`, `crossing:light`): the crossing
boards of Canadian crossings on both approaches, flashing lights and gate arms (raised), a stop
line, the equipment hut, and the sign ahead of it. Without tags: lights where the road is wide
enough to be a main road, else the boards alone.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.landmark_textures import TRACK_TILE_M, TRACK_TOP_M
from driftmaps.geometry.landmark_kit import UP, Kit, grid, v3
from driftmaps.geometry.primitives import MeshData

STEP_M = 5.0
GAUGE_M = 1.435
SMOOTH_M = 40.0  # the profile's smoothing
BALLAST_M = 0.35  # sleepers' top above the ground
RAIL_H, RAIL_W = 0.16, 0.075
KERB_M = 0.19  # sidewalk and boulevard above the road beside them
FLUSH_M = 0.02  # the rails' top above the pavement they cross
SINK_M = 4.0  # over the last metres before it they come down to that
CROSS_STEP_M = 0.25  # stations on a crossing: a curb is a step
CORNER_M = 9.0  # no tree this close to a crossing (beyond the tracks)
CLEAR_M = 4.6  # least room under a railway bridge
LEVEL_M = 1.2  # a track closer to the road's height than this crosses it at grade
MAIN_ROAD_M = 7.4  # an untagged crossing on a road this wide has lights
Heights = Callable[[np.ndarray], np.ndarray]


@dataclass
class Track:
    """One track: (N, 2) XZ stations, distance along, height of the sleepers' top; `road`: on
    the road's surface; `deck`: on a bridge."""

    xz: np.ndarray
    s: np.ndarray
    y: np.ndarray
    road: np.ndarray
    deck: np.ndarray


@dataclass
class Rails:
    tracks: list[Track] = field(default_factory=list)
    count: Counter = field(default_factory=Counter)
    area: shapely.Geometry = field(default_factory=shapely.Polygon)  # nothing grows here


def _smooth(y: np.ndarray, reach: int) -> np.ndarray:
    if len(y) < 3 or reach < 1:
        return y
    k = np.hanning(2 * reach + 3)[1:-1]
    pad = np.pad(y, reach, mode="reflect", reflect_type="odd") if len(y) > reach else None
    if pad is None:  # a short track: a straight line
        t = np.arange(len(y))
        return np.polyval(np.polyfit(t, y, 1), t)
    return np.convolve(pad, k / k.sum(), "valid")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """The [start, end) runs of True."""
    d = np.diff(np.concatenate([[0], np.asarray(mask, int), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist(),
                    strict=True))  # fmt: skip


def _unit(d: np.ndarray) -> np.ndarray:
    return d / max(float(np.hypot(*d)), 1e-9)


def _ground_across(xz: np.ndarray, ground: Heights) -> tuple[np.ndarray, np.ndarray]:
    """The mean ground across the track at each station, and the highest up to half way to the
    next stations."""
    d = np.gradient(xz, axis=0)
    d = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    g = np.stack([np.stack([ground(xz + n * o + d * a) for o in (-1.7, 0.0, 1.7)], 1)
                  for a in (0.0, -STEP_M / 2, STEP_M / 2)])  # fmt: skip
    return np.nanmean(g[0], axis=1), np.nanmax(g, axis=(0, 2))


def _highest_across(xz: np.ndarray, ground: Heights) -> np.ndarray:
    d = np.gradient(xz, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    return np.max([np.nan_to_num(ground(xz + n * o), nan=-1e9) for o in (-1.2, 0.0, 1.2)], axis=0)


def _on_top(xz: np.ndarray, y: np.ndarray, cover: Heights) -> np.ndarray:
    """The highest pavement within reach of each point (the next points are `CROSS_STEP_M` away,
    and a curb may rise between two of them), `y` where there is none."""
    turn = np.arange(8) * math.pi / 4
    ring = np.vstack([[0.0, 0.0], 1.05 * CROSS_STEP_M * np.stack([np.cos(turn), np.sin(turn)], 1)])
    h = np.asarray(cover((xz[:, None] + ring[None]).reshape(-1, 2)), float).reshape(-1, len(ring))
    top = np.where(np.isfinite(h), h, -np.inf).max(axis=1)
    return np.where(np.isfinite(top), top, y)


def join_ways(ways: Sequence[tuple[np.ndarray, bool, tuple[int, ...]]]) -> list[tuple]:
    """Ways that share an end node become one line: [(xz, bridge flag per segment)]. At a switch
    the straightest pair joins."""
    lines = [(np.asarray(p, float), np.full(len(p) - 1, b), ids) for p, b, ids in ways]
    ends: dict[int, list[tuple[int, int]]] = {}
    for k, (_, _, ids) in enumerate(lines):
        if ids and ids[0] != ids[-1]:
            ends.setdefault(ids[0], []).append((k, 0))
            ends.setdefault(ids[-1], []).append((k, 1))
    link: dict[tuple[int, int], tuple[int, int]] = {}
    for ways_here in ends.values():
        pairs = []
        for a in range(len(ways_here)):
            for b in range(a):
                da, db = (_unit(p[1] - p[0]) if e == 0 else _unit(p[-2] - p[-1])
                          for p, e in ((lines[k][0], e) for k, e in (ways_here[a], ways_here[b])))
                pairs.append((float(da @ db), ways_here[a], ways_here[b]))
        for cos, a, b in sorted(pairs):
            if cos < -0.9 and a not in link and b not in link:
                link[a], link[b] = b, a
    out, used = [], set()
    starts = [(k, e) for k in range(len(lines)) for e in (0, 1) if (k, e) not in link]
    for k, e in starts + [(k, 0) for k in range(len(lines))]:
        if k in used:
            continue
        pts, flags = [], []
        at: tuple[int, int] | None = (k, e)
        while at is not None and at[0] not in used:
            k, e = at
            used.add(k)
            p, f, _ = lines[k]
            if e:
                p, f = p[::-1], f[::-1]
            pts.append(p if not pts else p[1:])
            flags.append(f)
            at = link.get((k, 1 - e))
        out.append((np.concatenate(pts), np.concatenate(flags)))
    return out


def lay_track(xz: np.ndarray, bridge: np.ndarray, ground: Heights, road_y: Heights,
              hard: shapely.Geometry, nodes: cKDTree | None, paved=None,
              cover: Heights | None = None) -> Track:  # fmt: skip
    """The stations and heights of one track. `bridge` flags its segments, `hard` is the paved
    ground (road and sidewalk), `nodes` the mapped level crossings, `paved` the road alone,
    `cover` the height of the finished pavement (NaN beside it)."""
    line = shapely.LineString(xz)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
    n = max(2, int(round(line.length / STEP_M)) + 1)
    at = list(np.linspace(0.0, line.length, n))
    cross = line.intersection(hard)
    bounds = []
    for part in shapely.get_parts(cross):
        if part.geom_type == "LineString" and part.length > 0.5:
            a, b = sorted(line.project(shapely.Point(c)) for c in (part.coords[0], part.coords[-1]))
            bounds.append((a, b))
            at += [max(a - 0.05, 0), a + 0.05, 0.5 * (a + b), b - 0.05, min(b + 0.05, line.length)]
            at += [max(a - 2.1, 0), min(b + 2.1, line.length)]
            if cover is not None:
                at += list(np.arange(max(a - 4.0, 0), min(b + 4.0, line.length), CROSS_STEP_M))
    s = np.unique(np.round(at, 3))
    s = s[np.concatenate([[True], np.diff(s) > 0.04])]
    p = np.stack([np.interp(s, cum, xz[:, k]) for k in (0, 1)], 1)
    deck = bridge[np.clip(np.searchsorted(cum, s, "right") - 1, 0, len(bridge) - 1)]
    mean, top = _ground_across(p, ground)
    ok = np.isfinite(mean) & ~deck
    if not ok.any():
        return Track(p, s, np.full(len(s), np.nan), deck & False, deck)
    even = np.linspace(s[0], s[-1], n)  # smoothed on even steps
    base = np.interp(even, s[ok], mean[ok])
    y = np.interp(s, even, _smooth(base, int(SMOOTH_M / STEP_M))) + BALLAST_M
    road = np.zeros(len(s), bool)
    for a, b in bounds:
        inside = (s >= a) & (s <= b)
        if not inside.any() or deck[inside].any():
            continue
        h = road_y(p[inside])
        mid = p[inside][len(h) // 2]
        near = nodes is not None and nodes.query(mid)[0] < 15.0
        if near or abs(float(np.nanmedian(h - y[inside]))) < LEVEL_M:
            road |= inside
    for i, j in _runs(~road):  # the strip of grass between curb and sidewalk
        if i > 0 and j < len(s) and s[j] - s[i - 1] < 4.0 and not deck[i:j].any():
            road[i:j] = True
    if cover is not None:  # the panels reach a hand's width past the pavement's edge
        gap = np.diff(s) < 1.1 * CROSS_STEP_M
        lip = np.zeros(len(s), bool)
        lip[1:] |= road[:-1] & gap
        lip[:-1] |= road[1:] & gap
        road |= lip & ok
    y = np.where(ok & ~road, np.maximum(y, top + 0.06), y)
    if road.any():  # it comes down (or up) to the road over the last metres
        h = road_y(p[road])
        if paved is not None:  # sidewalk and grass lie a curb higher
            on = shapely.contains_xy(paved, p[road][:, 0], p[road][:, 1])
            if on.any():
                j = cKDTree(s[road][on][:, None]).query(s[road][:, None])
                h = np.where(~on & (j[0] < 12.0), h[on][j[1]] + KERB_M, h)
        k = cKDTree(s[road][:, None]).query(s[:, None])
        w = np.clip(k[0] / 30.0, 0.0, 1.0)
        w = w * w * (3 - 2 * w)
        y = np.where(road, 0.0, w * y + (1 - w) * h[k[1]])
        y = np.where(ok & ~road & (k[0] > 2.0), np.maximum(y, top + 0.06), y)
        y[road] = h
        if cover is not None:
            y[road] = _on_top(p[road], h, cover)
        close = ok & ~road & (k[0] <= 2.0)  # the bank beside it does not cover the sleepers
        y[close] = np.maximum(y[close], _highest_across(p, ground)[close] + 0.02)
    for i, j in _runs(deck):
        a, b = max(i - 1, 0), min(j, len(s) - 1)
        y[i:j] = np.interp(s[i:j], [s[a], s[b]], [y[a], y[b]])
        under = shapely.contains_xy(hard, p[i:j, 0], p[i:j, 1])
        if under.any():
            lack = float(np.nanmax(road_y(p[i:j][under]) + CLEAR_M + 1.2 - y[i:j][under]))
            if lack > 0:
                far = np.maximum(np.maximum(s[a] - s, s - s[b]), 0.0)
                y += lack * np.clip(1.0 - far / 90.0, 0.0, 1.0) * ~road
    return Track(p, s, y, road, deck)


def _strip(p: np.ndarray, n: np.ndarray, y: np.ndarray, o0: float, o1: float, y0, y1,
           uv: np.ndarray | None = None) -> MeshData:  # fmt: skip
    """A band along the track from offset `o0` (height y + y0) to `o1` (y + y1), its front up
    or outwards for o0 > o1 (`n` points right of the way along)."""
    rows = np.stack([np.stack([p[:, 0] + n[:, 0] * o, y + h, p[:, 1] + n[:, 1] * o], 1)
                     for o, h in ((o0, y0), (o1, y1))], 1)  # fmt: skip
    return grid(rows, np.zeros((len(p), 2, 2)) if uv is None else uv)


def _draw(kit: Kit, t: Track, ground: Heights, cover: Heights | None = None) -> None:
    d = np.gradient(t.xz, axis=0)
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    good = np.isfinite(t.y)
    half = TRACK_TOP_M / 2
    rail_h = np.full(len(t.s), RAIL_H)
    if t.road.any():
        near = cKDTree(t.s[t.road][:, None]).query(t.s[:, None])[0] / SINK_M
        rail_h = FLUSH_M + (RAIL_H - FLUSH_M) * np.clip(near, 0.0, 1.0)
    c = GAUGE_M / 2 + RAIL_W / 2
    # The offsets of the crossing's panel: its edges, the rails' edges and the middle.
    lanes = np.array([-1.45, -c - RAIL_W / 2, -c + RAIL_W / 2, 0.0, c - RAIL_W / 2, c + RAIL_W / 2,
                      1.45])  # fmt: skip
    pieces = [(i, j, r) for mask, r in ((t.road & good, True), (~t.road & good, False))
              for i, j in _runs(mask)]  # fmt: skip
    for i, j, on_road in pieces:
        if not on_road:  # up to the road's edge
            i -= i > 0 and good[i - 1]
            j += j < len(t.s) and good[j]
        for a in range(i, j - 1, 40):
            q = slice(a, min(a + 41, j))
            p, m, y, s = t.xz[q], n[q], t.y[q], t.s[q]
            if len(p) < 2:
                continue
            kit.at = tuple(p[len(p) // 2])
            kit.lod = 900.0
            if not on_road:
                v = s / TRACK_TILE_M
                uv = np.stack([np.stack([np.zeros_like(v), v], 1),
                               np.stack([np.ones_like(v), v], 1)], 1)  # fmt: skip
                kit.put(_strip(p, m, y, -half, half, 0.0, 0.0, uv), "track")
                deck = t.deck[q]
                for side in (-1.0, 1.0):  # the ballast's slopes
                    g = np.minimum(ground(p + m * side * (half + 1.0)), y - 0.3) - 0.25
                    low = np.where(deck, y - 0.5, g) - y
                    foot = np.where(deck, half + 0.05, half + np.maximum(1.0, -1.2 * low)) * side
                    rows = np.stack([v3s(p + m * side * half, y),
                                     v3s(p + m * foot[:, None], y + low)], 1)  # fmt: skip
                    rows = rows if side > 0 else rows[:, ::-1]
                    edge = np.array([0.0, 0.1]) if side > 0 else np.array([0.1, 0.0])
                    uv = np.stack(np.broadcast_arrays(edge[None], v[:, None]), 2)  # bare ballast
                    kit.put(grid(rows, uv), "track")
            else:  # rubber panels between and beside the rails
                at = p[:, None] + m[:, None] * lanes[None, :, None]
                lie = np.repeat(y[:, None], len(lanes), axis=1)
                if cover is not None:
                    lie = _on_top(at.reshape(-1, 2), lie.ravel(), cover).reshape(lie.shape)
                rows = np.stack([at[..., 0], lie + 0.012, at[..., 1]], 2)
                kit.flat(grid(rows, np.zeros((*lie.shape, 2))), "rubber")
                kit.lod = 350.0
                rows[..., 1] = lie + FLUSH_M
                for k in (1, 4):
                    kit.flat(grid(rows[:, k : k + 2], np.zeros((len(p), 2, 2))), "rail")
                continue
            kit.lod = 350.0
            h = rail_h[q]
            for side in (-1.0, 1.0):
                c = side * (GAUGE_M / 2 + RAIL_W / 2)
                kit.flat(_strip(p, m, y, c - RAIL_W / 2, c + RAIL_W / 2, h, h), "rail")
                kit.flat(_strip(p, m, y, c - RAIL_W / 2, c - RAIL_W / 2, 0.0, h), "rust")
                kit.flat(_strip(p, m, y, c + RAIL_W / 2, c + RAIL_W / 2, h, 0.0), "rust")


def v3s(xz: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.stack([xz[:, 0], y, xz[:, 1]], 1)


def _bridge(kit: Kit, t: Track, i: int, j: int, ground: Heights, hard) -> None:
    """Girders, floor, abutments and piers under the stations [i, j)."""
    a, b = max(i - 1, 0), min(j, len(t.s) - 1)
    kit.lod = 1200.0
    for k in range(a, b):
        p, q = t.xz[k], t.xz[k + 1]
        f = _unit(q - p)
        side = np.array([-f[1], f[0]])
        kit.at = tuple(p)
        if np.hypot(*(q - p)) < 0.2:
            continue
        for e in (-1.0, 1.0):
            u, w = p + side * 2.1 * e, q + side * 2.1 * e
            _beam(kit, v3(u, t.y[k] - 0.15), v3(w, t.y[k + 1] - 0.15), 0.3, 1.9, "steel")
        _beam(kit, v3(p, t.y[k] - 0.55), v3(q, t.y[k + 1] - 0.55), 4.0, 0.35, "concrete_dark")
    last = -1e9
    for k in range(a, b + 1):
        end = k in (a, b)
        p = t.xz[k]
        if not end and (t.s[k] - last < 18.0 or t.s[b] - t.s[k] < 12.0):
            continue
        if not end and hard.distance(shapely.Point(p)) < 1.2:
            continue
        last = t.s[k]
        f = _unit(t.xz[min(k + 1, b)] - t.xz[max(k - 1, a)])
        foot, top = float(ground(p[None])[0]) - 1.5, float(t.y[k]) - 0.72
        if not np.isfinite(foot) or top - foot < 0.5:
            continue
        size = (5.0 if end else 4.2, top - foot, 1.2)
        kit.at = tuple(p)
        if hard.distance(shapely.Point(p)) < 0.8:
            continue  # the mapped end lies on the road
        kit.block(v3(p, (top + foot) / 2), size, f, "concrete")
        kit.hidden(v3(p, (top + foot) / 2), size, f)


def _beam(kit: Kit, a: np.ndarray, b: np.ndarray, w: float, h: float, colour: str) -> None:
    d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    side = np.cross(d, UP)
    side = side / np.linalg.norm(side) * w / 2
    up = UP * h / 2
    ring = [side - up, side + up, -side + up, -side - up, side - up]
    for c0, c1 in zip(ring[:-1], ring[1:], strict=True):
        rows = np.array([[a + c1, a + c0], [b + c1, b + c0]])
        kit.flat(grid(rows, np.zeros((2, 2, 2))), colour)


@dataclass
class Crossing:
    """One place where a road crosses tracks: its middle, the road's direction there, the road's
    width right and left of the middle, and half the tracks' extent along the road."""

    xz: np.ndarray
    along: np.ndarray
    right: float
    left: float
    reach: float
    tags: dict[str, str]


def find_crossings(nodes: Sequence[tuple[np.ndarray, dict]], tracks: Sequence[Track],
                   paved: shapely.Geometry, centres: np.ndarray) -> list[Crossing]:  # fmt: skip
    """The mapped level crossings of paved roads; those of neighbouring tracks count as one."""
    if not nodes or not len(centres):
        return []
    tree = cKDTree(centres)
    at = np.array([p for p, _ in nodes])
    out, used = [], np.zeros(len(at), bool)
    lines = [shapely.LineString(t.xz) for t in tracks if len(t.xz) > 1]
    for k in range(len(at)):
        if used[k]:
            continue
        near = np.array(tree.query_ball_point(at[k], 14.0), int)
        if len(near) < 3 or paved.distance(shapely.Point(at[k])) > 1.0:
            continue
        q = centres[near] - centres[near].mean(axis=0)
        f = np.linalg.svd(q, full_matrices=False)[2][0]
        rel = at - at[k]
        group = ~used & (np.abs(rel @ f) < 25.0) & (np.abs(rel @ (-f[1], f[0])) < 12.0)
        used |= group
        a = rel[group] @ f
        mid = at[k] + f * (a.min() + a.max()) / 2
        side = np.array([-f[1], f[0]])  # right of the way along f
        spans = []
        for e in (1.0, -1.0):
            ray = shapely.LineString([mid, mid + side * e * 30.0]).intersection(paved)
            part = [g for g in shapely.get_parts(ray) if g.distance(shapely.Point(mid)) < 0.5]
            spans.append(part[0].length if part else 0.0)
        if min(spans) < 1.0:
            continue
        near_lines = [ln for ln in lines if ln.distance(shapely.Point(mid)) < 30.0]
        sin = 1.0
        if near_lines:
            ln = min(near_lines, key=lambda g: g.distance(shapely.Point(mid)))
            s = ln.project(shapely.Point(mid))
            c0, c1 = (np.array(ln.interpolate(v).coords[0]) for v in (max(s - 5, 0), s + 5))
            u = _unit(c1 - c0)
            sin = max(abs(float(u[0] * f[1] - u[1] * f[0])), 0.35)
        tags = {}
        for i in np.flatnonzero(group):
            tags |= nodes[i][1]
        out.append(Crossing(mid, f, spans[0], spans[1], (a.max() - a.min()) / 2 + 1.5 / sin, tags))
    return out


def _devices(tags: dict[str, str], width: float) -> tuple[bool, bool]:
    """(flashing lights, gates) of a crossing."""
    bar, light = tags.get("crossing:barrier"), tags.get("crossing:light")
    gates = bar in ("yes", "full", "half", "double_half", "entrance", "exit")
    if light is None and bar is None and tags.get("crossing:activation") != "automatic":
        return width >= MAIN_ROAD_M, False
    return gates or light == "yes" or tags.get("crossing:activation") == "automatic", gates


def _mast(kit: Kit, xz: np.ndarray, y: float, f: np.ndarray, inward: np.ndarray, lights: bool,
          gate: float) -> None:  # fmt: skip
    """One crossing mast. `f`: the way the traffic it faces drives; `inward`: across the road."""
    F, R = v3(f, 0.0), v3([-f[1], f[0]], 0.0)
    kit.at, kit.lod = tuple(xz), 500.0
    kit.tube(v3(xz, y - 0.3), v3(xz, y + 4.0), 0.06, 0.06, "galv", 6)
    c = v3(xz, y + 3.55) - F * 0.09
    for e in (1.0, -1.0):
        kit.panel(c, R + UP * e, UP - R * e, 1.2, 0.2, "board")
    if lights:
        kit.block(v3(xz, y + 2.55) - F * 0.05, (1.5, 0.07, 0.07), f, "galv")
        for e in (-1.0, 1.0):
            for w in (-1.0, 1.0):  # towards the traffic, and back over the tracks
                q = v3(xz, y + 2.55) + R * e * 0.62 + F * w * 0.12
                kit.tube(q, q + F * w * 0.05, 0.3, 0.3, "black", 12)
                kit.tube(q + F * w * 0.05, q + F * w * 0.09, 0.15, 0.15, "lamp", 10)
                kit.tube(q + F * w * 0.05 + UP * 0.17, q + F * w * 0.32 + UP * 0.13, 0.05, 0.03,
                         "black", 4)  # fmt: skip
        kit.block(v3(xz, y + 0.45), (0.5, 0.9, 0.5), f, "galv")
    if gate > 0:  # raised, leaning a little over the road
        g = v3(xz, y + 1.05) + F * 0.35
        kit.block(g - UP * 0.1, (0.45, 0.7, 0.35), f, "galv")
        lean = UP * math.cos(0.1) + v3(inward, 0.0) * math.sin(0.1)
        kit.panel(g + lean * gate / 2, lean, F, gate, 0.12, "gate")
        kit.panel(g + lean * gate / 2, lean, np.cross(lean, F), gate, 0.12, "gate")
        kit.block(g - lean * 0.6, (0.3, 0.9, 0.25), f, "dark")
        for t in (0.35, 0.65, 0.97):
            q = g + lean * gate * t
            kit.block(q, (0.12, 0.12, 0.18), f, "lamp")
    kit.hidden(v3(xz, y + 1.2), (0.5, 2.8, 0.5), f)


def _outside(p: np.ndarray, step: np.ndarray, keep_off, most: float = 6.0) -> np.ndarray | None:
    """`p` moved along `step` until it is clear of `keep_off`."""
    for k in np.arange(0.0, most, 0.25):
        if not shapely.contains_xy(keep_off, *(p + step * k)):
            return p + step * k
    return None


def dress_crossing(kit: Kit, x: Crossing, tracks: Sequence[Track], hard, paved, ground: Heights,
                   road_y: Heights, count: Counter) -> None:  # fmt: skip
    """Masts, stop lines, the hut and the signs ahead of one level crossing."""
    lights, gates = _devices(x.tags, x.right + x.left)
    rails = shapely.union_all([shapely.LineString(t.xz) for t in tracks if len(t.xz) > 1])
    keep = hard.buffer(0.45)
    keep_hut = shapely.union(hard.buffer(2.0), rails.buffer(3.6))
    hut = lights
    placed = False
    for e in (1.0, -1.0):
        f = x.along * e  # this approach drives along f; its right side:
        r = np.array([-f[1], f[0]])
        edge = x.right if e > 0 else x.left
        p = None
        for back in np.arange(x.reach + 2.6, x.reach + 14.0, 0.5):
            q = _outside(x.xz - f * back + r * (edge + 0.6), r, keep)
            if q is not None and rails.distance(shapely.Point(q)) >= 3.6:
                p = q
                break
        if p is None:
            continue
        placed = True
        arm = min(max(edge - 0.3 + 0.6, 3.0), 9.0) if gates else 0.0
        _mast(kit, p, float(ground(p[None])[0]), f, -r, lights, arm)
        count["crossing_mast"] += 1
        # The stop line: across this approach's half of the road, a little before the mast.
        a = x.xz - f * (back + 1.0)
        across = np.linspace(0.12, max(edge - 0.35, 0.5), 5)
        rows = []
        for w in (0.0, 0.6):
            q = a - f * w + r * across[:, None]
            rows.append(v3s(q, road_y(q) + 0.012))
        if shapely.contains_xy(paved, *(a + r * across[:, None]).T).all():
            kit.lod = 200.0
            m = grid(np.array(rows), np.zeros((2, 5, 2)))
            if m.normals[0, 1] < 0:
                m = grid(np.array(rows[::-1]), np.zeros((2, 5, 2)))
            kit.flat(m, "white")
        for ahead in np.arange(70.0, 150.0, 10.0):  # the sign ahead, where the road is straight
            c = x.xz - f * ahead
            if not shapely.contains_xy(paved, *c):
                break
            q = _outside(c + r * edge * 0.8, r, hard.buffer(0.7), 9.0)
            if q is None:
                continue
            y = float(ground(q[None])[0])
            kit.at, kit.lod = tuple(q), 300.0
            kit.tube(v3(q, y - 0.3), v3(q, y + 2.6), 0.035, 0.035, "galv", 5)
            R = v3(r, 0.0)
            kit.panel(v3(q, y + 2.3) - v3(f, 0) * 0.05, R + UP, UP - R, 0.75, 0.75, "ahead", False)
            kit.block(v3(q, y + 2.3), (0.3, 0.3, 0.02), f, "galv")
            kit.hidden(v3(q, y + 1.0), (0.25, 2.2, 0.25), f)
            count["crossing_ahead"] += 1
            break
        if hut:
            q = _outside(x.xz - f * (x.reach + 6.0) + r * (edge + 5.0), r, keep_hut, 10.0)
            if q is not None:
                y = float(ground(q[None])[0])
                kit.at, kit.lod = tuple(q), 500.0
                kit.block(v3(q, y + 1.15), (2.0, 2.5, 2.6), f, "galv")
                kit.block(v3(q, y + 2.45), (2.2, 0.12, 2.8), f, "steel")
                kit.hidden(v3(q, y + 1.2), (2.0, 2.6, 2.6), f)
                hut = False
    count["level_crossing"] += placed


def build_railways(
    kit: Kit, ways: Sequence[tuple[np.ndarray, bool, tuple[int, ...]]],
    nodes: Sequence[tuple[np.ndarray, dict]], *, ground: Heights, road_y: Heights,
    paved: shapely.Geometry, walks: shapely.Geometry, centres: np.ndarray, reach_m: float = 300.0,
    cover: Heights | None = None,
) -> Rails:  # fmt: skip
    """Tracks (XZ line, on a bridge?, node ids) and level crossings (XZ, tags) within `reach_m`
    of the road's centre points `centres`; `cover`: the finished pavement's height."""
    out = Rails()
    tree = cKDTree(centres)
    hard = shapely.union(paved, walks)
    shapely.prepare(hard)
    shapely.prepare(paved)
    at = np.array([p for p, _ in nodes]).reshape(-1, 2)
    node_tree = cKDTree(at) if len(at) else None
    for xz, bridge in join_ways(ways):
        line = shapely.segmentize(shapely.LineString(xz), 20.0)
        p = np.asarray(line.coords)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        flag = bridge[np.clip(np.searchsorted(cum, s[:-1] + 0.01, "right") - 1, 0,
                              len(bridge) - 1)]  # fmt: skip
        for i, j in _runs(tree.query(p)[0] <= reach_m):
            if j - i < 2:
                continue
            t = lay_track(p[i:j], flag[i : j - 1], ground, road_y, hard, node_tree,
                          paved, cover)
            if not np.isfinite(t.y).any():
                continue
            out.tracks.append(t)
            _draw(kit, t, ground, cover)
            for a, b in _runs(t.deck):
                _bridge(kit, t, a, b, ground, hard)
                out.count["rail_bridge"] += 1
            out.count["track_m"] += int(t.s[-1])
    if out.tracks:
        out.area = shapely.union_all([shapely.LineString(t.xz).buffer(3.6) for t in out.tracks])
        for x in find_crossings(nodes, out.tracks, paved, centres):
            dress_crossing(kit, x, out.tracks, hard, paved, ground, road_y, out.count)
            # Railways keep the corners of a crossing open: masts and lights are seen.
            out.area = out.area.union(shapely.Point(x.xz).buffer(x.reach + CORNER_M))
    return out
