"""Hooks that let `geometry.network.build_network` build every street of a free roam area
(docs/FREE_ROAM.md). `NetworkOptions.area` holds an `AreaNetwork`; without it nothing here
runs.

- `inside`: which stations of a street are built: those in the area's box, not those near
  the route;
- `profiles`: the height profiles of all streets, solved together, so a street stays smooth
  through its junctions and meets the streets it crosses exactly;
- `height_field`: the surface height at any point (`AreaHeight`): at a junction the bigger
  street keeps its own surface and the smaller one blends into it;
- `side_lines`: painted lines with the lanes each part of a street has (turn bays).
"""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from driftmaps.geo.area import StreetEnd, link_pieces, pair_ends, street_rank
from driftmaps.geometry import network as netmod
from driftmaps.geometry.clip import clip_box
from driftmaps.geometry.network import CentreLine, HeightField, PlaneZone, SideRoad, is_oneway
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.street_items import highway_rank

__all__ = ["AreaHeight", "AreaNetwork", "StreetLine", "solve_heights", "street_strokes"]

DEAD_END_OUTSIDE_M = 60.0  # a cul-de-sac reaching this far past the edge is built whole
SMOOTH_WAVE_M = 45.0  # bumps in the ground much shorter than this are smoothed away
BLEND_M = 5.0  # a smaller street blends into a bigger one over this (as into the route)
EXTEND_M = 12.0  # a street's end carries on at its slope this far (turning circles)
JOINED_M = 2.0  # ... and this far where other streets join it
CONTROL_REACH_M = 40.0
SHORT_LANE_M = 400.0
LOCAL_STREETS = ("residential", "unclassified", "living_street")
REACH_M = 40.0
CELL_M = 32.0
MIN_PAINT_SPAN_M = 8.0


# --------------------------------------------------------------------------------------------
# Strokes of the built pieces
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Piece:
    """What `street_strokes` needs of a built street piece."""

    xz: np.ndarray
    start_node: int
    end_node: int
    start_kind: str
    end_kind: str
    name: str
    highway: str
    oneway: int


def street_strokes(pieces: Sequence[Piece]) -> list[list[tuple[int, bool]]]:
    """The pieces joined straight on through their junctions, most important stroke first."""
    at: dict[int, list[StreetEnd]] = defaultdict(list)
    for k, p in enumerate(pieces):
        for node, kind, end, xz, flow in (
            (p.start_node, p.start_kind, "start", p.xz, p.oneway),
            (p.end_node, p.end_kind, "end", p.xz[::-1], -p.oneway),
        ):
            if node == -1 or kind in ("ring", "cut") or len(xz) < 2:
                continue
            d = np.linalg.norm(xz - xz[0], axis=1)
            far = np.flatnonzero(d >= 15.0)
            v = xz[int(far[0]) if len(far) else -1] - xz[0]
            v = v / max(float(np.linalg.norm(v)), 1e-9)
            at[node].append(StreetEnd((k, end), v, p.name, p.highway, flow))
    pairs = [p for node in sorted(at) for p in pair_ends(at[node])]
    runs = link_pieces(len(pieces), pairs)

    def weight(run: list[tuple[int, bool]]) -> tuple[float, float]:
        length = [float(np.linalg.norm(np.diff(pieces[k].xz, axis=0), axis=1).sum())
                  for k, _ in run]  # fmt: skip
        rank = [street_rank(pieces[k].highway) for k, _ in run]
        return -float(np.average(rank, weights=np.maximum(length, 0.1))), -sum(length)

    return sorted(runs, key=weight)


class StreetLine:
    """One stroke for height queries: its line runs on past both ends at the end slope, only a
    little (`JOINED_M`) at an end that is `joined` to other streets, whose ground that is."""

    def __init__(self, xz: np.ndarray, y: np.ndarray, hw: np.ndarray,
                 joined: tuple[bool, bool] = (False, False)):  # fmt: skip
        keep = np.concatenate([[True], np.linalg.norm(np.diff(xz, axis=0), axis=1) > 1e-6])
        xz, y, hw = xz[keep], y[keep], hw[keep]
        self.core = len(xz)
        if len(xz) >= 2:
            k = min(3, len(xz) - 1)
            before = self._beyond(xz[0], xz[k], y[0], y[k], joined[0])
            after = self._beyond(xz[-1], xz[-1 - k], y[-1], y[-1 - k], joined[1])
            xz = np.vstack([before[0], xz, after[0]])
            y = np.concatenate([[before[1]], y, [after[1]]])
            hw = np.concatenate([hw[:1], hw, hw[-1:]])
        self.xz, self.y, self.hw = xz, y, hw
        # Queries run on a dense copy, so the nearest station is next to the nearest segment.
        self.line = CentreLine(*_dense(xz, y, hw))

    @staticmethod
    def _beyond(p0, p1, y0, y1, joined) -> tuple[np.ndarray, float]:
        v = p0 - p1
        run = max(float(np.linalg.norm(v)), 1e-6)
        slope = float(np.clip((y0 - y1) / run, -0.15, 0.15))
        far = JOINED_M if joined else EXTEND_M
        return p0 + v / run * far, float(y0 + slope * far)


def _dense(xz: np.ndarray, y: np.ndarray, hw: np.ndarray, step: float = 1.5):
    if len(xz) < 2:
        return xz, y, hw
    seg = np.linalg.norm(np.diff(xz, axis=0), axis=1)
    if seg.max() <= step * 1.5:
        return xz, y, hw
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = np.maximum(1, np.ceil(seg / step)).astype(int)
    t = np.concatenate([np.linspace(s[i], s[i + 1], n[i], endpoint=False) for i in range(len(n))])
    t = np.append(t, s[-1])
    return (np.stack([np.interp(t, s, xz[:, 0]), np.interp(t, s, xz[:, 1])], axis=1),
            np.interp(t, s, y), np.interp(t, s, hw))  # fmt: skip


# --------------------------------------------------------------------------------------------
# The height field
# --------------------------------------------------------------------------------------------


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


LEVEL_M = 16.0
JUMP_M = 0.03  # a jump: more than this beyond a slope of JUMP_SLOPE
JUMP_SLOPE = 0.2
EASE_M = 2.0
_DISC = np.array(
    [(0.0, 0.0)]
    + [(r * math.cos(a), r * math.sin(a)) for r, n in ((0.35, 6), (0.65, 10), (0.95, 14))
       for a in np.arange(n) * 2.0 * math.pi / n]
)  # fmt: skip


class AreaHeight(HeightField):
    """Surface height at XZ points from streets in order of importance: a weighted mean of
    everything near, then each street laid over it (smallest first) exactly inside its own
    asphalt and fading out over `BLEND_M`; roundabout planes and the route come last."""

    def __init__(
        self,
        route: Sequence[CentreLine],
        streets: Sequence[StreetLine],
        planes: Sequence[PlaneZone],
    ):
        super().__init__(route, [], planes, BLEND_M)
        self.streets = list(streets)  # most important first
        # The route ends at the area's edge: its line carries on like the streets'.
        self.route_lines = [StreetLine(r.xz, r.y, r.hw) for r in self.route]
        self.lines = [s.line for s in self.route_lines] + [s.line for s in self.streets]
        self.n_route = len(self.route_lines)
        cells: dict[tuple[int, int], set[int]] = defaultdict(set)
        for k, ln in enumerate(self.lines):
            r = math.ceil((REACH_M + float(ln.hw.max(initial=0.0))) / CELL_M)
            for cx, cz in np.unique(np.floor(ln.xz / CELL_M).astype(int), axis=0).tolist():
                for dx in range(-r, r + 1):
                    for dz in range(-r, r + 1):
                        cells[(cx + dx, cz + dz)].add(k)
        self.cells = {c: np.array(sorted(v)) for c, v in cells.items()}
        allp = np.concatenate([ln.xz for ln in self.lines]) if self.lines else np.zeros((0, 2))
        self._all_y = np.concatenate([ln.y for ln in self.lines]) if self.lines else np.zeros(0)
        self._all = cKDTree(allp) if len(allp) else None
        self._jumps: cKDTree | None = None
        jumps = self._find_jumps()
        if len(jumps):
            self._jumps = cKDTree(jumps)

    def _find_jumps(self) -> np.ndarray:
        """Points on the streets where the height jumps: a line's nearest point changes from one
        stretch of it to another there (inside a tight bend, between two joined ends)."""
        out = []
        for ln in (s.line for s in self.streets):
            if len(ln.xz) < 2:
                continue
            t = np.gradient(ln.xz, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            side = np.stack([t[:, 1], -t[:, 0]], axis=1)
            across = np.arange(-1.0, 1.01, 0.1)
            q = ln.xz[:, None] + side[:, None] * (across[:, None] * (ln.hw[:, None, None] + 2.0))
            h = self._raw(q.reshape(-1, 2)).reshape(q.shape[:2])
            for axis in (0, 1):
                step = np.linalg.norm(np.diff(q, axis=axis), axis=2)
                bad = np.abs(np.diff(h, axis=axis)) > JUMP_M + JUMP_SLOPE * step
                i, j = np.nonzero(bad)
                out.append(q[i, j])
                out.append(q[i + (axis == 0), j + (axis == 1)])
        return np.concatenate(out) if out else np.zeros((0, 2))

    def _near(self, p: np.ndarray) -> dict[int, np.ndarray]:
        """Line index -> the points it may matter for."""
        key = np.floor(p / CELL_M).astype(int)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        got: dict[int, list[np.ndarray]] = defaultdict(list)
        for i, c in enumerate(uniq.tolist()):
            for k in self.cells.get((c[0], c[1]), ()):
                got[int(k)].append(order[bounds[i] : bounds[i + 1]])
        return {k: np.concatenate(v) for k, v in got.items()}

    def __call__(self, xz: np.ndarray) -> np.ndarray:
        p = np.asarray(xz, np.float64).reshape(-1, 2)
        out = self._raw(p)
        if self._jumps is None or not len(p):
            return out
        d, _ = self._jumps.query(p, distance_upper_bound=2.0 * EASE_M)
        near = np.flatnonzero(np.isfinite(d))
        if not len(near):
            return out
        # A jump becomes a ramp: the mean over a disc, fading in around it, but never on the
        # route or a roundabout, whose own meshes are already there.
        ease = 1.0 - _smoothstep((d[near] - EASE_M) / EASE_M)
        for ln in self.lines[: self.n_route]:
            ease *= _smoothstep(ln.project(p[near], REACH_M)[0] / EASE_M)
        for z in self.planes:
            ease *= _smoothstep(z.distance(p[near]) / EASE_M)
        mean = self._raw((p[near][:, None] + EASE_M * _DISC).reshape(-1, 2))
        out[near] += ease * (mean.reshape(len(near), -1).mean(axis=1) - out[near])
        return out

    def _raw(self, p: np.ndarray) -> np.ndarray:
        num, den = np.zeros(len(p)), np.zeros(len(p))
        hits = []
        for k, idx in self._near(p).items():
            d, h = self.lines[k].project(p[idx], REACH_M + 10.0)
            ok = d < REACH_M
            idx, d, h = idx[ok], d[ok], h[ok]
            fade = 1.0 - _smoothstep(d / REACH_M)
            w = fade / (d + 0.2) ** 3 + 1e-12
            num[idx] += w * h
            den[idx] += w
            near = d < BLEND_M
            if near.any():
                hits.append((k, idx[near], d[near], h[near]))
        for z in self.planes:
            d = z.distance(p)
            idx = np.flatnonzero(d < REACH_M)
            w = 1.0 / (d[idx] + 0.2) ** 3
            num[idx] += w * z.height(p[idx])
            den[idx] += w
        out = num / np.maximum(den, 1e-300)
        lost = np.flatnonzero(den <= 0)
        if len(lost) and self._all is not None:
            out[lost] = self._all_y[self._all.query(p[lost])[1]]
        streets = [h for h in hits if h[0] >= self.n_route]
        for _, idx, d, h in sorted(streets, key=lambda t: -t[0]):
            a = _smoothstep(d / BLEND_M)
            out[idx] = (1.0 - a) * h + a * out[idx]
        for z in self.planes:
            d = z.distance(p)
            idx = np.flatnonzero(d < BLEND_M)
            a = _smoothstep(d[idx] / BLEND_M)
            out[idx] = (1.0 - a) * z.height(p[idx]) + a * out[idx]
        for k, idx, d, h in hits:
            if k < self.n_route:
                a = _smoothstep(d / BLEND_M)
                out[idx] = (1.0 - a) * h + a * out[idx]
        return out


# --------------------------------------------------------------------------------------------
# All profiles at once
# --------------------------------------------------------------------------------------------


@dataclass
class HeightProblem:
    """The unknown heights: one per station, shared where pieces meet at a node."""

    var: list[np.ndarray]  # per piece: the unknown of each station
    n: int
    lines: list[np.ndarray] = field(default_factory=list)  # per stroke: unknowns in order
    line_xz: list[np.ndarray] = field(default_factory=list)
    line_hw: list[np.ndarray] = field(default_factory=list)


def _problem(pieces: Sequence[Piece], hws: Sequence[np.ndarray]) -> HeightProblem:
    var: list[np.ndarray] = []
    n = 0
    node_var: dict[int, int] = {}
    for p in pieces:
        v = np.arange(n, n + len(p.xz))
        n += len(p.xz)
        for i, node, kind in ((0, p.start_node, p.start_kind), (-1, p.end_node, p.end_kind)):
            if node != -1 and kind not in ("ring", "cut"):
                v[i] = node_var.setdefault(node, int(v[i]))
        var.append(v)
    prob = HeightProblem(var, n)
    for run in street_strokes(pieces):
        ids, pts, hw, seen = [], [], [], set()

        def close(ids=ids, pts=pts, hw=hw) -> None:
            if ids:
                a, b, c = np.concatenate(ids), np.concatenate(pts), np.concatenate(hw)
                keep = np.concatenate([[True], a[1:] != a[:-1]])
                prob.lines.append(a[keep])
                prob.line_xz.append(b[keep])
                prob.line_hw.append(c[keep])
                ids.clear(), pts.clear(), hw.clear()

        for k, rev in run:
            step = slice(None, None, -1) if rev else slice(None)
            v, xz, h = var[k][step], pieces[k].xz[step], hws[k][step]
            seen.add(int(v[0]))
            loops = int(v[-1]) in seen and len(v) > 3
            if loops:  # it comes back to itself: a street of its own, in two halves
                close()
                mid = len(v) // 2
                for part in (slice(0, mid + 1), slice(mid, None)):
                    ids.append(v[part]), pts.append(xz[part]), hw.append(h[part])
                    close()
                seen = {int(v[-1])}
                continue
            seen.add(int(v[-1]))
            ids.append(v), pts.append(xz), hw.append(h)
        close()
    return prob


def solve_heights(
    pieces: Sequence[Piece],
    half_widths: Sequence[np.ndarray],
    ground: Sequence[np.ndarray],
    fixed: Sequence[np.ndarray],
    wave_m: float = SMOOTH_WAVE_M,
) -> tuple[list[np.ndarray], list[StreetLine]]:
    """(heights per piece, the strokes for `AreaHeight`, most important first).

    `ground`: the ground height per station (NaN: unknown, e.g. on a bridge); `fixed`: heights
    a station must have (on the route, on a roundabout; NaN: free). Least squares: follow the
    ground, bend little, and lie on a bigger street's surface wherever inside its asphalt."""
    prob = _problem(pieces, half_widths)
    n = prob.n
    g, w = np.zeros(n), np.zeros(n)
    pin = np.full(n, np.nan)
    for v, z, f in zip(prob.var, ground, fixed, strict=True):
        ok = np.isfinite(z)
        np.add.at(g, v[ok], z[ok])
        np.add.at(w, v[ok], 1.0)
        on = np.isfinite(f)
        pin[v[on]] = f[on]
    g = np.where(w > 0, g / np.maximum(w, 1.0), 0.0)
    w = np.minimum(w, 1.0)
    rows, cols, vals, rhs = [], [], [], []
    count = 0

    def add(ix: np.ndarray, coef: np.ndarray, b: np.ndarray) -> None:
        nonlocal count
        m, k = ix.shape
        rows.append(np.repeat(np.arange(count, count + m), k))
        cols.append(ix.reshape(-1))
        vals.append(coef.reshape(-1))
        rhs.append(b)
        count += m

    bend = math.sqrt((wave_m / (2.0 * math.pi)) ** 4)
    for ids, xz in zip(prob.lines, prob.line_xz, strict=True):
        if len(ids) < 3:
            continue
        h = np.maximum(np.linalg.norm(np.diff(xz, axis=0), axis=1), 0.25)
        a, b = 1.0 / h[:-1], 1.0 / h[1:]
        scale = bend / np.sqrt(0.5 * (h[:-1] + h[1:]))
        coef = np.stack([a, -(a + b), b], axis=1) * scale[:, None]
        add(np.stack([ids[:-2], ids[1:-1], ids[2:]], axis=1), coef, np.zeros(len(ids) - 2))
    # Two junctions a few metres apart (a double entrance) are level with each other.
    for p, v in zip(pieces, prob.var, strict=True):
        length = float(np.linalg.norm(np.diff(p.xz, axis=0), axis=1).sum())
        joined = all(k not in ("cut", "end") for k in (p.start_kind, p.end_kind))
        if joined and length < LEVEL_M and v[0] != v[-1]:
            pull = 12.0 * (1.0 - length / LEVEL_M)
            add(np.array([[v[0], v[-1]]]), np.array([[pull, -pull]]), np.zeros(1))
    tie = 60.0
    # A smaller street inside a bigger one's asphalt lies on the bigger one's surface.
    owner = np.full(n, -1)
    for k in range(len(prob.lines) - 1, -1, -1):
        owner[prob.lines[k]] = k
    station = np.zeros((n, 2))
    for ids, xz in zip(prob.lines, prob.line_xz, strict=True):
        station[ids] = xz
    used = np.flatnonzero(owner >= 0)
    taken = np.zeros(n, bool)
    for k, (ids, xz, hw) in enumerate(
        zip(prob.lines, prob.line_xz, prob.line_hw, strict=True)
    ):
        cl = CentreLine(xz, np.zeros(len(xz)), hw)
        cand = used[(owner[used] > k) & ~taken[used] & cl.near(station[used], hw.max())]
        if not len(cand):
            continue
        q = station[cand]
        d0, i0 = cl.tree.query(q, distance_upper_bound=float(hw.max()) + 0.1)
        ok = np.isfinite(d0)
        cand, q, i0 = cand[ok], q[ok], i0[ok]
        if not len(cand):
            continue
        a, t, d = cl._segments(q, i0)
        b = np.minimum(a + 1, len(xz) - 1)
        past = ((a == 0) & (t <= 0)) | ((b == len(xz) - 1) & (t >= 1))  # beyond its ends
        on = (d <= hw[a]) & ~(past & (d > 0.5))
        cand, a, b, t = cand[on], a[on], b[on], t[on]
        taken[cand] = True
        add(np.stack([cand, ids[a], ids[b]], axis=1),
            tie * np.stack([np.ones(len(t)), t - 1.0, -t], axis=1), np.zeros(len(t)))  # fmt: skip
    w[taken] = 0.0
    pinned = np.flatnonzero(np.isfinite(pin))
    if len(pinned):
        add(pinned[:, None], np.full((len(pinned), 1), 300.0), 300.0 * pin[pinned])
        w[pinned] = 0.0
    A = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(count, n)
    ) if count else sparse.csr_matrix((0, n))  # fmt: skip
    b = np.concatenate(rhs) if rhs else np.zeros(0)
    AtA, Atb = (A.T @ A).tocsc(), A.T @ b
    weak = np.full(n, 1e-6)  # unknowns no row speaks of
    base = float(np.mean(g[w > 0])) if (w > 0).any() else 0.0
    y = np.zeros(n)
    ww = w
    for _ in range(3):
        M = AtA + sparse.diags(ww + weak, format="csc")
        y = splu(M).solve(Atb + ww * g + weak * base)
        miss = np.abs(y - g)  # the ground's odd spots (a parked truck, a ditch) count less
        ww = w * np.where(miss > 0.15, 0.15 / np.maximum(miss, 1e-9), 1.0)
    uses = np.zeros(n, int)
    for ids in prob.lines:
        uses[np.unique(ids)] += 1
    lines = [
        StreetLine(xz, y[ids], hw, (uses[ids[0]] > 1, uses[ids[-1]] > 1))
        for ids, xz, hw in zip(prob.lines, prob.line_xz, prob.line_hw, strict=True)
    ]
    return [y[v] for v in prob.var], lines


# --------------------------------------------------------------------------------------------
# The hooks
# --------------------------------------------------------------------------------------------


@dataclass
class AreaNetwork:
    """`NetworkOptions.area` (module notes). `box`: (x0, z0, x1, z1) in AC metres."""

    box: tuple[float, float, float, float]
    lines: list[StreetLine] = field(default_factory=list, repr=False)
    _junctions: cKDTree | None = field(default=None, repr=False)
    low_bridges: set[int] = field(default_factory=set)
    _bridges: dict[int, bool] = field(default_factory=dict, repr=False)

    def contains(self, xz: np.ndarray, grow: float = 0.0) -> np.ndarray:
        x0, z0, x1, z1 = self.box
        p = np.asarray(xz, np.float64).reshape(-1, 2)
        return (
            (p[:, 0] >= x0 - grow) & (p[:, 0] <= x1 + grow)
            & (p[:, 1] >= z0 - grow) & (p[:, 1] <= z1 + grow)
        )  # fmt: skip

    def inside(self, xz: np.ndarray, dead_end: bool) -> np.ndarray:
        """Which stations of a street piece are built."""
        ok = self.contains(xz)
        if dead_end and ok.any() and self.contains(xz, DEAD_END_OUTSIDE_M).all():
            ok[:] = True
        return ok

    def at_grade(self, way, graph) -> bool:
        """A bridge with no street under it (a creek, a culvert) is built as a causeway; one
        over another street is left out, like the bridges of ordinary side roads."""
        if way.tags.get("bridge", "no") in ("no", "") or way.tags.get("tunnel", "no") not in (
            "no", "",
        ):  # fmt: skip
            return False
        if way.id not in self._bridges:
            self._bridges[way.id] = self._nothing_under(way, graph)
            if self._bridges[way.id]:
                self.low_bridges.add(way.id)
        return self._bridges[way.id]

    @staticmethod
    def _nothing_under(way, graph) -> bool:
        line = shapely.LineString(way.xz)
        mine = set(way.nodes)
        for other in graph.ways.values():
            if other.id != way.id and not mine & set(other.nodes) and len(other.xz) >= 2:
                if line.intersects(shapely.LineString(other.xz)):
                    return False
        return True

    @staticmethod
    def curbed(raw: Sequence[Mapping], models: Sequence[RoadModel], urban, graph) -> list:
        """Per street piece its curbed stations. A short lane that joins a curbed street is
        curbed all along: a raised sidewalk beside a gravel shoulder would leave an open step."""
        flags, nodes, short = [], defaultdict(list), []
        for i, (r, m) in enumerate(zip(raw, models, strict=True)):
            tags = graph.ways[int(r["ways"][len(r["ways"]) // 2])].tags
            f = urban.urban(m.centre[:, [0, 2]], [tags] * len(m), m.half_width, m.s)
            flags.append(np.array(f, bool))
            short.append(netmod.surface_class(tags) == "asphalt" and m.length <= SHORT_LANE_M)
            for k in (r["start_node"], r["end_node"]):
                if k >= 0:
                    nodes[k].append(i)
        todo = [i for i, f in enumerate(flags) if f.mean() > 0.5]
        done = set(todo)
        while todo:
            i = todo.pop()
            if short[i]:
                flags[i][:] = True
            for k in (raw[i]["start_node"], raw[i]["end_node"]):
                for n in nodes.get(k, ()):
                    if n not in done and short[n]:
                        flags[n] = np.ones(len(models[n]), bool)
                        done.add(n)
                        todo.append(n)
        return flags

    def profiles(
        self,
        raw: Sequence[Mapping],
        models: Sequence[RoadModel],
        samples: Sequence[np.ndarray],
        route: CentreLine,
        planes: Sequence[PlaneZone],
        graph,
    ) -> list[np.ndarray]:
        """Heights per station of every street piece (`build_network`'s `raw`)."""
        pieces, ground, fixed = [], [], []
        for r, m, z in zip(raw, models, samples, strict=True):
            xz = m.centre[:, [0, 2]]
            tags = graph.ways[int(r["ways"][len(r["ways"]) // 2])].tags
            ow = is_oneway(tags)
            along = bool(r["along"][len(r["along"]) // 2])
            pieces.append(
                Piece(xz, r["start_node"], r["end_node"], r["start"][0], r["end"][0],
                      tags.get("name", ""), tags.get("highway", ""), ow if along else -ow)
            )  # fmt: skip
            with np.errstate(all="ignore"):
                g = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan
                              for v in z])  # fmt: skip
            low = np.isin(r["ways"], list(self.low_bridges)) if self.low_bridges else None
            if low is not None:
                g[low] = np.nan  # the ground under a bridge is the creek
            ground.append(g)
            pin = np.full(len(xz), np.nan)
            d, h = route.project(xz, 30.0)
            foot, _, _, _ = route.nearest(xz)
            past = (np.linalg.norm(foot - route.xz[0], axis=1) < 1e-6) | (
                np.linalg.norm(foot - route.xz[-1], axis=1) < 1e-6
            )
            on = (d <= 0.0) & (~past | (np.linalg.norm(foot - xz, axis=1) < 0.05))
            pin[on] = h[on]
            for p in planes:
                inz = p.distance(xz) <= 0.0
                pin[inz] = p.height(xz[inz])
            fixed.append(pin)
        if not pieces:
            return []
        ys, self.lines = solve_heights(pieces, [m.half_width for m in models], ground, fixed)
        return ys

    def controls(self, j, legs, controls: Sequence, junctions: Sequence) -> list:
        """The mapped traffic control of junction `j`: signs belong to the nearest junction
        only (blocks are short here), and the stem of a T of two equal local streets stops,
        as in Ontario's subdivisions, when nothing is mapped there."""
        if self._junctions is None or self._junctions.n != len(junctions):
            self._junctions = cKDTree(np.array([k.xz for k in junctions]).reshape(-1, 2))
        near = [c for c in controls if np.linalg.norm(c.xz - j.xz) <= CONTROL_REACH_M]
        mine = []
        for c in near:
            if c.tags.get("highway") != "traffic_signals":
                d = float(self._junctions.query(c.xz)[0])
                if np.linalg.norm(c.xz - j.xz) > d + 0.5:
                    continue
            mine.append(c)
        through = netmod._through(legs)
        if mine or len(legs) != 3 or through is None:
            return mine
        stem = legs[next(k for k in range(3) if k not in through)]
        ranks = {highway_rank(leg.highway) for leg in legs}
        if stem.approach and len(ranks) == 1 and stem.highway in LOCAL_STREETS:
            xz = j.xz + stem.direction * 5.0
            mine.append(netmod.NetNode(-1, xz, {"highway": "stop"}))
        return mine

    def height_field(
        self, route: Sequence[CentreLine], planes: Sequence[PlaneZone]
    ) -> AreaHeight:
        return AreaHeight(route, self.lines, planes)

    def side_lines(
        self, sr: SideRoad, carriage, others, side_cut, height, batch, right_hand: bool, graph
    ) -> None:
        """`network._side_lines` for each stretch of the street with the same lanes, tested
        only against what is near it."""
        m = sr.model
        if len(m) < 2:
            return
        lo, hi = sr.xz.min(axis=0) - 25.0, sr.xz.max(axis=0) + 25.0
        view = shapely.box(*lo, *hi)
        if not hasattr(self, "_tree") or self._tree_of is not carriage:
            self._tree, self._tree_of = shapely.STRtree(carriage), carriage
        near = set(self._tree.query(view).tolist())
        local = [c if k in near else shapely.Polygon() for k, c in enumerate(carriage)]
        block = clip_box(others, *lo, *hi)
        for a, b, tags in _spans(sr, graph):
            ow = is_oneway(tags)
            part = RoadModel(
                s=m.s[a : b + 1], centre=m.centre[a : b + 1], half_width=m.half_width[a : b + 1],
                shoulder=m.shoulder[a : b + 1], centre_line=_centre_line(tags, ow, m),
                bridge=False, double_yellow=m.double_yellow,
            )  # fmt: skip
            piece = dataclasses.replace(
                sr, model=part, tags=tags, oneway=(ow if sr.along else -ow),
                urban=None if sr.urban is None else sr.urban[a : b + 1],
            )  # fmt: skip
            netmod._side_lines(
                piece, carriage[sr.index], local, block, side_cut, height, batch, right_hand
            )


def _centre_line(tags: Mapping[str, str], oneway: int, m: RoadModel) -> bool:
    if oneway:
        return False
    lanes = tags.get("lanes", "").split(";")[0].strip()
    cls = tags.get("highway", "").removesuffix("_link")
    many = int(lanes) if lanes.isdigit() else 2
    return many >= 2 and (cls in netmod._EDGE_LINE_CLASSES or lanes.isdigit())


_LANE_KEYS = ("lanes", "lanes:forward", "lanes:backward", "lanes:both_ways", "turn:lanes",
              "turn:lanes:forward", "turn:lanes:backward", "oneway", "highway")  # fmt: skip


def _spans(sr: SideRoad, graph) -> list[tuple[int, int, Mapping[str, str]]]:
    """(first, last station, tags) of the stretches with the same lane tags; short ones join
    the stretch before them."""
    n = len(sr.model)
    look = {w: tuple(graph.ways[w].tags.get(k, "") for k in _LANE_KEYS)
            for w in set(sr.way_ids.tolist())}  # fmt: skip
    ids = [look[w] for w in sr.way_ids.tolist()]
    cuts = [0] + [i for i in range(1, n) if ids[i] != ids[i - 1]] + [n - 1]
    out: list[tuple[int, int, Mapping[str, str]]] = []
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        if b <= a:
            continue
        tags = graph.ways[int(sr.way_ids[a])].tags
        if out and sr.model.s[b] - sr.model.s[a] < MIN_PAINT_SPAN_M:
            out[-1] = (out[-1][0], b, out[-1][2])
        else:
            out.append((a, b, tags))
    if len(out) > 1 and sr.model.s[out[0][1]] - sr.model.s[0] < MIN_PAINT_SPAN_M:
        out[1] = (0, out[1][1], out[1][2])
        out.pop(0)
    return out
