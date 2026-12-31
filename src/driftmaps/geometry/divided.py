"""Divided roads: pairing the two one-way carriageways of a dual road, and the median between.

OSM maps a divided road (Dundas Street West, Neyagawa Boulevard in Oakville) as two one-way
ways, one per direction, with the same `name` / `ref`. When the route drives one of them, the
other is a side road of the network (`geometry.network`); this module finds such pairs (the
route against a side road, or two side roads) and the strip between them:

- a pair: two one-way carriageways sharing a name or ref, running in opposite directions
  side by side (cosine of their travel directions below `PAIR_COS`), their asphalt edges
  `MEDIAN_MIN_M`..`MEDIAN_MAX_M` apart, over at least `MIN_PAIR_M`;
- the median: the strip between the two inner asphalt edges, minus every paved area (junction
  boxes, crossing roads), so it stops at each junction and opens where a crossing road or a
  left-turn bay takes its place;
- its form, by its width (`median_kind`): up to `RAISED_MEDIAN_MAX_M` a raised island behind a
  barrier curb (TAC GDG ch. 8 / Ontario urban arterials: raised medians 1.2-6 m, wider ones
  where a left-turn lane is cut into them), with a concrete top up to `CONCRETE_MEDIAN_MAX_M`
  (splash strips) and grass above; wider medians stay grass at grade (the terrain), as on rural
  divided highways (depressed medians 10 m and more).

OSM draws the two carriageways of a street with a narrow median closer together than their
lanes are wide at the standard 3.5-3.6 m, and the asphalt of one then runs into the other's.
`MedianRoom` narrows both there (lanes no narrower than `LANE_MIN_M`), so the median fits."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

__all__ = [
    "CONCRETE_MEDIAN_MAX_M",
    "MEDIAN_MAX_M",
    "RAISED_MEDIAN_MAX_M",
    "Carriageway",
    "MedianRoom",
    "Strip",
    "carriageway_key",
    "median_kind",
    "median_length",
    "median_polygons",
    "median_strips",
    "median_width",
]

MEDIAN_MIN_M = 0.3  # asphalt edges closer than this are one carriageway (or a mapping error)
MEDIAN_MAX_M = 30.0  # ... further apart than this are two roads
PAIR_COS = -0.8  # opposite travel directions (within ~37 degrees)
MIN_PAIR_M = 12.0  # a pair runs side by side at least this far
# A median up to this wide is a raised, curbed island; wider ones are grass at grade. TAC GDG
# 8.x: urban raised medians 1.2-6.0 m (a left-turn lane needs >= 4.8 m); ASSUMED 8 m cut-off.
RAISED_MEDIAN_MAX_M = 8.0
CONCRETE_MEDIAN_MAX_M = 2.0  # narrower raised medians are concrete (ASSUMED, as built in Halton)
MIN_MEDIAN_AREA_M2 = 4.0  # smaller leftovers (noses cut by a junction) are dropped
MIN_MEDIAN_LEN_M = 6.0  # ... and shorter ones (a corner of a junction box, not an island)


def carriageway_key(tags: Mapping[str, str]) -> frozenset[str]:
    """What identifies a road for pairing: its name and its refs (lowercase)."""
    out = set()
    name = (tags.get("name") or "").strip().lower()
    if name:
        out.add("name:" + name)
    for r in (tags.get("ref") or "").split(";"):
        if r.strip():
            out.add("ref:" + r.strip().lower())
    return frozenset(out)


@dataclass
class Carriageway:
    """A one-way carriageway (or a stretch of the route): centreline (K, 2) in AC XZ, asphalt
    half widths (K,), unit travel directions (K, 2) and its pairing key."""

    xz: np.ndarray
    half_width: np.ndarray
    travel: np.ndarray
    key: frozenset[str]
    name: str = ""


def _travel(xz: np.ndarray, sign: float) -> np.ndarray:
    t = np.gradient(xz, axis=0) * sign
    return t / np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]


def carriageway(
    xz: np.ndarray, half_width: np.ndarray, oneway: int, tags: Mapping[str, str], name: str = ""
) -> Carriageway | None:
    """A Carriageway for a one-way road (`oneway` +1 along `xz`, -1 against); None for a
    two-way road or one without a name or ref."""
    key = carriageway_key(tags)
    if oneway == 0 or not key or len(xz) < 2:
        return None
    xz = np.asarray(xz, np.float64)
    hw = np.broadcast_to(np.asarray(half_width, np.float64), (len(xz),)).copy()
    return Carriageway(xz, hw, _travel(xz, float(np.sign(oneway))), key, name)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist(),
                    strict=True))  # fmt: skip


def _foot(xz: np.ndarray, hw: np.ndarray, p: np.ndarray):
    """(foot points on the polyline, half width there, distance) for points `p`."""
    a = xz[:-1]
    seg = xz[1:] - a
    ll = np.maximum(np.einsum("ij,ij->i", seg, seg), 1e-12)
    mid = a + 0.5 * seg
    _, near = cKDTree(mid).query(p, k=min(4, len(mid)))
    near = np.atleast_2d(near).reshape(len(p), -1)
    best = np.full(len(p), np.inf)
    foot = np.zeros_like(p)
    width = np.zeros(len(p))
    for c in range(near.shape[1]):
        i = near[:, c]
        t = np.clip(np.einsum("ij,ij->i", p - a[i], seg[i]) / ll[i], 0.0, 1.0)
        f = a[i] + t[:, None] * seg[i]
        d = np.linalg.norm(p - f, axis=1)
        better = d < best
        best = np.where(better, d, best)
        foot = np.where(better[:, None], f, foot)
        width = np.where(better, hw[i] + t * (hw[i + 1] - hw[i]), width)
    return foot, width, best


ROOM_M = 1.0  # the median a pair of carriageways makes room for (TAC: 0.6 m is the least)
ROOM_MIN_M = 0.6  # ... or at least this much, or it stays as mapped
LANE_MIN_M = 3.0  # the narrowest through lane on an urban arterial (TAC GDG table 4.2.2)
ROOM_TAPER_M = 20.0  # widths change over this length


class MedianRoom:
    """The one-way ways near the route, as (tags, XZ (K, 2), +1/-1 as drawn, half width m)."""

    def __init__(self, ways: Sequence[tuple[Mapping[str, str], np.ndarray, int, float]]):
        xz, travel, half, floor, key = [], [], [], [], []
        self.keys: list[frozenset[str]] = []
        for tags, line, sign, hw in ways:
            k = carriageway_key(tags)
            line = np.asarray(line, np.float64)
            if not k or sign == 0 or len(line) < 2:
                continue
            dense = shapely.get_coordinates(shapely.segmentize(shapely.LineString(line), 2.0))
            raw = tags.get("lanes", "").split(";")[0].strip()
            lanes = int(raw) if raw.isdigit() and int(raw) > 0 else max(1, round(2 * hw / 3.6))
            xz.append(dense)
            travel.append(_travel(dense, float(np.sign(sign))))
            half.append(np.full(len(dense), hw))
            floor.append(np.full(len(dense), min(hw, lanes * LANE_MIN_M / 2)))
            key.append(np.full(len(dense), len(self.keys)))
            self.keys.append(k)
        self.tree = None
        if xz:
            self.xz, self.travel = np.concatenate(xz), np.concatenate(travel)
            self.half, self.floor = np.concatenate(half), np.concatenate(floor)
            self.key = np.concatenate(key)
            self.tree = cKDTree(self.xz)

    def fit(self, xz: np.ndarray, half: np.ndarray) -> np.ndarray:
        """The half widths of a road along `xz` (N, 2), narrowed where it is one carriageway
        of a divided road and overlaps the other one."""
        xz = np.asarray(xz, np.float64)
        half = np.asarray(half, np.float64)
        if self.tree is None or len(xz) < 2:
            return half
        along = _travel(xz, 1.0)
        d, own = self.tree.query(xz)
        cap = np.full(len(xz), np.inf)
        near = self.tree.query_ball_point(xz, 25.0)
        for i in np.flatnonzero(d < 3.0):
            o = own[i]
            if abs(float(along[i] @ self.travel[o])) < 0.9:
                continue
            j = np.asarray(near[i])
            v = self.xz[j] - xz[i]
            dist = np.linalg.norm(v, axis=1)
            ok = (self.travel[j] @ self.travel[o] < PAIR_COS) & (dist > 3.0)
            ok &= np.abs(v @ along[i]) < 0.2 * dist + 1.0
            ok &= np.array([bool(self.keys[k] & self.keys[self.key[o]]) for k in self.key[j]])
            if not ok.any():
                continue
            b = j[ok][np.argmin(dist[ok])]
            across = float(dist[ok].min())
            if self.floor[o] + self.floor[b] + ROOM_MIN_M > across:
                continue  # no room even with narrow lanes: the map is off, not the lanes
            share = half[i] / (half[i] + self.half[b])
            cap[i] = max(self.floor[o], (across - ROOM_M) * share)
        if not np.any(half > cap):
            return half
        # Eased in and out: the narrowest nearby, then averaged.
        step = float(np.median(np.linalg.norm(np.diff(xz, axis=0), axis=1)))
        k = max(1, int(round(ROOM_TAPER_M / 2 / max(step, 0.1))))
        cut = np.minimum(half, cap)
        ratio = cut / np.maximum(half, 1e-6)
        pad = np.pad(ratio, k, mode="edge")
        low = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1).min(axis=1)
        pad = np.pad(low, k, mode="edge")
        ratio = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1).mean(axis=1)
        return half * np.minimum(ratio, 1.0)


def median_polygons(ways: Sequence[Carriageway], step_m: float = 2.0) -> list[shapely.Polygon]:
    """The strips between every pair of carriageways (asphalt edge to asphalt edge), not yet
    cut by the paved areas. Each pair is found once, from the shorter-indexed carriageway."""
    out: list[shapely.Polygon] = []
    for ia, a in enumerate(ways):
        for b in ways[ia + 1 :]:
            if not (a.key & b.key) or len(b.xz) < 2:
                continue
            k = max(1, int(round(step_m)))
            pa, hwa, ta = a.xz[::k], a.half_width[::k], a.travel[::k]
            if len(pa) < 2:
                continue
            fb, hwb, d = _foot(b.xz, b.half_width, pa)
            _, ib = _nearest_index(b.xz, fb)
            opposite = np.einsum("ij,ij->i", ta, b.travel[ib]) < PAIR_COS
            gap = d - hwa - hwb
            v = fb - pa
            lateral = np.abs(np.einsum("ij,ij->i", v, ta)) < 0.5 * np.maximum(d, 1e-6)
            ok = opposite & lateral & (gap > MEDIAN_MIN_M) & (gap < MEDIAN_MAX_M)
            for i0, i1 in _runs(ok):
                if i1 - i0 < 1 or (i1 - i0) * k * 1.0 < MIN_PAIR_M:
                    continue
                n = v[i0 : i1 + 1] / np.maximum(d[i0 : i1 + 1], 1e-9)[:, None]
                ea = pa[i0 : i1 + 1] + n * hwa[i0 : i1 + 1, None]
                eb = fb[i0 : i1 + 1] - n * hwb[i0 : i1 + 1, None]
                ring = np.concatenate([ea, eb[::-1]])
                poly = shapely.make_valid(shapely.Polygon(ring))
                for p in _polys(poly):
                    if p.area > MIN_MEDIAN_AREA_M2:
                        out.append(p)
    return out


@dataclass
class Strip:
    """The ground between carriageways `a` and `b` (indices), a row a metre along it: its middle
    (N, 2), the unit vector to its `left` (towards `a` or `b`) and the `gap` (N,) between the
    two asphalt edges, negative where the map has them overlap."""

    a: int
    b: int
    mid: np.ndarray
    left: np.ndarray
    gap: np.ndarray

    def band(self, left: np.ndarray, right: np.ndarray, i0: int = 0, i1: int | None = None):
        """The ground of rows i0..i1 between two offsets from the middle (metres left)."""
        r = slice(i0, i1)
        a = self.mid[r] + self.left[r] * np.asarray(left)[r, None]
        b = self.mid[r] + self.left[r] * np.asarray(right)[r, None]
        if len(a) < 2:  # (one row is no ground)
            return shapely.Polygon()
        return shapely.make_valid(shapely.Polygon(np.concatenate([a, b[::-1]])))


OVERLAP_MAX_M = 2.0  # carriageways mapped this far into each other are still a pair


def median_strips(ways: Sequence[Carriageway]) -> list[Strip]:
    """Every stretch where two carriageways run side by side (`median_polygons`), also where
    their asphalt as mapped overlaps, to look for the real median there."""
    out = []
    for ia, a in enumerate(ways):
        for ib, b in enumerate(ways[ia + 1 :], ia + 1):
            if not (a.key & b.key) or len(b.xz) < 2:
                continue
            fb, hwb, d = _foot(b.xz, b.half_width, a.xz)
            _, near = _nearest_index(b.xz, fb)
            v = fb - a.xz
            gap = d - a.half_width - hwb
            ok = np.einsum("ij,ij->i", a.travel, b.travel[near]) < PAIR_COS
            ok &= np.abs(np.einsum("ij,ij->i", v, a.travel)) < 0.5 * np.maximum(d, 1e-6)
            ok &= (gap > -OVERLAP_MAX_M) & (gap < MEDIAN_MAX_M) & (d > 1.0)
            for i0, i1 in _runs(ok):
                r = slice(i0, i1 + 1)
                n = v[r] / d[r, None]
                mid = a.xz[r] + n * (a.half_width[r] + gap[r] / 2.0)[:, None]
                s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))])
                if s[-1] < MIN_PAIR_M:
                    continue
                t = np.linspace(0.0, s[-1], int(round(s[-1])) + 1)
                m, n = (np.stack([np.interp(t, s, x[:, k]) for k in (0, 1)], axis=1)
                        for x in (mid, n))  # fmt: skip
                n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
                out.append(Strip(ia, ib, m, n, np.interp(t, s, gap[r])))
    return out


def _nearest_index(xz: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return cKDTree(xz).query(p)


def _polys(g: shapely.Geometry) -> list[shapely.Polygon]:
    if g is None or g.is_empty:
        return []
    if isinstance(g, shapely.Polygon):
        return [g]
    return [p for p in getattr(g, "geoms", []) for p in _polys(p)]


def median_width(poly: shapely.Geometry) -> float:
    """The mean width of a long strip: 2 x area / perimeter."""
    per = float(poly.length)
    return 2.0 * float(poly.area) / per if per > 0 else 0.0


def median_length(poly: shapely.Geometry) -> float:
    """The longest extent of a strip: the largest distance between two hull corners."""
    hull = shapely.get_coordinates(poly.convex_hull)
    if len(hull) < 2:
        return 0.0
    return float(np.max(np.linalg.norm(hull[:, None, :] - hull[None, :, :], axis=2)))


def median_kind(poly: shapely.Geometry) -> str:
    """ "raised_concrete", "raised_grass" or "grass" (at grade, the terrain) by the width."""
    w = median_width(poly)
    if w <= CONCRETE_MEDIAN_MAX_M:
        return "raised_concrete"
    if w <= RAISED_MEDIAN_MAX_M:
        return "raised_grass"
    return "grass"
