"""Docks and boats in the aerial photo, for `geometry.harbour`.

OpenStreetMap has a harbour's main docks at best, as bare lines; the photo shows every finger
dock and every boat. Both are read from `aerial.square` (R, G, B, near infrared; `RES_M`):

- `docks_seen`: on water everything solid is lighter than the water, above all in infrared, which
  water swallows. What is thin there (`DOCK_WIDE_M`) is taken apart into straight bars: the
  longest straight run of pixels first, then the longest of what is left.
- `boats_seen`: a boat from above is a light, pointed oval of 5.5 to 16 m, about a third as wide,
  with something darker around it. Every place is compared with such ovals of all sizes and
  directions (normalised cross-correlation), and the best ones that do not overlap are kept.
  Cars are shorter than the shortest boat looked for.

Both work on squares of `TILE_M`, so a harbour of any size takes little memory, and stop at the
`Clock`'s hour with what they have by then: the squares nearest the road come first.
"""

from __future__ import annotations

import functools
import math
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import ndimage, sparse
from scipy.spatial import cKDTree

__all__ = ["Bar", "Clock", "SeenBoat", "boats_seen", "docks_seen"]

RES_M = 0.25
TILE_M, TILE_PAD_M = 160.0, 18.0
DOCK_WIDE_M = 7.0  # wider: a wharf, an island, a barge
DOCK_LONG_M = 3.0  # shorter: a boat, a buoy, foam
ANGLES = 60  # directions tried for a dock bar, 3 degrees apart
BOAT_RES_M = 0.32
BOAT_LONG = (6.0, 7.5, 9.0, 11.0, 13.5)
BOAT_WIDE = 0.33  # beam / length
BOAT_ANGLES = 18  # over half a turn
BOAT_SCORE = 0.60  # least correlation of a boat on land ...
BOAT_SCORE_WATER = 0.55  # ... and on water, where nothing else is light and oval
ROUGH = 0.10  # at half the sharpness a boat may score this much less
BOAT_LIGHT = 150.0  # brightness of its middle (0..255); concrete and planks are 110 to 140 ...
BOAT_LIGHT_WATER = 160.0
BOAT_BLUE = 32.0  # ... or a blue or green cover: this much more of it than of red
BOAT_STEP = 26.0  # lighter than what is around it by this much
YARD_BOATS, YARD_M = 4, 18.0  # on land boats stand together: this many others this close ...
BOAT_ENDS = 20.0  # ... with an end to them: a footpath or a kerb goes on (`SeenBoat.ends`)
DOCK_CLEAR = 1.8  # a dock stands out from the water beside it this many times the noise in both


class Clock:
    """The time a step may take: `over(share)` once that share of it has gone by."""

    def __init__(self, seconds: float, now=time.monotonic):
        self.seconds, self.now, self.t0 = seconds, now, now()
        self.stopped: list[str] = []  # what was cut short

    def over(self, share: float = 1.0, what: str = "") -> bool:
        late = self.now() - self.t0 >= share * self.seconds
        if late and what and what not in self.stopped:
            self.stopped.append(what)
        return late


@dataclass(frozen=True)
class Bar:
    """A straight dock: from `a` to `b` (XZ, the middle of its ends), `width` metres wide."""

    a: tuple[float, float]
    b: tuple[float, float]
    width: float

    @property
    def length(self) -> float:
        return math.dist(self.a, self.b)

    @property
    def polygon(self) -> shapely.Polygon:
        (ax, az), (bx, bz) = self.a, self.b
        n = max(self.length, 1e-9)
        ox, oz = -(bz - az) / n * self.width / 2, (bx - ax) / n * self.width / 2
        return shapely.Polygon([(ax + ox, az + oz), (bx + ox, bz + oz),
                                (bx - ox, bz - oz), (ax - ox, az - oz)])  # fmt: skip


@dataclass(frozen=True)
class SeenBoat:
    x: float
    z: float
    angle: float  # of the long axis in the XZ plane, 0..pi: which end is the bow is unknown
    length: float
    rgb: tuple[int, int, int]  # its middle
    score: float
    ends: float = 99.0  # its middle is lighter than the ground before bow and stern by this much

    def footprint(self, wide: float = BOAT_WIDE) -> shapely.Polygon:
        return oriented(self.x, self.z, self.angle, self.length, self.length * wide)


def oriented(x: float, z: float, angle: float, long: float, wide: float) -> shapely.Polygon:
    c, s = math.cos(angle), math.sin(angle)
    return shapely.Polygon([(x + c * u - s * v, z + s * u + c * v) for u, v in (
        (-long / 2, -wide / 2), (long / 2, -wide / 2), (long / 2, wide / 2),
        (-long / 2, wide / 2))])  # fmt: skip


def _cores(zone: shapely.Geometry, near: shapely.Geometry | None = None) -> list:
    """The photo squares that cover `zone`, the nearest to `near` first."""
    if zone.is_empty:
        return []
    shapely.prepare(zone)
    x0, z0, x1, z1 = zone.bounds
    i, j = np.meshgrid(np.arange(math.floor(x0 / TILE_M), math.floor(x1 / TILE_M) + 1),
                       np.arange(math.floor(z0 / TILE_M), math.floor(z1 / TILE_M) + 1),
                       indexing="ij")  # fmt: skip
    i, j = i.ravel() * TILE_M, j.ravel() * TILE_M
    boxes = shapely.box(i, j, i + TILE_M, j + TILE_M)
    boxes = boxes[shapely.intersects(zone, boxes)]
    if near is not None:
        boxes = boxes[np.argsort(shapely.distance(boxes, near).round(1), kind="stable")]
    return boxes.tolist()


def photo_points(zone: shapely.Geometry) -> np.ndarray:
    """XZ points all over the photo squares of `zone`, to download their photos at once."""
    cores = _cores(zone)
    if not cores:
        return np.empty((0, 2))
    g = np.linspace(-TILE_PAD_M, TILE_M + TILE_PAD_M, 7)
    at = np.array([c.bounds[:2] for c in cores])[:, None, :]
    return (at + np.array([(a, b) for a in g for b in g])).reshape(-1, 2)


def _tiles(aerial, zone: shapely.Geometry, res: float, near: shapely.Geometry | None,
           late: Callable[[], bool]) -> Iterator[tuple]:  # fmt: skip
    """(pixels (H, W, 4) float, x0, z0, core box) of the squares that cover `zone`, until it is
    `late`."""
    if aerial is None:
        return
    size = TILE_M + 2 * TILE_PAD_M
    px = round(size / res)
    read = getattr(aerial, "quick_square", aerial.square)
    for core in _cores(zone, near):
        if late():
            return
        ox, oz = core.bounds[0] - TILE_PAD_M, core.bounds[1] - TILE_PAD_M
        try:
            img = read(ox, oz, size, px)
        except Exception:  # noqa: BLE001 - any photo failure means "no photo"
            img = None
        if img is not None:
            yield img.astype(np.float32), ox, oz, core


def _within(zone: shapely.Geometry, shape, ox: float, oz: float, res: float) -> np.ndarray:
    """Which pixel centres lie in `zone`: row by row, the outline's crossings to their left are
    counted (as `shapely.contains_xy`, without asking it for every pixel)."""
    h, w = shape[:2]
    zone = shapely.clip_by_rect(zone, ox - 1.0, oz - 1.0, ox + w * res + 1.0, oz + h * res + 1.0)
    turn = np.zeros((h, w + 1), np.int32)
    for ring in shapely.get_rings(shapely.get_parts(zone)):
        c = shapely.get_coordinates(ring)
        x, y = (c[:, 0] - ox) / res - 0.5, (c[:, 1] - oz) / res - 0.5  # in pixel centres
        lo, hi = np.minimum(y[:-1], y[1:]), np.maximum(y[:-1], y[1:])
        r0 = np.clip(np.ceil(lo), 0, h).astype(int)
        n = np.clip(np.ceil(hi), 0, h).astype(int) - r0  # rows this side crosses
        e = np.repeat(np.arange(len(n)), n)
        if not len(e):
            continue
        row = r0[e] + np.arange(len(e)) - np.repeat(np.cumsum(n) - n, n)
        at = x[e] + (row - y[e]) * (x[e + 1] - x[e]) / (y[e + 1] - y[e])
        np.add.at(turn, (row, np.clip(np.ceil(at), 0, w).astype(int)), 1)
    return (np.cumsum(turn[:, :w], axis=1) & 1).astype(bool)


# --------------------------------------------------------------------------------------------
# Docks
# --------------------------------------------------------------------------------------------


def _solid_on_water(px: np.ndarray, water: np.ndarray) -> np.ndarray:
    """Pixels in `water` that are no water: much lighter than its median, in infrared and in
    the visible light (sun glitter and shallows are lighter in the visible light only)."""
    nir, lum = px[..., 3], px[..., :3].mean(axis=2)
    if water.sum() < 200:
        return np.zeros(water.shape, bool)
    green = (nir - px[..., 0]) / (nir + px[..., 0] + 1.0) > 0.2  # branches over the water, reeds
    n0, l0 = float(np.median(nir[water])), float(np.median(lum[water]))
    return water & (nir > n0 + 28.0) & (lum > l0 + 14.0) & ~green


class _Runs:
    """The straight runs of a dock's points in one direction; sorted once, asked many times."""

    def __init__(self, p: np.ndarray, k: int, res: float):
        self.k, self.res = k, res
        t = math.pi * k / ANGLES
        u = p[:, 0] * math.cos(t) + p[:, 1] * math.sin(t)
        v = np.floor((p[:, 1] * math.cos(t) - p[:, 0] * math.sin(t)) / 0.4)
        self.order = np.lexsort((u, v))
        self.u, self.v = u[self.order], v[self.order]

    def longest(self, left: np.ndarray) -> tuple[float, int, float, float, float]:
        """(length, direction, across, from, to) of the longest run of the points `left`."""
        if len(left) and not left.all():
            ok = left[self.order]
            us, vs = self.u[ok], self.v[ok]
            if len(us) < 0.7 * len(self.u):  # forget the ones that are gone
                self.order, self.u, self.v = self.order[ok], us, vs
        else:
            us, vs = self.u, self.v
        res = self.res
        cut = np.flatnonzero((np.diff(vs) != 0) | (np.diff(us) > 3.5 * res)) + 1
        s = np.concatenate([[0], cut])
        e = np.concatenate([cut, [len(us)]]) - 1
        ln = us[e] - us[s]
        # A run must be full of pixels, not a row of dots.
        ln = np.where((e - s + 1) * res * res >= 0.55 * ln * 0.4, ln, 0.0)
        i = int(np.argmax(ln))
        return (float(ln[i]), self.k, float((vs[s[i]] + 0.5) * 0.4), float(us[s[i]]),
                float(us[e[i]]))  # fmt: skip


def _bars(p: np.ndarray, res: float, most: int = 200,
          late: Callable[[], bool] = lambda: False) -> list[Bar]:  # fmt: skip
    """The straight bars that make up the points of one dock (XZ pixel centres)."""
    out: list[Bar] = []
    # Taking pixels away only makes runs shorter: a direction is looked at again only when the
    # length it had before is the longest of all.
    looked = [-1] * ANGLES
    runs: list = [(math.inf, k, 0.0, 0.0, 0.0) for k in range(ANGLES)]
    by_way: dict[int, _Runs] = {}
    every, left = p, np.ones(len(p), bool)
    turn = 0
    while len(p) * res * res > 1.2 and turn < most and not late():
        while True:
            top = max(runs)
            if looked[top[1]] == turn:
                break
            if top[1] not in by_way:
                by_way[top[1]] = _Runs(every, top[1], res)
            runs[top[1]] = by_way[top[1]].longest(left)
            looked[top[1]] = turn
        ln, k, v0, u0, u1 = top
        if ln < DOCK_LONG_M:
            break
        turn += 1
        t, half, reach = math.pi * k / ANGLES, (u1 - u0) / 2, 1.0
        mid = np.array([math.cos(t), math.sin(t)]) * (u0 + u1) / 2
        mid = mid + np.array([-math.sin(t), math.cos(t)]) * v0
        for _ in range(3):  # the run is a line somewhere in the dock: find the dock's axis
            d, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
            u, v = (p - mid) @ d, (p - mid) @ n
            near = (np.abs(v) < reach) & (np.abs(u) < half)
            if near.sum() > 8:
                slope, off = np.polyfit(u[near], v[near], 1)
                mid, t = mid + n * off, t + math.atan(slope)
                d, n = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
                u, v = (p - mid) @ d, (p - mid) @ n
            # Its width: how far across at least half its length has pixels.
            bins = np.arange(-DOCK_WIDE_M, DOCK_WIDE_M + res, res)
            hist, _ = np.histogram(v[np.abs(u) < half], bins)
            full = hist * res >= 0.5 * 2 * half
            c = len(full) // 2
            lo = hi = c if full[c] else c - 1
            while lo > 0 and full[lo - 1]:
                lo -= 1
            while hi + 1 < len(full) and full[hi + 1]:
                hi += 1
            w0, w1 = float(bins[lo]), float(bins[hi + 1])
            wide = max(w1 - w0, 0.6)
            mid = mid + n * (w0 + w1) / 2
            reach = wide / 2 + 0.4
        u, v = (p - mid) @ d, (p - mid) @ n
        if wide < DOCK_WIDE_M - 0.5 and 2 * half > 1.4 * wide:
            a, b = mid - d * half, mid + d * half
            out.append(Bar((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), wide))
        gone = (np.abs(u) < half + 0.6) & (np.abs(v) < wide / 2 + 0.6)
        if not gone.any():
            break
        left[np.flatnonzero(left)[gone]] = False
        p = every[left]
    return out


def _opened(m: np.ndarray, k: int) -> np.ndarray:
    """What of `m` is `k` pixels wide and high or more (a binary opening with a square)."""
    for one, fill in ((ndimage.minimum_filter1d, -((k + 1) % 2)), (ndimage.maximum_filter1d, 0)):
        for axis in (0, 1):
            m = one(m, k, axis=axis, mode="constant", cval=0, origin=fill)
    return m


def _clear(bar: Bar, tiles: list[tuple]) -> float:
    """How plainly a bar stands out from the water on its better side: the step in brightness
    over the noise in both (the less of infrared and visible light). Sun glitter on waves makes
    bars too, but they are as rough as the water around them."""
    a, b = np.array(bar.a), np.array(bar.b)
    d = (b - a) / bar.length
    n = np.array([-d[1], d[0]])
    mid = a + d * np.arange(0.3, bar.length - 0.2, 0.3)[:, None]
    m = (a + b) / 2
    off = min(tiles, key=lambda t: max(abs(m - t[1] - t[0].shape[0] * t[2] / 2)))
    px, origin, res = off

    def at(across: np.ndarray) -> np.ndarray:
        p = (mid[:, None] + n * np.asarray(across)[None, :, None] - origin) / res
        c = np.floor(p).astype(int).reshape(-1, 2)
        c = c[((c >= 0) & (c < px.shape[0])).all(axis=1)]
        return px[c[:, 1], c[:, 0]].astype(np.float32)

    def noise(v: np.ndarray) -> np.ndarray:
        return np.diff(np.percentile(v, (20, 80), axis=0), axis=0)[0] / 1.68

    inside = at(np.linspace(-1, 1, 5) * max(bar.width / 2 - 0.3, 0.05))
    if not len(inside):
        return 99.0  # its middle is in no photo square: long, not glitter
    best = np.full(2, -9.0)
    for side in (-1, 1):
        beside = at(side * (bar.width / 2 + np.array([0.6, 0.85, 1.1, 1.35, 1.6])))
        if len(beside):
            step = np.median(inside, axis=0) - np.median(beside, axis=0)
            best = np.maximum(best, step / (noise(inside) + noise(beside) + 4.0))
    return float(best.min())


def docks_seen(aerial, water: shapely.Geometry, boats: shapely.Geometry | None = None,
               res: float = RES_M, *, near: shapely.Geometry | None = None,
               late: Callable[[], bool] = lambda: False) -> list[Bar]:  # fmt: skip
    """The straight docks the photo shows on `water`, without what lies in `boats`; those
    nearest `near` first, until it is `late`."""
    inner = water.buffer(-0.5)
    pts, tiles = [], []
    for px, ox, oz, core in _tiles(aerial, inner, res, near, late):
        m = _solid_on_water(px, _within(inner, px.shape, ox, oz, res))
        if boats is not None and not boats.is_empty:
            m &= ~_within(boats, px.shape, ox, oz, res)
        m = m.astype(np.uint8)
        m &= ~ndimage.binary_dilation(_opened(m, max(3, round(DOCK_WIDE_M / res))), iterations=3)
        rows, cols = np.nonzero(m & _within(core, px.shape, ox, oz, res))
        if len(rows):
            look = np.stack([px[..., 3], px[..., :3].mean(axis=2)], axis=2).astype(np.uint8)
            tiles.append((look, np.array([ox, oz]), res))
        pts.append(np.stack([ox + (cols + 0.5) * res, oz + (rows + 0.5) * res], axis=1))
    p = np.concatenate(pts) if pts else np.empty((0, 2))
    if not len(p):
        return []
    # Pixels that touch belong to one dock, across the squares' edges too.
    ij = cKDTree(p).query_pairs(1.5 * res, output_type="ndarray")
    link = sparse.coo_matrix((np.ones(len(ij), bool), (ij[:, 0], ij[:, 1])), (len(p), len(p)))
    _, lab = sparse.csgraph.connected_components(link, directed=False)
    order = np.argsort(lab, kind="stable")
    out: list[Bar] = []
    for q in np.split(p[order], np.flatnonzero(np.diff(lab[order])) + 1):
        if len(q) * res * res >= 2.5:
            out += _bars(q, res, late=late)
    return [b for b in _joined(out) if _clear(b, tiles) > DOCK_CLEAR]


def _joined(bars: list[Bar]) -> list[Bar]:
    """Bars with a gap (a shadow, a boat across them) made one again: in line, end to end."""
    a, b = (np.array([getattr(s, e) for s in bars]).reshape(-1, 2) for e in "ab")
    wide = np.array([s.width for s in bars])
    long = np.linalg.norm(b - a, axis=1)
    done: list[Bar] = []
    left = np.ones(len(bars), bool)
    while left.any():
        i = int(np.argmax(np.where(left, long, -1.0)))  # the longest first
        left[i] = False
        d = (b[i] - a[i]) / long[i]
        q = np.stack([a - a[i], b - a[i]])  # both ends of all bars, seen along this one
        u, v = q @ d, q @ np.array([-d[1], d[0]])
        lo, hi = u.min(axis=0), u.max(axis=0)
        same = (left & (np.abs(v).max(axis=0) < 0.7) & (np.abs(wide - wide[i]) < 1.2)
                & (np.maximum(lo - long[i], -hi) < 1.6))  # fmt: skip
        if same.any():
            j = int(np.argmax(np.where(same, long, -1.0)))
            a0, l0, u1 = a[i].copy(), min(0.0, float(lo[j])), max(float(long[i]), float(hi[j]))
            a[j], b[j], long[j] = a0 + d * l0, a0 + d * u1, u1 - l0
            wide[j] = max(wide[i], wide[j])
        else:
            done.append(Bar(tuple(a[i].tolist()), tuple(b[i].tolist()), float(wide[i])))
    return done


# --------------------------------------------------------------------------------------------
# Boats
# --------------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=256)
def _oval(length: float, k: int, res: float) -> tuple[np.ndarray, np.ndarray]:
    """A boat's kernel and the pixels it looks at: +1 on the hull, negative in the ring around
    it, zero mean and unit norm. Pointed at one end; both ends are tried by symmetry."""
    half = length / 2 + 0.9
    m = math.ceil(half / res)
    g = np.arange(-m, m + 1) * res
    x, z = np.meshgrid(g, g)
    t = math.pi * k / BOAT_ANGLES
    u, v = x * math.cos(t) + z * math.sin(t), z * math.cos(t) - x * math.sin(t)

    def hull(grow: float) -> np.ndarray:
        a, b = length / 2 + grow, length * BOAT_WIDE / 2 + grow
        return (np.abs(u) < a) & (np.abs(v) < b * (1.0 - np.abs(u / a) ** 2.6))

    inside, ring = hull(0.0), hull(0.75) & ~hull(0.15)
    look = inside | ring
    w = np.where(inside, 1.0, 0.0)
    w = np.where(look, w - w[look].mean(), 0.0)
    return (w / np.linalg.norm(w)).astype(np.float32), look.astype(np.float32)


@functools.lru_cache(maxsize=4)
def _ovals(res: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """All kernels as columns: the (row, column) steps they reach, the kernels, what they look
    at, and their bonus (alike: the longer boat)."""
    m = math.ceil((max(BOAT_LONG) / 2 + 0.9) / res)
    n = len(BOAT_LONG) * BOAT_ANGLES
    kers, looks = np.zeros((2, 2 * m + 1, 2 * m + 1, n), np.float32)
    for i in range(n):
        ker, look = _oval(BOAT_LONG[i // BOAT_ANGLES], i % BOAT_ANGLES, res)
        s = slice(m - ker.shape[0] // 2, m + ker.shape[0] // 2 + 1)
        kers[s, s, i], looks[s, s, i] = ker, look
    used = looks.any(axis=2)
    bonus = 1.0 + 0.02 * (np.arange(n) // BOAT_ANGLES)
    return np.argwhere(used) - m, kers[used], looks[used], bonus.astype(np.float32)


def _fit(img: np.ndarray, at: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray]:
    """The best correlation with a boat centred on each of the pixels `at` (N, 2), and which
    boat it is (index of `BOAT_LONG` * BOAT_ANGLES + direction)."""
    step, ker, look, bonus = _ovals(res)
    m = int(np.abs(step).max())
    img = np.pad(img.astype(np.float32), m)
    flat, wide = img.ravel(), img.shape[1]
    base = (at[:, 0] + m) * wide + at[:, 1] + m
    reach = step[:, 0] * wide + step[:, 1]
    count = look.sum(axis=0)
    best, what = np.empty(len(at), np.float32), np.empty(len(at), np.int32)
    for n in range(0, len(at), 2048):
        p = flat[base[n : n + 2048, None] + reach[None, :]]
        s1 = p @ look
        var = np.maximum((p * p) @ look - s1 * s1 / count, count * 80.0)  # flat: no boat
        r = (p @ ker) / np.sqrt(var) * bonus
        k = np.argmax(r, axis=1)
        best[n : n + 2048], what[n : n + 2048] = r[np.arange(len(r)), k], k
    return best, what


def _peaks(img: np.ndarray, maybe: np.ndarray, least: float, res: float):
    """(best, what) as `_fit` for every pixel near a boat's middle, -1 elsewhere. First at half
    the sharpness, then round the good places only."""
    best = np.full(img.shape, -1.0, np.float32)
    what = np.zeros(img.shape, np.int32)
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    half = img[:h, :w].reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))
    some = maybe[:h, :w].reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))
    at = np.argwhere(ndimage.binary_dilation(some))
    rough = np.full(half.shape, -1.0, np.float32)
    rough[at[:, 0], at[:, 1]] = _fit(half, at, 2 * res)[0]
    top = (rough > least - ROUGH) & (rough >= ndimage.maximum_filter(rough, 3))
    near = np.zeros(img.shape, bool)
    near[:h, :w] = np.kron(top, np.ones((2, 2), bool))
    at = np.argwhere(ndimage.binary_dilation(near, np.ones((3, 3), bool)))
    if len(at):
        best[at[:, 0], at[:, 1]], what[at[:, 0], at[:, 1]] = _fit(img, at, res)
    return best, what


def _mostly(m: np.ndarray, k: int) -> np.ndarray:
    """Is most of the `k` x `k` pixels round each pixel in `m`? (The median of a picture is over
    a threshold where most of its pixels are.)"""
    n = m.astype(np.uint8)
    for axis in (0, 1):  # counts of up to `k` * `k`, by differences of running sums
        c = np.cumsum(np.pad(n, [(k // 2 + 1, k // 2) if a == axis else (0, 0) for a in (0, 1)],
                             mode="edge"), axis=axis, dtype=np.int32)  # fmt: skip
        n = c[k:] - c[:-k] if axis == 0 else c[:, k:] - c[:, :-k]
    return n > k * k // 2


def _medians(a: np.ndarray, rows: np.ndarray, cols: np.ndarray, k: int) -> np.ndarray:
    """The median of the `k` x `k` pixels round some pixels of `a`."""
    a = np.pad(a, k // 2, mode="edge")
    g = np.arange(k)
    near = (g[:, None] * a.shape[1] + g[None, :]).ravel()
    return np.median(a.ravel()[(rows * a.shape[1] + cols)[:, None] + near[None, :]], axis=1)


def _ends(lum: np.ndarray, r: int, c: int, t: float, long: float, res: float) -> float:
    """How much lighter a boat's middle is than the lighter of the two places past its ends."""
    along = np.array([math.sin(t), math.cos(t)]) / res  # rows, columns
    side = np.array([math.cos(t), -math.sin(t)]) / res
    wide = np.linspace(-0.3, 0.3, 5) * long * BOAT_WIDE

    def seen(far: np.ndarray) -> float:
        q = np.array([r, c]) + far[:, None, None] * along + wide[None, :, None] * side
        q = np.clip(np.rint(q).astype(int), 0, np.array(lum.shape) - 1)
        return float(np.median(lum[q[..., 0], q[..., 1]]))

    past = long / 2 + np.array([0.3, 0.6, 0.9])
    return seen(np.linspace(-0.3, 0.3, 9) * long) - max(seen(past), seen(-past))


def boats_seen(aerial, zone: shapely.Geometry, *, water: bool = False,
               off: shapely.Geometry | None = None, res: float = BOAT_RES_M,
               near: shapely.Geometry | None = None,
               late: Callable[[], bool] = lambda: False) -> list[SeenBoat]:  # fmt: skip
    """The boats the photo shows in `zone`; none touching `off` (buildings, roads, docks); the
    squares nearest `near` first, until it is `late`."""
    out: list[SeenBoat] = []
    least = BOAT_SCORE_WATER if water else BOAT_SCORE
    for px, ox, oz, core in _tiles(aerial, zone, res, near, late):
        here = _within(zone, px.shape, ox, oz, res)
        if off is not None and not off.is_empty:
            here &= ~_within(off, px.shape, ox, oz, res)
        lum = np.minimum(px[..., :3].mean(axis=2), 215.0)
        cover = np.maximum(px[..., 1], px[..., 2]) - px[..., 0]
        bright = BOAT_LIGHT_WATER if water else BOAT_LIGHT
        # Only the part of the square with something light or coloured in it.
        rr, cc = np.nonzero(here & ((lum > bright) | (cover > BOAT_BLUE)))
        if len(rr) * res * res < 4.0:
            continue
        pad = math.ceil((max(BOAT_LONG) / 2 + 1.0) / res)
        r0, c0 = max(rr.min() - pad, 0) // 4 * 4, max(cc.min() - pad, 0) // 4 * 4
        cut = (slice(r0, (rr.max() + pad) // 4 * 4 + 4), slice(c0, (cc.max() + pad) // 4 * 4 + 4))
        px, here, lum, cover = px[cut], here[cut], lum[cut], cover[cut]
        ox, oz = ox + c0 * res, oz + r0 * res
        k3 = max(3, round(1.2 / res)) | 1
        around = ndimage.percentile_filter(lum[::4, ::4], 30, size=max(3, round(7.0 / res / 4)))
        around = np.kron(around, np.ones((4, 4), np.float32))[: lum.shape[0], : lum.shape[1]]
        ndvi = (px[..., 3] - px[..., 0]) / (px[..., 3] + px[..., 0] + 1.0)
        lit = here & _mostly(lum > bright, k3)
        rr, cc = np.nonzero(lit)
        lit[rr, cc] = _medians(lum, rr, cc, k3) > around[rr, cc] + BOAT_STEP
        if water:  # new planks are as light as a boat, and yellow
            lit &= _mostly(px[..., 0] - px[..., 2] < 24.0, k3)
        maybe = lit | (here & _mostly((cover > BOAT_BLUE) & (ndvi < 0.12), k3))
        if maybe.sum() * res * res < 6.0:
            continue
        best, what = _peaks(lum - float(lum[maybe].mean()), maybe, least, res)
        ok = maybe & (best > least)
        ok &= best >= ndimage.maximum_filter(best, 5)
        rows, cols = np.nonzero(ok)
        got: list[tuple[SeenBoat, shapely.Polygon]] = []
        for q in np.argsort(-best[rows, cols]).tolist():
            r, c = int(rows[q]), int(cols[q])
            i, k = divmod(int(what[r, c]), BOAT_ANGLES)
            x, z = ox + (c + 0.5) * res, oz + (r + 0.5) * res
            long, t = BOAT_LONG[i], math.pi * k / BOAT_ANGLES
            slim = oriented(x, z, t, long * 0.86, long * BOAT_WIDE * 0.72)
            if any(slim.intersects(o) for _, o in got):
                continue
            win = px[max(r - 2, 0) : r + 3, max(c - 2, 0) : c + 3, :3]
            rgb = tuple(int(v) for v in np.median(win.reshape(-1, 3), axis=0))
            ends = _ends(lum, r, c, t, long, res)
            got.append((SeenBoat(x, z, t, long, rgb, float(best[r, c]), ends), slim))
        out += [b for b, _ in got if core.contains(shapely.Point(b.x, b.z))]
    while not water and out:
        at = np.array([[b.x, b.z] for b in out])
        plain = np.array([b.ends > BOAT_ENDS for b in out])
        by = cKDTree(at).query_ball_point(at, YARD_M)
        keep = [b for b, q, p in zip(out, by, plain, strict=True)
                if plain[q].sum() - p >= YARD_BOATS]  # fmt: skip
        if len(keep) == len(out):
            break
        out = keep
    return out
