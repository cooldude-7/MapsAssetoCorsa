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

Both work on squares of `TILE_M`, so a harbour of any size takes little memory.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import fft, ndimage, sparse
from scipy.spatial import cKDTree

from driftmaps.parallel import on_threads

__all__ = ["Bar", "SeenBoat", "boats_seen", "docks_seen"]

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
BOAT_LIGHT = 150.0  # brightness of its middle (0..255); concrete and planks are 110 to 140 ...
BOAT_LIGHT_WATER = 160.0
BOAT_BLUE = 32.0  # ... or a blue or green cover: this much more of it than of red
BOAT_STEP = 26.0  # lighter than what is around it by this much
YARD_BOATS, YARD_M = 4, 18.0  # on land boats stand together: this many others this close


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

    def footprint(self, wide: float = BOAT_WIDE) -> shapely.Polygon:
        return oriented(self.x, self.z, self.angle, self.length, self.length * wide)


def oriented(x: float, z: float, angle: float, long: float, wide: float) -> shapely.Polygon:
    c, s = math.cos(angle), math.sin(angle)
    return shapely.Polygon([(x + c * u - s * v, z + s * u + c * v) for u, v in (
        (-long / 2, -wide / 2), (long / 2, -wide / 2), (long / 2, wide / 2),
        (-long / 2, wide / 2))])  # fmt: skip


def _tiles(aerial, zone: shapely.Geometry, res: float) -> Iterator[tuple]:
    """(pixels (H, W, 4) float, x0, z0, core box) of the squares that cover `zone`."""
    if aerial is None or zone.is_empty:
        return
    shapely.prepare(zone)
    x0, z0, x1, z1 = zone.bounds
    size = TILE_M + 2 * TILE_PAD_M
    px = round(size / res)
    cores = [shapely.box(i * TILE_M, j * TILE_M, (i + 1) * TILE_M, (j + 1) * TILE_M)
             for i in range(math.floor(x0 / TILE_M), math.floor(x1 / TILE_M) + 1)
             for j in range(math.floor(z0 / TILE_M), math.floor(z1 / TILE_M) + 1)]  # fmt: skip
    cores = [c for c in cores if zone.intersects(c)]
    if cores and hasattr(aerial, "prefetch"):  # the photos of all squares at once
        g = np.linspace(-TILE_PAD_M, TILE_M + TILE_PAD_M, 7)
        at = np.array([c.bounds[:2] for c in cores])[:, None, :]
        aerial.prefetch((at + np.array([(a, b) for a in g for b in g])).reshape(-1, 2), res)
    for core in cores:
        ox, oz = core.bounds[0] - TILE_PAD_M, core.bounds[1] - TILE_PAD_M
        try:
            img = aerial.square(ox, oz, size, px)
        except Exception:  # noqa: BLE001 - any photo failure means "no photo"
            img = None
        if img is not None:
            yield img.astype(np.float32), ox, oz, core


def _within(zone: shapely.Geometry, shape, ox: float, oz: float, res: float) -> np.ndarray:
    gx, gz = np.meshgrid(ox + (np.arange(shape[1]) + 0.5) * res,
                         oz + (np.arange(shape[0]) + 0.5) * res)  # fmt: skip
    zone = shapely.clip_by_rect(zone, ox, oz, ox + shape[1] * res, oz + shape[0] * res)
    out = np.zeros(shape[:2], bool)
    if not zone.is_empty:  # only the rows and columns it reaches
        x0, z0, x1, z1 = zone.bounds
        c = slice(max(0, int((x0 - ox) / res) - 1), int((x1 - ox) / res) + 2)
        r = slice(max(0, int((z0 - oz) / res) - 1), int((z1 - oz) / res) + 2)
        out[r, c] = shapely.contains_xy(zone, gx[r, c], gz[r, c])
    return out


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


def _run_along(p: np.ndarray, k: int, res: float) -> tuple[float, int, float, float, float]:
    """(length, direction, across, from, to) of the longest straight run of the points `p` in
    direction `k`."""
    t = math.pi * k / ANGLES
    u = p[:, 0] * math.cos(t) + p[:, 1] * math.sin(t)
    v = np.floor((p[:, 1] * math.cos(t) - p[:, 0] * math.sin(t)) / 0.4)
    o = np.lexsort((u, v))
    us, vs = u[o], v[o]
    cut = np.flatnonzero((np.diff(vs) != 0) | (np.diff(us) > 3.5 * res)) + 1
    s = np.concatenate([[0], cut])
    e = np.concatenate([cut, [len(us)]]) - 1
    ln = us[e] - us[s]
    # A run must be full of pixels, not a row of dots.
    ln = np.where((e - s + 1) * res * res >= 0.55 * ln * 0.4, ln, 0.0)
    i = int(np.argmax(ln))
    return (float(ln[i]), k, float((vs[s[i]] + 0.5) * 0.4), float(us[s[i]]), float(us[e[i]]))


def _bars(p: np.ndarray, res: float, most: int = 200) -> list[Bar]:
    """The straight bars that make up the points of one dock (XZ pixel centres)."""
    out: list[Bar] = []
    # Taking pixels away only makes runs shorter: a direction is looked at again only when the
    # length it had before is the longest of all.
    looked = [-1] * ANGLES
    runs: list = [(math.inf, k, 0.0, 0.0, 0.0) for k in range(ANGLES)]
    turn = 0
    while len(p) * res * res > 1.2 and turn < most:
        while True:
            top = max(runs)
            if looked[top[1]] == turn:
                break
            runs[top[1]] = _run_along(p, top[1], res)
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
        p = p[~gone]
    return out


def docks_seen(aerial, water: shapely.Geometry, boats: shapely.Geometry | None = None,
               res: float = RES_M) -> list[Bar]:  # fmt: skip
    """The straight docks the photo shows on `water`, without what lies in `boats`."""
    inner = water.buffer(-0.5)
    pts = []
    for px, ox, oz, core in _tiles(aerial, inner, res):
        m = _solid_on_water(px, _within(inner, px.shape, ox, oz, res))
        if boats is not None and not boats.is_empty:
            m &= ~_within(boats, px.shape, ox, oz, res)
        k = max(3, round(DOCK_WIDE_M / res))
        m &= ~ndimage.binary_dilation(ndimage.binary_opening(m, np.ones((k, k))), iterations=3)
        rows, cols = np.nonzero(m & _within(core, px.shape, ox, oz, res))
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
            out += _bars(q, res)
    return _joined(out)


def _joined(bars: list[Bar]) -> list[Bar]:
    """Bars with a gap (a shadow, a boat across them) made one again: in line, end to end."""
    bars = sorted(bars, key=lambda b: -b.length)
    done: list[Bar] = []
    while bars:
        a = bars.pop(0)
        for i, b in enumerate(bars):
            d = (np.array(a.b) - a.a) / a.length
            n = np.array([-d[1], d[0]])
            q = np.array([b.a, b.b]) - a.a
            u, v = q @ d, q @ n
            gap = max(float(u.min()) - a.length, -float(u.max()))
            if np.abs(v).max() < 0.7 and gap < 1.6 and abs(a.width - b.width) < 1.2:
                lo, hi = min(0.0, float(u.min())), max(a.length, float(u.max()))
                p, q2 = np.array(a.a) + d * lo, np.array(a.a) + d * hi
                bars[i] = Bar(tuple(p.tolist()), tuple(q2.tolist()), max(a.width, b.width))
                bars.sort(key=lambda s: -s.length)
                break
        else:
            done.append(a)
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


def _fit(img: np.ndarray, res: float) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: the best correlation with a boat centred there, and which boat it is
    (index of `BOAT_LONG` * BOAT_ANGLES + direction)."""
    h, w = img.shape
    pad = math.ceil((max(BOAT_LONG) / 2 + 1.0) / res) * 2 + 1
    size = (fft.next_fast_len(h + pad, True), fft.next_fast_len(w + pad, True))
    img = img.astype(np.float32)
    f1, f2 = fft.rfft2(img, size), fft.rfft2(img * img, size)
    best = np.full(img.shape, -1.0, np.float32)
    what = np.zeros(img.shape, np.int32)

    def one(n: int) -> tuple[int, np.ndarray]:
        i, k = divmod(n, BOAT_ANGLES)
        ker, look = _oval(BOAT_LONG[i], k, res)
        m, count = ker.shape[0] // 2, float(look.sum())
        fk, fl = np.conj(fft.rfft2(ker, size)), np.conj(fft.rfft2(look, size))

        def corr(f: np.ndarray) -> np.ndarray:  # the kernel's middle back on the pixel
            return np.roll(fft.irfft2(f, size), (m, m), axis=(0, 1))[:h, :w]

        s1 = corr(f1 * fl)
        var = np.maximum(corr(f2 * fl) - s1 * s1 / count, count * 80.0)  # flat: no boat
        return n, corr(f1 * fk) / np.sqrt(var) * (1.0 + 0.02 * i)  # alike: the longer one

    todo = range(len(BOAT_LONG) * BOAT_ANGLES)
    for lot in np.array_split(todo, 12):
        for n, r in on_threads(one, lot.tolist()):
            up = r > best
            best[up] = r[up]
            what[up] = n
    return best, what


def boats_seen(aerial, zone: shapely.Geometry, *, water: bool = False,
               off: shapely.Geometry | None = None, res: float = BOAT_RES_M
               ) -> list[SeenBoat]:  # fmt: skip
    """The boats the photo shows in `zone`; none touching `off` (buildings, roads, docks)."""
    out: list[SeenBoat] = []
    least = BOAT_SCORE_WATER if water else BOAT_SCORE
    for px, ox, oz, core in _tiles(aerial, zone, res):
        lum = np.minimum(px[..., :3].mean(axis=2), 215.0)
        here = _within(zone, px.shape, ox, oz, res)
        if off is not None and not off.is_empty:
            here &= ~_within(off, px.shape, ox, oz, res)
        k3 = max(3, round(1.2 / res)) | 1
        light = ndimage.median_filter(lum, k3)
        around = ndimage.percentile_filter(lum[::4, ::4], 30, size=max(3, round(7.0 / res / 4)))
        around = np.kron(around, np.ones((4, 4), np.float32))[: lum.shape[0], : lum.shape[1]]
        cover = np.maximum(px[..., 1], px[..., 2]) - px[..., 0]
        ndvi = (px[..., 3] - px[..., 0]) / (px[..., 3] + px[..., 0] + 1.0)
        cover = ndimage.median_filter(np.where(ndvi < 0.12, cover, -99.0), k3)
        lit = (light > (BOAT_LIGHT_WATER if water else BOAT_LIGHT)) & (light > around + BOAT_STEP)
        if water:  # new planks are as light as a boat, and yellow
            lit &= ndimage.median_filter(px[..., 0] - px[..., 2], k3) < 24.0
        maybe = here & (lit | (cover > BOAT_BLUE))
        if maybe.sum() * res * res < 6.0:
            continue
        # The slow part only round the places that may be a boat's middle.
        pad = math.ceil((max(BOAT_LONG) / 2 + 1.0) / res)
        rr, cc = (np.flatnonzero(maybe.any(axis=ax)) for ax in (1, 0))
        cut = (slice(max(rr[0] - pad, 0), rr[-1] + pad), slice(max(cc[0] - pad, 0), cc[-1] + pad))
        best = np.full(lum.shape, -1.0, np.float32)
        what = np.zeros(lum.shape, np.int32)
        best[cut], what[cut] = _fit(lum[cut] - float(lum[cut].mean()), res)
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
            got.append((SeenBoat(x, z, t, long, rgb, float(best[r, c])), slim))
        out += [b for b, _ in got if core.contains(shapely.Point(b.x, b.z))]
    while not water and out:
        at = np.array([[b.x, b.z] for b in out])
        near = [len(q) - 1 for q in cKDTree(at).query_ball_point(at, YARD_M)]
        keep = [b for b, n in zip(out, near, strict=True) if n >= YARD_BOATS]
        if len(keep) == len(out):
            break
        out = keep
    return out
