"""The aerial photo on the ground: draped terrain textures, the summer colour fix, roof colours
and the photo-measured road edges.

**Fetching**: the photo comes in blocks of at most 2048 px and 1.64 km on a fixed Web Mercator
grid per level (0.2, 0.4, 0.8, 2.4 and 4.8 ground metres per pixel at 43.5 N; the server fails
on wider requests); one request per block, the same
requests build after build, so the cache answers them), downloaded four at a time; textures
and samples are cut from the coarsest level at least as sharp as they need.

**Bands and resolution** (`AerialOptions.quality`): the terrain's triangles are split by their
distance beyond the route's footprint into band A (within `NEAR_A_M`, 40 m), band B (the rest
of the physical near terrain, to `TerrainOptions.near_m`, 150 m) and band C (the far terrain).
Bands A and B are cut into rectangles along the route (A: both sides together; B: one per
side), band C into squares of the XZ grid; every tile gets its own texture (BC1 DDS with
mips, power-of-two sides) covering its triangles, with planar UVs in the tile's frame (u
along the route, v across it). Lengths and pixels per length:

| quality | A (to 40 m)               | B (to 150 m)              | C (far)                   |
|---------|---------------------------|---------------------------|---------------------------|
| normal  | 102.4 m, 256 px: 0.4 m/px | 204.8 m, 256 px: 0.8 m/px | 614.4 m, 128 px: 4.8 m/px |
| high    | 102.4 m, 512 px: 0.2 m/px | 204.8 m, 512 px: 0.4 m/px | 614.4 m, 256 px: 2.4 m/px |

(ASSUMED trade-off: the user asked for about 0.3-0.5 m/px near the road out to about 150 m
and a size budget; "normal" keeps 0.4 m within 40 m of the road, where a driver looks, and
halves it beyond; "high" is at or under 0.4 m out to 150 m.) The road surfaces keep their own
asphalt and markings: the terrain has holes under them. Where the map's road is a few metres
off the photo's, the photo's road would show beside the built one: road-coloured pixels
within 4 m of the built pavement take the colour of the ground around them (`erase_ghosts`).
Physics stay as before: the meshes keep their `1GRASS_t` / `1DIRT_t` names (slope rule)
whatever the photo shows.

**Detail up close**: the near bands use Kunos' `ksMultilayer` shader: `txDiffuse` is the photo,
`txMask` (a 64 px mask per tile from the photo's classes: green -> grass, brown -> dirt, grey
-> gravel and concrete) blends three tiling detail textures (`txDetailR/G/B`, the grass, dirt
and gravel textures turned into neutral-grey luminance, mean 128) over it, `magicMult` 2 brings
the product back to the photo's brightness. ASSUMED: the shader multiplies the photo by the
masked detail (CM's track bakery reads exactly these slots, docs/research/ac_format.md §5);
`AerialOptions.detail=False` builds plain `ksPerPixel` photo tiles. kn5view shows `txDiffuse`
only.

**Colour fix** (`summer_colours`): the photos are leaf-off spring. Vegetation is found by the
near-infrared band (NDVI = (NIR - R) / (NIR + R)): a weight rising from NDVI 0.08 to 0.30
shifts the pixel's chroma towards summer grass at the same luminance (4 % lighter). Pavement,
roofs, water and bare fields have low NDVI and keep their colour. `colours="as_is"` skips it.

**Roof colours** (`roof_styles`): each building's median photo colour inside its footprint
shrunk by 1 m picks the nearest pitched roof style of the building atlas (flat roofs keep the
membrane).

**Road edges** (`EdgeFix`, `edge_offset`): across every built road, every metre, the photo is
sampled every 0.2 m from the centreline out; the asphalt is the colour of the road's first
1.2 m (low NDVI, unsaturated, markings aside) and its edge is where at least 0.6 m of clearly
different ground begins: vegetation (NDVI > 0.22) or concrete curbs, gutters, sidewalks and
gravel shoulders (much brighter than the asphalt), with asphalt over at least 75 % of the way
there (trees, shadows and cars over the road leave it unmeasured). Edges are smoothed (median
over 15 m, at least 60 % of the stations measured) and compared with the model's asphalt edge.
Only where both sides are clear: the width changes by their mean correction and the centre
moves by half their difference (the orthophoto is surveyed; OSM traces are often off by a
few metres, 3 m on No 2 Side Road), each edge by at most `MAX_EDGE_MOVE_M` (2 m) and the
centre by at most 2 m, never at junctions (the side roads meet the route's OSM nodes; the
shift fades in from 10 to 40 m away). Where the photo hides an edge the street goes on as it
was, and swings that are short and smaller than a lane are not built (`geometry.steady`);
corrections under 0.3 m are dropped, the rest averaged over 25 m. The
median offset is reported (`photo_offset_m`); above 3 m the photo is not used for edges.
Side roads take one width correction per piece
(their median), which moves divided-road medians with their carriageways (the median is the
ground between them) and turn-lane flares with the route's stations. Unclear photos keep the
map's geometry. Boulevard widths and channelizing islands are not changed.
"""

from __future__ import annotations

import copy
import functools
import math
import queue
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from driftmaps.geo.aerial import AerialError, AerialSource, to_mercator
from driftmaps.geo.project import LocalProjection
from driftmaps.geometry.steady import steady_edge
from driftmaps.parallel import on_threads
from driftmaps.rows import unique_rows

__all__ = [
    "AerialGround",
    "AerialOptions",
    "EdgeFix",
    "LEVELS",
    "classify",
    "roof_styles",
    "summer_colours",
]

NEAR_A_M = 40.0
LEVELS = {  # band -> (tile length in metres, texture px along it: the resolution)
    "normal": {"A": (102.4, 256), "B": (204.8, 256), "C": (614.4, 128)},
    "high": {"A": (102.4, 512), "B": (204.8, 512), "C": (614.4, 256)},
}
# Fetching: the ImageServer answers a 2048 px request about as fast as a 512 px one (8 s vs
# 17 s measured 2026-12-15): the photo comes in blocks of BLOCK_PX on a fixed Web Mercator grid
# per level (ground metres per pixel at 43.5 N; the same URLs build after build, so the cache
# serves them), cut into terrain textures and samples from there.
BLOCK_PX = 2048
BLOCK_LEVELS = (0.2, 0.4, 0.8, 2.4, 4.8)
# The server gives up (HTTP 500 after 60 s) on wide requests (13.5 km); 2.3 km of Web Mercator
# (1.6 km of ground) took 29 s: coarse levels get fewer pixels per block instead.
MERC_NEAR_M, MERC_MANY = 400.0, 200  # so near and so many points go through a polynomial
MAX_BLOCK_GROUND_M = 1640.0
GROUND_PER_MERC = math.cos(math.radians(43.5))
PATIENCE_S = 1200.0  # longest wait for all photos of a build together
MAX_BLOCKS = 10  # decoded blocks kept in memory (16 MB each)
MASK_PX = 64
DETAIL_M = {"grass": 4.0, "dirt": 3.0, "gravel": 2.0}  # detail texture repeat
MAX_EDGE_MOVE_M = 2.0
MAX_SHIFT_M = 2.0
MIN_FIX_M = 0.3
MAX_BIAS_M = 3.0  # a median offset larger than this: a wrong match, the photo is not used
JUNCTION_FADE_M = 40.0
COVER_WINDOW_M, COVER_LEAST = 120.0, 0.12  # fewer clear stations around: a chance reading


@dataclass(frozen=True)
class AerialOptions:
    quality: str = "normal"  # "off" | "normal" | "high"
    colours: str = "summer"  # "summer" | "as_is"
    detail: bool = True  # ksMultilayer detail near the road
    roofs: bool = True
    edges: bool = True

    @property
    def on(self) -> bool:
        return self.quality in LEVELS


# --------------------------------------------------------------------------------------------
# Pixels
# --------------------------------------------------------------------------------------------


def _smoothstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


SHADE = 200.0  # (red and infrared together; a street in the sun 260, in the shade 110)


def leafiness(px: np.ndarray) -> np.ndarray:
    """(N,) how green the ground is, from (N, 4) red, green, blue and infrared, 0-255: the NDVI,
    pavement 0.04-0.11 and a lawn 0.15-0.5. What the haze adds is most of what the photo has of
    a shadow, and of asphalt in a tree's shade it made a lawn; so there the infrared has to be
    more by itself."""
    px = np.asarray(px, float)
    if px.shape[1] < 4:
        return np.full(len(px), np.nan)
    return (px[:, 3] - px[:, 0]) / np.maximum(px[:, 3] + px[:, 0], SHADE)


def _ndvi(rgbn: np.ndarray) -> np.ndarray:
    f = rgbn.astype(np.float32) / 255.0
    return (f[..., 3] - f[..., 0]) / (f[..., 3] + f[..., 0] + 1e-3)


# A lawn in street photos of the test routes beside the same road: (88, 106, 51).
SUMMER = np.array([0.85, 1.03, 0.52], np.float32)
SUMMER = SUMMER / float(SUMMER @ np.array([0.30, 0.59, 0.11], np.float32))  # unit luminance


def summer_colours(rgbn: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """(…, 4) R, G, B, NIR uint8 -> (…, 3) uint8 with dormant vegetation turned summer green
    (module notes)."""
    f = rgbn[..., :3].astype(np.float32) / 255.0
    w = _smoothstep(0.08, 0.30, _ndvi(rgbn))[..., None] * strength
    lum = (f @ np.array([0.30, 0.59, 0.11], np.float32))[..., None]
    target = lum * 1.04 * SUMMER
    out = f * (1 - w) + target * w
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


PAVE, VEG, UNCLEAR = 0, 1, 2


def classify(rgbn: np.ndarray) -> np.ndarray:
    """Per pixel PAVE / VEG / UNCLEAR (module notes, "Road edges")."""
    f = rgbn.astype(np.float32) / 255.0
    ndvi = _ndvi(rgbn)
    rgb = f[..., :3]
    lum = rgb @ np.array([0.30, 0.59, 0.11], np.float32)
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    sat = (mx - mn) / (mx + 1e-3)
    out = np.full(ndvi.shape, UNCLEAR, np.int8)
    out[(ndvi < 0.10) & (sat < 0.25) & (lum > 0.10) & (lum < 0.9)] = PAVE
    out[ndvi > 0.22] = VEG
    return out


def _mask(rgbn: np.ndarray) -> np.ndarray:
    """(px, px, 4) detail weights R grass, G dirt, B gravel/concrete, A none (sum 255)."""
    ndvi = _ndvi(rgbn)
    f = rgbn[..., :3].astype(np.float32)
    mx, mn = f.max(axis=-1), f.min(axis=-1)
    sat = (mx - mn) / (mx + 1.0)
    grass = _smoothstep(0.10, 0.28, ndvi)
    grey = (1 - grass) * (1 - _smoothstep(0.10, 0.22, sat))
    dirt = np.clip(1 - grass - grey, 0.0, 1.0)
    w = np.stack([grass, dirt, grey], axis=-1)
    w /= np.maximum(w.sum(axis=-1, keepdims=True), 1e-6)
    out = np.zeros(rgbn.shape[:2] + (4,), np.uint8)
    out[..., :3] = np.rint(w * 255.0)
    return out


# --------------------------------------------------------------------------------------------
# Photo access in the AC XZ plane
# --------------------------------------------------------------------------------------------


class AerialGround:
    """The photo of one build in AC XZ (module notes, "Fetching"). Fetch errors never raise:
    a square without imagery is None, a sample NaN; `failed` counts blocks without imagery."""

    def __init__(self, source: AerialSource, projection: LocalProjection,
                 options: AerialOptions | None = None, threads: int = 4) -> None:  # fmt: skip
        self.src = source
        self.proj = projection
        self.o = options or AerialOptions()
        self.threads = threads
        self.failed = 0
        self.waited = 0.0  # seconds spent on downloads (`_waited`)
        self._blocks: OrderedDict[tuple[float, int, int], np.ndarray | None] = OrderedDict()
        self._lock = threading.Lock()
        self._busy: dict[tuple[float, int, int], threading.Event] = {}  # being read right now
        self.probe_res = 0.2 if self.o.quality == "high" else 0.4

    def __getstate__(self) -> dict:
        """For another process: without the blocks, which it reads from the cache itself."""
        keep = {k: v for k, v in self.__dict__.items() if k not in ("_lock", "_busy", "_blocks")}
        src = keep["src"] = copy.copy(self.src)
        src.notify = None
        return keep

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._blocks, self._lock, self._busy = OrderedDict(), threading.Lock(), {}

    # -- blocks -----------------------------------------------------------------------------

    @staticmethod
    def level(res: float) -> float:
        """The coarsest block level at least as sharp as `res` metres per pixel."""
        ok = [lv for lv in BLOCK_LEVELS if lv <= res * 1.05]
        return max(ok) if ok else BLOCK_LEVELS[0]

    @staticmethod
    def block_px(level: float) -> int:
        return int(min(BLOCK_PX, 32 * round(MAX_BLOCK_GROUND_M / level / 32)))

    @staticmethod
    def _extent(level: float) -> float:
        return AerialGround.block_px(level) * level / GROUND_PER_MERC

    def _merc(self, xz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if xz.ndim == 2 and len(xz) > MERC_MANY:
            lo, hi = xz.min(axis=0), xz.max(axis=0)
            if (hi - lo).max() < MERC_NEAR_M:
                return self._merc_near(xz, 0.5 * (lo + hi))
        lon, lat = self.proj.to_lonlat(xz[..., 0], -xz[..., 1])
        return to_mercator(lon, lat)

    def _merc_near(self, xz: np.ndarray, mid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`_merc` of many points close together, by the cubic through a few round `mid` (the
        same to well under a tenth of a millimetre)."""
        half = 0.5 * MERC_NEAR_M
        c = np.linspace(-1.0, 1.0, 5)
        u, v = (g.ravel() for g in np.meshgrid(c, c))
        to = self._merc(mid + half * np.stack([u, v], axis=1))

        def terms(u, v):
            return (u, v, u * u, u * v, v * v, u**3, u * u * v, u * v * v, v**3)

        a = np.stack([np.ones_like(u), *terms(u, v)], axis=1)
        at = (xz - mid) / half
        x, z = at[:, 0], at[:, 1]
        out = []
        for m in to:
            k = np.linalg.lstsq(a, m - m[12], rcond=None)[0]
            out.append(m[12] + k[0]
                       + x * (k[1] + x * (k[3] + x * k[6]) + z * (k[4] + x * k[7] + z * k[8]))
                       + z * (k[2] + z * (k[5] + z * k[9])))  # fmt: skip
        return out[0], out[1]

    def _merc_grid(self, r: Rect, cu: np.ndarray, cv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`_merc` of the rectangle's grid `cu` x `cv`, row by row: exact at a few nodes, the
        polynomial through them between (the same to well under a micrometre)."""
        k = 6
        node = np.cos(np.pi * (np.arange(k) + 0.5) / k)  # Chebyshev nodes in [-1, 1]

        def basis(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            mid, half = 0.5 * (c[0] + c[-1]), max(0.5 * abs(c[-1] - c[0]), 1e-6)
            t = (c - mid) / half
            b = [np.prod([(t - node[j]) / (node[i] - node[j]) for j in range(k) if j != i], axis=0)
                 for i in range(k)]  # fmt: skip
            return mid + half * node, np.stack(b, axis=1)

        (nu, bu), (nv, bv) = basis(cu), basis(cv)
        gu, gv = np.meshgrid(nu, nv)
        at = r.o + gu[..., None] * r.t + gv[..., None] * r.n
        out = []
        for m in self._merc(at):  # (about its middle: no digits lost in the sum)
            m0 = m[0, 0]
            out.append((bv @ (m - m0) @ bu.T + m0).ravel())
        return out[0], out[1]

    def _keys(self, xz: np.ndarray, level: float) -> np.ndarray:
        mx, my = self._merc(np.asarray(xz, float).reshape(-1, 2))
        e = self._extent(level)
        return unique_rows(np.stack([np.floor(mx / e), np.floor(my / e)], 1).astype(np.int64))

    def _bbox(self, level: float, bx: int, by: int) -> tuple[float, float, float, float]:
        e = self._extent(level)
        return bx * e, by * e, (bx + 1) * e, (by + 1) * e

    def _get(self, level: float, bx: int, by: int) -> np.ndarray | None:
        key = (level, bx, by)
        while True:
            with self._lock:
                if key in self._blocks:
                    self._blocks.move_to_end(key)
                    return self._blocks[key]
                other = self._busy.get(key)
                if other is None:
                    self._busy[key] = threading.Event()
                    break
            other.wait()  # another thread reads this block: take its copy
        try:
            img = self._read(level, bx, by)
            with self._lock:
                self._blocks[key] = img
                while len(self._blocks) > MAX_BLOCKS:
                    self._blocks.popitem(last=False)
            return img
        finally:
            with self._lock:
                self._busy.pop(key).set()

    def _read(self, level: float, bx: int, by: int) -> np.ndarray | None:
        asked, t0 = self.src.requests + self.src.failures, time.monotonic()
        try:
            px = self.block_px(level)
            img = self.src.fetch(self._bbox(level, bx, by), px, px)
        except AerialError:
            img = None
            self.failed += 1
        if self.src.requests + self.src.failures != asked:  # not from the cache
            self._waited(time.monotonic() - t0)
        return img

    def prefetch(self, xz: np.ndarray, res: float) -> None:
        """Download (into the cache) the blocks under these XZ points, in parallel."""
        level = self.level(res)
        keys = [tuple(k) for k in self._keys(xz, level).tolist()]
        todo = [k for k in keys if (level, *k) not in self._blocks]
        if len(todo) < 2 or self.src.cache is None:
            return
        self.prefetch_within([(xz, res)], PATIENCE_S)

    def prefetch_within(self, jobs: Sequence[tuple[np.ndarray, float]], budget_s: float,
                        tick: Callable[[int, int], None] | None = None) -> int:  # fmt: skip
        """Download (into the cache) the blocks under many (XZ points, metres per pixel), in
        parallel, for `budget_s` seconds at most: how many had not arrived by then (a late one
        still lands in the cache). `tick(done, all)` tells how far it is."""
        if self.src.cache is None or self.src.offline or self.src.dead:
            return 0
        todo: dict[tuple, int] = {}
        for xz, res in jobs:
            level = self.level(res)
            px = self.block_px(level)
            for k in self._keys(xz, level).tolist():
                box = self._bbox(level, *k)
                if (level, *k) not in self._blocks and not self.src.have(box, px, px):
                    todo[box] = px
        if not todo:
            return 0
        t0 = time.monotonic()
        budget_s = min(budget_s, PATIENCE_S - self.waited)
        work: queue.SimpleQueue = queue.SimpleQueue()
        done: queue.SimpleQueue = queue.SimpleQueue()
        for job in todo.items():
            work.put(job)
        end = t0 + budget_s

        def run() -> None:
            while time.monotonic() < end:
                try:
                    box, px = work.get_nowait()
                except queue.Empty:
                    return
                try:
                    self.src.fetch(box, px, px)
                except Exception:  # noqa: BLE001 - no photo there: the caller does without
                    pass
                done.put(box)

        for _ in range(min(self.threads, len(todo))):  # daemons: a hung one holds nobody up
            threading.Thread(target=run, daemon=True, name="aerial").start()
        got = 0
        while got < len(todo):
            if tick is not None:
                tick(got, len(todo))
            try:  # short waits, so that a cancelled build stops here soon
                done.get(timeout=min(1.0, max(0.0, end - time.monotonic())))
                got += 1
            except queue.Empty:
                if time.monotonic() >= end:
                    break
        self._waited(time.monotonic() - t0)
        return len(todo) - got

    def _waited(self, seconds: float) -> None:
        """Photos may cost a build `PATIENCE_S` of waiting in all, then it goes on without."""
        self.waited += seconds
        if self.waited >= 0.999 * PATIENCE_S:
            self.src.hold = "the aerial photo server is too slow today"

    def sample_at(self, xz: np.ndarray, res: float) -> np.ndarray:
        """(N, 4) float R, G, B, NIR (0-255) at XZ points from the blocks of the level for
        `res` (bilinear); NaN where there is no imagery."""
        xz = np.asarray(xz, float).reshape(-1, 2)
        if not len(xz):
            return np.full((0, 4), np.nan)
        return self._sample(*self._merc(xz), res)

    def _sample(self, mx: np.ndarray, my: np.ndarray, res: float) -> np.ndarray:
        """`sample_at` in Mercator metres."""
        out = np.full((len(mx), 4), np.nan)
        level = self.level(res)
        e = self._extent(level)
        step = e / self.block_px(level)
        bx, by = np.floor(mx / e).astype(np.int64), np.floor(my / e).astype(np.int64)
        keys, inv = unique_rows(np.stack([bx, by], 1), return_inverse=True)

        def fill(n: int) -> None:
            i, j = keys[n].tolist()
            img = self._get(level, i, j)
            if img is None:
                return
            sel = np.flatnonzero(inv == n)
            col = (mx[sel] - i * e) / step - 0.5
            row = ((j + 1) * e - my[sel]) / step - 0.5
            for k in range(4):
                out[sel, k] = map_coordinates(img[..., k], [row, col], order=1, mode="nearest",
                                              output=np.float64)  # fmt: skip

        px = self.block_px(level)
        if len(keys) > 2 and all(self.src.have(self._bbox(level, *k), px, px)
                                 for k in keys.tolist()):  # fmt: skip
            on_threads(fill, range(len(keys)))
        else:  # (downloads one by one: `_waited` adds their times up)
            for n in range(len(keys)):
                fill(n)
        return out

    # -- what the build asks for --------------------------------------------------------------

    def rect(self, r: Rect) -> np.ndarray | None:
        """(ph, pw, 4) uint8 R, G, B, NIR of an oriented rectangle (`Rect`), row 0 at v0,
        column 0 at u0; None without imagery (gaps take the mean colour)."""
        cu = r.u0 + (np.arange(r.pw) + 0.5) * (r.u1 - r.u0) / r.pw
        cv = r.v0 + (np.arange(r.ph) + 0.5) * (r.v1 - r.v0) / r.ph
        v = self._sample(*self._merc_grid(r, cu, cv), r.res)
        bad = ~np.all(np.isfinite(v), axis=1)
        if bad.all():
            return None
        if bad.any():
            v[bad] = np.nanmean(v[~bad], axis=0)
        return np.clip(np.rint(v), 0, 255).astype(np.uint8).reshape(r.ph, r.pw, 4)

    def square(self, x0: float, z0: float, size: float, px: int) -> np.ndarray | None:
        """(px, px, 4) of the XZ square [x0, x0 + size] x [z0, z0 + size], row 0 at z0."""
        return self.rect(Rect.square(x0, z0, size, px))

    def quick_square(self, x0: float, z0: float, size: float, px: int) -> np.ndarray | None:
        """`square` in a tenth of the time, for the many squares a search reads: over a few
        hundred metres the photo's pixels lie straight and evenly under the map's."""
        level = self.level(size / px)
        e, n = self._extent(level), self.block_px(level)
        g = np.array([[x0, z0], [x0 + size, z0], [x0, z0 + size], [x0 + size, z0 + size]])
        mx, my = self._merc(g)
        u, v = mx / e * n, -my / e * n  # in photo pixels, down and to the right
        i0, i1 = math.floor((u.min() - 2) / n), math.floor((u.max() + 2) / n)
        j0, j1 = math.floor((v.min() - 2) / n), math.floor((v.max() + 2) / n)
        c0, r0 = math.floor(u.min()) - 2, math.floor(v.min()) - 2
        out = np.empty((math.ceil(v.max()) + 2 - r0, math.ceil(u.max()) + 2 - c0, 4), np.uint8)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                img = self._get(level, i, -j - 1)
                if img is None:
                    return self.square(x0, z0, size, px)  # it fills the gap
                a, b = max(i * n, c0), min((i + 1) * n, c0 + out.shape[1])
                c, d = max(j * n, r0), min((j + 1) * n, r0 + out.shape[0])
                if a < b and c < d:
                    out[c - r0 : d - r0, a - c0 : b - c0] = img[c - j * n : d - j * n,
                                                                a - i * n : b - i * n]  # fmt: skip
        to = ((u[1] - u[0]) / px, (u[2] - u[0]) / px, u[0] - c0,
              (v[1] - v[0]) / px, (v[2] - v[0]) / px, v[0] - r0)  # fmt: skip
        # ("CMYK": four plain channels; "RGBA" would be weighted with the fourth.)
        im = Image.frombytes("CMYK", out.shape[1::-1], out.tobytes()).transform(
            (px, px), Image.Transform.AFFINE, to, Image.Resampling.BILINEAR)  # fmt: skip
        return np.asarray(im)

    def rects(self, jobs: Sequence[Rect]) -> list[np.ndarray | None]:
        """Many rectangles (blocks downloaded in parallel first); None where there is no
        imagery. Level by level, neighbours together, so few blocks are in memory at once."""
        out: list[np.ndarray | None] = [None] * len(jobs)
        by_level: dict[float, list[int]] = {}
        for n, r in enumerate(jobs):
            by_level.setdefault(self.level(r.res), []).append(n)
        for level, idx in sorted(by_level.items()):
            self.prefetch(np.concatenate([jobs[n].corners() for n in idx]), level)
            order = sorted(idx, key=lambda n: (round(jobs[n].o[0] / 800), jobs[n].o[1]))
            for n, img in zip(order, on_threads(self.rect, [jobs[n] for n in order]), strict=True):
                out[n] = img
        return out

    def squares(self, jobs: Sequence[tuple[float, float, float, int]]) -> list[np.ndarray | None]:
        return self.rects([Rect.square(*j) for j in jobs])

    def sample(self, xz: np.ndarray) -> np.ndarray:
        """(N, 4) float R, G, B, NIR at XZ points, at the measuring resolution."""
        xz = np.asarray(xz, float).reshape(-1, 2)
        self.prefetch(xz, self.probe_res)
        return self.sample_at(xz, self.probe_res)


# --------------------------------------------------------------------------------------------
# Draped terrain tiles
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rect:
    """An oriented rectangle of the XZ plane: points o + u t + v n, u0..u1 x v0..v1 (t, n unit
    and square), sampled pw x ph pixels."""

    o: np.ndarray
    t: np.ndarray
    n: np.ndarray
    u0: float
    v0: float
    u1: float
    v1: float
    pw: int
    ph: int

    @classmethod
    def square(cls, x0: float, z0: float, size: float, px: int) -> Rect:
        return cls(np.array([x0, z0], float), np.array([1.0, 0.0]), np.array([0.0, 1.0]), 0.0,
                   0.0, float(size), float(size), int(px), int(px))  # fmt: skip

    @property
    def res(self) -> float:
        return min((self.u1 - self.u0) / self.pw, (self.v1 - self.v0) / self.ph)

    def corners(self) -> np.ndarray:
        return np.array([self.o + u * self.t + v * self.n for u in (self.u0, self.u1)
                         for v in (self.v0, self.v1)])  # fmt: skip

    def uv(self, xz: np.ndarray) -> np.ndarray:
        d = np.asarray(xz, float) - self.o
        return np.stack([(d @ self.t - self.u0) / (self.u1 - self.u0),
                         (d @ self.n - self.v0) / (self.v1 - self.v0)], axis=1)  # fmt: skip


@dataclass
class DrapeTile:
    band: str
    key: tuple[int, int]
    triangles: np.ndarray  # terrain triangle indices
    rect: Rect
    rgb: np.ndarray | None = None  # (ph, pw, 3) after the colour fix
    raw: np.ndarray | None = field(default=None, repr=False)  # (ph, pw, 4) as fetched
    mask: np.ndarray | None = None  # (MASK_PX, MASK_PX, 4)

    @property
    def size(self) -> float:
        """Metres along the texture's u axis (detail tiling)."""
        return self.rect.u1 - self.rect.u0


@dataclass
class DrapePlan:
    tiles: list[DrapeTile] = field(default_factory=list)
    bands: dict[str, np.ndarray] = field(default_factory=dict)  # band -> (T,) bool
    failed: int = 0

    def texture_bytes(self) -> int:
        """BC1 bytes with mips (0.5 B per pixel x 4/3) of the photo tiles and masks."""
        n = sum(t.rect.pw * t.rect.ph for t in self.tiles if t.rgb is not None)
        m = sum(MASK_PX * MASK_PX for t in self.tiles if t.mask is not None)
        return int((n + m) * 0.5 * 4 / 3)


def _pow2(n: float) -> int:
    """The power of two nearest `n` (in log scale), 16 to 1024."""
    return int(2 ** np.clip(round(math.log2(max(n, 1.0))), 4, 10))


def plan_drape(
    ground: AerialGround,
    points: np.ndarray,
    triangles: np.ndarray,
    near: np.ndarray,
    route_xz: np.ndarray,
    route_outer: np.ndarray,
    route_s: np.ndarray | None = None,
    paved: object | None = None,
    lawn: object | None = None,
) -> DrapePlan:
    """Band and tile every terrain triangle and fetch each tile's photo (module notes): near
    the road the tiles are rectangles along the route (`LEVELS` gives their length and the
    pixels of that length), the far band squares of the XZ grid. `paved` (shapely, XZ): the
    built pavement; ghost roads beside it are erased (`erase_ghosts`). `lawn` (shapely, XZ):
    curbside grass that will wear the photo too (`surface_look.lawn_fill`)."""
    from driftmaps.geometry.surface_look import lawn_fill

    levels = LEVELS[ground.o.quality]
    route_xz = np.asarray(route_xz, float)
    if route_s is None:
        route_s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route_xz, axis=0),
                                                                  axis=1))])  # fmt: skip
    tan = np.gradient(route_xz, axis=0)
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
    cent = points[triangles].mean(axis=1)
    d, i = cKDTree(route_xz).query(cent)
    beyond = d - route_outer[i]
    band_a = near & (beyond < NEAR_A_M)
    bands = {"A": band_a, "B": near & ~band_a, "C": ~near}
    side = np.sign(np.einsum("ij,ij->i", cent - route_xz[i], np.stack([tan[i, 1], -tan[i, 0]], 1)))
    plan = DrapePlan(bands=bands)
    for band, sel in bands.items():
        length, px = levels[band]
        res = length / px
        idx = np.flatnonzero(sel)
        if not len(idx):
            continue
        if band == "C":
            keys = np.floor(cent[idx] / length).astype(np.int64)
        else:  # along the route; band B one strip per side
            k_s = np.floor(route_s[i[idx]] / length).astype(np.int64)
            keys = np.stack([k_s, side[idx].astype(np.int64) if band == "B" else 0 * k_s], 1)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        idx, keys = idx[order], keys[order]
        cuts = np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1
        for grp, k in zip(np.split(idx, cuts), np.split(keys, cuts), strict=True):
            verts = points[np.unique(triangles[grp])]
            if band == "C":
                t, n = np.array([1.0, 0.0]), np.array([0.0, 1.0])
            else:
                mid = int(np.median(i[grp]))
                t = tan[mid]
                n = np.array([t[1], -t[0]])
            o = verts.mean(axis=0)
            u, v = (verts - o) @ t, (verts - o) @ n
            u0, u1, v0, v1 = u.min() - 0.5, u.max() + 0.5, v.min() - 0.5, v.max() + 0.5
            pw, ph = _pow2((u1 - u0) / res), _pow2((v1 - v0) / res)
            rect = Rect(o, t, n, float(u0), float(v0), float(u1), float(v1), pw, ph)
            plan.tiles.append(DrapeTile(band, (int(k[0, 0]), int(k[0, 1])), grp, rect))
    imgs = ground.rects([t.rect for t in plan.tiles])
    for t, img in zip(plan.tiles, imgs, strict=True):
        if img is None:
            plan.failed += 1
            continue
        if paved is not None and t.band in ("A", "B"):
            img = erase_ghosts(img, t.rect, paved)
        if lawn is not None and t.band in ("A", "B"):
            img = lawn_fill(img, t.rect, lawn)
        t.raw = img
        t.rgb = summer_colours(img) if ground.o.colours == "summer" else img[..., :3].copy()
        if t.band in ("A", "B") and ground.o.detail:
            small = np.asarray(Image.fromarray(img, "RGBA").resize((MASK_PX, MASK_PX),
                                                                   Image.BILINEAR))  # fmt: skip
            t.mask = _mask(small)
    return plan


GHOST_M = 4.0


def erase_ghosts(img: np.ndarray, rect: Rect, paved, ring_m: float = GHOST_M) -> np.ndarray:
    """The photo with road-coloured pixels (low NDVI, unsaturated) within `ring_m` beyond the
    built pavement replaced by the ground around them (a masked blur): where the map's road
    is a few metres off the photo's, the photo's road would show beside the built one as a
    second, flat road (No 2 Side Road, 2026-12-15). ASSUMED ring width; a lot or driveway
    meeting the road loses its first metres."""
    import shapely
    from PIL import ImageDraw
    from scipy.ndimage import gaussian_filter

    box = shapely.Polygon(rect.corners()[[0, 1, 3, 2]])
    near = paved.intersection(box.buffer(ring_m + 1.0))
    if near.is_empty:
        return img
    ring = near.buffer(ring_m).intersection(box)

    def raster(geom) -> np.ndarray:
        canvas = Image.new("L", (rect.pw, rect.ph), 0)
        dr = ImageDraw.Draw(canvas)
        su, sv = rect.pw / (rect.u1 - rect.u0), rect.ph / (rect.v1 - rect.v0)
        for poly in getattr(geom, "geoms", [geom]):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            for k, ring_xy in enumerate([poly.exterior, *poly.interiors]):
                d = np.asarray(ring_xy.coords) - rect.o
                uv = np.stack([(d @ rect.t - rect.u0) * su, (d @ rect.n - rect.v0) * sv], 1)
                dr.polygon([tuple(q) for q in uv.tolist()], fill=0 if k else 255)
        return np.asarray(canvas) > 127

    on = raster(near)
    zone = raster(ring) & ~on
    if not zone.any():
        return img
    lum, ndvi, sat = _features(img.astype(np.float64))
    ghost = zone & (ndvi < 0.15) & (sat < 0.35) & (lum > 0.08)
    if not ghost.any():
        return img
    keep = (~ghost & ~on).astype(np.float64)
    sigma = max(2.0, 3.0 / rect.res)
    w = gaussian_filter(keep, sigma)
    out = img.copy()
    ok = ghost & (w > 0.05)
    for k in range(4):
        fill = gaussian_filter(img[..., k] * keep, sigma) / np.maximum(w, 1e-6)
        out[..., k][ok] = np.clip(np.rint(fill[ok]), 0, 255).astype(np.uint8)
    return out


def tile_uvs(tile: DrapeTile, positions: np.ndarray) -> np.ndarray:
    """Planar UVs of AC positions (N, 3) on a tile's texture."""
    return tile.rect.uv(np.asarray(positions, float)[:, [0, 2]])


@functools.cache
def detail_textures() -> dict[str, Image.Image]:
    """The neutral-grey luminance detail textures (mean 128) for `ksMultilayer`."""
    from driftmaps.ac.textures import grass_texture, gravel_texture

    out = {}
    for name, img in (("grass", grass_texture(256)), ("dirt", gravel_texture(256, seed=7,
                      stones=40)), ("gravel", gravel_texture(256))):  # fmt: skip
        a = np.asarray(img, np.float32).mean(axis=-1)
        g = np.clip(128.0 + (a - a.mean()) * 0.9, 0, 255).astype(np.uint8)
        out[name] = Image.fromarray(np.stack([g, g, g], axis=-1), "RGB")
    return out


# --------------------------------------------------------------------------------------------
# Roofs
# --------------------------------------------------------------------------------------------


PARTS_MIN_M2 = 300.0
_CELL_M = (8.0, 11.0)  # along and across the building
_CLEARLY = 14.0  # a part of a roof differs when its colour is this much nearer to another style


def _roof_parts(b, pts: np.ndarray, px: np.ndarray, palette: dict[str, np.ndarray],
                main: str) -> None:  # fmt: skip
    """`b.roof_parts`: the pieces of a large flat roof whose colour is clearly not `main`'s, on
    a grid along its walls. A block of shops drawn as one building has a roof per shop: the grid
    starts at its shops (`Building.row`)."""
    import shapely

    names = [n for n in palette if n.startswith("flat")]
    cols = np.array([palette[n] for n in names], float)
    ax, o = np.asarray(b.roof.long_axis, float), np.asarray(b.roof.centre, float)
    if b.row:
        p, q, _ = max(b.row, key=lambda r: float(np.linalg.norm(r[1] - r[0])))
        ax, o = (q - p) / np.linalg.norm(q - p), np.asarray(p, float)
    sx = np.array([-ax[1], ax[0]])
    su, sv = _CELL_M
    ring = np.asarray(b.ring, float) - o
    lines = [np.arange(math.floor((ring @ a).min() / s), math.ceil((ring @ a).max() / s) + 1) * s
             for a, s in ((ax, su), (sx, sv))]  # fmt: skip
    if b.row:  # cut between the shops instead
        front = [r for r in b.row if abs((r[1] - r[0]) @ sx) < 0.2]
        at = np.unique(np.round([float((e - o) @ ax) for r in front for e in r[:2]], 2))
        lines[0] = np.r_[lines[0][lines[0] < at[0] - 2.0], at, lines[0][lines[0] > at[-1] + 2.0]]
    u, v = (pts - o) @ ax, (pts - o) @ sx
    rgb = px[:, :3].astype(float)
    lum = rgb.mean(axis=1)
    lit = (lum >= 0.62 * np.percentile(lum, 85)) & (_ndvi(px) < 0.12)
    base = cols[names.index(main)]
    found: dict[str, list] = {}
    for u0, u1 in zip(lines[0][:-1], lines[0][1:], strict=True):
        for v0, v1 in zip(lines[1][:-1], lines[1][1:], strict=True):
            here = (u >= u0) & (u < u1) & (v >= v0) & (v < v1)
            style = main
            # A black roof is dark all over; a shadow leaves some of its cell lit.
            use = here & lit if (here & lit).sum() >= 6 else here & (_ndvi(px) < 0.12)
            if use.sum() >= 6:
                med = np.median(rgb[use], axis=0)
                off = np.linalg.norm(cols - med, axis=1)
                if off.min() < np.linalg.norm(base - med) - _CLEARLY:
                    style = names[int(np.argmin(off))]
            corners = [o + a * ax + c * sx for a, c in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]
            found.setdefault(style, []).append(shapely.Polygon(corners))
    parts = ()
    if len(found) > 1:
        parts = tuple((shapely.union_all(g, grid_size=1e-3), n) for n, g in sorted(found.items()))
    b.roof_parts = parts
    for part in b.levels:
        part.roof_parts = parts


def roof_styles(
    buildings: Sequence, ground: AerialGround, palette: dict[str, np.ndarray]
) -> dict[str, int]:
    """Set each building's `roof_style` to the palette style nearest its photo colour
    (module notes). `palette`: roof style -> mean sRGB colour; flat roofs choose among the
    membranes and gravel (`flat_*`), the others among shingles and metal. Trees over a roof and
    the shadow of its parapet, its units or a taller neighbour do not count. Returns counts."""
    import shapely

    stats = {"sampled": 0, "changed": 0, "no_photo": 0}
    names = list(palette)
    cols = np.array([palette[n] for n in names], float)
    pts_all, owner = [], []
    for k, b in enumerate(buildings):
        poly = b.polygon.buffer(-1.0)
        if poly.is_empty or poly.area < 2.0:
            continue
        x0, z0, x1, z1 = poly.bounds
        step = max(0.5, math.sqrt(poly.area / 300.0))
        if b.roof_style.startswith("flat") and poly.area >= PARTS_MIN_M2:
            step = min(step, 2.0)  # `_roof_parts`
        gx, gz = np.meshgrid(np.arange(x0, x1, step) + step / 2, np.arange(z0, z1, step) + step / 2)
        p = np.stack([gx.ravel(), gz.ravel()], axis=1)
        p = p[shapely.contains_xy(poly, p[:, 0], p[:, 1])]
        if len(p):
            pts_all.append(p)
            owner.append(np.full(len(p), k))
    if not pts_all:
        return stats
    pts, own = np.concatenate(pts_all), np.concatenate(owner)
    px = ground.sample(pts)
    for k in np.unique(own):
        v = px[own == k]
        fine = np.all(np.isfinite(v), axis=1)
        v = v[fine]
        if len(v) < 4:
            stats["no_photo"] += 1
            continue
        b = buildings[k]
        bare = _ndvi(v) < 0.12
        v = v[bare][:, :3] if bare.sum() >= max(4, 0.15 * len(v)) else v[:, :3]
        lum = v.mean(axis=1)
        lit = lum >= 0.62 * np.percentile(lum, 85)  # a shadow is less than half as bright
        med = np.median(v[lit], axis=0)
        flat = b.roof_style.startswith("flat")
        off = np.linalg.norm(cols - med, axis=1)
        off = off + np.array([1e6 * (n.startswith("flat") != flat) for n in names])
        if getattr(b, "town", False) and getattr(b, "category", "") in ("house", "townhouse"):
            off = off + np.array([1e3 * n.startswith("metal") for n in names])  # shingles only
        if off.min() >= 1e6:
            continue
        best = names[int(np.argmin(off))]
        if flat and b.polygon.area >= PARTS_MIN_M2 and hasattr(b, "roof_parts"):
            _roof_parts(b, pts[own == k][fine], px[own == k][fine], palette, best)
        stats["sampled"] += 1
        if best != buildings[k].roof_style:
            buildings[k].roof_style = best
            for part in getattr(b, "levels", ()):
                part.roof_style = best
            buildings[k].mesh = None  # made for the byte budget with the old roof colour
            stats["changed"] += 1
    return stats


# --------------------------------------------------------------------------------------------
# Road edges
# --------------------------------------------------------------------------------------------

STEP_M = 0.2
EDGE_RUN_M = 0.6
SMOOTH_M = 15.0


def _features(px: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(luminance, NDVI, saturation) of (..., 4) float R, G, B, NIR (0-255)."""
    f = px / 255.0
    rgb = f[..., :3]
    lum = rgb @ np.array([0.30, 0.59, 0.11])
    ndvi = (f[..., 3] - f[..., 0]) / (f[..., 3] + f[..., 0] + 1e-3)
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    return lum, ndvi, (mx - mn) / (mx + 1e-3)


def edge_offset(lum: np.ndarray, ndvi: np.ndarray, sat: np.ndarray, step: float = STEP_M) -> float:
    """Distance from the centreline (sample 0) to the asphalt's edge along one row of samples
    going out from the centre, or NaN where the photo does not show it clearly: the asphalt
    is the colour of the road's first 1.2 m (markings aside); the edge is where at least
    `EDGE_RUN_M` of clearly different ground begins (vegetation, or concrete / gravel much
    brighter than the asphalt), with asphalt over at least 75 % of the way there."""
    n = len(lum)
    k0 = max(3, int(round(1.2 / step)))
    run = max(2, int(round(EDGE_RUN_M / step)))
    if n < k0 + run + 1 or not np.all(np.isfinite(lum)):
        return math.nan
    centre = (ndvi[:k0] < 0.12) & (sat[:k0] < 0.3)
    if centre.mean() < 0.6:
        return math.nan
    lc = float(np.median(lum[:k0][centre]))
    if not 0.06 <= lc <= 0.55:
        return math.nan  # not asphalt (or deep shadow)
    asph = (ndvi < 0.12) & (np.abs(lum - lc) < 0.10) & (sat < 0.3)
    other = (ndvi > 0.22) | ((lum - lc > 0.15) & (ndvi < 0.12))
    c = np.convolve(other.astype(int), np.ones(run, int), mode="valid")
    hit = np.flatnonzero(c[k0:] == run)
    if not len(hit):
        return math.nan
    k = int(hit[0]) + k0
    if asph[:k].mean() < 0.75:
        return math.nan  # trees, shadows or cars over the road
    return k * step


def measure_edges(
    ground: AerialGround, xz: np.ndarray, left: np.ndarray, reach: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(left edge, right edge) distances of the asphalt edge from the centreline (N,), NaN
    where unclear; `reach` (N,) how far out to look."""
    n = len(xz)
    lmax = float(np.max(reach)) if n else 0.0
    t = np.arange(0.0, lmax + STEP_M, STEP_M)
    out = []
    for sgn in (1.0, -1.0):
        pts = xz[:, None, :] + sgn * left[:, None, :] * t[None, :, None]
        px = ground.sample(pts.reshape(-1, 2)).reshape(n, len(t), 4)
        lum, ndvi, sat = _features(px)
        e = np.full(n, np.nan)
        for i in range(n):
            m = int(reach[i] / STEP_M) + 1
            e[i] = edge_offset(lum[i, :m], ndvi[i, :m], sat[i, :m])
        out.append(e)
    return out[0], out[1]


def _rolling_median(v: np.ndarray, s: np.ndarray, window_m: float, min_frac: float = 0.6):
    out = np.full(len(v), np.nan)
    lo = np.searchsorted(s, s - window_m / 2)
    hi = np.searchsorted(s, s + window_m / 2, side="right")
    for i in range(len(v)):
        w = v[lo[i] : hi[i]]
        good = w[np.isfinite(w)]
        if len(w) and len(good) >= min_frac * len(w):
            out[i] = float(np.median(good))
    return out


def _moving_mean(v: np.ndarray, s: np.ndarray, window_m: float) -> np.ndarray:
    lo = np.searchsorted(s, s - window_m / 2)
    hi = np.searchsorted(s, s + window_m / 2, side="right")
    c = np.concatenate([[0.0], np.cumsum(v)])
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


@dataclass
class EdgeFix:
    """What the photo changed (module notes): route stations and side roads."""

    route_m: float = 0.0  # metres of route edge moved (left and right edges counted apart)
    route_measured_m: float = 0.0  # metres of route where both edges were clear
    side_m: float = 0.0  # metres of side-road edge moved (both sides of each piece)
    side_measured: int = 0
    side_fixed: int = 0
    corrections: list[float] = field(default_factory=list)  # |edge move| per moved station
    bias_m: float = math.nan  # the photo's overall offset to the left of the map
    skipped: str = ""

    def stats(self) -> dict[str, object]:
        c = np.asarray(self.corrections, float)
        return {
            "route_edge_m": round(self.route_m, 1),
            "route_measured_m": round(self.route_measured_m, 1),
            "side_edge_m": round(self.side_m, 1),
            "side_pieces_measured": self.side_measured,
            "side_pieces_fixed": self.side_fixed,
            "median_correction_m": round(float(np.median(c)), 2) if len(c) else 0.0,
            "p90_correction_m": round(float(np.percentile(c, 90)), 2) if len(c) else 0.0,
            "photo_offset_m": None if not math.isfinite(self.bias_m) else round(self.bias_m, 2),
            "skipped": self.skipped,
        }


def fix_route(
    ground: AerialGround,
    s: np.ndarray,
    centre_xz: np.ndarray,
    left_xz: np.ndarray,
    half_width: np.ndarray,
    expected: np.ndarray,
    skip: np.ndarray,
    fix: EdgeFix,
    fixed: np.ndarray | None = None,
    oneway: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(new half widths (N,), lateral centre shifts (N,), + = left) of the route from the
    photo; `expected` (N,) the modelled pavement edge distance, `skip` stations not measured
    (bridges: as wide as the road before and behind them), `fixed` stations whose centre must
    not move (junctions: the side roads meet the route's OSM nodes there; the shift fades in
    over `JUNCTION_FADE_M`), `oneway` (N,) not 0 where the road is."""
    n = len(s)
    reach = expected + MAX_EDGE_MOVE_M + 2.0
    e_l, e_r = measure_edges(ground, centre_xz, left_xz, reach)
    e_l[skip] = np.nan
    e_r[skip] = np.nan
    e_l, e_r = _rolling_median(e_l, s, SMOOTH_M), _rolling_median(e_r, s, SMOOTH_M)
    both = np.isfinite(e_l) & np.isfinite(e_r)
    ds = np.gradient(s) if n > 1 else np.ones(n)
    fix.route_measured_m = float(ds[both].sum())
    width = np.zeros(n)
    shift = np.zeros(n)
    if both.sum() < 10:
        fix.skipped = "photo unclear along the route"
        return half_width.copy(), shift
    # The orthophoto is surveyed (OGL-Ontario, 16 cm); OSM traces are often a few metres off
    # (No 2 Side Road: 3 m). A median offset this large means a wrong match, not the map.
    bias = float(np.median(((e_l - e_r) / 2)[both]))
    fix.bias_m = bias
    if abs(bias) > MAX_BIAS_M:
        fix.skipped = f"photo {bias:+.1f} m off the map"
        return half_width.copy(), shift
    # Where the photo does not show both edges the street goes on as it was, and small short
    # swings are the reading's (`geometry.steady`). Then averaged over 25 m.
    both &= _moving_mean(both.astype(float), s, COVER_WINDOW_M) >= COVER_LEAST
    one = np.zeros(n, bool) if oneway is None else np.asarray(oneway) != 0
    c_l, c_r = (np.clip(steady_edge(np.where(both, e - expected, np.nan), expected, s, one)
                        - expected, -MAX_EDGE_MOVE_M, MAX_EDGE_MOVE_M)
                for e in (e_l, e_r))  # fmt: skip
    w = (c_l + c_r) / 2
    sh = np.clip((c_l - c_r) / 2, -MAX_SHIFT_M, MAX_SHIFT_M)
    w[np.abs(w) < MIN_FIX_M] = 0.0
    sh[np.abs(sh) < MIN_FIX_M + 0.1] = 0.0
    width = _moving_mean(w, s, 25.0)
    shift = _moving_mean(sh, s, 25.0)
    if fixed is not None and np.any(fixed):
        d = np.abs(s[:, None] - s[np.asarray(fixed, bool)][None, :]).min(axis=1)
        shift *= np.clip((d - 10.0) / (JUNCTION_FADE_M - 10.0), 0.0, 1.0)
    if np.any(skip):  # bridge decks keep the map's place, but the width of the road they carry
        d = np.abs(s[:, None] - s[np.asarray(skip, bool)][None, :]).min(axis=1)
        f = np.clip((d - 5.0) / 20.0, 0.0, 1.0)
        shift = shift * f
    # each edge within the bound
    left_move = width + shift
    right_move = width - shift
    scale = np.maximum(1.0, np.maximum(np.abs(left_move), np.abs(right_move)) / MAX_EDGE_MOVE_M)
    width, shift = width / scale, shift / scale
    new = np.maximum(half_width + width, 0.5 * half_width)
    left_moved, right_moved = np.abs(width + shift) >= 0.1, np.abs(width - shift) >= 0.1
    moved = left_moved | right_moved
    fix.route_m = float(ds[left_moved].sum() + ds[right_moved].sum())
    fix.corrections += np.maximum(np.abs(width + shift), np.abs(width - shift))[moved].tolist()
    return new, shift


def side_width_fn(ground: AerialGround, fix: EdgeFix) -> Callable:
    """`fn(xz (N, 2), half (N,), shoulder, curbed) -> half (N,)`: one width correction per
    side road piece from the photo (module notes); the hook `geometry.network` calls."""

    def fn(xz: np.ndarray, half: np.ndarray, shoulder: float, curbed: bool) -> np.ndarray:
        length = float(np.sum(np.linalg.norm(np.diff(xz, axis=0), axis=1)))
        if len(xz) < 12 or length < 30.0:  # (a short piece is all junction mouth)
            return half
        t = np.gradient(xz, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        left = np.stack([t[:, 1], -t[:, 0]], axis=1)
        expected = half  # the asphalt edge (curbs and gravel shoulders lie beyond it)
        sel = np.arange(2, len(xz) - 2, 2)  # every 2nd station, not the junction ends
        try:
            e_l, e_r = measure_edges(ground, xz[sel], left[sel], expected[sel] + 4.0)
        except AerialError:
            return half
        both = np.isfinite(e_l) & np.isfinite(e_r)
        if both.sum() < max(5, 0.5 * len(sel)):
            return half
        fix.side_measured += 1
        meas = float(np.median(((e_l + e_r) / 2 - expected[sel])[both]))
        c = float(np.clip(meas, -MAX_EDGE_MOVE_M, MAX_EDGE_MOVE_M))
        if abs(c) < MIN_FIX_M:
            return half
        fix.side_fixed += 1
        seg = float(np.sum(np.linalg.norm(np.diff(xz, axis=0), axis=1)))
        fix.side_m += 2 * seg
        fix.corrections.append(abs(c))
        return np.maximum(half + c, 0.6 * half)

    return fn


PIXELS_MANY = 50_000  # from so many on, what `Pixels` read is kept a while


class Pixels:
    """The photo's RGBN at (K, 2) places, as a build's roads are measured in it (`res` metres per
    pixel); NaN where it cannot be read."""

    def __init__(self, ground, res: float) -> None:
        self.ground, self.res = ground, res
        self._last: dict[int, np.ndarray] = {}

    def __getstate__(self) -> dict:
        return {"ground": self.ground, "res": self.res, "_last": {}}

    def __call__(self, xz: np.ndarray) -> np.ndarray:
        # (an intersection's outline is read again and again on the same grid)
        key = hash(np.ascontiguousarray(xz).tobytes()) if len(xz) > PIXELS_MANY else None
        got = self._last.get(key) if key is not None else None
        if got is None:
            try:
                got = np.array(self.ground.sample_at(xz, self.res), float)
            except AerialError:
                return np.full((len(xz), 4), np.nan)
            if key is not None:
                while len(self._last) > 3:
                    self._last.pop(next(iter(self._last)), None)
                self._last[key] = got
        return got.copy()
