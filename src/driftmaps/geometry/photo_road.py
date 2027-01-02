"""Reading a road from the aerial photo: where its pavement ends and which lines are on it.

The Ontario photo (16 cm, read here at 0.2 m) shows curbs, lane lines, bike and parking lanes
and arrows. `read_road` unrolls it along a road (one row every `ROW_M`, one sample every
`COL_M` across, + = left) and finds, without knowing anything about the road:

- **the pavement's edges** (`_edges`): every sample is road, concrete (brighter than this
  road's asphalt over more than a line's width) or soft ground (vegetation, soil). The edge is
  the smooth line along the road that has the most road inside it and the least just outside
  it: a driveway, a parked car or a tree's shadow does not pull it off, because the line may
  only bend slowly (`EDGE_SLOPE`);
- **the painted lines** (`_tracks`): thin ridges brighter (white) or yellower than the asphalt
  on *both* sides, averaged along the road over `WINDOW_M` (a dashed line still adds up, a
  crack or a car does not), linked from row to row. Each is then followed at full resolution:
  solid where it is painted nearly everywhere, dashed where paint and gaps alternate, with
  the dashes' length, gap and position.

Everything unclear is left out: an edge is NaN and `RoadRead.seen` False where the photo does
not show the road well enough; `geometry.road_fit` uses Ontario's rules there.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import (
    gaussian_filter1d,
    maximum_filter1d,
    median_filter,
    minimum_filter1d,
    percentile_filter,
    uniform_filter1d,
)

__all__ = ["RoadRead", "Track", "read_road", "read_strip"]

ROW_M = 0.5
COL_M = 0.1
REACH_M = 13.0
RES_M = 0.2

WINDOW_M = 12.0  # lines are averaged over this much road
SLOPES = np.arange(-6, 7) * 0.025  # sideways drift of a line per metre of road
WHITE_MIN = 0.022  # least mean ridge height (luminance 0-1) over the window
YELLOW_MIN = 0.020  # ... (yellowness (R + G) / 2 - B, 0-1)
LINK_M = 0.35  # a line moves at most this far from one node row to the next
NODE_M = 2.0  # one node row every 2 m
MIN_TRACK_M = 14.0

FORK_M, FORK_LONG_M, FORK_SURE = 0.6, 12.0, 1.4
WEAR_M, WORN = 40.0, 0.4  # paint is told by the line's look within so far, if at least so good
HOLE_M = 10.5  # a longer stretch without paint is no dash's gap

EDGE_SLOPE = 0.2  # the pavement's edge moves sideways at most this much per metre
CONCRETE_M = 1.0  # concrete or gravel this wide ends the pavement
CONCRETE_STEP = 0.085  # ... and this much brighter than the asphalt (luminance 0-1)
VERGE_M = (2.5, 9.0)  # from the yellow line to where bare ground begins
VERGE_STEP = 0.03  # it is so much paler than the asphalt (luminance 0-1) ...
VERGE_LONG_M = 40.0  # ... for at least so long
VERGE_REACH_M = 45.0  # the yellow line is seen so near
VERGE_LANE_M, VERGE_PAINT = 1.8, 0.045  # a white line so far beyond it, so strong: a lane
EDGE_OUT_M = 0.8  # the ground looked at outside the edge


@dataclass
class Track:
    """One painted line along the road's rows: `offset` (N,) metres left of the centreline (NaN
    outside its extent), `paint` (N,) True where paint is seen, `style` (N,) 0 none, 1 solid,
    2 dashed."""

    colour: str
    offset: np.ndarray
    paint: np.ndarray
    style: np.ndarray
    height: float  # mean ridge height where painted
    width_m: float = 0.0  # width at half height in the photo: a double line is wider
    dash: tuple[float, float, float] | None = None  # line, gap, phase (m) of the dashed part

    @property
    def rows(self) -> np.ndarray:
        return np.flatnonzero(np.isfinite(self.offset))


@dataclass
class RoadRead:
    """What the photo shows along a road; rows at `s` (N,) metres."""

    s: np.ndarray
    left: np.ndarray  # (N,) pavement edge left of the centreline (metres, > 0), NaN unclear
    right: np.ndarray  # (N,) ... right of it (metres, > 0)
    seen: np.ndarray  # (N,) asphalt clearly visible across the middle
    tracks: list[Track] = field(default_factory=list)
    outside_left: np.ndarray | None = None  # (N,) share of concrete in the 0.8 m outside
    outside_right: np.ndarray | None = None
    green: np.ndarray | None = None  # (N, M) green paint (a bike lane at signals)
    rough: np.ndarray | None = None  # (N,) how uneven the ground is along the road: luminance
    # against its mean over some metres. Pavement 0.004-0.009, gravel and dust 0.01-0.05
    gravel_left: np.ndarray | None = None  # (N,) share of ground beyond the outermost white
    gravel_right: np.ndarray | None = None  # line, up to the edge, that is no asphalt
    curb_left: np.ndarray | None = None  # (N,) this edge is a curb of the laser scan
    curb_right: np.ndarray | None = None
    lawn_left: np.ndarray | None = None  # the scan has the grass begin right there too
    lawn_right: np.ndarray | None = None
    beside: np.ndarray | None = None  # (2,) metres of its sides with a curb of the scan, and
    # without one right at the grass
    verge_left: np.ndarray | None = None  # (N,) where the asphalt ends at pale bare ground (dust,
    verge_right: np.ndarray | None = None  # gravel, concrete), NaN: nowhere
    bare_left: np.ndarray | None = None  # (N,) the road ends there (`road_fit`)
    bare_right: np.ndarray | None = None
    bikes: np.ndarray | None = None  # (N, 2) the map has a bike lane on the left / right side
    lined_left: np.ndarray | None = None  # (N,) an edge line there, curb or not
    lined_right: np.ndarray | None = None


def _smooth(a: np.ndarray, m: float, axis: int, step: float) -> np.ndarray:
    return uniform_filter1d(a, max(1, int(round(m / step))), axis=axis, mode="nearest")


def _shift(a: np.ndarray, k: int) -> np.ndarray:
    """`a` moved `k` columns (values from column + k), edges repeated."""
    idx = np.clip(np.arange(a.shape[1]) + k, 0, a.shape[1] - 1)
    return a[:, idx]


def _ridge(a: np.ndarray) -> np.ndarray:
    """Height of `a` above both its sides (the lower of 0.45 m and 0.95 m away on each: the
    next line of a buffer may lie 0.5 m off): a line, not a step."""
    near = _smooth(a, 0.2, 1, COL_M)
    side = _smooth(a, 0.3, 1, COL_M)
    k1, k2 = int(round(0.45 / COL_M)), int(round(0.95 / COL_M))
    lo = [np.minimum(_shift(side, g * k1), _shift(side, g * k2)) for g in (1, -1)]
    return near - np.maximum(*lo)


def read_road(ground, s: np.ndarray, xz: np.ndarray, left: np.ndarray) -> RoadRead | None:
    """`read_strip` of the photo along a road: stations `s` (K,), centreline `xz` (K, 2) and
    unit left vectors `left` (K, 2); None without imagery."""
    s = np.asarray(s, np.float64)
    if len(s) < 2 or s[-1] - s[0] < 8.0:
        return None
    rows = np.arange(s[0], s[-1] + 1e-6, ROW_M)
    p = np.stack([np.interp(rows, s, xz[:, k]) for k in (0, 1)], axis=1)
    n = np.stack([np.interp(rows, s, left[:, k]) for k in (0, 1)], axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    off = offsets()
    q = p[:, None, :] + off[None, :, None] * n[:, None, :]
    px = ground.sample_at(q.reshape(-1, 2), RES_M).reshape(len(rows), len(off), 4)
    if not np.isfinite(px).any():
        return None
    return read_strip(rows, px)


def offsets() -> np.ndarray:
    k = int(round(REACH_M / COL_M))
    return np.arange(-k, k + 1) * COL_M


def read_strip(rows: np.ndarray, px: np.ndarray) -> RoadRead:
    """Edges and lines of an unrolled road: `px` (N, M, 4) R, G, B, NIR (0-255) at rows `rows`
    (every `ROW_M`) and `offsets()`, NaN without imagery."""
    off = offsets()
    good = np.all(np.isfinite(px), axis=2)
    f = np.where(good[..., None], px, 0.0) / 255.0
    lum = f[..., :3] @ np.array([0.30, 0.59, 0.11])
    yel = 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    ndvi = (f[..., 3] - f[..., 0]) / (f[..., 3] + f[..., 0] + 1e-3)
    mx, mn = f[..., :3].max(axis=2), f[..., :3].min(axis=2)
    sat = (mx - mn) / (mx + 1e-3)
    mid = np.abs(off) <= 2.5
    # Green paint is brighter and far less infrared than anything that grows.
    green = (f[..., 1] - np.maximum(f[..., 0], f[..., 2]) > 0.035) & (lum > 0.45) & (ndvi < 0.13)
    green &= good
    grey = ((ndvi < 0.10) & (sat < 0.27) & good & (lum > 0.10)) | green
    seen = _smooth(grey[:, mid].astype(float), 6.0, 0, ROW_M).mean(axis=1) > 0.6
    # This road's asphalt: the median grey of its middle, following changes of asphalt.
    lm = np.where(grey[:, mid], lum[:, mid], np.nan)
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            base = np.nanmedian(lm, axis=1)
    if not np.isfinite(base).any():
        nan = np.full(len(rows), np.nan)
        return RoadRead(rows, nan, nan.copy(), np.zeros(len(rows), bool))
    k = np.arange(len(base))
    base = np.interp(k, k[np.isfinite(base)], base[np.isfinite(base)])
    base = median_filter(base, size=21, mode="nearest")

    lum = np.where(green, base[:, None], lum)
    e_l, c_l = _edges(lum, grey, base, off, 1)
    e_r, c_r = _edges(lum, grey, base, off, -1)
    e_l[~seen], e_r[~seen] = np.nan, np.nan
    inside = (off[None, :] < np.nan_to_num(e_l, nan=REACH_M)[:, None] + 0.3) & (
        off[None, :] > -np.nan_to_num(e_r, nan=REACH_M)[:, None] - 0.3
    )
    white = np.where(inside & good, _ridge(lum), 0.0)
    # Yellow paint is brighter and yellower; dead grass at a crack is yellower only.
    yellow = np.where(inside & good, _ridge(yel), 0.0)
    tracks = _tracks(yellow, "yellow", rows, off, YELLOW_MIN, seen)
    for t in tracks:
        t.width_m = _fwhm(yel, t, off)
    white = _erase(white, tracks, off)
    tracks += _unforked(_tracks(white, "white", rows, off, WHITE_MIN, seen), white, rows, off)
    read = RoadRead(rows, e_l, e_r, seen, tracks, c_l, c_r)
    read.green = green
    lane = np.abs(off) <= 3.2
    rough = lum[:, lane] - gaussian_filter1d(lum[:, lane], 3.0 / ROW_M, axis=0, mode="nearest")
    read.rough = 1.48 * np.median(np.abs(rough), axis=1)
    read.verge_left, read.verge_right = (_verge(lum, grey, base, off, tracks, k) for k in (1, -1))
    read.gravel_left = _gravel(read, lum, sat, base, off, 1)
    read.gravel_right = _gravel(read, lum, sat, base, off, -1)
    return read


def _verge(lum, grey, base, off, tracks: list[Track], sign: int) -> np.ndarray:
    """(N,) metres to the `sign` side where the asphalt ends and paler bare ground goes on, as
    beside roads without curbs. A worn edge line melts into such ground, and the ground looks
    much like a lane; but the step from dark to pale runs along the road for long, as steady
    as the yellow line it is measured from. NaN: no such step."""
    n = len(lum)
    none = np.full(n, np.nan)
    line = none.copy()
    for t in sorted((t for t in tracks if t.colour == "yellow"), key=lambda t: t.height):
        line = np.where(np.isfinite(t.offset), t.offset, line)
    at = np.flatnonzero(np.isfinite(line))
    if len(at) * ROW_M < VERGE_LONG_M:
        return none
    k = np.arange(n)
    gone = np.abs(k - at[np.clip(np.searchsorted(at, k), 0, len(at) - 1)])
    gone = np.minimum(gone, np.abs(k - at[np.maximum(np.searchsorted(at, k) - 1, 0)]))
    line = gaussian_filter1d(np.interp(k, at, line[at]), 4.0 / ROW_M, mode="nearest")
    # The ground beside the yellow line, unrolled along it.
    d = np.arange(0.0, VERGE_M[1] + 1.6, COL_M)
    j = np.round((line[:, None] + sign * d - off[0]) / COL_M).astype(int)
    here = (j >= 0) & (j < len(off))
    j = np.clip(j, 0, len(off) - 1)
    v = np.where(here & grey[k[:, None], j], lum[k[:, None], j] - base[:, None], np.nan)
    v = np.clip(v, -0.12, 0.2)  # (cars)
    know = np.isfinite(v)
    cum = np.cumsum(np.pad(np.where(know, v, 0.0), ((0, 0), (1, 0))), axis=1)
    num = np.cumsum(np.pad(know.astype(float), ((0, 0), (1, 0))), axis=1)

    def mean(a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
        i = np.arange(len(d))
        lo, hi = (np.clip(i + int(round(q / COL_M)), 0, len(d)) for q in (a, b))
        c = num[:, hi] - num[:, lo]
        return (cum[:, hi] - cum[:, lo]) / np.maximum(c, 1.0), c * COL_M / (b - a)

    (inn, a), (near, b), (far, c) = mean(-1.1, -0.2), mean(0.2, 0.7), mean(0.7, 1.4)
    step = np.minimum(near, far) - inn - 2.0 * np.maximum(np.abs(inn) - 0.05, 0.0)
    step = np.where((a > 0.7) & (b > 0.7) & (c > 0.7), np.clip(step, -0.05, 0.08), -0.05)
    step = _smooth(step, 10.0, 0, ROW_M)
    step[:, (d < VERGE_M[0]) | (d > VERGE_M[1])] = -1.0
    path = _viterbi(-10.0 * step, 1, 0.3)
    sure = _smooth(step[k, path][:, None], 20.0, 0, ROW_M)[:, 0] > VERGE_STEP
    sure &= gone * ROW_M < VERGE_REACH_M
    lanes = np.zeros(n)  # (a paler lane is no bare ground: there are lane lines beyond it)
    for t in tracks:
        if t.colour == "white" and t.height > VERGE_PAINT:
            with np.errstate(invalid="ignore"):
                far_out = sign * t.offset - (sign * line + d[path])
                on = (t.style > 0) & (far_out > VERGE_LANE_M) & (far_out < VERGE_M[1])
            lanes = np.maximum(lanes, on)
    sure &= uniform_filter1d(lanes, int(VERGE_LONG_M / ROW_M)) < 0.5
    out = np.where(sure, sign * line + d[path], np.nan)
    cut = np.flatnonzero(np.diff(sure.astype(int))) + 1  # only what goes on for long
    for a0, b0 in zip([0, *cut], [*cut, n], strict=True):
        if sure[a0] and (b0 - a0) * ROW_M < VERGE_LONG_M:
            out[a0:b0] = np.nan
    return out


def _gravel(read: RoadRead, lum, sat, base, off, sign: int) -> np.ndarray:
    """(N,) share (over 30 m) of the ground between the outermost solid white line and the
    pavement's edge that does not look like this road's asphalt."""
    n = len(read.s)
    line = np.full(n, np.nan)
    for t in read.tracks:
        if t.colour == "white" and t.height > 0.045:
            o = sign * t.offset
            k = np.isfinite(o) & (t.style == 1) & (o > 2.4)
            line = np.where(k & ~(line >= o), o, line)
    edge = read.left if sign > 0 else read.right
    a = np.where(np.isfinite(line), line, 0.0) + 0.45
    d = np.array([0.0, 0.2, 0.4])
    j = np.clip(np.round((sign * (a[:, None] + d) - off[0]) / COL_M).astype(int), 0, len(off) - 1)
    i = np.arange(n)[:, None]
    inside = (a[:, None] + d) < (np.nan_to_num(edge) - 0.1)[:, None]
    inside &= np.isfinite(line)[:, None]
    odd = np.abs(lum[i, j] - base[:, None]) > 0.035
    c = 61 * uniform_filter1d(inside.sum(axis=1).astype(float), 61, mode="constant")
    v = 61 * uniform_filter1d((odd & inside).sum(axis=1).astype(float), 61, mode="constant")
    return np.where(c > 20, v / np.maximum(c, 1), 1.0)


# --------------------------------------------------------------------------------------------
# Edges
# --------------------------------------------------------------------------------------------


def _edges(
    lum: np.ndarray, grey: np.ndarray, base: np.ndarray, off: np.ndarray, sign: int
) -> tuple[np.ndarray, np.ndarray]:
    """(distance of the pavement's edge (N,), NaN where unclear; share of concrete outside)."""
    sel = np.flatnonzero(off * sign >= -1e-9)
    sel = sel if sign > 0 else sel[::-1]
    lum, grey = lum[:, sel], grey[:, sel]
    # Concrete: brighter than the asphalt over `CONCRETE_M` at least (a median, a sidewalk at
    # the curb, a gravel shoulder; not a painted line, nor a curb with grass behind it).
    flat = _opened(_smooth(lum, 1.5, 0, ROW_M), int(round(CONCRETE_M / COL_M)))
    concrete = grey & (flat - base[:, None] > CONCRETE_STEP)
    bad = (~grey | concrete).astype(float)
    n, m = bad.shape
    out = int(round(EDGE_OUT_M / COL_M))
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(bad, axis=1)], axis=1)
    j = np.arange(m)
    j1 = np.minimum(j + out, m)
    inner = cum[:, j]  # bad samples inside
    outer = (j1 - j)[None, :] - (cum[:, j1] - cum[:, j])  # road samples just outside
    cost = 0.5 * inner + outer
    cost[:, : int(round(1.8 / COL_M))] = 1e3
    cost[:, m - out :] += 4.0
    step = max(1, int(round(EDGE_SLOPE * ROW_M / COL_M)))
    path = _viterbi(cost, step, 0.6)
    i = np.arange(n)
    # Clear where, around here, the ground just outside is not road and the ground inside is.
    j0 = np.maximum(path - out, 0)
    in_road = 1.0 - (cum[i, path] - cum[i, j0]) / np.maximum(path - j0, 1)
    out_bad = (cum[i, np.minimum(path + out, m)] - cum[i, path]) / out
    good = ((in_road > 0.7) & (out_bad > 0.6)).astype(float)
    ok = (_smooth(good, 30.0, 0, ROW_M) > 0.3) & (path < m - out)
    ccum = np.concatenate([np.zeros((n, 1)), np.cumsum(concrete, axis=1)], axis=1)
    conc = (ccum[i, np.minimum(path + out, m)] - ccum[i, path]) / out
    e = path * COL_M
    e = median_filter(e, size=int(8.0 / ROW_M) | 1, mode="nearest").astype(float)
    e[~ok] = np.nan
    return e, conc


def _opened(a: np.ndarray, size: int) -> np.ndarray:
    """`a` without bright features narrower than `size` columns."""
    return maximum_filter1d(minimum_filter1d(a, size, axis=1, mode="nearest"), size, axis=1,
                            mode="nearest")  # fmt: skip


def _viterbi(cost: np.ndarray, reach: int, bend: float) -> np.ndarray:
    """The cheapest path down the rows of `cost` (N, M), moving at most `reach` columns a row
    (each costs `bend`)."""
    n, m = cost.shape
    back = np.zeros((n, m), np.int8)
    acc = cost[0].copy()
    moves = np.arange(-reach, reach + 1)
    for i in range(1, n):
        best = np.full((len(moves), m), np.inf)
        for q, d in enumerate(moves):
            a, b = max(0, d), min(m, m + d)
            best[q, a - d : b - d] = acc[a:b] + bend * abs(d)
        w = np.argmin(best, axis=0)
        back[i] = moves[w]
        acc = best[w, np.arange(m)] + cost[i]
    path = np.zeros(n, np.int64)
    path[-1] = int(np.argmin(acc))
    for i in range(n - 1, 0, -1):
        path[i - 1] = path[i] + back[i, path[i]]
    return path


# --------------------------------------------------------------------------------------------
# Lines
# --------------------------------------------------------------------------------------------


def _directional(r: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """(mean of `r` over `window` rows along the best slope, that slope) at the node rows."""
    n, m = r.shape
    nodes = np.arange(0, n, int(round(NODE_M / ROW_M)))
    half = window // 2
    best = np.full((len(nodes), m), -np.inf)
    slope = np.zeros((len(nodes), m))
    dk = np.arange(-half, half + 1)
    for g in SLOPES:
        acc = np.zeros((len(nodes), m))
        cnt = np.zeros(len(nodes))
        for d in dk[::2]:
            i = nodes + d
            ok = (i >= 0) & (i < n)
            c = int(round(g * d * ROW_M / COL_M))
            acc[ok] += _shift(r[i[ok]], c)
            cnt[ok] += 1
        v = acc / np.maximum(cnt, 1)[:, None]
        v[cnt < 0.4 * len(dk[::2])] = -np.inf
        up = v > best
        best[up] = v[up]
        slope[up] = g
    return best, slope


def _tracks(
    r: np.ndarray, colour: str, rows: np.ndarray, off: np.ndarray, floor: float, seen: np.ndarray
) -> list[Track]:
    if len(rows) < 8:
        return []
    soft = np.clip(r, -0.03, 0.12)  # a car's roof or a manhole counts no more than paint
    m, slope = _directional(soft, int(round(WINDOW_M / ROW_M)))
    node = np.arange(0, len(rows), int(round(NODE_M / ROW_M)))
    k = int(round(0.3 / COL_M))
    high = np.max(np.stack([_shift(m, d) for d in range(-k, k + 1)]), axis=0)
    peak = (m >= high - 1e-12) & (m > floor)
    live: list[list[tuple[int, int]]] = []
    done: list[list[tuple[int, int]]] = []
    gap = int(round(14.0 / NODE_M))
    for i in range(len(node)):
        cols = np.flatnonzero(peak[i]).tolist()
        cols.sort(key=lambda c: -m[i, c])
        used = set()
        still = []
        for t in live:
            i0, c0 = t[-1]
            if i - i0 > gap:
                done.append(t)
                continue
            want = c0 + slope[i0, c0] * (i - i0) * NODE_M / COL_M
            lim = (LINK_M + 0.05 * (i - i0 - 1)) / COL_M
            near = [c for c in cols if c not in used and abs(c - want) <= lim]
            if near:
                c = min(near, key=lambda c: abs(c - want) - 40.0 * m[i, c])
                used.add(c)
                t.append((i, c))
            still.append(t)
        live = still + [[(i, c)] for c in cols if c not in used]
    out = []
    for t in done + live:
        if (t[-1][0] - t[0][0]) * NODE_M < MIN_TRACK_M - 4.0:
            continue
        tr = _follow(t, r, colour, rows, node, off, seen)
        if tr is not None:
            out.append(tr)
    return out


def _unforked(tracks: list[Track], r: np.ndarray, rows, off) -> list[Track]:
    """A line that swings aside is followed straight on along a crack or a tyre mark, and the
    line itself becomes a second track that begins beside it: put together again."""

    def look(t: Track, i: np.ndarray) -> float:
        j = np.clip(np.round((t.offset[i] - off[0]) / COL_M).astype(int), 1, len(off) - 2)
        return float(np.percentile(np.max([r[i, j + d] for d in (-1, 0, 1)], axis=0), 85))

    least = int(FORK_LONG_M / ROW_M)
    out = list(tracks)
    for b in sorted(tracks, key=lambda t: t.rows[0]):
        for a in out:
            if a is b or not any(b is t for t in out):
                continue
            both = np.flatnonzero(np.isfinite(a.offset) & np.isfinite(b.offset))
            if len(both) < least:
                continue
            for start in (True, False):  # b begins beside a, or ends there
                k = both[0] if start else both[-1]
                own = b.rows[0] if start else b.rows[-1]
                rest = a.rows[a.rows < k] if start else a.rows[a.rows > k]
                if k != own or len(rest) < least or abs(a.offset[k] - b.offset[k]) > FORK_M:
                    continue
                false = look(a, both)
                if min(look(b, both), look(a, rest)) < FORK_SURE * false:
                    continue
                for name in ("offset", "paint", "style"):
                    v = getattr(b, name).copy()
                    v[rest] = getattr(a, name)[rest]
                    setattr(b, name, v)
                b.height = max(a.height, b.height)
                b.dash = _dash(b, rows)
                out = [t for t in out if t is not a]
                break
    return out


def _follow(t, r, colour, rows, node, off, seen) -> Track | None:
    """A linked track at full resolution: its line, its paint and its style per row."""
    ti = np.array([a for a, _ in t])
    tc = np.array([c for _, c in t], float)
    i0, i1 = node[ti[0]], min(node[ti[-1]], len(rows) - 1)
    ext = int(round(4.0 / ROW_M))  # the window sees a line only once it is well inside it
    i0, i1 = max(0, i0 - ext), min(len(rows) - 1, i1 + ext)
    idx = np.arange(i0, i1 + 1)
    c = np.interp(idx, node[ti], tc)
    # Re-centre on the paint itself (+-0.3 m), smoothed.
    w = int(round(0.3 / COL_M))
    cand = np.stack([r[idx, np.clip(np.round(c).astype(int) + d, 0, len(off) - 1)]
                     for d in range(-w, w + 1)], axis=1)  # fmt: skip
    j = np.argmax(cand, axis=1)
    h = cand[np.arange(len(idx)), j]
    strong = h > 0.5 * np.percentile(h, 85)
    if strong.sum() >= 4:
        d = np.interp(idx, idx[strong], (j - w)[strong].astype(float))
        d = uniform_filter1d(median_filter(d, size=9, mode="nearest"), 9, mode="nearest")
        c = c + d
    ci = np.clip(np.round(c).astype(int), 0, len(off) - 1)
    h = np.max(np.stack([r[idx, np.clip(ci + d, 0, len(off) - 1)] for d in (-1, 0, 1)]), axis=0)
    top = float(np.percentile(h, 90))
    if top < 0.03:
        return None
    # (a line is more worn at one end than at the other: up to the lights, on new asphalt)
    size = min(int(WEAR_M / ROW_M), len(h)) | 1
    here = np.maximum(percentile_filter(h, 90, size=size, mode="nearest"), WORN * top)
    paint = h > np.maximum(0.4 * here, 0.015)
    paint = median_filter(paint.astype(np.uint8), size=3, mode="nearest").astype(bool)
    on = np.flatnonzero(paint)
    if len(on) < 4:
        return None
    a, b = on[0], on[-1]
    # Solid or dashed by the share painted, not counting holes longer than a dash's gap (a
    # junction, a car) nor what lies beyond the line's ends.
    count = np.zeros(len(paint), bool)
    for p, q in zip(on[:-1], on[1:], strict=True):
        count[p : q + 1] |= (q - p) * ROW_M <= HOLE_M
    part = _smooth((paint & count).astype(float), 15.0, 0, ROW_M)
    share = part / np.maximum(_smooth(count.astype(float), 15.0, 0, ROW_M), 1e-6)
    style = np.where(share > 0.72, 1, np.where(share > 0.16, 2, 0))
    style[~count] = 0
    if (b - a) * ROW_M < MIN_TRACK_M - 6.0:
        return None
    keep = slice(a, b + 1)
    offset = np.full(len(rows), np.nan)
    pt = np.zeros(len(rows), bool)
    st = np.zeros(len(rows), np.int8)
    offset[idx[keep]] = np.interp(c[keep], np.arange(len(off)), off)
    pt[idx[keep]] = paint[keep]
    st[idx[keep]] = style[keep]
    height = float(h[paint].mean())
    tr = Track(colour, offset, pt, st, height)
    tr.dash = _dash(tr, rows)
    return tr


def _fwhm(a: np.ndarray, t: Track, off: np.ndarray) -> float:
    """Width at half height of a line in the photo, averaged over its painted rows."""
    i = np.flatnonzero(t.paint)
    d = np.arange(-1.0, 1.001, 0.05)
    x = (t.offset[i][:, None] + d[None, :] - off[0]) / COL_M
    j = np.clip(np.floor(x).astype(int), 0, len(off) - 2)
    v = a[i[:, None], j] * (1 - (x - j)) + a[i[:, None], j + 1] * (x - j)
    p = v.mean(axis=0)
    p = p - 0.5 * (p[:5].mean() + p[-5:].mean())
    c = int(np.argmax(p[12:-12])) + 12
    lo = hi = c
    while lo > 0 and p[lo - 1] > 0.5 * p[c]:
        lo -= 1
    while hi < len(p) - 1 and p[hi + 1] > 0.5 * p[c]:
        hi += 1
    if lo == 0 or hi == len(p) - 1 or p[c] <= 0:
        return 0.0
    h = 0.5 * p[c]
    a0 = (p[lo] - h) / max(p[lo] - p[lo - 1], 1e-9)
    a1 = (p[hi] - h) / max(p[hi] - p[hi + 1], 1e-9)
    return float((hi - lo + a0 + a1) * 0.05)


def _dash(tr: Track, rows: np.ndarray) -> tuple[float, float, float] | None:
    """(line, gap, phase) of the dashed rows: the regular pattern that matches best."""
    sel = tr.style == 2
    if sel.sum() * ROW_M < 12.0:
        return None
    p = tr.paint[sel].astype(float) * 2 - 1
    s = rows[sel]
    best = None
    for line, gap in ((3.0, 6.0), (3.0, 9.0), (3.0, 3.0), (1.5, 1.5), (1.0, 1.0)):
        for period in np.arange(0.94, 1.061, 0.01) * (line + gap):
            for ph in np.arange(0.0, period, 0.5):
                want = ((s - ph) % period) < line * period / (line + gap)
                v = float(np.mean(p * (want * 2.0 - 1.0)))
                if best is None or v > best[0]:
                    best = (v, line * period / (line + gap), gap * period / (line + gap), ph)
    return best[1:] if best is not None and best[0] > 0.35 else None


def _erase(r: np.ndarray, tracks: list[Track], off: np.ndarray) -> np.ndarray:
    """`r` without what the (yellow) `tracks` already explain."""
    r = r.copy()
    for t in tracks:
        i = t.rows
        d = np.abs(off[None, :] - t.offset[i][:, None]) < 0.4
        r[i] = np.where(d, 0.0, r[i])
    return r


# --------------------------------------------------------------------------------------------
# Crosswalks
# --------------------------------------------------------------------------------------------

BAR_PERIODS_M = np.arange(0.9, 1.61, 0.1)  # painted: 1.2; cars and bicycle signs: 1.7-2
TILTS = np.arange(-4, 5) * 0.04  # a crosswalk is not always square to its road
LADDER_MIN = 0.075  # mean swing (luminance) of the bars across the road
LINES_MIN = 0.035


def read_crosswalk(px: np.ndarray) -> tuple[str | None, float | None, tuple[float, float]]:
    """("ladder", "lines" or None, its middle in metres down the strip, the two scores) of a
    strip across a road's mouth: `px` (T, L, 4) every 0.1 m, rows going away from the
    intersection, columns across the road. Bars are a regular ripple across the road over the
    crosswalk's length; plain lines are two bright rows about 3 m apart."""
    t, w = px.shape[:2]
    if t < 60 or w < 40 or np.isfinite(px[..., 0]).mean() < 0.9:
        return None, None, (0.0, 0.0)
    f = np.nan_to_num(px) / 255.0
    flat0 = f[..., :3] @ np.array([0.30, 0.59, 0.11])
    c = np.arange(w)
    ladder, lines = (0.0, 0), (0.0, 0)
    for tilt in TILTS:
        i = np.clip(np.arange(t)[:, None] + np.round(tilt * (c - w / 2)).astype(int), 0, t - 1)
        lum = flat0[i, c[None, :]]
        got = _ladder(lum), _two_lines(lum)
        ladder, lines = max(ladder, got[0]), max(lines, got[1])
    scores = (ladder[0], lines[0])
    if ladder[0] > LADDER_MIN:
        return "ladder", ladder[1] * COL_M, scores
    if lines[0] > LINES_MIN:
        return "lines", lines[1] * COL_M, scores
    return None, None, scores


def _ladder(lum: np.ndarray) -> tuple[float, int]:
    """(strength, row) of the strongest regular ripple across at least half the road."""
    t, w = lum.shape
    flat = lum - uniform_filter1d(lum, 21, axis=1, mode="nearest")
    band = np.clip(uniform_filter1d(flat, 26, axis=0, mode="nearest"), -0.12, 0.12)
    x = np.arange(w) * COL_M
    half = max(30, w // 2)
    ripple = np.zeros(t)
    for p in BAR_PERIODS_M:
        wave = band * np.exp(-2j * np.pi * x / p)[None, :]
        cum = np.concatenate([np.zeros((t, 1)), np.cumsum(wave, axis=1)], axis=1)
        amp = np.abs(cum[:, half:] - cum[:, :-half]) / half
        ripple = np.maximum(ripple, 2.0 * np.median(amp, axis=1))
    ripple = uniform_filter1d(ripple, 15)
    i = int(np.argmax(ripple))
    return float(ripple[i]), i


def _two_lines(lum: np.ndarray) -> tuple[float, int]:
    """(strength, middle row) of the best pair of bright rows 2.2-4 m apart."""
    near = uniform_filter1d(lum, 3, axis=0)
    side = np.maximum(np.roll(near, 6, axis=0), np.roll(near, -6, axis=0))
    ridge = np.clip(uniform_filter1d(lum, 2, axis=0) - side, -0.05, 0.12)
    row = np.percentile(uniform_filter1d(ridge, 15, axis=1), 40, axis=1)
    row[:8], row[-8:] = 0.0, 0.0
    row = maximum_filter1d(row, 3)
    best = (0.0, 0)
    for gap in range(22, 41, 2):
        both = np.minimum(row[:-gap], row[gap:])
        i = int(np.argmax(both))
        best = max(best, (float(both[i]), i + gap // 2))
    return best


# --------------------------------------------------------------------------------------------
# The whole mouth of a street at an intersection
# --------------------------------------------------------------------------------------------

MOUTH_TILTS = np.arange(-8, 9) * 0.05
WIDER_TILTS = (-0.5, -0.45, 0.45, 0.5)  # of two lines, from an island to the far corner
BARS_MIN = 0.074  # the bars' swing, in the weakest third of their length ...
BARS_PART, BARS_HALF = 0.076, 0.058  # ... or the best quarter and half of the road's width, ...
BARS_PART_M = (1.05, 1.35)  # ... with the bars at their usual distance
BARS_NONE = 0.045  # ... and what a car or a bike box reaches at most where there are none
PAIR_MIN = 4.6  # two thin lines stand out of the scatter of the other rows by this ...
PAIR_NONE = 3.0  # ... or by no more than this where there are none
BAND_NONE = 0.02  # a strip of brick or pale concrete ...
ISLAND_BAND = 0.045  # ... or an island in a driveway, which has no stop line
STOP_MIN = 0.06  # brightness of a stop line over the asphalt before and behind it


BRICK_SLOPES = np.arange(-14, 15) * 0.05
BRICK_WIDE = (26, 32, 38)  # rows: a crosswalk of brick or coloured, printed asphalt
BRICK_MIN = 0.02  # this much redder than the road before and behind it (0-1) ...
BRICK_BRIGHT = 1.15  # brick is never this much brighter than the road: that is sun between shadows
BRICK_PART = 0.4  # ... and by this share of that in most fifths of the road


@dataclass
class Brick:
    """A crosswalk of brick or red paving: its middle (a row at the middle column), rows per
    column it leans, rows it is wide, the pavement's colour (sRGB, 0-255) and its strength."""

    row: float
    slope: float
    wide: float
    colour: tuple[float, float, float]
    score: float
    parts: float


def read_brick(px: np.ndarray) -> Brick | None:
    """The red band across a street in a strip `px` (T, L, 3+) as for `read_mouth`."""
    t, w = px.shape[:2]
    if t < 90 or w < 32 or np.isfinite(px[..., 0]).mean() < 0.9:
        return None
    f = np.nan_to_num(px[..., :3]) / 255.0
    red = f[..., 0] - 0.5 * (f[..., 1] + f[..., 2])
    red = np.clip(red - np.median(red), -0.06, 0.09)
    c, mid = np.arange(w), (w - 1) / 2.0
    fifth = np.array_split(c, 5)
    best = (-1.0, 0, 0.0, 0)
    for slope in BRICK_SLOPES:
        i = np.arange(t)[:, None] + np.round(slope * (c - mid)).astype(int)
        g = red[np.clip(i, 0, t - 1), c[None, :]]
        g = np.where((i >= 0) & (i < t), g, np.nan)
        whole = np.isfinite(g).mean(axis=1) > 0.6
        cum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(np.nanmean(
            np.where(whole[:, None], g, 0.0), axis=1)))])  # fmt: skip
        for wide in BRICK_WIDE:
            n = 10
            k = np.arange(n + 3, t - wide - n - 3)
            inner = (cum[k + wide] - cum[k]) / wide
            before = (cum[k - 3] - cum[k - 3 - n]) / n
            after = (cum[k + wide + 3 + n] - cum[k + wide + 3]) / n
            v = inner - np.maximum(before, after)
            v[~(whole[k - 3] & whole[k + wide + 3])] = -1.0
            j = int(np.argmax(v))
            if v[j] > best[0]:
                best = (float(v[j]), int(k[j]), float(slope), wide)
    score, k, slope, wide = best
    if score < 0.5 * BRICK_MIN:
        return None
    i = np.clip(np.arange(-13, wide + 13)[:, None] + k
                + np.round(slope * (c - mid)).astype(int), 0, t - 1)  # fmt: skip
    g = red[i, c[None, :]]
    light = np.nanmean(f[i, c[None, :]], axis=(1, 2))
    if light[13:-13].mean() > BRICK_BRIGHT * max(light[:10].mean(), light[-10:].mean()):
        return None
    part = [g[13:-13, q].mean() - max(g[:10, q].mean(), g[-10:, q].mean()) for q in fifth]
    colour = np.median(f[i, c[None, :]][16:-16].reshape(-1, 3), axis=0) * 255.0
    return Brick(k + wide / 2.0, slope, float(wide), tuple(colour.tolist()), score,
                 float((np.array(part) > BRICK_PART * score).mean()))  # fmt: skip


@dataclass(frozen=True)
class StopLine:
    """A stop line at a stop sign: metres down the strip at `STOP_AT` across it, metres farther
    per metre to the right, white or yellow (as on private roads); `at` None: surely none."""

    at: float | None = None
    lean: float = 0.0
    colour: str = "white"
    strength: float = 0.0


@dataclass(frozen=True)
class Rainbow:
    """A crosswalk in the colours of the rainbow: its middle down the strip, metres down it per
    metre across, metres wide, and whether red is its near side."""

    at: float
    lean: float
    wide: float
    red_first: bool


@dataclass
class Mouth:
    """What the photo shows across a street's mouth (rows of `px`, metres down the strip).
    `kind`: the crosswalk's paint ("ladder", "lines"), None: none seen. `clear`: no trace of
    one either; `likely_clear`: hardly any."""

    kind: str | None = None
    at: float | None = None
    stop: float | None = None  # the stop line's middle, on the arriving half
    clear: bool = False
    likely_clear: bool = False
    scores: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # bars, pair, band, stop
    lean: float = 0.0  # metres down the strip per metre across it: the crosswalk ...
    stop_lean: float = 0.0  # ... and the stop line do not lie square to the road
    brick: Brick | None = None  # red paving across the road, also a faint one
    rainbow: Rainbow | None = None
    line: StopLine | None = None  # what stop signs go by: a line of the arriving lanes alone


STOP_AT = 0.22  # of the road's width, from the arriving side's curb
LINE_MIN, LINE_NONE = 0.07, 0.02  # how far a stop line stands out; nothing there does
LINE_ACROSS = 0.5  # as strong as this on the leaving half too: the edge of the crossed road
LINE_ROWS = 170  # no farther out than this
YELLOW_SHARE = 0.35
SHADE_MOST = 0.15  # of the arriving half in the shade: a line may be hidden there


def read_stop_line(px: np.ndarray, first: int, whole: bool = False) -> StopLine | None:
    """The stop line in a strip as for `read_mouth`, from the row `first` on; it crosses the
    arriving half only (`whole`: a one-way street's lanes all arrive). None: cannot tell."""
    t, w = px.shape[:2]
    if t < first + 40 or w < 32 or np.isfinite(px[..., 0]).mean() < 0.9:
        return None
    f = np.nan_to_num(px[..., :3]) / 255.0
    c = np.arange(w)
    mine = np.s_[:, 2 : w - 2] if whole else np.s_[:, 2 : max(25, int(w * 0.42))]
    other = np.s_[:, int(w * 0.62) : w - 2]
    best = StopLine()
    for tilt in MOUTH_TILTS:
        i = np.clip(np.arange(t)[:, None] + np.round(tilt * (c - w / 2)).astype(int), 0, t - 1)
        g = f[i, c[None, :]]
        # (yellow paint is hardly brighter than old asphalt, but it is yellow)
        looks = g @ np.array([0.30, 0.59, 0.11]), 0.5 * (g[..., 0] + g[..., 1]) - g[..., 2]
        bright, yellow = (np.maximum(_bar_rows(v[mine], 35), 0.0) for v in looks)
        row = bright + yellow
        if not whole:
            past = sum(np.maximum(_bar_rows(v[other], 50), 0.0) for v in looks)
            # (within a metre: read at a wrong tilt, one line lies at two places)
            row = np.where(maximum_filter1d(past, 27) > LINE_ACROSS * row, 0.0, row)
        row[:first], row[first + LINE_ROWS :] = 0.0, 0.0
        k = int(row.argmax())
        if row[k] > best.strength:
            at = (k + tilt * (STOP_AT * w - w / 2)) * COL_M
            colour = "yellow" if yellow[k] > YELLOW_SHARE * row[k] else "white"
            best = StopLine(float(at), float(tilt), colour, float(row[k]))
    if best.strength > LINE_MIN:
        return best
    lum = f[first:] @ np.array([0.30, 0.59, 0.11])
    shade = (lum[mine] < 0.7 * np.median(lum)).mean()
    return StopLine(strength=best.strength) if (
        best.strength < LINE_NONE and shade < SHADE_MOST) else None  # fmt: skip


def _bar_rows(v: np.ndarray, share: float) -> np.ndarray:
    """Per row how far a bar about half a metre wide stands out there; `share` per cent of the
    columns may show less of it."""
    part = uniform_filter1d(v, 4, axis=0)
    side = np.maximum(np.roll(part, 8, axis=0), np.roll(part, -8, axis=0))
    row = np.percentile(
        uniform_filter1d(np.clip(part - side, -0.05, 0.25), 7, axis=1), share, axis=1)  # fmt: skip
    row[:12], row[-12:] = 0.0, 0.0
    return row


def read_mouth(px: np.ndarray, rows: int = 210) -> Mouth:
    """The crosswalk and the stop line in a strip across a street's mouth: `px` (T, L, 4) as for
    `read_crosswalk`, the arriving lanes in the first columns. The crosswalk's middle lies in
    the first `rows`."""
    t, w = px.shape[:2]
    if t < 60 or w < 32 or np.isfinite(px[..., 0]).mean() < 0.9:
        return Mouth()
    f = np.nan_to_num(px[..., :3]) / 255.0
    c = np.arange(w)
    bars, pair, band, stop = (0.0, 0), (0.0, 0), 0.0, (0.0, 0, 0.0)
    part = (0.0, 0)
    for tilt in MOUTH_TILTS:
        i = np.clip(np.arange(t)[:, None] + np.round(tilt * (c - w / 2)).astype(int), 0, t - 1)
        g = f[i, c[None, :]]
        lum = g @ np.array([0.30, 0.59, 0.11])
        whole, some = _bars(lum[:rows])
        bars, part = max(bars, whole), max(part, some)
        pair = max(pair, _pair(lum[:rows]))
        band = max(band, _band(g[:rows]))
        s, row = _stop_bar(lum)
        stop = max(stop, (s, row + tilt * (0.22 * w - w / 2), tilt))
    for tilt in WIDER_TILTS:
        i = np.arange(min(rows, t))[:, None] + np.round(tilt * (c - w / 2)).astype(int)
        i = np.clip(i, 0, t - 1)
        pair = max(pair, _pair(f[i, c[None, :]] @ np.array([0.30, 0.59, 0.11])))
    scores = (bars[0], pair[0], band, stop[0])
    out = Mouth(scores=scores, stop=stop[1] * COL_M if stop[0] > STOP_MIN else None)
    out.stop_lean = float(stop[2]) if out.stop is not None else 0.0
    if bars[0] > BARS_MIN or part[0] > BARS_PART:  # (a car or a tree hides the rest)
        row, out.lean = _lean(f, bars[1] if bars[0] > BARS_MIN else part[1], "ladder")
        out.kind, out.at = "ladder", row * COL_M
        return out
    kind, at, _ = read_crosswalk(px[:rows])
    if kind != "lines" and pair[0] > PAIR_MIN:
        kind, at = "lines", pair[1] * COL_M
    if kind == "lines":
        row, out.lean = _lean(f, int(round(at / COL_M)), "lines")
        out.kind, out.at = kind, row * COL_M
    out.clear = (out.kind is None and bars[0] < BARS_NONE and pair[0] < PAIR_NONE
                 and band < (BAND_NONE if out.stop is not None else ISLAND_BAND))  # fmt: skip
    # With a stop line, a car or the shadow of a wire hides less than a crosswalk shows.
    out.likely_clear = out.clear or (
        out.kind is None and out.stop is not None and bars[0] < 0.07 and pair[0] < 4.2
        and band < BAND_NONE
    )  # fmt: skip
    return out


LEANS = np.arange(-48, 49) * 0.0125
LEAN_BETTER = 1.12  # a leaning crosswalk fits this much better than a square one


def _lean(f: np.ndarray, row: int, kind: str) -> tuple[float, float]:
    """(middle row at the middle column, rows per column) of the crosswalk found near `row`."""
    lum = f @ np.array([0.30, 0.59, 0.11])
    t, w = lum.shape
    c, mid = np.arange(w), (w - 1) / 2.0
    if kind == "lines":
        near = uniform_filter1d(lum, 2, axis=0)
        wide = uniform_filter1d(lum, 3, axis=0)
        v = np.clip(near - np.maximum(np.roll(wide, 5, 0), np.roll(wide, -5, 0)), -0.02, 0.05)
    else:
        v = np.clip(lum - np.median(lum, axis=0), -0.1, 0.35)
    rows = np.arange(max(row - 45, 0), min(row + 46, t))
    best: dict[bool, tuple[float, float, float]] = {}
    for lean in LEANS:
        i = np.clip(rows[:, None] + np.round(lean * (c - mid)).astype(int), 0, t - 1)
        p = v[i, c[None, :]].mean(axis=1)
        if kind == "lines":
            got = [(float((p[:-g] + p[g:]).max()), int((p[:-g] + p[g:]).argmax()) + g / 2)
                   for g in range(22, 41, 2)]  # fmt: skip
        else:
            cum = np.concatenate([[0.0], np.cumsum(p)])
            got = []
            for g in (24, 28, 32, 36):
                k = np.arange(9, len(p) - g - 9)
                e = ((cum[k + g] - cum[k]) / g
                     - 0.5 * (cum[k] - cum[k - 8] + cum[k + g + 8] - cum[k + g]) / 8)  # fmt: skip
                got.append((float(e.max()), int(k[e.argmax()]) + g / 2))
        top = max(got)
        for square in (True, False):
            if (abs(lean) < 1e-9 or not square) and top[0] > best.get(square, (-9.0,))[0]:
                best[square] = (top[0], float(rows[0] + top[1]), float(lean))
    a, b = best[False], best[True]
    if abs(a[1] - row) > 25:
        return float(row), 0.0
    return a[1:] if a[0] > LEAN_BETTER * max(b[0], 1e-6) else (b[1], 0.0)


def _bars(lum: np.ndarray) -> tuple[tuple[float, int], tuple[float, int]]:
    """(strength, row) of bars across the road that go on over 2.6 m along it, leaning or not:
    the teeth of a bike box are shorter, a car is no regular pattern. And the same of the
    clearest quarter of the road's width, for bars at the distance they are usually painted at."""
    t, w = lum.shape
    half = int(np.clip(w // 3, 30, 60))
    if w <= half or t < 30:
        return (0.0, 0), (0.0, 0)
    flat = lum - uniform_filter1d(lum, 21, axis=1, mode="nearest")
    band = np.clip(uniform_filter1d(flat, 8, axis=0, mode="nearest"), -0.12, 0.12)
    x = np.arange(w) * COL_M
    best = part = (0.0, 0)
    for p in BAR_PERIODS_M:
        wave = band * np.exp(-2j * np.pi * x / p)[None, :]
        cum = np.concatenate([np.zeros((t, 1)), np.cumsum(wave, axis=1)], axis=1)
        a = 2.0 * (cum[:, half:] - cum[:, :-half]) / half
        third = np.stack([a[:-18], a[9:-9], a[18:]])
        one, two = third[1] * np.conj(third[0]), third[2] * np.conj(third[1])
        steady = ((np.abs(np.angle(one)) < 1.9) & (np.abs(np.angle(two)) < 1.9)
                  & (np.abs(np.angle(two * np.conj(one))) < 0.9))  # fmt: skip
        v = np.where(steady, np.abs(third).min(axis=0), 0.0)
        half_of, quarter = np.quantile(v, (0.5, 0.75), axis=1)
        i = int(np.argmax(half_of))
        k = int(np.argmax(np.where(half_of > BARS_HALF, quarter, 0.0)))
        best = max(best, (float(half_of[i]), i + 9))
        if BARS_PART_M[0] < p < BARS_PART_M[1] and half_of[k] > BARS_HALF:
            part = max(part, (float(quarter[k]), k + 9))
    return best, part


def _pair(lum: np.ndarray) -> tuple[float, int]:
    """(strength, middle row) of two thin bright rows 2.2-4 m apart over most of the road: how
    far the fainter one stands out of the scatter of all rows."""
    near, wide = uniform_filter1d(lum, 2, axis=0), uniform_filter1d(lum, 3, axis=0)
    side = np.maximum(np.roll(wide, 5, axis=0), np.roll(wide, -5, axis=0))
    ridge = np.clip(near - side, -0.03, 0.03)
    quarter = np.sort([ridge[:, k].mean(axis=1)
                       for k in np.array_split(np.arange(lum.shape[1]), 4)], axis=0)  # fmt: skip
    # One quarter may be hidden by a car or a tree.
    row = quarter[1:].mean(axis=0) if lum.shape[1] >= 60 else quarter.mean(axis=0)
    row[:7], row[-7:] = -0.02, -0.02
    mid = np.median(row)
    z = (row - mid) / (1.48 * np.median(np.abs(row - mid)) + 0.0012)
    z = maximum_filter1d(z, 3)
    best = (0.0, 0)
    for gap in range(22, 41, 2):
        both = np.minimum(z[:-gap], z[gap:])
        i = int(np.argmax(both))
        best = max(best, (float(both[i]), i + gap // 2))
    return best


def _band(rgb: np.ndarray) -> float:
    """How much a strip 2.4-3.6 m wide across the road is paler or redder than before and
    behind it: a crosswalk of brick or concrete."""
    best = 0.0
    lum = rgb @ np.array([0.30, 0.59, 0.11])
    for q, scale in ((lum, 0.6), (rgb[..., 0] - rgb[..., 2], 1.6)):
        edge = uniform_filter1d(q, 8, axis=0)
        for wide in (24, 30, 36):
            h = wide // 2 + 7
            mid = uniform_filter1d(q, wide - 6, axis=0)
            d = scale * np.minimum(mid - np.roll(edge, h, axis=0), mid - np.roll(edge, -h, axis=0))
            v = np.percentile(uniform_filter1d(d, 9, axis=1), 30, axis=1)
            best = max(best, float(v[h + 4 : -h - 4].max(initial=0.0)))
    return best


def _stop_bar(lum: np.ndarray) -> tuple[float, int]:
    """(strength, row) of the first bright bar about half a metre wide across the arriving
    lanes."""
    part = uniform_filter1d(lum[:, 2 : max(25, int(lum.shape[1] * 0.42))], 4, axis=0)
    side = np.maximum(np.roll(part, 8, axis=0), np.roll(part, -8, axis=0))
    ridge = uniform_filter1d(np.clip(part - side, -0.05, 0.25), 7, axis=1)
    row = np.percentile(ridge, 30, axis=1)
    row[:12], row[-12:] = 0.0, 0.0
    top = float(row.max())
    i = int(np.flatnonzero(row >= 0.7 * top)[0])
    i += int(np.argmax(row[i : i + 6]))
    return float(row[i]), i

