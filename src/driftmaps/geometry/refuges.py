"""The small islands in the middle of a street: a refuge at a crossing, a short concrete median.

OSM only says that a street is split for a few dozen metres (`geo.splits` closes such splits); the
aerial photo shows what stands there. Along the middle line each cross section is read for a strip
that is no asphalt: paler (concrete) or green, `WIDE_M` wide, with asphalt on both sides. A yellow
line or hatching is paint, not an island. Where the strip goes on for at least `SEEN_M` it is
one island of an even width, with round ends. Without a photo there is an island only where the
halves were drawn so far apart (`APART_M`) that one fits between two lanes."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import shapely
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    label,
    median_filter,
    uniform_filter,
    uniform_filter1d,
)

from driftmaps.geo.splits import mouth_halves

__all__ = ["corner_islands", "islands_of", "read_island"]

STEP_M = 0.5
COL_M = 0.1
REACH_M = 5.0  # the cross section, each side
SIDE_M = 2.4  # the island's middle is this near the street's
WIDE_M = (0.8, 3.6)  # ... at one cross section
BUILT_M = (1.3, 3.0)  # ... on the whole: less is the pavement between two yellow lines
PALER = 1.14  # than the asphalt beside it
GREEN = 0.04  # (summer or spring grass and shrubs)
YELLOW = 0.12  # warmer than the asphalt by this much: paint
LEAST_M = 5.0
SEEN_M = 7.5  # ... in the photo, whose smoothing draws a car out to 7 m
GAP_M = 4.0  # a shadow or a crossing path across an island
APART_M = 6.8
FACE_M2 = 2500.0  # a right-turn lane and the two streets it joins enclose no more than this
LINK_M = 120.0
KERB_M = 0.25  # an island's edge is this far off the lanes
ROUND_M = 0.8
CORNER_M2 = 8.0
BARE = 0.45  # as much of an island's ground is no asphalt, at least
BRICK = 1.08  # paler than the asphalt by this much: brick, old concrete
RIM_M, BRICK_LEAST_M2 = 0.55, 2.0  # an island's curb; its top inside that
# Red pavers there: redder than the road (red less green 0.15; bare soil 0.07: that is brown),
# not green (NDVI; grass from 0.17 on), and no pale concrete.
BRICK_RED, BRICK_LEAF, BRICK_PALE = 0.11, 0.16, 1.5
# A bed of them in a concrete island of this size at most.
BED_M2, BED_LOOK_M, BED_RED, BED_FULL = 150.0, 0.15, 0.075, 0.75
BED_LEAST, BED_MOST = 0.12, 0.8  # of its top
LOOK_M = 0.3
OFF_STREET = frozenset(
    {"service", "track", "footway", "path", "cycleway", "steps", "pedestrian"}
)
PART_WAY = 0.6  # an island ends where it loses this much of its paleness
LANES_M = 5.0  # what two lanes' middles are apart without an island, at least


def read_island(rgbn: np.ndarray) -> list[tuple[int, int, float, float]]:
    """(first, last station, middle, width) of the islands in a street's cross sections
    `rgbn` (N, M, 3 or 4), `STEP_M` x `COL_M`, the street's middle in the middle column."""
    px = np.asarray(rgbn, float)
    n, m = px.shape[:2]
    off = (np.arange(m) - 0.5 * (m - 1)) * COL_M
    lum = px[..., :3].mean(axis=2)
    warm = (px[..., 0] - px[..., 2]) / np.maximum(lum, 1.0)
    green = (px[..., 1] - np.maximum(px[..., 0], px[..., 2])) / np.maximum(lum, 1.0)
    lum, warm, green = (uniform_filter1d(uniform_filter1d(a, 7, axis=0), 3, axis=1)
                        for a in (lum, warm, green))  # fmt: skip
    beside = np.abs(off) > 2.2
    road = np.nanmedian(np.where(beside, lum, np.nan), axis=1)
    road = median_filter(road, min(41, n | 1), mode="nearest")[:, None]
    tint = np.nanmedian(np.where(beside, warm, np.nan), axis=1)
    tint = median_filter(tint, min(41, n | 1), mode="nearest")[:, None]
    solid = (lum > PALER * road) & (warm < tint + YELLOW) | (green > GREEN)
    mid, wide = np.full(n, np.nan), np.zeros(n)
    for i in range(n):
        runs, k = label(solid[i])
        for j in range(1, k + 1):
            c = np.flatnonzero(runs == j)
            w, at = len(c) * COL_M, float(off[c].mean())
            if WIDE_M[0] <= w <= WIDE_M[1] and abs(at) <= SIDE_M and w > wide[i]:
                mid[i], wide[i] = at, w
    seen = median_filter((wide > 0).astype(np.uint8), 9, mode="nearest") > 0
    k = int(GAP_M / STEP_M)
    seen = binary_closing(np.pad(seen, k), np.ones(k + 1))[k:-k]
    out = []
    runs, k = label(seen)
    for j in range(1, k + 1):
        c = np.flatnonzero(runs == j)
        real = c[wide[c] > 0]
        if len(c) * STEP_M < SEEN_M or len(real) < 0.7 * len(c):
            continue
        at = float(np.median(mid[real]))
        if np.mean(np.abs(mid[real] - at) < 0.7) < 0.75:  # (a car, a shadow's edge)
            continue
        width = float(np.median(wide[real]))
        if width < BUILT_M[0]:
            continue
        # The asphalt between two painted lines that lead up to an island looks a little paler
        # than the lanes; the island is much paler (or green).
        core = np.abs(off - at) < max(0.35, 0.25 * width)
        pale = np.median(lum[c][:, core], axis=1) / road[c, 0] - 1.0
        grown = np.median(green[c][:, core], axis=1) > GREEN
        solid_here = grown | (pale > PART_WAY * np.percentile(pale, 75))
        solid_here = median_filter(solid_here.astype(np.uint8), 5, mode="nearest") > 0
        k = np.flatnonzero(solid_here)
        if len(k) == 0 or (k[-1] - k[0]) * STEP_M < SEEN_M:
            continue
        out.append((int(c[k[0]]), int(c[k[-1]]), at, width))
    return out


def islands_of(splits: Sequence, projection, ground=None) -> list[shapely.Polygon]:
    """The islands (AC XZ) that stand where the `splits` (`splits.ClosedSplit`) were."""
    out = []
    for sp in splits:
        xy = np.asarray(projection.to_xy(sp.lonlat))
        line = shapely.LineString(xy * [1.0, -1.0])
        if line.length < LEAST_M:
            continue
        s = np.arange(0.0, line.length, STEP_M)
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, s))
        t = np.gradient(p, axis=0)
        t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
        left = np.stack([t[:, 1], -t[:, 0]], axis=1)
        px = None
        if ground is not None:
            off = np.arange(-REACH_M, REACH_M + 0.5 * COL_M, COL_M)
            at = p[:, None, :] + off[None, :, None] * left[:, None, :]
            px = ground.sample_at(at.reshape(-1, 2), 0.15).reshape(len(s), len(off), -1)
        if px is not None and np.isfinite(px[..., :3]).all(axis=2).mean() > 0.95:
            found = read_island(np.nan_to_num(px))
        else:
            far = np.interp(s, np.linspace(0.0, line.length, len(sp.apart)), sp.apart)
            k = np.flatnonzero(far >= APART_M)
            found = []
            if len(k) * STEP_M >= LEAST_M:
                found = [(int(k[0]), int(k[-1]), 0.0, float(np.median(far[k])) - LANES_M)]
        for a, b, at, wide in found:
            wide = float(np.clip(wide, *BUILT_M))
            trim = int(round(0.5 * wide / STEP_M))
            q = (p + at * left)[a + trim : b - trim + 1]
            if len(q) >= 2:
                out.append(shapely.LineString(q).simplify(0.05).buffer(0.5 * wide, quad_segs=4))
    return out


def corner_islands(
    ways: Iterable, lanes: shapely.Geometry, ground=None
) -> list[tuple[shapely.Polygon, str]]:
    """The islands between a right-turn lane (a `*_link`) and the corner it cuts, and between
    the halves of a side street that splits at its mouth (`splits.mouth_halves`), with their
    kind: "raised_concrete" or "raised_grass". `ways`: the streets as OSM has them (`xz`, `tags`);
    `lanes`: the carriageways without the corners' curves. Where the photo shows bare asphalt
    there (a painted island) there is none."""
    lines, links = [], []
    ways = list(ways)
    halves = {w.id for pair in mouth_halves(ways, lambda w: w.xz) for w in pair}
    for w in ways:
        hw = w.tags.get("highway", "")
        if len(w.xz) < 2 or not hw or w.tags.get("bridge", "no") not in ("no", ""):
            continue
        if w.id not in halves and hw in OFF_STREET:
            continue
        line = shapely.LineString(w.xz)
        lines.append(line)
        if w.id in halves or hw.endswith("_link") and line.length <= LINK_M:
            links.append(line)
    if not links:
        return []
    near = shapely.union_all(links).buffer(LINK_M)
    lines = [ln for ln in lines if ln.intersects(near)]
    out = []
    for face in shapely.get_parts(shapely.polygonize([shapely.union_all(lines)])):
        rim = face.exterior.buffer(0.01)
        if face.area > FACE_M2 or max(ln.intersection(rim).length for ln in links) < 8.0:
            continue
        # The streets were moved onto the photo's: what they enclose now is the island.
        zone = face.buffer(4.0)
        for p in shapely.get_parts(zone.difference(lanes.buffer(KERB_M))):
            if p.distance(zone.exterior) < 0.01 or not p.intersects(face):
                continue
            p = p.buffer(-ROUND_M).buffer(ROUND_M, quad_segs=6)
            for q in shapely.get_parts(p):
                if q.area < CORNER_M2:
                    continue
                q, kind = _as_seen(q, lanes, ground)
                q = q.buffer(-ROUND_M).buffer(ROUND_M, quad_segs=6)
                if q.area >= CORNER_M2 and q.geom_type == "Polygon":
                    out.append((q.simplify(0.05), kind))
    return out


def kind_of(island: shapely.Polygon, lanes, ground) -> str:
    """"raised_grass" or "raised_concrete", for an island that is known to stand there."""
    kind = _as_seen(island, lanes, ground)[1]
    return kind or "raised_concrete"


def bricked(island: shapely.Polygon, lanes, pixels) -> bool:
    """Whether the photo (`pixels`: red, green, blue, infrared at points) shows a top of red
    pavers inside the island's curb: redder than the road beside it, and nothing growing."""
    inner = island.buffer(-RIM_M)
    if inner.is_empty or inner.area < BRICK_LEAST_M2:
        return False

    def look(area) -> np.ndarray:
        x0, z0, x1, z1 = area.bounds
        step = max(LOOK_M, float(np.sqrt((x1 - x0) * (z1 - z0) / 2e5)))
        xz = np.stack(np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step)), axis=-1)
        xz = xz.reshape(-1, 2)
        px = np.asarray(pixels(xz[shapely.contains_xy(area, *xz.T)]), float).reshape(-1, 4)
        return px[np.isfinite(px).all(axis=1)]

    beside = island.buffer(5.0).difference(island.buffer(1.0)).intersection(lanes)
    if beside.is_empty:
        return False
    top, road = look(inner), look(beside)
    if len(top) < 20 or len(road) < 20:
        return False
    top, road = np.median(top, axis=0), np.median(road, axis=0)
    red = top[:3] / top[:3].mean() - road[:3] / road[:3].mean()
    leaf = (top[3] - top[0]) / (top[3] + top[0] + 1.0)
    return bool(red[0] - red[1] > BRICK_RED and leaf < BRICK_LEAF
                and top[:3].mean() < BRICK_PALE * road[:3].mean())  # fmt: skip


def brick_bed(island: shapely.Polygon, lanes, pixels) -> shapely.Geometry | None:
    """The beds of red pavers in the top of a concrete island, as the photo shows them; None:
    there are none (or the whole top is of them: `bricked`)."""
    inner = island.buffer(-0.5 * RIM_M)
    beside = island.buffer(5.0).difference(island.buffer(1.0)).intersection(lanes)
    if inner.is_empty or inner.area < BRICK_LEAST_M2 or beside.is_empty or island.area > BED_M2:
        return None
    box = shapely.get_coordinates(shapely.minimum_rotated_rectangle(inner))[:3]
    sides = np.diff(box, axis=0)
    long = np.hypot(*sides.T)
    if long.min() < 4 * BED_LOOK_M:
        return None
    u, v = (np.arange(0.5 * BED_LOOK_M, n, BED_LOOK_M) for n in long)
    unit = sides / long[:, None]
    xz = box[0] + u[:, None, None] * unit[0] + v[None, :, None] * unit[1]
    px = np.asarray(pixels(xz.reshape(-1, 2)), float).reshape(*xz.shape[:2], -1)[..., :4]
    x0, z0, x1, z1 = beside.bounds
    by = np.stack(np.meshgrid(np.arange(x0, x1, LOOK_M), np.arange(z0, z1, LOOK_M)), axis=-1)
    by = by.reshape(-1, 2)
    road = np.asarray(pixels(by[shapely.contains_xy(beside, *by.T)]), float)
    road = road[np.isfinite(road).all(axis=1)] if len(road) else road
    if len(road) < 20 or np.isfinite(px).mean() < 0.9:
        return None
    px, road = np.nan_to_num(px), np.median(road, axis=0)
    light = np.maximum(px[..., :3].mean(axis=2), 1.0)
    hue = (px[..., 0] - px[..., 1]) / light - (road[0] - road[1]) / road[:3].mean()
    leaf = (px[..., 3] - px[..., 0]) / (px[..., 3] + px[..., 0] + 1.0)
    red = (uniform_filter(hue, 3) > BED_RED) & (leaf < BRICK_LEAF)
    red &= shapely.contains_xy(inner, xz[..., 0], xz[..., 1])
    runs, n = label(binary_opening(red, np.ones((3, 3), bool)))
    beds = []
    for k in range(1, n + 1):
        i, j = np.nonzero(runs == k)
        if len(i) * BED_LOOK_M**2 < BRICK_LEAST_M2:
            continue
        cells = xz[i, j]
        half = 0.5 * BED_LOOK_M * (unit[0] + unit[1]), 0.5 * BED_LOOK_M * (unit[0] - unit[1])
        boxes = [cells + half[0], cells + half[1], cells - half[0], cells - half[1]]
        seen = shapely.union_all(shapely.polygons(np.stack(boxes, axis=1)), grid_size=0.01)
        hull = seen.convex_hull.simplify(0.15)
        block = shapely.minimum_rotated_rectangle(seen).buffer(-0.04, join_style="mitre")
        if seen.area > BED_FULL * block.area:  # laid in straight lines, as far as it goes
            beds.append(block)
        else:
            beds.append(hull if seen.area > BED_FULL * hull.area else seen.simplify(0.2))
    got = shapely.union_all(beds).intersection(inner).simplify(0.03) if beds else shapely.Polygon()
    # (a few shrubs in a big one are no bed of brick)
    return got if BED_LEAST * inner.area < got.area < BED_MOST * inner.area else None


def _as_seen(island: shapely.Polygon, lanes, ground) -> tuple[shapely.Geometry, str | None]:
    """What stands on the ground that the lanes leave: its outline in the photo, its kind."""
    guess = "raised_concrete" if island.area < 60.0 else "raised_grass"
    if ground is None:
        return island, guess

    def look(area) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x0, z0, x1, z1 = area.bounds
        x, z = np.meshgrid(np.arange(x0, x1, LOOK_M), np.arange(z0, z1, LOOK_M))
        xz = np.stack([x.ravel(), z.ravel()], axis=1)
        px = ground.sample_at(xz, 0.15)[:, :3]
        ok = shapely.contains_xy(area, xz) & np.isfinite(px).all(axis=1)
        return px.reshape(*x.shape, 3), ok.reshape(x.shape), xz.reshape(*x.shape, 2)

    px, on, xz = look(island)
    road, by, _ = look(island.buffer(5.0).intersection(lanes))
    if on.sum() < 20 or by.sum() < 20:
        return island, guess
    base = np.median(road[by], axis=0)
    px = uniform_filter(np.nan_to_num(px), size=(3, 3, 1))
    lum = px.mean(axis=2)
    # (soil and winter grass are browner than asphalt, summer grass is greener)
    tint = px / np.maximum(lum, 1.0)[..., None] - base / base.mean()
    soft = (tint[..., 0] - tint[..., 2] > 0.09) | (tint[..., 1] > 0.03)
    pale = lum > BRICK * base.mean()
    solid, k = label(binary_opening((soft | pale) & on, np.ones((3, 3))))
    if not k:
        return shapely.Polygon(), None
    size = np.bincount(solid.ravel())[1:]
    solid = solid == 1 + int(np.argmax(size))
    seen = shapely.MultiPoint(xz[solid]).convex_hull.buffer(0.5 * LOOK_M).intersection(island)
    if size.max() * LOOK_M**2 < BARE * seen.area:
        return shapely.Polygon(), None
    return seen, "raised_grass" if np.mean((soft & ~pale)[solid]) > 0.5 else "raised_concrete"
