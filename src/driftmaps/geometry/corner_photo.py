"""How wide the curb at a street corner swings, measured in the aerial photo.

Two roads and a radius give a corner; the radius comes from a table (`corner_radius`) unless
the photo shows it. Every radius in `RADII` is laid between the same two roads, and the one
wins whose inside looks like this road's own asphalt and whose outside does not. Where no
radius separates the two well (shadow, a paved lot, parked cars), the answer is None."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter, grey_opening

RADII = (3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 14.0, 16.0, 19.0, 22.0, 26.0, 30.0)
STEP_M = 0.15
PAINT_M = 0.9  # bright marks narrower than this are paint on the road, not a sidewalk
ROAD_NEAR_M = 9.0  # the asphalt to compare with lies this close to the corner
ROAD_INSIDE_M = 1.5  # ... and this far from the roads' edges
ROAD_LEAST_M2 = 9.0
PAVINGS_APART = 4.0  # two asphalts differ by this many times the spread within each ...
PAVING_LEAST = 0.15  # ... and each covers this share of the road
SCORE_WIDEST = 0.85  # the widest radius is only believed when it fits this well
SCORE_LEAST = 0.6  # 1: every bit of the corner agrees, 0: as much against as for
BETTER_BY = 0.1  # than the rule's corner, or that one stays
TILE_M, TILE_REACH_M = 6.0, 9.0  # the road near a spot: in its tile and this far round it
BEHIND_M = 2.0  # this strip behind the curb ...
BEHIND_LESS = 0.5  # ... looks this much less like the road than what is in front of it
WIDEST_M2 = 420.0  # a larger patch lies between two roads side by side: no corner


def fills(roads: shapely.Geometry) -> list[shapely.Geometry]:
    """What each of `RADII` adds to the `roads`."""
    return [roads.buffer(r, quad_segs=12).buffer(-r, quad_segs=12).difference(roads) for r in RADII]


def _parts(g: shapely.Geometry) -> list[shapely.Polygon]:
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0.05]


def _spread(v: np.ndarray, mid) -> np.ndarray:
    return 1.48 * np.median(np.abs(v - mid), axis=0)


def like_road(px: np.ndarray, road: np.ndarray) -> np.ndarray | None:
    """(H, W) from 1 (looks like the pixels of `road`) to -1 (does not), of an RGB(N) photo."""
    if road.sum() * STEP_M**2 < ROAD_LEAST_M2:
        return None
    lum, tint, _ = _colours(px)
    return _alike(lum, tint, lum[road], tint[road])


def like_road_here(
    px: np.ndarray, road: np.ndarray, where: np.ndarray | None = None
) -> np.ndarray | None:
    """`like_road`, but every spot is compared with the road near it: one arm of an
    intersection was repaved, the next one was not. Only `where` that is asked (else 0)."""
    if road.sum() * STEP_M**2 < ROAD_LEAST_M2:
        return None
    lum, tint, known = _colours(px)
    n, reach = int(round(TILE_M / STEP_M)), int(round(TILE_REACH_M / STEP_M))
    out = np.zeros(lum.shape)
    few = np.s_[::3, ::3]  # neighbouring pixels say the same
    for i in range(0, lum.shape[0], n):
        for j in range(0, lum.shape[1], n):
            tile = np.s_[i : i + n, j : j + n]
            if where is not None and not where[tile].any():
                continue
            for r in (reach, 2 * reach, max(lum.shape)):  # (a narrow street has little of it)
                wide = np.s_[max(i - r, 0) : i + n + r, max(j - r, 0) : j + n + r]
                near = road[wide][few]
                if near.sum() * 9 * STEP_M**2 > ROAD_LEAST_M2:
                    break
            # (the road has moved somewhere else since it was last asked about, mostly)
            key = (i, j, r, near.tobytes())
            if key not in known:
                known[key] = _alike(
                    lum[tile], tint[tile], lum[wide][few][near], tint[wide][few][near]
                )
            out[tile] = known[key]
    return out


# The colours of the last few photos, and what each of their tiles looked like beside which road.
_LAST: dict[int, tuple[np.ndarray, np.ndarray, dict]] = {}


def _colours(px: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Brightness and tint without the paint, and `like_road_here`'s tiles so far. An
    intersection is asked about again and again while its edges move, so the last few are kept."""
    key = hash(np.ascontiguousarray(px).tobytes())
    got = _LAST.get(key)
    if got is None:
        got = (*_colours_of(px), {})
        while len(_LAST) > 2:
            _LAST.pop(next(iter(_LAST)), None)
        _LAST[key] = got
    return got


def _colours_of(px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = int(round(PAINT_M / STEP_M))
    f = np.stack([gaussian_filter(grey_opening(px[..., k], (n, n)), 1.5)
                  for k in range(3)], axis=-1)  # fmt: skip
    lum = f.mean(axis=-1)
    tint = f / np.maximum(lum, 1.0)[..., None]
    return lum, tint


def _alike(lum: np.ndarray, tint: np.ndarray, road: np.ndarray, hues: np.ndarray) -> np.ndarray:
    out = np.full(lum.shape, -1.0)
    for part in _pavings(road):
        ours, hue = road[part], hues[part]
        m, t = np.median(ours), np.median(hue, axis=0)
        off = np.maximum(
            np.abs(lum - m) / max(3.0 * float(_spread(ours, m)), 12.0),
            (np.abs(tint - t) / np.maximum(3.5 * _spread(hue, t), 0.02)).max(axis=-1),
        )
        out = np.maximum(out, np.clip(1.5 - off, -1.0, 1.0))
    return out


def _pavings(lum: np.ndarray) -> list[np.ndarray]:
    """The asphalts among a road's pixels, as masks: one, or an old grey and a new dark one."""
    low, high = np.percentile(lum, [10, 90])
    for _ in range(8):
        cut = 0.5 * (low + high)
        dark = lum < cut
        if not dark.any() or dark.all():
            return [np.ones(len(lum), bool)]
        low, high = np.median(lum[dark]), np.median(lum[~dark])
    within = max(float(_spread(lum[dark], low)), float(_spread(lum[~dark], high)), 1.0)
    if high - low < PAVINGS_APART * within or min(dark.mean(), 1.0 - dark.mean()) < PAVING_LEAST:
        return [np.ones(len(lum), bool)]
    return [dark, ~dark]


USUAL = 11  # so many of `RADII` are tried first: wider ones reach into the next corner


def measure(sample, roads, corner, others, laid=None):
    """(the corner as photographed, its radius, its score) between `roads`, in place of the
    rule's `corner`; None keeps that one. `others`: the junction's other corners, whose ground
    is not this one's. `sample(xz (K, 2))` gives the photo's RGB(N)."""
    laid = fills(roads) if laid is None else laid
    got = _measure(sample, roads, corner, others, laid[:USUAL])
    if got is not None and got[1] < RADII[USUAL - 1]:
        return got
    wider = _measure(sample, roads, corner, others, laid)
    return wider if wider is not None and wider[1] >= RADII[USUAL - 1] else got


def _measure(sample: Callable[[np.ndarray], np.ndarray], roads: shapely.Geometry,
            corner: shapely.Geometry, others: list[shapely.Geometry],
            laid: list[shapely.Geometry] | None = None,
            ) -> tuple[shapely.Geometry, float, float] | None:  # fmt: skip
    zones = [
        p for p in _parts(laid[-1].buffer(0.02)) if p.intersection(corner).area > 0.5 * corner.area
    ]
    if len(zones) != 1 or zones[0].area > WIDEST_M2:
        return None
    zone = zones[0]
    if any(zone.intersection(o).area > 0.3 for o in others):
        return None
    near = zone.buffer(ROAD_NEAR_M)
    x0, z0, x1, z1 = near.bounds
    xs, zs = np.arange(x0, x1, STEP_M), np.arange(z0, z1, STEP_M)
    gx, gz = np.meshgrid(xs, zs)
    px = np.asarray(sample(np.stack([gx.ravel(), gz.ravel()], axis=1)), float)
    px = px.reshape(len(zs), len(xs), -1)
    if not np.isfinite(px[..., :3]).all():
        return None
    road = shapely.contains_xy(roads.buffer(-ROAD_INSIDE_M).intersection(near), gx, gz)
    alike = like_road(px, road)
    if alike is None:
        return None
    here = shapely.contains_xy(zone, gx, gz)
    whole = float(np.abs(alike[here]).sum())
    if whole <= 0:
        return None

    def score(g: shapely.Geometry) -> float:
        inside = here & shapely.contains_xy(g, gx, gz)
        return float(alike[inside].sum() - alike[here & ~inside].sum()) / whole

    got = [score(g) for g in laid]
    k = int(np.argmax(got))
    if got[k] < SCORE_LEAST or got[k] < score(corner) + BETTER_BY:
        return None
    # An end of the range is where a corner lands that is none: nothing paved between the two
    # roads (a building's shadow), or everything (a lot, a sidewalk as grey as the road).
    if k == 0 or (k == len(laid) - 1 and got[k] < SCORE_WIDEST):
        return None
    # Behind the curb it must stop looking like the road.
    behind = laid[k].intersection(zone).buffer(BEHIND_M).difference(laid[k].buffer(0.3))
    behind = shapely.contains_xy(behind.difference(roads.buffer(0.6)), gx, gz)
    front = here & shapely.contains_xy(laid[k], gx, gz)
    if not behind.any() or alike[behind].mean() > alike[front].mean() - BEHIND_LESS:
        return None
    return laid[k].intersection(zone), RADII[k], got[k]
