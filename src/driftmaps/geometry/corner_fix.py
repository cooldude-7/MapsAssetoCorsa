"""The last word at an intersection: the inspection's own findings (`mapcheck.photo_edge`) are
put right while the map is built, and then inspected again."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import shapely

from driftmaps.geometry.clip import only_areas
from driftmaps.geometry.outline_photo import ALONG_M, STEEP, Edge

ROUNDS = 3
EASE_M = 6.0  # beside what was wrong the edge comes back to where it was over this length
ASIDE_M = 1.5  # an edge is moved this far beyond the ends of what was wrong
SMOOTH_M = 3.0  # what is read from one half metre to the next is not followed
MOST_M = 3.0
TURN = 0.55  # radians over 2 m: more is a kink (a curb's corner of 4 m radius turns 0.5)


def inspected(now: shapely.Geometry, read: Callable) -> list[tuple[Edge, list]]:
    """Per ring of the road `now` what the inspection finds wrong: (the edge, its stretches)."""
    from driftmaps.mapcheck.photo_edge import _spots, agreed

    edges = read(now)
    found = [(e, _spots(e, _near(e))) for e in edges]
    if not any(spots for _, spots in found):
        return found
    sure = [s for e in read(now, steep=STEEP[1]) for s in _spots(e, _near(e))]
    return [(e, agreed(spots, sure)) for e, spots in found]


def put_right(now: shapely.Geometry, read: Callable) -> shapely.Geometry:
    """The road `now` with every stretch of its edge that would fail the inspection laid where
    the real edge is seen; as it was where that leaves more wrong than before or a kink."""
    found = inspected(now, read)
    for _ in range(ROUNDS):
        before = _how_wrong(found)
        if before == 0.0:
            break
        new = now
        for e, spots in found:
            for s in spots:
                new = _moved(new, e, s)
        if new is now:
            break
        found = inspected(new, read)
        if _how_wrong(found) >= before:
            break
        now = new
    return now


def _near(e: Edge) -> np.ndarray:
    return np.broadcast_to(np.asarray(e.near) >= 1.0, e.seen.shape)


def _how_wrong(found: list[tuple[Edge, list]]) -> float:
    return sum(abs(s.off) * s.length for _, spots in found for s in spots)


def _moved(road: shapely.Geometry, e: Edge, spot) -> shapely.Geometry:
    """`road` with the edge at one `spot` where it was seen."""
    n = len(e.ring)
    middle = int(np.hypot(*(e.ring - spot.at).T).argmin())
    half = int(0.5 * spot.length / ALONG_M) + int(ASIDE_M / ALONG_M)
    ease = int(EASE_M / ALONG_M)
    reach = half + ease
    if 2 * reach + 3 > n:
        return road
    k = (middle + np.arange(-reach, reach + 1)) % n
    seen = e.seen[k]
    if e.missed is not None:
        seen = np.where(np.isfinite(seen), seen, e.missed[k])
    far = np.abs(np.arange(-reach, reach + 1))
    good = np.isfinite(seen) & (far <= half) & (np.abs(seen - spot.off) < max(0.6, abs(spot.off)))
    if good.sum() < 3:
        return road
    rows = np.arange(len(k))
    want = np.interp(rows, rows[good], seen[good])
    size = int(SMOOTH_M / ALONG_M) | 1
    want = np.convolve(np.pad(want, size // 2, mode="edge"), np.ones(size) / size, "valid")
    u = np.clip((reach - far) / ease, 0.0, 1.0)
    move = np.clip(want, -MOST_M, MOST_M) * u * u * (3.0 - 2.0 * u)
    p = e.ring[k]
    q = p + e.normal[k] * move[:, None]
    if _turns(q) > max(TURN, 1.1 * _turns(p)):
        return road
    between = shapely.make_valid(shapely.Polygon(np.concatenate([p, q[::-1]])))
    hair = 0.01
    change = shapely.union if spot.off > 0.0 else shapely.difference
    return only_areas(change(road, between.buffer(hair)))


def _turns(q: np.ndarray) -> float:
    """The most a line (N, 2) turns over 2 m, in radians."""
    step = int(2.0 / ALONG_M)
    t = q[step:] - q[:-step]
    a, b = t[:-step], t[step:]
    return float(np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))).max())
