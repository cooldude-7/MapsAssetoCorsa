"""Solid ground under every point of the AI line.

While it loads a track, the game looks straight down at three places for every point of
`fast_lane.ai`: the point itself and 0.6 m to either side of it, from 2 m above. Where one of them
finds no physical surface it crashes (`AISpline::calculateNormals`, access violation). A crash
report of 2026-12-28 shows it on a free roam lap: the middle and one side hit the road, the other
side hit nothing. A seam between two meshes is enough, and one in some thousands of rays is too
rare to find by looking. So a second, hidden road lies a little under the whole line, made of
overlapping pieces: what falls through a seam lands on it."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from driftmaps.ac.ai_line import AI_HEIGHT_OFFSET_M, AiLine
from driftmaps.geometry.primitives import MeshData
from driftmaps.mapcheck.context import Tris
from driftmaps.mapcheck.surf import Locator, pick

__all__ = ["rays_that_miss", "rest_on_ground"]

SOLID = r"^\d+(?!\d*WALL)"  # the game's physics meshes, but not the walls
SIDE_M = 0.6  # where the game looks beside a point
RAY_UP_M = 2.0  # and from how far above it
NEAR_M = 0.35  # a point this close to its height over the ground stays as it is
TRUST_M = 3.0  # ground further than this from the line's own is another road (a bridge)
UNDER_M = 0.10  # the hidden road lies this much under the visible one: no wheel touches it
HALF_M = 1.0  # half its width
REACH_M = 1.3  # each point's piece reaches this far ahead and back: every spot has two or more


def _solid(tris: Tris) -> Locator | None:
    solid, _, _ = pick({n: tris[n] for n in tris if re.match(SOLID, n)}, SOLID)
    return Locator(solid) if len(solid) else None


def _ground(p: np.ndarray, solid: Locator | None) -> np.ndarray:
    """(N,) height of the solid surface nearest to where the line expects it; NaN: none."""
    out = np.full(len(p), np.nan)
    if solid is None:
        return out
    i, _, z = solid.hits(p[:, [0, 2]])
    want = p[i, 1] - AI_HEIGHT_OFFSET_M
    order = np.argsort(-np.abs(z - want), kind="stable")  # the nearest is written last
    out[i[order]] = z[order]
    return out


def _ahead(p: np.ndarray, closed: bool) -> np.ndarray:
    """(N, 3) the way on at each point, one metre long on the map (y: the climb)."""
    d = np.roll(p, -1, axis=0) - p
    if not closed:
        d[-1] = d[-2]
    return d / np.maximum(np.linalg.norm(d[:, [0, 2]], axis=1), 1e-9)[:, None]


def rays_that_miss(ai: AiLine, tris: Tris) -> np.ndarray:
    """(N, 3) bool: which of the game's rays (left, middle, right) find nothing: a crash."""
    p = np.asarray(ai.positions, np.float64)
    solid = _solid(tris)
    miss = np.ones((len(p), 3), bool)
    if solid is None:
        return miss
    d = _ahead(p, ai.is_closed())
    for k, side in enumerate((-SIDE_M, 0.0, SIDE_M)):
        at = p[:, [0, 2]] + side * np.stack([-d[:, 2], d[:, 0]], axis=1)
        i, _, z = solid.hits(at, eps=0.0)
        miss[i[z <= p[i, 1] + RAY_UP_M], k] = False
    return miss


def rest_on_ground(ai: AiLine, tris: Tris) -> tuple[AiLine, MeshData, int]:
    """(the line half a metre over the solid ground, the hidden road under all of it, how many
    points were at the wrong height or over nothing)."""
    p = np.asarray(ai.positions, np.float64).copy()
    want = p[:, 1] - AI_HEIGHT_OFFSET_M
    ground = _ground(p, _solid(tris))
    hole = ~np.isfinite(ground) | (np.abs(ground - want) > TRUST_M)
    low = ~hole & (np.abs(ground - want) > NEAR_M)
    n, closed = len(p), ai.is_closed()
    if hole.any() or low.any():
        base = np.where(low, ground, want)
        if hole.any() and not hole.all():  # level with the road at both ends of the gap
            good = np.flatnonzero(~hole)
            at = np.arange(n, dtype=np.float64)
            base[hole] = np.interp(at[hole], good, base[good], period=n if closed else None)
        p[:, 1] = np.where(low | hole, base + AI_HEIGHT_OFFSET_M, p[:, 1])
        ai = replace(ai, positions=p)
    return ai, _hidden_road(p, hole, closed), int((low | hole).sum())


def _hidden_road(p: np.ndarray, hole: np.ndarray, closed: bool) -> MeshData:
    """A piece for every point, along its slope; level with the road over a `hole`."""
    d = _ahead(p, closed)
    side = np.stack([-d[:, 2], np.zeros(len(p)), d[:, 0]], axis=1)
    mid = p.copy()
    mid[:, 1] -= AI_HEIGHT_OFFSET_M + np.where(hole, 0.0, UNDER_M)
    corners = ((-REACH_M, -HALF_M), (REACH_M, -HALF_M), (REACH_M, HALF_M), (-REACH_M, HALF_M))
    pos = np.stack([mid + a * d + b * side for a, b in corners], axis=1).reshape(-1, 3)
    index = 4 * np.arange(len(p))[:, None] + np.array([0, 2, 1, 0, 3, 2])  # facing up
    up = np.tile([0.0, 1.0, 0.0], (len(pos), 1))
    return MeshData(pos, up, pos[:, [0, 2]] / 4.0, np.tile([1.0, 0.0, 0.0], (len(pos), 1)),
                    index.reshape(-1))  # fmt: skip
