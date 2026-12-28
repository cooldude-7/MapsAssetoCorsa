"""Solid ground under every point of the AI line.

The game looks straight down from each point of `fast_lane.ai` for a physical surface while it
loads a track, and crashes where there is none (`AISpline::calculateNormals`, access violation;
seen 2026-12-28 on a free roam lap). The lap follows street data, not the finished meshes, so it
may run below the road or over a gap. `rest_on_ground` runs last, on the meshes as written."""

from __future__ import annotations

import re
from dataclasses import replace

import numpy as np

from driftmaps.ac.ai_line import AI_HEIGHT_OFFSET_M, AiLine
from driftmaps.geometry.primitives import MeshData
from driftmaps.mapcheck.context import Tris
from driftmaps.mapcheck.surf import Locator, pick

__all__ = ["ground_below", "rest_on_ground"]

SOLID = r"^\d+(?!\d*WALL)"  # the game's physics meshes, but not the walls
NEAR_M = 0.35  # a point this close to its height over the ground stays as it is
TRUST_M = 3.0  # ground further than this from the line's own is another road (a bridge)
PATCH_HALF_M = 2.0  # half the width of the strip that fills a gap
PATCH_ENDS_M = 1.0  # and how far it goes on under the road on both sides
CRACK_M = 0.03  # solid this far around a point too: the game may fall between two meshes
CLEAR_M = 0.05  # the strip lies this much under the line's ground, hidden by a road beside it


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


def ground_below(ai: AiLine, tris: Tris) -> np.ndarray:
    """(N,) metres from each point down to the solid surface below it; NaN: none, a crash."""
    p = np.asarray(ai.positions, np.float64)
    gap = p[:, 1] - _ground(p, _solid(tris))
    gap[gap <= 0.0] = np.nan
    return gap


def rest_on_ground(ai: AiLine, tris: Tris) -> tuple[AiLine, MeshData | None, int]:
    """(the line half a metre over solid ground at every point, a hidden strip of road for where
    there was none, how many points were wrong)."""
    p = np.asarray(ai.positions, np.float64).copy()
    want = p[:, 1] - AI_HEIGHT_OFFSET_M
    solid = _solid(tris)
    ground = _ground(p, solid)
    for d in ((CRACK_M, 0.0, 0.0), (-CRACK_M, 0.0, 0.0), (0.0, 0.0, CRACK_M), (0.0, 0.0, -CRACK_M)):
        ground[np.isnan(_ground(p + d, solid))] = np.nan
    hole = ~np.isfinite(ground) | (np.abs(ground - want) > TRUST_M)
    low = ~hole & (np.abs(ground - want) > NEAR_M)
    if not (hole.any() or low.any()):
        return ai, None, 0
    n = len(p)
    closed = ai.is_closed()
    base = np.where(low, ground, want)
    if hole.any() and not hole.all():  # level with the road at both ends of the gap
        good = np.flatnonzero(~hole)
        at = np.arange(n, dtype=np.float64)
        base[hole] = np.interp(at[hole], good, base[good], period=n if closed else None)
    p[:, 1] = np.where(low | hole, base + AI_HEIGHT_OFFSET_M, p[:, 1])
    patch = _strip(p, hole, closed) if hole.any() else None
    return replace(ai, positions=p), patch, int((low | hole).sum())


def _strip(p: np.ndarray, hole: np.ndarray, closed: bool) -> MeshData:
    """A ribbon under the points `hole` and a little further."""
    n = len(p)
    wide = hole.copy()
    for k in range(1, round(PATCH_ENDS_M) + 1):
        for s in (k, -k):
            near = np.roll(hole, s)
            if not closed:
                near[: max(s, 0)] = False
                near[n + min(s, 0) :] = False
            wide |= near
    ahead = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    if not closed:
        ahead[0], ahead[-1] = p[1] - p[0], p[-1] - p[-2]
    ahead = ahead[:, [0, 2]] / np.maximum(np.linalg.norm(ahead[:, [0, 2]], axis=1), 1e-9)[:, None]
    quads = []
    for i in np.flatnonzero(wide):  # each point its own square: no gap at a sharp corner
        t, s = ahead[i], np.array([-ahead[i][1], ahead[i][0]])
        c = p[i, [0, 2]]
        y = p[i, 1] - AI_HEIGHT_OFFSET_M - (0.0 if hole[i] else CLEAR_M)
        for a, b in ((-0.8, -1.0), (0.8, -1.0), (0.8, 1.0), (-0.8, 1.0)):
            q = c + a * t + b * PATCH_HALF_M * s
            quads.append((q[0], y, q[1]))
    pos = np.array(quads)
    k = 4 * np.arange(len(pos) // 4)[:, None]
    index = (k + np.array([0, 2, 1, 0, 3, 2])).reshape(-1)
    tri = pos[index[:3]]
    if np.cross(tri[1] - tri[0], tri[2] - tri[0])[1] < 0:
        index = index.reshape(-1, 3)[:, ::-1].reshape(-1)
    up = np.tile([0.0, 1.0, 0.0], (len(pos), 1))
    return MeshData(pos, up, pos[:, [0, 2]] / 4.0, np.tile([1.0, 0.0, 0.0], (len(pos), 1)), index)
