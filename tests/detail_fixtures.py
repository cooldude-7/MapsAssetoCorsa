"""Synthetic buildings for the detailed-model tests and tools."""

from __future__ import annotations

import numpy as np

from driftmaps.geometry.buildings import Building, Roof


def building(pts, *, front=(0.0, 1.0), eave=5.4, rise=2.4, roof="hipped", ridge=(1.0, 0.0),
             ident="b1", category="house", town=True, ground=100.0, turn=0.0, at=(0.0, 0.0),
             style="shingle_grey", **kw) -> Building:  # fmt: skip
    """A building with outline `pts` (metres, any winding), its front wall the one facing
    `front`; turned by `turn` degrees and moved to `at`."""
    p = np.asarray(pts, float)
    x, z = p[:, 0], p[:, 1]
    if float(np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)) > 0:
        p = p[::-1].copy()
    a = np.radians(turn)
    rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    p = p @ rot + np.asarray(at, float)
    f, lx = np.asarray(front, float) @ rot, np.asarray(ridge, float) @ rot
    d = np.roll(p, -1, axis=0) - p
    ln = np.hypot(d[:, 0], d[:, 1])
    n = np.stack([-d[:, 1], d[:, 0]], axis=1) / ln[:, None]
    depth = (0.5 * (p + np.roll(p, -1, axis=0))) @ f
    score = np.where(n @ f > 0.9, ln + 0.5 * (depth - depth.max()), -1.0)
    s = np.array([-lx[1], lx[0]])
    lo = np.array([(p @ lx).min(), (p @ s).min()])
    hi = np.array([(p @ lx).max(), (p @ s).max()])
    c = 0.5 * (lo + hi)
    r = Roof(roof, c[0] * lx + c[1] * s, lx, s, *(0.5 * (hi - lo)), 0.0 if roof == "flat" else rise)
    return Building(ident, "test", "yes", p, r, eave, ground, ground - 0.4, "lidar", "brick_red",
                    style, road_distance_m=15.0, category=category, town=town,
                    front_edge=int(np.argmax(score)), **kw)  # fmt: skip


def flat_ground(y: float = 100.0):
    return lambda xz: np.full(len(np.atleast_2d(xz)), y)


# Outlines with the front towards +z.
RECT = [(0, 0), (11, 0), (11, 13), (0, 13)]
ELL = [(0, 0), (12, 0), (12, 11), (6.2, 11), (6.2, 14), (0, 14)]
TEE = [(0, 0), (13, 0), (13, 10), (9, 10), (9, 12.5), (3, 12.5), (3, 10), (0, 10)]
BAYED = [(0, 0), (12, 0), (12, 12), (7, 12), (6, 13), (3, 13), (2, 12), (0, 12)]
BUNGALOW = [(0, 0), (15, 0), (15, 8.5), (5, 8.5), (5, 10), (0, 10)]
ROW = [(0, 0), (26, 0), (26, 12), (0, 12)]
SPLIT = [(0, 0), (7, 0), (7, 1), (16, 1), (16, 11), (7, 11), (7, 12.5), (0, 12.5)]
BARN = [(0, 0), (22, 0), (22, 11), (0, 11)]
SHED = [(0, 0), (3, 0), (3, 2.4), (0, 2.4)]
GARAGE = [(0, 0), (6.5, 0), (6.5, 7), (0, 7)]
HEXAGON = [(5, 0), (9, 3), (9, 8), (5, 11), (1, 8), (1, 3)]
