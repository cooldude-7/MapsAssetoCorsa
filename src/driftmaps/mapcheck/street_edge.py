"""The curbs of the streets between the intersections, measured against the laser scan.

`photo_edge` looks round every intersection; this looks at all the rest: each half metre of the
driven road and of every street beside it, on both sides. A stretch that lies off the real curb
is a finding. (The build reads the same scan, but smooths, joins and widens afterwards; what
counts is where the edge ended up.)"""

from __future__ import annotations

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.street_curbs import FACE_M, ROW_M, read_curbs
from driftmaps.mapcheck.context import Ctx

OFF_M = 0.7
RUN_M = 12.0  # shorter ones are a bay or a widened mouth, that a street of a width goes past
CLEAR_M = 30.0  # from an intersection: `photo_edge` looks there
CLASSES = frozenset({"trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                     "living_street"})  # fmt: skip


def off_curbs(scan, xz: np.ndarray, half: np.ndarray, green=None) -> tuple[np.ndarray, np.ndarray]:
    """(points (N, 2) every `ROW_M` along a street, (N, 2) how much further out the real curb is
    than the built one, left and right; NaN where the scan shows none)."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
    r = np.arange(0.0, s[-1], ROW_M)
    p = np.stack([np.interp(r, s, xz[:, k]) for k in (0, 1)], axis=1)
    want = np.interp(r, s, np.broadcast_to(half, s.shape)) + FACE_M
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
    got = read_curbs(scan, p, np.stack([t[:, 1], -t[:, 0]], axis=1), want, want, green)
    return p, np.stack([got.left - want, got.right - want], axis=1)


def stretches(off: np.ndarray, free: np.ndarray) -> list[tuple[int, float, float]]:
    """(middle row, how far off, metres long) of the stretches of one side that lie off."""
    out = []
    for sign in (1.0, -1.0):
        with np.errstate(invalid="ignore"):
            bad = free & (sign * off > OFF_M)
            good = free & (sign * off <= OFF_M)
        rows = np.flatnonzero(bad)
        if not len(rows):
            continue
        # A gap (a driveway, a car) does not end a stretch; a good piece of curb does.
        count = np.cumsum(good)
        cut = np.flatnonzero((np.diff(count[rows]) > 2) | (np.diff(rows) > 24)) + 1
        for part in np.split(rows, cut):
            if len(part) * ROW_M >= RUN_M:
                out.append((int(part[len(part) // 2]), float(np.median(off[part])),
                            len(part) * ROW_M))  # fmt: skip
    return out


def street_edge(ctx: Ctx) -> dict[str, list[dict]]:
    net = ctx.net
    scan = getattr(net, "curbs", None)
    curbed = net.urban_bands.get("curb") if net is not None else None
    if scan is None or curbed is None or curbed.is_empty:
        return {}
    nodes = np.array([x.centre for x in net.intersections], float).reshape(-1, 2)
    tree = cKDTree(nodes) if len(nodes) else None
    m = ctx.geo.model
    lines = [(m.centre[:, [0, 2]], m.half_width, np.asarray(m.bridge, bool))]
    if getattr(ctx.geo, "area", None) is not None:  # free roam: its route is only a frame
        lines = []
    lines += [(r.xz, r.model.half_width, np.zeros(len(r.xz), bool)) for r in net.side_roads
              if r.highway in CLASSES and r.paved and r.length > 2 * CLEAR_M]  # fmt: skip
    hits, metres = [], []
    shapely.prepare(curbed)
    pixels = getattr(net, "photo_pixels", None)

    def green(q: np.ndarray) -> np.ndarray:
        px = np.asarray(pixels(q), float)
        return (px[:, 3] - px[:, 0]) / (px[:, 3] + px[:, 0] + 1.0)

    for xz, half, bridge in lines:
        p, off = off_curbs(scan, np.asarray(xz, float), half, green if pixels else None)
        free = np.ones(len(p), bool) if tree is None else tree.query(p)[0] > CLEAR_M
        if bridge.any():
            free &= cKDTree(np.asarray(xz)[bridge]).query(p)[0] > 15.0
        free &= shapely.dwithin(curbed, shapely.points(p), 16.0)
        for k in (0, 1):
            v = off[:, k]
            metres.append(v[free & np.isfinite(v)])
            hits += [{**ctx.where(p[i]), "metres": round(d, 1), "length": n}
                     for i, d, n in stretches(v, free)]  # fmt: skip
    a = np.abs(np.concatenate(metres)) if metres else np.zeros(0)
    if len(a):
        ctx.info["street_edge"] = {"median_m": round(float(np.median(a)), 2),
                                   "within": round(float((a <= 0.5).mean()), 3),
                                   "km": round(len(a) * ROW_M / 1000.0, 2)}  # fmt: skip
    return {"street_off_curb": hits} if hits else {}
