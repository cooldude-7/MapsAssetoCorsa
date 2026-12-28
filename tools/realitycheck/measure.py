"""Numbers read back from the built KN5 and compared with outside sources, on a 1 m grid
(north up, row 0 = north) along the route.

Everything here measures the finished file, not the generator's own bookkeeping. Each result
says whether its source is independent of the generator (`independent`) or one the generator
also used (`same source`: it then only proves the data arrived in the map).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

CLASSES = {  # class -> mesh name pattern (network, route and driveway names of build.py)
    "road": r"^\d*ROAD_(c|net)\d",
    "driveway": r"^\d*(ROAD|GRAVEL)_dw|^\d*ROAD_(apron_c|ap_net)",
    "sidewalk": r"^\d*ROAD_(walk_c|sw_net)",
    "kerb": r"^\d*KERB",
    "building": r"^buildings_",
    "tree": r"^trees_(near|far)_",
    "parking": r"^\d*ROAD_places|^places_asphalt",
}


@dataclass(frozen=True)
class Grid:
    """`shape` cells of `cell` metres; (x0, y1) is the north-west corner (east, north)."""

    x0: float
    y1: float
    shape: tuple[int, int]
    cell: float = 1.0

    @classmethod
    def around(cls, xy: np.ndarray, pad: float, cell: float = 1.0) -> Grid:
        lo, hi = np.floor(xy.min(0) - pad), np.ceil(xy.max(0) + pad)
        w, h = ((hi - lo) / cell).astype(int)
        return cls(float(lo[0]), float(hi[1]), (int(h), int(w)), cell)

    def rc(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        c = np.floor((xy[:, 0] - self.x0) / self.cell).astype(int)
        r = np.floor((self.y1 - xy[:, 1]) / self.cell).astype(int)
        return r, c, (r >= 0) & (c >= 0) & (r < self.shape[0]) & (c < self.shape[1])

    def reduce(self, xy: np.ndarray, v: np.ndarray, how: str) -> np.ndarray:
        """Per-cell min or max of `v`, NaN where there is no point."""
        r, c, ok = self.rc(xy)
        fn, start = (np.minimum, np.inf) if how == "min" else (np.maximum, -np.inf)
        out = np.full(self.shape, start)
        fn.at(out, (r[ok], c[ok]), v[ok])
        return np.where(np.isfinite(out), out, np.nan)

    def triangles(self, tri_xy: np.ndarray, sub: int = 2) -> np.ndarray:
        """Cells at least ~half covered by the (N, 3, 2) triangles."""
        img = Image.new("1", (self.shape[1] * sub, self.shape[0] * sub))
        d = ImageDraw.Draw(img)
        px = (tri_xy - [self.x0, self.y1]) * [sub / self.cell, -sub / self.cell] - 0.5
        for t in px.reshape(-1, 6).tolist():
            d.polygon(t, fill=1)
        a = np.asarray(img, np.float32).reshape(self.shape[0], sub, self.shape[1], sub)
        return a.mean((1, 3)) >= 0.5

    def discs(self, xy: np.ndarray, radius: np.ndarray) -> np.ndarray:
        img = Image.new("1", (self.shape[1], self.shape[0]))
        d = ImageDraw.Draw(img)
        px = (xy - [self.x0, self.y1]) * [1 / self.cell, -1 / self.cell]
        for (x, y), r in zip(px.tolist(), (radius / self.cell).tolist(), strict=True):
            d.ellipse([x - r, y - r, x + r, y + r], fill=1)
        return np.asarray(img, bool)

    def distance_to(self, xy: np.ndarray) -> np.ndarray:
        """Metres from every cell to a polyline."""
        img = Image.new("1", (self.shape[1], self.shape[0]), 1)
        px = (xy - [self.x0, self.y1]) * [1 / self.cell, -1 / self.cell]
        ImageDraw.Draw(img).line([tuple(p) for p in px.tolist()], fill=0)
        return ndimage.distance_transform_edt(np.asarray(img, bool)) * self.cell


def class_triangles(kn5) -> dict[str, np.ndarray]:
    """class -> (N, 3, 3) triangles in AC coordinates."""
    from driftmaps.ac.model import Mesh

    out: dict[str, list[np.ndarray]] = {k: [] for k in CLASSES}
    for node in kn5.iter_nodes():
        m = node[0] if isinstance(node, tuple) else node
        if not isinstance(m, Mesh):
            continue
        for name, pat in CLASSES.items():
            if re.match(pat, m.name):
                out[name].append(m.positions[np.asarray(m.indices).reshape(-1, 3)])
    empty = np.zeros((0, 3, 3))
    return {k: np.concatenate(v).astype(np.float64) if v else empty for k, v in out.items()}


def plan(tri: np.ndarray) -> np.ndarray:
    """AC (x, y, z) -> (east, north)."""
    return np.stack([tri[..., 0], -tri[..., 2]], -1)


def tree_discs(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Crown centres (N, 2) and radii from vertical tree cards (crossed quads)."""
    if not len(tri):
        return np.zeros((0, 2)), np.zeros(0)
    p = plan(tri)
    lo, hi = p.min(1), p.max(1)
    centre, width = (lo + hi) / 2, np.hypot(*(hi - lo).T)
    key = np.round(centre / 0.25).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    w = np.zeros(len(first))
    np.maximum.at(w, inv.ravel(), width)
    return centre[first], w / 2


def found(truth: np.ndarray, ours: np.ndarray, min_cells: int = 30, cover: float = 0.5):
    """Blobs of `truth` of at least `min_cells`: (labels, ids, share of each covered)."""
    lab, n = ndimage.label(truth)
    ids = np.arange(1, n + 1)
    size = ndimage.sum_labels(truth, lab, ids)
    ids = ids[size >= min_cells]
    share = ndimage.mean(ours.astype(np.float32), lab, ids) if len(ids) else np.zeros(0)
    return lab, ids, np.asarray(share)


def ratio(num: float, den: float) -> float | None:
    return round(float(num) / float(den), 3) if den else None


def buildings(ours: np.ndarray, top: np.ndarray, truth: np.ndarray, height: np.ndarray,
              ground: np.ndarray, dist: np.ndarray) -> dict:  # fmt: skip
    """Ours against the lidar's building points, by distance from the route."""
    solid = ndimage.binary_closing(truth, iterations=1)
    lab, ids, share = found(solid, ours)
    where = ndimage.minimum(dist, lab, ids) if len(ids) else np.zeros(0)
    out: dict = {}
    for name, lo, hi in (("first row (0-45 m)", 0, 45), ("behind (45-120 m)", 45, 120)):
        k = (where >= lo) & (where < hi)
        band = (dist >= lo) & (dist < hi)
        both = (ours & solid & band).sum()
        out[name] = {
            "real_buildings": int(k.sum()), "present": ratio((share[k] >= 0.5).sum(), k.sum()),
            "footprint_overlap_iou": ratio(both, ((ours | solid) & band).sum()),
        }  # fmt: skip
    hits = ids[share >= 0.5]
    if len(hits):
        real = ndimage.labeled_comprehension(height, lab, hits, lambda v: np.nanpercentile(v, 95)
                                             if np.isfinite(v).any() else np.nan, float, np.nan)
        mine = ndimage.labeled_comprehension(top - ground, lab, hits, lambda v: np.nanmax(v)
                                             if np.isfinite(v).any() else np.nan, float, np.nan)
        d = (mine - real)[np.isfinite(mine - real)]
        out["height"] = {"n": len(d), "median_error_m": round(float(np.median(d)), 2),
                         "within_1_5_m": ratio((np.abs(d) <= 1.5).sum(), len(d))}  # fmt: skip
    return out


def canopy(ours: np.ndarray, truth: np.ndarray, zone: np.ndarray) -> dict:
    return {
        "real_cover": ratio((truth & zone).sum(), zone.sum()),
        "our_cover": ratio((ours & zone).sum(), zone.sum()),
        "real_cover_we_have": ratio((truth & ours & zone).sum(), (truth & zone).sum()),
        "our_cover_that_is_real": ratio((truth & ours & zone).sum(), (ours & zone).sum()),
        "cells": int(zone.sum()),
    }


def paved(rgbn: np.ndarray) -> np.ndarray:
    """Hard surface in the leaf-off aerial photo: little near-infrared, little colour, lit."""
    f = rgbn.astype(np.float32)
    ndvi = (f[..., 3] - f[..., 0]) / np.maximum(f[..., 3] + f[..., 0], 1)
    hi, lo = f[..., :3].max(-1), f[..., :3].min(-1)
    return (ndvi < 0.06) & ((hi - lo) / np.maximum(hi, 1) < 0.2) & (hi > 60)


def front_yards(building: np.ndarray, road: np.ndarray, hard: np.ndarray,
                reach: int = 9) -> np.ndarray:  # fmt: skip
    """Cells between a house and its street: near both, and on neither them nor a sidewalk."""
    near_house = ndimage.distance_transform_edt(~building) <= reach
    near_road = ndimage.distance_transform_edt(~road) <= reach + 4
    return near_house & near_road & ~ndimage.binary_dilation(building) & ~road & ~hard


def driveways(ours: np.ndarray, real: np.ndarray, yard: np.ndarray) -> dict:
    return {
        "yard_cells": int(yard.sum()),
        "real_paved_share": ratio((real & yard).sum(), yard.sum()),
        "our_paved_share": ratio((ours & yard).sum(), yard.sum()),
        "real_paved_we_have": ratio((real & ours & yard).sum(), (real & yard).sum()),
        "our_paved_that_is_real": ratio((real & ours & yard).sum(), (ours & yard).sum()),
    }


def brightness(rgb: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float]:
    """Median grey level (0-255) under each mask."""
    grey = rgb[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return {k: round(float(np.median(grey[m])), 1) for k, m in masks.items() if m.sum() >= 50}


def match(want: np.ndarray, have: np.ndarray, radius: float) -> np.ndarray:
    """For each `want` (N, 2), is there a `have` within `radius`?"""
    if not len(want) or not len(have):
        return np.zeros(len(want), bool)
    from scipy.spatial import cKDTree

    return cKDTree(have).query(want)[0] <= radius


def paved_width(hard: np.ndarray, step: float, gap: float = 0.5) -> tuple[float, float] | None:
    """Metres of unbroken hard surface left and right of the middle of one cross-section
    sampled every `step` metres; None when the middle is not hard or it never ends."""
    mid = len(hard) // 2
    if not hard[mid - 2 : mid + 3].any():
        return None
    need = max(1, round(gap / step))
    out = []
    for side in (hard[:mid][::-1], hard[mid:]):
        run = 0
        for i, h in enumerate(side):
            run = 0 if h else run + 1
            if run >= need:
                out.append((i + 1 - need) * step)
                break
        else:
            return None
    return out[0], out[1]


def widths(real: np.ndarray, ours: np.ndarray) -> dict:
    """Paired road widths (metres, kerb included) at the same cross-sections."""
    d = ours - real
    if not len(d):
        return {"n": 0}
    return {"n": len(d), "real_median_m": round(float(np.median(real)), 1),
            "our_median_m": round(float(np.median(ours)), 1),
            "median_difference_m": round(float(np.median(d)), 1),
            "within_1_m": ratio((np.abs(d) <= 1.0).sum(), len(d)),
            "over_2_m_too_narrow": ratio((d < -2.0).sum(), len(d))}  # fmt: skip


def posts(vertices: np.ndarray, low: float, high: float, join_m: float = 0.35) -> np.ndarray:
    """(n, 2) east, north of the separate objects between `low` and `high` metres tall in a
    merged furniture mesh: vertices closer than `join_m` in plan belong to one object."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    if not len(vertices):
        return np.zeros((0, 2))
    xy = np.c_[vertices[:, 0], -vertices[:, 2]]
    pairs = cKDTree(xy).query_pairs(join_m, output_type="ndarray")
    links = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(xy), len(xy)))
    n, label = connected_components(links, directed=False)
    out = []
    for i in range(n):
        y = vertices[label == i, 1]
        if low <= np.ptp(y) <= high:
            out.append(xy[label == i][y < y.min() + 0.3].mean(0))
    return np.array(out).reshape(-1, 2)
