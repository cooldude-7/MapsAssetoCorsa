"""Where the strip between the curb and the sidewalk is paved, not grass: a main street's
sidewalk runs from the curb to the shop fronts.

A house street has a grass boulevard, a main street in a town centre a paved one, and the map
data does not tell which. Two things together do, at every point of the strip (`paved_front`):

1. **Business at the street**: shops, eating places or offices close by (`SHOP_NEAR_M` for one,
   `SHOPS_AROUND_M` for several), or land mapped as retail or commercial.
2. **The aerial photo** (`Photo`): in the strip and the walk beside it hardly a pixel of grass and
   mostly grey. A plaza set back behind a lawn keeps its lawn, and so does every house street:
   without business the photo alone paves nothing (a gravel shoulder or a shaded lawn is grey too).

Without a photo only a dense row of shops right at the street (`DENSE_SHOPS`) is paved. Short
gaps are closed and short pieces dropped, so a street does not change every few metres.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import shapely
from scipy.spatial import cKDTree

__all__ = ["PavedFront"]

SHOP_NEAR_M = 28.0  # one shop this near the strip (its mapped point: its middle) ...
SHOPS_AROUND_M, SHOPS_AROUND = 70.0, 4  # ... or so many this near: a main street
DENSE_SHOPS = 3  # without a photo: so many within SHOP_NEAR_M
ALONG_M = 7.0  # the photo is judged over the strip this far either way (a road is wider)
GREEN_MAX = 0.16  # at most this share of the photo's pixels there is grass ...
GREY_MIN = 0.45  # ... and at least this much is pavement
STEP_M = 1.0  # between the points looked at
GAP_M = 9.0  # a grass gap shorter than this between paved stretches is paved
PIECE_M = 14.0  # a paved stretch shorter than this stays grass

Photo = Callable[[np.ndarray], np.ndarray]  # XZ (N, 2) -> classes (`aerial_ground.classify`)


def _strip_points(strip: shapely.Geometry) -> np.ndarray:
    """Points about `STEP_M` apart all over a narrow strip's polygons."""
    if strip is None or strip.is_empty:
        return np.zeros((0, 2))
    out = []
    for p in shapely.get_parts(strip):
        x0, z0, x1, z1 = p.bounds
        # A strip that goes round a block has a bounding box a hundred times its size.
        for x in np.arange(x0, x1, 200.0):
            for z in np.arange(z0, z1, 200.0):
                part = p if x1 - x0 <= 200.0 and z1 - z0 <= 200.0 else shapely.clip_by_rect(
                    p, x, z, x + 200.0, z + 200.0)  # fmt: skip
                if part.is_empty:
                    continue
                a0, b0, a1, b1 = part.bounds
                gx, gz = np.meshgrid(np.arange(a0, a1, STEP_M) + STEP_M / 2,
                                     np.arange(b0, b1, STEP_M) + STEP_M / 2)  # fmt: skip
                shapely.prepare(part)
                ok = shapely.contains_xy(part, gx, gz)
                out.append(np.stack([gx[ok], gz[ok]], axis=1))
    return np.concatenate(out) if out else np.zeros((0, 2))


class PavedFront:
    """`shops`: XZ points of shops, eating places and offices; `retail`: retail or commercial
    land (XZ polygon); `photo`: the aerial photo's classes, None without one."""

    def __init__(
        self, shops: np.ndarray | Sequence = (), retail: shapely.Geometry | None = None,
        photo: Photo | None = None,
    ) -> None:  # fmt: skip
        shops = np.asarray(shops, np.float64).reshape(-1, 2)
        self.shops = cKDTree(shops) if len(shops) else None
        self.retail = retail if retail is not None and not retail.is_empty else None
        if self.retail is not None:
            shapely.prepare(self.retail)
        self.photo = photo

    def business(self, xz: np.ndarray) -> np.ndarray:
        """Whether there is business at the street at each point (module notes, 1)."""
        out = np.zeros(len(xz), bool)
        if self.shops is not None and len(xz):
            near = self.shops.query_ball_point(xz, SHOP_NEAR_M, return_length=True)
            many = self.shops.query_ball_point(xz, SHOPS_AROUND_M, return_length=True)
            if self.photo is None:
                return near >= DENSE_SHOPS
            out |= (near >= 1) | (many >= SHOPS_AROUND)
        if self.retail is not None and self.photo is not None:
            out |= shapely.contains_xy(self.retail, xz[:, 0], xz[:, 1])
        return out

    def area(self, strips: Sequence[shapely.Geometry]) -> shapely.Geometry:
        """The ground where these grass strips (one per street side or kind) are paved."""
        from driftmaps.geometry.aerial_ground import PAVE, VEG

        found = []
        for strip in strips:
            xz = _strip_points(strip)
            xz = xz[self.business(xz)] if len(xz) else xz
            if not len(xz):
                continue
            if self.photo is not None:
                seen = np.asarray(self.photo(xz))
                tree = cKDTree(xz)
                near = tree.query_ball_point(xz, ALONG_M)
                green = np.array([np.mean(seen[k] == VEG) for k in near])
                grey = np.array([np.mean(seen[k] == PAVE) for k in near])
                xz = xz[(green <= GREEN_MAX) & (grey >= GREY_MIN)]
            if len(xz):
                found.append(shapely.union_all(shapely.buffer(shapely.points(xz), 1.3,
                                                              quad_segs=1)))  # fmt: skip
        if not found:
            return shapely.Polygon()
        grown = shapely.union_all(found).buffer(GAP_M / 2, quad_segs=2)
        area = grown.buffer(-GAP_M / 2, quad_segs=2)
        keep = [p for p in shapely.get_parts(area)
                if np.hypot(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1]) >= PIECE_M]
        return shapely.union_all(keep) if keep else shapely.Polygon()
