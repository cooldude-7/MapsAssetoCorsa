"""Traffic lights in the laser scan: the arms that hold them over the road.

Maps miss about one signalized junction in ten. The aerial survey sees the signals themselves:
an arm 5.5-6.3 m up, level, 3-14 m long, out over the asphalt with nothing round it. One such
arm can be a sign gantry or a low branch; two that belong to the same junction are signals
(checked on 127 junctions: 9 of 11 with mapped signals have them, and none without)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

__all__ = ["MIN_ARMS", "SignalArms"]

REACH_M = 30.0  # an arm is this close to its junction's middle
MIN_ARMS = 2
BAND_M = (4.3, 8.5)  # where arms and what hangs from them are, above the ground
ARM_M = (5.5, 6.3)  # an arm's middle height
LENGTH_M = (2.5, 14.0)
WIDE_M = 3.0  # with its heads
MIN_POINTS = 8
OVER_ROAD = 0.25  # share of its points
CROWDED = 4.5  # neighbours in 1.5 m per point/m2 of the survey: more is a tree
DENSE = 2.5  # points per metre of arm per point/m2


@dataclass
class SignalArms:
    """The survey's loose points above the ground (XZ, height), and its points per m2."""

    points: np.ndarray  # (N, 3)
    density: object  # (centre) -> points per m2 around it

    def __post_init__(self) -> None:
        self._tree = cKDTree(self.points[:, :2]) if len(self.points) else None

    @classmethod
    def from_scene(cls, scene) -> SignalArms | None:
        """From a `lidar_detail.LidarScene`; None without a classified survey."""
        if not scene.loose:
            return None
        xz = np.concatenate([p for p, _ in scene.loose])
        y = np.concatenate([v for _, v in scene.loose]).astype(np.float64)
        return cls.from_points(xz, y, scene)

    @classmethod
    def from_points(cls, xz: np.ndarray, y: np.ndarray, scene) -> SignalArms:
        h = y - scene.ground_at(xz)
        ok = np.isfinite(h) & (h > BAND_M[0] - 1.6) & (h < BAND_M[1] + 1.6)
        return cls(np.column_stack([xz[ok], h[ok]]), lambda c: scene.density(c, REACH_M))

    def near(self, centre: np.ndarray, road: shapely.Geometry) -> np.ndarray:
        """(K, 2) middles of the arms over `road` within reach of a junction's middle."""
        none = np.zeros((0, 2))
        if self._tree is None:
            return none
        per_m2 = max(float(self.density(centre)), 1.0)
        p = self.points[self._tree.query_ball_point(np.asarray(centre, float), REACH_M)]
        band = p[(p[:, 2] > BAND_M[0]) & (p[:, 2] < BAND_M[1])]
        if len(band) < MIN_POINTS:
            return none
        crowd = cKDTree(p).query_ball_point(band, 1.5, return_length=True)
        pairs = cKDTree(band).query_pairs(1.6, output_type="ndarray")
        n = len(band)
        count, of = connected_components(
            coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
            directed=False,
        )
        out = []
        for k in np.flatnonzero(np.bincount(of, minlength=count) >= MIN_POINTS):
            q = band[of == k]
            middle = q[:, :2].mean(axis=0)
            v = q[:, :2] - middle
            axis = np.linalg.svd(v, full_matrices=False)[2]
            length, wide = float(np.ptp(v @ axis[0])), float(np.abs(v @ axis[1]).max())
            if not LENGTH_M[0] <= length <= LENGTH_M[1] or wide > WIDE_M:
                continue
            if not ARM_M[0] <= float(np.median(q[:, 2])) <= ARM_M[1]:
                continue
            if np.median(crowd[of == k]) > CROWDED * per_m2 or len(q) / length > DENSE * per_m2:
                continue
            if shapely.contains_xy(road, q[:, 0], q[:, 1]).mean() >= OVER_ROAD:
                out.append(middle)
        return np.array(out).reshape(-1, 2)

    def signalized(
        self, centres: Sequence[np.ndarray], roads: Sequence[shapely.Geometry]
    ) -> np.ndarray:
        """Which junctions (middles, their asphalt) have signals: every arm counts for the one
        whose middle is nearest."""
        found = [self.near(c, r) for c, r in zip(centres, roads, strict=True)]
        arms = np.concatenate(found) if found else np.zeros((0, 2))
        if not len(arms):
            return np.zeros(len(centres), bool)
        # One arm can be seen from two junctions, in the same place.
        arms = arms[np.unique(np.round(arms / 1.5), axis=0, return_index=True)[1]]
        nearest = cKDTree(np.asarray(centres, float)).query(arms)[1]
        return np.bincount(nearest, minlength=len(centres)) >= MIN_ARMS
