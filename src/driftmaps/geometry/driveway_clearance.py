"""Signs stand beside the driveways, not on them.

A row of townhouses has a driveway per unit, side by side, so a sign the planner put beside a
road can end up on one of them or on its curb cut. `free_spot` finds the nearest free place
along the road, or a little away from it."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import shapely

CLEAR_M = 0.6  # of a driveway and its curb cut
ROAD_CLEAR_M = 0.7  # of the asphalt
ALONG_M = 6.0  # how far a sign may move along its road ...
AWAY_M = 3.0  # ... and across it
STEP_M = 0.5
STOP_ALONG_M = (0.5, 3.0)  # a stop sign: towards its stop line, and up the road

_STEPS = sorted(
    ((float(t), float(u)) for t in np.arange(-ALONG_M, ALONG_M + 0.1, STEP_M)
     for u in np.arange(-AWAY_M, AWAY_M + 0.1, STEP_M)),
    key=lambda s: (s[1] != 0.0, abs(s[0]) + 2.0 * abs(s[1])),
)  # fmt: skip


def driveway_area(
    driveways: Sequence[shapely.Geometry], mouths: Sequence[shapely.Geometry], transition_m: float
) -> shapely.Geometry:
    """The driveways with their curb cuts (`mouths`), these with their sloped edges."""
    return shapely.union_all([*driveways, *(m.buffer(transition_m) for m in mouths)])


def on_driveway(xz: Sequence[float], lanes: shapely.Geometry | None) -> bool:
    return (lanes is not None and not lanes.is_empty
            and lanes.distance(shapely.Point(xz)) < CLEAR_M - 0.05)  # fmt: skip


def free_spot(
    xz: Sequence[float], along: Sequence[float], lanes: shapely.Geometry, road: shapely.Geometry,
    reach_m: tuple[float, float] = (ALONG_M, ALONG_M),
) -> tuple[float, float]:  # fmt: skip
    """The free place nearest `xz`, first along the road (`along`: unit XZ, at most `reach_m`
    against and with it); where nothing is quite free, the best there is."""
    p = np.asarray(xz, np.float64)
    f = np.asarray(along, np.float64)
    best, best_room = p, -np.inf
    for t, u in _STEPS:
        if not -reach_m[0] <= t <= reach_m[1]:
            continue
        q = p + t * f + u * np.array([-f[1], f[0]])
        pt = shapely.Point(q)
        room = min(lanes.distance(pt) - CLEAR_M, road.distance(pt) - ROAD_CLEAR_M)
        if room >= 0.0:
            return float(q[0]), float(q[1])
        if room > best_room + 1e-6:
            best, best_room = q, room
    return float(best[0]), float(best[1])
