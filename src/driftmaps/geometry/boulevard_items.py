"""Green hydro boxes and fire hydrants by rule, where no street photo and no map shows one
(those come from `geometry.roadside_items` and the furniture planner, and always win).

**Hydro boxes.** A street fed underground has a pad-mounted transformer for every ten houses
or so, on the grass near the curb at a lot line (street photos of north Oakville house
streets, 2026-12-30: one in sight in most views; spacing, side and exact spot ASSUMED). So: on
lit house streets and collectors whose houses front them (a driveway near by), with no hydro
line overhead, one box every `BOX_EVERY_M` on alternate sides.

**Hydrants.** On the same kinds of street, one every `HYDRANT_EVERY_M` along one side (the
water main's; Ontario municipal design standards space hydrants at most about 150 m apart on
house streets, ASSUMED here as the usual spacing), 1.8 m behind the curb.

Never at a corner, on or beside a driveway or sidewalk, against a post, or near one that was
really seen. The same street gets the same items in every build.
"""

from __future__ import annotations

import zlib
from collections.abc import Callable, Sequence

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.street_items import BOX_GREEN, BOX_GREY, HYDRANT, POLE_UTILITY, StreetItem

__all__ = ["BOX_EVERY_M", "HYDRANT_EVERY_M", "rule_boxes", "rule_hydrants"]

BOX_EVERY_M = 70.0  # about ten 11-12 m lots, houses on both sides (ASSUMED)
BOX_LATS = (2.0, 1.5, 2.6, 3.3, 4.2)  # centre behind the pavement's edge: the first with room
BOX_ROOM_M = 1.1  # centre off the pavement (the pad is 1.3 m square)
BOX_WALK_M = 0.9  # ... and off a sidewalk
BOX_DRIVE_M = 1.3  # ... and off a driveway
FRONT_M = 22.0  # a driveway this near: houses front the street here
LINE_M = 32.0  # a hydro pole this near: the houses are fed from overhead
BOX_SEEN_M = 45.0  # a photographed or mapped box this near serves these houses
HYDRANT_EVERY_M = 150.0
HYDRANT_LATS = (1.8, 1.3, 2.4, 3.0)
HYDRANT_ROOM_M = 0.9
HYDRANT_WALK_M = 0.5
HYDRANT_DRIVE_M = 1.0
HYDRANT_SEEN_M = 90.0
SHIFTS = (0.0, 3.0, -3.0, 6.0, -6.0, 9.0, -9.0)  # along the street, to a lot line
CORNER_M = 18.0
HYDRANT_CORNER_M = 10.0  # hydrants do stand near corners
BEHIND_M = (2.0, 4.0, 6.0, 8.0)  # pavement again this far behind a spot: a median, an island
POST_M = 2.5  # off lamps, signs and each other
_STREETS = ("residential", "living_street", "tertiary")


def _place(
    streets: Sequence, ground, kind: str, every: float, lats: Sequence[float],
    free: Callable[[np.ndarray, np.ndarray], bool], usable: Callable[[np.ndarray], bool],
    alternate: bool, taken: list[np.ndarray],
) -> list[StreetItem]:  # fmt: skip
    """One item every `every` m along each street, at the first free spot near its station
    (`usable(centre point)`, `free(spot, away from the road)`); made spots go into `taken`."""
    out: list[StreetItem] = []
    for st in streets:
        seg = np.hypot(*np.diff(st.xz, axis=0).T)
        s = np.r_[0.0, np.cumsum(seg)]
        ok = np.isin(st.highway, _STREETS) & st.lit
        if s[-1] < 60.0 or not ok.any():
            continue
        tan = np.gradient(st.xz, axis=0)
        tan /= np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
        left = np.stack([tan[:, 1], -tan[:, 0]], 1)
        # The same street gets the same items in every build: hashed from where it starts.
        h = zlib.crc32(np.round(st.xz[0], 0).astype(np.int64).tobytes() + kind.encode())
        side = 1.0 if h & 1 else -1.0
        x = 20.0 + (h >> 1) % max(int(every / 2), 1)
        while x < s[-1] - 15.0:
            for dx in SHIFTS:
                i = int(np.clip(np.searchsorted(s, x + dx), 0, len(s) - 1))
                if not ok[i] or not usable(st.xz[i]):
                    continue
                spot = next((p for lat in lats if free(
                    p := st.xz[i] + side * left[i] * (float(st.edge[i]) + lat),
                    side * left[i])), None)  # fmt: skip
                if spot is None:
                    continue
                y = float(np.asarray(ground(spot[None]), float).reshape(-1)[0])
                if not np.isfinite(y):
                    continue
                face = -side * left[i]
                out.append(StreetItem(kind, (float(spot[0]), y, float(spot[1])),
                                      (float(face[0]), float(face[1])), "rule"))  # fmt: skip
                taken.append(spot)
                break
            x += every
            side = -side if alternate else side
    return out


def _checks(surface, items, walks, keep_off, junctions, houses, kinds, room, walk_m, drive_m,
            corner_m, seen_m):  # fmt: skip
    """(`free(spot, away)`, the spots of `kinds` already there) for one kind of item."""
    xz = np.array([(it.position[0], it.position[2]) for it in items]).reshape(-1, 2)
    kind = np.array([it.kind for it in items])
    same = np.isin(kind, kinds)
    taken = list(xz[same])
    posts = cKDTree(xz[~same]) if (~same).any() else None
    corners = cKDTree(junctions) if junctions is not None and len(junctions) else None

    def free(p: np.ndarray, away: np.ndarray) -> bool:
        pt = shapely.Point(p)
        if float(surface.distance(p[None])[0]) < room:
            return False
        # Pavement again behind the spot: the median of a divided street or an island.
        if float(surface.distance(p[None] + np.outer(BEHIND_M, away)).min()) < 0.5:
            return False
        if walks is not None and shapely.dwithin(walks, pt, walk_m):
            return False
        if keep_off is not None and shapely.dwithin(keep_off, pt, drive_m):
            return False
        if houses is not None and len(houses.query(pt, predicate="dwithin", distance=1.5)):
            return False
        if corners is not None and corners.query(p)[0] < corner_m:
            return False
        if posts is not None and posts.query(p)[0] < POST_M:
            return False
        return all(float(np.hypot(*(p - b))) >= seen_m for b in taken)

    return free, taken


def rule_boxes(
    streets: Sequence, surface, ground: Callable[[np.ndarray], np.ndarray],
    items: Sequence[StreetItem], *, walks: shapely.Geometry | None = None,
    keep_off: shapely.Geometry | None = None, junctions: np.ndarray | None = None,
    houses: shapely.STRtree | None = None,
) -> list[StreetItem]:  # fmt: skip
    """`streets`: `street_plan.Street`s; `surface`: the drivable surface up to the curb;
    `items`: everything already standing; `keep_off`: driveways (without them no street is
    known to have house fronts, and no box is made); `houses`: a tree of footprints."""
    if keep_off is None or keep_off.is_empty:
        return []
    free, taken = _checks(surface, items, walks, keep_off, junctions, houses,
                          (BOX_GREEN, BOX_GREY), BOX_ROOM_M, BOX_WALK_M, BOX_DRIVE_M, CORNER_M,
                          BOX_SEEN_M)  # fmt: skip
    pole_xz = np.array([(it.position[0], it.position[2]) for it in items
                        if it.kind == POLE_UTILITY]).reshape(-1, 2)  # fmt: skip
    poles = cKDTree(pole_xz) if len(pole_xz) else None

    def fronted(p: np.ndarray) -> bool:
        return shapely.dwithin(keep_off, shapely.Point(p), FRONT_M) and (
            poles is None or poles.query(p)[0] >= LINE_M)  # fmt: skip

    return _place(streets, ground, BOX_GREEN, BOX_EVERY_M, BOX_LATS,
                  lambda p, away: free(p, away) and fronted(p), fronted, True, taken)  # fmt: skip


def rule_hydrants(
    streets: Sequence, surface, ground: Callable[[np.ndarray], np.ndarray],
    items: Sequence[StreetItem], *, walks: shapely.Geometry | None = None,
    keep_off: shapely.Geometry | None = None, junctions: np.ndarray | None = None,
    houses: shapely.STRtree | None = None,
) -> list[StreetItem]:  # fmt: skip
    """As `rule_boxes`, for hydrants: also on streets without house fronts."""
    free, taken = _checks(surface, items, walks, keep_off, junctions, houses, (HYDRANT,),
                          HYDRANT_ROOM_M, HYDRANT_WALK_M, HYDRANT_DRIVE_M, HYDRANT_CORNER_M,
                          HYDRANT_SEEN_M)  # fmt: skip
    return _place(streets, ground, HYDRANT, HYDRANT_EVERY_M, HYDRANT_LATS, free,
                  lambda p: True, False, taken)  # fmt: skip
