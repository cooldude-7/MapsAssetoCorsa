"""What stands in a parking lot besides its lines, for `geometry.places`: where the curbed
islands at the ends of the stall rows, the light poles and the cart corrals go.

Shapely and numpy only; `places._Planner.lot_details` drapes the islands and
`place_props.PropSet` makes the poles and corrals.

Rules (Ontario plaza practice, ASSUMED where no source is given):

- a row of `ISLAND_ROW` stalls or more ends in a curbed, planted island one stall wide at both
  ends (Town of Oakville zoning by-law 2014-014 asks for landscaped islands at the ends of
  parking rows in larger lots); two rows back to back share one island; only without an
  aerial photo, which shows where the real ones are (`place_photo.planted`);
- light poles stand on the line at the back of the stalls (between two rows back to back, or
  at the lot's edge), one about every `POLE_EVERY_M` along a row, `POLE_APART_M` or more from
  the next pole: 9 m poles on concrete bases light about 30 m each way;
- a lot of `CORRAL_LOT` stalls or more (a supermarket's or a big store's) has a cart corral
  in one stall of every `CORRAL_ROWS`th long row.

A stall given to an island or a corral is no stall any more (no car parks there).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely

__all__ = ["LotPlan", "Row", "plan_lot", "rows_of"]

ISLAND_ROW = 8
POLE_EVERY_M = 30.0
POLE_APART_M = 16.0
CORRAL_LOT = 120
CORRAL_ROWS = 4
CORRAL_ROW = 12  # stalls in a row that can hold a corral


@dataclass(frozen=True)
class Row:
    """A run of stalls side by side: `first` its first stall's index, `n` how many, `a` the
    first corner on the aisle side, `t` along the row, `d` into the stalls, `w` x `depth`."""

    first: int
    n: int
    a: np.ndarray
    t: np.ndarray
    d: np.ndarray
    w: float
    depth: float


@dataclass
class LotPlan:
    islands: list[shapely.Polygon] = field(default_factory=list)  # merged where they touch
    poles: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # (xz, along)
    corrals: list[tuple[np.ndarray, np.ndarray, float, float]] = field(default_factory=list)
    gone: set[int] = field(default_factory=set)  # stalls that are islands or corrals now


def rows_of(stalls) -> list[Row]:
    """The rows in a lot's stall rectangles (base, tip, tip, base; as `parking_stalls` lays
    them: one after the other along the aisle)."""
    out: list[Row] = []
    q = [np.asarray(s.exterior.coords)[:4] for s in stalls]
    i = 0
    while i < len(q):
        j = i
        while j + 1 < len(q) and float(np.abs(q[j + 1][[0, 1]] - q[j][[3, 2]]).max()) < 0.05:
            j += 1
        t = q[i][3] - q[i][0]
        d = q[i][1] - q[i][0]
        w, depth = float(np.linalg.norm(t)), float(np.linalg.norm(d))
        if w > 1e-6 and depth > 1e-6:
            out.append(Row(i, j - i + 1, q[i][0], t / w, d / depth, w, depth))
        i = j + 1
    return out


def plan_lot(stalls, islands: bool = True, corrals: bool = True) -> LotPlan:
    """Islands, light poles and cart corrals for one lot's stalls (module notes). `islands`
    False: none by rule, the photo shows where they are (`place_photo.planted`);
    `corrals` False: the map has the lot's own."""
    plan = LotPlan()
    rows = rows_of(stalls)
    ends = []
    for r in rows:
        if islands and r.n >= ISLAND_ROW:
            for k in (r.first, r.first + r.n - 1):
                plan.gone.add(k)
                ends.append(stalls[k].buffer(-0.05, join_style="mitre"))
    if ends:
        merged = shapely.union_all([e.buffer(0.3, join_style="mitre") for e in ends])
        merged = merged.buffer(-0.3, join_style="mitre")
        plan.islands = [g for g in shapely.get_parts(merged) if g.geom_type == "Polygon"]
    placed: list[np.ndarray] = []
    for r in rows:
        if r.n < ISLAND_ROW:
            continue
        count = max(1, int(round(r.n * r.w / POLE_EVERY_M)))
        for j in range(count):
            k = int(round((j + 0.5) * r.n / count))  # a line between two stalls
            xz = r.a + r.t * (k * r.w) + r.d * r.depth
            if all(float(np.hypot(*(xz - o))) >= POLE_APART_M for o in placed):
                placed.append(xz)
                plan.poles.append((xz, r.t))
    if corrals and len(stalls) >= CORRAL_LOT:
        long_rows = [r for r in rows if r.n >= CORRAL_ROW]
        for r in long_rows[CORRAL_ROWS // 2 :: CORRAL_ROWS]:
            k = r.n // 3
            if (r.first + k) in plan.gone:
                continue
            plan.gone.add(r.first + k)
            mid = r.a + r.t * ((k + 0.5) * r.w) + r.d * (0.5 * r.depth)
            plan.corrals.append((mid, r.d, r.w, r.depth))
    return plan
