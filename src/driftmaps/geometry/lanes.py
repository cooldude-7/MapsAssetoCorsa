"""Lanes: the lane layout of a road from its OSM lane tags, and the lines Ontario paints on it.

Layout (`way_lanes`, `RoadLanes`): `lanes`, `lanes:forward` / `lanes:backward` (and
`lanes:both_ways`, a centre two-way left-turn lane), `turn:lanes` / `turn:lanes:forward` /
`turn:lanes:backward`, `oneway`. The carriageway width comes from `width` or lanes x the
Ontario lane width (`geo.attributes.LANE_WIDTH_M["na"]`: 3.6 m arterials, 3.3-3.4 m
collectors, 3.0 m locals; TAC GDG Table 4.1.x, docs/research/intersections.md); the lanes share
it equally. With right-hand traffic the lanes in the driving direction are on the right; the
line between the two directions sits `centre` metres left of the centreline.

Markings (OTM Book 11, docs/research/intersections.md):
- white broken lane lines (3 m line, 6 m gap; 9 m on rural roads) between lanes of the
  same direction; a solid
  white line where a turn-only lane runs beside a through lane (its storage length);
- yellow centre line between the two directions (`centre_styles`): double solid on multi-lane
  roads, urban arterials and rural main roads, single solid on urban two-lane collectors, none
  on urban local streets and on small rural roads (street photos of Oakville and Burlington);
  OSM's `lane_markings` overrides the class;
- edge lines on uncurbed roads: white on the right, yellow on the left of a one-way
  carriageway (a divided road's median side); none where a curb is the edge (urban) and on
  small rural roads without a centre line.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from driftmaps.geo.attributes import BIKE_LANE_M, bike_lanes, is_oneway
from driftmaps.geometry.street_items import highway_rank
from driftmaps.geometry.streetscape import _speed

__all__ = [
    "BROKEN_GAP_M",
    "BROKEN_LINE_M",
    "LANE_LINE_WIDTH_M",
    "CENTRE_DOUBLE",
    "CENTRE_NONE",
    "CENTRE_SINGLE",
    "PaintLine",
    "RoadLanes",
    "WayLanes",
    "centre_styles",
    "line_tag",
    "paint_lines",
    "road_lanes",
    "way_lanes",
]

# OTM Book 11 (2000) s.3.5: broken lane lines are 3 m segments with 6 m gaps on urban roads
# and 9 m gaps on rural roads, about 10 cm wide; a broken directional dividing (centre) line
# is 3 m / 6 m everywhere.
BROKEN_LINE_M = 3.0
BROKEN_GAP_M = 6.0
BROKEN_GAP_RURAL_M = 9.0
LANE_LINE_WIDTH_M = 0.10
LANE_LEAST_M, LANE_MOST_M = 2.3, 5.5  # room between two lines that is one lane
ARROW_LANE_M = 2.0  # room enough for an arrow where the lane is known

_TURN_ONLY = frozenset({"left", "right", "sharp_left", "sharp_right", "slight_left",
                        "slight_right", "reverse", "merge_to_left", "merge_to_right"})  # fmt: skip


def _int(v: str | None) -> int | None:
    raw = (v or "").split(";")[0].strip()
    return int(raw) if raw.isdigit() else None


def _turns(v: str | None, n: int) -> tuple[str, ...]:
    """`turn:lanes` split per lane (left to right), "" for none; () if it does not match."""
    if not v:
        return ()
    parts = tuple(p.strip() for p in v.split("|"))
    if len(parts) != n:
        return ()
    return tuple("" if p in ("none", "") else p for p in parts)


@dataclass(frozen=True)
class WayLanes:
    """Lanes of one way as driven (`forward`: in the driving direction), turn lanes left to
    right as those drivers see them, and whether OSM said so (`tagged`)."""

    forward: int
    backward: int
    turn_forward: tuple[str, ...] = ()
    turn_backward: tuple[str, ...] = ()
    centre_turn: int = 0  # a two-way left-turn lane in the middle (lanes:both_ways)
    tagged: bool = False
    bike: tuple[bool, bool] = (False, False)  # painted bike lanes (left, right) as driven

    @property
    def total(self) -> int:
        return self.forward + self.backward + self.centre_turn


def way_lanes(tags: Mapping[str, str], along: bool = True) -> WayLanes:
    """The lanes of a way driven along its node order (`along`) or against it."""
    ow = is_oneway(tags)
    total = _int(tags.get("lanes"))
    hw = tags.get("highway", "")
    bike = bike_lanes(tags) if along else bike_lanes(tags)[::-1]
    if ow != 0:
        n = total or _int(tags.get("lanes:forward")) or (2 if hw in ("motorway", "trunk") else 1)
        turns = _turns(tags.get("turn:lanes") or tags.get("turn:lanes:forward"), n)
        return WayLanes(n, 0, turns, (), 0, total is not None, bike)
    f, b = _int(tags.get("lanes:forward")), _int(tags.get("lanes:backward"))
    both = _int(tags.get("lanes:both_ways")) or 0
    tagged = total is not None or f is not None or b is not None
    if f is None or b is None:
        rest = max((total or 2) - both, 2 if total is None else 1)
        if f is None and b is None:
            f = (rest + 1) // 2
            b = rest - f
        elif f is None:
            f = max(rest - b, 1)
        else:
            b = max(rest - f, 0)
    tf = _turns(tags.get("turn:lanes:forward"), f)
    tb = _turns(tags.get("turn:lanes:backward"), b)
    if not along:
        f, b, tf, tb = b, f, tb, tf
    return WayLanes(f, b, tf, tb, both, tagged, bike)


@dataclass
class RoadLanes:
    """Per station (N,): lanes in the driving direction and against it, the lane width and
    the lateral offset (+ left) of the line between the two directions; turn lanes per
    station (left to right as each direction's drivers see them)."""

    n_fwd: np.ndarray
    n_bwd: np.ndarray
    lane_w: np.ndarray
    centre: np.ndarray
    half_width: np.ndarray
    turn_fwd: list[tuple[str, ...]]
    turn_bwd: list[tuple[str, ...]]
    tagged: np.ndarray
    right_hand: bool = True
    # The travelled way without bike and parking lanes, and the centre line's right and left
    # sides (a two-way left-turn lane lies between), + left; None: the whole pavement.
    lo: np.ndarray | None = None
    hi: np.ndarray | None = None
    c_lo: np.ndarray | None = None
    c_hi: np.ndarray | None = None
    lines: Sequence[PaintLine] = ()  # what is painted, where the photo shows it

    def __len__(self) -> int:
        return len(self.n_fwd)

    def span(self, i: int, forward: bool) -> tuple[float, float] | None:
        """(l0, l1), l0 < l1, the lateral span of the lanes in one direction at station `i`,
        or None when no lane runs that way (a one-way carriageway)."""
        hw, c = float(self.half_width[i]), float(self.centre[i])
        n = int(self.n_fwd[i] if forward else self.n_bwd[i])
        if n <= 0:
            return None
        right_side = forward == self.right_hand  # these lanes are right of the centre line
        lo = -hw if self.lo is None else float(self.lo[i])
        hi = hw if self.hi is None else float(self.hi[i])
        if self.c_lo is None or self.c_hi is None:
            c_lo = c_hi = c
        else:
            c_lo, c_hi = float(self.c_lo[i]), float(self.c_hi[i])
        if self.n_fwd[i] <= 0 or self.n_bwd[i] <= 0:  # one-way: the whole travelled way
            return (lo, hi) if self.lo is not None else ((-hw, c) if right_side else (c, hw))
        return (lo, c_lo) if right_side else (c_hi, hi)

    def lane_centres(self, i: int, forward: bool) -> list[float]:
        """Lateral offsets of the lanes in one direction, left to right as their drivers see
        them."""
        sp = self.span(i, forward)
        if sp is None:
            return []
        n = int(self.n_fwd[i] if forward else self.n_bwd[i])
        w = (sp[1] - sp[0]) / n
        centres = [sp[1] - (k + 0.5) * w for k in range(n)]  # left to right, driving +s
        return centres if forward else centres[::-1]

    def lane_middles(self, i: int, forward: bool) -> list[float]:
        """`lane_centres`, in the middle between the painted lines where those are known (real
        lanes are not equally wide). NaN: a line runs there, an arrow would stand on it."""
        centres = self.lane_centres(i, forward)
        a, b = max(i - 12, 0), min(i + 12, len(self) - 1)
        at = [float(np.median(p.offset[a:b][p.keep[a:b]])) for p in self.lines
              if p.colour != "green" and p.keep[a:b].any()]  # fmt: skip
        if not at:
            return centres
        hw = float(self.half_width[i])
        at = np.unique(np.clip([-hw, *at, hw], -hw, hw))
        wide = np.diff(at)
        mids = (0.5 * (at[1:] + at[:-1]))[(wide > LANE_LEAST_M) & (wide < LANE_MOST_M)]
        out = [float(mids[np.argmin(np.abs(mids - c))]) if len(mids) else c for c in centres]
        near = all(abs(o - c) < 1.8 for o, c in zip(out, centres, strict=True))
        out = out if near and len(set(out)) == len(out) else centres
        for k, c in enumerate(out):
            if np.min(np.abs(at - c)) <= 0.5 * LANE_LEAST_M - 0.05:
                j = int(np.clip(np.searchsorted(at, c), 1, len(at) - 1))  # the gap it lies in
                mid = float(0.5 * (at[j - 1] + at[j]))
                fits = ARROW_LANE_M <= at[j] - at[j - 1] < LANE_MOST_M and abs(mid - c) < 1.2
                out[k] = mid if fits else np.nan
        return out


    def solid_back(self, s: np.ndarray, end: float, forward: bool) -> list[float]:
        """Per line between two lanes of one direction, left to right as driven: how far it
        is painted solid back from the stop line at station `end` (0: dashed, or none seen
        in the photo). The last metres before the stop line do not count."""
        d = 1.0 if forward else -1.0

        def at(back: float) -> int:
            return int(np.clip(np.searchsorted(s, end - d * back), 0, len(s) - 2))

        i = at(SOLID_FROM_M)
        centres = self.lane_centres(i, forward)
        out = [0.0] * max(len(centres) - 1, 0)
        for p in self.lines:
            if p.colour != "white" or p.role != "lane":
                continue
            o = float(p.offset[i])
            k = next((k for k in range(len(out))
                      if min(centres[k : k + 2]) < o < max(centres[k : k + 2])), None)  # fmt: skip
            if k is None:
                continue
            far = back = SOLID_FROM_M
            while back < SOLID_LOOK_M and s[0] < end - d * back < s[-1] and back - far < 2.0:
                j = at(back)
                if p.keep[j] and abs(p.offset[j] - o) < LANE_LEAST_M:
                    far = back
                back += 0.5
            if far > SOLID_FROM_M:
                out[k] = max(out[k], far)
        return out


SOLID_FROM_M = 12.0  # a line may stop this far before the stop line
SOLID_LOOK_M = 200.0


def road_lanes(
    half_width: np.ndarray,
    ways: Sequence[WayLanes],
    *,
    right_hand: bool = True,
) -> RoadLanes:
    """The lane layout per station from each station's `WayLanes` (as driven)."""
    hw = np.asarray(half_width, np.float64)
    nf = np.array([w.forward for w in ways], np.int64)
    nb = np.array([w.backward for w in ways], np.int64)
    ct = np.array([w.centre_turn for w in ways], np.int64)
    total = np.maximum(nf + nb + ct, 1)
    bike = np.array([w.bike for w in ways], float).reshape(-1, 2) * BIKE_LANE_M
    bike[2.0 * hw - bike.sum(axis=1) < 2.5 * total] = 0.0  # no room for them
    lo, hi = -hw + bike[:, 1], hw - bike[:, 0]
    lw = (hi - lo) / total
    # The line between the directions: forward lanes from the right edge (right-hand traffic);
    # a centre turn lane sits on it (the yellow lines are drawn either side, ASSUMED one line).
    centre = lo + (nf + 0.5 * ct) * lw if right_hand else hi - (nf + 0.5 * ct) * lw
    return RoadLanes(
        nf, nb, lw, centre, hw,
        [w.turn_forward for w in ways], [w.turn_backward for w in ways],
        np.array([w.tagged for w in ways], bool), right_hand,
        *((lo, hi) if bike.any() else ()),
    )  # fmt: skip


@dataclass
class PaintLine:
    """One painted line: `colour` "white" / "yellow", lateral `offset` (N,) (+ left) of its
    centre, `width`, `keep` (N - 1,) the segments painted (dashes, where it exists), and its
    `role` ("centre", "lane", "edge")."""

    colour: str
    offset: np.ndarray
    width: float
    keep: np.ndarray
    role: str


MAX_LINE_SLOPE = 0.3  # a line never moves sideways faster than this (m per m along the road)


def _broken(s: np.ndarray, gap: float = BROKEN_GAP_M) -> np.ndarray:
    mid = 0.5 * (s[:-1] + s[1:])
    return (mid % (BROKEN_LINE_M + gap)) < BROKEN_LINE_M


def _seg(mask: np.ndarray) -> np.ndarray:
    return mask[:-1] & mask[1:]


CENTRE_NONE, CENTRE_DOUBLE, CENTRE_SINGLE = 0, 1, 2
LINED_KMH = 80.0  # a small rural road posted this fast has its lines (ASSUMED)


def line_tag(tags: Mapping[str, str]) -> int:
    """What a road's tags say about its painted lines: +1 it has them (`lane_markings=yes`, or
    posted at `LINED_KMH` or more), -1 it has none (`lane_markings=no`), 0 nothing."""
    v = tags.get("lane_markings", "")
    if v in ("yes", "no"):
        return 1 if v == "yes" else -1
    kmh = _speed(tags)
    return 1 if kmh is not None and kmh >= LINED_KMH else 0


def centre_styles(
    lanes: RoadLanes,
    *,
    urban: np.ndarray,
    highway: Sequence[str],
    centre_ok: np.ndarray,
    oneway: np.ndarray,
    lined: np.ndarray | None = None,
) -> np.ndarray:
    """(N,) the yellow centre line of a road: `CENTRE_NONE`, `CENTRE_DOUBLE` (solid) or
    `CENTRE_SINGLE` (solid). `lined` (N,): `line_tag` of its way."""
    n = len(lanes.centre)
    rank = np.array([highway_rank(h) for h in highway])
    lined = np.zeros(n, np.int64) if lined is None else np.asarray(lined)
    urban = np.asarray(urban, bool)
    two_way = (lanes.n_fwd > 0) & (lanes.n_bwd > 0) & (np.asarray(oneway) == 0) & (lined >= 0)
    main = (lanes.n_fwd + lanes.n_bwd >= 3) | (rank >= highway_rank("secondary"))
    out = np.zeros(n, np.int64)
    out[two_way & ~urban & centre_ok & (main | (lined > 0))] = CENTRE_DOUBLE
    collector = (rank >= highway_rank("tertiary")) | lanes.tagged & centre_ok
    collector &= rank > highway_rank("residential")
    out[two_way & urban & (collector | (lined > 0))] = CENTRE_SINGLE
    out[two_way & urban & main] = CENTRE_DOUBLE
    return out


def paint_lines(
    s: np.ndarray,
    lanes: RoadLanes,
    *,
    urban: np.ndarray,
    highway: Sequence[str],
    centre_ok: np.ndarray,
    edge_ok: np.ndarray,
    oneway: np.ndarray,
    centre_width: float = 0.12,
    centre_gap: float = 0.12,
    edge_width: float = 0.15,
    edge_inset: float = 0.20,
    lined: np.ndarray | None = None,
) -> list[PaintLine]:
    """The lines on one road (see the module docstring). `urban` (N,): curbed urban section
    (no edge lines, the urban centre-line rules); `highway` (N,) the OSM class; `centre_ok`
    (N,): where the caller paints a centre line on rural roads; `edge_ok` (N,): where edge
    lines may be painted; `oneway` (N,) +1 / -1 / 0 as driven; `lined` (N,): `line_tag`."""
    n = len(s)
    s = np.asarray(s, np.float64)
    urban = np.asarray(urban, bool)
    oneway = np.asarray(oneway)
    hw = lanes.half_width
    broken = _broken(s)
    rural_broken = _broken(s, BROKEN_GAP_RURAL_M)
    out: list[PaintLine] = []
    rank = np.array([highway_rank(h) for h in highway])
    two_way = (lanes.n_fwd > 0) & (lanes.n_bwd > 0) & (oneway == 0)
    style = centre_styles(
        lanes, urban=urban, highway=highway, centre_ok=centre_ok, oneway=oneway, lined=lined
    )
    c = lanes.centre
    lo = -hw if lanes.lo is None else lanes.lo
    hi = hw if lanes.hi is None else lanes.hi
    g = centre_gap / 2 + centre_width / 2
    double, single = _seg(style == CENTRE_DOUBLE), _seg(style == CENTRE_SINGLE)
    if double.any():
        out.append(PaintLine("yellow", c + g, centre_width, double, "centre"))
        out.append(PaintLine("yellow", c - g, centre_width, double, "centre"))
    if single.any():
        out.append(PaintLine("yellow", c.copy(), centre_width, single, "centre"))

    # Lane lines between lanes of one direction. None on a residential street's two lanes one
    # way (beside the planted island at a subdivision's entrance): these are as bare as the rest.
    bare = urban & (rank <= highway_rank("residential")) & (lanes.n_fwd + lanes.n_bwd <= 2)
    bare &= (np.zeros(n) if lined is None else np.asarray(lined)) <= 0
    for forward in (True, False):
        count = lanes.n_fwd if forward else lanes.n_bwd
        kmax = int(count.max()) if n else 0
        turns = lanes.turn_fwd if forward else lanes.turn_bwd
        right_side = forward == lanes.right_hand
        for k in range(1, kmax):
            exists = count > k
            off = np.zeros(n)
            # Boundary k counted from the centre line (or a one-way's left edge) outwards.
            if right_side:
                start = np.where(two_way, c, hi)
                off = start - k * lanes.lane_w
            else:
                start = np.where(two_way, c, lo)
                off = start + k * lanes.lane_w
            # Solid where exactly one of the two lanes is turn-only (OTM Book 11: lane-use
            # lines are solid over a turn lane's storage length).
            solid = np.zeros(n, bool)
            for i in np.flatnonzero(exists):
                t = turns[i]
                if len(t) == count[i]:
                    # lanes left to right as their drivers see them: boundary k lies between
                    # lane k-1 and lane k counted from the centre (the drivers' left).
                    a, b = t[k - 1], t[k]
                    ta = bool(set(a.split(";")) <= _TURN_ONLY) if a else False
                    tb = bool(set(b.split(";")) <= _TURN_ONLY) if b else False
                    solid[i] = ta != tb
            tagged = np.array([bool(t) and any(t) for t in turns], bool)
            seg = _seg(exists & ~(bare & ~tagged))
            dashes = np.where(urban[:-1], broken, rural_broken)
            keep = seg & (dashes | _seg(solid))
            if keep.any():
                out.append(PaintLine("white", off, LANE_LINE_WIDTH_M, keep, "lane"))

    # The white line of a bike lane (OTM Book 18).
    for side, room in ((lo, lo + hw), (hi, hw - hi)):
        lane = _seg(room > 1.0)
        if lane.any():
            out.append(PaintLine("white", side.copy(), LANE_LINE_WIDTH_M, lane, "lane"))

    # Edge lines on uncurbed roads.
    main = (rank >= highway_rank("secondary")) | (lanes.n_fwd + lanes.n_bwd >= 3)
    main |= (oneway != 0) | ((np.zeros(n) if lined is None else np.asarray(lined)) > 0)
    edge = _seg(edge_ok & ~urban & main)
    if edge.any():
        inset = hw - edge_inset
        one = _seg(oneway != 0)
        left_yellow = one & (oneway[:-1] > 0) if lanes.right_hand else one & (oneway[:-1] < 0)
        right_yellow = one & ~left_yellow
        out.append(PaintLine("white", inset.copy(), edge_width, edge & ~left_yellow, "edge"))
        out.append(PaintLine("yellow", inset.copy(), edge_width, edge & left_yellow, "edge"))
        out.append(PaintLine("white", -inset, edge_width, edge & ~right_yellow, "edge"))
        out.append(PaintLine("yellow", -inset, edge_width, edge & right_yellow, "edge"))
    # Where a lane begins or ends, boundary k is another line from one station to the next: the
    # line stops and starts again, no slash across the lane joins the two.
    for p in out:
        p.keep &= np.abs(np.diff(p.offset)) <= MAX_LINE_SLOPE * np.maximum(np.diff(s), 1e-6)
    return [p for p in out if p.keep.any()]
