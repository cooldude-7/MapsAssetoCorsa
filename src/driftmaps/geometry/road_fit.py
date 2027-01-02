"""Roads as the aerial photo shows them: width, place and painted lines (`photo_road` reads,
this module decides).

For the main and collector roads (`FIT_CLASSES`; residential streets keep the rule, which
matches the real ones) `fit_road` turns a `photo_road.RoadRead` into

- `half` and `shift`: the asphalt's half width and how far its middle lies left of the map's
  line. On curbed roads the photo's edge is the back of the curb, the gutter and curb are taken
  off; on rural ones the gravel shoulder is told from asphalt by the white edge line. Left as
  mapped wherever the photo does not show both edges (`EDGE_SHARE`);
- `lines`: the lines seen, as `lanes.PaintLine` (dashes at their standard length and gap),
  where the photo is a sound witness: the road clearly visible and its centre line (one-way:
  a lane line) found along most of `USE_WINDOW_M`. Everywhere else `lanes.paint_lines` applies
  Ontario's rules, so a shadowed or rebuilt road never loses its paint;
- the travelled way: the lanes between the lines, without the bike and parking lanes, for the
  AI line, stop lines, arrows, signals and signs (`apply_layout`).

`fit_sides` does this for all side roads at once and moves the junction nodes with them, so
the pieces of one street still meet.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.ndimage import (
    binary_closing,
    binary_opening,
    gaussian_filter1d,
    grey_closing,
    grey_opening,
    label,
    maximum,
    maximum_filter1d,
    median_filter,
    minimum_filter1d,
    percentile_filter,
    uniform_filter,
)
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree

from driftmaps.geo.aerial import AerialError
from driftmaps.geometry import edge_lines, median_photo, small_lines, street_curbs
from driftmaps.geometry import lanes as lanes_mod
from driftmaps.geometry.curb_line import (
    STREET_STEP_M,
    UNSEEN,
    middle_of,
    steady_width,
    wider_in_bends,
)
from driftmaps.geometry.curb_scan import CurbScan
from driftmaps.geometry.lane_walks import rainbow_walk
from driftmaps.geometry.lanes import LANE_LINE_WIDTH_M, PaintLine, RoadLanes
from driftmaps.geometry.photo_road import (
    COL_M,
    RES_M,
    Mouth,
    RoadRead,
    Track,
    read_brick,
    read_mouth,
    read_road,
    read_stop_line,
)
from driftmaps.geometry.photo_road import offsets as read_offsets
from driftmaps.geometry.steady import steady, steady_edge
from driftmaps.geometry.streetscape import SIDEWALK_LOCAL_M, SidewalkIndex, section_offsets

__all__ = ["FIT_CLASSES", "PhotoRoads", "RoadFit", "apply_layout", "fit_road", "join_fits",
           "merge_lines"]  # fmt: skip

FIT_CLASSES = frozenset({"trunk", "primary", "secondary", "tertiary", "unclassified"})
PINNED = 100.0
VERGE_LINE_M, VERGE_PAVED_M = 0.12, 0.35  # to the edge line's middle; from there to the edge
VERGE_LINE_LONG_M = 15.0
# Either side of where bare ground seems to begin, and how bright that is to the laser.
BARE_IN_M, BARE_OUT_M, BARE_ALONG_M = (-1.6, -0.5), (0.5, 1.5), 40.0
BARE_LIGHT, BARE_MORE = 0.67, 1.06
LAWN_MOST_M, LAWN_OVER_M = 11.0, 1.0  # looked for so far; so much of a road may lie on grass
VERGE_CURB_M = 0.9
LINE_ENDS = 12  # stations
# What the scan has beyond a road's bare edge is a curb (with a parking lane before it) where
# this share of it lies at one distance, within so much, over so many metres. The bank of a
# ditch does so for shorter pieces only (0.06-0.13; curbs 0.6-0.95).
STEADY_SHARE, STEADY_M, STEADY_WINDOW_M = 0.35, 0.35, 250.0
CURBED_SHARE = 0.55  # a street with curbs has them at so much of its edge line
BEYOND_MOST_M = 5.0  # no lane between a road's edge line and its curb is wider
BEYOND_ALONG_M = 50.0
LANE_LIKE_M, TURN_ROOM_M = 1.2, 4.6
BIKE_ROOM_M = 1.9  # a curb this near the edge line: a gutter or a bike lane between them
NO_CURB, NO_CURB_M, NO_CURB_WALK = 0.15, 30.0, 0.3  # a street of grass edges has so much
# curb or sidewalk for each metre of them at most, and so many metres of them at least
NO_CURB_SURE = 0.08  # with more sidewalk than that (most such streets have curbs), this much curb
NARROW_SHARE = 0.35  # so much of a street with grass right beside both edges is a narrow one
AGAIN_MOST, AGAIN_LONG_M = 3, 30.0  # times; how long it is still off for another one
AGAIN_M = 0.8  # the road swings beside the map's line by more: its lines are read again
SIDES_END_M = 3.0  # a street's ends stay where the next one goes on
SURE_EASE_M = 16.0  # from what stays as it is (a bridge) to the curbs of the laser scan
# By the laser scan's curbs alone:
SEEN_ROLE = "seen centre"  # a small street's centre line, whatever else the photo says of it
SMALL_CLASSES = frozenset({"residential", "living_street", "service"})
SMALL_SEEN_M = 6.0
BAY_M = 16.0  # a street that is wider for less than this has an entrance there
ENTRANCE_M = 0.8  # ... that is at least so much deeper
BUMP_M = 8.0
CURB_HOLD_M = 15.0  # a curb goes on where a car or a driveway hides it
CURB_SMOOTH_M = 4.0
CURB_ALONG_M = 1.2
FLUSH_M, FLUSH_RUN_M = (-0.4, 2.2), 12.0  # a sidewalk so near the edge may touch it
CURB_FAR_M = 5.0  # a curb is not looked for further from the edge expected
CURB_SHARE = 0.25
CURB_BACK_M = 0.55  # gutter and curb, seen from the air, between the asphalt and the grass
THROUGH_CLEAR_M, THROUGH_EASE = 8.0, 4.0  # where only a turn lane or a driveway joins; stations
NODE_CLEAR_M = 20.0  # the corners' curves widen the road this near a junction
EDGE_WINDOW_M = 24.0
KEEP_OUT_M, DECK_SIDE_M = 5.0, 60.0
DECK_SEEN, DECK_EVEN_M = 0.6, 0.8  # share of a bridge, metres its width varies
EDGE_DIP_M = 1.5  # an edge that comes in for less than this and goes out again soon does not
EDGE_SHARE = 0.4  # both edges seen along at least this share of the window
FADE_M = 25.0
MAX_SHIFT_M = 3.5  # the map is seldom further off: another road
OLD_PHOTO_M = 40.0
UNSEEN_MOST_M = 70.0  # of an edge between two curbs: what the photo guesses there is dropped
SPINE_SMOOTH_M, SPINE_EASE_M = 15.0, 24.0
SOFT_ALONG_M, SOFT_CURBS = 40.0, 0.25  # so few real curbs near by: the edge is the photo's
SOFT_SWING_M, SOFT_SHORT_M = 3.6, 60.0  # a swing of such an edge, over again so soon, is none
HALF_ROAD_M = 2.0  # least room between a centre line and the asphalt's edge
WIDTH_M = (5.0, 21.0)  # a believable asphalt width
USE_WINDOW_M = 70.0
USE_SHARE = 0.5
NONE_SHARE = 0.06  # this little paint on a clearly seen road: it has none
WHITE_HEIGHT = 0.045  # fainter "lines" are the polish between wheel tracks or tar
YELLOW_HEIGHT = 0.026
YELLOW_PAIRED = 0.022  # ... beside a clearer one a lane away
SURE_YELLOW_M = 50.0  # a yellow line this long has a lane beside it
SURE_LANE_M = 30.0  # ... and a white line beside it for so long is its lane's
DOUBLE_HEIGHT = 0.07  # two yellow lines blur into one of twice the strength
TO_JUNCTION_M = 45.0
BRIDGE_M = 35.0  # a line goes on behind a car or a shadow this long
SNAP_CURB_M = 0.45  # a "line" this near a curb is the gutter
LANE_MIN_M = 2.55  # narrower between two lines: a bike lane or a buffer
SIDE_LANE_MAX_M = 3.1  # beyond a solid line and this narrow: bike, parking or shoulder
EDGE_WIDTH_M = 0.12
MOUTH_M = 34.0
GREEN_MIN_M = 6.0
EDGE_MIN_M = 40.0  # an edge line shorter than this is a patch of gravel
SITE_ROUGH = 0.0108  # `RoadRead.rough` of ground that is no pavement (real roads: under 0.010)
SITE_NEXT = 0.0075  # ... next to such ground
SITE_WINDOW_M = 200.0
SITE_LONG_M = 80.0  # a shorter stretch does not hide the photo of a crossing
SITE_NEAR_M = 16.0
SPLIT_M = 60.0  # this far from a split its halves may still share the street's width
CLEAR_EDGE = 0.07  # least height of an edge line that vouches for the one across the road
LANE_MOST_M = 4.4  # an edge line is seldom further from the middle of a two-lane road
WEAR_SHARE, WEAR_LANE_M = 0.45, 2.3  # a stripe of wear: height against its neighbours
WEAR_HEIGHT, WEAR_FAINT_SHARE = 0.06, 0.6  # ... of a stripe this faint
GAP_ROWS = 40
STEP_EASE_M = 6.0
# Where a route turns into another street: so sharp, seen over so much of both; it is on neither
# where it runs so far off their direction. Less than so much of a street is not read on its own.
TURN_DEG, TURN_LEG_M, TURN_OFF_DEG, TURN_APART_M = 35.0, 35.0, 8.0, 30.0
TURN_NODE_M, TURN_CORNER_M = 15.0, 10.0
LINE_HOLD_M = 120.0
MID_ROWS = 241  # (120 m)
PALE_EDGE_M = 0.42  # a real edge line has more ground beside it
YELLOW_FULL = 0.069  # just not a double line
LINE_SMOOTH = 37  # rows of 0.5 m
HOLD_M = 65.0  # an edge goes on as it was behind this much (cars queued at a signal)
INHERIT_M = 90.0  # a piece of street this short between junctions is like its neighbours
CLOSE_M = 1.15
CLEARER = 1.35  # so much stronger than a longer one beside it, a short line is the real one
TRUST_SHARE = 0.45
TRUST_WINDOW_M = 300.0
WIGGLE_WINDOWS = (31, 81)  # stations of about 1 m
WIGGLE_MOST_M = 0.5  # a map point is off by this much; a real bend by more
JOIN_SLOPE = 0.035  # two pieces of a line further apart sideways than this are two lines
LANE_GAP_M = 0.6  # a line that comes nearer to a stronger one than this ends there
SHORT_LINE_M = 12.0  # no line, and no change from solid to dashed and back, is shorter
HOLD_LINES_M = 120.0  # lines go on beside queued cars and under trees up to the junction
LEAST_USE_M = 60.0
ONE_LANE_M = 4.6  # two lines this close have one lane between them
SWING_M = 40.0
STORAGE_LEAST_M = 18.0  # the solid line of a short turn lane
STORAGE_M = 90.0  # lane lines are solid this far before a junction
MATCH_M = 1.2  # the rule's line and the photo's this near are one line
EASE_STATIONS = 30  # of about 1 m
BESIDE_M, BESIDE_LEAST_M = 2.8, 40.0  # the road lies this far beside the map, for this long
BESIDE_FADE_M = 60.0
OTHER_ROAD_M = 4.5  # a yellow line this near another mapped road is that road's
PAINTED_M, PAINTED_HEIGHT = 60.0, 0.07
SITE_LEAST_M, SITE_SURE, SITE_GRAVEL = 120.0, 0.0165, 0.025
MEDIAN_CELL_M = 0.5
MEDIAN_WINDOW_M = 8.0


@dataclass
class RoadFit:
    """What the photo says about one road, per station (N,)."""

    half: np.ndarray
    shift: np.ndarray  # + = left
    measured: np.ndarray  # both edges seen around here
    use: np.ndarray  # the photo's lines apply (else the rules)
    lines: list[PaintLine] = field(default_factory=list)  # offsets from the *shifted* centre
    lo: np.ndarray | None = None  # travelled way: right and left limits, centre line(s)
    hi: np.ndarray | None = None
    c_lo: np.ndarray | None = None
    c_hi: np.ndarray | None = None
    n_right: np.ndarray | None = None  # lanes right / left of the centre line, 0 unknown
    n_left: np.ndarray | None = None
    edge_left: np.ndarray | None = None  # as seen, from the unshifted centre; NaN: not seen
    edge_right: np.ndarray | None = None
    pin: np.ndarray | None = None  # the width is what it is there
    bare_left: np.ndarray | None = None  # no curb: an edge line, and bare ground beyond it
    bare_right: np.ndarray | None = None
    lined_left: np.ndarray | None = None  # an edge line, there or beside a curb further on
    lined_right: np.ndarray | None = None
    beside: np.ndarray | None = None  # `RoadRead.beside`
    no_curb: bool = False  # a street whose asphalt ends at the grass

    def centre_at(self, i: int) -> tuple[int, float] | None:
        """(how many yellow lines, their middle's offset) the photo shows around station `i`;
        None where it is no witness."""
        n = len(self.half)
        i = int(np.clip(i % n if i < 0 else i, 0, n - 1))
        if not self.use[i]:
            return None
        a, b = max(i - 12, 0), min(i + 12, n - 1)
        at = [float(np.median(p.offset[a:b][p.keep[a:b]])) for p in self.lines
              if p.colour == "yellow" and p.keep[a:b].any()]  # fmt: skip
        return min(len(at), 2), float(np.mean(at)) if at else 0.0

    def part(self, a: int, b: int) -> RoadFit:
        """Stations a..b (inclusive)."""
        c = slice(a, b + 1)
        cut = lambda v: None if v is None else v[c]  # noqa: E731
        lines = [PaintLine(p.colour, p.offset[c], p.width, p.keep[a:b], p.role) for p in self.lines]
        return RoadFit(self.half[c], self.shift[c], self.measured[c], self.use[c], lines,
                       cut(self.lo), cut(self.hi), cut(self.c_lo), cut(self.c_hi),
                       cut(self.n_right), cut(self.n_left), cut(self.edge_left),
                       cut(self.edge_right), cut(self.pin), cut(self.bare_left),
                       cut(self.bare_right), cut(self.lined_left),
                       cut(self.lined_right))  # fmt: skip

    def moved(self, side: np.ndarray) -> None:
        """The centre goes `side` (N,) to the left; what the photo showed stays where it is."""
        self.shift = self.shift + side
        for p in self.lines:
            p.offset = p.offset - side
        for name in ("lo", "hi", "c_lo", "c_hi"):
            v = getattr(self, name)
            if v is not None:
                setattr(self, name, v - side)

    def flipped(self) -> RoadFit:
        """The same road seen from its other end."""
        r = lambda v, k=1: None if v is None else k * v[::-1]  # noqa: E731
        lines = [PaintLine(p.colour, -p.offset[::-1], p.width, p.keep[::-1], p.role)
                 for p in self.lines]  # fmt: skip
        return RoadFit(r(self.half), r(self.shift, -1), r(self.measured), r(self.use), lines,
                       r(self.hi, -1), r(self.lo, -1), r(self.c_hi, -1), r(self.c_lo, -1),
                       r(self.n_left), r(self.n_right), r(self.edge_right), r(self.edge_left),
                       r(self.pin), r(self.bare_right), r(self.bare_left),
                       r(self.lined_right), r(self.lined_left))  # fmt: skip


def _take_lines(fit: RoadFit, geo, whole: RoadFit, line: np.ndarray, left: np.ndarray) -> bool:
    """Gives a piece of street (`geo`: stations, points, directions, left) the painted lines and
    lanes of the `whole` street, read along `line` (N, 2). Whether the photo shows them there."""
    _, xz, _, side = geo
    mid = xz + side * fit.shift[:, None]
    i = cKDTree(line).query(mid)[1]
    use = whole.use[i]
    if use.mean() < 0.5 or whole.lo is None:
        return False
    same = float(np.median((side * left[i]).sum(axis=1))) > 0
    k = 1.0 if same else -1.0
    off = ((line[i] + left[i] * whole.shift[i, None] - mid) * side).sum(axis=1)
    seg = np.minimum(np.minimum(i[:-1], i[1:]), len(line) - 2)
    fit.use = use.copy()
    fit.lines = [PaintLine(p.colour, off + k * p.offset[i], p.width, p.keep[seg], p.role)
                 for p in whole.lines if p.keep[seg].any()]  # fmt: skip
    a, b = (1, 0) if k < 0 else (0, 1)
    sides = (whole.lo, whole.hi), (whole.c_lo, whole.c_hi)
    (fit.lo, fit.hi), (fit.c_lo, fit.c_hi) = (
        (off + k * v[a][i], off + k * v[b][i]) for v in sides)  # fmt: skip
    lanes = whole.n_right, whole.n_left
    fit.n_right, fit.n_left = lanes[a][i], lanes[b][i]
    return True


def join_fits(parts: Sequence[tuple[RoadFit | None, int, int]], keep: np.ndarray) -> RoadFit:
    """The layout (no lines) of a road made of pieces (fit, stations skipped, stations)."""
    cols = []
    for f, skip, n in parts:
        nan, no = np.full(n, np.nan), np.zeros(n, int)
        if f is None or f.lo is None:
            c = [nan, nan, no > 0, no > 0, nan, nan, nan, nan, no, no]
        else:
            c = [f.half, f.shift, f.measured, f.use, f.lo, f.hi, f.c_lo, f.c_hi,
                 f.n_right, f.n_left]  # fmt: skip
        cols.append([v[skip:] for v in c])
    v = [np.concatenate(x)[keep] for x in zip(*cols, strict=True)]
    return RoadFit(v[0], v[1], v[2], v[3], [], *v[4:])


def route_turns(
    s: np.ndarray, xz: np.ndarray, nodes_s: np.ndarray
) -> list[tuple[int, int, int]]:
    """Where the route turns off a street into another one, at an intersection (`nodes_s`) and
    by more than a street bends there: the stations where it leaves the one, is half round, and
    is on the other. Stretches too short to read stay whole."""
    out: list[tuple[int, int, int]] = []
    way = np.unwrap(np.arctan2(*np.gradient(xz, axis=0).T[::-1]))
    for at in np.sort(np.asarray(nodes_s, float)):
        legs = [(s >= at - TURN_LEG_M) & (s < at - 0.5 * TURN_LEG_M),
                (s > at + 0.5 * TURN_LEG_M) & (s <= at + TURN_LEG_M)]  # fmt: skip
        if at - TURN_LEG_M < s[0] or at + TURN_LEG_M > s[-1]:
            continue
        one, two = (float(np.median(way[leg])) for leg in legs)
        if np.degrees(abs(two - one)) < TURN_DEG:
            continue
        near = np.flatnonzero(np.abs(s - at) <= TURN_LEG_M)
        off = [np.flatnonzero(np.abs(way[near] - w) > np.radians(TURN_OFF_DEG))
               for w in (one, two)]  # fmt: skip
        half = np.abs(way[near] - one) > 0.5 * abs(two - one)
        k = int(near[max(int(half.argmax()), 1)])
        if abs(s[k] - at) > TURN_NODE_M:  # (another intersection, near the one where it turns)
            continue
        a, b = min(int(near[off[0][0]]), k - 1), max(int(near[off[1][-1]]) + 1, k + 1)
        last = s[out[-1][2]] if out else s[0]
        if min(s[a] - last, s[-1] - s[b]) >= TURN_APART_M:
            out.append((a, k, b))
    return out


def _joined_fit(fits: Sequence[tuple[RoadFit | None, int, int]], half: np.ndarray) -> RoadFit:
    """One fit of a road read in stretches [a, b) of its stations."""
    n = len(half)
    nan, no = np.full(n, np.nan), np.zeros(n, int)
    out = RoadFit(half.copy(), np.zeros(n), no > 0, no > 0, [], -half, half.copy(), nan.copy(),
                  nan.copy(), no.copy(), no.copy(), nan.copy(), nan.copy(), None, no > 0,
                  no > 0, no > 0, no > 0)  # fmt: skip
    for f, a, b in fits:
        if f is None:
            continue
        for name in ("half", "shift", "measured", "use", "lo", "hi", "c_lo", "c_hi", "n_right",
                     "n_left", "edge_left", "edge_right", "bare_left", "bare_right",
                     "lined_left", "lined_right"):  # fmt: skip
            if getattr(f, name) is not None:
                getattr(out, name)[a:b] = getattr(f, name)
        for p in f.lines:
            off, keep = np.zeros(n), np.zeros(n - 1, bool)
            off[a:b], keep[a : b - 1] = p.offset, p.keep
            off[:a], off[b:] = p.offset[0], p.offset[-1]
            out.lines.append(PaintLine(p.colour, off, p.width, keep, p.role))
    return out


def _roll(v: np.ndarray, s: np.ndarray, window: float, share: float) -> np.ndarray:
    """Running median over `window` metres where at least `share` of it is known."""
    out = np.full(len(v), np.nan)
    lo, hi = np.searchsorted(s, s - window / 2), np.searchsorted(s, s + window / 2, side="right")
    for i in range(len(v)):
        w = v[lo[i] : hi[i]]
        g = w[np.isfinite(w)]
        if len(g) >= max(2, share * len(w)):
            out[i] = np.median(g)
    return out


def _mean(v: np.ndarray, s: np.ndarray, window: float) -> np.ndarray:
    lo, hi = np.searchsorted(s, s - window / 2), np.searchsorted(s, s + window / 2, side="right")
    c = np.concatenate([[0.0], np.cumsum(v)])
    return (c[hi] - c[lo]) / np.maximum(hi - lo, 1)


def _fill(v: np.ndarray, s: np.ndarray, reach: float) -> np.ndarray:
    """`v` with its unknown stations taken from the known ones up to `reach` metres away."""
    ok = np.isfinite(v)
    if not ok.any():
        return v.copy()
    out = np.interp(s, s[ok], v[ok])
    k = np.searchsorted(s[ok], s)
    g = s[ok]
    d = np.minimum(np.abs(s - g[np.clip(k, 0, len(g) - 1)]),
                   np.abs(s - g[np.clip(k - 1, 0, len(g) - 1)]))  # fmt: skip
    out[d > reach] = np.nan
    return out


def _good_tracks(
    read: RoadRead,
    left: np.ndarray,
    right: np.ndarray,
    curbed: bool,
    free: np.ndarray,
    two_way: bool = False,
) -> list[Track]:
    """The tracks that are paint: strong enough, inside the pavement, not its gutter."""
    out = []
    margin = SNAP_CURB_M if curbed else 0.0
    for t in read.tracks:
        i = t.rows
        # Near a median the curb itself is yellowish: only strong yellow counts.
        o = t.offset
        if curbed and _buffer(t, read.tracks, left, right):
            o = np.clip(o, -right + margin + 0.05, left - margin - 0.05)
        near = (o > left - margin) | (o < -right + margin)
        gone = np.where(np.isfinite(left) & np.isfinite(right), near, False)
        low = WHITE_HEIGHT if t.colour == "white" else YELLOW_HEIGHT
        if two_way and t.colour == "yellow" and _turn_lane(t, read.tracks):
            low = YELLOW_PAIRED
        if t.height < low or gone[i].mean() > 0.6:
            continue
        # Only at a junction: crosswalk bars, stop lines. (A turn lane's solid line is longer.)
        storage = two_way and curbed and t.colour == "white" and len(i) * 0.5 >= STORAGE_LEAST_M
        storage &= (t.style[i] == 1).mean() > 0.8
        storage &= ((left - o < LANE_MIN_M) | (right + o < LANE_MIN_M))[i].mean() < 0.3
        if (t.paint & free).sum() < 12 and not storage:
            continue
        o = np.where(gone, np.nan, o)
        k = np.flatnonzero(np.isfinite(o))
        if len(k) < 16:
            continue
        o = o.copy()
        o[k[0] : k[-1] + 1] = np.interp(np.arange(k[0], k[-1] + 1), k, o[k])
        st = np.where(np.isfinite(o), t.style, 0)
        painted = np.flatnonzero(st > 0)
        if not len(painted):
            continue
        # Behind a car the line goes on; across a junction it stops where the photo says so.
        hole = np.flatnonzero((st == 0) & np.isfinite(o) & free & ~_long_gaps(st, free))
        st[hole] = st[painted[np.clip(np.searchsorted(painted, hole), 0, len(painted) - 1)]]
        out.append(Track(t.colour, o, t.paint & np.isfinite(o), st, t.height, t.width_m, t.dash))
    if two_way and not curbed:
        out = _open_road(out, left, right)
    out = [t for t in _joined(out, read.s, free) if not _askew(t)]
    out = _uncrossed(_no_wear(_apart(out), left, right), two_way)
    for t in out:
        _calm(t)
        t.offset[t.rows] = _straight(t.offset[t.rows])
    return out


def _turn_lane(t: Track, tracks: list[Track]) -> bool:
    """A long solid yellow line, a lane's width beside a clearer one: a centre turn lane's."""
    i = t.rows
    if len(i) * 0.5 < 30.0 or (t.style[i] == 1).mean() < 0.9 or t.paint[i].mean() < 0.85:
        return False
    for u in tracks:
        if u is not t and u.colour == "yellow" and u.height >= YELLOW_HEIGHT:
            d = np.abs(u.offset[i] - t.offset[i])
            if (np.isfinite(d) & (d > LANE_MIN_M) & (d < ONE_LANE_M)).mean() > 0.6:
                return True
    return False


def _buffer(t: Track, tracks: list[Track], left: np.ndarray, right: np.ndarray) -> bool:
    """The outer line of a buffered bike lane: right at the gutter, where a "line" is otherwise
    the gutter itself, but clear, long and solid, and so is its twin a buffer's width inside."""
    i = t.rows

    def clear(u: Track) -> bool:
        return u.colour == "white" and u.height >= 0.09 and (u.style[i] == 1).mean() > 0.6

    if len(i) < 120 or not clear(t):
        return False
    for side, edge in ((1, left), (-1, right)):
        room = edge[i] - side * t.offset[i]
        if np.isfinite(room).mean() < 0.5 or not -0.6 < np.nanmedian(room) <= SNAP_CURB_M:
            continue
        for u in tracks:
            d = side * (t.offset[i] - u.offset[i])
            if u is not t and clear(u) and (np.isfinite(d) & (d > 0.7) & (d < 2.1)).mean() > 0.5:
                return True
    return False


def _askew(t: Track) -> bool:
    """A short piece at an angle to the road: a stroke of a painted island's hatching."""
    i = t.rows
    long = len(i) * 0.5
    return long < 25.0 and abs(np.polyfit(i * 0.5, t.offset[i], 1)[0]) > 0.06


def _long_gaps(style: np.ndarray, free: np.ndarray) -> np.ndarray:
    """(N,) where a line's paint is missing for longer than the cars of a queue hide it and
    than the shorter piece beside it: two lines that happen to lie in one row, or a stray."""
    out = np.zeros(len(style), bool)
    runs, n = label((style == 0) & free)
    paint, _ = label(style > 0)
    for j in range(1, n + 1):
        i = np.flatnonzero(runs == j)
        a, b = i[0] - 1, i[-1] + 1
        if a < 0 or b >= len(style) or not paint[a] or not paint[b]:
            continue
        beside = min((paint == paint[a]).sum(), (paint == paint[b]).sum())
        out[i] = len(i) > max(GAP_ROWS, beside)
    return out


def _middle(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """The road's middle (+ = left of the mapped line) between its edges where they are
    nearest: entrances and gravel only widen a road."""
    if not np.isfinite(left).any() or not np.isfinite(right).any():
        return np.zeros(len(left))
    k = np.arange(len(left))
    l_, r_ = (
        percentile_filter(np.interp(k, k[np.isfinite(e)], e[np.isfinite(e)]), 25,
                          min(MID_ROWS, len(k)) | 1, mode="reflect")
        for e in (left, right)
    )  # fmt: skip
    return 0.5 * (l_ - r_)


def _open_road(tracks: list[Track], left: np.ndarray, right: np.ndarray) -> list[Track]:
    """What the paint of a two-lane, two-way road without curbs can be (OTM Book 11): a yellow
    line in the middle, which bleaches to near white, and with it at most one solid white
    line along each edge, however worn; anything else is gravel, tar or polish."""
    width = np.nanmedian(left + right) if np.isfinite(left + right).any() else 0.0
    if not 0.0 < width < 11.5:
        return tracks
    mid = _middle(left, right)
    # (A warm white edge line reads as yellow in places: the only yellow is the middle's.)
    yellow = [_only(t, np.abs(t.offset - mid) < 1.7) for t in tracks if t.colour == "yellow"]
    yellow = [t for t in yellow if t is not None]
    edges = []
    for t in sorted(tracks, key=lambda t: -len(t.rows)):
        if t.colour == "yellow":
            continue
        i = t.rows
        d = float(np.median(t.offset[i] - mid[i]))
        dashed = np.mean(t.style[i][t.style[i] > 0] == 2) > 0.5
        if abs(d) < (1.3 if dashed else 0.8) and t.height >= 0.06:
            if any(np.mean(np.abs(o.offset[i] - t.offset[i]) < 1.5) > 0.3 for o in yellow):
                continue  # (this line is known already)
            h, t = min(t.height, YELLOW_FULL), _only(t, np.abs(t.offset - mid) < 1.2)
            if t is not None:
                yellow.append(dataclasses.replace(t, colour="yellow", height=h))
            continue
        beyond = (left - t.offset) if d > 0 else (right + t.offset)
        beyond = beyond[i][np.isfinite(beyond[i])]
        if len(beyond) and np.median(beyond) < PALE_EDGE_M:
            continue  # the pale, worn margin of the asphalt itself
        t = _only(t, np.sign(d) * (t.offset - mid) > 2.2)
        if t is not None and len(t.rows) * 0.5 >= EDGE_MIN_M:
            wide = float(np.median(np.abs(t.offset - mid)[t.rows])) > LANE_MOST_M
            edges.append(((wide, -t.height), t))
    has = np.zeros(len(left), bool)
    for t in yellow:
        has |= np.isfinite(t.offset)
    out = list(yellow)
    for _, t in sorted(edges, key=lambda e: e[0]):  # a lane's width off; paint before polish
        i = t.rows
        if has[i].mean() < 0.4:
            continue
        side = np.sign(np.nanmedian(t.offset))
        taken = np.zeros(len(left), bool)
        for o in out:
            if o.colour == "white" and np.sign(np.nanmedian(o.offset)) == side:
                taken |= np.isfinite(o.offset)
        if taken[i].mean() > 0.3:
            continue
        out.append(dataclasses.replace(t, style=np.where(t.style > 0, 1, 0).astype(np.int8)))
    return out + _other_edge(yellow, [t for t in out if t.colour == "white"], len(left))


def _other_edge(yellow: list[Track], white: list[Track], n: int) -> list[Track]:
    """Edge lines come in pairs: where a clear one is seen on one side only, the other lies as
    far from the centre line."""
    y = np.full(n, np.nan)
    for t in sorted(yellow, key=lambda t: len(t.rows)):
        y[t.rows] = t.offset[t.rows]
    if not np.isfinite(y).any():
        return []
    seen = {}
    for side in (1, -1):
        seen[side] = np.full(n, np.nan)
        for t in white:
            if side * np.nanmedian(t.offset - y) > 0:
                clear = t.height >= CLEAR_EDGE
                seen[side][t.rows] = t.offset[t.rows] if clear else np.inf
    out = []
    for side in (1, -1):
        o = np.where(np.isnan(seen[side]) & np.isfinite(seen[-side]), 2 * y - seen[-side], np.nan)
        runs, k = label(np.isfinite(o))
        for j in range(1, k + 1):
            on = runs == j
            if on.sum() * 0.5 >= 8.0:
                out.append(Track("white", np.where(on, o, np.nan), on, on.astype(np.int8),
                                 CLEAR_EDGE, 0.1, None))  # fmt: skip
    return out


def _only(t: Track, where: np.ndarray) -> Track | None:
    """The longest stretch of a track on which `where` (N,) holds."""
    ok = np.isfinite(t.offset) & where
    runs, n = label(binary_closing(np.pad(ok, 8), iterations=8)[8:-8] & np.isfinite(t.offset))
    if not n:
        return None
    keep = (runs == 1 + int(np.argmax(np.bincount(runs[runs > 0], minlength=n + 1)[1:]))) & ok
    if keep.sum() < 16:
        return None
    return dataclasses.replace(t, offset=np.where(keep, t.offset, np.nan), paint=t.paint & keep,
                               style=np.where(keep, t.style, 0).astype(np.int8))  # fmt: skip


def _straight(v: np.ndarray) -> np.ndarray:
    """`v` (every 0.5 m along a road) as a line painter's truck draws it: without wiggles
    shorter than some 30 m, the photo's reading being only good to a decimetre or two."""
    n = len(v)
    if n < 9:
        return np.interp(np.arange(n), [0, n - 1], [v[0], v[-1]]) if n > 1 else v
    w = min(n if n % 2 else n - 1, LINE_SMOOTH)
    out = median_filter(v, size=min(w, 15), mode="nearest")
    out = savgol_filter(out, w, 1, mode="interp")
    return savgol_filter(out, w, 1, mode="interp")


def _calm(t: Track) -> None:
    """No few metres of solid line inside a dashed one, or the reverse: a car, a patch."""
    i = t.rows
    st = t.style[i]
    cut = np.flatnonzero(np.diff(st)) + 1
    runs = list(zip([0, *cut], [*cut, len(st)], strict=True))
    for (a0, _), (a, b), (c, _) in zip(runs[:-2], runs[1:-1], runs[2:], strict=True):
        if st[a0] == st[c] > 0 and st[a] > 0 and (b - a) * 0.5 < SHORT_LINE_M:
            st[a:b] = st[a0]
    t.style[i] = st


def _uncrossed(tracks: list[Track], two_way: bool = False) -> list[Track]:
    """Painted lines never cross, and never run into each other but where a lane begins. A
    track through the dashes of two or three lanes does: of two such lines the one that is
    strong and runs along with the others stays, the other keeps its longest part on one side."""
    if len(tracks) < 2:
        return tracks
    n = len(tracks[0].offset)
    slope = np.full((len(tracks), n), np.nan)
    for k, t in enumerate(tracks):
        i = t.rows
        if len(i) > 8:
            w = min(41, len(i) - (len(i) + 1) % 2)
            slope[k, i] = savgol_filter(t.offset[i], w, 1, deriv=1, delta=0.5, mode="interp")
    score = []
    for k, t in enumerate(tracks):
        others = np.delete(slope, k, axis=0)
        i = t.rows
        some = np.isfinite(others[:, i]).any(axis=0)
        odd = 0.0
        if some.any():
            i = i[some]
            odd = float(np.nanmean(np.abs(slope[k, i] - np.nanmedian(others[:, i], axis=0))))
        strong = len(t.rows) ** 0.5 * min(t.height, 0.12)
        solid = (t.style == 1).sum() / max(len(t.rows), 1)
        score.append(strong * (0.4 + solid) / (1.0 + (odd / 0.02) ** 2))
    out: list[Track] = []
    # The yellow one is sure: beside it the pale edge of a median is read as white.
    first = [two_way and t.colour == "yellow" for t in tracks]
    for k in sorted(range(len(tracks)), key=lambda k: (first[k], score[k]), reverse=True):
        t = tracks[k]
        for o in out:
            d = o.offset - t.offset
            both = np.isfinite(d)
            if not both.any():
                continue
            here = np.where(np.isfinite(d), d, 0.0)
            crosses = (here[both] > 0.1).any() and (here[both] < -0.1).any()
            near = np.isfinite(d) & (np.abs(d) < (CLOSE_M if crosses else LANE_GAP_M))
            pair = (np.abs(d) > 0.4) & (o.style == 1) & (t.style == 1)
            near &= crosses | ~pair
            if t.colour != o.colour and not crosses:
                continue
            if not near.any() and not crosses:
                continue
            parts = [~near & ~(here < 0), ~near & ~(here > 0)] if crosses else [~near]
            got = [_only(t, p) for p in parts]
            got = [g for g in got if g is not None and len(g.rows) * 0.5 >= SHORT_LINE_M]
            t = max(got, key=lambda g: len(g.rows), default=None)
            if t is None:
                break
        if t is not None:
            out.append(t)
    for t in out[::-1]:  # the weakest first
        others = [o for o in out if o is not t]
        inside = _inside_lane(t, others)
        if t.colour != "white" or inside.sum() * 0.5 < 0.5 * SHORT_LINE_M:
            continue
        rest = _only(t, ~inside)
        out = others + ([rest] if rest and len(rest.rows) * 0.5 >= SHORT_LINE_M else [])
    return out


def _inside_lane(t: Track, others: list[Track]) -> np.ndarray:
    """(N,) where a line runs down the middle of one lane, between the two lines that bound
    it: a crack, a seam, the wear of cars that change lanes."""
    if len(others) < 2:
        return np.zeros(len(t.offset), bool)
    d = np.array([o.offset - t.offset for o in others])
    up = np.where(d > 0, d, np.inf).min(axis=0)
    down = np.where(d <= 0, -d, np.inf).min(axis=0)
    least = np.minimum(up, down)
    return (least > CLOSE_M) & (up + down > 2.6) & (up + down < ONE_LANE_M)


def _third(t: Track, others: list[Track]) -> bool:
    """A second reading of one of two lines side by side: there are never three."""
    d = [np.abs(o.offset[t.rows] - t.offset[t.rows]) for o in others if o.colour == "white"]
    close = [np.mean(np.isfinite(v) & (v < 0.7)) > 0.5 for v in d]
    beside = [np.mean(np.isfinite(v) & (v < 2.1)) > 0.5 for v in d]
    return any(close) and sum(beside) > 1


def _apart(tracks: list[Track]) -> list[Track]:
    """Without the weaker of two white lines closer than a lane's buffer: only two solid lines
    side by side (a buffered bike lane) are both real. A long faint one (a crack that runs on
    through a turn lane's arrows) gives way where a clear line runs beside it."""
    out: list[Track] = []
    for t in sorted(tracks, key=lambda t: -len(t.rows) * min(t.height, 0.12)):
        if t.colour == "white":
            i = t.rows
            drop = _third(t, out)
            faint: list[Track] = []
            for o in out:
                d = np.abs(o.offset[i] - t.offset[i])
                close = np.isfinite(d) & (d < CLOSE_M)
                if o.colour != "white" or close.sum() < 0.4 * len(i):
                    continue
                pair = close & (d > 0.4) & (o.style[i] == 1) & (t.style[i] == 1)
                if pair.sum() < 0.55 * close.sum() or pair.sum() < 40:
                    if t.height > CLEARER * o.height and len(i) * 0.5 >= 2 * SHORT_LINE_M:
                        faint.append(o)
                    else:
                        drop = True
            if drop:
                continue
            for o in faint:
                away = np.ones(len(o.offset), bool)
                away[i[0] : i[-1] + 1] = False
                rest = _only(o, away)
                out = [u for u in out if u is not o]
                if rest is not None and len(rest.rows) * 0.5 >= SHORT_LINE_M:
                    out.append(rest)
        out.append(t)
    return out


def _no_wear(tracks: list[Track], left: np.ndarray, right: np.ndarray) -> list[Track]:
    """Without the pale stripe between the wheel tracks of a lane: a solid line much fainter
    than the lines on both its sides (or one and the road's edge), with no room for a lane to
    either."""
    out = []
    for t in tracks:
        i, near = t.rows, {1: np.zeros(len(t.rows), bool), -1: np.zeros(len(t.rows), bool)}
        share = WEAR_FAINT_SHARE if t.height < WEAR_HEIGHT else WEAR_SHARE
        for o in tracks:
            if t.colour == "white" and o is not t and t.height < share * o.height:
                d = o.offset[i] - t.offset[i]
                for side, at in near.items():
                    at |= np.isfinite(d) & (side * d > 0.9) & (side * d < WEAR_LANE_M)
        if t.height < WEAR_HEIGHT and (near[1] | near[-1]).any():
            near[1] |= left[i] - t.offset[i] < WEAR_LANE_M
            near[-1] |= t.offset[i] + right[i] < WEAR_LANE_M
        if (near[1] & near[-1]).mean() < 0.5:
            out.append(t)
    return out


def _joined(tracks: list[Track], s: np.ndarray, free: np.ndarray) -> list[Track]:
    """Tracks of one line interrupted by a car or a shadow, made one; the weaker of two that
    follow each other closely dropped."""
    todo = sorted(tracks, key=lambda t: -len(t.rows) * min(t.height, 0.15))
    out: list[Track] = []
    for t in todo:
        i = t.rows
        dup = False
        for o in out:
            both = np.isfinite(o.offset[i])
            if both.mean() > 0.6 and np.median(np.abs(o.offset[i] - t.offset[i])[both]) < 0.3:
                dup = True
                break
        if not dup:
            out.append(t)
    again = True
    while again:
        again = False
        out.sort(key=lambda t: t.rows[0])
        for a in range(len(out)):
            ra = out[a].rows
            best = None
            for b in range(len(out)):
                rb = out[b].rows
                gap = s[rb[0]] - s[ra[-1]]
                if a == b or out[b].colour != out[a].colour or not -2.0 < gap <= BRIDGE_M:
                    continue
                na, nb = ra[-30:], rb[:30]
                ga = np.polyfit(s[na], out[a].offset[na], 1)[0] if len(na) > 5 else 0.0
                gb = np.polyfit(s[nb], out[b].offset[nb], 1)[0] if len(nb) > 5 else 0.0
                d = out[b].offset[rb[0]] - out[a].offset[ra[-1]]
                off = abs(d - 0.5 * (ga + gb) * gap)
                if abs(d) > 0.35 + JOIN_SLOPE * max(gap, 0.0):
                    continue
                if off < 0.35 + 0.01 * max(gap, 0) and (best is None or off < best[0]):
                    best = (off, b)
            if best is not None:
                t, u = out[a], out[best[1]]
                o = np.where(np.isfinite(t.offset), t.offset, u.offset)
                k = np.flatnonzero(np.isfinite(o))
                full = np.arange(k[0], k[-1] + 1)
                o[full] = np.interp(full, k, o[k])
                st = np.maximum(t.style, u.style)
                hole = full[(st[full] == 0) & free[full]]
                st[hole] = t.style[ra[-1]] or 1
                wa, wb = len(ra), len(u.rows)
                m = Track(t.colour, o, t.paint | u.paint, st,
                          (t.height * wa + u.height * wb) / (wa + wb), max(t.width_m, u.width_m),
                          t.dash or u.dash)  # fmt: skip
                out = [v for n, v in enumerate(out) if n not in (a, best[1])] + [m]
                again = True
                break
    return out


def _or_no(v: np.ndarray | None) -> np.ndarray | bool:
    return False if v is None else v


def fit_road(
    read: RoadRead,
    s: np.ndarray,
    half: np.ndarray,
    *,
    curbed: np.ndarray,
    oneway: np.ndarray,
    clear: np.ndarray,
    highway: Sequence[str],
) -> RoadFit:
    """What `read` says about a road with stations `s` (N,) and rule half widths `half`:
    `curbed` / `oneway` per station, `clear` False near junctions (the corners' curves)."""
    n = len(s)
    r = read.s
    at = lambda v: np.interp(r, s, np.asarray(v, float))  # noqa: E731
    curb = at(curbed) > 0.5
    free = at(clear) > 0.99
    one = np.interp(r, s, (np.asarray(oneway) != 0).astype(float)) > 0.5
    mostly_curbed = bool(np.mean(curb) > 0.5)
    # -- edges -------------------------------------------------------------------------------
    e_l, e_r = read.left.copy(), read.right.copy()
    tracks = _good_tracks(read, e_l - CURB_BACK_M * curb, e_r - CURB_BACK_M * curb, mostly_curbed,
                          free, two_way=not one.any())  # fmt: skip
    out_l = read.outside_left if read.outside_left is not None else np.zeros(len(r))
    out_r = read.outside_right if read.outside_right is not None else np.zeros(len(r))
    e_l = e_l - np.where(curb, CURB_BACK_M * (1 - np.clip(out_l, 0, 1)), 0.0)
    e_r = e_r - np.where(curb, CURB_BACK_M * (1 - np.clip(out_r, 0, 1)), 0.0)
    e_l0, e_r0 = e_l.copy(), e_r.copy()
    if not mostly_curbed:
        mid = np.where(one, 0.0, _middle(e_l, e_r))
        e_l, e_r = (_paved_side(read, tracks, e, k, one, mid) for e, k in ((e_l, 1), (e_r, -1)))
    # A one-way carriageway with asphalt beyond its yellow line: the other direction's, divided
    # by paint alone (before an island). With the yellow in its middle instead, the photo is
    # older than the map (the two-way road that was rebuilt): no witness there.
    old = np.zeros(len(r), bool)
    lines = [t for t in tracks if t.colour == "yellow" and one.any() and len(t.rows) >= 60]
    for t in sorted(lines, key=lambda t: -np.nanmedian(t.offset)):  # the leftmost first
        mid = one & np.isfinite(t.offset) & (e_l - t.offset > 2.5) & (e_r + t.offset > 2.5)
        left = mid & (t.offset > 1.2) & (t.style > 0)
        e_l = np.where(left, t.offset + 0.15, e_l)
        if (mid & ~left).sum() > OLD_PHOTO_M / 0.5:
            old |= mid & ~left
    old = _mean(old.astype(float), r, 120.0) > 0.05
    e_l[old], e_r[old] = np.nan, np.nan
    shade = np.zeros(len(r), bool)  # a tree or its shade over the curb: no edge there
    for e, side in ((e_l, 1), (e_r, -1)):
        with np.errstate(invalid="ignore"):
            near = e < _long_yellow(tracks, one, side) + HALF_ROAD_M
        near &= _mean(near.astype(float), r, 4 * EDGE_WINDOW_M) < 0.5
        e[near] = np.nan
        shade |= near
    w = e_l + e_r
    want = 2 * at(half)
    bad = ~free | ~np.isfinite(w) | (w < np.maximum(WIDTH_M[0], np.where(one, 0.6, 0.82) * want))
    bad |= np.abs(e_l - e_r) > 2 * MAX_SHIFT_M
    most = np.where(one, np.clip(want + 2.0, 17.5, 23.0), WIDTH_M[1])  # (six lanes one way)
    most = np.where(one & _painted(tracks, 2), np.maximum(most, 19.5), most)  # (turn lanes)
    bad |= w > np.minimum(most, 2.4 * want + 1.0)
    if read.curb_left is not None and read.curb_right is not None:  # measured, not guessed
        both = read.curb_left & read.curb_right & free & np.isfinite(w)
        bad &= ~(both & (w > 0.8 * WIDTH_M[0]) & (w < np.maximum(most, WIDTH_M[1])))
    if read.lawn_left is not None and read.lawn_right is not None and not one.any():
        # Photo and scan have the same edges on both sides: a street that is so narrow.
        both = (read.lawn_left | _or_no(read.curb_left)) & (read.lawn_right | _or_no(
            read.curb_right)) & free & np.isfinite(w)  # fmt: skip
        both = _mean(both.astype(float), r, 3 * EDGE_WINDOW_M) > NARROW_SHARE
        bad &= ~(both & free & (w > WIDTH_M[0]) & (w < want))
    # One edge only (the other hidden, or beyond the strip): the width goes on, it leads.
    lone = free & ~old & (np.isfinite(e_l) != np.isfinite(e_r))
    a_l, a_r = np.where(lone, e_l, np.nan), np.where(lone, e_r, np.nan)
    e_l[bad], e_r[bad] = np.nan, np.nan
    share = _mean((~bad | shade & free).astype(float), r, 3 * EDGE_WINDOW_M) / np.maximum(
        _mean(free.astype(float), r, 3 * EDGE_WINDOW_M), 0.15)  # fmt: skip
    m_l, m_r = (_roll(e, r, EDGE_WINDOW_M, 0.3) for e in (e_l, e_r))
    gone = share < EDGE_SHARE
    m_l[gone], m_r[gone] = np.nan, np.nan
    held = _fill(m_l + m_r, r, HOLD_M)
    a_l, a_r = (_roll(e, r, EDGE_WINDOW_M, 0.3) for e in (a_l, a_r))
    for m, o, a in ((m_l, m_r, a_l), (m_r, m_l, a_r)):
        k = np.isnan(m) & np.isnan(o) & np.isfinite(a) & (np.abs(2 * a - held) < 2 * MAX_SHIFT_M)
        m[k], o[k] = a[k], held[k] - a[k]
    m_l, m_r = _fill(m_l, r, HOLD_M), _fill(m_r, r, HOLD_M)
    m_l, m_r = _hold(m_l, old), _hold(m_r, old)
    k = np.isfinite(m_l) & np.isfinite(m_r)
    if k.any():  # a wide entrance is no lane: only what lasts longer than its mouth
        size = int(MOUTH_M / 0.5) | 1
        for m in (m_l, m_r):
            m[k] = np.minimum(m[k], grey_opening(m[k], size=min(size, k.sum()), mode="nearest"))
    told = []
    for m, e, side in ((m_l, e_l, 1), (m_r, e_r, -1)):  # an edge not seen lies past its lane
        least = _lane_beside(tracks, one, side)
        k = np.isnan(e) & (least > m)
        m[k] = least[k]
        told.append(k)
    known = np.isfinite(m_l) & np.isfinite(m_r)
    h0 = at(half)
    # Between two views of the edges the street goes on as it was, and small short swings are
    # the reading's.
    spine, sure = _spine(tracks, one, r)
    steadied = []
    for m, side, curbs in ((m_l, 1, read.curb_left), (m_r, -1, read.curb_right)):
        m = m - side * spine
        m = steady_edge(np.where(known, m - h0, np.nan), h0, r, one, EDGE_DIP_M)
        # Beside a clear centre line an edge that only the photo shows (under trees, along a
        # shoulder) does not go in and out by metres.
        curbs = np.zeros(len(r)) if curbs is None else curbs.astype(float)
        soft = sure & (_mean(curbs, r, SOFT_ALONG_M) < SOFT_CURBS)
        if soft.any():
            calm = steady(m, r, swell=SOFT_SWING_M, dip=SOFT_SWING_M, short=SOFT_SHORT_M)
            m = np.where(soft, calm, m)
        steadied.append(m + side * spine)
    m_l, m_r = steadied
    f_l, f_r = m_l, m_r
    f_l, f_r = _mean(f_l, r, FADE_M), _mean(f_r, r, FADE_M)
    f_l, f_r = _mean(f_l, r, 12.0), _mean(f_r, r, 12.0)
    # Two ways, but the yellow line runs along the "road's" edge: that is half of the road and
    # the verge beside it (the map lies further off than the photo may move it).
    aside = np.full(len(r), np.inf)
    for t in tracks:
        if t.colour == "yellow":
            aside = np.fmin(aside, np.abs(t.offset - (f_l - f_r) / 2))
    aside = np.isfinite(aside) & ~one & (aside > (f_l + f_r) / 2 - HALF_ROAD_M)
    aside = _mean((aside & known).astype(float), r, 2 * EDGE_WINDOW_M) > 0.5
    if (known & aside).any():
        known &= ~aside
        f_l, f_r = (_mean(_mean(np.where(known, m, h0), r, FADE_M), r, 12.0)
                    for m in (m_l, m_r))  # fmt: skip
    if one.any():
        # A divided road always has its lines: a long stretch without them is a building site.
        seen = _seen_lines(tracks) & known
        window = TRUST_WINDOW_M if r[-1] - r[0] > 2.5 * TRUST_WINDOW_M else 1e6
        far = _mean((seen & free).astype(float), r, window)
        far = far / np.maximum(_mean(free.astype(float), r, window), 1e-6)
        site = one & ((far < TRUST_SHARE) | _cluttered(tracks, r)
                      | _unbuilt(read))  # fmt: skip
        if (known & site).any():  # nor for its width: the rule's
            known &= ~site
            f_l, f_r = (_mean(_mean(np.where(known, m, h0), r, FADE_M), r, 12.0)
                        for m in (m_l, m_r))  # fmt: skip
        old |= site
    as_read = (f_l - f_r) / 2
    if read.curb_left is not None and read.curb_right is not None:
        # All these doubts and this smoothing are for the photo: the scan knows better.
        known |= _between_curbs(read)
        f_l, f_r = (m + _to_curb(m, seen & known, edge, r) for m, seen, edge in (
            (f_l, read.curb_left, e_l0), (f_r, read.curb_right, e_r0)))  # fmt: skip
    pick = lambda v: np.interp(s, r, v)  # noqa: E731
    new_half, shift = pick((f_l + f_r) / 2), pick((f_l - f_r) / 2)
    fit = RoadFit(new_half, shift, pick(known.astype(float)) > 0.5, np.zeros(n, bool))
    fit.beside = read.beside
    row = np.clip(np.searchsorted(r, s), 0, len(r) - 1)
    for name, m, seen, edge in (("edge_left", f_l, read.curb_left, e_l0),
                                ("edge_right", f_r, read.curb_right, e_r0)):  # fmt: skip
        e = np.where(known & free, m, np.nan)
        if seen is not None:  # one curb is enough, but not a corner's curve
            with np.errstate(invalid="ignore"):
                near = seen & ~known & (np.abs(edge - m) < CURB_ALONG_M)
            e = np.where(near, edge, e)
        setattr(fit, name, e[row])
    if read.bare_left is not None:
        fit.bare_left, fit.bare_right = read.bare_left[row], read.bare_right[row]
        fit.lined_left, fit.lined_right = read.lined_left[row], read.lined_right[row]
    # -- lines -------------------------------------------------------------------------------
    if not one.all():
        _to_junction(tracks, r, free, one)
    yellow = np.zeros(len(r), bool)
    white = np.zeros(len(r), bool)
    for t in tracks:
        k = np.isfinite(t.offset) & (t.style > 0)
        if t.colour == "yellow":
            yellow |= k
        else:
            white |= k
    ok = read.seen & free & ~old
    base = _mean(ok.astype(float), r, USE_WINDOW_M)
    y = _mean((yellow & ok).astype(float), r, USE_WINDOW_M) / np.maximum(base, 1e-6)
    v = _mean(((yellow | white) & ok).astype(float), r, USE_WINDOW_M) / np.maximum(base, 1e-6)
    clearly = (base > 0.3) & known
    use = clearly & np.where(one, v > USE_SHARE, y > USE_SHARE)
    if use.any():  # the lines of a turn bay at its end, where the worn yellow is lost
        d = np.abs(r - r[use][np.clip(np.searchsorted(r[use], r), 0, use.sum() - 1)])
        d = np.minimum(d, np.abs(r - r[use][np.maximum(np.searchsorted(r[use], r) - 1, 0)]))
        use |= known & (v > USE_SHARE) & (d < 45.0)
    # A road without any paint: only where a long clear stretch shows none.
    wide = _mean(ok.astype(float), r, 2 * USE_WINDOW_M)
    v2 = _mean(((yellow | white) & ok).astype(float), r, 2 * USE_WINDOW_M) / np.maximum(wide, 1e-6)
    use |= clearly & (wide > 0.6) & (v2 < NONE_SHARE) & ~one & ~curb
    _along_road(tracks, free, np.where(known, (m_l - m_r) / 2, np.nan), (f_l - f_r) / 2,
                as_read, sure)  # fmt: skip
    _mid_block(tracks, free)
    use = _go_on(tracks, use, known & ~old, (f_l - f_r) / 2)
    _reach_junction(tracks, free, f_l, f_r, known & use)
    for t in tracks:
        t.offset[t.rows] = _straight(t.offset[t.rows])
    fit.use = pick(use.astype(float)) > 0.5
    if mostly_curbed:
        _no_curbs(tracks, r, (f_l + f_r) / 2, (f_l - f_r) / 2,
                  (read.left, read.right), told)  # fmt: skip
        tracks = _one_centre(tracks, f_l, f_r, one)
    fit.lines = [p for t in tracks for p in _paint(t, r, s, fit, one, mostly_curbed)]
    fit.lines = _no_arrows(_beside_yellow(fit.lines), fit, pick(one.astype(float)) > 0.5)
    fit.lines = _no_passing(_no_stubs(fit.lines, s), fit, s)
    fit.lines = _beside_green(fit.lines, _green(read, s, fit))
    _travelled(fit, tracks, r, s, oneway)
    fit.lines += _middle_lane(fit.lines, s, fit, pick(one.astype(float)) > 0.5)
    return fit


def _between_curbs(read: RoadRead) -> np.ndarray:
    """(N,) where the laser scan has curbs on both sides, or had them a moment ago, for long
    enough to be a street's."""
    near = int(CURB_HOLD_M / 0.5) | 1
    both = np.ones(len(read.s), bool)
    for seen in (read.curb_left, read.curb_right):
        both &= _mean(seen.astype(float), read.s, 2 * CURB_HOLD_M) > CURB_SHARE
    run = np.ones(min(near, len(both)), bool)
    return binary_opening(both, run) if len(both) >= near // 2 else both


def _to_curb(m: np.ndarray, seen: np.ndarray, edge: np.ndarray, r: np.ndarray) -> np.ndarray:
    """(N,) what the smoothed edge `m` lacks to the curbs the laser scan has (`edge` where
    `seen`). A wide entrance or a corner's curve is no part of the street's width."""
    with np.errstate(invalid="ignore"):
        k = np.flatnonzero(seen & (np.abs(edge - m) < CURB_FAR_M))
    if len(k) * 0.5 < SMALL_SEEN_M:
        return np.zeros(len(m))
    was, m = m, m.copy()
    for a, b in zip(k[:-1], k[1:], strict=True):  # from the one curb straight to the next
        if 10.0 < (b - a) * 0.5 <= UNSEEN_MOST_M:
            m[a : b + 1] = np.linspace(m[a], m[b], b - a + 1)
    d = median_filter((edge - m)[k], 9, mode="nearest")
    row = np.arange(len(m))
    full = np.interp(row, k, d)
    size = min(int(BAY_M / 0.5) | 1, len(m))
    plain = grey_opening(full, size=size, mode="nearest")
    apart, n = label(full - plain > 0.15)  # (the round top of a wide bend is no entrance)
    if n:
        high = np.concatenate([[0.0], maximum(full - plain, apart, np.arange(1, n + 1))])
        full = np.where(high[apart] > ENTRANCE_M, plain, full)
    full = grey_closing(full, size=min(int(BUMP_M / 0.5) | 1, len(m)), mode="nearest")
    # Far from any curb that was seen the photo decides again.
    j = np.clip(np.searchsorted(k, row), 0, len(k) - 1)
    far = np.minimum(np.abs(k[j] - row), np.abs(row - k[np.maximum(j - 1, 0)])) * 0.5
    full *= np.clip((2.0 * CURB_HOLD_M - far) / CURB_HOLD_M, 0.0, 1.0)
    return gaussian_filter1d(full + m - was, CURB_SMOOTH_M / 0.5, mode="nearest")


def _spine(tracks: list[Track], one: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(how the long yellow line of a two-way road swings (N,), in which rows it is there).
    The map's line bends where the road does not; the yellow one goes with the road."""
    middle = 0.5 * (_long_yellow(tracks, one, 1) - _long_yellow(tracks, one, -1))
    there = np.isfinite(middle)
    if not there.any():
        return np.zeros(len(r)), there
    middle = np.interp(r, r[there], middle[there] - np.median(middle[there]))
    return _mean(middle, r, SPINE_SMOOTH_M), np.isfinite(
        _fill(np.where(there, middle, np.nan), r, LINE_HOLD_M))  # fmt: skip


def _lane_beside(tracks: list[Track], one: np.ndarray, side: int) -> np.ndarray:
    """(N,) how far a two-way road's asphalt reaches at least on one `side` (1 left, -1 right):
    outside its long yellow line there is a lane, as wide as its clear white line says; that
    line goes on beside a turn lane."""
    out = _long_yellow(tracks, one, side)
    lane = out + LANE_MIN_M + 0.4
    for t in tracks:
        if t.colour == "white" and t.height >= 0.1:
            d = side * t.offset - out
            with np.errstate(invalid="ignore"):
                beside = (d > LANE_MIN_M) & (d < ONE_LANE_M)
            beside |= _goes_on(d)
            lane = np.where(beside, np.fmax(lane, out + d + 0.4), lane)
    return lane


def _goes_on(d: np.ndarray) -> np.ndarray:
    """(N,) where a white line, `d` from the yellow one, is a lane's outer line beside a turn
    lane too: elsewhere it is one lane away, for long."""
    with np.errstate(invalid="ignore"):
        one = (d > LANE_MIN_M) & (d < ONE_LANE_M)
        return (d >= ONE_LANE_M) & (d < 2 * LANE_MOST_M) & (one.sum() * 0.5 >= SURE_LANE_M)


def _long_yellow(tracks: list[Track], one: np.ndarray, side: int) -> np.ndarray:
    """(N,) the outermost long yellow line of a two-way road on one `side`."""
    out = np.full(len(one), np.nan)
    for t in tracks:
        if t.colour == "yellow" and len(t.rows) * 0.5 >= SURE_YELLOW_M:
            out = np.fmax(out, np.where(one, np.nan, side * t.offset))
    return out


def _gaps(there: np.ndarray, most_m: float) -> list[tuple[int, int]]:
    """The stretches [a, b) of rows without `there`, up to `most_m` long, that begin or end
    where it is there."""
    d = np.diff(np.concatenate([[1], there.astype(np.int8), [1]]))
    out = zip(np.flatnonzero(d == -1), np.flatnonzero(d == 1), strict=True)
    return [(a, b) for a, b in out
            if (b - a) * 0.5 <= most_m and (a > 0 or b < len(there))]  # fmt: skip


def _hold(m: np.ndarray, old: np.ndarray) -> np.ndarray:
    """An edge hidden up to the junction (trees, a queue at the signal) goes on as it was: no
    street narrows just before its lights."""
    m, there = m.copy(), np.isfinite(m)
    for a, b in _gaps(there, HOLD_LINES_M):
        if not old[a:b].any():
            m[a:b] = np.interp(np.arange(a, b), np.flatnonzero(there), m[there])
    return m


def _along_road(
    tracks: list[Track], free: np.ndarray, read_mid: np.ndarray, mid: np.ndarray,
    as_read: np.ndarray, sure: np.ndarray,
) -> None:
    """The lines where the photo's other marks or the road itself mislead. `read_mid`: the
    road's middle where its edges were read, else NaN; `mid`: the middle of the road built;
    `as_read`: that before its edges went to the curbs of the scan; `sure`: where the edges were
    steadied along the yellow line.

    - The built road goes over to the mapped one where the photo's ends: its lines with it. (Not
      where the scan corrects an edge: the paint lies where it was seen.)
    - Where a road bends away from the mapped one beyond its last edges, all its lines drift
      together: they stay along the held edges.
    - Across a junction and at its mouth, crosswalk bars and turning traffic's wear pull a line
      aside: there it runs as before and behind it."""
    seen = np.flatnonzero(np.isfinite(read_mid))
    if len(seen):
        full = np.arange(len(mid))
        real = np.interp(full, seen, _mean(read_mid[seen], seen * 0.5, 12.0))
        for t in tracks:
            t.offset += as_read - real
        gaps = [(np.arange(seen[-1] + 1, len(mid)), seen[-1]), (np.arange(seen[0])[::-1], seen[0])]
        for k, e in gaps:
            there = [t for t in tracks if np.isfinite(t.offset[e])]
            if not len(k) or len(there) < 2:
                continue
            v = np.array([t.offset[k] - mid[k] - t.offset[e] + mid[e] for t in there])
            m = int((np.isfinite(v).sum(axis=0) >= 2).cumprod().sum())
            if not m:
                continue
            v = v[:, :m]
            few = np.isfinite(v).sum(axis=0) < 3
            least = v[np.nanargmin(np.abs(v), axis=0), np.arange(m)]
            drift = np.where(few, least, np.nanmedian(v, axis=0))
            drift = _mean(np.concatenate([drift, np.full(len(k) - m, drift[-1])]), k * 0.5
                          if len(k) < 2 or k[1] > k[0] else -k * 0.5, 6.0)  # fmt: skip
            for t in tracks:
                t.offset[k] -= drift
    along = _mean(sure.astype(float), np.arange(len(mid)) * 0.5, 12.0)
    drift = (1.0 - along) * _together(tracks, mid)
    for t in tracks:
        t.offset -= drift
    for t in tracks:
        i = t.rows
        good = i[free[i]]
        if len(good) < 12 or len(good) == len(i):
            continue
        v = t.offset - mid
        at = median_filter(v[good], 9, mode="nearest")
        bad = i[~free[i]]
        inside = bad[(bad > good[0]) & (bad < good[-1])]
        t.offset[inside] = np.interp(inside, good, at) + mid[inside]
        for k, near in ((bad[bad > good[-1]], good[-60:]), (bad[bad < good[0]], good[:60])):
            if not len(k) or len(near) < 30:
                continue
            g, c = np.polyfit(near * 0.5, v[near], 1)
            if abs(g) < 0.02:  # (else a lane that begins or ends here)
                way = c + g * k * 0.5
                t.offset[k] = np.clip(v[k], way - 0.15, way + 0.15) + mid[k]


def _together(tracks: list[Track], mid: np.ndarray) -> np.ndarray:
    """(N,) how far all lines swing to one side of the built road and back within some 100 m:
    there the road itself does, and what was built (`mid`) is smoother."""
    n = len(mid)
    if len(tracks) < 2 or n < 40:
        return np.zeros(n)
    v = np.array([np.diff(t.offset - mid, append=np.nan) for t in tracks])
    live = np.isfinite(v).sum(axis=0)
    slope = np.zeros(n)
    two, more = live == 2, live > 2
    if two.any():
        lo, hi = np.nanmin(v[:, two], axis=0), np.nanmax(v[:, two], axis=0)
        slope[two] = np.maximum(lo, 0.0) + np.minimum(hi, 0.0)
    if more.any():
        slope[more] = np.nanmedian(v[:, more], axis=0)
    d = np.concatenate([[0.0], np.cumsum(slope)[:-1]])
    return d - gaussian_filter1d(d, min(SWING_M / 0.5, n / 4), mode="nearest")


def _mid_block(tracks: list[Track], free: np.ndarray) -> None:
    """A dashed line is solid only on the way to a junction; elsewhere worn paint and cracks
    fill its gaps."""
    at = np.flatnonzero(~free)
    if not len(at):
        return
    k = np.arange(len(free))
    j = np.searchsorted(at, k)
    d = np.minimum(np.abs(at[np.clip(j, 0, len(at) - 1)] - k), np.abs(at[np.maximum(j - 1, 0)] - k))
    for t in tracks:
        i = t.rows
        if t.colour == "white" and t.dash and (t.style[i] == 2).mean() > 0.3:
            t.style[i[(d[i] * 0.5 > STORAGE_M) & (t.style[i] == 1)]] = 2


def _reach_junction(
    tracks: list[Track], free: np.ndarray, left: np.ndarray, right: np.ndarray, known: np.ndarray
) -> None:
    """A lane line lost in a shadow or under cars just before or behind a junction reaches it,
    if there is a lane's room on both its sides all the way."""
    n = len(free)
    for t in tracks:
        if t.colour != "white":
            continue
        i = t.rows
        for e, step, last in ((i[-1], 1, i[-30:]), (i[0], -1, i[:30])):
            k = np.arange(e + step, e + step * int(TO_JUNCTION_M / 0.5), step)
            k = k[(k >= 0) & (k < n)]
            stop = np.flatnonzero(~free[k])
            if not free[e] or not len(stop) or len(last) < 12:
                continue
            k = k[: stop[0] + 1]
            v = float(np.median(t.offset[last] - 0.5 * (left - right)[last]))
            way = v + 0.5 * (left - right)[k]
            room = np.minimum(left[k] - way, right[k] + way)
            for o in tracks:
                if o is not t:
                    d = np.abs(o.offset[k] - way)
                    room = np.minimum(room, np.where(np.isfinite(d), d, np.inf))
            if not known[k].all() or (room < LANE_MIN_M + 0.2).any():
                continue
            t.offset[k] = way
            t.style[k] = int(np.bincount(t.style[last]).argmax())


def _go_on(tracks: list[Track], use: np.ndarray, known: np.ndarray, mid: np.ndarray) -> np.ndarray:
    """`use`, with the stretches up to the junction (or to where the lines are seen again) on
    which cars or shadows hide them: the lines go on along the road there. Changing to the
    rules' lanes for the last metres would shift every line sideways."""
    use = use.copy()
    n = len(use)
    for a, b in _gaps(use, HOLD_LINES_M):
        if known[a:b].mean() < 0.6:
            continue
        ends = []
        for e, k in ((a, np.arange(max(a - 40, 0), a)), (b, np.arange(b, min(b + 40, n)))):
            at = []
            for t in tracks:
                on = k[np.isfinite(t.offset[k]) & (t.style[k] > 0)]
                if len(on) >= 14 and abs(on - e).min() < 14:
                    at.append((t, float(np.median((t.offset - mid)[on])),
                               int(np.bincount(t.style[on]).argmax())))  # fmt: skip
            ends.append(at)
        before, after = ends
        if not before and not after:
            continue
        new: list[tuple[Track, np.ndarray, np.ndarray, int]] = []
        used: set[int] = set()
        for t, v, st in before or after:
            i = t.rows
            mate = [x for x in after if before and x[0].colour == t.colour
                    and abs(x[1] - v) < MATCH_M and id(x[0]) not in used]  # fmt: skip
            if mate:
                x = min(mate, key=lambda x: (x[0] is not t, abs(x[1] - v)))
                used.add(id(x[0]))
                k = np.arange(i[-1] + 1, x[0].rows[0]) if x[0] is not t else i[:0]
                w = np.interp(k, [i[-1], x[0].rows[0]], [v, x[1]]) if len(k) else np.zeros(0)
            elif before and after:
                continue
            else:  # up to the end of the gap
                k = np.arange(i[-1] + 1, b) if before else np.arange(a, i[0])
                w = np.full(len(k), v)
            new.append((t, k, w, st))
        if not new:
            continue
        held = {id(t) for t, *_ in new} | used
        for t in tracks:  # what the photo does show here, unless it is one of these lines
            if id(t) in held:
                continue
            for h, k, w, _ in new:
                line = np.where(np.isfinite(h.offset), h.offset - mid, np.nan)
                line[k] = w
                d = np.abs(t.offset - mid - line)
                close = np.isfinite(d) & (d < lanes_mod.BIKE_LANE_M)
                close[:a], close[b:] = False, False
                if close.any():
                    t.offset[a:b], t.style[a:b], t.paint[a:b] = np.nan, 0, False
        for t, k, w, st in new:
            t.offset[k] = w + mid[k]
            t.style[k] = st
            if t.dash is None and st == 2:
                t.dash = (3.0, 6.0, 0.0)
        use[a:b] = True
    tracks[:] = [t for t in tracks if len(t.rows)]
    d = np.diff(np.concatenate([[0], use.astype(np.int8), [0]]))
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        if (b - a) * 0.5 < LEAST_USE_M and a > 0 and b < n:
            use[a:b] = False  # an island of other lanes in the rules' ones
    return use


def _no_stubs(lines: list[PaintLine], s: np.ndarray) -> list[PaintLine]:
    """Without the pieces of line shorter than `SHORT_LINE_M` that continue no other one."""
    out = []
    for p in lines:
        keep = p.keep.copy()
        i = np.flatnonzero(keep)
        for g in np.split(i, np.flatnonzero(s[i[1:]] - s[i[:-1] + 1] > SHORT_LINE_M + 1.0) + 1):
            if not len(g) or s[g[-1] + 1] - s[g[0]] >= SHORT_LINE_M:
                continue
            a, b = np.searchsorted(s, [s[g[0]] - 10.0, s[g[-1] + 1] + 10.0])
            c = slice(a, min(b, len(keep)))
            joins = any(q is not p and q.colour == p.colour
                        and (q.keep[c] & (np.abs(q.offset - p.offset[g[0]])[:-1][c] < 0.4)).any()
                        for q in lines)  # fmt: skip
            if not joins:
                keep[g] = False
        out.append(PaintLine(p.colour, p.offset, p.width, keep, p.role))
    return [p for p in out if p.keep.any()]


def _seen_lines(tracks: list[Track]) -> np.ndarray:
    """(N,) a line that looks like one: solid, or dashed in a regular pattern."""
    out = np.zeros(1, bool)
    for t in tracks:
        out = out | (np.isfinite(t.offset) & ((t.style == 1) | ((t.style == 2) & bool(t.dash))))
    return out


def _unbuilt(read: RoadRead) -> np.ndarray:
    """(N,) gravel, dust and tyre tracks where the map has a divided road by now."""
    if read.rough is None or not len(read.rough):
        return np.zeros(len(read.s), bool)
    size = min(int(SITE_WINDOW_M / 0.5), len(read.rough)) | 1
    rough = median_filter(read.rough, size, mode="reflect")
    # Finely graded gravel is nearly as smooth: it belongs to the site it joins, unless there
    # are curbs on both sides already.
    near = rough > SITE_NEXT
    if read.outside_left is not None and read.outside_right is not None:
        curbs = np.nan_to_num(np.minimum(read.outside_left, read.outside_right))
        near &= _mean(curbs, read.s, 100.0) < 0.5
    near |= rough > SITE_ROUGH
    joined, n = label(near)
    out = near & np.isin(joined, np.unique(joined[rough > SITE_ROUGH]))
    paint = np.broadcast_to(_painted(read.tracks), near.shape)  # one value without any line
    lanes = np.broadcast_to(_painted(read.tracks, 2), near.shape)
    for j in range(1, n + 1):
        i = np.flatnonzero(joined == j)
        # Lines under a queue, on cracked concrete, in the shadows of trees: no site.
        if paint[i].mean() > 0.4 and (len(i) * 0.5 < SITE_LEAST_M or rough[i].max() < SITE_SURE):
            out[i] = False
        # Two such lines side by side are lanes full of queued cars; gravel is rough throughout.
        if lanes[i].mean() > 0.6 and np.median(rough[i]) < SITE_GRAVEL:
            out[i] = False
    return out


def _long_runs(mask: np.ndarray, s: np.ndarray, least_m: float) -> np.ndarray:
    """The True runs of `mask` at least `least_m` long: a whole road was built after the photo.
    A few car lengths before a signal are a queue, or patched asphalt."""
    joined, n = label(mask)
    out = np.zeros(len(mask), bool)
    for j in range(1, n + 1):
        i = np.flatnonzero(joined == j)
        out[i] = abs(float(s[i[-1]] - s[i[0]])) >= least_m
    return out


def _painted(tracks: list[Track], least: int = 1) -> np.ndarray:
    """(N,) beside `least` long, clear lane lines: a road in use, however rough it looks (cracked
    concrete, a queue at a signal, the shadows of trees)."""
    out = np.zeros(len(tracks[0].offset) if tracks else 1, int)
    for t in tracks:
        i = t.rows
        regular = (t.style[i] == 1) | ((t.style[i] == 2) & bool(t.dash))
        if len(i) * 0.5 >= PAINTED_M and t.height >= PAINTED_HEIGHT and regular.mean() > 0.6:
            out[i[0] : i[-1] + 1] += 1
    return out >= least


def _cluttered(tracks: list[Track], r: np.ndarray) -> np.ndarray:
    """(N,) more scraps than lines around here: a building site, not paint."""
    scraps, lines = np.zeros(len(r)), np.zeros(len(r))
    for t in tracks:
        k = np.isfinite(t.offset)
        odd = k & (t.style == 2) & (t.dash is None)
        scraps += odd
        lines += k & ~odd
    a, b = _mean(scraps, r, 150.0), _mean(lines, r, 150.0)
    return (a > 0.5) & (a > 0.4 * (a + b))


def _to_junction(tracks: list[Track], r: np.ndarray, free: np.ndarray, one: np.ndarray) -> None:
    """A two-way road's centre line runs up to the junction, also where the last metres of its
    yellow are worn pale."""
    have = np.zeros(len(r), bool)
    for t in tracks:
        if t.colour == "yellow":
            have |= np.isfinite(t.offset)
    for t in tracks:
        if t.colour != "yellow":
            continue
        i = t.rows
        for end, step in ((i[-1], 1), (i[0], -1)):
            k = np.arange(end + step, end + step * int(TO_JUNCTION_M / 0.5), step)
            k = k[(k >= 0) & (k < len(r))]
            stop = np.flatnonzero(~free[k])
            if not free[end] or not len(stop) or have[k[: stop[0] + 1]].any() or one[end]:
                continue
            k = k[: stop[0] + int(NODE_CLEAR_M / 0.5)]
            k = k[~have[k]]
            t.offset[k] = np.median(t.offset[i][-6:] if step > 0 else t.offset[i][:6])
            t.style[k] = 1
            have[k] = True


def _beside(read: RoadRead, s: np.ndarray, fit: RoadFit, oneway) -> tuple | None:
    """Where a two-way road lies farther beside the map's line than the photo may move it
    (`fit` shows no edges there), but its yellow line is seen: (how far each station has to
    move, + left, before the photo is read again; the stations it is about). None: nowhere."""
    r = read.s
    y = np.full(len(r), np.nan)  # the yellow line nearest the map's
    for t in read.tracks:
        if t.colour == "yellow" and t.height >= YELLOW_HEIGHT and len(t.rows) * 0.5 >= 20.0:
            o = np.where(t.style > 0, t.offset, np.nan)
            y = np.where(np.abs(o) < np.nan_to_num(np.abs(y), nan=np.inf), o, y)
    # (edges only held on to from farther along the road are no evidence here)
    edges = (np.isfinite(read.left) & np.isfinite(read.right)).astype(float)
    known = (np.interp(r, s, fit.measured.astype(float)) > 0.5) & (_mean(edges, r, 30.0) > 0.3)
    two = np.interp(r, s, (np.asarray(oneway) != 0).astype(float)) < 0.5
    here = np.zeros(len(r), bool)
    runs, n = label(~known & two)
    for j in range(1, n + 1):
        i = np.flatnonzero(runs == j)
        o = y[i][np.abs(np.nan_to_num(y[i])) > BESIDE_M]
        if len(o) * 0.5 >= BESIDE_LEAST_M and abs(np.sign(o).mean()) > 0.9:
            here[i] = True  # (one line, not one of either side)
    if not here.any():
        return None
    at = np.where(known, np.interp(r, s, fit.shift), np.nan)
    k = here & (np.abs(np.nan_to_num(y)) > BESIDE_M)
    at[k] = y[k]
    k = np.flatnonzero(np.isfinite(at))
    at = _mean(median_filter(np.interp(r, r[k], at[k]), 41, mode="nearest"), r, 20.0)
    d = r[here]
    j = np.clip(np.searchsorted(d, r), 0, len(d) - 1)
    d = np.minimum(np.abs(r - d[j]), np.abs(r - d[np.maximum(j - 1, 0)]))
    u = np.clip(1.5 - d / BESIDE_FADE_M, 0.0, 1.0)
    move = np.interp(s, r, at * u * u * (3 - 2 * u))
    return move, np.interp(s, r, here.astype(float)) > 0.5


def _paved_side(
    read: RoadRead, tracks: list[Track], e: np.ndarray, sign: int, one, mid: np.ndarray
) -> np.ndarray:
    """An uncurbed road's asphalt edge: its white edge line and a hand's width more, unless
    the ground beyond that line is asphalt as well (a paved shoulder)."""
    out = e.copy()
    line = np.full(len(e), np.nan)
    for t in tracks:
        colours = ("white", "yellow") if one.any() and sign > 0 else ("white",)
        if t.colour not in colours:
            continue
        o = sign * t.offset
        solid = np.isfinite(o) & (t.style == 1) & (o - sign * mid > 2.3)
        line = np.where(solid & ~(line >= o), o, line)
    if np.isfinite(line).any():  # (it goes on where a tree or a car hides it)
        line = _fill(line, read.s, LINE_HOLD_M)
    k = np.isfinite(line) & np.isfinite(out)
    room = out - line
    gravel = read.gravel_left if sign > 0 else read.gravel_right
    paved = np.zeros(len(e), bool) if gravel is None else gravel < 0.5
    want = line + np.where(paved, np.clip(room, 0.3, 1.2), 0.35)
    out[k] = want[k]
    return out


def _paint(t: Track, r, s, fit: RoadFit, one, curbed: bool) -> list[PaintLine]:
    """The painted lines of a track at the stations `s`."""
    ok = np.isfinite(t.offset)
    a, b = r[ok][0], r[ok][-1]
    here = (s >= a - 0.5) & (s <= b + 0.5)
    if here.sum() < 3:
        return []
    off = np.interp(s, r[ok], t.offset[ok]) - fit.shift
    j = np.clip(np.searchsorted(r, 0.5 * (s[:-1] + s[1:])), 0, len(r) - 1)
    st = t.style[j]
    mid = 0.5 * (s[:-1] + s[1:])
    seg = here[:-1] & here[1:]
    line, gap, phase = t.dash or (3.0, 6.0, 0.0)
    if line < 2.0 or gap < 2.0:  # short dashes (a bike lane's mixing zone): 1 m / 1 m
        line, gap = max(line, 1.0), max(gap, 1.0)
    dashes = ((mid - phase) % (line + gap)) < line
    solid = st == 1
    keep = seg & (solid | ((st == 2) & dashes))
    m = 0.5 * (np.abs(off[:-1]) + np.abs(off[1:]))
    # (the yellow between two carriageways; a country road's edge line: `_on_road`)
    inset = (0.3 if curbed else -0.35) if t.colour == "white" else -0.1
    keep &= m < 0.5 * (fit.half[:-1] + fit.half[1:]) - inset
    if not keep.any():
        return []
    if t.colour == "yellow":  # (one way: only ever along the left edge)
        ow = np.interp(s, r, one.astype(float)) > 0.5
        keep &= ~(ow & (off < fit.half - 1.2))[:-1]
        g = 0.12
        if t.height >= DOUBLE_HEIGHT and not one.mean() > 0.5:
            two, single = keep & solid, keep & ~solid
            out = [PaintLine("yellow", off + g, 0.12, two, "centre"),
                   PaintLine("yellow", off - g, 0.12, two, "centre"),
                   PaintLine("yellow", off, 0.12, single, "centre")]  # fmt: skip
            return [p for p in out if p.keep.any()]
        return [PaintLine("yellow", off, 0.12, keep, "centre")]
    width = LANE_LINE_WIDTH_M if curbed or not solid.any() else EDGE_WIDTH_M
    return [PaintLine("white", off, width, keep, "lane")]


def _green(read: RoadRead, s: np.ndarray, fit: RoadFit) -> list[PaintLine]:
    """The green stretches of the bike lanes (at signals), as wide lines."""
    if read.green is None or not read.green.any():
        return []
    r, off = read.s, read_offsets()
    m = 0.5 * (s[:-1] + s[1:])
    lat = off[None, :] - np.interp(r, s, fit.shift)[:, None]
    inside = read.green & (np.abs(lat) < np.interp(r, s, fit.half)[:, None] - 0.1)
    out = []
    for side in (1, -1):
        g = inside & (lat * side > 1.5)
        width = g.sum(axis=1) * COL_M
        on = median_filter((width > 0.7).astype(np.uint8), 9, mode="nearest") > 0
        d = np.diff(np.concatenate([[0], on.astype(np.int8), [0]]))
        for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
            k = np.arange(a, b)[width[a:b] > 0.7]
            if r[b - 1] - r[a] < GREEN_MIN_M or len(k) < 5:
                continue
            mid = np.where(g[k], off[None, :], 0.0).sum(axis=1) / g[k].sum(axis=1)
            w = float(np.clip(np.percentile(width[k], 60), 1.0, 2.2))
            c = np.interp(s, r[k], median_filter(mid, 15, mode="nearest")) - fit.shift
            c = side * np.minimum(side * c, fit.half - 0.5 * w - 0.05)
            keep = (m > r[a]) & (m < r[b - 1])
            if keep.any():
                out.append(PaintLine("green", c, w, keep, "lane"))
    return out


def _travelled(fit: RoadFit, tracks, r, s, oneway) -> None:
    """The lanes between the lines (module notes)."""
    n = len(s)
    lo, hi = -fit.half.copy(), fit.half.copy()
    c_lo, c_hi = np.full(n, np.nan), np.full(n, np.nan)
    nr, nl = np.zeros(n, int), np.zeros(n, int)
    at: list[tuple[str, np.ndarray, np.ndarray]] = []
    for t in tracks:
        ok = np.isfinite(t.offset)
        o = np.interp(s, r[ok], t.offset[ok], left=np.nan, right=np.nan) - fit.shift
        j = np.clip(np.searchsorted(r, s), 0, len(r) - 1)
        at.append((t.colour, o, t.style[j]))
    ow = np.asarray(oneway)
    for i in np.flatnonzero(fit.use):
        hw = float(fit.half[i])
        ye = sorted(float(o[i]) for c, o, _ in at if c == "yellow" and np.isfinite(o[i]))
        wh = [(float(o[i]), int(k[i])) for c, o, k in at if c == "white" and np.isfinite(o[i])]
        wh = sorted(w for w in wh if abs(w[0]) < hw + 1.0)  # (the rest is a sidewalk's edge)
        if ow[i]:
            start = hw if not ye or hw - ye[-1] > 1.2 else ye[-1]
            cnt, end = _zones(start, [(start - o, k) for o, k in wh[::-1] if o < start - 1.0],
                              start + hw)  # fmt: skip
            nr[i], lo[i], hi[i] = cnt, start - end, start
            continue
        ye = [y for y in ye if abs(y) < hw - 2.0]
        if not ye:
            continue
        a, b = ye[0], ye[-1]
        if b - a > 5.5:
            m = min(ye, key=abs)
            a = b = m
        c_lo[i], c_hi[i] = a, b
        cnt, end = _zones(a, [(a - o, k) for o, k in wh[::-1] if o < a - 1.0], a + hw)
        nr[i], lo[i] = cnt, a - end
        cnt, end = _zones(b, [(o - b, k) for o, k in wh if o > b + 1.0], hw - b)
        nl[i], hi[i] = cnt, b + end
    k = 21
    if n > k:
        nr, nl = median_filter(nr, k, mode="nearest"), median_filter(nl, k, mode="nearest")
        lo, hi = median_filter(lo, k, mode="nearest"), median_filter(hi, k, mode="nearest")
    lo, hi = _mean(lo, s, 10.0), _mean(hi, s, 10.0)
    fit.lo, fit.hi, fit.c_lo, fit.c_hi, fit.n_right, fit.n_left = lo, hi, c_lo, c_hi, nr, nl


def _zones(start: float, lines: list[tuple[float, int]], total: float) -> tuple[int, float]:
    """(driving lanes, how far they reach) outwards from the centre line: `lines` (distance,
    style) in order, `total` the distance to the asphalt's edge."""
    cnt, at = 0, 0.0
    solid = False
    for d, st in [*lines, (total, 0)]:
        w = d - at
        last = d == total
        if not cnt and w < LANE_MIN_M and not last:
            continue  # the yellow line or a buffer along the median
        if w < LANE_MIN_M and total - d > 2 * LANE_MIN_M:
            at, solid = d, st == 1  # the buffer beside a turn lane: more lanes follow
            continue
        if w < LANE_MIN_M or (last and solid and w < SIDE_LANE_MAX_M):
            break
        cnt += max(1, int(round(w / 3.6))) if w > 5.8 and not (last and cnt == 0) else 1
        at, solid = d, st == 1
    return (cnt, at) if cnt else (1, max(total, 0.5))


def apply_layout(layout: RoadLanes, fit: RoadFit | None) -> RoadLanes:
    """The lane layout with the photo's lanes where they are known: counts, centre line and
    travelled way, and the left-turn bay (an extra lane beside the centre line) as one."""
    if fit is None or fit.lo is None or not fit.use.any():
        return layout
    use = fit.use
    two = (layout.n_fwd > 0) & (layout.n_bwd > 0)
    count = np.maximum(fit.n_right, fit.n_left)  # a one-way road's lanes
    known = use & np.where(two, np.isfinite(fit.c_lo) & (fit.n_left > 0) & (fit.n_right > 0),
                           count > 0)  # fmt: skip
    nf, nb = layout.n_fwd.copy(), layout.n_bwd.copy()
    tf, tb = list(layout.turn_fwd), list(layout.turn_bwd)
    right, left = (nf, nb) if layout.right_hand else (nb, nf)
    t_right, t_left = (tf, tb) if layout.right_hand else (tb, tf)
    centre = layout.centre.copy()
    lo, hi = -layout.half_width.copy(), layout.half_width.copy()
    c_lo, c_hi = centre.copy(), centre.copy()
    for i in np.flatnonzero(known):
        lo[i], hi[i] = fit.lo[i], fit.hi[i]
        if two[i]:
            c_lo[i], c_hi[i] = fit.c_lo[i], fit.c_hi[i]
            centre[i] = 0.5 * (c_lo[i] + c_hi[i])
            for cnt, t, new in ((right, t_right, fit.n_right), (left, t_left, fit.n_left)):
                if new[i] == cnt[i] + 1 and not any(t[i]):
                    t[i] = ("left",) + ("",) * int(cnt[i])
                elif new[i] != cnt[i]:
                    t[i] = ()
                cnt[i] = new[i]
        else:
            cnt, t = (right, t_right) if right[i] > 0 else (left, t_left)
            if count[i] != cnt[i]:
                t[i] = ()
                cnt[i] = count[i]
    lw = (hi - lo) / np.maximum(nf + nb, 1)
    return RoadLanes(nf, nb, lw, centre, layout.half_width, tf, tb, layout.tagged | known,
                     layout.right_hand, lo, hi, c_lo, c_hi, fit.lines)  # fmt: skip


def merge_lines(rule: Sequence[PaintLine], fit: RoadFit | None) -> list[PaintLine]:
    """The rules' lines where the photo is no witness, the photo's where it is."""
    if fit is None:
        return list(rule)
    seg = fit.use[:-1] & fit.use[1:]
    rule = _eased(rule, fit)
    out = [PaintLine(p.colour, p.offset, p.width, p.keep & ~seg, p.role) for p in rule]
    out += [PaintLine(p.colour, p.offset, p.width, p.keep & seg, p.role) for p in fit.lines
            if p.role != SEEN_ROLE]  # fmt: skip
    for p in fit.lines:  # a small street's own line: seen by itself, instead of the rule's
        if p.role == SEEN_ROLE and p.keep.any():
            out = [PaintLine(q.colour, q.offset, q.width, q.keep & (~p.keep | (
                q.colour != "yellow")), q.role) for q in out]  # fmt: skip
            out.append(PaintLine(p.colour, p.offset, p.width, p.keep.copy(), "centre"))
    for p in out:
        p.keep = np.asarray(p.keep, bool)
    out += _edge_lines(out, fit)
    return [p for p in (_on_road(p, fit) for p in out) if p.keep.any()]


def bike_sides(tags, along) -> np.ndarray:
    """(N, 2) where the map has a bike lane on the left / right side."""
    return np.array([w if a else w[::-1] for w, a in
                     zip(map(lanes_mod.bike_lanes, tags), along, strict=True)], bool)  # fmt: skip


BIKE_ALIKE_M, BIKE_ALONG_M, BIKE_CURBS, BIKE_PAVED_M = 0.4, 120.0, 20, 1.8
BIKE_PALE, BIKE_LINE_M = 0.15, 80.0
BIKE_STEADY_M, BIKE_STEADY = 0.25, 0.5  # a curb so evenly, along so much of it, is the road's
BIKE_WIDE_M = 1.3, 3.0  # what it may measure, from the middle of the edge line to the curb


def _bike_sides(read: RoadRead, s, bikes, curbed) -> None:
    """Pale ground right behind the edge line is the bike lane where the map has one (`bikes`, at
    `s`): often of concrete, as bright as dust, where the photo shows no edge and the laser only
    here and there a worn curb, or the back of the sidewalk. Such a lane is as wide as most of
    the curbs near it say, or as they are built."""
    if bikes is None or not np.any(bikes):
        return
    read.bikes = np.stack([np.interp(read.s, s, b) > 0.5 for b in np.asarray(bikes, float).T], 1)
    back = CURB_BACK_M * (np.interp(read.s, s, np.asarray(curbed, float)) > 0.5)
    yellow = np.full(len(read.s), np.nan)
    for t in read.tracks:
        if t.colour == "yellow":
            yellow = np.where(np.isfinite(t.offset), t.offset, yellow)
    yellow = _fill(yellow, read.s, LINE_HOLD_M)
    for i, (side, sign) in enumerate((("left", 1), ("right", -1))):
        v = getattr(read, f"verge_{side}")
        if v is None:
            continue
        pale = np.isfinite(v) & read.bikes[:, i]
        if _steady_curb(getattr(read, side) - v, getattr(read, f"curb_{side}"), pale):
            continue  # (the pale strip is the gutter, or lies behind the curb)
        setattr(read, f"verge_{side}", np.where(pale, np.nan, v))
        if not pale.any():
            continue
        line, edge = np.full(len(v), np.nan), getattr(read, side)
        for t in read.tracks:
            if t.colour == "white":
                o = sign * t.offset
                with np.errstate(invalid="ignore"):
                    k = (t.style == 1) & (o - sign * yellow > LANE_MIN_M) & ~(line < o)
                line = np.where(k, o, line)
        line = np.where(pale, v + VERGE_LINE_M, line)
        # It runs beside the yellow line, past driveways and side streets too; and beside such a
        # lane the edge is not seen between two pale stretches either.
        if pale.sum() > BIKE_PALE * read.bikes[:, i].sum() and np.isfinite(yellow).any():
            lane = _roll(line - sign * yellow, read.s, BIKE_LINE_M, 0.02)
            line = sign * yellow + _fill(lane, read.s, BIKE_ALONG_M)
            pale = read.bikes[:, i] & np.isfinite(line)
        curb, out = getattr(read, f"curb_{side}"), getattr(read, f"outside_{side}")
        curb = np.zeros(len(v), bool) if curb is None else curb
        room = np.where(curb, edge - back - line, np.nan)
        known = np.flatnonzero((room > BIKE_WIDE_M[0]) & (room < BIKE_WIDE_M[1]))
        wide = np.full(len(v), BIKE_PAVED_M)
        for k in np.flatnonzero(pale):
            near = known[np.abs(read.s[known] - read.s[k]) < BIKE_ALONG_M]
            if len(near) >= BIKE_CURBS:
                wide[k] = np.median(room[near])
        odd = pale & ~(np.abs(room - wide) < BIKE_ALIKE_M)
        setattr(read, side, np.where(odd, line + wide + back, edge))
        setattr(read, f"curb_{side}", curb | odd)
        # (what reads the outlines again leaves it there, also past the side streets)
        for other in ("left", "right"):
            for name in ("bare", "lined"):
                if getattr(read, f"{name}_{other}") is None:
                    setattr(read, f"{name}_{other}", np.zeros(len(v), bool))
        setattr(read, f"bare_{side}", pale)
        setattr(read, f"lined_{side}", pale)
        if out is not None:
            setattr(read, f"outside_{side}", np.where(odd, 0.0, out))


def _steady_curb(room: np.ndarray, curb: np.ndarray | None, pale: np.ndarray) -> bool:
    """Whether along most of the `pale` ground a curb was scanned at one distance (`room`) from
    where it begins."""
    if curb is None or not (on := pale & curb & np.isfinite(room)).any():
        return False
    at = np.sort(room[on])
    most = np.searchsorted(at, at + 2.0 * BIKE_STEADY_M, side="right") - np.arange(len(at))
    return float(most.max()) > BIKE_STEADY * pale.sum()


def _steady_beyond(gap: np.ndarray, bare: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(N,) where the scanned curb runs beside the `bare` edge at one distance `gap` (NaN: no
    curb seen) all along: then it is the road's edge. A curb right at the bare edge counts:
    a street that has curbs has them on."""
    out = np.zeros(len(gap), bool)
    rows = np.flatnonzero(bare)
    if len(rows) < 2:
        return out
    n = min(int(STEADY_WINDOW_M / max(float(s[1] - s[0]), 1e-6)), len(rows))
    near = np.lib.stride_tricks.sliding_window_view(gap[rows], n)
    with np.errstate(invalid="ignore"):
        at_it = near < BIKE_ROOM_M
        near = np.where(near > BEYOND_MOST_M, np.nan, near)  # (a wall, the foot of a bank)
    steady = at_it.mean(axis=1) > CURBED_SHARE
    near = np.where(at_it, np.nan, near)
    some = np.isfinite(near).any(axis=1)
    if some.any():
        middle = np.nanmedian(near[some], axis=1)
        with np.errstate(invalid="ignore"):
            like = np.abs(near[some] - middle[:, None]) < STEADY_M
        steady[some] |= like.mean(axis=1) > STEADY_SHARE
    # (at the ends of the stretch: the last whole window)
    out[rows] = steady[np.clip(np.arange(len(rows)) - n // 2, 0, len(steady) - 1)]
    with np.errstate(invalid="ignore"):  # (none near by: the edge line is all there is)
        return out & (_mean((gap < BEYOND_MOST_M).astype(float), s, BEYOND_ALONG_M) > 0.1)


def _edge_lines(lines: list[PaintLine], fit: RoadFit) -> list[PaintLine]:
    """The edge lines of a road without curbs, and on where it gets one, whole however worn
    they are; what `lines` has near them goes."""
    out = []
    for bare, sign in ((fit.lined_left, 1.0), (fit.lined_right, -1.0)):
        if bare is None or not bare.any():
            continue
        off = sign * (fit.half - VERGE_PAVED_M)
        bare = bare.copy()
        first, *_, last = np.flatnonzero(bare)[[0, -1]]
        if first < LINE_ENDS:  # (the road is not over: it is the end of the map)
            bare[:first] = True
        if len(bare) - 1 - last < LINE_ENDS:
            bare[last:] = True
        keep = binary_closing(np.pad(bare, 60), np.ones(61, bool))[60:-60] & fit.use
        keep = keep[:-1] & keep[1:]
        for p in lines:
            if p.colour == "white":
                room = sign * (off - p.offset)
                near = room < 0.6 * LANE_MIN_M
                for y in lines:  # (in the middle of a lane: a tyre mark)
                    if y.colour == "yellow":
                        there = np.append(y.keep, y.keep[-1:])
                        half = np.abs(p.offset - y.offset) < LANE_MIN_M
                        near |= there & half & (room < LANE_MIN_M)
                p.keep = p.keep & ~(keep & near[:-1])
        out.append(PaintLine("white", off, EDGE_WIDTH_M, keep, "edge"))
    return out


def _eased(rule: Sequence[PaintLine], fit: RoadFit) -> list[PaintLine]:
    """The rules' lines, led to the photo's lines where these take over: no step sideways."""
    out = [dataclasses.replace(p, offset=np.array(p.offset, float)) for p in rule]
    n = len(fit.use)
    k = np.arange(n)
    for c in np.flatnonzero(np.diff(fit.use.astype(np.int8))):
        seen, other = (c + 1, c) if fit.use[c + 1] else (c, c + 1)
        side = 1 if seen > other else -1
        near = np.clip(np.arange(1, 13) * side + other, 0, n - 2)
        at = [(p.colour, p.offset[seen]) for p in fit.lines if p.keep[near].any()]
        ease = np.clip(1.0 - np.abs(k - other) / EASE_STATIONS, 0.0, 1.0)
        ease = np.where((k - other) * side <= 0, ease * ease * (3 - 2 * ease), 0.0)
        ease = np.where(fit.use, 0.0, ease)
        ease[seen] = 1.0  # the segment between the two
        yellow = [v for colour, v in at if colour == "yellow"]
        mine = [p for p in out if p.colour == "yellow" and p.keep[np.clip(other - 6, 0, n - 2):
                                                                  other + 6].any()]  # fmt: skip
        if yellow and mine:
            d = float(np.mean(yellow) - np.mean([p.offset[other] for p in mine]))
            if abs(d) < MATCH_M:
                for p in mine:
                    p.offset += d * ease
        for p in out:
            whites = [v for colour, v in at if colour == "white"]
            if p.colour != "white" or not whites:
                continue
            d = min((v - p.offset[other] for v in whites), key=abs)
            if abs(d) < MATCH_M:
                p.offset += d * ease
    return out


def _on_road(p: PaintLine, fit: RoadFit) -> PaintLine:
    """Nothing is painted past the pavement's edge: what the photo shows right at it moves in
    a little; a yellow line along it (beside a median) keeps clear of the curb."""
    off, most = np.asarray(p.offset, float), fit.half - 0.5 * p.width - 0.04
    in_ = 0.1 if p.colour == "yellow" else 0.0
    near = np.abs(off) < fit.half + 0.4
    off = np.where(near, np.clip(off, in_ - most, most - in_), off)
    ok = np.abs(off) <= most + 1e-6
    return PaintLine(p.colour, off, p.width, p.keep & ok[:-1] & ok[1:], p.role)


def _beside_yellow(lines: list[PaintLine]) -> list[PaintLine]:
    """No white line under a yellow one (the pale edge of a painted median)."""
    yellow = [p for p in lines if p.colour == "yellow"]
    out = []
    for p in lines:
        keep = p.keep
        if p.colour == "white":
            for y in yellow:
                close = np.abs(np.asarray(p.offset) - y.offset) < 0.5 * (p.width + y.width) + 0.25
                keep = keep & ~(y.keep & (close[:-1] | close[1:]))
        out.append(PaintLine(p.colour, p.offset, p.width, keep, p.role))
    return [p for p in out if p.keep.any()]


CURB_LINE_M = 0.9  # a white line may be the curb's pale edge this close to it ...
CURB_OUT = 0.25  # ... if so much of it runs off the pavement


def _no_curbs(tracks: list[Track], r: np.ndarray, half: np.ndarray, shift: np.ndarray,
              grass: Sequence[np.ndarray] = (), told: Sequence[np.ndarray] = (),
              ) -> None:  # fmt: skip
    """A white "line" that runs off the pavement farther along is the edge of the curb or of
    the sidewalk: no paint where it comes close to the curb on the inside. The same for one
    that `told` how wide the road is to the left, right (`_goes_on`), with the `grass` (how far
    away it begins) right behind it."""
    for t in tracks:
        if t.colour != "white":
            continue
        with np.errstate(invalid="ignore"):
            room = half - np.abs(t.offset - shift)
            seen = np.isfinite(room)
            curb = False
            for edge, here, side in zip(grass, told, (1, -1), strict=False):
                d = side * t.offset - _long_yellow(tracks, np.zeros(len(r), bool), side)
                if (_goes_on(d) & here).sum() > 10:
                    behind = edge - side * t.offset
                    behind = behind[np.abs(behind) < 1.5]
                    curb |= len(behind) > SURE_LANE_M and np.median(behind) < CURB_BACK_M
            if curb or np.mean(room[seen] < -0.3) > CURB_OUT:
                t.style[seen & (room < CURB_LINE_M)] = 0


CENTRE_CURB_M = 1.5  # a yellow line this close to the curb has no lane beside it
SAME_LINE_M = 0.6  # two readings of one line
MIDDLE_LANE_M = 30.0  # no second yellow line a lane away is shorter


def _one_centre(
    tracks: list[Track], left: np.ndarray, right: np.ndarray, one: np.ndarray
) -> list[Track]:
    """A two-way street has one yellow line, or the two of a turn lane or a painted median (OTM
    Book 11). Of several the long, strong one near the middle is it, all along; another a lane
    away is a white one that looks warm in the photo, one at the curb no paint at all."""
    two = ~one
    half, mid = (left + right) / 2, (left - right) / 2
    live = lambda t: two & np.isfinite(t.offset) & (t.style > 0)  # noqa: E731
    for t in tracks:
        if t.colour == "yellow":
            with np.errstate(invalid="ignore"):
                t.style[two & (half - np.abs(t.offset - mid) < CENTRE_CURB_M)] = 0

    def score(t: Track) -> float:
        k = live(t)
        near = np.clip(1.0 - np.abs(t.offset[k] - mid[k]) / np.maximum(half[k], 1.0), 0.0, 1.0)
        return float(near.sum()) * min(t.height, DOUBLE_HEIGHT)

    yellow = sorted((t for t in tracks if t.colour == "yellow" and live(t).any()),
                    key=score, reverse=True)  # fmt: skip
    white = [t for t in tracks if t.colour == "white"]
    out = list(tracks)
    line = np.full(len(half), np.nan)  # the centre line
    pair = np.zeros(len(half), bool)  # ... that already has its second one
    for t in yellow:
        k = live(t)
        d = t.offset - line
        beside = k & np.isfinite(d)
        if beside.any():
            e = d[beside]
            # A median may be short, a middle lane is as long as the queue in it.
            least = SHORT_LINE_M if np.median(np.abs(e)) < LANE_MIN_M else MIDDLE_LANE_M
            solid = (t.style[beside] == 1).mean() > 0.5 and len(e) * 0.5 >= least
            apart = np.abs(e) > SAME_LINE_M
            crosses = min((e > SAME_LINE_M).sum(), (e < -SAME_LINE_M).sum()) > 6
            wide = (np.abs(e) >= ONE_LANE_M).mean() > 0.5
            if apart.mean() < 0.3:
                pass  # the same line, or its double
            elif solid and not crosses and not wide and not pair[beside].any():
                pair |= beside
            else:
                room = half - np.abs(t.offset - mid)
                lane = beside & (np.abs(d) >= LANE_MIN_M) & (room >= LANE_MIN_M - 0.3)
                for w in white:
                    with np.errstate(invalid="ignore"):
                        lane &= ~(np.abs(w.offset - t.offset) < LANE_MIN_M - 0.3)
                if lane.sum() * 0.5 >= SHORT_LINE_M and lane.sum() > 0.6 * beside.sum():
                    w = Track("white", np.where(lane, t.offset, np.nan), t.paint & lane,
                              np.where(lane, t.style, 0), t.height, t.width_m, t.dash)  # fmt: skip
                    white.append(w)
                    out.append(w)
                t.style[beside] = 0
                k = k & ~beside
        line = np.where(np.isnan(line) & k, t.offset, line)
    return [t for t in out if len(t.rows) and (t.style > 0).any()]


NO_PASS_LANE_M, NO_PASS_GAP_M, NO_PASS_LEAST_M = (2.4, 4.8), 12.0, 15.0


def _no_passing(lines: list[PaintLine], fit: RoadFit, s: np.ndarray) -> list[PaintLine]:
    """A broken yellow line allows passing, on a road with one lane each way. With two lanes on
    a side it is solid (OTM Book 11): what looks broken is worn. Two yellow lines a lane apart
    are a turn lane's, and stay as they are."""
    size = int(NO_PASS_GAP_M / max(float(np.median(np.diff(s))), 1e-3)) | 1
    near = [maximum_filter1d(p.keep.astype(np.uint8), size) > 0 for p in lines]
    half = np.asarray(fit.half, float)[:-1]
    at = [np.asarray(p.offset, float)[:-1] for p in lines]
    a, b = NO_PASS_LANE_M
    out = []
    for p, o, here in zip(lines, at, near, strict=True):
        if p.colour != "yellow":
            out.append(p)
            continue
        two, turn = np.zeros(len(o), bool), np.zeros(len(o), bool)
        for q, v, there in zip(lines, at, near, strict=True):
            lane = there & (np.abs(v - o) > a) & (np.abs(v - o) < b)
            if q.colour == "yellow":
                turn |= lane
            else:  # (an edge line has no lane beyond it)
                two |= lane & (half - np.abs(v) > a)
        two = _long_runs(two, 0.5 * (s[:-1] + s[1:]), NO_PASS_LEAST_M)
        whole = minimum_filter1d(here.astype(np.uint8), size) > 0  # its gaps closed
        out.append(dataclasses.replace(p, keep=p.keep | (whole & two & ~turn)))
    return out


HALF_LANE_M = (0.9, 2.3)  # from its neighbours: a line down the middle of a turn lane
SPLIT_LANE_M = (2.4, 4.4)  # ... that wide


def _no_arrows(lines: list[PaintLine], fit: RoadFit, one: np.ndarray) -> list[PaintLine]:
    """Without the white "line" down the middle of the lane along a median: its turn arrows,
    one behind the other. (Along the other curb it may be a bike lane's.)"""
    half = np.asarray(fit.half, float)[:-1]
    at = [np.where(maximum_filter1d(p.keep.astype(np.uint8), 25) > 0,
                   np.asarray(p.offset, float)[:-1], np.nan) for p in lines]  # fmt: skip
    out = []
    for j, p in enumerate(lines):
        o = np.asarray(p.offset, float)[:-1]
        left, right = half - o, np.full(len(o), np.inf)
        alone = np.ones(len(o), bool)
        for k, q in enumerate(at):
            if k != j:
                with np.errstate(invalid="ignore"):
                    alone &= ~((q > o - HALF_LANE_M[0]) & (q < o + 6.0))
                    right = np.where(q <= o - HALF_LANE_M[0], np.fmin(right, o - q), right)
        a, b = HALF_LANE_M
        mid = one[:-1] & alone & (left > a) & (left < b) & (right < b)
        mid &= (left + right > SPLIT_LANE_M[0]) & (left + right < SPLIT_LANE_M[1])
        keep = p.keep.copy()
        if p.colour == "white" and mid[keep].any():
            i = np.flatnonzero(keep)
            for g in np.split(i, np.flatnonzero(np.diff(i) > 12) + 1):
                whole = mid[g].mean() > 0.5
                for h in np.split(g, np.flatnonzero(np.diff(mid[g].astype(int))) + 1):
                    if whole or mid[h[0]] or (len(h) < 20 and mid[g].any()):  # a stub of it
                        keep[h] = False
        out.append(PaintLine(p.colour, p.offset, p.width, keep, p.role))
    return [p for p in out if p.keep.any()]


MIDDLE_GAP_M = (25.0, 60.0)  # the yellow line stops for so long beside a street's mouth
MIDDLE_WIDTH_M = 3.2


def _middle_lane(
    lines: list[PaintLine], s: np.ndarray, fit: RoadFit, one: np.ndarray
) -> list[PaintLine]:
    """A road just three lanes wide, whose yellow line runs beside the middle one and stops for
    a while without changing sides: that lane goes on, for turning left from both ways, between
    broken white lines. (At a crossing the turn lane changes sides, or the road is wider.)"""
    n = len(s) - 1
    on, at = np.zeros(n, bool), np.full(n, np.nan)
    for p in lines:
        if p.colour == "yellow":
            o = np.asarray(p.offset, float)[:-1]
            at = np.where(p.keep & ~(np.abs(at) <= np.abs(o)), o, at)  # the nearest the middle
            on |= p.keep
    mid, out = 0.5 * (s[:-1] + s[1:]), []
    runs, count = label(~on)
    for j in range(1, count + 1):
        k = np.flatnonzero(runs == j)
        a, b = k[0] - 1, k[-1] + 1
        if a < 0 or b >= n or not MIDDLE_GAP_M[0] <= s[b] - s[a + 1] <= MIDDLE_GAP_M[1]:
            continue
        c = np.arange(a, b + 1)
        if one[c].any() or not (fit.use[c] & fit.measured[c]).all() or at[a] * at[b] <= 0.0:
            continue
        if not (on[max(a - 20, 0) : a].all() and on[b : b + 20].all()):
            continue
        first = np.interp(s, [mid[a], mid[b]], [at[a], at[b]])
        other = first - np.sign(at[a]) * MIDDLE_WIDTH_M
        left, right = fit.half - np.maximum(first, other), fit.half + np.minimum(first, other)
        lane = np.concatenate([left[c], right[c]])
        if lane.min() < LANE_MIN_M - 0.35 or lane.max() > MIDDLE_WIDTH_M + 0.6:
            continue
        keep = np.zeros(n, bool)
        keep[k] = mid[k] % 9.0 < 3.0
        out += [PaintLine("white", o, LANE_LINE_WIDTH_M, keep, "lane") for o in (first, other)]
    return out


def _beside_green(lines: list[PaintLine], green: list[PaintLine]) -> list[PaintLine]:
    """The green bike lane starts at its white line, never over or under it."""
    out = list(lines)
    for g in green:
        c, w = np.array(g.offset, float), g.width
        side = float(np.sign(np.median(c)))
        outer = side * c + 0.5 * w  # (its edge at the curb)
        for k, p in enumerate(out):
            both = p.keep & g.keep
            o = side * np.asarray(p.offset, float)
            over = both & (np.abs(o - side * c)[:-1] < 0.5 * (w + p.width) + 0.05)
            if p.colour != "white" or not over.any():
                continue
            room = float(np.min((outer - o)[:-1][over])) - 0.5 * p.width - 0.02
            if room >= 0.9:
                w = min(w, room)
                c = side * (outer - 0.5 * w)
            else:
                out[k] = PaintLine(p.colour, p.offset, p.width, p.keep & ~over, p.role)
        out.append(PaintLine(g.colour, c, w, g.keep, g.role))
    return out


# --------------------------------------------------------------------------------------------
# Whole networks
# --------------------------------------------------------------------------------------------


PIXELS_MANY = 50_000  # from so many on, what `pixels` read is kept a while
MOUTH_BEFORE_M, BRICK_BEFORE_M = 5.0, 11.0  # a street's mouth is read from here on


@dataclass
class PhotoRoads:
    """The photo's roads of one build: `route` for the driven one, `sides` for the others."""

    ground: object
    scan: CurbScan | None = None  # the laser scan's curbs
    walks: SidewalkIndex | None = None  # the surveyed sidewalks
    stats: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    route_fit: RoadFit | None = None
    route_nodes_s: np.ndarray = field(default_factory=lambda: np.zeros(0))  # its junctions
    _pixels: dict[int, np.ndarray] = field(default_factory=dict, repr=False)  # read last
    route_move: np.ndarray | None = None  # (N, 2) how the route's stations moved
    route_left: np.ndarray | None = None  # (N, 2)
    roads: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # points of all ways
    known: object | None = None  # cKDTree of the stations whose lines the photo shows
    curb_points: list = field(default_factory=list)  # (N, 2) each: every curb as scanned
    _used: list = field(default_factory=list)
    _site: list = field(default_factory=list)  # stations of roads built after the photo

    def read(
        self, s, xz, left, half, curbed, oneway, clear, highway, bikes=None
    ) -> RoadFit | None:
        """`bikes` (N, 2): where the map has a painted bike lane on the left / right side."""
        if np.all(np.asarray(oneway) < 0):  # read as its traffic sees it (the median is left)
            fit = self.read(s[-1] - s[::-1], xz[::-1], -left[::-1], half[::-1], curbed[::-1],
                            -oneway[::-1], clear[::-1], highway[::-1],
                            None if bikes is None else bikes[::-1, ::-1])  # fmt: skip
            if fit is None:
                return None
            return fit.flipped()
        try:
            self.ground.prefetch(xz, RES_M)
            read = read_road(self.ground, s, xz, left)
        except AerialError:
            return None
        if read is None:
            return None
        self._lay_curbs(read, s, xz, left, half, curbed)
        _bike_sides(read, s, bikes, curbed)
        self._only_bare(read, s, xz, left)
        self._lay_verges(read, s, curbed)
        self._lay_edge_lines(read, s, xz, left, curbed)
        self._lay_lawns(read, s, xz, left, curbed)
        how = dict(curbed=curbed, oneway=oneway, clear=clear, highway=highway)
        fit = fit_road(read, s, half, **how)
        self._to_walks(fit, read, s, xz, left, curbed)
        aside = _beside(read, s, fit, oneway)
        if aside is not None and not self._other_road(xz, left, *aside):
            move, here = aside
            got = self._again(s, xz, left, half, move, how, bikes)
            if got is not None and (
                got[1].measured[here].mean() > 0.5 and got[1].use[here].mean() > 0.4
            ):
                read, fit = got
                self.stats["beside_km"] += float(here.mean()) * (s[-1] - s[0]) / 1000.0
        # Along the map's line, which wanders beside the road, straight paint looks bent and
        # is lost in pieces: the lines are read along the road's own middle.
        middle = _middle_line(fit, s, xz, left)
        move = _along_yellow(fit, s, oneway, middle)
        far = np.abs(move) > 3.0
        if far.any() and self._other_road(xz, left, move, far):  # (that is its yellow line)
            move = middle
        for _k in range(AGAIN_MOST if len(s) > 1 and np.ptp(move) > AGAIN_M else 0):
            got = self._again(s, xz, left, half, move, how, bikes)
            if got is None or (
                got[1].measured.mean() < 0.9 * fit.measured.mean()
                or got[1].use.mean() < 0.9 * fit.use.mean()
            ):
                break
            read, fit = got
            self.stats["again_km"] += (s[-1] - s[0]) / 1000.0
            # Where the map's line ran along the road's very edge, that edge is seen only now.
            off = _mean(np.abs(fit.shift - move), s, AGAIN_LONG_M)
            if not off.max() > AGAIN_M or (fit.use > 0).mean() > 0.5:
                break
            move = _middle_line(fit, s, xz, left)
        if np.any(oneway):
            new = (np.interp(s, read.s, _unbuilt(read)) > 0.5) & (oneway != 0)
            self._site.append(xz[_long_runs(new, s, SITE_LONG_M)])
        km = float(s[-1] - s[0]) / 1000.0
        self.stats["read_km"] += km
        self.stats["edges_km"] += km * float(fit.measured.mean())
        self.stats["lines_km"] += km * float(fit.use.mean())
        return fit

    def _again(self, s, xz, left, half, move, how, bikes=None) -> tuple[RoadRead, RoadFit] | None:
        """The road read and fitted once more, along a line `move` (N,) to the left."""
        there = xz + left * move[:, None]
        try:
            self.ground.prefetch(there, RES_M)
            read = read_road(self.ground, s, there, left)
        except AerialError:
            return None
        if read is None:
            return None
        self._lay_curbs(read, s, there, left, half, how["curbed"])
        _bike_sides(read, s, bikes, how["curbed"])
        self._only_bare(read, s, there, left)
        self._lay_verges(read, s, how["curbed"])
        self._lay_edge_lines(read, s, there, left, how["curbed"])
        self._lay_lawns(read, s, there, left, how["curbed"])
        fit = fit_road(read, s, half, **how)
        self._to_walks(fit, read, s, there, left, how["curbed"])
        fit.shift = fit.shift + move
        fit.edge_left, fit.edge_right = fit.edge_left + move, fit.edge_right - move
        return read, fit

    def _lay_curbs(self, read: RoadRead, s, xz, left, half, curbed, lawns=False) -> None:
        """Where the laser scan has a curb beside the road, that is the road's edge; `lawns`: or
        where the grass begins (`street_curbs.read_curbs`)."""
        if self.scan is None:
            return
        on = [np.interp(read.s, s, v) for v in (xz[:, 0], xz[:, 1], left[:, 0], left[:, 1])]
        p, n = np.stack(on[:2], axis=1), np.stack(on[2:], axis=1)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        want = np.interp(read.s, s, half) + street_curbs.FACE_M
        found = street_curbs.read_curbs(self.scan, p, n, want, want, self._green, lawns)
        # (`fit_road` takes the gutter and the curb off what the photo shows of a curbed road)
        back = CURB_BACK_M * (np.interp(read.s, s, np.asarray(curbed, float)) > 0.5)
        for k, (side, at, out) in enumerate((("left", found.left, n), ("right", found.right, -n))):
            seen = np.isfinite(at)
            here = seen & (back > 0.0)
            if found.lawns is not None:  # (where a lawn begins is no sharp line)
                here &= ~found.lawns[k]
            self.curb_points.append((p + out * at[:, None])[here])
            if found.lawns is None and np.median(back) > 0.0:
                self.curb_points.append(street_curbs.built_out(self.scan, p, out, at))
            edge = at - street_curbs.FACE_M + back
            setattr(read, side, np.where(seen, edge, getattr(read, side)))
            setattr(read, f"curb_{side}", seen)
            if read.beside is None:
                read.beside = np.zeros(2)
            grass = np.zeros(len(seen), bool) if found.lawns is None else found.lawns[k] & seen
            read.beside += np.array([(seen & ~grass).sum(), grass.sum()]) * street_curbs.ROW_M
            out = getattr(read, f"outside_{side}")
            if out is not None:
                setattr(read, f"outside_{side}", np.where(seen, 0.0, out))
            self.stats["curbs_km"] += 0.5 * float(seen.mean()) * (s[-1] - s[0]) / 1000.0

    def _lay_lawns(self, read: RoadRead, s, xz, left, curbed) -> None:
        """No road goes on over the grass: without a curb or an edge line its asphalt ends where
        that begins. (In the shade of trees the photo shows no edge, or a wrong one.)"""
        if self.scan is None:
            return
        p, n = (np.stack([np.interp(read.s, s, v[:, k]) for k in (0, 1)], axis=1)
                for v in (xz, left))  # fmt: skip
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        back = CURB_BACK_M * (np.interp(read.s, s, np.asarray(curbed, float)) > 0.5)
        lawns = street_curbs.read_lawns(self.scan, p, n, self._green, LAWN_MOST_M)
        for side, lawn in zip(("left", "right"), lawns, strict=True):
            known, edge = getattr(read, f"curb_{side}"), getattr(read, side)
            known = np.zeros(len(edge), bool) if known is None else known
            with np.errstate(invalid="ignore"):
                here = np.isfinite(lawn) & ~known & ~(edge - back < lawn + LAWN_OVER_M)
                near = np.abs(edge - back - lawn) < LAWN_OVER_M
            if (lined := getattr(read, f"lined_{side}")) is not None:
                here &= ~lined
            setattr(read, f"lawn_{side}", here | near)
            if read.beside is not None:
                read.beside[1] += (np.isfinite(lawn) & ~known).sum() * street_curbs.ROW_M
            bare = getattr(read, f"bare_{side}")
            if near.any() and not np.any(back) and (bare is None or not bare.any()):
                # A street without curbs: the scan has its edge sharper than the photo, which
                # sees the worn strip along the grass as no asphalt.
                off = np.clip(np.median((lawn - edge)[near]), 0.0, LAWN_OVER_M)
                edge = np.where(near, lawn, np.where(known, edge, edge + off))
                setattr(read, side, edge)
            if not here.any():
                continue
            setattr(read, side, np.where(here, lawn + back, edge))
            setattr(read, f"curb_{side}", known | here)
            out = getattr(read, f"outside_{side}")
            if out is not None:
                setattr(read, f"outside_{side}", np.where(here, 0.0, out))

    def _only_bare(self, read: RoadRead, s, xz, left) -> None:
        """Takes the bare ground beside the road out of `read` where the laser sees asphalt there
        too: a worn lane beside a fresh one. Dust and gravel are as bright to it as grass."""
        if self.scan is None or read.verge_left is None:
            return
        for side, sign in (("left", 1.0), ("right", -1.0)):
            v = getattr(read, f"verge_{side}")
            if not np.isfinite(v).any():
                continue
            p, n = (np.stack([np.interp(read.s, s, w[:, k]) for k in (0, 1)], axis=1)
                    for w in (xz, left))  # fmt: skip
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            light = []
            for near, far in BARE_IN_M, BARE_OUT_M:
                at = np.nan_to_num(v)[:, None] + np.linspace(near, far, 6)
                at = p[:, None] + sign * n[:, None] * at[..., None]
                seen = np.where(np.isfinite(v)[:, None],
                                street_curbs.lights_along(self.scan, p, at), np.nan)  # fmt: skip
                know = np.isfinite(seen)
                part = _mean(know.mean(axis=1), read.s, BARE_ALONG_M)
                seen = _mean(np.where(know, seen, 0.0).mean(axis=1), read.s, BARE_ALONG_M)
                light.append(np.where(part > 0.05, seen / np.maximum(part, 1e-6), np.nan))
            inside, beyond = light
            with np.errstate(invalid="ignore"):  # (NaN: not scanned, the photo decides)
                paved = (beyond < BARE_LIGHT) | (beyond < BARE_MORE * inside)
            setattr(read, f"verge_{side}", np.where(paved, np.nan, v))

    def _lay_verges(self, read: RoadRead, s, curbed) -> None:
        """A road without curbs ends where its asphalt meets bare ground, a hand's width beyond
        its edge line; on the other side then at that side's edge line, if there is no curb."""
        if read.verge_left is None or not (
            np.isfinite(read.verge_left).any() or np.isfinite(read.verge_right).any()
        ):
            return
        n = len(read.s)
        back = CURB_BACK_M * (np.interp(read.s, s, np.asarray(curbed, float)) > 0.5)
        yellow = np.full(n, np.nan)
        for t in read.tracks:
            if t.colour == "yellow":
                yellow = np.where(np.isfinite(t.offset), t.offset, yellow)
        yellow = _fill(yellow, read.s, LINE_HOLD_M)
        at, on, lined = {}, {}, {}
        for side in ("left", "right"):
            curb = getattr(read, f"curb_{side}")
            curb = np.zeros(n, bool) if curb is None else curb
            v = getattr(read, f"verge_{side}") + VERGE_LINE_M + VERGE_PAVED_M
            with np.errstate(invalid="ignore"):  # (a gutter, a bike lane: the curb is the edge)
                gap = np.where(curb, getattr(read, side) - back - v, np.nan)
                bare = np.isfinite(v)
                on[side] = bare & ~(gap < BIKE_ROOM_M) & ~_steady_beyond(gap, bare, read.s)
            at[side] = v
        for i, (side, other, sign) in enumerate((("left", "right", 1), ("right", "left", -1))):
            open_ = _mean(on[other].astype(float), read.s, 60.0) > 0.5
            line = np.full(n, np.nan)
            for t in read.tracks:
                if t.colour != "white":
                    continue
                o = sign * t.offset
                with np.errstate(invalid="ignore"):
                    k = (t.style > 0) & (o - sign * yellow > LANE_MIN_M)
                    # (with no edge in sight, or none where a turn lane would have it: a lane
                    # as wide as the other side's)
                    like = np.abs(o - sign * yellow - (at[other] + sign * yellow)) < LANE_LIKE_M
                    out = getattr(read, side) - back
                    k &= (o > out - BIKE_ROOM_M) | (like & ~(out - o < TURN_ROOM_M))
                    k &= ~(line > o)
                line = np.where(k, o, line)
            curb = getattr(read, f"curb_{side}")
            near_ = _mean(on[side].astype(float), read.s, 120.0) > 0.05
            lined[side] = (open_ | near_) & np.isfinite(line)
            k = open_ & np.isfinite(line) & ~on[side]
            if read.bikes is not None:
                k &= ~read.bikes[:, i]
            if curb is not None:
                # A curb goes along its edge line at one short distance; what the scan has
                # farther out is the bank of a lawn.
                with np.errstate(invalid="ignore"):
                    gap = np.where(curb & k, getattr(read, side) - back - line, np.nan)
                there = np.isfinite(gap)
                share = _mean(there.astype(float), read.s, 40.0)
                gap = _mean(np.where(there, gap, 0.0), read.s, 40.0) / np.maximum(share, 1e-6)
                k &= (share < 0.1) | (gap > VERGE_CURB_M)
            k = _long_runs(k, read.s, VERGE_LINE_LONG_M)
            at[side] = np.where(k, line + VERGE_PAVED_M, at[side])
            on[side] = on[side] | k
        for side, here in on.items():
            setattr(read, side, np.where(here, at[side] + back, getattr(read, side)))
            curb, out = getattr(read, f"curb_{side}"), getattr(read, f"outside_{side}")
            setattr(read, f"curb_{side}", here if curb is None else curb | here)
            if out is not None:
                setattr(read, f"outside_{side}", np.where(here, 0.0, out))
            bare, line = (getattr(read, f"{k}_{side}") for k in ("bare", "lined"))
            setattr(read, f"bare_{side}", here if bare is None else bare | here)
            long = here | _long_runs(lined[side], read.s, VERGE_LINE_LONG_M)
            setattr(read, f"lined_{side}", long if line is None else line | long)
            self.stats["verge_km"] += 0.5 * float(here.mean()) * (s[-1] - s[0]) / 1000.0

    def _lay_edge_lines(self, read: RoadRead, s, xz, left, curbed) -> None:
        """The same from the laser scan, which has the edge lines where the photo has none that
        can be told from gravel, or a bank behind it that looks like a curb (`edge_lines`)."""
        if self.scan is None:
            return
        p, n = (np.stack([np.interp(read.s, s, v[:, k]) for k in (0, 1)], axis=1)
                for v in (xz, left))  # fmt: skip
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        back = CURB_BACK_M * (np.interp(read.s, s, np.asarray(curbed, float)) > 0.5)
        for i, (side, (line, ground)) in enumerate(zip(
                ("left", "right"), edge_lines.read(self.scan, p, n), strict=True)):  # fmt: skip
            edge, curb, bare, lined = (getattr(read, f"{k}{side}")
                                       for k in ("", "curb_", "bare_", "lined_"))  # fmt: skip
            none = np.zeros(len(edge), bool)
            curb, bare, lined = (none if v is None else v for v in (curb, bare, lined))
            stands = np.where(curb & ~bare, edge - back, np.nan)
            here = edge_lines.ends_there(line, ground, stands)
            if read.bikes is not None:
                here = here & ~read.bikes[:, i]
            setattr(read, f"bare_{side}", bare | here)
            setattr(read, f"lined_{side}", lined | here)
            if not here.any():
                continue
            # Between two pieces of the line the road goes on along it: what stands farther out
            # there is no curb of its.
            between, rows = np.zeros(len(edge), bool), np.flatnonzero(here)
            for a, b in zip(rows[:-1], rows[1:], strict=True):
                between[a + 1 : b] = read.s[b] - read.s[a] < edge_lines.SIDE_M
            setattr(read, f"lined_{side}", lined | here | between)
            on = np.interp(read.s, read.s[here], line[here]) + edge_lines.PAVED_M + back
            with np.errstate(invalid="ignore"):
                lost = between & ~(np.abs(edge - on) < edge_lines.PAVED_M)
            edge = np.where(here, line + edge_lines.PAVED_M + back, np.where(lost, np.nan, edge))
            setattr(read, side, edge)
            setattr(read, f"curb_{side}", curb & ~lost | here)
            if (lawn := getattr(read, f"lawn_{side}")) is not None:
                setattr(read, f"lawn_{side}", lawn & ~lost)
            out = getattr(read, f"outside_{side}")
            if out is not None:
                setattr(read, f"outside_{side}", np.where(here, 0.0, out))
            self.stats["edge_line_km"] += 0.5 * float(here.mean()) * (s[-1] - s[0]) / 1000.0

    def _to_walks(self, fit: RoadFit, read: RoadRead, s, xz, left, curbed) -> None:
        """A sidewalk with no grass before it lies at the road's very edge. It is often flush
        concrete, which the scan cannot see and the photo hardly: the survey knows it."""
        if self.walks is None or self.walks.concrete.tree is None:
            return
        behind = float(section_offsets(0.0)[0][3])  # the gutter and the curb between them
        for name, sign in (("left", 1.0), ("right", -1.0)):
            now = fit.half + sign * fit.shift
            out = sign * left
            # (its near side)
            walk = self.walks.concrete.offset(xz, out, now) - 0.5 * SIDEWALK_LOCAL_M
            with np.errstate(invalid="ignore"):
                on = np.asarray(curbed, bool) & (walk > FLUSH_M[0]) & (walk < FLUSH_M[1])
            curb = getattr(read, f"curb_{name}")
            if curb is not None:
                on &= np.interp(s, read.s, curb.astype(float)) < 0.5
            bare = getattr(fit, f"bare_{name}")
            if bare is not None:
                on &= ~bare
            on = _long_runs(on, s, FLUSH_RUN_M)
            if not on.any():
                continue
            at = now[on, None] + np.linspace(0.1, 0.9, 5) * np.maximum(walk[on], 0.0)[:, None]
            leaf = self._green((xz[on, None] + out[on, None] * at[..., None]).reshape(-1, 2))
            leaf = np.nanmean(leaf.reshape(at.shape), axis=1)
            leaf = median_filter(leaf, 15, mode="nearest")
            on[on] = (leaf < street_curbs.GRASS_GREEN) | (walk[on] < behind)
            on = _long_runs(on, s, FLUSH_RUN_M)
            edge = getattr(fit, f"edge_{name}")
            edge[on] = (now + walk - behind)[on]
            self.stats["flush_km"] += float(on.mean()) * (s[-1] - s[0]) / 1000.0

    def _green(self, xz: np.ndarray) -> np.ndarray:
        from driftmaps.geometry.aerial_ground import leafiness

        return leafiness(self.ground.sample_at(xz, RES_M))

    def read_small(self, s, xz, left, half) -> RoadFit | None:
        """A small street between its curbs: the photo is no witness there (trees, parked cars),
        and it has no lines. None where the scan shows too little. Where the map has it beside
        the asphalt it is read there."""
        if self.scan is None:
            return None
        rows = np.arange(s[0], s[-1] + 1e-6, street_curbs.ROW_M)
        p, n = (np.stack([np.interp(rows, s, v[:, k]) for k in (0, 1)], axis=1)
                for v in (xz, left))  # fmt: skip
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        move = street_curbs.beside_the_map(self.scan, p, n, np.interp(rows, s, half), self._green)
        if move is None:
            return self._read_small(s, xz, left, half)
        move = np.interp(s, rows, move)
        if self._other_road(xz, left, move, np.abs(move) > 3.0):
            return self._read_small(s, xz, left, half)
        self.stats["beside_km"] += (s[-1] - s[0]) / 1000.0
        fit = self._read_small(s, xz + left * move[:, None], left, half)
        if fit is None:
            yes = np.ones(len(s), bool)
            return RoadFit(np.array(half, float), move, yes, ~yes)
        fit.shift = fit.shift + move
        fit.edge_left, fit.edge_right = fit.edge_left + move, fit.edge_right - move
        return fit

    def _read_small(self, s, xz, left, half) -> RoadFit | None:
        rows = np.arange(s[0], s[-1] + 1e-6, 0.5)
        none = np.full(len(rows), np.nan)
        read = RoadRead(rows, none, none.copy(), np.zeros(len(rows), bool))
        yes, no = np.ones(len(s), bool), np.zeros(len(s), bool)
        self._lay_curbs(read, s, xz, left, half, yes, lawns=True)
        if min(read.curb_left.sum(), read.curb_right.sum()) * 0.5 < SMALL_SEEN_M:
            return None
        fit = fit_road(read, s, half, curbed=yes, oneway=no, clear=yes,
                       highway=["residential"] * len(s))  # fmt: skip
        if fit is not None:
            self._small_centre(fit, s, xz, left)
        return fit

    def _small_centre(self, fit: RoadFit, s, xz, left) -> None:
        """Its yellow centre line where one is seen; else it has none (`small_lines`)."""
        rows = np.arange(s[0], s[-1] + 1e-6, small_lines.ROW_M)
        mid = xz + left * fit.shift[:, None]
        p, n = (np.stack([np.interp(rows, s, v[:, k]) for k in (0, 1)], axis=1)
                for v in (mid, left))  # fmt: skip
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        at = (p[:, None] + n[:, None] * small_lines.ACROSS[None, :, None]).reshape(-1, 2)
        light = street_curbs.lights_along(self.scan, p, at.reshape(len(p), -1, 2))
        rgb = self.pixels(at)[:, :3].reshape(len(p), -1, 3)
        off, on = small_lines.centre_line(light, rgb)
        if on.any():
            keep = np.interp(0.5 * (s[:-1] + s[1:]), rows, on) > 0.5
            fit.lines.append(PaintLine("yellow", np.interp(s, rows, off), 0.12, keep, SEEN_ROLE))
            self.stats["small_lines_km"] += float(on.sum()) * small_lines.ROW_M / 1000.0

    def _other_road(self, xz, left, move, here) -> bool:
        """Whether another mapped road runs where this one's line would move to."""
        pts = np.asarray(self.roads, float).reshape(-1, 2)
        if len(pts):
            pts = pts[cKDTree(xz).query(pts, distance_upper_bound=60.0)[0] < 60.0]
        if len(pts):  # (its own way lies under it)
            pts = pts[cKDTree(xz).query(pts)[0] > 2.0]
        if not len(pts):
            return False
        d = cKDTree(pts).query((xz + left * move[:, None])[here])[0]
        return bool((d < OTHER_ROAD_M).mean() > 0.3)

    def fit_route(self, geo, urban, tags, highway, oneway, keep_out, along=None) -> None:
        """The route's model (`geo.model`) with the photo's width and place; `keep_out` (N,)
        distance to what may not move (bridge decks, roundabouts), metres; `along` (N,) whether
        it is driven the way the map's streets are drawn. (A deck whose curbs
        the laser scan has goes where they are: that is no photo of a bridge, which leans.)"""
        m = geo.model
        s, xz, left = m.s, m.centre[:, [0, 2]], m.left[:, [0, 2]]
        ok = np.array([h in FIT_CLASSES and _paved(t) for h, t in zip(highway, tags, strict=True)])
        lined = ok.copy()  # a bridge deck stays where it is, but has the photo's lines
        small = np.array([h in SMALL_CLASSES and _paved(t)
                          for h, t in zip(highway, tags, strict=True)])  # fmt: skip
        small &= self.scan is not None
        ok = (ok | small) & (keep_out > KEEP_OUT_M)
        free = np.clip((np.asarray(keep_out, float) - KEEP_OUT_M) / 30.0, 0.0, 1.0)
        # Where the route turns into another street each of the two is read on its own: read as
        # one, the wider street bulged into the other, and both lay beside their curbs.
        turns = route_turns(s, xz, self.route_nodes_s)
        for a, _, b in turns:  # (the curve is no wiggle)
            past = np.maximum(np.maximum(s[a] - s, s - s[b]) - TURN_CORNER_M, 0.0)
            free = free * np.clip(past / TURN_CORNER_M, 0.0, 1.0)
        level = free * straighten(xz, left)
        xz = xz + left * level[:, None]
        near = np.full(len(s), np.inf)
        if len(self.route_nodes_s):
            near = np.abs(s[:, None] - self.route_nodes_s[None, :]).min(axis=1)
        ow = np.asarray(oneway)
        # Read in stretches: against a one-way road as its own traffic sees it.
        against = ow < 0
        part = np.searchsorted([k for _, k, _ in turns], np.arange(len(s)), side="right")
        kind = against.astype(int) + 2 * small + 4 * part
        cuts = [0, *(np.flatnonzero(np.diff(kind)) + 1).tolist(), len(s)]
        bikes = bike_sides(tags, np.ones(len(s), bool) if along is None else along)
        fits = []
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            c = slice(a, b)
            f = None
            if small[a] and ok[c].any() and s[b - 1] - s[a] >= 25.0:
                f = self.read_small(s[c], xz[c], left[c], m.half_width[c])
            elif ok[c].any() and s[b - 1] - s[a] >= 25.0:
                f = self.read(s[c], xz[c], left[c], m.half_width[c], np.asarray(urban, bool)[c],
                              ow[c], (lined & (near > NODE_CLEAR_M))[c], highway[c],
                              bikes[c])  # fmt: skip
            fits.append((f, a, b))
        if all(f is None for f, _, _ in fits):
            geo.model = dataclasses.replace(m, centre=m.centre + m.left * level[:, None])
            return
        fit = _joined_fit(fits, m.half_width)
        deck = np.asarray(m.bridge, bool)
        if self.scan is not None:
            deck, read = _unread_decks(deck, fit)
            if read.any():  # (with what lies right beside it)
                read = np.abs(s[:, None] - s[read][None, :]).min(axis=1) <= KEEP_OUT_M
                ok |= read & lined & ~deck
        gone = s[~ok]
        w = np.ones(len(s))
        if len(gone):
            k = np.clip(np.searchsorted(gone, s), 0, len(gone) - 1)
            d = np.minimum(np.abs(gone[k] - s), np.abs(gone[np.maximum(k - 1, 0)] - s))
            u = np.clip(d / (30.0 if self.scan is None else SURE_EASE_M), 0.0, 1.0)
            w = u * u * (3 - 2 * u)
        half = m.half_width + w * (fit.half - m.half_width)
        half = _over_bridges(half, s, deck, w > 0.99)
        shift = fit.shift * w
        step = float(np.median(np.diff(s)))
        for c in cuts[1:-1]:  # two stretches read on their own meet without a step
            u = np.exp(-(((s - s[c]) / STEP_EASE_M) ** 2))
            for v in (half, shift):
                v += u * (gaussian_filter1d(v, 0.5 * STEP_EASE_M / step) - v)
        fit.half, fit.shift = half, shift
        fit.use &= lined
        self._used.append(xz[fit.use])
        fit.measured &= w > 0.5
        shift = shift + level
        shift = shift + free * straighten(m.centre[:, [0, 2]] + left * shift[:, None], left)
        far = np.minimum(s - s[0], s[-1] - s) < SIDES_END_M
        fit.half, fit.shift = half, shift
        fit.pin = ~ok & (deck | (keep_out <= KEEP_OUT_M))
        # Nothing across the curve is the street's edge, nor where its corners open out to it.
        round_it, clear = np.zeros(len(s), bool), ok.copy()
        for a, _, b in turns:
            round_it[a:b] = True
            clear &= (s < s[a] - TURN_CORNER_M) | (s > s[b] + TURN_CORNER_M)
        fit.edge_left = np.where(clear, fit.edge_left + level, np.nan)
        fit.edge_right = np.where(clear, fit.edge_right - level, np.nan)
        width, sure = _seen_width(fit)
        side = np.zeros(len(s))
        starts, stops = [0, *(b for _, _, b in turns)], [*(a for a, _, _ in turns), len(s)]
        for a, b in zip(starts, stops, strict=True):
            c, q = slice(a, b), s[a:b]
            r = np.linspace(q[0], q[-1], max(int(round((q[-1] - q[0]) / STREET_STEP_M)), 1) + 1)
            steady = steady_width(
                np.interp(r, q, width[c]), np.interp(r, q, sure[c]), STREET_STEP_M
            )
            half[c] = 0.5 * np.interp(q, r, steady)
            side[c] = middle_of(
                (m.centre[:, [0, 2]] + left * shift[:, None])[c], left[c], q, 2.0 * half[c],
                (fit.edge_left - shift)[c], (fit.edge_right + shift)[c], (far | fit.pin)[c],
                (a == 0, b == len(s)),
            )  # fmt: skip
        if turns:  # (along the curve from the one street to the other)
            whole, legs = shift + side, ~round_it
            half[round_it] = np.interp(s[round_it], s[legs], half[legs])
            side[round_it] = np.interp(s[round_it], s[legs], whole[legs]) - shift[round_it]
        fit.half = half
        fit.moved(side)
        shift = fit.shift
        geo.model = dataclasses.replace(
            m, half_width=half, centre=m.centre + m.left * shift[:, None]
        )
        self.route_fit = fit

    def _unbuilt_at(self, xz: np.ndarray) -> np.ndarray:
        """Which of the points `xz` lie at a road that was built after the photo."""
        xz = np.asarray(xz, float).reshape(-1, 2)
        pts = [p for p in self._site if len(p)]
        if not pts:
            return np.zeros(len(xz), bool)
        return cKDTree(np.concatenate(pts)).query(xz)[0] < SITE_NEAR_M

    def mouth(self, arm) -> Mouth | None:
        """The crosswalk and the stop line the photo shows on an `intersections.Arm`, in
        metres along its axis; None where it shows nothing of the road."""
        got = self.arm_strip(arm, BRICK_BEFORE_M)
        if got is None:
            return None
        px, t0 = got
        skip = int(round((BRICK_BEFORE_M - MOUTH_BEFORE_M) / COL_M))
        read = read_mouth(px[skip:])
        read.brick = read_brick(px)
        if read.brick is not None:
            read.rainbow = rainbow_walk(px, read.brick.row * COL_M)
            if read.rainbow is not None:
                read.rainbow = replace(read.rainbow, at=float(t0 + read.rainbow.at))
            read.brick.row = float(t0 + read.brick.row * COL_M)
        read.line = read_stop_line(
            px[skip:], first=int(round((MOUTH_BEFORE_M + 0.2) / COL_M)),
            whole=all(lg.oneway for lg in arm.legs),
        )  # fmt: skip
        t0 += skip * COL_M
        if read.line is not None and read.line.at is not None:
            read.line = replace(read.line, at=float(t0 + read.line.at))
        # Where the photo may be older than the road, only what it shows counts.
        beyond = arm.origin + arm.axis * (arm.clear_t + 10.0)
        if read.kind is None and self._unbuilt_at(beyond).any():
            return None
        for name in ("at", "stop"):
            v = getattr(read, name)
            if v is not None:
                setattr(read, name, float(t0 + v))
        return read

    def pixels(self, xz: np.ndarray) -> np.ndarray:
        """The photo's RGBN at (K, 2) places; NaN where it cannot be read. (Also beside a road
        it may be older than: what is measured there has to look like a road by itself.)"""
        # (an intersection's outline is read again and again on the same grid)
        key = hash(np.ascontiguousarray(xz).tobytes()) if len(xz) > PIXELS_MANY else None
        got = self._pixels.get(key) if key is not None else None
        if got is None:
            try:
                got = np.array(self.ground.sample_at(xz, RES_M), float)
            except AerialError:
                return np.full((len(xz), 4), np.nan)
            if key is not None:
                while len(self._pixels) > 3:
                    self._pixels.pop(next(iter(self._pixels)), None)
                self._pixels[key] = got
        return got.copy()

    def arm_strip(self, arm, before: float = 5.0) -> tuple[np.ndarray, float] | None:
        """The photo across the mouth of an `intersections.Arm`, every 0.1 m: rows away from
        the intersection, columns from the arriving side's curb to the other; and the distance
        of the first row along the arm's axis (`before` the crossed road's edge); None without a
        photo."""
        side = np.array([-arm.axis[1], arm.axis[0]])
        lat = []
        for lg in arm.legs:
            d = abs(lg.clear_s - lg.s0)
            p, _, n = lg.at(d)
            lat += [float((p + n * h - arm.origin) @ side) for h in (lg.half(d), -lg.half(d))]
        t = arm.clear_t - before + np.arange(0.0, 27.0 + before, COL_M)
        a = np.arange(min(lat), max(lat), COL_M)
        q = arm.origin + t[:, None, None] * arm.axis + a[None, :, None] * side
        try:
            px = self.ground.sample_at(q.reshape(-1, 2), RES_M).reshape(len(t), len(a), 4)
        except AerialError:
            return None
        return px, float(t[0])

    def median_read(self, strip) -> median_photo.MedianRead | None:
        """The median the photo shows along a `divided.Strip`, or None: not photographed, or
        no asphalt beside it (the road was built later)."""
        off = median_photo.offsets(float(strip.gap.max()) / 2.0 + median_photo.MARGIN_M + 3.0)
        at = strip.mid[:, None, :] + strip.left[:, None, :] * off[None, :, None]
        try:
            px = np.asarray(self.ground.sample_at(at.reshape(-1, 2), RES_M), np.float64)
        except AerialError:
            return None
        read = median_photo.follow(px.reshape(len(at), len(off), -1), off, strip.gap)
        there = np.isfinite(read.left).mean() > 0.3 and read.asphalt > median_photo.ASPHALT_MIN
        return read if there else None

    def brightness(self, xz: np.ndarray) -> np.ndarray:
        """How bright (0-1) the photo is at the points `xz`; NaN where it shows nothing."""
        try:
            px = np.asarray(self.ground.sample_at(np.asarray(xz, float), RES_M), np.float64)
        except AerialError:
            return np.full(len(xz), np.nan)
        return px[:, :3] @ np.array([0.30, 0.59, 0.11]) / 255.0

    def median_parts(self, poly, kind: str) -> list[tuple[object, str]]:
        """A median (`divided.median_kind` by its width) as the photo shows it: bright
        concrete, planted grass, or both along its length, or ("paved") no median at all but
        asphalt between two painted lines; unclear ground keeps `kind`."""
        import shapely

        x0, z0, x1, z1 = poly.bounds
        nx, nz = (int(np.ceil((b - a) / MEDIAN_CELL_M)) for a, b in ((x0, x1), (z0, z1)))
        if nx * nz > 4_000_000 or nx < 1 or nz < 1:
            return [(poly, kind)]
        gx, gz = np.meshgrid(x0 + (np.arange(nx) + 0.5) * MEDIAN_CELL_M,
                             z0 + (np.arange(nz) + 0.5) * MEDIAN_CELL_M)  # fmt: skip
        inner = poly.buffer(-0.35)
        inside = shapely.contains_xy(inner, gx, gz)
        if inside.sum() < 30:
            return [(poly, kind)]
        try:
            px = self.ground.sample_at(np.stack([gx[inside], gz[inside]], axis=1), RES_M) / 255.0
        except AerialError:
            return [(poly, kind)]
        rgb = px[:, :3]
        lum = rgb @ np.array([0.30, 0.59, 0.11])
        ndvi = (px[:, 3] - px[:, 0]) / (px[:, 3] + px[:, 0] + 1e-3)
        sat = (rgb.max(axis=1) - rgb.min(axis=1)) / (rgb.max(axis=1) + 1e-3)
        a = [np.zeros(gx.shape) for _ in range(4)]
        a[0][inside] = np.nan_to_num((lum > 0.60) & (ndvi < 0.07) & (sat < 0.21), nan=0.0)
        a[1][inside] = np.nan_to_num((ndvi > 0.09) | ((sat > 0.24) & (lum < 0.6)), nan=0.0)
        a[2][inside] = 1.0
        if self.known is not None:  # asphalt only beside roads the photo shows as built
            d, _ = self.known.query(np.stack([gx[inside], gz[inside]], axis=1))
            a[3][inside] = np.nan_to_num((lum < 0.56) & (ndvi < 0.07) & (sat < 0.21), nan=0.0) * (
                d < 14.0
            )
        site = self._unbuilt_at(np.stack([gx[inside], gz[inside]], axis=1))
        if site.mean() > 0.6:
            return [(poly, kind)]
        for v in (a[0], a[1], a[3]):
            v[inside] *= ~site
        k = max(1, int(round(MEDIAN_WINDOW_M / MEDIAN_CELL_M)))
        con, gra, n, asp = (uniform_filter(v, k, mode="constant") for v in a)
        n = np.maximum(n, 1e-9)
        concrete = (con / n > 0.45) & (con >= gra)
        grass = gra / n > 0.45
        share_c, share_g = concrete[inside].mean(), grass[inside].mean()
        paved = asp / n > 0.7
        share_p = paved[inside].mean()
        green = kind if kind != "raised_concrete" else "raised_grass"
        if share_c > 0.85:
            return [(poly, "raised_concrete")]
        if share_p > 0.85:
            return [(poly, "paved")]
        if share_c < 0.1 and share_p < 0.1:
            return [(poly, green if share_g > 0.6 else kind)]
        cell = 0.5 * MEDIAN_CELL_M + 1e-3
        room = shapely.contains_xy(poly.buffer(1.0), gx, gz)

        def area(mask):
            q = room & mask
            g = shapely.union_all(shapely.box(gx[q] - cell, gz[q] - cell, gx[q] + cell,
                                              gz[q] + cell))  # fmt: skip
            return g.buffer(1.5).buffer(-1.5).simplify(0.6)

        rest_kind = green if share_g > 0.1 else (
            "raised_concrete" if share_c > 0.1 and not site.any() else kind)  # fmt: skip
        out, rest = [], poly
        for mask, what in ((paved, "paved"), (concrete, "raised_concrete")):
            if mask[inside].mean() > 0.05:
                g = area(mask)
                out += [(p, what) for p in shapely.get_parts(rest.intersection(g))]
                rest = rest.difference(g)
        out += [(p, rest_kind) for p in shapely.get_parts(rest)]
        out = [(p, w) for p, w in out if p.geom_type == "Polygon" and p.area > 0.02]
        small = [p for p, _ in out if p.area < 4.0]
        if not small and len(out) <= 12:
            return out
        # Crumbs join the largest part they touch.
        big = [[p, w] for p, w in out if p.area >= 4.0]
        if not big or len(out) > 40:
            return [(poly, "raised_concrete" if share_c > share_g else rest_kind)]
        for p in small:
            i = int(np.argmin([p.distance(q) for q, _ in big]))
            big[i][0] = shapely.union_all([big[i][0], p.buffer(0.01, join_style="mitre")])
        return [(q, w) for g, w in big for q in shapely.get_parts(g) if q.geom_type == "Polygon"]

    # -- side roads --------------------------------------------------------------------------

    def fit_sides(self, raw: Sequence[dict], graph, route_tree, urban) -> None:
        """Sets `r["fit"]` and moves `r["xz"]` for every side road piece of `raw`
        (`network.build_network`), and the junction nodes (`graph.coords`) with them; `urban`
        is the `streetscape.UrbanContext`."""
        from driftmaps.geometry.network import side_road_width

        fits: list[RoadFit | None] = []
        geo, again, alone = [], [], {}
        if self.scan is not None:  # all at once: the blocks are read side by side
            near = [street_curbs.beside(np.asarray(r["xz"], float)) for r in raw
                    if graph.ways[int(r["ways"][0])].tags.get("highway")
                    in FIT_CLASSES | SMALL_CLASSES]  # fmt: skip
            if near:
                self.scan.load(shapely.union_all(near))
        for r in raw:
            xz = np.asarray(r["xz"], float)
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))])
            t = np.gradient(xz, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            left = np.stack([t[:, 1], -t[:, 0]], axis=1)
            tags = [graph.ways[w].tags for w in r["ways"].tolist()]
            bends = not any(x.get("junction") in ("roundabout", "circular") for x in tags)
            if bends and not any(r.get("deck", (False, False))):
                xz = r["xz"] = xz + left * straighten(xz, left)[:, None]
            geo.append((s, xz, t, left))
            hw = [x.get("highway", "") for x in tags]
            fit = None
            main = hw[len(hw) // 2] in FIT_CLASSES and _paved(tags[len(tags) // 2])
            if main and s[-1] < 25.0:  # a stub: as the road it belongs to (`_inherit`)
                half = 0.5 * np.array([side_road_width(x) for x in tags], float)
                no = np.zeros(len(s), bool)
                fit = RoadFit(half, np.zeros(len(s)), no, no.copy())
            elif main:
                half = 0.5 * _mean(np.array([side_road_width(x) for x in tags]), s, 15.0)
                mid = [tags[len(tags) // 2]] * len(s)
                curbed = np.zeros(len(s), bool)
                if urban is not None:
                    curbed = np.asarray(urban.urban(xz, mid, half, s), bool)
                ow = np.array([lanes_mod.is_oneway(x) for x in tags])
                ow = np.where(np.asarray(r["along"], bool), ow, -ow)
                near = min(NODE_CLEAR_M, 0.35 * s[-1])
                clear = np.ones(len(s), bool)
                if r["start"][0] in ("ring", "route", "road"):
                    clear &= s > near
                if r["end"][0] in ("ring", "route", "road"):
                    clear &= s < s[-1] - near
                bikes = bike_sides(tags, np.asarray(r["along"], bool))
                fit = self.read(s, xz, left, half, curbed, ow, clear, hw, bikes)
                alone[len(fits)] = (half, curbed, hw, bikes)
                if fit is not None and curbed.mean() > 0.5 and not ow.any():
                    again.append((len(fits), tags[len(tags) // 2].get("name"),
                                  (s, xz, left, half, np.zeros(len(s), bool), ow, clear, hw,
                                   bikes)))
                if fit is None:
                    no = np.zeros(len(s), bool)
                    fit = RoadFit(half.copy(), np.zeros(len(s)), no, no.copy())
            elif (hw[len(hw) // 2] in SMALL_CLASSES and _paved(tags[len(tags) // 2])
                  and s[-1] >= 25.0 and bends and not any(r.get("deck", (False, False)))
            ):  # fmt: skip
                half = 0.5 * _mean(np.array([side_road_width(x) for x in tags]), s, 15.0)
                fit = self.read_small(s, r["xz"], left, half)
                if fit is not None:
                    again.append((len(fits), tags[len(tags) // 2].get("name"),
                                  (s, r["xz"], left)))
            fits.append(fit)
        self._without_curbs(fits, again)
        self._lines_through(raw, fits, geo, alone, graph)
        self._meet(raw, fits, geo, graph, route_tree, graph.ring_nodes)
        pts = np.concatenate([np.zeros((0, 2)), *self._used])
        self.known = cKDTree(pts) if len(pts) else None

    def _lines_through(self, raw, fits, geo, alone, graph) -> None:
        """The painted lines of a street's short pieces between two junctions, too little of a
        street to tell its lines by (`alone`: how each was read): from the street read in one,
        through the junctions where only a turn lane or a side street leaves it."""
        ends = defaultdict(list)
        for k, r in enumerate(raw):
            for e, (kind, node) in ((0, r["start"]), (-1, r["end"])):
                if kind in ("ring", "route", "road"):
                    ends[node].append((k, e))
        ok = [k in alone and fits[k] is not None for k in range(len(raw))]
        split = [any(lanes_mod.is_oneway(graph.ways[w].tags) for w in r["ways"].tolist())
                 for r in raw]  # fmt: skip
        for chain in _streets(fits, geo, ends, split, ok):
            short = [k for k, _ in chain if fits[k].use.mean() < 0.5]
            if len(chain) < 2 or not short:
                continue
            first, xz, own, hw, bikes = [], [], [[], []], [], []
            for k, turned in chain:
                d = slice(None, None, -1) if turned else slice(None)
                first.append(sum(map(len, xz)))
                xz.append((geo[k][1] + geo[k][3] * fits[k].shift[:, None])[d])
                for to, v in zip(own, alone[k][:2], strict=True):
                    to.append(np.asarray(v)[d])
                hw += list(alone[k][2])[d]
                b = alone[k][3][d]  # (turned: its left is this line's right)
                bikes.append(b[:, ::-1] if d.step == -1 else b)
            xz = np.concatenate(xz)
            step = np.linalg.norm(np.diff(xz, axis=0), axis=1)
            at = np.concatenate([[0.0], np.cumsum(np.maximum(step, 1e-3))])  # (may be one point)
            n = max(int(round(at[-1])), 1) + 1
            s = np.linspace(0.0, at[-1], n)
            line = np.stack([np.interp(s, at, xz[:, i]) for i in (0, 1)], axis=1)
            line = gaussian_filter1d(line, THROUGH_EASE, axis=0, mode="nearest")
            t = np.gradient(line, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
            left = np.stack([t[:, 1], -t[:, 0]], axis=1)
            half = np.interp(s, at, np.concatenate(own[0]))
            curbed = np.interp(s, at, np.concatenate(own[1]).astype(float)) > 0.5
            near = np.round(np.interp(s, at, np.arange(len(at)))).astype(int)
            clear = np.minimum(s, s[-1] - s) > NODE_CLEAR_M
            for (k, turned), a in zip(chain[1:], first[1:], strict=True):
                kind, node = raw[k]["end" if turned else "start"]
                here = {q for q, _ in ends[node]} - {q for q, _ in chain}
                minor = kind == "road" and all(
                    graph.ways[int(raw[q]["ways"][0])].tags.get("highway", "").endswith(
                        ("_link", "service")) for q in here)  # fmt: skip
                clear &= np.abs(s - at[a]) > (THROUGH_CLEAR_M if minor else NODE_CLEAR_M)
            whole = self.read(s, line, left, half, curbed, np.zeros(n), clear,
                              [hw[i] for i in near], np.concatenate(bikes)[near])  # fmt: skip
            if whole is None:
                continue
            for k in short:
                if _take_lines(fits[k], geo[k], whole, line, left):
                    self.stats["through_km"] += float(geo[k][0][-1]) / 1000.0

    def _without_curbs(self, fits, again) -> None:
        """Finds the streets without curbs and reads the larger ones once more as such (`again`:
        which of `fits`, the street's name, how it was read): all of one by its name, or it would
        change at a side street."""
        streets = defaultdict(lambda: np.zeros(3))
        for k, name, how in again:
            if fits[k].beside is not None:
                walks = self._walks_along(fits[k], *how[:3])
                streets[name or k] += [*fits[k].beside, walks * how[0][-1]]
        for k, name, how in again:
            curb, lawn, walk = streets[name or k] if (name or k) in streets else (1.0, 0.0, 0.0)
            most = NO_CURB if walk <= NO_CURB_WALK * lawn else NO_CURB_SURE
            if lawn < NO_CURB_M or curb > most * lawn:
                continue
            fit = self.read(*how) if len(how) > 3 else fits[k]  # (a small one ends there as read)
            if fit is not None:
                fits[k], fit.no_curb = fit, True
                self.stats["no_curb_km"] += how[0][-1] / 1000.0

    def _walks_along(self, fit: RoadFit, s, xz, left) -> float:
        """Share of a street with a surveyed sidewalk beside it."""
        if self.walks is None or self.walks.concrete.tree is None:
            return 0.0
        mid = xz + left * fit.shift[:, None]
        on = self.walks.concrete.sides(mid, left, fit.half, (False, False))
        return float(np.mean(on[0] | on[1]))

    def _meet(self, raw, fits, geo, graph, route_tree, ring_nodes) -> None:
        ends = defaultdict(list)
        for k, r in enumerate(raw):
            for e, (kind, node) in ((0, r["start"]), (-1, r["end"])):
                if kind in ("ring", "route", "road"):
                    ends[node].append((k, e))
        _inherit(fits, geo, ends)
        move: dict[int, np.ndarray] = {}
        for node, legs in ends.items():
            if node in ring_nodes:
                move[node] = np.zeros(2)
                continue
            rows, rhs, far = [], [], [4.0]
            p = np.asarray(graph.coords[node], float)
            if self.route_move is not None and node in graph.route_nodes and route_tree is not None:
                d, i = route_tree.query(p)
                mv = self.route_move[i]
                if d < 12.0:
                    nrm = self.route_left[i]
                    rows.append(10.0 * nrm)
                    rhs.append(10.0 * float(mv @ nrm))
                    far.append(abs(float(mv @ nrm)))
            for k, e in legs:
                f = fits[k]
                if f is not None and f.measured[e]:
                    rows.append(geo[k][3][e])
                    rhs.append(float(f.shift[e]))
                    far.append(abs(float(f.shift[e])))
            m = np.zeros(2)
            if rows:
                a = np.array(rows + [[0.15, 0.0], [0.0, 0.15]])  # pulled gently to the map
                m = np.linalg.lstsq(a, np.array(rhs + [0.0, 0.0]), rcond=None)[0]
                size = float(np.linalg.norm(m))
                m *= min(1.0, max(far) / max(size, 1e-9))
            move[node] = m
            graph.coords[node] = p + m
        # The two pieces of one street meet with one width (not a street and its two halves).
        split = [any(lanes_mod.is_oneway(graph.ways[w].tags) for w in r["ways"].tolist())
                 for r in raw]  # fmt: skip
        for legs in ends.values():
            for a in range(len(legs)):
                for b in range(a + 1, len(legs)):
                    (ka, ea), (kb, eb) = legs[a], legs[b]
                    fa, fb = fits[ka], fits[kb]
                    if fa is None or fb is None or ka == kb:
                        continue
                    if abs(float(geo[ka][2][ea] @ geo[kb][2][eb])) < 0.93:
                        continue
                    if split[ka] != split[kb]:
                        two, half = ((kb, eb), (ka, ea)) if split[ka] else ((ka, ea), (kb, eb))
                        _open_out(fits, geo, two, half)
                        continue
                    if abs(fa.half[ea] - fb.half[eb]) > 3.0:
                        continue
                    mid = 0.5 * (fa.half[ea] + fb.half[eb])
                    for f, k, e in ((fa, ka, ea), (fb, kb, eb)):
                        s = geo[k][0]
                        f.half += (mid - f.half[e]) * _ease(np.abs(s - s[e]), 0.4 * s[-1])
        for k, r in enumerate(raw):
            s, xz, _, left = geo[k]
            f = fits[k]
            if f is not None:
                self._used.append(xz[f.use])
            off = np.zeros_like(xz) if f is None else left * f.shift[:, None]
            for e, (kind, node) in ((0, r["start"]), (-1, r["end"])):
                target = None
                if kind in ("ring", "route", "road"):
                    target = move[node]
                elif r.get("deck", (False, False))[e]:
                    target = np.zeros(2)
                if target is None:
                    continue
                off = off + (target - off[e]) * _ease(np.abs(s - s[e]), 0.45 * s[-1])[:, None]
            r["fit"] = f
            if np.any(np.abs(off) > 1e-6):
                now = xz + off
                if not any(r.get("deck", (False, False))):
                    now = now + left * straighten(now, left)[:, None]
                r["xz"] = now
            if f is not None:  # its lines went with it: they run along its edges
                f.shift = np.einsum("ij,ij->i", off, left)
        self._steady_streets(raw, fits, geo, ends, split)

    def _steady_streets(self, raw, fits, geo, ends, split) -> None:
        """One width per street, through its junctions, and its middle between its curbs."""
        ok = [f is not None and not any(r.get("deck", (False, False)))
              for f, r in zip(fits, raw, strict=True)]  # fmt: skip
        for chain in _streets(fits, geo, ends, split, ok):
            seen, weight, at, way = [], [], [], []
            for k, turned in chain:
                f, s = fits[k], geo[k][0]
                w, m = _seen_width(f)
                n = max(int(round((s[-1] - s[0]) / STREET_STEP_M)), 1) + 1
                r = np.linspace(s[0], s[-1], n)
                w, m = np.interp(r, s, w), np.interp(r, s, m)
                if turned:
                    w, m = w[::-1], m[::-1]
                t = np.stack([np.interp(r, s, geo[k][2][:, i]) for i in (0, 1)])
                way.append(np.arctan2(*(-t[:, ::-1] if turned else t)))
                at.append((sum(map(len, seen)), n))
                seen.append(w)
                weight.append(m)
            seen, weight = np.concatenate(seen), np.concatenate(weight)
            width = steady_width(seen, weight, STREET_STEP_M)
            width = wider_in_bends(width, seen, weight, np.concatenate(way), STREET_STEP_M)
            for (k, turned), (a, n) in zip(chain, at, strict=True):
                f, s, left = fits[k], geo[k][0], geo[k][3]
                w = width[a : a + n][::-1] if turned else width[a : a + n]
                w = np.interp(s, np.linspace(s[0], s[-1], n), w)
                f.half = 0.5 * w
                if f.edge_left is None:
                    continue
                near = np.minimum(s - s[0], s[-1] - s) < SIDES_END_M
                side = middle_of(raw[k]["xz"], left, s, w, f.edge_left - f.shift,
                                 f.edge_right + f.shift, near)  # fmt: skip
                raw[k]["xz"] = raw[k]["xz"] + left * side[:, None]
                f.moved(side)


def _seen_width(fit: RoadFit) -> tuple[np.ndarray, np.ndarray]:
    """(width, how sure (0-1)) per station: as seen between both edges, else as fitted."""
    width, sure = 2.0 * fit.half, np.full(len(fit.half), UNSEEN)
    if fit.edge_left is not None:
        both = np.isfinite(fit.edge_left) & np.isfinite(fit.edge_right)
        width = np.where(both, fit.edge_left + fit.edge_right, width)
        sure = np.where(both, 1.0, sure)
    if fit.pin is not None:
        width, sure = np.where(fit.pin, 2.0 * fit.half, width), np.where(fit.pin, PINNED, sure)
    return width, sure


def _along_yellow(fit: RoadFit, s: np.ndarray, oneway: np.ndarray, move: np.ndarray) -> np.ndarray:
    """`move` (N,) of a line to read a road along, where it has a long yellow centre line that
    one's instead: an edge half hidden by trees sways beside the road, its paint does not."""
    at, free = np.full(len(s), np.nan), np.asarray(oneway) == 0
    lines = [ln for ln in fit.lines if ln.colour == "yellow"]
    for ln in sorted(lines, key=lambda ln: -np.sum(ln.keep)):
        there = np.zeros(len(s), bool)
        there[:-1] |= ln.keep
        there[1:] |= ln.keep
        there &= np.isfinite(ln.offset)
        if there.sum() * np.median(np.diff(s)) >= SURE_YELLOW_M:
            at = np.where(np.isnan(at) & there & free, fit.shift + ln.offset, at)
    at = _fill(at, s, LINE_HOLD_M)
    there = np.isfinite(at)
    return _mean(np.where(there, at, move), s, SPINE_EASE_M) if there.any() else move


def _middle_line(fit: RoadFit, s: np.ndarray, xz: np.ndarray, left: np.ndarray) -> np.ndarray:
    """How far to the left of `xz` (N, 2) the middle of the fitted road runs, as a smooth line."""
    width, sure = _seen_width(fit)
    r = np.linspace(s[0], s[-1], max(int(round((s[-1] - s[0]) / STREET_STEP_M)), 1) + 1)
    width = steady_width(np.interp(r, s, width), np.interp(r, s, sure), STREET_STEP_M)
    width = np.interp(s, r, width)
    return fit.shift + middle_of(
        xz + left * fit.shift[:, None], left, s, width, fit.edge_left - fit.shift,
        fit.edge_right + fit.shift, np.zeros(len(s), bool))  # fmt: skip


def _streets(fits, geo, ends, split, ok) -> list[list[tuple[int, bool]]]:
    """The pieces that run on into one another as one street: [(piece, turned round), ...]."""
    pairs = []
    for legs in ends.values():
        for i, (ka, ea) in enumerate(legs):
            for kb, eb in legs[i + 1 :]:
                if ka == kb or not (ok[ka] and ok[kb]) or split[ka] or split[kb]:
                    continue
                out = 1.0 if (ea == 0) == (eb == 0) else -1.0
                dot = -out * float(geo[ka][2][ea] @ geo[kb][2][eb])
                if dot > 0.93 and abs(fits[ka].half[ea] - fits[kb].half[eb]) < 1.5:
                    pairs.append((dot, (ka, ea), (kb, eb)))
    joined: dict[tuple[int, int], tuple[int, int]] = {}
    for _, a, b in sorted(pairs, reverse=True):
        if a not in joined and b not in joined:
            joined[a], joined[b] = b, a
    out, done = [], set()
    # (from the ends of chains first, then what is left: circles)
    starts = [(k, 0) for k in range(len(fits)) if (k, 0) not in joined]
    starts += [(k, -1) for k in range(len(fits)) if (k, -1) not in joined]
    starts += [(k, 0) for k in range(len(fits))]
    for k, e in starts:
        if k in done or not ok[k]:
            continue
        chain = []
        while k not in done:
            done.add(k)
            chain.append((k, e == -1))
            nxt = joined.get((k, -1 if e == 0 else 0))
            if nxt is None:
                break
            k, e = nxt
        out.append(chain)
    return out


def _unread_decks(deck: np.ndarray, fit: RoadFit) -> tuple[np.ndarray, np.ndarray]:
    """(the bridges of `deck` whose curbs are not seen, those whose curbs are): (N,) each. Both
    have to be seen on most of a bridge, steadily: a railing seen here and there is no curb."""
    seen = np.zeros(len(deck), bool)
    if fit.edge_left is not None:
        width = fit.edge_left + fit.edge_right
        runs, n = label(deck)
        for q in range(1, n + 1):
            w = width[runs == q]
            have = np.isfinite(w)
            if have.mean() >= DECK_SEEN and np.ptp(np.percentile(w[have], (10, 90))) < DECK_EVEN_M:
                seen |= runs == q
    return deck & ~seen, seen


def _over_bridges(half: np.ndarray, s: np.ndarray, deck: np.ndarray, sure: np.ndarray):
    """`half` with every bridge as wide as the road before and behind it (at `sure` stations,
    `DECK_SIDE_M` from the deck at most); a bridge with only one such side stays as it is."""
    out = half.copy()
    runs, n = label(deck)
    for q in range(1, n + 1):
        a, b = np.flatnonzero(runs == q)[[0, -1]]
        before = np.flatnonzero(sure[:a] & (s[:a] > s[a] - DECK_SIDE_M))
        behind = b + 1 + np.flatnonzero(sure[b + 1:] & (s[b + 1:] < s[b] + DECK_SIDE_M))
        if len(before) and len(behind):
            i, j = before[-1], behind[0]
            out[i:j + 1] = np.interp(s[i:j + 1], [s[i], s[j]], [half[i], half[j]])
    return out


def _open_out(fits, geo, two: tuple[int, int], half: tuple[int, int]) -> None:
    """A street (`two`: piece, end) that splits around an island: its outer curbs run straight
    on, so each half starts as wide as reaches them, until its own width does."""
    (k, e), (q, eq) = two, half
    f, axis = fits[q], geo[k][2][e]
    s, xz, _, left = geo[q]
    v = xz + left * f.shift[:, None] - (xz[eq] + left[eq] * f.shift[eq])
    reach = fits[k].half[e] - np.abs(v[:, 0] * axis[1] - v[:, 1] * axis[0])
    wider = (reach > f.half) & (np.abs(s - s[eq]) < SPLIT_M)
    order = np.arange(len(s)) if eq == 0 else np.arange(len(s))[::-1]
    on = order[np.cumprod(wider[order]).astype(bool)]  # from the split, without a gap
    f.half[on] = reach[on]
    f.pin = np.zeros(len(s), bool)
    f.pin[on] = True


def _inherit(fits, geo, ends) -> None:
    """Short pieces between two junctions, where the photo shows no edges of their own, take
    width and place from the pieces of the same street they continue."""
    at = defaultdict(dict)
    for legs in ends.values():
        for k, e in legs:
            at[k][e] = [leg for leg in legs if leg[0] != k]
    for _ in range(3):  # (a chain of them)
        found = []
        for k, f in enumerate(fits):
            if f is None or f.measured.any() or geo[k][0][-1] > INHERIT_M:
                continue
            got = {}
            for e, legs in at[k].items():
                for q, eq in legs:
                    g = fits[q]
                    dot = float(geo[k][2][e] @ geo[q][2][eq])
                    if g is None or not g.measured[eq] or abs(dot) < 0.95:
                        continue
                    if abs(g.half[eq] - f.half[e]) < 2.5:
                        side = np.sign(float(geo[k][3][e] @ geo[q][3][eq]))
                        got[e] = (float(g.half[eq]), side * float(g.shift[eq]))
            if got:
                found.append((k, got.get(0) or got[-1], got.get(-1) or got[0]))
        for k, a, b in found:
            s = geo[k][0]
            u = s / max(s[-1], 1e-6)
            f = fits[k]
            f.half = a[0] + (b[0] - a[0]) * u
            f.shift = a[1] + (b[1] - a[1]) * u
            f.measured = np.ones(len(s), bool)


def straighten(xz: np.ndarray, left: np.ndarray) -> np.ndarray:
    """How far (N,), to the left, each station of a road's middle line `xz` (N, 2) has to move
    to undo the wiggles of the map's points: 30 cm beside the road is enough to bend a straight
    street. Real bends stay (a cubic follows them, and what it cannot follow is left alone),
    and so do both ends."""
    n = len(xz)
    total = np.zeros(n)
    ends = np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 15.0, 0.0, 1.0)
    for window in WIGGLE_WINDOWS:
        window = min(window, n - (n + 1) % 2)
        if window < 15:
            break
        now = xz + left * total[:, None]
        d = np.einsum("ij,ij->i", savgol_filter(now, window, 3, axis=0) - now, left)
        w = np.clip((WIGGLE_MOST_M + 0.4 - np.abs(d)) / 0.4, 0.0, 1.0)
        w = gaussian_filter1d(minimum_filter1d(w, 21), 6.0)
        total += d * w * ends
    return total


def _ease(d: np.ndarray, reach: float) -> np.ndarray:
    """1 at d = 0, 0 beyond 25 m (or `reach`), smooth."""
    u = np.clip(1.0 - d / max(min(FADE_M, reach), 1.0), 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _paved(tags: Mapping[str, str]) -> bool:
    return tags.get("surface", "asphalt") in ("asphalt", "paved", "concrete", "chipseal")
