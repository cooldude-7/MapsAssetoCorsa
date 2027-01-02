"""The last look at one road's painted lines (`lanes.PaintLine`), wherever they come from (the
rules, the aerial photo, or both): a driver sees whole lines, one where there should be one.

`tidy_lines`, in this order:
- the pale gutter along a curb, read as a second line outside a bike lane's, is no line, nor is the
  curb itself;
- of two white lines closer than `DOUBLE_M` the one that runs on is painted, not both;
- a broken lane line stays broken: a solid piece between two dashes is worn paint, a crack or
  a queue of cars (solid lines lead up to a junction, and none is in the way there);
- a line too near the curb for a lane beside it (an edge or bike lane line) is broken only on
  the last metres before a junction;
- where a turn lane begins the yellow line moves over in a taper, not in a step (at a junction it
  stops on one side and starts again on the other);
- so does a lane line that swings aside within a few metres;
- a worn piece of a solid yellow line is solid too;
- a line hidden for a while (cars, trees) goes on, unless a junction lies in between;
- where one line takes over from another a little to the side, the two meet;
- a line keeps to the asphalt where the road narrows.

`clear_of_lines` / `clear_of_islands` leave out what a turn lane's own line or a raised island
replaces."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import shapely
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from driftmaps.geometry.lanes import PaintLine

__all__ = ["clear_of_islands", "clear_of_lines", "keep_centre", "painted_runs", "tidy_lines"]

DASH_JOIN_M = 13.0  # dashes (3 m line, at most 9 m gap) this near belong to one line
DOUBLE_M = 1.0  # two white lines this close are one (the least bike lane is 1.2 m)
YELLOW_ROOM_M = 1.0  # no white line this near a yellow one
GUTTER_M, BIKE_M = 1.0, 2.6  # from the curb; from that "line" to the bike lane's
CURB_M = 0.35
DASH_M = 5.5  # a longer painted piece is a solid line
NARROW_M = 2.3  # no lane is narrower: two broken lines closer than this are one
LANE_M = 2.9  # room beside a line that is a driving lane (less: a bike lane or a buffer)
GAP_M = 65.0  # a line hidden for this long goes on
MEET_M = 0.7  # ... if it is seen again this near to where it was heading
NODE_M = 8.0
EASE_M = 15.0
STUB_M = 9.0
BROKEN_EDGE_M = 40.0
WORN_M = 60.0  # a passing zone on a country road is longer
EDGE_M, OUT_M = 0.1, 0.6  # asphalt left beside a line; a line farther out than this is none
STEP_M = 1.5  # a line that jumps this far aside is still the same one
TWIN_M = 0.5  # the two halves of a double yellow line
CENTRE_STEP_M = 2.5  # ... and there is only one centre line
STEEP = 0.3  # sideways per metre along the road: a step, not a line that leans
TAPER = 10.0  # metres along the road for each metre the yellow line moves over
TAPER_M = (10.0, 45.0)
KINK_M, KINK_LEN_M = 0.8, 6.0  # no line between two lanes moves this far aside in this length
POCKET_M = 1.0  # the yellow line this far to the left (as driven) makes room for a turn lane
LOST_M = 12.0  # a two-way road's yellow line may be missing for less than this
CROSSING_M = 45.0  # ... or than this, where another street crosses or joins
NEAR_M = 40.0  # ... and goes on from another piece this near
STREET_M = 12.0  # no taper this near another street: the turn lane ends at its stop line


def painted_runs(keep: np.ndarray, s: np.ndarray, gap_m: float = DASH_JOIN_M):
    """[first, last) segments of the painted stretches, joined over gaps of up to `gap_m`."""
    i = np.flatnonzero(keep)
    if not len(i):
        return []
    cut = np.flatnonzero(s[i[1:]] - s[i[:-1] + 1] > gap_m)
    first = i[np.concatenate([[0], cut + 1])]
    last = i[np.concatenate([cut, [len(i) - 1]])] + 1
    return list(zip(first.tolist(), last.tolist(), strict=True))


def _extent(p: PaintLine, s: np.ndarray) -> np.ndarray:
    """(N - 1,) the segments along which the line runs, the gaps between dashes included."""
    out = np.zeros(len(p.keep), bool)
    for a, b in painted_runs(p.keep, s):
        out[a:b] = True
    return out


def tidy_lines(
    lines: Sequence[PaintLine],
    s: np.ndarray,
    half: np.ndarray,
    curbed: np.ndarray,
    oneway: np.ndarray,
    nodes: Sequence[float] = (),
    streets: Sequence[float] | None = None,
) -> list[PaintLine]:
    """`lines` of a road with stations `s` (N,), asphalt half widths `half`, `curbed` and
    `oneway` per station; `nodes`: the stations where other roads join it, `streets`: those of
    them that are more than a driveway (all of them if not given)."""
    s = np.asarray(s, np.float64)
    out = [
        dataclasses.replace(p, offset=np.array(p.offset, np.float64), keep=np.array(p.keep, bool))
        for p in lines
    ]
    if len(s) < 3 or not out:
        return out
    half, nodes = np.asarray(half, np.float64), np.sort(np.asarray(nodes, np.float64))
    _no_gutter(out, s, half, np.asarray(curbed, bool))
    _one_of_two(out, s)
    _stay_broken(out, s, half, np.asarray(oneway))
    _solid_edge(out, s, half)
    streets = nodes if streets is None else np.asarray(streets, np.float64)
    _taper_centre(out, s, streets)
    _solid_centre(out, s)
    out = _go_on(out, s, nodes)
    _meet(out, s)
    _one_rhythm(out, s)
    _inside(out, half)
    _no_stubs(out, s)
    _meet(out, s)  # where a stub lay between the two
    _no_kinks(out, s, streets)
    _inside(out, half)
    return [p for p in out if p.keep.any()]


def keep_centre(
    lines: Sequence[PaintLine], rule: Sequence[PaintLine], s: np.ndarray,
    streets: Sequence[float] = (),
) -> list[PaintLine]:  # fmt: skip
    """`lines` with the yellow line of a two-way road wherever the `rule` has one but the photo
    shows none (trees, shadows, worn paint): from one seen piece to the next. A short gap at
    one of the `streets` (their stations) is the intersection's."""
    s = np.asarray(s, np.float64)
    centre = [p for p in rule if p.colour == "yellow" and p.role == "centre" and p.keep.any()]
    out = list(lines)
    if not centre or len(s) < 3:
        return out
    yellow = [(p, _extent(p, s)) for p in lines if p.colour == "yellow"]
    want = np.any([_extent(p, s) for p in centre], axis=0)
    have = np.any([e for _, e in yellow], axis=0) if yellow else np.zeros(len(s) - 1, bool)
    middle = np.mean([p.offset for p in centre], axis=0)
    w = 21  # the rule's own small steps, spread over about 20 m
    base = middle.copy()
    for a, b in painted_runs(want, s, 3.0):
        run = np.pad(middle[a : b + 1], w // 2, mode="edge")
        base[a : b + 1] = np.convolve(run, np.full(w, 1 / w), "valid")

    def beside(at: int, end: int) -> float | None:
        """How far the yellow line nearest to segment `at` lies from the rule's."""
        if not (0 <= at < len(have)) or abs(s[at] - s[end]) > NEAR_M:
            return None
        k = at if at >= end else at + 1
        off = [p.offset[k] - base[k] for p, e in yellow if e[at]]
        return float(np.mean(off)) if np.ptp(off) < 2 * TWIN_M else float(min(off, key=abs))

    new = []
    for a, b in painted_runs(want & ~have, s, 3.0):
        at = [x for x in streets if s[a] - NODE_M < x < s[b] + NODE_M]
        if s[b] - s[a] < (CROSSING_M if at else LOST_M):
            continue
        before, after = np.flatnonzero(have[:a]), np.flatnonzero(have[b:])
        ends = [beside(int(before[-1]), a) if len(before) else None,
                beside(int(after[0]) + b, b) if len(after) else None]  # fmt: skip
        seen = [e for e in ends if e is not None]
        first, last = (e if e is not None else (seen[0] if seen else 0.0) for e in ends)
        if abs(last - first) > 1.5 / TAPER * (s[b] - s[a]):
            continue  # a turn lane begins or ends somewhere here
        move = np.interp(s, [s[a], s[b]], [first, last])
        span = np.zeros(len(s) - 1, bool)
        span[a:b] = True
        new += [dataclasses.replace(p, offset=np.asarray(p.offset) - middle + base + move,
                                    keep=p.keep & span) for p in centre]  # fmt: skip
    for y in new:  # what was read as lane lines right beside it is the line itself, or a crack
        close = _extent(y, s)
        for i, p in enumerate(out):
            if p.colour == "white":
                on = close & (np.abs(p.offset - y.offset)[:-1] < NARROW_M)
                out[i] = dataclasses.replace(p, keep=p.keep & ~on)
    return [p for p in [*out, *new] if p.keep.any()]


def _whites(lines: Sequence[PaintLine]) -> list[PaintLine]:
    return [p for p in lines if p.colour == "white"]


def _no_gutter(lines: list[PaintLine], s: np.ndarray, half: np.ndarray, curbed: np.ndarray):
    for p in _whites(lines):
        if p.role == "edge":
            continue
        side = np.sign(p.offset)
        beside = curbed & (half - np.abs(p.offset) < GUTTER_M)
        inner = np.zeros(len(s) - 1, bool)
        for q in _whites(lines):
            if q is not p:
                d = side * (p.offset - q.offset)
                inner |= _extent(q, s) & ((d > 0.0) & (d < BIKE_M))[:-1]
        p.keep &= ~(inner & beside[:-1])
        # A "line" against the curb itself is the curb, or a bridge's bright parapet.
        room = np.where(curbed, half - np.abs(p.offset), np.inf)[:-1]
        for a, b in painted_runs(p.keep & (room < GUTTER_M + 0.1), s, 3.0):
            if s[b] - s[a] > STUB_M and np.mean(room[a:b] < CURB_M) > 0.5:
                p.keep[a:b] = False


def _broken(p: PaintLine, s: np.ndarray) -> np.ndarray:
    """(N - 1,) the stretches where the line is mostly gaps."""
    out = np.zeros(len(p.keep), bool)
    for a, b in painted_runs(p.keep, s):
        out[a:b] = p.keep[a:b].mean() < 0.65 and s[b] - s[a] > 2 * DASH_M
    return out


def _one_of_two(lines: list[PaintLine], s: np.ndarray) -> None:
    ds = np.diff(s)
    whites = _whites(lines)
    for p in whites:  # a turn lane's first dash on the yellow line it leaves
        for y in (q for q in lines if q.colour == "yellow"):
            p.keep &= ~(_extent(y, s) & (np.abs(p.offset - y.offset)[:-1] < YELLOW_ROOM_M))
    for k, p in enumerate(whites):
        for q in whites[k + 1 :]:
            apart = np.abs(p.offset - q.offset)[:-1]
            both = _extent(p, s) & _extent(q, s)
            both &= (apart < DOUBLE_M) | ((apart < NARROW_M) & _broken(p, s) & _broken(q, s))
            for a, b in painted_runs(both, s, 3.0):
                length = []
                for x in (p, q):  # the line that goes on is the real one
                    run = next((r for r in painted_runs(x.keep, s) if r[0] < b and r[1] > a), None)
                    length.append(0.0 if run is None else s[run[1]] - s[run[0]])
                paint = [float(ds[a:b][x.keep[a:b]].sum()) for x in (p, q)]
                first = length[0] > length[1] or (length[0] == length[1] and paint[0] >= paint[1])
                (q if first else p).keep[a:b] = False


def _room(p: PaintLine, lines: Sequence[PaintLine], s, half, a: int, b: int) -> float:
    """The narrower of the two lanes beside a line, along segments a..b."""
    left, right = (half - p.offset)[a:b], (half + p.offset)[a:b]
    for q in lines:
        if q is p or q.colour == "green":
            continue
        on = _extent(q, s)[a:b]
        d = (q.offset - p.offset)[a:b]
        left = np.where(on & (d > 0.3), np.minimum(left, d), left)
        right = np.where(on & (d < -0.3), np.minimum(right, -d), right)
    return float(min(np.median(left), np.median(right)))


def _broken_between(p: PaintLine, s: np.ndarray, first, last) -> None:
    """Dashes from the one at `first` to the one at `last` ([a, b) segments), evenly."""
    a, b = float(s[first[0]]), float(s[last[0]])
    line = float(np.clip(np.median([s[i1] - s[i0] for i0, i1 in (first, last)]), 2.0, 3.5))
    count = max(1, int(round((b - a) / 9.0)))
    step = (b - a) / count
    mid = 0.5 * (s[:-1] + s[1:])
    span = slice(first[1], last[0])
    p.keep[span] = (((mid - a) % step) < line)[span]


def _stay_broken(lines: list[PaintLine], s: np.ndarray, half: np.ndarray, one: np.ndarray) -> None:
    for p in _whites(lines):
        for a, b in painted_runs(p.keep, s):
            pieces = [(a + i, a + j) for i, j in painted_runs(p.keep[a:b], s[a : b + 1], 0.1)]
            size = np.array([s[j] - s[i] for i, j in pieces])
            dash = np.flatnonzero(size <= DASH_M)
            if len(dash) < 2:
                continue
            first, last = int(dash[0]), int(dash[-1])
            # One way: behind a junction too, only what leads up to the next one is solid.
            if len(dash) > 2 and one[a:b].min() == one[a:b].max() != 0:
                first, last = (0, last) if one[a] > 0 else (first, len(pieces) - 1)
            solid = [k for k in range(first, last + 1) if size[k] > DASH_M]
            if not solid:
                continue
            i0, i1 = pieces[first][0], pieces[last][1]
            share = size[solid].sum() / max(float(s[i1] - s[i0]), 1e-6)
            if (share > 0.5 and not one[i0:i1].all()) or _room(p, lines, s, half, i0, i1) < LANE_M:
                continue
            for k in solid:
                (i, j), end = pieces[k], int(np.searchsorted(s, s[pieces[k][0]] + 3.0))
                before = pieces[dash[dash < k][-1]] if (dash < k).any() else (i, end)
                start = int(np.searchsorted(s, s[j] - 3.0))
                after = pieces[dash[dash > k][0]] if (dash > k).any() else (start, j)
                _broken_between(p, s, before, after)


def _solid_edge(lines: list[PaintLine], s: np.ndarray, half: np.ndarray) -> None:
    dashed = []  # the stretches of dashes, of all lines
    for p in _whites(lines):
        beside = (half - np.abs(p.offset))[:-1] < NARROW_M
        for a, b in painted_runs(p.keep & beside, s):
            pieces = [(a + i, a + j) for i, j in painted_runs(p.keep[a:b], s[a : b + 1], 0.1)]
            solid = [(i, j) for i, j in pieces if s[j] - s[i] > 2 * DASH_M]
            edges = [a, *(k for piece in solid for k in piece), b]
            dashed += [(p, i, j) for i, j in zip(edges[::2], edges[1::2], strict=True) if j > i]
    chain: list[tuple[PaintLine, int, int]] = []

    def close() -> None:
        if chain and s[chain[-1][2]] - s[chain[0][1]] > BROKEN_EDGE_M:
            for (p, i, _), nxt in zip(chain, [*chain[1:], None], strict=True):
                p.keep[i : nxt[1] if nxt else chain[-1][2]] = True
        chain.clear()

    for side in (1.0, -1.0):  # one line can carry on another's dashes
        for p, i, j in sorted((d for d in dashed if d[0].offset[d[1]] * side > 0),
                              key=lambda d: d[1]):  # fmt: skip
            if chain:
                q, _, end = chain[-1]
                aside = abs(q.offset[min(end, i)] - p.offset[i])
                if not (-1.0 < s[i] - s[end] <= DASH_JOIN_M and aside < MEET_M):
                    close()
            chain.append((p, i, j))
        close()


def _steps(p: PaintLine, s: np.ndarray) -> np.ndarray:
    """(N - 1,) the segments in which the line would cross the lane in a slash."""
    return np.abs(np.diff(p.offset)) > STEEP * np.maximum(np.diff(s), 1e-6)


def _taper_centre(lines: list[PaintLine], s: np.ndarray, streets: np.ndarray) -> None:
    for p in lines:
        if p.colour != "yellow" or p.role != "centre":
            continue
        for a, b in painted_runs(p.keep, s):
            at = a + np.flatnonzero(_steps(p, s)[a:b])
            mid = 0.5 * (s[at] + s[at + 1])
            if len(streets) and len(at):
                far = np.abs(streets[None, :] - mid[:, None]).min(axis=1) > STREET_M
            else:
                far = np.ones(len(at), bool)
            # ... unless no turn lane ends there: it is the next junction's that begins.
            far |= (p.offset[at] < POCKET_M) & (p.offset[at + 1] > -POCKET_M)
            cuts = [a, *(at[~far] + 1).tolist(), b + 1]  # stations; a step at a street stays one
            p.keep[at[~far]] = False
            for u, v in zip(cuts[:-1], cuts[1:], strict=True):
                k = np.arange(u, v)
                here = at[(at >= u) & (at + 1 < v)]
                if not len(here):
                    continue
                _move_over(p, s, k, here)
                p.keep[here] = True


def _move_over(p: PaintLine, s: np.ndarray, k: np.ndarray, here: np.ndarray) -> None:
    """The line's shift in the segments `here` of its stations `k`, as a taper."""
    # A mean over the taper's length: two steps close together make one taper.
    old = np.array(p.offset[k])
    shift = np.abs(old[here + 1 - k[0]] - old[here - k[0]])
    shift = np.array([shift[(s[here] > s[i] - 5.0) & (s[here] < s[i] + 5.0)].sum() for i in here])
    wide = float(np.clip(TAPER * shift.max(), *TAPER_M))
    t = np.arange(s[k[0]] - wide, s[k[-1]] + wide, 0.5)
    level = np.interp(t, s[k], old)
    mean = uniform_filter1d(level, max(int(round(wide / 0.5)), 1), mode="nearest")
    gap = np.abs(s[k][:, None] - 0.5 * (s[here] + s[here + 1])[None, :]).min(axis=1)
    p.offset[k] = np.where(gap <= 0.5 * wide, np.interp(s[k], t, mean), old)


def _no_kinks(lines: list[PaintLine], s: np.ndarray, streets: np.ndarray) -> None:
    """A line between two lanes that swings aside within a car's length or two does it in a
    taper; a yellow one not at a street, where a turn lane ends."""
    for p in lines:
        if p.role not in ("lane", "centre") or p.colour not in ("white", "yellow"):
            continue
        for a, b in painted_runs(p.keep, s):
            k = np.arange(a, b + 1)
            off = p.offset[k]
            ahead = np.minimum(np.searchsorted(s[k], s[k] + KINK_LEN_M), len(k) - 1)
            bad = np.abs(off[ahead] - off) > KINK_M
            if p.colour == "yellow" and len(streets):
                bad &= np.abs(streets[None, :] - s[k][:, None]).min(axis=1) > STREET_M
            if not bad.any():
                continue
            in_kink = np.zeros(len(k), bool)
            for i in np.flatnonzero(bad):
                in_kink[i : ahead[i] + 1] = True
            moves = np.abs(np.diff(off)) > 0.02
            here = k[:-1][in_kink[:-1] & in_kink[1:] & moves]
            if len(here):
                _move_over(p, s, k, here)


def _solid_centre(lines: list[PaintLine], s: np.ndarray) -> None:
    for p in lines:
        if p.colour != "yellow":
            continue
        for a, b in painted_runs(p.keep, s):
            pieces = [(a + i, a + j) for i, j in painted_runs(p.keep[a:b], s[a : b + 1], 0.1)]
            solid = [(i, j) for i, j in pieces if s[j] - s[i] > 2 * DASH_M]
            if sum(s[j] - s[i] for i, j in solid) < 0.5 * (s[b] - s[a]):
                continue
            edges = [a, *(k for piece in solid for k in piece), b]
            for i, j in zip(edges[::2], edges[1::2], strict=True):  # between the solid pieces
                if s[j] - s[i] <= WORN_M and not _steps(p, s)[i:j].any():
                    p.keep[i:j] = True


def _go_on(lines: list[PaintLine], s: np.ndarray, nodes: np.ndarray) -> list[PaintLine]:
    ends = [(p, a, b) for p in lines if p.colour != "green" for a, b in painted_runs(p.keep, s)]
    solid = {}
    for p, a, b in ends:
        for which, c in (("end", slice(max(a, b - 30), b)), ("start", slice(a, min(b, a + 30)))):
            solid[id(p), a, which] = p.keep[c].mean() > 0.75
    taken: set[tuple[int, int]] = set()
    out = list(lines)
    for p, a, b in sorted(ends, key=lambda e: e[2]):
        best = None
        for q, c, d in ends:
            gap = s[c] - s[b]
            if q.colour != p.colour or q.role != p.role or not 0.0 < gap <= GAP_M:
                continue
            if gap <= DASH_JOIN_M or (id(q), c) in taken:
                continue
            if min(s[b] - s[a], s[d] - s[c]) < 0.5 * gap:  # too little line to go by
                continue
            near = np.searchsorted(nodes, [s[b] - NODE_M, s[c] + NODE_M])
            if near[0] != near[1]:
                continue
            # Where both were heading, half way.
            i, j = max(a, b - 25), min(d, c + 25)
            slope = [(o[v] - o[u]) / max(s[v] - s[u], 1.0) for o, u, v in
                     ((p.offset, i, b), (q.offset, c, j))]  # fmt: skip
            slope = np.clip(slope, -0.03, 0.03)
            miss = abs(p.offset[b] + slope[0] * gap / 2 - q.offset[c] + slope[1] * gap / 2)
            miss = min(miss, abs(p.offset[b] - q.offset[c]))
            if miss <= MEET_M and (best is None or miss < best[0]):
                best = (miss, q, c)
        if best is None:
            continue
        _, q, c = best
        k = np.arange(b, c + 1)
        way = np.interp(s[k], [s[b], s[c]], [p.offset[b], q.offset[c]])
        others = [r for r in lines if r is not p and r is not q and r.colour != "green"]
        if any((np.abs(r.offset[k] - way)[:-1] < DOUBLE_M)[r.keep[b:c]].any() for r in others
               if not (r.colour == p.colour == "yellow")):  # fmt: skip
            continue
        taken.add((id(q), c))
        new = PaintLine(p.colour, np.array(p.offset), p.width, np.zeros(len(s) - 1, bool), p.role)
        new.offset[k] = way
        new.offset[:b], new.offset[c + 1 :] = p.offset[b], q.offset[c]
        if solid[id(p), a, "end"] and solid[id(q), c, "start"]:
            new.keep[b:c] = True
        else:  # from the last dash to the next one
            u = painted_runs(p.keep[a:b], s[a : b + 1], 0.1)[-1]
            v = painted_runs(q.keep[c:], s[c:], 0.1)[0]
            first, last = (a + u[0], a + u[1]), (c + v[0], c + v[1])
            if s[first[1]] - s[first[0]] > DASH_M:
                first = (first[1] - 3, first[1])
            _broken_between(new, s, first, last)
        out.append(new)
    return out


def _meet(lines: list[PaintLine], s: np.ndarray) -> None:
    """One line's end and the next one's start, a step aside, both led half way. A double
    yellow line goes as one."""
    runs = [(p, a, b) for p in lines if p.colour != "green" for a, b in painted_runs(p.keep, s)]

    def twin(p: PaintLine, k: int, near: slice) -> PaintLine | None:
        return next((r for r in lines if r is not p and p.colour == r.colour == "yellow"
                     and abs(r.offset[k] - p.offset[k]) < TWIN_M and r.keep[near].any()), None)

    found = []
    for p, a, b in runs:
        for q, c, d in runs:
            if p is q or q.colour != p.colour or abs(s[c] - s[b]) > DASH_JOIN_M:
                continue
            p2, q2 = twin(p, b, slice(max(b - 3, a), b)), twin(q, c, slice(c, min(c + 3, d)))
            p2, q2 = None if p2 is q else p2, None if q2 is p else q2
            step = q.offset[c] - p.offset[b]
            step += 0.0 if q2 is None else 0.5 * (q2.offset[c] - q.offset[c])
            step -= 0.0 if p2 is None else 0.5 * (p2.offset[b] - p.offset[b])
            most = CENTRE_STEP_M if p.colour == "yellow" else STEP_M
            if not 0.05 < abs(step) <= most or d <= b:
                continue
            taken = False
            for r in lines:
                aside = float(r.offset[b] - p.offset[b])
                if any(r is x for x in (p, q, p2, q2)) or not abs(aside) < abs(step):
                    continue
                if r.colour == p.colour or aside * step > 0:
                    taken |= bool(r.keep[max(b - 3, 0) : c + 3].any())
            if not taken:
                found.append((step, (p, a, b), (q, d, c)))
    moves: dict[tuple, tuple] = {}  # an end goes to the nearest start (or to a pair's middle)
    for step, one, two in sorted(found, key=lambda f: abs(f[0])):
        ends = [((id(x), far, at), x, by) for (x, far, at), by in ((one, step), (two, -step))]
        if all(abs(moves.get(k, (x, by))[1] - by) < 0.01 for k, x, by in ends):
            moves.update({k: (x, by) for k, x, by in ends})
    for (_, far, at), (p, by) in moves.items():
        by = 0.5 * by
        reach = min(max(EASE_M, 30.0 * abs(by)), max(abs(s[far] - s[at]), 1.0))
        behind = (s - s[at]) * np.sign(s[far] - s[at])
        t = np.clip(1.0 - behind / reach, 0.0, 1.0)
        here = np.zeros(len(s), bool)
        here[min(far, at) : max(far, at) + 1] = True
        beyond = behind < 0
        p.offset += by * np.where(here | (beyond & (behind > -3.0)), t * t * (3 - 2 * t), 0.0)


def _one_rhythm(lines: list[PaintLine], s: np.ndarray) -> None:
    """Where one broken line takes over from another, two dashes can almost touch: one goes."""
    whites = _whites(lines)
    pieces = [(p, a, b) for p in whites for a, b in painted_runs(p.keep, s, 0.1)]
    starts = np.array([s[a] for _, a, _ in pieces])
    ends = np.array([s[b] for _, _, b in pieces])
    for p, a, b in pieces:
        if s[b] - s[a] > DASH_M or not p.keep[a:b].all():
            continue
        # (only the pieces that begin or end within 3 m: all pairs took seconds on a long road)
        for j in np.nonzero((np.abs(starts - s[b]) < 3.0) | (np.abs(s[a] - ends) < 3.0))[0]:
            q, c, d = pieces[j]
            if q is p or not q.keep[c:d].any():
                continue
            if abs(q.offset[c] - p.offset[a]) < MEET_M and s[d] - s[c] >= s[b] - s[a]:
                p.keep[a:b] = False
                break


def _inside(lines: list[PaintLine], half: np.ndarray) -> None:
    for p in lines:
        room = np.maximum(half - 0.5 * p.width - EDGE_M, 0.0)
        far = np.abs(p.offset) - room > OUT_M
        p.keep &= ~(far[:-1] | far[1:])
        p.offset[:] = np.clip(p.offset, -room, room)


def _no_stubs(lines: list[PaintLine], s: np.ndarray) -> None:
    """No scrap of a line on its own."""
    for p in lines:
        if p.colour == "green":
            continue
        for a, b in painted_runs(p.keep, s):
            # (two "dashes" on their own are arrows)
            if s[b] - s[a] >= STUB_M and np.diff(s)[a:b][p.keep[a:b]].sum() >= STUB_M - 1.0:
                continue
            if min(s[a] - s[0], s[-1] - s[b]) < DASH_JOIN_M:
                continue  # it may go on along the next road
            c = slice(max(a - 12, 0), b + 12)
            joins = any(
                q is not p and q.colour == p.colour
                and (q.keep[c] & (np.abs(q.offset[:-1][c] - p.offset[a]) < MEET_M)).any()
                for q in lines
            )  # fmt: skip
            if not joins:
                p.keep[a:b] = False


def clear_of_lines(
    lines: Sequence[PaintLine], xz: np.ndarray, left: np.ndarray, others: shapely.Geometry
) -> list[PaintLine]:
    """`lines` of a road (stations `xz`, unit vectors `left`) without the white pieces that run
    along the lines `others`, painted already."""
    if others.is_empty:
        return list(lines)
    shapely.prepare(others)  # (many points against one big shape: seconds instead of a minute)
    out = []
    for p in lines:
        if p.colour == "white":
            at = xz + left * np.asarray(p.offset)[:, None]
            near = shapely.dwithin(others, shapely.points(0.5 * (at[:-1] + at[1:])), DOUBLE_M)
            p = dataclasses.replace(p, keep=np.asarray(p.keep, bool) & ~near)
        out.append(p)
    return [p for p in out if p.keep.any()]


WAY_LEAST_M, WAY_PAST_M = 2.4, 15.0  # a lane between a line and a median; so far past its end


def white_beside_medians(
    lines: Sequence[PaintLine],
    s: np.ndarray,
    xz: np.ndarray,
    left: np.ndarray,
    medians: Sequence[shapely.Geometry],
) -> list[PaintLine]:
    """`lines` where a yellow one with a whole lane between it and a raised median is white: both
    its sides go the same way, the other way begins behind the median (OTM Book 11). Worn white
    paint looks yellow from the air. Also a little past the median's ends, up to a stop line."""
    yellow = [k for k, p in enumerate(lines) if p.colour == "yellow" and p.keep.any()]
    if not yellow or len(s) < 2:
        return list(lines)
    near = shapely.LineString(xz).buffer(25.0)
    spans = []
    for g in medians:
        if g.geom_type != "Polygon" or not g.intersects(near):
            continue
        q = shapely.get_coordinates(shapely.segmentize(g.exterior, 1.0))
        k = cKDTree(xz).query(q)[1]
        off = np.sum((q - xz[k]) * left[k], axis=1)
        ahead = np.abs(np.sum((q - xz[k]) * np.stack([-left[k][:, 1], left[k][:, 0]], 1), axis=1))
        if (on := ahead < 2.0).sum() >= 4:  # (beside the road, not past its end)
            spans.append((s[k][on].min(), s[k][on].max(), off[on].min(), off[on].max()))
    if not spans:
        return list(lines)
    mid, out = 0.5 * (s[:-1] + s[1:]), list(lines)
    for k in yellow:
        p = lines[k]
        o = 0.5 * (p.offset[:-1] + p.offset[1:])
        if any(np.median(np.abs(lines[j].offset - p.offset)) < DOUBLE_M for j in yellow if j != k):
            continue  # (a double line does part two ways)
        white = np.zeros(len(mid), bool)
        for a, b, lo, hi in spans:
            beside = (o < lo - WAY_LEAST_M) | (o > hi + WAY_LEAST_M)
            if (beside & (mid >= a) & (mid <= b)).sum() > 0.5 * ((mid >= a) & (mid <= b)).sum():
                white |= beside & (mid > a - WAY_PAST_M) & (mid < b + WAY_PAST_M)
        if (white & p.keep).any():
            out[k] = dataclasses.replace(p, keep=p.keep & ~white)
            out.append(dataclasses.replace(p, colour="white", role="lane", keep=p.keep & white))
    return [p for p in out if p.keep.any()]


def clear_of_islands(
    lines: Sequence[PaintLine],
    s: np.ndarray,
    xz: np.ndarray,
    left: np.ndarray,
    islands: shapely.Geometry,
) -> list[PaintLine]:
    """`lines` without what lies under a raised island. A line along an island's edge was the
    curb itself, seen from the air: all of it goes, not only the hidden pieces."""
    if islands.is_empty:
        return list(lines)
    shapely.prepare(islands)  # (as above)
    out = []
    for p in lines:
        at = xz + left * np.asarray(p.offset)[:, None]
        mid = shapely.points(0.5 * (at[:-1] + at[1:]))
        under = np.asarray(p.keep, bool) & shapely.dwithin(islands, mid, 0.5 * p.width + 0.02)
        if under.any():
            keep = np.asarray(p.keep, bool) & ~under
            for a, b in painted_runs(p.keep, np.asarray(s, np.float64)):
                beside = shapely.dwithin(islands, mid[a:b], 0.45)
                if under[a:b].any() and beside.mean() > 0.5:
                    keep[a:b] = False
            p = dataclasses.replace(p, keep=keep)
        out.append(p)
    return [p for p in out if p.keep.any()]
