"""The outline of an intersection's asphalt, drawn onto the edge the aerial photo shows.

The outline as built (roads of a width, corners of a radius) is within a few metres of the real
one. Every half metre along it the photo is read across: where the ground stops looking like
this road's asphalt is the real edge. The moves are then smoothed along the outline, so a parked
car or a shadow pulls nothing and no kink can come of it; where the photo shows no edge (trees, a
paved lot next to it) the outline goes on between the places where it does."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import shapely
from scipy.ndimage import (
    binary_opening,
    label,
    maximum_filter1d,
    median_filter,
    uniform_filter1d,
)

from driftmaps.geometry import walk_ends
from driftmaps.geometry.aerial_ground import leafiness
from driftmaps.geometry.clip import only_areas
from driftmaps.geometry.corner_photo import like_road_here
from driftmaps.geometry.curb_line import as_laid
from driftmaps.geometry.curb_scan import Patch, curbness, steps

ALONG_M = 0.5
HAIR_M = 0.12
ACROSS_M = 0.15
REACH_M = 4.0  # the real edge is this near the built one
FULL_M, NONE_M = 30.0, 46.0  # how far from the middle of a big intersection the edges move ...
SMALL_M = (16.0, 36.0)  # ... and of a small one
INSIDE_M = 3.3
AVERAGE_M = 2.5
SURE = 0.75  # as much of a profile agrees with one edge
UNCLEAR = 0.5  # ... and with this little it says nothing
PHOTO_CELLS = 20.0  # so many cells of the photo weigh as much as one sure curb of the scan
PHOTO_BESIDE_SCAN = 0.15  # the photo's part where there is a scan
PASSED = 1.5  # to lie behind a curb that the scan has
CURB_SURE = 0.2
HOLE_AT = np.arange(-3.0, 0.5, 0.3)  # metres across: a parked car
HOLE_BESIDE_M = 1.5
ISLAND_LESS = 0.6
NOTCH_WIDE_M, NOTCH_DEEP_M = 2.0, 0.45  # (a square corner is 0.41 "deep")
NOTCH_MOST_M2 = 1.5  # bigger: a lane that tapers off, the tip of the grass between two roads
AGAIN_M = 0.3  # edges that moved more are measured again from where they are ...
TIMES = 6  # ... this often at most, and that time counts which fits best
WRONG_M, BETTER_M2 = (0.3, 2.0), 0.5
CURB_TOP_M = 0.22  # the step is the curb's face, its top is behind it
SCAN_REACH_M = 5.5
SHIFT_COST = 0.15  # per step of `ACROSS_M` sideways within `ALONG_M`
PULLS = 8  # rounds in which the curve is drawn to where it misses a curb (`as_laid`)
HOME_COST = 0.015  # per metre from the edge as built
HOLD = 0.02  # against moving a curb without a reason
HOLD_END = 30.0  # ... and where the intersection ends
VERGE_BESIDE, VERGE_PAST_M = 0.35, 0.5
VERGE_M, ALONGSIDE = 1.6, 0.12  # an edge this near a verge, and hardly turning from it
BARE_LONG_M, BARE_IN_M = 30.0, (6.0, 3.5)  # a side without a curb: looked at so far along, inside
CURBED, BARE_SEEN = 0.45, 0.3  # shares of it with a curb (at most), with the ground's edge
# A sidewalk level with the road, from where the lawn behind it begins: itself, the road.
WALK_STRIP_M, WALK_ROAD_M = (-1.7, -0.4), (-4.4, -3.0)
WALK_PALER, WALK_LEVEL_M = 1.05, 0.5
# A banked road: looked at so far before a place; it falls that evenly, and by more than a
# crowned one does over half a metre.
BANK_M, BANK_EVEN_M, BANK_LEAST_M, BANK_MOST_M = (0.7, 2.2), 0.015, 0.015, 0.04
DITCH_M = 2.2  # from the edge of the asphalt to a ditch's far bank; no lane is that narrow
SAME_M, UNSURE, GRASS_NEAR = 0.45, 0.1, 0.15
VERGE_BACK_M, VERGE_ON_M, STRAIGHT = 10.0, 30.0, 0.97  # (cosine: 14 degrees)
SOFT = 0.5
ROAD_IN_M, ROAD_LONG_M = (2.5, 5.5), 15.0  # what the road itself looks like, for comparison
PALE, PALE_SURE = 0.6, 0.4  # concrete level with the road: weighs less than a curb's step
TURN_WITHIN_M, TURN = 4.0, 0.82  # (cosine: 35 degrees over 8 m)
PALE_WIDE_M, PALE_STEP, PALE_LEAF = (0.25, 1.1), (0.1, 0.24), 0.13
VERGE_WIDE_M, VERGE_LIGHT = (1.0, 1.9), 1.15
# So many `ACROSS_M` sideways within `ALONG_M`; the second (50 degrees: a corner that juts out)
# only if the first leaves something wrong.
STEEP, STEEP_COST = (2, 4), 0.06
MISSED = 0.4
FAINT, FAINT_LONG_M, FAINT_STEP_M = 0.12, 6.0, 0.35  # a low curb, seen so far without a jump
FREE_LONG_M = 5.0
# A lowered curb, how far behind it the grass is, and the degrees a smooth curb turns in 1 m.
RAMP_LONG_M, RAMP_FROM_M, RAMP_TURN = 8.0, 0.8, 30.0
# A curb this clear right at the outline, for so long and with no other so far inside it; the road
# that far inside is no brighter than elsewhere.
FIRM, FIRM_LONG_M, FIRM_ALONE_M = 0.75, 4.0, 0.7
FIRM_ROAD_M, FIRM_LIGHT = (2.0, 3.0), 1.15
GRASS_LEAST = 1.05  # a lawn is that much brighter than most of the road, wherever it lies
LOST_M, GRASS_AHEAD_M = 3.0, 0.9
WALK_LIGHT, WALK_SEEN, WALK_WIDE_M = 1.3, 1.2, 0.75
# A wall, looked at from so far before its foot to so far behind: it is that tall, and the ground
# rises that much over the metre and more before it.
WALL_FROM_M, WALL_STEP_M, WALL_RISE_M = -2.0, (-0.3, 0.6), 1.5
WALL_TALL_M, WALL_RISES_M = 0.16, 0.015
# A line along the road: its distance from the edge, how far beside it the ground is darker again,
# by how much, and over what length.
LINE_WITHIN_M, LINE_SIDE_M, LINE_LIGHT, LINE_LONG_M, LINE_STEP_M = 2.5, 0.45, 1.1, 4.0, 0.15
LINE_JUMP_M, LINE_ON_M = 0.4, 8.0
LANE_HALF_M, LANE_IN_M, LANE_LONG_M = (4.0, 5.0), (1.3, 3.5), 12.0
OPEN_LANE_M = 1.5
OPEN_M = 9.0  # an edge with more road this close behind it is a median's


@dataclass
class Edge:
    """Points along one ring of the outline, their outward normals and moves in metres."""

    ring: np.ndarray
    normal: np.ndarray
    seen: np.ndarray  # where the photo has the edge, along `normal`; NaN unsure
    move: np.ndarray
    soft: np.ndarray  # where that is no curb, but where grass begins
    grassy: np.ndarray  # where the ground just inside the outline is grass: that is no road
    missed: np.ndarray | None = None  # where nothing was `seen`: a clear edge farther off
    near: np.ndarray | float = 1.0  # 0-1: how much it counts so far from the intersection

    @property
    def wrong(self) -> float:
        """Metres off, over the length of the ring (m2), beyond what is noise. Where nothing is
        seen, as far as it would have to move between its neighbours: not seeing it is no fit."""
        off = np.where(np.isfinite(self.seen), self.seen, self.move)
        if self.missed is not None:
            off = np.where(np.isfinite(self.seen) | np.isnan(self.missed), off, self.missed)
        off = np.clip(np.abs(off) - WRONG_M[0], 0.0, WRONG_M[1])
        return float((off * self.near).sum()) * ALONG_M

LANE_CURB_M = 1.3  # a clear curb may be so much nearer to the middle of the street


def middles(streets, disc: shapely.Geometry) -> shapely.Geometry | None:
    """The part of the `streets` ((N, 2) their middle, (N,) half width) within `disc` that is
    road whatever the corners do. A wide one may have parking bays, which end at a corner."""
    out = []
    for xz, half in streets:
        line = shapely.LineString(xz)
        if not line.intersects(disc):
            continue
        near = shapely.dwithin(shapely.points(xz), disc, 0.0)
        half = float(np.median(np.asarray(half)[near] if near.any() else half))
        in_m = np.interp(half, LANE_HALF_M, LANE_IN_M)
        if half - in_m > 0.5:
            out.append(line.intersection(disc).buffer(half - in_m, cap_style="flat"))
    if not out:
        return None
    lanes = shapely.union_all(out)
    shapely.prepare(lanes)
    return lanes


def open_lanes(lanes, disc: shapely.Geometry) -> shapely.Geometry | None:
    """The same for small `lanes`, which a car always gets through: a strip of one car's width."""
    out = [shapely.LineString(xz).intersection(disc).buffer(
               min(OPEN_LANE_M, 0.8 * float(np.median(half))), cap_style="flat")
           for xz, half in lanes if shapely.LineString(xz).intersects(disc)]  # fmt: skip
    return shapely.union_all(out) if out else None


def _room(p, normal, strip: shapely.Geometry, reach: float) -> np.ndarray:
    """(N,) how far the edge `p` can move inward before it is on the `strip`; inf: never is."""
    ray = shapely.linestrings(np.stack([p, p - reach * normal], axis=1))
    far = shapely.distance(shapely.points(p), shapely.intersection(ray, strip))
    return np.where(np.isfinite(far), far, np.inf)


def _normals(p: np.ndarray, poly: shapely.Polygon) -> np.ndarray:
    t = np.roll(p, -3, axis=0) - np.roll(p, 3, axis=0)
    t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    inside = shapely.contains_xy(poly, *(p + 0.4 * n).T).mean() > 0.5
    return -n if inside else n


def _back_home(p: np.ndarray, normal: np.ndarray, first: shapely.Geometry, reach: float):
    """(N,) how far from `p` along `normal` the outline `first`, or line, runs; NaN where it
    does not."""
    ray = shapely.linestrings(np.stack([p - reach * normal, p + reach * normal], axis=1))
    cut = shapely.intersection(ray, first.boundary if first.area else first)
    at, k = shapely.get_coordinates(cut, return_index=True)
    out = np.full(len(p), np.nan)
    d = ((at - p[k]) * normal[k]).sum(axis=1)
    for i in np.argsort(-np.abs(d)):  # (the nearest comes last)
        out[k[i]] = d[i]
    return out


def best_path(score: np.ndarray, most: int = 1, cost: float | None = None) -> np.ndarray:
    """The column per row of `score` (N, K), rows round a closed ring, that together score most
    while the column changes by at most `most` from row to row, each change at a price. So the edge
    moves sideways no faster than a real curb does: past a parked car there is no time to swing
    out to its side and back."""
    n, k = score.shape
    twice = np.concatenate([score, score])
    came = np.zeros((2 * n, k), np.int8)
    total = twice[0].copy()
    wide, by = np.full(k + 2 * most, -np.inf), np.arange(-most, most + 1)
    price = (SHIFT_COST if cost is None else cost) * np.abs(by)[:, None]
    take = np.arange(k)[None] + by[:, None] + most
    for r in range(1, 2 * n):
        wide[most : most + k] = total
        from_ = wide[take] - price
        step = from_.argmax(axis=0)
        came[r] = step - most
        total = from_[step, np.arange(k)] + twice[r]
    at = np.empty(2 * n, int)
    at[-1] = int(total.argmax())
    for r in range(2 * n - 1, 0, -1):
        at[r - 1] = at[r] + came[r, at[r]]
    half = n // 2  # (the middle: its ends know what comes before and after)
    return np.roll(at[half : half + n], half)


def read_edges(
    sample: Callable[[np.ndarray], np.ndarray] | None, asphalt: shapely.Geometry, centre,
    behind_m: float, full_m: float = FULL_M, none_m: float = NONE_M, scan: Patch | None = None,
    first: shapely.Geometry | None = None, verges: shapely.Geometry | None = None,
    steep: int = 2, lanes: shapely.Geometry | None = None, ends: np.ndarray | None = None,
    open_: shapely.Geometry | None = None, theirs: shapely.Geometry | None = None,
) -> list[Edge]:  # fmt: skip
    """The outer edges of the `asphalt` round `centre` and how far each has to move.
    `behind_m`: gutter and curb, which the photo's edge includes and the asphalt does not.
    Up to `full_m` from the centre an edge moves all the way, from `none_m` on not at all.
    `first`: the asphalt before it was moved at all; where nothing is seen its edge counts.
    `scan`: the laser's ground there; its curbs count, the photo helps where it has none.
    `verges`: where edges without a curb were seen along the road; built from that, they stay.
    `steep`: how fast the real edge may leave the built one (`best_path`), with a `scan`.
    `lanes`: the middle of the streets (`middles`), which no curb crosses for a few metres.
    `ends`: of the painted crosswalks (`walk_ends`): the curb is right behind them.
    `open_`: the middle of small lanes (`open_lanes`): however bright their concrete and the
    leaves on it are, no edge moves on to it, which would shut the lane.
    `theirs`: what is read from another intersection, and does not move here."""
    centre = np.asarray(centre, float)
    alike = _alike_grid(sample, asphalt, centre, full_m, none_m) if sample is not None else None
    if alike is None and scan is None:
        return []
    reach = REACH_M if scan is None else SCAN_REACH_M
    across = np.arange(-reach, reach + 0.5 * ACROSS_M, ACROSS_M)
    out = []
    for poly in shapely.get_parts(asphalt):
        if poly.geom_type != "Polygon" or poly.length < 20.0:
            continue
        ring = shapely.LineString(poly.exterior.coords)
        n = int(ring.length / ALONG_M)
        p = shapely.get_coordinates(
            shapely.line_interpolate_point(ring, np.arange(n) * ring.length / n)
        )
        normal = _normals(p, poly)
        far = np.hypot(*(p - centre).T)
        # A median's edge, or a road's cut end, is not the curb.
        ray = shapely.linestrings(np.stack([p + 0.3 * normal, p + OPEN_M * normal], axis=1))
        shut = shapely.intersects(asphalt, ray) | (far > none_m)
        score, seen, sure = np.zeros((n, len(across))), np.full(n, np.nan), np.zeros(n)
        if alike is not None:
            score, seen, sure = _by_photo(alike, p, normal, centre, none_m, across, shut)
            seen -= behind_m
        if scan is not None:
            # A car leaves a hole in the scan, and in the photo its side looks like the edge.
            hole = np.isnan(scan.heights(p[:, None] + normal[:, None] * HOLE_AT[None, :, None]))
            score *= PHOTO_BESIDE_SCAN * ~_wider(hole.any(axis=1))[:, None]
            rise = steps(scan.heights, p, normal, across, _along)
            curb = curb_of_road(rise, ACROSS_M)
            curb[shut] = 0.0
            pale = _pale_edge(scan, sample, p, normal, across)
            pale[shut | ~_corner(normal)] = 0.0
            passed = behind_curb(rise)
            pale *= 1.0 - np.minimum(3.0 * passed, 1.0)  # (a sidewalk behind planted beds)
            score += np.maximum(curb, PALE * pale) - PASSED * passed
        if (sure > 0.0).sum() * ALONG_M < 8.0 and scan is None:
            continue
        known, verge = np.zeros(n, bool), np.full(n, np.nan)
        soft, grassy = np.zeros(n, bool), np.zeros(n, bool)
        outside = np.zeros(score.shape, bool)
        if verges is not None and not verges.is_empty:
            verge = _back_home(p, normal, verges, VERGE_M)
            turn = np.abs(np.roll(verge, -2) - np.roll(verge, 2)) / (4 * ALONG_M)
            known = np.nan_to_num(turn, nan=1.0) < ALONGSIDE  # (not a corner that leaves it)
            score[known] = -np.abs(across - behind_m)
            # Farther out than such an edge a step is a bank's or the sidewalk's.
            edge = _back_home(p, normal, verges, reach)
            turn = np.abs(np.roll(edge, -2) - np.roll(edge, 2)) / (4 * ALONG_M)
            beside = (np.nan_to_num(turn, nan=1.0) < VERGE_BESIDE) & (edge > -ALONG_M)
            past = across[None, :] > np.nan_to_num(edge)[:, None] + behind_m + VERGE_PAST_M
            outside = past & beside[:, None]
            score -= PASSED * outside
        if scan is not None:
            over, wall = _over_the_walk(scan, sample, p, normal, across)
            score -= PASSED * (over | wall if steep > STEEP[0] else wall)
            over |= wall
        path = best_path(score - HOME_COST * np.abs(across), 1 if scan is None else steep,
                         STEEP_COST if steep > STEEP[0] else SHIFT_COST)  # fmt: skip
        want = across[path] + 0.5 * ACROSS_M - behind_m
        missed = None
        if scan is not None:
            near = (np.arange(n)[:, None],
                    np.clip(path[:, None] + [-1, 0, 1], 0, len(across) - 1))  # fmt: skip
            clear = np.where(over | outside, 0.0, np.maximum(curb, PALE * pale) - PASSED * passed)
            missed = np.where(clear.max(axis=1) > MISSED,
                              across[clear.argmax(axis=1)] - (behind_m - CURB_TOP_M), np.nan)
            there = curb[near].max(axis=1) > CURB_SURE
            there |= pale[near].max(axis=1) > PALE_SURE
            faint = np.isnan(missed) & ~there & ~shut & (clear.max(axis=1) > FAINT)
            faint = _steady(faint | ~there & np.isfinite(missed), across[clear.argmax(axis=1)])
            missed = np.where(faint, across[clear.argmax(axis=1)] - (behind_m - CURB_TOP_M), missed)
            if there.sum() * ALONG_M < 8.0 and (sure > 0.0).sum() * ALONG_M < 8.0:
                continue
            step = across[path] - (behind_m - CURB_TOP_M)
            clear_curb = curb[near].max(axis=1) > FIRM
            firm = _firm(scan, asphalt, p, normal, curb, across, step, curb[near].max(axis=1))
            there &= firm | ~_grass_before(scan, sample, asphalt, p, normal, step, wide=True)
            grassy = _grassy(scan, sample, asphalt, p, normal) & ~firm
            grass, bare = _bare_sides(scan, sample, asphalt, p, normal, shut, there)
            with np.errstate(invalid="ignore"):  # (a wall behind the sidewalk is no curb)
                there &= ~bare | (step - _between(grass) < SAME_M)
            want = np.where(there, step, want)
            sure = np.where(_wider(hole.any(axis=1)), 0.0, 0.3 * sure)
            seen, sure = np.where(there, step, np.nan), np.where(there, 1.0, sure)
            line = _on_to_the_corner(p, normal, verge, known, grass, there)
            soft = bare & np.isfinite(grass) & ~there & np.isnan(line)
            gutter = np.full(n, behind_m)
            if verges is not None and not verges.is_empty:  # (no curb drawn: none to leave room)
                gutter[np.isfinite(_back_home(p, normal, verges, VERGE_M))] = 0.0
            want, seen = (np.where(soft, grass - gutter, v) for v in (want, seen))
            sure = np.where(soft, SOFT, np.where(bare & ~there, np.minimum(sure, UNSURE), sure))
            on = np.isfinite(line)
            want, seen, sure = (np.where(on, a, v) for a, v in ((line, want), (line, seen),
                                                                (1.0, sure)))  # fmt: skip
            verge = np.where(known, _nearer_asphalt(scan, sample, p, normal, verge), verge)
            line = np.where(on, _nearer_asphalt(scan, sample, p, normal, line), np.nan)
            want, seen = (np.where(on, line, v) for v in (want, seen))
        want, seen = np.where(known, 0.0, want), np.where(known, verge, seen)
        sure = np.where(known, 1.0, sure)
        ramp = _behind_a_ramp(np.where(soft & ~known, seen, np.nan), seen, p)
        if scan is not None and sample is not None:
            at = np.where(soft & ~known & (seen > WALK_LEVEL_M), seen + behind_m, np.nan)
            ramp |= _behind_a_walk(scan, sample, p, normal, at)
        want, seen, sure = (np.where(ramp, a, v) for a, v in ((0.0, want), (np.nan, seen),
                                                              (UNSURE, sure)))  # fmt: skip
        soft &= ~ramp
        lost = grassy & np.isnan(seen) & ~shut
        if scan is None or sample is None or lost.sum() * ALONG_M < LOST_M:
            lost[:] = False
        else:  # back to where the grass ends
            back = _out_of_the_grass(scan, sample, asphalt, p, normal)
            lost &= np.isfinite(back)
            want, seen = (np.where(lost, back, v) for v in (want, seen))
            sure, soft = np.where(lost, 1.0, sure), soft | lost
        home = np.zeros(n) if first is None else _back_home(p, normal, first, 2 * reach)
        if lanes is not None:  # (the far curb, or a gutter, taken for this one's)
            to = p + normal * np.minimum(np.nan_to_num(seen), 0.0)[:, None]
            on = shapely.contains_xy(lanes, *to.T) & ~shut & ~lost
            on &= ~binary_opening(on, np.ones(int(LANE_LONG_M / ALONG_M), bool))
            if scan is not None and on.any():  # (the map's line cuts the corner)
                beside = on & there & clear_curb
                beside[beside] = ~shapely.contains_xy(lanes.buffer(-LANE_CURB_M), *to[beside].T)
                runs, many = label(on)
                on &= np.bincount(runs, beside, many + 1)[runs] < 0.5 * np.bincount(runs)[runs]
            seen[on] = np.nan
            want = np.where(on, np.nan_to_num(home), want)
            sure = np.where(on, np.isfinite(home).astype(float), sure)
            if missed is not None:  # (a corner built out into the street has its curb farther off)
                to = p + normal * np.nan_to_num(missed)[:, None]
                missed[on & shapely.contains_xy(lanes, *to.T)] = np.nan
        if open_ is not None:
            room = _room(p, normal, open_, reach)
            on = ~shut & (want < -room)
            seen[~shut & (seen < -room)] = np.nan
            want, sure = np.where(on, -room, want), np.where(on, 1.0, sure)
            if missed is not None:
                missed[missed < -room] = np.nan
        if ends is not None and len(ends):
            line, behind = walk_ends.short_of(ends, p, normal, want, ring.length / n, reach)
            on = np.isfinite(line) & ~shut
            want, seen = (np.where(on, line, v) for v in (want, seen))
            seen[behind] = np.nan
            sure = np.where(on, 1.0, np.where(behind, 0.0, sure))
        near = np.clip((none_m - far) / (none_m - full_m), 0.0, 1.0)
        if theirs is not None and not theirs.is_empty:
            near[shapely.contains_xy(theirs, *p.T)] = 0.0
        # A curb seen for long needs no hold; a bush at a corner is one for a metre or two.
        plain = np.isfinite(seen) & (sure > SOFT)
        free = lost | binary_opening(plain, np.ones(int(FREE_LONG_M / ALONG_M), bool))
        hold = np.where(free, 0.0, np.where(np.isfinite(home), HOLD, 0.0))
        hold += HOLD_END * (1.0 - near) ** 5
        move = as_laid(want, np.minimum(2.0 * near, 1.0) * sure, p, normal, ring.length / n,
                       home=np.nan_to_num(home), hold=hold, pulls=PULLS)  # fmt: skip
        move[far > none_m] = 0.0
        if missed is not None:
            missed[np.isfinite(seen)] = np.nan
            missed[_behind_a_ramp(missed, seen, p)] = np.nan  # (a bank behind a lowered curb)
        out.append(Edge(p, normal, seen, np.clip(move, -reach, reach), soft & ~known, grassy,
                        missed, np.minimum(2.0 * near, 1.0)))  # fmt: skip
    return out


def _steady(faint: np.ndarray, at: np.ndarray) -> np.ndarray:
    """The stretches of `faint` (round a ring) along which what was seen `at` does not jump."""
    n, out = len(faint), np.zeros(len(faint), bool)
    on = faint & np.roll(faint, 1) & (np.abs(at - np.roll(at, 1)) < FAINT_STEP_M)
    start = np.flatnonzero(~on)
    if not len(start):
        return faint.copy()
    for a, b in zip(start, np.roll(start, -1), strict=True):
        long = (b - a) % n or n
        if long * ALONG_M >= FAINT_LONG_M:
            out[(a + np.arange(long)) % n] = True
    return out & faint


def _firm(scan, asphalt, p, normal, curb, across, step, here) -> np.ndarray:
    """(N,) where a clear curb (`here`: how clear) stands right at the outline for a while and no
    other one before it: dirt and leaves in the gutter, as bright and green as a lawn, do not
    make it a garden's wall. The road begins again past them."""
    other = curb[:, across < -FIRM_ALONE_M].max(axis=1)
    road = p[:, None] - normal[:, None] * np.linspace(*FIRM_ROAD_M, 4)[None, :, None]
    light = np.where(shapely.contains_xy(asphalt, road[..., 0], road[..., 1]),
                     scan.lights(road), np.nan)  # fmt: skip
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        light = _along(np.nan_to_num(np.nanmean(light, axis=1), nan=np.nanmedian(light)))
        lawn = light > FIRM_LIGHT * np.nanmedian(light)
        firm = (here > FIRM) & (np.abs(step) < SAME_M) & (other < CURB_SURE) & ~lawn
    return binary_opening(np.tile(firm, 3), np.ones(int(FIRM_LONG_M / ALONG_M), bool))[
        len(p) : 2 * len(p)]  # fmt: skip


def _behind_a_ramp(grass: np.ndarray, seen: np.ndarray, p: np.ndarray) -> np.ndarray:
    """(N,) where the `grass` seen (NaN: none) lies behind a lowered curb and the sidewalk that
    comes down to it: for a few metres, while to both sides the curb is where the outline `p`
    (N, 2) is, and that runs on smoothly. (Else it is the outline that has a dent there.)"""
    n, reach = len(grass), int(RAMP_LONG_M / ALONG_M)
    fits = np.abs(seen) < SAME_M
    out = grass > RAMP_FROM_M
    if not out.any() or not fits.any():
        return np.zeros(n, bool)
    at = np.flatnonzero(fits)
    k = np.searchsorted(at, np.arange(n))
    before, after = at[k - 1], at[k % len(at)]
    out &= (after - before) % n <= reach
    k = int(round(1.0 / ALONG_M))
    a, b = p - np.roll(p, k, axis=0), np.roll(p, -k, axis=0) - p
    turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
    sharp = np.flatnonzero(turn > np.radians(RAMP_TURN))
    for i in np.flatnonzero(out):
        out[i] = not (((sharp - before[i]) % n) <= (after[i] - before[i]) % n).any()
    return out


def _behind_a_walk(scan, sample, p, normal, grass: np.ndarray) -> np.ndarray:
    """(N,) where the `grass` seen (N,; NaN: none) begins behind a sidewalk that lies against the
    road and level with it: a strip of ground a little paler than the road before it, to the
    laser and in the photo."""
    here = np.isfinite(grass)
    if not here.any():
        return here
    size = int(AVERAGE_M / ALONG_M)

    def level(look, strip) -> np.ndarray:
        at = p[:, None] + normal[:, None] * (np.nan_to_num(grass)[:, None] + strip)[..., None]
        v = np.where(here[:, None], look(at), np.nan)
        know = np.isfinite(v)
        few = uniform_filter1d(know.mean(axis=1), size, mode="wrap")
        v = uniform_filter1d(np.where(know, v, 0.0).mean(axis=1), size, mode="wrap")
        return np.where(few > 0.1, v / np.maximum(few, 1e-9), np.nan)

    def photo(q) -> np.ndarray:
        px = np.asarray(sample(q.reshape(-1, 2)), float)
        return px[:, :3].mean(axis=1).reshape(q.shape[:2])

    walk, road = np.linspace(*WALK_STRIP_M, 7), np.linspace(*WALK_ROAD_M, 7)
    with np.errstate(invalid="ignore"):
        for look in (scan.lights, photo):
            here = here & (level(look, walk) > WALK_PALER * level(look, road))
    return here


def _grassy(scan, sample, asphalt, p, normal) -> np.ndarray:
    """(N,) whether the ground just inside the outline is grass; also in the middle of a lawn
    that was paved as a whole."""
    from driftmaps.geometry.street_curbs import GRASS, GRASS_GREEN, GRASS_IN

    out = _grass_before(scan, sample, asphalt, p, normal, np.zeros(len(p)))
    if sample is None:
        return out
    x0, z0, x1, z1 = asphalt.bounds
    grid = np.stack(np.meshgrid(np.arange(x0, x1), np.arange(z0, z1)), axis=-1).reshape(-1, 2)
    grid = grid[shapely.contains_xy(asphalt, *grid.T)]
    at = p[:, None] - normal[:, None] * np.linspace(GRASS_IN[1], GRASS_IN[0], 6)[None, :, None]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        light = np.nanmean(scan.lights(at), axis=1) / np.nanmedian(scan.lights(grid))
        leaf = np.nanmean(leafiness(sample(at.reshape(-1, 2))).reshape(at.shape[:2]), axis=1)
        return out | ((light > GRASS) & (leaf > GRASS_GREEN))


def _out_of_the_grass(scan, sample, asphalt, p, normal) -> np.ndarray:
    """(N,) how far inside the outline (negative) the grass on the road ends; NaN: not near."""
    out, still = np.full(len(p), np.nan), np.ones(len(p), bool)
    for back in np.arange(0.5, SCAN_REACH_M + 0.1, 0.5):
        grass = _grass_before(scan, sample, asphalt, p, normal, np.full(len(p), -back))
        out[still & ~grass] = -back - GRASS_AHEAD_M
        still &= grass
    return median_filter(out, 5, mode="wrap")


def _grass_before(scan, sample, asphalt, p, normal, step, wide=False) -> np.ndarray:
    """(N,) whether the ground in front of a step is not the road's: that step is a bank or a
    garden's wall behind the verge, not the curb. `wide`: a strip of it half a metre wide is
    leaves in the gutter."""
    from driftmaps.geometry.street_curbs import GRASS, GRASS_ALONE, GRASS_GREEN, GRASS_IN

    inside = np.arange(-GRASS_IN[0], -GRASS_IN[1] + 0.01, 0.2)
    at = p[:, None] + normal[:, None] * (step[:, None] + inside)[..., None]
    road = p[:, None] - normal[:, None] * np.linspace(*ROAD_IN_M, 6)[None, :, None]
    on = shapely.contains_xy(asphalt, road[..., 0], road[..., 1])
    size = int(ROAD_LONG_M / ALONG_M)

    def level(v, k):  # the mean along the edge of what is known
        know = np.isfinite(v)
        few = uniform_filter1d(know.mean(axis=1), k, mode="wrap")
        v = uniform_filter1d(np.where(know, v, 0.0).mean(axis=1), k, mode="wrap")
        return np.where(few > 0.1, v / np.maximum(few, 1e-9), np.nan)

    with np.errstate(invalid="ignore"):
        ratio = level(scan.lights(at), int(AVERAGE_M / ALONG_M))
        beside = np.where(on, scan.lights(road), np.nan)
        # (under a tree the road beside it is darker than it is, and its gutter looks bright)
        bright = ratio > GRASS_LEAST * (np.nanmedian(beside) if np.isfinite(beside).any() else 0)
        ratio /= level(beside, size)
        out = (ratio > GRASS_ALONE) & bright
        if sample is not None:
            leaf = level(leafiness(sample(at.reshape(-1, 2))).reshape(at.shape[:2]),
                         int(AVERAGE_M / ALONG_M))  # fmt: skip
            # (a parking lane of new asphalt or a bus stop's concrete shines as bright, and has
            # its curb; the sidewalk behind a verge has the verge before and after it)
            grass = (ratio > GRASS) & (leaf > GRASS_GREEN) & bright
            many = uniform_filter1d(grass.astype(float), int(BARE_LONG_M / ALONG_M), mode="wrap")
            out = grass | (out & (many > GRASS_NEAR))
        if wide:
            at = p[:, None] + normal[:, None] * (step[:, None] - np.linspace(*VERGE_WIDE_M, 5))[
                ..., None]  # fmt: skip
            far = level(scan.lights(at), int(AVERAGE_M / ALONG_M))
            far /= level(np.where(on, scan.lights(road), np.nan), size)
            out &= ~(far < VERGE_LIGHT)
            if sample is not None:
                leaf = level(leafiness(sample(at.reshape(-1, 2))).reshape(at.shape[:2]),
                             int(AVERAGE_M / ALONG_M))  # fmt: skip
                out &= ~(leaf < GRASS_GREEN)
    return out


def _bare_sides(scan, sample, asphalt, p, normal, shut, there) -> tuple[np.ndarray, np.ndarray]:
    """Where the asphalt ends without a curb: (how far out the ground beside it begins, NaN: not
    seen; which points of the outline lie on such a side)."""
    from driftmaps.geometry.street_curbs import LAWN_ALONE, LAWN_LIGHT, read_lawn

    n = len(p)
    grass, bare = np.full(n, np.nan), np.zeros(n, bool)
    first = int(np.argmax(shut)) if shut.any() else 0
    order = np.roll(np.arange(n), -first)
    ends = np.flatnonzero(np.diff(np.r_[1, shut[order].astype(int), 1]))
    size = int(BARE_LONG_M / ALONG_M)
    green = None if sample is None else (lambda q: leafiness(sample(q)))
    for a, b in ends.reshape(-1, 2):
        k = order[a:b]
        share = uniform_filter1d(there[k].astype(float), size, mode="reflect")
        if len(k) < size // 2 or share.min() > CURBED:
            continue
        got = np.full(len(k), np.nan)
        # (from farther in, where the road is that wide; by the scan alone under trees)
        for leaf, deep in product(dict.fromkeys((green, None)), BARE_IN_M):
            light = LAWN_ALONE if leaf is None else LAWN_LIGHT
            at = p[k] - deep * normal[k]
            road = shapely.contains_xy(asphalt, *at.T)
            if road.any():
                now = np.where(road, read_lawn(scan, at, normal[k], leaf, light) - deep, np.nan)
                got = np.where(np.isfinite(got), got, now)
        got[_before_a_line(scan, p[k], normal[k], got)] = np.nan
        seen = uniform_filter1d(np.isfinite(got).astype(float), size, mode="reflect")
        grass[k] = got
        bare[k] = (share < CURBED) & (seen > BARE_SEEN)
    return grass, bare


def _before_a_line(scan, p, normal, edge) -> np.ndarray:
    """(N,) where a painted line runs along beyond the `edge` of the asphalt (metres out from `p`):
    it is on the road, so that is a dusty shoulder's edge, and no lawn's."""
    off = np.arange(-0.9, LINE_WITHIN_M + 0.9, LINE_STEP_M)
    k = int(round(LINE_SIDE_M / LINE_STEP_M))
    at = p[:, None] + normal[:, None] * (np.nan_to_num(edge)[:, None] + off[None])[..., None]
    light = scan.lights(at)
    know = np.isfinite(light)
    size = int(LINE_LONG_M / ALONG_M)
    mean = lambda v: uniform_filter1d(v, size, axis=0, mode="nearest")  # noqa: E731
    many = mean(know.astype(float))
    light = np.where(many > 0.5, mean(np.where(know, light, 0.0)) / np.maximum(many, 1e-6), np.nan)
    with np.errstate(invalid="ignore"):
        beside = np.maximum(light[:, : -2 * k], light[:, 2 * k :])
        line = light[:, k:-k] > LINE_LIGHT * beside
    beyond = (off[k:-k] > 0.3) & (off[k:-k] < LINE_WITHIN_M)
    long = np.isfinite(edge) & binary_opening((line & beyond).any(axis=1), np.ones(size, bool))
    # (the same edge goes on a little past where the line can be told from what lies beside it)
    with np.errstate(invalid="ignore"):
        same = np.abs(np.diff(edge)) < LINE_JUMP_M
    for way in (1, -1):
        left = np.zeros(len(edge), int)
        for k in range(len(edge))[::way]:
            back = k - way
            if long[k]:
                left[k] = int(LINE_ON_M / ALONG_M)
            elif 0 <= back < len(edge) and left[back] > 0 and same[min(k, back)]:
                left[k] = left[back] - 1
        long = long | (left > 0)
    return long


def _nearer_asphalt(scan, sample, p, normal, edge) -> np.ndarray:
    """(N,) the street's `edge`, read for a whole street, or where the laser sees the asphalt end
    right here, if that is nearer to the outline `p`."""
    from driftmaps.geometry.edge_swings import asphalt_ends

    here = asphalt_ends(scan, p, normal, None if sample is None else lambda q: leafiness(sample(q)))
    with np.errstate(invalid="ignore"):
        return np.where(np.abs(here) < np.abs(edge), here, edge)


def _on_to_the_corner(p, normal, verge, known, grass, curb) -> np.ndarray:
    """The street's edge can be a line with a flush shoulder up to the grass: where that is no
    longer `known` near an intersection, it goes straight on until the corner begins, a `curb`
    is seen or the `grass` comes nearer. How far out that is (N,), NaN: elsewhere."""
    n, out = len(p), np.full(len(p), np.nan)
    if not known.any() or known.all():
        return out
    at = p + normal * verge[:, None]
    for way in (1, -1):
        for k in np.flatnonzero(known & ~np.roll(known, -way)):
            back = (k - way * np.arange(int(VERGE_BACK_M / ALONG_M))) % n
            back = back[np.cumprod(known[back]) > 0]
            if len(back) * ALONG_M < 0.4 * VERGE_BACK_M:
                continue
            t = at[k] - at[back[-1]]
            t /= max(float(np.hypot(*t)), 1e-9)
            side = np.array([t[1], -t[0]])
            side *= np.sign(side @ normal[k])
            for j in range(1, int(VERGE_ON_M / ALONG_M)):
                i = (k + way * j) % n
                turn = float(normal[i] @ side)
                off = float((at[k] - p[i]) @ side) / max(turn, 0.1)
                if known[i] or curb[i] or turn < STRAIGHT or grass[i] < off - SAME_M:
                    break
                out[i] = off
    return out


def _between(v: np.ndarray) -> np.ndarray:
    on = np.isfinite(v)
    k = np.arange(len(v))
    return np.interp(k, k[on], v[on], period=len(v)) if on.any() else v


def _along(a: np.ndarray) -> np.ndarray:
    return uniform_filter1d(a, int(AVERAGE_M / ALONG_M), axis=0, mode="wrap")


def _wider(mask: np.ndarray) -> np.ndarray:
    k = int(HOLE_BESIDE_M / ALONG_M)
    return maximum_filter1d(mask.astype(np.uint8), 2 * k + 1, mode="wrap") > 0


def curb_of_road(rise: np.ndarray, across_m: float) -> np.ndarray:
    """0-1 per place (every `across_m`) of `curb_scan.steps`: a curb up from the road. One that
    the ground comes down from again is a median's or an island's far side, and counts for less;
    a ditch's far bank (`over_ditch`) does not count."""
    down = curbness(-rise)
    later = np.cumsum(down[:, ::-1], axis=1)[:, ::-1]
    less = ISLAND_LESS * np.minimum(later, 1.0)
    up = curbness(rise + banked(rise, across_m))
    return up * (1.0 - less) * (1.0 - over_ditch(rise, across_m))


def banked(rise: np.ndarray, across_m: float) -> np.ndarray:
    """How much of a curb's height a road takes away that falls towards it, as in a bend: what
    the ground fell, per step, evenly all the way before the place."""
    n0, n1 = (int(round(v / across_m)) for v in BANK_M)
    before = np.stack([np.pad(rise, ((0, 0), (k, 0)), mode="edge")[:, : rise.shape[1]]
                       for k in range(n0, n1 + 1)])  # fmt: skip
    even = np.ptp(before, axis=0) < BANK_EVEN_M
    return np.where(even, np.clip(-before.mean(axis=0) - BANK_LEAST_M, 0.0, BANK_MOST_M), 0.0)


def over_ditch(rise: np.ndarray, across_m: float) -> np.ndarray:
    """0-1: whether the ground falls right before a place: what rises there is the far bank of a
    ditch. Such a road has no curb."""
    half = int(0.5 * DITCH_M / across_m)  # (the window ends at the place itself)
    return maximum_filter1d(curbness(-rise), 2 * half + 1, axis=1, mode="constant", origin=half)


def behind_curb(rise: np.ndarray) -> np.ndarray:
    """0-1: whether a place lies up behind a curb, seen from inside the road."""
    up, down = curbness(rise), curbness(-rise)
    out, now = np.zeros(rise.shape), np.zeros(len(rise))
    late = 4  # columns: the step itself is not behind it
    for k in range(late, rise.shape[1]):
        now = np.clip(now + up[:, k - late] - down[:, k - late], 0.0, 1.0)
        out[:, k] = now
    return out


def _corner(normal) -> np.ndarray:
    """(N,) which points of the outline are near where it turns."""
    k = int(TURN_WITHIN_M / ALONG_M)
    turn = (np.roll(normal, k, axis=0) * np.roll(normal, -k, axis=0)).sum(axis=1)
    return maximum_filter1d((turn < TURN).astype(np.uint8), 2 * k + 1, mode="wrap") > 0


def _pale_edge(scan, sample, p, normal, across) -> np.ndarray:
    """0-1 per place `across`: dark asphalt ends there and pale concrete begins. That is the
    edge where a corner is level with the road (a raised crossing, ramps all round), too low
    for a step. Not paint, which is narrow, nor grass."""
    road = scan.lights(p - ROAD_IN_M[0] * normal)
    if not np.isfinite(road).any():
        return np.zeros((len(p), len(across)))
    road = max(float(np.nanmedian(road)), 1e-3)
    rise = steps(scan.lights, p, normal, across, _along) / road
    d = np.arange(across[0] - PALE_WIDE_M[1], across[-1] + PALE_WIDE_M[1] + 0.1, 0.1)
    light = scan.lights(p[:, None] + normal[:, None] * d[None, :, None])
    know = np.isfinite(light)
    light = _along(np.where(know, light, 0.0)) / np.maximum(_along(know.astype(float)), 1e-6)
    light = np.where(_along(know.astype(float)) > 0.3, light, np.nan)

    def over(v, a: float, b: float) -> np.ndarray:
        at = across[:, None] + np.linspace(a, b, 5)[None]
        return v[:, np.clip(np.round((at - d[0]) / 0.1).astype(int), 0, len(d) - 1)]

    with np.errstate(invalid="ignore"):  # (the least of it: a painted line is not that wide)
        out = np.min(over(light, *PALE_WIDE_M), axis=2)
        inner = np.max(over(light, -PALE_WIDE_M[1], -PALE_WIDE_M[0]), axis=2)
        ok = out - inner > PALE_STEP[0] * road
    if sample is not None:
        q = p[:, None] + normal[:, None] * (across[None, ::4, None] + 0.7)
        leaf = _along(leafiness(sample(q.reshape(-1, 2))).reshape(q.shape[:2]))
        ok &= ~(np.repeat(leaf, 4, axis=1)[:, : len(across)] > PALE_LEAF)
    v = np.clip((rise - PALE_STEP[0]) / (PALE_STEP[1] - PALE_STEP[0]), 0.0, 1.0)
    side = np.pad(rise, ((0, 0), (1, 1)), constant_values=-np.inf)
    return v * ok * ((rise >= side[:, :-2]) & (rise > side[:, 2:]))


def _over_the_walk(scan, sample, p, normal, across) -> tuple[np.ndarray, np.ndarray]:
    """(N, K) the places beyond `p` with a strip of concrete or grass before them: a garden's
    wall behind the sidewalk is no curb. (The stripes of a crosswalk are not that bright.)
    And those at such a wall by its height (`_walls`), also if the outline was drawn on to the
    sidewalk. (Not by the strip alone: a gutter's dust and the line beside it are pale too.)"""
    inside = p[:, None] - normal[:, None] * np.linspace(*ROAD_IN_M, 6)[None, :, None]
    at = p[:, None] + normal[:, None] * across[None, :, None]

    def pale(look, least: float) -> np.ndarray:
        road, light = look(inside), look(at)
        if not np.isfinite(road).any():
            return np.zeros(light.shape, bool)
        know = np.isfinite(light)
        light = _along(np.where(know, light, 0.0)) / np.maximum(_along(know.astype(float)), 1e-6)
        return light > least * max(float(np.nanmedian(road)), 1e-3)

    def behind(strip: np.ndarray, start: float) -> np.ndarray:
        return np.cumsum(strip & (across > start), axis=1) * ACROSS_M > WALK_WIDE_M

    out = pale(scan.lights, WALK_LIGHT)
    if sample is not None:  # (below a tree the laser is dim)
        seen = lambda q: np.asarray(  # noqa: E731
            sample(q.reshape(-1, 2)), float)[:, :3].mean(axis=1).reshape(q.shape[:2])
        out |= pale(seen, WALK_SEEN)
    return behind(out, 0.0), behind(out, WALL_FROM_M) & _walls(scan, p, normal, across)


def _walls(scan, p, normal, across) -> np.ndarray:
    """(N, K) the places at the foot of a wall and beyond it: a tall step, with ground that rises
    towards it. To a curb the road falls, and the curb is low."""

    def height(off: float) -> np.ndarray:
        return scan.heights(p[:, None] + normal[:, None] * (across + off)[None, :, None])

    def mean(v: np.ndarray) -> np.ndarray:
        know = np.isfinite(v)
        many = _along(know.astype(float))
        return np.where(many > 0.4, _along(np.where(know, v, 0.0)) / np.maximum(many, 1e-6), 0.0)

    top, foot, before = height(WALL_STEP_M[1]), height(WALL_STEP_M[0]), height(-WALL_RISE_M)
    wall = (mean(top - foot) > WALL_TALL_M) & (mean(foot - before) > WALL_RISES_M)
    return np.cumsum(wall & (across > WALL_FROM_M), axis=1) > 0


_LAST: list[tuple] = []  # the photo round the last few intersections


def _photo_grid(sample, centre, half_m: float) -> tuple:
    """(x, z, the photo there) every `ACROSS_M` round `centre`; None where it has holes. One
    intersection is read again and again while its edges move, so the last few are kept."""
    key = (float(centre[0]), float(centre[1]), half_m)
    for was, where, got in list(_LAST):
        if was is sample and where == key:
            return got
    ax = np.arange(-half_m, half_m, ACROSS_M)
    gx, gz = np.meshgrid(ax + centre[0], ax + centre[1])
    px = np.asarray(sample(np.stack([gx.ravel(), gz.ravel()], axis=1)), float)
    px = px.reshape(len(ax), len(ax), -1)
    px = np.nan_to_num(px) if np.isfinite(px[..., 0]).mean() >= 0.95 else None
    _LAST.append((sample, key, (gx, gz, px)))
    del _LAST[:-2]
    return gx, gz, px


def _alike_grid(sample, asphalt, centre, full_m: float, none_m: float) -> np.ndarray | None:
    """How much the photo looks like this road, on a grid of `ACROSS_M` round `centre`."""
    gx, gz, px = _photo_grid(sample, centre, none_m + REACH_M)
    if px is None:
        return None
    # (well inside: a road built too wide has the sidewalk along its edges)
    core = asphalt.buffer(-INSIDE_M).intersection(shapely.Point(centre).buffer(full_m))
    band = asphalt.boundary.intersection(shapely.Point(centre).buffer(none_m)).buffer(REACH_M + 1.0)
    return like_road_here(px, shapely.contains_xy(core, gx, gz), shapely.contains_xy(band, gx, gz))


def _by_photo(alike, p, normal, centre, none_m, across, shut):
    """For points `p` of the outline: (score per place `across` it, the edge itself or NaN, how
    sure the photo is of it, 0-1)."""
    n = len(alike)
    q = p[:, None] + normal[:, None] * across[None, :, None]
    ij = np.floor((q - centre + none_m + REACH_M) / ACROSS_M).astype(int)
    ok = ((ij >= 0) & (ij < n)).all(axis=2)
    ij = np.clip(ij, 0, n - 1)
    raw = np.where(ok, alike[ij[..., 1], ij[..., 0]], 0.0)
    a = _along(raw)
    c = np.cumsum(a, axis=1)
    score = 2.0 * c - c[:, -1:]
    k = score.argmax(axis=1)
    best = np.take_along_axis(score, k[:, None], 1)[:, 0]
    best /= np.maximum(np.abs(a).sum(axis=1), 1e-6)
    shut = shut | ~ok.all(axis=1)
    sure = (best > SURE) & (k > 3) & (k < len(across) - 4) & ~shut
    seen = np.where(sure, across[k] + 0.5 * ACROSS_M, np.nan)
    c = np.cumsum(raw, axis=1)
    clear = np.where(shut, 0.0, np.clip((best - UNCLEAR) / (SURE - UNCLEAR), 0.0, 1.0))
    clear[(k <= 3) | (k >= len(across) - 4)] = 0.0  # (a paved lot beside it: no edge at all)
    return clear[:, None] * (2.0 * c - c[:, -1:]) / PHOTO_CELLS, seen, clear


def redrawn(
    asphalt: shapely.Geometry, edges: list[Edge]
) -> tuple[shapely.Geometry, shapely.Geometry]:
    """(what is added to the `asphalt`, what is taken off it) by the edges' moves."""
    more, less = [], []
    for e in edges:
        q = e.ring + e.normal * e.move[:, None]
        a, b = np.concatenate([e.ring, e.ring[:1]]), np.concatenate([q, q[:1]])
        m = np.concatenate([e.move, e.move[:1]])
        strips = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))
        strips = shapely.make_valid(strips)
        size = 0.5 * (m[:-1] + m[1:])
        more += list(strips[size > 0.02])
        less += list(strips[size < -0.02])
    grow = shapely.union_all(more).buffer(0.02).buffer(-0.01) if more else shapely.Polygon()
    cut = shapely.union_all(less) if less else shapely.Polygon()
    # On a millimetre grid: the strips' edges all but coincide with the asphalt's.
    asphalt, grow, cut = (_flat(g) for g in (asphalt, grow, cut))
    added = grow.difference(asphalt)
    taken = cut.buffer(0.02).difference(grow).intersection(asphalt)
    # (no hair of the old edge stays behind: the strips cut its corners)
    left = asphalt.intersection(cut.buffer(HAIR_M)).difference(taken)
    if not left.is_empty:
        body = asphalt.difference(taken).buffer(-HAIR_M).buffer(1.2 * HAIR_M)
        taken = taken.union(left.difference(body))
    return _flat(added), only_areas(_flat(taken).buffer(0.01))  # (past the grid's rounding)


def notches(road: shapely.Geometry) -> tuple[list[shapely.Polygon], list[shapely.Polygon]]:
    """(spurs of the `road`, dents in it) too narrow for any road or curb: what is left where
    pieces of an intersection do not meet well. Islands' holes are to be filled before."""
    r = NOTCH_WIDE_M / 2.0
    opened, closed = road.buffer(-r).buffer(r), road.buffer(r).buffer(-r)
    spurs = [p for p in shapely.get_parts(only_areas(road.difference(opened.buffer(0.01))))
             if _deep(p, opened)]  # fmt: skip
    dents = [p for p in shapely.get_parts(only_areas(closed.difference(road.buffer(0.01))))
             if _deep(p, closed.boundary)]  # fmt: skip
    return spurs, dents


def _deep(piece: shapely.Polygon, base: shapely.Geometry) -> bool:
    if piece.area > NOTCH_MOST_M2:
        return False
    at = shapely.points(shapely.get_coordinates(piece.exterior))
    return bool(len(at)) and float(shapely.distance(at, base).max()) > NOTCH_DEEP_M


def _flat(g: shapely.Geometry) -> shapely.Geometry:
    return only_areas(shapely.set_precision(only_areas(shapely.make_valid(g)), 0.001))
