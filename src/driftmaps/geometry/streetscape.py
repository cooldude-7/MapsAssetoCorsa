"""The urban street: where a road is curbed, and its cross-section there.

**Urban or rural** (`UrbanContext`), per road, first match wins:
1. OSM says so: a sidewalk on either side (`sidewalk=both|left|right|yes|separate`, also the
   `sidewalk:*` forms) or `lit=yes` with `maxspeed` <= 70 -> urban; `sidewalk=no` (and not lit)
   or `lit=no` -> rural. A multi-lane arterial (4+ lanes, or a 2+ lane one-way carriageway of
   a divided road) signed 70 km/h or less is a town arterial -> urban (Ontario's rural
   multi-lane highways are signed 80 km/h and more).
2. A municipal sidewalk line (Oakville open data, `geo.sidewalks`) beside it -> urban.
3. The neighbourhood: at least `URBAN_STREET_M` of residential streets within
   `URBAN_RADIUS_M`, and `maxspeed` <= 60 (or untagged) -> urban (a subdivision).
4. Otherwise rural (Ontario's rural cross-section: gravel shoulders and ditches).
Along a road the classification is smoothed (`smooth_runs`, `URBAN_MIN_RUN_M` = 150 m): rural
gaps shorter than that between urban stretches are filled, then urban stretches shorter than
that are dropped (the user's Oakville check, 2026-10-16: "some sidewalks breaking/stopping").

**Sidewalks** (`walk_sides`) follow OSM `sidewalk*` tags, then the municipal lines beside the
road (`SidewalkIndex`, up to `SidewalkIndex.FAR_M` from the asphalt edge: arterial
boulevards are wide), then the rule; smoothed the same way, except that a stretch OSM tags
`sidewalk=no` is never filled.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.spatial import cKDTree

__all__ = [
    "URBAN_MIN_RUN_M",
    "URBAN_RADIUS_M",
    "URBAN_STREET_M",
    "UrbanContext",
    "sidewalk_sides",
    "smooth_runs",
    "tag_context",
]

URBAN_RADIUS_M = 150.0
URBAN_STREET_M = 500.0  # residential streets within the radius that make a subdivision
URBAN_MIN_RUN_M = 150.0  # rural gaps / urban stretches shorter than this are smoothed away
_STREET_STEP_M = 10.0
_LOCAL_CLASSES = frozenset({"residential", "living_street"})
_YES_SIDES = frozenset({"both", "left", "right", "yes", "separate"})


def _speed(tags: Mapping[str, str]) -> float | None:
    raw = (tags.get("maxspeed") or "").split(";")[0].strip().lower()
    num = "".join(ch for ch in raw if ch.isdigit() or ch == ".")
    try:
        v = float(num)
    except ValueError:
        return None
    return v * 1.609 if "mph" in raw else v


def sidewalk_sides(tags: Mapping[str, str]) -> tuple[bool | None, bool | None]:
    """(left, right) sidewalk per OSM, relative to the way's direction: True / False, or None
    where OSM says nothing. `separate` counts as a sidewalk (mapped as its own way)."""
    left = right = None
    v = (tags.get("sidewalk") or "").strip().lower()
    if v in ("both", "yes", "separate"):
        left = right = True
    elif v == "left":
        left, right = True, False
    elif v == "right":
        left, right = False, True
    elif v in ("no", "none"):
        left = right = False
    both = (tags.get("sidewalk:both") or "").strip().lower()
    if both:
        left = right = both in _YES_SIDES
    for key, side in (("sidewalk:left", "l"), ("sidewalk:right", "r")):
        vv = (tags.get(key) or "").strip().lower()
        if vv:
            if side == "l":
                left = vv in _YES_SIDES
            else:
                right = vv in _YES_SIDES
    return left, right


def tag_context(tags: Mapping[str, str]) -> str:
    """ "urban", "rural" or "" (the tags do not say)."""
    left, right = sidewalk_sides(tags)
    speed = _speed(tags)
    lit = (tags.get("lit") or "").strip().lower()
    if left or right:
        return "urban"
    if lit == "yes" and (speed is None or speed <= 70):
        return "urban"
    if lit == "no" or (left is False and right is False):
        return "rural"
    lanes = (tags.get("lanes") or "").split(";")[0].strip()
    n = int(lanes) if lanes.isdigit() else 0
    oneway = (tags.get("oneway") or "").strip().lower() in ("yes", "1", "true", "-1")
    if speed is not None and speed <= 70 and (n >= 4 or (oneway and n >= 2)):
        return "urban"
    return ""


class UrbanContext:
    """Urban or rural for any road near the route (see the module docstring).

    `streets`: (xz (K, 2), tags) of the roads around (the network's ways, AC XZ); `sidewalks`:
    municipal sidewalk lines (M, 2) in AC XZ, if any."""

    def __init__(
        self,
        streets: Sequence[tuple[np.ndarray, Mapping[str, str]]] = (),
        sidewalks: Sequence[np.ndarray] = (),
    ) -> None:
        pts = []
        for xz, tags in streets:
            if tags.get("highway") in _LOCAL_CLASSES and len(xz) >= 2:
                line = shapely.LineString(np.asarray(xz, np.float64))
                d = np.arange(0.0, line.length, _STREET_STEP_M) + _STREET_STEP_M / 2
                pts.append(shapely.get_coordinates(shapely.line_interpolate_point(line, d)))
        allp = np.concatenate(pts) if pts else np.zeros((0, 2))
        self._streets = cKDTree(allp) if len(allp) else None
        sw = []
        for line in sidewalks:
            ln = shapely.LineString(np.asarray(line, np.float64))
            if ln.length > 0:
                d = np.arange(0.0, ln.length, 5.0)
                sw.append(shapely.get_coordinates(shapely.line_interpolate_point(ln, d)))
        swp = np.concatenate(sw) if sw else np.zeros((0, 2))
        self._sidewalks = cKDTree(swp) if len(swp) else None

    def street_m(self, xz: np.ndarray) -> np.ndarray:
        """Metres of residential street within `URBAN_RADIUS_M` of each point."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        if self._streets is None:
            return np.zeros(len(xz))
        counts = self._streets.query_ball_point(xz, URBAN_RADIUS_M, return_length=True)
        return np.asarray(counts, np.float64) * _STREET_STEP_M

    def sidewalk_near(self, xz: np.ndarray, reach_m: float) -> np.ndarray:
        """Whether a municipal sidewalk line runs within `reach_m` of each point."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        if self._sidewalks is None:
            return np.zeros(len(xz), bool)
        reach = np.broadcast_to(np.asarray(reach_m, np.float64), (len(xz),))
        d, _ = self._sidewalks.query(xz, distance_upper_bound=float(reach.max()) if len(xz) else 0)
        return np.isfinite(d) & (d <= reach)

    def urban(
        self,
        xz: np.ndarray,
        tags_per_point: Sequence[Mapping[str, str]],
        half_width: np.ndarray | float = 4.0,
        s: np.ndarray | None = None,
    ) -> np.ndarray:
        """(N,) urban flags for points along one road with their tags (smoothed along `s`)."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        n = len(xz)
        hw = np.broadcast_to(np.asarray(half_width, np.float64), (n,))
        out = np.zeros(n, bool)
        known = np.zeros(n, bool)
        cache: dict[int, str] = {}
        speeds = np.full(n, np.nan)
        for i, t in enumerate(tags_per_point):
            k = id(t)
            if k not in cache:
                cache[k] = tag_context(t)
            ctx = cache[k]
            if ctx:
                out[i] = ctx == "urban"
                known[i] = True
            sp = _speed(t)
            speeds[i] = np.nan if sp is None else sp
        todo = np.flatnonzero(~known)
        if len(todo):
            walk = self.sidewalk_near(xz[todo], 12.0 + hw[todo])
            dense = self.street_m(xz[todo]) >= URBAN_STREET_M
            slow = ~(speeds[todo] > 60.0)
            out[todo] = walk | (dense & slow)
        if s is not None and n > 2:
            out = smooth_runs(out, np.asarray(s, np.float64), URBAN_MIN_RUN_M)
        return out


def _runs(mask: np.ndarray) -> list[tuple[int, int, bool]]:
    """(start, end, value) of each run of equal values."""
    d = np.flatnonzero(np.diff(mask.astype(np.int8)) != 0) + 1
    edges = np.concatenate([[0], d, [len(mask)]])
    return [(int(a), int(b), bool(mask[a])) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def smooth_runs(
    mask: np.ndarray,
    s: np.ndarray,
    min_m: float = URBAN_MIN_RUN_M,
    fixed: np.ndarray | None = None,
) -> np.ndarray:
    """Continuity along a road (stations at `s`): False gaps shorter than `min_m` between True
    stretches are filled (unless a station of the gap is `fixed`: real data says no), then
    True stretches shorter than `min_m` that do not reach an end of the road are dropped."""
    out = np.asarray(mask, bool).copy()
    s = np.asarray(s, np.float64)
    n = len(out)
    if n < 3:
        return out
    hold = np.zeros(n, bool) if fixed is None else np.asarray(fixed, bool)

    def length(a: int, b: int) -> float:  # metres covered by stations a..b-1 (to the next)
        return float(s[min(b, n - 1)] - s[a]) if b < n else float(s[n - 1] - s[a])

    for a, b, v in _runs(out):
        if not v and 0 < a and b < n and length(a, b) < min_m and not hold[a:b].any():
            out[a:b] = True
    for a, b, v in _runs(out):
        if v and 0 < a and b < n and length(a, b) < min_m:
            out[a:b] = False
    return out


# --------------------------------------------------------------------------------------------
# The urban cross-section (docs/research/intersections.md, streetscape research §4-§5)
# --------------------------------------------------------------------------------------------

# Going out from the asphalt edge: a concrete gutter at road level, the barrier curb (OPSD
# 600-series; Hamilton RD-103: 150 mm reveal, 150 mm top), a grass boulevard rising at 2 %
# (Hamilton RD-113.01: 1.75 m), the concrete sidewalk (1.5 m on local streets, 1.8 m on
# collectors and arterials; OPSD 310.010 crossfall 2 %), then 0.3 m of grass behind it.
GUTTER_M = 0.30  # Hamilton RD-113.01 allows 0.5 m per side for curb and gutter
CURB_REVEAL_M = 0.15
# The curb face rises over 180 mm instead of standing vertical: AC tests tyre contact at one
# point per wheel, so a vertical step makes the wheel jump (as the roundabouts' curbs).
CURB_FACE_RUN_M = 0.18
CURB_TOP_M = 0.15
BOULEVARD_M = 1.75
BOULEVARD_SLOPE = 0.02
SIDEWALK_LOCAL_M = 1.5
SIDEWALK_MAJOR_M = 1.8
SIDEWALK_SLOPE = 0.02
BACK_M = 0.30
DEPRESSED_CURB_M = 0.025  # driveway curb cut: a 25 mm lip (Hamilton RD-106)


def section_offsets(sidewalk_m: np.ndarray | float) -> tuple[list, list]:
    """(offsets beyond the asphalt edge, lifts above the road) of the section's seven column
    lines: asphalt edge, gutter end, curb face top, curb back, boulevard back, sidewalk back,
    the outer edge. `sidewalk_m` may be per station (N,)."""
    w = np.asarray(sidewalk_m, np.float64)
    o1 = GUTTER_M
    o2 = o1 + CURB_FACE_RUN_M
    o3 = o2 + CURB_TOP_M
    o4 = o3 + BOULEVARD_M
    o5 = o4 + w
    o6 = o5 + BACK_M
    r = CURB_REVEAL_M
    l4 = r + BOULEVARD_M * BOULEVARD_SLOPE
    l5 = l4 + w * SIDEWALK_SLOPE
    return [0.0, o1, o2, o3, o4, o5, o6], [0.0, 0.0, r, r, l4, l5, l5]


def section_width(sidewalk_m: np.ndarray | float) -> np.ndarray:
    """Asphalt edge to the outer edge of the urban section."""
    return np.asarray(section_offsets(sidewalk_m)[0][-1], np.float64)


def sidewalk_width(highway: str) -> float:
    """1.8 m on collectors and arterials, 1.5 m on local streets."""
    from driftmaps.geometry.street_items import highway_rank

    return (
        SIDEWALK_MAJOR_M if highway_rank(highway) >= highway_rank("tertiary") else SIDEWALK_LOCAL_M
    )


def section_lift(d: np.ndarray, sidewalk_m: float = SIDEWALK_LOCAL_M) -> np.ndarray:
    """Lift above the road at distance `d` beyond the asphalt edge (the section's profile)."""
    offs, lifts = section_offsets(sidewalk_m)
    return np.interp(np.asarray(d, np.float64), [float(o) for o in offs],
                     [float(v) for v in lifts])  # fmt: skip


class SidewalkIndex:
    """Municipal sidewalk lines (AC XZ) for asking which side of a road has one. `paths`: the
    asphalt ones (multi-use paths), which count as sidewalks too."""

    PROBE_M = 4.0  # probe this far beyond the asphalt edge ...
    REACH_M = 3.5  # ... for a sidewalk line within this distance (0.5-7.5 m from the edge)
    FAR_M = 10.5  # and, where `far` allows it, here for one 7.5-13.5 m out (wide boulevards)
    FAR_REACH_M = 3.0

    def __init__(
        self, lines: Sequence[np.ndarray] = (), paths: Sequence[np.ndarray] = ()
    ) -> None:
        self.concrete = SidewalkIndex(lines) if len(paths) else self
        self.paths = SidewalkIndex(paths) if len(paths) else None
        self.lines = [np.asarray(ln, np.float64) for ln in lines if len(ln) > 1]
        pts = []
        for line in [*lines, *paths]:
            ln = shapely.LineString(np.asarray(line, np.float64))
            if ln.length > 0:
                d = np.arange(0.0, ln.length + 1e-9, 2.0)
                pts.append(shapely.get_coordinates(shapely.line_interpolate_point(ln, d)))
        allp = np.concatenate(pts) if pts else np.zeros((0, 2))
        self.tree = cKDTree(allp) if len(allp) else None

    def __bool__(self) -> bool:
        return self.tree is not None

    def sides(
        self,
        xz: np.ndarray,
        left: np.ndarray,
        half_width: np.ndarray,
        far: tuple[np.ndarray | bool, np.ndarray | bool] = (True, True),
    ) -> tuple[np.ndarray, np.ndarray]:
        """(left, right) (N,) bools: a sidewalk line runs beside the road there. `far`
        (left, right; per station or one value) allows the far probe: not on a divided
        road's median side, where it would find the other carriageway's sidewalk."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        if self.tree is None:
            z = np.zeros(len(xz), bool)
            return z, z.copy()
        hw = np.asarray(half_width, np.float64).reshape(-1)[:, None]
        out = []
        for sign, far_ok in zip((1.0, -1.0), far, strict=True):
            probe = xz + sign * left * (hw + self.PROBE_M)
            d, _ = self.tree.query(probe, distance_upper_bound=self.REACH_M)
            got = np.isfinite(d)
            ok = np.broadcast_to(np.asarray(far_ok, bool), got.shape) & ~got
            if ok.any():
                probe2 = xz[ok] + sign * left[ok] * (hw[ok] + self.FAR_M)
                d2, _ = self.tree.query(probe2, distance_upper_bound=self.FAR_REACH_M)
                got[np.flatnonzero(ok)] = np.isfinite(d2)
            out.append(got)
        return out[0], out[1]

    def path_sides(self, xz, left, half_width, s, far=(True, True)) -> list[PathSide]:
        """[left, right]: where an asphalt path runs beside the road (stations at `s`), and
        whether a concrete sidewalk runs along with it. A walkway that only comes near does not
        count: the path keeps its distance to the road, within `PATH_FAR_M`, and no sidewalk
        lies well inside it."""
        n = len(xz)
        s = np.asarray(s, np.float64)
        if self.paths is None or n < 2:
            return [PathSide(np.zeros(n, bool), np.zeros(n, bool), np.zeros(n)) for _ in range(2)]
        out = []
        hits = zip(self.paths.sides(xz, left, half_width, far),
                   self.concrete.sides(xz, left, half_width, far),
                   (1.0, -1.0), strict=True)  # fmt: skip
        for hit, c, sign in hits:
            off = self.paths.offset(xz, sign * left, half_width)
            apart = np.abs(off - self.concrete.offset(xz, sign * left, half_width))
            hit = hit & (off <= PATH_FAR_M) & ~(c & (apart > PATH_APART_M))
            at = np.flatnonzero(hit)
            if len(at) > 1:
                turn = np.interp(s + 10.0, s[at], off[at]) - np.interp(s - 10.0, s[at], off[at])
                hit &= np.abs(turn) <= 20.0 * PATH_SLOPE
            p, c = _long_runs(hit, s, PATH_MIN_RUN_M), _long_runs(c, s, PATH_MIN_RUN_M)
            shift = np.zeros(n)
            for a, b, v in _runs(p):
                at = np.flatnonzero(hit[a:b]) + a
                if not v or not len(at):
                    continue
                width = PATH_BESIDE_M if c[a:b].mean() > 0.5 else PATH_M
                wide = float(np.median(off[at])) - float(section_offsets(0.0)[0][4]) - width / 2
                shift[a:b] = PATH_SHIFT_STEP_M * round(
                    min(max(wide, 0.0), PATH_SHIFT_MAX_M) / PATH_SHIFT_STEP_M)  # fmt: skip
            out.append(PathSide(p & c, p & ~c, shift))
        return out

    def shifts(self, xz, left, half_width, s, walk_w, far=(True, True)) -> list[np.ndarray]:
        """[left, right] (N,): how much farther from the curb than the standard section's the
        surveyed sidewalk lies (less than 0: nearer, down to right behind the curb); 0 where
        there is none."""
        n = len(xz)
        s = np.asarray(s, np.float64)
        out = []
        for hit, sign in zip(self.concrete.sides(xz, left, half_width, far), (1.0, -1.0),
                             strict=True):  # fmt: skip
            off = self.concrete.offset(xz, sign * left, half_width)
            on = _long_runs(hit & np.isfinite(off), s, WALK_RUN_M) if n > 2 else np.zeros(n, bool)
            at = np.flatnonzero(hit & np.isfinite(off))
            if not on.any() or not len(at):
                out.append(np.zeros(n))
                continue
            size = max(int(WALK_RUN_M / max(float(np.median(np.diff(s))), 0.1)), 1)
            off = median_filter(np.interp(s, s[at], off[at]), size, mode="nearest")
            off = gaussian_filter1d(off, size / 4.0, mode="nearest")
            shift = off - (section_offsets(0.0)[0][4] + 0.5 * np.asarray(walk_w, np.float64))
            shift = np.clip(shift, -BOULEVARD_M, PATH_SHIFT_MAX_M)
            out.append(shift * _taper(on, s, SHIFT_TAPER_M))
        return out

    def offset(self, xz: np.ndarray, out: np.ndarray, half_width: np.ndarray) -> np.ndarray:
        """How far beyond the asphalt edge the line lies that `sides` found at each point
        (`out`: the unit vector to that side)."""
        got = np.full(len(xz), np.nan)
        if self.tree is None:
            return got
        for probe, reach in ((self.PROBE_M, self.REACH_M), (self.FAR_M, self.FAR_REACH_M)):
            d, i = self.tree.query(xz + out * (half_width + probe)[:, None],
                                   distance_upper_bound=reach)  # fmt: skip
            ok = np.isfinite(d) & np.isnan(got)
            got[ok] = np.sum((self.tree.data[i[ok]] - xz[ok]) * out[ok], axis=1) - half_width[ok]
        return got


# A multi-use path (asphalt, bicycles too) takes the sidewalk's place, or lies between the
# boulevard and the sidewalk where the town has both (Oakville's own data: 3.0 m where given;
# beside a sidewalk the two centre lines are 2.1 m apart).
PATH_M = 3.0
PATH_BESIDE_M = 2.5
PATH_MIN_RUN_M = 40.0  # shorter ones belong to the street it crosses
PATH_FAR_M = 9.5  # its middle is at most this far from the asphalt edge ...
PATH_APART_M = 4.0  # ... and this far from a sidewalk that runs along with it
PATH_SLOPE = 0.12  # and it comes nearer or goes away at most this much per metre
PATH_TAPER_M = 5.0  # the strip widens over this length
PATH_SHIFT_STEP_M = 1.5  # wide boulevards beside a path, in these steps ...
PATH_SHIFT_MAX_M = 6.0  # ... up to this much wider than the standard one
SHIFT_TAPER_M = 15.0
WALK_RUN_M = 12.0  # shorter jogs of a surveyed sidewalk line are not followed


@dataclass(frozen=True)
class PathSide:
    """Where a side of a road has an asphalt path (N,): with a sidewalk, or in its place; and
    how much wider than the standard one the boulevard is there."""

    beside: np.ndarray
    alone: np.ndarray
    shift: np.ndarray


def _long_runs(mask: np.ndarray, s: np.ndarray, min_m: float) -> np.ndarray:
    """`mask` with gaps shorter than `min_m` filled and the runs still shorter dropped, also at
    the ends of the road (there it is the crossing street's), but not on a short road that has
    it almost everywhere."""
    s = np.asarray(s, np.float64)
    out = smooth_runs(mask, s, min_m)
    need = min(min_m, 0.7 * float(s[-1] - s[0]))
    for a, b, v in _runs(out):
        if v and float(s[b - 1] - s[a]) < need:
            out[a:b] = False
    return out


class RouteSection:
    """Per route station (N,): urban (curbed), sidewalk left / right, sidewalk width; and per
    side the width (N,) of the asphalt path (`path_*`), which lies between the boulevard
    (`shift_*` wider than the standard one) and the sidewalk."""

    def __init__(
        self, urban, walk_left, walk_right, walk_w, paths=None, s=None, shifts=None
    ) -> None:
        self.urban = np.asarray(urban, bool)
        self.walk_w = np.asarray(walk_w, np.float64)
        for k, (side, walk) in enumerate((("left", walk_left), ("right", walk_right))):
            walk = np.asarray(walk, bool)
            path = np.zeros(len(self.urban))
            shift = np.zeros(len(self.urban))
            if shifts is not None:  # as surveyed
                shift = np.where(walk & self.urban, shifts[k], 0.0)
            if paths is not None:
                beside, alone = (np.asarray(m, bool) & self.urban
                                 for m in (paths[k].beside, paths[k].alone))  # fmt: skip
                walk = (walk | beside) & ~alone
                path = np.where(beside, PATH_BESIDE_M * _taper(beside, s), path)
                path = np.where(
                    alone, self.walk_w + (PATH_M - self.walk_w) * _taper(alone, s), path
                )
                on = beside | alone
                shift = np.where(on, paths[k].shift * _taper(on, s, SHIFT_TAPER_M), shift)
            setattr(self, f"shift_{side}", shift)
            setattr(self, f"walk_{side}", walk & self.urban)
            setattr(self, f"path_{side}", path)

    def beyond(self, side: str) -> np.ndarray:
        """The width of the side's path and sidewalk (or the grass in their place), and of the
        boulevard more than the standard one."""
        path, walk = getattr(self, f"path_{side}"), getattr(self, f"walk_{side}")
        return getattr(self, f"shift_{side}") + np.where(
            (path > 0) & ~walk, np.maximum(path, self.walk_w), path + self.walk_w
        )

    def width(self) -> np.ndarray:
        """Asphalt edge to the outer edge, the same on both sides (as the shoulder is)."""
        most = np.maximum(self.beyond("left"), self.beyond("right"))
        return section_width(self.walk_w) + most - self.walk_w


def _taper(mask: np.ndarray, s: np.ndarray, over: float = PATH_TAPER_M) -> np.ndarray:
    """0..1 (N,): how far into its run of `mask` each station is, 1 from `over` metres on."""
    off = np.asarray(s, np.float64)[~mask]
    if not len(off):
        return np.ones(len(mask))
    k = np.searchsorted(off, s)
    before = np.where(k > 0, s - off[np.maximum(k - 1, 0)], np.inf)
    after = np.where(k < len(off), off[np.minimum(k, len(off) - 1)] - s, np.inf)
    return np.clip(np.minimum(before, after) / over, 0.0, 1.0)


def walk_sides(
    tags: Sequence[Mapping[str, str]],
    along: np.ndarray,
    urban: np.ndarray,
    municipal: tuple[np.ndarray, np.ndarray] | None,
    s: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sidewalk (left, right) per station of a road driven along `s`: OSM `sidewalk*` tags
    first (`along`: the road runs along its way's direction there), then the municipal lines
    (a way they miss on both sides over its whole length is taken as not surveyed: a new
    road), then the rule (urban collectors and arterials both sides, a one-way carriageway of
    a divided road its outer (right) side only, local streets none). Only on `urban`
    stations; short gaps and stretches smoothed away (`smooth_runs`)."""
    from driftmaps.geometry.street_items import highway_rank

    n = len(tags)
    left = np.zeros(n, bool)
    right = np.zeros(n, bool)
    no_left = np.zeros(n, bool)  # OSM says there is none: never filled
    no_right = np.zeros(n, bool)
    cache: dict[int, tuple] = {}
    major = highway_rank("tertiary")
    surveyed = np.ones(n, bool)
    if municipal is not None:
        hit = np.asarray(municipal[0], bool) | np.asarray(municipal[1], bool)
        keys = np.array([id(t) for t in tags])
        for k in set(keys.tolist()):
            sel = keys == k
            if not hit[sel].any():
                surveyed[sel] = False
    for i, t in enumerate(tags):
        k = id(t)
        if k not in cache:
            one = {"yes": 1, "1": 1, "true": 1, "-1": -1}.get(
                str(t.get("oneway", "")).strip().lower(), 0)  # fmt: skip
            cache[k] = (sidewalk_sides(t), highway_rank(t.get("highway", "")) >= major, one)
        (ol, orr), is_major, one = cache[k]
        if not along[i]:
            ol, orr = orr, ol
        ml = bool(municipal[0][i]) if municipal is not None else False
        mr = bool(municipal[1][i]) if municipal is not None else False
        rule = (municipal is None or not surveyed[i]) and is_major
        flow = one if along[i] else -one  # its outer side is on the right of its traffic
        left[i] = ol if ol is not None else (ml or (rule and flow <= 0))
        right[i] = orr if orr is not None else (mr or (rule and flow >= 0))
        no_left[i], no_right[i] = ol is False, orr is False
    urban = np.asarray(urban, bool)
    if s is not None and n > 2:
        s = np.asarray(s, np.float64)
        left = smooth_runs(left, s, URBAN_MIN_RUN_M, fixed=no_left | ~urban)
        right = smooth_runs(right, s, URBAN_MIN_RUN_M, fixed=no_right | ~urban)
    return left & urban, right & urban


# --------------------------------------------------------------------------------------------
# The urban section around the network's side roads (polygons)
# --------------------------------------------------------------------------------------------

# Bands outward from the asphalt edge: (name, mesh material, index of its outer column in
# `section_offsets`). Fewer than the route's columns, to keep the vertex count down (the
# network has kilometres of them): the curb face and top are one band (its lift still follows
# `section_lift` at every vertex) and the terrain meets the sidewalk's back edge directly.
BANDS: tuple[tuple[str, str, int], ...] = (
    ("gutter", "kerb", 1),
    ("curb", "kerb", 3),
    ("boulevard", "boulevard", 4),
    ("walk", "sidewalk", 5),
)
PATH_BAND = ("path", "path")  # the asphalt paths beside the roads (name, mesh material)
# The boulevard where it is paved up to the curb (`geometry.paved_front`): no sidewalk to keep
# clear, but where a main street's trees, lamps and benches stand.
FRONT_BAND = ("front", "front")


def route_walks(model, section: RouteSection | None, keep=None) -> list[shapely.Geometry]:
    """The sidewalks and paths beside the route's own curbs, which are not in the network's
    `urban_bands`, and the boulevard where it is paved (`keep.hard_*`, the network's masks)."""
    if section is None or len(section.urban) != len(model):
        return []
    from driftmaps.geometry.road import footprint_polygon

    n = len(model)
    seg = section.urban[:-1] & section.urban[1:]
    offs = section_offsets(section.walk_w)[0]
    curb, near = (np.broadcast_to(offs[k], (n,)) + model.half_width for k in (3, 4))
    out = []
    for sgn, side in ((1.0, "left"), (-1.0, "right")):
        walk, path = getattr(section, f"walk_{side}"), getattr(section, f"path_{side}")
        on = walk | (path > 0)
        wide = path + np.where(walk, section.walk_w, 0.0)
        a = near + getattr(section, f"shift_{side}")
        hard = getattr(keep, f"hard_{side}", None)
        for lo, hi, m in ((a, a + wide, on[:-1] & on[1:]), (curb, a, hard)):
            if m is None:
                continue
            lines = [model.centre + model.left * (sgn * d)[:, None] for d in (lo, hi)]
            g = footprint_polygon(*(lines if sgn < 0 else lines[::-1]), seg & m)
            if not g.is_empty:
                out.append(g)
    return out


def route_fronts(model, keep) -> list[shapely.Geometry]:
    """The route's own boulevards that are paved up to the curb (`keep.front_*`); those of the
    network are its band "front"."""
    from driftmaps.geometry.road import footprint_polygon

    out = []
    lo, hi = (float(section_offsets(SIDEWALK_LOCAL_M)[0][k]) for k in (3, 4))
    for sgn, side in ((1.0, "left"), (-1.0, "right")):
        on = getattr(keep, f"front_{side}", None)
        if on is None or not np.any(on):
            continue
        a, b = (model.centre + model.left * (sgn * (model.half_width + d))[:, None]
                for d in (lo, hi))  # fmt: skip
        out.append(footprint_polygon(*((b, a) if sgn > 0 else (a, b)), on))
    return out


def walk_area(
    bands: Mapping[str, shapely.Geometry] | None, route: Sequence[shapely.Geometry] = ()
) -> shapely.Geometry | None:
    """The sidewalks and paths of a network's `urban_bands`, with those of the `route`
    (`route_walks`)."""
    got = [g for k in ("walk", "path") if (g := (bands or {}).get(k)) is not None] + list(route)
    return shapely.union_all(got) if len(got) > 1 else (got[0] if got else None)


def surveyed_walks(
    bands: dict[str, shapely.Geometry], base: shapely.Geometry, lines: Sequence[np.ndarray],
    exclude: shapely.Geometry | None, beside: shapely.Geometry, keep: shapely.Geometry,
    sidewalk_m: float = SIDEWALK_LOCAL_M,
) -> None:  # fmt: skip
    """Moves the sidewalks of `bands` onto the surveyed `lines`, with the grass up to them.
    `beside`: the strips beside the streets that have such a line; `keep`: areas (asphalt
    paths) that stay as they are."""
    offs, _ = section_offsets(sidewalk_m)
    near = base.buffer(WALK_REACH_M, quad_segs=4)
    shapely.prepare(near)
    lines = [shapely.LineString(ln) for ln in lines]
    lines = shapely.union_all([ln for ln in lines if near.intersects(ln)]).intersection(near)
    if lines.is_empty or "walk" not in bands:
        return
    curb = base.buffer(float(offs[3]), quad_segs=6).simplify(0.05).buffer(0)
    hug = base.buffer(float(offs[3]) + sidewalk_m, quad_segs=6).simplify(0.05).buffer(0)
    walk = lines.buffer(sidewalk_m / 2, cap_style="flat", join_style="mitre", mitre_limit=2.0)
    # Nearer to the curb than there is room for (or with a hand of grass between): right at it.
    close = float(offs[3]) + sidewalk_m / 2 + WALK_HUG_M
    close = lines.intersection(base.buffer(close, quad_segs=6)).buffer(sidewalk_m / 2 + WALK_HUG_M)
    walk = shapely.union(walk, hug.intersection(close))
    walk = _difference(walk, shapely.union(curb, keep))
    old = shapely.union(lines.buffer(WALK_BEFORE_M), beside).difference(keep)
    rest = _difference(bands["walk"], old)
    new = shapely.union(rest, walk)
    # The grass goes from the curb to the sidewalk, wherever that is.
    grass = shapely.union(bands["boulevard"], beside.difference(keep))
    grass = shapely.union(grass, _difference(bands["walk"], new).intersection(hug))
    if exclude is not None and not exclude.is_empty:
        new, grass = _difference(new, exclude), _difference(grass, exclude)
    others = [g for k, g in bands.items() if k not in ("walk", "boulevard")]
    grass = _difference(grass, shapely.union_all([new, curb, *others]))
    size = WALK_LEAST_M / 2.0
    for name, g in (("walk", new), ("boulevard", grass)):
        g = shapely.make_valid(g.buffer(-size).buffer(size, join_style="mitre", mitre_limit=2.0)
                               .intersection(g))  # fmt: skip
        bands[name] = shapely.union_all(
            [p for p in shapely.get_parts(g) if p.geom_type in ("Polygon", "MultiPolygon")])


WALK_REACH_M = 9.5  # a sidewalk line farther from the curbed asphalt is a path of its own
WALK_HUG_M = 0.5
WALK_BEFORE_M = 4.0  # the standard sidewalk this near a surveyed line is the same one
WALK_LEAST_M = 0.16  # narrower slivers are left out
BAND_SEG_M = 3.0  # longest boundary edge of the bands


def _difference(a: shapely.Geometry, b: shapely.Geometry) -> shapely.Geometry:
    """a - b, robust to GEOS topology errors on nearly coincident edges (Oakville,
    2026-12-15: "side location conflict"): retried on repaired and slightly grown
    geometry, else snap-rounded to 1 cm; a last failure keeps `a`."""
    for attempt in (
        lambda: a.difference(b),
        lambda: shapely.make_valid(a).difference(shapely.make_valid(b).buffer(0.002)),
        lambda: shapely.difference(a.buffer(0), b.buffer(0.005), grid_size=0.01),
    ):
        try:
            return attempt()
        except shapely.errors.GEOSException:
            continue
    return a


def urban_bands(
    base: shapely.Geometry,
    exclude: shapely.Geometry,
    no_walk: shapely.Geometry | None = None,
    sidewalk_m: float = SIDEWALK_LOCAL_M,
    paths: Mapping[float, tuple[shapely.Geometry, shapely.Geometry]] | None = None,
) -> dict[str, shapely.Geometry]:
    """The section's bands (`BANDS`) around the curbed asphalt `base`, as polygons, minus
    `exclude` (other surfaces). Buffers of the whole base, so the curb follows every corner's
    radius (curb returns) and every cul-de-sac bulb. Inside `no_walk` the sidewalk band is
    boulevard grass. `paths`: (beside, alone) areas per width added to the boulevard: inside
    `beside` an asphalt path lies between the boulevard and the sidewalk (which moves
    outwards), inside `alone` it replaces the sidewalk."""
    offs, _ = section_offsets(sidewalk_m)
    # Simplified once (5 cm), so neighbouring bands share the very same boundary vertices.
    rings = [base] + [base.buffer(float(offs[i]), quad_segs=6).simplify(0.05) for _, _, i in BANDS]
    # A 5 cm simplification can fold a narrow neck into a bow tie (GEOS then refuses the
    # difference: "side location conflict", Oakville 2026-12-15): repaired with buffer(0).
    rings = [r if r.is_valid else r.buffer(0) for r in rings]
    out: dict[str, shapely.Geometry] = {}
    # Cut by the very outlines of the other surfaces: a margin (1 cm until 2026-12) is a slit
    # between the asphalt and the gutter that the sky shows through.
    taken = exclude if exclude is not None and not exclude.is_empty else None
    for k, (name, _, _) in enumerate(BANDS):
        band = rings[k + 1].difference(rings[k])
        if taken is not None:
            band = _difference(band, taken)
        out[name] = band
    if no_walk is not None and not no_walk.is_empty and not out["walk"].is_empty:
        grass = out["walk"].intersection(no_walk)
        out["walk"] = out["walk"].difference(no_walk)
        out["boulevard"] = shapely.union(out["boulevard"], grass)
    o4 = float(offs[4])
    done = shapely.Polygon()
    for shift, (with_walk, only) in sorted((paths or {}).items()):
        with_walk = _difference(with_walk, done)
        only = _difference(only, shapely.union(done, with_walk))
        zone = shapely.union(with_walk, only)
        done = shapely.union(done, zone)
        if zone.is_empty:
            continue
        start = rings[3] if shift == 0 else base.buffer(o4 + shift, quad_segs=6).simplify(0.05)
        wide = [base.buffer(o4 + shift + w, quad_segs=6).simplify(0.05).buffer(0)
                for w in (PATH_BESIDE_M, PATH_BESIDE_M + sidewalk_m, PATH_M)]  # fmt: skip
        new = {
            "path": shapely.union(_difference(wide[0], start).intersection(with_walk),
                                  _difference(wide[2], start).intersection(only)),
            "walk": _difference(wide[1], wide[0]).intersection(with_walk),
            "boulevard": _difference(start, rings[3]).intersection(zone),
        }  # fmt: skip
        inner = _difference(rings[4], rings[3]).intersection(zone)
        for name in ("walk", "boulevard"):
            out[name] = _difference(out[name], inner)
        for name, geom in new.items():
            geom = _difference(geom, taken) if taken is not None else geom
            # An area reaches over the bands of the street round the corner: those stay.
            geom = _difference(geom, shapely.union_all([g for k, g in out.items() if k != name]))
            out[name] = shapely.union(out[name], geom) if name in out else geom
    return out


def band_heights(
    base: shapely.Geometry,
    height,
    sidewalk_m: float = SIDEWALK_LOCAL_M,
    mouths: shapely.Geometry | None = None,
    transition_m: float = 0.0,
):
    """height(xz) + the section's lift at the distance from `base`; inside `mouths` (driveway
    curb cuts) the curb drops to `DEPRESSED_CURB_M` and the boulevard ramps up from it, over
    `transition_m` beside them."""
    offs, lifts = section_offsets(sidewalk_m)
    o3, o4 = float(offs[3]), float(offs[4])
    l4 = float(lifts[4])
    # The edge as single segments in a tree: a town's outline has 100,000 of them, and measuring
    # to all of it from every vertex took a minute.
    lines = shapely.get_parts(base.boundary)
    xy, k = shapely.get_coordinates(lines, return_index=True)
    same = k[1:] == k[:-1]
    segs = shapely.linestrings(np.stack([xy[:-1][same], xy[1:][same]], axis=1))
    tree = shapely.STRtree(segs)
    cuts = shapely.get_parts(mouths) if mouths is not None else np.zeros(0, object)
    cuts = cuts[~shapely.is_empty(cuts)]
    cut_tree = shapely.STRtree(cuts)

    def fn(xz: np.ndarray) -> np.ndarray:
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        pts = shapely.points(xz)
        d = np.full(len(pts), np.nan)
        if len(segs):
            d = shapely.distance(segs[tree.nearest(pts)], pts)
        lift = section_lift(d, sidewalk_m)
        if len(cuts):
            away = shapely.distance(cuts[cut_tree.nearest(pts)], pts)
            cut = 1.0 - np.clip(away / max(transition_m, 1e-3), 0.0, 1.0)
            ramp = DEPRESSED_CURB_M + (l4 - DEPRESSED_CURB_M) * np.clip((d - o3) / (o4 - o3), 0, 1)
            low = np.where(d <= o3, np.minimum(lift, DEPRESSED_CURB_M), ramp)
            lift = np.where(d <= o4 + 1e-6, lift + cut * (low - lift), lift)
        return np.asarray(height(xz), np.float64) + lift

    return fn
