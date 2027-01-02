"""Where the built edge of a road swings out or in and back again although it runs on straight
before and after that, and no real curb swings with it.

Where the real edge cannot be read (under a tree, beside parked cars), or where nothing looks for
it (two halves of a street that become one), a road can get a dent. But no road has one of a
metre or more without a reason: a real bay or a crossing built out has its curb all along, and
the laser scan shows it. A swing without one is a mistake: the build reads such a place once
more and, if that does not help, lets the edge run straight on; the map check lists the rest."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import shapely
from scipy import sparse
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, uniform_filter1d
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from shapely.ops import substring

from driftmaps.geometry.curb_scan import steps
from driftmaps.geometry.outline_photo import (
    ACROSS_M,
    ALONG_M,
    AVERAGE_M,
    CURB_SURE,
    curb_of_road,
)
from driftmaps.geometry.street_curbs import GRASS_GREEN

LONG_M = (6.0, 8.0, 10.0, 13.0, 17.0, 20.0)  # the lengths of a swing looked for
STRAIGHT_M, STRAIGHT_OFF_M = 3.0, 0.5  # so far before and after it the edge runs along the chord
ALONG = 0.96  # cosine between the edge and the chord at both ends
DEEP_M = 1.2
REAL = 0.35  # with a curb along this share of the swing it is a real one
CHORD = 0.5  # a curb along so much of the straight line instead: surely wrong
LAWN, LAWN_LIGHT, LAWN_M = 0.7, 1.12, (0.8, 1.1, 1.4)  # an edge without a curb: grass beside it
NEAR_M = 0.75
REACH_M = 3.0
CUT_M = 15.0  # where the map ends
RING_M = 30.0
# A step aside: so many metres, within so many, between straight pieces that run the same way.
JOG_M, JOG_LONG_M, JOG_RUN_M = (1.0, 3.0), (2.0, 3.0, 4.5, 6.0, 8.0), 7.0
JOG_STRAIGHT_M, JOG_ALONG, JOG_SEEN_M = 0.3, 0.985, 0.6
END_LOOK_M, END_SURE = 1.8, 0.6
HAIR_WIDE_M, HAIR_LONG_M = 0.5, 1.0
THREAD_M, SLIT_M, THREAD_LONG_M = 0.05, 0.16, 0.2
# A bend to and fro: degrees per half metre that are none, apart by so much they are two, the
# least of each of the three, the straight between the first and the last of them, and how far
# into these the edge is laid anew.
BEND_SMOOTH_M, BEND_FLAT, BEND_GAP_M, BEND_TURNS = 1.0, 0.6, 3.0, 20.0
BEND_LONG_M, BEND_BESIDE_M = 14.0, 5.0
BEND_HELD = 0.7
# The same ground on both sides of an edge: so far from it, so little brighter or darker.
SAME_AT_M, SAME_LIGHT, SAME_CURB = (0.6, 2.2), 0.07, 0.2
BEND_M = (0.5, 3.0)  # so deep; what is deeper is a place to turn or a bay of its own
# A kink: the edge turns by so many degrees within a metre. It becomes a curve of one of these
# radii, if that changes so little.
KINK_TURN, KINK_M, KINK_STEP_M = 28.0, 1.0, 0.25
KINK_RADII_M, KINK_MOST_M2, KINK_NEAR_M = (2.5, 1.5, 0.9), 3.0, 0.6
# A wobble: shorter than `EVEN_LONG_M` and so far off an even line. The most an edge is moved for
# one, where the two lines are the same, and how near the end of a road none is looked for.
EVEN_TURN, EVEN_CORNER = 25.0, 100.0  # degrees in that length are a corner; how much stiffer
EVEN_LONG_M, EVEN_LEAST_M, EVEN_MOST_M, EVEN_NONE_M, EVEN_END_M = 8.0, 0.08, 0.25, 0.012, 18.0

# An edge that nothing holds (`unheld`): as stiff as for bends of that length, moved so much at
# the most and at the least, looked at so far beyond both ends; the degrees of bends it loses at
# the least, what share of them may be left, and how much the road itself may turn there.
LOOSE_LONG_M, LOOSE_MOST_M, LOOSE_LEAST_M, LOOSE_BESIDE_M = 30.0, 1.5, 0.25, 6.0
LOOSE_TURN, LOOSE_LESS, LOOSE_BEND, LOOSE_NONE_M = 12.0, 0.66, 20.0, 0.05
# What holds one: a curb this near (lower than a planter), along most of such a length; or along
# more than that share of what would be moved.
HELD_M, NO_CURB_M, HELD_LONG_M, HELD_MOST = 0.4, 0.3, 12.0, 0.35


def swings(ring: np.ndarray, least_m: float = DEEP_M) -> list[tuple[int, int, float]]:
    """(first point, number of steps, metres deep) of the swings of a closed outline `ring`
    (N, 2), a point every `ALONG_M`; the deepest first, none on top of another."""
    n = len(ring)
    at = np.arange(n)
    q = uniform_filter1d(ring, 5, axis=0, mode="wrap")
    t = np.roll(q, -2, axis=0) - np.roll(q, 2, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    few, found = int(STRAIGHT_M / ALONG_M), []
    for w in (int(v / ALONG_M) for v in LONG_M):
        if n < w + 2 * few:
            break
        end = (at + w) % n
        u = q[end] - q[at]
        long = np.hypot(*u.T)
        u /= np.maximum(long, 1e-9)[:, None]
        ok = long > 0.55 * w * ALONG_M
        ok &= ((t * u).sum(axis=1) > ALONG) & ((t[end] * u).sum(axis=1) > ALONG)
        for a, b in ((at, (at - few) % n), (end, (end + few) % n)):
            v = q[b] - q[a]
            ok &= np.abs(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]) < STRAIGHT_OFF_M
        k = np.flatnonzero(ok)
        if len(k):
            v = q[(k[:, None] + np.arange(w + 1)) % n] - q[k][:, None]
            deep = np.abs(v[..., 0] * u[k, 1, None] - v[..., 1] * u[k, 0, None]).max(axis=1)
            far = deep > least_m
            found += [(int(a), w, float(d)) for a, d in zip(k[far], deep[far], strict=True)]
    used, out = np.zeros(n, bool), []
    for k, w, deep in sorted(found, key=lambda f: (-f[2], f[1])):
        here = (k + np.arange(w + 1)) % n
        if used[here].mean() < 0.3:
            out.append((k, w, deep))
        used[here] = True
    return out


def jogs(ring: np.ndarray) -> list[tuple[int, int, float]]:
    """(first point, number of steps, metres) where a closed outline `ring` runs straight, steps
    aside and runs on straight the same way; with the `JOG_RUN_M` before and after it."""
    n, run = len(ring), int(JOG_RUN_M / ALONG_M)
    at = np.arange(n)
    q = uniform_filter1d(ring, 5, axis=0, mode="wrap")
    way = np.roll(q, -run, axis=0) - q  # of the straight piece that begins here
    way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
    v = q[(at[:, None] + np.arange(run + 1)) % n] - q[:, None]
    off = np.abs(v[..., 0] * way[:, None, 1] - v[..., 1] * way[:, None, 0]).max(axis=1)
    straight = off < JOG_STRAIGHT_M
    found = []
    for w in (int(v / ALONG_M) for v in JOG_LONG_M):
        if n < w + 4 * run:
            break
        last = (at + run + w) % n
        u = way + way[last]
        u /= np.maximum(np.hypot(*u.T), 1e-9)[:, None]
        v = q[last] - q[(at + run) % n]
        aside = np.abs(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0])
        ok = straight & straight[last] & ((way * way[last]).sum(axis=1) > JOG_ALONG)
        ok &= (aside > JOG_M[0]) & (aside < JOG_M[1]) & ((v * u).sum(axis=1) > 0.3 * aside)
        found += [(int(k), w + 2 * run, float(aside[k])) for k in np.flatnonzero(ok)]
    used, out = np.zeros(n, bool), []
    for k, w, d in sorted(found, key=lambda f: (-round(f[2] / 0.3), f[1])):
        here = (k + run + np.arange(w - 2 * run + 1)) % n
        if not used[here].any():
            out.append((k, w, d))
        used[(k + np.arange(w + 1)) % n] = True
    return out


def bends(ring: np.ndarray) -> list[tuple[int, np.ndarray, float]]:
    """Where a closed outline `ring` (N, 2) turns one way, back and the first way again within
    a few metres, as no corner of a road does: (first point, the line (M, 2) that turns but one
    way instead of these points, metres between the two)."""
    n = len(ring)
    q = gaussian_filter1d(ring, BEND_SMOOTH_M / ALONG_M, axis=0, mode="wrap")
    a = np.roll(q, -1, axis=0) - q
    b = np.roll(a, -1, axis=0)
    turn = np.degrees(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
    runs: list[list[float]] = []  # sign, first and last point, degrees
    for k in np.flatnonzero(np.abs(turn) > BEND_FLAT):
        sign = float(np.sign(turn[k]))
        if runs and runs[-1][0] == sign and k - runs[-1][2] <= BEND_GAP_M / ALONG_M:
            runs[-1][2] = k
            runs[-1][3] += abs(turn[k])
        else:
            runs.append([sign, k, k, abs(turn[k])])
    runs = [r for r in runs if r[3] >= BEND_TURNS]
    runs += [[r[0], r[1] + n, r[2] + n, r[3]] for r in runs[:2]]  # (round the ring's start)
    out = []
    for x, y, z in zip(runs, runs[1:], runs[2:], strict=False):
        if not x[0] == -y[0] == z[0] or (z[1] - x[2]) * ALONG_M > BEND_LONG_M or x[1] >= n:
            continue
        ends = []
        for r, other, back in ((x, z, True), (z, x, False)):
            # (in the middle of the corner's own curve; where the bulge's foot runs out)
            k = np.arange(r[1], r[2] + 1)
            done = np.cumsum(np.abs(turn[k % n]))
            at = int(k[np.searchsorted(done, 0.5 * done[-1])])
            if r[3] < other[3]:
                at = int(r[1] if back else r[2])
            most = int(BEND_BESIDE_M / ALONG_M)
            ends.append(max(at, int(y[1]) - most) if back else min(at, int(y[2]) + most))
        first, last = ends
        here = np.arange(first, last + 1)
        p = ring[here % n]
        t0, t1 = (q[(k + 1) % n] - q[(k - 1) % n] for k in (first, last))
        long = float(np.hypot(*(p[-1] - p[0])))
        t0, t1 = (long * t / max(float(np.hypot(*t)), 1e-9) for t in (t0, t1))
        u = np.linspace(0.0, 1.0, len(here))[:, None]
        line = ((1 + 2 * u) * (1 - u) ** 2 * p[0] + u * (1 - u) ** 2 * t0
                + u**2 * (3 - 2 * u) * p[-1] + u**2 * (u - 1) * t1)  # fmt: skip
        deep = float(shapely.distance(shapely.points(p), shapely.LineString(line)).max())
        out.append((first % n, line, deep))
    return out


def real_jog(patch, p: np.ndarray, normal: np.ndarray, green=None) -> bool:
    """Whether the edge `p` that steps aside does so with a real curb, or with the asphalt."""
    run = int(JOG_RUN_M / ALONG_M)
    way = p[run] - p[0] + p[-1] - p[-1 - run]
    way /= np.hypot(*way)
    aside = (p - p[run // 2])[:, 0] * way[1] - (p - p[run // 2])[:, 1] * way[0]
    aside /= aside[-1 - run // 2]
    step = (aside > 0.15) & (aside < 0.85)  # (not the straight pieces, which may well be real)
    step[len(p) // 2] = True
    if _curbed(patch, p, normal)[step].mean() >= REAL:
        return True
    off = asphalt_ends(patch, p, normal, green)[step]
    seen = off[np.isfinite(off)]
    return len(seen) >= 0.5 * len(off) and bool(np.mean(np.abs(seen - 0.1) < JOG_SEEN_M) > 0.7)


def real_bend(patch, p: np.ndarray, normal: np.ndarray, line: np.ndarray, green=None) -> bool:
    """Whether the edge `p` that bends to and fro does so with the real one, which might as well
    run along `line` (N, 2)."""
    off = shapely.distance(shapely.points(p), shapely.LineString(line))
    far = off > 0.4 * off.max()
    curb = _curbed(patch, p, normal)[far].mean()
    if curb >= BEND_HELD:  # (near enough to both of them, if they lie that near each other)
        return True
    t = np.gradient(line, axis=0)
    out = np.stack([t[:, 1], -t[:, 0]], axis=1) / np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    out *= np.where((out * normal).sum(axis=1) < 0.0, -1.0, 1.0)[:, None]
    here, there = (_ends_at(asphalt_ends(patch, q, n, green)[far])
                   for q, n in ((p, normal), (line, out)))  # fmt: skip
    if there and not here:
        return False
    return bool(here or curb >= REAL)


def same_ground(patch, p: np.ndarray, normal: np.ndarray, green=None) -> bool:
    """Whether the ground goes on beyond the edge `p` as it is before it: a lane through a paved
    lot or a gravel yard, whose own edge nobody can see, there or here."""
    if _curbed(patch, p, normal).mean() > SAME_CURB:
        return False
    beside = np.linspace(*SAME_AT_M, 6)[None, :, None]
    sides = [p[:, None] + sign * normal[:, None] * beside for sign in (-1.0, 1.0)]
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        road, other = (np.nanmean(patch.lights(at), axis=1) for at in sides)
        unlike = np.abs(other / road - 1.0)
        if not np.isfinite(unlike).mean() > 0.3 or not np.nanmedian(unlike) < SAME_LIGHT:
            return False
        if green is None:
            return True
        return bool(np.nanmedian(green(sides[1].reshape(-1, 2))) < GRASS_GREEN)


def _ends_at(off: np.ndarray) -> bool:
    """Whether the asphalt ends right at a line, from how far past it (`asphalt_ends`)."""
    seen = off[np.isfinite(off)]
    return len(seen) >= 0.3 * len(off) and bool(abs(np.median(seen)) < 0.5)


def _curbed(patch, p: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """(N,) whether a real curb stands at the points `p`."""
    across = np.arange(-REACH_M, REACH_M + 0.5 * ACROSS_M, ACROSS_M)
    size = int(AVERAGE_M / ALONG_M)
    rise = steps(patch.heights, p, normal, across,
                 lambda v: uniform_filter1d(v, size, axis=0, mode="nearest"))  # fmt: skip
    return curb_of_road(rise, ACROSS_M)[:, np.abs(across) < NEAR_M].max(axis=1) > CURB_SURE


LEFT_M2, LEFT_WIDE_M, LEFT_LONG_M, LEFT_APART_M = 0.3, 0.35, 1.5, 0.5
LEFT_WAS, LEFT_IS = 0.7, 0.3  # shares of a curb along the old edge and the new one


def off_their_curbs(
    before: shapely.Geometry, now: shapely.Geometry, patch
) -> list[shapely.Polygon]:
    """Where the edge of the road `before` ran along a real curb, and that of the same road
    `now` runs somewhere without one: the ground between the two."""
    out = []
    for p in shapely.get_parts(before.symmetric_difference(now)):
        if p.geom_type != "Polygon" or p.area < LEFT_M2:
            continue
        if p.buffer(-0.5 * LEFT_WIDE_M).is_empty:
            continue
        was = _curb_share(before, now, p.buffer(0.02), patch)
        now_ = _curb_share(now, before, p.buffer(0.02), patch)
        if was is not None and now_ is not None and was >= LEFT_WAS and now_ <= LEFT_IS:
            out.append(p)
    return out


def _curb_share(road, other, near, patch) -> float | None:
    """Along how much of the `road`'s edge in `near` there is a real curb, where that of the
    `other` road is not beside it; None: no such edge."""
    edge = shapely.line_merge(shapely.union_all(road.boundary.intersection(near)))
    seen = []
    for g in shapely.get_parts(edge):
        if g.geom_type != "LineString" or g.length < LEFT_LONG_M:
            continue
        at = np.arange(0.0, g.length, ALONG_M)
        p = shapely.get_coordinates(shapely.line_interpolate_point(g, at))
        t = np.gradient(gaussian_filter1d(p, 2.0, axis=0, mode="nearest"), axis=0)
        n = np.stack([t[:, 1], -t[:, 0]], axis=1) / np.maximum(np.hypot(*t.T)[:, None], 1e-9)
        if shapely.contains_xy(road, *(p + 0.2 * n).T).mean() > 0.5:
            n = -n
        apart = shapely.distance(shapely.points(p), other.boundary) > LEFT_APART_M
        seen.append(_curbed(patch, p, n)[apart])
    seen = [v for v in seen if len(v)]
    return float(np.concatenate(seen).mean()) if seen else None


def _lawn(patch, p: np.ndarray, normal: np.ndarray, green=None) -> np.ndarray:
    """(N,) whether the ground beside the edge is grass: brighter to the laser than the road and,
    with a photo, `green` in that."""
    at = normal[:, None] * np.array(LAWN_M)[:, None]
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        out, road = (np.nanmean(patch.lights(p[:, None] + s * at), axis=1) for s in (1.0, -1.0))
        lawn = out > LAWN_LIGHT * road
        if green is None:
            return lawn
        at = (p[:, None] + at).reshape(-1, 2)
        return lawn & (np.nanmean(green(at).reshape(len(p), -1), axis=1) > GRASS_GREEN)


def real_swing(patch, p: np.ndarray, normal: np.ndarray, deep: float, green=None) -> bool:
    """Whether the edge `p` (N, 2; `normal` away from the road) that swings `deep` metres off
    the line from its first to its last point does so with the real one."""
    u = (p[-1] - p[0]) / np.hypot(*(p[-1] - p[0]))
    off = (p - p[0])[:, 0] * u[1] - (p - p[0])[:, 1] * u[0]
    out = np.abs(off) > 0.4 * deep
    if not out.any() or _curbed(patch, p, normal)[out].mean() >= REAL:
        return True
    side = np.array([u[1], -u[0]])
    chord = p[0] + ((p - p[0]) @ u)[:, None] * u
    side = np.repeat(side[None] * np.sign(side @ (normal[0] + normal[-1])), len(p), axis=0)
    if _curbed(patch, chord, side)[out].mean() > CHORD:
        return False
    return bool(_lawn(patch, p, normal, green)[out].mean() > LAWN)


def every(ring, step_m: float) -> np.ndarray:
    """Points (N, 2) of a closed line about every `step_m`."""
    at = shapely.get_coordinates(ring)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(at, axis=0).T))])
    to = np.arange(int(s[-1] / step_m)) * s[-1] / int(s[-1] / step_m)
    return np.stack([np.interp(to, s, at[:, k]) for k in (0, 1)], axis=1)


def asphalt_ends(patch, p: np.ndarray, normal: np.ndarray, green=None) -> np.ndarray:
    """(N,) how far outside the built edge `p` the asphalt ends in the laser's light and the
    photo's `green`; NaN where nothing else begins within `END_LOOK_M`: a driveway, a tree."""
    across = np.arange(-END_LOOK_M, END_LOOK_M + 0.05, 0.1)
    at = p[:, None] + normal[:, None] * across[None, :, None]
    size = int(AVERAGE_M / ALONG_M)
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore")
        light = patch.lights(at)
        light = light / np.nanmedian(light[:, across < -0.5])
        know = np.isfinite(light)
        few = uniform_filter1d(know.astype(float), size, axis=0, mode="nearest")
        light = uniform_filter1d(np.where(know, light, 0.0), size, axis=0, mode="nearest")
        other = light / np.maximum(few, 1e-9) > LAWN_LIGHT
        if green is not None:
            leaf = green(at.reshape(-1, 2)).reshape(light.shape)
            other |= uniform_filter1d(leaf, size, axis=0, mode="nearest") > GRASS_GREEN
    other = np.where(few > 0.2, other, np.nan).astype(float)
    seen = np.isfinite(other).mean(axis=1) > 0.8
    other = np.nan_to_num(other, nan=0.5)
    n = len(across)
    before = np.cumsum(other, axis=1)
    k = np.arange(4, n - 4)
    step = (before[:, -1:] - before[:, k]) / (n - 1 - k) - before[:, k] / (k + 1)
    best = step.argmax(axis=1)
    sure = step[np.arange(len(p)), best] > END_SURE
    return np.where(seen & sure, across[k[best]] + 0.05, np.nan)


@dataclass(frozen=True)
class Swing:
    p: np.ndarray  # (N, 2) the edge from where it leaves the straight line to where it is back
    out: np.ndarray  # (N, 2) away from the road
    deep: float
    middle: np.ndarray  # its deepest point
    jog: bool = False  # does not come back: a step aside (`jogs`)
    line: np.ndarray | None = None  # (N, 2) where the edge would run without a bend to and fro

    @property
    def half_m(self) -> float:
        return 0.5 * len(self.p) * ALONG_M

    @property
    def piece(self) -> shapely.Geometry:
        """What lies between the edge and the straight line."""
        if self.line is not None:
            return shapely.make_valid(shapely.Polygon(np.concatenate([self.p, self.line[::-1]])))
        return shapely.make_valid(shapely.Polygon(self.p)).buffer(0)

    @property
    def into(self) -> bool:
        """Whether it swings into the road, not out of it."""
        chord = 0.5 * (self.p[0] + self.p[-1]) - self.middle
        return bool(chord @ self.out[int(np.hypot(*(self.p - self.middle).T).argmin())] > 0.0)


def find(
    road: shapely.Geometry, scan, green=None, ends: np.ndarray | None = None,
    least_m: float = DEEP_M,
) -> list[Swing]:  # fmt: skip
    """The swings of the `road`'s edges (with the islands in it) that the laser `scan` has no
    curb for. `green`: the photo's NDVI at points. `ends` (N, 2): where the map's roads stop."""
    tree, looks = cKDTree(ends) if ends is not None and len(ends) else None, []
    for poly in shapely.get_parts(road.buffer(0.15).buffer(-0.15)):
        if poly.geom_type != "Polygon":
            continue
        for ring in (poly.exterior, *poly.interiors):
            if ring.length < RING_M:
                continue
            p = every(ring, ALONG_M)
            n = len(p)
            t = np.roll(p, -2, axis=0) - np.roll(p, 2, axis=0)
            t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
            normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
            aside = jogs(p)
            rows = [(*f, True) for f in aside]
            rows += [(*f, False) for f in swings(p, least_m)
                     if not any((k + w // 2 - f[0]) % n <= f[1] and d > 0.7 * f[2]
                                for k, w, d in aside)]  # fmt: skip
            for k, w, deep, jog in rows:
                here = (k + np.arange(w + 1)) % n
                q, out = p[here], normal[here]
                if shapely.contains_xy(poly, *(q + 0.4 * out).T).mean() > 0.5:
                    out = -out
                u = q[-1] - q[0]
                far = np.abs((q - q[0])[:, 0] * u[1] - (q - q[0])[:, 1] * u[0])
                middle = q[len(q) // 2 if jog else int(np.argmax(far))]
                one = Swing(q, out, deep, middle, jog)
                if tree is None or tree.query(one.middle)[0] > CUT_M:
                    looks.append(one)
            for k, line, deep in bends(p):
                here = (k + np.arange(len(line))) % n
                if not BEND_M[0] < deep < BEND_M[1]:
                    continue
                q, out = p[here], normal[here]
                if shapely.contains_xy(poly, *(q + 0.4 * out).T).mean() > 0.5:
                    out = -out
                middle = q[len(q) // 2]
                if tree is None or tree.query(middle)[0] > CUT_M:
                    looks.append(Swing(q, out, deep, middle, True, line))
    patches = scan.patches([(f.middle, 2.0 * f.half_m + f.deep + REACH_M + 2.0) for f in looks])
    wrong: list[Swing] = []
    for f, patch in zip(looks, patches, strict=True):
        if patch is None:
            continue
        if f.line is not None:
            real = real_bend(patch, f.p, f.out, f.line, green)
        elif f.jog:
            real = real_jog(patch, f.p, f.out, green)
        else:
            real = real_swing(patch, f.p, f.out, f.deep, green)
        if not real:
            wrong.append(f)
    # (one place is put right in one way)
    others = [f.middle for f in wrong if f.line is None]
    return [f for f in wrong if f.line is None
            or not any(np.hypot(*(m - f.p).T).min() < 1.0 for m in others)]  # fmt: skip


def hairs(road: shapely.Geometry) -> list[shapely.Polygon]:
    """The slivers along the `road`'s edges that are no road: left where a strip of it was taken
    off beside a new curb."""
    r = HAIR_WIDE_M / 2.0
    out = road.difference(road.buffer(-r).buffer(1.1 * r))
    return [p.buffer(0.01) for p in shapely.get_parts(out)
            if p.geom_type == "Polygon" and p.length > 2.0 * HAIR_LONG_M]  # fmt: skip


def threads(road: shapely.Geometry) -> shapely.Geometry:
    """What of the `road` is as thin as a thread: it lies beside an edge that was moved a few
    centimetres, and would get a curb of its own."""
    r = THREAD_M / 2.0
    thick = road.buffer(-r, quad_segs=2).buffer(1.5 * r, quad_segs=2)
    return _longer(road.difference(thick)).buffer(0.005, quad_segs=1)


def slits(road: shapely.Geometry) -> shapely.Geometry:
    """The cuts in the `road` and along its edges that are only some centimetres wide."""
    r = SLIT_M / 2.0
    shut = road.buffer(r, quad_segs=2).buffer(-r, quad_segs=2)
    return _longer(shut.difference(road)).buffer(0.005, quad_segs=1)


def _longer(thin: shapely.Geometry) -> shapely.Geometry:
    parts = [p for p in shapely.get_parts(thin)
             if p.geom_type == "Polygon" and p.length > 2.0 * THREAD_LONG_M]  # fmt: skip
    return shapely.union_all(parts) if parts else shapely.Polygon()


def kinks(road: shapely.Geometry, ends: np.ndarray | None = None) -> np.ndarray:
    """(N, 2) where the `road`'s edges turn more sharply than a curb does; not at the `ends`."""
    out = [np.zeros((0, 2))]
    for poly in shapely.get_parts(road):
        for ring in (poly.exterior, *poly.interiors) if poly.geom_type == "Polygon" else ():
            if ring.length < RING_M:
                continue
            p = every(ring, KINK_STEP_M)
            k = round(KINK_M / KINK_STEP_M)
            a, b = p - np.roll(p, k, axis=0), np.roll(p, -k, axis=0) - p
            turn = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))
            out.append(p[np.abs(turn) > np.radians(KINK_TURN)])
    at = np.concatenate(out)
    if len(at) and ends is not None and len(ends):
        at = at[cKDTree(ends).query(at)[0] > CUT_M]
    return at


def without_kinks(road: shapely.Geometry, at: np.ndarray) -> tuple[list, list]:
    """(what to add to the `road`, what to take off it) for curves in place of the kinks `at`."""
    more, less = [], []
    if not len(at):
        return more, less
    far = 2.0 * KINK_RADII_M[0]
    for place in shapely.get_parts(shapely.union_all(shapely.buffer(shapely.points(at), 1.5))):
        x0, z0, x1, z1 = place.bounds
        here = shapely.clip_by_rect(road, x0 - 2 * far, z0 - 2 * far, x1 + 2 * far, z1 + 2 * far)
        here, core = shapely.make_valid(here), place.buffer(far)
        todo = shapely.points(at[shapely.contains_xy(place, *at.T)])
        for radius in KINK_RADII_M:  # (the largest curve that leaves a narrow lane open)
            whole = here.buffer(radius).buffer(-2.0 * radius).buffer(radius)
            near = shapely.MultiPoint(todo)
            for a, b, to in ((whole, here, more), (here, whole, less)):
                got = [q for q in shapely.get_parts(a.difference(b.buffer(0.005)).buffer(0))
                       if 0.005 < q.area < KINK_MOST_M2 and core.contains(q)
                       and q.distance(near) < KINK_NEAR_M]  # fmt: skip
                to += [q.buffer(0.01) for q in got]
                if got:
                    todo = todo[shapely.distance(todo, shapely.union_all(got)) > KINK_NEAR_M]
            if not len(todo):
                break
    return more, less


def evened(
    ring: np.ndarray, most_m: float = EVEN_MOST_M, held: np.ndarray | None = None
) -> np.ndarray:
    """The closed line `ring` (N, 2), a point every `ALONG_M`, as curbs are laid: straight lines
    and arcs that go over into each other. (What is held down is the change of its curvature: a
    line and an arc have none.) No point moves by much more than `most_m`. Where nothing holds it
    (not `held`, (N,)) the line is much stiffer."""
    n = len(ring)
    d = sparse.eye(n, format="csc")
    d = sparse.csc_matrix((np.ones(n), (np.arange(n), (np.arange(n) + 1) % n)), (n, n)) - d
    d = d @ d @ d
    stiff = (EVEN_LONG_M / (2.0 * np.pi * ALONG_M)) ** 6 * (d.T @ d)
    # (round a corner the curve is short itself: only what is shorter still is a wobble there)
    q = gaussian_filter1d(ring, 1.0 / ALONG_M, axis=0, mode="wrap")
    k = int(0.5 * EVEN_LONG_M / ALONG_M)
    a, b = q - np.roll(q, k, axis=0), np.roll(q, -k, axis=0) - q
    turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1)))
    corner = maximum_filter1d((turn > np.radians(EVEN_TURN)).astype(float), k, mode="wrap")
    corner = uniform_filter1d(corner, k, mode="wrap")
    w, out = np.ones(n), ring
    if held is not None:
        w = np.where(held, 1.0, (EVEN_LONG_M / LOOSE_LONG_M) ** 6)
    w = w + EVEN_CORNER * corner
    for _ in range(6):
        out = splu(sparse.csc_matrix(sparse.diags(w) + stiff)).solve(w[:, None] * ring)
        off = np.hypot(*(out - ring).T)
        if (off <= most_m).all():
            break
        w *= np.where(off > most_m, np.clip((off / most_m) ** 3, 1.5, 30.0), 1.0)
    return out


def wobbles(road: shapely.Geometry, ends: np.ndarray | None = None, stands=None) -> list[Wobble]:
    """Where the `road`'s edges stray from straight lines and arcs by more than a curb does; not
    at the `ends` of the map's roads nor at what `stands` in the road (islands are cast whole)."""
    tree, out = cKDTree(ends) if ends is not None and len(ends) else None, []
    for poly in shapely.get_parts(road):
        for ring in (poly.exterior, *poly.interiors) if poly.geom_type == "Polygon" else ():
            if ring.length < RING_M:
                continue
            p = every(ring, ALONG_M)
            q = evened(p)
            way = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
            way /= np.maximum(np.hypot(*way.T), 1e-9)[:, None]
            # (beside the line: where the edge folds, its points also shift along it)
            off = np.abs((q - p)[:, 0] * way[:, 1] - (q - p)[:, 1] * way[:, 0])
            much = off > EVEN_LEAST_M
            if tree is not None and much.any():
                much &= tree.query(p)[0] > EVEN_END_M
            if stands is not None and much.any():
                much[much] = ~shapely.dwithin(stands, shapely.points(p[much]), 1.5)
            if not much.any():
                continue
            for a, b in _runs(much, off):
                k = np.arange(a, b + 1) % len(p)
                edge = _between(ring, a / len(p), b / len(p))  # (itself: `p` cuts its corners)
                piece = shapely.make_valid(shapely.Polygon(np.concatenate([edge, q[k][::-1]])))
                worst = k[np.argmax(np.where(much[k], off[k], 0.0))]
                out.append(Wobble(piece, p[worst], float(off[worst])))
    return out


def unheld(
    road: shapely.Geometry, scan, green=None, ends: np.ndarray | None = None, stands=None
) -> list[Wobble]:  # fmt: skip
    """Where the `road`'s edges bend to and fro with neither a curb nor the end of the asphalt
    beside them (paving flush with the road, planters, parked cars), though the road there runs
    on as good as straight."""
    tree, looks = cKDTree(ends) if ends is not None and len(ends) else None, []
    for poly in shapely.get_parts(road):
        for ring in (poly.exterior, *poly.interiors) if poly.geom_type == "Polygon" else ():
            if ring.length < RING_M:
                continue
            p = every(ring, ALONG_M)
            n, none = len(p), np.zeros(len(p), bool)
            q = evened(p, LOOSE_MOST_M, none)
            off = np.hypot(*(q - p).T)
            much = off > LOOSE_LEAST_M
            if tree is not None and much.any():
                much &= tree.query(p)[0] > EVEN_END_M
            if stands is not None and much.any():
                much[much] = ~shapely.dwithin(stands, shapely.points(p[much]), 1.5)
            if not much.any():
                continue
            more = int(LOOSE_BESIDE_M / ALONG_M)
            runs = [np.arange(a - more, b + more + 1)[:n] % n
                    for a, b in _runs(much, off, LOOSE_NONE_M) if _straighter(p, q, a, b)]
            if runs:
                looks.append((poly, ring, p, much, runs))
    at = [p[k] for _, _, p, _, runs in looks for k in runs]
    patches = iter(scan.patches([
        (0.5 * (q.min(axis=0) + q.max(axis=0)), 0.5 * float(np.ptp(q, axis=0).max()) + 6.0)
        for q in at]))  # fmt: skip
    out = []
    for poly, ring, p, much, runs in looks:
        n, seen, held = len(p), np.ones(len(p), bool), np.ones(len(p), bool)
        for k in runs:
            if (patch := next(patches)) is None:
                continue
            t = p[(k + 2) % n] - p[(k - 2) % n]
            normal = np.stack([t[:, 1], -t[:, 0]], axis=1) / np.hypot(*t.T)[:, None]
            if shapely.contains_xy(poly, *(p[k] + 0.4 * normal).T).mean() > 0.5:
                normal = -normal
            seen[k] = there = _holds(patch, p[k], normal, green)
            size = int(HELD_LONG_M / ALONG_M)
            held[k] &= uniform_filter1d(there.astype(float), size, mode="nearest") > 0.6
        if held.all():
            continue
        q = evened(p, LOOSE_MOST_M, held)
        off = np.hypot(*(q - p).T)
        for a, b in _runs(much & ~held & (off > LOOSE_LEAST_M), off, LOOSE_NONE_M):
            if not _straighter(p, q, a, b):
                continue
            k = np.arange(a, b + 1) % n
            if seen[k][off[k] > LOOSE_LEAST_M].mean() > HELD_MOST:  # (a short one, but real)
                continue
            edge = _between(ring, a / n, b / n)
            piece = shapely.make_valid(shapely.Polygon(np.concatenate([edge, q[k][::-1]])))
            worst = k[int(np.argmax(off[k]))]
            out.append(Wobble(piece, p[worst], float(off[worst])))
    return out


def _holds(patch, p: np.ndarray, normal: np.ndarray, green=None) -> np.ndarray:
    """(N,) whether right at the points `p` of an edge a curb stands or the asphalt ends."""
    across = np.arange(-REACH_M, REACH_M + 0.5 * ACROSS_M, ACROSS_M)
    size = int(AVERAGE_M / ALONG_M)
    rise = steps(patch.heights, p, normal, across,
                 lambda v: uniform_filter1d(v, size, axis=0, mode="nearest"))  # fmt: skip
    curb = np.where(rise > NO_CURB_M, 0.0, curb_of_road(rise, ACROSS_M))
    seen = curb[:, np.abs(across) < HELD_M].max(axis=1) > CURB_SURE
    return seen | (np.abs(asphalt_ends(patch, p, normal, green) - 0.05) < HELD_M)


def _straighter(p: np.ndarray, q: np.ndarray, a: int, b: int) -> bool:
    """Whether the closed line `q` runs on straight from point `a` to `b` where `p` bends to and
    fro."""
    more = int(LOOSE_BESIDE_M / ALONG_M)
    if b - a + 2 * more > len(p) // 2:
        return False
    k = np.arange(a - more, b + more + 1)
    turns = []
    for line in (p, q):
        z = gaussian_filter1d(line, 2.0 / ALONG_M, axis=0, mode="wrap")
        v = z[(k + 2) % len(p)] - z[(k - 2) % len(p)]
        turns.append(np.degrees(np.unwrap(np.arctan2(v[:, 1], v[:, 0]))))
    was, now = (float(np.abs(np.diff(t)).sum()) for t in turns)
    return was - now > LOOSE_TURN and now < LOOSE_LESS * was and (
        abs(turns[1][-1] - turns[1][0]) < LOOSE_BEND)


def even_out(road: shapely.Geometry, found: list[Wobble]) -> tuple:
    """(what to add to the `road`, what to take off it) for even lines in place of wobbles."""
    whole = shapely.union_all([w.piece for w in found])
    more = whole.difference(road).buffer(0.01, quad_segs=1)
    return more, whole.intersection(road).buffer(0.01, quad_segs=1).difference(more)


@dataclass(frozen=True)
class Wobble:
    piece: shapely.Geometry  # between the edge and the even line
    at: np.ndarray
    off_m: float


def _between(ring, a: float, b: float) -> np.ndarray:
    """The points of a closed line from share `a` of its length on to `b` (up to one more)."""
    if b <= 1.0:
        return shapely.get_coordinates(substring(ring, a, b, normalized=True))
    parts = (substring(ring, *w, normalized=True) for w in ((a, 1.0), (0.0, b - 1.0)))
    return np.concatenate([shapely.get_coordinates(g) for g in parts])


def _runs(
    much: np.ndarray, off: np.ndarray, none_m: float = EVEN_NONE_M
) -> list[tuple[int, int]]:
    """(first, last) of the stretches of a closed line round the places `much`, each to where the
    two lines meet on both sides."""
    n, still = len(much), off > none_m
    out, done = [], np.zeros(n, bool)
    for k in np.flatnonzero(much):
        if done[k]:
            continue
        a = b = int(k)
        while still[a % n] and k - a < n // 2:
            a -= 1
        while still[b % n] and b - k < n // 2 - 1:
            b += 1
        done[np.arange(a, b + 1) % n] = True
        out.append((a % n, a % n + b - a))
    return out


def road_ends(route: np.ndarray, sides, joints) -> np.ndarray:
    """(N, 2) where the map's roads stop (the `route`'s middle line, the side roads): cut there,
    not built. `joints`: the middles of its intersections and junctions. (A lane that begins at
    the edge of a street, far from any of them, has no end there.)"""
    loose = [r.xz[k] for r in sides for k, to in ((0, r.start), (-1, r.end))
             if to[0] in ("end", "cut")]  # fmt: skip
    ends = np.array([route[0], route[-1], *loose], float)
    if not len(joints):
        return ends
    return ends[cKDTree(np.asarray(joints, float)).query(ends)[0] > 2.0]


def ndvi(pixels):
    """How green the photo is at points; None without a photo."""
    from driftmaps.geometry.aerial_ground import leafiness

    return None if pixels is None else lambda q: leafiness(pixels(q))
