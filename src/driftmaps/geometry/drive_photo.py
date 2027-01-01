"""Where a town house's driveway really is, read from the aerial photo.

The ground between a house and its street is looked at in columns along the house's width: a
driveway is pavement all the way from the kerb to the wall, a lawn is green, a front walk is
pavement too but narrow. `find_drives` gives per house the paved strips and the side they are
on; the garage door goes there (`house_shapes`, `detail.houses`, `buildings`) and the driveway
starts at the door (`network.build_driveways`). A corner house can so turn out to face its other
street, and a row whose garages stand on a lane behind it to have no driveway in front at all.

Where the photo says nothing clear (no photo, tree crowns by the lidar) the result is None and
the layers go by their own rules, as before."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import shapely

__all__ = ["Drives", "find_drives", "greenness"]

PhotoFn = Callable[[np.ndarray], np.ndarray]  # (N, 2) XZ -> (N, 4) R, G, B, NIR or NaN

COLUMN_M = 0.4
DEPTHS = np.linspace(0.06, 0.86, 14)  # from the wall to the kerb
WALL_CLEAR_M = 0.8  # eaves, and the photo's lean
SIDE_M = 1.2  # a driveway may lie this far beside the house
STREET_M = 32.0  # wall to the street's edge, at most
NEAR_M = 2.5  # and at least
PAVED = 0.10  # `greenness` below this: asphalt, concrete, pavers, cars
# The laser scan's light: a lawn 0.8 to 0.95, concrete 0.65 to 0.8, asphalt 0.2 to 0.6.
LAWN_LIGHT, ASPHALT_LIGHT = 0.79, 0.62
PALE = 0.06  # as bright but less green than this: new concrete
SOME_GREEN = 0.25  # greener is grass or a hedge, however dark
STRIP = 0.72  # share of a column that is paved, for a driveway
CLEAR = 0.78  # so much of the best `MIN_W_M`: a driveway, though cars or shadows cut it up
ROW_M = 16.0  # a longer front is a row of homes, each with its own driveway or none
ROW_CLEAR = 0.65  # so much, for one more driveway of a row
MAYBE = 0.55  # so much: the likely place, if no other side has a driveway; less: none at all
OVER_M = 0.6  # a driveway may reach this far past its house
MIN_W_M = 2.2  # narrower is a front walk
SURE = 0.6  # share of the points with a photo
CROWN_M = 2.5  # branches this high over the ground hide it
CROWN_WALL_M = 2.0  # not this close to the house: its own eaves are that high too


def greenness(px: np.ndarray) -> np.ndarray:
    """(N,) NDVI of (N, 4) R, G, B, NIR: pavement about 0.05, a lawn 0.15 to 0.5."""
    px = np.asarray(px, float)
    return (px[:, 3] - px[:, 0]) / np.maximum(px[:, 3] + px[:, 0], 1.0)


@dataclass(frozen=True)
class Drives:
    """What the photo shows before one house. `out`: unit XZ direction from the house to the
    street its driveway is on; `strips`: the paved strips as (from, to) along `along`, in
    metres of `xz @ along`; none: a lawn, and no driveway on any side."""

    out: np.ndarray
    strips: tuple[tuple[float, float], ...]

    @property
    def along(self) -> np.ndarray:
        return np.array([-self.out[1], self.out[0]])

    def spot(self, origin: np.ndarray, axis: np.ndarray, lo: float, hi: float
             ) -> tuple[float, float] | None:  # fmt: skip
        """(middle, width) of the driveway of a house or unit that reaches from `lo` to `hi`
        metres along `axis` from `origin`; None where the photo shows none before it."""
        best = None
        base = self.out * float(origin @ self.out) - origin
        for s0, s1 in self.strips:
            a, b = sorted(float((self.along * s + base) @ axis) for s in (s0, s1))
            a, b = max(a, lo - OVER_M), min(b, hi + OVER_M)
            if b - a >= MIN_W_M - 0.2 and (best is None or b - a > best[1]):
                best = 0.5 * (a + b), b - a
        return best


def _wall(ring: np.ndarray, t: np.ndarray, n: np.ndarray, s: np.ndarray) -> np.ndarray:
    """(K,) how far out along `n` the outline reaches at each `s` (metres along `t`)."""
    a, b = ring, np.roll(ring, -1, axis=0)
    sa, sb, da, db = a @ t, b @ t, a @ n, b @ n
    lo, hi = np.minimum(sa, sb), np.maximum(sa, sb)
    q = np.clip(s, lo.min() + 1e-3, hi.max() - 1e-3)[:, None]
    f = (q - sa) / np.where(np.abs(sb - sa) < 1e-9, 1e-9, sb - sa)
    d = np.where((q >= lo) & (q <= hi) & (hi - lo > 1e-6), da + f * (db - da), -np.inf)
    return d.max(axis=1)


@dataclass
class _Look:
    """One side of one house: its columns and the photo points in them."""

    house: int
    n: np.ndarray
    s: np.ndarray
    pts: np.ndarray  # (K, D, 2)
    front: bool


def _look(k, ring, n, front, lines, half, tree, walls, wall_tree) -> _Look | None:
    t = np.array([-n[1], n[0]])
    s = np.arange((ring @ t).min() - SIDE_M, (ring @ t).max() + SIDE_M + 1e-6, COLUMN_M)
    wall = _wall(ring, t, n, s)
    # The street's edge: straight between what three rays hit.
    at, far = [], []
    for i in (len(s) // 6, len(s) // 2, len(s) - 1 - len(s) // 6):
        p = t * s[i] + n * (wall[i] + 0.1)
        ray = shapely.LineString([p, p + n * (STREET_M + 12.0)])
        best = math.inf
        for j in tree.query(ray, predicate="intersects"):
            hit = shapely.get_coordinates(lines[j].intersection(ray))
            if len(hit):
                best = min(best, float(((hit - p) @ n).min()) - half[j])
        if NEAR_M < best < STREET_M:
            at.append(s[i])
            far.append(wall[i] + best)
    if len(at) < 2:
        return None
    a, b = np.polyfit(at, far, 1) if len(at) > 1 else (0.0, far[0])
    if abs(a) > 0.7:
        return None
    kerb = a * s + b
    mid = shapely.LineString([t * s[len(s) // 2] + n * (wall.max() + 0.3),
                              t * s[len(s) // 2] + n * (kerb[len(s) // 2] - 0.3)])  # fmt: skip
    if any(j != k for j in wall_tree.query(mid, predicate="intersects")):
        return None
    d0 = wall + WALL_CLEAR_M
    depth = d0[:, None] + (np.maximum(kerb - d0, 0.5))[:, None] * DEPTHS[None, :]
    return _Look(k, n, s, s[:, None, None] * t + depth[..., None] * n, front)


def _strips(look: _Look, green: np.ndarray
            ) -> tuple[list[tuple[float, float]], float, tuple[float, float]] | None:  # fmt: skip
    """(paved strips, the most paved share of a driveway's width, where that is) of one side;
    None without a clear photo, or where a driveway may lie hidden under a tree."""
    ok = np.isfinite(green)
    if ok.mean() < SURE:
        return None
    share = np.where(ok, green < PAVED, False).sum(axis=1) / np.maximum(ok.sum(axis=1), 1)
    share[ok.mean(axis=1) < 0.5] = 0.0  # too little of the column to go by
    smooth = np.convolve(np.pad(share, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    on = smooth >= STRIP
    out = []
    edge = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
    for a, b in edge.reshape(-1, 2):
        s0, s1 = look.s[a] - COLUMN_M / 2, look.s[b - 1] + COLUMN_M / 2
        if s1 - s0 >= MIN_W_M:
            out.append((float(s0), float(s1)))
    wide = max(1, round(MIN_W_M / COLUMN_M))
    mean = np.convolve(share, np.ones(wide) / wide, mode="valid")
    i = int(np.argmax(mean))
    if len(look.s) * COLUMN_M > ROW_M and (out or mean[i] >= CLEAR):
        for j in np.argsort(-mean, kind="stable"):  # those that cars and shadows cut up
            s0, s1 = look.s[j] - COLUMN_M / 2, look.s[j + wide - 1] + COLUMN_M / 2
            if mean[j] < ROW_CLEAR:
                break
            if all(s1 < a or s0 > b for a, b in out):
                out.append((float(s0), float(s1)))
        out.sort()
    spot = (float(look.s[i] - COLUMN_M / 2), float(look.s[i + wide - 1] + COLUMN_M / 2))
    if not out and mean[i] < CLEAR:
        maybe = np.where(ok, green < PAVED, True).mean(axis=1)
        hidden = np.convolve(~ok.all(axis=1), np.ones(wide) / wide, mode="valid") > 0
        if (hidden & (np.convolve(maybe, np.ones(wide) / wide, mode="valid") >= CLEAR)).any():
            return None
    return out, float(mean[i]), spot


def _lit(looks: Sequence[_Look], scan) -> np.ndarray:
    """(N,) how brightly the laser scan shows the points of `looks`; NaN where a car stands,
    -1 where there is no scan."""
    of: dict[int, list[int]] = {}
    for i, q in enumerate(looks):
        of.setdefault(q.house, []).append(i)
    out = [np.full(q.pts.shape[:2], -1.0) for q in looks]
    places = []
    for mine in of.values():
        xy = np.concatenate([looks[i].pts.reshape(-1, 2) for i in mine])
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        places.append((0.5 * (lo + hi), 0.5 * float((hi - lo).max()) + 1.0))
    for mine, patch in zip(of.values(), scan.patches(places), strict=True):
        if patch is None:
            continue
        for i in mine:
            pts = looks[i].pts
            out[i] = np.asarray(patch.lights(pts.reshape(-1, 2)), float).reshape(pts.shape[:2])
    return np.concatenate([q.ravel() for q in out])


def _by_the_light(green: np.ndarray, light: np.ndarray) -> np.ndarray:
    """`greenness` (N,) put right by the scan's `light`: dark asphalt is often a little green in
    the photo, and a worn lawn in early spring hardly is. What stands on it is not known."""
    with np.errstate(invalid="ignore"):
        some = green < SOME_GREEN
        out = np.where((light >= 0.0) & (light < ASPHALT_LIGHT) & some, 0.0, green)
        out = np.where((light > LAWN_LIGHT) & (green > PALE), np.maximum(out, 2.0 * PAVED), out)
        return np.where(np.isnan(light) & (green >= PAVED) & some, np.nan, out)


def find_drives(
    rings: Sequence[np.ndarray],
    fronts: Sequence[np.ndarray | None],
    streets: Sequence[tuple[np.ndarray, float]],
    photo: PhotoFn,
    walls: Sequence[np.ndarray] | None = None,
    canopy: Callable[[np.ndarray], np.ndarray] | None = None,
    scan=None,
) -> Mapping[int, Drives]:
    """The driveways of the houses `rings` (outlines in XZ) by index. `fronts`: the way each
    faces by the map (None: leave it out); `streets`: (centre line XZ, half width) of every
    built one; `walls`: outlines of all buildings, the houses first, in the same order;
    `canopy`: the lidar's height above the ground at XZ points, for the trees over them;
    `scan`: a `curb_scan.CurbScan`, whose light tells asphalt from worn lawn."""
    streets = [q for q in streets if len(q[0]) > 1]
    if not streets:
        return {}
    lines = [shapely.LineString(xz) for xz, _ in streets]
    half = [float(h) for _, h in streets]
    tree = shapely.STRtree(lines)
    polys = [shapely.Polygon(r) for r in (rings if walls is None else walls)]
    wall_tree = shapely.STRtree(polys)
    looks: list[_Look] = []
    for k, (ring, n) in enumerate(zip(rings, fronts, strict=True)):
        if n is None:
            continue
        n = np.asarray(n, float)
        for m in (n, np.array([-n[1], n[0]]), np.array([n[1], -n[0]]), -n):
            got = _look(k, np.asarray(ring, float), m, m is n, lines, half, tree, polys, wall_tree)
            if got is not None:
                looks.append(got)
    if not looks:
        return {}
    at = np.concatenate([q.pts.reshape(-1, 2) for q in looks])
    green = greenness(photo(at))
    if scan is not None:
        green = _by_the_light(green, _lit(looks, scan))
    clear = green
    if canopy is not None:
        away = np.concatenate([
            np.linalg.norm(q.pts - q.pts[:, :1], axis=2).ravel() for q in looks
        ]) + WALL_CLEAR_M  # fmt: skip
        with np.errstate(invalid="ignore"):
            crown = (np.asarray(canopy(at), float) > CROWN_M) & (away > CROWN_WALL_M)
        clear = np.where(crown, np.nan, green)
    sides: dict[int, list] = {}
    hidden = set()  # houses whose front the trees hide
    i = 0
    for q in looks:
        m = q.pts.shape[0] * q.pts.shape[1]
        shape = q.pts.shape[:2]
        sides.setdefault(q.house, []).append((q, _strips(q, green[i : i + m].reshape(shape))))
        if q.front and _strips(q, clear[i : i + m].reshape(shape)) is None:
            hidden.add(q.house)
        i += m
    out: dict[int, Drives] = {}
    for k, got in sides.items():
        seen = [(q, r) for q, r in got if r is not None]
        if not seen or not seen[0][0].front:
            continue
        q, (strips, best, spot) = seen[0]
        if not strips:
            other = [(sum(b - a for a, b in r[0]), j) for j, (_, r) in enumerate(seen) if r[0]]
            if best >= CLEAR or (best >= MAYBE and not other):
                strips = [spot]
            elif other:  # a corner house: its driveway is on the other street
                q, (strips, best, spot) = seen[max(other)[1]]
        if strips or k not in hidden:
            out[k] = Drives(q.n, tuple(strips))
    return out
