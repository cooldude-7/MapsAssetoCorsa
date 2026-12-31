"""The colours of house walls, read off street photos (`geo.street_photos`).

For every building the photos that look at one of its walls are found by geometry: the camera
stands within `REACH_M` in front of the wall, the wall lies inside the picture and no other
building in between. A few photos that together show the most buildings are downloaded and each
wall is sampled on a grid of points above the storefront and below the eave. Of these pixels:

- foliage (green) and glass or sky (blue) are dropped, after the picture's white balance is set
  by the road in front of the camera, which is grey;
- brightness is measured against the same road (exposures differ by a factor of three between
  two photos). A wet or salted road shifts a whole drive, snow or a shadow on it a single photo,
  so every drive and every photo gets one more gain, the one that makes its walls as bright as
  the others show them. The typical wall ends at the brightness of the typical wall style, and
  half way to its warm tint: asphalt is not quite grey (`_even_out`);
- the largest group of like pixels is the wall (`_mode`); windows, signs and trim are smaller
  or many-coloured.

A colour counts when two photos agree on it (`AGREE`), or a single one is very clear. Large views
count more than small ones, and the photos of one drive less than those of several: a car that is
off its true place shows the neighbour's wall again and again.
`wall_colours` returns the colours, `paint_walls` gives each building the nearest wall style of
its kind (brick tones, painted walls; siding on houses). The shops of a row are measured
one by one. Buildings no photo shows, and those whose wall the map describes, keep what they had
(taking a measured neighbour's wall instead was tried and came out worse).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geo.street_photos import StreetPhoto, project

if TYPE_CHECKING:
    from driftmaps.geometry.buildings import Building

log = logging.getLogger(__name__)

__all__ = ["WallColour", "paint_walls", "pick_points", "to_lab", "wall_colours"]

REACH_M = (4.0, 60.0)
EYE_M = 1.7
MIN_WALL_M = 3.0
SLANT = 0.22  # cosine between the wall's normal and the line of sight at least this
WORTH = (1.0, 0.8, 0.35, 0.2)  # what a building's first, second... photo is worth
MAX_ASK = 3000  # cameras asked for
MAX_PHOTOS = 220  # photos downloaded
NU, NV = 14, 12  # sample points along and up a wall
ROAD_LIN = 0.19  # the asphalt's linear grey: sRGB 120
PLAUSIBLE_L = (22.0, 125.0)  # lighter or darker than any wall: the road misled us
WHITEST_L = 93.0
LIKE = 9.0  # Lab distance within which two pixels are the same paint
AGREE = 15.0
MIN_SHARE = 0.25
SURE_SHARE = 0.42
BRICK_CHROMA = 17.0
DARK = 45.0  # a road this dark: dusk, or a shot against the light
WALL_LIN = 0.25  # the typical wall's linear brightness: the middle of the wall styles
WALL_AB = (3.0, 11.0)  # and its tint (Lab a, b)


@dataclass(frozen=True)
class WallColour:
    lab: np.ndarray
    photos: int  # how many agree
    share: float  # of the sampled points


def _linear(srgb: np.ndarray) -> np.ndarray:
    c = np.asarray(srgb, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lab(lin: np.ndarray) -> np.ndarray:
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.clip(np.asarray(lin, np.float64), 0.0, 4.0) @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)  # fmt: skip


def to_lab(srgb) -> np.ndarray:
    """sRGB (0-255) -> CIE Lab."""
    return _lab(_linear(np.asarray(srgb, np.float64)))


@dataclass
class _Walls:
    owner: np.ndarray  # building index
    a: np.ndarray  # (N, 2) XZ
    b: np.ndarray
    normal: np.ndarray
    length: np.ndarray


@dataclass
class _Shop:
    """One shop of a row (`Building.row`), looked at like a building."""

    of: int  # building index
    unit: int
    polygon: shapely.Polygon
    eave_h: float
    ground_y: float
    use: str
    category: str


def shops_of(buildings: Sequence[Building]) -> list[_Shop]:
    """The shops of all rows; `wall_colours` numbers them after the buildings."""
    out = []
    for k, b in enumerate(buildings):
        for u, (p, q, _) in enumerate(b.row):
            mid = shapely.Point(0.5 * (p + q))
            top = max([b.eave_y, *(v.eave_y for v in b.levels if v.polygon.distance(mid) < 0.6)])
            out.append(_Shop(k, u, b.polygon, top - b.ground_y, b.ground_y, b.use, b.category))
    return out


def _walls(buildings: Sequence[Building]) -> _Walls:
    own, a, b = [], [], []
    shop = len(buildings)
    for h in buildings:
        for p, q, _ in h.row:
            own.append(np.array([shop]))
            a.append(np.asarray(p, np.float64)[None])
            b.append(np.asarray(q, np.float64)[None])
            shop += 1
    for k, h in enumerate(buildings):
        if h.canopy is not None or h.category == "shed" or h.area_m2 < 40.0:
            continue
        ring = np.asarray(h.ring, np.float64)
        nxt = np.roll(ring, -1, axis=0)
        keep = np.linalg.norm(nxt - ring, axis=1) >= MIN_WALL_M
        if h.row and h.ground_edges is not None:  # its fronts are the shops' above
            keep &= ~np.asarray(h.ground_edges, bool)
        own.append(np.full(int(keep.sum()), k))
        a.append(ring[keep])
        b.append(nxt[keep])
    if not own:
        z = np.zeros((0, 2))
        return _Walls(np.zeros(0, int), z, z, z, np.zeros(0))
    p, q = np.concatenate(a), np.concatenate(b)
    ln = np.linalg.norm(q - p, axis=1)
    d = (q - p) / ln[:, None]
    return _Walls(np.concatenate(own), p, q, np.stack([-d[:, 1], d[:, 0]], axis=1), ln)


def pick_points(
    points: Sequence[tuple[str, float, float, float]], xz: np.ndarray,
    buildings: Sequence[Building], most: int = MAX_ASK,
) -> list[str]:  # fmt: skip
    """Ids of the photos worth asking the camera of: near a building, spread out (a handful of
    the newest per 8 m), places with stores first. `points` newest first, `xz` their places."""
    w = _walls(buildings)
    if not len(points) or not len(w.owner):
        return []
    big = np.array([b.category == "commercial" for b in [*buildings, *shops_of(buildings)]])
    big = big[w.owner]
    mid = 0.5 * (w.a + w.b)
    near = cKDTree(mid).query(xz)[0] <= REACH_M[1]
    shop = (cKDTree(mid[big]).query(xz)[0] <= 30.0) if big.any() else np.zeros(len(xz), bool)
    seen: dict[tuple[int, int], int] = {}
    order: list[tuple[int, int]] = []
    for i in np.flatnonzero(near):
        cell = (int(xz[i][0] // 8.0), int(xz[i][1] // 8.0))
        n = seen[cell] = seen.get(cell, 0) + 1
        if n <= 12:
            order.append(((0 if shop[i] else 6) + n, int(i)))
    order.sort()
    return [points[i][0] for _, i in order[:most]]


def _grid(a, b, y0: float, y1: float) -> np.ndarray:
    """(NU * NV, 3) XYZ points on the wall a-b between the heights y0 and y1."""
    u, v = np.meshgrid(np.linspace(0.1, 0.9, NU), np.linspace(y0, y1, NV))
    p = np.asarray(a)[None, :] + u.reshape(-1, 1) * (np.asarray(b) - np.asarray(a))[None, :]
    return np.stack([p[:, 0], v.reshape(-1), p[:, 1]], axis=1)


def _band(b: Building) -> tuple[float, float]:
    """The heights (m above the ground) between which the wall itself shows."""
    lo = 0.9
    if b.use:  # above the shop windows, awnings and parked cars
        lo = 4.7 if b.eave_h >= 6.5 else 3.7 if b.eave_h >= 5.0 else 2.6
    return lo, max(b.eave_h - 0.35, lo + 0.5)


def _rays(points: np.ndarray, eye: np.ndarray) -> np.ndarray:
    d = points - eye
    return np.stack([d[:, 0], -d[:, 2], d[:, 1]], axis=1)  # east, north, up


def _views(photos: Sequence[StreetPhoto], at: np.ndarray, buildings: Sequence[Building | _Shop],
           w: _Walls) -> list[tuple[int, int, int, float]]:  # fmt: skip
    """(photo, building, wall, score): which photo shows which wall, and how large."""
    mid = 0.5 * (w.a + w.b)
    pairs = []
    for i, js in enumerate(cKDTree(mid).query_ball_point(at, REACH_M[1])):
        pairs += [(i, j) for j in js]
    if not pairs:
        return []
    ij = np.array(pairs)
    d = at[ij[:, 0]] - mid[ij[:, 1]]
    dist = np.linalg.norm(d, axis=1)
    cos = (d * w.normal[ij[:, 1]]).sum(axis=1) / np.maximum(dist, 1e-9)
    ok = (dist >= REACH_M[0]) & (cos >= SLANT)
    ij, dist, cos = ij[ok], dist[ok], cos[ok]
    if not len(ij):
        return []
    polys = np.array([b.polygon.buffer(-0.4) for b in buildings if not isinstance(b, _Shop)])
    tree = shapely.STRtree(polys)
    lines = shapely.linestrings(np.stack([at[ij[:, 0]], mid[ij[:, 1]]], axis=1))
    hit, _ = tree.query(lines, predicate="intersects")
    free = np.ones(len(ij), bool)
    free[hit] = False
    out = []
    by_photo: dict[int, list[int]] = {}
    for n in np.flatnonzero(free):
        by_photo.setdefault(int(ij[n, 0]), []).append(n)
    for i, ns in by_photo.items():
        pts = []
        for n in ns:
            b = buildings[w.owner[ij[n, 1]]]
            lo, hi = _band(b)
            y = b.ground_y + 0.5 * (lo + hi)
            j = ij[n, 1]
            e = np.array([[0.2], [0.5], [0.8]])
            p = w.a[j] + e * (w.b[j] - w.a[j])
            pts.append(np.stack([p[:, 0], np.full(3, y), p[:, 1]], axis=1))
        owner = [buildings[w.owner[ij[n, 1]]] for n in ns]
        eye = np.array([[at[i][0], b.ground_y + EYE_M, at[i][1]] for b in owner])
        rays = _rays(np.concatenate(pts), np.repeat(eye, 3, axis=0))
        shown = project(photos[i], rays)[2].reshape(-1, 3).all(axis=1)
        for n, s in zip(ns, shown, strict=True):
            if s:
                j = ij[n, 1]
                size = min(w.length[j], 15.0) * cos[n] / dist[n]
                out.append((i, int(w.owner[j]), int(j), float(min(size, 1.0))))
    return out


def _choose(views: list[tuple[int, int, int, float]], weight: np.ndarray, most: int) -> list[int]:
    """The photos that show the most. A building's second photo is worth less than its first and
    so on (`WORTH`), so that few buildings are left without any."""
    by_photo: dict[int, dict[int, float]] = {}
    for i, k, _, s in views:
        if s >= 0.05:
            by_photo.setdefault(i, {})
            by_photo[i][k] = max(by_photo[i].get(k, 0.0), s)
    has = {v[1]: 0 for v in views}
    chosen: list[int] = []

    def worth(i: int) -> float:
        return sum(weight[k] * (0.3 + s) * WORTH[has[k]]
                   for k, s in by_photo[i].items() if has[k] < len(WORTH))  # fmt: skip

    gain = {i: worth(i) for i in by_photo}
    while gain and len(chosen) < most:
        i = max(gain, key=lambda n: (gain[n], -n))
        now = worth(i)
        if now < gain[i] - 1e-9:  # stale: other photos have shown these meanwhile
            gain[i] = now
            if now <= 0:
                del gain[i]
            continue
        del gain[i]
        chosen.append(i)
        for k in by_photo[i]:
            has[k] += 1
    return chosen


def _road(p: StreetPhoto, img: np.ndarray) -> np.ndarray | None:
    """The linear colour of the road ahead of the camera, None when it cannot be told."""
    f = p.matrix[2]
    h = math.hypot(f[0], f[1])
    if h < 0.3 or p.camera == "spherical":
        return None
    fwd, side = np.array([f[0], f[1]]) / h, np.array([f[1], -f[0]]) / h
    u, v = np.meshgrid(np.linspace(5.0, 14.0, 10), np.linspace(-1.6, 1.6, 7))
    en = u.reshape(-1, 1) * fwd + v.reshape(-1, 1) * side
    x, y, ok = project(p, np.concatenate([en, np.full((len(en), 1), -EYE_M)], axis=1))
    if ok.sum() < 15:
        return None
    px = _pixels(img, x[ok], y[ok])
    med = np.median(px, axis=0)
    if not DARK <= med.mean() <= 235.0:
        return None
    return _linear(med)


def _pixels(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    c = np.clip((x * w).astype(int), 0, w - 1)
    r = np.clip((y * h).astype(int), 0, h - 1)
    return img[r, c].astype(np.float64)


def _mode(lab: np.ndarray) -> np.ndarray:
    """The largest group of like colours (a mask)."""
    scaled = lab * np.array([0.7, 1.0, 1.0])  # light and shade on one wall
    d = np.linalg.norm(scaled[:, None, :] - scaled[None, :, :], axis=2)
    near = d < LIKE
    return near[int(near.sum(axis=1).argmax())]


def _measure(p: StreetPhoto, img: np.ndarray, eye: np.ndarray, pts: np.ndarray,
             above: Sequence[np.ndarray]):  # fmt: skip
    """(linear colour, share) of the wall points `pts` in one photo, or None. A "wall" that
    looks like all the points `above` the eaves (just above them, and far above them: the house
    may be taller than the map says) is the sky or a tree in front of it."""
    x, y, ok = project(p, _rays(pts, eye))
    if ok.sum() < 0.6 * len(pts):
        return None
    road = _road(p, img)
    if road is None:
        return None
    grey = float(road.mean())
    gain = np.clip(grey / np.maximum(road, 1e-4), 0.75, 1.35) * (ROAD_LIN / grey)
    lin = _linear(_pixels(img, x[ok], y[ok])) * gain
    r, g, b = lin.T
    keep = ~((g > 1.08 * r) & (g > 1.12 * b)) & (b < 1.25 * r) & (lin.mean(axis=1) > 0.004)
    if keep.sum() < 12:
        return None
    group = _mode(_lab(lin[keep]))
    colour = np.median(lin[keep][group], axis=0)
    same = []
    for points in above:
        x, y, ok = project(p, _rays(points, eye))
        if ok.sum() >= 12:
            over = _lab(_linear(_pixels(img, x[ok], y[ok])) * gain)
            same.append((np.linalg.norm(over - _lab(colour), axis=1) < LIKE).mean() > 0.4)
    if same and all(same):
        return None
    return colour, float(group.sum()) / len(pts)


def _even_out(
    seen: list[tuple[int, str, int, np.ndarray, float]],
) -> list[tuple[int, np.ndarray, float]]:
    """(building, Lab, share) of the measurements (building, drive, photo, linear colour,
    share), each drive and each photo brought to the brightness of the others (alternating
    medians)."""
    who = np.unique([m[0] for m in seen], return_inverse=True)[1]
    drive = np.unique([m[1] for m in seen], return_inverse=True)[1]
    photo = np.unique([m[2] for m in seen], return_inverse=True)[1]
    lum = np.log(np.array([max(float(m[3].mean()), 1e-4) for m in seen]))

    def medians(v: np.ndarray, of: np.ndarray) -> np.ndarray:
        return np.array([np.median(v[of == i]) for i in range(int(of.max()) + 1)])

    n, few = np.bincount(drive), np.bincount(photo)
    gain, own = np.zeros(len(n)), np.zeros(len(few))
    for _ in range(12):
        rest = medians(lum + gain[drive] + own[photo], who)[who] - lum
        gain = medians(rest - own[photo], drive) * n / (n + 2.0)
        own = medians(rest - gain[drive], photo) * few / (few + 3.0)
    level = medians(lum + gain[drive] + own[photo], who)
    typical = (math.log(WALL_LIN) - float(np.median(level))) * len(level) / (len(level) + 5.0)
    k = np.exp(gain[drive] + own[photo] + typical)
    lab = np.array([_lab(m[3] * k[i]) for i, m in enumerate(seen)])
    for c, usual in zip((1, 2), WALL_AB, strict=True):
        level = medians(lab[:, c], who)
        lab[:, c] += 0.5 * (usual - float(np.median(level))) * len(level) / (len(level) + 5.0)
    # Haze and a dirty windscreen wash the colours out: a drive's strong ones (its brick) are
    # brought to the strength brick has.
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    for i in range(len(gain)):
        if n[i] >= 6:
            strong = float(np.percentile(chroma[drive == i], 80))
            lab[drive == i, 1:] *= min(max(BRICK_CHROMA / max(strong, 1.0), 1.0), 2.0)
    return [(m[0], lab[i], m[4]) for i, m in enumerate(seen)]


def wall_colours(
    buildings: Sequence[Building], photos: Sequence[StreetPhoto], at: np.ndarray,
    images: Callable[[list[StreetPhoto]], dict[str, np.ndarray]], most: int = MAX_PHOTOS,
) -> dict[int, WallColour]:  # fmt: skip
    """Building index (or, after the last building, `shops_of` index) -> its wall's
    colour. `at`: the photos' places (XZ); `images(photos)` gives the pictures by photo id."""
    w = _walls(buildings)
    if not len(w.owner) or not len(photos):
        return {}
    buildings = [*buildings, *shops_of(buildings)]
    views = _views(photos, np.asarray(at, np.float64), buildings, w)
    weight = np.array([3.0 if b.category == "commercial" else 1.0 for b in buildings])
    chosen = _choose(views, weight, most)
    got = images([photos[i] for i in chosen])
    use = {i for i in chosen if photos[i].id in got}
    best: dict[tuple[int, int], tuple[int, float]] = {}  # (photo, building) -> its best wall
    for i, k, j, s in views:
        if i in use and s > best.get((i, k), (0, 0.0))[1]:
            best[i, k] = (j, s)
    seen: list[tuple[int, str, int, np.ndarray, float]] = []
    size = []
    for (i, k), (j, s) in best.items():
        b = buildings[k]
        lo, hi = _band(b)
        pts = _grid(w.a[j], w.b[j], b.ground_y + lo, b.ground_y + hi)
        top = b.ground_y + max(b.eave_h, hi)
        above = [_grid(w.a[j], w.b[j], top + 1.5, top + 4.5),
                 _grid(w.a[j], w.b[j], top + 6.0, top + 9.0)]  # fmt: skip
        eye = np.array([at[i][0], b.ground_y + EYE_M, at[i][1]])
        m = _measure(photos[i], got[photos[i].id], eye, pts, above)
        if m is not None and m[1] >= MIN_SHARE:
            seen.append((k, photos[i].sequence, i, *m))
            size.append(s)
    if not seen:
        return {}
    found: dict[int, list[tuple[np.ndarray, float, float, str]]] = {}
    for (k, lab, share), s, m in zip(_even_out(seen), size, seen, strict=True):
        if PLAUSIBLE_L[0] <= lab[0] <= PLAUSIBLE_L[1]:
            lab[0] = min(lab[0], WHITEST_L)
            found.setdefault(k, []).append((lab, share, math.sqrt(s), m[1]))
    out: dict[int, WallColour] = {}
    for k, ms in found.items():
        labs = np.array([m[0] for m in ms])
        share = np.array([m[1] for m in ms])
        d = np.linalg.norm((labs[:, None] - labs[None]) * np.array([0.5, 1.0, 1.0]), axis=2)
        like = d < AGREE
        drive = np.array([m[3] for m in ms])
        same = (like & (drive[:, None] == drive[None])).sum(axis=1)
        vote = share * np.array([m[2] for m in ms]) / np.sqrt(same)
        i = int((like * vote[None, :]).sum(axis=1).argmax())
        n = int(like[i].sum())
        if n < 2 and (len(ms) > 1 or share[i] < SURE_SHARE):
            continue
        out[k] = WallColour(np.average(labs[like[i]], axis=0, weights=vote[like[i]]), n,
                            float(share[like[i]].mean()))  # fmt: skip
    log.info("wall colours: %d buildings from %d photos", len(out), len(use))
    return out


# --------------------------------------------------------------------------------------------
# The nearest wall style
# --------------------------------------------------------------------------------------------

_BRICKS = ("brick_red", "brick_pale_red", "brick_orange", "brick_brown", "brick_umber",
           "brick_taupe", "brick_tan", "brick_buff", "brick_grey", "brick_charcoal")  # fmt: skip
_PAINTED = ("render_white", "render_grey", "render_charcoal", "stucco")
_NEUTRAL = frozenset({"brick_charcoal", "render_grey", "render_charcoal", "eifs_grey",
                      "eifs_charcoal", "siding_grey"})  # fmt: skip
_SIDING = ("siding_white", "siding_cream", "siding_grey", "siding_blue", "siding_tan",
           "siding_brown")  # fmt: skip
# Large buildings keep the family their use gave them, in its nearest colour.
_FAMILIES = (
    ("apartment_light", "apartment_brick", "apartment_red", "apartment_buff"),
    ("institutional_buff", "institutional_red", "precast_ribbon"),
    ("metal_panel", "metal_panel_blue", "precast", "steel_white"),
    ("eifs_light", "eifs_tan", "eifs_grey", "eifs_charcoal", *_BRICKS),
)
_HOMES = ("house", "townhouse")
# Hardly any house wears these, but one in the shade of a tree is measured like them.
_SELDOM = frozenset({"brick_charcoal", "siding_brown", "siding_blue"})
SELDOM_D = 5.0
_GLASS = frozenset({"curtain_wall", "panel_glass", "parking_deck", "ribbon_brown", "ribbon_buff"})


def _choices(b: Building) -> tuple[str, ...]:
    if b.wall_tagged or b.wall_style in _GLASS or b.category in ("barn", "garage", "shed"):
        return ()
    for family in _FAMILIES:
        if b.wall_style in family and b.wall_style not in _BRICKS:
            return family
    if b.category in ("house", "townhouse"):
        return _BRICKS + _SIDING + ("stucco",)
    return _BRICKS + _PAINTED


def nearest_style(
    lab: np.ndarray, names: Sequence[str], rgb: dict[str, np.ndarray],
    seldom: Collection[str] = (),
) -> str:  # fmt: skip
    """The style of `names` nearest to a measured colour: hue and strength of colour before
    brightness, which shade changes. A `seldom` one must be nearer by `SELDOM_D`."""
    lab = np.asarray(lab, np.float64).copy()
    strength = math.hypot(lab[1], lab[2])
    if lab[0] < 62.0 and lab[1] >= 3.5 and lab[2] > 0.5 and strength < 12.0:
        # A weak red on a darkish wall is brick behind haze or in the shade: paint is neutral.
        lab[1:] *= min(12.0 / strength, 2.2)
        names = [n for n in names if n not in _NEUTRAL] or list(names)
    elif strength >= 9.0 and (lab[1] >= 3.0 or lab[2] >= 6.0):  # a clear colour is never grey
        names = [n for n in names if n not in _NEUTRAL] or list(names)
    cols = to_lab(np.array([rgb[n] for n in names]))
    d = np.linalg.norm((cols - lab) * np.array([0.55, 1.0, 1.0]), axis=1)
    d += np.array([SELDOM_D * (n in seldom) for n in names])
    return names[int(d.argmin())]


def paint_walls(
    buildings: Sequence[Building], colours: dict[int, WallColour], rgb: dict[str, np.ndarray]
) -> dict[str, int]:
    """Give the buildings the wall style nearest their measured colour. `rgb`: style -> its
    mean sRGB. Their meshes are made again."""
    from driftmaps.geometry.buildings import _wall_starts

    stats = {"measured": len(colours), "changed": 0}
    shops = shops_of(buildings)
    for k, c in sorted(colours.items()):
        if k >= len(buildings):
            shop = shops[k - len(buildings)]
            b = buildings[shop.of]
            p, q, was = b.row[shop.unit]
            new = nearest_style(c.lab, [n for n in _BRICKS + _PAINTED if n in rgb], rgb)
            stats["changed"] += new != was
            b.row = (*b.row[: shop.unit], (p, q, new), *b.row[shop.unit + 1 :])
            for part in b.levels:
                part.row = b.row
            b.mesh = None
            continue
        b = buildings[k]
        names = [n for n in _choices(b) if n in rgb]
        if not names:
            continue
        new = nearest_style(c.lab, names, rgb, _SELDOM if b.category in _HOMES else ())
        if new != b.wall_style:
            for part in b.levels:  # (not the machine rooms on its roof)
                part.wall_style = new if part.wall_style == b.wall_style else part.wall_style
            b.wall_style = new
            if b.ground_style and not b.use:  # a house's front ground floor: stone or its wall
                b.ground_style = b.ground_style if b.ground_style.startswith("stone") else None
            b.wall_u0 = _wall_starts(b, "photo")
            b.mesh = None
            stats["changed"] += 1
    return stats
