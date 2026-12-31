"""The aerial photo's word on the recognized places (`geometry.places`): what a mapped pitch's
surface is, whether a mapped pond holds water and a mapped lot is paved, the colour of a hard
court, a diamond's size (its bases' dirt cutouts) and skinned infield, and running-track
bands that OSM lacks.

Pixel classes (Ontario 2023 leaf-off orthophoto, R G B NIR, measured at King's Christian
Collegiate, Oakville; NDVI = (NIR - R) / (NIR + R)):
- water: NIR under 70 and NDVI under -0.05 (a pond: NIR 41, NDVI -0.27);
- vegetation: NDVI over 0.2 (lawn 0.29);
- artificial turf: NDVI under 0.16, green over red and blue, dark (turf 0.07-0.11, G >= R);
- red track rubber: redness (R - G) / (R + G + B) over 0.055 with NDVI under 0.2 (the band
  around the King's Christian field: 0.12; infield clay 0.05, bare fields 0.03, turf 0.0);
  for a band, also redness over 0.03 (NDVI under 0.15) joined to such pixels (shaded and
  worn rubber: the south side of that band is 0.03-0.05);
- dirt: brown (R > G > B, redness over 0.03), NDVI under 0.12;
- pavement: `aerial_ground.classify` PAVE.

**Track bands** (`detect_band`): around a pitch (not inside a mapped track), the red pixels
within 30 m (70 m when they run out of that window) are closed (2 px) and labelled; a
component counts as a track only when its pixels surround the pitch (at least 30 of 36
ten-degree sectors around the pitch centre), its convex hull holds the pitch, it runs along
at least 60 % of that hull's outline (within 2.5 m: a ring, not a blob or a C) and it is a
band 1.5-14 m wide (twice the 90th percentile of its pixels' distance to its edge). Anything
less (a red roof, clay infields, tennis courts) is not a track. The track is then the hull
(tracks are convex: ovals, rounded rectangles) less the hull shrunk by the band's width, so a
side the photo shows faintly (shade, wear) is built too, and the field inside it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy import ndimage
from scipy.spatial import cKDTree

__all__ = [
    "Patch",
    "band_mask_polygon",
    "court_colour",
    "detect_band",
    "fractions",
    "diamond_size",
    "patch",
]

RES_M = 0.4


@dataclass
class Patch:
    """Photo pixels (H, W, 4) float 0..255 of the XZ square [x0, x0 + W res] x [z0, ...]."""

    px: np.ndarray
    x0: float
    z0: float
    res: float

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        h, w = self.px.shape[:2]
        x = self.x0 + (np.arange(w) + 0.5) * self.res
        z = self.z0 + (np.arange(h) + 0.5) * self.res
        return np.meshgrid(x, z)

    def inside(self, geom: shapely.Geometry) -> np.ndarray:
        gx, gz = self.centres()
        return shapely.contains_xy(geom, gx, gz)


def patch(aerial, geom: shapely.Geometry, pad_m: float = 0.0, res: float = RES_M,
          quick: bool = False) -> Patch | None:  # fmt: skip
    """The photo around `geom` (None without imagery); `quick`: `AerialGround.quick_square`."""
    if aerial is None or geom.is_empty:
        return None
    x0, z0, x1, z1 = geom.bounds
    size = max(x1 - x0, z1 - z0) + 2 * pad_m
    px = int(min(1024, max(8, math.ceil(size / res))))
    res = size / px
    x0, z0 = (x0 + x1) / 2 - size / 2, (z0 + z1) / 2 - size / 2
    try:
        read = getattr(aerial, "quick_square", aerial.square) if quick else aerial.square
        img = read(x0, z0, size, px)
    except Exception:  # noqa: BLE001 - any photo failure means "no photo"
        return None
    if img is None:
        return None
    px4 = img.astype(np.float32)
    if quick and read != aerial.square:  # (it rounds down)
        px4 += 0.5
    return Patch(px4, x0, z0, res)


def _bands(px: np.ndarray):
    r, g, b, n = (px[..., k] for k in range(4))
    tot = r + g + b + 1.0
    ndvi = (n - r) / (n + r + 1.0)
    red = (r - g) / tot
    lum = tot / (3 * 255.0)
    return r, g, b, n, ndvi, red, lum


def classes(px: np.ndarray) -> dict[str, np.ndarray]:
    r, g, b, n, ndvi, red, lum = _bands(px)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / (mx + 1.0)
    water = (n < 70) & (ndvi < -0.05)
    veg = ndvi > 0.2
    turf = (ndvi < 0.16) & (g >= r) & (g >= b) & (lum < 0.45) & ~water
    rubber = (red > 0.055) & (ndvi < 0.2) & ~water
    dirt = (r > g) & (g > b) & (red > 0.03) & (ndvi < 0.12) & ~water
    pave = (ndvi < 0.10) & (sat < 0.25) & (lum > 0.10) & (lum < 0.9) & ~water & ~turf
    return {"water": water, "veg": veg, "turf": turf, "rubber": rubber, "dirt": dirt,
            "pave": pave}  # fmt: skip


def fractions(aerial, geom: shapely.Geometry, res: float = 0.8) -> dict[str, float] | None:
    """Share of each pixel class inside `geom` (None without a photo)."""
    p = patch(aerial, geom, 0.0, res)
    if p is None:
        return None
    inside = p.inside(geom)
    if inside.sum() < 4:
        return None
    return {k: float(v[inside].mean()) for k, v in classes(p.px).items()}


COURT_COLOURS = {  # photo sRGB of the atlas swatches' real-world counterparts
    "court_green": (70, 105, 80),
    "court_blue": (60, 85, 120),
    "court_red": (140, 80, 65),
    "court_grey": (120, 120, 112),
}


def court_colour(aerial, geom: shapely.Geometry) -> str | None:
    p = patch(aerial, geom.buffer(-1.0) if geom.area > 40 else geom, 0.0, 0.4, quick=True)
    if p is None:
        return None
    inside = p.inside(geom)
    if inside.sum() < 4:
        return None
    med = np.median(p.px[..., :3][inside], axis=0)
    best = min(COURT_COLOURS, key=lambda k: float(np.sum((med - COURT_COLOURS[k]) ** 2)))
    return best


def band_mask_polygon(mask: np.ndarray, x0: float, z0: float, res: float) -> shapely.Geometry:
    """A boolean pixel mask (row 0 at z0) as a polygon: the union of its row runs."""
    m = np.asarray(mask, bool)
    if not m.any():
        return shapely.Polygon()
    pad = np.zeros((m.shape[0], m.shape[1] + 2), np.int8)
    pad[:, 1:-1] = m
    d = np.diff(pad, axis=1)
    rs, cs = np.nonzero(d == 1)
    re, ce = np.nonzero(d == -1)
    o1, o2 = np.lexsort((cs, rs)), np.lexsort((ce, re))
    rs, cs, ce = rs[o1], cs[o1], ce[o2]
    boxes = shapely.box(x0 + cs * res, z0 + rs * res, x0 + ce * res, z0 + (rs + 1) * res)
    return shapely.union_all(boxes).simplify(res * 0.75)


def _largest(geom: shapely.Geometry) -> shapely.Geometry:
    parts = [g for g in shapely.get_parts(geom) if g.geom_type == "Polygon"]
    return max(parts, key=lambda g: g.area) if parts else shapely.Polygon()


@dataclass
class Band:
    band: shapely.Geometry  # the rubber
    inner: shapely.Geometry  # the field it encloses
    width_m: float
    surround: float  # share of the sectors around the pitch with band pixels


def detect_band(aerial, pitch: shapely.Geometry, pad_m: float = 30.0) -> Band | None:
    """A red running-track band around `pitch` in the photo, when it is clearly there (module
    notes), else None. A band running out of the photo window is looked for again in a window
    `pad_m` + 40 m around the pitch (a track can reach well beyond a pitch inside it)."""
    got = _detect_band(aerial, pitch, pad_m)
    if got == "edge":
        got = _detect_band(aerial, pitch, pad_m + 40.0)
    return got if isinstance(got, Band) else None


def _detect_band(aerial, pitch: shapely.Geometry, pad_m: float):
    p = patch(aerial, pitch, pad_m, RES_M)
    if p is None:
        return None
    res = p.res
    cls = classes(p.px)
    *_, ndvi, redness, _ = _bands(p.px)
    # hysteresis: rubber in shade or worn is less red; keep the weak pixels joined to strong ones
    weak = (redness > 0.03) & (ndvi < 0.15) & ~cls["water"]
    wl, wn = ndimage.label(weak)
    keep = np.zeros(wn + 1, bool)
    keep[np.unique(wl[cls["rubber"] & weak])] = True
    keep[0] = False
    red = ndimage.binary_closing(keep[wl] | cls["rubber"], iterations=2)
    lab, n = ndimage.label(red)
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    gx, gz = p.centres()
    c = np.asarray(pitch.centroid.coords[0])
    inner_pitch = pitch.buffer(-2.0) if pitch.area > 100 else pitch
    best, edge_hit = None, False
    for k in np.argsort(sizes)[::-1][:5]:
        if sizes[k] * res * res < 150.0:
            break
        comp = lab == (k + 1)
        if comp[0].any() or comp[-1].any() or comp[:, 0].any() or comp[:, -1].any():
            edge_hit = True
        pts = np.stack([gx[comp], gz[comp]], axis=1)
        ang = np.degrees(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
        sectors = len(np.unique(np.floor((ang + 180.0) / 10.0).astype(int))) / 36.0
        if sectors < 30 / 36:
            continue
        hull = shapely.MultiPoint(pts).convex_hull.buffer(res / 2, join_style="mitre")
        if not hull.contains(inner_pitch):
            continue
        # the band must run along most of the outline it spans (a ring, not a blob or a C)
        ring = hull.exterior
        st = np.arange(0.0, ring.length, 1.0)
        probe = shapely.get_coordinates(shapely.line_interpolate_point(ring, st))
        d = cKDTree(pts).query(probe)[0]
        along = float((d <= 2.5).mean())
        if along < 0.6:
            continue
        depth = ndimage.distance_transform_edt(comp)
        width = float(2.0 * np.percentile(depth[comp], 90) * res)
        if not 1.5 <= width <= 14.0:
            continue
        if best is None or along > best[0]:
            best = (along, hull, width, sectors)
    if best is None:
        return "edge" if edge_hit else None
    along, outer, width, sectors = best
    outer = outer.simplify(0.3)
    inner = outer.buffer(-width, join_style="round")
    inner = _largest(inner) if not inner.is_empty else inner
    if inner.is_empty or not inner.contains(inner_pitch.buffer(-1.0)):
        return None
    band = outer.difference(inner)
    return Band(band, inner, width, sectors)


BASE_SIZES_M = (18.29, 21.34, 24.38, 27.43)  # 60, 70, 80 and 90 ft diamonds


def _dirty(aerial, pts: np.ndarray, r: float) -> float:
    """Mean share of dirt or red clay pixels in discs of radius `r` around `pts`."""
    vals = []
    for p in pts:
        fr = fractions(aerial, shapely.Point(p).buffer(r), 0.2)
        if fr is None:
            return 0.0
        vals.append(max(fr["dirt"], fr["rubber"]))
    return float(np.mean(vals))


def diamond_size(aerial, diamond_at) -> tuple[float | None, bool | None]:
    """(base distance, skinned) from the photo: the standard size whose three bases sit on
    dirt (base cutouts or a skinned infield) clearly more than the others', and whether the
    infield between the bases and the outfield is dirt. `diamond_at(base_m)` gives the
    `place_layouts.Diamond` of that size. (None, None) without a clear answer."""
    if aerial is None:
        return None, None
    scores = []
    for a in BASE_SIZES_M:
        d = diamond_at(a)
        scores.append(_dirty(aerial, np.array([d.base(1), d.base(2), d.base(3)]), 1.2))
    d = diamond_at(BASE_SIZES_M[-1])
    gaps = []
    for k, j in ((1, 2), (2, 3)):
        mid = (d.base(k) + d.base(j)) / 2
        out = mid - d.home
        gaps.append(mid + out / np.linalg.norm(out) * 3.0)
    skinned = _dirty(aerial, np.array(gaps), 2.5) > 0.5
    order = np.argsort(scores)[::-1]
    top, second = scores[order[0]], scores[order[1]]
    if skinned or top < 0.4 or top < 1.5 * second:
        return None, skinned
    return BASE_SIZES_M[order[0]], skinned


def aisle_direction(aerial, lot: shapely.Geometry, res: float = 0.25) -> np.ndarray | None:
    """The direction the aisles of a parking lot run (a unit XZ vector), read from the photo;
    None when it does not say. Stall lines and the long sides of parked cars lie across the
    aisle, so the brightness changes fastest *along* it: the strongest direction of the
    photo's edges inside the lot, when it clearly beats the one square to it."""
    if aerial is None or lot.is_empty:
        return None
    c = lot.representative_point()
    win = lot.intersection(shapely.box(c.x - 60.0, c.y - 60.0, c.x + 60.0, c.y + 60.0))
    p = patch(aerial, win, 0.0, res, quick=True)
    if p is None or min(p.px.shape[:2]) < 24:
        return None
    lum = p.px[..., :3].mean(axis=2)
    gz, gx = np.gradient(lum)
    mag = np.hypot(gx, gz)
    ok = p.inside(lot.buffer(-2.0)) & ~classes(p.px)["veg"]
    if ok.sum() < 400:
        return None
    strong = ok & (mag > max(float(np.percentile(mag[ok], 80.0)), 4.0))
    if strong.sum() < 100:  # bare asphalt: nothing to read
        return None
    ang = np.arctan2(gz[strong], gx[strong]) % math.pi
    hist = np.bincount((ang / math.pi * 36).astype(int) % 36, weights=mag[strong], minlength=36)
    hist = hist + np.roll(hist, 1) + np.roll(hist, -1)  # 15 degrees wide
    k = int(np.argmax(hist))
    if hist[k] < 1.5 * hist.mean() or hist[k] < 1.2 * hist[(k + 18) % 36]:
        return None
    d = (ang - (k + 0.5) * math.pi / 36 + math.pi / 2) % math.pi - math.pi / 2
    near = np.abs(d) < math.radians(10.0)
    a = (k + 0.5) * math.pi / 36 + float(np.average(d[near], weights=mag[strong][near]))
    return np.array([math.cos(a), math.sin(a)])


def _odd(p: Patch) -> np.ndarray:
    """Pixels that are no bare pavement: a car's paint, glass or shadow is much lighter,
    darker or more colourful than the asphalt around it (the median of about 13 m)."""
    rgb = p.px[..., :3]
    lum = rgb.mean(axis=2)
    k = max(1, int(round(1.2 / p.res)))  # the median on a coarser grid: quick
    small = lum[::k, ::k]
    med = ndimage.median_filter(small, size=11, mode="nearest")
    med = np.kron(med, np.ones((k, k), np.float32))[: lum.shape[0], : lum.shape[1]]
    odd = (np.abs(lum - med) > 18.0) | ((rgb.max(axis=2) - rgb.min(axis=2)) > 35.0)
    return odd & ~classes(p.px)["veg"]


def line_colour(aerial, lot: shapely.Geometry, res: float = 0.3) -> str | None:
    """"yellow" or "white": the paint of the stall lines the photo shows in a lot (both are
    common in Ontario's private lots), None when it does not say. Thin marks only (a car is
    no line): yellower than the asphalt around them and a little lighter, against much
    lighter and no yellower."""
    if aerial is None or lot.is_empty:
        return None
    c = lot.representative_point()
    win = lot.intersection(shapely.box(c.x - 60.0, c.y - 60.0, c.x + 60.0, c.y + 60.0))
    p = patch(aerial, win, 0.0, res, quick=True)
    if p is None or min(p.px.shape[:2]) < 24:
        return None
    rgb = p.px[..., :3]
    lum = rgb.mean(axis=2)
    yel = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    k = max(1, int(round(1.2 / p.res)))

    def over(a: np.ndarray) -> np.ndarray:  # above the median of about 13 m around
        med = ndimage.median_filter(a[::k, ::k], size=11, mode="nearest")
        return a - np.kron(med, np.ones((k, k), np.float32))[: a.shape[0], : a.shape[1]]

    dl, dy = over(lum), over(yel)
    inside = p.inside(lot)
    marks = []
    for m in ((dy > 12.0) & (dl > 4.0) & (dl < 45.0), (dl > 25.0) & (dl < 70.0) & (dy < 5.0)):
        m &= inside
        marks.append(int((m & ~ndimage.binary_opening(m, iterations=1)).sum()))
    yellow, white = marks
    if inside.sum() < 400 or max(yellow, white) < 0.004 * inside.sum():
        return None
    return "yellow" if yellow > 0.45 * white else "white"


CAR_M2 = (4.5, 13.0)  # a car from above
CAR_LONG_M = (3.2, 6.2)
CAR_WIDE_M = (1.3, 2.7)


def cars_seen(aerial, ground: shapely.Geometry, res: float = 0.3) -> list[tuple]:
    """The parked cars the photo shows on `ground` (pavement without mapped stalls): each
    (XZ centre, unit XZ long axis). A car is an `_odd` patch of a car's size and shape, alone
    (two cars touching, a truck or a shadow are no car). Empty without a photo."""
    p = patch(aerial, ground, 0.0, res, quick=True)
    if p is None:
        return []
    odd = ndimage.binary_opening(_odd(p) & p.inside(ground), iterations=1)
    lab, n = ndimage.label(odd)
    if not n:
        return []
    out = []
    px2 = p.res * p.res
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        rows, cols = np.nonzero(lab[sl] == k)
        if not CAR_M2[0] <= len(rows) * px2 <= CAR_M2[1]:
            continue
        xz = np.stack([cols + sl[1].start + 0.5, rows + sl[0].start + 0.5], axis=1) * p.res
        c = xz.mean(axis=0)
        w, v = np.linalg.eigh(np.cov((xz - c).T))
        wide, long_ = (float(np.sqrt(12.0 * max(e, 0.0))) for e in w)  # of a filled rectangle
        if CAR_LONG_M[0] <= long_ <= CAR_LONG_M[1] and CAR_WIDE_M[0] <= wide <= CAR_WIDE_M[1]:
            out.append((c + [p.x0, p.z0], v[:, 1]))
    return out


def stall_cars(aerial, lot: shapely.Geometry, stalls, res: float = 0.3) -> list[bool] | None:
    """For each stall rectangle (base, tip, tip, base) of a lot: does the photo show a car in
    it? (`_odd`.) None without a photo or when nearly every stall looks taken (a lot in deep
    shade or with a patterned surface)."""
    if not len(stalls):
        return []
    p = patch(aerial, lot, 0.0, res, quick=True)
    if p is None:
        return None
    odd = _odd(p)
    q = np.array([np.asarray(s.exterior.coords)[:4] for s in stalls])  # (N, 4, 2)
    c = q.mean(axis=1)
    d = 0.5 * (q[:, 1] + q[:, 2]) - 0.5 * (q[:, 0] + q[:, 3])
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    t = np.stack([-d[:, 1], d[:, 0]], axis=1)
    at = [c + d * a + t * b for a in (-1.3, 0.0, 1.3) for b in (-0.45, 0.0, 0.45)]
    at = np.stack(at, axis=1)  # (N, 9, 2)
    col = np.clip(((at[..., 0] - p.x0) / p.res).astype(int), 0, odd.shape[1] - 1)
    row = np.clip(((at[..., 1] - p.z0) / p.res).astype(int), 0, odd.shape[0] - 1)
    taken = odd[row, col].mean(axis=1) >= 0.45
    if len(taken) >= 20 and taken.mean() > 0.85:
        return None
    return [bool(v) for v in taken]


def striped(aerial, band: shapely.Geometry, res: float = 0.15) -> bool:
    """Does the photo show painted crosswalk bars on `band`: a good part of it much lighter
    than the pavement between them?"""
    p = patch(aerial, band, 0.5, res, quick=True)
    if p is None:
        return False
    lum = p.px[..., :3].mean(axis=2)[p.inside(band)]
    if len(lum) < 40:
        return False
    dark = float(np.percentile(lum, 30.0))
    return 0.12 <= float((lum > dark + 28.0).mean()) <= 0.6


# What is painted and planted in a parking lot (Ontario 2023 orthophoto, 8 cm pixels: the
# symbols, hatching and planted islands show clearly).
PLANTED_M2 = 6.0
MULCH_DEEP = 48.0  # (R - B) / brightness of a bed of mulch, at least ...
MULCH_DEEPER = (13.0, 40.0)  # ... and this much more than the pavement round it
GREEN_SHARE = 0.35  # of an island that is lawn, not mulch
PAINT_RES_M = 0.15
CAR_LIKE_M2 = 14.0
MULCH_NDVI = 0.06  # brown and over this: planted, at least MULCH_OVER over the pavement
MULCH_OVER = 0.027
MULCH_MOST_M2 = 200.0  # a larger brown area is pavement or bare ground


def _mulch_ndvi(aerial, ground: shapely.Geometry) -> float:
    """From which NDVI on brown is planted here: the pavement around `ground` reads 0.03 in one
    photo and 0.07 in the next, as much as mulch does in the first."""
    around = shapely.box(*ground.bounds).buffer(10.0, join_style="mitre")
    p = patch(aerial, around, 0.0, 0.8, quick=True)
    if p is None:
        return MULCH_NDVI
    ndvi, _, lum = _bands(p.px)[4:]
    pave = (ndvi < 0.15) & (lum > 0.3) & (lum < 0.75)
    if pave.sum() < 50:
        return MULCH_NDVI
    return max(MULCH_NDVI, float(np.median(ndvi[pave])) + MULCH_OVER)


def _is_mulch(lab: np.ndarray, i: int, sl, warm: np.ndarray, lum: np.ndarray, inside: np.ndarray,
              res: float) -> bool:  # fmt: skip
    """Whether brown blob `i` is a bed: mulch is a deeper brown than the pavement round it. The
    shade of a bare tree only darkens the pavement, and red cars are far redder."""
    pad = int(math.ceil(2.5 / res)) + 1
    win = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in sl)
    away = ndimage.distance_transform_edt(lab[win] != i) * res
    on, by = away == 0, (away > 0.7) & (away < 2.5) & inside[win]
    if by.sum() < 10:
        return False
    deep, pave = (float(np.median(warm[win][m]) / max(np.median(lum[win][m]), 0.05))
                  for m in (on, by))  # fmt: skip
    return deep > MULCH_DEEP and MULCH_DEEPER[0] < deep - pave < MULCH_DEEPER[1]


def planted(aerial, ground: shapely.Geometry, res: float = 0.25) -> list[tuple]:
    """The planted islands and beds the photo shows on `ground`: (polygon, share that is
    green). Lawn, or the brown of mulch and winter shrubs, which reflects more infrared than
    any pavement; never blue or teal (roofs, awnings) nor a red car."""
    p = patch(aerial, ground, 0.0, res, quick=True)
    if p is None:
        return []
    r, _, b, _, ndvi, red, lum = _bands(p.px)
    brown = _mulch_ndvi(aerial, ground)
    inside = p.inside(ground)
    m = (r - b > 8.0) & (ndvi > brown) & (lum < 0.62) & inside
    k = max(1, int(round(0.5 / p.res)))
    m = ndimage.binary_closing(m, iterations=k)
    m = ndimage.binary_fill_holes(ndimage.binary_opening(m, iterations=k))
    lab, n = ndimage.label(m)
    out = []
    px2 = p.res * p.res
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        blob = lab[sl] == i
        area = float(blob.sum()) * px2
        if area < PLANTED_M2 or (area < CAR_LIKE_M2 and float(red[sl][blob].mean()) > 0.055):
            continue
        poly = band_mask_polygon(blob, p.x0 + sl[1].start * p.res, p.z0 + sl[0].start * p.res,
                                 p.res)  # fmt: skip
        # rounded like a curb, without the pixels' steps
        poly = poly.buffer(0.6).buffer(-1.1).buffer(0.6).simplify(0.18)
        green = float((ndvi[sl][blob] > 0.18).mean())
        if green <= GREEN_SHARE and (area > MULCH_MOST_M2 or not _is_mulch(lab, i, sl, r - b, lum,
                                                                          inside, p.res)):
            continue
        out += [(q, green) for q in shapely.get_parts(poly)
                if q.geom_type == "Polygon" and q.area >= PLANTED_M2]  # fmt: skip
    return out


def green_share(aerial, geom: shapely.Geometry) -> float | None:
    """Share of `geom` that is lawn or planted (the rule of `planted`)."""
    p = patch(aerial, geom, 0.0, 0.4, quick=True)
    if p is None:
        return None
    r, _, b, _, ndvi, _, _ = _bands(p.px)
    inside = p.inside(geom)
    if inside.sum() < 10:
        return None
    brown = _mulch_ndvi(aerial, geom)
    return float(((ndvi > 0.2) | ((ndvi > brown) & (r - b > 8.0)))[inside].mean())


@dataclass
class Paint:
    """What the photo shows painted on a plaza's pavement (`paint_seen`)."""

    accessible: list[np.ndarray] = field(default_factory=list)  # blue squares (XZ)
    bars: list[shapely.Polygon] = field(default_factory=list)  # of crosswalks, white
    yellow: list[shapely.Polygon] = field(default_factory=list)  # solid bars


def paint_seen(aerial, ground: shapely.Geometry) -> Paint:
    """The paint the photo shows on the pavement `ground`, which holds no roofs."""
    out = Paint()
    if aerial is None or ground.is_empty:
        return out
    for win in _windows(ground, 90.0):
        p = patch(aerial, win, 0.0, PAINT_RES_M, quick=True)
        if p is None:
            continue
        inside = p.inside(win)
        if inside.sum() < 400:
            continue
        for a in _accessible(p, inside):
            if all(np.linalg.norm(a - b) > 1.5 for b in out.accessible):
                out.accessible.append(a)
        done = shapely.union_all(out.bars)
        out.bars += [b for b in _zebra(p, inside) if done.is_empty or done.distance(b) > 0.2]
        done = shapely.union_all(out.yellow)
        out.yellow += [b for b in _yellow(p, inside) if done.is_empty or not done.intersects(b)]
    return out


def brick_seen(aerial, ground: shapely.Geometry) -> list[shapely.Polygon]:
    """The brick crossings and squares the photo shows in the pavement `ground`: even, light
    red-brown areas (a red car is darker and full of glass and shine)."""
    out: list[shapely.Polygon] = []
    if aerial is None or ground.is_empty:
        return out
    for win in _windows(ground, 200.0):
        p = patch(aerial, win, 0.0, 0.25, quick=True)
        if p is None:
            continue
        ndvi, red, lum = _bands(p.px)[4:]
        m = (red > 0.045) & (ndvi < 0.06) & (lum > 0.3) & p.inside(win)
        m = ndimage.binary_opening(ndimage.binary_closing(m, iterations=2), iterations=2)
        for sl, blob, area in _blobs(p, m, 7.0, 900.0):
            if float(p.px[..., :3][sl][blob].std(axis=0).mean()) > 12.0:
                continue
            poly = _largest(band_mask_polygon(blob, p.x0 + sl[1].start * p.res,
                                              p.z0 + sl[0].start * p.res, p.res))  # fmt: skip
            box = shapely.minimum_rotated_rectangle(poly)
            if poly.area > 0.68 * box.area:
                out.append(box if area < 60.0 else poly.buffer(0.6).buffer(-0.6).simplify(0.4))
    return out


def _blobs(p: Patch, mask: np.ndarray, low: float, high: float) -> list[tuple]:
    """(label slice, pixels, m2) of the connected parts of `mask` between two areas."""
    lab, _ = ndimage.label(mask)
    size = np.bincount(lab.ravel()) * p.res**2
    return [(sl, lab[sl] == i, float(size[i]))
            for i, sl in enumerate(ndimage.find_objects(lab), start=1) if low <= size[i] <= high]


def _accessible(p: Patch, inside: np.ndarray) -> list[np.ndarray]:
    """The blue squares of accessible stalls on bare pavement."""
    r, g, b = (p.px[..., k] for k in range(3))
    lum = (r + g + b) / 3.0
    cool, light = float(np.median((b - r)[inside])), float(np.median(lum[inside]))
    m = ((b - r) > cool + 14.0) & (lum > light + 4.0) & inside
    out = []
    for sl, blob, area in _blobs(p, ndimage.binary_opening(m, iterations=1), 0.8, 3.4):
        if max(blob.shape) * p.res > 2.7:
            continue
        rows, cols = np.nonzero(blob)
        e = np.linalg.eigvalsh(np.cov(np.stack([cols, rows]).astype(float)))
        if e[0] <= 0 or math.sqrt(e[1] / e[0]) > 1.45:
            continue
        if area < 0.62 * 12.0 * math.sqrt(e[0] * e[1]) * p.res**2:  # not a filled square
            continue
        big = np.pad(blob, 7)
        ring = ndimage.binary_dilation(big, iterations=6) & ~ndimage.binary_dilation(
            big, iterations=3)  # fmt: skip
        y, x = np.nonzero(ring)
        y, x = y + sl[0].start - 7, x + sl[1].start - 7
        ok = (y >= 0) & (x >= 0) & (y < lum.shape[0]) & (x < lum.shape[1])
        around = lum[y[ok], x[ok]]
        if len(around) < 20 or float(np.percentile(np.abs(around - light), 88.0)) > 24.0:
            continue  # part of a car
        out.append(np.array([p.x0 + (sl[1].start + cols.mean() + 0.5) * p.res,
                             p.z0 + (sl[0].start + rows.mean() + 0.5) * p.res]))  # fmt: skip
    return out


def _yellow(p: Patch, inside: np.ndarray) -> list[shapely.Polygon]:
    """The solid yellow bars (speed bumps, the ends of a fire lane) as rectangles. Stall lines
    are too thin, red cars too red."""
    rgb = p.px[..., :3]
    yel = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    lum = rgb.mean(axis=2)
    m = (yel > float(np.median(yel[inside])) + 16.0) & inside
    m &= (rgb[..., 0] - rgb[..., 1] < 34.0) & (rgb[..., 0] >= rgb[..., 1])
    m &= rgb[..., 1] - rgb[..., 2] > rgb[..., 0] - rgb[..., 1] + 6.0  # nor brick
    m &= lum > float(np.median(lum[inside])) + 4.0  # paint, not mulch
    m = ndimage.binary_closing(ndimage.binary_opening(m, iterations=2), iterations=2)
    out = []
    for sl, blob, _ in _blobs(p, m, 2.5, 40.0):
        poly = _largest(band_mask_polygon(blob, p.x0 + sl[1].start * p.res,
                                          p.z0 + sl[0].start * p.res, p.res))  # fmt: skip
        box = shapely.minimum_rotated_rectangle(poly)
        c = shapely.get_coordinates(box)
        sides = np.linalg.norm(np.diff(c[:3], axis=0), axis=1)
        if poly.area > 0.7 * box.area and sides.max() > 2.0 * sides.min():
            out.append(box)
    return out


def _zebra(p: Patch, inside: np.ndarray) -> list[shapely.Polygon]:
    """The bars of painted crosswalks: four or more white bars alike, side by side at one
    spacing. (Stall lines are thinner and longer, cars wider.)"""
    rgb = p.px[..., :3]
    lum = rgb.mean(axis=2)
    k = 5  # against the pavement round about (worn paint, shadows)
    base = ndimage.median_filter(lum[::k, ::k], size=7, mode="nearest")
    base = np.kron(base, np.ones((k, k), np.float32))[: lum.shape[0], : lum.shape[1]]
    grey = rgb.max(axis=2) - rgb.min(axis=2) < 40.0
    out: list[shapely.Polygon] = []
    for over in (24.0, 16.0, 36.0):  # worn paint; a ladder's bars joined by its rails
        bars = []
        for sl, blob, area in _blobs(p, (lum > base + over) & grey & inside, 0.35, 5.0):
            if not 1.4 <= max(blob.shape) * p.res <= 5.5:
                continue
            rows, cols = np.nonzero(blob)
            xy = np.stack([cols, rows], 1).astype(float) * p.res
            c = xy.mean(axis=0)
            e, v = np.linalg.eigh(np.cov((xy - c).T))
            wide, long = np.sqrt(12.0 * np.maximum(e, 1e-6))
            if not (0.25 <= wide <= 1.1 and 1.5 <= long <= 4.6 and long > 2.2 * wide):
                continue
            if area < 0.75 * wide * long:
                continue
            at = c + (p.x0 + sl[1].start * p.res, p.z0 + sl[0].start * p.res)
            bars.append((at, v[:, 1], long, wide))
        done = shapely.union_all(out)
        for row in _bar_rows(bars):
            long = float(np.median([bars[j][2] for j in row]))
            wide = float(np.clip(np.median([bars[j][3] for j in row]), 0.4, 0.65))
            for j in row:
                c, u = bars[j][0], bars[j][1] * 0.5 * long
                q = shapely.buffer(shapely.LineString([c - u, c + u]), 0.5 * wide, cap_style="flat")
                if done.is_empty or done.distance(q) > 0.2:
                    out.append(q)
    return out


def _bar_rows(bars: list[tuple[np.ndarray, np.ndarray, float, float]]) -> list[list[int]]:
    """Groups of at least four parallel bars of one length, each 0.6-1.9 m beside the next."""
    n = len(bars)
    link: list[list[int]] = [[] for _ in range(n)]
    for a in range(n):
        for b in range(a + 1, n):
            (pa, ua, la, _), (pb, ub, lb, _) = bars[a], bars[b]
            d = pb - pa
            gap = float(np.linalg.norm(d))
            if gap > 3.2 or abs(float(ua @ ub)) < 0.96 or not 0.6 < la / lb < 1.6:
                continue
            across = abs(float(ua[0] * d[1] - ua[1] * d[0]))
            if 0.6 <= across <= 1.9 and gap < 1.6 * across:
                link[a].append(b)
                link[b].append(a)
    seen, out = set(), []
    for a in range(n):
        if a in seen:
            continue
        group, todo = [], [a]
        while todo:
            k = todo.pop()
            if k not in seen:
                seen.add(k)
                group.append(k)
                todo += link[k]
        if len(group) >= 4:
            out.append(sorted(group))
    return out


def _windows(ground: shapely.Geometry, size: float) -> list[shapely.Geometry]:
    """`ground` cut into squares, so that each one's photo keeps its fine pixels."""
    out = []
    x0, z0, x1, z1 = ground.bounds
    for x in np.arange(x0, x1, size):
        for z in np.arange(z0, z1, size):
            g = ground.intersection(shapely.box(x, z, x + size, z + size))
            if g.area > 20.0:
                out.append(g)
    return out
