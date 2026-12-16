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
from dataclasses import dataclass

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


def patch(aerial, geom: shapely.Geometry, pad_m: float = 0.0, res: float = RES_M) -> Patch | None:
    """The photo around `geom` (None without imagery)."""
    if aerial is None or geom.is_empty:
        return None
    x0, z0, x1, z1 = geom.bounds
    size = max(x1 - x0, z1 - z0) + 2 * pad_m
    px = int(min(1024, max(8, math.ceil(size / res))))
    res = size / px
    x0, z0 = (x0 + x1) / 2 - size / 2, (z0 + z1) / 2 - size / 2
    try:
        img = aerial.square(x0, z0, size, px)
    except Exception:  # noqa: BLE001 - any photo failure means "no photo"
        return None
    if img is None:
        return None
    return Patch(img.astype(np.float32), x0, z0, res)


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
    p = patch(aerial, geom.buffer(-1.0) if geom.area > 40 else geom, 0.0, 0.4)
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
