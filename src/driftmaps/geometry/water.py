"""Water: where it is and how high it stands, made before anything is placed (`WaterPlan`), the
ground shaped under it, and its surface and shores.

**Plan** (`plan_water`): the mapped areas of `geo.water` clipped to what can be seen, and the
open creeks (a line in the map) as bands as wide as the photo shows water, where the lidar
ground has a channel or the photo shows water. A still body has one level: the lidar ground is
flat over water, so the usual height inside it. A river's level falls along it: the usual
height across it every `STATION_M`, never rising downstream, meeting the lake at the lake's
level.

    plan.polygon            all water, AC XZ (shapely)
    plan.level_at(xz)       the surface's height (AC Y) under XZ points, NaN on land
    plan.bodies             one `WaterBody` per lake, harbour, river, creek or pond

Works in the AC horizontal plane (X = east, Z = south); heights are AC Y.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geo.water import OsmWater, line_kind, water_kind
from driftmaps.geometry import place_photo as photo

__all__ = ["WaterBody", "WaterPlan", "plan_water", "water_photo_jobs"]

HORIZON_M = 8000.0  # a lake's surface reaches this far from the route
SEEN_M = 1500.0  # smaller water this near is built, and levels are read this near
MIN_AREA_M2 = 30.0
SEAM_M = 0.05
LOW_PCT = 8  # a river's level among the heights across it: docks, boats and banks are higher
LAKE_M2 = 100_000.0  # an unnamed kind of water this big is a lake
STATION_M = 10.0  # along a river or creek
SAMPLES = 4000  # heights read per still body
BACKWATER_M = 0.5  # a river less than this above the lake it runs into is level with it
LEVEL_NEAR_M = (200.0, 500.0)  # a lake's level: read this near the route, where it can be
MOUTH_M = 6.0  # a river this near a lake or harbour flows into it
LINE_WIDTH_M = {"river": 8.0, "canal": 8.0, "stream": 2.4, "ditch": 1.2, "drain": 1.6}
CHANNEL_M = 0.4  # a creek bed lies this far below its banks
PHOTO_REACH_M = 160.0  # creeks this near the route are looked up in the photo
SHORE_PHOTO_M = 300.0  # ... and shores and ponds this near
CREEK_RES_M = 0.4  # metres per pixel
SHORE_RES_M = 0.8
STILL = ("lake", "harbour", "pond")

HeightFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class WaterBody:
    """One body of water. `level`: its height (a river's: at its lower end); `stations` (K, 2)
    and `heights` (K,): a river's levels along it (none for a still body)."""

    id: int
    kind: str  # lake, harbour, river, creek, pond
    polygon: shapely.Geometry
    level: float
    tags: dict[str, str] = field(default_factory=dict)
    stations: np.ndarray | None = None
    heights: np.ndarray | None = None
    _tree: cKDTree | None = field(default=None, repr=False)

    def height(self, xz: np.ndarray) -> np.ndarray:
        """The level under XZ points, inside the body or not."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        if self.stations is None or len(self.stations) == 0:
            return np.full(len(xz), self.level)
        if self._tree is None:
            self._tree = cKDTree(self.stations)
        k = min(3, len(self.stations))
        d, i = self._tree.query(xz, k=k)
        if k == 1:
            return self.heights[i]
        w = 1.0 / np.maximum(d, 0.5) ** 2
        return (w * self.heights[i]).sum(axis=1) / w.sum(axis=1)


@dataclass
class WaterPlan:
    """Every body of water near the route. The bodies do not overlap."""

    bodies: list[WaterBody] = field(default_factory=list)
    # (tags, XZ line or polygon) of the mapped beaches, breakwaters, quays, piers and marinas
    shores: list[tuple[dict[str, str], shapely.Geometry]] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    ground: object | None = field(default=None, repr=False)  # `shores.WaterGround`, once made
    near: shapely.Geometry = field(default_factory=shapely.Polygon, repr=False)  # within SEEN_M

    def __post_init__(self) -> None:
        self.polygon: shapely.Geometry = shapely.Polygon()
        if self.bodies:  # joined over the hairline between a river and its lake
            grown = [b.polygon.buffer(SEAM_M, join_style="mitre") for b in self.bodies]
            self.polygon = shapely.union_all(grown).buffer(-SEAM_M, join_style="mitre")
        shapely.prepare(self.polygon)

    def __len__(self) -> int:
        return len(self.bodies)

    def contains(self, xz: np.ndarray) -> np.ndarray:
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        return shapely.contains_xy(self.polygon, xz[:, 0], xz[:, 1])

    def level_at(self, xz: np.ndarray) -> np.ndarray:
        """The water surface's height (AC Y) under XZ points (M, 2); NaN on land."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        out = np.full(len(xz), np.nan)
        for b in self.bodies:
            x0, z0, x1, z1 = b.polygon.bounds
            k = np.flatnonzero(np.isnan(out) & (xz[:, 0] >= x0) & (xz[:, 0] <= x1)
                               & (xz[:, 1] >= z0) & (xz[:, 1] <= z1))  # fmt: skip
            if len(k):
                shapely.prepare(b.polygon)
                k = k[shapely.intersects_xy(b.polygon, xz[k, 0], xz[k, 1])]
                out[k] = b.height(xz[k])
        return out

    def stats(self) -> dict[str, object]:
        kinds: dict[str, int] = {}
        for b in self.bodies:
            kinds[b.kind] = kinds.get(b.kind, 0) + 1
        return {"bodies": kinds, "skipped": dict(self.skipped)}


# --------------------------------------------------------------------------------------------
# Making the plan
# --------------------------------------------------------------------------------------------


def _xz(projection, lonlat: np.ndarray) -> np.ndarray:
    en = projection.to_xy(np.asarray(lonlat, np.float64).reshape(-1, 2))
    return np.stack([en[:, 0], -en[:, 1]], axis=1)


def _polygons(geom: shapely.Geometry) -> list[shapely.Polygon]:
    return [g for g in shapely.get_parts(shapely.get_parts(geom)) if g.geom_type == "Polygon"
            and g.area > 1e-6]  # fmt: skip


def _area(projection, outer, inners, box) -> shapely.Geometry:
    """A mapped area in XZ, cut to `box` (x0, z0, x1, z1)."""
    poly = shapely.Polygon(_xz(projection, outer))
    holes = [shapely.Polygon(_xz(projection, h)) for h in inners if len(h) >= 4]
    poly = shapely.clip_by_rect(shapely.make_valid(poly), *box)
    holes = [h for h in holes if h.intersects(shapely.box(*box))]
    if holes:
        poly = shapely.difference(shapely.make_valid(poly),
                                  shapely.union_all(shapely.make_valid(holes)))  # fmt: skip
    parts = _polygons(shapely.make_valid(poly))
    return shapely.union_all(parts) if parts else shapely.Polygon()


def _inside_points(poly: shapely.Geometry, count: int) -> np.ndarray:
    """About `count` or fewer points on a grid inside `poly`, off its edge where it is wide."""
    for back in (4.0, 1.5, 0.5, 0.0):
        core = poly.buffer(-back) if back else poly
        if core.is_empty:
            continue
        x0, z0, x1, z1 = core.bounds
        step = max(1.0, math.sqrt(core.area / count))
        step = max(step, math.sqrt((x1 - x0) * (z1 - z0) / 400_000))
        gx, gz = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(z0 + step / 2, z1, step))
        shapely.prepare(core)
        ins = shapely.contains_xy(core, gx, gz)
        if ins.sum() >= 5:
            return np.stack([gx[ins], gz[ins]], axis=1)
    return np.asarray(poly.representative_point().coords)


def _falling(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The nearest (least squares) sequence to `y` that never rises."""
    out: list[list[float]] = []  # mean, weight, count
    for v, wt in zip(y.tolist(), w.tolist(), strict=True):
        out.append([v, wt, 1])
        while len(out) > 1 and out[-2][0] < out[-1][0]:
            b, a = out.pop(), out.pop()
            s = a[1] + b[1]
            out.append([(a[0] * a[1] + b[0] * b[1]) / s, s, a[2] + b[2]])
    return np.concatenate([np.full(int(n), m) for m, _, n in out])


def _merged(lines: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Flow lines joined end to start, keeping their direction."""
    if not lines:
        return []
    g = shapely.line_merge(shapely.multilinestrings([shapely.linestrings(p) for p in lines]),
                           directed=True)  # fmt: skip
    return [np.asarray(p.coords) for p in shapely.get_parts(g)]


def _spaced(line: np.ndarray, step: float) -> np.ndarray:
    ls = shapely.LineString(line)
    n = max(1, int(round(ls.length / step)))
    at = np.linspace(0.0, ls.length, n + 1)
    return shapely.get_coordinates(shapely.line_interpolate_point(ls, at))


def _long_axis(poly: shapely.Geometry) -> np.ndarray:
    """A line down the middle of a river area no flow line runs through (either way round)."""
    rect = np.asarray(shapely.minimum_rotated_rectangle(poly).exterior.coords)[:4]
    a, b = rect[1] - rect[0], rect[2] - rect[1]
    if np.linalg.norm(a) >= np.linalg.norm(b):
        return np.stack([(rect[0] + rect[3]) / 2, (rect[1] + rect[2]) / 2])
    return np.stack([(rect[0] + rect[1]) / 2, (rect[2] + rect[3]) / 2])


def _river_levels(poly, lines: list[np.ndarray], height: HeightFn,
                  mouth: float | None) -> tuple[np.ndarray, np.ndarray] | None:  # fmt: skip
    """(stations (K, 2), heights (K,)) of a river area, falling along its flow lines; `mouth`:
    the level of the lake it runs into."""
    known = bool(lines)
    runs = [_spaced(p, STATION_M) for p in (lines or [_long_axis(poly)])]
    pts = _inside_points(poly, SAMPLES)
    y = height(pts)
    pts, y = pts[np.isfinite(y)], y[np.isfinite(y)]
    if len(y) < 3:
        return None
    if mouth is not None:
        y = np.maximum(y, mouth)
    all_st = np.concatenate(runs)
    _, at = cKDTree(all_st).query(pts)
    out_xz, out_y, first = [], [], 0
    for st in runs:
        k = at - first
        first += len(st)
        got = np.full(len(st), np.nan)
        n = np.zeros(len(st))
        mine = (k >= 0) & (k < len(st))
        order = np.argsort(k[mine], kind="stable")
        kk, yy = k[mine][order], y[mine][order]
        for i, part in zip(*(np.unique(kk), np.split(yy, np.unique(kk, return_index=True)[1][1:])),
                           strict=True) if len(kk) else ():  # fmt: skip
            got[i], n[i] = np.percentile(part, LOW_PCT), len(part)
        ok = np.isfinite(got)
        if not ok.any():
            continue
        s = np.arange(len(st), dtype=float)
        got = np.interp(s, s[ok], got[ok])
        if not known and got[0] < got[-1]:  # nobody mapped which way it flows: downhill
            st, got, n = st[::-1], got[::-1], n[::-1]
        out_xz.append(st)
        out_y.append(_falling(got, np.maximum(n, 0.1)))
    if not out_y:
        return None
    xz, lev = np.concatenate(out_xz), np.concatenate(out_y)
    if mouth is not None:  # the lidar's ground over a harbour has docks and boats in it
        lev = np.maximum(lev - BACKWATER_M, mouth)
    return xz, lev


def _creek_band(line: np.ndarray, kind: str, width: float | None, height: HeightFn, aerial,
                near) -> tuple[shapely.Geometry, np.ndarray, np.ndarray] | None:  # fmt: skip
    """A creek mapped as a line: (its water, stations, heights), or None where neither the
    ground nor the photo shows one. The line is moved to the bottom of the channel."""
    st = _spaced(line, 5.0)
    if len(st) < 2:
        return None
    t = np.gradient(st, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
    offs = np.arange(-12.0, 12.01, 1.5)
    grid = st[:, None, :] + offs[None, :, None] * nrm[:, None, :]
    h = height(grid.reshape(-1, 2)).reshape(len(st), len(offs))
    if np.isfinite(h).mean() < 0.5:
        return None
    h = np.where(np.isfinite(h), h, np.nanmedian(h))
    mid = np.abs(offs) <= 6.0
    low = (h[:, mid] + 0.03 * np.abs(offs[mid])).argmin(axis=1)  # (a flat bed: its middle)
    bed = h[:, mid].min(axis=1)
    banks = np.minimum(h[:, offs < -7.0].mean(axis=1), h[:, offs > 7.0].mean(axis=1))
    win = np.ones(9) / 9.0

    def smooth(a: np.ndarray) -> np.ndarray:
        return np.convolve(np.pad(a, 4, mode="edge"), win, mode="valid")

    channel = smooth(banks - bed) >= CHANNEL_M
    move = np.where(channel, offs[mid][low], 0.0)
    move = smooth(smooth(move))
    st = st + move[:, None] * nrm
    half = np.full(len(st), (width or LINE_WIDTH_M[kind]) / 2.0)
    wet = channel & (kind not in ("ditch", "drain"))
    if aerial is not None and shapely.LineString(st).distance(near) < PHOTO_REACH_M:
        seen = _photo_width(st, nrm, aerial, near)
        shown = np.isfinite(seen)
        if width is None:
            half = np.where(shown, np.clip(np.nan_to_num(seen) / 2.0, half, 9.0), half)
            half = smooth(half)
        wet |= shown & (smooth(shown.astype(float)) > 0.4)
    wet = smooth(wet.astype(float)) > 0.5
    if not wet.any():
        return None
    lev = _falling(bed, np.ones(len(bed))) + 0.05
    caps = shapely.points(st)
    seg = np.flatnonzero(wet[:-1] & wet[1:])
    if not len(seg):
        return None
    quads = [shapely.multipoints([caps[i].buffer(half[i], 4).exterior.coords[k] for k in
                                  range(0, 16, 1)]
                                 + [caps[i + 1].buffer(half[i + 1], 4).exterior.coords[k]
                                    for k in range(0, 16, 1)]).convex_hull
             for i in seg]  # fmt: skip
    return shapely.union_all(quads).simplify(0.15), st, lev


def _photo_width(st: np.ndarray, nrm: np.ndarray, aerial, near) -> np.ndarray:
    """How wide the photo shows water across each station (NaN: none there)."""
    out = np.full(len(st), np.nan)
    offs = np.arange(-10.0, 10.01, 0.5)
    for i0 in range(0, len(st), 24):
        k = np.arange(i0, min(i0 + 24, len(st)))
        if shapely.MultiPoint(st[k]).distance(near) > PHOTO_REACH_M:
            continue
        p = photo.patch(aerial, shapely.MultiPoint(st[k]), 12.0, CREEK_RES_M)
        if p is None:
            continue
        water = photo.classes(p.px)["water"]
        q = st[k][:, None, :] + offs[None, :, None] * nrm[k][:, None, :]
        col = np.clip(((q[..., 0] - p.x0) / p.res).astype(int), 0, water.shape[1] - 1)
        row = np.clip(((q[..., 1] - p.z0) / p.res).astype(int), 0, water.shape[0] - 1)
        hit = water[row, col]
        n = hit[:, np.abs(offs) <= 6.0].sum(axis=1) * 0.5
        out[k] = np.where(n >= 1.5, n, np.nan)
    return out


def _width_tag(tags) -> float | None:
    try:
        w = float(str(tags.get("width", "")).split()[0])
    except (ValueError, IndexError):
        return None
    return w if 0.5 <= w <= 200.0 else None


def water_photo_jobs(
    osm: OsmWater, projection, route_xz: np.ndarray
) -> list[tuple[np.ndarray, float]]:
    """The photos `plan_water` and `shores` will look at, to download them side by side
    beforehand: (XZ points, metres per pixel) for `AerialGround.prefetch_within`."""
    tree = cKDTree(route_xz)
    lines = [(p.lonlat, PHOTO_REACH_M, CREEK_RES_M) for p in osm.lines]
    lines += [(r, SHORE_PHOTO_M, SHORE_RES_M) for a in osm.areas for r in (a.outer, *a.inners)]
    out = []
    for lonlat, reach, res in lines:
        xz = _xz(projection, lonlat)
        d = np.linalg.norm(np.diff(xz, axis=0), axis=1)
        far = tree.query(xz)[0]
        # (a great lake's outline: only the pieces that can come near)
        for i in np.flatnonzero(np.minimum(far[:-1], far[1:]) < reach + d):
            n = max(2, math.ceil(d[i] / 40.0) + 1)
            p = xz[i] + np.linspace(0.0, 1.0, min(n, 5000))[:, None] * (xz[i + 1] - xz[i])
            p = p[tree.query(p)[0] < reach + 20.0]
            if len(p):
                out.append((p, res))
    return out


def _kind(a, poly: shapely.Geometry) -> str:
    kind = a.kind if a.kind in (*STILL, "river", "creek") else water_kind(a.tags) or "pond"
    return "lake" if kind == "pond" and poly.area > LAKE_M2 else kind


def plan_water(
    osm: OsmWater,
    projection,
    height: HeightFn,
    route_xz: np.ndarray,
    aerial=None,
) -> WaterPlan:
    """The water near the route. `height(xz)`: the bare ground (AC Y, NaN where unknown),
    before the road is cut into it; `aerial`: the photo (`AerialGround`), or None."""
    route = shapely.LineString(route_xz) if len(route_xz) > 1 else shapely.Point(route_xz[0])
    route = route.simplify(2.0)
    lo, hi = np.min(route_xz, axis=0), np.max(route_xz, axis=0)
    box = (*(lo - HORIZON_M), *(hi + HORIZON_M))
    skipped: dict[str, int] = {}

    def skip(why: str) -> None:
        skipped[why] = skipped.get(why, 0) + 1

    seen = route.buffer(SEEN_M, quad_segs=4)
    shapely.prepare(seen)
    lines = [(p, _xz(projection, p.lonlat)) for p in osm.lines]
    zones = [route.buffer(d, quad_segs=4) for d in LEVEL_NEAR_M]
    todo = []
    for a in osm.areas:
        poly = _area(projection, a.outer, a.inners, box)
        parts = [p for p in _polygons(poly) if p.area >= MIN_AREA_M2 and p.intersects(seen)]
        if parts:
            todo.append((a, shapely.union_all(parts)))
    order = {"lake": 0, "harbour": 1, "pond": 2, "river": 3, "creek": 4}
    todo.sort(key=lambda ap: (order[_kind(*ap)], -ap[1].area))
    bodies: list[WaterBody] = []
    taken = shapely.Polygon()
    while todo:
        # Lakes first, then the rivers from their mouths up.
        near = [k for k, ap in enumerate(todo) if any(b.polygon.distance(ap[1]) < MOUTH_M
                                                      for b in bodies)]  # fmt: skip
        a, poly = todo.pop(near[0] if near and _kind(*todo[0]) not in STILL else 0)
        kind = _kind(a, poly)
        if not taken.is_empty:
            poly = poly.difference(taken)
            parts = [p for p in _polygons(poly) if p.area >= MIN_AREA_M2]
            if not parts:
                continue
            poly = shapely.union_all(parts)
        part = poly.intersection(seen)
        close = next((c for c in (poly.intersection(z) for z in zones) if c.area > 400.0), part)
        if kind == "pond" and aerial is not None:  # a stormwater basin may well be dry
            fr = photo.fractions(aerial, poly.buffer(-1.0) if poly.area > 100 else poly)
            if fr is not None and fr["water"] < 0.12:
                skip("dry_in_photo")
                continue
        into = [b for b in bodies if b.polygon.distance(poly) < MOUTH_M]
        body = None
        if kind in STILL:
            h = height(_inside_points(close, SAMPLES))
            h = h[np.isfinite(h)]
            if len(h) < 1:
                skip("no_ground")
                continue
            level = float(np.percentile(h, 25))
            near = [b for b in into if abs(b.level - level) < 0.6]
            if near:  # a harbour basin stands as high as the lake it opens to
                level = near[0].level
            body = WaterBody(a.id, kind, poly, level, a.tags)
        else:
            mine = _merged([np.asarray(g.coords) for _, p in lines
                            for g in shapely.get_parts(shapely.LineString(p).intersection(part))
                            if g.geom_type == "LineString" and g.length > 3.0])  # fmt: skip
            own = height(_inside_points(part, SAMPLES))
            own = np.median(own[np.isfinite(own)]) if np.isfinite(own).any() else np.inf
            below = [b.level for b in into if b.level < own + 0.5]  # (not a mill pond above it)
            got = _river_levels(part, mine, height, min(below, default=None))
            if got is None:
                skip("no_ground")
                continue
            body = WaterBody(a.id, kind, poly, float(got[1].min()), a.tags, *got)
        bodies.append(body)
        taken = shapely.union(taken, poly)
    for p, xz in lines:
        kind = line_kind(p.tags)
        rest = shapely.LineString(xz).intersection(seen)
        if not taken.is_empty:
            rest = rest.difference(taken)
        for g in shapely.get_parts(rest):
            if g.geom_type != "LineString" or g.length < 8.0:
                continue
            got = _creek_band(np.asarray(g.coords), kind, _width_tag(p.tags), height, aerial, route)
            if got is None:
                skip("no_open_creek")
                continue
            band = shapely.union_all(_polygons(got[0].difference(taken)))
            if band.area < 4.0:
                continue
            on = np.flatnonzero(shapely.dwithin(band, shapely.points(got[1]), 1.0))
            # Only what it runs into holds it up, not the pond or creek it comes from.
            end = shapely.Point(got[1][on[-1] if len(on) else -1])
            into = [float(b.height(np.array([[end.x, end.y]]))[0]) for b in bodies
                    if b.polygon.distance(end) < MOUTH_M]  # fmt: skip
            lev = np.maximum(got[2], min(into)) if into else got[2]
            bodies.append(WaterBody(p.id, "river" if kind == "river" else "creek", band,
                                    float(lev[on if len(on) else slice(None)].min()), p.tags,
                                    got[1], lev))  # fmt: skip
            taken = shapely.union(taken, band)
    shores = []
    for p in osm.shores:
        ring = _xz(projection, p.lonlat)
        closed = len(ring) > 3 and np.allclose(ring[0], ring[-1], atol=1e-3)
        g = shapely.make_valid(shapely.Polygon(ring)) if closed else shapely.LineString(ring)
        if g.intersects(seen):
            shores.append((p.tags, g))
    plan = WaterPlan(bodies, shores, skipped)
    plan.near = plan.polygon.intersection(seen)
    return plan
