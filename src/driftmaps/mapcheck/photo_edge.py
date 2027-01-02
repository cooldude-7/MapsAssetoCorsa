"""The curbs of the intersections as built, measured against the laser scan and the photo.

Every half metre round an intersection: how far is the curb that was built from the edge of the
road really? A stretch that is off is a finding. The scan has the curbs themselves; where there
is none, the photo's edge of the asphalt has to do. Where neither shows one (trees, shadow, a
paved lot beside it) there is nothing to measure, and an intersection that shows too little of
its curbs is listed as not checked: silence would look like a pass."""

from __future__ import annotations

import functools
import warnings
from dataclasses import dataclass
from itertools import repeat

import numpy as np
import shapely
import shapely.ops
from scipy.ndimage import binary_closing

from driftmaps.geometry.corner_fix import bends_more
from driftmaps.geometry.curb_scan import standing, with_holes, with_noses
from driftmaps.geometry.intersections import SIGNED
from driftmaps.geometry.median_sides import openings
from driftmaps.geometry.outline_photo import (
    ALONG_M,
    FULL_M,
    NONE_M,
    SCAN_REACH_M,
    SMALL_M,
    STEEP,
    Edge,
    middles,
    open_lanes,
    read_edges,
)
from driftmaps.mapcheck.context import Ctx

OFF_M = 0.5
SOFT_OFF_M = 1.0  # where grass begins without a curb, which is no sharp line
GRASSY_M = -1.2  # grass that far inside the edge, but where the road ends is not seen
BAY_M = 5.0  # a curb that swings out and back is a bay, if it is that long
RUN_M = 3.0  # as long as that ...
CAR_M = 7.0  # ... and a car at the curb looks like a curb further in, for its own length
SEEN_LEAST = 0.4  # of the curb near an intersection
THIN_M = 0.4
GAP_M = 12.0
STEADY_M = 0.5
AGREED_M = 2.0
MOUTH_M, MOUTH_BESIDE_M = 14.0, 4.0  # a driveway's first metres, and its corners
MOUTH_CORNER_M, MOUTH_EVEN_M, MOUTH_LEAVES_M = 4.0, 0.12, 0.5
ISLAND_SHARE = 0.75  # of a real island has to be built
ISLAND_M2, ISLAND_MOST_M2 = 4.0, 900.0
# A road goes on where the ground past its edge is as level and as dark as the road itself.
ON_M, ON_BARE_M, ON_LONG_M = 5.0, 2.6, 6.0
ON_STEP_M, ON_STEEP, ON_LIGHT, ON_PALE = 0.05, 0.05, 0.09, 1.2
EDGE_M = 12.0  # of a free roam's box
# What of a finished map a car drives on (a sidewalk across a road is no road).
DRIVEN = r"^1ROAD_(c|net|dw|places|ground|apron|ap_net)|^1GRAVEL|^places_|^ground_"


@dataclass
class Stretch:
    at: np.ndarray
    off: float  # the photo's edge is this much further out (negative: further in)
    length: float


@dataclass
class Measured:
    points: np.ndarray  # (N, 2) along the curb
    off: np.ndarray  # (N,) NaN where the photo does not show it
    spots: list[Stretch]

    @property
    def seen(self) -> float:
        return float(np.isfinite(self.off).mean()) if len(self.off) else 0.0


def runs(mask: np.ndarray) -> list[np.ndarray]:
    """The indices of each stretch of True round a closed ring."""
    k = np.flatnonzero(~mask)
    if not len(k):
        return [np.arange(len(mask))]
    roll = np.roll(np.arange(len(mask)), -k[0])
    cut = np.flatnonzero(np.diff(mask[roll].astype(int)) != 0) + 1
    return [part for part in np.split(roll, cut) if mask[part[0]]]


def _across_a_mouth(e: Edge, g: np.ndarray) -> bool:
    """Whether the curb seen inside the road at the points `g` is a street's own one that runs
    straight on as its corner begins to turn into a lane, and ends there: dropped, across the
    lane's mouth. (Round a real corner it comes back to the built edge.)"""
    q = e.ring[g] + e.normal[g] * e.seen[g][:, None]
    q = q - q.mean(axis=0)
    if e.grassy[g].any() or np.linalg.svd(q, compute_uv=False)[1] > MOUTH_EVEN_M * len(g) ** 0.5:
        return False
    for deep, other, beyond in ((g[0], g[-1], g[0] - 1), (g[-1], g[0], (g[-1] + 1) % len(e.seen))):
        then = e.seen[beyond]
        if e.seen[deep] < e.seen[other] - MOUTH_LEAVES_M and not then < e.seen[deep] + OFF_M:
            return True
    return False


def _spots(e: Edge, near: np.ndarray, mouths: shapely.Geometry | None = None) -> list[Stretch]:
    """`mouths`: where a lane's corners may be."""
    out = []
    for sign in (1.0, -1.0):
        with np.errstate(invalid="ignore"):
            wrong = near & (sign * e.seen > np.where(e.soft, SOFT_OFF_M, OFF_M))
        # What lies unseen between two wrong stretches is wrong too: right at a corner that
        # lacks its curve no curb can be measured.
        for g in runs(np.isnan(e.seen) & near):
            if len(g) * ALONG_M <= GAP_M and wrong[g[0] - 1] and wrong[(g[-1] + 1) % len(near)]:
                wrong[g] = True
        for g in runs(wrong):
            length = len(g) * ALONG_M
            off = float(np.nanmedian(e.seen[g]))
            if length < RUN_M or (sign < 0 and length < CAR_M and off < -1.2):
                continue
            mid = e.ring[g[len(g) // 2]]
            if sign < 0 and mouths is not None and shapely.contains_xy(mouths, *mid):
                if np.isfinite(e.seen[g]).all() and _across_a_mouth(e, g):
                    continue
            out.append(Stretch(mid, off, length))
    # A clear edge that the reading could not follow so far off is no corner "not seen".
    if e.missed is not None:
        with np.errstate(invalid="ignore"):
            wrong = near & (np.abs(e.missed) > OFF_M)
        for g in runs(wrong):
            off = float(np.median(e.missed[g]))
            if len(g) * ALONG_M >= RUN_M and np.median(np.abs(e.missed[g] - off)) < STEADY_M:
                out.append(Stretch(e.ring[g[len(g) // 2]], off, len(g) * ALONG_M))
    # (a short piece of "curb" that no road swings out to and back from: a bank's foot)
    return [s for s in out if s.length >= BAY_M or not bends_more(e, s)]


def measure(
    pixels, whole: shapely.Geometry, centre, behind_m: float, signal: bool, scan=None,
    verges=None, driveways: shapely.Geometry | None = None, lanes=None, ends=None,
    steep: int = STEEP[0], open_=None,
) -> Measured:
    """The outline of the pavement `whole` round an intersection against the photo and the
    laser's ground (`scan`, a `curb_scan.Patch`). `verges`: seen edges without a curb.
    `driveways`: their mouths, open as built, with the real street's dropped curb across.
    `lanes`: the middle of the streets, where no curb is (`outline_photo.middles`).
    `ends`: of the painted crosswalks (`walk_ends.of`). `steep`: how fast the real edge may
    leave the built one. `open_`: the middle of small lanes (`outline_photo.open_lanes`)."""
    full, none = (FULL_M, NONE_M) if signal else SMALL_M
    centre = np.asarray(centre, float)
    points, off, spots = [np.zeros((0, 2))], [np.zeros(0)], []
    mouths = None if driveways is None else driveways.buffer(MOUTH_CORNER_M)
    for e in read_edges(pixels, whole, centre, behind_m, full, none, scan, verges=verges,
                        lanes=lanes, ends=ends, steep=steep, open_=open_):  # fmt: skip
        near = np.hypot(*(e.ring - centre).T) < full
        if driveways is not None:
            at = shapely.contains_xy(driveways, *e.ring.T)
            with np.errstate(invalid="ignore"):
                e.seen = np.where(at & (e.seen < 0.0), np.nan, e.seen)
            if e.missed is not None:
                e.missed = np.where(at, np.nan, e.missed)
        # Grass on the road is wrong also where nothing shows the right edge.
        e.seen = np.where(e.grassy & np.isnan(e.seen), GRASSY_M, e.seen)
        points.append(e.ring[near])
        off.append(e.seen[near])
        spots += _spots(e, near, mouths)
    return Measured(np.concatenate(points), np.concatenate(off), spots)


def agreed(spots: list[Stretch], again: list[Stretch]) -> list[Stretch]:
    """The `spots` that are off in a second reading too. Between a curb and the foot of a bank
    beside it one reading takes this and the next one that; a wrong corner is off in both."""
    return [s for s in spots if any(
        s.off * t.off > 0.0 and np.hypot(*(s.at - t.at)) < 0.5 * (s.length + t.length) + AGREED_M
        for t in again)]  # fmt: skip


def goes_on(whole, paved, scan, centre, reach_m: float, pixels=None) -> list[Stretch]:
    """Where the road's edge was built across a road that goes on: no curb there, and the ground
    past it is asphalt as well, with nothing `paved` built on it. `at` lies on that ground."""
    out, centre = [], np.asarray(centre, float)
    shapely.prepare([whole, paved])
    far = np.arange(-1.5, ON_M + 0.01, 0.25)
    out_of, inside = far > 0.9, far < -0.7  # (between them lies the curb as built)
    for p in shapely.get_parts(whole):
        if p.geom_type != "Polygon" or p.length < 4 * ON_LONG_M:
            continue
        n = max(int(p.length / ALONG_M), 8)
        ring = shapely.get_coordinates(p.exterior.interpolate(np.arange(n) / n, normalized=True))
        along = np.roll(ring, -2, axis=0) - np.roll(ring, 2, axis=0)
        along /= np.maximum(np.hypot(*along.T), 1e-9)[:, None]
        side = np.stack([along[:, 1], -along[:, 0]], axis=1)
        if not shapely.is_ccw(p.exterior):
            side = -side
        near = np.hypot(*(ring - centre).T) < reach_m
        past = ring[:, None] + side[:, None] * far[None, :, None]
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            h, light = scan.heights(past), scan.lights(past)
            step = h[:, 2:] - h[:, :-2]  # over half a metre, beside the slope of it all
            step -= np.clip(np.nanmedian(step, axis=1), -ON_STEEP, ON_STEEP)[:, None]
            road = np.nanmedian(light[:, inside], axis=1)
            paler = light[:, out_of & (far < ON_BARE_M + 1.0)].mean(axis=1) - road
            on = (np.abs(step) < ON_STEP_M).all(axis=1) & (np.abs(paler) < ON_LIGHT)
        # (a gap between two roads has the other one behind it)
        first = past[:, out_of & (far < ON_BARE_M)]
        on &= near & ~shapely.contains_xy(paved, *np.moveaxis(first, 2, 0)).any(axis=1)
        if pixels is not None and on.any():
            px = np.asarray(pixels(past[on].reshape(-1, 2)), float).reshape(on.sum(), len(far), -1)
            leaf = (px[..., 3] - px[..., 0]) / (px[..., 3] + px[..., 0] + 1.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                shine = [np.nanmedian(px[:, k, :3].mean(axis=2), axis=1)
                         for k in (out_of & (far < ON_BARE_M + 1.0), inside)]  # fmt: skip
                other = np.nanmedian(leaf[:, out_of], axis=1) > 0.12
            on[np.flatnonzero(on)[other | (shine[0] > ON_PALE * shine[1])]] = False
        on = binary_closing(np.tile(on, 3), np.ones(5, bool))[n : 2 * n]
        for g in runs(on):
            if len(g) * ALONG_M >= ON_LONG_M:
                k = g[len(g) // 2]
                out.append(Stretch(ring[k] + 2.0 * side[k], ON_M, len(g) * ALONG_M))
    return out


def _driven(ctx: Ctx, at: np.ndarray) -> bool:
    """Whether the finished map has a road or a lot there (a lot is no part of the network)."""
    locator = getattr(ctx, "locator", None)
    return locator is not None and bool(len(locator(DRIVEN).hits(at[None])[0]))


def _maps_end(ctx: Ctx, at: np.ndarray) -> bool:
    """Whether a free roam's box ends there: every street is cut off at it."""
    box = getattr(getattr(ctx.geo, "area", None), "network", None)
    return box is not None and not box.contains(at[None], -EDGE_M)[0]


def _in_a_yard(ctx: Ctx, at: np.ndarray) -> bool:
    """Whether the road there is a lane to a yard or a garage: beside one all is paved."""
    at, best = shapely.Point(at), (np.inf, "")
    for r in getattr(ctx.net, "side_roads", ()):
        best = min(best, (shapely.LineString(r.xz).distance(at), r.highway or ""))
    route = shapely.LineString(ctx.geo.model.centre[:, [0, 2]])
    return best[1] == "service" and best[0] < route.distance(at)


def paved_by(net) -> shapely.Geometry:
    """All that the network lays for cars."""
    paved = [net.polygons.get(k) for k in ("asphalt", "gravel", "driveways")]
    return shapely.union_all([shapely.make_valid(p) for p in paved if p is not None])


def built(net, centre, reach_m: float) -> shapely.Geometry:
    """The asphalt round `centre` as it lies there: the curb over a road too wide is its edge."""
    left, right = (np.asarray(c)[:, [0, 2]] for c in net.route_columns[:2])
    quads = shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))
    quads = quads[~net.masks.hidden]
    disc = shapely.Point(centre).buffer(reach_m)
    quads = shapely.make_valid(quads[shapely.intersects(quads, disc)])
    road = shapely.union_all([net.polygons["asphalt"].intersection(disc), *quads])
    if not net.route_cut.is_empty:  # (what is left of the strip beyond the cut lies under it)
        road = road.buffer(0.03).difference(net.route_cut)  # (no hairline between the pieces)
        road = road.buffer(-THIN_M - 0.03).buffer(THIN_M)
    islands = net.polygons.get("islands")
    if islands is not None:
        road = road.union(islands.intersection(disc))
    return shapely.make_valid(road.buffer(0.15).buffer(-0.15))


def islands_off(net, whole, scan, centre, reach_m: float) -> tuple[list, list]:
    """(real islands that were not built, built ones that do not stand there), as polygons
    round `centre`; `whole`: the road with its islands."""
    disc = shapely.Point(centre).buffer(reach_m)
    area = shapely.Point(centre).buffer(reach_m + 12.0)
    road = _solid(whole.intersection(area))
    found = with_holes(scan, standing(scan, road, area)[0], shapely.Polygon())
    found = with_noses(scan, found, road)
    built = net.polygons.get("islands")
    mine = [] if built is None else [
        p for p in shapely.get_parts(built.intersection(area)) if p.geom_type == "Polygon"
    ]  # fmt: skip
    there, stand = shapely.union_all(found), shapely.union_all(mine)
    miss = [q for q in found if q.area > ISLAND_M2 and disc.contains(q.centroid)
            and q.intersection(stand.buffer(0.3)).area < ISLAND_SHARE * q.area
            and q.intersection(whole).area > 0.5 * q.area]  # (no: the ground inside a loop)
    extra = []
    for p in mine:
        if p.area <= ISLAND_M2 or not disc.contains(p) or p.intersects(area.boundary):
            continue
        read = np.isfinite(scan.heights(_points_in(p))).mean()
        if read > 0.7 and p.intersection(there.buffer(0.3)).area < 0.3 * p.area:
            extra.append(p)
    return miss, extra


def _solid(road: shapely.Geometry) -> shapely.Geometry:
    """The road without the holes that islands leave in it."""
    big = lambda r: shapely.Polygon(r).area > ISLAND_MOST_M2  # noqa: E731
    return shapely.union_all([
        shapely.Polygon(p.exterior, [r for r in p.interiors if big(r)])
        for p in shapely.get_parts(road) if p.geom_type == "Polygon"
    ])  # fmt: skip


def _points_in(p: shapely.Polygon) -> np.ndarray:
    x0, z0, x1, z1 = p.bounds
    gx, gz = np.meshgrid(np.arange(x0, x1, 0.4), np.arange(z0, z1, 0.4))
    xz = np.stack([gx.ravel(), gz.ravel()], axis=1)
    xz = xz[shapely.contains_xy(p, xz)]
    return xz if len(xz) else np.array(p.centroid.coords)


def _driveway_mouths(net) -> shapely.Geometry | None:
    out = []
    for r in getattr(net, "side_roads", ()):
        if r.highway == "service":
            line = shapely.LineString(r.xz)
            wide = float(np.median(r.model.half_width)) + MOUTH_BESIDE_M
            out += [shapely.ops.substring(line, a, b).buffer(wide)
                    for a, b in ((0.0, MOUTH_M), (-MOUTH_M, line.length))]  # fmt: skip
    if not out:
        return None
    mouths = shapely.union_all(out)
    shapely.prepare(mouths)
    return mouths


def photo_edge(ctx: Ctx) -> dict[str, list[dict]]:
    from driftmaps.geometry.network import behind_of

    net = ctx.net
    pixels, curbs = getattr(net, "photo_pixels", None), getattr(net, "curbs", None)
    if net is None or (pixels is None and curbs is None) or "asphalt" not in net.polygons:
        return {}
    off, unseen, metres, missing, extra, short = [], [], [], [], [], []
    paved = paved_by(net)
    curbed = getattr(net, "curbed_nodes", ())
    # (without curbs only the scan tells the asphalt from the bare ground beside it)
    todo = [x for x in net.intersections
            if curbs is not None or x.kind in SIGNED and behind_of(x.nodes, curbed)]  # fmt: skip
    places = [(x.centre, (NONE_M if x.kind == "signal" else SMALL_M[1]) + SCAN_REACH_M + 0.5)
              for x in todo]  # fmt: skip
    scans = curbs.patches(places) if curbs is not None else repeat(None)
    driveways = _driveway_mouths(net)
    streets = [(r.xz, r.model.half_width) for r in getattr(net, "side_roads", ())
               if r.highway != "service"]  # fmt: skip
    small = [(r.xz, r.model.half_width) for r in getattr(net, "side_roads", ())
             if r.highway == "service" and getattr(r, "paved", True)]  # fmt: skip
    for x, scan in zip(todo, scans, strict=False):
        signal = x.kind == "signal"
        whole = built(net, x.centre, NONE_M + 14.0)
        look = functools.partial(
            measure, pixels, whole, x.centre, behind_of(x.nodes, curbed), signal, scan,
            getattr(net, "verges", None), driveways,
            middles(streets, shapely.Point(x.centre).buffer(NONE_M)),
            getattr(net, "walk_ends", None),
            open_=open_lanes(small, shapely.Point(x.centre).buffer(NONE_M)))  # fmt: skip
        got = look()
        if got.spots and scan is not None:
            got.spots = agreed(got.spots, look(steep=STEEP[1]).spots)
        metres.append(got.off[np.isfinite(got.off)])
        if signal and got.seen < SEEN_LEAST:
            unseen.append({**ctx.where(x.centre), "seen": round(got.seen, 2), "node": x.nodes[0]})
        if scan is not None:
            for found, out in zip(
                islands_off(net, whole, scan, x.centre, FULL_M if signal else SMALL_M[0]),
                (missing, extra), strict=True,
            ):  # fmt: skip
                out += [{**ctx.where(p.centroid.coords[0]), "m2": round(p.area, 1),
                         "node": x.nodes[0]} for p in found]  # fmt: skip
            full = FULL_M if signal else SMALL_M[0]
            by = paved.intersection(shapely.Point(x.centre).buffer(full + 2 * ON_M))
            short += [{**ctx.where(s.at), "length": s.length, "node": x.nodes[0]}
                      for s in goes_on(whole, by, scan, x.centre, full, pixels)
                      if not _driven(ctx, s.at) and not _maps_end(ctx, s.at)
                      and not _in_a_yard(ctx, s.at)]  # fmt: skip
        for s in got.spots:
            off.append({**ctx.where(s.at), "metres": round(s.off, 1), "length": s.length,
                        "node": x.nodes[0]})  # fmt: skip
    if curbs is not None:  # a median where the ground is flat, anywhere on the map
        islands = net.polygons.get("islands")
        for p in [] if islands is None else shapely.get_parts(islands):
            extra += [{**ctx.where(p.intersection(cut).centroid.coords[0]), "metres": long,
                       "m2": round(p.intersection(cut).area, 1)}
                      for cut, long in openings(p, curbs) if p.intersects(cut)]  # fmt: skip
    if metres:
        m = np.abs(np.concatenate(metres))
        ctx.info["photo_edge"] = {"median_m": round(float(np.median(m)), 2) if len(m) else None,
                                  "within": round(float((m <= OFF_M).mean()), 3) if len(m) else 0,
                                  "intersections": len(metres)}  # fmt: skip
    hits = {"curb_off_photo": off, "road_ends_short": short, "island_missing": missing,
            "island_not_there": extra, "curb_not_seen": unseen}  # fmt: skip
    return {k: v for k, v in hits.items() if v}
