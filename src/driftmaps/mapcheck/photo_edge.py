"""The curbs of the intersections as built, measured against the laser scan and the photo.

Every half metre round an intersection: how far is the curb that was built from the edge of the
road really? A stretch that is off is a finding. The scan has the curbs themselves; where there
is none, the photo's edge of the asphalt has to do. Where neither shows one (trees, shadow, a
paved lot beside it) there is nothing to measure, and an intersection that shows too little of
its curbs is listed as not checked: silence would look like a pass."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import repeat

import numpy as np
import shapely

from driftmaps.geometry.outline_photo import (
    ALONG_M,
    FULL_M,
    NONE_M,
    SCAN_REACH_M,
    SMALL_M,
    Edge,
    read_edges,
)
from driftmaps.mapcheck.context import Ctx

OFF_M = 0.5
RUN_M = 3.0  # as long as that ...
CAR_M = 7.0  # ... and a car at the curb looks like a curb further in, for its own length
SEEN_LEAST = 0.4  # of the curb near an intersection
THIN_M = 0.4
GAP_M = 12.0
KINDS = ("signal", "all_way", "stop", "yield")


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


def _spots(e: Edge, near: np.ndarray) -> list[Stretch]:
    out = []
    for sign in (1.0, -1.0):
        with np.errstate(invalid="ignore"):
            wrong = near & (sign * e.seen > OFF_M)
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
            out.append(Stretch(e.ring[g[len(g) // 2]], off, length))
    return out


def measure(
    pixels, whole: shapely.Geometry, centre, behind_m: float, signal: bool, scan=None
) -> Measured:
    """The outline of the pavement `whole` round an intersection against the photo and the
    laser's ground (`scan`, a `curb_scan.Patch`)."""
    full, none = (FULL_M, NONE_M) if signal else SMALL_M
    centre = np.asarray(centre, float)
    points, off, spots = [np.zeros((0, 2))], [np.zeros(0)], []
    for e in read_edges(pixels, whole, centre, behind_m, full, none, scan):
        near = np.hypot(*(e.ring - centre).T) < full
        points.append(e.ring[near])
        off.append(e.seen[near])
        spots += _spots(e, near)
    return Measured(np.concatenate(points), np.concatenate(off), spots)


def built(net, centre, reach_m: float) -> shapely.Geometry:
    """The asphalt round `centre` as it lies there: the curb over a road too wide is its edge."""
    left, right = (np.asarray(c)[:, [0, 2]] for c in net.route_columns[:2])
    quads = shapely.polygons(np.stack([left[:-1], left[1:], right[1:], right[:-1]], axis=1))
    quads = quads[~net.masks.hidden]
    disc = shapely.Point(centre).buffer(reach_m)
    quads = shapely.make_valid(quads[shapely.intersects(quads, disc)])
    road = shapely.union_all([net.polygons["asphalt"].intersection(disc), *quads])
    if not net.route_cut.is_empty:  # (what is left of the strip beyond the cut lies under it)
        road = road.difference(net.route_cut).buffer(-THIN_M).buffer(THIN_M)
    islands = net.polygons.get("islands")
    if islands is not None:
        road = road.union(islands.intersection(disc))
    return shapely.make_valid(road.buffer(0.15).buffer(-0.15))


def photo_edge(ctx: Ctx) -> dict[str, list[dict]]:
    from driftmaps.geometry.network import CURB_BACK_M

    net = ctx.net
    pixels, curbs = getattr(net, "photo_pixels", None), getattr(net, "curbs", None)
    if net is None or (pixels is None and curbs is None) or "asphalt" not in net.polygons:
        return {}
    curbed = net.urban_bands.get("curb")
    if curbed is None or curbed.is_empty:
        return {}
    off, unseen, metres = [], [], []
    todo = [x for x in net.intersections if x.kind in KINDS and any(a.public for a in x.arms)
            and curbed.intersects(shapely.Point(x.centre).buffer(SMALL_M[0]))]  # fmt: skip
    reach = {k: (NONE_M if k == "signal" else SMALL_M[1]) + SCAN_REACH_M + 0.5 for k in KINDS}
    places = [(x.centre, reach[x.kind]) for x in todo]
    scans = curbs.patches(places) if curbs is not None else repeat(None)
    for x, scan in zip(todo, scans, strict=False):
        signal = x.kind == "signal"
        whole = built(net, x.centre, NONE_M + 14.0)
        got = measure(pixels, whole, x.centre, CURB_BACK_M, signal, scan)
        metres.append(got.off[np.isfinite(got.off)])
        if signal and got.seen < SEEN_LEAST:
            unseen.append({**ctx.where(x.centre), "seen": round(got.seen, 2), "node": x.nodes[0]})
        for s in got.spots:
            off.append({**ctx.where(s.at), "metres": round(s.off, 1), "length": s.length,
                        "node": x.nodes[0]})  # fmt: skip
    if metres:
        m = np.abs(np.concatenate(metres))
        ctx.info["photo_edge"] = {"median_m": round(float(np.median(m)), 2) if len(m) else None,
                                  "within": round(float((m <= OFF_M).mean()), 3) if len(m) else 0,
                                  "intersections": len(metres)}  # fmt: skip
    hits = {"curb_off_photo": off, "curb_not_seen": unseen}
    return {k: v for k, v in hits.items() if v}
