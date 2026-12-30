"""Gas station canopies that the map has only as a plain building, or as one outline with the
kiosk.

A canopy is told by all of this together, so a kiosk or a shop stays a building:

- a fuel station's point within `NEAR_M`, and no `building=roof` there already;
- a rectangle `WIDTH_M` x `LENGTH_M` (a whole outline, or the straight bar cut off an L or T);
- the lidar measures a flat top at `TOP_M` over it (a kiosk is lower);
- the photo shows bare pavement along both long sides, where cars stand at the pumps;
- another building, or the rest of the outline, is the kiosk.

At most one per station: the largest. It becomes a `building=roof` footprint, which
`geometry.buildings` stands on columns with pumps.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import numpy as np
import shapely
from shapely.ops import split

from driftmaps.geometry import place_photo as photo

__all__ = ["split_canopies"]

NEAR_M = 40.0
WIDTH_M = (5.0, 16.0)
LENGTH_M = (11.0, 48.0)
TOP_M = (4.5, 7.5)
FLAT_M = 0.9  # between the 25th and the 75th percentile of the lidar heights
KIOSK_M2 = 25.0
GREEN = 0.15  # at most, of a strip 1.5 to 5.5 m off each long side ...
PAVED = 0.25  # ... and at least (worn dark asphalt reads as artificial turf: neither)


def _bar(g: shapely.Geometry) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """(corners, unit long axis, length, width) of a rectangular polygon."""
    if g.geom_type != "Polygon" or g.area < WIDTH_M[0] * LENGTH_M[0]:
        return None
    box = shapely.minimum_rotated_rectangle(g)
    if box.geom_type != "Polygon" or g.area < 0.9 * box.area:
        return None
    c = shapely.get_coordinates(box)[:4]
    e = [c[1] - c[0], c[2] - c[1]]
    n = [float(np.linalg.norm(v)) for v in e]
    k = int(n[1] > n[0])
    if not (LENGTH_M[0] <= n[k] <= LENGTH_M[1] and WIDTH_M[0] <= n[1 - k] <= WIDTH_M[1]):
        return None
    return c, e[k] / n[k], n[k], n[1 - k]


def _parts(g: shapely.Polygon) -> list[tuple[shapely.Polygon, shapely.Geometry]]:
    """(bar, rest) for the outline itself and for every straight cut along one of its edges."""
    out = [(g, shapely.Polygon())]
    if g.area > 0.9 * shapely.minimum_rotated_rectangle(g).area:
        return out
    ring = shapely.get_coordinates(g.exterior.simplify(0.5))
    for a, b in zip(ring[:-1], ring[1:], strict=True):
        d = b - a
        n = float(np.linalg.norm(d))
        if n < 2.0:
            continue
        # a hair inside, so that the cut is not the edge itself
        cut = shapely.LineString([a - d / n * 200.0, b + d / n * 200.0])
        got = [p for p in shapely.get_parts(split(g, cut)) if p.area > 1.0]
        if len(got) >= 2:
            big = shapely.union_all(got)
            out += [(p, big.difference(p.buffer(0.01))) for p in got]
    return out


def split_canopies(
    footprints: Sequence, stations: Sequence[np.ndarray], to_xz: Callable, to_lonlat: Callable,
    height: Callable[[np.ndarray], np.ndarray] | None, aerial,
) -> list:  # fmt: skip
    """`footprints` (`geo.buildings.Footprint`) with the canopies of the fuel `stations` (XZ
    points) as `building=roof` outlines of their own (module notes). `height(xz)`: lidar
    heights above the ground."""
    fps = list(footprints)
    if not len(stations) or height is None or aerial is None:
        return fps
    polys = [shapely.make_valid(shapely.Polygon(to_xz(f.lonlat))) if len(f.lonlat) >= 4
             else shapely.Polygon() for f in fps]  # fmt: skip
    tree = shapely.STRtree(polys)
    changed: dict[int, list] = {}
    for p in stations:
        pt = shapely.Point(np.asarray(p, float))
        near = [int(i) for i in tree.query(pt, "dwithin", NEAR_M) if not polys[i].is_empty]
        if any(fps[i].kind == "roof" or i in changed for i in near):
            continue
        best = None
        for i in near:
            if polys[i].geom_type != "Polygon" or polys[i].area > 1500.0:
                continue
            others = any(j != i and polys[j].area >= KIOSK_M2 for j in near)
            for bar, rest in _parts(polys[i]):
                got = _bar(bar)
                if got is None or not (others or rest.area >= KIOSK_M2):
                    continue
                if best is not None and bar.area <= best[1].area:
                    continue
                if _is_canopy(bar, got, height, aerial, shapely.union_all(
                        [rest, *(polys[j] for j in near if j != i)])):  # fmt: skip
                    best = (i, bar, rest)
        if best is None:
            continue
        i, bar, rest = best
        roof = dataclasses.replace(
            fps[i], id=fps[i].id + ":canopy", lonlat=to_lonlat(_closed(bar)),
            tags={"building": "roof", "amenity": "fuel"}, peak_m=None, eave_m=None, low_m=None,
            ms_height_m=None, also=())  # fmt: skip
        rest = [q for q in shapely.get_parts(rest) if q.geom_type == "Polygon" and q.area > 9.0]
        rest.sort(key=lambda q: -q.area)
        changed[i] = [roof] + [
            dataclasses.replace(fps[i], id=fps[i].id + (f":{k}" if k else ""),
                                lonlat=to_lonlat(_closed(q))) for k, q in enumerate(rest)
        ]  # fmt: skip
    return [q for i, f in enumerate(fps) for q in changed.get(i, [f])]


def _closed(g: shapely.Polygon) -> np.ndarray:
    return shapely.get_coordinates(g.exterior.simplify(0.05))


def _is_canopy(bar, got, height, aerial, others: shapely.Geometry) -> bool:
    corners, u, length, width = got
    c = corners.mean(axis=0)
    v = np.array([-u[1], u[0]])
    s, t = np.meshgrid(np.linspace(-0.4, 0.4, 9) * length, np.linspace(-0.3, 0.3, 5) * width)
    try:
        h = np.asarray(height(c + s.reshape(-1, 1) * u + t.reshape(-1, 1) * v), float)
    except (OSError, RuntimeError, ValueError):
        return False
    h = h[np.isfinite(h)]
    if len(h) < 20:
        return False
    lo, mid, hi = np.percentile(h, [25, 50, 75])
    if not TOP_M[0] <= mid <= TOP_M[1] or hi - lo > FLAT_M:
        return False
    for side in (-1.0, 1.0):
        a, b = (c + v * side * (0.5 * width + o) for o in (1.5, 5.5))
        strip = shapely.Polygon([a - u * 0.45 * length, a + u * 0.45 * length,
                                 b + u * 0.45 * length, b - u * 0.45 * length])  # fmt: skip
        free = strip.difference(others)
        if free.area < 0.5 * strip.area:
            return False
        fr = photo.fractions(aerial, free)
        if fr is None or fr["veg"] + fr["dirt"] > GREEN or fr["pave"] < PAVED:
            return False
    return True
