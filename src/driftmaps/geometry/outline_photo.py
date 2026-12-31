"""The outline of an intersection's asphalt, drawn onto the edge the aerial photo shows.

The outline as built (roads of a width, corners of a radius) is within a few metres of the real
one. Every half metre along it the photo is read across: where the ground stops looking like
this road's asphalt is the real edge. The moves are then smoothed along the outline, so a parked
car or a shadow pulls nothing and no kink can come of it; where the photo shows no edge (trees, a
paved lot next to it) the outline goes on between the places where it does."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.ndimage import uniform_filter1d
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from driftmaps.geometry.clip import only_areas
from driftmaps.geometry.corner_photo import like_road_here

ALONG_M = 0.5
ACROSS_M = 0.15
REACH_M = 4.0  # the real edge is this near the built one
FULL_M, NONE_M = 30.0, 46.0  # how far from the middle of a big intersection the edges move ...
SMALL_M = (15.0, 24.0)  # ... and of a small one
INSIDE_M = 3.3
AVERAGE_M = 2.5
SURE = 0.75  # as much of a profile agrees with one edge
STIFF = 400.0  # smoothing: against bends in the move
HOLD = 0.02  # ... and against moving without a reason
OUTLIER_M = 0.6
OPEN_M = 9.0  # an edge with more road this close behind it is a median's


@dataclass
class Edge:
    """Points along one ring of the outline, their outward normals and moves in metres."""

    ring: np.ndarray
    normal: np.ndarray
    seen: np.ndarray  # where the photo has the edge, along `normal`; NaN unsure
    move: np.ndarray


def _normals(p: np.ndarray, poly: shapely.Polygon) -> np.ndarray:
    t = np.roll(p, -3, axis=0) - np.roll(p, 3, axis=0)
    t /= np.maximum(np.hypot(*t.T)[:, None], 1e-9)
    n = np.stack([t[:, 1], -t[:, 0]], axis=1)
    inside = shapely.contains_xy(poly, *(p + 0.4 * n).T).mean() > 0.5
    return -n if inside else n


def smooth_moves(seen: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The moves (N,) round a closed ring that follow `seen` (NaN: nothing) without bends."""
    n = len(seen)
    have = np.isfinite(seen)
    y = np.where(have, seen, 0.0)
    w = np.where(have, weight, 0.0)
    d2 = diags([1.0, -2.0, 1.0, 1.0, 1.0], [-1, 0, 1, n - 1, 1 - n], shape=(n, n), format="csc")
    bend = STIFF * (d2.T @ d2)
    move, robust = np.zeros(n), np.ones(n)
    for _ in range(6):
        a = (diags(w * robust + HOLD) + bend).tocsc()
        move = spsolve(a, w * robust * y)
        robust = 1.0 / np.maximum(np.abs(y - move) / OUTLIER_M, 1.0) ** 2
    return move


def read_edges(
    sample: Callable[[np.ndarray], np.ndarray], asphalt: shapely.Geometry, centre,
    behind_m: float, full_m: float = FULL_M, none_m: float = NONE_M,
) -> list[Edge]:  # fmt: skip
    """The outer edges of the `asphalt` round `centre` and how far each has to move.
    `behind_m`: gutter and curb, which the photo's edge includes and the asphalt does not.
    Up to `full_m` from the centre an edge moves all the way, from `none_m` on not at all."""
    centre = np.asarray(centre, float)
    ax = np.arange(-none_m - REACH_M, none_m + REACH_M, ACROSS_M)
    gx, gz = np.meshgrid(ax + centre[0], ax + centre[1])
    px = np.asarray(sample(np.stack([gx.ravel(), gz.ravel()], axis=1)), float)
    px = px.reshape(len(ax), len(ax), -1)
    if np.isfinite(px[..., 0]).mean() < 0.95:
        return []
    px = np.nan_to_num(px)
    # (well inside: a road built too wide has the sidewalk along its edges)
    core = asphalt.buffer(-INSIDE_M).intersection(shapely.Point(centre).buffer(full_m))
    band = asphalt.boundary.intersection(shapely.Point(centre).buffer(none_m)).buffer(REACH_M + 1.0)
    alike = like_road_here(px, shapely.contains_xy(core, gx, gz), shapely.contains_xy(band, gx, gz))
    if alike is None:
        return []
    across = np.arange(-REACH_M, REACH_M + 0.5 * ACROSS_M, ACROSS_M)
    out = []
    for poly in shapely.get_parts(asphalt):
        if poly.geom_type != "Polygon" or poly.length < 20.0:
            continue
        ring = shapely.LineString(poly.exterior.coords)
        n = int(ring.length / ALONG_M)
        p = shapely.get_coordinates(
            shapely.line_interpolate_point(ring, np.arange(n) * ring.length / n)
        )
        normal = _normals(p, poly)
        far = np.hypot(*(p - centre).T)
        q = p[:, None] + normal[:, None] * across[None, :, None]
        ij = np.floor((q - centre + none_m + REACH_M) / ACROSS_M).astype(int)
        ok = ((ij >= 0) & (ij < len(ax))).all(axis=2)
        ij = np.clip(ij, 0, len(ax) - 1)
        a = np.where(ok, alike[ij[..., 1], ij[..., 0]], 0.0)
        a = uniform_filter1d(a, int(AVERAGE_M / ALONG_M), axis=0, mode="wrap")
        c = np.cumsum(a, axis=1)
        score = 2.0 * c - c[:, -1:]
        k = score.argmax(axis=1)
        best = np.take_along_axis(score, k[:, None], 1)[:, 0]
        best /= np.maximum(np.abs(a).sum(axis=1), 1e-6)
        sure = (best > SURE) & (k > 3) & (k < len(across) - 4) & ok.all(axis=1)
        # A median's edge, or a road's cut end, is not the curb.
        ray = shapely.linestrings(np.stack([p + 0.3 * normal, p + OPEN_M * normal], axis=1))
        sure &= ~shapely.intersects(asphalt, ray) & (far < none_m - 2.0)
        seen = np.where(sure, across[k] + 0.5 * ACROSS_M - behind_m, np.nan)
        if np.isfinite(seen).sum() * ALONG_M < 8.0:
            continue
        move = smooth_moves(seen, np.clip((best - SURE) / (1.0 - SURE), 0.1, 1.0))
        near = np.clip((none_m - far) / (none_m - full_m), 0.0, 1.0)
        move *= near * near * (3.0 - 2.0 * near)
        out.append(Edge(p, normal, seen, np.clip(move, -REACH_M, REACH_M)))
    return out


def redrawn(
    asphalt: shapely.Geometry, edges: list[Edge]
) -> tuple[shapely.Geometry, shapely.Geometry]:
    """(what is added to the `asphalt`, what is taken off it) by the edges' moves."""
    more, less = [], []
    for e in edges:
        q = e.ring + e.normal * e.move[:, None]
        a, b = np.concatenate([e.ring, e.ring[:1]]), np.concatenate([q, q[:1]])
        m = np.concatenate([e.move, e.move[:1]])
        strips = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))
        strips = shapely.make_valid(strips)
        size = 0.5 * (m[:-1] + m[1:])
        more += list(strips[size > 0.02])
        less += list(strips[size < -0.02])
    grow = shapely.union_all(more).buffer(0.02).buffer(-0.01) if more else shapely.Polygon()
    cut = shapely.union_all(less) if less else shapely.Polygon()
    # On a millimetre grid: the strips' edges all but coincide with the asphalt's.
    asphalt, grow, cut = (_flat(g) for g in (asphalt, grow, cut))
    added, taken = grow.difference(asphalt), cut.difference(grow).intersection(asphalt)
    return _flat(added), _flat(taken)


def _flat(g: shapely.Geometry) -> shapely.Geometry:
    return only_areas(shapely.set_precision(only_areas(shapely.make_valid(g)), 0.001))
