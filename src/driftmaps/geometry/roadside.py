"""The strip between the road and the houses or fields: fences, long grass, the edge of the woods
and the tree line on the horizon. Plain textured geometry for the default build, one atlas
(`ac.roadside_textures`) and two materials.

- Fences: `geometry.roadside_fences`.
- Rough grass: cards of long grass where nobody mows: beyond the shoulder of country roads and
  on open land. Evidence, in this order: the land mapped in OSM, points 0.15 to 1.2 m above the
  ground in the lidar cloud, and the April aerial photo, in which mown lawns are green and long
  grass is brown. In front of houses the grass is mown unless the points say otherwise.
- Wood edges: undergrowth in front of the outer trees, where the cloud shows leaves near the
  ground there.
- Horizon: tree lines 400 to 1,500 m out where the land cover says forest.

Nothing here is solid but fences inside the hidden walls' corridor, which get their own hidden
wall.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.model import (
    BlendMode,
    DepthMode,
    Material,
    MaterialProperty,
    TextureMapping,
)
from driftmaps.ac.roadside_textures import (
    ATLAS_NAME,
    BANDS,
    MAT_M,
    MAT_NAME,
    band_v,
    mat_texture,
    roadside_texture,
)
from driftmaps.geometry.primitives import MeshData
from driftmaps.geometry.roadside_fences import EdgeDistance, Fence

__all__ = [
    "Cards",
    "RoadsidePlan",
    "Rough",
    "add_roadside",
    "brush_cards",
    "fence_meshes",
    "horizon_cards",
    "rough_cards",
]

GroundFn = Callable[[np.ndarray], np.ndarray]

FENCE_CELL_M = 160.0
FENCE_LOD_M = 700.0
CARD_CELL_M = 120.0
GRASS_LOD_M = 230.0
MAT_LOD_M = 200.0
BRUSH_LOD_M = 500.0
STEP_M = 2.44
WALL_THICK_M = 0.2
COLLIDER_H = 1.6


@dataclass
class Cards:
    """Upright cards: middle, half vector along the card (AC XZ), height, atlas band and a
    random number 0..1 for which part of the band each shows."""

    xz: np.ndarray
    half: np.ndarray
    height: np.ndarray
    band: np.ndarray  # of str
    u0: np.ndarray
    lod_m: float = GRASS_LOD_M
    name: str = "verge"

    def __len__(self) -> int:
        return len(self.xz)


@dataclass
class RoadsidePlan:
    fences: list[Fence] = field(default_factory=list)
    cards: list[Cards] = field(default_factory=list)
    mats: list[MeshData] = field(default_factory=list)  # matted grass on the ground
    corridor: shapely.Geometry | None = None  # inside the hidden walls: fences are solid
    stats: dict[str, object] = field(default_factory=dict)
    ground: GroundFn | None = field(default=None, repr=False)

    def fence_area(self, off: float = 0.0) -> list[shapely.Geometry]:
        """The fences as thin polygons, for what must not stand in them."""
        return [shapely.LineString(f.xz).buffer(0.1 + off) for f in self.fences]


# --------------------------------------------------------------------------------------------
# Rough grass
# --------------------------------------------------------------------------------------------


@dataclass
class Rough:
    """What the long grass is planned with (AC XZ, metres)."""

    hard: shapely.Geometry  # roads, shoulders, sidewalks
    road_xz: np.ndarray
    road_urban: np.ndarray  # (K,) curbed there
    keep_off: shapely.Geometry | None  # driveways, buildings, water, courts, fences
    houses: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    junctions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    views: shapely.Geometry | None = None
    land: Sequence[tuple[shapely.Geometry, str]] = ()
    low: tuple[np.ndarray, np.ndarray] | None = None  # points 0.15-1.2 m up, and heights
    photo: Callable[[np.ndarray], np.ndarray] | None = None  # (N, 4) R, G, B, NIR
    route_xz: np.ndarray | None = None  # the driven line


COUNTRY_M = 11.0  # the verge of a country road: this far beyond the shoulder
OPEN_M = 42.0  # open land beside a street
LAWN_M = 26.0  # grass this near a country house is mown
TOWN_HOUSE_M = 34.0  # no open land this near a house in town
SPACING_M = 2.0
MAT_REACH_M = 4.6  # matted grass on the ground up to here beyond the pavement
MAT_LIFT_M, MAT_SINK_M = 0.025, 0.03  # above the ground; its outer edge runs out under it
NEAR_ROW_M = 1.4  # up to here one row of short grass along the pavement
ROW_STEP_M = 2.3
SHADE = 65.0  # darker ground is a tree's shadow in the photo: the mat covers all of it
GRAVEL = 113.0  # brighter ground (mean of R, G, B) that is not green is gravel or soil
STRIP_M = 1.8  # beyond the cut edge of a country road
FAR_ROUTE_M = 70.0  # side roads this far off get a fifth of the grass


def _u01(rng_key: str, n: int, k: int) -> np.ndarray:
    seed = int.from_bytes(rng_key.encode("utf-8")[-8:].rjust(8, b"\0"), "little") % (2**63)
    return np.random.default_rng([seed, k]).uniform(0.0, 1.0, n)


def _spots(site: Rough, reach: float, spacing: float, seed: str) -> np.ndarray:
    """Jittered points, about `spacing` apart, on the soft ground within `reach` of the roads."""
    band = site.hard.buffer(reach, quad_segs=4).simplify(0.5)
    shapely.prepare(band)
    x0, z0, x1, z1 = band.bounds
    out = []
    cell = 200.0
    for gx in np.arange(math.floor(x0 / cell), math.ceil(x1 / cell)):
        for gz in np.arange(math.floor(z0 / cell), math.ceil(z1 / cell)):
            box = shapely.box(gx * cell, gz * cell, (gx + 1) * cell, (gz + 1) * cell)
            if not band.intersects(box):
                continue
            a = (np.arange(int(cell / spacing)) + 0.5) * spacing
            gridx, gridz = np.meshgrid(gx * cell + a, gz * cell + a)
            out.append(np.stack([gridx.ravel(), gridz.ravel()], axis=1))
    if not out:
        return np.zeros((0, 2))
    p = np.concatenate(out)
    p += (np.stack([_u01(seed, len(p), 1), _u01(seed, len(p), 2)], axis=1) - 0.5) * spacing * 0.9
    return p[shapely.contains_xy(band, p[:, 0], p[:, 1])]


def _edge_row(site: Rough, seed: str) -> np.ndarray:
    """Points every `ROW_STEP_M` along the edge of the pavement, just outside it."""
    line = site.hard.buffer(0.55, quad_segs=4).simplify(0.05).boundary
    out = []
    for g in shapely.get_parts(line):
        n = int(g.length / ROW_STEP_M)
        if n > 3:
            out.append(
                shapely.get_coordinates(
                    shapely.line_interpolate_point(g, (np.arange(n) + 0.5) * g.length / n)
                )
            )
    if not out:
        return np.zeros((0, 2))
    p = np.concatenate(out)
    return p + (np.stack([_u01(seed, len(p), k) for k in (12, 13)], axis=1) - 0.5) * 0.3


def _land_at(land, p: np.ndarray) -> np.ndarray:
    out = np.full(len(p), "", dtype=object)
    if not land:
        return out
    order = sorted(land, key=lambda gk: -gk[0].area)  # the smaller area is the truer one
    tree = shapely.STRtree([g for g, _ in order])
    i, j = tree.query(shapely.points(p), predicate="intersects")
    for a, b in sorted(zip(i.tolist(), j.tolist(), strict=True), key=lambda t: t[1]):
        out[a] = order[b][1]
    return out


def greenness(rgbn: np.ndarray) -> np.ndarray:
    """NDVI of the photo's pixels; NaN without photo."""
    r, n = rgbn[:, 0], rgbn[:, 3]
    return (n - r) / np.maximum(n + r, 1.0)


def _row_percentile(values: np.ndarray, q: float) -> np.ndarray:
    """`np.nanpercentile(values, 100 q, axis=1)`, which goes row by row in Python; every row has
    a number."""
    s = np.sort(values, axis=1)  # NaN last
    at = q * (np.isfinite(s).sum(axis=1) - 1)
    lo = np.floor(at).astype(np.int64)
    rows = np.arange(len(s))
    a, b = s[rows, lo], s[rows, np.ceil(at).astype(np.int64)]
    return a + (b - a) * (at - lo)


def rough_cards(site: Rough, seed: str) -> tuple[Cards, np.ndarray, dict[str, float]]:
    """Cards of long grass on the unmown ground beside the roads (module notes), points all
    over that ground near the pavement (`grass_mats`), and counts."""
    none = np.zeros((0, 2))
    empty = Cards(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0), np.zeros(0, object), np.zeros(0))
    if not len(site.road_xz) or site.hard.is_empty:
        return empty, none, {}
    row = _edge_row(site, seed)
    p = np.concatenate([row, _spots(site, OPEN_M, SPACING_M, seed)])
    if not len(p):
        return empty, none, {}
    pts = shapely.points(p)
    edge = EdgeDistance(site.hard)(p)
    _, j = cKDTree(site.road_xz).query(p)
    urban = np.asarray(site.road_urban, bool)[j]
    first = np.arange(len(p)) < len(row)
    keep = np.where(first, edge > 0.3, edge > NEAR_ROW_M) & (urban | (edge < COUNTRY_M))
    # Farther out the cards stand wider apart: from the road the rows close up.
    share = np.interp(edge, [NEAR_ROW_M, 6.0, 8.0, 14.0, OPEN_M],
                      [0.48, 0.36, 0.28, 0.22, 0.11])  # fmt: skip
    share[urban] = np.interp(edge[urban], [NEAR_ROW_M, 12.0, OPEN_M], [0.6, 0.45, 0.24])
    share[first] = 1.0
    on_route = np.ones(len(p), bool)
    if site.route_xz is not None and len(site.route_xz):
        on_route = cKDTree(site.route_xz).query(p)[0] < FAR_ROUTE_M
        share *= np.where(on_route, 1.0, 0.2)
    chosen = _u01(seed, len(p), 3)
    if site.keep_off is not None and not site.keep_off.is_empty:
        shapely.prepare(site.keep_off)
        keep &= ~shapely.dwithin(site.keep_off, pts, 1.1)
    p, edge, urban, chosen, share, on_route = (
        v[keep] for v in (p, edge, urban, chosen, share, on_route)
    )
    if not len(p):
        return empty, none, {}
    land = _land_at(site.land, p)
    house = cKDTree(site.houses).query(p)[0] if len(site.houses) else np.full(len(p), np.inf)
    n_low, top = np.zeros(len(p)), np.full(len(p), np.nan)
    if site.low is not None and len(site.low[0]):
        d, i = cKDTree(site.low[0]).query(p, k=8, distance_upper_bound=3.0)
        ok = np.isfinite(d)
        n_low = ok.sum(axis=1)
        h = np.where(ok, np.append(site.low[1], 0.0)[i], np.nan)
        top[n_low > 0] = _row_percentile(h[n_low > 0], 0.85)
    green, bare = np.full(len(p), np.nan), np.zeros(len(p), bool)
    reach = np.full(len(p), MAT_REACH_M)
    if site.photo is not None:
        rgbn = np.asarray(site.photo(p), float)
        green = greenness(rgbn)
        reach[rgbn[:, :3].mean(axis=1) < SHADE] = COUNTRY_M
        bare = (green < 0.16) & (rgbn[:, :3].mean(axis=1) > GRAVEL) & (n_low < 2)
    brown, lush = green < 0.16, green > 0.27  # NaN: neither
    mown = np.isin(land, ("mown", "school", "graves"))
    open_land = np.isin(land, ("wild", "wood", "farm"))
    # Along a country road the grass is cut once or twice a year, lawns every week.
    country = ~urban & ~mown & (
        (n_low >= 2) | ((house > LAWN_M) & (~lush | open_land | (edge < 5.0)))
        | (brown & (house > 12.0))
    )  # fmt: skip
    country &= ~(lush & (house < 75.0) & ~open_land)  # the lawns of a big lot
    # Ploughed fields are brown too: beyond the first metres a farm needs points.
    country &= (edge < 7.0) | (n_low >= 2) | (land != "farm")
    town = urban & ~mown & (house > TOWN_HOUSE_M) & (
        (open_land & ~lush) | ((n_low >= 2) & (brown | np.isnan(green))) | (brown & (n_low >= 1))
    )  # fmt: skip
    rough = (country | town) & ~bare
    zone = p[rough & on_route & (edge < reach)]
    # Brown strips behind the first metres stand high until the winter: closer together.
    strip = brown & ~urban & (edge > STRIP_M) & (edge < 7.0)
    rough &= chosen < share * np.where(strip, 1.8, 1.0)
    if rough.any():  # a clump alone on open ground looks lost
        spots = cKDTree(p[rough])
        rough[rough] = spots.query_ball_point(p[rough], 7.0, return_length=True) > 3
    p, edge, urban, top, brown, strip = (v[rough] for v in (p, edge, urban, top, brown, strip))
    if not len(p):
        return empty, none, {}
    u = [_u01(seed, len(p), k) for k in range(4, 10)]
    tall = np.where(np.isfinite(top), np.clip(1.15 * top, 0.45, 1.5), np.where(strip, 0.9, 0.6))
    tall = tall * (0.75 + 0.5 * u[0])
    tall = np.minimum(tall, 0.26 + 0.2 * np.maximum(edge - 0.6, 0.0))  # short beside the gravel
    if len(site.junctions):  # nothing in the way of a look round the corner
        near = cKDTree(site.junctions).query(p)[0] < 28.0
        tall = np.where(near, np.minimum(tall, 0.35), tall)
    if site.views is not None and not site.views.is_empty:  # signs stand 1.5 m up and more
        shapely.prepare(site.views)
        tall = np.where(shapely.dwithin(site.views, shapely.points(p), 1.2),
                        np.minimum(tall, 0.8), tall)  # fmt: skip
    dry = np.where(brown, 0.8, np.where(urban, 0.92, 0.3)) * np.interp(
        edge, [1.0, 3.5], [0.15, 1.0]
    )
    band = np.where(tall > 1.05, "reed", np.where(u[1] < dry, "dry", "grass")).astype(object)
    # Across the view of both directions of travel: never edge-on to all of the road.
    _, j = cKDTree(site.road_xz).query(p)
    last = len(site.road_xz) - 1
    ahead = site.road_xz[np.minimum(j + 1, last)] - site.road_xz[np.maximum(j - 1, 0)]
    # Along the pavement every other card follows it, for who looks aside.
    along = (edge < NEAR_ROW_M) & (u[0] < 0.5)
    turn = np.where(along, 0.22 * u[4], 0.55 + 0.75 * u[4])
    a = np.arctan2(ahead[:, 1], ahead[:, 0]) + np.where(u[3] < 0.5, 1.0, -1.0) * turn
    length = np.where(edge < NEAR_ROW_M, 2.1, 2.7) + 0.9 * u[5] + 0.6 * tall
    length += np.interp(edge, [8.0, 25.0], [0.0, 3.0])  # wider where nobody sees the blades
    length = np.minimum(
        length, 2.0 * np.maximum(edge - 0.12, 0.25) / np.sin(np.maximum(turn, 0.05))
    )
    # At corners the pavement is not where the nearest road says: no blade lies on it.
    way = np.stack([np.cos(a), np.sin(a)], axis=1)
    for _ in range(2):
        over = np.zeros(len(p), bool)
        for sign in (-1.0, 1.0):
            q = p + sign * 0.5 * length[:, None] * way
            over |= shapely.contains_xy(site.hard, q[:, 0], q[:, 1])
        length = np.where(over, 0.5 * length, length)
    half = 0.5 * length[:, None] * np.stack([np.cos(a), np.sin(a)], axis=1)
    cards = Cards(p, half, tall, band, u[2])
    return (
        cards,
        zone,
        {
            "cards": len(p),
            "country": int((~urban).sum()),
            "open_land": int(urban.sum()),
            "edge_row": int((edge < NEAR_ROW_M).sum()),
        },
    )


def _open_edge(triangles: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """The vertices where the ground goes on beyond the triangles `sel`."""

    def border(tri: np.ndarray) -> np.ndarray:
        e = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).astype(np.int64), axis=1)
        key, n = np.unique(e[:, 0] * size + e[:, 1], return_counts=True)
        return key[n == 1]

    size = int(triangles.max()) + 1
    key = np.setdiff1d(border(triangles[sel]), border(triangles))
    return np.unique(np.concatenate([key // size, key % size]))


def grass_mats(
    points: np.ndarray, heights: np.ndarray, normals: np.ndarray, triangles: np.ndarray,
    zone: np.ndarray, reach: float = 1.5, cell_m: float = CARD_CELL_M,
) -> list[MeshData]:  # fmt: skip
    """The terrain's triangles around the `zone` points once more, just above the ground, for
    matted grass between the cards. `points` (M, 2) XZ."""
    if not len(zone) or not len(triangles):
        return []
    mid = points[triangles].mean(axis=1)
    lo, hi = zone.min(axis=0) - 5.0, zone.max(axis=0) + 5.0
    sel = np.flatnonzero(((mid > lo) & (mid < hi)).all(axis=1))
    d = cKDTree(zone).query(mid[sel], distance_upper_bound=reach)[0]
    sel = sel[np.isfinite(d)]
    if not len(sel):
        return []
    lift = np.full(len(points), MAT_LIFT_M)
    lift[_open_edge(triangles, sel)] = -MAT_SINK_M
    cell = np.floor(mid[sel] / cell_m).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = []
    for k in range(int(inv.max()) + 1):
        v, idx = np.unique(triangles[sel[inv == k]], return_inverse=True)
        pos = np.stack([points[v, 0], heights[v] + lift[v], points[v, 1]], axis=1)
        tan = np.zeros_like(pos)
        tan[:, 0] = 1.0
        out.append(MeshData(pos, normals[v], points[v] / MAT_M, tan, idx.reshape(-1)))
    return out


# --------------------------------------------------------------------------------------------
# Wood edges and the horizon
# --------------------------------------------------------------------------------------------


def brush_cards(
    low: tuple[np.ndarray, np.ndarray] | None, edge_xz: np.ndarray, out: np.ndarray,
    allowed: Callable[[np.ndarray], np.ndarray], seed: str,
) -> Cards | None:  # fmt: skip
    """Undergrowth before the outer trees (`edge_xz`, `out`: the open side). Without points
    everywhere; with them only where they show leaves 0.4 to 3 m up."""
    if not len(edge_xz):
        return None
    side = np.stack([-out[:, 1], out[:, 0]], axis=1)
    u = [_u01(seed, len(edge_xz), k) for k in range(20, 24)]
    p = edge_xz + out * (0.8 + 1.4 * u[0])[:, None] + side * (3.0 * (u[1] - 0.5))[:, None]
    good = allowed(p)
    tall = 1.5 + 1.2 * u[2]
    if low is not None and len(low[0]):
        n = cKDTree(low[0]).query_ball_point(p, 2.5, return_length=True)
        good &= n >= 6
    p, side, tall, u3 = p[good], side[good], tall[good], u[3][good]
    if not len(p):
        return None
    turn = (u3 - 0.5) * 0.7
    c, s = np.cos(turn), np.sin(turn)
    way = np.stack([side[:, 0] * c - side[:, 1] * s, side[:, 0] * s + side[:, 1] * c], axis=1)
    return Cards(p, way * (1.7 + 0.8 * u3)[:, None], tall, np.full(len(p), "brush", object), u3,
                 lod_m=BRUSH_LOD_M, name="brush")  # fmt: skip


FOREST = (1, 2, 5, 6)
URBAN = 17  # from afar the gardens' trees over the roofs
HORIZON_M = (400.0, 1450.0)
HORIZON_STEP_M = 90.0


def horizon_cards(
    road_xz: np.ndarray, landcover: Callable[[np.ndarray], np.ndarray], ground: GroundFn, seed: str
) -> Cards | None:
    """Tree lines on the far terrain where the land cover (NRCan classes) says forest."""
    lo, hi = road_xz.min(axis=0) - HORIZON_M[1], road_xz.max(axis=0) + HORIZON_M[1]
    gx, gz = np.meshgrid(*(np.arange(a, b, HORIZON_STEP_M) for a, b in zip(lo, hi, strict=True)))
    p = np.stack([gx.ravel(), gz.ravel()], axis=1)
    p += (np.stack([_u01(seed, len(p), k) for k in (30, 31)], axis=1) - 0.5) * 40.0
    d, j = cKDTree(road_xz).query(p)
    m = (d > HORIZON_M[0]) & (d < HORIZON_M[1])
    p, d, j = p[m], d[m], j[m]
    if not len(p):
        return None
    cover = np.asarray(landcover(p))
    town = cover == URBAN
    wood = np.isin(cover, FOREST) | (town & (_u01(seed, len(p), 33) < 0.5))
    p, d, j, town = p[wood], d[wood], j[wood], town[wood]
    ok = np.isfinite(np.asarray(ground(p), float)) if len(p) else np.zeros(0, bool)
    p, d, j, town = p[ok], d[ok], j[ok], town[ok]
    if not len(p):
        return None
    to = (road_xz[j] - p) / d[:, None]
    u = _u01(seed, len(p), 32)
    half = np.stack([-to[:, 1], to[:, 0]], axis=1) * (0.62 * HORIZON_STEP_M)
    tall = np.where(town, 8.0 + 3.0 * u, 13.0 + 6.0 * u)
    return Cards(p, half, tall, np.full(len(p), "woods", object), u, lod_m=0.0,
                 name="horizon")  # fmt: skip


# --------------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------------

_QUAD = np.array([0, 1, 2, 0, 2, 3])


def _mesh(pos, nrm, uv, tan, idx) -> MeshData:
    return MeshData(np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv),
                    np.concatenate(tan), np.concatenate(idx))  # fmt: skip


def _panels(a: np.ndarray, b: np.ndarray, ya, yb, h: float, ua, ub, v: tuple[float, float],
            flip: bool) -> tuple:  # fmt: skip
    """Quads (n, 4 corners) from a to b, facing left of a -> b (right with `flip`)."""
    n = len(a)
    pos = np.empty((n, 4, 3))
    for k, (q, y) in enumerate(((a, ya), (b, yb), (b, yb + h), (a, ya + h))):
        pos[:, k, [0, 2]], pos[:, k, 1] = q, y
    d = b - a
    d = d / np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    nrm = np.zeros((n, 4, 3))
    # (a, b, up) is counter-clockwise seen from the side (d x up) points away from.
    side = np.stack([-d[:, 1], d[:, 0]], axis=1) * (-1.0 if flip else 1.0)
    nrm[:, :, [0, 2]] = side[:, None]
    nrm[:, :, 1] = 0.35
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    uv = np.empty((n, 4, 2))
    uv[:, 0, 0] = uv[:, 3, 0] = ua
    uv[:, 1, 0] = uv[:, 2, 0] = ub
    uv[:, :2, 1], uv[:, 2:, 1] = v[0], v[1]
    tan = np.zeros((n, 4, 3))
    tan[:, :, [0, 2]] = d[:, None]
    quad = _QUAD[::-1] if flip else _QUAD
    idx = (np.arange(n)[:, None] * 4 + quad[None]).ravel()
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2), tan.reshape(-1, 3), idx


class _Bag:
    """Geometry collected per cell."""

    def __init__(self) -> None:
        self.parts: dict[object, list[tuple]] = {}
        self.count: dict[object, int] = {}

    def add(self, key, part: tuple) -> None:
        pos, nrm, uv, tan, idx = part
        n = self.count.get(key, 0)
        self.parts.setdefault(key, []).append((pos, nrm, uv, tan, idx + n))
        self.count[key] = n + len(pos)

    def meshes(self) -> list[tuple[object, MeshData]]:
        return [(k, _mesh(*zip(*self.parts[k], strict=True))) for k in sorted(self.parts)]


def hedge_cards(fences: Sequence[Fence]) -> Cards | None:
    """Hedges: clumps of undergrowth overlapping along both sides of their lines."""
    xz, half, tall = [], [], []
    for f in fences:
        if f.kind != "hedge":
            continue
        line = shapely.LineString(f.xz)
        wide = 1.9 * f.height
        n = max(1, round(line.length / (0.42 * wide)))
        at = (np.arange(n) + 0.5) * line.length / n
        p = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
        q = shapely.get_coordinates(shapely.line_interpolate_point(line, at + 0.05))
        r = shapely.get_coordinates(shapely.line_interpolate_point(line, at - 0.05))
        d = (q - r) / np.maximum(np.hypot(*(q - r).T), 1e-9)[:, None]
        side = (
            np.stack([-d[:, 1], d[:, 0]], axis=1) * np.where(np.arange(n) % 2, 0.3, -0.3)[:, None]
        )
        xz.append(p + side)
        half.append(d * 0.5 * min(wide, line.length))
        tall.append(np.full(n, 1.08 * f.height))
    if not xz:
        return None
    p, h = np.concatenate(xz), np.concatenate(tall)
    return Cards(p, np.concatenate(half), h, np.full(len(p), "brush", object),
                 _u01("hedge", len(p), 1), lod_m=BRUSH_LOD_M, name="hedge")  # fmt: skip


def fence_meshes(
    fences: Sequence[Fence], ground: GroundFn, corridor: shapely.Geometry | None = None
) -> tuple[list[tuple[str, MeshData]], list[tuple[str, MeshData]]]:
    """(drawn meshes, hidden colliders `1WALL_fence_<nnn>` for what stands in `corridor`)."""
    seen, hidden = _Bag(), _Bag()
    if corridor is not None and not corridor.is_empty:
        shapely.prepare(corridor)
    for f in fences:
        if f.kind == "hedge":  # `hedge_cards`
            continue
        band = BANDS[f.kind]
        line = shapely.LineString(f.xz)
        q = shapely.get_coordinates(shapely.segmentize(line, STEP_M))
        y = np.asarray(ground(q), float)
        ok = np.isfinite(y[:-1]) & np.isfinite(y[1:])
        seg = np.hypot(*np.diff(q, axis=0).T)
        ok &= seg > 1e-3
        if not ok.any():
            continue
        s = np.concatenate([[0.0], np.cumsum(seg)])
        a, b, ya, yb = q[:-1][ok], q[1:][ok], y[:-1][ok] - 0.06, y[1:][ok] - 0.06
        scale = f.height / band.height_m if f.kind in ("iron", "link") else 1.0
        ua, ub = (s[:-1][ok] / (band.length_m * scale), s[1:][ok] / (band.length_m * scale))
        v = band_v(band.name)
        key = tuple(np.floor(f.xz.mean(axis=0) / FENCE_CELL_M).astype(int).tolist())
        h = f.height + 0.06
        off = np.zeros_like(a)
        if f.kind in ("brick", "concrete"):
            d = (b - a) / seg[ok][:, None]
            off = np.stack([-d[:, 1], d[:, 0]], axis=1) * 0.5 * WALL_THICK_M
        seen.add(key, _panels(a + off, b + off, ya, yb, h, ua, ub, v, False))
        seen.add(key, _panels(a - off, b - off, ya, yb, h, ua, ub, v, True))
        if f.kind in ("brick", "concrete"):  # the cap
            top = v[1] + 0.25 * 0.05 * (v[0] - v[1])
            pos = np.empty((len(a), 4, 3))
            for k, (c, yy) in enumerate(((a + off, ya), (b + off, yb), (b - off, yb),
                                         (a - off, ya))):  # fmt: skip
                pos[:, k, [0, 2]], pos[:, k, 1] = c, yy + h
            nrm = np.zeros_like(pos)
            nrm[..., 1] = 1.0
            tan = np.zeros_like(pos)
            tan[..., 0] = 1.0
            uv = np.stack([np.stack([ua, ub, ub, ua], axis=1), np.full((len(a), 4), top)], axis=2)
            tri = _QUAD
            e1, e2 = pos[0, 1] - pos[0, 0], pos[0, 2] - pos[0, 0]
            if np.cross(e1, e2)[1] < 0:
                tri = _QUAD[::-1]
            seen.add(key, (pos.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2),
                           tan.reshape(-1, 3),
                           (np.arange(len(a))[:, None] * 4 + tri[None]).ravel()))  # fmt: skip
        if corridor is not None and not corridor.is_empty and f.kind != "wire":
            mid = 0.5 * (a + b)
            inside = shapely.contains_xy(corridor, mid[:, 0], mid[:, 1])
            if inside.any():
                w = inside
                for flip in (False, True):
                    hidden.add(key, _panels(a[w], b[w], ya[w] - 0.4, yb[w] - 0.4, COLLIDER_H + 0.4,
                                            ua[w], ub[w], (0.5, 0.5), flip))  # fmt: skip
    return (
        [(f"fences_{n:03d}", m) for n, (_, m) in enumerate(seen.meshes())],
        [(f"1WALL_fence_{n:03d}", m) for n, (_, m) in enumerate(hidden.meshes())],
    )


def card_meshes(cards: Cards, ground: GroundFn, cell_m: float = CARD_CELL_M) -> list[MeshData]:
    """Two-sided cards that follow the ground at both ends, lit like the ground."""
    if not len(cards):
        return []
    a, b = cards.xz - cards.half, cards.xz + cards.half
    y = np.asarray(ground(np.concatenate([a, b])), float)
    ya, yb = y[: len(a)], y[len(a) :]
    ok = np.isfinite(ya) & np.isfinite(yb)
    ok &= np.abs(ya - yb) < 0.35 * 2 * np.hypot(*cards.half.T)
    a, b, ya, yb = a[ok], b[ok], ya[ok], yb[ok]
    h, u0, band = cards.height[ok], cards.u0[ok], cards.band[ok]
    n = len(a)
    if not n:
        return []
    height = np.array([BANDS[k].height_m for k in band])
    length = np.array([BANDS[k].length_m for k in band])
    v = np.array([band_v(k) for k in band])
    wide = 2.0 * np.hypot(*cards.half[ok].T)
    span = wide / (length * np.clip(h / height, 0.6, 1.6))
    cells = np.array([BANDS[k].cells for k in band])
    clump = cells > 0  # one whole clump per card, half of them mirrored
    pick = np.floor(u0 * 997.0) % np.maximum(cells, 1)
    mirror = np.floor(u0 * 9973.0) % 2 > 0
    one = 1.0 / np.maximum(cells, 1)
    u0 = np.where(clump, (pick + mirror) * one, u0)
    span = np.where(clump, np.where(mirror, -one, one), span)
    sink = 0.05 + 0.04 * h
    pos = np.empty((n, 4, 3))
    for k, (q, yy) in enumerate(((a, ya), (b, yb), (b, yb + h + sink), (a, ya + h + sink))):
        pos[:, k, [0, 2]], pos[:, k, 1] = q, yy - sink
    nrm = np.zeros((n, 4, 3))
    nrm[..., 1] = 1.0
    uv = np.empty((n, 4, 2))
    uv[:, 0, 0] = uv[:, 3, 0] = u0
    uv[:, 1, 0] = uv[:, 2, 0] = u0 + span
    uv[:, :2, 1], uv[:, 2:, 1] = v[:, :1], v[:, 1:]
    tan = np.zeros((n, 4, 3))
    tan[..., 0] = 1.0
    both = np.concatenate([_QUAD, _QUAD[::-1]])
    cell = np.floor(0.5 * (a + b) / cell_m).astype(np.int64)
    _, inv = np.unique(cell, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out = []
    for k in range(int(inv.max()) + 1):
        m = np.flatnonzero(inv == k)
        out.append(MeshData(pos[m].reshape(-1, 3), nrm[m].reshape(-1, 3), uv[m].reshape(-1, 2),
                            tan[m].reshape(-1, 3),
                            (np.arange(len(m))[:, None] * 4 + both[None]).ravel()))  # fmt: skip
    return out


def _material(name: str, texture: str, shader: str, ambient: float, diffuse: float) -> Material:
    return Material(
        name=name, shader=shader, blend_mode=BlendMode.OPAQUE, alpha_tested=True,
        depth_mode=DepthMode.NORMAL,
        properties=[
            MaterialProperty("ksAmbient", a=ambient), MaterialProperty("ksDiffuse", a=diffuse),
            MaterialProperty("ksSpecular", a=0.0), MaterialProperty("ksSpecularEXP", a=1.0),
            MaterialProperty("ksEmissive", c=(0.0, 0.0, 0.0)),
            MaterialProperty("ksAlphaRef", a=0.5),
        ],
        textures=[TextureMapping("txDiffuse", 0, texture)],
    )  # fmt: skip


def _put(scene, material: Material) -> int:
    scene.materials.append(material)
    return len(scene.materials) - 1


def add_roadside(scene, plan: RoadsidePlan, wall_hidden: int, add) -> dict[str, int]:
    """Put the plan in the scene: `add(mesh, name, material, key, **flags)`. Returns counts."""
    if plan.ground is None or not (plan.fences or plan.mats or any(map(len, plan.cards))):
        return {}
    scene.textures.setdefault(ATLAS_NAME, roadside_texture(ATLAS_NAME))
    fences = _put(scene, _material("dm_fences", ATLAS_NAME, "ksPerPixel", 0.4, 0.35))
    verge = _put(scene, _material("dm_verge", ATLAS_NAME, "ksTree", 0.4, 0.3))
    triangles = 0
    drawn, hidden = fence_meshes(plan.fences, plan.ground, plan.corridor)
    for name, mesh in drawn:
        add(mesh, name, fences, "roadside", lod_out=FENCE_LOD_M)
        triangles += len(mesh.triangles)
    for name, mesh in hidden:
        add(mesh, name, wall_hidden, "scenery_collision", is_renderable=False, cast_shadows=False)
    if plan.mats:
        scene.textures.setdefault(MAT_NAME, mat_texture(MAT_NAME))
        rough = _put(scene, _material("dm_rough", MAT_NAME, "ksPerPixel", 0.45, 0.6))
        for n, mesh in enumerate(plan.mats):
            add(mesh, f"rough_{n:03d}", rough, "roadside", cast_shadows=False, lod_out=MAT_LOD_M)
            triangles += len(mesh.triangles)
    hedges = hedge_cards(plan.fences)
    for cards in (*plan.cards, *([hedges] if hedges is not None else [])):
        cell = 1200.0 if cards.name == "horizon" else CARD_CELL_M
        for n, mesh in enumerate(card_meshes(cards, plan.ground, cell)):
            flags = {"lod_out": cards.lod_m} if cards.lod_m > 0 else {}
            add(mesh, f"{cards.name}_{n:03d}", verge, "roadside", cast_shadows=False, **flags)
            triangles += len(mesh.triangles)
    return {"triangles": triangles, "colliders": len(hidden)}
