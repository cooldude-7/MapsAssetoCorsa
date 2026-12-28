"""Street trees, wood edges and trunk colliders, on top of `vegetation.place_trees`.

`refine_trees` runs after the tree placement (build stage `_trees`):

1. **Measured street trees.** The crowns read from the lidar points beside the roads
   (`lidar_objects.Crowns`: position, height, width) replace the canopy-grid trees there. They
   may stand in the grass strip behind the curb, `TRUNK_CLEAR_M` off the pavement (the canopy
   grid's trees keep to the hidden walls); trunks inside the walls get a hidden collider.
   Trunks on a sidewalk, driveway, pole or sign step aside by at most `STEP_M`, else go.
   A tree inside a bigger one's crown goes (`_apart`).
2. **Boulevard trees by rule**, only where no classified survey saw the street: curbed house
   streets, one tree per lot between the driveways, `RULE_SHARE` of the lots, clear of corners,
   lamps, poles, hydrants and signs. An empty spot in the survey stays empty.
3. **Wood edges.** Trees at the open side of a wood get the full-crowned `edge` silhouette and
   low bushes in front of them: from the road one sees leaves, not bare trunks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.tree_textures import BUSH, CONIFER, DECIDUOUS, TREE_TILES
from driftmaps.geometry.clearance import DrivableSurface
from driftmaps.geometry.primitives import MeshData
from driftmaps.geometry.street_items import (
    BOX_GREEN,
    BOX_GREY,
    HYDRANT,
    LIGHT_STREET,
    POLE_UTILITY,
    SIGNAL_TRAFFIC,
    StreetItem,
)
from driftmaps.geometry.street_plan import Street
from driftmaps.geometry.vegetation import (
    BAND_NEAR,
    SOURCE_GAP,
    SOURCE_LIDAR,
    TreeSet,
    _choose_tiles,
    _pos_keys,
    _seed_int,
    _u01,
)

__all__ = ["STREET_TREE_CLEAR_M", "refine_trees", "trunk_colliders"]

TRUNK_CLEAR_M = 1.0  # trunks off the drivable surface (boulevard trees stand 1-2 m from the curb)
STREET_TREE_CLEAR_M = TRUNK_CLEAR_M
STEP_M = 1.8
WALK_CLEAR_M = 0.35
POST_CLEAR_M = 1.3  # from poles, lamps, signs and hydrants
OVERHANG_LOW_M = 0.4  # a crown under 7 m reaches this far over the road at most, ...
OVERHANG_HIGH_M = 2.2  # ... a taller one this far
# Lidar points a measured crown needs, from a check against the aerial photo: fewer are signs,
# vans and scraps of the tree next to it. In medians and beside signals few points are signals.
LEAST_POINTS = (5, 8)  # up to `SAPLING_M` tall, taller
SAPLING_M = 4.5
# Drawn / measured radius by height: a small crown's outermost points are lone twigs.
CROWN_SCALE = ((5.0, 0.82), (12.0, 1.0))
MEDIAN_POINTS = 35
# What grows on a traffic island is young: taller things there are lamps and signal arms.
MEDIAN_TREE_M, MEDIAN_RADIUS_M = 9.0, 1.5
LOW_LEAVES = (14, 30)  # points 0.5-3 m up within 3 m of a wood's edge: some bushes, a thicket
SIGNAL_NEAR_M = 4.0
RULE_SHARE = 0.6
LOT_M = 12.0
EDGE_REACH_M = 70.0  # wood edges this close to a road are dressed
_S = 40  # hash salts
_TILE = {t.name: i for i, t in enumerate(TREE_TILES)}


def _aside(
    p: np.ndarray, ok: Callable[[np.ndarray], np.ndarray], most: float = STEP_M
) -> np.ndarray:
    """Every point of `p` where `ok`, else the nearest spot that is, within `most` m, else NaN."""
    out = p.copy()
    bad = ~ok(p)
    todo = np.flatnonzero(bad)
    a = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    for r in np.arange(0.45, most + 0.01, 0.45):
        if not len(todo):
            break
        q = p[todo][:, None, :] + r * ring[None]
        good = ok(q.reshape(-1, 2)).reshape(len(todo), -1)
        hit = good.any(1)
        out[todo[hit]] = q[hit, good[hit].argmax(1)]
        todo = todo[~hit]
    out[todo] = np.nan
    return out


def _street_kinds(
    height: np.ndarray, radius: np.ndarray, base: np.ndarray, u: np.ndarray, lawn: np.ndarray
) -> np.ndarray:
    """Kinds of measured street and yard trees: boulevard trees are broadleaf; spruces and
    cedars stand on lawns, narrow and leafy to the ground."""
    kind = np.full(len(height), DECIDUOUS, np.int16)
    ratio = 2.0 * radius / np.maximum(height, 0.1)
    low = base < np.maximum(1.8, 0.32 * height)
    kind[lawn & low & (ratio < 0.75) & (height > 2.8) & (u < 0.45)] = CONIFER
    kind[(height < 3.2) & low & (ratio > 0.8) & lawn] = BUSH
    return kind


def _rows(
    xz, height, radius, kind, source, distance, seed: int, reach=None
) -> TreeSet:
    """A near-band TreeSet from columns, its random columns hashed from the positions."""
    qx, qz = _pos_keys(xz)
    n = len(xz)
    tile = _choose_tiles(kind, radius, height, _u01(qx, qz, seed, _S))
    return TreeSet(
        xz=np.asarray(xz, float), height=np.asarray(height, float),
        radius=np.asarray(radius, float), kind=np.asarray(kind, np.int16), tile=tile,
        distance=np.asarray(distance, float), band=np.full(n, BAND_NEAR, np.int16),
        source=np.full(n, source, np.int16),
        angle=_u01(qx, qz, seed, _S + 1) * (0.5 * math.pi),
        flip=_u01(qx, qz, seed, _S + 2) < 0.5, shade=_u01(qx, qz, seed, _S + 3),
        reach=np.full(n, np.inf) if reach is None else np.asarray(reach, float),
    )  # fmt: skip


def _join(a: TreeSet, b: TreeSet) -> TreeSet:
    cols = {c: np.concatenate([getattr(a, c), getattr(b, c)]) for c in TreeSet._COLUMNS}
    return TreeSet(**cols, attributions=list(a.attributions))


SIGN_VIEW_M = 14.0  # no tree this far in front of a sign ...
SIGN_VIEW_HALF_M = 0.8  # ... and this far beside the line

# Two trunks stand at least this share of both crowns' radii apart, and a trunk this deep inside
# a bigger crown (a share of its radius) goes: one tree would grow through the other.
CROWNS_APART = 0.45
CROWN_INSIDE = 0.85


def _apart(trees: TreeSet, street: np.ndarray) -> np.ndarray:
    """Which trees to keep where crowns overlap too much: the smaller of a pair goes. Only pairs
    with a street or yard tree (`street`); a wood's trees do grow into each other. Bushes under
    a tree stay."""
    keep = np.ones(len(trees), bool)
    idx = np.flatnonzero((trees.band == BAND_NEAR) & (trees.kind != BUSH))
    if len(idx) < 2 or not street.any():
        return keep
    r = trees.radius[idx]
    pairs = cKDTree(trees.xz[idx]).query_pairs(float(r.max()) * max(1.0, 2.0 * CROWNS_APART),
                                               output_type="ndarray")  # fmt: skip
    a, b = idx[pairs[:, 0]], idx[pairs[:, 1]]
    size = trees.radius * trees.height
    swap = (size[b] > size[a]) | ((size[b] == size[a]) & (b < a))
    a, b = np.where(swap, b, a), np.where(swap, a, b)  # a: the bigger
    d = np.hypot(*(trees.xz[a] - trees.xz[b]).T)
    ra, rb = trees.radius[a], trees.radius[b]
    bad = (street[a] | street[b]) & (
        (d < CROWN_INSIDE * ra) | (d < CROWNS_APART * (ra + rb))
    )
    a, b = a[bad], b[bad]
    for k in np.lexsort((b, a, -size[a])):  # the biggest first: what it drops drops nothing
        if keep[a[k]]:
            keep[b[k]] = False
    return keep


def _by_rule(
    streets: Sequence[Street], surface: DrivableSurface, ok, covered, junctions, driveways, seed
) -> np.ndarray:
    """Boulevard tree spots on curbed local streets no survey saw (module docs, 2)."""
    out: list[np.ndarray] = []
    for k, st in enumerate(streets):
        seg = np.hypot(*np.diff(st.xz, axis=0).T)
        s = np.r_[0.0, np.cumsum(seg)]
        local = np.isin(st.highway, ("residential", "living_street"))
        if s[-1] < 40.0 or not (local & st.lit).any():
            continue
        tan = np.gradient(st.xz, axis=0)
        tan /= np.maximum(np.hypot(*tan.T), 1e-9)[:, None]
        left = np.stack([tan[:, 1], -tan[:, 0]], 1)
        for side in (-1.0, 1.0):
            x = np.arange(10.0, s[-1] - 10.0, LOT_M)
            u = _u01(np.arange(len(x)), k, int(side) + 2, seed, _S + 5)
            v = _u01(np.arange(len(x)), k, int(side) + 2, seed, _S + 6)
            x = (x + 5.0 * (v - 0.5))[u < RULE_SHARE]
            i = np.clip(np.searchsorted(s, x), 0, len(s) - 1)
            i = i[local[i] & st.lit[i]]
            if len(i):
                out.append(st.xz[i] + side * left[i] * (st.edge[i][:, None] + 1.6))
    if not out:
        return np.zeros((0, 2))
    p = np.concatenate(out)
    p = p[~covered(p)]
    if len(p) and junctions is not None and len(junctions):  # sight lines at corners
        p = p[cKDTree(junctions).query(p)[0] > 16.0]
    if len(p) and driveways is not None:
        p = p[~shapely.dwithin(driveways, shapely.points(p), 1.6)]
    p = p[ok(p)] if len(p) else p
    p = p[surface.distance(p) < 6.0] if len(p) else p
    keep: list[int] = []
    for i in range(len(p)):
        if all(math.dist(p[i], p[j]) > 7.0 for j in keep[-40:]):
            keep.append(i)
    return p[keep]


def wood_edge(trees: TreeSet, road_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The trees on the woods' open sides towards a road: (indices, unit vectors out)."""
    none = np.zeros(0, np.int64), np.zeros((0, 2))
    near = np.flatnonzero((trees.band == BAND_NEAR) & (trees.height > 4.0))
    if len(near) < 6 or not len(road_pts):
        return none
    xz = trees.xz[near]
    pairs = cKDTree(xz).query_pairs(11.0, output_type="ndarray")
    n = np.bincount(pairs.ravel(), minlength=len(near)).astype(float)
    pull = np.zeros((len(near), 2))
    v = xz[pairs[:, 1]] - xz[pairs[:, 0]]
    np.add.at(pull, pairs[:, 0], v)
    np.add.at(pull, pairs[:, 1], -v)
    pull /= np.maximum(n, 1.0)[:, None]
    size = np.hypot(*pull.T)
    d, j = cKDTree(road_pts).query(xz)
    road = road_pts[j] - xz
    faces = -(pull * road).sum(1) > 0.2 * size * d  # the open side looks towards the road
    edge = (n >= 6) & (size > 2.6) & (d < EDGE_REACH_M) & faces
    idx = near[edge]
    return idx, -pull[edge] / np.maximum(size[edge], 1e-9)[:, None]


def _dress_edges(
    trees: TreeSet, surface: DrivableSurface, clear_m: float, exclude, seed: int, low=None
) -> tuple[TreeSet, int, int]:
    """Edge silhouettes and bushes along the woods' open sides (module docs, 3). `low`: how
    many lidar points show leaves near the ground there; few: bare trunks to the road."""
    idx, out = wood_edge(trees, surface.road_pts)
    if not len(idx):
        return trees, 0, 0
    qx, qz = _pos_keys(trees.xz[idx])
    leafy = (trees.kind[idx] == DECIDUOUS) & (_u01(qx, qz, seed, _S + 7) < 0.8)
    n_low = np.full(len(idx), 10**6) if low is None else np.asarray(low(trees.xz[idx] + out))
    leafy &= n_low >= LOW_LEAVES[1]
    tile = trees.tile.copy()
    tile[idx[leafy]] = _TILE["edge"]
    trees = TreeSet(**{c: getattr(trees, c) for c in TreeSet._COLUMNS if c != "tile"}, tile=tile,
                    attributions=list(trees.attributions))  # fmt: skip
    side = np.stack([-out[:, 1], out[:, 0]], 1)
    spots, tall = [], []
    for k, (ahead, along) in enumerate(((2.4, -1.4), (3.0, 1.6))):
        pick = (_u01(qx, qz, seed, _S + 8 + k) < (0.75, 0.45)[k]) & (n_low >= LOW_LEAVES[0])
        jit = _u01(qx, qz, seed, _S + 10 + k)
        spots.append((trees.xz[idx] + out * (ahead + jit)[:, None] + side * along)[pick])
        tall.append((1.4 + 1.8 * jit)[pick])
    p, h = np.concatenate(spots), np.concatenate(tall)
    dist = surface.distance(p)
    keep = dist >= clear_m + 0.6
    if exclude is not None and not exclude.is_empty:
        keep &= ~shapely.contains_xy(exclude, p[:, 0], p[:, 1])
    p, h, dist = p[keep], h[keep], dist[keep]
    if len(p) > 1:  # not on top of each other
        pr = cKDTree(p).query_pairs(1.5, output_type="ndarray")
        drop = np.zeros(len(p), bool)
        drop[pr[:, 1]] = True
        p, h, dist = p[~drop], h[~drop], dist[~drop]
    if not len(p):
        return trees, int(leafy.sum()), 0
    bush = _rows(p, h, np.clip(0.75 * h, 0.9, 2.2), np.full(len(p), BUSH, np.int16), SOURCE_GAP,
                 dist, seed, reach=dist - clear_m + 0.5)  # fmt: skip
    return _join(trees, bush), int(leafy.sum()), len(p)


def sign_views(items: Sequence[StreetItem]) -> shapely.Geometry:
    """The lines from every sign to the drivers it speaks to."""
    return shapely.union_all([
        shapely.LineString([(x, z), (x + f[0] * SIGN_VIEW_M, z + f[1] * SIGN_VIEW_M)])
        for x, z, f in ((it.position[0], it.position[2], it.facing) for it in items
                        if it.kind.startswith("sign:"))
    ])  # fmt: skip


def refine_trees(
    trees: TreeSet, streets: Sequence[Street], surface: DrivableSurface,
    items: Sequence[StreetItem], *,
    crowns=None,
    covered: Callable[[np.ndarray], np.ndarray] | None = None,
    buildings: shapely.Geometry | None = None,
    walks: shapely.Geometry | None = None,
    driveways: shapely.Geometry | None = None,
    junctions: np.ndarray | None = None,
    medians: Sequence[shapely.Geometry] = (),
    exclude: shapely.Geometry | None = None,
    clear_m: float = 4.5,
    seed: int | str = 0,
    low_leaves: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[TreeSet, dict[str, int]]:  # fmt: skip
    """The trees with street trees and dressed wood edges (module docs), and counts.
    `buildings` are plain footprints; `exclude` and `clear_m` what `place_trees` kept to."""
    seed_i = _seed_int(seed)
    stats: dict[str, int] = {}

    def ready(g):
        if g is None or g.is_empty:
            return None
        shapely.prepare(g)
        return g

    buildings, walks, driveways = ready(buildings), ready(walks), ready(driveways)
    views = ready(sign_views(items))
    posts = np.array([(it.position[0], it.position[2]) for it in items
                      if it.kind in (POLE_UTILITY, LIGHT_STREET, SIGNAL_TRAFFIC, HYDRANT,
                                 BOX_GREEN, BOX_GREY)
                      or it.kind.startswith("sign:")]).reshape(-1, 2)  # fmt: skip
    post_tree = cKDTree(posts) if len(posts) else None

    def ok(p: np.ndarray) -> np.ndarray:
        good = surface.distance(p) >= TRUNK_CLEAR_M
        pt = shapely.points(p)
        for g, off in ((buildings, 0.7), (walks, WALK_CLEAR_M), (driveways, 0.5),
                       (views, SIGN_VIEW_HALF_M)):  # fmt: skip
            if g is not None:
                good &= ~shapely.dwithin(g, pt, off)
        if post_tree is not None:
            good &= post_tree.query(p)[0] >= POST_CLEAR_M
        return good

    fresh: list[TreeSet] = []
    if crowns is not None and len(crowns):
        p0 = np.asarray(crowns.xz, float)
        n_pts = np.asarray(crowns.points)
        least = np.where(crowns.height > SAPLING_M, LEAST_POINTS[1], LEAST_POINTS[0])
        strip = [g for g in (*medians, *surface.islands) if not g.is_empty]
        on_strip = np.zeros(len(p0), bool)
        if strip:
            zone = shapely.union_all(strip).buffer(1.0)
            on_strip = shapely.contains_xy(zone, p0[:, 0], p0[:, 1])
            least[on_strip] = MEDIAN_POINTS
            least[on_strip & (crowns.height > MEDIAN_TREE_M)] = np.iinfo(least.dtype).max
        sig = np.array([(it.position[0], it.position[2]) for it in items
                        if it.kind == SIGNAL_TRAFFIC]).reshape(-1, 2)  # fmt: skip
        if len(sig):
            least[cKDTree(sig).query(p0)[0] < SIGNAL_NEAR_M] = MEDIAN_POINTS
        take = np.flatnonzero(n_pts >= least)
        stats["too_few_points"] = len(p0) - len(take)
        p = _aside(p0[take], ok)
        good = np.isfinite(p[:, 0])
        take, p = take[good], p[good]
        h = crowns.height[take]
        r = np.clip(crowns.radius[take] * np.interp(h, *zip(*CROWN_SCALE, strict=True)), 0.6, 6.5)
        r = np.where(on_strip[take], np.minimum(r, MEDIAN_RADIUS_M), r)
        dist = surface.distance(p)
        qx, qz = _pos_keys(p)
        kind = _street_kinds(h, r, crowns.base[take], _u01(qx, qz, seed_i, _S + 4), dist > 4.0)
        reach = np.where(kind == DECIDUOUS,
                         dist + np.where(h < 7.0, OVERHANG_LOW_M, OVERHANG_HIGH_M),
                         np.maximum(dist - 0.2, 0.4))  # fmt: skip
        fresh.append(_rows(p, h, r, kind, SOURCE_LIDAR, dist, seed_i, reach))
        # The canopy grid's trees in the same crowns go.
        if len(trees):
            t = cKDTree(p0)
            dd, j = t.query(trees.xz, k=min(3, len(p0)), distance_upper_bound=8.0)
            dd, j = dd.reshape(len(trees), -1), j.reshape(len(trees), -1)
            rr = np.append(np.maximum(crowns.radius, 1.0), 0.0) + 1.2
            same = (dd <= rr[j]).any(1) & (trees.band == BAND_NEAR)
            stats["replaced"] = int(same.sum())
            trees = trees.subset(~same)
        stats["measured"] = len(p)
        stats["in_the_way"] = int((~good).sum())
    if streets:
        seen = covered if covered is not None else (lambda q: np.zeros(len(q), bool))
        p = _by_rule(streets, surface, ok, seen, junctions, driveways, seed_i)
        if len(p) and len(trees):
            p = p[cKDTree(trees.xz).query(p)[0] > 5.0]
        if len(p):
            qx, qz = _pos_keys(p)
            u = _u01(qx, qz, seed_i, _S + 12)
            h = 4.0 + 3.5 * u
            dist = surface.distance(p)
            fresh.append(_rows(p, h, 0.27 * h, np.full(len(p), DECIDUOUS, np.int16), SOURCE_GAP,
                               dist, seed_i, dist + OVERHANG_LOW_M))  # fmt: skip
        stats["by_rule"] = len(p)
    trees, stats["edge_trees"], stats["edge_bushes"] = _dress_edges(
        trees, surface, clear_m, exclude, seed_i, low_leaves)  # fmt: skip
    n = len(trees)
    for f in fresh:
        trees = _join(trees, f)
    keep = _apart(trees, np.arange(len(trees)) >= n)
    stats["inside_another"] = int((~keep).sum())
    trees = trees.subset(keep)
    if len(trees):
        order = np.lexsort((trees.xz[:, 1], trees.xz[:, 0], trees.band))
        trees = trees.subset(order)
    return trees, stats


def trunk_colliders(
    trees: TreeSet, surface: DrivableSurface, ground, *, within_m: float = 4.5,
    cell_m: float = 250.0,
) -> list[tuple[str, MeshData]]:  # fmt: skip
    """Hidden five-sided trunk colliders (`1WALL_trunks_<nnn>`) for the trees that stand inside
    the hidden walls, `within_m` of the drivable surface."""
    sel = np.flatnonzero((trees.band == BAND_NEAR) & (trees.kind != BUSH) & (trees.height > 3.0)
                         & (trees.distance < within_m + 0.5))  # fmt: skip
    if len(sel):
        sel = sel[surface.distance(trees.xz[sel]) < within_m]
    if not len(sel):
        return []
    base = np.asarray(ground(trees.xz[sel]), float)
    sel, base = sel[np.isfinite(base)], base[np.isfinite(base)]
    a = 2.0 * np.pi * np.arange(5) / 5
    ring = np.stack([np.cos(a), np.sin(a)], 1)
    tri = np.array([t for k in range(5) for t in (
        (k, k + 5, (k + 1) % 5 + 5), (k, (k + 1) % 5 + 5, (k + 1) % 5))]).ravel()  # fmt: skip
    cell = np.floor(trees.xz[sel] / cell_m).astype(int)
    out = []
    for n, key in enumerate(sorted({tuple(c) for c in cell.tolist()})):
        m = np.flatnonzero((cell == key).all(1))
        xz, y = trees.xz[sel[m]], base[m]
        r = np.clip(0.012 * trees.height[sel[m]], 0.08, 0.3)[:, None, None]
        side = xz[:, None, :] + r * ring[None]
        pos = np.empty((len(m), 10, 3))
        pos[:, :5, [0, 2]] = pos[:, 5:, [0, 2]] = side
        pos[:, :5, 1], pos[:, 5:, 1] = y[:, None] - 0.6, y[:, None] + 2.2
        nrm = np.zeros_like(pos)
        nrm[:, :5, [0, 2]] = nrm[:, 5:, [0, 2]] = ring
        tan = np.zeros_like(pos)
        tan[..., 1] = 1.0
        idx = (np.arange(len(m))[:, None] * 10 + tri[None]).ravel()
        out.append((f"1WALL_trunks_{n:03d}", MeshData(
            pos.reshape(-1, 3), nrm.reshape(-1, 3), np.full((len(m) * 10, 2), 0.5),
            tan.reshape(-1, 3), idx)))  # fmt: skip
    return out
