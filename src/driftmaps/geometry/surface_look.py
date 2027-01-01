"""What the ground surfaces look like: asphalt ages, sealed cracks and patches, shoulders with a
grass edge, curbs in section, and curbside grass that matches the lawn behind it.

Nothing here moves a surface. Meshes made elsewhere (`geometry.road`, `geometry.network`) get
other UVs and materials, and road triangles are cut along the lines where the asphalt changes
(`cut_mesh`: the new vertices lie on the old triangles, so the physics surface is the same).

**Asphalt age** (`street_ages`): "new", "worn" or "old" for a whole street. The aerial photo
decides where it shows the road clearly: fresh asphalt is dark and pales as the binder wears off
the stones, so a street clearly darker or lighter than its neighbours of the same photo is newer
or older. Elsewhere the road class decides (arterials are resurfaced more often). Where two
streets meet, the bigger road's asphalt runs through, as crews pave it.

**Wear** (`wear`): colour only, no bumps. Sealed cracks (4 cm lines a little darker than the
road) and a few utility patches (a rectangle of another age), on older streets only, placed from
a hash of the street, never of the track's name.

**Edges** (`EdgeUV`): textures painted in section (curb and gutter, shoulder, sidewalk joints)
need u = distance from an edge and v = distance along it, which the network's polygon meshes do
not have.

**Curbside grass** (`LawnDrape`): boulevards and grass islands wear the aerial photo tile of the
ground behind them, so both sides of the sidewalk are the same lawn. `lawn_fill` first paints the
photo there with the grass around it: the photo's own curb or sidewalk is often a metre off.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.surface_textures import TILE_M
from driftmaps.geometry.clip import clip_box
from driftmaps.geometry.primitives import MeshData

__all__ = [
    "AGES",
    "EdgeUV",
    "LawnDrape",
    "Street",
    "SurfaceLook",
    "cut_mesh",
    "lawn_fill",
    "street_ages",
    "wear",
]

AGES = ("new", "worn", "old")
MATERIALS = {"new": ("road_new", "asphalt_new"), "worn": ("road", "asphalt"),
             "old": ("road_old", "asphalt_old"), "tar": ("road_tar", "road_tar")}  # fmt: skip
SEAM_M = 0.7  # a street's asphalt reaches this far past its modelled edge (gutters, corners)


# --------------------------------------------------------------------------------------------
# Cutting a mesh along a polygon
# --------------------------------------------------------------------------------------------


SLIVER_M = 0.0015
_HOLE_M = 0.00015  # a sliver at least this wide leaves a hole one can see
_UNDER_M = 0.002  # the whole triangle this far below closes it (`cut_mesh`)


def _take(mesh: MeshData, tri: np.ndarray) -> MeshData | None:
    if not len(tri):
        return None
    used, inv = np.unique(tri.reshape(-1), return_inverse=True)
    return MeshData(mesh.positions[used], mesh.normals[used], mesh.uvs[used],
                    mesh.tangents[used], inv.reshape(-1))  # fmt: skip


def _join(a: MeshData | None, b: MeshData | None) -> MeshData | None:
    from driftmaps.geometry.primitives import merge

    parts = [m for m in (a, b) if m is not None and len(m.indices)]
    return merge(parts) if parts else None


def _pieces(
    mesh: MeshData, tri: np.ndarray, polys: np.ndarray, owner: np.ndarray, lost: set[int]
) -> MeshData | None:
    """Triangles of the polygons `polys` (XZ), each a part of triangle `tri[owner]`, with every
    attribute interpolated in it. Triangles too thin to keep are left out; the owners of the
    visible ones are added to `lost`."""
    keep = ~shapely.is_empty(polys)
    polys, owner = polys[keep], owner[keep]
    parts, idx = shapely.get_parts(polys, return_index=True)
    ok = (shapely.get_type_id(parts) == 3) & (shapely.area(parts) > 1e-6)
    parts, owner = parts[ok], owner[idx[ok]]
    if not len(parts):
        return None
    tris, idx = shapely.get_parts(shapely.constrained_delaunay_triangles(parts),
                                  return_index=True)  # fmt: skip
    ok = (shapely.get_type_id(tris) == 3) & (shapely.area(tris) > 1e-8)
    tris, owner = tris[ok], owner[idx[ok]]
    if not len(tris):
        return None
    xz = shapely.get_coordinates(shapely.get_exterior_ring(tris)).reshape(-1, 4, 2)[:, :3]
    # Slivers narrower than the KN5's 32-bit coordinates can hold would fold over: leave them out.
    longest = np.linalg.norm(np.roll(xz, -1, axis=1) - xz, axis=2).max(axis=1)
    width = 2.0 * shapely.area(tris) / longest
    ok = width > SLIVER_M
    lost.update(owner[~ok & (width > _HOLE_M)].tolist())
    xz, owner = xz[ok], owner[ok]
    if not len(xz):
        return None
    src = tri[owner]  # (T, 3)
    p = mesh.positions[src][:, :, [0, 2]]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    d = xz - p[:, None, 0]
    b1 = (d[..., 0] * e2[:, None, 1] - d[..., 1] * e2[:, None, 0]) / det[:, None]
    b2 = (e1[:, None, 0] * d[..., 1] - e1[:, None, 1] * d[..., 0]) / det[:, None]
    w = np.stack([1.0 - b1 - b2, b1, b2], axis=-1)  # (T, 3, 3): new corner, old corner
    f1, f2 = xz[:, 1] - xz[:, 0], xz[:, 2] - xz[:, 0]
    flip = (f1[:, 0] * f2[:, 1] - f1[:, 1] * f2[:, 0]) * det < 0
    w[flip] = w[flip][:, [0, 2, 1]]
    out = [np.einsum("tij,tjk->tik", w, a[src]).reshape(-1, a.shape[1])
           for a in (mesh.positions, mesh.normals, mesh.uvs, mesh.tangents)]  # fmt: skip
    key = np.round(np.concatenate([out[0], out[2]], axis=1), 6)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return MeshData(*(a[first] for a in out), inv.reshape(-1))


def cut_mesh(
    mesh: MeshData | None, region: shapely.Geometry | None, cell_m: float = 25.0
) -> tuple[MeshData | None, MeshData | None]:
    """(the part of an up-facing mesh inside `region` (XZ), the rest). Triangles across the
    border are cut along it; the surface itself does not change. Where a cut leaves a sliver too
    thin to keep, the uncut triangle goes 2 mm below, so that no hairline shows the sky."""
    if mesh is None or region is None or region.is_empty:
        return None, mesh
    tri = mesh.triangles
    p = mesh.positions[tri][:, :, [0, 2]]
    lo, hi = p.reshape(-1, 2).min(0), p.reshape(-1, 2).max(0)
    region = clip_box(region, *(lo - 1.0), *(hi + 1.0))
    if region.is_empty:
        return None, mesh
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    flat = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-8
    polys = np.full(len(tri), None, object)
    ring = np.concatenate([p, p[:, :1]], axis=1)
    polys[flat] = shapely.polygons(ring[flat])
    shapely.prepare(region)
    hit = np.zeros(len(tri), bool)
    hit[flat] = shapely.intersects(region, polys[flat])
    inside = np.zeros(len(tri), bool)
    inside[hit] = shapely.covers(region, polys[hit])
    cross = np.flatnonzero(hit & ~inside)
    in_parts, out_parts, whole_out = [], [], ~hit
    lost: set[int] = set()
    cen = p[cross].mean(axis=1)
    cell = np.floor(cen / cell_m).astype(np.int64)
    column, strip = None, region  # (a town's outline is cut into columns first)
    for c in np.unique(cell, axis=0):
        own = cross[np.all(cell == c, axis=1)]
        a, b = p[own].reshape(-1, 2).min(0) - 0.5, p[own].reshape(-1, 2).max(0) + 0.5
        if c[0] != column:
            column, whole = c[0], p[cross[cell[:, 0] == c[0]]].reshape(-1, 2)
            strip = clip_box(region, *(whole.min(0) - 1.0), *(whole.max(0) + 1.0))
        near = clip_box(strip, *a, *b)
        if near.is_empty:
            whole_out[own] = True
            continue
        in_parts.append(_pieces(mesh, tri, shapely.intersection(polys[own], near), own, lost))
        out_parts.append(_pieces(mesh, tri, shapely.difference(polys[own], near), own, lost))
    if lost:
        under = _take(mesh, tri[sorted(lost)])
        under = replace(under, positions=under.positions - [0.0, _UNDER_M, 0.0])
        (out_parts if out_parts and any(m is not None for m in out_parts) else in_parts).append(
            under)  # fmt: skip
    from driftmaps.geometry.primitives import merge

    def total(first: MeshData | None, rest: list) -> MeshData | None:
        got = [m for m in (first, *rest) if m is not None and len(m.indices)]
        return merge(got) if got else None

    return total(_take(mesh, tri[inside]), in_parts), total(_take(mesh, tri[whole_out]), out_parts)


# --------------------------------------------------------------------------------------------
# Streets and their asphalt
# --------------------------------------------------------------------------------------------

_RANK = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
         "living_street", "service", "track")  # fmt: skip
_MAJOR = 4  # tertiary and up


def _rank(highway: str) -> int:
    base = highway.removesuffix("_link")
    return _RANK.index(base) if base in _RANK else len(_RANK)


@dataclass
class Street:
    """A stretch of road: centreline (N, 2) XZ, half width (N,), OSM class, `key` (its name, or
    its OSM way when it has none), `urban` (curbed)."""

    key: str
    xz: np.ndarray
    half: np.ndarray
    highway: str = "residential"
    paved: bool = True
    urban: bool = True

    @property
    def rank(self) -> int:
        return _rank(self.highway)

    def polygon(self, extra: float = SEAM_M) -> shapely.Geometry:
        line = shapely.LineString(self.xz)
        w = float(np.max(self.half)) + extra
        if np.ptp(self.half) < 0.3:
            return line.buffer(w, cap_style="flat", join_style="mitre", mitre_limit=2.0)
        t = np.gradient(self.xz, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        n = np.stack([-t[:, 1], t[:, 0]], axis=1) * (self.half[:, None] + extra)
        a, b = self.xz + n, self.xz - n
        quads = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))
        return shapely.union_all(shapely.make_valid(quads))


def street_ages(
    streets: Sequence[Street], sample: Callable[[np.ndarray], np.ndarray] | None = None
) -> dict[str, str]:
    """Street key -> "new" / "worn" / "old" (module notes). `sample(xz) -> (N, 4)` R, G, B, NIR
    of the aerial photo (0-255, NaN where none)."""
    tone: dict[str, float] = {}
    if sample is not None:
        pts, owner = [], []
        keys = sorted({s.key for s in streets if s.paved})
        index = {k: i for i, k in enumerate(keys)}
        for s in streets:
            length = float(np.linalg.norm(np.diff(s.xz, axis=0), axis=1).sum())
            if not s.paved or length < 20.0:
                continue
            line = shapely.LineString(s.xz)
            at = np.arange(4.0, length - 4.0, 4.0)
            q = shapely.get_coordinates(shapely.line_interpolate_point(line, at))
            r = shapely.get_coordinates(shapely.line_interpolate_point(line, at + 0.5))
            n = (r - q)[:, ::-1] * np.array([-1.0, 1.0]) * 2.0
            off = min(1.8, 0.5 * float(np.median(s.half)))
            pts += [q + n * off, q - n * off]
            owner += [np.full(2 * len(q), index[s.key])]
        if pts:
            px = np.asarray(sample(np.concatenate(pts)), float)
            who = np.concatenate(owner)
            f = px / 255.0
            lum = f[:, :3] @ np.array([0.30, 0.59, 0.11])
            ndvi = (f[:, 3] - f[:, 0]) / (f[:, 3] + f[:, 0] + 1e-3)
            sat = np.ptp(f[:, :3], axis=1) / (f[:, :3].max(axis=1) + 1e-3)
            road = np.isfinite(lum) & (ndvi < 0.12) & (sat < 0.25) & (lum > 0.12) & (lum < 0.85)
            for k, i in index.items():
                sel = who == i
                if sel.sum() >= 24 and (road & sel).sum() >= 0.5 * sel.sum():
                    tone[k] = float(np.median(lum[road & sel]))
    out: dict[str, str] = {}
    mid = float(np.median(list(tone.values()))) if len(tone) >= 4 else math.nan
    best: dict[str, int] = {}
    for s in streets:
        best[s.key] = min(best.get(s.key, 99), s.rank)
    for k, rank in best.items():
        prior = "worn" if rank <= _MAJOR else "old"
        if k in tone and math.isfinite(mid):
            r = tone[k] / mid
            out[k] = "new" if r < NEW_BELOW else "old" if r > OLD_ABOVE else "worn"
        else:
            out[k] = prior
    return out


# A street this much darker / lighter than the middle street of the same photo (docs/COLOURS.md).
NEW_BELOW, OLD_ABOVE = 0.92, 1.03


def _u(*key: object) -> float:
    from driftmaps.geometry.buildings import _u01

    return _u01("surface", *key)


def wear(
    streets: Sequence[Street], ages: dict[str, str], junctions: np.ndarray
) -> tuple[shapely.Geometry, dict[str, shapely.Geometry]]:
    """(sealed cracks, patches by the age they show) on worn and old streets, 12 m or more from
    junctions. Older streets get more; "new" ones none."""
    cracks: list[shapely.Geometry] = []
    patches: dict[str, list[shapely.Geometry]] = {a: [] for a in AGES}
    tree = cKDTree(junctions) if len(junctions) else None
    for n, s in enumerate(streets):
        age = ages.get(s.key, "worn")
        length = float(np.linalg.norm(np.diff(s.xz, axis=0), axis=1).sum())
        if age == "new" or not s.paved or length < 30.0 or s.rank > 7:
            continue
        line = shapely.LineString(s.xz)
        # Slots along the street, each filled or left empty by its own draw.
        step = 22.0 if age == "old" else 45.0
        for j in range(int(length // step)):
            key = (s.key, n, j)
            at = (j + 0.15 + 0.7 * _u(*key, "at")) * step
            p, q = (shapely.get_coordinates(line.interpolate(v))[0] for v in (at, at + 0.5))
            if tree is not None and tree.query(p)[0] < 14.0 + float(np.max(s.half)):
                continue
            t = (q - p) / max(float(np.linalg.norm(q - p)), 1e-9)
            across = np.array([-t[1], t[0]])
            hw = float(np.interp(at / length, np.linspace(0, 1, len(s.half)), s.half))
            draw = _u(*key, "kind")
            if draw < 0.42:  # a crack across the road, wandering a little
                m = 9
                y = np.linspace(-hw, hw, m)
                wob = np.cumsum([(_u(*key, "w", i) - 0.5) * 0.5 for i in range(m)])
                pts = p + across * y[:, None] + t * (wob - wob.mean())[:, None]
                cracks.append(shapely.LineString(pts).buffer(0.018, cap_style="flat"))
            elif draw < 0.62:  # along the joint between the lanes
                ln = shapely.LineString([shapely.get_coordinates(line.interpolate(at + d))[0]
                    + across * (0.16 + 0.10 * (_u(*key, "c", i) - 0.5)) for i, d in
                    enumerate(np.arange(0.0, 5.0 + 9.0 * _u(*key, "len"), 1.2))])  # fmt: skip
                if s.rank > _MAJOR:  # a painted centre line hides it on bigger roads
                    cracks.append(ln.buffer(0.016, cap_style="flat"))
            elif draw < 0.72 and s.urban:  # a utility cut, square to the road
                w, h = 0.9 + 1.2 * _u(*key, "w"), 1.4 + 3.2 * _u(*key, "h")
                side = 1.0 if _u(*key, "side") < 0.5 else -1.0
                c = p + across * side * max(0.0, hw - 0.5 * w - 0.35 - 0.8 * _u(*key, "in"))
                a, b = t * 0.5 * h, across * 0.5 * w
                patches["worn" if age == "old" else "new"].append(
                    shapely.Polygon([c - a - b, c + a - b, c + a + b, c - a + b]))  # fmt: skip
    return (shapely.union_all(cracks) if cracks else shapely.Polygon(),
            {a: shapely.union_all(v) if v else shapely.Polygon()
             for a, v in patches.items()})  # fmt: skip


WEDGE_M, SCRAP_M2 = 3.2, 40.0  # narrower than a lane; smaller than any repaving
WEDGE_BESIDE = 0.35  # of its rim touches another age
BETWEEN_M = 4.0  # half the widest ground between two carriageways that is one road's asphalt


def _regions(
    streets: Sequence[Street], ages: dict[str, str], asphalt: shapely.Geometry,
    middles: Sequence[shapely.Geometry] = (),
) -> dict[str, shapely.Geometry]:  # fmt: skip
    """Age -> its area. The bigger road goes through a junction; the corners between two roads
    go to the smaller one. `middles` (of intersections, cut square to each arm) are one piece
    of the biggest road there, so two ages meet square to a road, not along its curve."""
    taken: shapely.Geometry = shapely.Polygon()
    parts: dict[str, list] = {a: [] for a in AGES}
    order = sorted(range(len(streets)), key=lambda i: (streets[i].rank, streets[i].key, i))
    polys = {}
    by_street: dict[tuple[int, str], list] = {}
    for i in order:
        if streets[i].paved:
            by_street.setdefault((streets[i].rank, streets[i].key), []).append(
                streets[i].polygon())  # fmt: skip
    for (rank, key), group in by_street.items():
        poly = shapely.union_all(group)
        polys[(rank, key)] = poly
        if len(group) > 1:  # the asphalt between a divided road's halves (turn lanes) is its own
            between = poly.buffer(BETWEEN_M).buffer(-BETWEEN_M).intersection(asphalt)
            poly = shapely.union_all([poly, between])
        own = poly.difference(taken)
        parts[ages.get(key, "worn")].append(own)
        taken = taken.union(poly)
    left = [p for p in shapely.get_parts(asphalt.difference(taken.buffer(0.01)))
            if p.geom_type == "Polygon" and p.area > 0.2]  # fmt: skip
    if left and polys:
        keys = list(polys)
        tree = shapely.STRtree([polys[k] for k in keys])
        for p in left:
            near = tree.query(p, predicate="dwithin", distance=0.6)
            if len(near):
                k = max((keys[int(i)] for i in near), key=lambda q: q[0])
                parts[ages.get(k[1], "worn")].append(p.buffer(0.02))
    whole: list = []
    for mid in middles:
        near = [(k, a) for k, p in polys.items() if (a := p.intersection(mid).area) > 1.0]
        if len({ages.get(k[1], "worn") for k, _ in near}) < 2:
            continue
        best = min(k[0] for k, _ in near)
        key = max((q for q in near if q[0][0] == best), key=lambda q: q[1])[0]
        mid = mid.intersection(shapely.union_all([taken, asphalt]))
        mid = mid.difference(shapely.union_all(whole)) if whole else mid
        for a in parts:
            parts[a] = [p.difference(mid) for p in parts[a]]
        parts[ages.get(key[1], "worn")].append(mid)
        whole.append(mid)
    areas = {a: shapely.union_all(v) if v else shapely.Polygon() for a, v in parts.items()}
    return {a: p.simplify(0.03) for a, p in _without_wedges(areas).items()}


def _without_wedges(areas: dict[str, shapely.Geometry]) -> dict[str, shapely.Geometry]:
    """Nobody paves a wedge or a scrap: the narrow ends of an age's area, and small areas in
    the middle of another age, are of the age beside them."""
    areas = dict(areas)
    for a in areas:
        p = areas[a].buffer(0.02)
        if p.is_empty:
            continue
        body = [q for q in shapely.get_parts(p.buffer(-0.5 * WEDGE_M).buffer(0.5 * WEDGE_M + 0.02))
                if q.area > SCRAP_M2]  # fmt: skip
        rest = p.difference(shapely.union_all(body)) if body else p
        for q in shapely.get_parts(rest):
            if q.geom_type != "Polygon" or q.area < 1.0:
                continue
            rim = q.buffer(0.1)
            beside = {b: rim.intersection(g).area for b, g in areas.items() if b != a}
            b = max(beside, key=beside.get)
            if beside[b] < WEDGE_BESIDE * 0.1 * q.length:  # (a road's own tip, on the grass)
                continue
            areas[b] = shapely.union_all([areas[b], rim.intersection(areas[a])])
            areas[a] = areas[a].difference(rim)
    return areas


def intersection_middles(intersections: Sequence) -> list[shapely.Geometry]:
    """Per `intersections.Intersection` with three arms or more: the area between its arms,
    each cut square to its road where the crossing road has been cleared."""
    out = []
    for x in intersections:
        arms = [a for a in x.arms if a.axis is not None and a.clear_t > 0]
        if len(arms) < 3:
            continue
        o = np.asarray(arms[0].origin, float)
        r = max(a.clear_t for a in arms) + 3.0
        area = shapely.Point(o).buffer(1.5 * r)
        for a in arms:
            u, v = a.axis, np.array([-a.axis[1], a.axis[0]])
            t = o + u * (a.clear_t + 0.3)
            far = [t + v * 60, t + v * 60 + u * 90, t - v * 60 + u * 90, t - v * 60]
            # Only this arm's side: a sharp angle's plane would cut into its neighbour.
            area = area.difference(shapely.Polygon(far).intersection(
                shapely.LineString([o, o + u * 200]).buffer(25.0, cap_style="flat")))  # fmt: skip
        parts = [p for p in shapely.get_parts(area) if p.distance(shapely.Point(o)) < 1.0]
        out += parts[:1]
    return out


# --------------------------------------------------------------------------------------------
# UVs along an edge
# --------------------------------------------------------------------------------------------


class EdgeUV:
    """u = distance from the boundary of `area`, v = distance along it, for textures painted in
    section. `area`'s rings are cut into short runs so that lookups stay fast."""

    RUN = 24  # vertices per run

    def __init__(self, area: shapely.Geometry) -> None:
        lines, ring, start, length = [], [], [], []
        n = 0
        for poly in shapely.get_parts(area):
            if poly.geom_type != "Polygon" or poly.is_empty:
                continue
            for r in (poly.exterior, *poly.interiors):
                xy = shapely.get_coordinates(r)
                s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
                for a in range(0, len(xy) - 1, self.RUN):
                    b = min(a + self.RUN, len(xy) - 1)
                    lines.append(shapely.LineString(xy[a : b + 1]))
                    ring.append(n)
                    start.append(s[a])
                    length.append(s[-1])
                n += 1
        self.lines = np.array(lines, object)
        self.ring, self.start = np.array(ring, np.int64), np.array(start)
        self.length = np.array(length)
        self.tree = shapely.STRtree(self.lines) if lines else None

    def measure(self, xz: np.ndarray):
        """(distance, ring, station, ring length) of each XZ point."""
        pts = shapely.points(np.asarray(xz, float).reshape(-1, 2))
        k = self.tree.nearest(pts)
        s = self.start[k] + shapely.line_locate_point(self.lines[k], pts)
        return shapely.distance(self.lines[k], pts), self.ring[k], s, self.length[k]

    def apply(
        self, mesh: MeshData, tile_u: float, tile_v: float, u0: float = 0.0,
        snap: Sequence[float] = (), snap_m: float = 0.08,
    ) -> MeshData:  # fmt: skip
        """`mesh` with section UVs; distances near one of `snap` become it (the polygons are
        simplified to 5 cm, the painted curb is not)."""
        if self.tree is None or not len(mesh.indices):
            return mesh
        d, ring, s, length = self.measure(mesh.positions[:, [0, 2]])
        for v in snap:
            d = np.where(np.abs(d - v) < snap_m, v, d)
        tri = mesh.triangles
        ok = np.all(ring[tri] == ring[tri[:, :1]], axis=1)
        ok &= np.ptp(s[tri], axis=1) < 0.5 * length[tri[:, 0]]
        uv = np.stack([(u0 + d) / tile_u, s / tile_v], axis=1)
        good = replace(mesh, uvs=uv)
        if ok.all():
            return good
        # Triangles across a ring's start or between two rings: their own corners, measured
        # along the ring nearest their centre.
        bad = tri[~ok]
        p = mesh.positions[bad][:, :, [0, 2]]
        _, r_c, s_c, len_c = self.measure(p.mean(axis=1))
        v = s[bad]
        same = ring[bad] == r_c[:, None]
        wrap = (v - s_c[:, None] + 0.5 * len_c[:, None]) % len_c[:, None] - 0.5 * len_c[:, None]
        v = np.where(same, s_c[:, None] + wrap, s_c[:, None])
        flat = bad.reshape(-1)
        own = MeshData(mesh.positions[flat], mesh.normals[flat],
                       np.stack([(u0 + d[flat]) / tile_u, v.reshape(-1) / tile_v], axis=1),
                       mesh.tangents[flat], np.arange(len(flat)))  # fmt: skip
        return _join(_take(good, tri[ok]), own)


# --------------------------------------------------------------------------------------------
# Curbside grass on the aerial photo
# --------------------------------------------------------------------------------------------


def _wide_blur(layers: np.ndarray, sigma: float) -> np.ndarray:
    """(h, w, n) layers under a Gaussian of `sigma` pixels. A wide one is taken from a smaller
    copy, where it is just as smooth: a 250 m tile took a minute at full size."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    h, w, n = layers.shape
    k = max(1, min(int(sigma / 5.0), min(h, w) // 8))
    if k > 1:
        full = np.pad(layers, ((0, -h % k), (0, -w % k), (0, 0)), mode="edge")
        small = full.reshape(full.shape[0] // k, k, full.shape[1] // k, k, n).mean(axis=(1, 3))
        small = gaussian_filter(small, (sigma / k, sigma / k, 0))
        at = np.meshgrid((np.arange(h) + 0.5) / k - 0.5, (np.arange(w) + 0.5) / k - 0.5,
                         indexing="ij")  # fmt: skip
        return np.dstack([map_coordinates(small[..., c], at, order=1, mode="nearest")
                          for c in range(n)])  # fmt: skip
    return gaussian_filter(layers, (sigma, sigma, 0))


def lawn_fill(img: np.ndarray, rect, zone: shapely.Geometry) -> np.ndarray:
    """The photo tile `img` (h, w, 4: R, G, B, NIR) with every pixel of `zone` that is not
    clearly grass replaced by the grass around it. `rect`: `aerial_ground.Rect`."""
    from PIL import Image, ImageDraw

    box = shapely.Polygon(rect.corners()[[0, 1, 3, 2]])
    near = zone.intersection(box)
    if near.is_empty:
        return img
    canvas = Image.new("L", (rect.pw, rect.ph), 0)
    dr = ImageDraw.Draw(canvas)
    su, sv = rect.pw / (rect.u1 - rect.u0), rect.ph / (rect.v1 - rect.v0)
    for poly in shapely.get_parts(near.buffer(0.6 * rect.res)):
        for k, ring in enumerate([poly.exterior, *poly.interiors]):
            d = np.asarray(ring.coords) - rect.o
            uv = np.stack([(d @ rect.t - rect.u0) * su, (d @ rect.n - rect.v0) * sv], 1)
            dr.polygon([tuple(q) for q in uv.tolist()], fill=0 if k else 255)
    on = np.asarray(canvas) > 127
    if not on.any():
        return img
    f = img.astype(np.float64)
    ndvi = (f[..., 3] - f[..., 0]) / (f[..., 3] + f[..., 0] + 1.0)
    lum = f[..., :3] @ np.array([0.30, 0.59, 0.11])
    grass = np.clip((ndvi - 0.12) / 0.14, 0.0, 1.0) * ((lum > 45) & (lum < 190))
    if grass.sum() < 12:
        return img
    fill = np.zeros_like(f)
    left = np.ones(f.shape[:2])
    for sigma_m in (2.5, 9.0, 40.0):  # the nearest lawn first, then farther out
        got = _wide_blur(np.dstack([grass, f * grass[..., None]]), sigma_m / rect.res)
        w = got[..., 0]
        take = left * np.clip(w / 0.12, 0.0, 1.0)
        for k in range(4):
            fill[..., k] += take * got[..., k + 1] / np.maximum(w, 1e-9)
        left = left - take
    mean = (f * grass[..., None]).sum((0, 1)) / grass.sum()
    fill += left[..., None] * mean
    out = img.copy()
    mix = grass[..., None] * 0.55  # the photo's own grass keeps part of its variation
    out[on] = np.clip(np.rint(f * mix + fill * (1.0 - mix)), 0, 255).astype(np.uint8)[on]
    return out


@dataclass
class LawnDrape:
    """Assigns grass triangles beside the road to the aerial photo tiles of the terrain."""

    plan: object  # aerial_ground.DrapePlan
    points: np.ndarray
    triangles: np.ndarray
    _tree: cKDTree | None = field(default=None, repr=False)
    _tile: np.ndarray | None = field(default=None, repr=False)

    def _index(self) -> None:
        cents, tile = [], []
        for n, t in enumerate(self.plan.tiles):
            if t.rgb is not None and t.band in ("A", "B"):
                cents.append(self.points[self.triangles[t.triangles]].mean(axis=1))
                tile.append(np.full(len(t.triangles), n))
        if cents:
            self._tree, self._tile = cKDTree(np.concatenate(cents)), np.concatenate(tile)

    def split(self, mesh: MeshData | None) -> list[tuple[int | None, MeshData]]:
        """[(tile number or None, its part of `mesh` with the tile's UVs)]."""
        if mesh is None or not len(mesh.indices):
            return []
        if self._tree is None:
            self._index()
        if self._tree is None:
            return [(None, mesh)]
        tri = mesh.triangles
        xz = mesh.positions[tri][:, :, [0, 2]]
        k = min(6, len(self._tile))
        _, near = self._tree.query(xz.mean(axis=1), k=k)
        near = self._tile[np.asarray(near).reshape(len(tri), k)]
        best = np.full(len(tri), -1, np.int64)
        for j in range(k):
            for n in np.unique(near[best < 0, j]):
                sel = np.flatnonzero((best < 0) & (near[:, j] == n))
                uv = self.plan.tiles[n].rect.uv(xz[sel].reshape(-1, 2)).reshape(-1, 3, 2)
                best[sel[np.all((uv >= 0.0) & (uv <= 1.0), axis=(1, 2))]] = n
        out: list[tuple[int | None, MeshData]] = []
        for n in np.unique(best):
            part = _take(mesh, tri[best == n])
            if n >= 0:
                part = replace(part, uvs=self.plan.tiles[n].rect.uv(part.positions[:, [0, 2]]))
            out.append((int(n) if n >= 0 else None, part))
        return out


# --------------------------------------------------------------------------------------------
# Everything together, for the KN5 assembly
# --------------------------------------------------------------------------------------------

DRIVEWAY_AGES = (("new", 0.3), ("worn", 0.4), ("old", 0.3))


@dataclass
class SurfaceLook:
    """The build's surface decisions, applied mesh by mesh while the KN5 is assembled."""

    cuts: list[tuple[str, shapely.Geometry]] = field(default_factory=list)  # in this order
    drive_cuts: list[tuple[str, shapely.Geometry]] = field(default_factory=list)
    shoulder: EdgeUV | None = None
    curb: EdgeUV | None = None
    lawn: LawnDrape | None = None
    ages: dict[str, str] = field(default_factory=dict)

    @classmethod
    def plan(
        cls, streets: Sequence[Street], asphalt: shapely.Geometry, *,
        sample: Callable | None = None, junctions: np.ndarray | None = None,
        outer: shapely.Geometry | None = None, curb_base: shapely.Geometry | None = None,
        driveways: Sequence[tuple[str, shapely.Geometry]] = (),
        near: shapely.Geometry | None = None, middles: Sequence[shapely.Geometry] = (),
    ) -> SurfaceLook:  # fmt: skip
        """`asphalt`: the network's asphalt; `outer`: everything built up to the shoulders'
        outer edge; `curb_base`: the curbed asphalt; `driveways`: (id, polygon); cracks and
        patches only inside `near`."""
        look = cls()
        if streets:
            look.ages = street_ages(streets, sample)
            area = _regions(streets, look.ages, asphalt, middles)
            jx = junctions if junctions is not None else np.zeros((0, 2))
            cracks, patches = wear(streets, look.ages, jx)
            if near is not None:
                cracks = cracks.intersection(near)
                patches = {a: p.intersection(near) for a, p in patches.items()}
            cut = shapely.union_all(list(patches.values()))
            look.cuts = [("tar", cracks)]
            look.cuts += [(a, area[a].difference(cut).union(patches[a])) for a in ("new", "old")]
            look.cuts = [(a, _areas(g)) for a, g in look.cuts]
        groups: dict[str, list] = {}
        for key, poly in driveways:
            u, acc = _u("drive", key), 0.0
            for a, w in DRIVEWAY_AGES:
                acc += w
                if u < acc:
                    groups.setdefault(a, []).append(poly.buffer(0.02))
                    break
        look.drive_cuts = [(a, shapely.union_all(groups[a])) for a in ("new", "old") if a in groups]
        if outer is not None and not outer.is_empty:
            look.shoulder = EdgeUV(outer)
        if curb_base is not None and not curb_base.is_empty:
            look.curb = EdgeUV(curb_base)
        return look

    def road(self, mesh: MeshData | None, driveway: bool = False):
        """[(material, texture, name suffix, mesh)] of a road mesh with 16 m UVs."""
        out = []
        for age, geom in self.drive_cuts if driveway else self.cuts:
            part, mesh = cut_mesh(mesh, geom)
            if part is not None:
                out.append((*MATERIALS[age], f"_{age}", part))
        if mesh is not None:
            out.append((*MATERIALS["worn"], "", mesh))
        return out

    def pieces(self, piece) -> list:
        """A network `ScenePiece` as the pieces to draw."""
        name, mesh = piece.name, piece.mesh
        if piece.material == "road":
            mesh = replace(mesh, uvs=mesh.uvs * (4.0 / TILE_M["asphalt"]))  # network: 4 m tiles
            return [replace(piece, name=name + tag, material=mat, texture=tex, mesh=m)
                    for mat, tex, tag, m in self.road(
                        mesh, "_dw" in name or "_pt_" in name)]  # fmt: skip
        if name.startswith("1GRAVEL_net") and self.shoulder is not None:
            t = TILE_M["shoulder"]
            return [replace(piece, material="shoulder", texture="shoulder",
                            mesh=self.shoulder.apply(mesh, t, t))]  # fmt: skip
        if name.startswith("1KERB_net") and self.curb is not None:
            tu, tv = TILE_M["curb"]
            mesh = self.curb.apply(mesh, tu, tv, snap=(0.0, 0.30, 0.63))
            return [replace(piece, material="curb", texture="curb", mesh=mesh)]
        if name.startswith(("1ROAD_sw_net", "1ROAD_fr_net")) and self.curb is not None:
            t = TILE_M["walk"]
            return [replace(piece, material="walk", texture="walk",
                            mesh=self.curb.apply(mesh, t, t))]  # fmt: skip
        if piece.material != "pavers" and name.startswith(  # (an island's brick bed is brick)
            ("1ROAD_ap_net", "1ROAD_isl", "1KERB_curb", "step_concrete")
        ):
            return [replace(piece, material="concrete_flat", texture="concrete_flat")]
        return [piece]


def _areas(geom: shapely.Geometry) -> shapely.Geometry:
    """Only the polygons of a geometry, valid."""
    geom = shapely.make_valid(geom)
    return shapely.union_all([p for p in shapely.get_parts(geom) if p.geom_type in
                              ("Polygon", "MultiPolygon")])  # fmt: skip
