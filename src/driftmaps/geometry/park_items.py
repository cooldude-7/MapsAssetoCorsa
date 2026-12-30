"""The small mapped things for `geometry.landmarks`: benches, bins, bike racks, picnic tables,
bollards, statues and memorial stones, golf pins, floodlight masts, electrical substations and
railway platforms. `st` is the landmarks' site (`landmarks._Site`)."""

from __future__ import annotations

import math

import numpy as np
import shapely

from driftmaps.geometry.landmark_kit import UP, Kit, v3

SOLID_M = 15.0  # things this close to the road stop a car


def _facing(st, m, p) -> np.ndarray:
    """The way a bench looks: its mapped direction, else the nearest road."""
    try:
        a = math.radians(float(m.tags.get("direction", "")))
        return np.array([math.sin(a), -math.cos(a)])
    except ValueError:
        d = st.road.data[st.road.query(p)[1]] - p
        return d / max(float(np.hypot(*d)), 1e-6)


def _solid(st, p, y: float, size, f) -> None:
    if st.near(p) < SOLID_M:
        st.kit.hidden(v3(p, y + size[1] / 2), size, f)


def bench(st, m, p) -> None:
    f, y, kit = _facing(st, m, p), st.y(p), st.kit
    s = np.array([-f[1], f[0]])
    kit.block(v3(p, y + 0.44), (1.8, 0.05, 0.44), f, "wood")
    if m.tags.get("backrest") != "no":
        kit.block(v3(p - f * 0.24, y + 0.72), (1.8, 0.36, 0.05), f, "wood")
    for e in (-0.75, 0.75):
        kit.block(v3(p + s * e, y + 0.21), (0.06, 0.42, 0.42), f, "dark")
    _solid(st, p, y, (1.8, 0.8, 0.5), f)


def waste_bin(st, m, p) -> None:
    y = st.y(p)
    st.kit.turned(p, y, [(0.27, 0.0), (0.29, 0.85)], "dark", 10)
    st.kit.turned(p, y, [(0.31, 0.85), (0.3, 0.95), (0.0, 0.98)], "steel", 10)
    _solid(st, p, y, (0.5, 1.0, 0.5), (0.0, -1.0))


def bike_rack(st, m, p) -> None:
    f, y, kit = _facing(st, m, p), st.y(p), st.kit
    s = np.array([-f[1], f[0]])
    try:
        n = int(np.clip(int(m.tags.get("capacity", "6")) // 2, 1, 8))
    except ValueError:
        n = 3
    for k in range(n):  # ring stands side by side
        c = p + s * (k - (n - 1) / 2) * 0.9
        q = [v3(c - f * 0.35, y), v3(c - f * 0.35, y + 0.65), v3(c - f * 0.18, y + 0.85),
             v3(c + f * 0.18, y + 0.85), v3(c + f * 0.35, y + 0.65), v3(c + f * 0.35, y)]
        for a, b in zip(q[:-1], q[1:], strict=True):
            kit.tube(a, b, 0.025, 0.025, "galv", 5, cap=False)
    _solid(st, p, y, (0.9 * n, 0.9, 0.8), f)


def picnic_table(st, m, p) -> None:
    f, y, kit = _facing(st, m, p), st.y(p), st.kit
    s = np.array([-f[1], f[0]])
    kit.block(v3(p, y + 0.74), (1.8, 0.05, 0.75), f, "wood")
    for e in (-0.65, 0.65):
        kit.block(v3(p + f * e, y + 0.44), (1.8, 0.05, 0.27), f, "wood")
        kit.block(v3(p + s * e, y + 0.36), (0.07, 0.72, 0.5), f, "wood")
        kit.block(v3(p + s * e, y + 0.38), (0.07, 0.08, 1.5), f, "wood")


def bollard(st, m, p) -> None:
    y = st.y(p)
    st.kit.turned(p, y, [(0.09, -0.1), (0.09, 0.92), (0.0, 0.98)], "yellow", 8)
    _solid(st, p, y, (0.25, 1.0, 0.25), (0.0, -1.0))


def statue(st, m, p) -> None:
    """A standing figure on its plinth."""
    f, y, kit = _facing(st, m, p), st.y(p), st.kit
    s = np.array([-f[1], f[0]])
    kit.block(v3(p, y + 0.1), (1.7, 0.3, 1.7), f, "concrete")
    kit.block(v3(p, y + 0.85), (1.0, 1.3, 1.0), f, "granite")
    for e in (-0.12, 0.12):
        kit.tube(v3(p + s * e, y + 1.5), v3(p + s * e, y + 2.4), 0.1, 0.12, "copper", 7)
        kit.tube(v3(p + s * e * 2.2, y + 2.95), v3(p + s * e * 2.6 + f * 0.12, y + 2.3), 0.07,
                 0.06, "copper", 6)  # fmt: skip
    kit.tube(v3(p, y + 2.3), v3(p, y + 3.05), 0.2, 0.25, "copper", 8)
    kit.turned(p, y + 3.05, [(0.08, 0.0), (0.13, 0.14), (0.1, 0.28), (0.0, 0.32)], "copper", 8)
    _solid(st, p, y, (1.7, 3.0, 1.7), f)


def stele(st, m, p) -> None:
    """A memorial stone; a monument is an obelisk."""
    f, y, kit = _facing(st, m, p), st.y(p), st.kit
    big = m.tags.get("memorial") in ("obelisk", "war_memorial")
    if big or m.tags.get("historic") == "monument":
        kit.block(v3(p, y + 0.15), (2.4, 0.4, 2.4), f, "concrete")
        kit.block(v3(p, y + 0.95), (1.3, 1.3, 1.3), f, "granite")
        kit.tube(v3(p, y + 1.6), v3(p, y + 5.6), 0.62, 0.36, "granite", 4)
        kit.tube(v3(p, y + 5.6), v3(p, y + 6.1), 0.36, 0.0, "granite", 4)
        _solid(st, p, y, (2.0, 3.0, 2.0), f)
        return
    kit.block(v3(p, y + 0.08), (1.6, 0.26, 0.8), f, "concrete")
    kit.block(v3(p, y + 0.85), (1.1, 1.3, 0.3), f, "granite")
    _solid(st, p, y, (1.6, 1.5, 0.8), f)


def golf_pin(st, m, p) -> None:
    y, kit = st.y(p), st.kit
    kit.lod = 350.0
    kit.tube(v3(p, y), v3(p, y + 2.2), 0.02, 0.02, "white", 4)
    a, b, c = v3(p, y + 2.18), v3(p, y + 1.8), v3(p + np.array([0.5, -0.1]), y + 1.98)
    kit.two_sided([a, b, c], "red")


ITEMS = {"bench": bench, "bin": waste_bin, "bike_rack": bike_rack, "picnic_table": picnic_table,
         "bollard": bollard, "statue": statue, "stele": stele, "golf_pin": golf_pin}  # fmt: skip


def floodlight(st, m, p, r: float) -> None:
    """A tall lighting mast: a tapered pole and a bank of lamps on two bars."""
    h = st.height(m.tags, p, 2.0, 10.0, 40.0, 20.0)
    f, y, kit = _facing(st, m, p), st.y(p), st.kit
    s = v3([-f[1], f[0]], 0.0)
    kit.lod = 1200.0
    kit.tube(v3(p, y - 0.3), v3(p, y + h), 0.012 * h + 0.06, 0.09, "galv", 8)
    for k in (0.2, 1.2):
        c = v3(p, y + h - k)
        kit.tube(c - s * 1.5, c + s * 1.5, 0.05, 0.05, "galv", 4)
        for e in (-1.3, -0.45, 0.45, 1.3):
            kit.block(c + s * e - UP * 0.22, (0.5, 0.4, 0.22), f, "steel")
            for w in (-0.12, 0.12):
                kit.block(c + s * e - UP * 0.22 + v3(f, 0) * w, (0.42, 0.32, 0.02), f, "white")


def substation(st, m, ring, solid) -> None:
    """The yard of an electrical substation: transformers and bus frames in rows."""
    poly = shapely.Polygon(ring).buffer(0)
    inner = poly.buffer(-4.0).difference(solid.buffer(2.0)).difference(st.hard.buffer(2.0))
    if poly.area < 250.0 or inner.is_empty or st.near(np.array(poly.centroid.coords[0])) > 300.0:
        return
    c = np.asarray(shapely.minimum_rotated_rectangle(poly).exterior.coords)
    e = max((c[1] - c[0], c[2] - c[1]), key=lambda v: float(np.hypot(*v)))
    f = e / np.hypot(*e)
    s = np.array([-f[1], f[0]])
    o, reach = c[:4].mean(axis=0), float(np.hypot(*(c - c.mean(axis=0)).T).max())
    kit: Kit = st.kit
    n = 0
    for i, a in enumerate(np.arange(-reach, reach, 13.0)):
        for b in np.arange(-reach, reach, 11.0):
            p = o + s * a + f * b
            if n >= 60 or not shapely.contains_xy(inner, *p):
                continue
            y, n = st.y(p), n + 1
            kit.at, kit.lod = tuple(p), 600.0
            if i % 3 == 1:
                kit.block(v3(p, y + 0.1), (4.6, 0.3, 3.6), f, "concrete")
                kit.block(v3(p, y + 1.6), (3.0, 2.7, 2.0), f, "galv")
                for w in (-1.0, 1.0):
                    kit.block(v3(p + f * w * 1.35, y + 1.5), (2.4, 2.0, 0.5), f, "steel")
                for w in (-0.9, 0.0, 0.9):
                    kit.tube(v3(p + s * w, y + 2.9), v3(p + s * w, y + 4.0), 0.12, 0.07, "rust", 6)
                continue
            for w in (-3.0, 3.0):
                kit.tube(v3(p + s * w, y - 0.2), v3(p + s * w, y + 7.0), 0.16, 0.12, "galv", 5)
            kit.block(v3(p, y + 6.9), (6.4, 0.25, 0.25), f, "galv")
            for w in (-2.0, 0.0, 2.0):
                kit.tube(v3(p + s * w, y + 6.8), v3(p + s * w, y + 5.7), 0.08, 0.08, "tank_blue", 5)
                q = v3(p + s * w, y + 5.7)
                kit.tube(q, q + v3(f, 0) * 5.4, 0.03, 0.03, "steel", 4, cap=False)
                kit.tube(q, q - v3(f, 0) * 5.4, 0.03, 0.03, "steel", 4, cap=False)
    st.count["substation"] += bool(n)
    st.clear.append(poly)


def platform(st, m, ring, tracks) -> None:
    """A station platform beside a built track: a concrete slab with its yellow edge."""
    if m.tags.get("railway") != "platform" and m.tags.get("public_transport") != "platform":
        return
    if len(ring) >= 4 and np.allclose(ring[0], ring[-1]):
        poly = shapely.Polygon(ring).buffer(0)
    else:
        poly = shapely.LineString(ring).buffer(2.0, cap_style="flat")
    near = [t for t in tracks if shapely.LineString(t.xz).distance(poly) < 6.0]
    if not near or poly.is_empty or poly.geom_type != "Polygon":
        return
    poly = poly.difference(shapely.union_all(
        [shapely.LineString(t.xz).buffer(1.75) for t in near])).difference(st.hard)  # fmt: skip
    from driftmaps.geometry.primitives import MeshData

    for part in shapely.get_parts(poly):
        if part.geom_type != "Polygon" or part.area < 40.0:
            continue
        rim = np.asarray(shapely.segmentize(part.simplify(0.1).exterior, 15.0).coords)
        if not part.exterior.is_ccw:
            rim = rim[::-1]
        t = min(near, key=lambda t: shapely.LineString(t.xz).distance(part))
        k = np.hypot(*(rim[:, None] - t.xz[None]).transpose(2, 0, 1)).argmin(axis=1)
        top = t.y[k] + 0.2
        kit, c = st.kit, np.array(part.centroid.coords[0])
        kit.at, kit.lod = tuple(c), 700.0
        tris = shapely.constrained_delaunay_triangles(shapely.Polygon(rim))
        from scipy.spatial import cKDTree

        tree = cKDTree(rim)
        for tri in shapely.get_parts(tris):
            q = np.asarray(tri.exterior.coords)[:3]
            p3 = np.stack([q[:, 0], top[tree.query(q)[1]], q[:, 1]], 1)
            if np.cross(p3[1] - p3[0], p3[2] - p3[0])[1] < 0:
                p3 = p3[::-1]
            kit.flat(MeshData(p3, np.tile(UP, (3, 1)), np.zeros((3, 2)),
                              np.tile([1.0, 0.0, 0.0], (3, 1)), np.array([0, 1, 2])),
                     "concrete")  # fmt: skip
        for a, b, ya, yb in zip(rim[:-1], rim[1:], top[:-1], top[1:], strict=True):
            kit.two_sided([v3(a, ya - 1.6), v3(b, yb - 1.6), v3(b, yb), v3(a, ya)],
                          "concrete_dark")  # fmt: skip
        st.count["platform"] += 1
        st.clear.append(part)
