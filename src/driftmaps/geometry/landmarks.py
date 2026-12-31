"""What stands out beside and behind the road, from the map (`geo.landmarks`): railways
(`geometry.railway`), hydro towers and their wires, water towers, silos, storage tanks, telecom
masts, chimneys, wind turbines, church steeples, cemeteries, flag poles, and
the small things of parks and yards (`geometry.park_items`).

Where things stand and how big they are comes from the map: the mapped place, its outline and
its `height`; then the lidar's height over the ground there; then a usual size. A steeple is
built only where the lidar shows one over a church; grave stones only where the aerial photo
shows more than plain lawn. Nothing stands on the road or a sidewalk. Tall things have no
collision (they stand far off) but for their foot when it is near the road.
"""

from __future__ import annotations

import math
import re
import time
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.landmark_textures import ATLAS, LATTICE, TRACK, landmark_texture
from driftmaps.ac.model import DepthMode, Material, MaterialProperty, TextureMapping
from driftmaps.ac.scene import ks_per_pixel
from driftmaps.geo.landmarks import Landmark, Landmarks
from driftmaps.geometry.landmark_kit import UP, Kit, LandmarkMesh, v3
from driftmaps.geometry.park_items import ITEMS, floodlight, platform, substation
from driftmaps.geometry.railway import Rails, build_railways

__all__ = ["LandmarksBuild", "add_landmarks", "mark_xz", "plan_landmarks", "street_rest",
           "without_own"]  # fmt: skip

Heights = Callable[[np.ndarray], np.ndarray]
TALL_LOD_M = 3000.0
LINE_REACH_M = 700.0  # hydro lines are built this close to the road
OWN_SHAPE = ("water_tower", "silo", "tank", "chimney", "mast")  # not also a plain building
STONE_LOD_M = 220.0
MAX_STONES = 6000
_NUMBER = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(m|ft|')?")


@dataclass
class LandmarksBuild:
    meshes: list[LandmarkMesh] = field(default_factory=list)
    count: Counter = field(default_factory=Counter)
    keep_clear: shapely.Geometry = field(default_factory=shapely.Polygon)  # no trees here
    seconds: float = 0.0

    def stats(self) -> dict[str, object]:
        vertices = sum(len(m.mesh.positions) for m in self.meshes)
        return {**dict(self.count), "vertices": vertices, "seconds": self.seconds}


@dataclass
class _Site:
    """What the things are placed with."""

    kit: Kit
    ground: Heights
    hard: shapely.Geometry  # paved ground: road, sidewalks
    road: cKDTree  # the road's centre points
    canopy: Heights | None  # the lidar's height above the ground
    count: Counter
    clear: list = field(default_factory=list)

    def y(self, p) -> float:
        return float(self.ground(np.asarray(p, float).reshape(1, 2))[0])

    def near(self, p) -> float:
        return float(self.road.query(np.asarray(p, float))[0])

    def free(self, p, r: float) -> bool:
        return self.hard.distance(shapely.Point(p)) > r

    def lidar(self, p, r: float) -> np.ndarray:
        """The lidar's heights on a 1 m grid within `r` of `p` (NaN where unknown)."""
        if self.canopy is None:
            return np.full(1, np.nan)
        a = np.arange(-math.ceil(r), math.ceil(r) + 1.0)
        q = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
        try:
            return np.asarray(self.canopy(np.asarray(p) + q[np.hypot(*q.T) <= r]), float)
        except Exception:  # noqa: BLE001 - no lidar here: the usual size
            return np.full(1, np.nan)

    def height(self, tags, p, r: float, low: float, high: float, usual: float) -> float:
        """A height: the map's, else the lidar's highest within `r`, else the usual."""
        h = _metres(tags.get("height"))
        if h is None:
            top = self.lidar(p, r)
            top = top[np.isfinite(top)]
            h = float(np.percentile(top, 97)) if len(top) else usual
            h = usual if h < low else h
        return float(np.clip(h, low, high))


def _metres(v: str | None) -> float | None:
    m = _NUMBER.match(v or "")
    if m is None or float(m[1]) <= 0:
        return None
    return float(m[1]) * (0.3048 if m[2] in ("ft", "'") else 1.0)


def _shape(xz: np.ndarray) -> tuple[np.ndarray, float]:
    """The middle of a ring or point, and the radius of a circle as big (0 for a point)."""
    if len(xz) < 4:
        return xz.mean(axis=0), 0.0
    p = shapely.Polygon(xz).buffer(0)
    c = p.centroid
    return np.array([c.x, c.y]), math.sqrt(p.area / math.pi)


def _pick(n: int, choices: Sequence[tuple[str, int]]) -> str:
    """One of the (name, weight) choices, always the same for the same map id."""
    k = (abs(n) * 2654435761 >> 7) % sum(w for _, w in choices)
    for name, w in choices:
        k -= w
        if k < 0:
            return name
    return choices[-1][0]


# -- tall things ------------------------------------------------------------------------------


def water_tower(st: _Site, m: Landmark, p, r: float) -> None:
    h = st.height(m.tags, p, 6.0, 8.0, 65.0, 38.0)
    y = st.y(p)
    kit = st.kit
    if h < 18.0 or (r > 4.0 and h < 2.6 * r):  # a standpipe
        r = r or 6.0
        kit.turned(p, y, [(r, -1), (r, h * 0.94), (r * 0.8, h * 0.985), (0.0, h)], "tank_blue", 28)
        return
    R = float(np.clip(r if r > 5.0 else 0.24 * h, 6.0, 13.0))  # the tank on its pedestal
    tank = min(1.25 * R, 0.42 * h)
    s, top = max(0.32 * R, 2.4), h - tank
    kit.turned(p, y, [(s * 1.35, -1), (s * 1.3, 0.5), (s, 0.12 * h), (s, top - 0.12 * h),
                      (s * 1.25, top)], "concrete", 20)  # fmt: skip
    a = np.linspace(0, 1, 5)
    bowl = [(s * 1.25 + (R - s * 1.25) * math.sin(t * math.pi / 2),
             top + 0.34 * tank * (1 - math.cos(t * math.pi / 2))) for t in a]  # fmt: skip
    dome = [(R * math.cos(t * math.pi / 2), top + 0.72 * tank + 0.28 * tank * math.sin(
        t * math.pi / 2)) for t in a]  # fmt: skip
    kit.turned(p, y, bowl + dome, "tank_blue", 28)


def silo(st: _Site, m: Landmark, p, r: float) -> None:
    r = float(np.clip(r or 2.8, 1.5, 12.0))
    h = st.height(m.tags, p, r, 4.0, 45.0, 16.0 if r < 5 else 10.0)
    y = st.y(p)
    look = _pick(m.id, (("concrete", 6), ("silo_blue", 2), ("galv", 2)))
    if h < 3.2 * r or m.tags.get("content") in ("grain", "corn", "crop", "feed"):
        look = "galv"  # a grain bin: a corrugated drum under a cone
        kit_top = [(r * 1.03, h - 0.55 * r), (0.35, h), (0.0, h)]
        st.kit.turned(p, y, [(r, -1), (r, h - 0.55 * r)], look, 20)
        st.kit.turned(p, y, kit_top, "white", 20)
        return
    a = np.linspace(0, math.pi / 2, 5)
    st.kit.turned(p, y, [(r, -1), (r, h - 0.8 * r)], look, 18)
    st.kit.turned(p, y, [(r * 1.02 * math.cos(t), h - 0.8 * r * (1 - math.sin(t))) for t in a],
                  "white" if look != "concrete" else "galv", 18)  # fmt: skip
    out = np.array([r + 0.35, 0.0])  # the filling pipe
    st.kit.tube(v3(p + out, y), v3(p + out, y + h - 0.7 * r), 0.16, 0.16, "galv", 6)


def tank(st: _Site, m: Landmark, p, r: float) -> None:
    r = float(np.clip(r or 4.0, 1.0, 60.0))
    h = st.height(m.tags, p, max(r * 0.6, 1.0), 2.5, 30.0, min(max(6.0, 0.7 * r), 14.0))
    st.kit.turned(p, st.y(p), [(r, -1), (r, h)], _pick(m.id, (("white", 5), ("concrete", 1))), 28)
    st.kit.turned(p, st.y(p), [(r, h), (0.0, h + 0.07 * r)], "white", 28)


def chimney(st: _Site, m: Landmark, p, r: float) -> None:
    h = st.height(m.tags, p, 3.0, 12.0, 250.0, 35.0)
    r = float(np.clip(r or 0.028 * h, 0.6, 8.0))
    y = st.y(p)
    colour = _pick(m.id, (("concrete", 3), ("brick", 1 if h < 60 else 0), ("galv", 1)))
    st.kit.turned(p, y, [(r, -1), (r * 0.72, h * 0.92)], colour, 14)
    st.kit.turned(p, y, [(r * 0.76, h * 0.92), (r * 0.72, h), (r * 0.5, h)], "dark", 14)


def mast(st: _Site, m: Landmark, p, r: float) -> None:
    """A telecom mast: a steel pole up to 32 m, a lattice tower above, antennas on top. A mapped
    "tower" of no named kind is one only where the lidar shows something tall and thin."""
    if m.tags.get("man_made") == "tower" and not {"tower:type", "tower:construction"} & {*m.tags}:
        top = st.lidar(p, 3.0)
        if not np.isfinite(top).any() or np.nanmax(top) < 18.0:
            return
    h = st.height(m.tags, p, 3.0, 15.0, 250.0, 35.0)
    y, kit = st.y(p), st.kit
    pole = m.tags.get("tower:construction") in ("freestanding", "monopole", "tube") and h < 50
    if pole or h < 32.0 or m.tags.get("tower:construction") == "guyed_tube":
        w = 0.35
        kit.tube(v3(p, y - 0.5), v3(p, y + h), 0.012 * h + 0.15, w, "galv", 10)
    else:
        w = 0.9
        base = float(np.clip(0.1 * h, 2.0, 9.0))
        if m.tags.get("tower:construction") in ("guyed_lattice", "guyed_mast") or h > 110:
            base = w = 1.4
            for a in np.radians([20.0, 140.0, 260.0]):
                foot = p + np.array([math.cos(a), math.sin(a)]) * 0.55 * h
                for k in (0.33, 0.66, 0.97):
                    kit.wire(v3(foot, st.y(foot)), v3(p, y + h * k), 0.01 * h, 0.04)
        n = 7 if h > 60 else 4
        kit.tower(p, y - 0.3, np.array([0.0, -1.0]), [
            (base + (w - base) * min(t * 1.25, 1.0), h * t) for t in np.linspace(0, 1, n)
        ], 0.07 + 0.0008 * h, 1.0)  # fmt: skip
    kit.tube(v3(p, y + h), v3(p, y + h + 2.5), 0.03, 0.02, "steel", 4)
    if m.tags.get("tower:type", "communication") == "communication":
        for level in (h - 1.2, h - 5.0):  # three sides of panel antennas
            for a in np.radians([0.0, 120.0, 240.0]):
                d = np.array([math.cos(a), math.sin(a)])
                s = np.array([-d[1], d[0]])
                kit.tube(v3(p + d * 1.3 - s * 1.3, y + level), v3(p + d * 1.3 + s * 1.3, y + level),
                         0.05, 0.05, "galv", 4)  # fmt: skip
                kit.tube(v3(p, y + level), v3(p + d * 1.3, y + level), 0.05, 0.05, "galv", 4)
                for k in (-1.1, 0.0, 1.1):
                    kit.block(v3(p + d * 1.5 + s * k, y + level), (0.32, 2.0, 0.16), d, "white")


def turbine(st: _Site, m: Landmark, p, r: float) -> None:
    """A wind turbine facing the west wind, its rotor still."""
    hub = _metres(m.tags.get("height:hub")) or 85.0
    rotor = (_metres(m.tags.get("rotor:diameter")) or 92.0) / 2
    if (_metres(m.tags.get("height")) or 99.0) < 40.0:  # a small farm turbine
        hub, rotor = 24.0, 4.0
    y, kit = st.y(p), st.kit
    big = min(hub / 85.0, 1.3)
    kit.turned(p, y, [(2.2 * big, -1), (1.3 * big, hub)], "white", 16)
    f = np.array([math.sin(math.radians(255.0)), -math.cos(math.radians(255.0))])
    F, R = v3(f, 0.0), v3([-f[1], f[0]], 0.0)
    kit.block(v3(p, y + hub + 1.2 * big) - F * 2.0 * big, (3.4 * big, 3.4 * big, 10.0 * big), f,
              "white")  # fmt: skip
    c = v3(p, y + hub + 1.2 * big) + F * 4.2 * big
    kit.tube(c - F * big, c + F * 1.4 * big, 1.5 * big, 0.5 * big, "white", 10)
    turn = (abs(m.id) % 120) * math.pi / 180
    for k in range(3):
        a = turn + k * 2 * math.pi / 3
        d, s = R * math.sin(a) + UP * math.cos(a), R * math.cos(a) - UP * math.sin(a)
        blade = [(0.0, 0.5, 0.5), (0.18, 1.5, 0.3), (0.55, 0.9, 0.16), (1.0, 0.15, 0.05)]
        for (t0, w0, d0), (t1, w1, d1) in zip(blade[:-1], blade[1:], strict=True):
            a0, a1 = c + d * rotor * t0, c + d * rotor * t1
            for e in (1.0, -1.0):
                q = [a0 - s * w0 * big, a0 + s * w0 * big * 1.4, a1 + s * w1 * big * 1.4,
                     a1 - s * w1 * big]  # fmt: skip
                q = [v + F * e * dd * big for v, dd in zip(q, (d0, 0.02, 0.02, d1), strict=True)]
                _plate(kit, q if e < 0 else q[::-1], "white")


def _plate(kit: Kit, q: Sequence[np.ndarray], colour: str) -> None:
    from driftmaps.geometry.landmark_kit import grid

    rows = np.array([[q[0], q[1]], [q[3], q[2]]])
    kit.flat(grid(rows, np.zeros((2, 2, 2))), colour)


# -- hydro lines ------------------------------------------------------------------------------


def _volts(tags) -> float:
    return max([float(v) for v in re.findall(r"\d+", tags.get("voltage", ""))] or [0.0])


def power_lines(st: _Site, lines: Sequence[tuple[Landmark, np.ndarray]],
                supports: dict[int, str]) -> None:  # fmt: skip
    """The towers or tall poles of each hydro line, all facing along it, and its wires."""
    done: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # node -> (arm ends, ground wire)
    for m, xz in lines:
        near = st.road.query(xz)[0] <= LINE_REACH_M
        volts = _volts(m.tags)
        ids = m.nodes or tuple(range(-1, -len(xz) - 1, -1))
        prev = None
        for k, p in enumerate(xz):
            if not near[k] or (m.nodes and ids[k] not in supports and 0 < k < len(xz) - 1):
                prev = None if not near[k] else prev
                continue
            d = xz[min(k + 1, len(xz) - 1)] - xz[max(k - 1, 0)]
            f = d / max(np.hypot(*d), 1e-9)
            key = ids[k] if m.nodes else hash((m.id, k))
            got = done.get(key)
            if got is None:
                pole = supports.get(ids[k]) == "pole" or (not supports.get(ids[k]) and volts < 1e5)
                got = done[key] = _support(st, p, f, pole, volts)
            arms, top = got
            if prev is not None and np.hypot(*(p - prev[2])) < 700.0:
                a0, t0, _ = prev
                same = np.linalg.norm(a0[0] - arms[0]) <= np.linalg.norm(a0[0] - arms[1])
                order = np.arange(len(arms)) if same else np.arange(len(arms)) ^ 1
                st.kit.at, st.kit.lod = tuple((p + prev[2]) / 2), 900.0
                span = float(np.hypot(*(p - prev[2])))
                if len(a0) == len(arms):
                    for i, j in enumerate(order):
                        st.kit.wire(a0[i], arms[j], 0.028 * span)
                st.kit.wire(t0, top, 0.02 * span, 0.035)
            prev = (arms, top, p)


def _support(st: _Site, p, f, pole: bool, volts: float) -> tuple[np.ndarray, np.ndarray]:
    """One support: (6 wire ends, left and right in turn, from the lowest arm up; the top)."""
    kit, y = st.kit, st.y(p)
    side = np.array([-f[1], f[0]])
    drawn = st.free(p, 0.6)
    kit.at, kit.lod = tuple(p), 2500.0
    if pole:
        h = st.height({}, p, 2.5, 14.0, 30.0, 19.0)
        if drawn:
            kit.tube(v3(p, y - 0.5), v3(p, y + h), 0.32, 0.18, "wood", 8)
        arms, reach, drop = [(h * u, 1.5) for u in (0.72, 0.82, 0.92)], 0.0, 0.0
    else:
        usual = 46.0 if volts >= 3e5 else 34.0
        h = st.height({}, p, 6.0, 0.7 * usual, 60.0, usual)
        w = 0.19 * h
        if drawn:
            kit.tower(p, y - 0.3, f, [(w, 0.0), (0.3 * w, 0.58 * h), (0.24 * w, 0.92 * h)],
                      0.09)  # fmt: skip
            kit.tower(p, y + 0.92 * h - 0.3, f, [(0.24 * w, 0.0), (0.1, 0.08 * h)], 0.05, 1.5)
        arms = [(h * u, h * v) for u, v in ((0.6, 0.15), (0.74, 0.19), (0.88, 0.14))]
        reach, drop = 0.13 * w, 0.045 * h
    ends = []
    for up, out in arms:
        for e in (-1.0, 1.0):
            tip = v3(p + side * e * out, y + up)
            root = v3(p + side * e * reach, y + up)
            if drawn:
                kit.tube(root, tip, 0.09, 0.06, "galv" if not pole else "wood", 4)
                if not pole:
                    kit.tube(root + UP * 0.05 * h, tip, 0.07, 0.05, "galv", 4)
                    kit.tube(tip, tip - UP * drop, 0.09, 0.09, "tank_blue", 5)
            ends.append(tip - UP * drop)
    if drawn:
        st.count["hydro_pole" if pole else "hydro_tower"] += 1
        if st.near(p) < 40.0:
            kit.hidden(v3(p, y + 1.5), (0.8, 3.5, 0.8) if pole else (0.19 * h, 3.5, 0.19 * h), f)
        st.clear.append(shapely.Point(p).buffer(1.0 if pole else 0.1 * h + 1.0))
    return np.array(ends), v3(p, y + h)


# -- churches, cemeteries, flags --------------------------------------------------------------


def steeple(st: _Site, m: Landmark, ring: np.ndarray) -> None:
    """A steeple where the lidar shows a narrow peak over a church's roof."""
    poly = shapely.Polygon(ring).buffer(0)
    if poly.is_empty or st.canopy is None or m.tags.get("religion", "christian") != "christian":
        return
    x0, z0, x1, z1 = poly.buffer(1.0).bounds
    q = np.stack(np.meshgrid(np.arange(x0, x1, 1.0), np.arange(z0, z1, 1.0)), -1).reshape(-1, 2)
    q = q[shapely.contains_xy(poly.buffer(1.0), *q.T)]
    if len(q) < 20 or len(q) > 20_000:
        return
    try:
        h = np.asarray(st.canopy(q), float)
    except Exception:  # noqa: BLE001 - no lidar: no steeple
        return
    if np.isfinite(h).sum() < 20:
        return
    roof = float(np.nanpercentile(h, 85))
    k = int(np.nanargmax(h))
    high = h > roof + 0.45 * (h[k] - roof)
    # A tree over the roof is wide or stands at the edge; a steeple is a few metres across.
    wide = np.hypot(*(q[high] - q[k]).T)
    if h[k] < max(roof + 5.0, 13.0) or np.percentile(wide, 90) > 5.5 or roof < 3.0:
        return
    p = np.median(q[high & (np.hypot(*(q - q[k]).T) < 5.0)], axis=0)
    y, top = st.y(p), float(h[k]) + 1.0
    edge = ring[1:] - ring[:-1]
    e = edge[np.argmax(np.hypot(*edge.T))]
    f = e / np.hypot(*e)
    half = float(np.clip(math.sqrt(high.sum()) / 2, 1.3, 3.0))
    body = roof + 0.42 * (top - roof)
    st.kit.at, st.kit.lod = tuple(p), 2000.0
    wall = "brick" if _pick(m.id, (("a", 1), ("b", 1))) == "a" else "white"
    st.kit.block(v3(p, y + body / 2), (2 * half, body, 2 * half), f, wall)
    st.kit.block(v3(p, y + body + 0.1), (2 * half + 0.4, 0.25, 2 * half + 0.4), f, "white")
    s = np.array([-f[1], f[0]])
    tip = v3(p, y + top)
    rim = [v3(p + (f * a + s * b) * half * 1.05, y + body + 0.2)
           for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]  # fmt: skip
    for a, b in zip(rim, rim[1:] + rim[:1], strict=True):
        st.kit.lod = 2000.0
        _face(st.kit, a, b, tip, _pick(m.id, (("slate", 3), ("copper", 1))))
    st.kit.tube(tip - UP * 0.2, tip + UP * 1.5, 0.05, 0.05, "galv", 4)
    st.kit.tube(tip + UP * 1.0 - v3(s, 0) * 0.45, tip + UP * 1.0 + v3(s, 0) * 0.45, 0.05, 0.05,
                "galv", 4)  # fmt: skip
    st.count["steeple"] += 1


def _face(kit: Kit, a, b, c, colour: str) -> None:
    from driftmaps.geometry.primitives import MeshData

    n = np.cross(b - a, c - a)
    n /= max(np.linalg.norm(n), 1e-9)
    if n[1] < 0:
        a, b, n = b, a, -n
    kit.flat(MeshData(np.array([a, b, c]), np.tile(n, (3, 1)), np.zeros((3, 2)),
                      np.tile([1.0, 0.0, 0.0], (3, 1)), np.array([0, 1, 2])), colour)  # fmt: skip


def cemetery(st: _Site, m: Landmark, ring: np.ndarray, photo, taken: shapely.Geometry) -> None:
    """Rows of grave stones, where the photo shows more than plain lawn (without a photo:
    everywhere on the grounds)."""
    poly = shapely.Polygon(ring).buffer(0).buffer(-4.0).difference(taken)
    if poly.is_empty or st.count["grave"] >= MAX_STONES:
        return
    box = shapely.minimum_rotated_rectangle(poly)
    c = np.asarray(box.exterior.coords)
    e = max((c[1] - c[0], c[2] - c[1]), key=lambda v: float(np.hypot(*v)))
    f = e / max(np.hypot(*e), 1e-9)
    s = np.array([-f[1], f[0]])
    o = np.array([poly.centroid.x, poly.centroid.y])
    reach = np.hypot(*(c - o).T).max()
    rows, along = np.arange(-reach, reach, 4.2), np.arange(-reach, reach, 1.9)
    q = (o + f * along[None, :, None] + s * rows[:, None, None]).reshape(-1, 2)
    q = q[shapely.contains_xy(poly, *q.T)]
    q = q[st.road.query(q)[0] < 130.0] if len(q) else q
    if not len(q):
        return
    rng = np.random.default_rng(abs(m.id) % 2**32)
    q = q + rng.normal(0, 0.12, q.shape)
    keep = rng.random(len(q)) < 0.72
    if photo is not None:
        keep &= _busy(q, photo)
    q = q[keep][: MAX_STONES - st.count["grave"]]
    if not len(q):
        return
    y = st.ground(q)
    kinds = rng.random(len(q))
    colours = rng.choice(["granite", "granite_dark", "granite_red", "marble", "concrete"], len(q),
                         p=[0.42, 0.2, 0.1, 0.18, 0.1])  # fmt: skip
    st.kit.lod = STONE_LOD_M
    for p, h, k, colour in zip(q, y, kinds, colours, strict=True):
        st.kit.at = tuple(p)
        w, t = 0.55 + 0.5 * (k * 7 % 1), 0.7 + 0.45 * (k * 13 % 1)
        if k < 0.08:  # a tall monument
            st.kit.block(v3(p, h + 0.3), (0.7, 0.7, 0.7), s, colour)
            st.kit.tube(v3(p, h + 0.6), v3(p, h + 2.3), 0.24, 0.13, colour, 4)
        elif k < 0.13:  # a cross
            st.kit.block(v3(p, h + 0.65), (0.16, 1.4, 0.14), s, colour)
            st.kit.block(v3(p, h + 0.95), (0.62, 0.16, 0.14), s, colour)
        else:
            st.kit.block(v3(p, h + 0.06), (w + 0.25, 0.22, 0.42), s, "concrete")
            st.kit.block(v3(p, h + 0.12 + t / 2), (w, t, 0.18), s, colour)
    st.count["grave"] += len(q)
    st.count["cemetery"] += 1


def _busy(q: np.ndarray, photo) -> np.ndarray:
    """Where the photo within 2.5 m of a point is not plain lawn or a tree's crown."""
    d = np.stack(np.meshgrid(np.arange(-2, 2.1, 0.5), np.arange(-2, 2.1, 0.5)), -1).reshape(-1, 2)
    try:
        rgb = photo((q[:, None] + d[None]).reshape(-1, 2))[:, :3].reshape(len(q), len(d), 3)
    except Exception:  # noqa: BLE001 - no photo
        return np.ones(len(q), bool)
    grey = rgb.mean(axis=2)
    mid = np.nanmedian(grey, axis=1)
    spread = np.nanpercentile(grey, 95, axis=1) - mid
    blank = ~np.isfinite(spread)
    # Single stones are easy to miss, so the neighbourhood decides: a used part of the grounds
    # has something bright at one place in five; the free lawn has nothing for many metres.
    seen = (spread > 22.0) & (mid > 55.0)
    near = cKDTree(q).query_ball_point(q, 9.0)
    used = np.array([seen[k].mean() > 0.2 for k in near], bool)
    return blank | seen | (used & (mid > 45.0))


def flag_pole(st: _Site, p: np.ndarray, f: np.ndarray, h: float = 9.0) -> None:
    y, kit = st.y(p), st.kit
    kit.at, kit.lod = tuple(p), 700.0
    kit.tube(v3(p, y - 0.2), v3(p, y + h), 0.06, 0.035, "white", 6)
    kit.tube(v3(p, y + h), v3(p, y + h + 0.12), 0.07, 0.07, "yellow", 6)
    d = np.array([math.sin(math.radians(80.0)), -math.cos(math.radians(80.0))])
    kit.panel(v3(p + d * 0.95, y + h - 0.65), v3(d, 0.0) - UP * 0.12, UP, 1.8, 0.9, "flag")
    kit.hidden(v3(p, y + 1.0), (0.25, 2.2, 0.25), f)
    st.count["flag"] += 1


def _public_flags(st: _Site, items, buildings, blocked) -> None:
    """One flag pole in front of each school, town hall, fire hall, police or post office."""
    if not buildings:
        return
    tree = shapely.STRtree(buildings)
    seen: set[int] = set()
    for m, xz in items:
        area = shapely.Point(xz[0]) if len(xz) < 4 else shapely.Polygon(xz).buffer(0)
        if len(xz) < 4 and m.tags.get("amenity") in ("post_office", "library", "community_centre"):
            continue  # a counter in a shop
        got = [k for k in tree.query(area.buffer(1.0), predicate="intersects")
               if buildings[k].area > 250.0]  # fmt: skip
        if not got:
            continue
        k = max(got, key=lambda i: buildings[i].area)
        if k in seen:
            continue
        seen.add(k)
        c = np.array(buildings[k].centroid.coords[0])
        road = st.road.data[st.road.query(c)[1]]
        wall = np.array(shapely.shortest_line(buildings[k], shapely.Point(road)).coords[0])
        f = road - wall
        far = float(np.hypot(*f))
        if far < 9.0 or far > 160.0:
            continue
        f /= far
        for out in (7.0, 10.0, 5.0, 14.0):
            for off in (4.0, -4.0, 9.0, -9.0):
                p = wall + f * out + np.array([-f[1], f[0]]) * off
                if out < far - 5 and not shapely.contains_xy(blocked, *p):
                    flag_pole(st, p, f)
                    break
            else:
                continue
            break


# -- all of it --------------------------------------------------------------------------------


def without_own(buildings: Sequence, marks: Landmarks | None, projection) -> list:
    """The buildings but those that are a landmark with a shape of its own (a silo, a tank)."""
    if marks is None:
        return list(buildings)
    own = [shapely.Polygon(mark_xz(m, projection)).buffer(0) for m in marks.of(*OWN_SHAPE)
           if len(m.lonlat) >= 4]  # fmt: skip
    if not own:
        return list(buildings)
    tree = shapely.STRtree(own)

    def is_own(b) -> bool:
        p = shapely.Polygon(b.ring).buffer(0)
        return any(p.intersection(own[k]).area > 0.6 * p.area for k in tree.query(p))

    return [b for b in buildings if not is_own(b)]


def street_rest(feats, marks: Landmarks | None):
    """The street features without the hydro lines built here: a transmission line's towers are
    no wooden street poles."""
    if feats is None or marks is None:
        return feats
    mine = {n for m in marks.of("power_line") for n in m.nodes}
    big = {m.id for m in marks.of("power_line")}
    return replace(
        feats, nodes=tuple(n for n in feats.nodes if n.id not in mine or "power" not in n.tags),
        power_lines=tuple(ln for ln in feats.power_lines if ln.id not in big),
    )  # fmt: skip


def mark_xz(m: Landmark, projection) -> np.ndarray:
    """The landmark's points on the plan (AC XZ)."""
    e, n = projection.to_enu(m.lonlat[:, 0], m.lonlat[:, 1])
    return np.stack([np.asarray(e), -np.asarray(n)], 1)


def plan_landmarks(
    marks: Landmarks, projection, *, ground: Heights, road_y: Heights, paved: shapely.Geometry,
    walks: shapely.Geometry, centres: np.ndarray, buildings: Sequence[shapely.Geometry] = (),
    lots: Sequence[shapely.Geometry] = (), canopy: Heights | None = None,
    photo: Callable[[np.ndarray], np.ndarray] | None = None, far_m: float = 1500.0,
    cover: Heights | None = None,
) -> LandmarksBuild:  # fmt: skip
    """Everything of `marks`, built. `centres`: the roads' centre points (XZ); `road_y`: the
    height of road and sidewalk, `cover`: that of their finished meshes, NaN beside them;
    `lots`: other paved ground (driveways, parking lots)."""
    t0 = time.perf_counter()
    out = LandmarksBuild()
    kit = Kit()
    hard = shapely.union(paved, walks)
    shapely.prepare(hard)
    st = _Site(kit, ground, hard, cKDTree(centres), canopy, out.count)
    at = {id(m): mark_xz(m, projection) for m in marks.items}

    def tried(fn, m: Landmark, *args) -> None:
        try:
            fn(st, m, *args)
        except (ValueError, IndexError, FloatingPointError) as e:  # one odd shape
            warnings.warn(f"landmark {m.kind} left out ({e})", stacklevel=2)

    ways = [(at[id(m)], m.tags.get("bridge", "no") != "no", m.nodes) for m in marks.of("rail")]
    nodes = [(at[id(m)][0], dict(m.tags)) for m in marks.of("level_crossing")]
    rails = Rails()
    if ways:
        rails = build_railways(kit, ways, nodes, ground=ground, road_y=road_y, paved=paved,
                               walks=walks, centres=centres, cover=cover)  # fmt: skip
        out.count += rails.count
        st.count = out.count
        st.clear.append(rails.area)
    for name, fn in (("water_tower", water_tower), ("silo", silo), ("tank", tank),
                     ("chimney", chimney), ("mast", mast), ("turbine", turbine),
                     ("floodlight", floodlight)):  # fmt: skip
        for m in marks.of(name):
            p, r = _shape(at[id(m)])
            d = st.near(p)
            if d > (far_m if name != "turbine" else 2 * far_m) or not st.free(p, r + 0.5):
                continue
            kit.at = tuple(p)
            kit.lod = 1200.0 if name in ("silo", "tank") else TALL_LOD_M
            before = sum(map(len, kit.parts.values()))
            tried(fn, m, p, r)
            if sum(map(len, kit.parts.values())) == before:
                continue
            out.count[name] += 1
            st.clear.append(shapely.Point(p).buffer((r or 1.5) + 0.5))
            if d < 60.0:
                w = 2 * max(r, 0.6)
                kit.hidden(v3(p, st.y(p) + 1.5), (w * 0.8, 3.5, w * 0.8), (0.0, -1.0))
    power_lines(st, [(m, at[id(m)]) for m in marks.of("power_line")], marks.supports)
    for m in marks.of("church"):
        if st.near(at[id(m)].mean(axis=0)) < 500.0:
            tried(steeple, m, at[id(m)])
    taken = shapely.union_all([hard.buffer(1.5), *(g.buffer(1.5) for g in (*lots, *buildings))])
    for m in marks.of("cemetery"):
        tried(cemetery, m, at[id(m)], photo, taken)
    blocked = shapely.union_all([hard.buffer(1.0), *(g.buffer(1.0) for g in lots),
                                 *(g.buffer(1.5) for g in buildings), rails.area])  # fmt: skip
    shapely.prepare(blocked)
    _public_flags(st, [(m, at[id(m)]) for m in marks.of("public")], list(buildings), blocked)
    for m in marks.of(*ITEMS):
        p, _ = _shape(at[id(m)])
        if st.near(p) < 200.0 and paved.distance(shapely.Point(p)) > 0.4:
            kit.at, kit.lod = tuple(p), 220.0
            tried(ITEMS[m.kind], m, p)
            out.count[m.kind] += 1
    solid = shapely.union_all(list(buildings)) if len(buildings) else shapely.Polygon()
    for m in marks.of("substation"):
        tried(substation, m, at[id(m)], solid)
    for m in marks.of("platform"):
        tried(platform, m, at[id(m)], rails.tracks)
    for m in marks.of("flag"):
        p = at[id(m)][0]
        if st.near(p) < 250.0 and st.free(p, 0.3):
            flag_pole(st, p, np.array([0.0, -1.0]))
    out.count = Counter(st.count)
    out.keep_clear = shapely.union_all(st.clear) if st.clear else shapely.Polygon()
    out.meshes = kit.meshes()
    out.seconds = round(time.perf_counter() - t0, 1)
    return out


def add_landmarks(scene, build: LandmarksBuild, wall_hidden: int, add, ext: str) -> None:
    """Put the meshes in the scene: `add(mesh, name, material, key, **flags)`."""
    ids = {"hidden": wall_hidden}
    for lm in build.meshes:
        if lm.material not in ids:
            stem = {"track": TRACK, "lattice": LATTICE}.get(lm.material, ATLAS)
            tex = f"{stem}{ext}"
            scene.textures.setdefault(tex, landmark_texture(tex))
            if lm.material == "lattice":
                mat = Material(
                    name="dm_lm_lattice", shader="ksPerPixel", alpha_tested=True,
                    depth_mode=DepthMode.NORMAL,
                    properties=[MaterialProperty(n, a=a) for n, a in (
                        ("ksAmbient", 0.45), ("ksDiffuse", 0.5), ("ksSpecular", 0.1),
                        ("ksSpecularEXP", 10.0), ("ksAlphaRef", 0.5))]
                    + [MaterialProperty("ksEmissive", c=(0.0, 0.0, 0.0))],
                    textures=[TextureMapping("txDiffuse", 0, tex)],
                )  # fmt: skip
            else:
                name = {"track": "dm_lm_track", "bright": "dm_lm_signs"}.get(lm.material,
                                                                             "dm_landmarks")
                mat = ks_per_pixel(name, tex, bright=lm.material == "bright")
            scene.materials.append(mat)
            ids[lm.material] = len(scene.materials) - 1
        key = "scenery_collision" if lm.material == "hidden" else "landmarks"
        add(lm.mesh, lm.name, ids[lm.material], key, **lm.flags)
