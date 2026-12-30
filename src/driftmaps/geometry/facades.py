"""Shop fronts, awnings, cornices and what the bare walls of large buildings carry.

`geometry.buildings` gives a store walls with a painted storefront band, 5 cm a pixel. Seen from
the curb that reads as one repeated front. On top of it, from `ac.facade_textures`:

- **fronts**: every unit of a storefront (`storefronts.front_units`) gets one of the drawn shop
  fronts, never the same as its neighbour; a building that is one store keeps one front along its
  whole wall. Main streets (rooms over the shop, or no lot in front) draw from the painted wooden
  ones too, plazas from the aluminium ones;
- **awnings** over some of a main street's fronts: real cloth roofs standing out from the wall;
- **cornices** along the top of a flat-roofed main street front, in stone, white or dark, and a
  string course over the shops;
- **windows upstairs** on a shop front, sharper and closer together than the painted band's;
- **bare walls** (`bare_walls`): sides and backs without shops or docks, unless another building
  stands against them: steel service doors with a lamp, downspouts, louvres, meters, a roller door
  at the back of a larger store, and windows upstairs where the wall's own band has none.

Which front or awning a unit gets is ASSUMED (a hash of the building's id: the same on every
build). Visual only: no collision, and nothing lower than 2.3 m stands out more than 12 cm.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import shapely

from driftmaps.ac.building_textures import (
    WINDOW_PERIOD_M,
    WINDOWED,
)
from driftmaps.ac.facade_textures import AWNINGS, DETAILS, FACADE_ATLAS, FRONTS, cell_uv
from driftmaps.geometry.primitives import MeshData, compute_tangents, merge, split
from driftmaps.geometry.storefronts import GROUND_STOREY_M, front_units

if TYPE_CHECKING:
    from driftmaps.ac.scene import Scene
    from driftmaps.geometry.buildings import Building

__all__ = ["add_facades", "bare_walls", "facade_mesh"]

LOD_M = 420.0
CELL_M = 250.0
FRONT_OFF_M = 0.05
AWNING_SHARE = 0.4
AWNING_M = (3.15, 2.62, 1.05, 0.24)  # top, front edge, depth, valance
MAIN_STREET_M = 6.5  # an eave this high: rooms over the shop
DOWNSPOUT_M = 11.0
TOUCH_M = 1.2  # a wall with another building this close in front of it is hidden

_HERITAGE = tuple(n for n, f in FRONTS.items() if f.heritage)
_PLAIN = tuple(n for n, f in FRONTS.items() if not f.heritage)


def _u01(*keys: object) -> float:
    h = hashlib.blake2b("|".join(map(str, ("facade", *keys))).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0**64


class _Quads:
    """Collects textured quads: corners bottom left, bottom right, top right, top left as seen
    from the front."""

    def __init__(self) -> None:
        self.p: list[np.ndarray] = []
        self.uv: list[list[tuple[float, float]]] = []

    def add(self, corners, cell: str, u: tuple[float, float] = (0.0, 1.0),
            v: tuple[float, float] = (0.0, 1.0)) -> None:  # fmt: skip
        u0, u1, v0, v1 = cell_uv(cell)
        ua, ub = u0 + u[0] * (u1 - u0), u0 + u[1] * (u1 - u0)
        va, vb = v0 + v[0] * (v1 - v0), v0 + v[1] * (v1 - v0)
        self.p.append(np.asarray(corners, np.float64))
        self.uv.append([(ua, vb), (ub, vb), (ub, va), (ua, va)])

    def wall(self, xz: np.ndarray, right: np.ndarray, n: np.ndarray, w: float, y0: float,
             y1: float, cell: str, off: float, **kw) -> None:  # fmt: skip
        """An upright quad centred at `xz` on a wall, `off` in front of it."""
        a, b = xz - 0.5 * w * right + off * n, xz + 0.5 * w * right + off * n
        self.add([[a[0], y0, a[1]], [b[0], y0, b[1]], [b[0], y1, b[1]], [a[0], y1, a[1]]], cell,
                 **kw)  # fmt: skip

    def ledge(self, a: np.ndarray, b: np.ndarray, right: np.ndarray, n: np.ndarray, y0: float,
              y1: float, depth: float, cell: str) -> None:  # fmt: skip
        """A box along the wall from `a` to `b` (left to right): front, top, underside, ends."""
        p, q = a + depth * n, b + depth * n
        self.add([[p[0], y0, p[1]], [q[0], y0, q[1]], [q[0], y1, q[1]], [p[0], y1, p[1]]], cell)
        self.add([[p[0], y1, p[1]], [q[0], y1, q[1]], [b[0], y1, b[1]], [a[0], y1, a[1]]], cell)
        self.add([[a[0], y0, a[1]], [b[0], y0, b[1]], [q[0], y0, q[1]], [p[0], y0, p[1]]], cell)
        self.add([[a[0], y0, a[1]], [p[0], y0, p[1]], [p[0], y1, p[1]], [a[0], y1, a[1]]], cell)
        self.add([[q[0], y0, q[1]], [b[0], y0, b[1]], [b[0], y1, b[1]], [q[0], y1, q[1]]], cell)

    def mesh(self) -> MeshData | None:
        if not self.p:
            return None
        p = np.stack(self.p)
        nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)[:, None]
        k = len(p)
        idx = (np.arange(k)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3])[None, :]).reshape(-1)
        return MeshData(p.reshape(-1, 3), np.repeat(nrm, 4, axis=0),
                        np.array(self.uv).reshape(-1, 2), np.tile([1.0, 0.0, 0.0], (4 * k, 1)),
                        idx)  # fmt: skip


def _main_street(b: Building) -> bool:
    return b.eave_h >= MAIN_STREET_M or b.use != "retail" or bool(b.row)


def _fronts(b: Building, q: _Quads) -> None:
    units = front_units(b)
    if not units:
        return
    main = _main_street(b)
    pool = [*_HERITAGE, *_PLAIN[:3]] if main and b.town else list(_PLAIN)
    names = {s[1].get("name") for s in b.shops}
    one = (len(names) == 1 or not names and not main) and len(units) > 1 and b.area_m2 > 600.0
    last = ""
    for k, (i, start, along, n, w) in enumerate(units):
        right = along  # left to right for who stands in front of the wall
        name = pool[int(_u01(b.id, 0 if one else k, "front") * len(pool))]
        if name == last and not one:
            name = pool[(pool.index(name) + 1) % len(pool)]
        last = name
        c = start + 0.5 * w * along
        room = b.eave_h - 0.05
        top = b.ground_y + min(GROUND_STOREY_M, room)
        low = b.ground_y
        if len(b.street_y) == len(b.ring) and b.street_y[i] is not None:
            t = float((c - b.ring[i]) @ along) / np.linalg.norm(
                b.ring[(i + 1) % len(b.ring)] - b.ring[i])  # fmt: skip
            low = b.street_y[i][0] + t * (b.street_y[i][1] - b.street_y[i][0])
        bottom = min(max(low, top - 1.25 * GROUND_STOREY_M), top - 2.4) - 0.04
        q.wall(c, right, n, w - 0.04, bottom, top, name, FRONT_OFF_M)
        if low < bottom - 0.05:  # the sidewalk falls away: a stone base
            q.wall(c, right, n, w - 0.04, low - 0.1, bottom, "trim_stone", FRONT_OFF_M)
        if main and not one and room >= 4.4 and _u01(b.id, k, "awning") < AWNING_SHARE:
            cloths = list(AWNINGS)
            cloth = cloths[int(_u01(b.id, k, "cloth") * len(cloths))]
            _awning(q, c, right, n, 0.88 * w, top - GROUND_STOREY_M, f"awning_{cloth}")
    if b.row:
        _row_tops(b, q)
        return
    if main and b.roof.rise <= 0.0:
        _cornices(b, q)
    # The storeys above: `buildings._walls` leaves the painted band of these walls blank.
    if b.wall_style not in WINDOWED and not b.wall_style.startswith("eifs"):
        return
    ring = np.asarray(b.ring, np.float64)
    kind = ("sash", "sash_dark", "arched")[int(_u01(b.id, "sash") * 3)]
    for i in sorted({u[0] for u in units}):
        d = ring[(i + 1) % len(ring)] - ring[i]
        length = float(np.linalg.norm(d))
        right = d / length
        n = np.array([-right[1], right[0]])
        if b.row:
            continue
        if b.eave_h >= MAIN_STREET_M:
            _upstairs(b, ring[i], right, n, length, q, kind)
        for part in b.levels:  # higher parts whose wall stands on this one
            _part_windows(b, part, ring[i], right, n, length, q)


def _row_tops(b: Building, q: _Quads) -> None:
    """Windows and a cornice for every shop of a row, up to the roof that stands over it."""
    from driftmaps.geometry.buildings import row_pieces

    for level in (b, *b.levels):
        r = np.asarray(level.ring, np.float64)
        for i in range(len(r)):
            d = r[(i + 1) % len(r)] - r[i]
            length = float(np.linalg.norm(d))
            if length < 2.0:
                continue
            right = d / length
            n = np.array([-right[1], right[0]])
            for x0, x1, style in row_pieces(level, r[i], right, length):
                if style is None or x1 - x0 < 1.5:
                    continue
                key = min((float(np.linalg.norm(p - r[i] - x0 * right)), k)
                          for k, (p, _, _) in enumerate(b.row))[1]  # fmt: skip
                a, e = r[i] + x0 * right, r[i] + x1 * right
                covered = any(p.polygon.distance(shapely.Point(0.5 * (a + e))) < 0.5
                              for p in b.levels if p is not level
                              and p.base_y > level.base_y)  # fmt: skip
                if level is not b or b.eave_h >= MAIN_STREET_M:
                    kind = ("sash", "sash_dark", "arched")[int(_u01(b.id, key, "sash") * 3)]
                    _upstairs(level, a, right, n, x1 - x0, q, kind)
                if not covered:
                    cell = _trim(b.id, key)
                    y = level.eave_y
                    q.ledge(a, e, right, n, y - 0.32, y + 0.06, 0.22, cell)
                    q.ledge(a, e, right, n, y - 0.46, y - 0.32, 0.11, cell)


def _part_windows(b: Building, part: Building, a, right, n, length: float, q: _Quads) -> None:
    if part.wall_style not in WINDOWED or part.wall_u0 is None:
        return
    r = np.asarray(part.ring, np.float64)
    for i in range(len(r)):
        d = r[(i + 1) % len(r)] - r[i]
        L = float(np.linalg.norm(d))
        mid = r[i] + 0.5 * d - a
        if L >= 3.0 and d @ right > 0.98 * L and abs(mid @ n) < 0.6 and 0 < mid @ right < length:
            _over_windows(part, i, right, n, L, q,
                          "wide" if _u01(b.id, "sash") < 0.34 else "wide_dark")  # fmt: skip


def _awning(q: _Quads, c, right, n, w: float, y: float, cell: str) -> None:
    top, low, depth, drop = AWNING_M
    a, b = c - 0.5 * w * right + 0.06 * n, c + 0.5 * w * right + 0.06 * n
    p, r = a + depth * n, b + depth * n
    yt, yl = y + top, y + low
    fold = 0.72
    q.add([[p[0], yl, p[1]], [r[0], yl, r[1]], [b[0], yt, b[1]], [a[0], yt, a[1]]], cell,
          v=(0.0, fold))  # fmt: skip
    q.add([[p[0], yl - drop, p[1]], [r[0], yl - drop, r[1]], [r[0], yl, r[1]], [p[0], yl, p[1]]],
          cell, v=(fold, 1.0))  # fmt: skip
    # From below and from inside: the cloth's shaded back.
    q.add([[a[0], yt, a[1]], [b[0], yt, b[1]], [r[0], yl, r[1]], [p[0], yl, p[1]]], cell,
          v=(0.74, 0.96))  # fmt: skip
    q.add([[r[0], yl - drop, r[1]], [p[0], yl - drop, p[1]], [p[0], yl, p[1]], [r[0], yl, r[1]]],
          cell, v=(0.74, 0.96))  # fmt: skip
    for s, e in ((a, p), (r, b)):  # the ends, as slim triangles (a doubled corner)
        hi, lo = (s, e) if s is a else (e, s)
        tri = [[hi[0], yl, hi[1]], [lo[0], yl, lo[1]], [hi[0], yt, hi[1]], [hi[0], yt, hi[1]]]
        for t in (tri, [tri[1], tri[0], tri[2], tri[3]]):
            q.add(t, cell, u=(0.02, 0.04), v=(0.2, 0.6))


_TRIMS = (("trim_stone", 30), ("trim_white", 25), ("trim_cream", 20), ("trim_black", 15),
          ("trim_brown", 10))  # fmt: skip


def _trim(*key: object) -> str:
    u = _u01(*key, "trim")
    for name, share in _TRIMS:
        if u < share / 100.0:
            return name
        u -= share / 100.0
    return _TRIMS[0][0]


def _cornices(b: Building, q: _Quads) -> None:
    ring = np.asarray(b.ring, np.float64)
    cell = _trim(b.id)
    for i in sorted({s[0] for s in front_units(b)}):
        a, e = ring[i], ring[(i + 1) % len(ring)]
        right = (e - a) / float(np.linalg.norm(e - a))
        n = np.array([-right[1], right[0]])
        q.ledge(a, e, right, n, b.eave_y - 0.32, b.eave_y + 0.06, 0.22, cell)
        q.ledge(a, e, right, n, b.eave_y - 0.46, b.eave_y - 0.32, 0.11, cell)
        if b.eave_h >= MAIN_STREET_M:
            y = b.ground_y + GROUND_STOREY_M
            q.ledge(a, e, right, n, y, y + 0.13, 0.12, cell)


def bare_walls(b: Building, others: shapely.STRtree | None, polys: Sequence) -> list[int]:
    """The walls (ring edges of 3 m or more) without shops or docks that can be seen: no other
    building stands within `TOUCH_M` in front of most of them."""
    if not b.use or b.canopy is not None or b.use == "parking" or b.roof.rise > 0.0:
        return []
    ring = np.asarray(b.ring, np.float64)
    d = np.roll(ring, -1, axis=0) - ring
    length = np.linalg.norm(d, axis=1)
    own = [False] * len(ring)
    if b.ground_style:
        own = list(b.ground_edges) if b.ground_edges is not None else [True] * len(ring)
    out = []
    for i in np.flatnonzero(length >= 3.0):
        if own[i]:
            continue
        n = np.array([-d[i][1], d[i][0]]) / length[i]
        if others is not None:
            pts = [ring[i] + t * d[i] + TOUCH_M * n for t in (0.2, 0.5, 0.8)]
            hit = 0
            for p in pts:
                pt = shapely.Point(p)
                hit += any(polys[j].contains(pt) for j in others.query(pt))
            if hit >= 2:
                continue
        out.append(int(i))
    return out


def _bare(b: Building, edges: Sequence[int], q: _Quads) -> None:
    ring = np.asarray(b.ring, np.float64)
    band_windows = b.wall_style in WINDOWED
    plain = b.wall_style.startswith(("eifs", "steel", "precast", "metal_panel")) and (
        b.wall_style != "precast_ribbon")  # fmt: skip
    front = None if b.front_edge is None else b.front_normal
    longest = max(edges, key=lambda i: np.linalg.norm(ring[(i + 1) % len(ring)] - ring[i]),
                  default=None)  # fmt: skip
    dark = b.wall_style.endswith(("charcoal", "umber", "brown"))
    for i in edges:
        a, e = ring[i], ring[(i + 1) % len(ring)]
        length = float(np.linalg.norm(e - a))
        right = (e - a) / length
        n = np.array([-right[1], right[0]])
        back = front is not None and float(front @ n) < -0.5

        def at(s: float, a=a, right=right) -> np.ndarray:
            return a + s * right

        g = b.ground_y
        pipe = "trim_white" if not dark and _u01(b.id, "pipe") < 0.5 else "trim_brown"
        top = b.eave_y - 0.25
        free = _between_windows(b, i, length, band_windows)
        # Downspouts at one end and along long walls.
        count = max(1, round(length / DOWNSPOUT_M))
        for k in range(count):
            s = 0.35 if k == 0 else _take(free, k * length / count)
            if s is None:
                continue
            q.ledge(at(s - 0.05), at(s + 0.05), right, n, b.base_y, top, 0.09, pipe)
            q.ledge(at(s - 0.14), at(s + 0.14), right, n, top, top + 0.22, 0.16, pipe)
        # Service doors with a lamp: always at the back, on some of the sides.
        style = ("door_grey", "door_brown", "door_white")[int(_u01(b.id, "steel") * 3)]
        if length >= 5.0 and (back or _u01(b.id, i, "door") < 0.45):
            near = 1.6 if _u01(b.id, i, "side") < 0.5 else length - 1.6
            for want in (near, 0.5 * length + 2.0)[: 2 if back and length >= 22.0 else 1]:
                s = _take(free, want)
                if s is not None:
                    q.wall(at(s), right, n, 1.0, g - 0.05, g + 2.1, style, 0.04)
                    q.wall(at(s), right, n, 0.36, g + 2.3, g + 2.55, "lamp", 0.1)
        if back and b.use == "retail" and b.area_m2 >= 700.0 and i == longest and length >= 14.0:
            # Over a window of the band, which it covers.
            q.wall(at(_window_near(b, i, length, 0.35 * length)), right, n, 2.8, g - 0.05, g + 2.8,
                   "roller", 0.05)  # fmt: skip
        if length >= 7.0 and _u01(b.id, i, "meters") < 0.4:
            s = _take(free, 0.62 * length)
            if s is not None:
                q.wall(at(s), right, n, 1.3, g + 0.55, g + 1.6, "meters", 0.1)
        if not band_windows:
            for k in range(int(length // 14.0)):
                if _u01(b.id, i, k, "vent") < 0.6:
                    q.wall(at((k + 0.4) * 14.0), right, n, 1.0, g + 2.6, g + 3.3, "louvre", 0.05)
        if plain and b.use in ("retail", "office") and b.eave_h >= MAIN_STREET_M:
            _upstairs(b, a, right, n, length, q, None)


def _between_windows(b: Building, i: int, length: float, windows: bool) -> list[float]:
    """Places along wall `i` (metres) with a metre of wall between the band's windows."""
    if not windows or b.wall_u0 is None or len(b.wall_u0) != len(b.ring):
        return list(np.arange(1.0, length - 0.8, 2.0))
    out = []
    for s in np.arange(-b.wall_u0[i] % WINDOW_PERIOD_M, length - 0.8, WINDOW_PERIOD_M):
        if s >= 0.8:
            out.append(float(s))
    return out


def _window_near(b: Building, i: int, length: float, want: float) -> float:
    if b.wall_u0 is None or len(b.wall_u0) != len(b.ring):
        return want
    first = (0.5 * WINDOW_PERIOD_M - b.wall_u0[i]) % WINDOW_PERIOD_M
    s = first + WINDOW_PERIOD_M * round((want - first) / WINDOW_PERIOD_M)
    return float(np.clip(s, 1.6, length - 1.6))


def _take(free: list[float], want: float) -> float | None:
    """The free place nearest `want`, no longer free."""
    if not free:
        return None
    s = min(free, key=lambda v: abs(v - want))
    free.remove(s)
    return s


def _upstairs(b: Building, a, right, n, length: float, q: _Quads, kind: str | None) -> None:
    """Windows in the storeys above the shops, `kind` (a detail) every 2 to 2.6 m, or panes."""
    from driftmaps.geometry.buildings import _floors

    ys = [float(v) for v in _floors(b)]
    cell = kind or ("wide" if b.wall_style.endswith("charcoal") else "wide_dark")
    w, h = DETAILS[cell][1]
    pitch = 2.0 + 0.6 * _u01(b.id, "pitch") if kind else 4.2
    m = int((length - 0.7) // pitch)
    if m < 1:
        return
    pitch = min(pitch * 1.25, (length - 0.7) / m)
    for lo, hi in zip(ys[:-1], ys[1:], strict=True):
        if (b.ground_style and lo < b.ground_y + GROUND_STOREY_M - 0.1) or hi - lo < 2.2:
            continue
        tall = min(h, 0.62 * (hi - lo))
        y = lo + 0.24 * (hi - lo) + 0.12
        for k in range(m):
            c = a + (0.5 * length + (k - 0.5 * (m - 1)) * pitch) * right
            q.wall(c, right, n, w * tall / h, y, y + tall, cell, 0.04)


def _over_windows(b: Building, i: int, right, n, length: float, q: _Quads, cell: str) -> None:
    """A long front: large windows over the band's own, one per period, which they cover."""
    from driftmaps.geometry.buildings import _floors

    ys = [float(v) for v in _floors(b)]
    first = (0.5 * WINDOW_PERIOD_M - b.wall_u0[i]) % WINDOW_PERIOD_M
    for s in np.arange(first, length - 1.15, WINDOW_PERIOD_M):
        if s < 1.15:
            continue
        for lo, hi in zip(ys[:-1], ys[1:], strict=True):
            if hi - lo >= 2.4:
                q.wall(b.ring[i] + s * right, right, n, 2.2, lo + 0.25 * (hi - lo),
                       lo + 0.79 * (hi - lo), cell, 0.04)  # fmt: skip


def facade_mesh(buildings: Sequence[Building], every: Sequence[Building] | None = None):
    """The fronts and wall details of `buildings`; `every`: all buildings of the map, for the
    walls that touch. None when there is nothing to add."""
    polys = [b.polygon for b in (buildings if every is None else every) if b.canopy is None]
    tree = shapely.STRtree(polys) if polys else None
    q = _Quads()
    for b in buildings:
        if b.canopy is not None or not b.use:
            continue
        _fronts(b, q)
        edges = bare_walls(b, tree, polys)
        if edges:
            _bare(b, edges, q)
    return q.mesh()


def add_facades(scene: Scene, buildings: Sequence[Building]) -> dict[str, int]:
    """Add `facades_<nnn>` (one material, batched per 250 m cell) to `scene`."""
    from driftmaps.ac.facade_textures import facade_texture
    from driftmaps.ac.scene import ks_per_pixel

    out = {"meshes": 0, "vertices": 0}
    cells: dict[tuple[int, int], list[Building]] = {}
    for b in buildings:
        if b.use:
            cells.setdefault(tuple(int(math.floor(v / CELL_M)) for v in b.centroid), []).append(b)
    mat = None
    for ci, key in enumerate(sorted(cells)):
        mesh = facade_mesh(sorted(cells[key], key=lambda b: b.id), buildings)
        if mesh is None:
            continue
        if mat is None:
            scene.textures.setdefault(FACADE_ATLAS, facade_texture())
            scene.materials.append(ks_per_pixel("dm_facades", FACADE_ATLAS))
            mat = len(scene.materials) - 1
        for p, piece in enumerate(split(compute_tangents(merge([mesh])))):
            scene.mesh(piece, f"facades_{ci:03d}" + (f"_{p}" if p else ""), mat, lod_out=LOD_M,
                       cast_shadows=False)  # fmt: skip
            out["meshes"] += 1
        out["vertices"] += mesh.vertex_count
    return out
