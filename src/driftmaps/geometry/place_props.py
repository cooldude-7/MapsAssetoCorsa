"""3D props of the recognized places (`geometry.places`): bus stop signs, shelters and benches,
goals and goal posts, backstops and court fences, tennis nets, basketball hoops and playground
sets. Low-poly boxes and quads on the places atlas (`ac.place_textures`): colour swatches, the
bus stop plate, the chain-link mesh (alpha-tested) and shelter glass (alpha-blended).

Sizes (metres; ASSUMED where no source is given): bus stop plate 0.45 x 0.68 on a 3.0 m
galvanised post, bottom at 2.1 m (Ontario Traffic Manual Book 5 sign mounting height, 1.5-2.5
m; transit plates sit high); shelter 3.6 x 1.5 x 2.3 m with glass back and side panels
(Oakville and Burlington Transit shelters are about this size); bench 1.8 m, seat at 0.45 m;
soccer goals 7.32 x 2.44 (law 1) with a 1.8 m deep net; football uprights 10 m; chain-link
backstops 4.5 m and tennis fences 3.0 m high, posts every 3 m; basketball rims at 3.05 m on a
1.8 x 1.05 board; a playground deck at 1.5 m with a roof, a slide and a two-seat swing.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from driftmaps.ac.place_textures import MESH, SIGN_RECT, TILE_M, swatch_uv
from driftmaps.geometry.primitives import MeshData, box, merge, quad

__all__ = ["PropSet"]

GroundFn = Callable[[np.ndarray], np.ndarray]
UP = np.array([0.0, 1.0, 0.0])


def _heading(fwd: np.ndarray) -> float:
    """Compass heading (deg) of an XZ direction (0 = north = -Z)."""
    return math.degrees(math.atan2(float(fwd[0]), float(-fwd[1])))


def _v3(xz: np.ndarray, y: float) -> np.ndarray:
    return np.array([float(xz[0]), float(y), float(xz[1])])


def _quad4(p: np.ndarray, uv: np.ndarray, double: bool = False) -> MeshData:
    """A quad from 4 points (counter-clockwise seen from its front), flat normal."""
    p = np.asarray(p, float)
    n = np.cross(p[1] - p[0], p[2] - p[0])
    n = n / max(np.linalg.norm(n), 1e-9)
    t = p[1] - p[0]
    t = t / max(np.linalg.norm(t), 1e-9)
    m = MeshData(p, np.tile(n, (4, 1)), np.asarray(uv, float), np.tile(t, (4, 1)),
                 np.array([0, 1, 2, 0, 2, 3]))  # fmt: skip
    if not double:
        return m
    back = MeshData(p[::-1].copy(), np.tile(-n, (4, 1)), np.asarray(uv, float)[::-1].copy(),
                    np.tile(-t, (4, 1)), np.array([0, 1, 2, 0, 2, 3]))  # fmt: skip
    return merge([m, back])


def _flat_uv(m: MeshData, colour: str) -> MeshData:
    m.uvs[:] = swatch_uv(colour)
    return m


class PropSet:
    """Prop meshes by material key: "atlas" (swatches), "sign" (bus stop plates, bright),
    "mesh" (chain link, alpha-tested), "glass" (alpha-blended), "hidden" (collision)."""

    def __init__(self, ground: GroundFn) -> None:
        self.ground = ground
        self.parts: dict[str, list[MeshData]] = {k: [] for k in ("atlas", "sign", "mesh",
                                                                  "glass", "hidden")}  # fmt: skip
        self.count: dict[str, int] = {}

    def _y(self, xz: np.ndarray) -> float:
        h = self.ground(np.asarray(xz, float).reshape(1, 2))
        return float(h[0]) if np.isfinite(h[0]) else 0.0

    def _tally(self, kind: str) -> None:
        self.count[kind] = self.count.get(kind, 0) + 1

    # -- primitives ------------------------------------------------------------------------

    def block(self, c: np.ndarray, size, fwd: np.ndarray, colour: str) -> None:
        """A box centred at 3D `c`, size (across, height, along), `along` on XZ `fwd`."""
        self.parts["atlas"].append(_flat_uv(box(c, size, _heading(fwd)), colour))

    def beam(self, a: np.ndarray, b: np.ndarray, w: float, colour: str) -> None:
        """A square beam `w` thick from 3D point `a` to `b`."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        ln = float(np.linalg.norm(d))
        if ln < 1e-6:
            return
        t = d / ln
        ref = UP if abs(t[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
        s1 = np.cross(t, ref)
        s1 /= np.linalg.norm(s1)
        s2 = np.cross(s1, t)
        h = w / 2
        faces = []
        for e1, e2 in ((s1, s2), (s2, -s1), (-s1, -s2), (-s2, s1)):
            c0, c1 = a + (e1 - e2) * h, a + (e1 + e2) * h
            faces.append(_quad4(np.array([c0, c0 + d, c1 + d, c1]), np.zeros((4, 2))))
        cap = [a + (s1 + s2) * h, a + (s1 - s2) * h, a + (-s1 - s2) * h, a + (-s1 + s2) * h]
        faces.append(_quad4(np.array(cap) + d, np.zeros((4, 2))))
        self.parts["atlas"].append(_flat_uv(merge(faces), colour))

    def post(self, xz: np.ndarray, height: float, w: float, colour: str, y0=None) -> float:
        y = self._y(xz) if y0 is None else y0
        self.beam(_v3(xz, y - 0.2), _v3(xz, y + height), w, colour)
        return y

    def panel(
        self,
        a: np.ndarray,
        b: np.ndarray,
        ya: tuple[float, float],
        yb: tuple[float, float],
        key: str = "mesh",
        tile: float | None = None,
    ) -> None:
        """A vertical double-sided panel between XZ `a` and `b`, from (bottom, top) `ya` at
        `a` to `yb` at `b`, with tiling UVs (`tile` m per repeat)."""
        tile = tile or TILE_M[MESH]
        ln = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
        p = np.array([_v3(a, ya[0]), _v3(b, yb[0]), _v3(b, yb[1]), _v3(a, ya[1])])
        h0, h1 = ya[1] - ya[0], yb[1] - yb[0]
        uv = np.array([[0, h0], [ln, h1], [ln, 0], [0, 0]], float) / tile
        self.parts[key].append(_quad4(p, uv, double=True))

    def hidden(self, c: np.ndarray, size, fwd: np.ndarray) -> None:
        self.parts["hidden"].append(box(c, size, _heading(fwd)))

    # -- parking lots ------------------------------------------------------------------------

    def lot_light(self, xz: np.ndarray, along: np.ndarray, height: float = 9.0) -> None:
        """A parking lot light: a dark steel pole on a concrete base with two box heads on a
        short arm along the row (`along`), lenses down. A hidden box around the base."""
        along = np.asarray(along, float)
        y = self._y(xz)
        self.block(_v3(xz, y + 0.4), (0.5, 0.9, 0.5), along, "concrete")
        self.beam(_v3(xz, y + 0.8), _v3(xz, y + height), 0.14, "dark")
        a, b = np.asarray(xz) - along * 0.9, np.asarray(xz) + along * 0.9
        self.beam(_v3(a, y + height - 0.1), _v3(b, y + height - 0.1), 0.08, "dark")
        for end in (a, b):
            self.block(_v3(end, y + height - 0.1), (0.34, 0.14, 0.62), along, "dark")
            self.block(_v3(end, y + height - 0.18), (0.26, 0.02, 0.5), along, "white")
        self.hidden(_v3(xz, y + 1.0), (0.5, 2.4, 0.5), along)
        self._tally("lot_light")

    def cart_corral(self, mid: np.ndarray, into: np.ndarray, width: float, depth: float) -> None:
        """A cart corral in one stall (centre `mid`, `into` pointing away from the aisle): two
        galvanised tube rails, closed at the back, open to the aisle, a sign over the back."""
        into = np.asarray(into, float)
        side = np.array([-into[1], into[0]])
        y = self._y(mid)
        half, back, front = 0.5 * width - 0.45, 0.5 * depth - 0.5, -0.5 * depth + 0.9
        ends = []
        for s in (-1.0, 1.0):
            p0, p1 = mid + side * s * half + into * front, mid + side * s * half + into * back
            ends.append(p1)
            for h in (0.55, 1.05):
                self.beam(_v3(p0, y + h), _v3(p1, y + h), 0.05, "galv")
            for f in (0.0, 0.5, 1.0):
                self.post(p0 + (p1 - p0) * f, 1.05, 0.05, "galv", y)
            self.hidden(_v3((p0 + p1) / 2, y + 0.55), (0.12, 1.1, back - front), into)
        for h in (0.55, 1.05):
            self.beam(_v3(ends[0], y + h), _v3(ends[1], y + h), 0.05, "galv")
        for e in ends:  # the sign's posts
            self.beam(_v3(e, y + 1.05), _v3(e, y + 2.5), 0.05, "galv")
        self.block(_v3(0.5 * (ends[0] + ends[1]), y + 2.25), (2 * half, 0.5, 0.04), into, "blue")
        self._tally("cart_corral")

    # -- bus stops ---------------------------------------------------------------------------

    def bus_sign(self, xz: np.ndarray, along: np.ndarray, out: np.ndarray) -> None:
        """The pole and a double-faced plate square to the road (`along` the road), flag
        mounted towards the road (-`out`), seen by traffic from both ways."""
        y = self.post(xz, 3.0, 0.06, "galv")
        w, h, y0 = 0.45, 0.68, 2.1
        u0, v0, u1, v1 = SIGN_RECT
        c = np.asarray(xz, float) - out * (w / 2 + 0.04)
        for side in (1.0, -1.0):
            f = along * side
            face = c + f * 0.02
            r = np.array([f[1], 0.0, -f[0]])  # image right seen from the front: up x f
            m = quad(_v3(face, y + y0 + h / 2), r, UP, w, h)
            m.uvs[:, 0] = u0 + m.uvs[:, 0] * (u1 - u0)
            m.uvs[:, 1] = v0 + m.uvs[:, 1] * (v1 - v0)
            self.parts["sign"].append(m)
        self.block(_v3(c, y + y0 + h / 2), (w, h, 0.03), along, "alu")
        self.hidden(_v3(xz, y + 1.0), (0.3, 2.0, 0.3), along)
        self._tally("bus_stop_sign")

    def bench(self, xz: np.ndarray, along: np.ndarray, out: np.ndarray, y=None) -> None:
        """A 1.8 m bench, its back towards `out` (away from the road)."""
        y = self._y(xz) if y is None else y
        c = np.asarray(xz, float)
        self.block(_v3(c, y + 0.44), (1.8, 0.05, 0.42), out, "wood")
        self.block(_v3(c + out * 0.22, y + 0.75), (1.8, 0.35, 0.04), out, "wood")
        for s in (-0.75, 0.75):
            self.block(_v3(c + along * s, y + 0.22), (0.05, 0.44, 0.4), out, "dark")
        self._tally("bench")

    def shelter(self, xz: np.ndarray, along: np.ndarray, out: np.ndarray, bench: bool) -> None:
        """A 3.6 x 1.5 m glass shelter on a concrete pad, open towards the road (-`out`)."""
        c = np.asarray(xz, float)
        L, D, H = 3.6, 1.5, 2.3
        corners = [c + along * sa * L / 2 + out * so * D / 2 for sa in (-1, 1) for so in (-1, 1)]
        ys = [self._y(p) for p in corners]
        y = max(ys)
        self.block(_v3(c, y - 0.1), (L + 0.6, 0.3, D + 0.8), out, "concrete")
        for p in corners:
            self.beam(_v3(p, y), _v3(p, y + H), 0.08, "dark")
        self.block(_v3(c, y + H + 0.05), (L + 0.2, 0.1, D + 0.2), out, "roof")
        back_a, back_b = c - along * L / 2 + out * D / 2, c + along * L / 2 + out * D / 2
        self.panel(back_a, back_b, (y + 0.15, y + 2.1), (y + 0.15, y + 2.1), "glass", 4.0)
        for sa in (-1, 1):
            a = c + along * sa * L / 2 + out * D / 2
            b = c + along * sa * L / 2 - out * (D / 2 - 0.5)
            self.panel(a, b, (y + 0.15, y + 2.1), (y + 0.15, y + 2.1), "glass", 4.0)
        if bench:
            self.bench(c + out * 0.4, along, out, y)
        self.hidden(_v3(c, y + H / 2), (D, H, L), along)
        self._tally("bus_shelter")

    # -- sports ------------------------------------------------------------------------------

    def soccer_goal(self, xz: np.ndarray, into: np.ndarray, width: float, height: float) -> None:
        """Goal posts on the goal line at `xz`, the net behind it (away from `into`)."""
        c = np.asarray(xz, float)
        n = np.array([-into[1], into[0]])
        y = self._y(c)
        a, b = c - n * width / 2, c + n * width / 2
        for p in (a, b):
            self.beam(_v3(p, y - 0.1), _v3(p, y + height), 0.12, "white")
        self.beam(_v3(a, y + height), _v3(b, y + height), 0.12, "white")
        deep, top = 1.8 * height / 2.44, 0.9 * height / 2.44
        ab, bb = a - into * deep, b - into * deep
        at, bt = a - into * top, b - into * top
        self.panel(ab, bb, (y, y + height), (y, y + height), "mesh", 0.3)  # back
        self.parts["mesh"].append(_quad4(np.array([_v3(a, y + height), _v3(b, y + height),
                                                   _v3(bt, y + height), _v3(at, y + height)]),
                                         np.array([[0, 0], [width, 0], [width, top],
                                                   [0, top]]) / 0.3, double=True))  # fmt: skip
        for p, pb in ((a, ab), (b, bb)):
            self.panel(p, pb, (y, y + height), (y, y + height), "mesh", 0.3)
        self._tally("goal")

    def goal_posts(self, xz: np.ndarray, along_line: np.ndarray, width: float, bar: float) -> None:
        """Football H posts: uprights `width` apart to 10 m, crossbar at `bar` (yellow)."""
        c = np.asarray(xz, float)
        y = self._y(c)
        a, b = c - along_line * width / 2, c + along_line * width / 2
        for p in (a, b):
            self.beam(_v3(p, y - 0.1), _v3(p, y + 10.0), 0.1, "yellow")
        self.beam(_v3(a, y + bar), _v3(b, y + bar), 0.12, "yellow")
        self._tally("goal_posts")

    def fence(self, pts: np.ndarray, height: float, closed: bool = False, spacing: float = 3.0):
        """A chain-link fence along the XZ polyline: posts every `spacing`, a top rail."""
        p = np.asarray(pts, float)
        if closed:
            p = np.vstack([p, p[:1]])
        if len(p) < 2:
            return
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] < 1.0:
            return
        n = max(1, int(math.ceil(s[-1] / spacing)))
        st = np.linspace(0, s[-1], n + 1)
        xz = np.stack([np.interp(st, s, p[:, 0]), np.interp(st, s, p[:, 1])], axis=1)
        ys = self.ground(xz)
        ys = np.where(np.isfinite(ys), ys, np.nanmean(ys) if np.isfinite(ys).any() else 0.0)
        for k in range(len(xz)):
            self.beam(_v3(xz[k], ys[k] - 0.2), _v3(xz[k], ys[k] + height), 0.07, "galv")
        for k in range(len(xz) - 1):
            a, b = xz[k], xz[k + 1]
            self.panel(a, b, (ys[k], ys[k] + height), (ys[k + 1], ys[k + 1] + height))
            self.beam(_v3(a, ys[k] + height), _v3(b, ys[k + 1] + height), 0.05, "galv")
        self._tally("fence")

    def backstop(self, home: np.ndarray, b: np.ndarray, radius: float, height: float = 4.5):
        """A chain-link arc behind home plate (away from `b`), 150 degrees wide."""
        a0 = math.atan2(-b[1], -b[0])
        ang = a0 + np.radians(np.linspace(-75, 75, 9))
        pts = home + radius * np.stack([np.cos(ang), np.sin(ang)], axis=1)
        self.fence(pts, height, spacing=radius * math.radians(150) / 8 + 0.01)
        self._tally("backstop")

    def tennis_net(self, xz: np.ndarray, along: np.ndarray, length: float) -> None:
        c = np.asarray(xz, float)
        y = self._y(c)
        a, b = c - along * length / 2, c + along * length / 2
        for p in (a, b):
            self.beam(_v3(p, y - 0.1), _v3(p, y + 1.07), 0.08, "dark")
        self.panel(a, b, (y + 0.02, y + 1.0), (y + 0.02, y + 1.0), "mesh", 0.25)
        self.beam(_v3(a, y + 1.04), _v3(b, y + 1.04), 0.06, "white")
        self._tally("tennis_net")

    def hoop(self, xz: np.ndarray, into: np.ndarray) -> None:
        """A basketball pole at `xz` (behind the end line), board and rim over the court."""
        c = np.asarray(xz, float)
        y = self._y(c)
        self.beam(_v3(c, y - 0.2), _v3(c, y + 3.3), 0.14, "galv")
        board = c + into * 1.0
        self.beam(_v3(c, y + 3.2), _v3(board, y + 3.2), 0.1, "galv")
        self.block(_v3(board, y + 3.42), (1.8, 1.05, 0.04), into, "white")
        rim = board + into * 0.38
        n = np.array([-into[1], into[0]])
        r = 0.23
        ring = [
            rim + r * (math.cos(a) * into + math.sin(a) * n) for a in np.linspace(0, 2 * math.pi, 9)
        ]
        for p, q in zip(ring[:-1], ring[1:], strict=True):
            self.beam(_v3(p, y + 3.05), _v3(q, y + 3.05), 0.025, "orange")
        self._tally("hoop")

    # -- playgrounds -------------------------------------------------------------------------

    def play_structure(self, xz: np.ndarray, fwd: np.ndarray) -> None:
        """A 2.4 m square deck at 1.5 m on four posts, a roof, a slide off the front (`fwd`)
        and a ladder at the back."""
        c = np.asarray(xz, float)
        y = self._y(c)
        side = np.array([-fwd[1], fwd[0]])
        h = 1.2
        for sf in (-1, 1):
            for ss in (-1, 1):
                p = c + fwd * sf * h + side * ss * h
                self.beam(_v3(p, y - 0.2), _v3(p, y + 3.0), 0.12, "green")
        self.block(_v3(c, y + 1.5), (2.5, 0.08, 2.5), fwd, "yellow")
        self.block(_v3(c, y + 3.05), (2.8, 0.12, 2.8), fwd, "red")
        for ss in (-1, 1):  # deck rails
            a, b = c + side * ss * h - fwd * h, c + side * ss * h + fwd * h
            self.beam(_v3(a, y + 2.4), _v3(b, y + 2.4), 0.06, "blue")
        top = c + fwd * h
        foot = c + fwd * (h + 3.2)
        yf = self._y(foot)
        for ss in (-0.35, 0.35):  # slide rails
            self.beam(
                _v3(top + side * ss, y + 1.75), _v3(foot + side * ss, yf + 0.45), 0.08, "yellow"
            )
        w = 0.6
        p = np.array(
            [
                _v3(top - side * w / 2, y + 1.55),
                _v3(top + side * w / 2, y + 1.55),
                _v3(foot + side * w / 2, yf + 0.3),
                _v3(foot - side * w / 2, yf + 0.3),
            ]
        )
        m = _quad4(p, np.zeros((4, 2)), double=True)
        self.parts["atlas"].append(_flat_uv(m, "yellow"))
        back = c - fwd * h
        for ss in (-0.3, 0.3):  # ladder
            self.beam(_v3(back - fwd * 0.8 + side * ss, y - 0.1), _v3(back + side * ss, y + 1.55),
                      0.06, "blue")  # fmt: skip
        for k in range(1, 5):
            t = k / 5
            a = back - fwd * 0.8 * (1 - t)
            self.beam(_v3(a - side * 0.3, y + 1.55 * t), _v3(a + side * 0.3, y + 1.55 * t), 0.04,
                      "dark")  # fmt: skip
        self._tally("play_structure")

    def swings(self, xz: np.ndarray, along: np.ndarray, seats: int = 2) -> None:
        """An A-frame swing set with `seats` seats under a beam along `along`."""
        c = np.asarray(xz, float)
        y = self._y(c)
        L = 1.6 * seats + 0.8
        n = np.array([-along[1], along[0]])
        top = 2.4
        for s in (-1, 1):
            apex = c + along * s * L / 2
            for k in (-1, 1):
                self.beam(_v3(apex + n * k * 0.9, y - 0.1), _v3(apex, y + top), 0.08, "blue")
        self.beam(_v3(c - along * L / 2, y + top), _v3(c + along * L / 2, y + top), 0.1, "red")
        for i in range(seats):
            sx = c + along * (-L / 2 + 0.4 + 1.6 * (i + 0.5))
            for k in (-0.22, 0.22):
                p = sx + along * k
                self.beam(_v3(p, y + 0.5), _v3(p, y + top), 0.02, "dark")
            self.block(_v3(sx, y + 0.48), (0.25, 0.04, 0.5), along, "black")
        self._tally("swings")
