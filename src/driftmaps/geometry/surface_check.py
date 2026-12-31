"""Drive every lane of a built track and look for faults in the road surface.

`check_streets(meshes, streets, area)` drops a plumb line at points along every street, in
every lane, onto the track's own triangles (what the game drives on), and reports

- **gaps**: no road under a wheel;
- **steps**: the road jumps up or down between two points half a metre apart;
- **pokes**: terrain above the road;
- **holes**: around the streets, inside the hidden walls, no ground at all.

`python -m driftmaps.geometry.surface_check TRACK.kn5 acmg_nav.json` checks a finished track
that has a nav file."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = ["Street", "SurfaceReport", "TriangleField", "check_streets", "check_track"]

ROAD = ("1ROAD", "1KERB", "1GRAVEL")
GROUND = ("1GRASS", "1DIRT", "far_grass", "far_dirt")
STEP_M = 0.5  # along the street
JUMP_M = 0.035  # more than this beyond what a 12 % slope gives in one step
SLOPE = 0.12
POKE_M = 0.01
REACH_M = 1.0  # a surface this far from the expected height is another road's
CELL_M = 4.0
SEAM_M = 0.03  # openings narrower than this are seams, not gaps
ISLAND = ("1ROAD_isl", "1GRASS_isl", "1GRASS_blvd", "1KERB_curb")  # raised on purpose
CURB = "1KERB"  # ... and at the edge of a street, where another one joins
ISLAND_REACH_M = 0.8  # its curb


_RING = np.array([[0.0, 0.0]] + [[np.cos(a), np.sin(a)] for a in np.arange(8) * np.pi / 4])


@dataclass
class Street:
    """A centreline (N, 3) with its half width per point."""

    line: np.ndarray
    half_width: np.ndarray
    name: str = ""


@dataclass
class SurfaceReport:
    samples: int = 0
    street_km: float = 0.0
    gaps: list[tuple[float, float, str]] = field(default_factory=list)  # x, z, street
    steps: list[tuple[float, float, float, str]] = field(default_factory=list)  # + height
    pokes: list[tuple[float, float, float, str]] = field(default_factory=list)
    holes: list[tuple[float, float]] = field(default_factory=list)
    ground_samples: int = 0

    @property
    def clean(self) -> bool:
        return not (self.gaps or self.steps or self.pokes or self.holes)

    def summary(self) -> str:
        worst = max((abs(s[2]) for s in self.steps), default=0.0)
        poke = max((p[2] for p in self.pokes), default=0.0)
        where = "; ".join(f"{kind} at " + ", ".join(f"({p[0]:.0f}, {p[1]:.0f})" for p in found[:4])
                          for kind, found in (("gaps", self.gaps), ("steps", self.steps),
                                              ("terrain", self.pokes)) if found)  # fmt: skip
        return (
            f"surface check: {self.samples:,} points on {self.street_km:.1f} km of streets: "
            f"{len(self.gaps)} gaps, {len(self.steps)} steps (worst {worst * 100:.0f} cm), "
            f"{len(self.pokes)} with terrain on the road (worst {poke * 100:.0f} cm); "
            f"{len(self.holes)} holes in {self.ground_samples:,} points beside them"
            + (f"; {where}" if where else "")
        )


class TriangleField:
    """Plumb lines onto a set of triangles."""

    def __init__(self, positions: np.ndarray, triangles: np.ndarray, cell_m: float = CELL_M):
        p = np.asarray(positions, np.float64)
        t = np.asarray(triangles, np.int64).reshape(-1, 3)
        self.a, b, c = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
        self.u, self.v = b - self.a, c - self.a
        det = self.u[:, 0] * self.v[:, 2] - self.u[:, 2] * self.v[:, 0]
        keep = np.abs(det) > 1e-9  # upright faces hold nothing up
        self.a, self.u, self.v, self.det = self.a[keep], self.u[keep], self.v[keep], det[keep]
        b, c = b[keep], c[keep]
        self.cell = cell_m
        xz = np.stack([self.a, b, c])[..., [0, 2]]
        lo = np.floor(xz.min(axis=0) / cell_m).astype(np.int64)
        hi = np.floor(xz.max(axis=0) / cell_m).astype(np.int64)
        n = hi - lo + 1
        count = n[:, 0] * n[:, 1]
        tri = np.repeat(np.arange(len(lo)), count)
        k = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        nz = n[tri, 1]
        key = self._key(lo[tri, 0] + k // nz, lo[tri, 1] + k % nz)
        order = np.argsort(key, kind="stable")
        self.key, self.tri = key[order], tri[order]

    @staticmethod
    def _key(ix: np.ndarray, iz: np.ndarray) -> np.ndarray:
        return (ix + (1 << 24)) * (1 << 26) + (iz + (1 << 24))

    def heights(self, xz: np.ndarray, below: np.ndarray, above_m: float, down_m: float):
        """The highest surface under each point that lies from `down_m` under to `above_m` over
        the height `below`; NaN without one."""
        xz = np.asarray(xz, np.float64).reshape(-1, 2)
        out = np.full(len(xz), -np.inf)
        for s in range(0, len(xz), 50_000):
            q, ref = xz[s : s + 50_000], below[s : s + 50_000]
            c = np.floor(q / self.cell).astype(np.int64)
            key = self._key(c[:, 0], c[:, 1])
            i0 = np.searchsorted(self.key, key, "left")
            n = np.searchsorted(self.key, key, "right") - i0
            pt = np.repeat(np.arange(len(q)), n)
            k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(i0, n)
            t = self.tri[k]
            d = q[pt] - self.a[t][:, [0, 2]]
            u, v, det = self.u[t], self.v[t], self.det[t]
            b1 = (d[:, 0] * v[:, 2] - d[:, 1] * v[:, 0]) / det
            b2 = (u[:, 0] * d[:, 1] - u[:, 2] * d[:, 0]) / det
            e = 1e-5
            y = self.a[t][:, 1] + b1 * u[:, 1] + b2 * v[:, 1]
            ok = (b1 >= -e) & (b2 >= -e) & (b1 + b2 <= 1 + e)
            ok &= (y <= ref[pt] + above_m) & (y >= ref[pt] - down_m)
            np.maximum.at(out, s + pt[ok], y[ok])
        return np.where(np.isfinite(out), out, np.nan)


def _open(fields: Sequence[TriangleField], xz: np.ndarray, y: np.ndarray, reach: float):
    """Which points have no surface under them nor within `SEAM_M`: a real opening. Meshes that
    only touch leave seams under a millimetre wide, which one plumb line in 50,000 finds."""
    out = np.ones(len(xz), bool)
    for dx, dz in ((0.0, 0.0), (SEAM_M, 0.0), (-SEAM_M, 0.0), (0.0, SEAM_M), (0.0, -SEAM_M)):
        i = np.flatnonzero(out)
        for f in fields:
            if len(i):
                out[i] &= ~np.isfinite(f.heights(xz[i] + (dx, dz), y[i], reach, reach))
    return out


def _field(meshes: Sequence[tuple[str, np.ndarray, np.ndarray]], prefixes) -> TriangleField | None:
    pos, tri, base = [], [], 0
    for name, p, t in meshes:
        if name.startswith(prefixes):
            pos.append(np.asarray(p, np.float64))
            tri.append(np.asarray(t, np.int64).reshape(-1, 3) + base)
            base += len(p)
    return TriangleField(np.concatenate(pos), np.concatenate(tri)) if pos else None


def _lanes(st: Street) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """((K, L, 2) points, (K,) heights, tangents) every `STEP_M` in five tracks."""
    p = np.asarray(st.line, np.float64)
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p[:, [0, 2]], axis=0), axis=1))])
    n = max(2, int(d[-1] / STEP_M) + 1)
    s = np.linspace(0.0, d[-1], n)
    c = np.stack([np.interp(s, d, p[:, k]) for k in range(3)], axis=1)
    hw = np.interp(s, d, np.broadcast_to(st.half_width, (len(p),)))
    t = np.gradient(c[:, [0, 2]], axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    left = np.stack([t[:, 1], -t[:, 0]], axis=1)
    lat = np.array([-0.85, -0.45, 0.0, 0.45, 0.85])
    q = c[:, None, [0, 2]] + left[:, None, :] * (lat[None, :] * hw[:, None])[..., None]
    return q, c[:, 1], s


def check_streets(
    meshes: Iterable[tuple[str, np.ndarray, np.ndarray]],
    streets: Sequence[Street],
    inside=None,
    beside=None,
) -> SurfaceReport:
    """`meshes`: (name, positions, triangles) of the track; `inside(xz)`: where streets are
    checked (None: everywhere); `beside`: (K, 3) points (with the street's height near them)
    that must have some ground under them."""
    meshes = list(meshes)
    road, ground = _field(meshes, ROAD), _field(meshes, GROUND)
    islands = _field(meshes, ISLAND)
    curbs = _field(meshes, CURB)
    rep = SurfaceReport()
    if road is None:
        raise ValueError("the track has no road meshes")
    for st in streets:
        if len(st.line) < 2:
            continue
        q, y, s = _lanes(st)
        k, lanes = q.shape[:2]
        flat, ref = q.reshape(-1, 2), np.repeat(y, lanes)
        use = np.ones(len(flat), bool) if inside is None else np.asarray(inside(flat), bool)
        top = road.heights(flat, ref, REACH_M, REACH_M)
        rep.samples += int(use.sum())
        rep.street_km += float(s[-1]) / 1000.0
        miss = np.flatnonzero(use & ~np.isfinite(top))
        whole = [road] if islands is None else [road, islands]  # an island may be grass
        for i in miss[_open(whole, flat[miss], ref[miss], REACH_M)]:
            rep.gaps.append((float(flat[i, 0]), float(flat[i, 1]), st.name))
        if ground is not None:
            g = ground.heights(flat, ref, REACH_M, REACH_M)
            for i in np.flatnonzero(use & np.isfinite(g) & np.isfinite(top) & (g > top + POKE_M)):
                rep.pokes.append((float(flat[i, 0]), float(flat[i, 1]), float(g[i] - top[i]),
                                  st.name))  # fmt: skip
        h, u = top.reshape(k, lanes), use.reshape(k, lanes)
        run = np.linalg.norm(np.diff(q, axis=0), axis=2)
        jump = np.diff(h, axis=0)
        bad = np.abs(jump) > JUMP_M + SLOPE * run
        for i, j in np.argwhere(bad & u[:-1] & u[1:]):
            around = q[i, j] + ISLAND_REACH_M * _RING
            if islands is not None and np.isfinite(
                islands.heights(around, np.full(len(around), y[i]), REACH_M, REACH_M)
            ).any():
                continue
            if curbs is not None and j in (0, lanes - 1):
                on = curbs.heights(q[i : i + 2, j], y[i : i + 2], REACH_M, REACH_M)
                if np.isfinite(on).any():
                    continue
            rep.steps.append((float(q[i, j, 0]), float(q[i, j, 1]), float(jump[i, j]), st.name))
    if beside is not None and len(beside):
        b = np.asarray(beside, np.float64)
        rep.ground_samples = len(b)
        fields = [f for f in (road, ground) if f is not None]
        rep.holes = [(float(x), float(z)) for x, _, z in
                     b[_open(fields, b[:, [0, 2]], b[:, 1], 6.0)]]  # fmt: skip
    return rep


def mesh_list(kn5) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, positions, triangles) of every mesh of a `ac.model.Kn5`."""
    from driftmaps.ac.model import Mesh

    return [
        (n.name, np.asarray(n.positions, np.float64), np.asarray(n.indices).reshape(-1, 3))
        for n in kn5.iter_nodes() if isinstance(n, Mesh)
    ]  # fmt: skip


def check_track(kn5_path: Path, nav_path: Path) -> SurfaceReport:
    """A finished track against its own nav file (half a lane each side of every street)."""
    from driftmaps.ac.kn5 import read_kn5

    nav = json.loads(Path(nav_path).read_text())
    streets = [Street(np.array(e["pts"], np.float64), np.array([2.0]), e["name"])
               for e in nav["edges"]]  # fmt: skip
    return check_streets(mesh_list(read_kn5(kn5_path)), streets)


if __name__ == "__main__":
    report = check_track(Path(sys.argv[1]), Path(sys.argv[2]))
    print(report.summary())
    for kind in ("gaps", "steps", "pokes"):
        for row in getattr(report, kind)[:10]:
            print(" ", kind[:-1], *row)
    sys.exit(0 if report.clean else 1)
