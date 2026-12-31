"""What the checks look at: the finished meshes, and what the build planned them from."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from driftmaps.ac.model import Kn5, Mesh
from driftmaps.mapcheck import surf


class Tris(Mapping):
    """{mesh name: (T, 3, 3) world triangles} of a KN5 (identity transforms, as every build
    writes them), made when asked for: trees and houses are most of a town and no check of the
    ground needs them."""

    def __init__(self, kn5: Kn5 | Path | str) -> None:
        if not isinstance(kn5, Kn5):
            from driftmaps.ac.kn5 import read_kn5

            kn5 = read_kn5(kn5)
        self._mesh = {n.name: n for n in kn5.iter_nodes() if isinstance(n, Mesh)}

    def __getitem__(self, name: str) -> np.ndarray:
        m = self._mesh[name]
        index = np.asarray(m.indices, np.int64).reshape(-1, 3)
        return np.asarray(m.positions, np.float64)[index]

    def __iter__(self) -> Iterator[str]:
        return iter(self._mesh)

    def __len__(self) -> int:
        return len(self._mesh)


class Ctx:
    """One build: `geo` (`build.TrackGeometry`), `sc` (its scenery) and `tris` (`Tris`)."""

    def __init__(self, geo, sc, tris: Mapping[str, np.ndarray]) -> None:
        self.geo, self.sc, self.tris = geo, sc, tris
        self.net = sc.network
        self.m = geo.model
        self.ctree = cKDTree(self.m.centre[:, [0, 2]])
        self.info: dict[str, dict] = {}  # what a check counted besides its hits, for the tool
        self._kept: dict[tuple, object] = {}

    @property
    def items(self) -> list:
        """Signs, poles, lights ... as planned."""
        return list(self.sc.furniture.items) if self.sc.furniture is not None else []

    def item_xz(self) -> np.ndarray:
        xz = [(i.position[0], i.position[2]) for i in self.items]
        return np.array(xz, np.float64).reshape(-1, 2)

    def pick(self, pattern: str, up_only: bool = True, min_up: float = 0.5):
        """`surf.pick`, kept: several checks look at the same surfaces."""
        key = ("pick", pattern, up_only, min_up)
        if key not in self._kept:
            self._kept[key] = surf.pick(self.tris, pattern, up_only, min_up)
        return self._kept[key]

    def locator(self, pattern: str, up_only: bool = True, cell: float = 2.0,
                min_up: float = 0.5) -> surf.Locator:  # fmt: skip
        key = ("locator", pattern, up_only, cell, min_up)
        if key not in self._kept:
            self._kept[key] = surf.Locator(self.pick(pattern, up_only, min_up)[0], cell=cell)
        return self._kept[key]

    def where(self, xz) -> dict:
        """A place: `s` metres from the start and `off` from the route's centre, and on the map."""
        xz = np.asarray(xz, float)
        d, i = self.ctree.query(xz)
        lon, lat = self.geo.projection.to_lonlat(xz[0], -xz[1])
        return dict(
            s=round(float(self.m.s[i] - self.geo.s_a), 1),
            off=round(float(d), 1),
            ll=f"{float(lat):.6f},{float(lon):.6f}",
            xz=[round(float(xz[0]), 1), round(float(xz[1]), 1)],
        )
