"""Rounded vertex numbers (ac.rounding)."""

from __future__ import annotations

import numpy as np

from driftmaps.ac.kn5 import kn5_to_bytes, read_kn5
from driftmaps.ac.model import Dummy, Kn5, Mesh, Texture
from driftmaps.ac.rounding import round_vertices
from driftmaps.ac.scene import ks_per_pixel
from driftmaps.geometry.primitives import MeshData, compute_tangents, to_kn5_mesh


def _kn5() -> Kn5:
    rng = np.random.default_rng(1)
    p = rng.uniform(-900, 900, (60, 3))
    p[:, 1] /= 100
    meshes = []
    for name in ("1ROAD_c000", "models_near_c000"):
        d = MeshData(p, np.tile([0.0, 1, 0], (60, 1)), rng.uniform(0, 1, (60, 2)),
                     np.zeros((60, 3)), np.arange(60))  # fmt: skip
        c = tuple(p.mean(axis=0))
        r = float(np.linalg.norm(p - c, axis=1).max())
        meshes.append(to_kn5_mesh(compute_tangents(d), name, 0, bounding_sphere=(c, r + 0.001)))
    return Kn5(root=Dummy("t", children=meshes), textures=[Texture("a.png", b"x")],
               materials=[ks_per_pixel("a", "a.png")], version=5, extra=0)  # fmt: skip


def test_rounding_moves_nothing_that_matters_and_keeps_shared_spheres():
    before = [m for m in _kn5().iter_nodes() if isinstance(m, Mesh)]
    kn5 = round_vertices(_kn5())
    after = [m for m in read_kn5(kn5_to_bytes(kn5)).iter_nodes() if isinstance(m, Mesh)]
    for a, b in zip(before, after, strict=True):
        assert np.abs(a.positions - b.positions).max() < 0.0006
        assert np.abs(a.uvs - b.uvs).max() < 0.00015
    road = np.abs(before[0].positions[:, 1] - after[0].positions[:, 1]).max()
    assert road < 0.00015  # heights of what a car touches
    # Levels of detail switch at the same distance only if their spheres stay alike.
    assert after[0].bounding_sphere[0] == after[1].bounding_sphere[0]
