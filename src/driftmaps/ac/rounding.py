"""Rounded vertex numbers: a KN5 that zips to about half the size, with nothing to see or feel."""

from __future__ import annotations

import numpy as np

from driftmaps.ac.model import Kn5, Mesh

HEIGHT_STEPS = 4096  # per metre, for what a car can touch: 0.25 mm, less than asphalt's grain


def round_vertices(kn5: Kn5) -> Kn5:
    """Round positions to 1 mm (heights of physical meshes to 0.25 mm), normals and tangents to
    1/256 and UVs to 1/4096, in place. Equal vertices stay equal, so no seam opens. Bounding
    spheres grow by as much; the detailed models' levels share theirs, so they are kept."""
    for m in kn5.iter_nodes():
        if not isinstance(m, Mesh):
            continue
        y = m.positions[:, 1].copy()
        for name, step in (("positions", 1024), ("normals", 256), ("tangents", 256),
                           ("uvs", 4096)):  # fmt: skip
            setattr(m, name, (np.round(getattr(m, name) * step) / step).astype(np.float32))
        if m.name[:1].isdigit():
            m.positions[:, 1] = np.round(y * HEIGHT_STEPS) / HEIGHT_STEPS
        if m.bounding_sphere is not None:
            centre, radius = m.bounding_sphere
            m.bounding_sphere = (centre, radius + 0.002)
    return kn5
