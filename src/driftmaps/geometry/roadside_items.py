"""Utility cabinets and fire hydrants seen in street photos (Mapillary map features) or mapped
in OSM, for the furniture step. Only where the data has one near a road that is drawn; nothing
is made up.

A cabinet within `SIGNAL_M` of a traffic signal is the tall grey box that runs it, any other the
low green one of the hydro company.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.street_items import BOX_GREEN, BOX_GREY, HYDRANT, StreetItem

__all__ = ["small_items"]

BEHIND_EDGE_M = 1.0
REACH_M = 12.0  # farther from any drawn pavement it stands on a road that is not drawn
MOVE_M = 6.0  # photographed positions are a few metres off
APART_M = 5.0
SIGNAL_M = 35.0
_KINDS = (("object--junction-box", "box"), ("object--fire-hydrant", HYDRANT))


def small_items(
    projection, ground: Callable[[np.ndarray], np.ndarray], hard: shapely.Geometry, *,
    features: Iterable = (), nodes: Iterable[tuple[float, float, dict[str, str]]] = (),
    signals: np.ndarray | None = None, blocked: shapely.Geometry | None = None,
    centre_xz: np.ndarray | None = None, drawn_m: float = 40.0,
) -> list[StreetItem]:  # fmt: skip
    """`hard`: pavement and sidewalks. `centre_xz`: the route; the furniture step itself draws
    the hydrants within `drawn_m` of it."""
    found: list[tuple[str, float, float, str, str]] = [
        ("box", lon, lat, "osm", "") for lon, lat, tags in nodes
        if tags.get("man_made") == "street_cabinet"]  # fmt: skip
    for f in features:
        kind = next((k for value, k in _KINDS if f.value.startswith(value)), None)
        if kind is not None:
            found.append((kind, f.lon, f.lat, "mapillary", f"mly:{f.id}"))
    if not found or hard.is_empty:
        return []
    e, n = projection.to_enu(np.array([f[1] for f in found]), np.array([f[2] for f in found]))
    xz = np.stack([np.asarray(e, float), -np.asarray(n, float)], axis=1)
    route = cKDTree(centre_xz) if centre_xz is not None and len(centre_xz) else None
    lights = cKDTree(signals) if signals is not None and len(signals) else None
    keep = hard.buffer(BEHIND_EDGE_M, quad_segs=4)
    if blocked is not None and not blocked.is_empty:
        keep = keep.union(blocked.buffer(0.8, quad_segs=2))
    near = xz[[hard.distance(shapely.Point(p)) < REACH_M for p in xz]]
    if not len(near):
        return []
    out: list[StreetItem] = []
    taken: list[tuple[str, np.ndarray]] = []
    for (kind, _, _, source, ref), p in zip(found, xz, strict=True):
        pt = shapely.Point(p)
        if hard.distance(pt) >= REACH_M:
            continue
        if kind == HYDRANT and route is not None and route.query(p)[0] <= drawn_m:
            continue
        if keep.intersects(pt):  # to the nearest free spot
            q = shapely.shortest_line(keep.boundary, pt)
            q = shapely.get_coordinates(q)[0]
            if np.hypot(*(q - p)) > MOVE_M:
                continue
            p = q
        if any(k == kind and np.hypot(*(t - p)) < APART_M for k, t in taken):
            continue
        y = float(ground(p[None])[0])
        if not np.isfinite(y):
            continue
        taken.append((kind, p))
        to = shapely.get_coordinates(shapely.shortest_line(shapely.Point(p), hard))
        to = to[-1] - p
        to = to / max(float(np.hypot(*to)), 1e-9)
        if kind == "box":
            kind = BOX_GREY if lights is not None and lights.query(p)[0] < SIGNAL_M else BOX_GREEN
        out.append(StreetItem(kind, (float(p[0]), y, float(p[1])), (float(to[0]), float(to[1])),
                              source, ref=ref))  # fmt: skip
    return out
