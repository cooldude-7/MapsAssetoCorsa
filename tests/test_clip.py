"""Overlays that leave stray lines beside their polygons (`geometry.clip.only_areas`)."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.geometry import network
from driftmaps.geometry.clip import only_areas
from driftmaps.geometry.network import NetWay, NetworkOptions, build_network
from driftmaps.geometry.road import RoadModel


def test_only_areas_drops_stray_lines_and_leaves_the_rest_alone():
    a, b = shapely.box(0, 0, 9, 9), shapely.box(20, 0, 29, 9)
    line = shapely.LineString([(12, 0), (12, 8)])
    got = only_areas(shapely.GeometryCollection([a, line, b]))
    assert got.geom_type == "MultiPolygon" and got.equals(shapely.MultiPolygon([a, b]))
    # GEOS cannot do this with the line still in it.
    assert shapely.Polygon().intersection(got).is_empty
    assert only_areas(shapely.GeometryCollection([line])).is_empty
    for same in (a, shapely.MultiPolygon([a, b]), shapely.Polygon()):
        assert only_areas(same) is same


def test_a_stray_line_in_the_paved_area_does_not_stop_the_build(monkeypatch):
    """Where every road is paved, the (empty) gravel roads are cut to the paved area: with a
    line left in that, GEOS raised "Unable to determine overlay result geometry dimension"."""
    stray = shapely.LineString([(60.0, 60.0), (66.0, 65.0)])
    monkeypatch.setattr(network, "_cut_noses", lambda medians, _: (medians, stray))
    x = np.arange(-80.0, 81.0)
    model = RoadModel(s=x + 80.0, centre=np.stack([x, 0 * x, 0 * x], 1), half_width=3.5,
                      shoulder=1.0, centre_line=True, bridge=False)  # fmt: skip
    tags = {"highway": "residential", "name": "Main Street"}
    route = np.array([[-80.0, 0], [0, 0], [80, 0]])
    side = np.array([[0.0, 0], [0, 30], [0, 70]])
    net = build_network(
        model, [NetWay(1, (1, 2, 3), route, tags), NetWay(2, (2, 4, 5), side, tags)],
        route_nodes=[1, 2, 3], route_segments={(1, 2), (2, 3)},
        route_highway=["residential"] * len(model), dtm=lambda xz: np.zeros(len(xz)),
        options=NetworkOptions(radius_m=100.0),
    )  # fmt: skip
    assert net.paved.geom_type in ("Polygon", "MultiPolygon") and net.paved.area > 300.0
