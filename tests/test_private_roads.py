"""An estate's private streets are built as streets, a house's driveway is not."""

import numpy as np

from driftmaps.geo.overpass import Way
from driftmaps.geo.private_roads import open_streets
from driftmaps.geometry.network import way_kind


def way(k, nodes, metres, **tags):
    lonlat = np.stack([np.zeros(len(nodes)), np.linspace(0.0, metres, len(nodes)) / 111320], 1)
    return Way(k, tuple(nodes), lonlat, tags)


def test_long_private_roads_that_go_on_from_a_street():
    private = {"highway": "service", "access": "private"}
    ways = [
        way(1, [1, 2, 3], 200, highway="residential"),
        way(2, [3, 4, 5], 160, **private),  # into the estate
        way(3, [4, 6], 90, **private),  # a street of the estate
        way(4, [2, 7], 25, **private),  # a house
        way(5, [2, 8], 90, service="driveway", **private),
        way(6, [9, 10], 300, **private),  # joins nothing that is known
        way(7, [2, 11], 90, highway="service"),
    ]
    out = open_streets(ways)
    assert [way_kind(w.tags) for w in out] == ["road", "road", "road", "driveway", "driveway",
                                               "driveway", "road"]  # fmt: skip
    assert out[1].tags["driftmaps:private"] == "yes" and "access" not in out[1].tags
    assert [w.tags for w in open_streets(out)] == [w.tags for w in out]
