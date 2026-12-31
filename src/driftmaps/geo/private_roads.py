"""Private roads that are streets.

OSM has an estate's or a townhouse complex's own streets as `highway=service, access=private`,
as it has the lane to a farmhouse. A driveway is drawn as a strip that ends at the curb; a street
goes on from a public one, often behind an island, with curbs and a junction of its own. The long
ones that join a public street, and those that join them, are streets: they lose the `access` tag
here, and everything after this builds them like any other service road."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

LEAST_M = 60.0
MARK = "driftmaps:private"
_PRIVATE = ("private", "no")


def _length_m(lonlat: np.ndarray) -> float:
    ll = np.asarray(lonlat, float).reshape(-1, 2)
    d = np.diff(ll, axis=0) * 111_320.0
    d[:, 0] *= np.cos(np.radians(ll[0, 1]))
    return float(np.hypot(*d.T).sum())


def open_streets(ways: Sequence) -> tuple:
    """`ways` (`overpass.Way`) with the private streets among them marked as streets."""
    may, public = {}, set()
    for w in ways:
        t = w.tags
        if t.get("highway") == "service":
            if t.get("access") in _PRIVATE and not t.get("service") and t.get("area") != "yes":
                if _length_m(w.lonlat) >= LEAST_M:
                    may[w.id] = w
        elif t.get("highway") in _STREETS:
            public.update(int(n) for n in w.nodes)
    known, found = public, set()
    while True:
        new = [k for k, w in may.items() if k not in found
               and not known.isdisjoint(int(n) for n in w.nodes)]  # fmt: skip
        if not new:
            break
        found.update(new)
        known = known.union(*(map(int, may[k].nodes) for k in new))
    return tuple(replace(w, tags=_opened(w.tags)) if w.id in found else w for w in ways)


_STREETS = frozenset({"primary", "secondary", "tertiary", "unclassified", "residential",
                      "living_street", "trunk", "primary_link", "secondary_link",
                      "tertiary_link"})  # fmt: skip


def _opened(tags) -> dict[str, str]:
    return {**{k: v for k, v in tags.items() if k != "access"}, MARK: "yes"}
