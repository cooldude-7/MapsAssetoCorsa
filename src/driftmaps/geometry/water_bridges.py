"""Free roam: the streets' bridges over water, open underneath.

`area_network` builds a street's bridge as part of the street, on a bank of earth like any
other stretch: right for a culvert, but over a harbour or a river it is a dam. Where such a
bridge crosses the water of the `water.WaterPlan`, `water_decks` gives it a deck as the route's
own bridges have (`bridges`: slab, abutments, piers, parapets with collision), and `open_ground`
takes the street's stretch out of what the terrain stops at, so the banks and the water go
through below."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.road import RoadModel, footprint_polygon, road_columns
from driftmaps.geometry.water import WaterPlan

__all__ = ["WaterDeck", "open_ground", "water_decks"]

MIN_WATER_M = 4.0  # a bridge over less water than this stays a culvert in a bank
MIN_RISE_M = 1.6  # ... and one lower than this above it (the slab is 1 m)
MAX_HALF_M = 16.0
JOIN_M = 2.0  # this much wider than the rest of the bridge: another street joins
BANK_M = 6.0  # ... and the bank stays this far around it
UNDER_M = 0.3  # the ground meets the abutment this far under the road


@dataclass
class WaterDeck:
    """One street with its bridges over water: `model.bridge` flags them, and its outer width
    is the street's with its sidewalks there. `spine`: it is the area's own route, whose deck
    is built with the route's."""

    model: RoadModel
    spine: bool = False

    @property
    def polygon(self) -> shapely.Geometry:
        """What the decks cover."""
        m = self.model
        seg = m.bridge[:-1] & m.bridge[1:]
        return footprint_polygon(road_columns(m, m.outer), road_columns(m, -m.outer), seg)


def _over_water(m: RoadModel, flag: np.ndarray, water: WaterPlan) -> np.ndarray:
    """The runs of `flag` that cross water well below the road."""
    out = np.zeros(len(flag), bool)
    d = np.diff(np.concatenate([[0], flag.astype(np.int8), [0]]))
    xz = m.centre[:, [0, 2]]
    for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True):
        if b - a < 2:
            continue
        wet = shapely.LineString(xz[a:b]).intersection(water.polygon)
        if wet.length < MIN_WATER_M:
            continue
        rise = m.centre[a:b, 1] - water.level_at(xz[a:b])
        if np.isfinite(rise).any() and np.nanmin(rise) >= MIN_RISE_M:
            out[a:b] = True
    return out


def _reach(m: RoadModel, k: np.ndarray, foot: shapely.Geometry) -> np.ndarray:
    """(2, len(k)): how far the street's surfaces reach at stations `k`, left and right."""
    offs = np.arange(0.0, MAX_HALF_M, 0.25)
    left = m.left[k][:, [0, 2]]
    near = foot.intersection(shapely.LineString(m.centre[k][:, [0, 2]]).buffer(MAX_HALF_M))
    shapely.prepare(near)
    out = []
    for side in (1.0, -1.0):
        q = m.centre[k][:, None, [0, 2]] + side * offs[None, :, None] * left[:, None, :]
        on = shapely.contains_xy(near, q[..., 0], q[..., 1])
        on[:, offs <= 1.0] = True
        first_off = np.where(on.all(axis=1), len(offs) - 1, (~on).argmax(axis=1) - 1)
        out.append(offs[first_off] + 0.25)
    return np.array(out)


def _deck(m: RoadModel, flag: np.ndarray, foot: shapely.Geometry, water: WaterPlan):
    """(flag, half width) of a street's deck. On dry ground the bank stays where another street
    joins and at the ends of the street, where the next one goes on."""
    k = np.flatnonzero(flag)
    reach = _reach(m, k, foot)
    typical = np.median(reach, axis=1)[:, None]
    joins = m.s[k[(reach > typical + JOIN_M).any(axis=0)]]
    keep = np.concatenate([joins, m.s[[0, -1]]])
    solid = (np.abs(m.s[:, None] - keep[None, :]) < BANK_M).any(axis=1)
    wet = shapely.dwithin(water.polygon, shapely.points(m.centre[:, [0, 2]]), 2.0)
    flag = _over_water(m, flag & (~solid | wet), water)
    half = m.outer.copy()
    half[k] = np.maximum(half[k], np.minimum(reach, typical + 0.5).max(axis=0))
    return flag, half


def water_decks(net, water: WaterPlan, low_bridges) -> list[WaterDeck]:
    """The bridges over water among the streets of a free roam network. `low_bridges`: the ids
    of the bridge ways built as streets (`AreaNetwork.low_bridges`)."""
    if not len(water) or water.polygon.is_empty:
        return []
    out = []
    flag = np.asarray(net.model.bridge, bool).reshape(-1)
    if flag.any():
        flag = _over_water(net.model, flag, water)
        if flag.any():
            out.append(WaterDeck(dataclasses.replace(net.model, bridge=flag), spine=True))
    ids = np.array(sorted(low_bridges), np.int64)
    for sr in net.side_roads:
        flag = np.isin(np.asarray(sr.way_ids), ids)
        if not flag.any() or len(flag) != len(sr.model):
            continue
        flag = _over_water(sr.model, flag, water)
        if flag.any():
            flag, half = _deck(sr.model, flag, net.footprint, water)
        if not flag.any():
            continue
        m = dataclasses.replace(sr.model, bridge=flag,
                                shoulder=np.maximum(half - sr.model.half_width, 0.0))  # fmt: skip
        out.append(WaterDeck(m))
    return out


def open_ground(ground_args: tuple, decks: list[WaterDeck]) -> tuple:
    """`AreaBuild.terrain`'s arguments for `build_terrain` with the streets on `decks` taken
    out of the hole in the ground, their stations marked as bridge and as wide as the deck."""
    if not decks:
        return ground_args
    stations, left, right, height_fn, options, extra = ground_args
    over = shapely.union_all([d.polygon.buffer(0.3) for d in decks])
    shapely.prepare(over)
    left, right = left.copy(), right.copy()
    bridge = np.array(stations.bridge, bool)
    tree = cKDTree(stations.centre)
    for d in decks:
        k = np.flatnonzero(d.model.bridge)
        far, at = tree.query(d.model.centre[k])
        k, at = k[far < 0.01], at[far < 0.01]
        bridge[at] = True
        left[at] = road_columns(d.model, d.model.outer)[k]
        right[at] = road_columns(d.model, -d.model.outer)[k]
    stations.bridge = bridge
    # Where a deck begins the hole ends straight across the street. The ground there took the
    # height of the nearest outline, the sidewalk's back, and stood up through the road.
    cut = shapely.segmentize(over.boundary.intersection(extra.footprint.buffer(-0.05)), 0.5)
    cut = shapely.get_coordinates(cut)
    road = np.concatenate([d.model.centre for d in decks])
    y = road[cKDTree(road[:, [0, 2]]).query(cut)[1], 1] if len(cut) else np.empty(0)
    cut = np.stack([cut[:, 0], y - UNDER_M, cut[:, 1]], axis=1)
    pts, st = extra.edge_points, extra.stations
    keep = ~shapely.contains_xy(over, pts[:, 0], pts[:, 2])
    keep_st = ~shapely.contains_xy(over, st[:, 0], st[:, 2])
    extra = dataclasses.replace(
        extra, footprint=extra.footprint.difference(over),
        edge_points=np.concatenate([pts[keep], cut]),
        stations=st[keep_st], outer=np.asarray(extra.outer)[keep_st],
    )  # fmt: skip
    return stations, left, right, height_fn, options, extra
