"""The build's hook for `geometry.roadside`: gathers what the build knows and plans the strip
beside the road in two steps, fences before the trees (no tree stands in one), grass, brush and
horizon after them.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import shapely
from scipy.spatial import cKDTree

from driftmaps.geometry.roadside import (
    RoadsidePlan,
    Rough,
    brush_cards,
    grass_mats,
    horizon_cards,
    rough_cards,
)
from driftmaps.geometry.roadside_fences import (
    MAIN,
    FenceSite,
    front_yards,
    plan_fences,
    undrawn_outlines,
)
from driftmaps.geometry.walls import corridor_polygon

__all__ = ["RoadsideOptions", "RoadsideStage", "low_points", "roadside_summary", "span_lines"]

log = logging.getLogger(__name__)
GroundFn = Callable[[np.ndarray], np.ndarray]
FENCE_REACH_M = 40.0
LOW_REACH_M = 72.0  # the wood edges `street_trees` dresses stand up to 70 m off
TOWN_M, TOWN_HOUSES = 90.0, 5


@dataclass(frozen=True)
class RoadsideOptions:
    """What the roadside step makes."""

    fences: bool = True
    grass: bool = True
    brush: bool = True
    horizon: bool = True


def low_points(lidar, roads: np.ndarray, reach: float = LOW_REACH_M):
    """(xz, metres above the ground) of the unclassified points 0.12 to 15 m up within `reach`
    of the roads; None without any. To be read before `LidarDetail.street_objects` drops them."""
    loose = getattr(getattr(lidar, "scene", None), "loose", None)
    if not loose or not len(roads):
        return None
    xz = np.concatenate([a for a, _ in loose]).astype(np.float64)
    y = np.concatenate([b for _, b in loose]).astype(np.float64)
    near = np.isfinite(cKDTree(roads).query(xz, distance_upper_bound=reach, workers=-1)[0])
    xz, y = xz[near], y[near]
    h = y - lidar.scene.ground_at(xz)
    ok = np.isfinite(h) & (h > 0.12) & (h < 15.0)
    return (xz[ok], h[ok]) if ok.any() else None


def span_lines(model, spans) -> list[np.ndarray]:
    """The lines (AC XZ) of the guard rails and walls built beside the route
    (`geo.barriers.BarrierSpan`)."""
    xz = model.centre[:, [0, 2]]
    d = np.gradient(xz, axis=0)
    d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
    right = np.stack([-d[:, 1], d[:, 0]], axis=1)
    edge = np.broadcast_to(np.asarray(model.outer, float).reshape(len(xz), -1).max(axis=1), len(xz))
    out = []
    for sp in spans:
        m = (model.s >= sp.s0) & (model.s <= sp.s1)
        if m.sum() > 1:
            off = np.full(m.sum(), abs(sp.offset_m)) if sp.offset_m is not None else edge[m]
            out.append(xz[m] + right[m] * (off * (1.0 if sp.side == "right" else -1.0))[:, None])
    return out


def roadside_summary(st: dict) -> str:
    """The build summary's line."""
    f, g = st.get("fence_m") or {}, st.get("grass") or {}
    kinds = ", ".join(f"{k} {v}" for k, v in f.items() if k not in ("lidar", "osm", "rule"))
    return (
        f"roadside {f.get('lidar', 0)} m of fence by lidar, {f.get('osm', 0)} by OSM, "
        f"{f.get('rule', 0)} by rule ({kinds or 'none'}); {g.get('cards', 0)} clumps of long "
        f"grass, {st.get('brush', 0)} of brush; {st.get('triangles', 0):,} triangles, "
        f"{st.get('seconds', 0)} s"
    )


def _union(parts) -> shapely.Geometry:
    parts = [g for g in parts if g is not None and not g.is_empty]
    return shapely.union_all(parts) if parts else shapely.Polygon()


@dataclass
class RoadsideStage:
    """One build's roadside. `low`: `low_points`; `osm`: `geo.roadside_osm.RoadsideOsm`."""

    low: tuple[np.ndarray, np.ndarray] | None = None
    osm: object | None = None
    options: RoadsideOptions = field(default_factory=RoadsideOptions)
    plan: RoadsidePlan = field(default_factory=RoadsidePlan)
    seconds: float = 0.0
    no_grass: list = field(default_factory=list, repr=False)  # paths, squares, pools, golf
    _base: dict = field(default_factory=dict, repr=False)

    def stats(self) -> dict[str, object]:
        return {**self.plan.stats, "seconds": round(self.seconds, 1)}

    def low_leaves(self, covered) -> Callable[[np.ndarray], np.ndarray] | None:
        """How many points lie 0.5 to 3 m up within 3 m of given spots (`refine_trees`); very
        many where the survey does not reach (`covered`)."""
        if self.low is None:
            return None
        m = (self.low[1] > 0.5) & (self.low[1] < 3.0)
        tree = cKDTree(self.low[0][m])
        return lambda p: np.where(
            covered(p), tree.query_ball_point(p, 3.0, return_length=True), 10**6
        )

    # -- what both steps need -----------------------------------------------------------------

    def _roads(self, geo, net) -> dict[str, np.ndarray]:
        m = geo.model
        ways = getattr(geo.route, "ways", None) or {}
        ids = np.asarray(geo.way_id)
        main = np.zeros(len(m.s), bool)
        if len(ids) == len(m.s):
            kind = {int(i): str((ways.get(int(i)) or {}).get("highway", "")).removesuffix("_link")
                    for i in np.unique(ids)}  # fmt: skip
            main = np.array([kind[int(i)] in MAIN for i in ids], bool)
        urban = np.asarray(geo.urban, bool)
        if len(urban) != len(m.s):
            urban = np.zeros(len(m.s), bool)
        parts = [(m.centre[:, [0, 2]], main, urban)]
        for r in net.side_roads if net is not None else ():
            if r.paved and len(r.model.s) > 1:
                n = len(r.model.s)
                urb = r.urban if r.urban is not None and len(r.urban) == n else np.zeros(n, bool)
                hw = r.highway.removesuffix("_link") in MAIN
                parts.append((r.xz, np.full(n, hw), np.asarray(urb, bool)))
        out: dict[str, list] = {"xz": [], "dir": [], "main": [], "urban": []}
        for xz, a, b in parts:
            xz = np.asarray(xz, float)
            d = np.gradient(xz, axis=0)
            d /= np.maximum(np.hypot(*d.T), 1e-9)[:, None]
            for k, v in zip(out, (xz, d, a, b), strict=True):
                out[k].append(v[::2])
        return {k: np.concatenate(v) for k, v in out.items()}

    def _land(self, projection) -> list[tuple[shapely.Geometry, str]]:
        out = []
        for ring, kind in getattr(self.osm, "land", None) or ():
            if len(ring) < 4:
                continue
            e, n = projection.to_enu(ring[:, 0], ring[:, 1])
            g = shapely.make_valid(shapely.Polygon(np.stack([e, -n], axis=1)))
            if not g.is_empty:
                shapely.prepare(g)
                out.append((g, kind))
        return out

    def _lines(self, projection) -> list[tuple[np.ndarray, dict[str, str]]]:
        out = []
        for line, tags in getattr(self.osm, "lines", None) or ():
            e, n = projection.to_enu(line[:, 0], line[:, 1])
            out.append((np.stack([e, -n], axis=1), tags))
        return out

    # -- the two steps ------------------------------------------------------------------------

    def plan_fences(
        self, geo, net, *, ground: GroundFn, buildings, footprints, driveways, views, places,
        details, lidar, barriers, verge_m: float, photo=None, clear=None,
    ) -> list[shapely.Geometry]:  # fmt: skip
        """Step 1. Returns the fences as thin polygons, for the trees to keep out of.
        `clear`: railways, towers ... where neither fence nor long grass stands."""
        start = time.perf_counter()
        m = geo.model
        paved = corridor_polygon(m, m.outer)
        corridor = corridor_polygon(m, m.outer + verge_m)
        if net is not None and not net.paved.is_empty:
            gravel = net.polygons.get("gravel")  # the shoulders are not in `net.paved`
            paved = _union([paved, net.paved, gravel])
            corridor = corridor.union(net.corridor(verge_m))
        roads = self._roads(geo, net)
        houses = _union([b.polygon for b in buildings] + list(footprints)
                        + ([clear] if clear is not None and not clear.is_empty else []))
        centres = np.array([b.ring.mean(axis=0) for b in buildings]).reshape(-1, 2)
        homes = np.array([b.category == "house" for b in buildings], bool)
        flat, water, drawn = [], [], []
        for p in places.meshes if places is not None else ():
            tri = shapely.polygons(p.mesh.positions[:, [0, 2]][p.mesh.triangles])
            if p.name.startswith(("places_props", "places_fence")):
                continue
            if p.name.startswith("places_water"):
                water += list(tri)
            elif not p.name.startswith("1WALL"):
                flat += list(tri)
        lots = shapely.union_all(np.array(flat), grid_size=0.01) if flat else shapely.Polygon()
        pond = shapely.union_all(np.array(water), grid_size=0.01) if water else shapely.Polygon()
        drawn += [shapely.LineString(b) for b in barriers if len(b) > 1]
        if details is not None:  # the detailed models put up fences of their own
            drawn += list(details.obstacles)
        self._base = {
            "paved": paved, "roads": roads, "solid": houses, "lots": lots, "pond": pond,
            "drives": driveways, "views": views, "centres": centres, "homes": homes,
            "land": self._land(geo.projection),
            "route": geo.near_model.centre[::3, [0, 2]],
            "junctions": net.junction_xz if net is not None else np.zeros((0, 2)),
        }  # fmt: skip
        self.plan.ground, self.plan.corridor = ground, corridor
        if not self.options.fences:
            return []
        tree = cKDTree(centres) if len(centres) else None
        road_tree = cKDTree(roads["xz"])

        def town(p: np.ndarray) -> np.ndarray:
            d, j = road_tree.query(p)
            out = roads["urban"][j] & (d < 60.0)
            if tree is not None:
                out |= tree.query_ball_point(p, TOWN_M, return_length=True) >= TOWN_HOUSES
            return out

        site = FenceSite(
            hard=paved.union(lots), road_xz=roads["xz"], road_dir=roads["dir"],
            road_main=roads["main"], town=town, drives=driveways, solid=houses, views=views,
            junctions=self._base["junctions"], land=self._base["land"],
            drawn=_union(drawn), dense=lidar.covered if lidar is not None else None,
            houses=buildings if details is None else (), photo=photo,
            undrawn=undrawn_outlines(footprints, buildings),
            fronts=front_yards(buildings, getattr(net, "driveways", None) or (), photo),
        )  # fmt: skip
        self.plan.fences, metres = plan_fences(site, self.low, self._lines(geo.projection),
                                               FENCE_REACH_M)  # fmt: skip
        self.plan.stats["fence_m"] = metres
        self.seconds += time.perf_counter() - start
        return self.plan.fence_area()

    def dress(self, trees, *, terrain, photo, landcover, seed: str) -> None:
        """Step 2: long grass, undergrowth and the horizon, after the trees."""
        b, plan = self._base, self.plan
        if not b:
            return
        start = time.perf_counter()
        low = None
        if self.low is not None:
            m = (self.low[1] > 0.15) & (self.low[1] < 1.3)
            low = (self.low[0][m], self.low[1][m])
        keep = _union([b["drives"], b["solid"], b["lots"], b["pond"], *self.no_grass,
                       *plan.fence_area()])  # fmt: skip
        if self.options.grass:
            cards, zone, stats = rough_cards(Rough(
                hard=b["paved"], road_xz=b["roads"]["xz"], road_urban=b["roads"]["urban"],
                keep_off=keep, houses=b["centres"], junctions=b["junctions"],
                views=b["views"], land=b["land"], low=low, photo=photo,
                route_xz=b["route"]), seed)  # fmt: skip
            plan.cards.append(cards)
            plan.stats["grass"] = stats
            if terrain is not None:
                plan.mats = grass_mats(terrain.points, terrain.heights, terrain.normals,
                                       terrain.triangles[terrain.near], zone)  # fmt: skip
        if self.options.brush and trees is not None and len(trees):
            self._brush(trees, keep, seed)
        self.seconds += time.perf_counter() - start
        if self.options.horizon and landcover is not None and plan.ground is not None:
            far = horizon_cards(b["roads"]["xz"], landcover, plan.ground, seed)
            if far is not None:
                plan.cards.append(far)
                plan.stats["horizon"] = len(far)

    def _brush(self, trees, keep: shapely.Geometry, seed: str) -> None:
        from driftmaps.geometry.street_trees import wood_edge

        b = self._base
        idx, out = wood_edge(trees, b["roads"]["xz"])
        blocked = _union([keep, b["paved"].buffer(2.2)])
        shapely.prepare(blocked)

        def allowed(p: np.ndarray) -> np.ndarray:
            return ~shapely.dwithin(blocked, shapely.points(p), 1.2)

        low = None
        if self.low is not None:
            m = (self.low[1] > 0.4) & (self.low[1] < 3.0)
            low = (self.low[0][m], self.low[1][m])
        cards = brush_cards(low, trees.xz[idx], out, allowed, seed)
        if cards is not None:
            self.plan.cards.append(cards)
            self.plan.stats["brush"] = len(cards)
