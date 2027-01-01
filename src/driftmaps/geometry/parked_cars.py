"""Parked cars for every build: where they stand, how many there are, and their meshes.

The cars themselves are `geometry.detail.cars`' plain unbranded shapes. This module decides
which driveways, parking stalls and kerbs have one, for the simple and the detailed models
alike, and writes them in two levels of detail.

**Where.** A car stands only where a real one fits with its whole `cars.ROOM`:

- driveways: on the pavement of a built driveway, nose or tail to the garage door, a second one
  behind or beside it where the driveway is long or wide enough. The pavement ends at the
  sidewalk, so no car blocks one;
- parking lots: in the stalls painted by `geometry.places`: where the aerial photo shows a car
  in the stall (and in `PHOTO_EMPTY` of the others), else by chance, fuller near a building.
  Lots have a limit of their own (`MAX_LOT_CARS`), beside the streets' `MAX_PER_KM`;
- the kerb: only on curbed residential streets at least `KERB_MIN_WIDTH_M` wide, on the right in
  the direction of traffic, clear of junctions, driveways, crossings, hydrants and bends
  (`KERB_*`, after the Ontario Highway Traffic Act s. 170 distances), not where OpenStreetMap's
  `parking:` tags forbid it, only beside houses, not across from another parked car on a
  narrow street, and never on the driven route or the free roam lap, where the AI cars drive.

**How many.** The lidar survey saw the real cars of the hour it was flown: they are the only
thing on a driveway or in a stall that is 0.5 to 2.4 m high. Where the survey's points were read
(`SeenCars`), a car stands where one stood, as tall a kind as the points say. That was one hour
(on the Oakville test route 26% of the driveway places and 2% of the stalls were taken; street
photos of the same streets show many more), so the places it saw empty get one too by chance
(`EMPTY`), and places it did not see a little more often (`SHARE`). Both are chosen by eye to
match the photos, not measured. Colours and kinds are drawn by chance (new-car sales, ASSUMED),
and never the same pair twice within `ALIKE_M`, nor the same colour side by side.

**Cost.** At most `MAX_PER_KM` cars per km of street; when there are more, chance picks, with the
ones beside the driven route `ROUTE_WEIGHT` times as likely to stay. Up to
`NEAR_M` a car is `detail.fine_car`, about 1,400 triangles, beyond it `cars.build_car` with 300
up to `FAR_M`; one farther than `REACH_M` from every place the player can drive has only that. All
meshes of a cell share one bounding sphere, so the two swap at the same moment.

**Collision.** The hidden walls keep the player within a few metres of the roads. Only a car
that reaches into that corridor gets a hidden box to hit (`1WALL_parked_<nnn>`).

`data/acmg_parked.json` lists the cars (`detail.cars` module notes).
"""

from __future__ import annotations

import functools
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy.spatial import cKDTree

from driftmaps.ac.model import Texture
from driftmaps.ac.model_textures import (
    PARTS,
    SWATCHES,
    TILES,
    _paint_tile,
    swatch_uv,
    tile_uv,
)
from driftmaps.ac.scene import HIDDEN_WALL_FLAGS, Scene
from driftmaps.ac.textures import kn5_texture
from driftmaps.geometry.buildings import _u01
from driftmaps.geometry.detail import cars as C
from driftmaps.geometry.detail.fine_car import fine_car
from driftmaps.geometry.detail.kit import PARTS as PARTS_MATERIAL
from driftmaps.geometry.primitives import MeshData, merge

__all__ = ["CAR_TEXTURE", "KerbStreet", "ParkedCars", "SeenCars", "plan_parked"]

SHARE = {"driveway": 0.42, "second": 0.15, "lot": 0.35, "street": 0.22}
EMPTY = {"driveway": 0.32, "second": 0.1, "lot": 0.3, "street": 0.22}  # the survey saw no car
TAGGED = 2.0  # times the kerb share where OpenStreetMap says people park there
MAX_PER_KM = 16.0  # cars per km of street
ROUTE_M, ROUTE_WEIGHT = 120.0, 4.0
MIN_CARS = 60  # a short track may have this many
MAX_CARS = 1200
CELL_M = 80.0
NEAR_M = 230.0  # from the middle of the cell: 170 m or more from every car in it
FAR_M = 700.0
MESH_CARS = 24  # in one mesh: KN5 counts a mesh's vertices in 16 bits
REACH_M = 45.0
LOT_M = 600.0  # stalls this close to a built road (a free roam map builds few of them)
MAX_LOT_CARS = 1500  # in all the lots of a map
PHOTO_EMPTY = 0.1  # of the stalls the photo shows empty get a car all the same
DOOR_M = 60.0  # stalls nearer a building than this are fuller, farther ones emptier
ALIKE_M = 22.0
NEXT_M = 14.0  # as far as the next house's driveway
GARAGE_GAP_M = 0.4
BEHIND_M = 0.9  # between two cars on one driveway
TREE_M = 0.7  # a trunk this close to a car's room: no car

KERB_CLASSES = ("residential", "living_street")
KERB_MIN_WIDTH_M = 6.9  # leaves 4.8 m beside a parked car
KERB_GAP_M = 0.2  # tyre to curb
KERB_JUNCTION_M = 18.0  # from the middle of a junction: 9 m from the crossing street's edge
KERB_DRIVEWAY_M = 1.2  # beside a driveway's mouth
KERB_HYDRANT_M = 3.5
KERB_POST_M = 9.0  # stop signs and signals
KERB_STEP_M = 7.0
KERB_BEND_DEG = 7.0  # over a car's length
KERB_HOME_M = 25.0  # nobody parks where nobody lives
KERB_ACROSS_M = 14.0  # to a car at the other kerb, so there is always a way past both ...
KERB_BOTH_WIDTH_M = 9.4  # ... unless the street is this wide

CAR_TEXTURE = "dm_cars.dds"
CAR_MATERIAL = "dm_cars"
SEEN_LOW, SEEN_HIGH = 0.5, 2.4  # metres above the ground: a car's body and roof
SEEN_SHARE = 0.6  # of the car's middle must have points
_NONE = shapely.Polygon()


# --------------------------------------------------------------------------------------------
# What the lidar survey saw
# --------------------------------------------------------------------------------------------


class SeenCars:
    """The unclassified lidar points at car height, to ask whether a car stood somewhere."""

    def __init__(self, xz: np.ndarray, h: np.ndarray,
                 covered: Callable[[np.ndarray], np.ndarray]) -> None:  # fmt: skip
        self.h = np.asarray(h, np.float64)
        self.covered = covered
        self.tree = cKDTree(np.asarray(xz, np.float64).reshape(-1, 2))

    @classmethod
    def from_scene(cls, scene, roads: np.ndarray, reach_m: float = 100.0) -> SeenCars | None:
        """From a `lidar_detail.LidarScene` that still has its unclassified points."""
        from driftmaps.geometry.lidar_detail import _cell_ids

        if not scene.loose or not len(roads):
            return None
        near = cKDTree(np.asarray(roads, np.float64))
        out = []
        for xz, y in scene.loose:
            xz = np.asarray(xz, np.float64)
            m = np.isfinite(near.query(xz, distance_upper_bound=reach_m, workers=-1)[0])
            h = np.asarray(y, np.float64)[m] - scene.ground_at(xz[m])
            with np.errstate(invalid="ignore"):
                ok = (h > SEEN_LOW) & (h < 4.0)
            out.append(np.column_stack([xz[m][ok], h[ok]]))
        p = np.concatenate(out)
        have = scene.cov_id

        def covered(q: np.ndarray) -> np.ndarray:
            ids = _cell_ids(np.asarray(q, np.float64).reshape(-1, 2), 4.0)
            if not len(have):
                return np.zeros(len(ids), bool)
            return have[np.minimum(np.searchsorted(have, ids), len(have) - 1)] == ids

        return cls(p[:, :2], p[:, 2], covered)

    def at(self, xz: np.ndarray, heading_deg: float) -> tuple[bool, float] | None:
        """(a car stood there, its height), or None where the survey did not look."""
        if not self.covered(xz)[0]:
            return None
        h = math.radians(heading_deg)
        f, r = np.array([math.sin(h), -math.cos(h)]), np.array([math.cos(h), math.sin(h)])
        grid = np.array([xz + a * f + b * r for a in np.linspace(-1.7, 1.7, 6)
                         for b in (-0.55, 0.0, 0.55)])  # fmt: skip
        hits = self.tree.query_ball_point(grid, 0.6)
        idx = sorted({i for near in hits for i in near})
        if not idx:
            return False, 0.0
        tall = self.h[idx]
        low = tall < SEEN_HIGH
        full = np.mean([any(self.h[i] < SEEN_HIGH for i in near) for near in hits])
        # A shed, hedge or tree fills the space above a car too.
        if full < SEEN_SHARE or np.mean(low) < 0.7:
            return False, 0.0
        return True, float(np.percentile(tall[low], 95))


# --------------------------------------------------------------------------------------------
# Where they stand
# --------------------------------------------------------------------------------------------


@dataclass
class KerbStreet:
    """One curbed street with its centre line, for cars at its kerb."""

    key: str
    xz: np.ndarray  # (N, 2)
    half_width: np.ndarray  # (N,) to the curb
    y: np.ndarray  # (N,) height of the centre line
    highway: str
    oneway: int = 0  # 1 along `xz`, -1 against it
    parking: dict[int, bool] = field(default_factory=dict)  # OSM: right 1, left -1: allowed?


def tagged_parking(tags) -> dict[int, bool]:
    """What OSM's `parking:<side>` (or the older `parking:lane:<side>`) says, by side."""
    out = {}
    for side, sign in (("both", 0), ("right", 1), ("left", -1)):
        v = tags.get(f"parking:{side}") or tags.get(f"parking:lane:{side}")
        if v:
            for k in (sign,) if sign else (1, -1):
                out[k] = v not in ("no", "no_parking", "no_stopping", "no_standing", "separate")
    return out


def _kinds_for(height: float) -> tuple:
    """The kinds as tall as the survey's points: the roof is seen a little low or high."""
    if height <= 0:
        return C._KIND_SHARE
    if height < 1.52:
        names = ("sedan", "hatchback")
    elif height < 1.82:
        names = ("suv", "minivan")
    else:
        names = ("pickup", "minivan")
    return tuple((n, w) for n, w in C._KIND_SHARE if n in names)


class _Planner:
    def __init__(self, seed: object, seen: SeenCars | None) -> None:
        self.seed, self.seen = seed, seen
        self.out: list[C.Spot] = []
        self.rooms: list[shapely.Polygon] = []
        self.grid: dict[tuple[int, int], list[int]] = {}
        self.stats: Counter = Counter()
        self.seen_ids: set[tuple] = set()  # places where the survey saw a car
        self.keys: list[tuple] = []  # of `out`

    def _near(self, xz: np.ndarray, r: float) -> list[int]:
        a, b = math.floor(xz[0] / 25.0), math.floor(xz[1] / 25.0)
        ids = [i for u in (-1, 0, 1) for v in (-1, 0, 1) for i in self.grid.get((a + u, b + v), ())]
        return [i for i in ids if math.hypot(self.out[i].x - xz[0], self.out[i].z - xz[1]) < r]

    def wanted(self, xz: np.ndarray, heading: float, kind: str, factor: float, key: tuple,
               place: str) -> float | None:  # fmt: skip
        """The height of the car that stood there (0: unknown), or None for no car."""
        got = self.seen.at(xz, heading) if self.seen is not None else None
        if got is not None:
            self.stats[f"{place} places surveyed"] += 1
            self.stats[f"{place} cars surveyed"] += got[0]
            if got[0]:
                self.seen_ids.add(key)
                return got[1]
        share = factor * (SHARE if got is None else EMPTY)[kind]
        return 0.0 if _u01(self.seed, *key, "parked") < share else None

    def place(self, xz: np.ndarray, heading: float, key: tuple, place: str, height: float,
              ground, fits: Callable[[shapely.Polygon], bool]) -> bool:  # fmt: skip
        """Stand a car there if one fits; tries smaller kinds and other colours."""
        k = (self.seed, *key)
        alike = {(self.out[i].kind, self.out[i].colour) for i in self._near(xz, ALIKE_M)}
        close = [self.rooms[i] for i in self._near(xz, 8.0)]
        next_to = 4.0 if place == "lot" else NEXT_M
        taken = {self.out[i].colour for i in self._near(xz, next_to)}
        for n in range(8):
            table = _kinds_for(height) if n < 5 else (("sedan", 1), ("hatchback", 1))
            kind = C._pick(table, _u01(*k, "kind", n))
            colour = C._pick(C.COLOURS, _u01(*k, "colour", n))
            if (kind, colour) in alike or colour in taken:
                continue
            room = C.room_polygon(xz, heading, kind)
            if any(room.intersects(o) for o in close) or not fits(room):
                continue
            s = C._settle(xz, heading, kind, ground)
            if s is None:
                self.stats["uneven ground"] += 1
                return False
            self.grid.setdefault((math.floor(xz[0] / 25.0), math.floor(xz[1] / 25.0)),
                                 []).append(len(self.out))  # fmt: skip
            self.out.append(C.Spot(float(xz[0]), s[0], float(xz[1]), heading % 360.0, s[1], s[2],
                                   kind, colour, place))  # fmt: skip
            self.rooms.append(room)
            self.keys.append(key)
            return True
        return False


def _driveway_cars(p: _Planner, driveways: Sequence, avoid: shapely.Geometry, ground) -> None:
    """Cars on `network.Driveway`s, from the house end outwards."""
    for d in driveways:
        path = np.asarray(d.path, np.float64)
        if len(path) < 2 or d.polygon.is_empty or getattr(d, "source", "") == "lot":
            continue
        shapely.prepare(d.polygon)
        key = (round(float(d.mouth[0]), 1), round(float(d.mouth[1]), 1))
        line = shapely.LineString(path[::-1])  # from the house to the road

        def fits(room: shapely.Polygon, poly=d.polygon) -> bool:
            return poly.contains(room.buffer(-0.15)) and not avoid.intersects(room)

        def places(t: float, poly=d.polygon, line=line):
            """The middles of the car places across the driveway `t` m from the house."""
            c = np.asarray(line.interpolate(t).coords[0])
            a = np.asarray(line.interpolate(max(t - 1.5, 0.0)).coords[0])
            b = np.asarray(line.interpolate(t + 1.5).coords[0])
            out = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)  # towards the road
            side = np.array([-out[1], out[0]])
            cut = poly.intersection(shapely.LineString([c - 6.0 * side, c + 6.0 * side]))
            if cut.is_empty:
                return [], 0.0
            s = (shapely.get_coordinates(cut) - c) @ side
            width, mid = float(np.ptp(s)), 0.5 * float(s.min() + s.max())
            for lanes in (((mid - width / 4), (mid + width / 4)), (mid,)):
                xz = [c + off * side for off in lanes]
                h = C.heading_of(-out)
                if (len(lanes) == 1 or width >= 4.4) and all(
                    fits(C.room_polygon(q, h, "sedan")) for q in xz
                ):
                    return xz, h
            return [], 0.0

        t = GARAGE_GAP_M + 1.1 * _u01(p.seed, *key, "gap") + C.ROOM["suv"][0] / 2
        for row in range(2):
            mids, h = places(t)
            while not mids and t + 2.4 < line.length and row == 0:  # clear of the house corner
                t += 0.4
                mids, h = places(t)
            for i, xz in enumerate(mids):
                k = (*key, row, i)
                height = p.wanted(xz, h, "driveway" if row == 0 else "second",
                                  0.8 if len(mids) > 1 else 1.0, k, "driveway")  # fmt: skip
                if height is None:
                    continue
                turned = 0.0 if _u01(p.seed, *k, "in") < 0.8 else 180.0
                skew = 2.0 * (_u01(p.seed, *k, "skew") - 0.5)
                p.place(xz, h + turned + skew, k, "driveway", height, ground, fits)
            t += C.ROOM["suv"][0] + BEHIND_M
            if not mids or t + 2.0 > line.length:
                break


def _lot_cars(p: _Planner, stalls: Sequence[shapely.Polygon], avoid: shapely.Geometry,
              ground, photo: Sequence[bool | None] = (),
              doors: shapely.Geometry | None = None) -> None:  # fmt: skip
    """Cars in painted stalls (base, tip, tip, base: the aisle side first). `photo`: per stall,
    whether the aerial photo shows a car there (None: not known): then a car stands where one
    stood, and in `PHOTO_EMPTY` of the others. Without it by chance, fuller within `DOOR_M` of
    a building (`doors`), as near a shop's door, and towards one end of a lot."""

    def fits(room: shapely.Polygon) -> bool:
        return not avoid.intersects(room)

    near = np.ones(len(stalls))
    if doors is not None and not doors.is_empty and len(stalls):
        mid = shapely.centroid(np.asarray(stalls, object))
        near = np.clip(1.7 - shapely.distance(mid, doors) / DOOR_M, 0.5, 1.5)
    for i, st in enumerate(stalls):
        q = np.asarray(st.exterior.coords)[:4]
        c = q.mean(axis=0)
        key = ("stall", round(float(c[0]), 1), round(float(c[1]), 1))
        d = 0.5 * (q[1] + q[2]) - 0.5 * (q[0] + q[3])
        depth = max(float(np.hypot(*d)), 1e-9)
        d /= depth
        h = C.heading_of(d)
        wave = 0.5 + 0.5 * math.sin(c[0] / 23.0 + 1.7 * math.sin(c[1] / 31.0))
        shown = photo[i] if i < len(photo) else None
        if shown is None:
            height = p.wanted(c, h, "lot", (0.45 + 1.1 * wave) * float(near[i]), key, "lot")
        else:  # the photo's cars; the lidar tells how tall, where it saw the same car
            p.stats["lot places in the photo"] += 1
            p.stats["lot cars in the photo"] += bool(shown)
            got = p.seen.at(c, h) if p.seen is not None else None
            height = got[1] if got is not None and got[0] else 0.0
            if not shown and _u01(p.seed, *key, "parked") >= PHOTO_EMPTY:
                height = None
        if height is None:
            continue
        turned = 0.0 if _u01(p.seed, *key, "in") < 0.82 else 180.0
        xz = c + d * float(np.clip(0.5 * (depth - 5.0) - 0.15, -0.3, 0.25))
        p.place(xz, h + turned + 2.0 * (_u01(p.seed, *key, "skew") - 0.5), key, "lot", height,
                ground, fits)  # fmt: skip


def _kerb_cars(p: _Planner, streets: Sequence[KerbStreet], asphalt: shapely.Geometry,
               keep_off: shapely.Geometry, homes: shapely.Geometry) -> None:  # fmt: skip
    """Cars on the right-hand kerb of residential streets. `keep_off`: everything they must
    leave free (junctions, driveway mouths, hydrants, posts, crossings, the driven route);
    `homes`: the houses."""
    shapely.prepare(homes)
    half = C.ROOM["suv"][1] / 2
    for st in streets:
        if st.highway not in KERB_CLASSES or len(st.xz) < 3:
            continue
        xz, hw = np.asarray(st.xz, np.float64), np.asarray(st.half_width, np.float64)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
        tree, heights = cKDTree(xz), np.asarray(st.y, np.float64)

        def ground(q: np.ndarray, tree=tree, y=heights) -> np.ndarray:
            return y[tree.query(q)[1]]

        def fits(room: shapely.Polygon) -> bool:
            return asphalt.contains(room.buffer(-0.1)) and not keep_off.intersects(room)

        sides = (1, -1) if not st.oneway else (int(np.sign(st.oneway)),)
        ts = np.arange(KERB_STEP_M, s[-1] - KERB_STEP_M / 2, KERB_STEP_M)
        first = [_u01(p.seed, st.key, int(t // 42), "side") < 0.5 for t in ts]  # changes sides
        for t, sign in ((t, sg) for t, f in zip(ts, first, strict=True)
                        for sg in (sides if f else sides[::-1])):  # fmt: skip
            allowed = st.parking.get(sign)
            if allowed is False:
                continue
            c, a, b = (np.array([np.interp(v, s, xz[:, 0]), np.interp(v, s, xz[:, 1])])
                       for v in (t, t - 2.5, t + 2.5))  # fmt: skip
            w = float(np.interp(t, s, hw))
            if 2 * w < KERB_MIN_WIDTH_M:
                continue
            turn = abs((C.heading_of(b - c) - C.heading_of(c - a) + 180.0) % 360.0 - 180.0)
            if turn > KERB_BEND_DEG:
                continue
            f = sign * (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
            right = np.array([-f[1], f[0]])
            q = c + right * (w - KERB_GAP_M - half + 0.1)
            key = ("kerb", st.key, int(sign), int(t))
            h = C.heading_of(f)
            if not fits(C.room_polygon(q, h, "suv")) or not shapely.dwithin(
                homes, shapely.Point(q), KERB_HOME_M
            ):
                continue
            if 2 * w < KERB_BOTH_WIDTH_M and any(
                math.cos(math.radians(p.out[i].heading_deg - h)) < 0
                for i in p._near(q, KERB_ACROSS_M) if p.out[i].place == "street"
            ):  # fmt: skip
                continue
            height = p.wanted(q, h, "street", TAGGED if allowed else 1.0, key, "street")
            if height is not None:
                p.place(q, h + 1.5 * (_u01(p.seed, *key, "skew") - 0.5), key, "street",
                        height, ground, fits)  # fmt: skip


@dataclass
class ParkedCars:
    """The parked cars of one build (`plan_parked`); `finish` fixes them, `add` writes them."""

    spots: list[C.Spot] = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)
    reachable: shapely.Geometry = field(default=_NONE, repr=False)  # where the player can drive
    single: bool = False  # one near mesh per car, so a script can hide each alone
    meshes: list[tuple[str, MeshData, dict]] = field(default_factory=list, repr=False)

    def finish(self, trunks: np.ndarray | None = None,
               fences: Sequence[shapely.Geometry] = ()) -> None:  # fmt: skip
        """Drop the cars a tree was planted on or a fence runs through and make the meshes."""
        if len(fences) and self.spots:
            tree = shapely.STRtree(list(fences))
            keep = [not len(tree.query(s.footprint(), predicate="intersects"))
                    for s in self.spots]  # fmt: skip
            self.stats["in a fence"] = keep.count(False)
            self.spots = [s for s, k in zip(self.spots, keep, strict=True) if k]
        if trunks is not None and len(trunks) and self.spots:
            tree = shapely.STRtree(shapely.points(np.asarray(trunks, np.float64)))
            keep = [not len(tree.query(s.footprint(), predicate="dwithin", distance=TREE_M))
                    for s in self.spots]  # fmt: skip
            self.stats["under a tree"] = keep.count(False)
            self.spots = [s for s, k in zip(self.spots, keep, strict=True) if k]
        self.meshes = self._make()

    def _make(self) -> list[tuple[str, MeshData, dict]]:
        cells: dict[tuple[int, int], list[C.Spot]] = {}
        for s in self.spots:
            key = (math.floor(s.x / CELL_M), math.floor(s.z / CELL_M))
            cells.setdefault(key, []).append(s)
        near_zone = self.reachable.buffer(REACH_M, quad_segs=2)
        for zone in (near_zone, self.reachable):
            shapely.prepare(zone)
        out: list[tuple[str, MeshData, dict]] = []
        n = 0
        for cell, key in enumerate(sorted(cells)):
            cars = cells[key]
            c = np.array([[s.x, s.y + 0.8, s.z] for s in cars])
            mid = 0.5 * (c.min(axis=0) + c.max(axis=0))
            r = float(np.linalg.norm(c - mid, axis=1).max()) + 3.6
            sphere = (tuple(float(v) for v in mid), r)
            full = [s for s in cars if near_zone.intersects(shapely.Point(s.x, s.z))]
            step = 1 if self.single else MESH_CARS
            groups = [full[k : k + step] for k in range(0, len(full), step)]
            for g in groups:
                name = f"{C.MESH_PREFIX}{n:04d}"
                n += 1
                for s in g:
                    s.mesh = name
                out.append((name, merge([_near_mesh(s) for s in g]),
                            {"lod_out": NEAR_M, "bounding_sphere": sphere}))  # fmt: skip
            far = f"{C.FAR_PREFIX}{cell:03d}"
            simple = [s for s in cars if s not in full]
            for tag, some, lod_in in (("a", full, NEAR_M), ("b", simple, 0.0)):
                if some:
                    out.append((far + tag, merge([_far_mesh(s) for s in some]),
                                {"lod_in": lod_in, "lod_out": FAR_M, "bounding_sphere": sphere,
                                 "cast_shadows": False}))  # fmt: skip
                    for s in some:
                        s.mesh = s.mesh or far + tag
            hit = [s for s in cars if self.reachable.intersects(s.footprint())]
            self.stats["cars to hit"] += len(hit)
            if hit:
                out.append((f"{C.WALL_PREFIX}{cell:03d}", merge([C.collision_box(s) for s in hit]),
                            dict(HIDDEN_WALL_FLAGS)))  # fmt: skip
        return out

    def add(self, scene: Scene, hidden: int, add: Callable[..., None]) -> None:
        """Texture, material and meshes; `add(mesh, name, material, key, **flags)`."""
        if not self.meshes:
            return
        scene.textures.setdefault(CAR_TEXTURE, car_texture())
        paint = scene.material(CAR_MATERIAL, CAR_TEXTURE)
        for p in scene.materials[paint].properties:  # paint and glass catch a little light
            if p.name == "ksSpecular":
                p.a = 0.25
            elif p.name == "ksSpecularEXP":
                p.a = 45.0
        for name, mesh, flags in self.meshes:
            wall = name.startswith(C.WALL_PREFIX)
            add(mesh, name, hidden if wall else paint,
                "scenery_collision" if wall else "parked cars", **flags)  # fmt: skip

    def write_data(self, data_dir: Path) -> None:
        """data/acmg_parked.json (`detail.cars` module notes)."""
        text = json.dumps(C.parked_json(self.spots), separators=(",", ":"))
        (Path(data_dir) / C.PARKED_FILE).write_text(text + "\n", encoding="utf-8", newline="\n")

    def summary(self) -> dict:
        by = Counter(s.place for s in self.spots)
        tri = sum(m.triangle_count for n, m, _ in self.meshes if not n.startswith(C.WALL_PREFIX))
        return {
            "cars": len(self.spots), **{k: by.get(k, 0) for k in ("driveway", "lot", "street")},
            "kinds": dict(Counter(s.kind for s in self.spots).most_common()),
            "colours": dict(Counter(s.colour.removeprefix("car_") for s in self.spots)
                            .most_common()),
            "triangles": tri, "meshes": len(self.meshes),
            **{k: int(v) for k, v in sorted(self.stats.items())},
        }  # fmt: skip


def summary_line(st: dict) -> str:
    """One line for the build's summary."""
    seen = ""
    if st.get("lot places in the photo"):
        seen = (f" (the photo shows {st.get('lot cars in the photo', 0)} cars in "
                f"{st['lot places in the photo']} stalls)")  # fmt: skip
    return (
        f"parked   {st['cars']} cars: {st['driveway']} on driveways, {st['lot']} in lots{seen}, "
        f"{st['street']} at the kerb; {st.get('cars to hit', 0)} can be hit; "
        f"{st['triangles']:,} triangles, {st['meshes']} meshes"
    )


def plan_parked(*, seed: object, driveways: Sequence, stalls: Sequence[shapely.Polygon],
                streets: Sequence[KerbStreet], roads_xz: np.ndarray, street_km: float,
                homes: shapely.Geometry, solid: shapely.Geometry, no_parking: shapely.Geometry,
                asphalt: shapely.Geometry,
                kerb_keep_off: shapely.Geometry, ground, reachable: shapely.Geometry,
                seen: SeenCars | None = None, route_xz: np.ndarray | None = None,
                stall_photo: Sequence[bool | None] = ()
                ) -> ParkedCars:  # fmt: skip
    """Stand the cars. `homes`: buildings; `solid`: those and posts; `no_parking`: roads and
    sidewalks (for cars on driveways and in lots); `asphalt`: the streets' own pavement;
    `kerb_keep_off`: see `_kerb_cars`; `reachable`: the ground inside the hidden walls;
    `ground(xz)`: the top of the driveways, lots and terrain; `roads_xz`: points along all
    streets, `route_xz`: along the driven route (None: every street counts the same)."""
    p = _Planner(seed, seen)
    avoid = shapely.union(solid, no_parking)
    for g in (avoid, asphalt, kerb_keep_off):
        shapely.prepare(g)
    roads = cKDTree(np.asarray(roads_xz, np.float64))
    _driveway_cars(p, driveways, avoid, ground)
    mids = np.array([s.centroid.coords[0] for s in stalls]).reshape(-1, 2)
    near = roads.query(mids)[0] < LOT_M if len(mids) else ()
    photo = list(stall_photo) if len(stall_photo) == len(stalls) else [None] * len(stalls)
    first = len(p.out)
    _lot_cars(p, [s for s, k in zip(stalls, near, strict=True) if k], avoid, ground,
              [v for v, k in zip(photo, near, strict=True) if k], homes)  # fmt: skip
    # The lots have a limit of their own (a plaza's cars are what makes it one), so they never
    # push the driveways' cars out; chance picks which stay when there are more.
    lot = list(range(first, len(p.out)))
    if len(lot) > MAX_LOT_CARS:
        u = np.array([_u01(seed, *p.keys[i], "stays") for i in lot])
        gone = {lot[i] for i in np.argsort(u, kind="stable")[MAX_LOT_CARS:].tolist()}
        p.stats["lot cars over the limit"] = len(gone)
        keep = [i for i in range(len(p.out)) if i not in gone]
        p.out, p.keys = [p.out[i] for i in keep], [p.keys[i] for i in keep]
        p.rooms = [p.rooms[i] for i in keep]
        p.grid = {}
        for i, s in enumerate(p.out):
            p.grid.setdefault((math.floor(s.x / 25.0), math.floor(s.z / 25.0)), []).append(i)
    lots = {p.keys[i] for i in range(first, len(p.out))}
    _kerb_cars(p, streets, asphalt, kerb_keep_off, homes)
    most = int(np.clip(MAX_PER_KM * street_km, MIN_CARS, MAX_CARS))
    # The lots' cars used to come out of the streets' limit, about a fifth of it: the
    # driveways and kerbs keep what they had then, no more.
    most += len(lots) - min(len(lots), most // 5)
    if len(p.out) > most:
        # Weighted sampling: u^(1/w), the largest stay. What the survey saw goes last.
        w = np.array([1e6 if k in lots else 3.0 if k in p.seen_ids else 1.0 for k in p.keys])
        if route_xz is not None and len(route_xz):
            at = np.array([[s.x, s.z] for s in p.out])
            w[cKDTree(route_xz).query(at)[0] < ROUTE_M] *= ROUTE_WEIGHT
        u = np.array([_u01(seed, *k, "stays") for k in p.keys])
        keep = sorted(np.argsort(-(u ** (1.0 / w)), kind="stable")[:most].tolist())
        p.stats["over the limit"] = len(p.out) - most
        p.out = [p.out[i] for i in keep]
    return ParkedCars(p.out, p.stats, reachable)


def for_build(geo, sc, ground, reachable: shapely.Geometry, seed: object, *,
              walks: Sequence[MeshData | None] = (), seen: SeenCars | None = None,
              lap_lonlat: np.ndarray | None = None, single: bool = False
              ) -> ParkedCars:  # fmt: skip
    """`plan_parked` for `build.build_track`: `geo` its TrackGeometry, `sc` its scenery with the
    network, buildings, furniture and places done, `reachable` the hidden walls' corridor,
    `walks` the route's sidewalks, `lap_lonlat` the free roam lap the AI drives."""
    from driftmaps.geometry.street_items import HYDRANT, SIGN_STOP, SIGNAL_TRAFFIC
    from driftmaps.geometry.walls import corridor_polygon

    m, net = geo.model, sc.network
    walks = [*walks, *(p.mesh for p in net.urban_pieces if p.name.startswith(
        ("1ROAD_sw_net", "1ROAD_pt_net")))]  # fmt: skip
    flat = [shapely.polygons(w.positions[:, [0, 2]][w.triangles]) for w in walks if w is not None]
    walk = shapely.union_all(np.concatenate(flat), grid_size=0.01) if flat else _NONE
    road = shapely.union_all([corridor_polygon(m, m.outer), net.paved, walk.buffer(0.25)])
    items = sc.furniture.items if sc.furniture is not None else ()
    posts = {id(i): (float(i.position[0]), float(i.position[2])) for i in items}
    blds = [b.polygon for b in sc.buildings]
    if sc.details is not None:
        blds.append(sc.details._porch_area())
    solid = shapely.union_all([*blds, *(shapely.Point(p).buffer(0.5) for p in posts.values())])
    lots = [p.mesh for p in (sc.places.meshes if sc.places is not None else ())
            if p.name.startswith(("places_asphalt", "places_gravel", "1ROAD_places"))]  # fmt: skip
    drives = [p.mesh for p in sc.pieces if "_dw" in p.name]
    on = C.pavement_height([p for p in (*drives, *lots) if p is not None], ground)

    route = corridor_polygon(m, m.half_width)  # the AI cars' road
    off = [route, junction_zone([j.xz for j in net.junctions], [j.radius for j in net.junctions]),
           *(shapely.Point(rb.centre).buffer(rb.zone_r + 12.0) for rb in net.roundabouts),
           *net.islands, *(_mouth(d) for d in net.driveways)]  # fmt: skip
    if lap_lonlat is not None:
        en = geo.projection.to_xy(lap_lonlat)
        off.append(shapely.LineString(np.stack([en[:, 0], -en[:, 1]], axis=1)).buffer(8.0))
    for i in items:
        r = (KERB_HYDRANT_M if i.kind == HYDRANT
             else KERB_POST_M if i.kind in (SIGN_STOP, SIGNAL_TRAFFIC) else 0.0)  # fmt: skip
        if r:
            off.append(shapely.Point(posts[id(i)]).buffer(r + 2.5))
    streets = []
    for sr in net.side_roads:
        curbed = sr.paved and sr.urban is not None and bool(np.all(sr.urban))
        if curbed and len(sr.model) >= 3:
            c = sr.model.centre
            key = f"{int(sr.way_ids[0]) if len(sr.way_ids) else sr.index}/{sr.index}"
            streets.append(KerbStreet(key, c[:, [0, 2]], np.asarray(sr.model.half_width), c[:, 1],
                                      sr.highway, int(sr.oneway),
                                      tagged_parking(sr.tags or {})))  # fmt: skip
    km = (float(m.s[-1]) + sum(sr.length for sr in net.side_roads)) / 1000.0
    out = plan_parked(
        seed=seed, driveways=net.driveways, streets=streets,
        stalls=sc.places.stall_rects if sc.places is not None else (),
        roads_xz=np.concatenate([m.centre[:, [0, 2]], *(sr.xz for sr in net.side_roads)])[::2],
        street_km=km, homes=shapely.union_all(blds), solid=solid, no_parking=road,
        asphalt=net.polygons.get("asphalt", _NONE), kerb_keep_off=shapely.union_all(off),
        ground=on, reachable=reachable, seen=seen,
        route_xz=m.centre[:, [0, 2]] if lap_lonlat is None else None,
        stall_photo=getattr(sc.places, "stall_cars", ()) if sc.places is not None else (),
    )  # fmt: skip
    out.single = single
    return out


def _mouth(d) -> shapely.Geometry:
    """The road in front of a `network.Driveway`, which its cars need."""
    n = np.asarray(d.normal, np.float64)
    at, side = np.asarray(d.mouth, np.float64), np.array([-n[1], n[0]])
    q = shapely.get_coordinates(d.polygon) - at
    q = q[np.hypot(*q.T) < 14.0]
    if not len(q):
        return shapely.Point(at).buffer(4.0)
    a, b = float((q @ side).min()) - KERB_DRIVEWAY_M, float((q @ side).max()) + KERB_DRIVEWAY_M
    return shapely.Polygon([at + s * side + t * n for s, t in ((a, -4), (b, -4), (b, 2), (a, 2))])


def junction_zone(xz: Iterable[np.ndarray], radius: Iterable[float]) -> shapely.Geometry:
    """Where no car may stand at the kerb around junctions (`KERB_JUNCTION_M`)."""
    discs = [shapely.Point(c).buffer(max(KERB_JUNCTION_M, r + 9.0), quad_segs=6)
             for c, r in zip(xz, radius, strict=True)]  # fmt: skip
    return shapely.union_all(discs) if discs else _NONE


# --------------------------------------------------------------------------------------------
# Meshes
# --------------------------------------------------------------------------------------------

_USED = (*(n for n in SWATCHES if n.startswith("car_")), "tire", "underbody", "glass", "chrome",
         "tail", "trim_black", "white", "black")  # fmt: skip
_CELL, _COLS, _TEX_W, _TEX_H = 16, 8, 256, 128


def _swatch_at(name: str) -> tuple[int, int]:
    k = _USED.index(name)
    return 128 + (k % _COLS) * _CELL, (k // _COLS) * _CELL


@functools.lru_cache(maxsize=1)
def car_texture() -> Texture:
    """`CAR_TEXTURE`: the car colours and the wheel of the parts atlas on a small one of
    their own, so a simple track does not carry the whole atlas."""
    img = Image.new("RGB", (_TEX_W, _TEX_H), (28, 28, 29))
    _, _, w, h = TILES["wheel"]
    img.paste(_paint_tile("wheel", w, h, np.random.default_rng(7)), (16, 16))
    for n in _USED:
        x, y = _swatch_at(n)
        img.paste(SWATCHES[n], (x, y, x + _CELL, y + _CELL))
    return kn5_texture(CAR_TEXTURE, img, "BC1")


def _own_uvs(uvs: np.ndarray) -> np.ndarray:
    """Coordinates on the parts atlas -> on `CAR_TEXTURE`."""
    uvs = np.asarray(uvs, np.float64)
    at = np.array([swatch_uv(n) for n in _USED])
    d, k = cKDTree(at).query(uvs)
    to = np.array([_swatch_at(n) for n in _USED], np.float64) + _CELL / 2
    out = to[k] / (_TEX_W, _TEX_H)
    u0, v0, _, _ = tile_uv("wheel")
    wheel = d > 1e-6
    out[wheel] = ((uvs[wheel] - (u0, v0)) * PARTS + 16.5) / (_TEX_W, _TEX_H)
    return out


@functools.lru_cache(maxsize=256)
def _model(kind: str, colour: str, far: bool) -> MeshData:
    m = (C.build_car if far else fine_car)(kind, colour).mesh(PARTS_MATERIAL)
    return MeshData(m.positions, m.normals, _own_uvs(m.uvs), m.tangents, m.indices)


def _placed(s: C.Spot, far: bool) -> MeshData:
    m, r = _model(s.kind, s.colour, far), s.rotation()
    return MeshData(m.positions @ r + (s.x, s.y, s.z), m.normals @ r, m.uvs, m.tangents @ r,
                    m.indices)  # fmt: skip


def _near_mesh(s: C.Spot) -> MeshData:
    return _placed(s, False)


def _far_mesh(s: C.Spot) -> MeshData:
    return _placed(s, True)
