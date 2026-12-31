"""Download Oakville and Burlington once, so that later builds there don't wait.

Everything goes into the builds' own download cache under the names the builds look for: it all
lies on fixed grids (photo blocks, laser-scan octree nodes, height blocks, Mapillary tiles), so
a later build finds it whatever its route is. The area is `geo.town_area.near_roads` (75 m around
the roads); each kind of data adds what a build reads beyond that:

- photos: 0.2 m near the roads, 0.4 and 0.8 m to 150 m from them, 2.4 and 4.8 m to 1.5 km;
- laser scans: octree level 3 to about 115 m from the roads, level 2 to about 200 m, and all
  points on the roads and right beside them (the curbs);
- heights: the ground to 1.5 km, treetops and roofs to about 200 m;
- signs: Mapillary's map features and photo places.

What a build asks per route instead (roads, house outlines, sidewalks) is small and stays with the
build. The four kinds download side by side (`Lane`), as they come from different servers. A file
already there is skipped, so stopping and going on costs nothing; one that fails is tried again
in later rounds. While a build runs the downloads wait. Windows is asked to stay awake meanwhile.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import queue
import shutil
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely

from driftmaps.geo.town_area import AREA_NAME, near_roads
from driftmaps.geometry.curb_scan import LEVEL as ALL_POINTS

__all__ = ["AheadManager", "Item", "Lane", "height_lane", "lanes", "photo_lane", "scan_lane",
           "sign_lane", "stay_awake"]  # fmt: skip

log = logging.getLogger(__name__)

CLOSE_M = 40.0  # for the scans; `near_roads` has 75 m in it already
WIDE_M = 130.0
FAR_M = 1500.0  # `TerrainOptions.far_m`
PHOTO_MB = {0.2: 2.9, 0.4: 3.8, 0.8: 4.6, 2.4: 0.45, 4.8: 0.12}  # per block, measured
ROADSIDE_M = 55.0  # so much of the 75 m in `near_roads` needs no curbs
SCAN_MB_KM2 = 170.0  # measured: 55 of it is not by the roads
TOTAL_GB = 40.0  # shown before the start
CONTENT = 2  # 2: every point by the roads. What was complete before that lacks
MORE_GB = 10.0  # ... this much
HEIGHT_MB = 1.05  # a block of 512 x 512 heights
SIGN_MB = 0.02
SPARE_GB = 5.0  # disk space left alone
WAITS_S = (0.0, 20.0, 60.0, 300.0, 600.0, 900.0, 1800.0)  # before each round
STATE_FILE = "ahead.json"


@dataclass
class Item:
    mb: float
    have: Callable[[], bool]
    get: Callable[[], None]  # raises when it did not arrive


@dataclass
class Lane:
    """One kind of data: `plan` lists its items (it may need the network), `threads` at once."""

    name: str
    plan: Callable[[], list[Item]]
    threads: int = 1
    guess_mb: float = 0.0  # until the plan is there
    todo_mb: float = 0.0
    done_mb: float = 0.0
    got_mb: float = 0.0  # of it downloaded now, for the time left
    missing: int = 0  # items that never arrived
    planned: bool = False
    ended: bool = False
    began: float = field(default_factory=time.monotonic)


# -- what to download --------------------------------------------------------------------------


def _metres(area: shapely.Geometry):
    from driftmaps.geo.project import LocalProjection

    c = area.centroid
    return LocalProjection(c.y, c.x)


def _grown(area: shapely.Geometry, by_m: float) -> shapely.Geometry:
    """A lon/lat area grown by `by_m`, in lon/lat."""
    if by_m <= 0:
        return area
    p = _metres(area)
    xy = shapely.transform(area, p.to_xy)
    return shapely.transform(xy.buffer(by_m, quad_segs=2).simplify(5.0), p.from_xy)


def _cells(area: shapely.Geometry, dx: float, dy: float) -> list[tuple[int, int]]:
    """(column, row) of the grid cells of `dx` x `dy` meeting the area, the fullest first."""
    x0, y0, x1, y1 = area.bounds
    i, j = np.meshgrid(np.arange(math.floor(x0 / dx), math.floor(x1 / dx) + 1),
                       np.arange(math.floor(y0 / dy), math.floor(y1 / dy) + 1))  # fmt: skip
    i, j = i.ravel(), j.ravel()
    boxes = shapely.box(i * dx, j * dy, (i + 1) * dx, (j + 1) * dy)
    shapely.prepare(area)
    hit = np.flatnonzero(shapely.intersects(area, boxes))
    size = shapely.area(shapely.intersection(area, boxes[hit]))
    hit = hit[np.argsort(-size, kind="stable")]
    return list(zip(i[hit].tolist(), j[hit].tolist(), strict=True))


def photo_lane(cache_dir: Path, area: shapely.Geometry, source=None) -> Lane:
    from driftmaps.geo.aerial import AerialSource, to_mercator
    from driftmaps.geometry.aerial_ground import BLOCK_LEVELS, AerialGround

    src = source or AerialSource(cache_dir, retries=0)

    def item(level: float, i: int, j: int) -> Item:
        px, e = AerialGround.block_px(level), AerialGround._extent(level)
        box = (i * e, j * e, (i + 1) * e, (j + 1) * e)  # (as `AerialGround._bbox`)

        def get() -> None:
            src.dead, src.failures = "", 0  # a build gives up on a bad server; this has all night
            try:
                src.fetch(box, px, px)
            except Exception:
                if not src.have(box, px, px):  # (a photo that is all one colour did arrive)
                    raise

        return Item(PHOTO_MB[level], lambda: src.have(box, px, px), get)

    def mercator(ll: np.ndarray) -> np.ndarray:
        return np.stack(to_mercator(ll[:, 0], ll[:, 1]), axis=1)

    def plan() -> list[Item]:
        out: list[Item] = []
        for level in sorted(BLOCK_LEVELS, reverse=True):
            by = 0.0 if level <= 0.2 else WIDE_M if level <= 0.8 else FAR_M
            merc = shapely.transform(_grown(area, by), mercator)
            e = AerialGround._extent(level)
            out += [item(level, i, j) for i, j in _cells(merc, e, e)]
        return out

    return Lane("photos", plan, threads=8, guess_mb=9000.0)  # (the server is slow, not busy)


def scan_lane(cache_dir: Path, area: shapely.Geometry, stop: Callable[[], bool],
              reader=None) -> Lane:  # fmt: skip
    from driftmaps.geo.lidar import LidarReader

    p = _metres(area)
    rd = reader or LidarReader(p, cache_dir)

    def to_xz(ll: np.ndarray) -> np.ndarray:
        return p.to_xy(ll) * (1.0, -1.0)

    near = shapely.transform(_grown(area, CLOSE_M), to_xz)
    wide = shapely.transform(_grown(area, WIDE_M), to_xz)
    road = shapely.transform(area, to_xz).buffer(-ROADSIDE_M, quad_segs=2)
    close = [] if road.is_empty else [(road, ALL_POINTS)]

    def item(tile, km2: float) -> Item:
        mark = Path(cache_dir) / "lidar" / "copc" / tile.name / f"ahead{CONTENT}.done"

        def get() -> None:
            rd.dead = ""
            rd.download(tile, [(wide, 2), (near, 3), *close], stop)
            if not stop():
                mark.parent.mkdir(parents=True, exist_ok=True)
                mark.write_bytes(b"")

        return Item(max(1.0, SCAN_MB_KM2 * km2), mark.is_file, get)

    def plan() -> list[Item]:
        rd.dead = ""
        found = {}
        for i, j in _cells(_grown(area, WIDE_M), 0.1, 0.1):  # (the index answers 2000 at most)
            box = (i * 0.1 + 0.001, j * 0.1 + 0.001, i * 0.1 + 0.099, j * 0.1 + 0.099)
            found.update({t.name: t for t in rd.tiles(box)})
        return [item(t, a) for a, t in _tile_shares(found.values(), wide, p)]

    return Lane("scans", plan, guess_mb=SCAN_MB_KM2 * wide.area / 1e6)


def _tile_shares(tiles, wide_xz: shapely.Geometry, p) -> list[tuple[float, object]]:
    """(km2 of the area in it, tile), the fullest first; tiles outside the area are left out."""
    from rasterio.warp import transform

    out = []
    for t in tiles:
        e, n = np.array([0, 1000, 1000, 0]) + t.e100 * 100, np.array([0, 0, 1000, 1000])
        lon, lat = transform(f"EPSG:{26900 + t.zone}", "EPSG:4326", e, n + t.n100 * 100)
        xy = p.to_xy(np.stack([lon, lat], axis=1)) * (1.0, -1.0)
        share = shapely.Polygon(xy).intersection(wide_xz).area / 1e6
        if share > 0:
            out.append((share, t))
    return sorted(out, key=lambda a: -a[0])


def height_lane(cache_dir: Path, area: shapely.Geometry, ground=None, surface=None) -> Lane:
    """Heights are asked for a square kilometre or so at a time; a small file says which are in."""
    from driftmaps.elevation.sources import (
        lost_here,
        sample_elevation,
        sample_surface_elevation,
    )

    folder = Path(cache_dir) / "elevation" / "ahead"
    ground, surface = ground or sample_elevation, surface or sample_surface_elevation
    step = 0.01  # degrees

    def item(what: str, fn, i: int, j: int, within: shapely.Geometry) -> Item:
        mark = folder / f"{what}_{i}_{j}.done"

        def get() -> None:
            u, v = np.meshgrid((np.arange(8) + 0.5) / 8, (np.arange(10) + 0.5) / 10)
            lon, lat = (i + u.ravel()) * step, (j + v.ravel()) * step  # a point every 100 m or so
            before = lost_here()
            fn(lon, lat, cache_dir=cache_dir)
            if lost_here() != before:
                raise OSError("the height server did not answer")
            mark.parent.mkdir(parents=True, exist_ok=True)
            mark.write_bytes(b"")

        return Item(3.5 * HEIGHT_MB, mark.is_file, get)

    def plan() -> list[Item]:
        out = []
        for what, fn, by in (("ground", ground, FAR_M), ("surface", surface, WIDE_M + 200.0)):
            within = _grown(area, by)
            out += [item(what, fn, i, j, within) for i, j in _cells(within, step, step)]
        return out

    return Lane("heights", plan, threads=2, guess_mb=2500.0)


def sign_lane(cache_dir: Path, area: shapely.Geometry, token: Callable[[], str | None],
              opener=None) -> Lane:  # fmt: skip
    from driftmaps.geo import mapillary as mly

    def item(i: int, j: int) -> Item:
        box = mly.tile_box(i, j)
        paths = [mly._cache_path(cache_dir, box, ep) for ep in (mly.FEATURES, mly.IMAGES)]

        def get() -> None:
            mly.download(box, token(), cache_dir=cache_dir, opener=opener)

        return Item(SIGN_MB, lambda: all(p.is_file() for p in paths), get)

    def plan() -> list[Item]:
        return [item(i, j) for i, j in _cells(area, mly.TILE_DEG, mly.TILE_DEG)]

    return Lane("signs", plan, threads=2, guess_mb=10.0)


def lanes(cache_dir: Path, stop: Callable[[], bool], token: Callable[[], str | None],
          signs: bool = True, area: shapely.Geometry | None = None) -> list[Lane]:  # fmt: skip
    area = near_roads() if area is None else area
    out = [photo_lane(cache_dir, area), scan_lane(cache_dir, area, stop),
           height_lane(cache_dir, area)]  # fmt: skip
    return [*out, sign_lane(cache_dir, area, token)] if signs else out


# -- the job -----------------------------------------------------------------------------------


@contextlib.contextmanager
def stay_awake() -> Iterator[None]:
    """Windows doesn't go to sleep by itself meanwhile (the screen may; a closed lid still wins).
    The request belongs to the calling thread."""
    if sys.platform != "win32":
        yield
        return
    import ctypes

    ask = ctypes.windll.kernel32.SetThreadExecutionState
    ask(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    try:
        yield
    finally:
        ask(0x80000000)


class _Full(Exception):
    """The disk is nearly full."""


class AheadManager:
    """The download as one background job: status, start, cancel."""

    def __init__(
        self,
        cache_dir: Callable[[], Path],
        make_lanes: Callable[[Path, Callable[[], bool]], Sequence[Lane]],
        *,
        busy: Callable[[], bool] = lambda: False,
        waits_s: Sequence[float] = WAITS_S,
    ) -> None:
        self.cache_dir = cache_dir
        self.make_lanes = make_lanes
        self.building = busy
        self.waits_s = waits_s
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._lanes: list[Lane] = []
        self._error = ""

    # -- state --------------------------------------------------------------------------------

    @property
    def _file(self) -> Path:
        return Path(self.cache_dir()) / STATE_FILE

    def _saved(self) -> dict:
        try:
            data = json.loads(self._file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _save(self, state: str, missing: int = 0) -> None:
        with contextlib.suppress(OSError):
            self._file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_suffix(".tmp")
            data = {"state": state, "missing": missing, "date": time.strftime("%Y-%m-%d"),
                    "content": CONTENT}  # fmt: skip
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(self._file)

    def busy(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        """`state`: none | running | waiting (a map is being built) | stopped | done | more (it
        was complete, a newer app wants more) | error."""
        saved, running = self._saved(), self.busy()
        out = {"area": AREA_NAME, "state": saved.get("state", "none"),
               "missing": saved.get("missing", 0), "date": saved.get("date"), "error": "",
               "progress": 0.0, "done_gb": 0.0, "total_gb": TOTAL_GB,
               "minutes_left": None}  # fmt: skip
        if running:
            ls = list(self._lanes)
            total = sum(x.todo_mb if x.planned else x.guess_mb for x in ls)
            done = sum(x.done_mb for x in ls)
            out.update(state="waiting" if self.building() else "running", missing=0,
                       progress=round(done / total, 4) if total else 0.0,
                       done_gb=round(done / 1000, 1), total_gb=round(total / 1000, 1) or TOTAL_GB,
                       minutes_left=self._minutes_left(ls))  # fmt: skip
        elif self._error:
            out.update(state="error", error=self._error)
        elif out["state"] == "running":  # the app was closed meanwhile
            out["state"] = "stopped"
        elif out["state"] == "done" and saved.get("content", 1) < CONTENT:
            out.update(state="more", total_gb=MORE_GB)
        return out

    @staticmethod
    def _minutes_left(ls: Sequence[Lane]) -> int | None:
        """The slowest lane at its pace so far; None while it is too early to tell."""
        worst = 0.0
        if not ls:
            return None
        for x in ls:
            left = (x.todo_mb if x.planned else x.guess_mb) - x.done_mb
            if x.ended or left <= 0:
                continue
            took = time.monotonic() - x.began
            if not x.planned or took < 90 or x.got_mb <= 0:
                return None
            worst = max(worst, left / x.got_mb * took)
        return math.ceil(worst / 60)

    # -- control ------------------------------------------------------------------------------

    def start(self) -> dict:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._stop = threading.Event()
                self._error, self._lanes = "", []
                self._thread = threading.Thread(target=self._run, args=(self._stop,),
                                                name="ahead", daemon=True)  # fmt: skip
                self._thread.start()
        return self.status()

    def cancel(self) -> bool:
        running = self.busy()
        self._stop.set()
        return running

    def wait(self, timeout: float | None = None) -> bool:
        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.busy()

    # -- work ---------------------------------------------------------------------------------

    def _run(self, stop: threading.Event) -> None:
        try:
            with stay_awake():
                self._save("running")
                cache = Path(self.cache_dir())
                self._lanes = list(self.make_lanes(cache, stop.is_set))
                self._room(cache, need_all=True)
                full = threading.Event()
                workers = [threading.Thread(target=self._lane, args=(x, cache, stop, full),
                                            name=f"ahead-{x.name}", daemon=True)
                           for x in self._lanes]  # fmt: skip
                for w in workers:
                    w.start()
                while any(w.is_alive() for w in workers) and not stop.is_set():
                    time.sleep(0.05 if self.waits_s[-1] == 0 else 0.5)
                if full.is_set():
                    raise _Full
            if stop.is_set():
                self._save("stopped")
                return
            missing = sum(x.missing for x in self._lanes)
            self._save("done", missing)
            log.info("%s downloaded; %d pieces did not arrive", AREA_NAME, missing)
        except _Full:
            self._save("stopped")
            self._error = (f"Not enough disk space: about {self._need_gb():.0f} GB must be free. "
                           "Free some up, then click Continue.")  # fmt: skip
        except Exception as exc:  # noqa: BLE001 - shown to the player
            log.exception("downloading %s failed", AREA_NAME)
            self._save("stopped")
            self._error = f"The download stopped: {exc}"

    def _need_gb(self) -> float:
        left = sum((x.todo_mb if x.planned else x.guess_mb) - x.done_mb for x in self._lanes)
        return left / 1000 + SPARE_GB

    def _room(self, cache: Path, need_all: bool = False) -> None:
        cache.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cache).free / 1e9
        if free < SPARE_GB:
            raise _Full
        if need_all and free < self._need_gb():
            have = sum(f.stat().st_size for f in cache.rglob("*") if f.is_file()) / 1e9
            if free + have < self._need_gb():  # (part of it is there already)
                raise _Full

    def _lane(self, lane: Lane, cache: Path, stop: threading.Event, full: threading.Event) -> None:
        items: list[Item] | None = None
        for wait in self.waits_s:
            if stop.wait(wait):
                return
            try:
                if items is None:
                    items = lane.plan()
                    lane.todo_mb = sum(x.mb for x in items)
                    here = [x.have() for x in items]
                    lane.done_mb = sum(x.mb for x, h in zip(items, here, strict=True) if h)
                    items = [x for x, h in zip(items, here, strict=True) if not h]
                    lane.planned, lane.began = True, time.monotonic()
            except Exception as exc:  # noqa: BLE001 - the server's list did not come: next round
                log.warning("ahead: no list of %s yet: %s", lane.name, exc)
                continue
            items = self._round(lane, items, cache, stop, full)
            if stop.is_set():
                return
            if not items:
                break
            log.warning("ahead: %d %s did not arrive this round", len(items), lane.name)
        lane.missing = len(items) if items is not None else 1
        lane.ended = True

    def _round(self, lane: Lane, items: list[Item], cache: Path, stop: threading.Event,
               full: threading.Event) -> list[Item]:  # fmt: skip
        """Try every item once; the ones that failed."""
        work: queue.SimpleQueue = queue.SimpleQueue()
        for x in items:
            work.put(x)
        failed: list[Item] = []
        lock = threading.Lock()

        def run() -> None:
            while not stop.is_set():
                if self.building():  # a map comes first
                    t0 = time.monotonic()
                    stop.wait(1.0)
                    with lock:
                        lane.began += (time.monotonic() - t0) / lane.threads
                    continue
                try:
                    x = work.get_nowait()
                except queue.Empty:
                    return
                try:
                    self._room(cache)
                    x.get()
                except _Full:
                    full.set()
                    stop.set()
                    return
                except Exception as exc:  # noqa: BLE001 - tried again in a later round
                    log.info("ahead: %s: %s", lane.name, exc)
                    with lock:
                        failed.append(x)
                    continue
                if not stop.is_set():
                    with lock:
                        lane.done_mb += x.mb
                        lane.got_mb += x.mb

        ts = [threading.Thread(target=run, name=f"ahead-{lane.name}-{k}", daemon=True)
              for k in range(lane.threads)]  # fmt: skip
        for t in ts:
            t.start()
        for t in ts:
            while t.is_alive() and not stop.is_set():
                t.join(0.2)
        return failed
