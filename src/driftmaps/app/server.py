"""The local app's web server: the map page plus a small JSON API (standard library only).

Binds 127.0.0.1 only. Endpoints (all JSON; errors are `{"error": "<plain English>"}`):

- `GET /` and other GETs: the single-page app from `driftmaps/app/static/` (read through
  `importlib.resources`, so it also works when frozen by PyInstaller).
- `GET /api/status`, `POST /api/settings {ac_root, mapillary_token, use_mapillary,
  check_updates}` (any of them): app name/version, where AC is, the Mapillary source (never a
  token) and the switches; `build` is `{version, commit (7 characters), date}` from
  `_build_info.py` (written by CI: "vX.Y.Z" on a release tag, else "dev"), else
  `{version: "dev"}`; `update` is the `GET /api/update` body.
- `GET /api/update`: the newer-version state (`driftmaps.app.updates`; waits briefly for the
  start-up check); `POST /api/update/check` asks GitHub again; `POST /api/update/install`
  downloads, verifies and runs the new installer, then the app closes (the installer starts
  the new version). Install is refused (409) while a build runs or for a portable copy.
- `POST /api/route {pins: [[lat, lon], ...], reverse, loop}`: route over real roads; the route
  is kept by `route_id` (in memory and as `<app data>/routes/<route_id>.json`).
  `snapped[i]` is where request pin i landed on the road (request order, even with
  `reverse`); `line` is the display line `[[lon, lat], ...]` in driving order. With
  `loop: true` the route comes back to the first pin (a circuit; `line` ends where it
  starts) and `loop` in the answer says so; `reverse` then drives the loop the other way
  round from the same start. `loop` defaults to false (A to B), as before.
  `alternatives` lists up to ROUTE_OPTIONS ways through the same pins, each
  `{route_id, length_m, line, names, warnings, loop}`; the first is the best route and the
  top-level fields are the same as its. A pin too far from any road answers 400 with
  `far_pin` (its request index) beside `error`.
- `POST /api/profile {route_id}`: ground height every ~20 m along the route.
- `POST /api/build {route_id, name, track_id, install, options, loop}` -> `{job_id}`;
  `options` (all optional): `trees`, `buildings`, `burlington_buildings` (the City of
  Burlington's building layer, under revocable terms; default true), `guardrails`
  (OSM-mapped rails; false = no rails at all), `auto_guardrails` (also where Ontario road
  rules call for one; default true),
  `scenery_density` (0..2), `aerial` ("off" | "normal" | "high", the photo on the ground),
  `aerial_colours` ("summer" | "as_is"), `lidar` (lidar point clouds: measured roofs, trees
  and near ground; default true), `places` (sports fields, running tracks, parking lots, bus
  stops, ponds and playgrounds; default true), `models` ("simple" | "detailed": houses, street
  objects; default simple), `parked_cars` (default true), `traffic_cars` (test version: the
  player's own traffic cars in their places, `driftmaps.traffic_cars`; default false),
  `graphics` ("off" | "normal" | "high": Custom
  Shaders Patch effects, `driftmaps.graphics`; default off);
  `detail` ("auto" | "normal" | "high" | "max", `driftmaps.detail`; "auto": what suits this
  PC);
  `GET /api/jobs/<job_id>`: one build at a time, the rest queued (see `jobs.py`);
  `POST /api/jobs/<job_id>/cancel` stops it (409 once its files are being written). A loop route
  builds a circuit; `loop` is optional and, if sent, must match the route.
  A job's `eta` is the time left in plain words (`eta.py`).
- `GET /api/builds`: `{active: {job_id, name, track_id} | null, unfinished: [{track_id, name,
  percent, step, why: "stopped"|"failed"|"closed", error, updated, restarts}]}`: the build
  under way and the builds that were stopped or cut off (`unfinished.py`);
  `POST /api/builds/<track_id>/continue` builds that map again as it was asked for
  (`{job_id, name}`; downloads are reused), `DELETE /api/builds/<track_id>` forgets it.
- `POST /api/roads {tiles: ["14/x/y", ...]}` (at most 16): the drivable roads crossing those
  z14 map tiles, for the turn-by-turn builder: `{tiles: {"14/x/y": "ok"|"error"},
  nodes: {"<id>": [lon, lat]}, ways: [{id, name, ref, highway, oneway, nodes}], error}`.
  Cached per tile (see `tiles.py`); the missing tiles are fetched in one Overpass query.
  `oneway` is 1 (drive only in the way's node order), -1 (only against it) or 0.
- `POST /api/route-path {path: [node ids], start_t, end_t, loop}`: a route along an explicit
  node path (from the tiles above; no pathfinding), answered and kept like `/api/route`
  (`alternatives` is just itself), so `/api/profile` and `/api/build` take its `route_id`.
  Consecutive nodes must be neighbours on a road, never the wrong way along a one-way.
  `start_t`/`end_t` (0..1) are where it starts on the first segment and ends on the last;
  with `loop` the path ends at its first node and the lap closes at `start_t`. 409 when the
  road data for a node isn't loaded any more (load its tiles again).
- `GET /api/tracks`, `DELETE /api/tracks/<id>`: tracks this app made (marker file or the
  "drift-maps" tag), in AC's `content/tracks` and the app's output folder. Other tracks are
  never listed or touched.
- `POST /api/tracks/<id>/share` -> `{track_id, name, zip_path, folder, size_mb}`: zips one of
  our tracks to `<app data>/shared/<id>.zip` for sending to a friend: the track folder at the
  zip root (only its own files; symlinks are skipped) plus `HOW TO INSTALL.txt`.
- `POST /api/open-folder {path}`: shows a folder (or a file's folder) in Explorer / the file
  manager. Only paths inside the app data folder are opened, and never run.
- `GET /api/ahead`: Oakville and Burlington downloaded ahead (see `driftmaps.app.ahead`):
  `{state: none|running|waiting|stopped|done|error, area, progress, done_gb, total_gb,
  minutes_left, missing, date, error}`. `POST /api/ahead/start` starts it or goes on with it,
  `POST /api/ahead/cancel` stops it (what has arrived stays).
- `GET /api/offline`: the downloaded offline road data ("Download Ontario roads", see
  `driftmaps.app.offline`): `{state: none|downloading|processing|ready|error, region,
  region_name, size_mb, download_mb, updated, progress (0..1 of the current step), message}`.
  `POST /api/offline/download {region}` starts the download + processing in the background
  (one at a time; 409 while one runs), `POST /api/offline/cancel` stops it (a download resumes
  later), `POST /api/offline/delete {region}` removes the data. Only known regions
  ("ontario") are accepted; nothing else names a file. `/api/roads` answers `offline_hint`
  (the region) when a slow Overpass download fetched tiles inside a region not downloaded yet.
- `POST /api/install-touge`: installs the Touge Battle CSP New Mode (`driftmaps.csp_modes`) into
  `<AC>/extension/lua/new-modes/acmg-touge/` (only that folder, and only over our own copy).
- `POST /api/install-gps`: installs the in-game GPS, a CSP Lua app (`driftmaps.csp_apps`), into
  `<AC>/apps/lua/acmg-gps/`, under the same rules.
- `POST /api/install-monitor`: the same for the in-game monitor, `<AC>/apps/lua/acmg-monitor/`.
- `GET /api/monitor`: this PC's specs, the last measured drive and the detail level they suggest
  (`driftmaps.app.monitor`).

Requests must come from this machine's own page: the Host header must name 127.0.0.1 or
localhost (DNS-rebinding guard) and a POST/DELETE with an Origin header must come from it too
(so another website can't drive the API).
"""

from __future__ import annotations

import hashlib
import importlib.resources
import json
import logging
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any

from driftmaps.ac.scene import (
    clear_track_folder,
    is_driftmaps_track,
    is_zip_time,
    marker_built_at,
)
from driftmaps.ac.track_files import KUNOS_NOTICE, validate_track_id
from driftmaps.app.jobs import (
    NO_AC_MESSAGE,
    BuildRequest,
    BuildRunner,
    JobQueue,
    app_track_id,
    folder_conflict,
    is_network_error,
)
from driftmaps.app.settings import APP_NAME, Settings, SettingsError
from driftmaps.app.unfinished import Unfinished
from driftmaps.app.updates import UpdateError, Updater

if TYPE_CHECKING:
    from driftmaps.app.tiles import TileStore
    from driftmaps.geo.overpass import OsmData
    from driftmaps.geo.router import Route

__all__ = ["DEFAULT_PORT", "ApiError", "App", "AppServer", "run"]

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PORT_TRIES = 10  # 8765..8774, then any free port
MAX_BODY_BYTES = 1_000_000
MAX_PINS = 50
MAX_LINE_POINTS = 2000
LONG_ROUTE_M = 25_000.0  # PLAN §5.1: warn above this
MIN_LOOP_M = 250.0  # a lap needs room for the start grid (the builder refuses under 200 m)
# ASSUMED: an Overpass corridor query over pins spread wider than this is too big to be useful.
MAX_PIN_SPAN_M = 100_000.0
ROUTE_OPTIONS = 4  # route options offered per request (the best one and up to 3 others)
PROFILE_STEP_M = 20.0
ROUTE_MEMORY = 64  # routes (and profiles) kept in memory; all routes also go to disk
ROUTE_FILES_KEPT = 200
_ROUTE_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
_OFFLINE_ACTIONS = ("download", "cancel", "delete")
_SWITCHES = ("use_mapillary", "check_updates")
UPDATE_WAIT_S = 4.0  # GET /api/update waits this long for the start-up check
AFTER_UPDATE_REOPEN_S = 15.0  # after an update, open the page unless the old tab came back
PAINT_AHEAD_S = 5.0  # after the start: the page comes first

MAP_SERVERS_MESSAGE = "Couldn't reach the map servers - check your internet and try again."
ROUTE_LIMIT_S = 40.0  # /api/route answers within this, whatever the map servers do
ROUTE_SLOW_MESSAGE = (
    "The map servers didn't answer within {limit:.0f} seconds, so the road wasn't found. The "
    "app is still asking them in the background: press Try again in a moment."
)
OFFLINE_ROADS_TIP = (
    " To stop waiting for them, download Ontario's roads once (the Assetto Corsa button at "
    "the top right, then Offline roads): roads are then found on this PC."
)
STALE_MAP_WARNING = (
    "Couldn't reach the map servers, so this route uses map data saved earlier (it may be "
    "out of date)."
)
COARSE_WARNING = (
    "No detailed elevation data here - elevation will be coarse (30 m), so small bumps and "
    "dips won't be in the road."
)
MAX_UNFINISHED_SHOWN = 3
RESTARTS_NOTE = (
    "Everything it downloaded is kept (roads, aerial photos, laser scans, heights, street "
    "photos), so there is no second wait for those. The building steps themselves start "
    "again from the first one."
)
ROUTE_GONE = "That route isn't available any more - draw it again."
ROADS_GONE = (
    "The road data for part of this route isn't loaded any more - move the map over it "
    "and try again."
)
MAX_PATH_NODES = 50_000
CORRIDOR_BUFFER_M = 1500.0  # route_from_pins' corridor; cached tiles covering it skip Overpass
SLOW_ROADS_S = 5.0  # an Overpass tile download this slow suggests the offline road data
SHARE_README = "HOW TO INSTALL.txt"

_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".ico": "image/x-icon",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".txt": "text/plain; charset=utf-8",
    ".pbf": "application/x-protobuf",
}


class ApiError(Exception):
    """An HTTP error with a message for the user (and `extra` fields for the page)."""

    def __init__(self, status: int, message: str, extra: dict | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.extra = dict(extra or {})


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def pin_letter(i: int) -> str:
    """The label of the i-th point in click order: A, B, ..., Z, AA, AB, ... (as on the map)."""
    out = ""
    i += 1
    while i > 0:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def _pin_label(i: int, n: int) -> str:
    return pin_letter(i)


def _haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6_371_000.0 * math.asin(min(1.0, math.sqrt(h)))


def parse_pins(value: object) -> list[tuple[float, float]]:
    """Validate `[[lat, lon], ...]` from a request (2..MAX_PINS finite points)."""
    if not isinstance(value, list) or len(value) < 2:
        raise ApiError(400, "Click at least two points on the map: A (the start) and B.")
    if len(value) > MAX_PINS:
        raise ApiError(400, f"Too many points - use at most {MAX_PINS}.")
    pins = []
    for i, p in enumerate(value):
        bad = ApiError(400, f"Point {_pin_label(i, len(value))} isn't a map position.")
        if not isinstance(p, list) or len(p) != 2 or any(isinstance(v, bool) for v in p):
            raise bad
        try:
            lat, lon = float(p[0]), float(p[1])
        except (TypeError, ValueError):
            raise bad from None
        if not (math.isfinite(lat) and math.isfinite(lon)):
            raise bad
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise bad
        pins.append((lat, lon))
    return pins


def far_pin_index(exc: Exception, pins: list[tuple[float, float]]) -> int | None:
    """The index of the pin a `RouteError` says is too far from any road, else None."""
    m = re.search(r"pin \(([-\d.]+), ([-\d.]+)\) is (\d+) m from the nearest road", str(exc))
    if not m or not pins:
        return None
    lat, lon = float(m.group(1)), float(m.group(2))
    return min(range(len(pins)), key=lambda k: _haversine_m(pins[k], (lat, lon)))


def route_error(exc: Exception, pins: list[tuple[float, float]]) -> ApiError:
    """The 400 answer for a `RouteError`: its message, and `far_pin` when a pin is off-road."""
    far = far_pin_index(exc, pins)
    return ApiError(400, route_error_message(exc, pins), None if far is None else {"far_pin": far})


def route_error_message(exc: Exception, pins: list[tuple[float, float]]) -> str:
    """A plain-English message for a `RouteError`."""
    from driftmaps.geo.router import LOOP_MESSAGE

    text = str(exc)
    if "no loop" in text:
        return LOOP_MESSAGE
    i = far_pin_index(exc, pins)
    if i is not None:
        return f"No road found near point {_pin_label(i, len(pins))} - click closer to a road."
    if "same point" in text:
        return "Your points land on the same spot of road - put them further apart."
    if "no route joins" in text:
        return (
            "Couldn't find a way along the roads that joins your points in order without "
            "U-turns. Try moving a point, or add a point on the road you want to take."
        )
    if "no road segments" in text:
        return "No drivable roads found around your points - click on or near a road."
    if "at least two" in text:
        return "Click at least two points on the map: A (the start) and B."
    return f"Couldn't make a route: {text}"


def path_error_message(exc: Exception) -> str:
    """A plain-English message for a `route_from_path` RouteError."""
    text = str(exc)
    if "no loop" in text:
        return (
            "That loop drives part of the road twice - come back to the start along a "
            "different road."
        )
    if text.startswith("one-way:"):
        road = getattr(exc, "road", None)
        return (
            f"That route goes the wrong way along {road}, a one-way road."
            if road
            else "That route goes the wrong way along a one-way road."
        )
    if "turns back" in text:
        return "That route turns straight back on itself - U-turns aren't allowed."
    if "first node" in text:
        return "To make a loop, drive back to the start (A) first."
    if "ends before it starts" in text or "no length" in text:
        return "That route is too short - drive a bit further."
    return f"That route doesn't follow the roads: {text}."


def display_line(route: Route, max_points: int = MAX_LINE_POINTS) -> list[list[float]]:
    """The route as `[[lon, lat], ...]`, Douglas-Peucker simplified to <= `max_points`."""
    import numpy as np
    import shapely

    pl = route.polyline(step_m=1e9)  # one point per OSM edge (+ the end): the node path
    lonlat = np.asarray(pl.lonlat, np.float64)
    if len(lonlat) > 2:
        proj = route.projection()
        xy = np.asarray(proj.to_xy(lonlat), np.float64)
        line = shapely.LineString(xy)
        tol = 0.5
        out = xy
        while True:
            simple = line.simplify(tol, preserve_topology=False)
            out = np.asarray(simple.coords, np.float64)
            if len(out) <= max_points or tol > 1e5:
                break
            tol *= 2.0
        if len(out) >= 2:
            lonlat = np.asarray(proj.from_xy(out), np.float64)
    return [[round(float(lon), 6), round(float(lat), 6)] for lon, lat in lonlat]


def road_names(route: Route) -> list[str]:
    """Road names (or refs) along the route in driving order, each once."""
    names: list[str] = []
    for e in route.edges:
        tags = route.ways.get(e.way, {})
        name = (tags.get("name") or tags.get("ref") or "").strip()
        if name and name not in names:
            names.append(name)
    return names


def _coarse_only(route: Route) -> bool:
    """True if no detailed DEM is planned anywhere along the route (only 30 m GLO-30)."""
    from driftmaps.elevation.sources import CHAINS, region_of

    lonlat = [route.nodes[n] for n in route.node_path() if n in route.nodes]
    if not lonlat:
        return False
    regions = region_of([p[0] for p in lonlat], [p[1] for p in lonlat])
    return all(tuple(CHAINS[str(r)]) == ("glo30",) for r in set(regions.tolist()))


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _track_info(folder: Path) -> dict[str, object]:
    name, length, loop = folder.name, 0.0, False
    ui_path = folder / "ui" / "ui_track.json"
    try:
        ui = json.loads(ui_path.read_text(encoding="utf-8-sig"))
        if isinstance(ui, dict):
            name = str(ui.get("name") or name)
            length = float(re.sub(r"[^\d.]", "", str(ui.get("length") or "0")) or 0)
            tags = ui.get("tags")
            loop = isinstance(tags, list) and "circuit" in tags
    except (OSError, ValueError):
        pass
    built = marker_built_at(folder) or 0.0
    if not built:  # older builds: file times, skipping the fixed date files get from a zip
        for p in (folder / ".driftmaps", ui_path, folder):
            try:
                built = p.stat().st_mtime
            except OSError:
                continue
            if not is_zip_time(built):
                break
    return {
        "track_id": folder.name,
        "name": name,
        "length_m": length,
        "built_at": _iso(built),
        "loop": loop,
    }


def build_info() -> dict[str, str]:
    """`{version, commit, date}` of this build (CI writes `_build_info.py`), else dev."""
    try:
        from driftmaps.app import _build_info  # type: ignore[attr-defined]
    except ImportError:
        return {"version": "dev"}
    out = {"version": str(getattr(_build_info, "VERSION", "") or "dev")}
    for key in ("commit", "date"):
        value = str(getattr(_build_info, key.upper(), None) or "").strip()
        if value:
            out[key] = value[:7] if key == "commit" else value
    return out


# -- sharing ------------------------------------------------------------------------------------


def share_readme(name: str, track_id: str) -> str:
    """`HOW TO INSTALL.txt` for a shared track zip (CRLF, for Notepad)."""
    from driftmaps.geo.overpass import OSM_ATTRIBUTION

    lines = [
        name,
        "",
        "HOW TO INSTALL",
        "1. Open your Assetto Corsa folder. In Steam: right-click Assetto Corsa, then Manage,",
        "   then Browse local files.",
        "2. Go into content\\tracks and extract this zip there, so you end up with",
        f"   assettocorsa\\content\\tracks\\{track_id}\\",
        f'3. Restart Content Manager (or Assetto Corsa) and pick "{name}" from the tracks.',
        "",
        "Made with Assetto Corsa Map Generator.",
        "",
        "DATA CREDITS",
        f"{OSM_ATTRIBUTION}.",
        f"Every data source and its licence is listed in {track_id}\\LICENSE-DATA.txt.",
        "",
        KUNOS_NOTICE,
    ]
    return "\r\n".join(lines) + "\r\n"


def _skip_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def share_files(folder: Path) -> list[tuple[str, Path]]:
    """The track folder's own files as sorted `(zip name, path)`, zip names `<id>/...`.
    Symlinks and junctions are skipped: they could point anywhere on the PC."""
    out: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(folder):  # never follows links
        base = Path(dirpath)
        dirnames[:] = [d for d in dirnames if not _skip_link(base / d)]
        for name in filenames:
            path = base / name
            if not path.is_symlink() and path.is_file():
                out.append((f"{folder.name}/{path.relative_to(folder).as_posix()}", path))
    return sorted(out)


def write_share_zip(folder: Path, zip_path: Path, readme: str) -> Path:
    """Zip `folder` (at the zip root) and `HOW TO INSTALL.txt` to `zip_path`, atomically."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(zip_path.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            zf.writestr(SHARE_README, readme.encode("utf-8"))
            for arcname, path in share_files(folder):
                zf.write(path, arcname)
        tmp.replace(zip_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return zip_path


def open_in_file_manager(folder: Path) -> None:
    """Show `folder` in Explorer (Windows), Finder (macOS) or the desktop's file manager."""
    if sys.platform == "win32":
        os.startfile(str(folder))  # type: ignore[attr-defined]  # a folder: opens Explorer
        return
    cmd = "open" if sys.platform == "darwin" else "xdg-open"
    subprocess.Popen(
        [cmd, str(folder)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _parse_area(value: object):
    """[south, west, north, east] of a free roam build as a checked `AreaSpec`, or None."""
    from driftmaps.geo.area import AreaError, AreaSpec

    if value is None:
        return None
    ok = isinstance(value, list) and len(value) == 4
    if not ok or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value
    ):
        raise ApiError(400, "area must be [south, west, north, east].")
    try:
        spec = AreaSpec(*(float(v) for v in value))
        spec.check()
    except AreaError as e:
        raise ApiError(400, str(e)) from None
    return spec


def _parse_place(body: dict) -> tuple[float, float]:
    out = []
    for key, most in (("lat", 85.0), ("lon", 180.0)):
        v = body.get(key)
        if isinstance(v, bool) or not isinstance(v, int | float) or not abs(v) <= most:
            raise ApiError(400, "Send lat and lon, in degrees.")
        out.append(float(v))
    return out[0], out[1]


def _parse_path(value: object) -> list[int]:
    if not isinstance(value, list) or len(value) < 2:
        raise ApiError(400, "Send the route as path: a list of at least two road node ids.")
    if len(value) > MAX_PATH_NODES:
        raise ApiError(400, "That route is too long.")
    out = []
    for v in value:
        if isinstance(v, bool) or not isinstance(v, int | str):
            raise ApiError(400, "path must list road node ids.")
        try:
            out.append(int(v))
        except ValueError:
            raise ApiError(400, "path must list road node ids.") from None
    return out


def _parse_t(body: dict, key: str, default: float) -> float:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ApiError(400, f"{key} must be a number from 0 to 1.")
    value = float(value)
    if not (0.0 <= value <= 1.0):
        raise ApiError(400, f"{key} must be a number from 0 to 1.")
    return value


def _json_default(o: object) -> object:
    item = getattr(o, "item", None)  # numpy scalars
    if callable(item):
        return item()
    tolist = getattr(o, "tolist", None)
    if callable(tolist):
        return tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


# ---------------------------------------------------------------------------------------------
# Routes kept by id
# ---------------------------------------------------------------------------------------------


class RouteStore:
    """Routes by `route_id` (first 16 hex digits of the route.json SHA-256): an in-memory LRU
    backed by `<dir>/<route_id>.json`, plus each route's elevation profile once computed."""

    def __init__(self, routes_dir: Path) -> None:
        self.dir = Path(routes_dir)
        self._routes: OrderedDict[str, Route] = OrderedDict()
        self._profiles: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _touch(d: OrderedDict, key: str, value: object) -> None:
        d[key] = value
        d.move_to_end(key)
        while len(d) > ROUTE_MEMORY:
            d.popitem(last=False)

    def put(self, route: Route) -> str:
        text = route.to_json()
        route_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        with self._lock:
            self._touch(self._routes, route_id, route)
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self.dir / f"{route_id}.json"
            if not path.is_file():
                route.save(path)
                self._prune()
            else:
                path.touch()
        except OSError as exc:  # memory still has it; disk is for app restarts
            log.warning("could not save route %s: %s", route_id, exc)
        return route_id

    def _prune(self) -> None:
        files = sorted(self.dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[ROUTE_FILES_KEPT:]:
            old.unlink(missing_ok=True)

    def get(self, route_id: object) -> Route | None:
        if not isinstance(route_id, str) or not _ROUTE_ID_RE.match(route_id):
            return None
        with self._lock:
            route = self._routes.get(route_id)
            if route is not None:
                self._routes.move_to_end(route_id)
                return route
        from driftmaps.geo.router import Route as RouteCls

        try:
            route = RouteCls.load(self.dir / f"{route_id}.json")
        except (OSError, ValueError, KeyError, TypeError):
            return None
        with self._lock:
            self._touch(self._routes, route_id, route)
        return route

    def profile(self, route_id: str) -> dict | None:
        with self._lock:
            return self._profiles.get(route_id)

    def set_profile(self, route_id: str, profile: dict) -> None:
        with self._lock:
            self._touch(self._profiles, route_id, profile)


# ---------------------------------------------------------------------------------------------
# The app (request handling without HTTP)
# ---------------------------------------------------------------------------------------------


class _RouteWait:
    """One route download under way (`App._limited_route`): its result, for all who wait."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.route: Route | None = None
        self.error: Exception | None = None


class App:
    """Everything behind the API. Methods take the decoded JSON body and return the JSON
    response, or raise `ApiError`.

    `route_fn` defaults to `driftmaps.geo.router.route_from_pins` and `build_fn` to
    `driftmaps.build.build_track`, both looked up at call time (tests patch them).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        route_fn: Callable[..., Route] | None = None,
        build_fn: Callable[..., Any] | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.route_fn = route_fn
        self.routes = RouteStore(self.settings.routes_dir)
        self.unfinished = Unfinished(self.settings.data_dir / "unfinished")
        self.jobs = JobQueue(BuildRunner(self.settings, build_fn, self.unfinished))
        self.jobs.on_end = self._job_ended
        self._by_pins: OrderedDict[tuple, Route] = OrderedDict()
        self._route_waits: dict[tuple, _RouteWait] = {}  # route downloads under way, by pins
        self.route_limit_s = ROUTE_LIMIT_S
        self._lock = threading.Lock()
        self._share_lock = threading.Lock()
        self._tiles: TileStore | None = None
        from driftmaps.app.ahead import AheadManager, lanes
        from driftmaps.app.monitor import Monitor
        from driftmaps.app.offline import OfflineManager
        from driftmaps.geo import offline as region_db

        offline_dir = self.settings.data_dir / "offline"
        region_db.configure(offline_dir)  # the builder and router look there too
        self.offline = OfflineManager(offline_dir)
        self.ahead = AheadManager(
            lambda: self.settings.cache_dir,
            lambda cache, stop: lanes(cache, stop, self.settings.mapillary_token,
                                      signs=self.settings.use_mapillary),
            busy=lambda: bool(self.jobs.active()),
        )  # fmt: skip
        self.updater = Updater(
            self.settings.data_dir,
            build_info()["version"],
            enabled=lambda: self.settings.check_updates,
        )
        self.monitor = Monitor(self.settings.data_dir, self.settings.tracks_dir)
        # Set by AppServer: its port and a way to stop serving (the updater closes the app).
        self.port: int | None = None
        self.shutdown_hook: Callable[[], None] | None = None
        self.page_seen = threading.Event()  # the page has called the API since the start
        self.last_call = 0.0  # time.monotonic() of the page's latest API call (0: none yet)

    @property
    def tiles(self) -> TileStore:
        """Road tiles for the turn-by-turn builder (created on first use)."""
        with self._lock:
            if self._tiles is None:
                from driftmaps.app.tiles import TileStore

                self._tiles = TileStore(self.settings.cache_dir)
            return self._tiles

    def close(self) -> None:
        self.jobs.close(timeout=0)
        self.offline.cancel()
        self.ahead.cancel()
        self.monitor.close()

    # -- offline road data ---------------------------------------------------------------------

    def offline_status(self) -> dict:
        return self.offline.status()

    def offline_action(self, action: str, body: dict) -> dict:
        from driftmaps.app.offline import DEFAULT_REGION, REGIONS

        region = body.get("region", DEFAULT_REGION)
        if not isinstance(region, str) or region not in REGIONS:
            raise ApiError(400, "Unknown region: only Ontario's roads can be downloaded.")
        if action == "cancel":
            self.offline.cancel()
            return self.offline.status(region)
        try:
            if action == "download":
                return self.offline.start(region)
            return self.offline.delete(region)
        except RuntimeError:
            raise ApiError(
                409, "The road data is downloading right now - cancel it first."
            ) from None
        except OSError as exc:
            raise ApiError(500, f"Couldn't delete the road data: {exc}") from None

    def ahead_action(self, action: str) -> dict:
        if action == "start":
            return self.ahead.start()
        self.ahead.cancel()
        self.ahead.wait(3.0)
        return self.ahead.status()

    # -- status and settings ------------------------------------------------------------------

    def status(self) -> dict:
        return {**self.settings.status(), "build": build_info(), "update": self.updater.state()}

    def set_settings(self, body: dict) -> dict:
        if not any(k in body for k in ("ac_root", "mapillary_token", *_SWITCHES)):
            raise ApiError(
                400,
                "Nothing to change: send ac_root, mapillary_token, use_mapillary or check_updates.",
            )
        for key in _SWITCHES:
            if key in body:
                if not isinstance(body[key], bool):
                    raise ApiError(400, f"{key} must be true or false.")
                try:
                    self.settings.set_switch(key, body[key])
                except OSError as exc:
                    raise ApiError(500, f"Couldn't save the settings: {exc}") from None
        if "mapillary_token" in body:
            token = body["mapillary_token"]
            if token is not None and not isinstance(token, str):
                raise ApiError(400, "mapillary_token must be text.")
            try:
                self.settings.set_mapillary_token(token)
            except SettingsError as exc:
                raise ApiError(400, str(exc)) from None
            except OSError as exc:
                raise ApiError(500, f"Couldn't save the settings: {exc}") from None
        if "ac_root" not in body:
            return self.status()
        value = body["ac_root"]
        if value is not None and not isinstance(value, str):
            raise ApiError(400, "ac_root must be a folder path.")
        try:
            self.settings.set_ac_root(value)
        except SettingsError as exc:
            raise ApiError(400, str(exc)) from None
        except OSError as exc:
            raise ApiError(500, f"Couldn't save the settings: {exc}") from None
        return self.status()

    # -- updates --------------------------------------------------------------------------------

    def update_state(self) -> dict:
        self.updater.wait_for_check(UPDATE_WAIT_S)
        return self.updater.state()

    def update_check(self) -> dict:
        return self.updater.check()

    def _update_blocker(self) -> str | None:
        if self.jobs.active():
            return "A track is being built - wait for it to finish, then click Install again."
        if self.offline.busy():
            return (
                "Ontario's roads are downloading - wait for that (or cancel it), then click "
                "Install again."
            )
        if self.ahead.busy():
            return (
                "Oakville and Burlington are downloading - stop that first, click Install again, "
                "then click Continue after the update. Nothing is downloaded twice."
            )
        return None

    def update_install(self) -> dict:
        """The user clicked Install: refused while a build or road download runs."""
        if self.shutdown_hook is None:
            raise ApiError(409, "This copy of the app can't restart itself for an update.")
        try:
            return self.updater.install(
                busy=self._update_blocker, shutdown=self.shutdown_hook, port=self.port
            )
        except UpdateError as exc:
            raise ApiError(409, str(exc)) from None

    # -- routing --------------------------------------------------------------------------------

    def _call_route(self, pins: list[tuple[float, float]], **kw) -> Route:
        if self.route_fn is not None:
            fn = self.route_fn
        else:
            from driftmaps.geo import router

            fn = router.route_from_pins
        # Our own warnings replace route_from_pins' length warning. The route options come
        # back in the best route's `alternatives`.
        osm = None if "offline" in kw else self._cached_roads(pins)
        if osm is not None:  # the map tiles already hold the corridor: no download
            from driftmaps.geo.router import RouteError

            try:
                return fn(
                    pins,
                    self.settings.cache_dir,
                    max_length_m=math.inf,
                    alternatives=ROUTE_OPTIONS,
                    osm=osm,
                    **kw,
                )
            except RouteError:
                pass  # the corridor download can widen the search; try that
        return fn(
            pins, self.settings.cache_dir, max_length_m=math.inf, alternatives=ROUTE_OPTIONS, **kw
        )

    def _cached_roads(self, pins: list[tuple[float, float]]) -> OsmData | None:
        """The roads around the pins from cached map tiles, if they cover the corridor."""
        try:
            lats = [p[0] for p in pins]
            lons = [p[1] for p in pins]
            pad = CORRIDOR_BUFFER_M / 111_320.0
            pad_lon = pad / max(0.2, math.cos(math.radians(sum(lats) / len(lats))))
            return self.tiles.covering(
                min(lats) - pad, min(lons) - pad_lon, max(lats) + pad, max(lons) + pad_lon
            )
        except Exception as exc:  # only a shortcut
            log.warning("could not use the cached road tiles: %s", exc)
            return None

    def _remember_route(self, key: tuple, route: Route) -> None:
        # The page moves its points onto the road (`snapped`) and sends those next time: the
        # same route, so no new download for it (e.g. after Undo).
        pins, loop = key
        on_road = tuple((round(p.snap_lat, 7), round(p.snap_lon, 7)) for p in route.pins)
        with self._lock:
            self._by_pins[key] = route
            if len(route.pins) >= len(pins):
                self._by_pins.setdefault((on_road[: len(pins)], loop), route)
            while len(self._by_pins) > ROUTE_MEMORY:
                self._by_pins.popitem(last=False)

    def _limited_route(self, key: tuple, pins: list[tuple[float, float]], kw: dict) -> Route:
        """`_call_route` with a time limit: raises `TimeoutError` after `route_limit_s`. The
        download goes on in its own thread and its route is remembered when it comes, so
        asking again (Try again) joins it or gets the answer at once, never a second wait."""
        with self._lock:
            wait = self._route_waits.get(key)
            if wait is None:
                wait = self._route_waits[key] = _RouteWait()

                def work(wait: _RouteWait = wait) -> None:
                    try:
                        wait.route = self._call_route(pins, **kw)
                        self._remember_route(key, wait.route)
                    except Exception as exc:  # handed to whoever waits
                        wait.error = exc
                    finally:
                        with self._lock:
                            self._route_waits.pop(key, None)
                        wait.done.set()

                threading.Thread(target=work, name="drift-maps-route", daemon=True).start()
        if not wait.done.wait(self.route_limit_s):
            raise TimeoutError(f"no route within {self.route_limit_s:.0f} s")
        if wait.error is not None:
            raise wait.error
        assert wait.route is not None
        return wait.route

    def _base_route(
        self, pins: list[tuple[float, float]], loop: bool = False
    ) -> tuple[Route, list[str]]:
        """The route through the pins as given (not reversed; with `loop`, back to the first
        pin), and data warnings. Never takes much longer than `route_limit_s`."""
        from driftmaps.geo.router import RouteError

        key = (tuple(pins), loop)
        kw = {"loop": True} if loop else {}  # A->B calls stay exactly as they were
        with self._lock:
            cached = self._by_pins.get(key)
        if cached is not None:
            return cached, []
        notes: list[str] = []
        try:
            route = self._limited_route(key, pins, kw)
        except RouteError as exc:
            raise route_error(exc, pins) from None
        except Exception as exc:
            if not is_network_error(exc):
                raise
            # Overpass trouble: route on map data saved by an earlier download, if any.
            log.warning("route download failed, trying saved map data: %s", exc)
            try:
                route = self._call_route(pins, offline=True, **kw)
            except RouteError as exc2:
                raise route_error(exc2, pins) from None
            except Exception:
                tip = "" if self._offline_roads_ready() else OFFLINE_ROADS_TIP
                if isinstance(exc, TimeoutError) and str(exc).startswith("no route within"):
                    slow = ROUTE_SLOW_MESSAGE.format(limit=self.route_limit_s)
                    raise ApiError(504, slow + tip, {"retry": True, "slow": True}) from None
                raise ApiError(502, MAP_SERVERS_MESSAGE + tip, {"retry": True}) from None
            notes.append(STALE_MAP_WARNING)
            return route, notes  # not remembered: try the map servers again next time
        return route, notes

    def _offline_roads_ready(self) -> bool:
        """True when Ontario's roads are on this PC (no tip to download them then)."""
        try:
            return self.offline.status().get("state") == "ready"
        except Exception:  # only decides whether a tip is shown
            return False

    def route(self, body: dict) -> dict:
        pins = parse_pins(body.get("pins"))
        reverse = bool(body.get("reverse", False))
        loop = bool(body.get("loop", False))
        legs = pins + [pins[0]] if loop else pins
        span = sum(_haversine_m(a, b) for a, b in zip(legs, legs[1:], strict=False))
        if span > MAX_PIN_SPAN_M:
            raise ApiError(
                400,
                f"Your points are {span / 1000:.0f} km apart - that's too far for one track. "
                f"Keep tracks under about {LONG_ROUTE_M / 1000:.0f} km.",
            )
        try:
            base, notes = self._base_route(pins, loop)
        except ApiError:
            raise
        except Exception as exc:
            log.exception("routing failed")
            raise ApiError(500, f"Something went wrong while finding the route: {exc}") from None
        found = [base, *getattr(base, "alternatives", ())][:ROUTE_OPTIONS]
        routes = [r.reverse() if reverse else r for r in found]
        if routes[0].closed and routes[0].length_m < MIN_LOOP_M:
            raise ApiError(
                400,
                f"That loop is only {routes[0].length_m:.0f} m long - too short for a track. "
                "Add a point further away to make it bigger.",
            )
        options = [
            self._route_option(r, notes)
            for r in routes
            if not (r.closed and r.length_m < MIN_LOOP_M)
        ]
        return {
            **options[0],
            "snapped": [
                [round(p.snap_lat, 7), round(p.snap_lon, 7)] for p in base.pins[: len(pins)]
            ],
            "alternatives": options,
        }

    def roads(self, body: dict) -> dict:
        from driftmaps.app.tiles import MAX_TILES, parse_tile, tile_key

        raw = body.get("tiles")
        if not isinstance(raw, list) or not raw:
            raise ApiError(400, 'Send tiles: a list of map tiles like "14/4567/5987".')
        if len(raw) > MAX_TILES:
            raise ApiError(400, f"Ask for at most {MAX_TILES} map tiles at a time.")
        try:
            tiles = list(dict.fromkeys(parse_tile(t) for t in raw))
        except ValueError as exc:
            raise ApiError(400, str(exc)) from None
        stats: dict = {}
        box: dict = {}

        def work() -> None:
            try:
                box["got"] = self.tiles.get(tiles, stats=stats)
            except Exception as exc:  # raised below, in the request
                box["error"] = exc

        # The same time limit as for routes: a download that drags on goes on by itself and
        # fills the cache; the page gets what is there and asks for the rest again.
        store = self.tiles
        worker = threading.Thread(target=work, name="drift-maps-roads", daemon=True)
        worker.start()
        worker.join(self.route_limit_s)
        if "error" in box:
            raise box["error"]
        if "got" in box:
            found, error = box["got"]
        else:
            found = {t: d for t in tiles if (d := store.cached(t)) is not None}
            error = "slow"
            stats.setdefault("download_s", self.route_limit_s)
        nodes, ways = self.tiles.api_payload(found[t] for t in tiles if t in found)
        hint = None
        if stats.get("download_s", 0.0) >= SLOW_ROADS_S:
            from driftmaps.app.tiles import tile_bounds

            s_, w, n, e = tile_bounds(*tiles[0])
            hint = self.offline.hint((s_ + n) / 2, (w + e) / 2)
        return {
            "tiles": {tile_key(t): "ok" if t in found else "error" for t in tiles},
            "nodes": nodes,
            "ways": ways,
            "error": MAP_SERVERS_MESSAGE if error else None,
            "offline_hint": hint,
        }

    # -- what the user says of intersections (driftmaps.corrections) -----------------------------

    def intersections(self) -> dict:
        from dataclasses import asdict

        from driftmaps import corrections

        return {"intersections": [asdict(f) for f in corrections.load(self.settings.data_dir)]}

    def find_intersection(self, body: dict) -> dict:
        """The intersection nearest to a click, with what the user said of it before."""
        from driftmaps import corrections
        from driftmaps.app.tiles import nearest_junction, tiles_for_box

        lat, lon = _parse_place(body)
        found, error = self.tiles.get(tiles_for_box(lat - 1e-3, lon - 1e-3, lat + 1e-3, lon + 1e-3))
        at = nearest_junction(found.values(), lat, lon)
        if at is None:
            if error:
                raise ApiError(502, MAP_SERVERS_MESSAGE)
            raise ApiError(404, "No intersection there. Click right on one.")
        for f in corrections.load(self.settings.data_dir):
            if f.node == at["node"] or f.distance_m(at["lat"], at["lon"]) <= corrections.NEAR_M:
                at["control"] = f.control
        return at

    def fix_intersection(self, body: dict) -> dict:
        """Remember what stands at an intersection (`control` "auto": forget it)."""
        from driftmaps import corrections

        lat, lon = _parse_place(body)
        node, name, control = body.get("node", 0), body.get("name", ""), body.get("control")
        if isinstance(node, bool) or not isinstance(node, int) or not isinstance(name, str):
            raise ApiError(400, "Bad request: node must be a number and name text.")
        with self._lock:
            fixes = corrections.load(self.settings.data_dir)
            if control == "auto":
                fixes = corrections.without(fixes, lat, lon)
            else:
                try:
                    new = corrections.Correction(lat, lon, str(control), node, name[:120])
                except ValueError as exc:
                    raise ApiError(400, f"Bad request: {exc}.") from None
                fixes = corrections.with_fix(fixes, new)
            try:
                corrections.save(self.settings.data_dir, fixes)
            except OSError as exc:
                raise ApiError(500, f"Couldn't save that: {exc}") from None
        return self.intersections()

    def route_path(self, body: dict) -> dict:
        from driftmaps.geo.router import RouteError, route_from_path

        path = _parse_path(body.get("path"))
        path = [n for i, n in enumerate(path) if i == 0 or n != path[i - 1]]  # legs' joins
        if len(path) < 2:
            raise ApiError(400, "That route is too short - drive a bit further.")
        start_t = _parse_t(body, "start_t", 0.0)
        end_t = _parse_t(body, "end_t", 1.0)
        loop = bool(body.get("loop", False))
        osm, missing = self.tiles.for_nodes(path)
        if missing:
            raise ApiError(409, ROADS_GONE)
        try:
            route = route_from_path(osm, path, start_t, end_t, loop=loop)
        except RouteError as exc:
            raise ApiError(400, path_error_message(exc)) from None
        except Exception as exc:
            log.exception("route-path failed")
            raise ApiError(500, f"Something went wrong while making the route: {exc}") from None
        if route.closed and route.length_m < MIN_LOOP_M:
            raise ApiError(
                400,
                f"That loop is only {route.length_m:.0f} m long - too short for a track. "
                "Make it bigger.",
            )
        option = self._route_option(route, [])
        return {
            **option,
            "snapped": [[round(p.snap_lat, 7), round(p.snap_lon, 7)] for p in route.pins],
            "alternatives": [option],
        }

    def _route_option(self, route: Route, notes: list[str]) -> dict:
        """One route option as the page shows it (the route is kept by its id)."""
        route_id = self.routes.put(route)
        warnings_out = list(notes)
        if route.length_m > LONG_ROUTE_M:
            warnings_out.append(
                f"This road is {route.length_m / 1000:.1f} km long - over "
                f"{LONG_ROUTE_M / 1000:.0f} km, the build will take a long time and the track "
                "will be big."
            )
        if route.repeated_nodes():
            warnings_out.append(
                "The loop crosses itself at a junction (a figure 8) - check the line on the map."
                if route.closed
                else "The route crosses or runs over itself - check the line on the map."
            )
        try:
            if _coarse_only(route):
                warnings_out.append(COARSE_WARNING)
        except Exception:  # only a hint
            pass
        return {
            "route_id": route_id,
            "length_m": round(float(route.length_m), 1),
            "line": display_line(route),
            "names": road_names(route),
            "warnings": warnings_out,
            "loop": bool(route.closed),
        }

    def _route_for(self, body: dict) -> tuple[str, Route]:
        route_id = body.get("route_id")
        route = self.routes.get(route_id)
        if route is None:
            raise ApiError(404, ROUTE_GONE)
        return str(route_id), route

    def profile(self, body: dict) -> dict:
        import numpy as np

        from driftmaps.elevation import sources

        route_id, route = self._route_for(body)
        cached = self.routes.profile(route_id)
        if cached is not None:
            return cached
        pl = route.polyline(step_m=5.0)
        total = float(pl.s[-1])
        n = max(2, int(round(total / PROFILE_STEP_M)) + 1)
        s = np.linspace(0.0, total, n)
        lon = np.interp(s, pl.s, pl.lonlat[:, 0])
        lat = np.interp(s, pl.s, pl.lonlat[:, 1])
        try:
            smp = sources.sample_elevation(lon, lat, cache_dir=self.settings.cache_dir)
        except Exception as exc:
            if is_network_error(exc) or isinstance(exc, OSError):
                log.warning("elevation download failed: %s", exc)
                raise ApiError(
                    502, "Couldn't get elevation data - check your internet and try again."
                ) from None
            log.exception("elevation sampling failed")
            raise ApiError(500, f"Something went wrong reading elevation: {exc}") from None
        z = np.asarray(smp.heights, np.float64)
        ok = np.isfinite(z)
        if not ok.any():
            raise ApiError(
                502,
                "Couldn't get elevation data for this road - check your internet and try again.",
            )
        names = [str(x) for x in np.asarray(smp.source)[ok]]
        primary = max(set(names), key=names.count)
        res = np.asarray(smp.resolution_m, np.float64)[ok][np.array(names) == primary]
        info = smp.info.get(primary) if smp.info else None
        resolution = float(np.median(res)) if res.size else float("nan")
        result = {
            "s": [round(float(v), 1) for v in s],
            "z": [round(float(v), 2) if math.isfinite(v) else None for v in z],
            "source": getattr(info, "title", None) or primary,
            "resolution_m": resolution if math.isfinite(resolution) else None,
        }
        self.routes.set_profile(route_id, result)
        return result

    # -- builds ---------------------------------------------------------------------------------

    def build(self, body: dict) -> dict:
        if self.updater.busy():
            raise ApiError(409, "The app is installing an update - build again once it's back.")
        area = _parse_area(body.get("area"))  # free roam: corners instead of a route
        route_id, route = ("", None) if area is not None else self._route_for(body)
        loop = body.get("loop") if area is None else None
        if loop is not None and bool(loop) != bool(route.closed):
            raise ApiError(
                400,
                "That route isn't a loop - press Back to start and wait for the route first."
                if loop
                else "That route is a loop - turn off Back to start and wait for the route first.",
            )
        name = str(body.get("name") or "").strip()
        if not name:
            raise ApiError(400, "Give the track a name.")
        if len(name) > 80:
            raise ApiError(400, "That name is too long - keep it under 80 characters.")
        raw_id = body.get("track_id")
        if raw_id is not None and not isinstance(raw_id, str):
            raise ApiError(400, "The track id must be text.")
        try:
            track_id = app_track_id(name, raw_id)
        except ValueError:
            raise ApiError(
                400, "That track id can't be used - use letters, numbers and _ only."
            ) from None
        install = body.get("install", True)
        install = True if install is None else bool(install)
        opts = body.get("options") or {}
        if not isinstance(opts, dict):
            raise ApiError(400, "options must be an object.")
        try:
            density = float(opts.get("scenery_density", 1.0))
        except (TypeError, ValueError):
            raise ApiError(400, "scenery_density must be a number.") from None
        density = min(2.0, max(0.0, density)) if math.isfinite(density) else 1.0
        aerial = opts.get("aerial", "normal")
        if aerial not in ("off", "normal", "high"):
            raise ApiError(400, "aerial must be off, normal or high.")
        colours = opts.get("aerial_colours", "summer")
        if colours not in ("summer", "as_is"):
            raise ApiError(400, "aerial_colours must be summer or as_is.")
        models = opts.get("models", "simple")
        if models not in ("simple", "detailed"):
            raise ApiError(400, "models must be simple or detailed.")
        graphics = opts.get("graphics", "off")
        if graphics not in ("off", "normal", "high"):
            raise ApiError(400, "graphics must be off, normal or high.")
        detail = opts.get("detail", "normal")
        if detail == "auto":
            detail = self.monitor.suggestion().level
        if detail not in ("normal", "high", "max"):
            raise ApiError(400, "detail must be auto, normal, high or max.")

        folders = [self.settings.output_dir]
        if install:
            tracks = self.settings.tracks_dir()
            if tracks is None:
                raise ApiError(400, NO_AC_MESSAGE)
            folders.append(tracks)
        conflict = folder_conflict(track_id, folders)
        if conflict:
            raise ApiError(409, conflict)
        # Noted from now on, also while it waits in the queue: cut off, it can be continued.
        self.unfinished.begin(track_id, name, {**body, "name": name, "track_id": track_id})
        job = self.jobs.submit(
            BuildRequest(
                route_id=route_id,
                route=route,
                name=name,
                track_id=track_id,
                install=install,
                trees=bool(opts.get("trees", True)),
                buildings=bool(opts.get("buildings", True)),
                burlington_buildings=bool(opts.get("burlington_buildings", True)),
                guardrails=bool(opts.get("guardrails", True)),
                auto_guardrails=bool(opts.get("auto_guardrails", True)),
                scenery_density=density,
                aerial=aerial,
                aerial_colours=colours,
                graphics=graphics,
                detail=detail,
                lidar=bool(opts.get("lidar", True)),
                places=bool(opts.get("places", True)),
                area=area,
                models=models,
                parked_cars=bool(opts.get("parked_cars", True)),
                traffic_cars=bool(opts.get("traffic_cars", False)),
                body={**body, "name": name, "track_id": track_id},
            )
        )
        return {"job_id": job.id}

    # -- builds that didn't finish (app.unfinished) ----------------------------------------------

    def _job_ended(self, job) -> None:
        """Note why a build ended without a track, for "Continue"."""
        track_id = getattr(job.request, "track_id", None)
        snap = job.snapshot()
        if track_id and snap["state"] == "cancelled":
            self.unfinished.end(track_id, "stopped")
        elif track_id and snap["state"] == "error":
            self.unfinished.end(track_id, "failed", snap["error"])

    def builds(self) -> dict:
        """The build under way (so a page opened later can show it) and the builds that were
        cut off: which map, how far it was, why it ended and what continuing means."""
        from driftmaps.app import eta

        active = [j for j in self.jobs.active() if hasattr(j.request, "track_id")]
        busy = {j.request.track_id for j in active}
        history = eta.load_history(self.settings.data_dir / eta.HISTORY_FILE)
        out = []
        for note in self.unfinished.all():
            if note["track_id"] in busy:
                continue
            body = note["body"]
            kind = "area" if body.get("area") is not None else "route"
            route = self.routes.get(body.get("route_id")) if kind == "route" else None
            km = getattr(route, "length_m", 0.0) / 1000.0  # 0: size unknown, not scaled
            typical = eta.typical_total_s(history, kind, km or None)
            state = note.get("state")
            out.append({
                "track_id": note["track_id"],
                "name": note.get("name") or note["track_id"],
                "percent": int(round(100 * float(note.get("progress") or 0.0))),
                "step": note.get("step") or "",
                # "stopped" by the user, "failed", or "closed": the app went away under it
                "why": state if state in ("stopped", "failed") else "closed",
                "error": note.get("error"),
                "updated": note.get("updated"),
                "restarts": RESTARTS_NOTE
                + (f" A map like this took {eta.say_span(typical)} here." if typical else ""),
            })  # fmt: skip
        first = active[0] if active else None
        return {
            "active": None
            if first is None
            else {"job_id": first.id, "name": first.request.name,
                  "track_id": first.request.track_id},
            "unfinished": out[:MAX_UNFINISHED_SHOWN],
        }  # fmt: skip

    def continue_build(self, track_id: str) -> dict:
        """Build an unfinished map again, exactly as it was asked for."""
        note = self.unfinished.get(track_id)
        if note is None:
            raise ApiError(404, "That map isn't waiting to be continued any more.")
        if any(getattr(j.request, "track_id", None) == track_id for j in self.jobs.active()):
            raise ApiError(409, "That map is already being built.")
        try:
            started = self.build(dict(note["body"]))
        except ApiError as exc:
            if exc.status == 404:  # its route was cleared away: nothing to continue from
                self.unfinished.done(track_id)
                raise ApiError(
                    410, "That map's road isn't saved any more - draw it again and create it."
                ) from None
            raise
        return {**started, "name": note.get("name") or track_id}

    def forget_build(self, track_id: str) -> dict:
        if any(getattr(j.request, "track_id", None) == track_id for j in self.jobs.active()):
            raise ApiError(409, "That map is being built right now - stop it first.")
        self.unfinished.done(track_id)
        return self.builds()

    def job(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise ApiError(404, "That build isn't known (the app may have been restarted).")
        return job.snapshot()

    def cancel_job(self, job_id: str) -> dict:
        self.job(job_id)
        job = self.jobs.get(job_id)
        if job is not None and not self.jobs.cancel(job) and job.snapshot()["state"] == "running":
            raise ApiError(409, "The map is nearly done - its files are being written.")
        return self.job(job_id)

    # -- tracks -----------------------------------------------------------------------------------

    def _track_folders(self) -> list[tuple[Path, bool]]:
        out: list[tuple[Path, bool]] = []
        tracks = self.settings.tracks_dir()
        if tracks is not None:
            out.append((tracks, True))
        out.append((self.settings.output_dir, False))
        return out

    def tracks(self) -> list[dict]:
        found: dict[str, dict] = {}
        for base, installed in self._track_folders():
            try:
                folders = sorted(p for p in base.iterdir() if p.is_dir())
            except OSError:
                continue
            for folder in folders:
                try:
                    validate_track_id(folder.name)
                except ValueError:
                    continue
                if not is_driftmaps_track(folder):
                    continue
                entry = found.get(folder.name)
                if entry is None:
                    found[folder.name] = _track_info(folder) | {"installed": installed}
                elif installed:
                    entry["installed"] = True
        return sorted(found.values(), key=lambda t: str(t["built_at"]), reverse=True)

    def _our_folders(self, track_id: str, refused: str) -> list[Path]:
        """The folders (AC's, then the app's) holding our track `track_id`. Raises 400 for a
        bad id, 409 while it builds, 403 if only someone else's folder has that name (with
        "`track_id` wasn't made by this app, so it `refused`.") and 404 if there is none."""
        try:
            validate_track_id(track_id)
        except ValueError:
            raise ApiError(400, "That isn't a valid track id.") from None
        for job in self.jobs.active():
            if getattr(job.request, "track_id", None) == track_id:
                raise ApiError(409, "That track is being built right now - wait for it to finish.")
        ours: list[Path] = []
        foreign = False
        for base, _ in self._track_folders():
            folder = base / track_id
            if not (folder.exists() or folder.is_symlink()):
                continue
            if folder.is_dir() and is_driftmaps_track(folder):
                ours.append(folder)
            else:
                foreign = True
        if not ours:
            if foreign:
                raise ApiError(403, f"{track_id} wasn't made by this app, so it {refused}.")
            raise ApiError(404, f"There's no track called {track_id}.")
        return ours

    def delete_track(self, track_id: str) -> dict:
        ours = self._our_folders(track_id, "won't be deleted")
        for folder in ours:
            try:
                clear_track_folder(folder)
            except OSError as exc:
                log.warning("could not delete %s: %s", folder, exc)
                raise ApiError(
                    500,
                    f"Couldn't delete {folder} - close Assetto Corsa and Content Manager and "
                    "try again.",
                ) from None
        return {"ok": True}

    def share_track(self, track_id: str) -> dict:
        """Zip our track to `<app data>/shared/<id>.zip` (newest copy if there are two)."""
        ours = [f for f in self._our_folders(track_id, "can't be shared here") if not _skip_link(f)]
        if not ours:
            raise ApiError(403, f"{track_id} is a link to another folder, so it can't be shared.")
        folder = max(ours, key=lambda f: marker_built_at(f) or 0.0)  # ties: AC's copy
        name = str(_track_info(folder)["name"])
        zip_path = self.settings.data_dir / "shared" / f"{track_id}.zip"
        with self._share_lock:
            try:
                write_share_zip(folder, zip_path, share_readme(name, track_id))
                size = zip_path.stat().st_size
            except OSError as exc:
                log.warning("could not zip %s: %s", folder, exc)
                raise ApiError(
                    500,
                    f"Couldn't make the zip: {exc}. Close Assetto Corsa and Content Manager and "
                    "try again.",
                ) from None
        log.info("shared %s as %s (%d bytes)", folder, zip_path, size)
        return {
            "track_id": track_id,
            "name": name,
            "zip_path": str(zip_path),
            "folder": str(zip_path.parent),
            "size_mb": round(size / 1_048_576, 1),
        }

    def open_folder(self, body: dict) -> dict:
        """Show a folder (or a file's folder) of the app data folder in the file manager."""
        raw = body.get("path")
        if not isinstance(raw, str) or not raw.strip():
            raise ApiError(400, "Send the path of the folder to open.")
        path = Path(raw.strip())
        if not path.is_absolute():
            raise ApiError(400, "Send the full path of the folder to open.")
        try:
            base = self.settings.data_dir.resolve()
            real = path.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ApiError(404, "That folder isn't there any more.") from None
        if not real.is_relative_to(base):
            raise ApiError(403, "The app only opens its own folders.")
        folder = real if real.is_dir() else real.parent
        try:
            open_in_file_manager(folder)
        except OSError as exc:
            raise ApiError(500, f"Couldn't open {folder}: {exc}") from None
        return {"ok": True, "folder": str(folder)}

    def install_touge(self) -> dict:
        """Install the Touge Battle New Mode; writes only `<AC>/extension/lua/new-modes/
        acmg-touge/` (via a temporary sibling folder), and never over a folder that isn't ours."""
        from driftmaps import csp_modes

        ac = self.settings.ac_root()
        if ac is None:
            raise ApiError(
                409, "Tell the app where Assetto Corsa is first (the button at the top right)."
            )
        if not csp_modes.has_csp(ac):
            raise ApiError(
                409,
                "Custom Shaders Patch isn't installed in this Assetto Corsa. Install CSP 0.2.11 "
                "or newer first (Content Manager: Settings, then Custom Shaders Patch).",
            )
        dest = csp_modes.new_modes_dir(ac) / csp_modes.TOUGE_MODE_ID
        if _skip_link(dest) or (dest.exists() and not csp_modes.is_ours(dest)):
            raise ApiError(
                409, f"{dest} is already there and wasn't put there by this app, so it was left."
            )
        try:
            folders = csp_modes.install_touge(ac)
        except csp_modes.ModeInstallError as exc:
            raise ApiError(500, f"Couldn't install the touge mode: {exc}") from None
        except OSError as exc:
            log.warning("could not install the touge mode: %s", exc)
            raise ApiError(
                500,
                f"Couldn't install the touge mode ({exc}). Close Assetto Corsa and Content "
                "Manager and try again.",
            ) from None
        log.info("installed the touge mode in %s", folders[0])
        return {"ok": True, "mode_id": csp_modes.TOUGE_MODE_ID, "folder": str(folders[0])}

    def install_gps(self) -> dict:
        from driftmaps import csp_apps

        return self._install_app(csp_apps.GPS_APP_ID, "GPS")

    def sync_teleport(self) -> None:
        """`csp_apps.sync_teleport` on our installed tracks; a failure is only logged."""
        from driftmaps import csp_apps

        try:
            ac = self.settings.ac_root()
            if ac is not None:
                csp_apps.sync_teleport(ac)
        except Exception:
            log.warning("could not switch teleport on or off", exc_info=True)

    def install_monitor(self) -> dict:
        from driftmaps import csp_apps

        return self._install_app(csp_apps.MONITOR_APP_ID, "monitor")

    def _install_app(self, app_id: str, label: str) -> dict:
        """Install one of our in-game apps; writes only `<AC>/apps/lua/<app_id>/` (via a
        temporary sibling folder), and never over a folder that isn't ours."""
        from driftmaps import csp_apps, csp_modes

        ac = self.settings.ac_root()
        if ac is None:
            raise ApiError(
                409, "Tell the app where Assetto Corsa is first (the button at the top right)."
            )
        if not csp_modes.has_csp(ac):
            raise ApiError(
                409,
                "Custom Shaders Patch isn't installed in this Assetto Corsa. Install CSP 0.2.11 "
                "or newer first (Content Manager: Settings, then Custom Shaders Patch).",
            )
        dest = csp_apps.app_dir(ac, app_id)
        if _skip_link(dest) or (dest.exists() and not csp_modes.is_ours(dest)):
            raise ApiError(
                409, f"{dest} is already there and wasn't put there by this app, so it was left."
            )
        try:
            folder = csp_apps.install_app(ac, app_id)
        except csp_apps.ModeInstallError as exc:
            raise ApiError(500, f"Couldn't install the {label}: {exc}") from None
        except OSError as exc:
            log.warning("could not install the %s: %s", label, exc)
            raise ApiError(
                500,
                f"Couldn't install the {label} ({exc}). Close Assetto Corsa and Content Manager "
                "and try again.",
            ) from None
        log.info("installed the %s in %s", label, folder)
        if app_id == csp_apps.GPS_APP_ID:
            self.sync_teleport()
        return {"ok": True, "app_id": app_id, "folder": str(folder)}


# ---------------------------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------------------------


def static_root():
    """The `static/` folder inside the package, as an importlib.resources Traversable."""
    return importlib.resources.files("driftmaps.app").joinpath("static")


def read_static(path: str) -> tuple[bytes, str] | None:
    """(bytes, content type) for a request path, or None. `/` is index.html; a `/static/`
    prefix is optional; unknown paths without a file extension fall back to index.html."""
    # Decode first, then split: an encoded "%2F" must not hide a ".." inside one segment.
    parts = [p for p in urllib.parse.unquote(path).split("/") if p]
    if parts and parts[0] == "static":
        parts = parts[1:]
    if not parts:
        parts = ["index.html"]
    if any(p in (".", "..") or "\\" in p or ":" in p or "\0" in p for p in parts):
        return None
    candidates = [parts]
    if "." not in parts[-1]:
        candidates.append(["index.html"])
    for cand in candidates:
        res = static_root()
        try:
            for p in cand:
                res = res.joinpath(p)
            if res.is_file():
                suffix = "." + cand[-1].rsplit(".", 1)[-1].lower() if "." in cand[-1] else ""
                ctype = _CONTENT_TYPES.get(suffix, "application/octet-stream")
                return res.read_bytes(), ctype
        except (OSError, ValueError):
            continue
    return None


class _Handler(BaseHTTPRequestHandler):
    server: AppHTTPServer
    server_version = "AssettoCorsaMapGenerator"
    sys_version = ""

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib name
        log.debug("%s - %s", self.address_string(), format % args)

    # -- responses ------------------------------------------------------------------------------

    def _send(self, status: int, body: bytes, ctype: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, status: int, payload: object) -> None:
        body = json.dumps(payload, default=_json_default, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    # -- request checks -------------------------------------------------------------------------

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        return name in _LOCAL_HOSTS

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        parts = urllib.parse.urlsplit(origin.strip().lower())
        try:
            port = parts.port
        except ValueError:
            return False
        return (
            parts.scheme == "http"
            and (parts.hostname or "") in {"127.0.0.1", "localhost", "::1"}
            and port == self.server.server_port
        )

    def _read_body(self) -> None:
        """Take in what was sent, also for a request that is refused or needs none of it:
        closing the connection with some of it unread makes Windows abort the connection, and
        the answer can be lost (WinError 10053)."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise ApiError(400, "Bad request.") from None
        if length > MAX_BODY_BYTES:
            raise ApiError(413, "Request too big.")
        self.raw = self.rfile.read(length) if length > 0 else b""

    def _body(self) -> dict:
        raw = self.raw
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise ApiError(400, "Bad request: the body isn't JSON.") from None
        if not isinstance(data, dict):
            raise ApiError(400, "Bad request: send a JSON object.")
        return data

    # -- dispatch -------------------------------------------------------------------------------

    def _handle(self, method: str) -> None:
        path = urllib.parse.urlsplit(self.path).path
        try:
            self._read_body()
            if not self._host_ok():
                raise ApiError(403, "This app only answers on 127.0.0.1.")
            if method in ("POST", "DELETE") and not self._origin_ok():
                raise ApiError(403, "Requests must come from the app's own page.")
            if path == "/api" or path.startswith("/api/"):
                self._api(method, path)
            elif method in ("GET", "HEAD"):
                self._static(path)
            else:
                raise ApiError(405, "Not allowed.")
        except ApiError as exc:
            self._json(exc.status, {**exc.extra, "error": exc.message})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            log.exception("error handling %s %s", method, path)
            try:
                self._error(500, f"Something went wrong in the app: {exc}")
            except OSError:
                pass

    def _api(self, method: str, path: str) -> None:
        app = self.server.app
        segs = [urllib.parse.unquote(s) for s in path.split("/")[2:] if s]
        key = (method, segs[0] if segs else "", len(segs))
        app.page_seen.set()
        app.last_call = time.monotonic()
        if key == ("GET", "status", 1):
            self._json(200, app.status())
        elif key == ("POST", "settings", 1):
            self._json(200, app.set_settings(self._body()))
        elif key == ("POST", "route", 1):
            self._json(200, app.route(self._body()))
        elif key == ("POST", "roads", 1):
            self._json(200, app.roads(self._body()))
        elif key == ("GET", "intersections", 1):
            self._json(200, app.intersections())
        elif key == ("POST", "intersections", 1):
            self._json(200, app.fix_intersection(self._body()))
        elif key == ("POST", "intersections", 2) and segs[1] == "find":
            self._json(200, app.find_intersection(self._body()))
        elif key == ("POST", "route-path", 1):
            self._json(200, app.route_path(self._body()))
        elif key == ("POST", "profile", 1):
            self._json(200, app.profile(self._body()))
        elif key == ("POST", "build", 1):
            self._json(200, app.build(self._body()))
        elif key == ("GET", "jobs", 2):
            self._json(200, app.job(segs[1]))
        elif key == ("POST", "jobs", 3) and segs[2] == "cancel":
            self._json(200, app.cancel_job(segs[1]))
        elif key == ("GET", "builds", 1):
            self._json(200, app.builds())
        elif key == ("POST", "builds", 3) and segs[2] == "continue":
            self._body()
            self._json(200, app.continue_build(segs[1]))
        elif key == ("DELETE", "builds", 2):
            self._json(200, app.forget_build(segs[1]))
        elif key == ("GET", "tracks", 1):
            self._json(200, app.tracks())
        elif key == ("DELETE", "tracks", 2):
            self._json(200, app.delete_track(segs[1]))
        elif key == ("POST", "tracks", 3) and segs[2] == "share":
            self._json(200, app.share_track(segs[1]))
        elif key == ("POST", "open-folder", 1):
            self._json(200, app.open_folder(self._body()))
        elif key == ("POST", "install-touge", 1):
            self._json(200, app.install_touge())
        elif key == ("POST", "install-gps", 1):
            self._json(200, app.install_gps())
        elif key == ("POST", "install-monitor", 1):
            self._json(200, app.install_monitor())
        elif key == ("GET", "monitor", 1):
            self._json(200, app.monitor.status())
        elif key == ("GET", "update", 1):
            self._json(200, app.update_state())
        elif key == ("POST", "update", 2) and segs[1] == "check":
            self._json(200, app.update_check())
        elif key == ("POST", "update", 2) and segs[1] == "install":
            self._json(200, app.update_install())
        elif key == ("GET", "ahead", 1):
            self._json(200, app.ahead.status())
        elif key[:2] == ("POST", "ahead") and key[2] == 2 and segs[1] in ("start", "cancel"):
            self._body()
            self._json(200, app.ahead_action(segs[1]))
        elif key == ("GET", "offline", 1):
            self._json(200, app.offline_status())
        elif key[:2] == ("POST", "offline") and key[2] == 2 and segs[1] in _OFFLINE_ACTIONS:
            self._json(200, app.offline_action(segs[1], self._body()))
        else:
            known = {
                "status",
                "settings",
                "route",
                "roads",
                "intersections",
                "route-path",
                "profile",
                "build",
                "jobs",
                "builds",
                "tracks",
                "open-folder",
                "install-touge",
                "install-gps",
                "install-monitor",
                "monitor",
                "offline",
                "ahead",
                "update",
            }
            if segs and segs[0] in known:
                raise ApiError(405, "Not allowed.")
            raise ApiError(404, "Unknown API address.")

    def _static(self, path: str) -> None:
        found = read_static(path)
        if found is None:
            if path in ("/", "/index.html"):
                raise ApiError(503, "The app's page files are missing - reinstall the app.")
            self._send(404, b"Not found\n", "text/plain; charset=utf-8")
            return
        body, ctype = found
        self._send(200, body, ctype, cache="no-cache")

    def do_GET(self) -> None:  # noqa: N802 - stdlib name
        self._handle("GET")

    def do_HEAD(self) -> None:  # noqa: N802
        self._handle("HEAD")

    def do_POST(self) -> None:  # noqa: N802
        self._handle("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle("DELETE")

    def do_PUT(self) -> None:  # noqa: N802
        self._handle("PUT")

    def do_OPTIONS(self) -> None:  # noqa: N802 - no CORS: other sites may not call the API
        self._handle("OPTIONS")


class AppHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server bind a port already in use; never set it.
    allow_reuse_address = sys.platform != "win32"

    def __init__(self, address: tuple[str, int], app: App) -> None:
        self.app = app
        super().__init__(address, _Handler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind calls socket.getfqdn(), which can stall for seconds on Windows.
        import socketserver

        socketserver.TCPServer.server_bind(self)
        self.server_name = HOST
        self.server_port = self.server_address[1]


class AppServer:
    """The HTTP server for an `App` on 127.0.0.1. `port=None` tries 8765..8774, then any free
    port; `port=0` takes any free port; another number must be free."""

    def __init__(self, app: App | None = None, port: int | None = None) -> None:
        self.app = app or App()
        self.httpd = self._bind(port)
        self._thread: threading.Thread | None = None
        self.app.port = self.port
        self.app.shutdown_hook = self.request_stop
        self.app.monitor.start()
        # Custom Shaders Patch may have gone since: our tracks must then not ask for it.
        threading.Thread(target=self.app.sync_teleport, name="drift-maps-csp", daemon=True).start()

    def _bind(self, port: int | None) -> AppHTTPServer:
        if port is not None:
            return AppHTTPServer((HOST, port), self.app)
        for p in range(DEFAULT_PORT, DEFAULT_PORT + PORT_TRIES):
            try:
                return AppHTTPServer((HOST, p), self.app)
            except OSError:
                continue
        return AppHTTPServer((HOST, 0), self.app)

    @property
    def port(self) -> int:
        return self.httpd.server_address[1]

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}/"

    def start(self) -> AppServer:
        """Serve on a background thread (tests, embedding)."""
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, name="drift-maps-http", daemon=True
        )
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def request_stop(self) -> None:
        """Stop serving, from any thread (the updater): `serve_forever` returns."""
        threading.Thread(target=self.httpd.shutdown, name="drift-maps-stop", daemon=True).start()

    def stop(self) -> None:
        if self._thread is not None:
            self.httpd.shutdown()
            self._thread.join(5)
            self._thread = None
        self.httpd.server_close()
        self.app.close()


def running_instance(port: int = DEFAULT_PORT, timeout: float = 1.5) -> str | None:
    """The URL of this app already running on `port`, if it is (else None)."""
    url = f"http://{HOST}:{port}/"
    try:
        req = urllib.request.Request(url + "api/status", headers={"Accept": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    return url if isinstance(data, dict) and data.get("app") == APP_NAME else None


def _say(text: str) -> None:
    if sys.stdout is not None:  # a windowed (no console) frozen app has no stdout
        try:
            print(text, flush=True)
        except OSError:
            pass


def _setup_logging(data_dir: Path) -> None:
    root = logging.getLogger()
    if getattr(root, "_driftmaps_app", False):
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(data_dir / "app.log", mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        fh.setLevel(logging.INFO)
        root.addHandler(fh)
    except OSError:
        pass
    if sys.stderr is not None:
        sh = logging.StreamHandler()
        sh.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        sh.setLevel(logging.WARNING)
        root.addHandler(sh)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    root._driftmaps_app = True  # type: ignore[attr-defined]


def _paint_ahead(app: App) -> None:
    """Paint the textures every track has while the user looks at the map: the first build after
    an update would spend most of a minute on them."""
    try:
        from driftmaps.build import paint_ahead

        paint_ahead(app.settings.cache_dir, app.monitor.suggestion().level)
    except Exception:  # noqa: BLE001 - the build paints them itself
        log.warning("couldn't paint the textures ahead", exc_info=True)


def _open_server(settings: Settings, port: int | None, tries: int = 1) -> AppServer:
    """The app on its port. The background copy tries for a while: the app whose window was
    closed may hold the port a moment longer."""
    for left in range(tries - 1, -1, -1):
        app = App(settings)
        try:
            return AppServer(app, port)
        except OSError:
            app.close()
            if not left:
                raise
            time.sleep(0.5)
    raise OSError("no tries")  # not reached


def run(
    port: int | None = None,
    open_browser: bool = True,
    data_dir: Path | str | None = None,
    after_update: bool = False,
) -> None:
    """Start the app and serve until Ctrl+C (or an update closes it): print the URL and open
    it in the browser.

    With `port=None`, if this app already runs on 8765 its page is just opened again. With
    `after_update` (the installer restarted it) the page the user had open reloads itself, so
    the browser opens only if no page has called within AFTER_UPDATE_REOPEN_S.
    """
    from driftmaps.app import closeguard

    settings = Settings(data_dir)
    _setup_logging(settings.data_dir)
    # The copy started when the window was closed during a build (see closeguard): the app it
    # replaces still holds the port for a moment.
    background = closeguard.is_background()
    if background:
        closeguard.wait_for_old(lambda: running_instance(port or DEFAULT_PORT))
    if port is None:
        existing = running_instance(DEFAULT_PORT)
        if existing:
            _say(f"{APP_NAME} is already running at {existing}")
            if open_browser:
                webbrowser.open(existing)
            return
    try:
        server = _open_server(settings, port, tries=20 if background else 1)
    except OSError as exc:
        _say(f"Couldn't start the app on port {port}: {exc}")
        raise SystemExit(1) from None
    url = server.url
    _say(f"{APP_NAME} is running at {url}")
    _say("Keep this window open while you use the app. Press Ctrl+C to stop it.")
    log.info("serving at %s (data folder %s)", url, settings.data_dir)
    app = server.app
    if after_update:
        app.updater.record(f"started after an update, now {app.updater.current}")

        def reopen() -> None:
            if not app.page_seen.is_set():
                webbrowser.open(url)

        timer = threading.Timer(AFTER_UPDATE_REOPEN_S, reopen)
        timer.daemon = True
        timer.start()
    elif open_browser:
        threading.Timer(0.3, webbrowser.open, args=(url,)).start()
    closeguard.install(app)  # Windows: closing the window during a build asks, never loses it
    if background:
        threading.Thread(
            target=closeguard.background, args=(app, server.request_stop),
            name="drift-maps-background", daemon=True,
        ).start()  # fmt: skip
    app.updater.start_background_check()
    ahead = threading.Timer(PAINT_AHEAD_S, _paint_ahead, args=(app,))
    ahead.daemon = True
    ahead.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _say("Stopping.")
        if app.jobs.active():  # Ctrl+C during a build: say that it isn't lost
            _say("A map was being made. Open the app again and click Continue this map.")
    finally:
        server.stop()
