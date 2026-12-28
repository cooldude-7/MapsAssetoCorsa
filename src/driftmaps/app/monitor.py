"""How the player's tracks run in the game: the report of the in-game monitor plus what the
graphics card says meanwhile.

`csp/apps/acmg-monitor` writes `Documents/Assetto Corsa/logs/acmg-monitor.json` every few seconds
of driving. While that file is fresh, a thread here also asks `nvidia-smi` how busy the card is.
The last drives are kept in `<app data>/drives.json`, only on this PC. The page's "Copy report"
gives the player a text to send by hand; the app itself sends nothing.
"""

from __future__ import annotations

import json
import logging
import math
import os
import statistics
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from driftmaps import detail
from driftmaps.ac.scene import MARKER_FILE, marker_value
from driftmaps.pc_specs import GpuLoad, Specs, gpu_load, read_specs

__all__ = ["ENV_AC_LOGS", "Monitor", "ac_logs_dir"]

log = logging.getLogger(__name__)

ENV_AC_LOGS = "DRIFTMAPS_AC_LOGS"
REPORT_FILE = "acmg-monitor.json"
KEEP = 20  # drives
POLL_S = 5.0
FRESH_S = 15.0  # the game writes every 5 s while driving
MAX_BYTES = 64_000
_NUMBERS = ("seconds", "moving_seconds", "fps_usual", "fps_low", "fps_best", "vram_used",
            "vram_budget", "width", "height")  # fmt: skip


def ac_logs_dir() -> Path | None:
    """`Documents/Assetto Corsa/logs`, also when Windows moved Documents (OneDrive)."""
    if os.environ.get(ENV_AC_LOGS):
        return Path(os.environ[ENV_AC_LOGS])
    if sys.platform != "win32":
        return None
    import ctypes

    buf = ctypes.create_unicode_buffer(260)
    if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) != 0:  # 5: Documents
        return None
    return Path(buf.value) / "Assetto Corsa" / "logs"


def _number(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
        return None
    return float(v)


def read_report(path: Path) -> dict | None:
    """The in-game report, checked; None while there is none or it is being written."""
    try:
        if path.stat().st_size > MAX_BYTES:
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or raw.get("version") != 1:
        return None
    out: dict[str, object] = {k: _number(raw.get(k)) for k in _NUMBERS}
    if not out["seconds"] or not out["fps_usual"] or not out["fps_low"]:
        return None
    for k in ("track", "csp", "start"):
        out[k] = str(raw.get(k) or "")[:120]
    slow = raw.get("slow")
    out["slow"] = [
        {k: float(c[k]) for k in ("x", "z", "fps")}
        for c in (slow if isinstance(slow, list) else [])[:5]
        if isinstance(c, dict)
        and all(
            isinstance(c.get(k), (int, float)) and math.isfinite(c[k]) for k in ("x", "z", "fps")
        )
    ]
    return out


class Monitor:
    def __init__(
        self,
        data_dir: Path,
        tracks_dir: Callable[[], Path | None],
        *,
        logs_dir: Callable[[], Path | None] = ac_logs_dir,
        load: Callable[[], GpuLoad | None] = gpu_load,
        specs: Callable[[], Specs] = read_specs,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path = Path(data_dir) / "drives.json"
        self.tracks_dir, self.logs_dir = tracks_dir, logs_dir
        self._load, self._read_specs, self._clock = load, specs, clock
        self._specs: Specs | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._readings: tuple[str, list[GpuLoad]] = ("", [])
        self._seen: float | None = None
        self.drives: list[dict] = self._load_drives()
        self._thread: threading.Thread | None = None

    # -- the thread -----------------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="monitor", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(POLL_S):
            try:
                self.poll()
            except Exception:  # never the reason the app stops working
                log.exception("the monitor failed")

    def poll(self) -> None:
        """Take over a new report; read the graphics card while the game is being driven."""
        folder = self.logs_dir()
        if folder is None:
            return
        path = folder / REPORT_FILE
        try:
            changed = path.stat().st_mtime
        except OSError:
            return
        fresh = self._clock() - changed < FRESH_S
        if not fresh and changed == self._seen:
            return
        reading = self._load() if fresh else None
        report = read_report(path)
        if report is None:
            return
        with self._lock:
            self._seen = changed
            key = f"{report['start']} {report['track']}"
            if self._readings[0] != key:
                self._readings = (key, [])
            if reading is not None:
                self._readings[1].append(reading)
            self._keep(key, report, self._readings[1])

    def _keep(self, key: str, report: dict, readings: list[GpuLoad]) -> None:
        old = next((d for d in self.drives if d["key"] == key), None)
        drive = {**report, "key": key, "level": old["level"] if old else self._level(report)}
        for k in ("gpu_busy", "gpu_used_mb", "gpu_total_mb"):
            drive[k] = old.get(k) if old else None
        if readings:
            drive["gpu_busy"] = round(statistics.median(r.busy for r in readings), 1)
            drive["gpu_used_mb"] = max(r.used_mb for r in readings)
            drive["gpu_total_mb"] = readings[-1].total_mb
        self.drives = ([d for d in self.drives if d["key"] != key] + [drive])[-KEEP:]
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.drives), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as exc:
            log.warning("could not save the measured drives: %s", exc)

    def _level(self, report: dict) -> str | None:
        """The detail level the driven track was built with (the marker in its folder)."""
        tracks, name = self.tracks_dir(), str(report["track"]).split("/")[0]
        if tracks is None or not name or name != Path(name).name or name in (".", ".."):
            return None
        folder = tracks / name
        if not (folder / MARKER_FILE).is_file():
            return None  # not one of ours
        level = marker_value(folder, "detail")
        return level if level in detail.LEVELS else "normal"  # before levels existed

    def _load_drives(self) -> list[dict]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        need = ("key", "seconds", "fps_usual", "fps_low", "level", "track")
        rows = raw if isinstance(raw, list) else []
        return [d for d in rows if isinstance(d, dict) and all(k in d for k in need)][-KEEP:]

    # -- answers --------------------------------------------------------------------------------

    @property
    def specs(self) -> Specs:
        if self._specs is None:
            self._specs = self._read_specs()
        return self._specs

    def last(self) -> dict | None:
        """The last drive long enough to judge, on a track this app made."""
        with self._lock:
            for d in reversed(self.drives):
                if d["seconds"] >= detail.MIN_SECONDS and d["level"]:
                    return d
        return None

    def suggestion(self) -> detail.Suggestion:
        return detail.suggest(self.specs, _drive(self.last()))

    def status(self) -> dict:
        d = self.last()
        drive = _drive(d)
        s = self.suggestion()
        return {
            "specs": self.specs.to_dict(),
            "suggested": {"level": s.level, "measured": s.measured, "why": s.why},
            "drive": None if d is None or drive is None else {
                **{k: d.get(k) for k in ("track", "level", "seconds", "fps_usual", "fps_low",
                                         "gpu_busy", "width", "height", "slow")},
                "spare_mb": drive.spare_mb, "fps_possible": drive.fps_possible,
                "vram_used_mb": drive.vram_used_mb, "vram_total_mb": drive.vram_total_mb,
            },
        }  # fmt: skip


def _drive(d: dict | None) -> detail.Drive | None:
    if d is None:
        return None
    return detail.Drive(
        seconds=d["seconds"], fps_usual=d["fps_usual"], fps_low=d["fps_low"], level=d["level"],
        gpu_busy=d.get("gpu_busy"),
        vram_used_mb=d.get("gpu_used_mb") or d.get("vram_used"),
        vram_total_mb=d.get("gpu_total_mb") or d.get("vram_budget"),
    )  # fmt: skip
