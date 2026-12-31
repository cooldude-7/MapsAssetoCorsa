"""A town in pieces: a fixed grid of free roam squares, built one after another.

`build_town` builds every square of a `TownGrid` as its own free roam track (`driftmaps.area`),
each in a process of its own, so memory never grows past one square and a crash, a closed
laptop or a power cut loses one square, not the night. The state is kept in
`<out>/<id>_town/town.json`; running the same command again continues where it stopped.

The grid lines are fixed numbers (`anchor + k * step`): a square is the same square whatever
the grid's size, and two neighbours share their edge exactly. What is NOT done here: joining
the squares into one map in the game. See docs/OPEN_WORLD.md."""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from driftmaps.geo.area import M_PER_DEG, AreaSpec

__all__ = ["Square", "SquareRun", "TownError", "TownGrid", "build_town", "edge_report",
           "free_memory_gb"]

STATE_VERSION = 1
STATE_FILE = "town.json"
# A square of the grid: the same limits as one free roam map, and not so small that most
# squares have no street long enough for the start line.
MIN_SQUARE_M = 400.0
MAX_SQUARE_M = 2500.0
MAX_SQUARES = 2500
SQUARE_TIMEOUT_S = 3 * 3600.0  # a build stuck longer than this is stopped; the next one starts

TODO, BUILDING, BUILT, FAILED, SKIPPED = "todo", "building", "built", "failed", "skipped"


class TownError(ValueError):
    """The grid cannot be built or continued; the message says why in plain words."""


@dataclass(frozen=True)
class Square:
    """One square of the grid: `row` counts from the south, `col` from the west."""

    row: int
    col: int
    spec: AreaSpec

    @property
    def key(self) -> str:
        return f"r{self.row}c{self.col}"

    @property
    def area_arg(self) -> str:
        """For `build --area`: `repr` keeps every digit, so the edges stay exact."""
        s = self.spec
        return f"{s.south!r},{s.west!r},{s.north!r},{s.east!r}"


@dataclass(frozen=True)
class TownGrid:
    """`cols` x `rows` squares of `square_m`, from the south-west corner (`south`, `west`).

    The line between two squares is `south + j * dlat` or `west + i * dlon`, and both steps
    depend only on the corner and the square's size. So a grid can be made bigger later
    without moving a square, and both neighbours get the very same number for their edge."""

    south: float
    west: float
    square_m: float
    cols: int
    rows: int

    def __post_init__(self) -> None:
        if not (-85.0 <= self.south <= 85.0 and -180.0 <= self.west <= 180.0):
            raise TownError("the grid's corner is not a place on Earth")
        if not MIN_SQUARE_M <= self.square_m <= MAX_SQUARE_M:
            raise TownError(
                f"a square must be {MIN_SQUARE_M / 1000:g} to {MAX_SQUARE_M / 1000:g} km wide"
            )
        if self.cols < 1 or self.rows < 1 or self.cols * self.rows > MAX_SQUARES:
            raise TownError(f"the grid must have 1 to {MAX_SQUARES} squares")

    @property
    def dlat(self) -> float:
        return self.square_m / M_PER_DEG

    @property
    def dlon(self) -> float:
        return self.dlat / max(math.cos(math.radians(self.south)), 0.1)

    def lat_line(self, j: int) -> float:
        return self.south + j * self.dlat

    def lon_line(self, i: int) -> float:
        return self.west + i * self.dlon

    def square(self, row: int, col: int) -> Square:
        spec = AreaSpec(self.lat_line(row), self.lon_line(col),
                        self.lat_line(row + 1), self.lon_line(col + 1))  # fmt: skip
        return Square(row, col, spec)

    def squares(self) -> list[Square]:
        """South to north, west to east in each row."""
        return [self.square(r, c) for r in range(self.rows) for c in range(self.cols)]

    @classmethod
    def covering(cls, spec: AreaSpec, square_m: float) -> TownGrid:
        """The smallest grid from the box's south-west corner that covers the box."""
        grid = cls(spec.south, spec.west, square_m, 1, 1)
        rows = math.ceil((spec.north - spec.south) / grid.dlat - 1e-9)
        cols = math.ceil((spec.east - spec.west) / grid.dlon - 1e-9)
        return cls(spec.south, spec.west, square_m, max(cols, 1), max(rows, 1))


@dataclass
class SquareRun:
    """How one square's build ended."""

    code: int  # 0: built
    seconds: float
    peak_mb: float | None = None  # the build's highest memory use, where it can be measured
    message: str = ""  # the last "error: ..." line of the build, if it gave one
    # What the build could not download and went without ("... unavailable (...)" warnings):
    # the square is whole to drive, but poorer than it should be.
    missing: tuple[str, ...] = ()


Runner = Callable[[Square, str, Path], SquareRun]


def free_memory_gb() -> float | None:
    """Memory that can be used right now; None where it cannot be read."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong)
                    for n in ("total", "avail", "tpage", "apage", "tvirt", "avirt", "aext")
                ]

            st = Status()
            st.length = ctypes.sizeof(st)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return None
            return st.avail / 2**30
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _peak_mb(pid: int) -> float | None:
    """The highest memory use of a running process so far (Linux only)."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return None


def _last_error(log: Path) -> str:
    """The build's own last word when it refused the square ("error: ..."), else ""."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    if any(ln.startswith("Traceback") for ln in lines):
        return ""  # a crash, not a refusal
    for ln in reversed(lines):
        if ln.strip():
            return ln.strip()[7:] if ln.startswith("error: ") else ""
    return ""


def _last_line(log: Path) -> str:
    """The last thing a build that crashed said (the error's own line), kept short."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((ln.strip()[:160] for ln in reversed(lines) if ln.strip()), "")


def _went_without(log: Path) -> tuple[str, ...]:
    """The build's warnings about data it could not get, without the server's own words."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ()
    went = re.compile(r"warning\s+(.*?\b(?:unavailable|could not be downloaded))")
    found = [m[1].strip() for ln in lines if (m := went.match(ln))]
    return tuple(dict.fromkeys(found))


def subprocess_runner(
    out_dir: Path,
    name: str,
    build_args: Sequence[str],
    *,
    low_priority: bool = True,
    timeout_s: float = SQUARE_TIMEOUT_S,
    command: Callable[[Square, str], list[str]] | None = None,
) -> Runner:
    """Each square as `python -m driftmaps build --area ...` in a process of its own.
    `command`: another program to run instead (tests)."""

    def build_command(sq: Square, track_id: str) -> list[str]:
        return [sys.executable, "-m", "driftmaps", "build", "--area", sq.area_arg, "--exact-area",
                "--name", f"{name} {sq.key}", "--id", track_id, "--out", str(out_dir),
                *build_args]  # fmt: skip

    def run(sq: Square, track_id: str, log: Path) -> SquareRun:
        cmd = (command or build_command)(sq, track_id)
        kw: dict = {}
        if low_priority and sys.platform == "win32":
            kw["creationflags"] = 0x00004000  # BELOW_NORMAL_PRIORITY_CLASS
        elif low_priority and shutil.which("nice"):
            cmd = ["nice", "-n", "15", *cmd]
        t0 = time.monotonic()
        peak = None
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        with open(log, "w", encoding="utf-8") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, **kw)
            try:
                while proc.poll() is None:
                    peak = max(peak or 0.0, _peak_mb(proc.pid) or 0.0) or None
                    if time.monotonic() - t0 > timeout_s:
                        proc.kill()
                        proc.wait()
                        return SquareRun(-9, time.monotonic() - t0, peak,
                                         f"stopped after {timeout_s / 60:.0f} minutes")  # fmt: skip
                    time.sleep(0.5)
            except BaseException:  # Ctrl+C: don't leave the build running behind us
                proc.kill()
                proc.wait()
                raise
        return SquareRun(proc.returncode, time.monotonic() - t0, peak, _last_error(log),
                         _went_without(log))  # fmt: skip

    return run


def _now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _save(path: Path, state: dict) -> None:
    """Whole file or nothing: a crash while writing never leaves half a state file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def load_state(town_dir: Path) -> dict | None:
    path = Path(town_dir) / STATE_FILE
    if not path.is_file():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise TownError(f"{path} cannot be read ({e}); delete it to start again") from None
    if state.get("version") != STATE_VERSION:
        raise TownError(f"{path} was written by another version; use a new --id or --out")
    return state


def _kn5_mb(track: Path) -> float | None:
    files = list(track.glob("*.kn5")) if track.is_dir() else []
    return sum(f.stat().st_size for f in files) / 1e6 if files else None


def _wait_for_memory(need_gb: float, wait_s: float, say: Callable[[str], None]) -> None:
    t0 = time.monotonic()
    told = False
    while need_gb > 0 and time.monotonic() - t0 < wait_s:
        free = free_memory_gb()
        if free is None or free >= need_gb:
            return
        if not told:
            say(f"waiting: {free:.1f} GB of memory free, {need_gb:g} GB wanted")
            told = True
        time.sleep(15.0)


def build_town(
    grid: TownGrid,
    out_dir: Path,
    *,
    name: str,
    town_id: str,
    build_args: Sequence[str] = (),
    runner: Runner | None = None,
    retry_failed: bool = False,
    redo_incomplete: bool = False,
    only: Sequence[str] | None = None,
    min_free_gb: float = 0.0,
    memory_wait_s: float = 1800.0,
    say: Callable[[str], None] = print,
) -> dict:
    """Build the squares of `grid` that are not built yet, one at a time. Returns the state
    (also in `<out_dir>/<town_id>_town/town.json`). A square's track is `<town_id>_<key>`.

    `only`: just these squares (`r0c1`). `retry_failed`: also the ones that failed before.
    `redo_incomplete`: also the built ones whose build went without some data (a server did
    not answer), to get them whole.
    `min_free_gb`: wait (at most `memory_wait_s`) for this much free memory before a square."""
    out_dir = Path(out_dir)
    town_dir = out_dir / f"{town_id}_town"
    (town_dir / "logs").mkdir(parents=True, exist_ok=True)
    path = town_dir / STATE_FILE
    state = load_state(town_dir)
    fixed = {"south": grid.south, "west": grid.west, "square_m": grid.square_m}
    if state is None:
        state = {"version": STATE_VERSION, "name": name, "id": town_id, "grid": {},
                 "build_args": list(build_args), "joined": False, "squares": {}}  # fmt: skip
    else:
        old = state["grid"]
        if any(old.get(k) != v for k, v in fixed.items()):
            raise TownError(
                f"{town_dir} holds another grid (corner {old.get('south')},{old.get('west')}, "
                f"{old.get('square_m'):g} m squares); use the same corner and size to continue "
                "it, or another --id"
            )
        if state.get("build_args") != list(build_args):
            raise TownError(
                "the build options differ from the ones this grid was started with "
                f"({' '.join(state.get('build_args') or []) or 'none'}); squares built two "
                "ways would not match. Use the same options, or another --id"
            )
    # A bigger grid is the same grid with more squares: nothing built is touched.
    state["grid"] = {**fixed, "cols": max(grid.cols, state["grid"].get("cols", 0)),
                     "rows": max(grid.rows, state["grid"].get("rows", 0))}  # fmt: skip
    squares = grid.squares()
    known = {sq.key for sq in squares}
    if only is not None and (bad := [k for k in only if k not in known]):
        raise TownError(f"no such square in this grid: {', '.join(bad)}")
    for sq in squares:
        rec = state["squares"].setdefault(sq.key, {"status": TODO})
        rec["area"] = [sq.spec.south, sq.spec.west, sq.spec.north, sq.spec.east]
        rec["track"] = f"{town_id}_{sq.key}"
        if rec["status"] == BUILDING:  # it was cut short (crash, power, closed laptop)
            rec["status"] = TODO
        if rec["status"] == BUILT and _kn5_mb(out_dir / rec["track"]) is None:
            rec["status"] = TODO  # its folder is gone
        if rec["status"] == BUILT and redo_incomplete and rec.get("missing"):
            if only is None or sq.key in only:
                rec["status"] = TODO
    _save(path, state)
    run = runner or subprocess_runner(out_dir, name, build_args)
    again = (TODO, FAILED) if retry_failed else (TODO,)
    work = [sq for sq in squares if only is None or sq.key in only]
    work = [sq for sq in work if state["squares"][sq.key]["status"] in again]
    done_s: list[float] = []
    for k, sq in enumerate(work):
        rec = state["squares"][sq.key]
        _wait_for_memory(min_free_gb, memory_wait_s, say)
        left = f"; about {sum(done_s) / len(done_s) * (len(work) - k) / 60:.0f} min left" \
            if done_s else ""  # fmt: skip
        say(f"{sq.key}  building ({k + 1} of {len(work)}{left})")
        rec.update(status=BUILDING, started=_now(), attempts=rec.get("attempts", 0) + 1)
        rec.pop("error", None)
        _save(path, state)
        try:
            got = run(sq, rec["track"], town_dir / "logs" / f"{sq.key}.log")
        except KeyboardInterrupt:
            rec["status"] = TODO
            _save(path, state)
            say(f"{sq.key}  stopped; run the same command again to continue")
            raise
        rec["seconds"] = round(got.seconds, 1)
        rec["peak_mb"] = None if got.peak_mb is None else round(got.peak_mb)
        rec["finished"] = _now()
        mb = _kn5_mb(out_dir / rec["track"])
        if got.code == 0 and mb is not None:
            rec.update(status=BUILT, kn5_mb=round(mb, 1), missing=list(got.missing))
            done_s.append(got.seconds)
            peak = "" if got.peak_mb is None else f", {got.peak_mb / 1024:.1f} GB of memory"
            say(f"{sq.key}  built in {got.seconds:.0f} s{peak}, {mb:.0f} MB")
            for what in got.missing:
                say(f"{sq.key}  built without: {what}")
        elif got.message and got.code != -9:
            # The builder refused it (no street long enough for a start line, no streets at
            # all, ...): building it again would end the same way.
            rec.update(status=SKIPPED, error=got.message)
            say(f"{sq.key}  left out: {got.message}")
        else:
            why = got.message or _last_line(town_dir / "logs" / f"{sq.key}.log")
            why = why or f"the build ended with code {got.code}"
            rec.update(status=FAILED, error=f"{why} (see logs/{sq.key}.log)")
            say(f"{sq.key}  failed: {rec['error']}")
        _save(path, state)
    return state


def summary(state: dict) -> str:
    """A few plain lines: how many squares are in which state, total time and size."""
    recs = state["squares"].values()
    count = {s: sum(r["status"] == s for r in recs) for s in (BUILT, TODO, FAILED, SKIPPED)}
    g = state["grid"]
    lines = [
        f"town     {state['name']}: {g['cols']} x {g['rows']} squares of {g['square_m']:g} m",
        f"squares  {count[BUILT]} built, {count[TODO]} to do, {count[FAILED]} failed, "
        f"{count[SKIPPED]} left out",
    ]
    built = [r for r in recs if r["status"] == BUILT]
    if built:
        peaks = [r["peak_mb"] for r in built if r.get("peak_mb")]
        lines.append(
            f"built    {sum(r.get('seconds', 0) for r in built) / 60:.0f} min, "
            f"{sum(r.get('kn5_mb', 0) for r in built):.0f} MB"
            + (f", highest memory use {max(peaks) / 1024:.1f} GB" if peaks else "")
        )
    poor = [key for key, r in state["squares"].items()
            if r["status"] == BUILT and r.get("missing")]  # fmt: skip
    for key in poor:
        lines.append(f"         {key} built without: {'; '.join(state['squares'][key]['missing'])}")
    for key, r in state["squares"].items():
        if r["status"] in (FAILED, SKIPPED):
            lines.append(f"         {key} {r['status'].replace('skipped', 'left out')}: "
                         f"{r.get('error', '')}")  # fmt: skip
    if count[TODO] or count[FAILED]:
        more = " (add --retry-failed for the failed ones)" if count[FAILED] else ""
        lines.append("next     run the same command again to continue" + more)
    if poor:
        lines.append("         add --redo-incomplete to build those again when the servers answer")
    return "\n".join(lines)


EDGES_FILE = "data/acmg_edges.json"  # written by `geometry.area.AreaBuild.write_files`
EDGE_NEAR_M = 3.0  # a street end this near the shared line belongs to it
MEET_PLAN_M, MEET_HEIGHT_M, MEET_WIDTH_M = 0.05, 0.02, 0.05  # "they meet": within these


def _ends(out_dir: Path, rec: dict) -> list[dict] | None:
    try:
        text = (out_dir / rec["track"] / EDGES_FILE).read_text(encoding="utf-8")
        return list(json.loads(text)["ends"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def edge_report(out_dir: Path, state: dict) -> list[dict]:
    """Do the streets of neighbouring squares meet? One entry per shared edge with both
    squares built: how many streets each side cuts there, how many are found on both sides,
    and how far those are apart (metres: in plan, in height, in asphalt half width) and how
    much their slopes differ. Nothing is changed; this only measures."""
    g = state["grid"]
    grid = TownGrid(g["south"], g["west"], g["square_m"], g["cols"], g["rows"])
    recs = state["squares"]
    k_lon = M_PER_DEG * math.cos(math.radians(grid.south))
    report = []
    for sq in grid.squares():
        east, north = grid.square(sq.row, sq.col + 1), grid.square(sq.row + 1, sq.col)
        for other, line, axis in ((east, sq.spec.east, "lon"), (north, sq.spec.north, "lat")):
            a, b = recs.get(sq.key), recs.get(other.key)
            if not a or not b or a["status"] != BUILT or b["status"] != BUILT:
                continue
            ea, eb = _ends(Path(out_dir), a), _ends(Path(out_dir), b)
            if ea is None or eb is None:
                continue
            scale = k_lon if axis == "lon" else M_PER_DEG
            along, k_along = ("lat", M_PER_DEG) if axis == "lon" else ("lon", k_lon)
            lo, hi = ((sq.spec.south, sq.spec.north) if axis == "lon"
                      else (sq.spec.west, sq.spec.east))  # fmt: skip

            def near(ends: list[dict], line=line, axis=axis, scale=scale, lo=lo, hi=hi,
                     along=along) -> list[dict]:  # fmt: skip
                return [e for e in ends if abs(e[axis] - line) * scale <= EDGE_NEAR_M
                        and lo <= e[along] <= hi]  # fmt: skip

            na, nb = near(ea), near(eb)
            pairs, free = [], list(nb)
            for e in na:
                def gap(f: dict, e=e, along=along, k_along=k_along) -> float:
                    return abs(f[along] - e[along]) * k_along

                best = min(free, key=gap, default=None)
                if best is not None and gap(best) <= EDGE_NEAR_M:
                    free.remove(best)
                    plan = math.hypot((best["lon"] - e["lon"]) * k_lon,
                                      (best["lat"] - e["lat"]) * M_PER_DEG)  # fmt: skip
                    pairs.append({
                        "plan_m": round(plan, 3),
                        "height_m": round(abs(best["height_m"] - e["height_m"]), 3),
                        "width_m": round(abs(best["half_width_m"] - e["half_width_m"]), 3),
                        "slope": round(abs(best["slope"] + e["slope"]), 4),  # both point out
                    })  # fmt: skip
            entry = {"a": sq.key, "b": other.key, "streets_a": len(na), "streets_b": len(nb),
                     "on_both": len(pairs)}  # fmt: skip
            for key in ("plan_m", "height_m", "width_m", "slope"):
                entry[f"worst_{key}"] = max((p[key] for p in pairs), default=None)
            entry["meet"] = bool(pairs) and len(pairs) == len(na) == len(nb) and all(
                p["plan_m"] <= MEET_PLAN_M and p["height_m"] <= MEET_HEIGHT_M
                and p["width_m"] <= MEET_WIDTH_M for p in pairs)  # fmt: skip
            report.append(entry)
    return report


def edge_summary(report: Sequence[dict]) -> str:
    lines = []
    for e in report:
        if not e["streets_a"] and not e["streets_b"]:
            lines.append(f"edge     {e['a']} | {e['b']}: no street crosses")
            continue
        text = (f"edge     {e['a']} | {e['b']}: {e['streets_a']} and {e['streets_b']} street "
                f"ends, {e['on_both']} on both sides")  # fmt: skip
        if e["on_both"]:
            text += (f"; apart up to {e['worst_plan_m']:.2f} m in plan, "
                     f"{e['worst_height_m']:.2f} m in height, {e['worst_width_m']:.2f} m in "
                     f"width: {'they meet' if e['meet'] else 'they do NOT meet yet'}")  # fmt: skip
        lines.append(text)
    return "\n".join(lines)


def parse_grid(text: str) -> tuple[int, int]:
    """`3x2`: 3 squares west to east, 2 south to north."""
    try:
        cols, rows = (int(p) for p in text.lower().split("x"))
    except ValueError:
        raise TownError("a grid is COLSxROWS, for example 3x2") from None
    return cols, rows


def grid_from_args(
    corner: str | None, grid: str | None, area: str | None, square: str
) -> TownGrid:
    """The grid of `drift-maps town`: `--corner LAT,LON --grid 3x2`, or `--area` (a box)."""
    m = re.fullmatch(r"([0-9.]+)\s*(km|m)?", square.strip().lower())
    try:
        side = float(m[1]) * (1000.0 if m[2] == "km" else 1.0)
    except (TypeError, ValueError):
        raise TownError("--square is a size, for example 1km or 800m") from None
    if area is not None:
        if corner is not None or grid is not None:
            raise TownError("give --area, or --corner with --grid, not both")
        parts = [p.strip() for p in area.split(",")]
        try:
            a, b, c, d = (float(p) for p in parts)
        except ValueError:
            raise TownError("--area is LAT,LON,LAT,LON (two opposite corners)") from None
        return TownGrid.covering(AreaSpec(min(a, c), min(b, d), max(a, c), max(b, d)), side)
    if corner is None or grid is None:
        raise TownError("give --corner LAT,LON (the south-west corner) and --grid COLSxROWS")
    try:
        lat, lon = (float(p) for p in corner.split(","))
    except ValueError:
        raise TownError("--corner is LAT,LON") from None
    cols, rows = parse_grid(grid)
    return TownGrid(lat, lon, side, cols, rows)


__all__ += ["grid_from_args", "load_state", "parse_grid", "subprocess_runner", "summary"]
