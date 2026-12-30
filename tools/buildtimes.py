"""Time and memory of a build, step by step (docs/OPEN_WORLD.md).

    python tools/buildtimes.py run OUT.json -- build --area LAT,LON,800m --name t --out DIR
    python tools/buildtimes.py table A.json:0.25 B.json:0.64 C.json:1.44

`run` does what `drift-maps <the rest>` does and writes, for every step the builder reports:
seconds on the clock, seconds of processor time (all threads), memory at its start and the
highest during it. A step whose clock time is far above its processor time was waiting (for a
server, or for a busy machine): compare processor times. It also looks twice a second at what
the build is doing and counts the places it finds itself in: a cheap profile.

`table` puts several runs side by side (`FILE:KM2`) and says how each step's processor time
grows with the area ("^1.0": like the area; more: faster than the area).

Run it on a quiet machine, each size twice: the first run of a place also downloads."""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import sys
import threading
import time
import traceback


def _rss_mb() -> float:
    """Memory in use now. Linux reads it; elsewhere the highest so far (or 0)."""
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError, AttributeError):
        pass
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("peak", "now", "a", "b", "c", "d", "e", "f")
            ]

        c = Counters()
        c.cb = ctypes.sizeof(c)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb)
        return c.now / 1e6
    except Exception:
        return 0.0


def run(out: str, args: list[str]) -> int:
    t0 = time.time()
    steps: list[list] = []  # name, clock at start, cpu at start, memory at start, highest
    places: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    main = threading.main_thread().ident

    def progress(step: str, fraction: float) -> None:
        name = step.split(" (")[0]
        if steps and steps[-1][0] == name:
            return
        steps.append([name, time.time() - t0, time.process_time(), _rss_mb(), _rss_mb()])
        print(f"STEP {steps[-1][1]:.0f} s, cpu {steps[-1][2]:.0f} s, {steps[-1][3]:.0f} MB: "
              f"{name}", flush=True)  # fmt: skip

    def watch() -> None:
        while True:
            time.sleep(0.5)
            if not steps:
                continue
            steps[-1][4] = max(steps[-1][4], _rss_mb())
            frame = sys._current_frames().get(main)
            stack = []
            while frame is not None and len(stack) < 4:
                if "driftmaps" in frame.f_code.co_filename:
                    file = os.path.basename(frame.f_code.co_filename)
                    stack.append(f"{file}:{frame.f_code.co_name}")
                frame = frame.f_back
            if stack:
                places[steps[-1][0]][" < ".join(stack)] += 1

    threading.Thread(target=watch, daemon=True).start()
    import driftmaps.area as area
    import driftmaps.build as build

    def wrap(fn, at: int):
        def call(*a, **kw):
            a = list(a)
            if len(a) > at and a[at] is not None:
                a[at] = dataclasses.replace(a[at], progress=progress)
            elif kw.get("options") is not None:
                kw["options"] = dataclasses.replace(kw["options"], progress=progress)
            return fn(*a, **kw)

        return call

    build_track = build.build_track
    area.build_area = wrap(area.build_area, 2)
    # An area build calls `build_track` itself, with the options it was given.
    area.build_track = build_track
    build.build_track = wrap(build_track, 2)
    sys.argv = ["drift-maps", *args]
    code = 0
    try:
        from driftmaps.cli import app

        app()
    except SystemExit as e:
        code = int(e.code or 0)
    except BaseException:
        traceback.print_exc()
        code = 1
    steps.append(["end", time.time() - t0, time.process_time(), _rss_mb(), _rss_mb()])
    data = {"clock_s": steps[-1][1], "cpu_s": steps[-1][2], "steps": steps,
            "highest_mb": max(s[4] for s in steps),
            "places": {k: v.most_common(10) for k, v in places.items()}}  # fmt: skip
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)
    print(f"TOTAL {data['clock_s']:.0f} s, cpu {data['cpu_s']:.0f} s, highest "
          f"{data['highest_mb']:.0f} MB", flush=True)  # fmt: skip
    return code


def table(specs: list[str]) -> None:
    runs = []
    for spec in specs:
        path, km2 = spec.rsplit(":", 1)
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        rows = {a[0]: (b[1] - a[1], b[2] - a[2], a[4])
                for a, b in zip(d["steps"][:-1], d["steps"][1:], strict=True)}  # fmt: skip
        runs.append((float(km2), d, rows))
    span = math.log(runs[-1][0] / runs[0][0]) if len(runs) > 1 else 0.0

    def grows(first: float, last: float) -> str:
        ok = span and first >= 2.0 and last >= 2.0
        return f"^{math.log(last / first) / span:.1f}" if ok else ""

    print("| step (cpu s / clock s / highest GB) | "
          + " | ".join(f"{km2:g} km2" for km2, _, _ in runs) + " | grows |")  # fmt: skip
    print("|---|" + "---|" * (len(runs) + 1))
    for name in runs[-1][2]:
        got = [rows.get(name, (0.0, 0.0, 0.0)) for _, _, rows in runs]
        if max(g[0] for g in got) < 2.0 and max(g[1] for g in got) < 5.0:
            continue
        cells = " | ".join(f"{c:.0f} / {w:.0f} / {m / 1000:.1f}" for w, c, m in got)
        print(f"| {name} | {cells} | {grows(got[0][1], got[-1][1])} |")
    totals = [(d["cpu_s"], d["clock_s"], d["highest_mb"]) for _, d, _ in runs]
    cells = " | ".join(f"{c:.0f} / {w:.0f} / {m / 1000:.1f}" for c, w, m in totals)
    print(f"| **whole build** | {cells} | {grows(totals[0][0], totals[-1][0])} |")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "run" and sys.argv[3] == "--":
        sys.exit(run(sys.argv[2], sys.argv[4:]))
    if len(sys.argv) >= 3 and sys.argv[1] == "table":
        table(sys.argv[2:])
        sys.exit(0)
    print(__doc__)
    sys.exit(2)
