"""Check a built track for what a driver would notice.

    # build a track and check it (everything after -- goes to `driftmaps build`)
    python tools/trackcheck/trackcheck.py build out/check demo -- --start LAT,LON --end LAT,LON
    # check it again
    python tools/trackcheck/trackcheck.py check out/check demo --only intersections,signs

Checks: terrain over roads, bridge decks, paint, line jumps, junction surfaces, medians, signs,
holes and see-through steps in the ground, things standing in the road, and every intersection
near the route (control on each arm, stop lines, crosswalks, signal heads). `--json FILE` keeps
every hit with its position."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import capture  # noqa: E402
import checks  # noqa: E402
import gaps  # noqa: E402
import intersections  # noqa: E402
import standing  # noqa: E402

DETECTORS = {**checks.DETECTORS, "gaps": gaps.gaps, "standing": standing.standing,
             "intersections": intersections.intersections}  # fmt: skip


def summary(res: dict, top: int) -> list[str]:
    lines = []
    for name, r in res.items():
        parts = {k: v for k, v in r.items() if isinstance(v, dict) and "count" in v}
        sub = ", ".join(f"{k} {v['count']}" for k, v in parts.items() if v["count"])
        lines.append(f"{name:14s} {r['count']:4d}  {sub}")
        if r.get("groups"):
            lines.append(" " * 21 + ", ".join(f"{k}: {v}" for k, v in r["groups"].items()))
        for kind, hits in ({"": r} | parts).items():
            for h in (hits.get("top") or [])[:top]:
                keep = {k: v for k, v in h.items() if k not in ("xz", "ref", "src")}
                lines.append(f"    {kind} {keep}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("what", choices=("build", "check"))
    ap.add_argument("out", type=Path, help="folder with the track folder")
    ap.add_argument("id", help="track id")
    ap.add_argument("--only", default="", help="comma list of " + ", ".join(DETECTORS))
    ap.add_argument("--top", type=int, default=0, help="also list the worst hits of each kind")
    ap.add_argument("--json", type=Path)
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1 :]
    a = ap.parse_args(argv)
    if a.what == "build":
        a.out.mkdir(parents=True, exist_ok=True)
        capture.run(a.out, a.id, extra)
    ctx = checks.Ctx(a.out, a.id)
    res = {}
    for name in a.only.split(",") if a.only else DETECTORS:
        t = time.perf_counter()
        res[name] = DETECTORS[name](ctx)
        res[name]["secs"] = round(time.perf_counter() - t, 1)
    print("\n".join(summary(res, a.top)))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
