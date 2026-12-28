"""Check a built track for what a driver would notice.

    # build a track and check it (everything after -- goes to `driftmaps build`)
    python tools/trackcheck/trackcheck.py build out/check demo -- --start LAT,LON --end LAT,LON
    # check it again
    python tools/trackcheck/trackcheck.py check out/check demo --only intersections,signs

The checks are the ones every build runs by itself (`driftmaps.mapcheck`), and two more: `medians`
against the aerial photo, and `gaps`, the holes and see-through steps in the ground (minutes on
a town). `--json FILE` keeps every hit with its position."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]

import capture  # noqa: E402
import gaps  # noqa: E402
import medians  # noqa: E402

from driftmaps import mapcheck  # noqa: E402

ALONE = {"medians": medians.medians, "gaps": gaps.gaps}
DETECTORS = (*mapcheck.CHECKS, *ALONE)


def load(out: Path, track_id: str) -> mapcheck.Ctx:
    """The build `out/<track_id>/` with what `capture.run` kept of it."""
    kept = capture.load(out / f"{track_id}_cap.pkl")
    tris = mapcheck.Tris(out / track_id / f"{track_id}.kn5")
    return mapcheck.Ctx(kept["geo"], kept["sc"], tris)


def detect(ctx: mapcheck.Ctx, name: str) -> dict:
    """One check's hits as `{"count", kind: {"count", "top"}}` with what it counted besides."""
    if name in ALONE:
        return ALONE[name](ctx)
    hits = mapcheck.CHECKS[name](ctx)
    kinds = {k: dict(count=len(v), top=v) for k, v in hits.items()}
    return dict(name=name, count=sum(map(len, hits.values())), **ctx.info.get(name, {}), **kinds)


def summary(res: dict, top: int) -> list[str]:
    lines = []
    for name, r in res.items():
        parts = {k: v for k, v in r.items() if isinstance(v, dict) and "count" in v}
        sub = ", ".join(f"{k} {v['count']}" for k, v in parts.items() if v["count"])
        lines.append(f"{name:19s} {r['count']:4d}  {sub}")
        if r.get("groups"):
            lines.append(" " * 26 + ", ".join(f"{k}: {v}" for k, v in r["groups"].items()))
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
    ctx = load(a.out, a.id)
    res = {}
    for name in a.only.split(",") if a.only else DETECTORS:
        t = time.perf_counter()
        res[name] = detect(ctx, name)
        res[name]["secs"] = round(time.perf_counter() - t, 1)
    print("\n".join(summary(res, a.top)))
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, default=float) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
