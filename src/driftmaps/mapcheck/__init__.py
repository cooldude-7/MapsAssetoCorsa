"""The map check: what a driver would notice on a finished track, looked for in every build.

The tests of the parts all pass while a town shows a line that jogs, a light in a driveway and
fences through each other. So each build looks at what it made: `for_build` runs `CHECKS` over
the meshes and the plan, writes `mapcheck.json` into the track folder (every finding with its
place and a plain sentence) and returns what the build report and the app show.

It only finds and counts; it changes nothing. A check that fails is logged and left out: no
track is lost to its own inspection. `tools/trackcheck` runs the same checks on a kept build,
with two that are too slow or need the aerial photo.

A check is a function of a `Ctx` that returns {kind of finding: [hits]}; a hit is `Ctx.where` of
the place plus whatever helps to find the cause. A new kind needs its sentence in `wording`."""

from __future__ import annotations

import json
import logging
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from driftmaps.mapcheck import (
    edges,
    intersections,
    lines,
    photo_edge,
    placement,
    signs,
    standing,
    street_edge,
    surfaces,
)
from driftmaps.mapcheck.context import Ctx, Tris
from driftmaps.mapcheck.wording import KINDS, headline, place, sentence

__all__ = ["CHECKS", "FILE", "Ctx", "MapCheck", "Tris", "for_build", "run", "summary_lines"]

log = logging.getLogger(__name__)

FILE = "mapcheck.json"
PLACES_SHOWN = 5  # per kind, in the app; the file has them all

Check = Callable[[Ctx], Mapping[str, list[dict]]]
CHECKS: dict[str, Check] = {
    "terrain": surfaces.terrain,
    "deck": surfaces.deck,
    "paint": surfaces.paint,
    "junctions": surfaces.junctions,
    "covered": surfaces.covered,
    "standing": standing.standing,
    "signs": signs.signs,
    "intersections": intersections.intersections,
    "edges": edges.edges,
    "curbs": photo_edge.photo_edge,
    "streets": street_edge.street_edge,
    "edge_lines": street_edge.street_off_line,
    "widths": street_edge.street_width,
    "swings": street_edge.edge_swing,
    "gaps": street_edge.street_gap,
    "lines": lines.lines,
    "in_buildings": placement.in_buildings,
    "lights_in_driveways": placement.lights_in_driveways,
    "fences": placement.fences,
    "driveways": placement.driveways,
}


@dataclass
class MapCheck:
    """`hits` by kind, worst kind first; the checks that `failed`; `seconds` per check."""

    hits: dict[str, list[dict]] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)
    seconds: dict[str, float] = field(default_factory=dict)
    area: bool = False  # free roam: places by their map position

    @property
    def counts(self) -> dict[str, int]:
        return {k: len(v) for k, v in self.hits.items()}

    @property
    def headline(self) -> str:
        return headline(sum(self.counts.values()), len(self.failed))

    def report(self) -> dict:
        """For `BuildResult.stats` and the app: one entry per kind."""
        return {
            "headline": self.headline,
            "counts": self.counts,
            "list": [
                {"kind": k, "text": sentence(k), "count": len(v),
                 "places": [place(h, self.area) for h in v[:PLACES_SHOWN]]}
                for k, v in self.hits.items()
            ],
            "failed": self.failed,
            "seconds": self.seconds,
        }  # fmt: skip

    def to_json(self) -> str:
        """The file. No clocks in it: the same build writes the same bytes."""
        found = []
        for kind, hits in self.hits.items():
            for h in hits:
                lat, lon = map(float, h["ll"].split(","))
                found.append(
                    {"kind": kind, "text": sentence(kind), "place": place(h, self.area),
                     "x": h["xz"][0], "z": h["xz"][1], "lat": lat, "lon": lon,
                     "detail": {k: v for k, v in h.items() if k not in ("s", "off", "ll", "xz")}}
                )  # fmt: skip
        data = {
            "about": "What the app's own check of this map found. Nothing here stops the map from "
            "working; each entry is a place worth a look. x and z are metres in the track.",
            "summary": self.headline,
            "counts": self.counts,
            "checks_that_could_not_run": self.failed,
            "findings": found,
        }
        return json.dumps(data, indent=1, default=float) + "\n"


def run(ctx: Ctx, checks: Mapping[str, Check] = CHECKS) -> MapCheck:
    """Every check over one build."""
    out = MapCheck(area=getattr(ctx.geo, "area", None) is not None)
    found: dict[str, list[dict]] = {}
    for name, check in checks.items():
        t = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hits = {k: _by_place(v) for k, v in check(ctx).items()}
        except Exception:
            log.warning("map check: '%s' could not run", name, exc_info=True)
            out.failed.append(name)
        else:
            found.update({k: v for k, v in hits.items() if v})
        out.seconds[name] = round(time.perf_counter() - t, 2)
    order = {k: i for i, k in enumerate(KINDS)}
    out.hits = dict(sorted(found.items(), key=lambda kv: order.get(kv[0], len(order))))
    return out


def _by_place(hits: list[dict]) -> list[dict]:
    """One hit per place, along the route: a stop sign and the tab under it are one post, and a
    junction without its crosswalks is one junction."""
    first: dict[tuple, dict] = {}
    for h in hits:
        first.setdefault(tuple(h["xz"]), h)
    return sorted(first.values(), key=lambda h: (h["s"], h["xz"]))


def summary_lines(report: Mapping) -> list[str]:
    """`MapCheck.report` for the build report."""
    took = sum(report["seconds"].values())
    lines = [f"check    {report['headline'].removeprefix('Map check: ')} ({took:.1f} s)"]
    lines += [f"         {e['count']} x {e['text']} ({e['kind']})" for e in report["list"]]
    return lines


def for_build(track_dir: Path, kn5, geo, sc) -> dict:
    """Check a build that is on the disk already, write `mapcheck.json` beside it and return
    `MapCheck.report`; {} if even that went wrong."""
    try:
        t = time.perf_counter()
        ctx = Ctx(geo, sc, Tris(kn5))
        result = run(ctx)
        (Path(track_dir) / FILE).write_text(result.to_json(), encoding="utf-8", newline="\n")
        log.info("%s, %.1f s", result.headline, time.perf_counter() - t)
        return result.report()
    except Exception:
        log.warning("the map check could not run", exc_info=True)
        return {}
