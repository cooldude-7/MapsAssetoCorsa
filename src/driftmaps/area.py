"""Build a free roam area: `build_area(spec, out_dir, options)` (docs/FREE_ROAM.md).

It plans the area (`geo.area.plan_area`), sets the options that suit a map where every street
is near, and hands the rest to `build.build_track`."""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

from driftmaps.build import GRID_TAIL_M, BuildOptions, BuildResult, build_track, grid_length_m
from driftmaps.geo.area import AreaPlan, AreaSpec, parse_area, plan_area
from driftmaps.geo.named_places import fetch_named_places
from driftmaps.geo.overpass import NetworkData, OverpassError
from driftmaps.geometry.area import AreaBuild

__all__ = ["AreaSpec", "area_options", "build_area", "parse_area"]

# The size budget: made so a 2 x 2 km suburb stays drivable on a mid-range gaming laptop.
AREA_TREES = 24_000
MESH_CELL_M = 256.0


def area_options(options: BuildOptions, plan: AreaPlan) -> BuildOptions:
    """`options` for an area: the spine's real ends, no rules that only know one route."""
    area = AreaBuild(plan)
    pin = plan.route.pins[0]
    from driftmaps.geo.project import LocalProjection

    hooks = area.bind(LocalProjection(pin.snap_lat, pin.snap_lon))
    scale = min(1.0, plan.spec.km2 / 4.0)
    return dataclasses.replace(
        options,
        area=area,
        run_up_m=plan.run_up_m,
        run_off_m=plan.run_off_m,
        osm_network=plan.osm,
        network=True,
        real_run_ends=True,
        splits=0,
        guardrails=False,  # measured along one route only
        auto_guardrails=False,
        debug_png=False,
        network_options=dataclasses.replace(
            options.network_options, area=hooks, batch_m=MESH_CELL_M, cell_m=4.0
        ),
        vegetation=dataclasses.replace(
            options.vegetation, max_trees=int(AREA_TREES * max(scale, 0.25)),
            max_trees_per_km=1e9,
        ),
    )  # fmt: skip


def build_area(
    spec: AreaSpec,
    out_dir: Path,
    options: BuildOptions | None = None,
    *,
    osm: NetworkData | None = None,
) -> BuildResult:
    """Build `<out_dir>/<track_id>/` for the area. `osm`: its streets (None: fetched)."""
    options = options or BuildOptions()
    if options.progress is not None:
        options.progress("Finding the streets of the area", 0.0)
    plan = plan_area(
        spec, behind_m=grid_length_m(options.pits) + GRID_TAIL_M, cache_dir=options.cache_dir,
        offline=options.offline, osm=osm,
    )  # fmt: skip
    opts = area_options(options, plan)
    if osm is None:
        try:
            opts.area.places = fetch_named_places(
                spec.south, spec.west, spec.north, spec.east, cache_dir=options.cache_dir,
                offline=options.offline,
            )  # fmt: skip
        except (OverpassError, OSError, ValueError) as e:
            text = str(e).splitlines()
            opts.area.notes.append(f"places for the GPS unavailable ({text[0][:120] if text else e})")
    with warnings.catch_warnings():
        result = build_track(plan.route, out_dir, opts)
    if plan.warning:
        result.warnings.insert(0, plan.warning)
    return result
