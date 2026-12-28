"""Build a free roam area: `build_area(spec, out_dir, options)` (docs/FREE_ROAM.md).

It plans the area (`geo.area.plan_area`), sets the options that suit a map where every street
is near, and hands the rest to `build.build_track`."""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import numpy as np

from driftmaps.ac.kn5 import read_kn5, write_kn5
from driftmaps.ac.model import Mesh
from driftmaps.build import GRID_TAIL_M, BuildOptions, BuildResult, build_track, grid_length_m
from driftmaps.geo.area import AreaPlan, AreaSpec, parse_area, plan_area
from driftmaps.geo.named_places import fetch_named_places
from driftmaps.geo.overpass import NetworkData, OverpassError
from driftmaps.geometry.area import AreaBuild
from driftmaps.geometry.surface_check import Street, SurfaceReport, check_streets, mesh_list

__all__ = ["AreaSpec", "area_options", "build_area", "check_surface", "parse_area"]

# The size budget: made so a 2 x 2 km suburb stays drivable on a mid-range gaming laptop.
AREA_TREES = 24_000
MESH_CELL_M = 250.0
PLACES_OUTSIDE_DEG = 0.0012  # about 100-130 m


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


def check_surface(area: AreaBuild, kn5_path: Path) -> SurfaceReport:
    """Drive every lane of the finished track (`geometry.surface_check`)."""
    net, m = area.net, area.model

    def cut(line: np.ndarray, start: bool, end: bool) -> slice:
        """Without the last metre behind an edge barrier."""
        return slice(1 if start else 0, len(line) - 1 if end else len(line))

    streets = [Street(m.centre[1:-1], m.half_width[1:-1], "spine")]
    for sr in net.side_roads:
        keep = cut(sr.xz, sr.start[0] == "cut", sr.end[0] == "cut")
        streets.append(Street(sr.model.centre[keep], sr.model.half_width[keep],
                              sr.tags.get("name", sr.highway)))  # fmt: skip
    rings = [(np.asarray(rb.centre), rb.radius - rb.width / 2.0) for rb in net.roundabouts]
    for rb in net.roundabouts:
        a = np.linspace(0.0, 2.0 * np.pi, 121)
        xz = rb.centre + rb.radius * np.stack([np.cos(a), np.sin(a)], axis=1)
        line = np.stack([xz[:, 0], net.height(xz), xz[:, 1]], axis=1)
        streets.append(Street(line, np.array([rb.width / 2.0]), "roundabout"))

    def inside(xz: np.ndarray) -> np.ndarray:
        """Not on a roundabout's island."""
        out = np.ones(len(xz), bool)
        for c, r in rings:
            out &= np.linalg.norm(xz - c, axis=1) > r + 0.3
        return out

    beside = []
    for st in streets[: 1 + len(net.side_roads)]:
        p = np.asarray(st.line)[2:-2:6]
        if len(p) < 3:
            continue
        t = np.gradient(p[:, [0, 2]], axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        for off in (-3.5, -1.5, 1.5, 3.5):
            q = p.copy()
            reach = float(np.max(st.half_width)) + abs(off)
            q[:, 0] += t[:, 1] * np.sign(off) * reach
            q[:, 2] -= t[:, 0] * np.sign(off) * reach
            beside.append(q)
    return check_streets(mesh_list(read_kn5(kn5_path)), streets, inside,
                         np.concatenate(beside) if beside else None)  # fmt: skip


def _round_vertices(path: Path) -> None:
    """Positions to 1 mm, normals to 1/256, UVs to 1/4096: a smaller zip, no visible change.
    Equal vertices stay equal, so no seam opens (the surface check runs on the result)."""
    kn5 = read_kn5(path)
    for m in kn5.iter_nodes():
        if isinstance(m, Mesh):
            for name, step in (("positions", 1024), ("normals", 256), ("tangents", 256),
                               ("uvs", 4096)):  # fmt: skip
                setattr(m, name, (np.round(getattr(m, name) * step) / step).astype(np.float32))
            m.bounding_sphere = None  # computed again when written
    write_kn5(kn5, path)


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
            d = PLACES_OUTSIDE_DEG  # a school just outside the box is still a place to go
            opts.area.places = fetch_named_places(
                spec.south - d, spec.west - d, spec.north + d, spec.east + d,
                cache_dir=options.cache_dir,
                offline=options.offline,
            )  # fmt: skip
        except (OverpassError, OSError, ValueError) as e:
            why = (str(e).splitlines() or [type(e).__name__])[0][:120]
            opts.area.notes.append(f"places for the GPS unavailable ({why})")
    with warnings.catch_warnings():
        result = build_track(plan.route, out_dir, opts)
    if plan.warning:
        result.warnings.insert(0, plan.warning)
    if opts.area.net is not None:
        if options.progress is not None:
            options.progress("Checking every street", 0.99)
        kn5 = result.track_dir / f"{result.track_id}.kn5"
        _round_vertices(kn5)
        report = check_surface(opts.area, kn5)
        result.stats["area"]["surface_check"] = report.summary()
        if not report.clean:
            result.warnings.append(report.summary())
    return result
