"""Build a track in this process and keep its geometry for the checks.

`run` calls the normal command line (`driftmaps build ...`) with two hooks, and pickles what the
build knew (roads, network, furniture, terrain) beside the track as `<id>_cap.pkl`: the KN5
alone does not say which sign belongs to which road."""

from __future__ import annotations

import pickle
import types
from pathlib import Path


def _none() -> None:
    return None


class _Pickler(pickle.Pickler):
    """Leaves out what cannot be pickled (closures, trees); the checks need none of it."""

    def reducer_override(self, obj):
        fn = isinstance(obj, (types.FunctionType, types.MethodType, types.BuiltinFunctionType))
        local = "<locals>" in getattr(obj, "__qualname__", "")
        lam = getattr(obj, "__name__", "") == "<lambda>"
        if fn and (local or lam or isinstance(obj, types.MethodType)):
            return (_none, ())
        if type(obj).__name__ in ("cKDTree", "KDTree", "STRtree", "Generator"):
            return (_none, ())
        return NotImplemented


def run(out: Path, track_id: str, build_args: list[str]) -> Path:
    """Build `out/<track_id>/` with `driftmaps build <build_args>`; the capture's path."""
    import driftmaps.build as build
    from driftmaps import cli

    cap: dict[str, object] = {}
    assemble, build_track = build._assemble_kn5, build.build_track

    def hooked_assemble(tid, roads, terrain, walls, nodes, ext, sc, ground):
        cap.update(roads=roads, terrain=terrain, sc=sc)
        return assemble(tid, roads, terrain, walls, nodes, ext, sc, ground)

    def hooked_build(route, out_dir, options=None):
        r = build_track(route, out_dir, options)
        cap.update(geo=r.geometry, stats=r.stats, notes=r.warnings)
        return r

    build._assemble_kn5, build.build_track = hooked_assemble, hooked_build
    argv = ["build", *build_args, "--id", track_id, "--out", str(out), "--force"]
    if "--name" not in build_args:
        argv += ["--name", track_id]
    try:
        cli.app(argv, standalone_mode=False)
    except SystemExit:
        pass  # e.g. a zip above the share limit: the track is there
    finally:
        build._assemble_kn5, build.build_track = assemble, build_track
    if "geo" not in cap:
        raise RuntimeError("the build made no track")
    path = Path(out) / f"{track_id}_cap.pkl"
    with path.open("wb") as f:
        _Pickler(f, protocol=5).dump(cap)
    return path


def load(path: Path) -> dict:
    """A capture of `run` (only open files you made: this unpickles)."""
    with Path(path).open("rb") as f:
        return pickle.load(f)
