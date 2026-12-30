"""The grid of free roam squares (`driftmaps.town`): made-up places, no real builds."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from driftmaps import town as tw
from driftmaps.geo.area import AreaSpec, parse_area


def _grid(cols: int = 3, rows: int = 2) -> tw.TownGrid:
    return tw.TownGrid(10.0, 20.0, 1000.0, cols, rows)


class FakeBuilds:
    """Stands in for the real builder: writes a small kn5, or ends the way `plan` says."""

    def __init__(self, out: Path, plan: dict | None = None) -> None:
        self.out, self.plan, self.calls = out, plan or {}, []

    def __call__(self, sq: tw.Square, track: str, log: Path) -> tw.SquareRun:
        self.calls.append(sq.key)
        how = self.plan.get(sq.key, "ok")
        if how == "crash":
            raise RuntimeError("the laptop was closed")
        if how == "stop":
            raise KeyboardInterrupt
        if how == "fail":
            return tw.SquareRun(1, 2.0, 900.0)
        if how == "refuse":
            return tw.SquareRun(1, 0.5, 100.0, "there are no public streets in this area")
        folder = self.out / track
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{track}.kn5").write_bytes(b"x" * 2_000_000)
        if how == "poor":
            return tw.SquareRun(0, 3.0, 1500.0, "", ("OSM fields and parking lots unavailable",))
        return tw.SquareRun(0, 3.0, 1500.0)


def _build(tmp_path: Path, builds: FakeBuilds, grid=None, **kw) -> dict:
    said: list[str] = []
    return tw.build_town(grid or _grid(), tmp_path, name="Test", town_id="test",
                         runner=builds, say=said.append, **kw)  # fmt: skip


def test_neighbours_share_their_edge_exactly() -> None:
    g = _grid(4, 3)
    for r in range(g.rows):
        for c in range(g.cols):
            sq = g.square(r, c).spec
            if c + 1 < g.cols:
                assert sq.east == g.square(r, c + 1).spec.west  # the very same number
            if r + 1 < g.rows:
                assert sq.north == g.square(r + 1, c).spec.south
    w, h = g.square(1, 2).spec.size_m
    assert abs(w - 1000.0) < 3.0 and abs(h - 1000.0) < 1e-6


def test_a_bigger_grid_keeps_every_square_where_it_was() -> None:
    small, big = _grid(2, 2), _grid(9, 7)
    for r in range(2):
        for c in range(2):
            assert small.square(r, c) == big.square(r, c)


def test_the_area_argument_gives_back_the_same_numbers() -> None:
    sq = tw.TownGrid(10.123456789, 20.987654321, 700.0, 3, 3).square(2, 1)
    spec = parse_area(sq.area_arg)
    assert (spec.south, spec.west, spec.north, spec.east) == (
        sq.spec.south, sq.spec.west, sq.spec.north, sq.spec.east)  # fmt: skip


def test_a_grid_covers_its_box() -> None:
    g0 = _grid(1, 1)
    box = AreaSpec(10.0, 20.0, 10.0 + 2.5 * g0.dlat, 20.0 + 3.0 * g0.dlon)
    g = tw.TownGrid.covering(box, 1000.0)
    assert (g.cols, g.rows) == (3, 3)
    same = tw.grid_from_args(None, None, f"{box.north!r},{box.east!r},10,20", "1km")
    assert same == g
    assert g.lat_line(g.rows) >= box.north and g.lon_line(g.cols) >= box.east


def test_bad_grids_are_refused() -> None:
    with pytest.raises(tw.TownError):
        tw.TownGrid(10.0, 20.0, 100.0, 2, 2)
    with pytest.raises(tw.TownError):
        tw.TownGrid(10.0, 20.0, 1000.0, 0, 2)
    with pytest.raises(tw.TownError):
        tw.grid_from_args(None, None, None, "1km")
    with pytest.raises(tw.TownError):
        tw.grid_from_args("10,20", "3by2", None, "1km")
    g = tw.grid_from_args("10,20", "3x2", None, "800m")
    assert (g.cols, g.rows, g.square_m) == (3, 2, 800.0)


def test_builds_every_square_once_and_then_nothing(tmp_path: Path) -> None:
    builds = FakeBuilds(tmp_path)
    state = _build(tmp_path, builds)
    assert builds.calls == ["r0c0", "r0c1", "r0c2", "r1c0", "r1c1", "r1c2"]
    assert all(r["status"] == "built" for r in state["squares"].values())
    assert state["squares"]["r1c2"]["kn5_mb"] == 2.0 and state["joined"] is False
    again = FakeBuilds(tmp_path)
    _build(tmp_path, again)
    assert again.calls == []
    on_disk = json.loads((tmp_path / "test_town" / "town.json").read_text())
    assert on_disk == state


def test_a_crash_loses_one_square_only(tmp_path: Path) -> None:
    builds = FakeBuilds(tmp_path, {"r0c2": "crash"})
    with pytest.raises(RuntimeError):
        _build(tmp_path, builds)
    state = tw.load_state(tmp_path / "test_town")
    assert [r["status"] for r in state["squares"].values()][:3] == ["built", "built", "building"]
    again = FakeBuilds(tmp_path)
    state = _build(tmp_path, again)
    assert again.calls == ["r0c2", "r1c0", "r1c1", "r1c2"]
    assert state["squares"]["r0c2"]["attempts"] == 2


def test_stopping_keeps_the_rest_for_the_next_run(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        _build(tmp_path, FakeBuilds(tmp_path, {"r0c1": "stop"}))
    state = tw.load_state(tmp_path / "test_town")
    assert state["squares"]["r0c0"]["status"] == "built"
    assert state["squares"]["r0c1"]["status"] == "todo"


def test_failed_and_refused_squares_do_not_stop_the_others(tmp_path: Path) -> None:
    builds = FakeBuilds(tmp_path, {"r0c1": "fail", "r1c0": "refuse"})
    state = _build(tmp_path, builds)
    assert len(builds.calls) == 6
    assert state["squares"]["r0c1"]["status"] == "failed"
    assert state["squares"]["r1c0"]["status"] == "skipped"
    assert "no public streets" in state["squares"]["r1c0"]["error"]
    text = tw.summary(state)
    assert "4 built" in text and "1 failed" in text and "1 left out" in text
    assert "--retry-failed" in text
    again = FakeBuilds(tmp_path)
    _build(tmp_path, again)
    assert again.calls == []  # a failed one waits for --retry-failed
    retry = FakeBuilds(tmp_path)
    state = _build(tmp_path, retry, retry_failed=True)
    assert retry.calls == ["r0c1"]  # the refused one would only be refused again
    assert state["squares"]["r0c1"]["status"] == "built"


def test_a_built_square_whose_folder_is_gone_is_built_again(tmp_path: Path) -> None:
    _build(tmp_path, FakeBuilds(tmp_path))
    (tmp_path / "test_r0c1" / "test_r0c1.kn5").unlink()
    again = FakeBuilds(tmp_path)
    (tmp_path / "test_r0c1").rmdir()
    _build(tmp_path, again)
    assert again.calls == ["r0c1"]


def test_only_and_growing_the_grid(tmp_path: Path) -> None:
    builds = FakeBuilds(tmp_path)
    _build(tmp_path, builds, only=["r1c1"])
    assert builds.calls == ["r1c1"]
    with pytest.raises(tw.TownError):
        _build(tmp_path, builds, only=["r9c9"])
    bigger = FakeBuilds(tmp_path)
    state = _build(tmp_path, bigger, grid=_grid(4, 2), only=["r1c3", "r1c1"])
    assert bigger.calls == ["r1c3"]
    assert state["grid"]["cols"] == 4


def test_another_grid_or_other_options_in_the_same_folder_are_refused(tmp_path: Path) -> None:
    _build(tmp_path, FakeBuilds(tmp_path), only=["r0c0"])
    with pytest.raises(tw.TownError, match="another grid"):
        _build(tmp_path, FakeBuilds(tmp_path), grid=tw.TownGrid(10.0, 20.0, 800.0, 3, 2))
    with pytest.raises(tw.TownError, match="options differ"):
        _build(tmp_path, FakeBuilds(tmp_path), build_args=["--detail", "high"])


def test_the_state_file_is_never_half_written(tmp_path: Path) -> None:
    _build(tmp_path, FakeBuilds(tmp_path), only=["r0c0"])
    town = tmp_path / "test_town"
    assert not (town / "town.tmp").exists()
    (town / "town.json").write_text("{ not json")
    with pytest.raises(tw.TownError, match="cannot be read"):
        tw.load_state(town)


def test_refusal_and_crash_are_told_apart_in_the_log(tmp_path: Path) -> None:
    log = tmp_path / "a.log"
    log.write_text("warning: x\nerror: there are no public streets in this area\n\n")
    assert tw._last_error(log) == "there are no public streets in this area"
    log.write_text("Traceback (most recent call last):\n  ...\nerror: boom\n")
    assert tw._last_error(log) == ""
    assert tw._last_error(tmp_path / "missing.log") == ""


def test_the_command_shows_the_state(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from driftmaps.cli import app

    _build(tmp_path, FakeBuilds(tmp_path, {"r1c2": "fail"}))
    res = CliRunner().invoke(app, ["town", "--name", "Test", "--id", "test", "--out",
                                   str(tmp_path), "--status"])  # fmt: skip
    assert res.exit_code == 0, res.output
    assert "5 built" in res.output and "1 failed" in res.output
    res = CliRunner().invoke(app, ["town", "--name", "Test", "--id", "test", "--out",
                                   str(tmp_path)])  # fmt: skip
    assert res.exit_code == 1 and "--corner" in res.output


def _end(lat: float, lon: float, h: float, slope: float = 0.0, hw: float = 3.5) -> dict:
    return {"lon": lon, "lat": lat, "height_m": h, "half_width_m": hw, "outer_m": hw + 2.0,
            "heading_deg": 90.0, "slope": slope, "spine": False}  # fmt: skip


def _write_ends(tmp_path: Path, key: str, ends: list[dict]) -> None:
    (tmp_path / f"test_{key}" / "data").mkdir()
    (tmp_path / f"test_{key}" / tw.EDGES_FILE).write_text(json.dumps({"ends": ends}))


def test_the_edge_report_says_whether_neighbours_meet(tmp_path: Path) -> None:
    g = _grid(2, 2)
    state = _build(tmp_path, FakeBuilds(tmp_path), grid=g)
    line = g.lon_line(1)  # between r0c0 and r0c1
    mid = g.lat_line(0) + 0.5 * g.dlat
    m = 1.0 / tw.M_PER_DEG  # one metre north, in degrees
    _write_ends(tmp_path, "r0c0", [_end(mid, line, 100.0, 0.02), _end(mid + 200 * m, line, 90.0),
                                   _end(mid, g.lon_line(0), 80.0)])  # fmt: skip
    _write_ends(tmp_path, "r0c1", [_end(mid, line, 100.0, -0.02),
                                   _end(mid + 200 * m, line, 90.31, hw=4.0)])  # fmt: skip
    _write_ends(tmp_path, "r1c0", [])
    report = {(e["a"], e["b"]): e for e in tw.edge_report(tmp_path, state)}
    side = report["r0c0", "r0c1"]
    assert (side["streets_a"], side["streets_b"], side["on_both"]) == (2, 2, 2)
    assert side["worst_height_m"] == pytest.approx(0.31) and side["worst_width_m"] == 0.5
    assert side["worst_slope"] == 0.0 and side["meet"] is False
    up = report["r0c0", "r1c0"]
    assert (up["streets_a"], up["streets_b"], up["on_both"], up["meet"]) == (0, 0, 0, False)
    assert ("r0c1", "r1c1") not in report  # r1c1 has no record of its street ends
    text = tw.edge_summary(list(report.values()))
    assert "do NOT meet" in text and "no street crosses" in text
    (tmp_path / "test_r0c1" / tw.EDGES_FILE).write_text(json.dumps({"ends": [
        _end(mid, line, 100.01, -0.02), _end(mid + 200 * m, line, 90.0)]}))  # fmt: skip
    again = {(e["a"], e["b"]): e for e in tw.edge_report(tmp_path, state)}
    assert again["r0c0", "r0c1"]["meet"] is True


def test_a_square_built_without_some_data_is_named_and_can_be_built_again(tmp_path: Path) -> None:
    state = _build(tmp_path, FakeBuilds(tmp_path, {"r0c1": "poor"}))
    assert state["squares"]["r0c1"]["status"] == "built"
    assert state["squares"]["r0c1"]["missing"] == ["OSM fields and parking lots unavailable"]
    text = tw.summary(state)
    assert "r0c1 built without: OSM fields" in text and "--redo-incomplete" in text
    again = FakeBuilds(tmp_path)
    _build(tmp_path, again)
    assert again.calls == []
    redo = FakeBuilds(tmp_path)
    state = _build(tmp_path, redo, redo_incomplete=True)
    assert redo.calls == ["r0c1"] and state["squares"]["r0c1"]["missing"] == []
    assert "--redo-incomplete" not in tw.summary(state)


def test_what_a_build_went_without_is_read_from_its_log(tmp_path: Path) -> None:
    log = tmp_path / "a.log"
    log.write_text(
        "houses   12 buildings\n"
        "warning  OSM fields, parking lots and bus stops unavailable (all mirrors failed:)\n"
        "warning  no loop of streets passes the start\n"
        "warning  OSM fields, parking lots and bus stops unavailable (all mirrors failed:)\n"
    )
    assert tw._went_without(log) == ("OSM fields, parking lots and bus stops unavailable",)
    assert tw._went_without(tmp_path / "none.log") == ()


_CHILD = """
import pathlib, sys
out, track, how = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
print("warning  OSM signs and poles unavailable (no answer)")
if how == "refuse":
    print("error: there are no public streets in this area", file=sys.stderr)
    sys.exit(1)
if how == "crash":
    raise RuntimeError("boom")
if how == "hang":
    import time
    time.sleep(60)
(out / track).mkdir()
(out / track / (track + ".kn5")).write_bytes(b"k" * 1000)
print("time     1.0 s")
"""


def _real_runs(tmp_path: Path, plan: dict, timeout_s: float = 60.0) -> dict:
    """The real runner with a small stand-in program for the build."""
    def command(sq: tw.Square, track: str) -> list[str]:
        return [sys.executable, "-c", _CHILD, str(tmp_path), track, plan.get(sq.key, "ok")]

    run = tw.subprocess_runner(tmp_path, "Test", (), low_priority=False, timeout_s=timeout_s,
                               command=command)  # fmt: skip
    return tw.build_town(_grid(2, 1), tmp_path, name="Test", town_id="test", runner=run,
                         say=lambda text: None)  # fmt: skip


def test_each_square_runs_in_a_program_of_its_own(tmp_path: Path) -> None:
    state = _real_runs(tmp_path, {"r0c1": "crash"})
    ok, bad = state["squares"]["r0c0"], state["squares"]["r0c1"]
    assert ok["status"] == "built" and ok["kn5_mb"] == 0.0 and ok["seconds"] >= 0.0
    assert ok["missing"] == ["OSM signs and poles unavailable"]
    assert bad["status"] == "failed" and "logs/r0c1.log" in bad["error"]
    assert bad["error"].startswith("RuntimeError: boom")  # the crash's own last line
    log = (tmp_path / "test_town" / "logs" / "r0c1.log").read_text()
    assert "RuntimeError: boom" in log  # what went wrong can be read afterwards
    state = _real_runs(tmp_path, {})  # nothing to do for r0c0; r0c1 waits for --retry-failed
    assert state["squares"]["r0c1"]["status"] == "failed"


def test_a_refused_square_and_a_stuck_one(tmp_path: Path) -> None:
    state = _real_runs(tmp_path, {"r0c0": "refuse", "r0c1": "hang"}, timeout_s=1.0)
    assert state["squares"]["r0c0"]["status"] == "skipped"
    assert state["squares"]["r0c0"]["error"] == "there are no public streets in this area"
    stuck = state["squares"]["r0c1"]
    assert stuck["status"] == "failed" and "stopped after" in stuck["error"]
    assert stuck["seconds"] < 30.0  # it was stopped, not waited for
