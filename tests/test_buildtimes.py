"""tools/buildtimes.py: the step table and the plumbing of a measured run. No real build."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "buildtimes.py"


def _tool():
    spec = importlib.util.spec_from_file_location("acmg_buildtimes", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_file(path: Path, scale: float) -> None:
    steps = [["Finding the streets", 0.0, 0.0, 100.0, 150.0],
             ["Draping the aerial photo", 60.0, 2.0, 150.0, 900.0 * scale],
             ["Placing buildings", 60.0 + 30.0 * scale, 2.0 + 30.0 * scale, 800.0, 1000.0],
             ["end", 60.0 + 30.0 * scale + 10.0 * scale**2, 2.0 + 30.0 * scale + 10.0 * scale**2,
              700.0, 700.0]]  # fmt: skip
    path.write_text(json.dumps({"clock_s": steps[-1][1], "cpu_s": steps[-1][2], "steps": steps,
                                "highest_mb": 1000.0, "places": {}}))  # fmt: skip


def test_the_table_says_how_each_step_grows(tmp_path: Path, capsys) -> None:
    _run_file(tmp_path / "a.json", 1.0)
    _run_file(tmp_path / "b.json", 4.0)
    _tool().table([f"{tmp_path / 'a.json'}:1", f"{tmp_path / 'b.json'}:4"])
    lines = capsys.readouterr().out.splitlines()
    by = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:-1]] for ln in lines[2:]}
    # cpu / clock / highest GB; a step that mostly waits costs the same at any size
    assert by["Finding the streets"] == ["2 / 60 / 0.1", "2 / 60 / 0.1", "^0.0"]
    assert by["Draping the aerial photo"] == ["30 / 30 / 0.9", "120 / 120 / 3.6", "^1.0"]
    assert by["Placing buildings"][2] == "^2.0"  # 10 s -> 160 s for 4 times the area: too fast
    assert by["**whole build**"][0] == "42 / 100 / 1.0"


def test_a_measured_run_writes_its_file_even_when_the_build_refuses(tmp_path, monkeypatch) -> None:
    import driftmaps.area as area
    import driftmaps.build as build

    monkeypatch.setattr(area, "build_area", area.build_area)  # put back after the test
    monkeypatch.setattr(build, "build_track", build.build_track)
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    out = tmp_path / "run.json"
    code = _tool().run(str(out), ["build", "--area", "not an area", "--name", "x",
                                  "--out", str(tmp_path)])  # fmt: skip
    assert code != 0
    data = json.loads(out.read_text())
    assert data["steps"][-1][0] == "end" and data["cpu_s"] > 0.0
