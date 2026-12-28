"""The detail levels, the check of the PC and the monitor: the in-game app in a real LuaJIT, the
drives the desktop app keeps, and the level it suggests."""

from __future__ import annotations

import json
import os

import pytest

from driftmaps import detail
from driftmaps.ac.scene import marker_built_at, marker_value, stamp_marker
from driftmaps.app.monitor import Monitor, read_report
from driftmaps.detail import Drive, building_options, suggest
from driftmaps.geometry.buildings import BuildingOptions
from driftmaps.pc_specs import GpuLoad, Specs, gpu_load, read_specs
from tests.gps_lua import APP

MONITOR = APP.parent / "acmg-monitor"
PC = Specs("NVIDIA GeForce RTX 5060", 8151, 32_600, "A processor", 16)


# -- the in-game app ----------------------------------------------------------------------------

STUB = """
SIM = { isPaused = false, windowWidth = 2560, windowHeight = 1440 }
CAR = { position = { x = 0, y = 0, z = 0 }, speedKmh = 80 }
SAVED, LOG, TEXT, CLOCK = {}, {}, {}, 0
ac = { getSim = function () return SIM end, getCar = function () return CAR end,
  log = function (t) LOG[#LOG + 1] = t end, getPatchVersion = function () return '0.2.11' end,
  getTrackFullID = function () return 'my_"road"' end, FolderID = { Logs = 7 },
  getFolder = function () return 'logs' end }
io = { save = function (p, d) SAVED[p] = d return true end }
os = { preciseClock = function () return CLOCK end,
  date = function () return '2026-12-28T20:00:00Z' end }
ui = { text = function (t) TEXT[#TEXT + 1] = t end }
script = {}
function FRAMES(n, dt) for _ = 1, n do CLOCK = CLOCK + dt; script.update(dt) end end
"""


def game(before: str = ""):
    pytest.importorskip("lupa")
    try:
        from lupa import luajit21 as lua
    except ImportError:
        from lupa import luajit20 as lua
    rt = lua.LuaRuntime(unpack_returned_tuples=True)
    rt.execute(f"package.path = [[{MONITOR.as_posix()}/?.lua]]")
    rt.execute(STUB + before)
    rt.execute((MONITOR / "acmg-monitor.lua").read_text(encoding="utf-8"))
    return rt


def saved(rt) -> dict:
    return json.loads(rt.eval("SAVED['logs/acmg-monitor.json']"))


def test_the_game_app_measures_usual_and_slow_frames(tmp_path):
    rt = game("ac.getVRAMConsumption = function () return { usage = 3000, budget = 7300 } end")
    rt.execute("FRAMES(700, 1 / 60)")  # the first seconds do not count
    rt.execute("CAR.position.x = 120; FRAMES(6000, 1 / 100)")
    rt.execute("CAR.position.x = 420; FRAMES(120, 1 / 40)")
    rt.execute("FRAMES(2, 3.0)")  # a pause is no slow frame
    rt.execute("SIM.isPaused = true; FRAMES(500, 1 / 10); SIM.isPaused = false")
    rt.execute("CAR.position.x = 120; FRAMES(600, 1 / 100)")
    r = saved(rt)
    assert r["track"] == 'my_"road"' and (r["width"], r["height"]) == (2560, 1440)
    assert r["fps_usual"] == pytest.approx(100, abs=3) and r["fps_low"] == pytest.approx(40, abs=1)
    assert (r["vram_used"], r["vram_budget"]) == (3000, 7300)
    assert r["slow"][0]["x"] == 425 and r["slow"][0]["fps"] == pytest.approx(40, abs=1)
    rt.execute("script.windowMain()")
    assert any("Usual: 100 FPS" in t for t in rt.eval("TEXT").values())
    path = tmp_path / "r.json"
    path.write_text(rt.eval("SAVED['logs/acmg-monitor.json']"), encoding="utf-8")
    assert read_report(path)["fps_low"] == r["fps_low"]


def test_the_game_app_works_without_the_optional_calls():
    rt = game("os = { clock = os.clock }; ac.getPatchVersion = nil; SIM = { isPaused = false }")
    rt.execute("FRAMES = nil; for _ = 1, 3000 do script.update(1 / 50) end; script.windowMain()")
    r = saved(rt)
    assert r["vram_used"] is None and r["width"] is None and r["start"] == ""
    assert r["fps_usual"] == pytest.approx(50, abs=1)
    assert len(rt.eval("LOG")) == 1  # no errors


# -- the PC -------------------------------------------------------------------------------------


def test_reading_the_graphics_card():
    load = [["[N/A]", "1", "2"], ["41", "2900", "8151"]]
    rows = {
        "name,memory.total": [["NVIDIA GeForce RTX 5060", "8151"]],
        "utilization.gpu,memory.used,memory.total": load,
    }
    s = read_specs(lambda f: rows[f])
    assert (s.gpu, s.vram_mb) == ("NVIDIA GeForce RTX 5060", 8151) and s.ram_mb and s.cores
    assert gpu_load(lambda f: rows[f]) == GpuLoad(41, 2900, 8151)
    assert gpu_load(lambda f: []) is None


# -- the levels ---------------------------------------------------------------------------------


def test_a_higher_level_keeps_more_houses_with_sharper_walls():
    assert building_options("normal") is None  # as before levels existed
    high, best = building_options("high"), building_options("max")
    base = BuildingOptions()
    assert base.town_budget_bytes < high.town_budget_bytes < best.town_budget_bytes
    assert base.max_distance_m < high.max_distance_m < best.max_distance_m
    assert high.atlas_size == detail.wall_texture_px("high") > base.atlas_size
    area = BuildingOptions(town_budget_bytes=56_000_000, max_buildings=7000, collide_within_m=4.5)
    more = building_options("max", area)
    assert more.town_budget_bytes == 140_000_000 and more.collide_within_m == 4.5
    assert detail.aerial_quality("high") == "high" and detail.aerial_quality("max", "off") == "off"


def drive(low, usual=None, level="high", busy=None, used=None, seconds=300.0):
    return Drive(seconds, usual or low * 1.3, low, level, busy, used, 8151 if used else None)


def test_the_suggestion_follows_the_pc_then_the_drive():
    assert suggest(PC).level == "high" and not suggest(PC).measured
    assert suggest(Specs("Small", 4096, 32_600)).level == "normal"
    assert suggest(Specs("Card", 8151, 8_100)).level == "normal"
    assert suggest(Specs()).level == "normal"
    assert suggest(PC, drive(100, seconds=20)) == suggest(PC)  # too short
    assert suggest(PC, drive(100, busy=55, used=3000)).level == "max"
    assert suggest(PC, drive(58, usual=60, busy=30, used=3000)).level == "high"
    assert suggest(PC, drive(60, usual=60, busy=30, used=3000)).level == "max"  # a frame limit
    assert suggest(PC, drive(65, busy=97, used=3000)).level == "high"  # flat out
    assert suggest(PC, drive(30, busy=98, used=3000)).level == "normal"
    assert suggest(PC, drive(100, busy=50, used=7800)).level == "normal"  # memory full
    assert suggest(PC, drive(120, level="max", busy=50, used=4000)).level == "max"
    assert "processor" in suggest(PC, drive(30, busy=40, used=3000)).why
    assert drive(60, usual=60, busy=50).fps_possible == 120


# -- the desktop side ---------------------------------------------------------------------------


@pytest.fixture
def pc(tmp_path):
    logs, tracks, data = (tmp_path / n for n in ("logs", "tracks", "data"))
    for d in (logs, tracks / "my_road", tracks / "theirs", data):
        d.mkdir(parents=True)
    stamp_marker(tracks / "my_road", 1000.0, detail="high", app_version="0.7.3")
    loads = [GpuLoad(40, 3000, 8151), GpuLoad(60, 3400, 8151), GpuLoad(50, 3200, 8151)]
    now = [5000.0]

    def make():
        return Monitor(data, lambda: tracks, logs_dir=lambda: logs, load=lambda: loads.pop(0),
                       specs=lambda: PC, clock=lambda: now[0])  # fmt: skip

    def report(track="my_road", start="a", **kw):
        r = {"version": 1, "track": track, "start": start, "csp": "0.2.11", "seconds": 200,
             "fps_usual": 110, "fps_low": 82, "slow": [], **kw}  # fmt: skip
        path = logs / "acmg-monitor.json"
        path.write_text(json.dumps(r), encoding="utf-8")
        os.utime(path, (now[0], now[0]))

    return make, report, now


def test_a_drive_is_kept_with_what_the_card_said(pc):
    make, report, now = pc
    m = make()
    m.poll()
    assert m.status()["drive"] is None and m.status()["suggested"]["level"] == "high"
    for _ in range(3):
        now[0] += 5
        report()
        m.poll()
    now[0] += 100
    m.poll()  # the drive is over: the card is not asked any more
    d = m.status()["drive"]
    assert (d["track"], d["level"], d["gpu_busy"]) == ("my_road", "high", 50)
    assert d["spare_mb"] == 8151 - 3400 and d["fps_possible"] == pytest.approx(220)
    assert m.status()["suggested"] == {"level": "max", "measured": True,
                                       "why": m.suggestion().why}  # fmt: skip
    assert make().status()["drive"] == d  # after a restart


def test_other_tracks_and_broken_reports_are_ignored(pc):
    make, report, now = pc
    m = make()
    now[0] += 1000
    report(track="theirs")
    now[0] += 1000
    m.poll()
    report(track="../my_road", start="b")
    now[0] += 1000
    m.poll()
    assert m.last() is None
    for bad in ('{"version": 1, "tr', "[]", '{"version": 1, "seconds": "x"}'):
        path = m.logs_dir() / "acmg-monitor.json"
        path.write_text(bad, encoding="utf-8")
        assert read_report(path) is None


def test_the_marker_keeps_facts_beside_the_build_time(tmp_path):
    stamp_marker(tmp_path, 1234.0, detail="max")
    assert marker_built_at(tmp_path) == 1234.0 and marker_value(tmp_path, "detail") == "max"
    assert marker_value(tmp_path, "app_version") is None
    assert marker_value(tmp_path / "none", "detail") is None
