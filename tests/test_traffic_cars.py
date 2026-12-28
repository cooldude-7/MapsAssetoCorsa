"""The player's own traffic cars as parked cars (driftmaps.traffic_cars): the files written into a
track, and the script itself against a stand-in for CSP (never the real game)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from driftmaps import traffic_cars as TC
from driftmaps.geometry.detail.cars import FAR_PREFIX, Spot

lupa = pytest.importorskip("lupa.luajit21")

STUB = Path(__file__).parent / "fixtures" / "cars_stub.lua"
CARS = "C:/Users/someone/AC/content/cars/"
KINDS = ("sedan", "suv", "hatchback", "pickup", "minivan")


def spot(x: float, kind: str, mesh: str) -> Spot:
    """Level, nose to the east."""
    return Spot(x, 1.0, 0.0, 90.0, 0.0, 0.0, kind, "white", "driveway", mesh=mesh)


def spots(n: int, step: float = 7.0) -> list[Spot]:
    return [spot(k * step, KINDS[k % 5], f"acmg_parked_{k}") for k in range(n)]


def disk(lua, *models: str) -> None:
    for m in models:
        folder = f"{CARS}nohesi_traffic_{m}/"
        for name, size in (("a", 9e6), ("b", 3e6), ("c", 1e6), ("d", 2e5)):
            lua.eval("STUB.disk")[f"{folder}{m}_{name}.kn5"] = size
        lua.eval("STUB.disk")[f"{folder}collider.kn5"] = 1e4


ALL = ("audi_a6", "bmw_x5", "ford_puma", "kia_k5", "tesla_model_y", "toyota_camry")


def track(n: int = 40, models=ALL, lacks: tuple[str, ...] = (), **stub):
    """The track script in a fresh CSP stand-in."""
    lua = lupa.LuaRuntime(unpack_returned_tuples=True)
    lua.execute(STUB.read_text(encoding="utf-8"))
    disk(lua, *models)
    for name in lacks:
        lua.eval("STUB.lacks")[name] = True
    for k, v in stub.items():
        lua.eval("STUB")[k] = v
    cars = spots(n)
    for s in cars:
        lua.globals().plainCar(s.mesh)
    lua.execute(TC.script_text("test_map", cars))
    return lua


def state(lua) -> tuple[list, list[str]]:
    """The loaded cars that show, and the plain cars that are hidden."""
    cars = list(lua.globals().standing().values())
    return cars, [k for k, v in lua.eval("STUB.meshes").items() if not v.visible]


def log(lua) -> str:
    return "\n".join(lua.eval("STUB.log").values())


def test_cars_stand_only_near_the_player_and_under_the_cap():
    lua = track()
    run = lua.globals().run
    run(40)
    cars, hidden = state(lua)
    assert len(cars) == len(hidden) == len(lua.eval("STUB.loads")) == 6
    assert "acmg_parked_4" not in hidden  # of seven near: both SUVs stand next to this minivan
    assert max(c.pos.x for c in cars) < 58 and all(c.look.x > 0.99 for c in cars)  # east
    assert all(load.file.endswith("_b.kn5") and load.main.endswith("_a.kn5")
               for load in lua.eval("STUB.loads").values())  # fmt: skip
    # Along the row: the cars follow, never more than the cap are loaded, no gap and no double.
    for x in range(0, 270, 10):
        lua.eval("SIM").cameraPosition = lua.globals().vec3(x, 0, 0)
        run(2)
        cars, hidden = state(lua)
        assert len(cars) == len(hidden) <= 10
        assert {f"acmg_parked_{round(c.pos.x / 7)}" for c in cars} == set(hidden)
    assert len(lua.eval("STUB.loads")) <= 10
    lua.eval("SIM").cameraPosition = lua.globals().vec3(5000, 0, 0)
    run(2)
    assert state(lua) == ([], [])


def test_the_plain_car_stays_until_the_load_has_finished():
    lua = track()
    lua.globals().run(8, False)  # nothing answers
    assert len(lua.eval("STUB.pending")) == 1 and state(lua) == ([], [])  # one load at a time
    lua.globals().answer()
    lua.globals().run(1, False)
    cars, hidden = state(lua)
    assert len(cars) == len(hidden) == 1
    # A load that never answers gives up after its time, and the others go on.
    lua.globals().run(70, False)
    assert "never answered" in log(lua)


@pytest.mark.parametrize(
    "lacks",
    [
        ("ac.findNodes",),
        ("ac.findMeshes",),
        (":setPosition",),
        (":loadKN5LODAsync", ":loadKN5LOD"),
        ("ac.store", "ac.load", "io.save", "ac.getFolder"),
        ("ac.getTrackDataFilename",),
        ("io.scanDir", "io.open"),
    ],
)
def test_a_missing_function_leaves_the_plain_cars(lacks):
    lua = track(lacks=lacks)
    if lacks[0] == "io.scanDir":
        lua.eval("STUB").fail = "nohesi"  # guessed names that aren't there
    lua.globals().run(30)
    cars, hidden = state(lua)
    assert len(cars) == len(hidden)
    if lacks[0] != "ac.store":
        assert not cars
    assert "script error" not in log(lua)


def test_no_folders_and_broken_files():
    lua = track(models=())
    lua.globals().run(10)
    assert state(lua) == ([], []) and "none of the traffic cars is installed" in log(lua)
    lua = track(fail="audi_a6")
    lua.globals().run(40)
    cars, hidden = state(lua)
    assert len(cars) == len(hidden) > 4
    assert sum("audi_a6" in load.file for load in lua.eval("STUB.loads").values()) == 1


def test_an_error_puts_every_plain_car_back():
    lua = track()
    lua.globals().run(30)
    assert state(lua)[1]
    lua.execute("function math.sqrt() error('boom') end")
    lua.globals().run(1)
    assert state(lua) == ([], []) and "script error" in log(lua)


def test_names_are_guessed_when_the_folder_cannot_be_listed():
    lua = track(models=(), scanFails=True)
    folder = f"{CARS}nohesi_traffic_audi_a6/nohesi_traffic_audi_a6"
    lua.eval("STUB.disk")[folder + ".kn5"] = 9e6
    lua.eval("STUB.disk")[folder + "_lod_b.kn5"] = 2e6
    lua.globals().run(20)
    assert state(lua)[0] and lua.eval("STUB.loads")[1].file == folder + "_lod_b.kn5"


def test_height_and_direction_are_adjustable():
    lua = track(n=2)
    lua.globals().run(15)
    kv = lua.eval("STUB.kv")
    kv["acmg.cars.up"], kv["acmg.cars.turn"] = 0.25, 180
    lua.globals().run(1)
    cars, _ = state(lua)
    assert cars and all(abs(c.pos.y - 1.25) < 1e-6 and c.look.x < -0.99 for c in cars)


def test_no_path_leaves_the_script():
    """Shared values and logs carry no folder of the player's disk, whatever goes wrong."""
    for kw in ({}, {"scanFails": True}, {"fail": "audi"}):
        lua = track(**kw)
        lua.globals().run(30)
        for text in [*map(str, lua.eval("STUB.kv").values()), log(lua),
                     *lua.eval("STUB.saved").values()]:  # fmt: skip
            assert "someone" not in text and ":/" not in text
        for text in map(str, lua.eval("STUB.kv").values()):
            assert ".kn5" not in text and "/" not in text


def test_axes_follow_the_ground():
    lua = lupa.LuaRuntime(unpack_returned_tuples=True)
    core = lua.execute((TC._source() / "core.lua").read_text(encoding="utf-8"))
    for args, look, up in (
        ((0, 0, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((90, 0, 0, 0), (1, 0, 0), (0, 1, 0)),
        ((0, 0, 0, 90), (1, 0, 0), (0, 1, 0)),
        ((0, 90, 0, 0), (0, 1, 0), (0, 0, 1)),  # nose up: the roof points back
        ((0, 0, 90, 0), (0, 0, -1), (1, 0, 0)),  # right side down
    ):
        a, b = core.axes(*args)
        assert list(a.values()) == pytest.approx(look, abs=1e-9)
        assert list(b.values()) == pytest.approx(up, abs=1e-9)


# -- the app --------------------------------------------------------------------------------------


def app_and_track(lacks: tuple[str, ...] = (), start_track: bool = True, **stub):
    lua = track(lacks=lacks, **stub) if start_track else None
    if lua is None:
        lua = lupa.LuaRuntime(unpack_returned_tuples=True)
        lua.execute(STUB.read_text(encoding="utf-8"))
        disk(lua, *ALL)
        for s in spots(40):
            lua.globals().plainCar(s.mesh)
    g = lua.globals()
    text = "C:/Users/someone/AC/content/tracks/test_map/extension/acmg_cars.lua"
    lua.execute("STUB.texts = {} TRACK_UPDATE = script.update script = {}")
    lua.eval("STUB.texts")[text] = TC.script_text("test_map", spots(40))
    folder = TC._source()
    g.SOURCES = lua.table(**{m: (folder / f"{m}.lua").read_text("utf-8")
                             for m in ("settings", "files")})  # fmt: skip
    lua.execute("function require(n) return assert(loadstring(SOURCES[n], n))() end")
    lua.execute((folder / "acmg-cars.lua").read_text(encoding="utf-8"))
    lua.execute("""
      local app = script.update
      function script.update(dt) if TRACK_UPDATE then TRACK_UPDATE(dt) end app(dt) end""")
    return lua


def saved(lua) -> str:
    return lua.eval("STUB.saved")["C:/Users/someone/logs/acmg-parked-cars.log"]


def test_app_writes_the_log_and_adjusts():
    lua = app_and_track()
    lua.globals().run(30)
    text = saved(lua)
    assert "nohesi_traffic_audi_a6/audi_a6_b.kn5 3.0 MB" in text and "map: " in text
    assert "loaded audi_a6" in text and "someone" not in text and "takes over" not in text
    lua.eval("STUB.clicks")["Up 1 cm##All cars"] = True
    lua.eval("script").windowMain()
    lua.execute("STUB.clicks = {}")
    lua.globals().run(1)
    cars, _ = state(lua)
    assert cars and all(abs(c.pos.y - 1.01) < 1e-6 for c in cars)
    assert lua.eval("STUB.kept") == "up=0.01"


def test_app_takes_over_when_the_track_script_does_not_run():
    lua = app_and_track(start_track=False)
    lua.globals().run(60)
    cars, hidden = state(lua)
    assert len(cars) == len(hidden) == 6
    assert "the app runs the cars" in saved(lua)


def test_app_does_nothing_on_other_maps():
    lua = app_and_track(start_track=False)
    lua.execute("STUB.texts = {} STUB.saved = {} STUB.kv = {}")
    lua.execute((TC._source() / "acmg-cars.lua").read_text(encoding="utf-8"))
    lua.globals().run(30)
    lua.eval("script").windowMain()
    assert not len(list(lua.eval("STUB.saved"))) and not list(lua.eval("STUB.kv"))


# -- files ----------------------------------------------------------------------------------------


def test_written_into_the_track(tmp_path):
    t = tmp_path / "test_map"
    (t / "extension").mkdir(parents=True)
    (t / "extension" / "ext_config.ini").write_text("[SCRIPT_0]\nSCRIPT = other.lua")
    cars = [*spots(3), spot(9, "suv", FAR_PREFIX + "7")]
    text = TC.write_script(t, cars).read_text(encoding="utf-8")
    assert text.count("mesh = 'acmg_parked_") == 3
    ini = (t / "extension" / "ext_config.ini").read_text()
    assert ini.splitlines() == [
        "[SCRIPT_0]", "SCRIPT = other.lua", "[SCRIPT_1]", "SCRIPT = acmg_cars.lua"]  # fmt: skip
    names = zipfile.ZipFile(TC.pack(t, tmp_path / "out.zip")).namelist()
    assert "content/tracks/test_map/extension/acmg_cars.lua" in names
    assert "apps/lua/acmg-cars/manifest.ini" in names
    assert not any(n.lower().endswith(".kn5") for n in names)


def test_app_install(tmp_path):
    folder = TC.install_app(tmp_path)
    assert folder == TC.app_dir(tmp_path) and (folder / "core.lua").is_file()
    TC.install_app(tmp_path)  # an update


def test_cli_refuses_what_does_not_go_together():
    from typer.testing import CliRunner

    from driftmaps.cli import app

    base = ["build", "--start", "43.8,-80.0", "--end", "43.81,-80.0", "--name", "x"]
    for extra in (["--no-parked-cars"], ["--stream-tiles", "250"]):
        assert CliRunner().invoke(app, [*base, "--traffic-cars", *extra]).exit_code == 2
