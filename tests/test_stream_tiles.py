"""Tile streaming (driftmaps.stream_tiles, csp/track-tiles): the cut, checked with our own KN5
reader, and the Lua run in LuaJIT against a stubbed CSP. Synthetic data only."""

from __future__ import annotations

import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from driftmaps.ac.kn5 import read_kn5, validate, write_kn5
from driftmaps.ac.model import Dummy, Kn5, Mesh, Texture
from driftmaps.ac.scene import MARKER_FILE, TrackFolderError, ks_per_pixel
from driftmaps.ac.textures import encode_dds
from driftmaps.geometry.primitives import box, flat_grid, merge, to_kn5_mesh
from driftmaps.stream_tiles import (
    LOW_SINK_M,
    SCRIPT_FILE,
    lua_dir,
    pack_for_game,
    prepare_all_loaded,
    round_vertices,
    split_kn5,
    write_app,
    write_tiles_track,
)

# -------------------------------------------------------------------------------------------
# A small made-up track: 1.2 km of road along -Z, a house every 60 m, photo ground
# -------------------------------------------------------------------------------------------


def _dds(rgb, size=(64, 64)) -> bytes:
    return encode_dds(Image.new("RGB", size, rgb), "BC1", True)


def _building(x: float, z: float):
    roof = SimpleNamespace(centre=np.array([x, z]), long_axis=np.array([1.0, 0.0]),
                           short_axis=np.array([0.0, 1.0]), half_length=6.0, half_width=4.0,
                           rise=2.0)  # fmt: skip
    ring = np.array([[x - 6, z - 4], [x + 6, z - 4], [x + 6, z + 4], [x - 6, z + 4]])
    return SimpleNamespace(roof=roof, ring=ring, base_y=-0.5, ground_y=0.0, eave_h=5.0,
                           wall_style="stucco", roof_style="flat_membrane")  # fmt: skip


HOUSES = [(20.0, -30.0 - 60.0 * k) for k in range(20)]


@pytest.fixture(scope="module")
def track(tmp_path_factory):
    names = ("asphalt.dds", "wall_hidden.dds", "dm_buildings.dds", "dm_aerA000.dds",
             "dm_aerA001.dds")  # fmt: skip
    textures = [Texture(n, _dds((40 * k, 90, 60))) for k, n in enumerate(names)]
    mats = [ks_per_pixel(n.split(".")[0], n) for n in names]
    road = flat_grid((-4, 4), (-1200, 0), 10.0)
    houses = merge([box((x, 2.5, z), (12, 5, 8)) for x, z in HOUSES])
    children = [
        to_kn5_mesh(road, "1ROAD_c000", 0),
        to_kn5_mesh(houses, "buildings_000", 2, lod_out=1200.0),
        to_kn5_mesh(box((-20, 1, -600), (1, 2, 1200)), "1WALL_c000", 2, is_renderable=False),
    ]
    for k in range(2):
        g = flat_grid((4, 60), (-600 * (k + 1), -600 * k), 4.0)
        g.uvs[:] = np.column_stack([(g.positions[:, 0] - 4) / 56,
                                    -g.positions[:, 2] / 600 - k])  # fmt: skip
        children.append(to_kn5_mesh(g, f"1GRASS_tA{k:03d}", 3 + k))
    children.append(Dummy("AC_START_0"))
    folder = tmp_path_factory.mktemp("tracks") / "acmg_stream_a"
    (folder / "ui").mkdir(parents=True)
    (folder / MARKER_FILE).write_text("")
    (folder / "ui" / "ui_track.json").write_text(json.dumps({"name": "A", "tags": []}))
    write_kn5(Kn5(Dummy("acmg_stream_a", children=children), textures, mats),
              folder / "acmg_stream_a.kn5")  # fmt: skip
    prepare_all_loaded(folder)
    out, sizes = write_tiles_track(folder, "acmg_stream_b", "B", [_building(*h) for h in HOUSES])
    return SimpleNamespace(a=folder, b=out, sizes=sizes)


def _meshes(kn5: Kn5) -> list[Mesh]:
    return [n for n in kn5.iter_nodes() if isinstance(n, Mesh)]


def _soup(meshes) -> np.ndarray:
    """Sorted triangles (corner positions), to compare geometry whatever the mesh split."""
    t = np.concatenate([m.positions[m.indices].reshape(-1, 9) for m in meshes])
    return t[np.lexsort(t.T)]


def test_nothing_is_lost_and_physics_stays(track):
    a = read_kn5(track.a / "acmg_stream_a.kn5")
    main = read_kn5(track.b / "acmg_stream_b.kn5")
    tiles = [read_kn5(track.b / "extension" / "tiles" / i["file"]) for i in track.sizes["items"]]
    assert validate(main) == []

    def physical(k):
        return [m for m in _meshes(k) if m.name[0].isdigit()]

    assert np.array_equal(_soup(physical(a)), _soup(physical(main)))
    seen = [m for t in tiles for m in _meshes(t)]
    want = [m for m in _meshes(a) if m.name.startswith(("buildings", "1GRASS_t"))]
    assert np.array_equal(_soup(want), _soup(seen))
    assert not any(m.name[0].isdigit() for m in seen)  # tiles never have physics
    assert all(m.is_renderable for m in seen)
    grass = [m for m in _meshes(main) if m.name.startswith("1GRASS_t")]
    assert grass and not any(m.is_renderable for m in grass)
    assert any(n.name == "AC_START_0" for n in main.iter_nodes())
    assert main.root.name == "acmg_stream_b"


def test_textures_are_shared(track):
    folder = track.b / "extension" / "tiles"
    shared = read_kn5(folder / "shared.kn5")
    assert {t.name for t in shared.textures} == {"dm_buildings.dds"}
    assert validate(shared) == []
    for item in track.sizes["items"]:
        k = read_kn5(folder / item["file"])
        names = {t.texture_name for m in k.materials for t in m.textures}
        if item["shared"]:
            assert k.textures == []
            assert names <= {t.name for t in shared.textures}
        else:
            assert validate(k) == []
    assert (folder / "tex" / "dm_buildings.dds").is_file()
    main = read_kn5(track.b / "acmg_stream_b.kn5")
    assert "dm_buildings.dds" not in {t.name for t in main.textures}


def test_bounds_and_houses_stay_whole(track):
    folder = track.b / "extension" / "tiles"
    houses = 0
    for item in track.sizes["items"]:
        pos = np.concatenate([m.positions for m in _meshes(read_kn5(folder / item["file"]))])
        assert np.allclose(pos.min(0)[[0, 2]], (item["x0"], item["z0"]), atol=0.01)
        assert np.allclose(pos.max(0)[[0, 2]], (item["x1"], item["z1"]), atol=0.01)
        if item["shared"]:
            count = len(pos) / 24  # 24 vertices per box
            assert count == int(count)
            houses += count
    assert houses == len(HOUSES)


def test_stand_ins_stay_inside_and_below(track):
    main = _meshes(read_kn5(track.b / "acmg_stream_b.kn5"))
    blocks = np.concatenate([m.positions for m in main if m.name.startswith("lo_blk_")])
    x = blocks[:, 0]
    assert x.min() > 14.0 and x.max() < 26.0  # the houses are 14..26
    ground = [m for m in main if m.name.startswith("lo_gnd_")]
    assert ground and all(np.allclose(m.positions[:, 1], -LOW_SINK_M, atol=0.01) for m in ground)
    full = sum(m.vertex_count for m in main if m.name.startswith("1GRASS_t"))
    assert sum(m.vertex_count for m in ground) < full / 2
    for m in blocks_and_ground(main):  # faces point the way their normals say
        p = m.positions[m.indices.reshape(-1, 3)]
        face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        assert ((face * m.normals[m.indices.reshape(-1, 3)].sum(1)).sum(1) > 0).all()


def blocks_and_ground(meshes):
    return [m for m in meshes if m.name.startswith("lo_")]


def test_files_are_complete(track, tmp_path):
    ini = (track.b / "extension" / "ext_config.ini").read_text()
    assert ini == f"[SCRIPT_0]\nSCRIPT = {SCRIPT_FILE}\n"
    assert (track.a / "extension" / SCRIPT_FILE).is_file()
    assert json.loads((track.b / "ui" / "ui_track.json").read_text())["name"] == "B"
    app = write_app(tmp_path)
    assert (app / "manifest.ini").is_file() and (app / "acmg_stream_test.lua").is_file()
    with zipfile.ZipFile(pack_for_game(track.b, tmp_path / "b.zip")) as z:
        names = z.namelist()
    assert "content/tracks/acmg_stream_b/extension/tiles/shared.kn5" in names
    assert "apps/lua/acmg_stream_test/manifest.ini" in names


def test_refuses_a_folder_it_did_not_make(track):
    other = track.a.parent / "someone_elses"
    other.mkdir()
    with pytest.raises(TrackFolderError):
        write_tiles_track(track.a, "someone_elses", "x")


def test_split_without_photo_or_buildings():
    grid = to_kn5_mesh(flat_grid((0, 10), (0, 10), 5.0), "1GRASS_t000", 0)
    k = Kn5(Dummy("x", children=[grid]), [Texture("grass.dds", _dds((0, 99, 0)))],
            [ks_per_pixel("grass", "grass.dds")])  # fmt: skip
    out = split_kn5(round_vertices(k))
    assert out.items == [] and validate(out.main) == []
    assert _meshes(out.main)[0].is_renderable


# -------------------------------------------------------------------------------------------
# Decisions (core.lua)
# -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def lupa():
    pytest.importorskip("lupa")
    for name in ("luajit21", "luajit20"):  # CSP runs LuaJIT
        try:
            return __import__(f"lupa.{name}", fromlist=["LuaRuntime"])
        except ImportError:
            continue
    pytest.skip("no LuaJIT in lupa")


class Core:
    """core.lua with a row of 100 m tiles along x and a loader that answers after `delay` s."""

    def __init__(self, lupa, n=30, delay=0.3, **config):
        self.lua = lupa.LuaRuntime(unpack_returned_tuples=True)
        self.M = self.lua.execute((lua_dir() / "core.lua").read_text(encoding="utf-8"))
        items = [{"id": str(k), "x0": k * 100, "x1": k * 100 + 100, "z0": 0, "z1": 100,
                  "load": 300, "unload": 420, "mb": 1} for k in range(n)]  # fmt: skip
        self.st = self.M.new(self.lua.table_from(items, recursive=True),
                             self.lua.table_from(config))  # fmt: skip
        self.now, self.delay, self.log, self.due = 0.0, delay, [], []
        self.max_inflight = 0
        self.fail = lambda i: False
        self.M.startBurst(self.st, 0)

    def step(self, x, vx=0.0, dt=0.02, z=50.0):
        self.now += dt
        for item in [d for d in self.due if d[0] <= self.now]:
            self.due.remove(item)
            _, i, token = item
            ok = self.M.loaded(self.st, i, token, not self.fail(i), self.now)
            self.log.append(("answer", i, ok))
        focus = self.lua.table_from({"x": x, "z": z, "vx": vx, "vz": 0.0})
        for a in self.M.step(self.st, focus, self.now).values():
            op, i, token = a[1], a[2], a[3]
            self.log.append((op, i, token))
            if op == "load":
                self.due.append((self.now + self.delay, i, token))
        self.max_inflight = max(self.max_inflight, self.st.inflight)

    def drive(self, x0, x1, speed, dt=0.02):
        v = speed if x1 > x0 else -speed
        for x in np.arange(x0, x1, v * dt):
            self.step(float(x), v, dt)

    def wait(self, x, seconds=5.0):
        for _ in range(int(seconds / 0.02)):
            self.step(x)

    def shown(self):
        return {i - 1 for i in range(1, len(self.st.s) + 1) if self.st.s[i] == self.M.SHOWN}

    def ops(self, op):
        return [e[1] - 1 for e in self.log if e[0] == op]


def test_loads_near_and_drops_far(lupa):
    c = Core(lupa)
    c.wait(50.0)
    assert c.shown() == {0, 1, 2, 3}  # up to 300 m from x = 50
    c.drive(50.0, 1550.0, 30.0)
    assert 15 in c.shown() and 0 not in c.shown()
    assert c.st.late == 0 and c.st.drops > 5
    c.wait(1550.0)
    assert c.shown() == set(range(11, 20))  # unloaded only beyond 420 m


def test_loads_ahead_of_the_car_first(lupa):
    c = Core(lupa, delay=1.0)
    c.wait(1500.0)
    c.log.clear()
    c.st.cfg.maxInflight = 1
    c.drive(1500.0, 1700.0, 40.0)
    assert c.ops("load") and all(i >= 18 for i in c.ops("load"))
    # A standing car has no direction: the nearest tile comes first, on either side.
    c = Core(lupa, burstInflight=1)
    c.wait(1500.0)
    order = [abs(i + 0.5 - 15) for i in c.ops("load")]
    assert order == sorted(order)


def test_no_flicker_at_the_edge(lupa):
    c = Core(lupa)
    c.wait(1000.0)
    c.log.clear()
    for k in range(3000):  # back and forth over the load distance of a tile
        c.step(1000.0 + 25.0 * np.sin(k / 40))
    assert len(c.ops("load")) <= 2 and c.ops("drop") == []


def test_limits_loads_and_shows(lupa):
    c = Core(lupa, delay=0.5)
    c.wait(50.0)
    c.max_inflight = 0
    c.log.clear()
    c.drive(50.0, 2500.0, 60.0)
    assert c.max_inflight <= c.st.cfg.maxInflight


def test_hides_before_dropping(lupa):
    c = Core(lupa)
    c.wait(50.0)
    c.drive(50.0, 1500.0, 40.0)
    for i in set(c.ops("drop")):
        events = [(k, e[0]) for k, e in enumerate(c.log) if e[1] - 1 == i]
        last = [op for _, op in events]
        assert last.index("hide") < last.index("drop")


def test_teleport_fills_quickly(lupa):
    c = Core(lupa, delay=0.2)
    c.wait(50.0)
    assert c.M.isTeleport(c.st.cfg, 50, 50, 2500, 50, 30, 0.02)
    assert not c.M.isTeleport(c.st.cfg, 0, 0, 1.0, 0, 50, 0.02)
    assert not c.M.isTeleport(c.st.cfg, 0, 0, 80, 0, 80, 1.0)  # one long frame is no teleport
    c.M.startBurst(c.st, c.now)
    c.wait(2500.0, 1.5)
    assert {22, 23, 24, 25, 26, 27} <= c.shown() and 0 not in c.shown()
    assert c.st.late == 0


def test_failed_and_lost_loads(lupa):
    c = Core(lupa)
    c.fail = lambda i: i == 2
    c.wait(50.0, 60.0)
    assert c.ops("load").count(1) == 3  # tried three times, then left alone
    assert c.shown() == {0, 2, 3}
    assert c.st.inflight == 0
    # A load that never answers frees its slot; its late answer is refused.
    c = Core(lupa, delay=1e9, n=1, timeoutS=2)
    c.wait(50.0, 3.0)
    assert c.st.timeouts == 1 and c.st.inflight == 0
    assert c.M.loaded(c.st, 1, 1, True, c.now) is False


def test_keeps_tiles_when_they_cannot_be_removed(lupa):
    c = Core(lupa, canDrop=False)
    c.wait(50.0)
    c.drive(50.0, 1500.0, 40.0)
    c.wait(1500.0)
    c.log.clear()
    c.drive(1500.0, 50.0, 40.0)
    assert c.ops("drop") == []
    assert 0 in c.ops("show") and 0 not in c.ops("load")  # shown again, not loaded again


def test_town_sized_list_is_quick(lupa):
    c = Core(lupa, n=4500)
    c.wait(50.0, 1.0)
    clock = c.lua.eval("os.clock")
    t = clock()
    for k in range(1000):
        c.step(50.0 + k)
    assert (clock() - t) / 1000 < 0.02  # seconds per frame with Python overhead; about 0.1 ms alone


def test_verdict_and_memory(lupa):
    c = Core(lupa)
    M, t = c.M, c.lua.table_from

    def verdict(busy, quiet=(10,), **kw):
        s = M.newStats()
        for ms in busy:
            M.addFrame(s, ms, True)
        for ms in quiet * 3000:
            M.addFrame(s, ms, False)
        base = dict(tiles=70, loads=50, drops=30, late=0, failures=0)
        return M.verdict(s, t(base | kw))[0]

    assert verdict([12, 20]) == "PASS"
    assert verdict([12, 45]) == "OK"
    assert verdict([12, 90]) == "FAIL"
    assert verdict([12, 90], (10, 85)) == "UNCLEAR"
    assert verdict([12], late=1) == "FAIL"
    assert verdict([12], failures=2) == "FAIL"
    assert verdict([12], loads=3) == "KEEP DRIVING"
    assert verdict([], tiles=0) == "BASELINE"

    def memory(rows):
        keys = ("vram", "held", "dropped")
        return M.memoryVerdict(t([dict(zip(keys, r, strict=True)) for r in rows], recursive=True))

    assert memory([(4000, 20, 0), (4010, 20, 200)]) == "released"
    assert memory([(4000, 20, 0), (4100, 20, 100), (4200, 20, 200)]) == "growing"
    assert memory([(4000, 20, 0)]) == "unknown"


# -------------------------------------------------------------------------------------------
# The whole track script against a stubbed CSP
# -------------------------------------------------------------------------------------------

HARNESS = r"""
H = { time = 0, logs = {}, stored = {}, pending = {}, live = {}, calls = {}, delay = 0.2,
  car = { position = { x = 0, y = 0, z = 0 }, velocity = { x = 0, y = 0, z = 0 } },
  sim = { dt = 0.016 }, vram = 4000, noDispose = false, noAsync = false, badFolders = 0 }
local Node = {}
Node.__index = Node
local function node(file, main)
  return setmetatable({ file = file, main = main, visible = true }, Node)
end
function Node:empty() return self.gone == true end
function Node:setVisible(v) assert(not self.disposed); self.visible = v; return self end
function Node:findMeshes(q) H.calls[#H.calls + 1] = 'find ' .. q; return node(q) end
function Node:setMaterialTexture(slot, file) H.calls[#H.calls + 1] = slot .. '=' .. file end
local function open(file, main)
  if H.badFolders > 0 then H.badFolders = H.badFolders - 1; return nil end
  if H.broken and file:find(H.broken, 1, true) then return nil end
  local n = node(file, main)
  H.live[n] = true
  return n
end
local function async(file, main, cb)
  H.pending[#H.pending + 1] = { at = H.time + H.delay, run = function ()
    local n = open(file, main)
    if n then cb(nil, n) else cb('no such file', nil) end
  end }
end
root = node('root')
function root:loadKN5(f) return open(f) end
function root:loadKN5LOD(f, m) return open(f, m) end
function root:loadKN5Async(f, cb) async(f, nil, cb) end
function root:loadKN5LODAsync(f, m, cb) async(f, m, cb) end
ac = {
  getSim = function () return H.sim end,
  getCar = function () return H.car end,
  log = function (s) H.logs[#H.logs + 1] = s end,
  debug = function () end,
  store = function (k, v) H.stored[k] = v end,
  load = function (k) return H.stored[k] end,
  findNodes = function (q) return q == 'trackRoot:yes' and root or node('none') end,
  findMeshes = function (q)
    H.low = H.low or {}
    H.low[q] = H.low[q] or node(q)
    return H.low[q]
  end,
  getTrackDataFilename = function (f) return 'C:\\ac\\content\\tracks\\x\\data\\' .. f end,
  onSessionStart = function (f) H.restart = f end,
}
ui, script = {}, {}
os.preciseClock = function () return H.time end
function H.setup()
  if not H.noDispose then
    function Node:dispose()
      assert(not self.disposed and not self.visible)
      self.disposed, H.live[self] = true, nil
    end
  end
  if H.noAsync then root.loadKN5Async, root.loadKN5LODAsync = nil, nil end
end
function H.step(dt, work)
  H.time = H.time + dt
  H.sim.dt = dt
  local due = {}
  for i = #H.pending, 1, -1 do
    if H.pending[i].at <= H.time then due[#due + 1] = table.remove(H.pending, i) end
  end
  for i = #due, 1, -1 do due[i].run() end
  script.update(dt)
end
function H.drive(z0, z1, speed)
  local dir = z1 > z0 and 1 or -1
  H.car.velocity.z = dir * speed
  for d = 0, math.abs(z1 - z0), speed * 0.016 do
    H.car.position.z = z0 + dir * d
    H.step(0.016)
  end
end
function H.liveTiles()
  local n, vis = 0, 0
  for k in pairs(H.live) do
    if not k.file:find('shared') then n = n + 1; if k.visible then vis = vis + 1 end end
  end
  return n, vis
end
"""


class Game:
    def __init__(self, lupa, track_dir, **flags):
        self.lua = lupa.LuaRuntime(unpack_returned_tuples=True)
        self.lua.execute(HARNESS)
        self.H = self.lua.globals().H
        for k, v in flags.items():
            self.H[k] = v
        self.H.setup()
        self.text = (track_dir / "extension" / SCRIPT_FILE).read_text(encoding="utf-8")

    def start(self):
        self.lua.execute(self.text)
        return self

    @property
    def report(self) -> str:
        return self.H.stored["acmg.stream.report"]

    @property
    def log(self) -> str:
        return "\n".join(self.H.logs.values())


def test_track_script_drives_the_test_track(lupa, track):
    g = Game(lupa, track.b).start()
    for _ in range(3):
        g.H.drive(0, -1200, 25)
        g.H.drive(-1200, 0, 25)
    live, visible = g.H.liveTiles()
    assert 0 < live < len(track.sizes["items"]) and visible > 0
    assert "Missing: ac.getVRAMConsumption" in g.report
    assert "0 failed" in g.report and "0 late" in g.report
    assert "FAILED" not in g.log and "error" not in g.log
    # Object tiles name the shared file, ground tiles stand alone.
    for n in g.H.live:
        assert (n.main is not None) == n.file.endswith("_obj.kn5")
    # The stand-in shows exactly when its tile doesn't.
    assert any(not n.visible for n in g.H.low.values())
    assert any(n.visible for n in g.H.low.values())


def test_all_loaded_version_only_measures(lupa, track):
    g = Game(lupa, track.a).start()
    g.H.drive(0, -1000, 25)
    assert g.report.startswith("BASELINE") and g.H.liveTiles()[0] == 0


def test_teleport_and_restart(lupa, track):
    g = Game(lupa, track.b).start()
    g.H.drive(0, -300, 25)
    g.H.drive(-1200, -1190, 10)
    assert "teleport" in g.log
    g.H.restart(0, True)
    g.H.drive(0, -20, 10)
    assert "session start" in g.log
    assert "0 late" in g.report and "error" not in g.log


@pytest.mark.parametrize("flags, expect", [
    ({"noDispose": True}, "Removing tiles: off"),
    ({"noAsync": True}, ":loadKN5Async"),
    ({"badFolders": 2}, "Missing"),
    ({"badFolders": 99}, "FAIL: no tile file could be loaded"),
    ({"broken": "_gnd"}, "tile loads failed"),
])  # fmt: skip
def test_missing_or_failing_calls_never_break_the_track(lupa, track, flags, expect):
    g = Game(lupa, track.b, **flags).start()
    g.H.drive(0, -1200, 40)
    g.H.drive(-1200, 0, 40)
    assert expect in g.report, g.report
    assert "script error" not in g.log


def test_texture_method_can_be_changed(lupa, track):
    g = Game(lupa, track.b).start()
    g.H.drive(0, -100, 25)
    g.H.stored["acmg.stream.command"] = "1-1 textures"
    g.H.drive(-100, -300, 25)
    calls = list(g.H.calls.values())
    assert "find material:dm_buildings" in calls
    assert any(c.startswith("txDiffuse=") and c.endswith("tex/dm_buildings.dds") for c in calls)
    assert all(n.main is None for n in g.H.live)
    assert "Textures: files" in g.report


APP = r"""
F = { written = {}, script = '', paths = {} }
io = { open = function (name, mode)
  F.paths[name] = true
  if mode == 'r' then return { read = function () return F.script end, close = function () end } end
  return { write = function (_, s) F.written[#F.written + 1] = s end, close = function () end }
end }
os.date = function () return 'now' end
"""


def _app(lupa, track_dir):
    g = Game(lupa, track_dir)
    g.lua.execute(APP)
    g.lua.globals().F.script = g.text
    g.lua.execute((lua_dir() / "app" / "acmg_stream_test.lua").read_text(encoding="utf-8"))
    g.lua.execute("appUpdate = script.update; script.update = function () end")
    return g


def _run_app(g, seconds):
    g.lua.execute(f"for i = 1, {int(seconds * 60)} do H.step(0.016); appUpdate(0.016) end")
    return "".join(g.lua.globals().F.written.values())


def test_app_writes_the_log(lupa, track):
    g = _app(lupa, track.b).start()  # the track script takes over script.update
    text = _run_app(g, 30)
    assert "loaded t_" in text and "--- report" in text and "backup" not in text
    assert text.count("ACMG tile streaming") == 1  # every line once
    paths = list(g.lua.globals().F.paths)
    assert "C:/ac/apps/lua/acmg_stream_test/acmg_stream_log.txt" in paths


def test_app_runs_the_tiles_if_the_track_script_never_starts(lupa, track):
    text = _run_app(_app(lupa, track.b), 45)
    assert "the app runs the tiles (backup)" in text
    assert "host app" in text and "loaded t_" in text
