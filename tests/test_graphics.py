"""CSP graphics (driftmaps.graphics): the config reader and checker, signal timing, textures,
and a whole offline build with graphics on, whose config must name only things in its KN5.

The game itself can't run here: these tests check the files, not how they look in game.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest
from test_build_scenery import forks_route as forks_route  # noqa: PLC0414 - a fixture
from test_build_scenery import scenery_options
from test_signals import _plan

from driftmaps.ac.furniture_textures import sign_tile, swatch_uv
from driftmaps.ac.kn5 import read_kn5, validate
from driftmaps.ac.model import Dummy, Kn5, Mesh, Texture
from driftmaps.ac.scene import ks_per_pixel
from driftmaps.ac.textures import decode_dds_level
from driftmaps.build import build_track
from driftmaps.geometry.primitives import MeshData, compute_tangents, merge, to_kn5_mesh
from driftmaps.graphics import cycle, extract, ini, maps
from driftmaps.graphics.csp import (
    CONFIG,
    FOLDER,
    House,
    TrackFacts,
    _left_heads,
    apply_graphics,
    grass_kinds,
)
from driftmaps.graphics.options import GraphicsOptions

# --------------------------------------------------------------------------------------------
# Config reader and checker
# --------------------------------------------------------------------------------------------


def test_parser_reads_like_csp():
    text = """
; a comment
[LIGHT_SERIES_...]
DESCRIPTION = 'a; b, c'  ; comment after a quoted ; and ,
POSITION_0 = 1, 2, 3
[LIGHT_SERIES_...]
PROP_... = a, 1
PROP_... = b, 2
"""
    a, b = ini.parse(text)
    assert (a.name, b.name) == ("LIGHT_SERIES_0", "LIGHT_SERIES_1")
    assert a.list("DESCRIPTION") == ["a; b, c"]
    assert a.floats("POSITION_0") == [1, 2, 3]
    assert b.values == {"PROP_0": "a, 1", "PROP_1": "b, 2"}


@pytest.mark.parametrize("bad", ["[A\nX = 1", "X = 1", "[A]\nX 1", "[A]\nX = 'a", "[A]\n[A]",
                                 "[A]\nX = 1\nX = 2"])  # fmt: skip
def test_parser_refuses_broken_lines(bad):
    with pytest.raises(ini.ConfigError):
        ini.parse(bad)


NAMES = ini.Names(frozenset({"road", "dm_aerA001"}), frozenset({"1GRASS_t0"}), frozenset({"a.dds"}))


@pytest.mark.parametrize(
    ("text", "complaint"),
    [
        ("[GRASS_FXX]\nGRASS_MESHES = 1GRASS_?", "unknown section"),
        ("[GRASS_FX]\nGRASS_MESHS = 1GRASS_?", "unknown key"),
        ("[GRASS_FX]\nGRASS_MESHES = 1GRAS_?", "nothing in the track"),
        ("[RAIN_FX]\nPUDDLES_MATERIALS = road, rode", "'rode'"),
        ("[SHADER_REPLACEMENT_...]\nMATERIALS = road\nSHADER = ksPerPixelMN", "unknown shader"),
        ("[SHADER_REPLACEMENT_...]\nMATERIALS = road\nPROP_0 = ksSpec, 1", "unknown property"),
        ("[SHADER_REPLACEMENT_...]\nMATERIALS = road\nRESOURCE_0 = txNormal\n"
         "RESOURCE_FILE_0 = b.dds", "no file 'b.dds'"),
        ("[SHADER_REPLACEMENT_...]\nMATERIALS = road\nRESOURCE_0 = txNormal", "no texture given"),
        ("[CONDITION_...]\nNAME = A\nINPUT = 'TIMES * 2'", "unknown input 'TIMES'"),
        ("[CONDITION_...]\nNAME = A\nINPUT = B\n[CONDITION_...]\nNAME = B\nINPUT = ONE",
         "unknown input 'B'"),
        ("[CONDITION_...]\nNAME = A\nINPUT = ONE\nLUT = (|1=0|0=1|)", "must rise"),
        ("[LIGHT_SERIES_...]\nPOSITION_0 = 1, 2\nCOLOR = 1, 1, 1, 9", "bad numbers"),
        ("[LIGHT_SERIES_...]\nPOSITION_1 = 1, 2, 3", "count up from 0"),
    ],
)  # fmt: skip
def test_checker_catches_typos(text, complaint):
    assert complaint in "; ".join(ini.check(text, NAMES))


def test_checker_accepts_wildcards_and_files():
    text = ("[RAIN_FX]\nROUGH_MATERIALS = dm_aer?\n[SHADER_REPLACEMENT_...]\nMATERIALS = road\n"
            "SHADER = ksPerPixelNM\nRESOURCE_0 = txNormal\nRESOURCE_FILE_0 = a.dds")  # fmt: skip
    assert ini.check(text, NAMES) == []


def test_lookup_tables_and_expressions():
    pts = ini.parse_lut("(|0=0|10=1|20=0|)")
    assert [ini.lut(pts, x) for x in (-1, 5, 10, 15, 99)] == [0, 0.5, 1, 0.5, 0]
    assert ini.evaluate("TIME - 90 * floor(TIME / 90)", {"TIME": 200}) == 20


# --------------------------------------------------------------------------------------------
# Signal timing
# --------------------------------------------------------------------------------------------

PLANS = [cycle.plan_for(lefts, k) for n in range(1, 5)
         for lefts in itertools.product((False, True), repeat=n) for k in (0, 1)]  # fmt: skip


@pytest.mark.parametrize("plan", PLANS, ids=lambda p: p.key)
def test_cycle_never_gives_two_movements_way_together(plan):
    clock = cycle.clock_expression(plan)
    greens = dict.fromkeys(plan.movements(), 0)
    assert cycle.DAY_S % plan.cycle_s == 0  # no jump at midnight
    for t in np.arange(43200.05, 43200 + plan.cycle_s, 0.25):
        second = ini.evaluate(clock, {"TIME_SMOOTH": float(t)})
        shown = {
            m: [c for c in cycle.COLOURS if ini.lut(plan.table(m, c), second) > 0.5]
            for m in plan.movements()
        }
        assert all(len(c) == 1 for c in shown.values()), (t, shown)
        assert sum(c != ["red"] for c in shown.values()) <= 1, (t, shown)
        for m, c in shown.items():
            greens[m] += c == ["green"]
    assert min(greens.values()) * 0.25 >= 8  # everyone gets a turn


# --------------------------------------------------------------------------------------------
# Textures
# --------------------------------------------------------------------------------------------


def test_normal_map_points_the_right_way():
    ramp = np.tile(np.minimum(np.arange(64), 64 - np.arange(64)) * 0.01, (64, 1))
    n = maps.normal_map(ramp, 0.01).astype(float) / 127.5 - 1
    assert n[32, 10, 0] < -0.6 and n[32, 50, 0] > 0.6  # leans away from the rising side
    n = maps.normal_map(ramp.T, 0.01).astype(float) / 127.5 - 1
    assert (n[10, 32, 1] < -0.6) == maps.GREEN_DOWN
    np.testing.assert_allclose(np.linalg.norm(n, axis=2), 1, atol=0.02)


def test_ground_normals_fit_the_painted_textures():
    for name in maps._GROUND:
        if "asphalt" in name:
            continue  # 2048 px; the same function
        n = np.asarray(maps.ground_normal(name), float) / 127.5 - 1
        assert n[..., 2].min() > 0.5, name  # no cliffs
        assert 0.005 < np.abs(n[..., :2]).mean() < 0.35, name  # and some relief
    walk = np.asarray(maps.ground_normal("gfx_walk_nm.dds"), float)[..., 1].mean(axis=1) - 127.5
    assert np.abs(walk[:4]).max() > 4 * np.abs(walk[60:200]).mean()  # the joint is a groove


def test_every_building_style_with_glass_has_windows():
    bands = {s.band for s in maps.STYLES if s.name in maps.LIT_STYLES}
    assert set(maps.window_rects()) == bands
    night = np.asarray(maps.building_night(), float).max(axis=2)
    h = maps.ATLAS_PX // 16
    for s in maps.STYLES:  # light only where there is glass or a shop sign
        part = night[s.band * h : (s.band + 1) * h]
        assert (part.max() > 100) == (s.name in maps.LIT_STYLES), s.name


def test_texture_files_are_dds_with_mips():
    data = maps.texture_file("gfx_concrete_nm.dds", False)
    assert data[:4] == b"DDS "
    assert decode_dds_level(data, 0).size == (512, 512)


# --------------------------------------------------------------------------------------------
# A small made-up junction
# --------------------------------------------------------------------------------------------


def _quad(c, normal, w, h, uv) -> MeshData:
    n = np.asarray(normal, float)
    up = np.array([0.0, 1, 0]) if abs(n[1]) < 0.9 else np.array([0.0, 0, 1])
    r = np.cross(up, n)
    p = np.array([c - r * w / 2 - up * h / 2, c + r * w / 2 - up * h / 2,
                  c + r * w / 2 + up * h / 2, c - r * w / 2 + up * h / 2])  # fmt: skip
    if len(uv) == 2:
        uv = (*uv, *uv)
    u0, v0, u1, v1 = uv
    return MeshData(p, np.tile(n, (4, 1)), np.array([[u0, v1], [u1, v1], [u1, v0], [u0, v0]]),
                    np.zeros((4, 3)), np.array([0, 1, 2, 0, 2, 3]))  # fmt: skip


def _head(xz, facing, lit) -> tuple[list, list]:
    """Lens quads of one head: (bright, dark)."""
    bright, dark = [], []
    for k, name in enumerate(lit):
        c = np.array([xz[0], 5.8 - 0.35 * k, xz[1]], float)
        uv = sign_tile(name).uv if name == "lens_arrow_left" else swatch_uv(name)
        (dark if name == "lens_off" else bright).append(_quad(c, facing, 0.28, 0.28, uv))
    return bright, dark


GO, STOP = ("lens_off", "lens_off", "lens_green"), ("lens_red", "lens_off", "lens_off")
ARROW = ("lens_off", "lens_off", "lens_arrow_left")


def junction_kn5() -> Kn5:
    """A crossroads: the route (north-south) with a left arrow, a side street, one lamp."""
    heads = [((3, -12), (0, 0, 1), GO), ((0, -12), (0, 0, 1), ARROW), ((-3, 12), (0, 0, -1), GO),
             ((12, 3), (-1, 0, 0), STOP), ((-12, -3), (1, 0, 0), STOP)]  # fmt: skip
    bright, dark = [], []
    for xz, facing, lit in heads:
        b, d = _head(xz, facing, lit)
        bright += b
        dark += d
    bright.append(_quad(np.array([6.0, 9, 20]), (0, -1, 0), 0.6, 0.24, swatch_uv("lamp_lens")))
    grass = _quad(np.array([0.0, 0, 0]), (0, 1, 0), 40, 40, (0, 0, 5, 5))
    meshes = [
        to_kn5_mesh(compute_tangents(merge(bright)), "signs_0", 0),
        to_kn5_mesh(compute_tangents(merge(dark)), "furn_0", 1),
        to_kn5_mesh(compute_tangents(grass), "1GRASS_tA000", 2),
    ]
    mats = [ks_per_pixel("dm_signs", "dm_furniture.dds"),
            ks_per_pixel("dm_furniture", "dm_furniture.dds"),
            ks_per_pixel("grass", "grass.png")]  # fmt: skip
    textures = [Texture("dm_furniture.dds", b"x"), Texture("grass.png", b"x")]
    return Kn5(root=Dummy("t", children=meshes), textures=textures, materials=mats, version=5,
               extra=0)  # fmt: skip


FACTS = TrackFacts(np.array([[0.0, 0, -50], [0, 0, 50]]), [(np.array([0.0, 0]), 15.0)])


def test_heads_are_found_and_sorted_by_street():
    heads = extract.signal_heads(junction_kn5())
    assert len(heads) == 5 and sum(h.left for h in heads) == 1
    (j,) = extract.group_heads(heads, FACTS.junctions)
    assert [len(s) for s in j.streets] == [3, 2]  # the green street first
    assert all(h.go for h in j.streets[0]) and not any(h.go for h in j.streets[1])
    (alone,) = extract.group_heads(heads)  # no known junctions: by distance
    assert [len(s) for s in alone.streets] == [3, 2]


def test_left_arrow_heads_come_from_the_plan():
    """A left-turn head drawn red looks like any other: the plan says where they hang."""
    furniture, _ = _plan()
    spots = _left_heads(furniture)
    arrows = [p for p in furniture.signals.poles if any(k == "left" for _, k in p.heads)]
    assert arrows and len(spots) == sum(k == "left" for p in arrows for _, k in p.heads)
    for p in arrows:  # over the approach, at the head's offset from the junction's axis line
        r = np.array([-p.axis[1], p.axis[0]]) / np.hypot(*p.axis)
        offs = [off for off, k in p.heads if k == "left"]
        assert any(abs((s - p.origin) @ r - off) < 0.01 for s in spots for off in offs)


def _showing(kn5: Kn5, config: str, t: float) -> dict[tuple, set[str]]:
    """Lens colours lit at time t, by the lens's approach: read from the finished files."""
    sections = ini.parse(config)
    on = ini.conditions(sections, {"TIME_SMOOTH": t, "TIME": t, "SUN": 30.0})
    lit = {s.get("MATERIALS"): on[s.get("CONDITION")] for s in sections
           if s.kind == "MATERIAL_ADJUSTMENT"}  # fmt: skip
    out: dict[tuple, set[str]] = {}
    for m in kn5.iter_nodes():
        name = kn5.materials[m.material_id].name if isinstance(m, Mesh) else ""
        if not name.startswith("dm_gfx_sig_"):
            continue
        for quad in np.split(m.normals, len(m.normals) // 4):
            axis = "ns" if abs(quad[0, 2]) > 0.5 else "ew"
            movement = (axis, name.split("_")[-2][-1])  # T or L
            out.setdefault(movement, set())
            if lit[name] > 0.5:
                out[movement].add(name.split("_")[-1])
    return out


def test_written_signals_never_conflict():
    kn5 = junction_kn5()
    g = apply_graphics(kn5, GraphicsOptions("normal"), FACTS)
    seen = set()
    for t in np.arange(30000.1, 30090, 0.5):
        show = _showing(kn5, g.config, float(t))
        assert set(show) == {("ns", "T"), ("ns", "L"), ("ew", "T")}
        assert all(len(c) == 1 for c in show.values()), (t, show)
        moving = [m for m, c in show.items() if c != {"red"}]
        assert len(moving) <= 1, (t, show)
        seen |= {(m, *c) for m, c in show.items()}
    assert len(seen) == 9  # every movement went through red, amber and green
    assert g.stats["signals"]["heads"] == 5


def test_street_light_position_and_dusk():
    kn5 = junction_kn5()
    g = apply_graphics(kn5, GraphicsOptions("normal"), FACTS)
    sections = ini.parse(g.config)
    (light,) = [s for s in sections if s.kind == "LIGHT_SERIES"]
    np.testing.assert_allclose(light.floats("POSITION_0"), [6, 8.9, 20], atol=0.01)
    assert light.get("SHADOWS") == "0" and light.get("CONDITION") == "DM_DUSK"
    noon, night = (ini.conditions(sections, {"SUN": s})["DM_DUSK"] for s in (30.0, 95.0))
    assert (noon, night) == (0, 1)


def test_a_failure_leaves_the_kn5_alone(monkeypatch):
    kn5 = junction_kn5()
    before = (len(kn5.materials), len(kn5.textures), len(kn5.root.children))
    monkeypatch.setitem(ini.SCHEMA, "RAIN_FX", ("x", ()))
    with pytest.raises(ValueError, match="unknown key"):
        apply_graphics(kn5, GraphicsOptions("normal"), FACTS)
    assert (len(kn5.materials), len(kn5.textures), len(kn5.root.children)) == before


def test_grass_is_mown_in_town_and_wild_in_the_country():
    kn5 = junction_kn5()
    ring = np.array([[0.0, 0], [8, 0], [8, 8], [0, 8]])
    houses = [House(ring + (dx, 0)) for dx in (-15, 0, 10)]
    assert grass_kinds(kn5, houses)["lawn"] == ["1GRASS_tA000"]
    assert grass_kinds(kn5, houses[:1])["ditch"] == ["1GRASS_tA000"]
    assert grass_kinds(kn5, [House(ring * 5)])["lawn"] == ["1GRASS_tA000"]  # one big building


def test_options_reject_unknown_levels():
    with pytest.raises(ValueError, match="graphics"):
        GraphicsOptions("ultra")


# --------------------------------------------------------------------------------------------
# A whole build
# --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pair(tmp_path_factory, forks_route):
    """The same offline track without and with graphics (high: every section)."""
    out = {}
    for level in ("off", "high"):
        root = tmp_path_factory.mktemp(level)
        options = scenery_options(forks_route, root, debug_png=False, graphics=level,
                                  models="detailed")  # fmt: skip
        out[level] = build_track(forks_route, root / "out", options)
    return out


def _kn5(result) -> Kn5:
    return read_kn5(result.track_dir / f"{result.track_id}.kn5")


def test_off_ships_nothing_new(pair):
    off = pair["off"]
    assert not (off.track_dir / FOLDER).exists() and "graphics" not in off.stats
    kn5 = _kn5(off)
    assert not [m for m in kn5.materials if "gfx" in m.name]


def test_on_only_adds(pair):
    """The meshes, materials and textures of the plain track are untouched."""
    a, b = _kn5(pair["off"]), _kn5(pair["high"])
    assert validate(b) == []
    assert [m.name for m in b.materials[: len(a.materials)]] == [m.name for m in a.materials]
    assert [(t.name, t.data) for t in b.textures[: len(a.textures)]] == [
        (t.name, t.data) for t in a.textures]  # fmt: skip
    extra = b.root.children[len(a.root.children) :]
    assert all(m.name.startswith("gfx_") and not m.cast_shadows for m in extra)
    for x, y in zip(a.root.children, b.root.children, strict=False):
        assert x.name == y.name
        if isinstance(x, Mesh):
            assert np.array_equal(x.positions, y.positions) and np.array_equal(x.uvs, y.uvs)


def test_config_names_only_what_the_built_track_has(pair):
    folder = pair["high"].track_dir / FOLDER
    text = (folder / CONFIG).read_text(encoding="utf-8")
    kn5 = _kn5(pair["high"])
    meshes = [m for m in kn5.iter_nodes() if isinstance(m, Mesh)]
    names = ini.Names(
        frozenset(kn5.materials[m.material_id].name for m in meshes),
        frozenset(m.name for m in meshes),
        frozenset(p.name for p in folder.iterdir()),
    )
    assert ini.check(text, names) == []
    kinds = {s.kind for s in ini.parse(text)}
    assert {"GRASS_FX", "RAIN_FX", "TRACK_OCCLUDER_BOX", "SHADER_REPLACEMENT"} <= kinds
    # and the check does look: one name less must show up
    fewer = dataclasses.replace(names, materials=names.materials - {"road"})
    assert ini.check(text, fewer)
    used = {s.get(k) for s in ini.parse(text) for k in s.values if k.startswith("RESOURCE_FILE")}
    assert used == names.files - {CONFIG}  # no stray files


def test_every_ground_material_is_covered(pair):
    """What a wheel can touch: bumps, rain, and no 3D grass through it. Colours stay as built."""
    text = (pair["high"].track_dir / FOLDER / CONFIG).read_text(encoding="utf-8")
    kn5 = _kn5(pair["high"])
    used = {kn5.materials[m.material_id].name for m in kn5.iter_nodes() if isinstance(m, Mesh)
            and m.is_renderable and m.name.startswith(("1ROAD", "1KERB", "1GRAVEL"))}  # fmt: skip
    assert {"road", "shoulder"} <= used
    sections = ini.parse(text)
    (rain,) = [s for s in sections if s.kind == "RAIN_FX"]
    (grass,) = [s for s in sections if s.kind == "GRASS_FX"]
    replaced = [s for s in sections if s.kind == "SHADER_REPLACEMENT"]
    wet = {m for k in ("SOAKING_MATERIALS", "ROUGH_MATERIALS") for m in rain.list(k)}
    assert used <= wet
    assert used <= set(grass.list("OCCLUDING_MATERIALS"))
    assert used <= {m for s in replaced for m in s.list("MATERIALS")}
    for s in replaced:
        if used & set(s.list("MATERIALS")):
            assert "txDiffuse" not in s.values.values()


def test_detailed_lamps_light_the_road_and_detailed_windows_glow():
    from driftmaps.geometry.detail import street as T
    from driftmaps.geometry.detail.kit import PARTS, Kit

    kit = Kit()
    T.lantern_light(kit, (0.0, 0.0, 0.0), np.array([1.0, 0.0]), 6.0, 1.2)
    T.led_light(kit, (60.0, 0.0, 0.0), np.array([0.0, 1.0]), False, 10.5, 3.4, True)
    lamps = kit.mesh(PARTS)
    uv = maps.window_tiles()["win:white:slider:0"]
    panes = [_quad(np.array([x, 1.5, 30.0]), (0, 0, 1), 1.6, 1.2, uv) for x in range(2, 40, 2)]
    kn5 = junction_kn5()
    kn5.materials.append(ks_per_pixel("dm_parts", "dm_parts.dds"))
    kn5.textures.append(Texture("dm_parts.dds", b"x"))
    kn5.root.children += [
        to_kn5_mesh(compute_tangents(lamps), "models_poles_0", 3),
        to_kn5_mesh(compute_tangents(merge(panes)), "models_near_0", 3, lod_out=60.0),
        to_kn5_mesh(compute_tangents(merge(panes)), "models_far_0", 3, lod_in=60.0, lod_out=400.0),
    ]
    houses = [House(np.array([(x, 20.0), (x + 8, 20), (x + 8, 30), (x, 30)]))
              for x in range(0, 40, 8)]  # fmt: skip
    g = apply_graphics(kn5, GraphicsOptions("normal"), dataclasses.replace(FACTS, houses=houses))
    assert g.stats["lights"]["lights"] == 1 + 1 + 2  # drawn, lantern, both arms
    spots = [s.floats(k) for s in ini.parse(g.config) if s.kind == "LIGHT_SERIES"
             for k in s.values if k.startswith("POSITION_")]  # fmt: skip
    assert any(np.allclose(p, (1.2, 5.3, 0), atol=0.25) for p in spots)
    assert sum(abs(p[0] - 60) < 0.2 and abs(abs(p[2]) - 3.4) < 0.4 for p in spots) == 2
    lit = [m for m in kn5.iter_nodes() if isinstance(m, Mesh) and "dwin" in m.name]
    near = sum(m.vertex_count for m in lit if m.lod_out == 60.0)
    assert near > 0 and near == sum(m.vertex_count for m in lit if m.lod_in == 60.0)


def test_bridge_shelters_the_road_below_from_rain(pair):
    text = (pair["high"].track_dir / FOLDER / CONFIG).read_text(encoding="utf-8")
    centre = pair["high"].geometry.model.centre
    boxes = [s for s in ini.parse(text) if s.kind == "TRACK_OCCLUDER_BOX"]
    assert boxes
    for s in boxes:
        p = np.array([s.floats(f"POINT_{k}") for k in range(4)])
        d = np.linalg.norm(centre - p.mean(axis=0), axis=1).min()
        assert d < 3.0  # on the deck
        assert 5 < np.linalg.norm(p[0] - p[3]) < 14  # as wide as the road


def test_failed_graphics_do_not_stop_a_build(forks_route, tmp_path, monkeypatch):
    from driftmaps.graphics import csp

    monkeypatch.setattr(csp, "check", lambda *a: ["made-up mistake"])
    options = scenery_options(forks_route, tmp_path, debug_png=False, graphics="normal",
                              trees=False)  # fmt: skip
    result = build_track(forks_route, tmp_path / "out", options)
    assert not (result.track_dir / FOLDER).exists()
    assert any("made-up mistake" in a for a in result.alerts)
    assert not [m for m in _kn5(result).materials if "gfx" in m.name]
