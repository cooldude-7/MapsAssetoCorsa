"""The in-game GPS app (csp/apps/acmg-gps), outside the game.

- The parts without CSP calls (reading the file, search, routing, turn wording, the line) on
  made-up networks and a town of a few thousand roads, in LuaJIT through `lupa`.
- The whole app against a stand-in for CSP (tests/fixtures/gps_stub.lua): loading, searching,
  driving to the end, a wrong turn, driving the wrong way, a teleport, no road map, a damaged
  one, and CSP functions that are missing or fail.

None of this shows that CSP draws it: that needs the game (docs/GPS.md).
"""

from __future__ import annotations

import json
import random
import re

import pytest

pytest.importorskip("lupa")

import gps_town  # noqa: E402
from gps_lua import APP, Game, runtime  # noqa: E402

LIB = """
json, graph, search = require('src/json'), require('src/graph'), require('src/search')
route, guide, nav = require('src/route'), require('src/guide'), require('src/nav')
ribbon, layout = require('src/ribbon'), require('src/layout')
function load(text)
  local g, err = graph.build(json.parse(text))
  return g, err
end
function way(g, ea, sa, hx, hz, eb, sb)
  local got = route.new(g):run({ edge = ea, s = sa, hx = hx, hz = hz }, { edge = eb, s = sb })
  if got == 'none' then return nil end
  return guide.build(g, got, { label = 'there' }), got.time
end
function turns(r)
  local out = {}
  for i, t in ipairs(r.turns) do
    local what, name = guide.words(t)
    out[i] = what .. (name ~= '' and ' / ' .. name or '')
  end
  return table.concat(out, '; ')
end
"""


@pytest.fixture
def lua():
    rt = runtime()
    rt.execute(LIB)
    return rt.globals()


@pytest.fixture(scope="module")
def town():
    return gps_town.grid(40, 45)


def names(result) -> list[str]:
    return [r.label for r in result.values()]


# ------------------------------------------------------------------------------------------
# Reading the file
# ------------------------------------------------------------------------------------------


def test_json_reader(lua):
    data = {"a": [1, -2.5, 1e3, True, False], "b": 'q"\\\n\u00e9\u4e2d\U0001f600', "c": {}, "d": []}
    for text in (json.dumps(data), json.dumps(data, ensure_ascii=False, indent=2)):
        got = lua.json.parse(text)
        assert list(got.a.values()) == [1, -2.5, 1000, True, False]
        assert got.b == data["b"]
    for bad in ("", "{", "[1,", '{"a" 1}', "[1 2]", '"abc', "nope", "[1]x", '{"a":1,}'):
        with pytest.raises(Exception, match="bad JSON"):
            lua.json.parse(bad)


@pytest.mark.parametrize(
    "bad", ["[]", "3", '{"version":2,"nodes":[],"edges":[]}', '{"version":1}',
            '{"version":1,"nodes":[],"edges":[]}', '{"version":1,"nodes":[[0,0]],"edges":[]}']
)  # fmt: skip
def test_unusable_files_say_why(lua, bad):
    g, err = lua.load(bad)
    assert g is None and err


def test_bad_edges_are_left_out(lua):
    data = gps_town.small([(0, 1, "Good Road", False)], [(0, 0), (100, 0)])
    data["edges"] += [{"a": 0, "b": 9}, {"a": 0, "b": 0, "pts": []}, 7, {"a": 1, "b": 0, "name": 5}]
    g = lua.load(json.dumps(data))[0]
    assert g.skipped == 3 and len(g.edges) == 2


# ------------------------------------------------------------------------------------------
# Search
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "best"),
    [
        ("maple street", "Maple Street"),
        ("MAPLE ST", "Maple Street"),
        ("mapel", "Maple Street"),
        ("cedar rd.", "Cedar Road"),
        ("sicamore cresent", "Sycamore Crescent"),
        ("old birch", "Old Birch Avenue"),
        ("3rd", "Third Line"),
        ("third & maple", "Third Line & Maple Street"),
        ("maple and third", "Third Line & Maple Street"),
        ("arena", "Test Arena"),
        ("st examples school", "St. Example's School"),
    ],
)
def test_search_forgives(lua, town, typed, best):
    index = lua.search.index(lua.load(json.dumps(town))[0])
    assert names(index.find(index, typed, 0, 0, 10))[0] == best


def test_search_finds_nothing_for_nonsense(lua, town):
    index = lua.search.index(lua.load(json.dumps(town))[0])
    for typed in ("", "   ", "&", "zzzzqq", "maple qqqq"):
        assert names(index.find(index, typed, 0, 0, 10)) == []


def test_typing_mistakes_are_counted(lua):
    d = lua.search.distance
    words = ("dundas", "dundsa", "dumdas", "duntas", "xy")
    assert [d("dundas", w, 2) for w in words] == [0, 1, 1, 1, 3]


def test_a_divided_road_has_one_corner(lua):
    nodes = [(0, 0), (0, 20), (200, 0), (200, 20), (0, -100), (0, 120)]
    edges = [
        (0, 2, "Wide Road", True), (3, 1, "Wide Road", True), (0, 1, "Cross Street", False),
        (4, 0, "Cross Street", False), (1, 5, "Cross Street", False),
    ]  # fmt: skip
    index = lua.search.index(lua.load(json.dumps(gps_town.small(edges, nodes)))[0])
    assert [c.label for c in index.corners.values()] == ["Wide Road & Cross Street"]


# ------------------------------------------------------------------------------------------
# Routing
# ------------------------------------------------------------------------------------------


def test_one_way_streets_are_respected(lua):
    # a square block; the short side 0 -> 1 may only be driven from 1 to 0
    nodes = [(0, 0), (100, 0), (100, 100), (0, 100)]
    edges = [(1, 0, "One Way", True), (1, 2, "B", False), (2, 3, "C", False), (3, 0, "D", False)]
    g = lua.load(json.dumps(gps_town.small(edges, nodes)))[0]
    r, _ = lua.way(g, 4, 90, 0, -1, 2, 10)  # on D near node 0, to B near node 1
    assert [leg.edge for leg in r.legs.values()] == [4, 4, 3, 2]
    assert r.length == pytest.approx(300, abs=1)
    r, _ = lua.way(g, 2, 10, 0, -1, 4, 90)  # the other way round it is the short cut
    assert r.length == pytest.approx(120, abs=1)


def test_no_way_there(lua):
    edges = [(0, 1, "Here", False), (2, 3, "Island", False)]
    g = lua.load(json.dumps(gps_town.small(edges, [(0, 0), (100, 0), (0, 500), (100, 500)])))[0]
    assert lua.way(g, 1, 10, 1, 0, 2, 50) is None


def test_routes_are_the_quickest(lua, town):
    """The search with its distance estimate against the same search without one."""
    g = lua.load(json.dumps(town))[0]
    rng = random.Random(4)
    n = len(town["edges"])
    vmax = g.vmax
    checked = 0
    for _ in range(40):
        args = (rng.randint(1, n), 5, 1, 0, rng.randint(1, n), 20)
        g.vmax = vmax
        fast = lua.way(g, *args)
        g.vmax = 1e12
        full = lua.way(g, *args)
        assert (fast is None) == (full is None)
        if fast is not None:
            checked += 1
            assert fast[1] == pytest.approx(full[1], abs=1e-6)
            # the line is in one piece and never goes against a one-way street
            for leg in fast[0].legs.values():
                assert not (leg.oneway and leg.arc % 2 == 0)
    assert checked > 30


def test_a_big_town_does_not_hold_up_the_game(lua, town):
    """Generous limits (a busy build machine): the usual numbers are ten times smaller."""
    lua.town = json.dumps(town)
    load_ms, frame_ms, route_ms, key_ms = runtime_eval(
        lua,
        """
        local c = os.clock()
        local g = load(town)
        local index = search.index(g)
        local loading = os.clock() - c
        local r = route.new(g)
        local worst, longest = 0, 0
        for i = 1, 40 do
          local t0 = os.clock()
          r:start({ edge = 1 + i, s = 5, hx = 0, hz = 1 }, { edge = #g.edges - i, s = 5 })
          repeat
            local t = os.clock()
            local got = r:step(500, os.clock, 1.5)
            if i > 5 then worst = math.max(worst, os.clock() - t) end
          until got ~= 'busy'
          longest = math.max(longest, os.clock() - t0)
        end
        c = os.clock()
        for _, q in ipairs({ 't', 'th', 'thi', 'third & mapel', 'sicamore' }) do
          index:find(q, 0, 0, 30)
        end
        return loading * 1000, worst * 1000, longest * 1000, (os.clock() - c) * 200
        """,
    )
    assert load_ms < 3000 and frame_ms < 60 and route_ms < 600 and key_ms < 60


def runtime_eval(g, code: str):
    return g.loadstring(code)()


# ------------------------------------------------------------------------------------------
# Turns
# ------------------------------------------------------------------------------------------


def test_turn_wording(lua):
    nodes = [(0, 100), (0, 0), (0, -200), (100, 0), (100, -100), (-60, -260)]
    edges = [
        (0, 1, "Main Street", False), (1, 2, "Upper Main Street", False),
        (1, 3, "Side Road", False), (3, 4, "Hill Court", False),
        (2, 5, "", False), (2, 4, "Link Road", False),
    ]  # fmt: skip
    g = lua.load(json.dumps(gps_town.small(edges, nodes)))[0]
    r, _ = lua.way(g, 1, 10, 0, -1, 3, 50)
    assert lua.turns(r) == "Turn right / Side Road; Arrive / Side Road"
    r, _ = lua.way(g, 3, 50, -1, 0, 1, 10)
    assert lua.turns(r) == "Turn left / Main Street; Arrive / Main Street"
    r, _ = lua.way(g, 1, 10, 0, -1, 2, 150)
    assert lua.turns(r) == "Continue / Upper Main Street; Arrive / Upper Main Street"
    # Side Road and Hill Court meet where there is no choice: a bend, not a turn
    r, _ = lua.way(g, 3, 50, 1, 0, 4, 50)
    assert lua.turns(r) == "Arrive / Hill Court"


def test_roundabout_wording(lua):
    import math

    ring = [
        (20 * math.cos(math.radians(a)), -20 * math.sin(math.radians(a))) for a in range(0, 360, 90)
    ]
    outer = [(150, 0), (0, -150), (-150, 0), (0, 150)]  # east, north, west, south
    names_ = ["East Road", "North Road", "West Road", "South Road"]

    def arc(k):
        return [
            (20 * math.cos(math.radians(90 * k + d)), -20 * math.sin(math.radians(90 * k + d)))
            for d in range(15, 90, 15)
        ]

    edges = [(k, (k + 1) % 4, "", True, arc(k)) for k in range(4)]
    edges += [(k, 4 + k, names_[k], False) for k in range(4)]
    g = lua.load(json.dumps(gps_town.small(edges, ring + outer)))[0]
    assert g.rings == 1
    south = 8
    for k, exit_ in ((0, "1st"), (1, "2nd"), (2, "3rd")):
        r, _ = lua.way(g, south, 100, 0, -1, 5 + k, 100)
        assert lua.turns(r) == f"Roundabout, {exit_} exit / {names_[k]}; Arrive / {names_[k]}"
    square = [(k, (k + 1) % 4, "Block Lane", True) for k in range(4)]
    corners = [(0, 0), (80, 0), (80, 80), (0, 80)]
    assert lua.load(json.dumps(gps_town.small(square, corners)))[0].rings == 0


def test_u_turn_across_a_divided_road(lua):
    nodes = [(0, 0), (300, 0), (150, 0), (0, -15), (300, -15), (150, -15)]
    edges = [
        (0, 2, "Wide Road", True), (2, 1, "Wide Road", True), (4, 5, "Wide Road", True),
        (5, 3, "Wide Road", True), (2, 5, "", False),
    ]  # fmt: skip
    g = lua.load(json.dumps(gps_town.small(edges, nodes)))[0]
    r, _ = lua.way(g, 1, 20, 1, 0, 4, 100)
    assert lua.turns(r) == "Make a U-turn / Wide Road; Arrive / Wide Road"


# ------------------------------------------------------------------------------------------
# The line on the road
# ------------------------------------------------------------------------------------------


OPTIONS = "return function(g) return { lane = 1.7, ground = g } end"


def test_line_keeps_to_its_lane_and_follows_the_ground(lua):
    nodes = [(0, 0), (200, 0), (200, 200)]
    g = lua.load(json.dumps(gps_town.small([(0, 1, "A", False), (1, 2, "B", False)], nodes)))[0]
    r, _ = lua.way(g, 1, 0, 1, 0, 2, 190)
    hill = runtime_eval(lua, "return function(x, y, z) return 0.01 * x + 0.5 end")
    rb = lua.ribbon.new(r, runtime_eval(lua, OPTIONS)(hill))
    first, last = rb.prepare(rb, 0, 250, 1000)
    assert (first, last) == (0, 83)
    x, y, z = rb.x[20], rb.y[20], rb.z[20]
    assert (x, z) == (pytest.approx(60), pytest.approx(1.7))  # east-bound: right is south (+z)
    assert y == pytest.approx(1.1)
    # after the right turn the line is on the west side, and the corner is a curve
    assert rb.x[83] == pytest.approx(198.3)
    steps = [
        ((rb.x[i + 1] - rb.x[i]) ** 2 + (rb.z[i + 1] - rb.z[i]) ** 2) ** 0.5
        for i in range(first, last)
    ]
    assert max(steps) < 3.4 and min(steps) > 1.2
    # rays are only used on new samples, and samples behind the car are dropped
    rb.prepare(rb, 150, 100, 0)
    assert rb.x[0] is None and rb.x[50] is not None


def test_line_fades_and_changes_colour_before_a_turn(lua):
    nodes = [(0, 0), (400, 0), (400, 200), (600, 0)]
    edges = [(0, 1, "A", False), (1, 2, "B", False), (1, 3, "A", False)]
    g = lua.load(json.dumps(gps_town.small(edges, nodes)))[0]
    r, _ = lua.way(g, 1, 0, 1, 0, 2, 100)
    warn = lua.ribbon.warning
    assert warn(r, 100) == 0 and 0 < warn(r, 320) < 1 and warn(r, 380) == 1 and warn(r, 405) == 0
    rb = lua.ribbon.new(r, runtime_eval(lua, "return {}"))
    first, last = rb.prepare(rb, 300, 200, 0)
    runs = runtime_eval(lua, "return {}")
    n = rb.runs(rb, 300, first, last, 200, runs)
    got = [runs[i] for i in range(1, n + 1)]
    assert got[0]["from"] == first and got[-1].to == last
    assert all(a.to == b["from"] for a, b in zip(got[:-1], got[1:], strict=True))
    assert got[0].alpha < 0.5 and max(x.alpha for x in got) == 1 and got[-1].alpha < 0.2
    assert n < 40  # one drawing batch each


def test_line_shows_when_to_brake(lua):
    """A 90 degree turn after 400 m: fine far away, brake close to it, by the car's own speed."""
    nodes = [(0, 0), (400, 0), (400, 300)]
    g = lua.load(json.dumps(gps_town.small([(0, 1, "A", False), (1, 2, "B", False)], nodes)))[0]
    r, _ = lua.way(g, 1, 0, 1, 0, 2, 290)
    rb = lua.ribbon.new(r, runtime_eval(lua, "return {}"))
    first, last = rb.prepare(rb, 0, 600, 0)
    rb.speeds(rb, first, last, 1.0)
    kmh = [rb.allowed[i] * 3.6 for i in range(first, last + 1)]
    at = lambda s: kmh[round(s / 3)]  # noqa: E731
    assert 25 < min(kmh) < 50 and abs(kmh.index(min(kmh)) * 3 - 400) < 15  # a street corner
    assert at(300) == pytest.approx(150, abs=25) and at(200) > 180
    assert all(b - a < 25 for a, b in zip(kmh[60:130], kmh[61:131], strict=True))

    def heat(s, v):
        return rb.heat(rb, round(s / 3), v / 3.6)

    assert heat(100, 100) == 0 and heat(300, 100) == 0  # time enough
    assert heat(390, 100) == 2 and heat(390, 30) == 0  # too fast for the corner; slow enough
    where = [next(s for s in range(0, 400, 3) if heat(s, v) >= 1) for v in (60, 100, 140)]
    assert where == sorted(where, reverse=True) and where[0] - where[-1] > 40  # faster: earlier
    grippy = lua.ribbon.new(r, runtime_eval(lua, "return {}"))
    grippy.prepare(grippy, 0, 600, 0)
    grippy.speeds(grippy, first, last, 2.0)
    assert all(grippy.allowed[i] > rb.allowed[i] for i in range(first, last + 1))
    # drawn as runs of one colour, from blue-green through yellow to red
    runs = runtime_eval(lua, "return {}")
    n = rb.runs(rb, 200, 67, 150, 250, runs, 100 / 3.6, 1.0)
    heats = [runs[i].heat for i in range(1, n + 1)]
    assert heats[0] == 0 and max(heats) == 2 and n < 60
    n = rb.runs(rb, 200, 67, 150, 250, runs)
    assert not any(runs[i].heat for i in range(1, n + 1))


def test_teleport_spots(lua):
    spot = runtime_eval(lua, "return function(g, e, s, kind, x, z, lane) return "
                        "require('src/jump').spot(g, { edge = e, s = s }, "
                        "{ kind = kind, x = x, z = z }, lane) end")  # fmt: skip
    nodes = [(0, 0), (100, 0), (100, 20)]
    edges = [(0, 1, "A", False), (1, 2, "Short", False), (0, 1, "One way", True)]
    g = lua.load(json.dumps(gps_town.small(edges, nodes)))[0]
    near = lambda p: tuple(round(v, 3) for v in (p.x, p.z, p.hx, p.hz))  # noqa: E731
    # a corner at the far end: 15 m before it, facing it, in the right lane (east: south is right)
    assert near(spot(g, 1, 100, "corner", 100, 0, 1.7)) == (85, 1.7, 1, 0)
    assert near(spot(g, 1, 0, "corner", 0, 0, 1.7)) == (15, -1.7, -1, 0)
    assert near(spot(g, 1, 100, "corner", 100, 0, -1.7)) == (85, -1.7, 1, 0)  # drive on the left
    # a place beside the road: on the driver's own side of it
    assert near(spot(g, 1, 50, "place", 50, 30, 1.7)) == (50, 1.7, 1, 0)
    assert near(spot(g, 1, 50, "place", 50, -30, 1.7)) == (50, -1.7, -1, 0)
    assert near(spot(g, 2, 3, "place", 90, 3, 1.7))[1] == 10  # a short road: its middle
    assert near(spot(g, 3, 0, "corner", 0, 0, 1.7)) == (15, 0, 1, 0)  # never against a one-way


# ------------------------------------------------------------------------------------------
# The window's layout
# ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["guide", "idle", "search"])
@pytest.mark.parametrize("size", [(230, 268), (300, 400), (500, 300), (900, 1180)])
def test_layout_stays_inside_the_window(lua, mode, size):
    w, h = size
    spots = lua.layout.compute(w, h, mode, 7, 22)
    boxes = {k: b for k, b in spots.items() if hasattr(b, "values") and b.x is not None}
    for name, b in boxes.items():
        assert b.x >= 7 - 0.01 and b.y >= 22 - 0.01, name
        if b.w is not None:
            assert b.x + b.w <= 7 + w + 0.5 and b.y + b.h <= 22 + h + 0.5, name
    if mode != "search":
        assert spots.card.y + spots.card.h <= spots.map.y
        assert spots.map.y + spots.map.h <= spots.strip.y and spots.map.h > 60


# ------------------------------------------------------------------------------------------
# The whole app
# ------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def small_town():
    return gps_town.grid(12, 12, seed=7)


def heading(nav, k=0):
    p, q = nav["edges"][k]["pts"][:2]
    d = ((q[0] - p[0]) ** 2 + (q[2] - p[2]) ** 2) ** 0.5
    return p[0], p[2], (q[0] - p[0]) / d, (q[2] - p[2]) / d


def started(nav, before="") -> Game:
    game = Game(nav, before)
    game.car(*heading(nav))
    return game.ready()


def test_every_csp_name_is_checked_or_in_the_stub():
    """The stub only knows names from CSP 0.2.11's app SDK and raises on any other."""
    stub = (APP.parents[2] / "tests" / "fixtures" / "gps_stub.lua").read_text("utf-8")
    for path in [APP / "acmg-gps.lua", *(APP / "src").glob("*.lua")]:
        code = re.sub(r"--\[\[.*?\]\]", "", path.read_text("utf-8"), flags=re.S)
        code = re.sub(r"--[^\n]*", "", code)
        for table, name in re.findall(r"\b(ac|ui|render|physics)\.([A-Za-z]\w*)", code):
            assert re.search(rf"\b{name} =", stub), f"{table}.{name}"


def test_no_road_map():
    game = Game(None)
    game.frames(5)
    assert "no road map" in game.app.text and game.errors() == []
    game.stub.record = True
    game.stub.calls = game.rt.table()
    game.frame()
    texts = [c[2] for c in game.stub.calls.values() if c[1] == "text"]
    assert texts == [game.app.text]


@pytest.mark.parametrize("raw", ["", "{", "[]", '{"version":1,"nodes":[],"edges":[]}', "\0\1\2"])
def test_damaged_road_map(raw):
    game = Game(raw=raw)
    game.frames(5)
    assert "Build the track again" in game.app.text and game.errors() == []
    assert "can't use the road map" in game.log


def test_drive_there(small_town):
    game = started(small_town)
    assert "all CSP functions found" in game.log
    assert game.nav.state == "idle"
    game.go("eighth & willow")
    assert game.nav.state == "driving", game.log
    before = game.stub.verts
    game.frame()
    assert 100 < game.stub.verts - before < 1500
    seen = game.drive(20000)
    assert game.nav.state == "arrived" and seen[-1].startswith("Arrive")
    assert any("Turn" in t for t in seen)
    assert game.errors() == [] and game.nav.reroutes == 0
    game.frames(120, dt=0.1)  # the message goes away by itself
    assert game.nav.state == "idle"
    # it is offered again, also after a restart of the game
    game.stub.clicks["search"] = True
    game.frames(2)
    assert names(game.app.results) == ["Willow Drive & Eighth Line"]
    saved = game.stub.saved["docs/logs/acmg-gps.log"]
    assert "arrived at Willow Drive & Eighth Line" in saved
    kept = dict(game.stub.kv.items())
    again = started_with(small_town, kept)
    assert [r.label for r in again.app.recent.values()] == ["Willow Drive & Eighth Line"]


def started_with(nav, kv) -> Game:
    lines = "".join(f"STUB.kv[{json.dumps(k)}] = {json.dumps(v)}\n" for k, v in kv.items())
    return started(nav, lines)


def test_wrong_turn_finds_a_new_way(small_town):
    game = started(small_town)
    game.go("tenth & rowan")
    game.drive(150)
    old = game.nav.route.length - game.nav.s
    # leave the road sideways, 40 m off
    x, _, z = game.nav.route.at(game.nav.route, game.nav.s)[:3]
    for i in range(40):
        game.car(x + i, z + i, 0.7, 0.7, 40)
        game.frame(0.1)
    assert game.nav.reroutes >= 1 and "left the route" in game.log
    assert game.nav.state == "driving" and game.nav.off < 45
    assert abs(game.nav.route.length - old) < 1500 and game.errors() == []


def test_wrong_way(small_town):
    game = started(small_town)
    game.go("tenth & rowan")
    game.drive(300)
    r, s = game.nav.route, game.nav.s
    warned = set()
    for _ in range(200):
        s -= 0.8
        x, y, z = r.at(r, s)[:3]
        bx, _, bz = r.at(r, s - 2)[:3]
        d = ((bx - x) ** 2 + (bz - z) ** 2) ** 0.5
        game.car(x, z, (bx - x) / d, (bz - z) / d, 30, y)
        game.frame(0.1)
        warned.add(game.nav.warning)
        if game.nav.reroutes:
            break
    assert warned & {"Turn around when it is safe", "Wrong way: one-way road"}
    game.frames(30)
    assert "going the other way" in game.log and game.errors() == []


def test_starting_the_wrong_way_round():
    nav = gps_town.small([(0, 1, "Only Road", False)], [(0, 0), (2000, 0)])
    game = Game(nav)
    game.car(1000, 0, -1, 0)
    game.ready()
    east = game.rt.eval("{ label = 'East end', x = 1900, y = 0, z = 0, kind = 'place' }")
    game.nav.go(game.nav, east)
    game.frames(5)
    assert game.nav.behind and game.nav.turn.type == "uturn" and game.nav.toTurn == 0
    game.car(1000, 0, 1, 0)
    game.frames(2)
    assert not game.nav.behind and game.nav.turn.type == "arrive"


def test_against_a_one_way_road_only_when_there_is_no_other_way():
    # the map ends before the other half of the divided road: its far end can't be reached legally
    edges = [(0, 1, "Main Street", False), (2, 1, "Wide Road", True), (2, 3, "Far Court", False)]
    nav = gps_town.small(edges, [(0, 0), (300, 0), (300, 400), (500, 400)])
    game = Game(nav)
    game.car(10, 0, 1, 0)
    game.ready().go("far court")
    assert game.nav.state == "driving" and "against a one-way road" in game.log
    assert game.nav.note and game.nav.route.length > 600
    game.drive(20000)
    assert game.nav.state == "arrived" and game.nav.reroutes == 0 and game.errors() == []
    # with a legal way round, however long, that one is taken
    nodes = [(0, 0), (300, 0), (300, 400), (500, 400), (900, 0), (900, 400)]
    edges += [(1, 4, "Long Way", False), (4, 5, "Long Way", False), (5, 3, "Long Way", False)]
    game = Game(gps_town.small(edges, nodes))
    game.car(10, 0, 1, 0)
    game.ready().go("far court")
    assert game.nav.route.length > 1500 and game.nav.note is None


def test_pieces_of_road_that_are_not_joined_up():
    edges = [(0, 1, "Main Street", False), (2, 3, "Car Park", False), (4, 5, "Cut Road", False)]
    ends = [(0, 0), (1000, 0), (50, 60), (90, 60), (900, -80), (1000, -80)]
    game = Game(gps_town.small(edges, ends))
    game.car(60, 60, 1, 0)
    game.ready().go("cut road")
    assert game.nav.state == "driving", game.log
    assert game.nav.note == "No road joins up there: the line ends 80 m away"
    game.frames(100, dt=0.1)  # staying in the car park does not look for a new way all the time
    assert game.nav.reroutes == 0
    game.drive(20000)
    assert game.nav.state == "arrived" and game.errors() == []


def test_teleport(small_town):
    game = started(small_town)
    game.go("tenth & rowan")
    game.drive(100)
    x, z, hx, hz = heading(small_town, len(small_town["edges"]) // 2)
    game.car(x, z, hx, hz)
    game.frames(40)
    assert "the car was moved" in game.log and game.nav.state == "driving"
    assert game.nav.s < 20 and game.nav.off < 5
    game.stub.jump(0)  # CSP says so itself, for a short hop
    game.frames(40)
    assert game.log.count("the car was moved") == 2 and game.errors() == []


@pytest.mark.parametrize("way", [1, -1])
def test_teleport_button(small_town, way):
    """Also with a CSP that takes the direction the other way round: it notices and turns."""
    game = started(small_town, f"STUB.teleport = {way}")
    for row in (1, 2):
        x, z = game.g.CAR.position.x, game.g.CAR.position.z
        found = game.search("tenth & rowan" if row == 1 else "maple")
        game.stub.clicks[f"jump{row}"] = True
        game.frame()
        assert not game.app.searching and found
        game.frames(60)
        c = game.g.CAR
        assert (c.position.x - x) ** 2 + (c.position.z - z) ** 2 > 50**2
        here = game.app.graph.snapCar(
            game.app.graph, c.position.x, c.position.y, c.position.z, c.look.x, c.look.z, 30)[1]
        assert here.dist < 3 and game.app.settings.look == way
        assert game.app.notice is None and game.nav.state == "idle"
    assert game.log.count("faced backwards") == (way == -1) and game.errors() == []


@pytest.mark.parametrize("before", ["", "STUB.teleport = 'error'", "physics.setCarPosition = nil"])
def test_teleport_not_allowed(small_town, before):
    game = started(small_town, "STUB.probing = true\n" + before)
    game.search("tenth & rowan")
    game.stub.clicks["jump1"] = True
    game.frames(60)
    assert "Install GPS" in game.app.notice and game.errors() == []
    game.frames(140, dt=0.1)
    assert game.app.notice is None


def test_too_far_away_and_no_way_there():
    edges = [(0, 1, "Here", False), (2, 3, "Island", False)]
    nav = gps_town.small(edges, [(0, 0), (100, 0), (0, 5000), (90, 5000)])
    game = Game(nav)
    game.car(10, 0, 1, 0)
    game.ready().go("island")
    assert game.nav.state == "failed" and "No road" in game.nav.message
    game.frames(130, dt=0.1)
    assert game.nav.state == "idle"
    game.car(90000, 90000)
    game.frames(5)
    game.go("here")
    assert game.nav.state == "failed" and "too far" in game.nav.message
    assert game.errors() == []


def test_every_button_and_size(small_town):
    game = started(small_town)
    game.stub.clicks["zoomIn"] = game.stub.clicks["zoomOut"] = True
    game.frame()
    game.search("li")
    game.stub.wheel = -1
    game.frames(5)
    game.stub.wheel = 1
    game.frames(9)
    game.stub.wheel = 0
    game.stub.clicks["back"] = True
    game.frame()
    assert not game.app.searching
    game.search("maple")
    game.stub.entered = True  # Enter takes the first result
    game.frames(30)
    assert game.nav.state == "driving"
    for size in ((230, 290), (420, 700), (900, 1200), (60, 60)):
        game.stub.size[1], game.stub.size[2] = size
        for northup in (True, False):
            game.app.settings.northUp = northup
            game.frame()
    boxes = ("Line on the road", "Drive on the left", "North up on the map", "Miles")
    for box in (*boxes, "Forget recent places"):
        game.stub.clicks[box] = True
        game.g.script.windowSettings()
    game.stub.clicks["##range"] = 120
    game.g.script.windowSettings()
    s = game.app.settings
    assert (s.line, s.keepRight, s.northUp, s.miles, s.range) == (False, False, True, True, 120)
    game.stub.verts = 0
    game.frames(3)
    assert game.stub.verts == 0  # the line is off
    game.stub.clicks["stop"] = True
    game.frames(2)
    assert game.nav.state == "idle" and game.errors() == []


def test_paused_and_closed_window(small_town):
    game = started(small_town)
    game.g.SIM.isPaused = True
    game.go("maple & fifth")
    game.g.SIM.isPaused = False
    assert game.nav.state == "driving"
    game.stub.verts = 0
    game.frames(5, window=False)
    assert game.stub.verts > 0  # the line stays with the window closed


@pytest.mark.parametrize(
    ("before", "method"),
    [
        ("rawset(render, 'glBegin', nil) STUB.probing = true", "render.quad ribbon"),
        ("rawset(render, 'glVertex', function() error('no') end) "
         "rawset(render, 'glBegin', function() end) rawset(render, 'glEnd', function() end)",
         "render.quad ribbon"),
        ("rawset(render, 'glBegin', nil) rawset(render, 'quad', nil) STUB.probing = true",
         "debugLine"),
        ("for k in pairs(render) do rawset(render, k, nil) end STUB.probing = true", "none"),
    ],
)  # fmt: skip
def test_line_falls_back(small_town, before, method):
    game = started(small_town, before)
    game.go("maple & fifth")
    game.frames(5)
    assert game.rt.eval("require('src/draw3d').method()") == method, game.log
    assert (game.stub.verts > 0) == (method != "none")
    assert "ERROR" not in game.log and game.nav.state == "driving"
    if "nil" in before:
        assert "missing CSP functions: render." in game.log


def test_missing_optional_functions(small_town):
    before = (
        "STUB.probing = true rawset(ac, 'onCarJumped', nil) rawset(ac, 'storage', nil) "
        "physics = nil os.preciseClock = nil"
    )
    game = started(small_town, before)
    game.go("maple & fifth")
    game.drive(200)
    assert "missing CSP functions" in game.log and "ERROR" not in game.log
    assert game.nav.state == "driving"


def test_an_error_is_logged_and_does_not_repeat_forever(small_town):
    game = started(small_town)
    game.rt.execute("rawset(ui, 'drawLine', function () error('boom') end)")
    for _ in range(20):
        game.stub.clock += 0.1
        game.g.script.update(0.1)
        game.g.script.windowMain(0.1)
    assert game.log.count("ERROR in window") == 5 and "boom" in game.log
    assert "switched off after 5 errors" in game.log
