"""`data/acmg_nav.json` for A to B maps (`driftmaps.nav_export`): the route and side roads join
into one network, on made-up roads."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from test_network import _model, roundabout, t_junction  # noqa: F401 (fixtures)

from driftmaps.nav_export import Place, build_nav, nav_places, write_nav


def check(nav: dict) -> None:
    """The format the GPS app expects."""
    assert set(nav) == {"version", "nodes", "edges", "places"} and nav["version"] == 1
    for e in nav["edges"]:
        assert set(e) == {"a", "b", "name", "class", "oneway", "speed_kmh", "pts"}
        assert len(e["pts"]) >= 2 and e["speed_kmh"] > 0 and isinstance(e["oneway"], bool)
        assert math.dist(e["pts"][0], nav["nodes"][e["a"]]) < 0.02
        assert math.dist(e["pts"][-1], nav["nodes"][e["b"]]) < 0.02
    used = {n for e in nav["edges"] for n in (e["a"], e["b"])}
    assert used == set(range(len(nav["nodes"])))


def degree(nav: dict) -> dict[int, int]:
    out: dict[int, int] = {}
    for e in nav["edges"]:
        for n in (e["a"], e["b"]):
            out[n] = out.get(n, 0) + 1
    return out


def pieces(nav: dict) -> int:
    up = list(range(len(nav["nodes"])))

    def root(n):
        while up[n] != n:
            n = up[n]
        return n

    for e in nav["edges"]:
        up[root(e["a"])] = root(e["b"])
    return len({root(n) for n in up})


def test_t_junction_splits_the_route(t_junction):  # noqa: F811
    _, net = t_junction
    m = net.model
    ways = {
        1: {"highway": "tertiary", "name": "Test Line", "maxspeed": "60"},
        2: {"highway": "residential", "name": "Sample Court"},
    }
    nav = build_nav(m, np.full(len(m), 1), ways, np.zeros(len(m), int), net)
    check(nav)
    assert sorted(e["name"] for e in nav["edges"]) == ["Sample Court", "Test Line", "Test Line"]
    assert sorted(degree(nav).values()) == [1, 1, 1, 3] and pieces(nav) == 1
    assert {e["speed_kmh"] for e in nav["edges"]} == {60.0, 50.0}
    (mid,) = [n for n, d in degree(nav).items() if d == 3]
    assert np.allclose(np.array(nav["nodes"][mid])[[0, 2]], 0, atol=1.0)


def test_roundabout_is_a_one_way_ring(roundabout):  # noqa: F811
    _, net = roundabout
    m = net.model
    ways = {1: {"highway": "secondary", "name": "Test Line"}}
    nav = build_nav(m, np.full(len(m), 1), ways, np.zeros(len(m), int), net)
    check(nav)
    ring = [e for e in nav["edges"] if e["oneway"]]
    assert len(ring) == 4 and pieces(nav) == 1
    # Each one-way piece leads on to the next, anticlockwise from above (right-hand traffic),
    # and nothing cuts across the middle.
    after = {e["a"]: e["b"] for e in ring}
    n = ring[0]["a"]
    seen = [n]
    while after[seen[-1]] != n:
        seen.append(after[seen[-1]])
    assert len(seen) == 4
    for e in ring:
        p = np.array(e["pts"])[:, [0, 2]]
        assert np.allclose(np.linalg.norm(p, axis=1), 18.0, atol=0.4)
        north = -p[:, 1]
        cross = p[:-1, 0] * north[1:] - p[1:, 0] * north[:-1]
        assert (cross > 0).all()
    for e in nav["edges"]:
        if not e["oneway"]:
            assert np.linalg.norm(np.array(e["pts"])[:, [0, 2]], axis=1).min() > 17.5


def test_changes_along_the_route_and_one_way_directions():
    m = _model(np.array([[0.0, 0.0], [300.0, 0.0]]))
    n = len(m)
    half = np.arange(n) < n // 2
    ways = {1: {"highway": "tertiary", "name": "A"}, 2: {"highway": "tertiary", "name": "B"}}
    nav = build_nav(m, np.where(half, 1, 2), ways, np.where(half, 0, -1))
    check(nav)
    a, b = nav["edges"]
    assert (a["name"], a["oneway"], b["name"], b["oneway"]) == ("A", False, "B", True)
    assert b["pts"][0][0] > b["pts"][-1][0]  # traffic runs against the route on B
    assert a["b"] == b["b"]


def test_places_and_file(tmp_path):
    m = _model(np.array([[0.0, 0.0], [300.0, 0.0]]))
    places = [
        *nav_places(m, 20.0, 280.0, False),
        Place("Café Park", "park", (150.0, 40.0)),
        Place("Far away", "park", (150.0, 900.0)),
    ]
    nav = build_nav(m, np.full(len(m), 1), {1: {"highway": "tertiary"}}, None, places=places)
    path = write_nav(tmp_path / "acmg_nav.json", nav)
    back = json.loads(path.read_text(encoding="utf-8"))
    check(back)
    assert [p["name"] for p in back["places"]] == ["Start", "Finish", "Café Park"]
    assert back["places"][0]["x"] == pytest.approx(20, abs=2) and back["places"][2]["edge"] == 0


def test_loop_comes_back_to_its_start():
    m = _model(np.array([[0.0, 0.0], [300.0, 0.0], [300.0, 200.0], [0.0, 200.0]]))
    m.closed = True
    nav = build_nav(m, np.full(len(m), 1), {1: {"highway": "tertiary", "name": "Lap"}}, None)
    check(nav)
    (e,) = nav["edges"]
    assert e["a"] == e["b"]
