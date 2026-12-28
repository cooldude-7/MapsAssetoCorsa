"""Hydro lines: crossarms that face one way along a line, and wires that don't cross."""

import numpy as np
import pytest
import shapely

from driftmaps.geometry.detail import street as detailed
from driftmaps.geometry.detail.kit import Kit
from driftmaps.geometry.furniture import _Cell
from driftmaps.geometry.pole_lines import line_directions, pair_wires
from driftmaps.geometry.street_lamps import draw_hydro_pole


def plain(at, along, h):
    return draw_hydro_pole(_Cell(), np.array([at[0], 0.0, at[1]]), along, h)


def detail(at, along, h):
    return detailed.utility_pole(Kit(), (at[0], 0.0, at[1]), along, h)


def crossings(xz, spans, heights, pole) -> int:
    ways = line_directions(xz, spans)
    att = {k: pole(xz[k], ways[k], heights[k]) for k in ways}
    n = 0
    for a, b in spans:
        pairs = pair_wires(att[a], att[b])
        wires = [shapely.LineString([(p[0], p[2]), (q[0], q[2])]) for p, q in pairs]
        n += sum(wires[i].crosses(w) for i in range(3) for w in wires[i + 1 : 3])
    return n


@pytest.mark.parametrize("pole", [plain, detail])
def test_the_wires_of_a_bending_line_do_not_cross(pole):
    # Uneven spans: the nearest neighbour lies ahead of one pole and behind the next.
    xz = np.array([[0, 0], [30, 2], [75, 0], [100, 6], [140, 30], [160, 60], [161, 100.0]])
    spans = [(1, 0), (1, 2), (3, 2), (3, 4), (5, 4), (5, 6)]
    assert crossings(xz, spans, [11.0] * 7, pole) == 0


def test_a_line_faces_one_way_and_splits_its_corners():
    xz = np.array([[0, 0], [40, 0], [40, 40.0], [500, 500], [540, 500]])
    ways = line_directions(xz, [(1, 0), (2, 1), (4, 3)])
    turned = [w if ways[0] @ (1, 0) > 0 else -w for w in (ways[0], ways[1], ways[2])]
    assert turned[0] == pytest.approx([1, 0]) and turned[2] == pytest.approx([0, 1])
    assert turned[1] == pytest.approx([0.5**0.5, 0.5**0.5])
    assert set(ways) == {0, 1, 2, 3, 4} and not line_directions(xz, [])


def test_every_kind_of_pole_joins_every_other():
    for h0 in (7.5, 11.0, 17.0):
        for h1 in (7.5, 11.0, 17.0):
            a, b = plain((0, 0), (1.0, 0.0), h0), plain((45, 0), (1.0, 0.0), h1)
            pairs = pair_wires(a, b)
            assert len(pairs) == min(len(a), len(b))
            assert all(p[0] < 1 and q[0] > 44 for p, q in pairs)
            assert pairs[-1][0][1] == a[-1][1] and pairs[-1][1][1] == b[-1][1]
