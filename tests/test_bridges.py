"""Bridge structures (geometry/bridges.py): deck, railings, abutments, piers, terrain checks."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import shapely
from scipy.spatial import cKDTree

from driftmaps.ac.model import MAX_MESH_VERTICES
from driftmaps.geometry.barriers import plan_barriers
from driftmaps.geometry.bridges import (
    DECK_WALK_M,
    WALK_CURB_M,
    BridgeOptions,
    _deck,
    _pier,
    bridge_pieces,
    bridge_railing_spans,
    bridge_spans,
    deck_ceiling,
    deck_half_width,
    deck_walks,
    plan_bridge,
    terrain_through_deck,
)
from driftmaps.geometry.primitives import face_normals, to_kn5_mesh
from driftmaps.geometry.road import RoadModel, build_road_meshes
from driftmaps.geometry.terrain import build_terrain, clamp_heights, drop_above

DEPTH = 12.0  # valley depth below the road


def valley_model(depth: float = DEPTH, grade: float = 0.02) -> RoadModel:
    """A road heading east (+X) with a gentle curve, crossing a V valley at x = 200..300 on a
    bridge from x = 205 to 295 (stations ~ x)."""
    x = np.arange(0.0, 501.0)
    z = 0.0005 * (x - 300.0) ** 2
    centre = np.stack([x, grade * x, z], axis=1)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))])
    return RoadModel(
        s=s,
        centre=centre,
        half_width=3.5,
        shoulder=1.0,
        centre_line=True,
        bridge=(x >= 205) & (x <= 295),
    )


def valley_ground(depth: float = DEPTH, grade: float = 0.02):
    def ground(xz: np.ndarray) -> np.ndarray:
        x = xz[:, 0]
        return grade * x - depth * np.clip(1.0 - np.abs(x - 250.0) / 50.0, 0.0, 1.0)

    return ground


def nearest(m: RoadModel, pts: np.ndarray) -> np.ndarray:
    """Index of the station nearest to each point (in XZ)."""
    return cKDTree(m.centre[:, [0, 2]]).query(pts[:, [0, 2]])[1]


def test_bridge_spans_are_the_runs_of_bridge_stations():
    m = valley_model()
    ((s0, s1),) = bridge_spans(m)
    assert m.centre[m.index_at(s0), 0] == pytest.approx(205.0)
    assert m.centre[m.index_at(s1), 0] == pytest.approx(295.0)
    m.bridge[:] = False
    assert bridge_spans(m) == []


def test_plan_places_abutment_faces_and_piers_15_to_25_m_apart():
    m = valley_model()
    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, valley_ground())
    assert s0 + 1.0 <= plan.face0 < s0 + 10 and s1 - 10 < plan.face1 <= s1 - 1.0
    stations = [plan.face0, *plan.piers, plan.face1]
    gaps = np.diff(stations)
    assert len(plan.piers) >= 3
    assert np.all(gaps >= 15.0 - 1e-9) and np.all(gaps <= 25.0 + 1e-9)


def test_piers_reach_the_ground():
    m = valley_model()
    ground = valley_ground()
    ((s0, s1),) = bridge_spans(m)
    for style in ("columns", "wall"):
        opt = BridgeOptions(pier_style=style)
        plan = plan_bridge(m, s0, s1, ground, opt)
        for sp in plan.piers:
            boxes = _pier(m, sp, plan, ground, opt)
            supports = boxes[1:] if style == "columns" else boxes  # skip the cap beam
            assert supports
            for b in supports:
                p = b.positions
                bottom = p[np.isclose(p[:, 1], p[:, 1].min())]
                assert np.all(bottom[:, 1] <= ground(bottom[:, [0, 2]]) - opt.embed_m + 1e-6)
                # ...and up to the deck structure.
                deck_y = np.interp(sp, m.s, m.centre[:, 1])
                assert p[:, 1].max() >= deck_y - plan.thickness - opt.cap_height_m


def test_no_piers_where_the_gap_is_small_and_solid_when_ground_never_clears():
    m = valley_model(depth=4.0)
    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, valley_ground(depth=4.0))
    assert not plan.solid and plan.piers == ()  # underside only ~3 m up at the deepest
    assert plan.railing and plan.height == pytest.approx(4.0, abs=0.3)
    flat = plan_bridge(m, s0, s1, valley_ground(depth=0.5))
    assert flat.solid and flat.piers == () and not flat.railing
    # An at-grade culvert is just road: structure, but no parapets and no railing collision.
    pieces, _ = bridge_pieces(m, [(s0, s1)], valley_ground(depth=0.5))
    assert {p.name for p in pieces} == {"bridge00_concrete"}


def test_low_open_bridge_is_a_culvert_without_parapets():
    m = valley_model(depth=1.8)  # clears the abutments in the middle, but under 2 m up
    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, valley_ground(depth=1.8))
    assert not plan.solid and plan.height < 2.0 and not plan.railing
    pieces, plans = bridge_pieces(m, [(s0, s1)], valley_ground(depth=1.8))
    assert [p.name for p in pieces] == ["bridge00_concrete"]
    assert bridge_railing_spans(plans) == []
    # Nothing invented around it either, and a real rail may run over the culvert.
    assert plan_barriers(m, bridges=[(p.s0, p.s1) for p in plans if p.railing]) == []


def test_deck_slab_faces_point_outward_and_down():
    m = valley_model()
    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, valley_ground())
    deck = _deck(m, plan, BridgeOptions())
    fn = face_normals(deck)
    c = deck.positions[deck.triangles].mean(axis=1)
    centre = m.centre[nearest(m, c)]
    under = fn[:, 1] < -0.99
    assert under.any() and np.all(c[under, 1] < centre[under, 1] - 0.99)
    side = ~under
    away = c[side] - centre[side]
    away[:, 1] = 0.0
    assert np.all(np.einsum("ij,ij->i", fn[side], away) > 0)
    # The slab reaches the railing's outer face (shoulder edge + parapet width).
    half = deck_half_width(m)[0]
    j = nearest(m, deck.positions)
    lateral = np.abs(np.einsum("ij,ij->i", deck.positions - m.centre[j], m.left[j]))
    assert lateral.max() == pytest.approx(half, abs=0.02)


@pytest.mark.parametrize("railing", ["parapet", "steel"])
def test_railing_and_collision_on_both_sides_of_the_whole_deck(railing):
    m = valley_model()
    ((s0, s1),) = bridge_spans(m)
    opt = BridgeOptions(railing=railing)
    pieces, (plan,) = bridge_pieces(m, [(s0, s1)], valley_ground(), opt)
    names = {p.name: p for p in pieces}
    assert ("bridge00_steel" in names) == (railing == "steel")
    assert names["bridge00_concrete"].flags == {"lod_out": opt.lod_out_m}
    for side, sign in (("L", 1.0), ("R", -1.0)):
        coll = names[f"1WALL_BRIDGE00_{side}00"]
        assert coll.physical and coll.flags["is_renderable"] is False
        pos = coll.mesh.positions
        i = nearest(m, pos)
        lateral = np.einsum("ij,ij->i", pos - m.centre[i], m.left[i])
        assert np.allclose(lateral, sign * m.outer[i], atol=0.05)  # on the railing face
        st = m.s[i]
        assert st.min() <= s0 + 1.0 and st.max() >= s1 - 1.0  # the whole deck
        top = pos[:, 1] - m.centre[i, 1]
        assert top.max() >= 1.0  # higher than the parapet: no driving off
    kind = "parapet" if railing == "parapet" else "bridge_rail"
    assert bridge_railing_spans([plan], opt)[0].kind == kind
    for p in pieces:
        assert p.mesh.vertex_count <= MAX_MESH_VERTICES
        to_kn5_mesh(p.mesh, p.name, 0, **p.flags)


def test_approach_guardrails_meet_the_parapet_collision():
    m = valley_model()
    spans = bridge_spans(m)
    assert plan_barriers(m, bridges=spans) == []  # invented rails are opt-in
    planned = plan_barriers(m, bridges=spans, approach_m=20.0)
    (s0, s1) = spans[0]
    left = sorted((sp.s0, sp.s1) for sp in planned if sp.side == "left")
    assert left == [(s0 - 20.0, s0), (s1, s1 + 20.0)]  # continuous with the railing [s0, s1]


def test_terrain_from_build_terrain_stays_out_of_the_deck():
    m = valley_model()
    roads = build_road_meshes(m)
    terrain = build_terrain(
        m, roads.left_outer, roads.right_outer, lambda xz, far: valley_ground()(xz)
    )

    def ground(xz):
        h = terrain.height_at(xz)
        return np.where(np.isfinite(h), h, valley_ground()(xz))

    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, ground)
    check = terrain_through_deck(m, plan, ground)
    assert check.ok, f"terrain {check.max_intrusion:.2f} m into the deck at {check.points[:3]}"


def test_deck_check_finds_a_bump_and_the_ceiling_clamps_it():
    m = valley_model()
    base = valley_ground()

    def bumpy(xz):  # a knoll rising to the road mid-span
        bump = 14.0 * np.exp(-(((xz[:, 0] - 262.0) / 4.0) ** 2))
        return base(xz) + bump

    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, base)
    check = terrain_through_deck(m, plan, bumpy)
    assert not check.ok and check.max_intrusion > 1.0
    assert np.all(np.abs(check.points[:, 0] - 262.0) < 8.0)

    def clamped(xz):
        return np.minimum(bumpy(xz), deck_ceiling(m, [plan], xz))

    assert terrain_through_deck(m, plan, clamped).ok
    # Away from the deck the ceiling is +inf.
    far = np.array([[262.0, 60.0], [100.0, 0.0]])
    assert np.all(np.isinf(deck_ceiling(m, [plan], far)))


def _samples(terrain):
    """Centroid and edge midpoints of every terrain triangle: XZ (T, 4, 2), height (T, 4)."""
    w = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
    tri = terrain.triangles
    xz = np.einsum("sk,tkd->tsd", w, terrain.points[tri])
    return xz, np.einsum("sk,tk->ts", w, terrain.heights[tri])


def test_no_terrain_triangle_pokes_through_a_deck_end():
    """Triangles from the shoulder-edge points, which `clamp_heights` never moves, across a
    deck's first metres keep road height and poke through it: they go, the rest stays."""
    m = valley_model()
    roads = build_road_meshes(m)
    terrain = build_terrain(
        m, roads.left_outer, roads.right_outer, lambda xz, f: valley_ground()(xz)
    )
    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, valley_ground())
    terrain, _ = clamp_heights(terrain, deck_ceiling(m, [plan], terrain.points))
    # Stand-ins for such edge points: terrain points under the deck's first metres at road
    # height (on the real Dundas Street bridge: triangles 0.2 m over the deck's shoulders).
    d, i = cKDTree(m.centre[:, [0, 2]]).query(terrain.points)
    under = (m.s[i] > s0 + 2.0) & (m.s[i] < s0 + 15.0) & (d < 4.0)
    assert under.any()
    heights = terrain.heights.copy()
    heights[under] = m.centre[i[under], 1]
    terrain = dataclasses.replace(terrain, heights=heights)

    def deck(xz):
        return deck_ceiling(m, [plan], xz, clearance_m=0.0, margin_m=0.0, side_reach_m=0.0)

    xz, y = _samples(terrain)
    over = y > deck(xz.reshape(-1, 2)).reshape(y.shape)
    assert over.any()  # the bug: road-height triangles over the deck's ends
    n_before = len(terrain.triangles)
    out, dropped = drop_above(terrain, deck, tolerance_m=0.0)
    assert dropped == int(over.any(axis=1).sum()) and len(out.triangles) == n_before - dropped
    # (After the kept simplices come the pieces cut along the road's edge.)
    whole = int(terrain.kept.sum())
    gone = int(over.any(axis=1)[:whole].sum())
    assert int(out.kept.sum()) == whole - gone
    xz, y = _samples(out)
    assert not np.any(y > deck(xz.reshape(-1, 2)).reshape(y.shape) + 1e-9)
    # Off the deck nothing changed: the ground beside the approaches is all still there.
    assert np.isfinite(out.height_at(np.array([[100.0, 40.0], [400.0, -20.0]]))).all()


def test_deck_ceiling_beside_the_deck_rises_with_the_side_slope():
    m = valley_model()
    ((s0, s1),) = bridge_spans(m)
    plan = plan_bridge(m, s0, s1, valley_ground())
    i = int(np.argmin(np.abs(m.s - 250.0)))
    p, left = m.centre[i, [0, 2]], m.left[i, [0, 2]]
    half = float(deck_half_width(m)[i])
    pts = np.array([p + left * (half + d) for d in (1.0, 5.0, 20.0)])
    lim = deck_ceiling(m, [plan], pts, margin_m=0.0)
    assert np.isfinite(lim[:2]).all() and np.isinf(lim[2])  # beyond side_reach_m: no limit
    assert lim[1] - lim[0] == pytest.approx(0.5 * 4.0, abs=0.05)  # a 1:2 slope off the edge


def test_no_strip_of_ground_across_the_road_in_the_metre_before_a_bridge():
    m = valley_model()
    roads = build_road_meshes(m)
    terrain = build_terrain(
        m, roads.left_outer, roads.right_outer, lambda xz, f: valley_ground()(xz)
    )
    tris = shapely.polygons(terrain.points[terrain.triangles])
    for k in np.flatnonzero(m.bridge[:-1] != m.bridge[1:]):
        quad = np.stack([roads.left_outer[k], roads.right_outer[k],
                         roads.right_outer[k + 1], roads.left_outer[k + 1]])[:, [0, 2]]  # fmt: skip
        assert shapely.area(shapely.intersection(tris, shapely.Polygon(quad))).sum() < 0.05


def test_a_sidewalk_that_reaches_a_deck_goes_on_across_it_behind_a_curb():
    m = valley_model()
    x = m.centre[:, 0]
    walk_right = ~m.bridge & (x > 150) & (x < 400)  # the street has one on the right only
    none = np.zeros(len(m), bool)
    assert deck_walks(m, none, walk_right) == [(*bridge_spans(m)[0], False, True)]
    assert deck_walks(m, none, none)[0][2:] == (False, False)
    m.shoulder = np.where(m.bridge, DECK_WALK_M, 4.5)  # (the builder widens the deck for it)
    pieces, _ = bridge_pieces(m, bridge_spans(m), valley_ground(), walks=(none, walk_right))
    by = {p.name: p for p in pieces}
    assert "1ROAD_walk_bridge00_L" not in by and "1KERB_curb_bridge00_L" not in by
    walk, curb = by["1ROAD_walk_bridge00_R"], by["1KERB_curb_bridge00_R"]
    assert walk.physical and curb.physical and walk.material == "walk"
    for piece in (walk, curb):  # nothing looks down
        assert (face_normals(piece.mesh)[:, 1] > 0.5).all()
    i = nearest(m, walk.mesh.positions)
    rel = walk.mesh.positions - m.centre[i]
    off = np.einsum("ij,ij->i", rel, m.left[i])
    on = m.bridge[i] & (x[i] > 210) & (x[i] < 290)
    # On the deck: from the curb's back to the railing, a curb's height above the asphalt.
    assert off[on].max() == pytest.approx(-(3.5 + WALK_CURB_M), abs=0.02)
    assert off[on].min() == pytest.approx(-(3.5 + DECK_WALK_M), abs=0.02)
    assert rel[on, 1].min() == pytest.approx(0.15, abs=0.01)
    assert rel[on, 1].max() < 0.22
    # Before and after it: concrete over the boulevard, to where the street's sidewalk is.
    assert x[i].min() < 202 and x[i].max() > 298
    assert off[~m.bridge[i]].min() > -(3.5 + 2.45)
    # The curb is the street's: gutter, a sloped face, 0.15 m up, from the stations beside.
    c = curb.mesh.positions
    j = nearest(m, c)
    coff = np.einsum("ij,ij->i", c - m.centre[j], m.left[j])
    assert coff.max() == pytest.approx(-3.8, abs=0.02)
    assert coff.min() > -(3.5 + WALK_CURB_M) - 0.02
    assert x[j].min() == 204.0 and x[j].max() == 296.0


def test_no_sidewalk_on_a_deck_that_was_not_widened_for_it():
    m = valley_model()
    walk = ~m.bridge
    pieces, _ = bridge_pieces(m, bridge_spans(m), valley_ground(), walks=(walk, walk))
    assert not [p for p in pieces if "walk" in p.name or "KERB" in p.name]
