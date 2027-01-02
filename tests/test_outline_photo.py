"""Curbs drawn onto the edge the photo shows (`geometry.outline_photo`), and crosswalks as they
are: leaning, of red brick, or in rainbow colours over a turn lane."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry import intersections as ix
from driftmaps.geometry import lane_walks
from driftmaps.geometry import outline_photo as op
from driftmaps.geometry.network import _photo_outline
from driftmaps.geometry.photo_road import read_brick, read_mouth, read_stop_line

GREY, OLD, LAWN = (112.0, 111.0, 108.0), (150.0, 147.0, 140.0), (92.0, 104.0, 70.0)
WALK, RED = (178.0, 172.0, 160.0), (152.0, 118.0, 104.0)
# As it really is: curb and gutter reach 0.55 m past the asphalt; the stem was never repaved.
REAL = shapely.box(-70, -5, 70, 5).union(shapely.box(-4, 0, 4, 70))
REAL = REAL.buffer(9.0).buffer(-9.0)


def photo(xz):
    rng = np.random.default_rng(3)
    x, z = np.asarray(xz, float).T
    out = np.full((len(x), 4), 120.0)
    edge = REAL.buffer(0.55)
    out[:, :3] = LAWN
    beside = shapely.contains_xy(edge.buffer(1.6), x, z) & (z < 0)
    out[beside, :3] = WALK  # a sidewalk right at the curb on the far side
    road = shapely.contains_xy(edge, x, z)
    out[road, :3] = GREY
    out[road & (z > 14), :3] = OLD
    return out + rng.normal(0, 2.0, out.shape)


def built():
    """The arms 1.5 m too narrow on one side, 1.2 m too wide on the other."""
    return shapely.box(-70, -6.2, 70, 3.5).union(shapely.box(-4, 0, 4, 70)).buffer(6).buffer(-6)


def off(got, of=REAL, within=26.0):
    """The largest distance between two outlines near the middle."""
    disc = shapely.Point(0, 0).buffer(within)
    a, b = got.boundary.intersection(disc), of.boundary
    return max(shapely.distance(shapely.points(p), b)
               for p in shapely.get_coordinates(shapely.segmentize(a, 0.5)))  # fmt: skip


def test_the_outline_moves_onto_the_real_curb():
    assert off(built()) > 1.0
    edges = op.read_edges(photo, built(), (0, 0), 0.55)
    more, less = op.redrawn(built(), edges)
    assert more.geom_type in ("Polygon", "MultiPolygon") and more.area > 20
    got = built().union(more).difference(less).buffer(0.05).buffer(-0.05)  # (`_slits`)
    assert off(got) < 0.6


def test_without_a_photo_nothing_moves():
    assert op.read_edges(lambda q: np.full((len(q), 4), np.nan), built(), (0, 0), 0.55) == []


def test_the_build_step_adds_cuts_and_reports_what_the_route_has_too_much():
    route = np.array([shapely.box(a, -6.2, a + 2, 3.5) for a in range(-70, 70, 2)], object)
    stem = shapely.box(-4, 0, 4, 70)
    j = SimpleNamespace(node=1, xz=(0.0, 0.0),
                        fillets=built().difference(shapely.union_all([stem, *route])))  # fmt: skip
    leg = ix.Leg(np.array([0.0, 1.0]), "residential", "side", 0, poly=stem)
    x = ix.Intersection((1,), [ix.Arm([leg])], "signal")
    side = SimpleNamespace(paved=True, highway="service", xz=np.array([[0.0, 0.0], [0.0, 70.0]]),
                           model=SimpleNamespace(half_width=np.full(2, 4.0)))  # fmt: skip
    carriage = [stem]
    cut, _ = _photo_outline([x], [j], {1}, [side], carriage, route, photo)
    whole = shapely.union_all([carriage[0], j.fillets, *route]).difference(cut)
    assert off(whole.buffer(0.05).buffer(-0.05)) < 0.6
    assert cut.area > 30 and cut.bounds[3] < -4.0
    # A rural junction has no curb to move.
    assert _photo_outline([x], [j], set(), [side], carriage, route, photo)[0].is_empty


def strip(paint, rows=380, cols=130):
    rng = np.random.default_rng(4)
    r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
    px = np.empty((rows, cols, 4))
    px[..., :3], px[..., 3] = GREY, 120.0
    paint(px, r, c - (cols - 1) / 2)
    return np.clip(px + rng.normal(0, 3.0, px.shape), 0, 255)


def test_a_crosswalk_of_red_brick_and_its_angle():
    def paint(px, r, c):
        px[np.abs(r - 150 - 0.3 * c) < 14, :3] = RED

    got = read_brick(strip(paint))
    assert got.score > ix.BRICK_SURE and got.parts > ix.BRICK_PARTS
    assert got.row == pytest.approx(150, abs=4) and got.slope == pytest.approx(0.3, abs=0.051)

    def sunlit(px, r, c):  # between the shadows of two trees
        px[..., :3] = (88, 92, 104)
        px[np.abs(r - 150) < 16, :3] = GREY

    assert read_brick(strip(sunlit)) is None
    bare = read_brick(strip(lambda px, r, c: None))
    assert bare is None or bare.score < ix.BRICK_SURE


@pytest.mark.parametrize("lean", [0.0, 0.12])
@pytest.mark.parametrize("kind", ["ladder", "lines"])
def test_a_white_crosswalk_and_its_angle(kind, lean):
    def paint(px, r, c):
        at = r - 90 - lean * c
        on = (np.abs(np.abs(at) - 15) < 1.2) | ((np.abs(at) < 15) & (c % 12 < 6)
                                               if kind == "ladder" else False)
        px[on, :3] = (222, 221, 216)

    got = read_mouth(strip(paint, 320))
    assert got.kind == kind and got.at == pytest.approx(9.0, abs=0.35)
    assert got.lean == pytest.approx(lean, abs=0.03)


STOP_WHITE, STOP_YELLOW = (222, 221, 216), (212, 178, 122)


@pytest.mark.parametrize("colour, name", [(STOP_WHITE, "white"), (STOP_YELLOW, "yellow")])
@pytest.mark.parametrize("lean", [0.0, 0.1])
def test_a_stop_line_crosses_the_arriving_half_alone(colour, name, lean):
    def paint(px, r, c):
        px[np.abs(r - 60) < 1.5, :3] = STOP_WHITE  # the line along the crossed road
        px[(np.abs(r - 110 - lean * c) < 2.5) & (c < -2), :3] = colour

    got = read_stop_line(strip(paint, 320), 20)
    assert got.colour == name and got.lean == pytest.approx(lean, abs=0.051)
    assert got.at == pytest.approx(11.0 - lean * 3.6, abs=0.3)


def test_where_no_stop_line_is_seen_there_is_none_or_it_is_hidden():
    def edge(px, r, c):
        px[np.abs(r - 60) < 1.5, :3] = STOP_WHITE

    def shade(px, r, c):
        edge(px, r, c)
        px[(r > 90) & (c < -30), :3] = (52, 56, 66)

    assert read_stop_line(strip(edge, 320), 20).at is None
    assert read_stop_line(strip(shade, 320), 20) is None


def test_faint_brick_counts_next_to_two_sure_ones():
    def mouth(score):
        brick = SimpleNamespace(row=9.0, slope=0.1, score=score, parts=0.8)
        return SimpleNamespace(kind=None, at=None, lean=0.0, clear=True, likely_clear=True,
                               brick=brick, rainbow=None)  # fmt: skip

    arm = SimpleNamespace(clear_t=8.0)
    for scores, want in (((0.04, 0.03, 0.008), 3), ((0.04, 0.008, 0.008), 1), ((0.01,), 0)):
        reads = [mouth(v) for v in scores]
        ix._brick_walks([(arm, r) for r in reads])
        assert sum(r.kind == "brick" for r in reads) == want


STRIPES = [(196, 90, 80), (214, 150, 90), (200, 180, 110), (110, 140, 110), (100, 112, 140),
           (110, 98, 130)]  # fmt: skip


def lane_photo(xz):
    out = np.full((len(xz), 4), 120.0)
    out[:, :3] = GREY
    for i, colour in enumerate(STRIPES):
        out[np.floor((np.asarray(xz)[:, 1] - 30.0) / 0.5) == i, :3] = colour
    return out + np.random.default_rng(5).normal(0, 2.0, out.shape)


def test_the_rainbow_over_a_turn_lane():
    s = np.arange(0, 60.0)
    lane = SimpleNamespace(highway="primary_link", oneway=1, xz=np.stack([0 * s, s], axis=1),
                           model=SimpleNamespace(half_width=np.full(60, 2.5)))  # fmt: skip
    street = SimpleNamespace(highway="primary", oneway=0)
    x = ix.Intersection((1,), [], "signal", centre=np.array([12.0, 30.0]))
    ((at, arm),) = lane_walks.find([x], [lane, street], lane_photo)
    assert at is x and arm.crosswalk == "rainbow"
    assert arm.origin[1] == pytest.approx(31.5, abs=0.3)
    (band,) = ix.crosswalk_polygons(arm, shapely.box(-2.5, 0, 2.5, 60))
    assert band.area == pytest.approx(5.0 * arm.crosswalk_wide, rel=0.02)
    grey = lambda q: np.tile([*GREY, 120.0], (len(q), 1))  # noqa: E731
    assert lane_walks.find([x], [lane], grey) == []


def test_an_island_of_red_pavers_is_no_lawn():
    from driftmaps.geometry.refuges import bricked

    island, lanes = shapely.box(-2, -8, 2, 8), shapely.box(-10, -20, 10, 20)
    asphalt = np.array([90.0, 92, 95, 100])
    tops = {"pavers": [105.0, 90, 80, 125], "lawn": [80.0, 85, 60, 150],
            "winter": [100.0, 88, 78, 150], "concrete": [180.0, 178, 168, 185],
            "soil": [118.0, 112, 98, 136]}  # fmt: skip

    def photo(top):
        inner = island.buffer(-0.5)
        return lambda q: np.where(shapely.contains_xy(inner, *q.T)[:, None], top, asphalt)

    got = {k: bricked(island, lanes, photo(v)) for k, v in tops.items()}
    assert got == {"pavers": True, "lawn": False, "winter": False, "concrete": False,
                   "soil": False}  # fmt: skip


def test_grass_behind_a_lowered_curb_is_not_the_edge_of_the_road():
    """A sidewalk comes down to a corner: no curb for 4 m, and the grass is 2 m behind. With the
    curb right to both sides, the outline is right there too. A longer gap is a real miss."""
    from driftmaps.geometry.outline_photo import ALONG_M, _behind_a_ramp

    n = int(100 / ALONG_M)
    a = np.arange(n) * 2 * np.pi / n
    p = 100.0 / (2 * np.pi) * np.stack([np.cos(a), np.sin(a)], axis=1)
    for long, ramp in ((4.0, True), (12.0, False)):
        here = np.arange(n) * ALONG_M < long  # (it wraps round the ring's start)
        here = np.roll(here, -4)
        seen = np.where(here, 2.0, 0.05)
        seen[np.roll(here, 6) & ~here] = np.nan
        assert (_behind_a_ramp(np.where(here, seen, np.nan), seen, p) == (here & ramp)).all()
        bent = p * np.where(here, 0.88, 1.0)[:, None]  # a dent of 2 m: the grass is right
        assert not _behind_a_ramp(np.where(here, seen, np.nan), seen, bent).any()
    off = np.where(here, 2.0, 1.4)  # the curb beside it is off as well
    assert not _behind_a_ramp(np.where(here, off, np.nan), off, p).any()


def test_a_bed_of_pavers_in_a_concrete_island_is_found_where_it_is():
    from driftmaps.geometry.refuges import brick_bed, bricked

    turn = lambda g: shapely.transform(g, lambda q: q @ np.array([[0.8, 0.6], [-0.6, 0.8]]))  # noqa: E731
    island, bed = turn(shapely.box(-1.1, -7, 1.1, 7)), turn(shapely.box(-0.6, -4, 0.7, 3))
    lanes = island.buffer(8.0).difference(island)
    asphalt, concrete, pavers = [110.0, 107, 97, 130], [165.0, 160, 148, 190], [125.0, 108, 98, 145]

    def photo(q):
        out = np.where(shapely.contains_xy(island, *q.T)[:, None], concrete, asphalt)
        return np.where(shapely.contains_xy(bed, *q.T)[:, None], pavers, out)

    got = brick_bed(island, lanes, photo)
    assert got.symmetric_difference(bed).area < 0.25 * bed.area
    bed = island.buffer(-0.3)  # the whole top is of them
    assert brick_bed(island, lanes, photo) is None and bricked(island, lanes, photo)
    bed = shapely.Polygon()
    assert brick_bed(island, lanes, photo) is None


def test_a_sidewalk_level_with_the_road_is_not_part_of_it():
    """Flat ground: asphalt, 1.9 m of concrete a tenth brighter, then the lawn. Where the lawn
    begins is not the road's edge; with asphalt right up to it, it is."""
    from types import SimpleNamespace

    from driftmaps.geometry.outline_photo import ALONG_M, _behind_a_walk

    n = 120
    p = np.stack([np.arange(n) * ALONG_M, np.zeros(n)], axis=1)
    normal = np.tile([0.0, 1.0], (n, 1))
    grass = np.full(n, 2.2)
    grass[90:] = np.nan
    for concrete, want in ((1.1, True), (1.0, False)):
        def bright(q, concrete=concrete):
            z = q[..., 1]
            return np.where(z > 2.2, 1.3, np.where(z > 0.3, concrete, 1.0))

        scan = SimpleNamespace(lights=lambda q, f=bright: 0.7 * f(q))
        sample = lambda q, f=bright: 130.0 * np.repeat(f(q)[:, None], 4, axis=1)  # noqa: E731
        got = _behind_a_walk(scan, sample, p, normal, grass)
        assert not got[90:].any() and (got[10:80] == want).all()


def test_a_corner_nearer_to_another_intersection_stays_as_that_one_left_it():
    from driftmaps.geometry.network import _nearer_to_others

    light, entrance = (np.zeros(2), 30.0), (np.array([24.0, 0.0]), 16.0)
    theirs = _nearer_to_others(0, [light, entrance])
    assert shapely.contains_xy(theirs, [14.0, 24.0, 30.0], [0.0, 10.0, -5.0]).all()
    assert not shapely.contains_xy(theirs, [10.0, 0.0, -24.0], [0.0, 20.0, 0.0]).any()
    assert _nearer_to_others(1, [light, entrance]).contains(shapely.Point(5.0, 0.0))
    assert _nearer_to_others(0, [light, (np.array([90.0, 0.0]), 30.0)]).is_empty
