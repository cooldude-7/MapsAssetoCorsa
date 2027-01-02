"""One whole line where there should be one (`geometry.line_tidy`), on made-up roads."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.geometry import line_tidy
from driftmaps.geometry.lanes import PaintLine
from driftmaps.geometry.line_tidy import (
    clear_of_islands,
    clear_of_lines,
    painted_runs,
    tidy_lines,
)

S = np.arange(0.0, 301.0)
SEG = S[:-1]


def dashes(a=0.0, b=300.0, phase=0.0) -> np.ndarray:
    return (SEG >= a) & (SEG < b) & ((SEG - phase) % 9.0 < 3.0)


def solid(a=0.0, b=300.0) -> np.ndarray:
    return (SEG >= a) & (SEG < b)


def white(at, keep, colour="white") -> PaintLine:
    offset = np.broadcast_to(np.asarray(at, float), S.shape).copy()
    return PaintLine(colour, offset, 0.12, keep, "lane")


def tidy(lines, half=7.0, curbed=True, oneway=1, nodes=()):
    n = len(S)
    return tidy_lines(lines, S, np.full(n, half), np.full(n, curbed), np.full(n, oneway), nodes)


def paint_at(lines, s: float) -> list[float]:
    k = int(s)
    return sorted(round(float(p.offset[k]), 2) for p in lines if p.keep[k - 5 : k + 5].any())


def test_good_lines_stay_as_they_are():
    lines = [white(0.0, dashes()), white(3.5, dashes()), white(-5.4, solid()),
             white(0.2, solid(), "green")]  # fmt: skip
    out = tidy(lines)
    assert len(out) == len(lines)
    for p, q in zip(lines, out, strict=True):
        assert np.array_equal(p.keep, q.keep) and np.array_equal(p.offset, q.offset)


def test_a_hidden_stretch_goes_on_but_not_across_a_junction():
    lines = [white(0.0, dashes(0, 120)), white(0.2, dashes(162, 300))]
    out = tidy(lines)
    for s in range(6, 294, 6):
        assert paint_at(out, s), s
    (run,) = painted_runs(np.any([p.keep for p in out], axis=0), S)
    assert run[1] - run[0] > 290
    share = np.mean(np.any([p.keep for p in out], axis=0)[120:162])
    assert 0.2 < share < 0.5  # broken like the rest
    assert not any(p.keep[125:155].any() for p in tidy(lines, nodes=[140.0]))


def test_a_long_gap_or_another_line_is_left_alone():
    far = [white(0.0, dashes(0, 100)), white(0.0, dashes(190, 300))]
    assert not any(p.keep[110:180].any() for p in tidy(far))
    aside = [white(0.0, dashes(0, 120)), white(3.0, dashes(160, 300))]
    assert not any(p.keep[126:155].any() for p in tidy(aside))


def test_the_gutter_is_no_second_line():
    gutter, bike = white(-6.4, solid()), white(-5.2, solid())
    assert paint_at(tidy([bike, gutter]), 150) == [-5.2]
    assert paint_at(tidy([bike, gutter], curbed=False), 150) == [-6.4, -5.2]
    assert paint_at(tidy([gutter]), 150) == [-6.4]  # the only one there: an edge line
    curb = white(np.where((S > 80) & (S < 100), -6.2, -6.8), solid())
    assert tidy([curb]) == []
    assert paint_at(tidy([curb], curbed=False), 150) == [-6.8]


def test_of_two_lines_on_each_other_the_one_that_goes_on_stays():
    out = tidy([white(0.0, dashes()), white(0.5, dashes(100, 160, 4.0))])
    for s in (50, 130, 250):
        assert paint_at(out, s) == [0.0]


def test_a_broken_line_has_no_solid_piece_except_before_a_junction():
    worn = dashes() | solid(108, 135)
    (p,) = tidy([white(0.0, worn)])
    assert 0.2 < p.keep[108:135].mean() < 0.5
    before_stop = dashes(0, 270) | solid(270, 300)
    (p,) = tidy([white(0.0, before_stop)])
    assert p.keep[272:].all()


def test_an_edge_line_is_solid():
    (p,) = tidy([white(-5.5, dashes())])  # 1.5 m from the curb: no lane beside it
    assert p.keep[:297].all()
    before = solid(0, 270) | dashes(270, 300)  # broken before a junction
    (p,) = tidy([white(-5.5, before)])
    assert np.array_equal(p.keep, before)
    (p,) = tidy([white(-4.0, dashes())])  # a lane line
    assert np.array_equal(p.keep, dashes())


def test_an_edge_line_carried_on_by_another_is_solid_too():
    first, then = dashes(0, 120), dashes(120, 150, phase=3.0)
    out = tidy([white(-5.5, first), white(-5.4, then), white(-5.5, dashes(150, 200))])
    keep = np.any([p.keep for p in out], axis=0)
    assert keep[:195].all()


def test_a_double_yellow_line_meets_a_single_one():
    pair = [white(at, solid(0, 145), "yellow") for at in (-0.12, 0.12)]
    out = tidy([*pair, white(-2.0, solid(150, 300), "yellow")], oneway=0)
    ends = [p.offset[145] for p in out if p.keep[100]]
    start = next(p.offset[150] for p in out if p.keep[200])
    assert abs(np.mean(ends) - start) < 0.1 and abs(abs(ends[0] - ends[1]) - 0.24) < 0.02
    assert all(np.abs(np.diff(p.offset))[p.keep].max() < 0.1 for p in out)


def test_a_double_yellow_line_goes_on_as_the_next_one():
    lines = [white(at, solid(0, 150), "yellow") for at in (-0.12, 0.12)]
    lines += [white(at, solid(150, 300), "yellow") for at in (-0.02, 0.22)]
    lines += [white(-1.5, dashes(152, 300))]  # beside it, not between
    out = [p for p in tidy(lines, oneway=0) if p.colour == "yellow"]
    end = sorted(float(p.offset[150]) for p in out if p.keep[100])
    start = sorted(float(p.offset[150]) for p in out if p.keep[200])
    assert np.allclose(end, start, atol=0.02) and np.allclose(np.diff(end), 0.24, atol=0.02)


def test_a_double_yellow_line_meets_a_single_one_beside_a_lane_line():
    pair = [white(at, solid(0, 145), "yellow") for at in (-0.12, 0.12)]
    lane = white(1.8, dashes(148, 300))  # nearer than the yellow line, on the other side
    out = tidy([*pair, white(-2.0, solid(148, 300), "yellow"), lane], oneway=0)
    yellow = [p for p in out if p.colour == "yellow"]
    ends = [p.offset[145] for p in yellow if p.keep[100]]
    assert abs(np.mean(ends) - next(p.offset[148] for p in yellow if p.keep[200])) < 0.1


def test_no_white_line_right_beside_the_yellow_one():
    yellow = white(1.7, solid(0, 300), "yellow")
    lane = white(2.4, solid(200, 215))  # 0.7 m: no lane fits between the two
    out = tidy([yellow, lane], oneway=0)
    assert [p.colour for p in out] == ["yellow"] and out[0].keep.all()


def test_a_worn_piece_of_a_solid_yellow_line_is_solid():
    worn = solid(0, 180) | dashes(180, 230)
    (p,) = tidy([white(0.0, worn, "yellow")], oneway=0)
    assert p.keep[:228].all() and not p.keep[232:].any()
    zone = solid(0, 100) | dashes(100, 200) | solid(200, 300)  # where passing is allowed
    (p,) = tidy([white(0.0, zone, "yellow")], oneway=0)
    assert np.array_equal(p.keep, zone)


def test_two_lines_meet_without_a_step():
    out = tidy([white(0.0, solid(0, 150)), white(1.0, solid(150, 300))])
    at = np.full(len(SEG), np.nan)
    for p in out:
        at[p.keep] = p.offset[:-1][p.keep]
    assert np.isfinite(at).all()
    assert np.abs(np.diff(at)).max() < 0.1
    assert at[0] == 0.0 and at[-1] == 1.0
    far = [white(0.0, solid(0, 150), c := "yellow"), white(2.0, solid(150, 300), c)]
    assert max(abs(p.offset[150] - 1.0) for p in tidy(far, oneway=0)) < 0.05


def test_a_line_keeps_to_the_asphalt_where_the_road_narrows():
    half = np.interp(S, [100, 150], [7.0, 6.2])
    n = len(S)
    line = white(-6.5, solid())
    (p,) = tidy_lines([line], S, half, np.zeros(n, bool), np.ones(n), ())
    assert p.keep.all() and p.offset[50] == -6.5
    assert (np.abs(p.offset) + 0.06 < half).all()
    assert tidy_lines([white(-7.8, solid())], S, half, np.ones(n, bool), np.ones(n), ()) == []


def test_no_scraps():
    assert tidy([white(1.0, solid(100, 105))]) == []
    arrows = white(0.0, solid(100, 103) | solid(112, 115))
    assert tidy([arrows]) == []
    assert tidy([white(0.0, dashes(100, 130))])


def test_lines_painted_by_another_part_of_the_road_are_not_painted_twice():
    xz = np.stack([S, 0 * S], axis=1)
    left = np.broadcast_to([0.0, -1.0], xz.shape)
    others = shapely.LineString([(100, -3.4), (200, -3.4)])
    near, far = white(3.0, solid()), white(0.0, solid())
    out = clear_of_lines([near, far], xz, left, others)
    assert paint_at(out, 150) == [0.0] and paint_at(out, 50) == [0.0, 3.0]
    assert clear_of_lines([near], xz, left, shapely.Polygon())[0] is near


def test_a_line_along_an_islands_curb_was_the_curb():
    xz = np.stack([S, 0 * S], axis=1)
    left = np.broadcast_to([0.0, -1.0], xz.shape)
    island = shapely.box(100, -6, 200, -3)
    curb = white(np.where(S % 40 < 20, 2.95, 2.8), solid(95, 205), "yellow")
    assert clear_of_islands([curb], S, xz, left, island) == []
    across = white(np.interp(S, [0, 300], [0.0, 6.0]), solid())  # runs onto the island at 150 m
    (p,) = clear_of_islands([across], S, xz, left, island)
    assert p.keep[:140].all() and not p.keep[155:195].any() and p.keep[205:].all()


def _centre(steps, n=301):
    """A double yellow line, 1 m stations; `steps`: (station, its offset from there on)."""
    s, off = np.arange(n, dtype=float), np.zeros(n)
    for at, v in steps:
        off[at:] = v
    keep = np.abs(np.diff(off)) < 0.3  # (as `paint_lines` leaves it: open at every step)
    return s, [PaintLine("yellow", off + g, 0.12, keep.copy(), "centre") for g in (0.12, -0.12)]


def _tidy_centre(steps, **kw):
    s, lines = _centre(steps)
    n = len(s)
    out = tidy_lines(lines, s, np.full(n, 8.0), np.ones(n, bool), np.zeros(n, int), **kw)
    return s, [p for p in out if p.colour == "yellow"]


def _slash(p):
    return (p.keep & (np.abs(np.diff(p.offset)) > 0.3)).any()


def test_the_yellow_line_moves_over_for_a_turn_lane_in_a_taper():
    # one turn lane's end and the next one's start, 16 m apart
    _, out = _tidy_centre([(140, -3.6), (200, 0.1), (216, 2.3)], nodes=[200.0], streets=[])
    assert len(out) == 2
    for p in out:
        assert p.keep.all() and np.abs(np.diff(p.offset)).max() < 0.2
    assert np.allclose(out[0].offset - out[1].offset, 0.24)  # still a double line
    assert abs(out[0].offset[170] + 3.48) < 0.05 and abs(out[0].offset[260] - 2.42) < 0.05


def test_a_turn_lane_ends_at_its_stop_line():
    # back to back at a junction: straight up to it on both sides, nothing painted across it
    _, out = _tidy_centre([(60, 2.7), (150, -3.9)], nodes=[150.0])
    for p in out:
        assert not _slash(p) and not p.keep[149]
        assert abs(p.offset[145] - 2.7) < 0.15 and abs(p.offset[155] + 3.9) < 0.15


def test_the_taper_passes_a_side_street_without_a_turn_lane():
    _, out = _tidy_centre([(150, 2.7)], nodes=[150.0])
    for p in out:
        assert p.keep.all() and np.abs(np.diff(p.offset)).max() < 0.2


def test_worn_paint_is_not_filled_in_across_a_step():
    s, lines = _centre([(150, 2.7)])
    line_tidy._solid_centre(lines, s)
    assert not any(_slash(p) for p in lines)


def test_a_lane_line_moves_aside_in_a_taper():
    s = np.arange(0.0, 200.0, 1.0)
    off = np.interp(s, [95.0, 100.0], [-3.2, -4.8])  # within 5 m
    line = PaintLine("white", off, 0.1, (s[:-1] % 9.0) < 3.0, "lane")
    (out,) = tidy_lines([line], s, np.full(200, 9.0), np.ones(200, bool), np.zeros(200))
    assert np.abs(np.diff(out.offset)).max() < 0.14
    assert abs(out.offset[60] + 3.2) < 1e-6 and abs(out.offset[140] + 4.8) < 1e-6
    assert 0.25 < out.keep.mean() < 0.45  # still dashes


def test_a_two_way_road_keeps_its_yellow_line_where_the_photo_shows_none():
    s = np.arange(0.0, 300.0, 1.0)
    n, mid = len(s), 0.5 * (s[:-1] + s[1:])
    yellow = lambda off, keep: PaintLine("yellow", np.full(n, off), 0.1, keep, "centre")  # noqa: E731
    rule = [yellow(0.0, (mid < 290))]
    seen = [yellow(0.4, mid < 100), yellow(1.4, (mid > 180) & (mid < 290))]
    crack = PaintLine("white", np.full(n, 1.8), 0.1, (mid > 110) & (mid < 130), "lane")
    lane = PaintLine("white", np.full(n, -3.6), 0.1, mid < 290, "lane")
    out = line_tidy.keep_centre([*seen, crack, lane], rule, s)
    added = [p for p in out if p.colour == "yellow"][2:]
    assert len(added) == 1 and added[0].keep.sum() == 80
    assert abs(added[0].offset[100] - 0.4) < 0.02 and abs(added[0].offset[180] - 1.4) < 0.02
    whites = [p for p in out if p.colour == "white"]
    assert len(whites) == 1 and whites[0].offset[0] == -3.6
    # An intersection's gap stays; a long one with a street in it does not.
    short = [yellow(0.0, mid < 100), yellow(0.0, (mid > 130) & (mid < 290))]
    assert len(line_tidy.keep_centre(short, rule, s, [115.0])) == 2
    assert len(line_tidy.keep_centre(short, rule, s, [200.0])) == 3
    assert len(line_tidy.keep_centre(seen, rule, s, [140.0])) == 3
    # Nothing is added where the rule has no yellow line (one way, a quiet street, a junction).
    assert len(line_tidy.keep_centre(seen, [], s)) == 2
    assert len(line_tidy.keep_centre(seen, [yellow(0.0, mid < 105)], s)) == 2


def test_the_kept_yellow_line_has_no_step_of_the_rule():
    s = np.arange(0.0, 200.0, 1.0)
    mid = 0.5 * (s[:-1] + s[1:])
    off = np.where(s < 60, 0.0, np.where(s < 191, 0.3, -4.0))
    rule = [PaintLine("yellow", off + d, 0.1, mid < 190, "centre") for d in (-0.12, 0.12)]
    out = line_tidy.keep_centre([], rule, s)
    assert len(out) == 2 and np.allclose(out[1].offset - out[0].offset, 0.24)
    assert np.abs(np.diff(out[0].offset))[out[0].keep].max() < 0.03


def test_a_lane_line_beside_a_median_is_white():
    """Two lanes arrive at the lights beside a median (from 20 m on to 35 m, the road's other
    half behind it): the line between them is white, up to the stop line, however yellow it
    looks. The yellow line along the median itself, and a double one, stay."""
    s = np.arange(0.0, 41.0)
    xz, left = np.stack([np.zeros(41), s], 1), np.tile([1.0, 0.0], (41, 1))
    median = shapely.box(-0.5, 20.0, 0.5, 35.0)

    def yellow(at):
        return PaintLine("yellow", np.full(41, at), 0.12, np.ones(40, bool), "centre")

    def after(*lines):
        return line_tidy.white_beside_medians(lines, s, xz, left, [median])

    first, last = after(yellow(3.6))
    assert (first.colour, last.colour) == ("yellow", "white")
    assert first.keep[:5].all() and not first.keep[6:].any()
    assert last.keep[6:].all() and not last.keep[:5].any()
    assert [p.colour for p in after(yellow(-3.6))][-1] == "white"
    assert [p.colour for p in after(yellow(0.8))] == ["yellow"]
    assert [p.colour for p in after(yellow(3.5), yellow(3.7))] == ["yellow", "yellow"]
    assert [p.colour for p in line_tidy.white_beside_medians([yellow(3.6)], s, xz, left, [])
            ] == ["yellow"]  # fmt: skip
