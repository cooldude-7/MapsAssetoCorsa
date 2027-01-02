"""Roads read from the aerial photo (`geometry.photo_road`) and what is made of it
(`geometry.road_fit`), on drawn strips and roads."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from scipy.ndimage import gaussian_filter

from driftmaps.geo.attributes import bike_lanes, road_width
from driftmaps.geometry.lanes import PaintLine, RoadLanes, road_lanes, way_lanes
from driftmaps.geometry.photo_road import (
    ROW_M,
    RoadRead,
    Track,
    offsets,
    read_crosswalk,
    read_strip,
)
from driftmaps.geometry.road_fit import (
    PhotoRoads,
    RoadFit,
    _along_yellow,
    _apart,
    _beside_green,
    _calm,
    _go_on,
    _hold,
    _inherit,
    _lane_beside,
    _middle_lane,
    _no_arrows,
    _no_curbs,
    _no_stubs,
    _one_centre,
    _open_out,
    _painted,
    _steady_beyond,
    _to_curb,
    _together,
    _travelled,
    _turn_lane,
    _unbuilt,
    _uncrossed,
    _zones,
    apply_layout,
    fit_road,
    merge_lines,
)

ASPHALT = (112, 112, 114, 118)
GRASS = (92, 104, 78, 190)
CONCRETE = (182, 178, 168, 182)
WHITE = (225, 225, 225, 225)
YELLOW = (150, 136, 96, 150)  # one worn line; a double one reads twice as strong
GREEN = (128, 172, 132, 150)
LENGTH_M = 300.0


def strip(left=6.5, right=6.5, lines=(), curb=0.5, seed=1):
    """A road drawn as the photo shows it: rows every 0.5 m, columns every 0.1 m; `lines`:
    (colour, offset, width, dash period or 0)."""
    rows = np.arange(0.0, LENGTH_M, ROW_M)
    off = offsets()
    px = np.empty((len(rows), len(off), 4))
    px[:] = GRASS
    px[:, (off < left) & (off > -right)] = CONCRETE
    px[:, (off < left - curb) & (off > -right + curb)] = ASPHALT
    for colour, at, width, dash in lines:
        on = np.ones(len(rows), bool) if not dash else (rows % dash) < dash / 3
        px[np.ix_(on, np.abs(off - at) <= width / 2)] = colour
    rng = np.random.default_rng(seed)
    px = gaussian_filter(px, (0.3, 1.0, 0)) + rng.normal(0, 2.0, px.shape)
    return rows, px


def fitted(lines, *, oneway=0, half=4.0, curbed=True, **kw):
    rows, px = strip(lines=lines, **kw)
    s = np.arange(0.0, LENGTH_M, 2.0)
    n = len(s)
    read = read_strip(rows, px)
    return s, fit_road(read, s, np.full(n, half), curbed=np.full(n, curbed),
                       oneway=np.full(n, oneway), clear=np.ones(n, bool),
                       highway=["tertiary"] * n)  # fmt: skip


COLLECTOR = ((YELLOW, 0.0, 0.15, 0), (WHITE, 3.4, 0.12, 0), (WHITE, -3.4, 0.12, 0))


def near(fit, colour):
    k = len(fit.half) // 2
    return sorted(float(p.offset[k]) for p in fit.lines if p.colour == colour and p.keep[k])


def test_strip_edges_and_lines():
    rows, px = strip(lines=COLLECTOR)
    read = read_strip(rows, px)
    assert np.nanmedian(read.left) == pytest.approx(6.5, abs=0.3)
    assert np.nanmedian(read.right) == pytest.approx(6.5, abs=0.3)
    got = {(t.colour, round(float(np.nanmedian(t.offset)))) for t in read.tracks}
    assert {(c, o) for c, o in got if abs(o) < 5} == {("yellow", 0), ("white", 3), ("white", -3)}


def test_bare_asphalt_has_no_lines():
    s, fit = fitted(())
    assert fit.lines == [] and fit.measured[len(s) // 2]


def test_collector_with_bike_lanes_gets_its_real_width_and_lines():
    s, fit = fitted(COLLECTOR)
    k = len(s) // 2
    assert fit.measured[k] and fit.use[k]
    assert fit.half[k] == pytest.approx(6.0, abs=0.3)  # the gutter and curb are not asphalt
    assert near(fit, "yellow") == pytest.approx([0.0], abs=0.15)
    assert near(fit, "white") == pytest.approx([-3.4, 3.4], abs=0.15)
    # The cars drive between the white lines.
    assert fit.hi[k] == pytest.approx(3.4, abs=0.2) and fit.lo[k] == pytest.approx(-3.4, abs=0.2)
    assert (fit.n_right[k], fit.n_left[k]) == (1, 1)


def test_road_beside_the_mapped_line_is_moved():
    _, fit = fitted([(c, o + 1.0, w, d) for c, o, w, d in COLLECTOR], left=7.5, right=5.5)
    k = len(fit.half) // 2
    assert fit.shift[k] == pytest.approx(1.0, abs=0.3)
    assert near(fit, "yellow") == pytest.approx([0.0], abs=0.35)  # beside the moved middle


def test_half_a_road_is_no_road():
    """The map 5 m beside the road: its near half and the verge looked like a road whose yellow
    line ran along the curb."""
    _, fit = fitted([(c, o - 3.4, w, d) for c, o, w, d in COLLECTOR[:1]], left=5.0, right=4.6)
    k = len(fit.half) // 2
    assert not fit.use[k] and not fit.measured[k]
    assert fit.half[k] == pytest.approx(4.0) and fit.shift[k] == pytest.approx(0.0)


def test_dashed_lane_line_stays_dashed():
    lines = (*COLLECTOR[:1], (WHITE, 3.3, 0.12, 9.0), (WHITE, -3.3, 0.12, 9.0))
    _, fit = fitted(lines, left=7.2, right=7.2, half=6.5)
    kept = [p.keep.mean() for p in fit.lines if p.colour == "white"]
    assert len(kept) >= 2 and max(kept) < 0.8


def test_nothing_to_see_keeps_the_rule():
    rows, px = strip(lines=COLLECTOR)
    px[:] = np.nan
    s = np.arange(0.0, LENGTH_M, 2.0)
    n = len(s)
    yes = np.ones(n, bool)
    fit = fit_road(read_strip(rows, px), s, np.full(n, 4.0), curbed=yes, clear=yes,
                   oneway=np.zeros(n), highway=["tertiary"] * n)  # fmt: skip
    assert not fit.measured.any() and not fit.use.any()
    assert np.allclose(fit.half, 4.0) and np.allclose(fit.shift, 0.0)


def test_photo_older_than_a_divided_road_is_no_witness():
    """A yellow line in the middle of what is mapped as a one-way carriageway: the photo shows
    the two-way road that was there before."""
    _, fit = fitted(COLLECTOR, oneway=1)
    assert not fit.use.any()
    assert np.allclose(fit.half, 4.0, atol=0.05)


def test_building_site_is_no_witness():
    """Gravel and tyre tracks where the map has a divided road: neither width nor lines."""
    lines = ((WHITE, 1.8, 0.12, 9.0), (WHITE, -1.8, 0.12, 0))
    _, road = fitted(lines, oneway=1, half=4.0, left=6.0, right=6.0)
    assert road.use.any() and road.half.max() > 5.0
    rows, px = strip(lines=lines, left=6.0, right=6.0)
    dust = gaussian_filter(np.random.default_rng(5).normal(0, 1, px.shape[:2]), (1.0, 2.0))
    px = px + (dust / dust.std() * 9.0)[..., None]
    s = np.arange(0.0, LENGTH_M, 2.0)
    n, yes = len(s), np.ones(len(s), bool)
    site = fit_road(read_strip(rows, px), s, np.full(n, 4.0), curbed=yes, clear=yes,
                    oneway=np.ones(n), highway=["secondary"] * n)  # fmt: skip
    assert not site.use.any() and np.allclose(site.half, 4.0, atol=0.01)


def test_green_bike_lane():
    _, fit = fitted((*COLLECTOR, (GREEN, -4.7, 1.5, 0)))
    green = [p for p in fit.lines if p.colour == "green"]
    assert len(green) == 1
    assert np.median(green[0].offset) == pytest.approx(-4.7, abs=0.25)
    assert 1.0 <= green[0].width <= 2.0


def test_flipped_and_part():
    s, fit = fitted([(YELLOW, 1.0, 0.15, 0), (WHITE, 4.2, 0.12, 0), (WHITE, -3.0, 0.12, 0)])
    k = len(s) // 2
    back = fit.flipped()
    assert np.allclose(back.flipped().shift, fit.shift)
    assert np.allclose(back.half[::-1], fit.half) and np.allclose(back.shift[::-1], -fit.shift)
    assert near(back, "yellow") == pytest.approx([-v for v in near(fit, "yellow")], abs=0.15)
    part = fit.part(k - 20, k + 20)
    assert len(part.half) == 41 and all(len(p.keep) == 40 for p in part.lines)


def test_centre_at():
    _, fit = fitted(COLLECTOR)
    n, at = fit.centre_at(-1)
    assert n == 1 and abs(at) < 0.2
    fit.use[:] = False
    assert fit.centre_at(-1) is None


def test_merge_lines_takes_the_photo_only_where_it_is_a_witness():
    s, fit = fitted(COLLECTOR)
    n = len(s)
    fit.use[: n // 2] = False
    rule = [PaintLine("yellow", np.full(n, 0.3), 0.1, np.ones(n - 1, bool), "centre")]
    got = merge_lines(rule, fit)
    first = [p for p in got if p.keep[: n // 2 - 2].any()]
    last = [p for p in got if p.keep[n // 2 + 2 :].any()]
    assert len(first) == 1 and first[0].offset[0] == pytest.approx(0.3)
    assert len(last) == 3
    assert merge_lines(rule, None) == rule


def test_layout_uses_the_travelled_way():
    s, fit = fitted(COLLECTOR)
    n = len(s)
    one = np.ones(n, np.int64)
    layout = RoadLanes(one, one, np.full(n, 6.0), np.zeros(n), np.full(n, 6.0),
                       [()] * n, [()] * n, np.zeros(n, bool))  # fmt: skip
    got = apply_layout(layout, fit)
    lo, hi = got.span(n // 2, True)
    assert lo == pytest.approx(-3.4, abs=0.2) and hi == pytest.approx(0.0, abs=0.2)
    assert layout.span(n // 2, True) == (-6.0, 0.0)
    assert apply_layout(layout, None) is layout


def test_country_road_dashed_yellow_and_edge_lines():
    lines = ((YELLOW, 0.0, 0.15, 9.0), (WHITE, 3.0, 0.12, 0), (WHITE, -3.0, 0.12, 0))
    _, fit = fitted(lines, left=4.0, right=4.0, curb=0.0, half=3.6, curbed=False)
    yellow = [p for p in fit.lines if p.colour == "yellow"]
    assert len(yellow) == 1 and 0.15 < yellow[0].keep.mean() < 0.6  # dashed, and single
    assert near(fit, "white") == pytest.approx([-3.0, 3.0], abs=0.25)


def test_only_the_middle_line_is_yellow_on_a_country_road():
    """A warm stretch of the white edge line reads as yellow: it is no second centre line."""
    lines = ((YELLOW, 0.0, 0.15, 0), (YELLOW, 3.0, 0.15, 0), (WHITE, -3.0, 0.12, 0))
    _, fit = fitted(lines, left=4.0, right=4.0, curb=0.0, half=3.6, curbed=False)
    assert near(fit, "yellow") and max(abs(v) for v in near(fit, "yellow")) < 0.5


def test_a_clear_edge_line_vouches_for_the_other():
    lines = ((YELLOW, 0.0, 0.15, 0), (WHITE, 3.0, 0.15, 0))
    _, fit = fitted(lines, left=4.0, right=4.0, curb=0.0, half=3.6, curbed=False)
    assert near(fit, "white") == pytest.approx([-3.0, 3.0], abs=0.3)


def test_wear_between_wheel_tracks_is_no_line():
    wear = tuple(a + (w - a) * 0.17 for a, w in zip(ASPHALT, WHITE, strict=True))
    lines = ((YELLOW, 4.6, 0.15, 0), (WHITE, 1.6, 0.15, 0), (wear, 0.0, 0.2, 0),
             (WHITE, -1.6, 0.15, 0), (wear, -3.6, 0.2, 0))  # fmt: skip
    _, fit = fitted(lines, left=5.6, right=5.6)
    assert near(fit, "white") == pytest.approx([-1.6, 1.6], abs=0.25)


def test_outer_line_of_a_buffered_bike_lane_beside_the_gutter():
    twins = ((WHITE, 5.8, 0.15, 0), (WHITE, 4.2, 0.15, 0), (YELLOW, 0.0, 0.15, 0))
    _, fit = fitted(twins)
    found = near(fit, "white")
    assert len(found) == 2 and found[1] - found[0] == pytest.approx(1.4, abs=0.35)
    _, fit = fitted((twins[0], twins[2]))  # alone it is the gutter
    assert not near(fit, "white")


def test_never_three_lines_side_by_side():
    n = 200
    rows = np.ones(n, bool)
    a, b, c = (Track("white", np.full(n, o), rows, rows.astype(np.int8), h)
               for o, h in ((5.0, 0.12), (3.7, 0.12), (4.2, 0.10)))  # fmt: skip
    assert [t.offset[0] for t in _apart([a, b, c])] == [5.0, 3.7]


def test_unpainted_country_road_gets_no_edge_lines():
    _, fit = fitted((), left=3.6, right=3.6, curb=0.0, half=3.4, curbed=False)
    assert fit.lines == []


def test_one_hidden_edge_keeps_the_width():
    rows, px = strip(lines=COLLECTOR)
    px[(rows > 130) & (rows < 170)] = np.where(  # a tree over the left side
        (offsets() > 1.0)[None, :, None], np.nan, px[(rows > 130) & (rows < 170)])  # fmt: skip
    s = np.arange(0.0, LENGTH_M, 2.0)
    n, yes = len(s), np.ones(len(s), bool)
    fit = fit_road(read_strip(rows, px), s, np.full(n, 4.0), curbed=yes, clear=yes,
                   oneway=np.zeros(n), highway=["tertiary"] * n)  # fmt: skip
    assert np.allclose(fit.half[60:90], 6.0, atol=0.5)  # (the rule alone: 4.0)
    assert np.allclose(fit.shift[60:90], 0.0, atol=0.45)


def test_nothing_is_painted_past_the_edge():
    _, fit = fitted(COLLECTOR)
    fit.half = np.full(len(fit.half), 2.9)  # (a junction made the road narrower)
    assert {p.colour for p in merge_lines([], fit)} == {"yellow"}


def test_green_lane_starts_at_its_white_line():
    n = 10
    keep = np.ones(n - 1, bool)
    green = PaintLine("green", np.full(n, -4.6), 1.6, keep, "lane")
    line = PaintLine("white", np.full(n, -3.9), 0.1, keep, "lane")
    got = _beside_green([line], [green])
    g = got[-1]
    assert got[0].keep.all() and g.width == pytest.approx(1.43, abs=0.02)
    assert g.offset[0] - g.width / 2 == pytest.approx(-5.4, abs=0.01)  # its curb side stays
    middle = PaintLine("white", np.full(n, -4.7), 0.1, keep, "lane")
    assert not _beside_green([middle], [green])[0].keep.any()


def _piece(x0, x1, z0=0.0, z1=0.0, half=4.0, measured=False):
    x = np.arange(x0, x1 + 0.1, 2.0)
    xz = np.stack([x, np.linspace(z0, z1, len(x))], axis=1)
    t = np.gradient(xz, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz, axis=0), axis=1))])
    fit = RoadFit(np.full(len(x), half), np.zeros(len(x)), np.full(len(x), measured),
                  np.zeros(len(x), bool))  # fmt: skip
    return (s, xz, t, np.stack([t[:, 1], -t[:, 0]], axis=1)), fit


def test_a_short_piece_goes_on_as_its_street():
    pieces = [_piece(0, 100, half=6.0, measured=True), _piece(100, 112)]
    geo, fits = [g for g, _ in pieces], [f for _, f in pieces]
    fits[0].shift[:] = 1.0
    _inherit(fits, geo, {7: [(0, -1), (1, 0)]})
    assert np.allclose(fits[1].half, 6.0) and np.allclose(fits[1].shift, 1.0)


def test_curbs_run_straight_past_an_island():
    street, a = _piece(0, 100, half=6.0), _piece(100, 200, z1=6.0, half=2.5)
    geo, fits = [street[0], a[0]], [street[1], a[1]]
    _open_out(fits, geo, (0, -1), (1, 0))
    assert fits[1].half[0] == pytest.approx(6.0, abs=0.1)
    k = 10  # 20 m on, 1.2 m aside
    assert fits[1].half[k] + a[0][1][k, 1] == pytest.approx(6.0, abs=0.1)
    assert fits[1].half[-1] == 2.5


# ---------------------------------------------------------------------------- medians, crosswalks


class Ground:
    """A photo with one colour per place: `paint(x, z)` -> RGB + NIR (0-255)."""

    def __init__(self, paint):
        self.paint = paint

    def sample_at(self, q, res):
        return np.asarray(self.paint(q[:, 0], q[:, 1]), float)


def where(cond, a, b):
    return np.where(cond[:, None], np.array(a, float), np.array(b, float))


@pytest.mark.parametrize(
    ("surface", "want"), [(CONCRETE, {"raised_concrete"}), (GRASS, {"raised_grass"})]
)
def test_median_surface_from_the_photo(surface, want):
    poly = shapely.box(0, 0, 60, 3)
    photo = PhotoRoads(Ground(lambda x, z: where(x > -1, surface, ASPHALT)))
    got = photo.median_parts(poly, "raised_grass")
    assert {k for _, k in got} == want
    assert sum(p.area for p, _ in got) == pytest.approx(poly.area, rel=0.01)


def test_median_grass_with_a_concrete_nose():
    poly = shapely.box(0, 0, 90, 4)
    photo = PhotoRoads(Ground(lambda x, z: where(x > 60, CONCRETE, GRASS)))
    got = photo.median_parts(poly, "raised_grass")
    assert {k for _, k in got} == {"raised_grass", "raised_concrete"}
    nose = sum(p.area for p, k in got if k == "raised_concrete")
    assert nose == pytest.approx(120, rel=0.2)
    assert sum(p.area for p, _ in got) == pytest.approx(poly.area, rel=0.02)


def _mouth(draw):
    t, a = np.arange(0, 21, 0.1), np.arange(0, 12, 0.1)
    px = np.empty((len(t), len(a), 4))
    px[:] = ASPHALT
    draw(px, t, a)
    rng = np.random.default_rng(3)
    return gaussian_filter(px, (1.0, 1.0, 0)) + rng.normal(0, 2.0, px.shape)


def test_a_crosswalk_from_an_island_to_the_far_corner_leans_a_lot():
    """Its two lines lie 26 degrees off square to the street."""
    from driftmaps.geometry.photo_road import read_mouth

    def draw(px, t, a):
        for at in (8.0, 11.0):
            px[np.abs(t[:, None] - 0.49 * (a[None] - 6.0) - at) < 0.13] = WHITE

    read = read_mouth(_mouth(draw))
    assert read.kind == "lines" and read.lean == pytest.approx(0.49, abs=0.04)
    assert read.at == pytest.approx(9.5, abs=0.4)


def test_crosswalk_bars_and_lines():
    def ladder(px, t, a):
        px[np.ix_((t > 8) & (t < 11), (a % 1.1) < 0.5)] = WHITE

    def lines(px, t, a):
        for at in (8.0, 11.0):
            px[np.abs(t - at) < 0.12] = WHITE

    kind, at, _ = read_crosswalk(_mouth(ladder))
    assert kind == "ladder" and at == pytest.approx(9.5, abs=0.8)
    kind, at, _ = read_crosswalk(_mouth(lines))
    assert kind == "lines" and at == pytest.approx(9.5, abs=0.4)
    assert read_crosswalk(_mouth(lambda px, t, a: None))[0] is None


def test_worn_bars_half_under_a_car_are_a_crosswalk_and_two_bicycle_signs_are_none():
    from driftmaps.geometry.photo_road import read_mouth

    worn = np.array(ASPHALT, float) + 0.32 * (np.array(WHITE, float) - ASPHALT)

    def bars(px, t, a):
        px[np.ix_((t > 5) & (t < 8), (a % 1.2) < 0.6)] = worn
        px[np.ix_((t > 4) & (t < 9), a > 6.8)] = ASPHALT  # (a car and its shadow)

    def signs(px, t, a):  # 1.9 m apart, as wide as they are far from one another
        px[np.ix_((t > 13) & (t < 16.5), (a % 1.9) < 0.95)] = 0.9 * worn + 0.1 * np.array(ASPHALT)

    got = read_mouth(_mouth(bars))
    assert got.kind == "ladder" and got.at == pytest.approx(6.5, abs=0.5)
    assert read_mouth(_mouth(signs)).kind is None


def test_stop_line_and_lane_lines_are_no_crosswalk():
    def approach(px, t, a):
        px[(t > 12) & (t < 12.5)] = WHITE
        for at in (3.0, 6.5, 9.5):
            px[np.ix_(t > 12, np.abs(a - at) < 0.08)] = WHITE

    assert read_crosswalk(_mouth(approach))[0] is None


# -------------------------------------------------------------------------- mapped bike lanes


def test_bike_lane_tags_widen_the_road_and_get_their_line():
    tags = {"highway": "tertiary", "cycleway:both": "lane"}
    assert bike_lanes(tags) == (True, True)
    assert bike_lanes({"highway": "tertiary", "cycleway:right": "lane"}) == (False, True)
    assert bike_lanes({"highway": "tertiary", "cycleway": "separate"}) == (False, False)
    assert road_width(tags, "tertiary") > road_width({"highway": "tertiary"}, "tertiary") + 2
    n = 50
    layout = road_lanes(np.full(n, 5.1), [way_lanes(tags, 1)] * n)
    lo, hi = layout.span(n // 2, True)
    assert lo == pytest.approx(-3.5, abs=0.2) and hi == pytest.approx(0.0, abs=0.01)


def _left(xz):
    t = np.gradient(xz, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    return np.stack([t[:, 1], -t[:, 0]], axis=1)


def test_a_map_point_beside_the_road_does_not_bend_a_straight_street():
    from driftmaps.geometry.road_fit import straighten

    x = np.arange(0.0, 301.0)
    for off in (0.35, -0.35):
        xz = np.stack([x, np.interp(x, [0, 130, 150, 175, 300], [0, 0, off, 0, 0])], axis=1)
        new = xz + _left(xz) * straighten(xz, _left(xz))[:, None]
        assert np.abs(np.diff(new[:, 1], 2)).max() < 0.35 * np.abs(np.diff(xz[:, 1], 2)).max()
        assert np.abs(new[:, 1]).max() < 0.23
        assert np.allclose(new[[0, -1]], xz[[0, -1]])


@pytest.mark.parametrize("radius", [12.0, 40.0, 150.0])
def test_real_bends_stay_where_they_are(radius):
    from driftmaps.geometry.road_fit import straighten

    a = np.arange(0.0, 0.5 * np.pi, 1.0 / radius)
    arc = np.stack([radius * np.sin(a), radius * (1 - np.cos(a))], axis=1)
    before = np.stack([np.arange(-80.0, 0.0), np.zeros(80)], axis=1)
    after = np.stack([np.full(80, radius), arc[-1, 1] + np.arange(1.0, 81.0)], axis=1)
    xz = np.concatenate([before, arc, after])
    assert np.abs(straighten(xz, _left(xz))).max() < 0.6  # where the bend starts at once
    assert np.abs(straighten(arc, _left(arc))).max() < 0.1


ROWS = 400  # 200 m


def line(offset, a=0, b=ROWS, *, style=1, height=0.1, colour="white", dash=None) -> Track:
    """A track on the rows a..b of 200 m of road."""
    on = (np.arange(ROWS) >= a) & (np.arange(ROWS) < b)
    off = np.where(on, np.broadcast_to(np.asarray(offset, float), ROWS), np.nan)
    return Track(colour, off, on, np.where(on, style, 0).astype(np.int8), height, 0.12, dash)


def test_lines_never_cross():
    """A track that hops from one lane's dashes to the next one's crosses a real line."""
    ramp = np.clip((np.arange(ROWS) - 150) / 60.0, 0, 1) * 3.6
    tracks = [line(3.4), line(1.6), line(-0.4 + ramp, style=2, height=0.06)]
    out = _uncrossed(tracks)
    assert sum(len(t.rows) for t in out[:3]) >= 2 * ROWS
    for i, a in enumerate(out):
        for b in out[:i]:
            d = a.offset - b.offset
            d = d[np.isfinite(d)]
            assert (d > 0.2).all() or (d < -0.2).all()


def test_the_yellow_line_stays_whole_beside_a_false_white_one():
    bay = np.clip((np.arange(ROWS) - 100) / 80.0, 0, 1) * 3.3
    out = _uncrossed([line(1.0, height=0.12), line(-1.0 + bay, colour="yellow", height=0.05)], True)
    yellow = [t for t in out if t.colour == "yellow"]
    assert len(yellow) == 1 and len(yellow[0].rows) == ROWS


def test_a_few_solid_metres_in_a_dashed_line_are_none():
    t = line(0.0, style=2)
    t.style[200:212] = 1  # a car
    _calm(t)
    assert (t.style == 2).all()
    t.style[300:] = 1  # solid on the way to the junction
    _calm(t)
    assert (t.style[300:] == 1).all()


def test_the_road_keeps_its_width_and_lines_up_to_the_lights():
    """Cars waiting at a signal hide the last 50 m: the road does not narrow there, and its
    lines do not change to the rules' lanes."""
    m = np.full(ROWS, 7.0)
    m[300:] = np.nan
    assert _hold(m, np.zeros(ROWS, bool)) == pytest.approx(np.full(ROWS, 7.0))
    use = np.arange(ROWS) < 300
    tracks = [line(1.8, 0, 300), line(-1.8, 0, 300)]
    out = _go_on(tracks, use, np.ones(ROWS, bool), np.zeros(ROWS))
    assert out.all()
    for t, o in zip(tracks, (1.8, -1.8), strict=True):
        assert t.offset == pytest.approx(np.full(ROWS, o), abs=0.05) and (t.style > 0).all()


def test_all_lines_swinging_together_is_the_road():
    swing = 1.5 * np.exp(-(((np.arange(ROWS) - 200) / 40.0) ** 2))
    mid = np.zeros(ROWS)
    both = _together([line(1.8 + swing), line(-1.8 + swing)], mid)
    assert np.ptp((swing - both)[20:-20]) < 0.75 * np.ptp(swing)
    bay = np.clip((np.arange(ROWS) - 150) / 80.0, 0, 1) * 3.3  # one line moves over: a turn bay
    assert np.abs(_together([line(1.8), line(-1.8 + bay)], mid)).max() < 0.1


def test_scraps_of_line_go_and_a_line_that_continues_stays():
    s = np.arange(0.0, 200.0, 2.0)
    k = np.arange(len(s) - 1)

    def piece(o, a, b):
        return PaintLine("white", np.full(len(s), o), 0.1, (k >= a) & (k < b), "lane")

    out = _no_stubs([piece(1.0, 0, 40), piece(1.0, 42, 45), piece(-2.0, 60, 63)], s)
    assert [p.offset[0] for p in out] == [1.0, 1.0]


def test_the_rules_lines_lead_into_the_photos():
    s, fit = fitted(COLLECTOR)
    n = len(s)
    fit.use[: n // 2] = False
    seen = near(fit, "yellow")[0]
    rule = [PaintLine("yellow", np.full(n, seen + 0.9), 0.1, np.ones(n - 1, bool), "centre")]
    out = [p for p in merge_lines(rule, fit) if p.colour == "yellow"]
    path = np.full(n, np.nan)
    for p in out:
        i = np.flatnonzero(p.keep)
        path[i] = np.asarray(p.offset)[i]
    assert path[0] == pytest.approx(seen + 0.9)
    assert np.nanmax(np.abs(np.diff(path))) < 0.15  # no step where the photo takes over


def test_only_long_regular_lines_show_a_road_in_use():
    assert _painted([line(0.0)]).all()
    assert not _painted([line(0.0, 0, 60)]).any()  # too short
    assert not _painted([line(0.0, height=0.03)]).any()  # too faint: tyre tracks


def test_rough_ground_without_any_line_is_a_building_site():
    s = np.arange(0.0, 400.0, 0.5)
    read = SimpleNamespace(s=s, rough=np.full(len(s), 0.02), tracks=[],
                           outside_left=None, outside_right=None)  # fmt: skip
    assert _unbuilt(read).shape == s.shape and _unbuilt(read).all()


def test_arrows_stand_between_the_painted_lines():
    n = 40
    at = [PaintLine("white", np.full(n, o), 0.1, np.ones(n - 1, bool), "lane") for o in (1.0, -2.2)]
    three = road_lanes(np.full(n, 5.4), [way_lanes({"oneway": "yes", "lanes": "3"}, True)] * n)
    assert three.lane_middles(20, True) == three.lane_centres(20, True)
    three.lines = at
    assert three.lane_middles(20, True) == pytest.approx([3.2, -0.6, -3.8])
    three.lines = [PaintLine("white", np.full(n, 0.1), 0.1, np.ones(n - 1, bool), "lane")]
    assert np.isnan(three.lane_middles(20, True)[1])  # a line runs there: no arrow
    three.lines = [PaintLine("white", np.full(n, 2.9), 0.1, np.ones(n - 1, bool), "lane")]
    assert three.lane_middles(20, True)[0] == pytest.approx(4.15)  # a narrow turn lane


def test_no_line_down_the_middle_of_a_lane():
    """A long clear mark that wanders from one lane line to the next is wear, not paint."""
    drift = 1.6 - (np.arange(ROWS) - 200) / 200.0
    out = _uncrossed([line(3.0, height=0.12), line(-0.6, style=2, height=0.12), line(-4.1),
                      line(drift, 200, 330, height=0.13)])  # fmt: skip
    assert len(out) == 3
    # The two lines of a buffered bike lane beside a lane both stay.
    assert len(_uncrossed([line(3.0), line(-0.4), line(-1.1)])) == 3


def test_a_queue_of_cars_between_lane_lines_is_no_building_site():
    s = np.arange(0.0, 200.0, 0.5)
    lanes = [line(o, style=2, height=0.12, dash=9.0) for o in (1.8, -1.8)]
    read = SimpleNamespace(s=s, rough=np.full(len(s), 0.02), tracks=lanes,
                           outside_left=None, outside_right=None)  # fmt: skip
    assert not _unbuilt(read).any()
    read.rough = np.full(len(s), 0.03)  # gravel, whatever is drawn on it
    assert _unbuilt(read).all()


def test_the_faint_line_of_a_centre_turn_lane():
    clear, faint = line(1.7, colour="yellow", height=0.04), line(-1.7, colour="yellow", height=0.02)
    assert _turn_lane(faint, [clear, faint])
    assert not _turn_lane(faint, [faint])  # alone it is a seam
    dashes = line(-1.7, colour="yellow", style=2, height=0.02)
    assert not _turn_lane(dashes, [clear, dashes])


def test_a_lane_lies_between_the_outer_yellow_line_and_a_hidden_edge():
    one = np.zeros(ROWS, bool)
    lines = [line(1.7, colour="yellow"), line(-1.7, colour="yellow"), line(-5.2)]
    assert _lane_beside(lines, one, -1)[200] == pytest.approx(5.6)
    assert _lane_beside(lines, one, 1)[200] == pytest.approx(1.7 + 2.55 + 0.4)
    assert np.isnan(_lane_beside(lines, ~one, 1)).all()  # one-way: yellow is its edge


class StreetGround(Ground):
    """A street with a yellow centre line at z = 6 along x, 12 m wide, in the grass."""

    def __init__(self):
        def draw(x, z):
            d = np.abs(z - 6.0)
            px = np.where((d < 5.5)[:, None], ASPHALT, where(d < 6.0, CONCRETE, GRASS))
            px = np.where((d < 0.15)[:, None], YELLOW, px)
            return px + np.random.default_rng(2).normal(0, 2.0, px.shape)

        super().__init__(draw)

    def prefetch(self, xz, res):
        pass


@pytest.mark.parametrize("taken", [False, True])
def test_a_road_far_beside_the_maps_line_is_found_by_its_yellow_line(taken):
    x = np.arange(0.0, 300.0, 1.0)
    xz = np.stack([x, np.zeros(len(x))], axis=1)
    n, left = len(x), np.tile([0.0, 1.0], (len(x), 1))
    photo = PhotoRoads(StreetGround())
    if taken:  # the map has another road there: that is the one the photo shows
        photo.roads = np.stack([x, np.full(n, 6.0)], axis=1)
    fit = photo.read(x, xz, left, np.full(n, 4.0), np.ones(n, bool), np.zeros(n),
                     np.ones(n, bool), ["tertiary"] * n)  # fmt: skip
    mid = slice(60, 240)
    if taken:
        assert np.abs(fit.shift[mid]).max() < 4.5
    else:
        assert np.allclose(fit.shift[mid], 6.0, atol=0.5) and fit.measured[mid].all()
        assert np.allclose(fit.half[mid], 5.5, atol=0.6)


def test_a_sidewalks_edge_is_no_lane():
    n = ROWS
    s = np.arange(n) * 0.5
    fit = RoadFit(np.full(n, 4.9), np.zeros(n), np.ones(n, bool), np.ones(n, bool), [])
    tracks = [line(-0.9, colour="yellow"), line(-7.7), line(-10.7)]
    _travelled(fit, tracks, s, s, np.zeros(n))
    assert (fit.n_right == 1).all() and (fit.n_left == 1).all()


def test_lanes_go_on_past_the_buffer_of_a_turn_lane():
    """A left-turn lane, 1.4 m of hatching, three lanes and a bike lane, from the median."""
    lines = [(3.4, 1), (4.8, 1), (8.3, 2), (11.8, 2), (15.3, 1)]
    assert _zones(0.0, lines, 17.0) == (4, 15.3)
    assert _zones(0.0, [(3.4, 1), (4.8, 1)], 6.4) == (1, 3.4)  # a buffered bike lane


def test_the_pale_edge_of_a_curb_is_no_white_line():
    r = np.arange(ROWS) * ROW_M
    # 120 m along the edge of the sidewalk, the rest just inside the curb.
    edge, lane = line(np.where(r < 120.0, 6.5, 4.5)), line(-4.3)  # (a real edge line)
    _no_curbs([edge, lane], r, np.full(ROWS, 5.0), np.zeros(ROWS))
    assert not edge.style[r > 120.0].any()
    assert (lane.style == 1).all()


def test_turn_arrows_one_behind_the_other_are_no_line():
    n = 101
    fit = RoadFit(np.full(n, 5.0), np.zeros(n), np.ones(n, bool), np.ones(n, bool), [])

    def left(offs, one):
        lines = [PaintLine("white", np.full(n, o), 0.1, np.ones(n - 1, bool), "lane") for o in offs]
        return [float(p.offset[0]) for p in _no_arrows(lines, fit, np.full(n, one))]

    assert left([3.4, 1.7, -1.7], True) == [1.7, -1.7]  # down the middle of the left lane
    assert left([3.4, 1.7, -1.7], False) == [3.4, 1.7, -1.7]  # two ways: may be a bike lane
    assert left([1.7, -1.7, -3.4], True) == [1.7, -1.7, -3.4]  # beside the other curb too


def test_a_middle_turn_lane_goes_on_past_a_side_street():
    s = np.arange(0.0, 201.0)
    n = len(s)

    def seen(before, after, half=4.7):
        fit = RoadFit(np.full(n, half), np.zeros(n), np.ones(n, bool), np.ones(n, bool), [])
        off = np.where(s < 100.0, before, after)
        yellow = PaintLine("yellow", off, 0.12, (s[:-1] < 80.0) | (s[:-1] >= 120.0), "centre")
        return _middle_lane([yellow], s, fit, np.zeros(n, bool))

    one, two = seen(-1.6, -1.4)
    assert -1.7 < one.offset[100] < -1.3 and 1.5 < two.offset[100] < 1.9
    assert one.keep[80:120].any() and not one.keep[:80].any() and not one.keep[120:].any()
    assert not seen(-1.6, 1.6)  # a crossing with a turn lane from either side
    assert not seen(-1.6, -1.4, half=6.0)  # wide enough for something else
    assert not seen(0.0, 0.0)  # two lanes


def test_a_two_way_street_has_one_yellow_line():
    half, two = np.full(ROWS, 8.0), np.zeros(ROWS, bool)
    centre = lambda **k: line(0.2, colour="yellow", height=0.08, **k)  # noqa: E731

    def left(*tracks, one=two):
        out = _one_centre(list(tracks), half, half, one)
        return sorted((t.colour, round(float(np.nanmedian(t.offset[t.style > 0])), 1),
                       int((t.style > 0).sum())) for t in out)  # fmt: skip

    whole = ("yellow", 0.2, ROWS)
    curb = line(-7.0, 40, 100, colour="yellow", height=0.05)
    assert left(centre(), curb) == [whole]
    assert left(line(-7.0, 40, 100, colour="yellow", height=0.05), one=~two)  # one way: it stays
    lane = lambda: line(-3.9, 50, 100, colour="yellow", style=2, height=0.05)  # noqa: E731
    assert left(centre(), lane()) == [("white", -3.9, 50), whole]
    assert left(centre(), lane(), line(-3.6, height=0.1)) == [("white", -3.6, ROWS), whole]
    turn = line(3.5, 100, 300, colour="yellow", height=0.03)  # a middle turn lane, a median
    assert left(centre(), turn) == [whole, ("yellow", 3.5, 200)]
    short = line(3.5, 100, 140, colour="yellow", height=0.03)
    assert left(centre(), short) == [("white", 3.5, 40), whole]
    ramp = 0.2 + np.clip((np.arange(ROWS) - 200) / 30.0, -1, 1) * 1.5
    assert left(centre(), line(ramp, 90, 200 + 110, colour="yellow", height=0.05)) == [whole]


def test_the_yellow_line_goes_on_where_the_strong_one_ends():
    half, two = np.full(ROWS, 6.0), np.zeros(ROWS, bool)
    a = line(0.0, 0, 250, colour="yellow", height=0.08)
    b = line(0.4, 250, ROWS, colour="yellow", height=0.03)
    out = _one_centre([a, b], half, half, two)
    assert sum(int((t.style > 0).sum()) for t in out) == ROWS


def test_a_turn_lane_beside_a_curb_under_trees():
    """Crowns over the curb read as an edge close to the yellow line: the road became too narrow
    for its left-turn lane. The curb's white line, one lane away before, tells the width."""
    rows, px = strip(lines=((YELLOW, 0.0, 0.15, 0), (WHITE, 3.5, 0.12, 0)), left=4.5, right=7.6)
    off = offsets()
    outer = np.interp(rows, [120, 160], [-3.4, 0.0])  # the median ends, the turn lane begins
    for i, at in enumerate(outer):
        px[i, np.abs(off - at) <= 0.08] = YELLOW
        px[i, np.abs(off + 7.0) <= 0.1] = WHITE
        if 80 < rows[i] < 110:
            px[i, off < -4.4] = GRASS
        if 190 < rows[i] < 225:
            px[i, np.abs(off + 3.4) <= 0.08] = WHITE
    s = np.arange(0.0, LENGTH_M, 2.0)
    n = len(s)
    clear = (s < 185) | (s > 260)

    def fit(px):
        return fit_road(read_strip(rows, px), s, np.full(n, 3.3), curbed=np.ones(n, bool),
                        clear=clear, oneway=np.zeros(n), highway=["tertiary"] * n)  # fmt: skip

    got = fit(px)
    right = got.half - got.shift
    assert right[(s > 60) & (s < 220)].min() > 6.2
    k = int(np.searchsorted(s, 208.0))
    assert (got.n_right[k], got.n_left[k]) == (2, 1)
    # A road that is narrow all along stays so.
    px[:, off < -4.9] = GRASS
    got = fit(px)
    assert (got.half - got.shift)[s < 180].max() < 5.6


DIRT = (150, 143, 130, 150)


def test_a_town_road_without_curbs_ends_at_its_edge_lines():
    """Worn edge lines, pale dirt of a changing width beyond, then a sidewalk: the road has its
    lanes' width all along, and its edge lines are whole."""

    def paint(x, z):
        far = np.abs(z)
        out = np.empty((len(x), 4))
        out[:] = GRASS
        out[far < 7.6] = CONCRETE
        out[far < 6.1 + 0.5 * np.sin(x / 9.0)] = DIRT
        out[far < 3.45] = ASPHALT
        worn = (np.floor(x / 2.0) * 7919) % 5 < 2
        out[(np.abs(far - 3.33) < 0.07) & worn] = WHITE
        out[far < 0.1] = YELLOW
        return out

    s = np.arange(0.0, LENGTH_M, 2.0)
    n = len(s)
    xz, left = np.stack([s, 0.0 * s], axis=1), np.tile([0.0, -1.0], (n, 1))
    ground = Ground(paint)
    ground.prefetch = lambda *a: None
    fit = PhotoRoads(ground).read(s, xz, left, np.full(n, 5.2), np.ones(n, bool),
                                  np.zeros(n, int), np.ones(n, bool),
                                  ["secondary"] * n)  # fmt: skip
    mid = slice(10, -10)
    assert np.abs(fit.half[mid] - 3.7).max() < 0.25 and np.ptp(fit.half[mid]) < 0.1
    assert fit.bare_left[mid].mean() > 0.9 and fit.bare_right[mid].mean() > 0.9
    white = [p for p in merge_lines([], fit) if p.colour == "white" and p.keep[10:-10].any()]
    assert sorted(np.sign(p.offset[n // 2]) for p in white) == [-1, 1]
    for p in white:
        assert p.role == "edge" and p.keep[10:-10].all()
        assert np.abs(np.abs(p.offset[mid]) - 3.33).max() < 0.25


def test_a_dashed_line_that_swings_aside_is_not_followed_along_a_crack():
    """The lane line moves over for a turn lane; where it began to, a crack goes straight on."""
    rows, px = strip()
    at = -0.012 * np.maximum(rows - 120.0, 0.0) - 0.45 * np.clip((rows - 120.0) / 10.0, 0, 1)
    off = offsets()
    on = (rows % 6.0) < 3.0
    crack = (np.abs(off - 0.1) < 0.12) & (rows > 118.0)[:, None] & (rows < 175.0)[:, None]
    px[crack] += 11.0
    line = (np.abs(off[None, :] - at[:, None]) < 0.09) & on[:, None] & (rows < 200.0)[:, None]
    px[line] = (190, 190, 190, 190)
    read = read_strip(rows, px)
    mine = [t for t in read.tracks if t.colour == "white" and np.nanmax(np.abs(t.offset)) < 3]
    long = max(mine, key=lambda t: len(t.rows))
    k = (rows > 20) & (rows < 190)
    assert np.nanmax(np.abs(long.offset[k] - at[k])) < 0.3 and np.isfinite(long.offset[k]).all()
    assert (long.style[k] == 2).mean() > 0.9


def test_a_curb_beyond_a_parking_lane_is_the_edge_but_a_ditch_is_not():
    s = np.arange(0.0, 200.0, 0.5)
    bare = (s > 40) & (s < 160)
    curb = np.where(bare & ((s % 20) < 12), 2.4 + 0.1 * np.sin(s), np.nan)  # cars hide some
    assert _steady_beyond(curb, bare, s)[bare].all()
    ditch = np.where(bare & ((s % 20) < 12), 3.5 + 2.4 * np.sin(s / 5.0), np.nan)
    assert not _steady_beyond(ditch, bare, s).any()
    assert not _steady_beyond(np.full(len(s), np.nan), bare, s).any()
    bank = np.where((s > 60) & (s < 95), 2.4, np.nan)  # along a part of it like a curb
    assert not _steady_beyond(bank, bare, s).any()
    # A curb at the edge line itself nearly all along: a street with curbs, also where it widens.
    wide = np.where(s < 60, 3.0, np.where(s % 20 < 17, 0.2, np.nan))
    assert _steady_beyond(np.where(bare, wide, np.nan), bare, s)[bare].all()
    some = np.where(bare & (s % 20 < 8), 0.2, np.nan)  # (here and there: a flower bed)
    assert not _steady_beyond(some, bare, s).any()


def test_a_long_crack_does_not_replace_the_clear_line_beside_it():
    """A turn lane's dashed line, 41 m; a crack twice as faint, thrice as long, runs through the
    arrows a metre beside it. The line stays, the crack gives way there, and only there."""
    from driftmaps.geometry.photo_road import Track
    from driftmaps.geometry.road_fit import _apart

    def track(a, b, at, height, style):
        on = (np.arange(600) >= a) & (np.arange(600) < b)
        return Track("white", np.where(on, at, np.nan), on, (on * style).astype(np.int8), height)

    crack, line = track(180, 470, -0.2, 0.049, 1), track(380, 463, -1.2, 0.071, 2)
    got = _apart([crack, line])
    assert any(t.height == 0.071 and len(t.rows) == 83 for t in got)
    assert all(t.rows[-1] < 380 for t in got if t.height == 0.049)
    weak = track(380, 463, -1.2, 0.055, 2)  # no clearer than the long one: a second reading
    assert [len(t.rows) for t in _apart([crack, weak])] == [290]


def test_an_edge_goes_straight_from_one_seen_curb_to_the_next():
    """In between, under trees, the photo's guess swings out by 2 m."""
    r = np.arange(ROWS) * 0.5
    guess = 4.0 + 2.0 * np.exp(-(((r - 100.0) / 12.0) ** 2))
    seen = (r < 75.0) | (r > 125.0)
    curb = np.where(r < 100.0, 4.0, 5.0)
    edge = guess + _to_curb(guess, seen, curb, r)
    assert np.abs(edge - np.interp(r, [75.0, 125.0], [4.0, 5.0])).max() < 0.25


def test_a_bare_edge_counts_where_no_curb_is_near():
    """The street has curbs along half of its edge line, not along the other half."""
    s = np.arange(2 * ROWS) * 0.5
    bare = np.ones(len(s), bool)
    gap = np.where(s < 250.0, 3.0, np.nan)
    beyond = _steady_beyond(gap, bare, s)
    assert beyond[s < 240.0].all() and not beyond[s > 280.0].any()
    assert not _steady_beyond(np.where(s < 250.0, 9.0, np.nan), bare, s).any()  # a far bank


def test_a_road_is_read_along_its_yellow_line():
    """Its fitted middle swings by 1.5 m, the long yellow line the photo shows does not."""
    s = np.arange(300.0)
    swing = 1.5 * np.sin(s / 15.0)
    yes, two = np.ones(len(s), bool), np.zeros(len(s))
    yellow = PaintLine("yellow", 0.8 - swing, 0.12, yes[1:], "centre")
    fit = RoadFit(np.full(len(s), 4.0), swing, yes, yes, [yellow])
    assert np.allclose(_along_yellow(fit, s, two, swing), 0.8, atol=0.01)
    assert np.allclose(_along_yellow(fit, s, two + 1, swing), swing)  # one-way: its edge
    fit.lines = []
    assert np.allclose(_along_yellow(fit, s, two, swing), swing)


def test_paint_stays_where_it_was_seen_when_the_scan_moves_a_curb():
    """The photo's edge on the right (a shadow) lies 3 m inside the real curb for a third of the
    way: the road gets its real width there, and its lines do not go aside with its middle."""
    rows, px = strip(lines=COLLECTOR)
    read = read_strip(rows, px)
    seen = (read.s > 100.0) & (read.s < 160.0)
    read.right = np.where(seen, 9.0, read.right)
    read.curb_right, read.curb_left = seen, np.zeros(len(read.s), bool)
    s = np.arange(0.0, LENGTH_M, 2.0)
    n, yes = len(s), np.ones(len(s), bool)
    fit = fit_road(read, s, np.full(n, 6.0), curbed=yes, oneway=np.zeros(n), clear=yes,
                   highway=["tertiary"] * n)  # fmt: skip
    k = (s > 115.0) & (s < 145.0)
    assert np.ptp(fit.shift) > 0.8 and np.median(fit.shift[k]) < -0.8
    lines = [p for p in fit.lines if p.colour == "yellow"]
    assert lines
    for p in lines:
        assert np.abs(p.offset + fit.shift)[10:-10].max() < 0.3


@pytest.mark.parametrize("edge", [np.nan, 10.0])
def test_an_edge_line_is_the_edge_where_none_is_seen(edge):
    """Bare ground beside the right lane; on the left only the white line, its edge hidden or
    far off in a lawn: the left lane is as wide as the right one."""
    s = np.arange(ROWS) * 0.5
    none = np.zeros(ROWS, bool)
    read = RoadRead(s, np.full(ROWS, edge), np.full(ROWS, 5.0), ~none,
                    tracks=[line(0.0, colour="yellow"), line(3.6), line(-3.6)])  # fmt: skip
    read.verge_left, read.verge_right = np.full(ROWS, np.nan), np.full(ROWS, 3.5)
    PhotoRoads(None)._lay_verges(read, s, none)
    assert read.bare_left[20:-20].all() and read.bare_right[20:-20].all()
    assert np.allclose(read.left[20:-20], 3.95, atol=0.05)


@pytest.mark.parametrize("left", [True, False])
def test_the_bike_lane_of_the_map_is_no_bare_ground(left):
    """Concrete behind an edge line, as pale as dust: with a bike lane there the road goes on."""
    from driftmaps.geometry.road_fit import _bike_sides, bike_sides

    s = np.arange(ROWS) * 0.5
    none = np.zeros(ROWS, bool)
    read = RoadRead(s, np.full(ROWS, 6.2), np.full(ROWS, 6.2), ~none,
                    tracks=[line(0.0, colour="yellow"), line(3.6), line(-3.6)])  # fmt: skip
    read.verge_left, read.verge_right = np.full(ROWS, 3.5), np.full(ROWS, 3.5)
    tags = {"highway": "primary", "cycleway:left": "lane"}
    bikes = bike_sides([tags] * ROWS, [left] * ROWS)
    _bike_sides(read, s, bikes, none)
    PhotoRoads(None)._lay_verges(read, s, none)
    bike, other = (read.left, read.right) if left else (read.right, read.left)
    assert np.allclose(bike[20:-20], 3.62 + 1.8, atol=0.02)
    assert np.allclose(other[20:-20], 3.97, atol=0.05)
    # Past a side street nothing is pale, and the photo's edge is that of the corners.
    gap = (s > 0.4 * s[-1]) & (s < 0.6 * s[-1])
    read = RoadRead(s, np.where(gap, 11.0, 6.2), np.full(ROWS, 6.2), ~none,
                    tracks=[line(0.0, colour="yellow"), line(3.62)])  # fmt: skip
    read.verge_left = np.where(gap, np.nan, 3.5)
    _bike_sides(read, s, np.ones((ROWS, 2), bool), none)
    assert np.allclose(read.left, 5.42, atol=0.02)
    assert read.bare_left.all() and read.lined_left.all() and not read.bare_right.any()
    # Curbs at the same distance all along say how wide it is, the sidewalk's back does not.
    for at, wide in ((5.9, 5.9), (9.5, 5.42)):
        curb = s % 4.0 < 1.0
        read = RoadRead(s, np.where(curb, at, 7.0), np.full(ROWS, 6.2), ~none, tracks=[],
                        curb_left=curb)  # fmt: skip
        read.verge_left = np.full(ROWS, 3.5)
        _bike_sides(read, s, np.ones((ROWS, 2), bool), none)
        assert np.allclose(read.left, wide, atol=0.02)


@pytest.mark.parametrize("even", [True, False])
def test_a_curb_scanned_all_along_is_the_edge_beside_a_bike_lane_too(even):
    """A curb right behind the edge line, at one distance all along: the pale strip behind it is
    no lane, and the road ends at the curb. Readings here and there are no such curb."""
    from driftmaps.geometry.road_fit import _bike_sides

    s = np.arange(ROWS) * 0.5
    none = np.zeros(ROWS, bool)
    curb = np.ones(ROWS, bool) if even else s % 5.0 < 1.0
    read = RoadRead(s, np.full(ROWS, 4.2), np.full(ROWS, 6.2), ~none,
                    tracks=[line(0.0, colour="yellow"), line(3.62)], curb_left=curb)  # fmt: skip
    read.verge_left = np.full(ROWS, 3.2)
    _bike_sides(read, s, np.ones((ROWS, 2), bool), none)
    assert np.allclose(read.left, 4.2 if even else 5.42, atol=0.35)
    assert (np.ptp(read.left) < 0.01) and (read.left[0] < 4.3) == even


def test_a_paler_lane_is_no_bare_ground():
    """Six metres from the yellow line the ground gets paler. With a lane line beyond, that is
    another lane (as worn lanes beside a fresh one are), else the bare ground beside the road."""
    from driftmaps.geometry.photo_road import COL_M, ROW_M, Track, _verge

    n = int(160.0 / ROW_M)
    off = np.arange(-16.0, 16.0 + COL_M / 2, COL_M)
    lum = np.where(off < -6.0, 0.47, 0.40) * np.ones((n, 1))
    at = lambda colour, x, style: Track(  # noqa: E731
        colour, np.full(n, x), np.ones(n, bool), np.full(n, style), 0.1)
    args = lum, np.ones(lum.shape, bool), np.full(n, 0.40), off
    yellow, inner = at("yellow", 0.0, 1), at("white", -3.2, 2)
    bare = _verge(*args, [yellow, inner], -1)
    assert np.isfinite(bare).mean() > 0.9 and abs(np.nanmedian(bare) - 6.0) < 0.3
    assert np.isnan(_verge(*args, [yellow, inner, at("white", -9.5, 2)], -1)).all()


@pytest.mark.parametrize("beyond, bare", [(0.73, True), (0.62, False), (np.nan, True)])
def test_the_laser_tells_bare_ground_from_a_worn_lane(beyond, bare, monkeypatch):
    """Where the photo has paler ground beside the road, dust shines back brighter than asphalt;
    as dark it is another lane. (Not scanned: the photo decides.)"""
    from driftmaps.geometry import street_curbs

    s = np.arange(ROWS) * 0.5
    xz, left = np.stack([s, 0 * s], axis=1), np.tile([0.0, -1.0], (ROWS, 1))
    read = RoadRead(s, np.full(ROWS, 9.0), np.full(ROWS, 9.0), np.ones(ROWS, bool))
    read.verge_left, read.verge_right = np.full(ROWS, 4.0), np.full(ROWS, np.nan)
    monkeypatch.setattr(street_curbs, "lights_along", lambda scan, p, at: np.where(
        at[..., 1] > -4.0, 0.60, beyond))
    PhotoRoads(None, scan=object())._only_bare(read, s, xz, left)
    assert np.isfinite(read.verge_left).all() == bare and np.isnan(read.verge_right).all()


def test_a_road_is_read_again_until_its_line_stands_still(monkeypatch):
    """The map's line comes to run 5 m beside an unpainted street: each reading gets it half of
    the way, and no reading more is taken than it needs."""
    from driftmaps.geometry import road_fit

    s = np.arange(0.0, 120.0, 2.0)
    n = len(s)
    xz, left = np.stack([s, 0 * s], axis=1), np.tile([0.0, -1.0], (n, 1))
    true, reads = -5.0 * s / s[-1], []

    def some_fit(read, s, half, **_how):
        shift = np.full(n, 0.6 * (true - read.at))
        edges = dict(edge_left=shift + 4.0, edge_right=shift - 4.0, lo=shift - 4.0, hi=shift + 4.0)
        return road_fit.RoadFit(np.full(n, 4.0), shift, np.ones(n, bool), np.zeros(n), **edges)

    def some_read(ground, s, p, left):
        reads.append(float(-p[-1, 1]))
        read = RoadRead(s, np.full(n, 4.0), np.full(n, 4.0), np.ones(n, bool))
        read.at = -p[:, 1]
        return read

    class Nothing:
        def prefetch(self, *_a):
            pass

    monkeypatch.setattr(road_fit, "fit_road", some_fit)
    monkeypatch.setattr(road_fit, "read_road", some_read)
    monkeypatch.setattr(road_fit, "_beside", lambda *_a: None)
    monkeypatch.setattr(road_fit, "_middle_line", lambda fit, *_a: fit.shift)
    monkeypatch.setattr(road_fit, "_along_yellow", lambda fit, *_a: fit.shift)
    photo = PhotoRoads(Nothing())
    monkeypatch.setattr(photo, "_to_walks", lambda *_a: None)
    monkeypatch.setattr(photo, "_other_road", lambda *_a: False)
    yes, no = np.ones(n, bool), np.zeros(n, bool)
    fit = photo.read(s, xz, left, np.full(n, 4.0), no, no, yes, ["residential"] * n)
    assert np.abs(fit.shift - true).max() < 0.4
    assert reads == pytest.approx([0.0, -3.0, -4.2])


def test_a_street_of_lawns_has_no_curbs_from_end_to_end(monkeypatch):
    """Two pieces of one street, grass right beside the asphalt (the short one shows next to
    nothing by itself): both lose their curbs, and the large one is read again without. A street
    with curbs keeps them, and one with a sidewalk unless the scan shows next to none."""
    from driftmaps.geometry import road_fit
    from driftmaps.geometry.streetscape import SidewalkIndex

    s = np.arange(0.0, 100.0, 2.0)
    n = len(s)
    xz, left = np.stack([s, 0 * s], axis=1), np.tile([0.0, -1.0], (n, 1))

    def fit(curb, lawn):
        no = np.zeros(n, bool)
        return road_fit.RoadFit(np.full(n, 4.0), np.zeros(n), ~no, no,
                                beside=np.array([curb, lawn]))  # fmt: skip

    fits = [fit(2.0, 170.0), fit(3.0, 4.0), fit(120.0, 15.0), fit(15.0, 150.0), fit(2.0, 150.0)]
    first = list(fits)
    large = (s, xz, left, np.full(n, 4.0), np.zeros(n, bool), np.zeros(n), np.ones(n, bool), [])
    small = (s, xz, left)
    walk = (s, xz + 500.0, left, *large[3:])  # (a street elsewhere, with a sidewalk)
    photo, reads = PhotoRoads(None, walks=SidewalkIndex([walk[1] + [0.0, 7.0]])), []
    monkeypatch.setattr(photo, "read", lambda *how: reads.append(how) or fit(0.0, 180.0))
    photo._without_curbs(fits, [(0, "Green", large), (1, "Green", small), (2, "Grey", small),
                                (3, None, walk), (4, None, walk[:3])])  # fmt: skip
    assert [f.no_curb for f in fits] == [True, True, False, False, True]
    assert len(reads) == 1 and not reads[0][4].any()
    assert fits[0] is not first[0] and fits[1] is first[1]


def test_a_street_without_curbs_keeps_its_surveyed_sidewalk():
    from types import SimpleNamespace as Any

    from driftmaps.geometry.network import _lawn_walks
    from driftmaps.geometry.streetscape import SidewalkIndex

    def street(x, urban, kind="residential"):
        return Any(xz=np.array([[x, 0.0], [x, 100.0]]), model=Any(half_width=np.full(2, 4.0)),
                   paved=True, tags={"highway": kind}, urban=urban)  # fmt: skip

    walks = SidewalkIndex([np.array([[x, 10.0], [x, 90.0]]) for x in (7, 107, 207, 307)])
    curbs = np.ones(2, bool)
    sides = [street(0, None), street(100, ~curbs), street(200, curbs), street(300, None, "service")]
    got = _lawn_walks(sides, walks)
    assert sorted(round(float(w[0, 0])) for w in got) == [7, 107]
    assert all(abs(np.ptp(w[:, 1]) - 80.0) < 0.1 for w in got)


def test_asphalt_goes_to_the_grass_where_no_curb_is(monkeypatch):
    """The photo ends the asphalt half a metre before the lawn, along the worn strip. Without a
    curb the scan's edge counts, and where that is hidden the photo's, as much farther out."""
    from driftmaps.geometry import street_curbs

    s = np.arange(ROWS) * 0.5
    xz, left = np.stack([s, 0 * s], axis=1), np.tile([0.0, -1.0], (ROWS, 1))
    lawn = np.full(ROWS, 3.6)
    lawn[50:80] = np.nan
    monkeypatch.setattr(street_curbs, "read_lawns", lambda *_a: [lawn, np.full(ROWS, np.nan)])
    photo, no = PhotoRoads(None, scan=object()), np.zeros(ROWS, bool)
    for curbed, want in ((no, 3.6), (~no, 3.1)):
        read = RoadRead(s, np.full(ROWS, 3.1), np.full(ROWS, 3.3), ~no)
        photo._lay_lawns(read, s, xz, left, curbed)
        assert read.left == pytest.approx(np.full(ROWS, want))
        assert read.right == pytest.approx(np.full(ROWS, 3.3))
        assert curbed.any() or (read.lawn_left[0] and not read.lawn_left[60])


def test_a_route_that_turns_keeps_each_street_between_its_own_curbs():
    """A wide street, and a narrow one that the route turns into: read as one the wide one is
    narrow long before the turn, and both lie beside their curbs."""
    bend = np.linspace(0.0, np.pi / 2.0, 13)[1:-1]
    xz = np.concatenate([
        np.stack([np.arange(0.0, 88.0), np.zeros(88)], axis=1),
        np.stack([88.0 + 12.0 * np.sin(bend), 12.0 - 12.0 * np.cos(bend)], axis=1),
        np.stack([np.full(88, 100.0), np.arange(12.0, 100.0)], axis=1),
    ])  # fmt: skip
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xz, axis=0).T))]
    left, n = _left(xz), len(s)
    flat = lambda q: np.insert(q, 1, 0.0, axis=1)  # noqa: E731
    first = xz[:, 1] < 6.0
    # Curbs at z = -6.4 and 8.0, then at x = 95.4 and 104.6.
    to_left = np.where(first, 6.4, 4.6)  # (left is north, then east)
    to_right = np.where(first, 8.0, 4.6)
    curve = (xz[:, 0] > 82) & (xz[:, 1] < 18)  # across it: the far side of the intersection
    to_left, to_right = np.where(curve, 11.0, to_left), np.where(curve, 2.5, to_right)

    class Photo(PhotoRoads):
        def read(self, at, line, _left, half, *_rest):
            c = np.searchsorted(s, at)
            no = np.zeros(len(c), int)
            return RoadFit(
                half.copy(), np.zeros(len(c)), no == 0, no == 0, [], -half, half.copy(), 0.0 * half,
                0.0 * half, no, no, to_left[c], to_right[c], None, no > 0, no > 0, no > 0, no > 0,
            )  # fmt: skip

    @dataclasses.dataclass
    class Model:
        s: np.ndarray
        centre: np.ndarray
        left: np.ndarray
        half_width: np.ndarray
        bridge: np.ndarray

    geo = SimpleNamespace(model=Model(s, flat(xz), flat(left), np.full(n, 5.5), np.zeros(n, bool)))
    photo = Photo(None, route_nodes_s=np.array([float(s[len(s) // 2])]))
    photo.fit_route(geo, np.ones(n, bool), [{}] * n, ["secondary"] * n, np.zeros(n, int),
                    np.full(n, 1e3))  # fmt: skip
    before, after = (s > 30) & (xz[:, 0] < 84), (s < s[-1] - 30) & (xz[:, 1] > 16)
    assert geo.model.half_width[before] == pytest.approx(7.2, abs=0.1)
    assert geo.model.half_width[after] == pytest.approx(4.6, abs=0.1)
    assert geo.model.centre[before, 2] == pytest.approx(0.8, abs=0.15)
    assert geo.model.centre[after, 0] == pytest.approx(100.0, abs=0.15)
