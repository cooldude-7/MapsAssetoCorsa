"""Real medians: followed in a photo (geometry.median_photo) and built with their turn lanes."""

from __future__ import annotations

import numpy as np
import pytest
import shapely

from driftmaps.geometry import divided, median_photo
from driftmaps.geometry.intersections import arrow_seen
from driftmaps.geometry.network import _bay_paint, _real_medians

ASPHALT, CONCRETE, PAINT = 0.48, 0.67, 0.75
N = 120


def _photo(left, right, *, grass=None, lines=(), cars=()):
    """An unrolled photo: a concrete strip between the offsets `left` and `right` (per row)."""
    off = median_photo.offsets(10.0)
    rng = np.random.default_rng(3)
    lum = np.full((N, len(off)), ASPHALT)
    on = (off[None, :] < left[:, None]) & (off[None, :] > right[:, None])
    lum[on] = CONCRETE
    for at, rows in lines:
        lum[np.ix_(rows, np.abs(off - at) < 0.15)] = PAINT
    for r, at, light in cars:
        lum[r : r + 5, np.abs(off - at) < 0.9] = light
    px = np.repeat(lum[:, :, None], 4, axis=2)
    if grass is not None:
        green = on & grass[:, None] & (off[None, :] < left[:, None] - 0.5)
        green &= off[None, :] > right[:, None] + 0.5
        px[green] = (0.30, 0.36, 0.24, 0.55)
    return (px + rng.normal(0, 0.012, px.shape)) * 255.0, off


def _flat(v):
    return np.full(N, float(v))


def test_a_narrow_strip_beside_a_turn_lane_is_found():
    px, off = _photo(_flat(-0.8), _flat(-2.4), cars=[(20, 1.2, 0.9), (60, 1.2, 0.2)])
    read = median_photo.follow(px, off, _flat(5.0))
    assert np.isfinite(read.left[5:-5]).all() and not read.planted.any()
    assert np.nanmedian(read.left) == pytest.approx(-0.8, abs=0.25)
    assert np.nanmedian(read.right) == pytest.approx(-2.4, abs=0.25)
    assert read.asphalt > 0.95


def test_tapers_planting_and_an_opening():
    wide = np.interp(np.arange(N), [30, 60], [0.9, 2.8])
    wide[90:105] = 0.0  # a side street crosses
    grass = np.arange(N) > 55
    px, off = _photo(wide, -wide, grass=grass)
    read = median_photo.follow(px, off, _flat(6.0))
    assert np.isnan(read.left[93:102]).all()
    assert np.isfinite(read.left[10:85]).all() and np.isfinite(read.left[108:115]).all()
    assert (read.left - read.right)[80] == pytest.approx(5.6, abs=0.5)
    assert read.planted[70:85].all() and not read.planted[:45].any()


def test_painted_lines_and_plain_asphalt_are_no_median():
    px, off = _photo(_flat(0), _flat(0), lines=[(1.0, range(N)), (-1.0, range(N))])
    assert np.isnan(median_photo.follow(px, off, _flat(4.0)).left).mean() > 0.9
    px[:] = np.nan
    assert np.isnan(median_photo.follow(px, off, _flat(4.0)).left).all()


def _pair(gap=5.0):
    x = np.arange(0.0, float(N))
    a, b = (np.stack([x, np.full(N, z)], axis=1) for z in (0.0, 7.0 + gap))
    tags = {"name": "Main Street"}
    return [divided.carriageway(a, np.full(N, 3.5), 1, tags),
            divided.carriageway(b, np.full(N, 3.5), -1, tags)]  # fmt: skip


def test_strips_run_between_two_carriageways_also_when_they_overlap():
    (st,) = divided.median_strips(_pair())
    assert np.allclose(st.mid[:, 1], 6.0) and np.allclose(st.gap, 5.0)
    assert np.allclose(np.linalg.norm(st.left, axis=1), 1.0)
    (st,) = divided.median_strips(_pair(-1.0))
    assert np.allclose(st.gap, -1.0)
    assert divided.median_strips(_pair(-3.0)) == []


@pytest.mark.parametrize("dashes", [False, True])
def test_a_turn_lane_gets_its_line_and_arrows(dashes):
    cws = _pair()
    (st,) = divided.median_strips(cws)
    # The strip lies against carriageway b: the lane beside it belongs to a, whose drivers go
    # to larger x and have the median on their left.
    assert st.left[0] @ np.array([0.0, 1.0]) == pytest.approx(1.0)
    rows = [r for r in range(N) if not dashes or r < 60 and r % 6 < 3 or r >= 60]
    px, off = _photo(_flat(2.4), _flat(0.8), lines=[(-2.4, rows)])
    read = median_photo.follow(px, off, st.gap)
    paint = _bay_paint(st, read, cws, shapely.Polygon())
    line = shapely.union_all([p for p in paint if p.bounds[2] - p.bounds[0] > 1.4
                              and p.bounds[3] - p.bounds[1] < 0.4])  # fmt: skip
    arrows = [p for p in paint if p.bounds[3] - p.bounds[1] >= 0.4]
    assert line.bounds[1] == pytest.approx(3.6, abs=0.35)
    assert line.length / 2 == pytest.approx(N if not dashes else 90, abs=16)
    assert arrows and all(3.6 < p.centroid.y < 6.8 for p in arrows)
    assert max(p.bounds[2] for p in arrows) == pytest.approx(N - 1 - 6.0, abs=2.5)


def test_a_turn_lanes_line_is_painted_once():
    cws = _pair()
    (st,) = divided.median_strips(cws)
    px, off = _photo(_flat(2.4), _flat(0.8), lines=[(-2.4, range(N))])
    read = median_photo.follow(px, off, st.gap)
    turn: list = []
    first = _bay_paint(st, read, cws, shapely.Polygon(), None, turn)
    assert turn and first
    # The road's own line runs there already: only the arrows are left to paint.
    own = shapely.LineString([(0, 3.7), (N, 3.7)])
    arrows = _bay_paint(st, read, cws, shapely.Polygon(), own, [])
    assert arrows and all(p.centroid.y > 4.5 for p in arrows)
    # No turn lane leads onto a bridge; one behind it is no concern.
    ahead, behind = shapely.box(N + 2, -3.5, N + 60, 3.5), shapely.box(-60, -3.5, -2, 3.5)
    assert _bay_paint(st, read, cws, shapely.Polygon(), None, [], ahead) == []
    assert _bay_paint(st, read, cws, shapely.Polygon(), None, [], behind)
    # Another pair of carriageways holding the same lane adds nothing.
    assert _bay_paint(st, read, cws, shapely.Polygon(), None, turn) == []


def _seen_from_above(*bright):
    """The brightness of asphalt with these polygons painted on it, as `_bay_paint` asks for it."""
    paint = shapely.union_all(bright)

    def look(xz):
        return 0.35 + 0.4 * shapely.contains_xy(paint, xz[:, 0], xz[:, 1])

    return look


def _real_arrow(x, z):
    """A left-turn arrow, 2.6 m long, its shaft's end at (x, z); left is towards larger z."""
    return shapely.union_all([
        shapely.box(x, z - 0.15, x + 1.5, z + 0.15),
        shapely.Polygon([(x + 0.9, z - 0.2), (x + 1.6, z - 0.2), (x + 2.1, z + 0.5),
                         (x + 1.2, z + 0.5)]),
        shapely.Polygon([(x + 2.6, z + 0.75), (x + 1.5, z + 1.35), (x + 1.0, z + 0.4)]),
    ])  # fmt: skip


def test_the_photo_tells_a_left_arrow_from_a_car():
    path = np.stack([np.arange(80.0), np.zeros(80)], axis=1)
    # (As driven towards larger x, left is towards smaller z.)
    turned = shapely.affinity.scale(_real_arrow(30.0, 0.5), 1.0, -1.0, origin=(0, 0))
    turned = shapely.affinity.translate(turned, 0.0, 1.0)
    car = shapely.box(55.0, -0.9, 59.5, 0.9)
    (r,) = median_photo.left_arrows(_seen_from_above(turned, car), path, 1.0)
    assert r == pytest.approx(31.3, abs=1.0)
    assert median_photo.left_arrows(_seen_from_above(car), path, 1.0) == []
    ((r, off),) = median_photo.left_arrows_at(_seen_from_above(turned, car), path, 1.0)
    assert off == pytest.approx(-0.5, abs=0.15)  # its shaft is at z = +0.5, right of the path
    back = shapely.affinity.rotate(turned, 180, origin=(40, 0))
    (r,) = median_photo.left_arrows(_seen_from_above(back), path, -1.0)
    assert r == pytest.approx(48.7, abs=1.0)


def test_a_turn_lanes_arrow_lies_where_the_photo_has_it():
    # The lane lies half on the road's own asphalt: its line is 1.7 m inside the road's edge.
    cws = _pair(3.0)
    (st,) = divided.median_strips(cws)
    px, off = _photo(_flat(1.5), _flat(0.2))
    read = median_photo.follow(px, off, st.gap)
    own = shapely.LineString([(0, 1.8), (N, 1.8)])
    lane = np.stack([np.arange(float(N)), np.full(N, 3.2)], axis=1)
    side = 1.0 if st.left[0][1] > 0 else -1.0
    assert side == 1.0
    shown = shapely.affinity.scale(_real_arrow(60.0, 0.0), 1.0, -1.0, origin=(0, 0))
    seen: list = []
    paint = _bay_paint(st, read, cws, shapely.Polygon(), own, [], None,
                       _seen_from_above(shapely.affinity.translate(shown, 0.0, lane[0, 1] + 0.5)),
                       seen)  # fmt: skip
    assert len(seen) == 1 and seen[0][0][0] == pytest.approx(61.3 - 2.1, abs=1.2)
    assert seen[0][1] == pytest.approx([1.0, 0.0], abs=1e-6)
    assert paint and all(1.8 < p.centroid.y < 5.2 for p in paint)
    # No arrow in the photo: none is painted on the road by the rule.
    assert not _bay_paint(st, read, cws, shapely.Polygon(), own, [], None, _seen_from_above())


def test_no_second_arrow_beside_one_the_photo_shows():
    east = np.array([1.0, 0.0])
    seen = [(np.array([50.0, 0.0]), east)]
    assert arrow_seen(seen, (65.0, 0.5), east)
    assert not arrow_seen(seen, (80.0, 0.0), east)  # the next one of a long lane
    assert not arrow_seen(seen, (50.0, 3.4), east)  # the lane beside it (right: larger z)
    assert not arrow_seen(seen, (50.0, 0.0), -east)
    # A street photo places its arrow only roughly: it is this one, not the next lane's.
    assert arrow_seen(seen, (75.0, 3.4), east, left=5.0, along=45.0)
    assert not arrow_seen(seen, (75.0, -3.4), east, left=5.0, along=45.0)


def test_no_turn_lane_beside_a_median_that_fills_the_gap():
    cws = _pair()
    (st,) = divided.median_strips(cws)
    px, off = _photo(_flat(2.5), _flat(-2.5))
    assert _bay_paint(st, median_photo.follow(px, off, st.gap), cws, shapely.Polygon()) == []


def test_a_real_median_never_reaches_into_a_crossing_road():
    """`_real_medians`: the strip becomes a raised island, the turn lane beside it asphalt, and
    a crossing road's ground stays free of both."""
    cws = _pair()
    (st,) = divided.median_strips(cws)
    px, off = _photo(_flat(2.4), _flat(0.8))

    class Photo:
        def median_read(self, strip):
            return median_photo.follow(px, off, strip.gap)

        def brightness(self, xz):
            return np.full(len(xz), np.nan)

    key = divided.carriageway_key({"name": "Main Street"})
    crossing = shapely.box(50, -20, 60, 40)
    roads = [(key, shapely.box(0, -3.5, N, 3.5)), (key, shapely.box(0, 8.5, N, 15.5)),
             (divided.carriageway_key({"name": "Cross Road"}), crossing)]  # fmt: skip
    taken = shapely.union_all([g for _, g in roads])
    paint: list = []
    out, known = _real_medians(cws, Photo(), shapely.box(0, 3.5, N, 8.5), taken, None, None,
                               roads, paint)  # fmt: skip
    raised = shapely.union_all([p for p, kind in out if kind.startswith("raised")])
    paved = shapely.union_all([p for p, kind in out if kind == "paved"])
    assert {kind for _, kind in out} == {"raised_concrete", "paved"}
    assert raised.bounds[1] == pytest.approx(6.8, abs=0.3)
    assert raised.bounds[3] == pytest.approx(8.4, abs=0.3)
    assert raised.area == pytest.approx(1.6 * (N - 11), rel=0.2)
    for g in (raised, paved, shapely.union_all(paint)):
        assert g.intersection(crossing).area < 0.01
    # No holes: island, turn lane and roads cover the whole gap.
    gap = shapely.box(2, 3.5, N - 3, 8.5)
    assert gap.difference(shapely.union_all([raised, paved, taken]).buffer(0.02)).area < 0.1
    assert known.covers(gap.buffer(-0.1))
