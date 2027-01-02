"""Swings, kinks and hairs of the built road's edges."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.geometry import edge_swings as es
from driftmaps.geometry import network, outline_photo
from driftmaps.mapcheck import street_edge

ROAD = shapely.box(-60.0, -4.0, 60.0, 4.0)
ENDS = np.array([[-60.0, 0.0], [60.0, 0.0]])


def scan_of(real):
    """A laser scan with a curb all round `real`."""
    def patch(centre, half_m):
        rng = np.random.default_rng(3)

        def heights(at):
            on = shapely.contains_xy(real, at[..., 0], at[..., 1])
            return 100.0 + 0.14 * ~on + rng.normal(0.0, 0.004, on.shape)

        return SimpleNamespace(heights=heights, lights=lambda at: np.ones(at.shape[:-1]))

    return SimpleNamespace(patches=lambda places: (patch(*at) for at in places))


def bump(deep):
    x = np.linspace(-7.0, 7.0, 57)
    edge = np.stack([x, 4.0 - deep * np.cos(np.pi * x / 14.0) ** 2], axis=1)
    return shapely.Polygon([*edge, (7.0, 4.0 + np.sign(deep)), (-7.0, 4.0 + np.sign(deep))])


def test_a_dent_and_a_bulge_are_told_apart():
    (dent,) = es.find(ROAD.difference(bump(2.5)), scan_of(ROAD), ends=ENDS)
    (bulge,) = es.find(ROAD.union(bump(-2.5)), scan_of(ROAD), ends=ENDS)
    assert dent.into and not bulge.into
    for one in (dent, bulge):
        assert abs(one.middle[0]) < 1.0 and 2.0 < one.deep < 2.6
        assert 10.0 < one.piece.area < 22.0
    real = ROAD.difference(bump(2.5))
    assert es.find(real, scan_of(real), ends=ENDS) == []


def test_a_step_aside_is_found_and_becomes_a_taper():
    wide = shapely.union_all([ROAD, shapely.Polygon([(0, 4), (4, 6), (60, 6), (60, 4)])])
    (one,) = es.find(wide, scan_of(ROAD), ends=ENDS)
    assert one.jog and abs(one.middle[0] - 2.0) < 2.5 and 1.6 < one.deep < 2.2
    assert es.find(wide, scan_of(wide), ends=ENDS) == []  # (a real bay)
    piece = one.piece
    now = wide.union(piece.difference(wide)).difference(piece.intersection(wide))
    assert es.find(now, scan_of(ROAD), ends=ENDS) == []


def test_a_jag_becomes_a_curve():
    """Two readings that do not meet: the edge steps in by a metre."""
    road = shapely.union_all([shapely.box(-60, -4, 0, 4), shapely.box(-0.1, -4, 60, 3)])
    at = es.kinks(road, ENDS)
    assert len(at) and np.hypot(*(at - (0.0, 3.5)).T).max() < 1.6
    more, less = es.without_kinks(road, at)
    now = road.union(shapely.union_all(more)).difference(shapely.union_all(less))
    assert len(es.kinks(now, ENDS)) == 0
    assert now.symmetric_difference(road).area < 1.5
    assert not any(map(len, es.without_kinks(ROAD, es.kinks(ROAD, ENDS))))


def test_a_narrow_lane_stays_open():
    lane = shapely.box(-1.5, 3.9, 1.5, 40.0)
    road = ROAD.union(lane)
    more, less = es.without_kinks(road, es.kinks(road, ENDS))
    cut = shapely.union_all(less) if less else shapely.Polygon()
    assert cut.intersection(lane).area < 0.5 and more


def test_a_hair_beside_the_curb_is_no_road():
    hair = shapely.Polygon([(5, 4.0), (25, 4.0), (25, 4.6), (5, 4.35)])
    gap = shapely.Polygon([(5.5, 4.0), (26, 4.0), (26, 4.3), (5.5, 4.02)])
    (got,) = es.hairs(ROAD.union(hair).difference(gap))
    assert got.intersection(ROAD).area < 0.5 and got.length > 20.0
    assert es.hairs(ROAD) == []


def test_the_build_takes_out_what_no_curb_has():
    """A dent in a street's own pavement: read once more without success, it runs straight on."""
    street = SimpleNamespace(xz=np.array([[-60.0, 0.0], [60.0, 0.0]]), paved=True,
                             start=("cut", 1), end=("cut", 2))
    far = np.array([[500.0, 0.0, 0.0], [520.0, 0.0, 0.0]])
    join = SimpleNamespace(xz=np.array([0.0, 0.0]), fillets=shapely.Polygon())
    carriage, asked = [ROAD.difference(bump(2.5))], []
    net = SimpleNamespace(intersections=[], photo_pixels=None, curbs=scan_of(ROAD))
    cut = network._no_swings(
        net, [join], [street], carriage, np.array([shapely.box(500, -4, 520, 4)], object),
        SimpleNamespace(centre=far), [], shapely.Polygon(),
        lambda places, cut: asked.extend(places) or cut,
    )  # fmt: skip
    assert len(asked) == 1 and cut.is_empty
    now = carriage[0].union(join.fillets)
    assert ROAD.difference(now).area < 1.0 and now.difference(ROAD).area < 1.0


def light_scan(real):
    """A laser scan of flat ground without curbs: what is not `real` road shines brighter."""
    def lights(at):
        rng = np.random.default_rng(5)
        on = shapely.contains_xy(real, at[..., 0], at[..., 1])
        return np.where(on, 0.5, 0.8) + rng.normal(0.0, 0.03, on.shape)

    patch = SimpleNamespace(heights=lambda at: np.full(at.shape[:-1], 100.0), lights=lights)
    return SimpleNamespace(patches=lambda places: (patch for _ in places)), patch


def test_without_a_curb_the_asphalt_ends_where_it_gets_brighter():
    _, patch = light_scan(shapely.box(-60.0, -4.0, 60.0, 5.0))
    x = np.arange(-20.0, 20.0, 0.5)
    up = np.broadcast_to([0.0, 1.0], (len(x), 2))
    at = np.stack([x, np.full(len(x), 4.3)], axis=1)
    assert np.nanmax(np.abs(es.asphalt_ends(patch, at, up) - 0.7)) < 0.25
    far = np.stack([x, np.full(len(x), 1.0)], axis=1)
    assert np.isnan(es.asphalt_ends(patch, far, up)).mean() > 0.9  # (nothing but asphalt there)
    # A street's line read a metre too far out gives way to it, one that is right does not.
    near = outline_photo._nearer_asphalt(patch, None, at, up, np.full(len(x), 1.6))
    assert np.nanmax(np.abs(near - 0.7)) < 0.25
    same = outline_photo._nearer_asphalt(patch, None, at, up, np.full(len(x), 0.1))
    assert np.allclose(same, 0.1)


def test_a_street_without_curbs_is_narrow_where_its_asphalt_is():
    x = np.linspace(-12.0, 12.0, 97)
    dent = shapely.Polygon([*np.stack([x, 4.0 - 1.2 * np.cos(np.pi * x / 24.0) ** 2], axis=1),
                            (12.0, 5.0), (-12.0, 5.0)])  # fmt: skip
    narrow = ROAD.difference(dent)

    def agrees(real):
        scan, _ = light_scan(real)
        net = SimpleNamespace(curbs=scan, photo_pixels=None, polygons={"asphalt": narrow},
                              route_columns=(np.zeros((2, 3)), np.zeros((2, 3))),
                              masks=SimpleNamespace(hidden=np.ones(1, bool)),
                              route_cut=shapely.Polygon())  # fmt: skip
        return street_edge.asphalt_agrees(net, np.zeros(2), 10.0)

    assert agrees(narrow) and not agrees(ROAD)


CROSSING = (
    ROAD.union(shapely.box(-4.0, -60.0, 4.0, 60.0)).buffer(7.0).buffer(-7.0)
    .intersection(shapely.box(-60, -60, 60, 60))
)  # fmt: skip
CROSSING_ENDS = np.array([[-60.0, 0.0], [60.0, 0.0], [0.0, -60.0], [0.0, 60.0]])


def test_a_bulge_beside_a_corner_is_no_corner():
    """Right behind its curve the edge swings out to the foot of a bank and back again."""
    near = shapely.Point(0.0, 0.0).buffer(30.0)
    wrong = lambda g: g.symmetric_difference(CROSSING).intersection(near).area  # noqa: E731
    for x, wide in ((11.0, 1.6), (12.0, 2.0)):
        for way in (1.0, -1.0):  # (the bulge before the corner or after it, round the ring)
            bank = shapely.LineString([(way * x, 4.2), (way * (x + 2.0), 4.2)]).buffer(wide)
            built = CROSSING.union(bank).buffer(2.5).buffer(-5.0).buffer(2.5)
            (one,) = es.find(built, light_scan(CROSSING)[0], ends=CROSSING_ENDS)
            assert one.line is not None and 1.0 < one.deep < 2.5
            here = one.piece
            now = built.union(here.difference(built)).difference(here.intersection(built))
            assert wrong(built) > 8.0 and wrong(now) < 0.3 * wrong(built)
            # Where the asphalt does go out there, it stays.
            assert es.find(built, light_scan(built)[0], ends=CROSSING_ENDS) == []
    assert es.find(CROSSING, light_scan(CROSSING)[0], ends=CROSSING_ENDS) == []


def test_a_lane_that_begins_at_a_streets_edge_has_no_end_there():
    lane = SimpleNamespace(xz=np.array([[20.0, 5.0], [20.0, 40.0], [20.0, 90.0]]),
                           start=("route", 7), end=("end", 8))  # fmt: skip
    route = np.array([[-300.0, 0.0], [300.0, 0.0]])
    ends = es.road_ends(route, [lane], [np.array([0.0, 0.0])])
    assert ends.tolist() == [[-300.0, 0.0], [300.0, 0.0], [20.0, 90.0]]


def _street_with(edge):
    """A street 200 m long whose upper edge lies at `edge(x)`."""
    x = np.arange(-100.0, 100.1, 0.25)
    return shapely.Polygon([*zip(x, edge(x), strict=True), (100, -4), (-100, -4)])


def test_a_curb_that_wobbles_is_laid_in_a_straight_line():
    ends = np.array([[-100.0, 0.0], [100.0, 0.0]])
    road = _street_with(lambda x: 4.0 + 0.2 * np.sin(2 * np.pi * x / 6.0) * (np.abs(x - 10) < 12))
    found = es.wobbles(road, ends)
    assert found and max(w.off_m for w in found) > 0.1
    more, less = es.even_out(road, found)
    even = road.difference(less).union(more)
    y = np.array([shapely.LineString([(x, 0), (x, 9)]).intersection(even).length
                  for x in np.arange(-5.0, 20.0, 0.5)])  # fmt: skip
    assert np.abs(y - 4.0).max() < 0.07
    assert not len(es.hairs(even)) and not len(es.kinks(even, ends))


def test_corners_tapers_and_what_stands_in_the_road_are_no_wobble():
    cross = shapely.union_all([shapely.box(-90, -4, 90, 4), shapely.box(-4, -90, 4, 90)])
    cross = cross.buffer(8.0).buffer(-16.0).buffer(8.0)  # corners of 8 m
    ends = np.array([[-90, 0], [90, 0], [0, -90], [0, 90]], float)
    assert not es.wobbles(cross, ends)
    taper = _street_with(lambda x: 4.0 + 1.5 * np.clip((x + 10) / 20.0, 0.0, 1.0))
    assert not [w for w in es.wobbles(taper, ends * 100 / 90) if w.off_m > 0.1]
    notch = shapely.box(0, 3.7, 1.2, 4.5)
    road = shapely.box(-100, -4, 100, 4).difference(notch)
    ends = np.array([[-100.0, 0.0], [100.0, 0.0]])
    assert es.wobbles(road, ends)
    assert not es.wobbles(road, ends, notch)


def test_threads_beside_a_moved_edge_and_the_slits_they_leave_are_gone():
    road = shapely.box(0.0, 0.0, 60.0, 8.0)
    thread = shapely.box(10.0, 8.07, 28.0, 8.08)  # left beside the edge when it was moved
    slit = shapely.box(30.0, 4.0, 45.0, 4.06)  # between two pieces that should meet
    left = shapely.union_all([road.difference(slit), thread])
    left = left.difference(es.threads(left))
    left = shapely.union_all([left, es.slits(left)])
    assert left.symmetric_difference(road).area < 0.02
    assert len(shapely.get_parts(left)) == 1 and not list(left.interiors)
    bay = road.difference(shapely.box(20.0, 7.0, 30.0, 8.0))  # a real step stays
    assert es.threads(bay).is_empty and es.slits(bay).area < 0.01


def test_an_edge_that_nothing_holds_runs_straight_and_a_real_bend_stays():
    ends = np.array([[-100.0, 0.0], [100.0, 0.0]])
    road = _street_with(
        lambda x: 4.0 + 0.9 * np.sin(2 * np.pi * x / 22.0) * np.exp(-((x / 16.0) ** 4)))
    flat, _ = light_scan(shapely.box(-100.0, -9.0, 100.0, 9.0))  # (paving, as dark as the road)
    found = es.unheld(road, flat, ends=ends)
    assert found and max(w.off_m for w in found) > 0.5
    more, less = es.even_out(road, found)
    even = road.difference(less).union(more)
    straight = shapely.box(-100, -4, 100, 4)
    off = even.symmetric_difference(straight).intersection(shapely.box(-12, 0, 12, 9))
    was = road.symmetric_difference(straight).intersection(shapely.box(-12, 0, 12, 9))
    assert off.area < 0.4 * was.area
    for real in (scan_of(road), light_scan(road)[0]):  # a curb, or the asphalt ends there
        assert es.unheld(road, real, ends=ends) == []


def test_the_edge_of_a_lane_through_a_paved_lot_says_nothing():
    """The same pavement lies on both sides of it, so there is no edge to compare it with; with a
    lawn beside the lane there is."""
    x = np.arange(-10.0, 10.0, es.ALONG_M)
    p, out = np.stack([x, np.full(len(x), 4.0)], axis=1), np.tile([0.0, 1.0], (len(x), 1))

    def patch(beyond, step=0.0):
        rng = np.random.default_rng(5)
        return SimpleNamespace(
            heights=lambda at: np.where(at[..., 1] > 4.0, step, 0.0)
            + rng.normal(0.0, 0.003, at.shape[:-1]),
            lights=lambda at: np.where(at[..., 1] > 4.0, beyond, 0.5)
            + rng.normal(0.0, 0.01, at.shape[:-1]),
        )

    assert es.same_ground(patch(0.5), p, out)
    assert not es.same_ground(patch(0.7), p, out)
    assert not es.same_ground(patch(0.5, step=0.14), p, out)
    assert not es.same_ground(patch(0.5), p, out, lambda q: np.full(len(q), 0.3))


def test_threads_of_any_piece_of_the_road_go_at_the_end():
    """One of a side road's asphalt and one of the route, each beside a curb, with its gutter
    between them and the road; the island in the road and the road itself stay."""
    island = shapely.box(-10.0, -0.01, 10.0, 0.01)
    route = np.array([shapely.box(x, -4, x + 4, 4).difference(island) for x in range(-60, 60, 4)])
    cut = shapely.union_all([shapely.box(-40, 3.7, 40, 3.98), shapely.box(-40, -4, 40, -3.7)])
    speck = shapely.box(20.0, 6.0, 20.1, 6.1)  # in the sidewalk
    paved = shapely.union_all([shapely.box(50, 0, 56, 30), shapely.box(-30, -4.1, 30, -4.08),
                               speck])  # fmt: skip
    left, off = network._no_threads(paved, route, cut, island)
    assert left.symmetric_difference(shapely.box(50, 0, 56, 30)).area < 0.1
    whole = shapely.union_all([left, island, shapely.union_all(list(route)).difference(off)])
    assert es.threads(whole).area < 0.01 and whole.covers(island)
    assert not left.intersects(speck)
    assert off.difference(cut).area == pytest.approx(0.02 * 80.0, abs=0.5)


def test_a_fold_of_a_few_centimetres_is_no_wobble():
    """The edge steps in by 6 cm and runs 30 cm back under itself."""
    for x in np.arange(5.0, 5.5, 0.1):
        step = [(-61, 4), (x, 4), (x - 0.3, 3.94), (61, 3.94), (61, 6), (-61, 6)]
        found = es.wobbles(ROAD.difference(shapely.Polygon(step)), ENDS)
        assert max((w.off_m for w in found), default=0.0) < 0.1


def test_no_thread_of_the_route_stays_beyond_its_moved_curb():
    """The route's strip reached 2 cm past what was taken off it: that got a gutter of its own."""
    square = shapely.box(-4.0, 4.0, 4.0, 4.01)
    route = np.array([shapely.box(x, -4, x + 4, 4) for x in range(-60, 60, 4)], object)
    side = SimpleNamespace(xz=np.array([[0.0, 5.0], [0.0, 40.0]]), paved=True,
                           start=("route", 1), end=("cut", 2))  # fmt: skip
    corner = SimpleNamespace(node=1, xz=np.zeros(2), fillets=square)
    curb = ROAD.difference(shapely.box(-61.0, 3.7, 61.0, 5.0))
    net = SimpleNamespace(curbs=scan_of(curb), photo_pixels=None, intersections=[])
    model = SimpleNamespace(centre=np.array([[-60.0, 0, 0], [60.0, 0, 0]]))
    cut = network._no_swings(
        net, [corner], [side], [shapely.Polygon()], route, model, [],
        shapely.box(-61.0, 3.7, 61.0, 3.98), lambda again, cut: cut,
    )  # fmt: skip
    left = shapely.union_all(list(route)).difference(cut)
    assert left.intersection(shapely.box(10.0, 3.9, 60.0, 5.0)).area < 0.01


def test_a_small_step_in_the_routes_edge_is_evened_out_too():
    """Two readings that meet 20 cm apart: what evens it out is a sliver of less than 0.2 m²."""
    square = shapely.box(-4.0, 4.0, 4.0, 4.01)
    route = np.array([shapely.box(x, -4, x + 4, 4) for x in range(-60, 60, 4)], object)
    side = SimpleNamespace(xz=np.array([[0.0, 5.0], [0.0, 40.0]]), paved=True,
                           start=("route", 1), end=("cut", 2))  # fmt: skip
    corner = SimpleNamespace(node=1, xz=np.zeros(2), fillets=square)
    net = SimpleNamespace(curbs=scan_of(ROAD), photo_pixels=None, intersections=[])
    model = SimpleNamespace(centre=np.array([[-60.0, 0, 0], [60.0, 0, 0]]))
    step = shapely.Polygon([(20, 4.01), (20, 3.8), (24, 3.97), (24, 4.01)])
    cut = network._no_swings(
        net, [corner], [side], [shapely.Polygon()], route, model, [], step, lambda again, cut: cut
    )
    road = shapely.union_all([*route, corner.fillets]).difference(cut)
    assert es.wobbles(ROAD.difference(step), ENDS) and not es.wobbles(road, ENDS)
    assert cut.difference(step).intersection(shapely.box(15, 3, 30, 4)).area > 0.1
