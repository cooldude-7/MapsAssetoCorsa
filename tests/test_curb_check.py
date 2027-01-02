"""The map check's inspection of curbs, over a made-up crossing with a laser scan."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely
import shapely.affinity

from driftmaps.geometry import curb_scan, edge_swings
from driftmaps.geometry.network import _islands_as_scanned
from driftmaps.geometry.outline_photo import SMALL_M
from driftmaps.mapcheck import photo_edge, street_edge

HALF, CURB, GUTTER = 4.0, 0.14, 0.33
ROADS = shapely.union_all([shapely.box(-90, -HALF, 90, HALF), shapely.box(-HALF, -90, HALF, 90)])
REAL = ROADS.buffer(8.0, quad_segs=16).buffer(-8.0, quad_segs=16)


class Reader:
    def points(self, areas):
        area = areas[0][0]
        x0, z0, x1, z1 = area.bounds
        rng = np.random.default_rng(int(abs(x0) * 7 + abs(z0) * 13))
        xz = rng.uniform((x0, z0), (x1, z1), (int((x1 - x0) * (z1 - z0) * 20), 2))
        xz = xz[shapely.contains_xy(area, xz)]
        y = 100.0 + rng.normal(0.0, 0.012, len(xz)) + CURB * ~shapely.contains_xy(REAL, xz)
        n = len(xz)
        return SimpleNamespace(xz=xz, y=y, cls=np.full(n, 2), intensity=np.full(n, 12000))


def ctx(outline, middle=0.0):
    """A track with that asphalt; its street along z runs at x = `middle`."""
    z = np.arange(-90.0, 91.0, 3.0)
    centre = np.stack([z, 0 * z, 0 * z], axis=1)  # the driven road, along x
    model = SimpleNamespace(centre=centre, half_width=np.full(len(z), HALF - GUTTER),
                            bridge=np.zeros(len(z), bool))  # fmt: skip
    line = np.stack([0 * z + middle, z], axis=1)
    half = SimpleNamespace(half_width=np.full(len(z), HALF - GUTTER))
    side = SimpleNamespace(xz=line, highway="residential", paved=True, start=("cut", 1),
                           end=("cut", 2), length=180.0, model=half)
    asphalt = outline.buffer(-GUTTER)
    columns = [centre + (0, 0, w * (HALF - GUTTER)) for w in (-1, 1)]
    net = SimpleNamespace(
        photo_pixels=None, curbs=curb_scan.CurbScan(Reader()), polygons={"asphalt": asphalt},
        urban_bands={"curb": outline.boundary.buffer(0.3)}, route_columns=columns,
        masks=SimpleNamespace(hidden=np.zeros(len(z) - 1, bool)), route_cut=shapely.Polygon(),
        side_roads=[side], curbed_nodes={1},
        intersections=[SimpleNamespace(kind="stop", centre=np.zeros(2), nodes=[1],
                                       arms=[SimpleNamespace(public=True)])],
    )  # fmt: skip
    where = lambda p: {"xz": [round(float(v), 1) for v in p]}  # noqa: E731
    return SimpleNamespace(net=net, geo=SimpleNamespace(model=model, area=None), info={},
                           where=where)  # fmt: skip


@pytest.mark.parametrize("lane, edge, off", [
    (False, 0.6, False), (False, 1.9, True),  # the road ends at its edge line ...
    (True, 1.9, False), (True, 0.6, True),  # ... or a bike lane farther out
])  # fmt: skip
def test_a_bike_lane_lies_outside_of_the_edge_line(monkeypatch, lane, edge, off):
    c = ctx(REAL)
    (side,) = c.net.side_roads
    side.highway, side.along = "secondary", True
    side.tags = {"highway": "secondary", **({"cycleway": "lane"} if lane else {})}
    c.net.intersections = []
    line = HALF - GUTTER - edge
    monkeypatch.setattr(street_edge.edge_lines, "read", lambda scan, p, normal: [
        (np.full(len(p), line), np.ones(len(p)))] * 2)  # fmt: skip
    monkeypatch.setattr(street_edge.edge_lines, "ends_there",
                        lambda line, *_: np.ones(len(line), bool))  # fmt: skip
    monkeypatch.setattr(street_edge, "_street_lines", lambda c: [
        (side.xz, side.model.half_width, np.zeros(len(side.xz), bool), 1, False)])  # fmt: skip
    assert bool(street_edge.street_off_line(c)) == off


def test_a_crossing_as_it_really_is_passes():
    c = ctx(REAL)
    assert "curb_off_photo" not in photo_edge.photo_edge(c)
    assert street_edge.street_edge(c) == {}
    assert c.info["photo_edge"]["within"] > 0.95 and c.info["street_edge"]["within"] > 0.95


def test_a_corner_without_its_curve_is_found():
    square = REAL.difference(shapely.box(HALF, HALF, 30, 30)).union(ROADS)
    hits = photo_edge.photo_edge(ctx(square))["curb_off_photo"]
    assert hits and all(h["xz"][0] > 0 and h["xz"][1] > 0 for h in hits)
    assert max(h["xz"][0] for h in hits) < SMALL_M[0]


def test_a_bulge_that_no_real_curb_has_is_found():
    """A parked car and a tree: the curb was drawn round them, into the road."""
    assert street_edge.edge_swing(ctx(REAL)) == {}
    s = np.linspace(-6.0, 6.0, 49)
    bulge = np.stack([HALF + 0.5 - 3.0 * np.cos(np.pi * s / 12.0) ** 2, s + 40.0], axis=1)
    bulge = shapely.Polygon([*bulge, (HALF + 3.0, 46.0), (HALF + 3.0, 34.0)])
    (hit,) = street_edge.edge_swing(ctx(REAL.difference(bulge)))["edge_swing"]
    assert np.hypot(hit["xz"][0] - 1.5, hit["xz"][1] - 40.0) < 2.5 and 2.0 < hit["metres"] < 3.1


def test_a_real_bay_is_no_bulge():
    """Every metre of its edge has a curb."""
    z = np.linspace(-90.0, 90.0, 361)
    x = HALF + 2.0 * np.exp(-((z - 40.0) / 5.0) ** 4)
    road = shapely.Polygon([*np.stack([x, z], axis=1), (-HALF, 90.0), (-HALF, -90.0)])
    saw, rng = edge_swings.swings, np.random.default_rng(2)
    ring = shapely.LineString(road.exterior.coords)
    n = int(ring.length / 0.5)
    p = shapely.get_coordinates(shapely.line_interpolate_point(ring, np.arange(n) * 0.5))
    (k, w, deep), = [f for f in saw(p) if 20 < p[(f[0] + f[1] // 2) % n][1] < 60][:1]
    assert 1.5 < deep < 2.2
    q = p[(k + np.arange(w + 1)) % n]
    t = np.gradient(q, axis=0)
    t /= np.hypot(*t.T)[:, None]
    normal = np.stack([t[:, 1], -t[:, 0]], axis=1)
    normal *= np.sign(normal[len(normal) // 2][0])

    def patch(outline):
        def heights(at):
            on = shapely.contains_xy(outline, at[..., 0], at[..., 1])
            return 100.0 + CURB * ~on + rng.normal(0.0, 0.005, on.shape)

        return SimpleNamespace(heights=heights, lights=lambda at: np.ones(at.shape[:-1]))

    assert edge_swings.real_swing(patch(road), q, normal, deep)
    straight = shapely.box(-HALF, -90.0, HALF, 90.0)
    assert not edge_swings.real_swing(patch(straight), q, normal, deep)


def test_a_pinch_is_found_unless_the_real_curbs_have_it():
    row = np.arange(0.0, 200.0, street_edge.ROW_M)
    there = np.abs(row - 90.0) < 10.0
    nobody = np.zeros(len(row), bool)
    for change in (-1.2, 1.2):
        width = 11.0 + change * there
        (at, metres, _), = street_edge.pinches(width, nobody)
        assert abs(row[at] - 90.0) < 11.0 and metres == pytest.approx(change)
        assert street_edge.pinches(width, there) == []
    # a lane more, and the taper to it, are no pinch
    wider = 8.0 + 3.5 * np.clip((row - 60.0) / 30.0, 0.0, 1.0)
    assert street_edge.pinches(wider, nobody) == []


def test_a_pinched_street_is_found_in_the_map():
    assert street_edge.street_width(ctx(REAL)) == {}
    bite = shapely.union_all([shapely.box(3.0, 45, 9, 60), shapely.box(-9, 45, -3.0, 60)])
    hits = street_edge.street_width(ctx(REAL.difference(bite)))["street_pinch"]
    assert hits and all(abs(h["xz"][0]) < 1 and 40 < h["xz"][1] < 65 for h in hits)


def test_a_street_with_a_hole_across_it_is_found():
    assert street_edge.street_gap(ctx(REAL)) == {}
    (hit,) = street_edge.street_gap(ctx(REAL.difference(shapely.box(-9, 50, 9, 58))))["street_gap"]
    assert hit["length"] == pytest.approx(8.0, abs=1.0) and abs(hit["xz"][1] - 54.0) < 1.0


def test_a_street_beside_its_curbs_is_found():
    assert street_edge.street_edge(ctx(REAL, middle=1.3)) == {}  # (only its line is off)
    aside = shapely.affinity.translate(REAL, 1.3)
    hits = street_edge.street_edge(ctx(aside, middle=1.3))["street_off_curb"]
    assert {round(h["metres"], 0) for h in hits} == {1.0, -1.0}
    assert all(abs(h["xz"][1]) > street_edge.CLEAR_M for h in hits)


def test_islands_stand_where_the_scan_has_them():
    disc = shapely.Point(0, 0).buffer(30.0)
    real = [shapely.box(4, 4, 8, 9), shapely.box(-10, -12, -6, -8)]
    drawn = [(shapely.box(5, 5, 9, 10), "raised_grass"),  # a metre off
             (shapely.box(12, -10, 14, -4), "raised_concrete"),  # not there
             (shapely.box(60, 0, 62, 30), "raised_grass")]  # out of sight
    got = _islands_as_scanned(drawn, [(disc, real)], shapely.Polygon(), shapely.Polygon(), None)
    assert len(got) == 3
    for q in real:
        assert max(p.intersection(q).area / p.union(q).area for p, _ in got) > 0.9
    assert next(k for p, k in got if p.intersects(real[0])) == "raised_grass"
    assert any(p.equals(drawn[2][0]) for p, _ in got)


def test_islands_missing_and_made_up():
    real, false = shapely.box(-1, 9, 1, 13), shapely.box(-1, -13, 1, -9)

    class WithIsland(Reader):
        def points(self, areas):
            got = super().points(areas)
            got.y = got.y + CURB * shapely.contains_xy(real, got.xz)
            return got

    def hits(built):
        c = ctx(REAL)
        c.net.curbs = curb_scan.CurbScan(WithIsland())
        c.net.polygons["islands"] = built
        got = photo_edge.photo_edge(c)
        return [[h["xz"] for h in got.get(k, [])] for k in ("island_missing", "island_not_there")]

    assert hits(shapely.MultiPolygon([real])) == [[], []]
    ((at,), ()) = hits(shapely.MultiPolygon())
    assert abs(at[1] - 11) < 0.5
    ((), (at,)) = hits(shapely.MultiPolygon([real, false]))
    assert abs(at[1] + 11) < 0.1


def test_a_street_may_narrow_where_both_real_curbs_step_in():
    off = np.zeros((60, 2))
    off[30:] = -2.1  # corners built out into the street, with parking lanes before them
    off[24:34] = np.nan  # (the step itself is not in the scan)
    low, high = street_edge._between(off)
    assert (low[24:34] == -4.2).all() and (high[24:34] == 0.0).all()
    assert low[10] == high[10] == 0.0 and low[50] == high[50] == pytest.approx(-4.2)
    off[10:50] = np.nan  # too long to know anything
    assert np.isnan(street_edge._between(off)[0][10:50]).all()


def test_a_driveway_opens_the_curb_but_not_the_street_beside_it():
    """The real curb runs on across a driveway, dropped; the street as built opens into it."""
    mouth = shapely.box(HALF - 1, 9, HALF + 1.0, 15)
    c = ctx(REAL.union(mouth))
    assert "curb_off_photo" in photo_edge.photo_edge(c)
    line = np.array([[HALF, 12.0], [HALF + 20.0, 12.0]])
    c.net.side_roads.append(SimpleNamespace(
        xz=line, highway="service", paved=True, length=20.0,
        model=SimpleNamespace(half_width=np.full(2, 2.5))))  # fmt: skip
    assert "curb_off_photo" not in photo_edge.photo_edge(c)
    c.net.polygons["asphalt"] = REAL.difference(shapely.box(HALF - 1, 6, 12, 15)).buffer(-GUTTER)
    assert "curb_off_photo" in photo_edge.photo_edge(c)  # too narrow there is still wrong


def test_corners_built_out_between_intersections_are_followed():
    """Mid-block the curbs step in by 2 m on both sides for 20 m: the street follows them there,
    and the places to look at come from the curbs that the scan showed along it."""
    from driftmaps.geometry.intersections import Intersection
    from driftmaps.geometry.network import _off_their_curbs, _photo_outline

    street = shapely.box(-90, -HALF, 90, HALF)
    narrow = shapely.box(20, -HALF, 40, -HALF + 2).union(shapely.box(20, HALF - 2, 40, HALF))
    real = street.difference(narrow).buffer(-1.5).buffer(3.0).buffer(-1.5)

    class Narrowed(Reader):
        def points(self, areas):
            got = super().points(areas)
            y = got.y - CURB * ~shapely.contains_xy(REAL, got.xz)
            got.y = y + CURB * ~shapely.contains_xy(real, got.xz)
            return got

    x = np.arange(-60.0, 60.0, 0.5)
    rays = shapely.linestrings([[(v, -9), (v, 9)] for v in x])
    cut = shapely.intersection(rays, real)
    points = np.concatenate([shapely.get_coordinates(shapely.get_point(cut, k)) for k in (0, 1)])
    built = street.buffer(-GUTTER)
    crossing = Intersection(centre=np.zeros(2), nodes=(1,), arms=[], kind="stop")
    places = _off_their_curbs(points, built, [crossing], shapely.Polygon())
    ((middle, reach),) = places
    assert abs(middle[0] - 30) < 2 and abs(middle[1]) < 1 and 12 < reach < 24
    assert _off_their_curbs(points, real.buffer(-GUTTER), [crossing], shapely.Polygon()) == []
    # A bank 2 m behind an edge that has no curb is no reason to widen the street.
    bank = np.stack([np.arange(20.0, 50.0, 0.5), np.full(60, HALF + 2.0)], axis=1)
    verge = shapely.LineString([(-90, HALF), (90, HALF)])
    wide = (built, [crossing], shapely.Polygon())
    assert _off_their_curbs(bank, *wide) and not _off_their_curbs(bank, *wide, verge)

    corner = SimpleNamespace(node=1, xz=np.zeros(2), fillets=shapely.Polygon())
    carriage = [built]
    lane = SimpleNamespace(paved=True, highway="service", xz=np.array([[-90.0, 0], [90.0, 0]]),
                           model=SimpleNamespace(half_width=np.full(2, HALF - GUTTER)))  # fmt: skip
    over, _ = _photo_outline(
        [crossing], [corner], {1}, [lane], carriage,
        np.zeros(0, object), None, curb_scan.CurbScan(Narrowed()), between=places,
    )  # fmt: skip
    assert over.is_empty
    now = carriage[0].union(corner.fillets)
    want = real.buffer(-GUTTER)
    assert now.symmetric_difference(want).area < 0.25 * built.difference(want).area


def _narrowed(long):
    """A street along x whose curbs step in by 2 m on both sides at x = 30, for `long` metres,
    and a reader that has its brighter ground beside it."""
    street = shapely.box(-90, -HALF, 90, HALF)
    a, b = 30 - long / 2, 30 + long / 2
    land = shapely.box(a, -HALF, b, 2 - HALF).union(shapely.box(a, HALF - 2, b, HALF))
    real = street.difference(land).buffer(-1.5).buffer(3.0).buffer(-1.5)

    class Narrowed(Reader):
        def points(self, areas):
            got = super().points(areas)
            on = shapely.contains_xy(real, got.xz)
            got.y += CURB * (shapely.contains_xy(REAL, got.xz).astype(float) - on)
            got.intensity = np.where(on, 12000, 18000)
            return got

    return street, real, curb_scan.CurbScan(Narrowed())


def test_a_short_narrowing_of_a_street_is_reported_to_the_outline():
    """Its curves are too short for the reading along the street, which just loses the curb."""
    from driftmaps.geometry.street_curbs import built_out, read_curbs

    _, real, scan = _narrowed(5.0)
    p = np.stack([np.arange(-60.0, 60.0, 0.5), np.zeros(240)], axis=1)
    left, want = np.tile([0.0, 1.0], (240, 1)), np.full(240, HALF)
    curbs = read_curbs(scan, p, left, want, want)
    for out, curb in ((left, curbs.left), (-left, curbs.right)):
        got = built_out(scan, p, out, curb)
        assert len(got) and (np.abs(got[:, 0] - 30.0) < 5.0).all()
        assert shapely.contains_xy(real, got).mean() < 0.2
        gap = np.where(np.abs(p[:, 0] + 20.0) < 4.0, np.nan, curb)  # a parked car: nothing there
        assert (built_out(scan, p, out, gap)[:, 0] > 20.0).all()


def test_a_narrow_place_is_right_where_the_curbs_are_narrow():
    street, real, scan = _narrowed(7.0)
    for road, right in ((real, True), (street, False)):
        c = ctx(road)
        c.net.curbs, c.net.side_roads = scan, []
        c.net.route_columns = [q * (1, 1, 0) + (0, 0, 60) for q in c.net.route_columns]
        assert street_edge.curbs_agree(c.net, np.array([30.0, 0.0]), 4.0) == right


def test_land_cut_out_of_a_road_ends_in_a_curve():
    from driftmaps.geometry.network import _rounded
    from driftmaps.mapcheck.edges import breaks

    land = shapely.box(-10, 2, 5, 4.2)
    road = shapely.box(-60, -4, 60, 4).difference(land)
    more, less = _rounded(road, land, shapely.Point(0, 0).buffer(50))
    now = road.union(more).difference(less).buffer(0.01).buffer(-0.01)
    near = shapely.box(-20, 0, 20, 6)
    sharp = lambda g: [q for q in breaks(shapely.get_coordinates(g.exterior))  # noqa: E731
                       if near.contains(shapely.Point(q))]  # fmt: skip
    assert len(sharp(road)) >= 2 and not sharp(now)
    assert now.symmetric_difference(road).area < 6.0


def test_sidewalk_alone_on_the_grass_is_grass():
    from driftmaps.geometry.network import _no_scraps

    long, ramp, scrap = shapely.box(0, 0, 60, 1.5), shapely.box(70, 0, 72, 2), shapely.box(
        80, 0, 86, 1)  # fmt: skip
    bands = {"walk": shapely.union_all([long, ramp, scrap]), "curb": shapely.box(69, 2, 90, 2.15)}
    _no_scraps(bands, shapely.box(59, -9, 65, 9), shapely.Polygon())
    assert abs(bands["walk"].area - long.area - ramp.area) < 0.1
    assert abs(bands["boulevard"].area - scrap.area) < 0.1


def test_a_scrap_beside_the_driven_road_goes_where_that_has_no_sidewalk():
    from driftmaps.geometry.network import _no_scraps

    scrap = shapely.box(20, 5.7, 26, 7)  # 1.7 m behind the curb of a road 8 m wide
    for walked, left in ((shapely.box(0, -5, 60, 5), scrap.area),
                         (shapely.box(100, -5, 160, 5), 0.0)):  # fmt: skip
        bands = {"walk": scrap}
        _no_scraps(bands, shapely.box(200, 0, 210, 5), walked)
        assert abs(bands["walk"].area - left) < 0.1


def test_a_lane_keeps_its_asphalt_where_a_sidewalk_crosses_it():
    from types import SimpleNamespace as NS

    from driftmaps.geometry.network import _close_gaps

    xz = np.stack([np.zeros(41), np.arange(41.0)], axis=1)
    side = NS(xz=xz, paved=True, model=NS(half_width=np.full(41, 3.0)))
    lane = shapely.box(-3, 0, 3, 40)
    cut, notched = lane.difference(shapely.box(-9, 18, 9, 22)), lane.difference(
        shapely.box(1.5, 18, 9, 22))  # fmt: skip
    carriage = [cut]
    _close_gaps([side], [lane], carriage, [])
    assert lane.difference(carriage[0]).area < 0.5
    carriage = [notched]
    _close_gaps([side], [lane], carriage, [])
    assert carriage[0] is notched  # no more than that
    mouth = shapely.Polygon([(3, 22), (3, 18), (7, 18)])  # the corner that was cut with it
    corner = NS(fillets=shapely.Polygon())
    _close_gaps([side], [lane], [cut], [], [(corner, mouth)])
    assert corner.fillets.area == pytest.approx(mouth.area, rel=0.05)
    other = [cut]  # ... nor where another road lies there
    _close_gaps([side], [lane], other, [shapely.box(-20, 17, 20, 23)])
    assert other[0] is cut


def test_a_finding_needs_two_readings():
    from driftmaps.mapcheck.photo_edge import Stretch, agreed

    at = lambda x, off: Stretch(np.array([x, 0.0]), off, 4.0)  # noqa: E731
    first = [at(0.0, 1.2), at(30.0, 1.0), at(60.0, 0.9)]
    again = [at(1.5, 0.8), at(60.0, -0.9)]  # (the same; none; the other way)
    assert agreed(first, again) == first[:1]


class NoCurbs(Reader):
    """Flat ground: the grass beside the asphalt shines brighter."""

    def points(self, areas):
        got = super().points(areas)
        on = shapely.contains_xy(REAL, got.xz)
        got.y = got.y - CURB * ~on
        got.intensity = np.where(on, 12000, 30000)
        return got


def test_an_intersection_without_curbs_is_laid_on_its_real_edge_and_inspected():
    """It used to be left as the street map draws it, and nothing looked at it."""
    from driftmaps.geometry.network import _photo_outline

    square = ROADS.buffer(3.0).buffer(-3.0)  # the map's own corners, far too tight

    def hits(outline, kind="stop"):
        c = ctx(outline)
        c.net.intersections[0].kind = kind
        c.net.curbs, c.net.curbed_nodes = curb_scan.CurbScan(NoCurbs()), frozenset()
        c.net.polygons["asphalt"], c.net.urban_bands = outline, {}
        got = photo_edge.photo_edge(c)
        assert c.info["photo_edge"]["intersections"] == 1
        return got.get("curb_off_photo", [])

    assert hits(REAL) == []
    assert len(hits(square)) == 4
    assert len(hits(square, "none")) == 4  # (a plaza's entrance has no sign, but curbs)

    line = np.stack([np.zeros(61), np.linspace(-90.0, 90.0, 61)], axis=1)
    side = SimpleNamespace(xz=line, highway="residential", paved=True, start=("cut", 1),
                           end=("cut", 2),
                           model=SimpleNamespace(half_width=np.full(61, HALF)))  # fmt: skip
    join = SimpleNamespace(node=1, xz=np.zeros(2), fillets=square.difference(ROADS))
    route = np.array([shapely.box(a, -HALF, a + 6, HALF) for a in range(-90, 90, 6)], object)
    for kind in ("stop", "none"):
        arm = SimpleNamespace(public=kind == "stop", legs=())  # (or two lanes of a lot)
        x = SimpleNamespace(kind=kind, centre=np.zeros(2), nodes=[1], arms=[arm])
        carriage, join.fillets = [shapely.box(-HALF, -90, HALF, 90)], square.difference(ROADS)
        cut, _ = _photo_outline([x], [join], set(), [side], carriage, route, None,
                                curb_scan.CurbScan(NoCurbs()))  # fmt: skip
        built = shapely.union_all([*carriage, join.fillets, *route]).difference(cut)
        assert hits(built.buffer(0.05).buffer(-0.05), kind) == []


def test_a_curb_that_runs_on_across_a_lanes_mouth_is_no_wrong_corner():
    """The street's curb goes straight on, lowered, where the corner into a lane turns off it."""
    from driftmaps.geometry.outline_photo import ALONG_M, Edge
    from driftmaps.mapcheck.photo_edge import _spots

    x = np.arange(0.0, 30.0, ALONG_M)
    n, no = len(x), np.zeros(len(x), bool)
    turn = np.clip(x - 15.0, 0.0, None) ** 2 / 100.0  # (the built corner leaves the street)
    ring = np.stack([x, turn], axis=1)
    normal = np.tile([0.0, 1.0], (n, 1))

    lane = shapely.box(10, -5, 30, 20)

    def spots(seen, mouths=lane, grassy=no):
        e = Edge(ring, normal, seen, np.zeros(n), no, grassy, None, np.ones(n))
        return _spots(e, np.ones(n, bool), mouths)

    runs_on = np.where(turn < 1.6, -turn, np.nan)
    assert spots(runs_on) == []
    assert len(spots(runs_on, mouths=None)) == len(spots(runs_on, shapely.box(0, 0, 5, 5))) == 1
    assert len(spots(runs_on, grassy=turn > 0.5)) == 1  # the lawn was paved
    # A real corner further in comes back to the built one.
    back = -np.clip(1.6 - np.abs(x - 20.0) / 5.0, 0.0, None)
    assert len(spots(back)) == 1


def test_a_street_that_widens_a_little_later_than_its_curbs_is_no_bulge(monkeypatch):
    """Where the curbs part further than the road does, the road is not too wide there."""
    n = 241
    step = np.clip((np.arange(n) - 100) / 20.0, 0, 1) * np.clip((160 - np.arange(n)) / 20.0, 0, 1)
    for real, built, found in ((1.0, 0.6, 0), (0.0, 1.2, 1), (1.0, 1.0, 0)):
        off = np.stack([real * step, real * step], axis=1) * 0.5
        monkeypatch.setattr(street_edge, "off_curbs", lambda *a, o=off: (None, o))
        monkeypatch.setattr(street_edge, "_built_width", lambda road, isl, p, t, h, b=built: (
            2 * h + b * 1.2 * np.resize(step, len(p)), np.zeros(len(p))))  # fmt: skip
        monkeypatch.setattr(street_edge, "curbs_agree", lambda *a: False)
        monkeypatch.setattr(street_edge, "asphalt_agrees", lambda *a: False)
        c = ctx(REAL)
        c.net.intersections, c.net.junctions = [], []
        hits = street_edge.street_width(c).get("street_pinch", [])
        assert bool(hits) == bool(found), (real, built, hits)


def test_an_island_in_a_gap_of_its_own_size_stays_and_a_loops_ground_does_not():
    """Between the two lanes of a side street: left open by one step and paved by a later one,
    the island that the scan shows there was gone."""
    from driftmaps.geometry.network import _in_the_road

    road, island = shapely.box(-30, -30, 30, 30), shapely.box(-6, -1, 6, 1)
    disc = shapely.Point(0, 0).buffer(20.0)

    def kept(hole):
        ((_, found),) = _in_the_road([(disc, [island])], road.difference(hole))
        return len(found)

    assert kept(shapely.Polygon()) == 1  # (paved all over)
    assert kept(island.buffer(0.5)) == 1
    assert kept(shapely.box(-9, -6, 9, 6)) == 0
