"""The small rules that put an intersection together, one by one."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import shapely

from driftmaps.geo import splits
from driftmaps.geometry import intersections as ix
from driftmaps.geometry import network, outline_photo, street_curbs
from driftmaps.geometry.road import RoadModel
from driftmaps.geometry.road_fit import RoadFit
from driftmaps.mapcheck import intersections as inspect_ix
from driftmaps.mapcheck import photo_edge, street_edge


def _way(id_, nodes, **tags):
    return SimpleNamespace(id=id_, nodes=nodes, tags={"highway": "residential", **tags})


def test_a_side_street_that_splits_round_an_island_at_its_mouth():
    xy = {1: np.array([(0.0, 4.0), (6.0, 20.0)]), 2: np.array([(6.0, 20.0), (12.0, 4.0)])}
    xy |= {3: xy[2][::-1], 4: np.array([(0.0, 0.0), (20.0, 0.0)])}
    out_, back = _way(1, (10, 11), oneway="yes"), _way(2, (11, 12), oneway="yes")
    at = lambda w: xy[w.id]  # noqa: E731
    assert splits.mouth_halves([out_, back], at) == [(out_, back)]
    turned = _way(3, (12, 11), oneway="-1")  # the same one, drawn from its other end
    assert splits.mouth_halves([out_, turned], at) == [(out_, turned)]
    assert splits.mouth_halves([out_, _way(2, (11, 12))], at) == []  # a two-way street
    box = _way(4, (11, 13), oneway="yes")  # a big crossing's own piece, at right angles
    assert splits.mouth_halves([out_, box], at) == []


def test_no_island_stands_in_the_middle_of_an_intersection():
    arm = lambda x, z: SimpleNamespace(  # noqa: E731
        origin=np.zeros(2), axis=np.array([x, z], float), clear_t=10.0)
    x = SimpleNamespace(arms=[arm(1, 0), arm(0, 1), arm(-1, 0), arm(0, -1)])
    box = ix.box_of(x)
    assert abs(box.area - 200.0) < 1e-6 and box.contains(shapely.Point(4, 4))
    assert ix.box_of(SimpleNamespace(arms=x.arms[:2])).is_empty


def test_a_lane_to_a_yard_is_told_from_a_street():
    line = lambda a, b: np.array([a, b], float)  # noqa: E731
    sides = [SimpleNamespace(xz=line((0, 20), (0, 80)), highway="service"),
             SimpleNamespace(xz=line((50, 20), (50, 80)), highway="residential")]  # fmt: skip
    route = SimpleNamespace(centre=np.array([(-100.0, 0, 0), (100.0, 0, 0)]))
    ctx = SimpleNamespace(net=SimpleNamespace(side_roads=sides), geo=SimpleNamespace(model=route))
    assert photo_edge._in_a_yard(ctx, np.array([3.0, 50.0]))
    assert not photo_edge._in_a_yard(ctx, np.array([47.0, 50.0]))
    assert not photo_edge._in_a_yard(ctx, np.array([3.0, 1.0]))  # (the route is nearer)


def test_a_median_leaves_its_intersection_without_a_step():
    disc = shapely.Point(0, 0).buffer(20.0, 64)
    drawn = shapely.box(5, -1.0, 20, 1.0).union(shapely.box(20, -1.4, 60, 1.4))
    q = network._without_jog(drawn, disc)
    wide = [q.intersection(shapely.LineString([(x, -5), (x, 5)])).length for x in (8, 20, 22, 40)]
    assert abs(wide[0] - 2.0) < 0.05 and abs(wide[3] - 2.8) < 0.05
    assert 2.05 < wide[1] < 2.75
    steady = shapely.box(5, -1, 60, 1)
    assert network._without_jog(steady, disc).symmetric_difference(steady).area < 0.1
    far = shapely.box(30, -1, 60, 1)
    assert network._without_jog(far, disc) is far


def test_a_median_that_ends_where_two_readings_meet_keeps_its_front():
    """The next intersection's reading ended 0.7 m behind this one's front: the step taken out
    there took the first 7 m of it along."""
    median, disc = shapely.box(0, -0.6, 20, 0.6), shapely.Point(26.7, 0).buffer(26.0)
    for p in (median, shapely.box(0, -0.6, 90, 0.6)):  # (short, or on across the other side)
        assert network._without_jog(p, disc).intersection(median).area > 0.98 * median.area


def test_an_edge_of_bare_ground_goes_on_past_a_side_street():
    s = np.arange(0.0, 201.0, 2.0)
    m = RoadModel(s, np.stack([s, 0 * s, 0 * s], axis=1), 4.0, 1.0, True, False)
    n = len(m)
    yes, no, edge = np.ones(n, bool), np.zeros(n, bool), np.full(n, 4.0)
    bare = yes.copy()
    hidden = (m.s > 80) & (m.s < 100)
    bare[hidden] = False

    def length(left):
        fit = RoadFit(edge, np.zeros(n), yes, yes, edge_left=left, edge_right=edge,
                      bare_left=bare, bare_right=no)  # fmt: skip
        return network._verge_lines(m, fit, []).length

    unseen, curb = edge.copy(), edge.copy()
    unseen[hidden], curb[hidden] = np.nan, 7.0
    assert abs(length(unseen) - m.s[-1]) < 3.0  # straight on: nothing else was seen there
    assert length(curb) < m.s[-1] - 15.0  # ... but not where the edge is somewhere else
    fit = RoadFit(edge, np.zeros(n), yes, yes)
    assert network._verge_lines(m, fit, []).is_empty


def test_what_the_photo_showed_is_told_to_the_same_arm():
    def arm(key, way, **more):
        told = {"photo": None, "stop_seen": None, "unlined": False, "stop_colour": "white",
                "lean": 0.0, **more}  # fmt: skip
        return SimpleNamespace(key={key} if key else set(), direction=np.array(way, float), **told)

    east, south = arm(1, (1, 0)), arm(2, (0, 1))
    x = SimpleNamespace(nodes=(7, 8), arms=[east, south])
    told = SimpleNamespace(nodes=(8, 7), arms=[
        arm(1, (1, 0), photo="brick", stop_seen=9.0, stop_colour="yellow", lean=0.3),
        arm(2, (0, -1), photo="ladder", lean=0.2)])  # fmt: skip
    other = SimpleNamespace(nodes=(9,), arms=[arm(1, (1, 0), photo="rainbow")])
    inspect_ix._photo_said(x, [other, told])
    assert (east.photo, east.stop_seen) == ("brick", 9.0)
    assert (east.stop_colour, east.lean) == ("yellow", 0.3)
    assert south.photo is None and south.lean == 0.0  # (that one leads the other way)
    lane, other = arm(None, (-1, 0)), arm(None, (0, 1))  # (two lanes without a name)
    x = SimpleNamespace(nodes=(5,), arms=[lane, other])
    told = SimpleNamespace(nodes=(5,), arms=[arm(None, (-1, 0), unlined=True)])
    inspect_ix._photo_said(x, [told])
    assert lane.unlined and not other.unlined


def test_a_mouth_reaches_to_where_its_curves_end():
    built = np.full(60, 9.0)
    built[20:30] += np.linspace(0.3, 6.0, 10)  # a corner's curve, up to the mouth ...
    built[30:36] += 6.0
    mouth = np.zeros(60, bool)
    mouth[30:36] = True
    got = np.flatnonzero(street_edge._to_the_curve(mouth, built))
    assert got[0] in (19, 20) and got[-1] in (35, 36)


def test_the_stripe_of_a_shoulder_is_not_where_the_grass_begins():
    """A bright painted line 2.5 m out, asphalt behind it, and the lawn from 4.5 m on."""
    z = np.arange(0.0, 40.0, street_curbs.ROW_M)
    p, normal = np.stack([np.zeros_like(z), z], axis=1), np.tile([1.0, 0.0], (len(z), 1))

    class Patch:
        line = True

        def lights(self, at):
            x = at[..., 0]
            lit = np.where(x > 4.5, 0.85, 0.4)
            return np.where(self.line & (np.abs(x - 2.5) < 0.1), 0.9, lit)

    got = street_curbs.read_lawn(Patch(), p, normal, None)
    assert np.isfinite(got).mean() > 0.9 and abs(np.nanmedian(got) - 4.5) < 0.2


def test_dirt_in_the_gutter_does_not_move_a_curb():
    n = 80
    at = np.arange(n) * outline_photo.ALONG_M
    p, normal = np.stack([at, np.zeros(n)], axis=1), np.tile([0.0, 1.0], (n, 1))
    across = np.arange(-3.0, 3.01, 0.1)
    road = shapely.box(-50, -8, 100, 0)
    lit = lambda q: np.full(q.shape[:-1], 0.4)  # noqa: E731
    scan = SimpleNamespace(lights=lit)
    clear, none = np.full(n, 0.9), np.zeros((n, len(across)))
    firm = outline_photo._firm(scan, road, p, normal, none, across, np.zeros(n), clear)
    assert firm.all()
    before = none.copy()
    before[:, across < -1.5] = 0.9  # another curb farther in: this is a wall behind a walk
    assert not outline_photo._firm(scan, road, p, normal, before, across, np.zeros(n), clear).any()
    off = np.full(n, 1.0)  # not at the outline
    assert not outline_photo._firm(scan, road, p, normal, none, across, off, clear).any()
