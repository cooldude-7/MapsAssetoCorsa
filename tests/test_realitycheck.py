"""The reality check tool (tools/realitycheck) on synthetic data: no network, no browser."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

HERE = Path(__file__).resolve().parents[1] / "tools" / "realitycheck"


@pytest.fixture(scope="module")
def rc():
    """The tool's modules, imported without leaving its folder on sys.path."""
    before = list(sys.path)
    names = ("card", "check", "choose", "measure", "photos", "views")
    held = {k: sys.modules.pop(k) for k in (*names, "render") if k in sys.modules}
    sys.path.insert(0, str(HERE))
    try:
        mods = {n: __import__(n) for n in names}
        yield SimpleNamespace(**mods)
    finally:
        sys.path[:] = before
        for k in (*names, "render", "kn5glb", "chromium"):
            sys.modules.pop(k, None)
        sys.modules.update(held)


def _rotation(heading: float, pitch: float, photos) -> tuple[float, float, float]:
    """Axis-angle of a level camera (the inverse of `rotation_matrix`)."""
    r = photos.level_axes(heading, pitch)
    a = math.acos((np.trace(r) - 1) / 2)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    return tuple(w / (2 * math.sin(a)) * a)


def _photo(photos, heading=70.0, pitch=4.0, **kw):
    d = dict(id="1", lon=-79.0, lat=44.0, captured=1_560_000_000.0, camera="perspective",
             params=(0.5, 0.0, 0.0), width=400, height=300,
             rotation=_rotation(heading, pitch, photos), quality=0.8)  # fmt: skip
    return photos.Photo(**{**d, **kw})


def test_photo_heading_pitch_and_level_axes(rc):
    p = _photo(rc.photos)
    assert p.heading == pytest.approx(70.0)
    assert p.pitch == pytest.approx(4.0)
    assert np.allclose(rc.photos.level_axes(70.0, 4.0), p.matrix)


@pytest.mark.parametrize("camera,params", [("perspective", (0.5, 0.0, 0.0)),
                                           ("fisheye", (0.4, 0.0, 0.0)), ("spherical", ())])
def test_straighten_keeps_the_view_centre(rc, camera, params):
    p = _photo(rc.photos, camera=camera, params=params)
    img = Image.new("RGB", (400, 300), (20, 20, 20))
    img.paste((250, 10, 10), (190, 140, 210, 160))  # a red square on the optical axis
    out, ok = rc.photos.straighten(p, img, (120, 90), 50.0)
    assert ok.all()
    a = np.asarray(out).astype(int)
    assert a[45, 60, 0] > 200 and a[5, 5, 0] < 60


def test_straighten_marks_what_the_photo_does_not_cover(rc):
    p = _photo(rc.photos)
    _, ok = rc.photos.straighten(p, Image.new("RGB", (400, 300)), (120, 90), 140.0)
    assert ok[45, 60] and not ok[45, 0]


def test_usable_photos(rc):
    noon = 1_560_000_000.0  # 2019-06-08 13:20 UTC: morning in Ontario
    assert rc.photos.usable(_photo(rc.photos, captured=noon))
    assert not rc.photos.usable(_photo(rc.photos, captured=noon - 8 * 3600))  # night
    assert not rc.photos.usable(_photo(rc.photos, quality=0.1))
    assert not rc.photos.usable(_photo(rc.photos, shift_m=30.0))


def test_parse_photos_drops_rows_without_a_camera(rc):
    row = {"id": 5, "computed_geometry": {"coordinates": [-79, 44]}, "captured_at": 1.5e12,
           "computed_rotation": [1.2, 1.2, -1.2], "camera_type": "perspective",
           "camera_parameters": [0.8, 0, 0], "width": 40, "height": 30,
           "creator": {"username": "someone"}}  # fmt: skip
    got = rc.photos.parse_photos([row, {**row, "id": 6, "computed_rotation": None}])
    assert [p.id for p in got] == ["5"]
    assert "someone" in got[0].credit and "CC BY-SA" in got[0].credit


class _Flat:
    """A projection that leaves local metres alone."""

    def to_xy(self, ll):
        return np.asarray(ll, np.float64)


def _roads(rc):
    def way(nodes, pts, **tags):
        return SimpleNamespace(nodes=nodes, lonlat=np.array(pts, float), tags=tags)

    return rc.choose.roads_from_ways([
        way((1, 2, 3), [[0, 0], [0, 200], [0, 900]], highway="residential", name="Test Street"),
        way((4, 2), [[-300, 200], [0, 200]], highway="tertiary", name="Cross Road"),
        way((5, 6), [[5000, 0], [5000, 800]], highway="secondary", name="Far Road"),
    ], _Flat())  # fmt: skip


def test_settings(rc):
    roads = _roads(rc)
    see = rc.choose.setting
    assert see(np.array([2.0, 175.0]), 0.0, roads) == ("intersection", "Test Street")
    assert see(np.array([2.0, 230.0]), 0.0, roads) == ("house street", "Test Street")
    assert see(np.array([5002.0, 300.0]), 0.0, roads) == ("rural road", "Far Road")
    assert see(np.array([2.0, 300.0]), 90.0, roads) is None  # looks sideways
    assert see(np.array([90.0, 300.0]), 0.0, roads) is None  # not on a road


def test_camera_is_put_back_in_its_lane(rc):
    roads = _roads(rc)
    xy, moved = rc.choose.to_lane(np.array([-6.0, 300.0]), 0.0, roads)
    assert xy == pytest.approx([1.2, 300.0]) and moved == pytest.approx(7.2)
    xy, moved = rc.choose.to_lane(np.array([1.6, 300.0]), 0.0, roads)
    assert moved == 0.0 and xy == pytest.approx([1.6, 300.0])
    xy, _ = rc.choose.to_lane(np.array([6.0, 300.0]), 180.0, roads)  # driving south
    assert xy == pytest.approx([-1.2, 300.0])


def test_spread_keeps_distance_and_mixes_roads(rc):
    xy = np.array([[0, 0], [10, 0], [500, 0], [1000, 0], [1500, 0]], float)
    score = np.array([1.0, 0.99, 0.98, 0.97, 0.7])
    picked = rc.choose.spread(xy, score, 3, 200.0, ["a", "a", "a", "a", "b"])
    assert picked[0] == 0 and 1 not in picked and 4 in picked
    assert rc.choose.spread(xy, score, 0, 200.0) == []


def test_on_route_needs_place_and_direction(rc):
    route = np.c_[np.zeros(101), np.arange(0, 1010, 10.0)]
    on = rc.choose.on_route
    assert on(np.array([3.0, 500.0]), 4.0, route) and on(np.array([3.0, 500.0]), 184.0, route)
    assert not on(np.array([3.0, 500.0]), 90.0, route)  # on the crossing road
    assert not on(np.array([80.0, 500.0]), 0.0, route)


def test_camera_view_matches_field_of_view(rc):
    v = rc.views.camera_view((1, 2, 3), 90.0, 0.0, 90.0, (800, 400))
    assert v["fov"] == pytest.approx(2 * math.degrees(math.atan(0.5)))
    look = np.array(v["lookOffset"]) - v["eyeOffset"]
    assert look == pytest.approx([100, 0, 0])  # east


def _square(x0, y0, size, y=0.0):
    """Two AC triangles of a horizontal square from its south-west (east, north) corner."""
    c = [(x0, y, -y0), (x0 + size, y, -y0), (x0 + size, y, -y0 - size), (x0, y, -y0 - size)]
    return np.array([[c[0], c[1], c[2]], [c[0], c[2], c[3]]], float)


def test_grid_raster_and_tree_discs(rc):
    m = rc.measure
    g = m.Grid(0.0, 40.0, (40, 60))
    mask = g.triangles(m.plan(_square(10, 5, 8)))
    assert abs(mask.sum() - 64) <= 16
    r, c = np.argwhere(mask).mean(0)
    assert (c + 0.5, 40 - r - 0.5) == pytest.approx((14, 9), abs=0.6)
    card = np.array([[[4, 0, -20], [8, 0, -20], [8, 9, -20]], [[6, 0, -18], [6, 0, -22],
                    [6, 9, -22]]], float)  # fmt: skip
    xy, radius = m.tree_discs(card)
    assert xy.tolist() == [[6, 20]] and radius.tolist() == [2]


def test_buildings_present_missing_and_height(rc):
    m = rc.measure
    g = m.Grid(0.0, 100.0, (100, 100))
    dist = g.distance_to(np.array([[0, 5], [100, 5]], float))
    truth = np.zeros(g.shape, bool)
    truth[70:80, 10:20] = truth[70:80, 40:50] = truth[20:30, 10:20] = True
    ours = np.zeros_like(truth)
    ours[70:80, 10:20] = True
    height = np.where(truth, 7.0, np.nan)
    out = m.buildings(ours, np.where(ours, 107.5, np.nan), truth, height,
                      np.full(g.shape, 100.0), dist)  # fmt: skip
    assert out["first row (0-45 m)"]["real_buildings"] == 2
    assert out["first row (0-45 m)"]["present"] == 0.5
    assert out["behind (45-120 m)"]["present"] == 0.0
    assert out["height"] == {"n": 1, "median_error_m": 0.5, "within_1_5_m": 1.0}


def test_paved_width_and_widths(rc):
    m = rc.measure
    hard = np.zeros(57, bool)
    hard[18:41] = True
    hard[25] = False  # a one-cell gap ends the road at gap = 0.5 m
    a = m.paved_width(hard, 0.5)
    assert a == (1.0, 6.5)
    assert m.paved_width(np.ones(57, bool), 0.5) is None
    assert m.paved_width(np.zeros(57, bool), 0.5) is None
    w = m.widths(np.array([14.0, 14.0, 9.0]), np.array([9.0, 10.0, 9.0]))
    assert w["median_difference_m"] == -4.0 and w["over_2_m_too_narrow"] == 0.667


def test_paved_and_driveways(rc):
    m = rc.measure
    px = np.array([[[150, 150, 148, 120], [90, 110, 70, 200]]], np.uint8)
    assert m.paved(px).tolist() == [[True, False]]
    yard = np.ones((2, 4), bool)
    real = np.array([[1, 1, 0, 0]] * 2, bool)
    ours = np.array([[0, 1, 1, 0]] * 2, bool)
    d = m.driveways(ours, real, yard)
    assert d["real_paved_we_have"] == 0.5 and d["our_paved_that_is_real"] == 0.5


def test_posts_counts_separate_tall_objects(rc):
    def post(x, h):
        return [[x, 5 + y, z] for y in (0, h / 2, h) for z in (-0.1, 0.1)]

    v = np.array(post(0, 8.2) + post(20, 8.2) + post(40, 2.5), float)
    got = rc.measure.posts(v, 7.0, 12.0)
    assert sorted(np.round(got[:, 0]).tolist()) == [0, 20]
    assert len(rc.measure.posts(np.zeros((0, 3)), 7.0, 12.0)) == 0


def _review(**views):
    return {"reviewer": "test", "views": views}


def test_scorecard_counts_and_compare(rc):
    card = rc.card
    r = _review(**{"01": {"faults": ["lamps"], "na": ["cars"], "sidewalks": [[1, 1], [1, 0]],
                          "lamps": [4, 1]}, "02": {"faults": []}})  # fmt: skip
    assert card.check_review(r, ["01", "02"]) == []
    s = card.review_scores(r)
    assert s["street objects"]["lamps"]["views_with_fault"] == 1
    assert s["street objects"]["lamps"]["views_judged"] == 2
    assert s["life"]["cars"]["views_judged"] == 1
    assert s["roadside"]["sidewalk_sides"]["right"] == 1
    points = [{"n": "01", "date": "2019-10", "on_route": True}, {"n": "02", "date": "2016-09"}]
    old = card.build(points, r, {"trees": {"cover": 0.2}}, "t", "a")
    assert old["seen"]["street objects"]["lamps"]["on_route"] == [1, 1]
    assert old["views_on_route"] == 1
    assert "overall" not in old and old["photo_dates"] == ["2016", "2019"]
    new = card.build(points, _review(**{"01": {}, "02": {}}), {"trees": {"cover": 0.3}}, "t", "b")
    lines = card.compare(old, new)
    assert "measured/trees/cover: 0.2 -> 0.3" in lines
    assert any(x.startswith("seen/street objects/lamps/views_with_fault: 1 -> 0") for x in lines)
    assert card.compare(old, json.loads(json.dumps(old))) == []


def test_review_problems_are_named(rc):
    bad = _review(**{"01": {"faults": ["nope"]}, "09": {}})
    text = " ".join(rc.card.check_review(bad, ["01", "02"]))
    assert "nope" in text and "09" in text and "02 was not reviewed" in text


def test_work_folder_must_be_outside_a_checkout(rc, tmp_path):
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(SystemExit):
        rc.check.outside_git(tmp_path / "repo" / "shots")
    assert rc.check.outside_git(tmp_path / "work").is_dir()
