"""Oakville and Burlington downloaded ahead (driftmaps.app.ahead)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from driftmaps.app import ahead
from driftmaps.app.ahead import AheadManager, Item, Lane
from driftmaps.geo.town_area import near_roads

DOWNTOWN = shapely.box(-79.672, 43.444, -79.668, 43.447)


class Pieces:
    """A lane of made-up files: `bad[name]` tries fail first."""

    def __init__(self, n=6, bad=None, slow=0.0):
        self.there: set[int] = set()
        self.asked: list[int] = []
        self.bad, self.slow, self.n = dict(bad or {}), slow, n

    def lane(self, name="photos", **kw) -> Lane:
        def get(k):
            self.asked.append(k)
            time.sleep(self.slow)
            if self.bad.get(k, 0) > 0:
                self.bad[k] -= 1
                raise OSError("server busy")
            self.there.add(k)

        return Lane(name, lambda: [Item(10.0, lambda k=k: k in self.there, lambda k=k: get(k))
                                   for k in range(self.n)], **kw)  # fmt: skip


def manager(tmp_path, *pieces, waits=(0, 0, 0), **kw) -> AheadManager:
    return AheadManager(lambda: tmp_path, lambda cache, stop: [
        p.lane(f"kind{k}") for k, p in enumerate(pieces)], waits_s=waits, **kw)  # fmt: skip


def test_all_of_it_arrives_and_a_failed_piece_is_tried_again(tmp_path):
    a, b = Pieces(bad={2: 2}), Pieces(n=3)
    m = manager(tmp_path, a, b)
    assert m.status()["state"] == "none"
    m.start()
    assert m.wait(10)
    st = m.status()
    assert (st["state"], st["missing"], st["error"]) == ("done", 0, "")
    assert a.there == set(range(6)) and b.there == {0, 1, 2}
    assert a.asked.count(2) == 3 and a.asked.count(1) == 1


def test_what_never_arrives_is_told(tmp_path):
    a = Pieces(bad={0: 99})
    m = manager(tmp_path, a)
    m.start()
    assert m.wait(10)
    assert (m.status()["state"], m.status()["missing"]) == ("done", 1)
    a.bad.clear()
    m.start()  # "Try the rest again"
    assert m.wait(10)
    assert m.status()["missing"] == 0 and a.asked.count(1) == 1


def test_stop_and_continue(tmp_path):
    a = Pieces(n=40, slow=0.03)
    m = manager(tmp_path, a)
    assert m.start()["state"] == "running"
    while len(a.there) < 3:
        time.sleep(0.01)
    assert m.cancel() and m.wait(5)
    assert m.status()["state"] == "stopped" and len(a.there) < 40
    again = manager(tmp_path, a)  # the app was closed and opened
    assert again.status()["state"] == "stopped"
    a.slow = 0.0
    again.start()
    assert again.wait(10) and again.status()["state"] == "done"
    assert len(a.asked) <= 41  # nothing twice, but for the one under way


def test_closed_without_a_word_counts_as_stopped(tmp_path):
    manager(tmp_path)._save("running")
    assert manager(tmp_path).status()["state"] == "stopped"


def test_a_map_being_built_comes_first(tmp_path):
    building = threading.Event()
    building.set()
    a = Pieces()
    m = manager(tmp_path, a, busy=building.is_set)
    m.start()
    time.sleep(0.3)
    assert m.status()["state"] == "waiting" and not a.asked
    building.clear()
    assert m.wait(10) and len(a.there) == 6


def test_a_full_disk_stops_it(tmp_path, monkeypatch):
    monkeypatch.setattr(ahead.shutil, "disk_usage", lambda p: SimpleNamespace(free=2e9))
    m = manager(tmp_path, Pieces())
    m.start()
    assert m.wait(10)
    st = m.status()
    assert st["state"] == "error" and "disk space" in st["error"]


def test_the_list_itself_may_fail_at_first(tmp_path):
    a = Pieces()
    lane, tries = a.lane(), []
    plan = lane.plan

    def shaky():
        tries.append(1)
        if len(tries) < 2:
            raise OSError("no answer")
        return plan()

    lane.plan = shaky
    m = AheadManager(lambda: tmp_path, lambda c, s: [lane], waits_s=(0, 0, 0))
    m.start()
    assert m.wait(10) and m.status()["missing"] == 0 and len(a.there) == 6


def test_time_left_is_the_slowest_lane():
    now = time.monotonic()
    slow = Lane("a", list, todo_mb=1000, done_mb=100, got_mb=100, planned=True, began=now - 600)
    fast = Lane("b", list, todo_mb=1000, done_mb=900, got_mb=900, planned=True, began=now - 600)
    assert AheadManager._minutes_left([slow, fast]) in (90, 91)
    young = Lane("c", list, todo_mb=10, planned=True)
    assert AheadManager._minutes_left([slow, young]) is None
    assert AheadManager._minutes_left([]) is None  # the first second


# -- what is asked for -------------------------------------------------------------------------


def test_the_area_is_both_towns_without_the_lake():
    area = near_roads()
    assert area.is_valid
    for lon, lat in ((-79.6793, 43.4354), (-79.69, 43.42), (-79.796, 43.326), (-79.71, 43.44)):
        assert area.contains(shapely.Point(lon, lat))
    assert not area.contains(shapely.Point(-79.60, 43.38))


def tif(px: int) -> bytes:
    from rasterio.io import MemoryFile

    img = np.random.default_rng(1).integers(0, 255, (4, px, px), np.uint8)
    with MemoryFile() as mf:
        with mf.open(driver="GTiff", width=px, height=px, count=4, dtype="uint8") as ds:
            ds.write(img)
        return mf.read()


def test_photos_are_the_ones_a_build_asks_for(tmp_path, monkeypatch):
    """Every block a build reads along a street is in the cache afterwards."""
    from driftmaps.geo.aerial import AerialSource
    from driftmaps.geo.project import LocalProjection
    from driftmaps.geometry import aerial_ground as ag

    monkeypatch.setattr(ag, "BLOCK_PX", 32)  # (a small photo, the same grid idea)
    data = {}
    src = AerialSource(tmp_path, opener=lambda req, t: data.setdefault(
        ag.AerialGround.block_px(0.2), tif(32)), retries=0)  # fmt: skip
    monkeypatch.setattr(ag, "BLOCK_LEVELS", (0.4, 0.8))
    small = shapely.box(-79.6702, 43.4450, -79.6698, 43.4452)
    lane = ahead.photo_lane(tmp_path, small, src)
    items = lane.plan()
    assert items and not any(x.have() for x in items)
    for x in items:
        x.get()
    assert all(x.have() for x in items)
    ground = ag.AerialGround(AerialSource(tmp_path, offline=True), LocalProjection(43.4451, -79.67))
    xz = np.random.default_rng(2).uniform(-100, 100, (200, 2))
    for res in (0.4, 0.8):
        assert np.isfinite(ground.sample_at(xz, res)).all()
    assert ground.failed == 0


def test_heights_that_did_not_arrive_are_noticed(tmp_path):
    from driftmaps.elevation import sources

    def lost(lon, lat, cache_dir):
        def fail():
            raise sources.SourceUnavailable("no answer")

        with pytest.warns(UserWarning):
            sources._guard(SimpleNamespace(name="x"), fail, len(lon))

    lane = ahead.height_lane(tmp_path, DOWNTOWN, ground=lost, surface=lambda *a, **k: None)
    items = lane.plan()
    with pytest.raises(OSError):
        items[0].get()
    assert not items[0].have()
    items[-1].get()
    assert items[-1].have()


def test_signs_go_where_the_builds_look(tmp_path):
    from driftmaps.geo import mapillary as mly

    lane = ahead.sign_lane(tmp_path, DOWNTOWN, lambda: "MLY|test", lambda req, t: b'{"data": []}')
    items = lane.plan()
    for x in items:
        x.get()
        assert x.have()
    line = np.array([[-79.6715, 43.4445], [-79.6685, 43.4465]])
    assert mly.fetch_map_features(line, cache_dir=tmp_path, offline=True) == []


def test_stay_awake_is_harmless_elsewhere():
    with ahead.stay_awake():
        pass


def test_api(tmp_path, monkeypatch):
    from driftmaps.app.server import App
    from driftmaps.app.settings import Settings

    app = App(Settings(tmp_path))
    try:
        a = Pieces(n=400, slow=0.02)
        app.ahead = manager(tmp_path, a)
        assert app.ahead_action("start")["state"] == "running"
        assert "Continue" in app._update_blocker()
        assert app.ahead_action("cancel")["state"] == "stopped"
        assert app._update_blocker() is None
    finally:
        app.close()


def test_a_complete_download_of_an_older_app_offers_the_rest(tmp_path):
    a = Pieces()
    (tmp_path / "ahead.json").write_text('{"state": "done", "missing": 0, "date": "2026-12-01"}')
    m = manager(tmp_path, a)
    st = m.status()
    assert st["state"] == "more" and 0 < st["total_gb"] < 20
    assert not a.asked  # nothing starts by itself
    m.start()
    assert m.wait(10) and m.status()["state"] == "done"
