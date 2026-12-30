"""The photo tiles of a free roam area (`geometry.area.plan_area_drape`): the image work runs
several tiles at once and must give exactly what one at a time gives. Made-up ground."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import shapely

from driftmaps.geometry import area as ga


class FakeGround:
    """Stands in for `AerialGround`: a photo made from each tile's own place."""

    def __init__(self, missing: int = -1) -> None:
        self.o = SimpleNamespace(colours="summer", detail=True)
        self.missing = missing

    def rects(self, rects):
        out = []
        for k, r in enumerate(rects):
            rng = np.random.default_rng(int(abs(r.u0) * 7 + abs(r.v0) * 13 + r.pw))
            img = rng.integers(0, 255, (r.ph, r.pw, 4), dtype=np.uint8)
            img[: r.ph // 2, :, 3] = 230  # lively plants in one half: grass for `lawn_fill`
            img[: r.ph // 2, :, 0] = 60
            out.append(None if k == self.missing else img)
        return out


def _terrain(half: float = 300.0, step: float = 50.0) -> SimpleNamespace:
    xs = np.arange(-half - 400.0, half + 400.0 + 1.0, step)
    gx, gz = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack([gx.ravel(), gz.ravel()], axis=1)
    n = len(xs)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (i * n + j).ravel()
    tris = np.concatenate([np.stack([a, a + n, a + 1], 1), np.stack([a + 1, a + n, a + n + 1], 1)])
    cent = pts[tris].mean(axis=1)
    return SimpleNamespace(points=pts, triangles=tris, near=np.abs(cent).max(axis=1) < 120.0)


def _plan(monkeypatch, serial: bool, missing: int = -1):
    monkeypatch.setattr(ga, "TILE_PX", 96)
    monkeypatch.setattr(ga, "FAR_TILE_PX", 48)
    seen = set()
    if serial:
        monkeypatch.setattr(ga, "on_threads", lambda fn, items: [fn(x) for x in items])
    else:
        real = ga.on_threads

        def spy(fn, items):
            def run(x):
                seen.add(threading.get_ident())
                return fn(x)

            return real(run, items)

        monkeypatch.setattr(ga, "on_threads", spy)
    roads = [shapely.LineString([(-300, 0), (300, 0)]).buffer(5.0),
             shapely.LineString([(40, -300), (40, 300)]).buffer(4.0)]
    paved = shapely.union_all(roads)
    lawn = shapely.LineString([(-300, 8), (300, 8)]).buffer(2.5)
    plan = ga.plan_area_drape(FakeGround(missing), _terrain(), paved,
                              (-300.0, -300.0, 300.0, 300.0), lawn)  # fmt: skip
    return plan, seen


def test_tiles_are_the_same_made_several_at_once_or_one_at_a_time(monkeypatch) -> None:
    one, _ = _plan(monkeypatch, serial=True)
    many, threads = _plan(monkeypatch, serial=False)
    assert len(one.tiles) == len(many.tiles) > 8 and one.failed == many.failed == 0
    assert len(threads) >= 1
    changed = 0
    for a, b in zip(one.tiles, many.tiles, strict=True):
        assert (a.band, a.key) == (b.band, b.key)
        assert np.array_equal(a.rgb, b.rgb)
        assert (a.mask is None) == (b.mask is None)
        if a.mask is not None:
            assert np.array_equal(a.mask, b.mask)
    # The work really ran: near a road and a lawn the photo is not what was fetched.
    for t in one.tiles:
        if t.mask is not None:
            raw = FakeGround().rects([t.rect])[0]
            changed += not np.array_equal(ga.summer_colours(raw), t.rgb)
    assert changed >= 2


def test_a_tile_without_a_photo_is_counted_and_left_plain(monkeypatch) -> None:
    plan, _ = _plan(monkeypatch, serial=False, missing=0)
    bare = [t for t in plan.tiles if t.rgb is None]
    assert plan.failed == len(bare) >= 1
    assert len({id(t.rect) for t in bare}) == 1  # one photo, under its near and its far part
    assert all(t.rgb is not None for t in plan.tiles if t.rect is not bare[0].rect)
