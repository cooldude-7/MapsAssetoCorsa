"""The quick versions of slow steps give what the slow ones gave."""

from __future__ import annotations

import time

import numpy as np
import pytest
import shapely

from driftmaps import build
from driftmaps.ac import saved as sv
from driftmaps.geometry.clip import local_parts
from driftmaps.parallel import on_threads
from driftmaps.rows import unique_rows


@pytest.fixture(autouse=True)
def _default_folder(monkeypatch):
    monkeypatch.setattr(sv, "_root", None)


@pytest.mark.parametrize("scale", [5, 10**6, 2**40])
def test_unique_rows_is_np_unique(scale):
    rng = np.random.default_rng(1)
    key = rng.integers(-9, 9, (400, 2)) * scale + rng.integers(0, 2, (400, 2))
    want = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    got = unique_rows(key, return_index=True, return_inverse=True, return_counts=True)
    for a, b in zip(want, got, strict=True):
        np.testing.assert_array_equal(a.reshape(b.shape), b)
    np.testing.assert_array_equal(unique_rows(key), want[0])


def test_unique_rows_of_nothing():
    rows, inv = unique_rows(np.zeros((0, 2), int), return_inverse=True)
    assert rows.shape == (0, 2) and inv.shape == (0,)


def test_local_parts_overlap_like_the_whole():
    rng = np.random.default_rng(2)
    lines = shapely.linestrings(rng.uniform(-300, 300, (12, 2, 2)))
    town = shapely.union_all(shapely.buffer(lines, 6.0))
    at = rng.uniform(-350, 350, (3000, 1, 2))
    tris = shapely.polygons(at + rng.uniform(-8, 8, (3000, 3, 2)))
    tris[0] = shapely.box(-250, -250, 250, 250)  # bigger than a cell
    near = local_parts(town, tris)
    assert near[0] is town
    np.testing.assert_array_equal(shapely.intersects(near, tris), shapely.intersects(town, tris))
    want = shapely.area(shapely.intersection(town, tris))
    np.testing.assert_allclose(shapely.area(shapely.intersection(near, tris)), want, atol=1e-7)


def test_saved_paints_once_and_survives_damage(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMAPS_CACHE_DIR", str(tmp_path))
    calls = []

    def paint():
        calls.append(1)
        return b"a texture"

    assert [sv.saved("x", paint) for _ in range(3)] == [b"a texture"] * 3
    assert len(calls) == 1
    (file,) = [p for p in (tmp_path / "textures").rglob("*") if p.is_file()]
    file.write_bytes(file.read_bytes()[:-1])
    assert sv.saved("x", paint) == b"a texture" and len(calls) == 2
    assert sv.saved("x", paint) == b"a texture" and len(calls) == 2
    assert sv.saved("y", lambda: b"other") == b"other"


def test_saved_paints_again_when_the_code_changes(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMAPS_CACHE_DIR", str(tmp_path))
    assert sv._fingerprint()
    assert sv.saved("x", lambda: b"old") == b"old"
    monkeypatch.setattr(sv, "_fingerprint", lambda: "another")
    assert sv.saved("x", lambda: b"new") == b"new"


def test_saved_without_a_folder_still_paints(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("in the way")
    monkeypatch.setenv("DRIFTMAPS_CACHE_DIR", str(tmp_path / "file"))
    assert sv.saved("x", lambda: b"painted") == b"painted"


def test_on_threads_keeps_the_order_and_passes_errors_on():
    assert on_threads(lambda x: x * x, range(50)) == [x * x for x in range(50)]
    with pytest.raises(ZeroDivisionError):
        on_threads(lambda x: 1 / x, [1, 0, 2])


def test_saved_twice_at_once_paints_once(tmp_path, monkeypatch):
    monkeypatch.setenv("DRIFTMAPS_CACHE_DIR", str(tmp_path / "default"))
    sv.keep_in(tmp_path / "mine")
    calls = []

    def paint():
        calls.append(1)
        time.sleep(0.1)
        return b"slow"

    assert on_threads(lambda _: sv.saved("slow one", paint), range(4)) == [b"slow"] * 4
    assert len(calls) == 1
    assert (tmp_path / "mine" / "textures").is_dir() and not (tmp_path / "default").exists()


def test_paint_ahead_covers_what_a_build_asks_for(tmp_path, monkeypatch):
    names = []
    monkeypatch.setattr(build, "saved", lambda name, paint: names.append(name) or b"")
    monkeypatch.setattr(build, "roadside_texture", lambda: names.append("roadside"))
    for fn in (build._texture_data, build._atlas):
        fn.cache_clear()
    try:
        build.paint_ahead(tmp_path, "high")
    finally:
        for fn in (build._texture_data, build._atlas):
            fn.cache_clear()
    assert {"trees dm_trees.dds", "walls dm_buildings.dds 2048", "roadside"} <= set(names)
    assert "ground asphalt.dds" in names and "ground curb.png" in names
