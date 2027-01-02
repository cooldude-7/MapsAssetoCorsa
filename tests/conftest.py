"""Shared test setup.

Every test runs without a downloaded offline region database (`driftmaps.geo.offline`): the
lookup folder is an empty temporary one, so a developer's real `<app data>/offline/ontario.sqlite`
never changes what the Overpass-path tests see. Tests that want a database build one and point
`DRIFTMAPS_OFFLINE_DIR` (or `offline.configure`) at it.

No test uses a Mapillary token unless it brings its own: the app's built-in one
(`geo.mapillary.DEFAULT_CLIENT_TOKEN`) is blanked and `$DRIFTMAPS_MAPILLARY_TOKEN` unset.
"""

from __future__ import annotations

import pytest


@pytest.fixture(scope="session")
def _empty_offline_dir(tmp_path_factory: pytest.TempPathFactory):
    return tmp_path_factory.mktemp("no-offline-db")


@pytest.fixture(autouse=True)
def _no_offline_region_db(_empty_offline_dir, monkeypatch: pytest.MonkeyPatch):
    from driftmaps.geo import offline

    monkeypatch.setenv(offline.ENV_OFFLINE_DIR, str(_empty_offline_dir))
    offline.configure(None)
    yield
    offline.configure(None)


@pytest.fixture(autouse=True)
def _no_mapillary_token(monkeypatch: pytest.MonkeyPatch):
    from driftmaps.geo import mapillary

    monkeypatch.setattr(mapillary, "DEFAULT_CLIENT_TOKEN", "")
    monkeypatch.delenv(mapillary.ENV_TOKEN, raising=False)
    mapillary.reset_builtin_state()
    yield
    mapillary.reset_builtin_state()


@pytest.fixture(autouse=True)
def _no_processes(monkeypatch):
    """Work stays in the tests' own process (`test_parallel.py` asks for others)."""
    monkeypatch.setenv("DRIFTMAPS_PROCESSES", "0")


@pytest.fixture(autouse=True)
def _no_aerial_network(monkeypatch: pytest.MonkeyPatch):
    """No test downloads aerial photos: the opener fails at once (tests bring their own)."""
    from driftmaps.geo import aerial

    def blocked(req, timeout):
        raise aerial.AerialBlocked("network disabled in tests")

    monkeypatch.setattr(aerial, "_open", blocked)
    yield


@pytest.fixture(autouse=True)
def _no_roadside_network(monkeypatch: pytest.MonkeyPatch):
    """No test asks Overpass for fences, fields and landmarks (tests bring their own answers)."""
    from driftmaps.geo import landmarks, open_ground, roadside_osm

    def blocked(*args, **kwargs):
        raise roadside_osm.OverpassError("network disabled in tests")

    monkeypatch.setattr(roadside_osm, "post_query", blocked)
    monkeypatch.setattr(landmarks, "post_query", blocked)
    monkeypatch.setattr(open_ground, "post_query", blocked)


@pytest.fixture(autouse=True)
def _no_lidar_network(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """No test downloads lidar point clouds: the opener fails at once (tests bring their own),
    except the live tests (`-m network`)."""
    from driftmaps.geo import lidar

    if request.node.get_closest_marker("network") is not None:
        yield
        return

    def blocked(req, timeout):
        raise lidar.LidarBlocked("network disabled in tests")

    monkeypatch.setattr(lidar, "_open", blocked)
    yield


@pytest.fixture(autouse=True)
def _errors_are_seen(monkeypatch: pytest.MonkeyPatch):
    """A step that only leaves something out of the map when it fails, fails the test."""
    from driftmaps import build

    monkeypatch.setattr(build, "EXTRAS_MAY_FAIL", False)
