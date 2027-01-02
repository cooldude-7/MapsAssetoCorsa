"""Work in separate processes (`parallel.apart`) gives what one process gives, in order."""

import os
import pickle

import numpy as np
import pytest
import shapely

from driftmaps import parallel
from driftmaps.geometry import aerial_ground, network


def _whose(k):
    return k * k, os.getpid()


def _no_photo(request, timeout):
    raise OSError("offline")


def _fails(k):
    raise ValueError(f"no {k}")


def test_jobs_go_to_other_processes_and_come_back_in_order(monkeypatch):
    monkeypatch.setenv(parallel.APART_ENV, "2")
    with parallel.crew():
        got = parallel.apart(_whose, range(20))
        assert [v for v, _ in got] == [k * k for k in range(20)]
        assert os.getpid() not in {p for _, p in got} and len({p for _, p in got}) <= 2
        # What is wrong with a job is told as if it had been done here; then no more processes.
        with pytest.raises(ValueError, match="no 0"):
            parallel.apart(_fails, range(9))
        assert {p for _, p in parallel.apart(_whose, range(9))} == {os.getpid()}
    assert parallel._crew is None


def test_without_a_crew_or_for_a_few_jobs_it_stays_here(monkeypatch):
    here = {os.getpid()}
    assert {p for _, p in parallel.apart(_whose, range(20))} == here
    monkeypatch.setenv(parallel.APART_ENV, "2")
    with parallel.crew():
        assert {p for _, p in parallel.apart(_whose, range(3))} == here
        # What cannot be sent is done here too.
        assert parallel.apart(lambda k: k + 1, range(12)) == list(range(1, 13))
    monkeypatch.setenv(parallel.APART_ENV, "0")
    with parallel.crew():
        assert {p for _, p in parallel.apart(_whose, range(20))} == here


def test_the_photo_reader_and_a_place_survive_the_way():
    from driftmaps.geo.aerial import AerialSource
    from driftmaps.geo.project import LocalProjection

    ground = aerial_ground.AerialGround(
        AerialSource(None, offline=True, opener=_no_photo), LocalProjection(43.4, -79.8)
    )
    ground.src.notify = lambda n: None
    photo = network._shipped(aerial_ground.Pixels(ground, 0.2))
    assert isinstance(photo, bytes)
    assert np.isnan(network._unpacked(photo)(np.zeros((3, 2)))).all()
    assert ground.src.notify is not None  # (this one's own is left alone)

    road, disc = shapely.box(-40, -4, 40, 4), shapely.Point(0, 0).buffer(30.0)
    place = network._Place(photo, np.zeros(2), 12.0, 20.0, 0.3, None, disc, road, None, None,
                           None, None, None, [], [], False)  # fmt: skip
    there = pickle.loads(pickle.dumps(place))
    assert network._fit_place(there) == network._fit_place(place)
