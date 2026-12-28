"""The download threads: what happens to work under way when the block ends early."""

import threading
import time

import pytest

from driftmaps.app.jobs import BuildCancelled
from driftmaps.parallel import pool


def _leave_with(exc: type[BaseException]) -> tuple[list[int], float, threading.Event]:
    """Leave a pool of one worker with `exc` while its first of 5 calls is under way."""
    done: list[int] = []
    begun, let_go = threading.Event(), threading.Event()

    def call(i: int) -> None:
        begun.set()
        let_go.wait(0.5)
        done.append(i)

    t = time.perf_counter()
    with pytest.raises(exc), pool(1) as ex:
        for i in range(5):
            ex.submit(call, i)
        assert begun.wait(5)
        raise exc("stop")
    return done, time.perf_counter() - t, let_go


def test_after_an_error_nothing_goes_on_behind_the_caller():
    done, _, _ = _leave_with(ValueError)
    assert done == [0]  # the call under way was waited for, the waiting ones dropped


def test_a_cancelled_build_waits_for_nothing():
    done, seconds, let_go = _leave_with(BuildCancelled)
    assert done == [] and seconds < 0.45
    let_go.set()
