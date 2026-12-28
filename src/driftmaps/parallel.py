"""Threads for downloads that stop when the build is cancelled."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager


@contextmanager
def pool(workers: int) -> Iterator[ThreadPoolExecutor]:
    """A `ThreadPoolExecutor` that, unlike its own `with`, drops the waiting work when an
    exception leaves the block. After an error it still waits for the calls under way, so none
    goes on behind the caller's back; a cancelled build (`app.jobs.BuildCancelled`, no
    `Exception`) doesn't wait for them."""
    ex = ThreadPoolExecutor(workers)
    try:
        yield ex
    except BaseException as e:
        ex.shutdown(wait=isinstance(e, Exception), cancel_futures=True)
        raise
    ex.shutdown()
