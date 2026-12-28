"""Threads for downloads that stop when the build is cancelled."""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager


@contextmanager
def pool(workers: int) -> Iterator[ThreadPoolExecutor]:
    """A `ThreadPoolExecutor` that, unlike its own `with`, doesn't finish the waiting work
    first when an exception (a cancelled build, `app.jobs.BuildCancelled`) leaves the block."""
    ex = ThreadPoolExecutor(workers)
    try:
        yield ex
    except BaseException:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown()
