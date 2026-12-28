"""Threads that stop when the build is cancelled: for downloads, and for the work numpy and GEOS
do without holding Python up."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Iterator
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


WORKERS = max(1, min(8, os.cpu_count() or 1))


def on_threads[T, R](fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """`[fn(x) for x in items]`, several at a time. Only for `fn`s that spend their time in numpy
    or GEOS calls on whole arrays: Python itself runs one thread at a time."""
    items = list(items)
    if len(items) < 2 or WORKERS < 2:
        return [fn(x) for x in items]
    with pool(min(WORKERS, len(items))) as ex:
        return list(ex.map(fn, items))
