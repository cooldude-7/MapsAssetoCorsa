"""Threads that stop when the build is cancelled: for downloads, and for the work numpy and GEOS
do without holding Python up. And processes (`apart`), for what Python itself is busy with."""

from __future__ import annotations

import logging
import multiprocessing
import os
import threading
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager

log = logging.getLogger(__name__)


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


# Processes: no more than this, each with so much memory besides what the build itself needs. They
# take a few seconds to start, which a handful of jobs does not pay for.
APART_MOST, APART_MB, APART_KEEP_MB, APART_LEAST = 16, 700, 5000, 8
APART_ENV = "DRIFTMAPS_PROCESSES"  # how many instead; 0: none


def processes() -> int:
    """How many processes may work for a build on this computer (less than 2: none)."""
    asked = os.environ.get(APART_ENV, "")
    if asked.isdigit():
        return int(asked)
    from driftmaps.pc_specs import _ram_mb

    try:
        ram = _ram_mb() or 0
    except (OSError, ValueError, AttributeError):
        ram = 0
    return max(0, min(APART_MOST, (os.cpu_count() or 1) - 1, (ram - APART_KEEP_MB) // APART_MB))


def _begin() -> None:
    """In each process, before its first job."""
    global WORKERS
    WORKERS = 1  # (the others have the other cores)
    parent = multiprocessing.parent_process()

    def follow() -> None:  # the app was closed or killed: nobody waits for this any more
        parent.join()
        os._exit(1)

    if parent is not None:
        threading.Thread(target=follow, daemon=True, name="follow").start()


class _Crew:
    """The processes of one build, started when there is work for them."""

    def __init__(self) -> None:
        self.size = processes()
        self.pool: ProcessPoolExecutor | None = None
        self.failed = self.size < 2

    def run(self, fn: Callable, items: list) -> list:
        if self.pool is None:
            # "spawn": Windows' only kind; the same everywhere
            self.pool = ProcessPoolExecutor(
                self.size, multiprocessing.get_context("spawn"), initializer=_begin
            )
        out: list = [None] * len(items)
        todo, under_way = iter(enumerate(items)), {}
        while True:
            while len(under_way) < 2 * self.size:  # (not all at once: each job is a few MB)
                k, item = next(todo, (None, None))
                if k is None:
                    break
                under_way[self.pool.submit(fn, item)] = k
            if not under_way:
                return out
            # (short waits, so that a cancelled build stops here soon)
            for f in wait(under_way, timeout=0.5, return_when=FIRST_COMPLETED).done:
                out[under_way.pop(f)] = f.result()

    def stop(self) -> None:
        pool, self.pool = self.pool, None
        if pool is None:
            return
        at_work = list((pool._processes or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for p in at_work:
            p.terminate()


_crew: _Crew | None = None


@contextmanager
def crew() -> Iterator[None]:
    """While this is open `apart` has processes, which all end with it. Also a decorator."""
    global _crew
    if _crew is not None:
        yield
        return
    _crew = _Crew()
    try:
        yield
    finally:
        mine, _crew = _crew, None
        mine.stop()


def apart[T, R](fn: Callable[[T], R], items: Iterable[T], least: int = APART_LEAST) -> list[R]:
    """`[fn(x) for x in items]` in several processes: `fn` is a module's own function, and it,
    the items and the results can be pickled. Inside a `crew`; without one, for fewer than `least`
    items or where processes do not work, `on_threads`."""
    items, mine = list(items), _crew
    if mine is None or mine.failed or len(items) < (2 if mine.pool else least):
        return on_threads(fn, items)
    try:
        return mine.run(fn, items)
    except Exception as e:  # noqa: BLE001 - whatever it is: it works without, or fails there too
        log.warning("no work in separate processes: %s: %s", type(e).__name__, str(e)[:200])
        mine.failed = True
        mine.stop()
        return on_threads(fn, items)
