"""Painted textures kept on disk between runs.

Painting and compressing them takes most of a minute and they never change, so each is saved in
`<cache>/textures/<fingerprint>/` the first time. The fingerprint covers the code that paints
(works in the packaged app too, which has no source files) and the libraries it paints with: a new
version of either paints again. A file that is damaged or can't be written is no error."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib.util
import os
import pkgutil
import shutil
import threading
import types
from collections.abc import Callable
from pathlib import Path

__all__ = ["keep_in", "saved"]

_DIGEST = 32
KEEP = 3  # versions
_root: Path | None = None  # the cache folder (`keep_in`); None: the default one
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def keep_in(cache_dir: Path | None) -> None:
    """The cache folder to save in from now on."""
    global _root
    _root = Path(cache_dir) if cache_dir else None


def _feed(h, code: types.CodeType) -> None:
    h.update(code.co_code)
    h.update(repr((code.co_name, code.co_names, code.co_varnames)).encode())
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            _feed(h, c)
        else:  # (a set's order changes from run to run)
            h.update(repr(sorted(map(repr, c)) if isinstance(c, frozenset) else c).encode())


@functools.cache
def _fingerprint() -> str | None:
    """Of every module that paints; None when their code can't be read."""
    import numpy
    import PIL
    import scipy

    import driftmaps.ac as ac

    h = hashlib.sha256(repr((numpy.__version__, PIL.__version__, scipy.__version__)).encode())
    names = [f"driftmaps.ac.{m.name}" for m in pkgutil.iter_modules(ac.__path__)
             if "texture" in m.name or "paint" in m.name]  # fmt: skip
    try:
        for name in [*sorted(names), "driftmaps.build"]:
            code = importlib.util.find_spec(name).loader.get_code(name)
            if code is None:
                return None
            _feed(h, code)
    except (AttributeError, ImportError, OSError):
        return None
    return h.hexdigest()[:20] if names else None


def _folder() -> Path | None:
    from driftmaps.elevation.sources import default_cache_dir

    mark = _fingerprint()
    return (_root or default_cache_dir()) / "textures" / mark if mark else None


def saved(name: str, paint: Callable[[], bytes]) -> bytes:
    """The bytes `paint()` makes, from the disk when it has been painted before. `name` says
    which texture it is and everything it was asked for (size, words on it). Asked for twice at
    once (the app paints ahead while a build starts), it is painted once."""
    with _guard:
        lock = _locks.setdefault(name, threading.Lock())
    with lock:
        return _saved(name, paint)


def _saved(name: str, paint: Callable[[], bytes]) -> bytes:
    try:
        folder = _folder()
    except OSError:
        folder = None
    if folder is None:
        return paint()
    path = folder / hashlib.sha256(name.encode()).hexdigest()[:24]
    with contextlib.suppress(OSError):
        got = path.read_bytes()
        if hashlib.sha256(got[_DIGEST:]).digest() == got[:_DIGEST]:
            return got[_DIGEST:]
    data = paint()
    with contextlib.suppress(OSError):
        if not folder.is_dir():
            folder.mkdir(parents=True, exist_ok=True)
            for old in sorted(folder.parent.iterdir(), key=os.path.getmtime)[:-KEEP]:
                shutil.rmtree(old, ignore_errors=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(hashlib.sha256(data).digest() + data)
        tmp.replace(path)
    return data
