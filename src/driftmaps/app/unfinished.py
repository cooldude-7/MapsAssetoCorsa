"""Builds that didn't finish, so the same map can be continued with one click.

When a build starts, what was asked for (the `/api/build` body: the route's id or the free roam
corners, the name and the options; never a token) goes into `<data folder>/unfinished/
<track id>.json`, with the progress as it moves. A finished build removes its file. A file
that is left over is a build that was stopped ("stopped"), failed ("failed") or was cut off by
the app closing or crashing (still "running" when nobody runs it: "closed"). Continuing sends
the same body to the builder again: every download is reused from the cache, the building
steps themselves start over (they aren't saved part-way).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from pathlib import Path

__all__ = ["BODY_KEYS", "Unfinished"]

log = logging.getLogger(__name__)

BODY_KEYS = ("area", "route_id", "loop", "name", "track_id", "install", "options")
SAVE_EVERY_S = 3.0  # the progress goes to disk at most this often (and at every new step)
_ID_RE = re.compile(r"^[a-z0-9_]{1,100}$")


class Unfinished:
    """The unfinished builds of one data folder. Never raises for disk trouble: losing the
    note must not break a build."""

    def __init__(self, folder: Path | str) -> None:
        self.folder = Path(folder)
        self._lock = threading.Lock()
        self._saved: dict[str, tuple[float, str]] = {}  # track id -> (when, step) last written

    def _path(self, track_id: str) -> Path | None:
        return self.folder / f"{track_id}.json" if _ID_RE.match(str(track_id)) else None

    def _read(self, path: Path) -> dict | None:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        ok = isinstance(data, dict) and isinstance(data.get("body"), dict) and data.get("track_id")
        return data if ok else None

    def _write(self, path: Path, data: dict) -> None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf-8")
            tmp.replace(path)
        except (OSError, TypeError, ValueError) as exc:
            log.warning("could not note the unfinished build: %s", exc)

    def begin(self, track_id: str, name: str, body: dict) -> None:
        """A build of `track_id` starts: remember what was asked for."""
        path = self._path(track_id)
        if path is None or not isinstance(body, dict):
            return
        now = time.time()
        with self._lock:
            self._saved[track_id] = (time.monotonic(), "")
            self._write(path, {
                "track_id": track_id,
                "name": str(name),
                "body": {k: body[k] for k in BODY_KEYS if k in body},
                "state": "running",
                "progress": 0.0,
                "step": "",
                "error": None,
                "started": now,
                "updated": now,
            })  # fmt: skip

    def progress(self, track_id: str, progress: float, step: str) -> None:
        """Note how far the build is (cheap: written at new steps and every few seconds)."""
        label = str(step).split(" (")[0]
        with self._lock:
            last = self._saved.get(track_id)
            now = time.monotonic()
            if last is None or (label == last[1] and now - last[0] < SAVE_EVERY_S):
                return
            self._saved[track_id] = (now, label)
            path = self._path(track_id)
            data = self._read(path) if path is not None else None
            if data is None:
                return
            data.update(progress=round(float(progress), 4), step=label, updated=time.time())
            self._write(path, data)

    def end(self, track_id: str, state: str, error: str | None = None) -> None:
        """The build ended without a track: "stopped" (by the user) or "failed"."""
        with self._lock:
            self._saved.pop(track_id, None)
            path = self._path(track_id)
            data = self._read(path) if path is not None else None
            if data is None:
                return
            data.update(state=state, error=error, updated=time.time())
            self._write(path, data)

    def done(self, track_id: str) -> None:
        """The track was built (or the user doesn't want it any more): forget the note."""
        with self._lock:
            self._saved.pop(track_id, None)
            path = self._path(track_id)
            if path is not None:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    log.warning("could not remove the note of the unfinished build: %s", exc)

    def get(self, track_id: str) -> dict | None:
        path = self._path(track_id)
        return self._read(path) if path is not None else None

    def all(self) -> list[dict]:
        """Every note, newest first."""
        try:
            paths = list(self.folder.glob("*.json"))
        except OSError:
            return []
        notes = [n for n in (self._read(p) for p in paths) if n is not None]
        return sorted(notes, key=lambda n: -float(n.get("updated") or 0.0))
