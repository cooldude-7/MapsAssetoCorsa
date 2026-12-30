"""Closing the app's window during a build never loses the map silently (Windows).

The app lives in a console window; when it is closed, Windows ends the process within seconds
and nothing can stop that or ask a question in time. So the moment the window closes during a
build (`install` hooks the console's close event), the app starts a copy of itself without a
window (`spawn_background`). That copy waits for the old one to go, then asks in a message box:
keep building in the background, or stop? "Yes" continues the cut-off map the way "Continue
this map" does (`app.unfinished`: downloads reused, building steps again), says when it is
ready and then closes itself once nobody uses the page; "No" notes the map as stopped, so the
page offers it again next time. Either way the build's note stays on disk.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = [
    "ENV_BACKGROUND",
    "background",
    "child_command",
    "install",
    "is_background",
    "on_close",
    "question",
    "spawn_background",
    "wait_for_old",
]

log = logging.getLogger(__name__)

ENV_BACKGROUND = "ACMG_BACKGROUND_BUILD"  # set for the copy that asks and builds on
TITLE = "Assetto Corsa Map Generator"
CTRL_CLOSE_EVENT = 2
PAGE_OPEN_S = 20.0  # an API call this recent: the page is open and shows the result itself
IDLE_S = 600.0  # the windowless copy closes itself after this long without the page
_handlers: list[Any] = []  # the console handler must stay referenced


def is_background(env: dict | None = None) -> bool:
    """True in the copy started by `spawn_background`. The mark is taken out of the
    environment, so nothing this copy starts later (the updater) inherits it."""
    env = os.environ if env is None else env
    return env.pop(ENV_BACKGROUND, "") == "1"


def child_command(
    data_dir: Path | str,
    port: int | None = None,
    frozen: bool | None = None,
    executable: str | None = None,
) -> list[str]:
    """The command line of the windowless copy: the same app on the same data folder and
    the same port (the open page keeps working)."""
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    exe = executable or sys.executable
    head = [exe] if frozen else [exe, "-m", "driftmaps.app"]
    where = ["--port", str(int(port))] if port else []
    return [*head, "--no-browser", "--data-dir", str(data_dir), *where]


def spawn_background(data_dir: Path | str, port: int | None = None) -> bool:
    """Start the windowless copy, detached from this console so it outlives the window."""
    cmd = child_command(data_dir, port)
    env = {**os.environ, ENV_BACKGROUND: "1", "PYINSTALLER_RESET_ENVIRONMENT": "1"}
    quiet = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL,
             "stderr": subprocess.DEVNULL, "close_fds": True}  # fmt: skip
    if sys.platform != "win32":
        tries: list[dict] = [{"start_new_session": True}]
    else:  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP (| CREATE_BREAKAWAY_FROM_JOB)
        tries = [{"creationflags": 0x8 | 0x200 | 0x01000000}, {"creationflags": 0x8 | 0x200}]
    for extra in tries:
        try:
            subprocess.Popen(cmd, env=env, **quiet, **extra)  # noqa: S603 - our own exe
            return True
        except OSError as exc:
            log.warning("could not start the background copy: %s", exc)
    return False


def on_close(app: Any, spawn: Callable[..., bool] = spawn_background) -> bool:
    """The window is closing: if a map is being built, hand over to a windowless copy.
    True if one was started."""
    if not any(hasattr(j.request, "track_id") for j in app.jobs.active()):
        return False
    log.info("the window was closed during a build: starting the background copy")
    return bool(spawn(app.settings.data_dir, getattr(app, "port", None)))


def install(app: Any) -> bool:
    """Hook the console's close button (Windows only). True if the hook is in place."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        routine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

        def handler(event: int) -> bool:
            if event == CTRL_CLOSE_EVENT:
                try:
                    on_close(app)
                except Exception:  # the window closes whatever happens here
                    log.exception("the close hook failed")
            return False  # not handled: Windows goes on and ends the app

        _handlers.append(routine(handler))
        return bool(ctypes.windll.kernel32.SetConsoleCtrlHandler(_handlers[-1], True))
    except Exception:  # no console, or an odd Windows: the app works without the hook
        log.warning("could not hook the window's close button", exc_info=True)
        return False


def wait_for_old(
    running: Callable[[], object], timeout_s: float = 20.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:  # fmt: skip
    """Wait until the app whose window was closed has gone (it holds the port). True if so."""
    end = time.monotonic() + timeout_s
    while running():
        if time.monotonic() >= end:
            return False
        sleep(0.25)
    return True


def _message_box(text: str, flags: int) -> int:
    import ctypes

    return int(ctypes.windll.user32.MessageBoxW(None, text, TITLE, flags | 0x40000 | 0x10000))


def _ask(text: str) -> bool:
    """Yes/No in a message box on top (Windows); elsewhere: yes, keep building."""
    if sys.platform != "win32":
        return True
    try:
        return _message_box(text, 0x4 | 0x20) == 6  # MB_YESNO | MB_ICONQUESTION -> IDYES
    except Exception:
        log.warning("could not ask whether to keep building", exc_info=True)
        return True  # a build nobody stopped goes on


def _tell(text: str) -> None:
    log.info("%s", text)
    if sys.platform == "win32":
        try:
            _message_box(text, 0x40)  # MB_ICONINFORMATION
        except Exception:
            pass


def _track_id(job: Any) -> str | None:
    return getattr(job.request, "track_id", None)


def question(notes: list[dict], typical: str = "") -> str:
    """What the message box asks after the window was closed during a build."""
    first = notes[0]
    name = first.get("name") or first.get("track_id")
    pct = int(round(100 * float(first.get("progress") or 0.0)))
    more = f" (and {len(notes) - 1} more)" if len(notes) > 1 else ""
    took = f" (a map like this took {typical} here)" if typical else ""
    return (
        f'You closed the Map Generator while it was making "{name}"{more}: {pct}% done.\n\n'
        "Keep making it in the background?\n\n"
        "Yes - it goes on without a window, and a message tells you when the map is ready. "
        f"Its building steps start again{took}; everything it downloaded is kept.\n\n"
        "No - stop now. The next time you open the app it offers to continue this map."
    )


def background(
    app: Any,
    stop: Callable[[], None],
    ask: Callable[[str], bool] = _ask,
    tell: Callable[[str], None] = _tell,
    idle_s: float = IDLE_S,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """What the windowless copy does: ask, continue the cut-off maps, say how it went, and
    stop serving (`stop`) once nobody uses the page."""
    from driftmaps.app import eta

    notes = [n for n in app.unfinished.all() if n.get("state") == "running"]
    if not notes:
        stop()
        return
    notes.reverse()  # oldest first: the order they were asked for
    history = eta.load_history(app.settings.data_dir / eta.HISTORY_FILE)
    kind = "area" if notes[0]["body"].get("area") is not None else "route"
    typical = eta.typical_total_s(history, kind)
    if not ask(question(notes, eta.say_span(typical) if typical else "")):
        for n in notes:
            app.unfinished.end(n["track_id"], "stopped")
        stop()
        return
    jobs, lines = [], []
    for n in notes:
        name = n.get("name") or n["track_id"]
        try:
            jobs.append((name, app.jobs.get(app.continue_build(n["track_id"])["job_id"])))
        except Exception as exc:  # e.g. its road is gone: say so below
            mine = [j for j in app.jobs.active() if _track_id(j) == n["track_id"]]
            if mine:  # continued from the page while the question was open: the same build
                jobs.append((name, mine[0]))
            else:
                lines.append(f'"{name}" could not be continued: {exc}')
    while any(j is not None and j.snapshot()["state"] in ("queued", "running") for _, j in jobs):
        sleep(1.0)
    for name, job in jobs:
        snap = job.snapshot() if job is not None else {"state": "error", "error": "lost"}
        if snap["state"] == "done":
            where = (
                "It is installed: look for it in Content Manager."
                if ((snap.get("result") or {}).get("installed_to"))
                else "It is in My tracks."
            )
            lines.append(f'"{name}" is ready. {where}')  # fmt: skip
        elif snap["state"] == "cancelled":
            lines.append(f'"{name}" was stopped. The app offers to continue it.')
        else:
            lines.append(f'"{name}" failed: {snap.get("error") or "see the log"} '
                         "Open the app to continue it.")  # fmt: skip
    if time.monotonic() - getattr(app, "last_call", 0.0) > PAGE_OPEN_S:
        tell("\n\n".join(lines))  # nobody is looking at the page
    # Someone may have opened the page meanwhile: serve on while it is used.
    while app.jobs.active() or time.monotonic() - getattr(app, "last_call", 0.0) < idle_s:
        if getattr(app, "last_call", 0.0) == 0.0:
            break  # the page was never opened
        sleep(1.0)
    stop()
