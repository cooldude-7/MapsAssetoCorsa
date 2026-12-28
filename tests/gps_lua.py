"""Runs the GPS app (csp/apps/acmg-gps) in a real LuaJIT, the Lua that CSP uses, via lupa."""

from __future__ import annotations

import json
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "csp" / "apps" / "acmg-gps"
STUB = Path(__file__).parent / "fixtures" / "gps_stub.lua"


def runtime(stub: bool = False):
    try:
        from lupa import luajit21 as lua
    except ImportError:
        from lupa import luajit20 as lua
    rt = lua.LuaRuntime(unpack_returned_tuples=True)
    rt.execute(f"package.path = [[{APP.as_posix()}/?.lua]]")
    if stub:
        rt.execute(STUB.read_text(encoding="utf-8"))
    return rt


class Game:
    """The whole app with a stand-in for CSP: a car that can be put anywhere, frames, clicks."""

    def __init__(self, nav=None, before: str = "", raw: str | None = None) -> None:
        self.rt = runtime(stub=True)
        self.g = self.rt.globals()
        self.stub = self.g.STUB
        text = raw if raw is not None else json.dumps(nav) if nav is not None else None
        if text is not None:
            self.stub.files["track/data/acmg_nav.json"] = text
        self.rt.execute("STUB.probing = false\n" + before)
        source = (APP / "acmg-gps.lua").read_text(encoding="utf-8")
        self.app = self.rt.execute(source)

    @property
    def nav(self):
        return self.app.nav

    def car(self, x, z, hx=0.0, hz=-1.0, kmh=0.0, y=0.0) -> None:
        c = self.g.CAR
        c.position.x, c.position.y, c.position.z = x, y, z
        c.look.x, c.look.z = hx, hz
        c.speedKmh = kmh

    def frame(self, dt: float = 1 / 60, window: bool = True, line: bool = True) -> None:
        self.stub.clock += dt
        self.g.script.update(dt)
        if window:
            self.g.script.windowMain(dt)
        if line:
            self.g.script.draw3D(dt)
        assert self.stub.balanced(), "a font, clip or path was left open"

    def frames(self, n: int, **kw) -> None:
        for _ in range(n):
            self.frame(**kw)

    def ready(self) -> Game:
        for _ in range(400):
            self.frame()
            if self.app.graph:
                return self
        raise AssertionError(f"not loaded: {self.app.text}")

    def search(self, text: str) -> list[str]:
        self.stub.clicks["search" if self.nav.state != "driving" else "find"] = True
        self.frame()
        self.stub.typed = text
        self.frame()
        self.frame()
        return [r.label for r in self.app.results.values()]

    def go(self, text: str, row: int = 1) -> None:
        self.search(text)
        self.stub.clicks[f"row{row}"] = True
        self.frame()
        self.frames(60)

    @property
    def log(self) -> str:
        return "\n".join(self.stub.log.values())

    def errors(self) -> list[str]:
        return [line for line in self.stub.log.values() if "ERROR" in line or "failed" in line]

    def drive(self, metres: float, kmh: float = 50.0, stop_at_arrival: bool = True) -> list[str]:
        """Follows the app's own route for a while; returns the turn texts seen, in order."""
        seen: list[str] = []
        dt, step = 0.1, kmh / 3.6 * 0.1
        gone = 0.0
        words = self.rt.eval("require('src/guide').words")
        while gone < metres:
            r = self.nav.route
            if r is None:
                break
            s = self.nav.s + step
            x, y, z = r.at(r, s)[:3]
            ax, _, az = r.at(r, s + 2)[:3]
            d = ((ax - x) ** 2 + (az - z) ** 2) ** 0.5
            old = self.g.CAR.look
            hx, hz = ((ax - x) / d, (az - z) / d) if d > 0.1 else (old.x, old.z)
            self.car(x, z, hx, hz, kmh, y)
            self.frame(dt)
            gone += step
            if self.nav.route and self.nav.turn:
                text = " / ".join(words(self.nav.turn))
                if not seen or seen[-1] != text:
                    seen.append(text)
        return seen
