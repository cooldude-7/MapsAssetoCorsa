"""Pictures of the GPS app (csp/apps/acmg-gps) without the game: MOCK-UPS, not screenshots.

    python tools/gps_mockup.py OUT_DIR [--nav path/to/acmg_nav.json]

The real app runs in LuaJIT against tests/fixtures/gps_stub.lua, which records what it asks CSP to
draw; this script paints those calls. So the layout, colours, map and line are the app's own, but
the font, the smoothing and the scene behind are only an approximation of the game.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import gps_town  # noqa: E402
from gps_lua import Game  # noqa: E402

SS = 3  # painted this much larger, then shrunk
FONTS = ("segoeui.ttf", "LiberationSans-Regular.ttf", "DejaVuSans.ttf", "Arial.ttf")


def font(size: float) -> ImageFont.FreeTypeFont:
    for name in FONTS:
        try:
            return ImageFont.truetype(name, max(6, int(size)))
        except OSError:
            continue
    return ImageFont.load_default(max(6, int(size)))


def rgba(c) -> tuple[int, ...]:
    c = [c[i] for i in (1, 2, 3, 4)]
    return tuple(round(255 * max(0.0, min(1.0, v))) for v in c)


class Painter:
    def __init__(self, w: float, h: float) -> None:
        self.im = Image.new("RGBA", (int(w * SS), int(h * SS)), (0, 0, 0, 0))
        self.clip = None

    def paint(self, fn) -> None:
        layer = Image.new("RGBA", self.im.size, (0, 0, 0, 0))
        fn(ImageDraw.Draw(layer))
        if self.clip is not None:
            mask = Image.new("L", self.im.size, 0)
            ImageDraw.Draw(mask).rectangle(self.clip, fill=255)
            layer = Image.composite(layer, Image.new("RGBA", self.im.size, (0, 0, 0, 0)), mask)
        self.im = Image.alpha_composite(self.im, layer)

    def call(self, c) -> None:
        kind = c[1]
        a = [c[i] for i in range(2, len(c) + 1)]
        if kind == "rect":
            x0, y0, x1, y1, col, r = a
            box = [v * SS for v in (x0, y0, x1, y1)]
            self.paint(lambda d: d.rounded_rectangle(box, r * SS, fill=rgba(col)))
        elif kind == "path":
            pts, col, thick = a
            xy = [(pts[i] * SS, pts[i + 1] * SS) for i in range(1, len(pts), 2)]
            width = max(1, round(thick * SS))
            self.paint(lambda d: d.line(xy, fill=rgba(col), width=width, joint="curve"))
        elif kind in ("disc", "ring"):
            x, y, r, col = a[:4]
            box = [(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS]
            if kind == "disc":
                self.paint(lambda d: d.ellipse(box, fill=rgba(col)))
            else:
                self.paint(lambda d: d.ellipse(box, outline=rgba(col), width=round(a[4] * SS)))
        elif kind == "triangle":
            xy = [(a[i] * SS, a[i + 1] * SS) for i in (0, 2, 4)]
            self.paint(lambda d: d.polygon(xy, fill=rgba(a[6])))
        elif kind == "clip":
            self.clip = [v * SS for v in a]
        elif kind == "unclip":
            self.clip = None
        elif kind == "input":
            x, y, text, typed = a
            col = (242, 247, 250, 255) if typed else (150, 160, 170, 255)
            at = (x * SS + 12, y * SS + 11 * SS)
            self.paint(lambda d: d.text(at, text, col, font(14 * SS), "lm"))
        elif kind == "text":
            text, size, x0, y0, x1, y1, h, _, wrap, col = a
            f = font(size * SS * 0.95)
            lines = [text]
            if wrap:
                lines, row = [], ""
                for word in text.split():
                    if row and f.getlength(f"{row} {word}") > (x1 - x0) * SS:
                        lines.append(row)
                        row = word
                    else:
                        row = f"{row} {word}".strip()
                lines.append(row)
            anchor = {-1: "lm", 0: "mm", 1: "rm"}[int(h)]
            x = {-1: x0, 0: (x0 + x1) / 2, 1: x1}[int(h)] * SS
            for i, line in enumerate(lines):
                y = (y0 + y1) / 2 * SS + (i - (len(lines) - 1) / 2) * size * 1.3 * SS
                self.paint(lambda d, y=y, line=line: d.text((x, y), line, rgba(col), f, anchor))


def window(game: Game, w: int, h: int) -> Image.Image:
    """The app's window as it draws itself at w by h."""
    game.stub.size[1], game.stub.size[2] = w, h + 22
    game.frame(0.001, line=False)
    game.stub.calls = game.rt.table()
    game.stub.record = True
    game.g.script.windowMain(0.001)
    game.stub.record = False
    p = Painter(w, h + 22)
    for c in game.stub.calls.values():
        p.call(c)
    return p.im.crop((0, 22 * SS, w * SS, (h + 22) * SS)).resize((w, h), Image.LANCZOS)


def road_view(game: Game, nav: dict, w: int = 900, h: int = 420) -> Image.Image:
    """The line on the road from behind the car: the app's own triangles over a plain scene."""
    car = game.g.CAR
    hx, hz = car.look.x, car.look.z
    cam = (car.position.x - hx * 7, car.position.y + 3.4, car.position.z - hz * 7)
    pitch, focal = math.radians(9), h * 1.15

    def project(x, y, z):
        dx, dy, dz = x - cam[0], y - cam[1], z - cam[2]
        fwd, right = dx * hx + dz * hz, -dx * hz + dz * hx
        depth = fwd * math.cos(pitch) - dy * math.sin(pitch)
        up = dy * math.cos(pitch) + fwd * math.sin(pitch)
        if depth < 0.6:
            return None
        return (w / 2 + focal * right / depth) * 2, (h / 2 - focal * up / depth) * 2, depth

    im = Image.new("RGBA", (w * 2, h * 2), (150, 178, 200, 255))
    d = ImageDraw.Draw(im)
    sky = h / 2 - focal * math.tan(pitch)
    d.rectangle([0, sky * 2, w * 2, h * 2], fill=(86, 108, 72, 255))
    quads = []
    for e in nav["edges"]:
        half = 5.0 if e["class"] == "secondary" else 4.0
        pts = e["pts"]
        if min(math.hypot(p[0] - cam[0], p[2] - cam[2]) for p in pts) > 420:
            continue
        fine = []
        for p, q in zip(pts[:-1], pts[1:], strict=True):
            n = max(1, int(math.dist(p, q) / 3))
            fine += [[p[k] + (q[k] - p[k]) * i / n for k in range(3)] for i in range(n)]
        fine.append(pts[-1])
        for p, q in zip(fine[:-1], fine[1:], strict=True):
            dx, dz = q[0] - p[0], q[2] - p[2]
            ll = math.hypot(dx, dz) or 1
            nx, nz = -dz / ll * half, dx / ll * half
            corners = ((p, 1), (p, -1), (q, -1), (q, 1))
            quad = [project(a[0] + s * nx, a[1], a[2] + s * nz) for a, s in corners]
            if all(quad):
                quads.append((sum(v[2] for v in quad), [v[:2] for v in quad]))
    for _, q in sorted(quads, key=lambda t: -t[0]):
        d.polygon(q, fill=(72, 74, 78, 255))
    game.stub.calls = game.rt.table()
    game.stub.record = True
    game.g.script.draw3D(0.001)
    game.stub.record = False
    calls = list(game.stub.calls.values())
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dd = ImageDraw.Draw(over)
    white = game.g.SIM.whiteReferencePoint
    for i in range(0, len(calls) - 3, 4):
        q = [project(c[2], c[3], c[4]) for c in calls[i : i + 4]]
        if all(q):
            col = calls[i][5]
            fill = tuple(round(255 * min(1, col[k] / white)) for k in (1, 2, 3))
            dd.polygon([v[:2] for v in q], fill=(*fill, round(255 * col[4])))
    return Image.alpha_composite(im, over).resize((w, h), Image.LANCZOS)


def until(game: Game, ready) -> None:
    """Drives the route until `ready(nav)`, giving up at the end of it."""
    for _ in range(4000):
        nav = game.nav
        if nav.state != "driving" or (nav.turn and not nav.behind and ready(nav)):
            return
        game.drive(4, 50)


def sheet(items: list[tuple[str, Image.Image]], out: Path, note: str) -> None:
    gap, top = 26, 74
    w = sum(im.width for _, im in items) + gap * (len(items) + 1)
    h = max(im.height for _, im in items) + top + 34
    im = Image.new("RGBA", (w, h), (92, 104, 112, 255))
    d = ImageDraw.Draw(im)
    d.text((gap, 14), "MOCK-UP, not a game screenshot", (255, 255, 255, 255), font(20))
    d.text((gap, 42), note, (225, 232, 236, 255), font(13))
    x = gap
    for title, item in items:
        im.alpha_composite(item.convert("RGBA"), (x, top))
        d.text((x, top + item.height + 8), title, (255, 255, 255, 255), font(14))
        x += item.width + gap
    im.convert("RGB").save(out)
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--nav", type=Path, help="a built track's acmg_nav.json")
    ap.add_argument("--to", default="13th & chestnut", help="what to search for")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    nav = json.loads(args.nav.read_text("utf-8")) if args.nav else gps_town.grid(24, 24, seed=5)
    game = Game(nav)
    e = nav["edges"][len(nav["edges"]) // 3 if not args.nav else 0]
    p, q = e["pts"][len(e["pts"]) // 2 - 1], e["pts"][len(e["pts"]) // 2]
    ll = math.hypot(q[0] - p[0], q[2] - p[2])
    game.car(p[0], p[2], (q[0] - p[0]) / ll, (q[2] - p[2]) / ll, 0, p[1])
    game.ready()
    game.frames(300)
    where = f"Roads from {args.nav.parent.parent.name}" if args.nav else "Made-up town"
    note = f"The app's own drawing calls, painted outside the game. {where}, stand-in font."
    idle = window(game, 300, 400)
    game.search("ma" if not args.nav else args.to[:3])
    found = window(game, 300, 400)
    game.app.closeSearch(game.app)
    game.go(args.to)
    if game.nav.state != "driving":
        raise SystemExit(f"no route: {game.nav.state} {game.nav.message}")
    around = window(game, 300, 400) if game.nav.behind else None
    until(game, lambda n: 160 < n.toTurn < 240 and n.turn.type != "arrive")
    far = window(game, 300, 400)
    road_far = road_view(game, nav)
    until(game, lambda n: n.toTurn < 62 and n.turn.type != "arrive")
    near = window(game, 300, 400)
    big = window(game, 460, 620)
    road_near = road_view(game, nav)
    look = game.g.CAR.look
    look.x, look.z = -look.x, -look.z
    game.g.CAR.speedKmh = 30
    game.frames(30, dt=0.1)
    wrong = around or window(game, 300, 400)
    sheet(
        [("No route", idle), ("Search", found), ("Driving", far), ("Turn coming up", near),
         ("Facing the wrong way", wrong), ("The same, resized", big)],
        args.out / "gps_window_mockup.png", note,
    )  # fmt: skip
    sheet(
        [("Straight ahead", road_far), ("Turn coming up", road_near)],
        args.out / "gps_line_mockup.png",
        note + " Plain flat scene; the line's shape, colours and fading are the app's.",
    )


if __name__ == "__main__":
    main()
