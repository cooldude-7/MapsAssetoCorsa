"""Drawing the street lights and hydro poles that `street_plan` places: their measured height
and style, in the furniture atlas (`_Renderer` calls these for `ref` "lamp:..." / "pole:...").

Styles, after Halton Region streets: a cobra head on a long rising arm on a concrete pole; the
same with an arm to each side (medians); the black four-sided lantern hanging from a short
scrolled arm (newer house streets); the lantern on top of its post. Every head has exactly one
`lamp_lens` quad facing down in the `signs` mesh per light, which the night-lights option finds.
"""

from __future__ import annotations

import numpy as np

from driftmaps.ac.furniture_textures import WOOD, swatch_uv
from driftmaps.geometry.street_items import StreetItem

__all__ = ["draw_hydro_pole", "draw_lamp", "pole_height"]

_UP = np.array([0.0, 1.0, 0.0])


def _arm(c, p0: np.ndarray, t: np.ndarray, reach: float, rise: float, width: float, uv) -> None:
    """A rising, flattening arm from `p0` along the unit vector `t`."""
    k = np.array([0.0, 0.35, 0.7, 1.0])
    pts = p0 + np.outer(k * reach, t) + np.outer(rise * np.sin(k * np.pi / 2), _UP)
    c.furn.ribbon(pts, width, uv)


def _lens(c, p: np.ndarray, t: np.ndarray, a: float, b: float) -> None:
    s = np.cross(t, _UP)
    c.signs.quad(p - t * a - s * b, p + t * a - s * b, p + t * a + s * b, p - t * a + s * b,
                 swatch_uv("lamp_lens"), out_hint=-_UP)  # fmt: skip


def _cobra(c, base, t, height: float, reach: float, uv) -> None:
    rise = min(1.1, 0.3 * reach)
    p0 = base + _UP * (height - rise - 0.1)
    _arm(c, p0, t, reach - 0.3, rise, 0.08, uv)
    head = base + t * (reach + 0.05) + _UP * height
    c.furn.box(head, (0.75, 0.14, 0.3), t, swatch_uv("lamp_head"))
    _lens(c, head - _UP * 0.075, t, 0.3, 0.12)


def _lantern(c, top: np.ndarray, t: np.ndarray) -> None:
    """A black four-sided lantern hanging (or standing) with its cap at `top`: flared roof
    with a finial, clear panes narrowing downwards between black corner bars, black foot."""
    black, glass = swatch_uv("signal_black"), swatch_uv("lantern_glass")
    d = (t + np.cross(t, _UP)) / np.sqrt(2.0)  # corners along the axes: faces along t
    c.furn.prism(top - _UP * 0.02, 0.09, 0.035, 0.0, 4, black, axis_a=d, top=False)
    c.furn.prism(top - _UP * 0.16, 0.14, 0.29, 0.05, 4, black, axis_a=d)
    c.furn.prism(top - _UP * 0.18, 0.02, 0.25, 0.29, 4, black, axis_a=d, top=False)
    c.furn.prism(top - _UP * 0.58, 0.40, 0.13, 0.23, 4, glass, axis_a=d, top=False)
    for k in range(4):  # the corner bars of the frame
        e = np.cos(k * np.pi / 2) * d + np.sin(k * np.pi / 2) * np.cross(d, _UP)
        c.furn.ribbon(np.stack([top - _UP * 0.58 + e * 0.135, top - _UP * 0.18 + e * 0.235]),
                      0.035, black)  # fmt: skip
    c.furn.prism(top - _UP * 0.64, 0.06, 0.15, 0.15, 4, black, axis_a=d, top=False)
    _lens(c, top - _UP * 0.645, t, 0.1, 0.1)


def _lantern_arm(c, p0: np.ndarray, t: np.ndarray, reach: float, uv) -> np.ndarray:
    """The crook of the house street lantern from `p0` on the pole: it rises in an arc over
    the pole's top and comes down again to its tip, which the lantern hangs from; under it a
    scroll with a curl at each end. Returns the lantern's top."""
    k = np.linspace(0.0, 1.0, 9)
    arc = p0 + np.outer(k * reach, t) + np.outer(0.75 * np.sin(np.radians(138.0) * k), _UP)
    c.furn.ribbon(arc, 0.06, uv)
    top = arc[-1] - _UP * 0.16
    c.furn.ribbon(np.stack([arc[-1], top]), 0.04, uv)
    # The scroll: a sweep from the pole up to the arm, curling back at both ends.
    a = np.radians(np.linspace(-200.0, 60.0, 7))
    low = np.stack([0.16 + 0.07 * np.cos(a), -0.62 + 0.07 * np.sin(a)], 1)
    sweep = np.array([[0.30, -0.50], [0.18 + 0.25 * reach, -0.12], [0.48 * reach, 0.36]])
    b = np.radians(np.linspace(150.0, -120.0, 7))
    cx = 0.48 * reach - 0.02
    high = np.stack([cx + 0.08 * np.cos(b), 0.48 + 0.08 * np.sin(b)], 1)
    xy = np.concatenate([low, sweep, high])
    c.furn.ribbon(p0 + np.outer(xy[:, 0], t) + np.outer(xy[:, 1], _UP), 0.04, uv)
    c.furn.ribbon(np.stack([p0 - _UP * 0.5, p0 + t * 0.3 - _UP * 0.5]), 0.04, uv)  # its stay
    return top


def draw_lamp(
    c, base: np.ndarray, toward: np.ndarray, style: str, height: float, reach: float,
    on_pole: bool = False,
) -> None:  # fmt: skip
    """One street light into the renderer cell `c` (`furn`, `signs` builders)."""
    t = np.array([toward[0], 0.0, toward[1]], float)
    t /= max(float(np.linalg.norm(t)), 1e-9)
    concrete, black = swatch_uv("concrete"), swatch_uv("signal_black")
    metal = swatch_uv("galvanized")
    foot = base - _UP * 0.4
    if style == "post":
        c.furn.prism(foot, height - 0.2, 0.085, 0.05, 6, black, top=False)
        _lantern(c, base + _UP * (height + 0.05), t)
        return
    if style == "lantern":
        # Tapered concrete pole on a thicker base, a black collar where the arm is clamped on.
        c.furn.prism(foot, 1.5, 0.2, 0.18, 8, concrete, top=False)
        c.furn.prism(base + _UP * 1.1, 0.14, 0.18, 0.125, 8, concrete, top=False)
        c.furn.prism(base + _UP * 1.24, height - 1.09, 0.125, 0.075, 8, concrete)
        reach = float(np.clip(reach, 0.9, 1.7))
        p0 = base + _UP * (height - 0.25)
        c.furn.prism(p0 - _UP * 0.07, 0.14, 0.1, 0.1, 8, black, top=False)
        _lantern(c, _lantern_arm(c, p0, t, reach, black), t)
        return
    if on_pole:
        _cobra(c, base, t, height, max(reach, 1.8), metal)
        return
    rise = min(1.1, 0.3 * reach)
    c.furn.prism(foot, height - rise + 0.55, 0.14, 0.085, 7, concrete)
    _cobra(c, base, t, height, max(reach, 1.6), metal)
    if style == "double":
        _cobra(c, base, -t, height, max(reach, 1.6), metal)


def pole_height(it: StreetItem, default: float) -> float:
    """The pole's top above its base: a little over the measured highest wire."""
    if it.ref.startswith("pole:"):
        return float(np.clip(float(it.ref.split(":")[1]), 6.5, 24.0))
    return default


def draw_hydro_pole(c, base: np.ndarray, along: np.ndarray, h: float) -> list[np.ndarray]:
    """A wooden pole `h` metres tall. Its wire attachments: three conductors, the neutral and
    the telecom cable; only the last two on a low pole. Lines above 13.5 m carry their
    conductors one above the other on post insulators, lower ones on a crossarm."""
    u0, v0, u1, v1 = WOOD.uv
    r = 0.13 + 0.004 * h
    a3 = np.array([along[0], 0.0, along[1]], float)
    across = np.cross(a3, _UP)
    across /= max(float(np.linalg.norm(across)), 1e-9)
    ins, arm = swatch_uv("insulator"), swatch_uv("crossarm")
    low = h < 8.6
    c.furn.prism(base - _UP * 0.5, h + (0.8 if low else 0.5), r, 0.7 * r, 7, None,
                 uv_v=(u0, u1, v0, v1))  # fmt: skip
    top = base + _UP * h
    telecom = base + _UP * min(6.2, h - 1.0) - across * 0.17
    if low:
        return [top + across * 0.15, telecom]
    att = []
    if h > 13.5:
        for k, side in enumerate((1.0, -1.0, 1.0)):
            p = top - _UP * (0.25 + 1.25 * k)
            c.furn.box(p + across * side * 0.34, (0.09, 0.09, 0.62), a3, ins)
            att.append(p + across * side * 0.66)
        att.append(base + _UP * max(8.0, h - 6.0) + across * 0.17)
    else:
        y = top - _UP * 0.3
        c.furn.box(y + a3 * 0.13, (0.09, 0.11, 2.4), a3, arm)
        for off in (-1.05, 1.05):
            p = y + _UP * 0.055 + across * off + a3 * 0.13
            c.furn.prism(p, 0.16, 0.05, 0.035, 5, ins)
            att.append(p + _UP * 0.15)
        c.furn.prism(top, 0.18, 0.05, 0.035, 5, ins)
        att.append(top + _UP * 0.17)
        att.append(top - _UP * 1.6 + across * 0.17)
    return [*att, telecom]
