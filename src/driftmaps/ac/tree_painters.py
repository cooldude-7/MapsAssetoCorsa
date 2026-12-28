"""Painters for the tree atlas (`tree_textures`): crowns with depth, light and leaves.

A crown is a set of *boughs*, ellipsoids scattered through the crown's volume. Their front
surface gives every pixel a depth and a normal, from which come the light (mostly from above),
the shadow between and under the boughs, and where the sky shows through thin parts. Then
thousands of leaf-sized strokes are stamped over it in the shaded colour with their own tone, a
few beyond the outline, so that the edge is leaves too. Everything comes from the tile's seeded
generator: same seed, same pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

__all__ = ["Look", "cedar", "crown_tree", "pine", "shrub", "smooth_noise", "spruce"]

_LIGHT = np.array([-0.18, -0.82, 0.54])


@dataclass(frozen=True)
class Look:
    """Colours and grain of one species."""

    leaf: tuple[int, int, int]
    bark: tuple[int, int, int] = (92, 82, 70)
    stroke: float = 0.0075  # leaf stroke length / tile height
    tint: float = 0.035  # hue differences between boughs
    gaps: float = 0.25  # share of sky in the thin parts of the crown


def _surface(shape, b: np.ndarray, grain: np.ndarray):
    """(depth, normal x, normal y, bough index) of the boughs' front surface; depth -inf: sky.
    `b` columns: x, y, z, rx, ry (px)."""
    h, w = shape
    depth = np.full(shape, -np.inf, np.float32)
    nx, ny = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    who = np.zeros(shape, np.int32)
    for k, (x, y, z, rx, ry) in enumerate(b):
        x0, x1 = max(int(x - 1.4 * rx), 0), min(int(x + 1.4 * rx) + 2, w)
        y0, y1 = max(int(y - 1.4 * ry), 0), min(int(y + 1.4 * ry) + 2, h)
        if x0 >= x1 or y0 >= y1:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        sl = (slice(y0, y1), slice(x0, x1))
        dx, dy = (xs - x) / rx, (ys - y) / ry
        r2 = (dx * dx + dy * dy) * (1.0 + 0.45 * grain[sl])
        d = z + np.sqrt(np.maximum(1.0 - r2, 0.0)) * min(rx, ry)
        m = (r2 < 1.0) & (d > depth[sl])
        depth[sl][m], who[sl][m] = d[m], k
        nx[sl][m], ny[sl][m] = dx[m], dy[m]
    return depth, nx, ny, who


def smooth_noise(shape, rng, sigma: float) -> np.ndarray:
    """Blurred white noise, unit deviation; wide blurs are made on a coarser grid."""
    f = max(1, int(sigma / 2.5))
    h, w = shape
    n = rng.standard_normal((h // f + 2, w // f + 2)).astype(np.float32)
    n = ndi.gaussian_filter(n, sigma / f, mode="wrap")
    if f > 1:
        n = np.kron(n, np.ones((f, f), np.float32))
        n = ndi.uniform_filter(n, f)
    n = n[:h, :w]
    return (n - n.mean()) / max(float(n.std()), 1e-6)


def _foliage(
    p, b: np.ndarray, look: Look, box: tuple[float, float, float, float], *,
    lean: float | None = None, density: float = 1.0, slim: float = 0.5,
) -> None:  # fmt: skip
    """Paint the boughs `b` and their leaves. `box`: the crown (x0, y0, x1, y1) for the overall
    light; `lean`: stroke direction (radians from horizontal; None: any)."""
    rng = p.rng
    h, w = p.h, p.w
    shape = (h, w)
    grain = 0.6 * smooth_noise(shape, rng, 0.004 * h) + 0.7 * smooth_noise(shape, rng, 0.011 * h)
    depth, nx, ny, who = _surface(shape, b, grain)
    solid = np.isfinite(depth)
    if not solid.any():
        return
    x0, y0, x1, y1 = box
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    ux, uy = (xs - 0.5 * (x0 + x1)) / (0.5 * (x1 - x0)), (ys - 0.5 * (y0 + y1)) / (0.5 * (y1 - y0))
    zz = np.sqrt(np.clip(1.0 - ux**2 - uy**2, 0.0, 1.0))
    # Light on the bough, on the whole crown, and the shade between the boughs.
    n1 = np.sqrt(np.clip(1.0 - nx**2 - ny**2, 0.0, 1.0))
    small = nx * _LIGHT[0] + ny * _LIGHT[1] + n1 * _LIGHT[2]
    whole = ux * _LIGHT[0] + uy * _LIGHT[1] + zz * _LIGHT[2]
    d = np.where(solid, depth, np.nan)
    fill = np.where(solid, d, np.nanmin(d))
    around = ndi.maximum_filter(ndi.uniform_filter(fill, max(1, int(0.014 * h))), int(0.03 * h))
    sunk = np.clip((around - fill) / (0.09 * h), 0.0, 1.0)
    tone = 0.66 + 0.24 * np.clip(small, -0.7, 1.0) + 0.27 * np.clip(whole, -0.7, 1.0)
    patches = smooth_noise(shape, rng, 0.02 * h) + smooth_noise(shape, rng, 0.008 * h)
    tone = tone * (1.0 - 0.45 * sunk) * (1.0 + 0.07 * patches)
    tone = np.clip(tone, 0.22, 1.35)
    # Sky through the thin parts: near the outline and between boughs, never in the middle.
    rim = ndi.distance_transform_edt(solid) / (0.05 * h)
    holes = smooth_noise(shape, rng, 0.0065 * h) + 0.6 * smooth_noise(shape, rng, 0.016 * h)
    sky = holes > (2.3 - 1.9 * look.gaps) + 0.9 * np.clip(rim, 0.0, 1.6) * (1.0 - 0.5 * sunk)
    body = solid & ~sky & (grain > -1.9 + 0.9 * np.clip(1.0 - 4.0 * rim, 0.0, 1.0))
    p._clip_margins(xs + 0.5, ys + 0.5, body)
    leaf = np.array(look.leaf, np.float32) / 255.0
    hue = rng.normal(0.0, look.tint, (len(b), 1)) * np.array([[0.9, 0.35, -0.25]])
    shift = 1.0 + hue + rng.normal(0.0, 0.06, (len(b), 1))
    base = leaf * shift[who].astype(np.float32)
    col = base * (tone * 0.74 * (1.0 + 0.07 * grain))[..., None]
    p.rgb[body], p.a[body] = np.clip(col[body], 0.0, 1.0), 1.0
    # Leaves.
    reach = ndi.binary_dilation(body, iterations=max(1, int(0.004 * h)))
    at = np.flatnonzero(reach.ravel())
    size = look.stroke * h
    n = int(density * 2.3 * len(at) / (size * size * 1.2))
    spot = rng.choice(at, n)
    near = ndi.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    order = np.argsort(tone.ravel()[spot] + rng.normal(0.0, 0.3, n), kind="stable")
    ang = rng.uniform(0.0, math.pi, n) if lean is None else rng.normal(lean, 0.35, n)
    side = np.sign(rng.uniform(-1, 1, n)) if lean is None else np.sign(spot % w - 0.5 * w)
    long_ = size * rng.uniform(0.55, 1.15, n)
    bright = np.exp(rng.normal(0.02, 0.17, n))
    warm = rng.normal(0.0, 0.05, n)
    for i in order:
        y, x = divmod(int(spot[i]), w)
        yy, xx = int(near[0][y, x]), int(near[1][y, x])
        a, bb = 0.5 * long_[i], 0.5 * long_[i] * slim
        c, s = math.cos(ang[i]), math.sin(ang[i]) * side[i]
        r = int(a) + 1
        wy, wx = slice(max(y - r, 0), min(y + r + 1, h)), slice(max(x - r, 0), min(x + r + 1, w))
        gy, gx = np.ogrid[wy, wx]
        u, v = (gx - x) * c + (gy - y) * s, (gy - y) * c - (gx - x) * s
        m = (u / a) ** 2 + (v / bb) ** 2 < 1.0
        if wy.start < p.margin or wx.start < p.margin or wx.stop > w - p.margin:
            continue
        colour = base[yy, xx] * (tone[yy, xx] * bright[i])
        p.rgb[wy, wx][m] = np.clip(colour * (1.0 + warm[i] * np.array([1.0, 0.3, -0.8])), 0, 1)
        p.a[wy, wx][m] = 1.0


def _wood(p, look: Look, lean: float, y_top: float, r: float, forks, marks: float = 0.0) -> None:
    """Trunk and main branches; `forks`: (height fraction on the trunk, x, y) branch ends."""
    bark = np.array(look.bark, float) / 255.0
    cx, ground = 0.5 * p.w, p.h + 2.0
    tx = cx + lean
    p.limb(cx, ground, tx, y_top, r, 0.35 * r, bark, marks=marks)
    p.limb(cx, ground, cx, ground - 0.02 * p.h, 1.45 * r, 0.95 * r, bark, marks=marks)
    for f, x, y in forks:
        sx, sy = cx + lean * f, ground + (y_top - ground) * f
        p.limb(sx, sy, x, y, 0.42 * r, 0.12 * r, bark, marks=marks)


def crown_tree(
    p, look: Look, *, base: float, fill: float, top: float = 0.02, boughs: int = 90,
    bough: float = 0.13, power: float = 2.2, widest: float = 0.55, trunk: float = 0.018,
    marks: float = 0.0, droop: float = 0.0, skirt: float = 0.0,
) -> None:  # fmt: skip
    """A broadleaf tree. `base`: foliage starts this high (fraction of the height); `widest`:
    where the crown is widest (0 top .. 1 bottom); `power`: 2 round, > 2 boxy, < 2 pointed;
    `bough`: bough radius / crown width; `droop`: outer boughs hang; `skirt`: share of boughs
    near the ground (edge trees)."""
    rng = p.rng
    w, h = p.w, p.h
    cx = 0.5 * w
    y0, y1 = h * top, h * (1.0 - base)
    half = 0.5 * w * fill
    r = bough * 2.0 * half
    ym = y0 + (y1 - y0) * widest
    lean = float(rng.normal(0.0, 0.012 * w))
    b = []
    while len(b) < boughs:
        x, y, z = rng.uniform(-1.0, 1.0, 3)
        if abs(x) ** power + abs(y) ** power + abs(z) ** power > 1.0:
            continue
        if x * x + y * y + z * z < 0.2 and rng.random() < 0.6:
            continue  # boughs carry their leaves at the outside
        # Smaller boughs towards the top and the outside: a broken outline, not a ball of balls.
        out = math.sqrt(x * x + y * y)
        rr = r * rng.uniform(0.45, 1.25) * (1.0 - 0.35 * out)
        yy = ym + y * ((ym - y0 - 0.8 * rr) if y < 0 else (y1 - ym - 0.4 * rr))
        yy = float(min(yy + droop * h * x * x, y1 - 0.3 * rr))
        b.append((cx + x * (half - 0.8 * rr), yy, z * half * 0.8, rr, rr * rng.uniform(0.6, 0.95)))
    for _ in range(int(skirt * boughs)):
        rr = r * rng.uniform(0.6, 1.1)
        b.append((cx + rng.uniform(-1, 1) * (half - rr), h - rng.uniform(0.0, 0.25) * h,
                  rng.uniform(-0.2, 0.9) * half, rr, 0.85 * rr))  # fmt: skip
    b = np.array(b)
    pick = rng.permutation(len(b))[:9]
    forks = [(float(rng.uniform(0.45, 0.8)), b[k, 0], b[k, 1]) for k in pick]
    _wood(p, look, lean, ym - 0.15 * h, trunk * h, forks, marks)
    _foliage(p, b, look, (cx - half, y0, cx + half, y1))


def spruce(p, look: Look, *, base: float, fill: float, tiers: int = 21) -> None:
    """A dense cone of drooping branches."""
    rng = p.rng
    w, h = p.w, p.h
    cx, half = 0.5 * w, 0.5 * w * fill
    y0, y1 = 0.03 * h, h * (1.0 - base)
    _wood(p, look, 0.0, y0 + 0.04 * h, 0.014 * h, ())
    b = [(cx, y0 + 0.025 * h, 0.0, 0.012 * h, 0.03 * h)]
    for k in range(tiers):
        f = (k + 0.6) / tiers
        reach = half * (0.06 + 0.94 * f**0.92) * rng.uniform(0.86, 1.05)
        n = int(8 + 22 * f)
        for a in rng.uniform(0.0, math.pi, n):
            q = rng.uniform(0.2, 1.0) * reach
            x, z = q * math.cos(a), q * math.sin(a)
            rx = max(0.24 * reach, 0.014 * h) * rng.uniform(0.8, 1.3)
            y = y0 + (y1 - y0) * f + 0.22 * q + rng.normal(0.0, 0.010 * h) - 0.03 * h
            b.append((cx + x * 0.93, min(y, float(h)), z, rx, max(0.62 * rx, 0.017 * h)))
    _foliage(p, np.array(b), look, (cx - half, y0, cx + half, y1), lean=0.45, slim=0.28)


def cedar(p, look: Look, *, base: float, fill: float) -> None:
    """A white cedar: a dense narrow flame of upright sprays, green to the ground."""
    rng = p.rng
    w, h = p.w, p.h
    cx, half = 0.5 * w, 0.5 * w * fill
    y0, y1 = 0.02 * h, h * (1.0 - base)
    b = []
    for _ in range(190):
        f = rng.uniform(0.0, 1.0) ** 0.8
        reach = half * min(1.0, 0.10 + 1.25 * f**0.8) * (1.0 - 0.16 * max(f - 0.75, 0.0) / 0.25)
        a = rng.uniform(0.0, math.pi)
        rx = 0.17 * half * rng.uniform(0.7, 1.3)
        b.append((cx + math.cos(a) * max(reach - rx, 0.0), y0 + 0.05 * h + (y1 - y0) * f * 0.97,
                  math.sin(a) * reach, rx, 2.3 * rx))  # fmt: skip
    _foliage(p, np.array(b), look, (cx - half, y0, cx + half, y1), lean=1.35, slim=0.35)


def pine(p, look: Look, *, base: float, fill: float) -> None:
    """An eastern white pine: long level limbs with plumes of needles, sky between them."""
    rng = p.rng
    w, h = p.w, p.h
    cx, half = 0.5 * w, 0.5 * w * fill
    y0, y1 = 0.03 * h, h * (1.0 - base)
    b, forks = [(cx, y0 + 0.03 * h, 0.0, 0.05 * w, 0.03 * h)], []
    layers = 8
    for k in range(layers):
        f = (k + 0.5) / layers
        for side in (-1.0, 1.0):
            reach = half * (0.30 + 0.70 * math.sin(math.pi * min(0.12 + 0.8 * f, 1.0)))
            reach *= rng.uniform(0.62, 1.05)
            y = y0 + (y1 - y0) * (f + rng.uniform(-0.03, 0.03))
            forks.append((float(np.clip((h - y) / (h - y0) - 0.03, 0, 1)), cx + side * reach * 0.8,
                          y - 0.01 * h))  # fmt: skip
            for t in np.linspace(0.15, 1.0, 7):
                rx = 0.21 * half * rng.uniform(0.8, 1.5)
                b.append((cx + side * reach * t * 0.9, y - 0.025 * h * t + rng.normal(0, 0.006 * h),
                          rng.uniform(-0.5, 0.7) * half, rx, 0.62 * rx))  # fmt: skip
    _wood(p, look, 0.0, y0 + 0.03 * h, 0.017 * h, forks)
    _foliage(p, np.array(b), look, (cx - half, y0, cx + half, y1), slim=0.25)


def shrub(p, look: Look, *, fill: float, tall: float, boughs: int = 60, lumps: int = 1) -> None:
    """A bush, or a thicket of `lumps` of them, leafy to the ground."""
    rng = p.rng
    w, h = p.w, p.h
    half = 0.5 * w * fill
    b = []
    for k in range(lumps):
        mid = 0.5 * w + (0.0 if lumps == 1 else half * (-0.72 + 1.44 * k / (lumps - 1)))
        wide = half if lumps == 1 else half * rng.uniform(0.32, 0.5)
        high = h * tall * (1.0 if lumps == 1 else rng.uniform(0.62, 1.0))
        for _ in range(boughs // lumps):
            a, q = rng.uniform(0.0, math.pi), rng.uniform(0.0, 1.0) ** 0.6
            rr = (0.2 if lumps == 1 else 0.3) * min(wide, high) * rng.uniform(0.7, 1.35)
            x = float(np.clip(mid + math.cos(a) * q * (wide - rr), 0.05 * w + rr, 0.95 * w - rr))
            b.append((x, h - math.sin(a) * q * (high - rr), rng.uniform(-0.6, 0.9) * wide, rr,
                      0.85 * rr))  # fmt: skip
    for x in np.linspace(0.5 * w - 0.8 * half, 0.5 * w + 0.8 * half, 14):  # no feet of sky
        b.append((x, h - 0.02 * h, 0.0, 0.10 * half, 0.10 * half))
    _foliage(p, np.array(b), look, (0.5 * w - half, h * (1 - tall), 0.5 * w + half, 1.25 * h))
