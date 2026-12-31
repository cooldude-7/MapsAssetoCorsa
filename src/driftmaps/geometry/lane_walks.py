"""The crosswalks over right-turn lanes that swing past a corner island.

The intersection's own crosswalks end at the island; people cross the turn lane on a short one of
its own. Where the photo shows it (white, red brick or in the colours of the rainbow) it is
painted there. Nothing is made up: a lane whose photo shows none has none."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from driftmaps.geometry.intersections import Arm, Intersection
from driftmaps.geometry.photo_road import COL_M, read_brick, read_mouth

NEAR_M = 60.0  # the lane's middle from the signal's
LONGEST_M = 130.0
END_M = 3.0  # nothing is read this close to the lane's ends
RAINBOW_WIDE = (20, 26, 32, 38)  # rows
RAINBOW_SWING = 0.2  # from the reddest to the bluest stripe (0-1) ...
RAINBOW_BLUE = 0.04  # ... which is this much bluer than the asphalt
BRICK_SURE = 0.03
SLOPES = np.arange(-10, 11) * 0.05


def read_rainbow(px: np.ndarray) -> tuple[float, float, float] | None:
    """(middle row, rows per column, rows it is wide) of a rainbow crosswalk in a strip `px`
    (T, L, 3+) along a lane."""
    f = np.nan_to_num(px[..., :3]) / 255.0
    t, w = f.shape[:2]
    if t < 60 or w < 20:
        return None
    red = f[..., 0] - f[..., 2]
    c, mid = np.arange(w), (w - 1) / 2.0
    best = (RAINBOW_SWING, None)
    blue = float(np.median(red)) - RAINBOW_BLUE
    for slope in SLOPES:
        i = np.clip(np.arange(t)[:, None] + np.round(slope * (c - mid)).astype(int), 0, t - 1)
        row = np.median(red[i, c[None, :]], axis=1)  # a stripe goes all the way over
        for wide in RAINBOW_WIDE:
            v = np.lib.stride_tricks.sliding_window_view(row, wide)
            swing = np.where(v.min(axis=1) < blue, np.ptp(v, axis=1), 0.0)
            k = int(np.argmax(swing))
            if swing[k] > best[0] + 0.004:
                best = (float(swing[k]), (k, float(slope), wide, row))
    if best[1] is None:
        return None
    k, slope, wide, row = best[1]
    # Its ends: where the colours leave the asphalt's.
    base = float(np.median(row))
    a, b = max(k - 12, 0), min(k + wide + 12, t)
    on = np.flatnonzero(np.abs(row[a:b] - base) > 0.03) + a
    if not len(on) or on[-1] - on[0] < 14:
        return None
    return (on[0] + on[-1] + 1) / 2.0, slope, float(np.clip(on[-1] - on[0] + 5, 22, 45))


def find(
    xs: Sequence[Intersection], sides: Sequence, pixels: Callable[[np.ndarray], np.ndarray]
) -> list[tuple[Intersection, Arm]]:
    """(intersection, crosswalk as an `Arm` standing in the lane) for each one the photo shows."""
    signals = [x for x in xs if x.kind == "signal"]
    if not signals:
        return []
    at = np.array([x.centre for x in signals], float)
    out = []
    for sr in sides:
        if not (sr.highway.endswith("_link") and sr.oneway):
            continue
        xz = np.asarray(sr.xz, float)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xz, axis=0).T))])
        far = np.hypot(*(at - np.stack([np.interp(s[-1] / 2, s, xz[:, k]) for k in (0, 1)])).T)
        if s[-1] > LONGEST_M or s[-1] < 2 * END_M + 8.0 or far.min() > NEAR_M:
            continue
        q = np.arange(END_M, s[-1] - END_M, COL_M)
        p = np.stack([np.interp(q, s, xz[:, k]) for k in (0, 1)], axis=1)
        way = np.stack([np.interp(q + 1.0, s, xz[:, k]) - np.interp(q - 1.0, s, xz[:, k])
                        for k in (0, 1)], axis=1)  # fmt: skip
        way /= np.maximum(np.hypot(*way.T)[:, None], 1e-9)
        side = np.stack([-way[:, 1], way[:, 0]], axis=1)
        half = float(np.median(sr.model.half_width))
        c = np.arange(-half + 0.3, half - 0.3, COL_M)
        px = np.asarray(pixels((p[:, None] + side[:, None] * c[None, :, None]).reshape(-1, 2)))
        px = px.reshape(len(q), len(c), -1)
        if np.isfinite(px[..., 0]).mean() < 0.9:
            continue
        got = _read(px)
        if got is None:
            continue
        kind, row, lean, wide = got
        i = int(np.clip(round(row), 0, len(q) - 1))
        arm = Arm([], axis=way[i], origin=p[i], span=(-half, half), lean=(lean, 0.0))
        arm.crosswalk, arm.crosswalk_t, arm.photo = kind, 0.0, "seen"
        arm.crosswalk_wide = wide * COL_M
        out.append((signals[int(far.argmin())], arm))
    return out


def _read(px: np.ndarray) -> tuple[str, float, float, float] | None:
    rainbow = read_rainbow(px)
    if rainbow is not None:
        return ("rainbow", *rainbow)
    brick = read_brick(px)
    if brick is not None and brick.score > BRICK_SURE and brick.parts > 0.7:
        return "brick", brick.row, brick.slope, brick.wide
    best = None
    for a in range(0, max(len(px) - 119, 1), 40):  # `read_mouth` takes one crosswalk at a time
        part = px[a : a + 210]
        got = read_mouth(part, len(part))
        if got.kind is not None and (best is None or max(got.scores[:2]) > best[0]):
            best = (max(got.scores[:2]), got.kind, a + got.at / COL_M, got.lean)
    return None if best is None else (best[1], best[2], best[3], 3.0 / COL_M)
