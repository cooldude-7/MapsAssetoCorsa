"""Curbs as they are laid: straights and arcs, one after the other.

What the laser scan and the photo show of a curb is noisy, point by point. A real one is set out
with a string and a radius: along it the curvature stays the same for long and changes in few
places. The curve found here does that and lies as near as it can to what was seen."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import spsolve

STIFF = 0.8  # what one change of the curvature by 1/m costs, against (metres off)^2 * metres
STIFF_STREET = 4.0  # ... along a street, whose edges hardly bend
SHARP = 8.0  # and more, for a sudden one: a corner has a radius
ROUNDS, LEAST, NOISE_M = 25, 1e-3, 0.12
STREET_STEP_M = 1.0
END_HOLD = 1e4
BAND = 3


def _third(n: int, closed: bool) -> csc_matrix:
    """(M, N): third differences of N points; row k belongs between points k and k + 1."""
    rows = np.arange(n) if closed else np.arange(n - 3)
    shift = -1 if closed else 0
    return sum(
        csc_matrix((np.full(len(rows), c), (rows, (rows + k + shift) % n)), shape=(len(rows), n))
        for k, c in enumerate((-1.0, 3.0, -3.0, 1.0))
    )


def as_laid(
    want: np.ndarray, weight: np.ndarray, line: np.ndarray, normal: np.ndarray, step: float, *,
    home: np.ndarray | None = None, hold: np.ndarray | None = None, stiff: float = STIFF,
    closed: bool = True,
) -> np.ndarray:  # fmt: skip
    """The moves (N,) of the points of a `line` (N, 2), `step` metres apart, along its
    `normal`s that bring it to `want` (NaN: nothing seen; `weight` 0-1) as a curb is laid.
    `home`, `hold` (N,): where it belongs without a reason to move, and how strongly."""
    n = len(want)
    if n < 8:
        return np.zeros(n)
    have = np.isfinite(want)
    y, w = np.where(have, want, 0.0), np.where(have, weight, 0.0) * step
    home = np.zeros(n) if home is None else home
    hold = np.full(n, 1e-3 if hold is None else 0.0) if hold is None else hold * step
    d3 = _third(n, closed) / step**2  # (the change of the curvature, 1/m)
    first = -1 if closed else 0
    rows = np.arange(d3.shape[0])
    move, few, trust = np.zeros(n), np.full(d3.shape[0], 1.0), np.ones(n)
    for _ in range(ROUNDS):
        q = line + normal * move[:, None]
        t = q[(rows + first + 3) % n] - q[(rows + first) % n]
        t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
        a = diags(t[:, 1]) @ d3 @ diags(normal[:, 0]) - diags(t[:, 0]) @ d3 @ diags(normal[:, 1])
        b = t[:, 1] * (d3 @ line[:, 0]) - t[:, 0] * (d3 @ line[:, 1])
        bend = stiff * a.T @ diags(few)
        main = (diags(w * trust + hold + 1e-9) + bend @ a).tocsc()
        side = w * trust * y + hold * home - bend @ b
        if closed:
            move = spsolve(main, side)
        else:
            band = np.zeros((BAND + 1, n))
            for k in range(BAND + 1):
                band[BAND - k, k:] = main.diagonal(k)
            move = solveh_banded(band, side)
        few = 1.0 / np.maximum(np.abs(a @ move + b), LEAST) + SHARP
        trust = 1.0 / np.maximum(np.abs(move - y) / NOISE_M, 1.0)
    return move


def street_sides(
    xz: np.ndarray, left: np.ndarray, s: np.ndarray, half: np.ndarray, fixed: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(half widths, how far the middle moves to the left) at the stations `s` (N,) of a street
    `xz` (N, 2) with both its edges laid as curbs; where `fixed` it stays."""
    total = float(s[-1] - s[0])
    n = int(round(total / STREET_STEP_M)) + 1
    if n < 12:
        return half.copy(), np.zeros(len(s))
    r = np.linspace(s[0], s[-1], n)
    p, lf = (np.stack([np.interp(r, s, v[:, k]) for k in (0, 1)], axis=1) for v in (xz, left))
    lf /= np.maximum(np.hypot(*lf.T), 1e-9)[:, None]
    h = np.interp(r, s, half)
    stay = np.interp(r, s, np.asarray(fixed, float)) > 0.0
    stay[:2] = stay[-2:] = True
    moves = [
        np.interp(s, r, as_laid(np.zeros(n), np.ones(n), p + sign * lf * h[:, None], sign * lf,
                                total / (n - 1), hold=END_HOLD * stay, stiff=STIFF_STREET,
                                closed=False))
        for sign in (1.0, -1.0)
    ]  # fmt: skip
    return half + 0.5 * (moves[0] + moves[1]), 0.5 * (moves[0] - moves[1])
