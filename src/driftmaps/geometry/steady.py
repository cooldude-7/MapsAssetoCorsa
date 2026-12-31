"""A street keeps its width: what the photo says about a road's edges, without the swings that
come from the reading and not from the road.

Two things used to make a street wobble. Where a shadow or a tree hides the curb, the width
went back to the map's, and out again behind it (`hold`: the last known width goes on). And
the reading itself is off by a few decimetres here and there, which was built as it was read
(`steady`: a change that is both short and smaller than a lane is none).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import grey_closing, grey_opening, label

__all__ = ["DIP_M", "HOLD_M", "SHORT_M", "SWELL_M", "hold", "steady", "steady_edge"]

SHORT_M = 90.0  # a change of one edge that is over again within this ...
SWELL_M = 1.2  # ... is none if it goes out less than this: a turn lane is wider
DIP_M = 3.0  # ... or in less than this: what hides the curb hides more of it
HOLD_M = 150.0  # this far from the last clear view of an edge it still goes on as it was ...
FADE_M = 100.0  # ... and over this much more it goes back to the map's


def steady_edge(off: np.ndarray, expected: np.ndarray, s: np.ndarray, one: np.ndarray,
                dip: float = DIP_M) -> np.ndarray:  # fmt: skip
    """An edge's distance (N,) from its reading `off` (from where the map has it, `expected`;
    NaN: not seen), held and steadied. Each stretch by itself where `one` (N,), one-way or
    not, changes: half a street beside an island is not as wide as the whole one."""
    out = np.asarray(expected, float).copy()
    one = np.asarray(one, bool)
    cuts = [0, *(np.flatnonzero(one[1:] != one[:-1]) + 1).tolist(), len(s)]
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        c = slice(a, b)
        out[c] = steady(hold(off[c], s[c]) + out[c], s[c], dip=dip)
    return out


def hold(v: np.ndarray, s: np.ndarray, reach: float = HOLD_M, fade: float = FADE_M) -> np.ndarray:
    """`v` (N,), an edge's distance from where the map has it, with its unknown (NaN) stations
    in line between the known ones around them; 0 far from any."""
    known = np.isfinite(v)
    if not known.any():
        return np.zeros(len(v))
    g = s[known]
    k = np.searchsorted(g, s)
    d = np.minimum(np.abs(s - g[np.clip(k, 0, len(g) - 1)]),
                   np.abs(s - g[np.clip(k - 1, 0, len(g) - 1)]))  # fmt: skip
    u = np.clip((d - reach) / fade, 0.0, 1.0)
    return np.interp(s, g, v[known]) * (1.0 - u * u * (3.0 - 2.0 * u))


def steady(v: np.ndarray, s: np.ndarray, *, swell: float = SWELL_M, dip: float = DIP_M,
           short: float = SHORT_M) -> np.ndarray:  # fmt: skip
    """`v` (N,), an edge's distance along stations `s`, without the swells and dips that are
    over within `short` metres and nowhere reach `swell` (outwards) or `dip` (inwards). Bigger
    ones and lasting ones (a turn lane, a street that gets wider) stay as they are."""
    if len(v) < 5 or not np.all(np.isfinite(v)):
        return v.copy()
    size = max(3, int(round(short / max(float(np.median(np.diff(s))), 1e-3))) | 1)
    out = np.asarray(v, float).copy()
    for most, flat, sign in ((dip, grey_closing, -1.0), (swell, grey_opening, 1.0)):
        pad = np.pad(out, size, mode="edge")
        level = flat(pad, size)[size:-size]
        off = sign * (out - level)
        runs, n = label(off > 1e-6)
        for q in range(1, n + 1):
            here = runs == q
            if off[here].max() < most:
                out[here] = level[here]
    return out
