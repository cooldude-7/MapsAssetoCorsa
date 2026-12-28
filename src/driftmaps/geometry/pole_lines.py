"""Hydro lines: which way each pole's crossarm faces, and which wire goes where.

Every pole of a line has to face the same way along it. Where neighbours face opposite ways the
left wire of one pole runs to the right of the next, and the wires cross in an X."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import permutations

import numpy as np

LOW_WIRES = 2  # the neutral and the telecom cable, last in every pole's list


def line_directions(
    xz: np.ndarray, spans: Sequence[tuple[int, int]]
) -> dict[int, np.ndarray]:  # fmt: skip
    """The direction (unit XZ) of the line at each wired pole of `xz` (N, 2), the same way along
    a whole line; at a bend halfway between the two spans, so the crossarm splits the corner."""
    near: dict[int, list[int]] = defaultdict(list)
    for a, b in spans:
        if a != b and b not in near[a] and np.hypot(*(xz[b] - xz[a])) > 1e-6:
            near[a].append(b)
            near[b].append(a)

    def way(a: int, b: int) -> np.ndarray:
        d = np.asarray(xz[b] - xz[a], float)
        return d / np.hypot(*d)

    out: dict[int, np.ndarray] = {}
    for start in sorted(near, key=lambda k: (len(near[k]) != 1, k)):  # from the lines' ends
        if start in out or not near[start]:
            continue
        out[start] = way(start, near[start][0])
        todo = [(start, k) for k in near[start]]
        while todo:
            a, k = todo.pop()
            if k in out:
                continue
            d = way(a, k) * (1.0 if way(a, k) @ out[a] >= 0.0 else -1.0)
            on = [way(k, j) for j in near[k] if j != a]
            on = [e if e @ d >= 0.0 else -e for e in on]
            both = d + max(on, key=lambda e: float(e @ d)) if on else d
            out[k] = both / np.hypot(*both)
            todo += [(k, j) for j in near[k] if j not in out]
    return out


def pair_wires(
    a: Sequence[np.ndarray], b: Sequence[np.ndarray]
) -> list[tuple[np.ndarray, np.ndarray]]:  # fmt: skip
    """The wires between two poles by their attachments (conductors, then the neutral and the
    telecom cable): the low ones like to like, the conductors the way that crosses least."""
    pairs = list(zip(a[-LOW_WIRES:], b[-LOW_WIRES:], strict=True))
    if len(a) > len(b):
        return [(p, q) for q, p in pair_wires(b, a)]
    ca, cb = a[:-LOW_WIRES], b[:-LOW_WIRES]
    if not len(ca):
        return pairs
    cost = [[float(np.linalg.norm(np.asarray(p) - q)) for q in cb] for p in ca]
    best = min(
        permutations(range(len(cb)), len(ca)),
        key=lambda o: sum(cost[i][j] for i, j in enumerate(o)),
    )
    return [(ca[i], cb[j]) for i, j in enumerate(best)] + pairs
