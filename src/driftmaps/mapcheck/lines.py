"""The route's painted lines, as planned: a jog inside one line, a line that stops where the next
one starts a step to the side, and two lines painted almost on each other.

Only the route's: a side road's lines are not kept once they are in the meshes."""

from __future__ import annotations

import numpy as np

from driftmaps.mapcheck.context import Ctx

JUMP_M = 0.25  # sideways between two stations, and steeper than 1:4: a jog, not a taper
STEP_M = (0.3, 2.0)  # sideways from a line's end to the next one's start; more is another lane
STEP_ALONG_M = 6.0
DASH_GAP_M = 12.0  # a longer gap is a line's end, a shorter one lies between two dashes
DOUBLE_M = (0.12, 0.8)  # centre to centre; closer lines hide each other
DOUBLE_LEN_M = 2.0


def _runs(mask: np.ndarray, s: np.ndarray, gap_m: float) -> list[tuple[int, int]]:
    """[first, last) stations of the painted segments, joined over gaps of up to `gap_m`."""
    i = np.flatnonzero(mask)
    if not len(i):
        return []
    cut = np.flatnonzero(s[i[1:]] - s[i[:-1] + 1] > gap_m)
    first = i[np.concatenate([[0], cut + 1])]
    last = i[np.concatenate([cut, [len(i) - 1]])] + 1
    return list(zip(first.tolist(), last.tolist(), strict=True))


def _painted(ctx: Ctx) -> list[tuple]:
    """(line, segments painted) of the route's lines: not where a junction's surface is.
    The green of a bike lane is an area, not a line."""
    lines = [ln for ln in ctx.geo.paint or [] if ln.colour in ("white", "yellow")]
    masks = getattr(ctx.net, "masks", None)
    if masks is None:
        return [(ln, np.asarray(ln.keep, bool)) for ln in lines]
    shown = ~np.asarray(masks.hidden, bool)
    out = []
    for ln in lines:
        side = masks.centre
        if ln.role == "edge":
            side = masks.edge_left if float(np.mean(ln.offset)) > 0 else masks.edge_right
        out.append((ln, np.asarray(ln.keep, bool) & np.asarray(side, bool) & shown))
    return out


def lines(ctx: Ctx) -> dict[str, list[dict]]:
    m, s = ctx.m, ctx.m.s
    painted = _painted(ctx)
    hits: dict[str, list[dict]] = {"line_jump": [], "line_step": [], "line_doubled": []}

    def flag(kind: str, i: int, offset: float, **kw) -> None:
        """One hit per place: a double yellow line jumps once, not twice."""
        at = ctx.where((m.centre[i] + m.left[i] * offset)[[0, 2]])
        h = {**at, "at": round(float(offset), 2), **kw}
        for o in hits[kind]:
            if abs(o["s"] - h["s"]) < 10.0 and abs(o["at"] - h["at"]) < 1.0:
                o["m"] = max(o["m"], h["m"])
                return
        hits[kind].append(h)

    ds = np.diff(s)
    runs = []
    for ln, keep in painted:
        jump = np.abs(np.diff(ln.offset))
        for i in np.flatnonzero(keep & (jump > JUMP_M) & (jump > 0.25 * ds)):
            flag("line_jump", i, ln.offset[i], m=round(float(jump[i]), 2), colour=ln.colour)
        runs += [(ln, a, b) for a, b in _runs(keep, s, DASH_GAP_M)]
    starts = np.array([s[a] for _, a, _ in runs])

    def goes_on(ln, i: int, at: int) -> bool:
        """Another line of the colour carries straight on (`at` 1: starts, 2: ends) here."""
        return any(q[0].colour == ln.colour and abs(s[q[at]] - s[i]) <= STEP_ALONG_M
                   and abs(float(q[0].offset[q[at]] - ln.offset[i])) < STEP_M[0]
                   for q in runs)  # fmt: skip

    for k, (ln, _, b) in enumerate(runs):
        if goes_on(ln, b, 1):
            continue
        for j in np.flatnonzero(np.abs(starts - s[b]) <= STEP_ALONG_M):
            other, a, _ = runs[j]
            step = abs(float(other.offset[a] - ln.offset[b]))
            if goes_on(other, a, 2):
                continue
            if j != k and other.colour == ln.colour and STEP_M[0] <= step <= STEP_M[1]:
                flag("line_step", b, ln.offset[b], m=round(step, 2), colour=ln.colour)
    for k, (ln, keep) in enumerate(painted):
        for other, keep2 in painted[k + 1 :]:
            if ln.colour == other.colour == "yellow":
                continue  # a double centre line is meant to be one
            gap = np.abs(ln.offset - other.offset)[:-1]
            near = keep & keep2 & (gap > DOUBLE_M[0]) & (gap < DOUBLE_M[1])
            for a, b in _runs(near, s, DASH_GAP_M):
                length = float(ds[a:b][near[a:b]].sum())
                if length >= DOUBLE_LEN_M:
                    flag("line_doubled", a, ln.offset[a], m=round(length, 1),
                         apart=round(float(np.median(gap[a:b][near[a:b]])), 2))  # fmt: skip
    return hits
