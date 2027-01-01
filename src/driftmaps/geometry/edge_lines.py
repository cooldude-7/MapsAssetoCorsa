"""The painted edge line of a road, and the bare ground behind it, in the laser scan's light.

A road without curbs has nothing that stands up where it ends, and the gravel beside it is as
grey in the photo as its asphalt. But its edge line shines back to the laser like nothing else
there, and behind it the ground gets brighter for good."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, grey_opening, label, uniform_filter1d

from driftmaps.geometry.curb_scan import CurbScan
from driftmaps.geometry.outline_photo import best_path
from driftmaps.geometry.street_curbs import ROW_M, heights_along, lights_along

ACROSS_M = 0.1
NEAR_M, FAR_M = 1.5, 11.0  # an edge line is so far from the road's middle
STEP_M = 0.35  # the ground looked at on both sides of a line
ALONG_M = 5.0
SLANTS = (-0.16, -0.12, -0.08, -0.04, 0.0, 0.04, 0.08, 0.12, 0.16)
LINE, LINE_SEEN = (1.01, 1.12), 0.25  # a line is brighter than what lies beside it
LINES = 5  # looked for, one after the other, on each side
LINE_LONG_M, LINE_GAP_M = 20.0, 8.0
ROAD_M = (0.5, 2.0)  # the lane, inside of its line ...
LANE_M = 1.5
ROAD_EVEN = 0.15  # ... is no brighter or darker than most of it by more than this
LINE_SURE_M = 60.0
PAVED_M = 0.6  # from the middle of the line to the edge of the asphalt
# A side is judged over so much of its length, by the shares of it with a curb so near the line
# and with bare ground.
SIDE_M, CURB_BESIDE_M, CURBS_MOST, GROUND_LEAST = 80.0, 1.9, 0.2, 0.6
USUAL_M, ASIDE_M = 160.0, 2.0  # no edge line swings out by more than this from where it mostly is
GRASS, GRASS_WIDE_M = 1.25, 0.6
GRAVEL = 0.62  # as bright as gravel is; an old paved shoulder is darker
# A curb behind the line: a step up in the usual height across so much of the road, no farther
# out than this, on ground that until there goes on like a road and not down a ditch.
RISE, RISE_M, RISE_FAR_M, RISE_ALONG_M = 0.05, 0.4, 4.6, 80.0
FALL, FALL_MORE = 0.04, 0.06
GROUND, GROUND_M, GROUND_ALONG_M = 1.08, (1.1, 2.1), 12.0  # bare ground: so much brighter than
# the lane, looked at so far behind the line and along so much of the road


def _along(v: np.ndarray, metres: float) -> np.ndarray:
    """The mean of `v` (N, K) along the road; NaN where little is known."""
    size = max(int(metres / ROW_M), 1)
    know = np.isfinite(v)
    many = uniform_filter1d(know.astype(float), size, axis=0, mode="nearest")
    total = uniform_filter1d(np.where(know, v, 0.0), size, axis=0, mode="nearest")
    return np.where(many > 0.25, total / np.maximum(many, 1e-6), np.nan)


def _slanted(light: np.ndarray, slant: float) -> np.ndarray:
    """The mean of `light` over `ALONG_M` along lines that lie so much (metres per metre) at an
    angle to its rows: the map's road is never quite parallel to the painted one."""
    half = int(0.5 * ALONG_M / ROW_M)
    total, many = np.zeros(light.shape), np.zeros(light.shape)
    n = len(light)
    for k in range(-half, half + 1):
        row = np.clip(np.arange(n) + k, 0, n - 1)
        v = np.roll(light[row], -int(round(k * ROW_M * slant / ACROSS_M)), axis=1)
        know = np.isfinite(v)
        total += np.where(know, v, 0.0)
        many += know
    return np.where(many > 0.3 * (2 * half + 1), total / np.maximum(many, 1e-6), np.nan)


def _runs(mask: np.ndarray) -> np.ndarray:
    """`mask` (N,) without its short gaps and then its short pieces."""
    gap, long = (np.ones(int(m / ROW_M), bool) for m in (LINE_GAP_M, LINE_LONG_M))
    pad = len(gap)
    wide = np.pad(mask, pad)
    return binary_opening(binary_closing(wide, gap), long)[pad:-pad]


def _lengths(mask: np.ndarray) -> np.ndarray:
    """(N,) how many metres long the run is that each row of `mask` lies in."""
    runs, many = label(mask)
    return np.bincount(runs, minlength=many + 1)[runs] * ROW_M * mask


def _usually(line: np.ndarray) -> np.ndarray:
    """The median of `line` (N,) over `USUAL_M` along the road."""
    half = int(0.5 * USUAL_M / ROW_M)
    return np.nanmedian(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(line, half, constant_values=np.nan), 2 * half + 1), axis=1)  # fmt: skip


def lines_of(light: np.ndarray) -> list[np.ndarray]:
    """The lines along the road in its `light` (N rows of `ROW_M`, K cells of `ACROSS_M`): of
    each the cell it lies in per row, NaN where there is none."""
    k = int(round(STEP_M / ACROSS_M))
    score = np.zeros(light.shape)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for slant in SLANTS:
            v = _slanted(light, slant)
            beside = np.maximum(np.roll(v, k, axis=1), np.roll(v, -k, axis=1))
            score = np.fmax(score, (v / beside - LINE[0]) / (LINE[1] - LINE[0]))
    score[:, :k] = score[:, -k:] = 0.0
    score = np.minimum(score, 1.0)
    v = light
    out, rows, cells = [], np.arange(len(v)), np.arange(v.shape[1])
    for _ in range(LINES):
        # (there and back: `best_path` runs round a ring)
        path = best_path(np.concatenate([score, score[::-1]]))[: len(v)]
        seen = _runs(score[rows, path] > LINE_SEEN)
        if not seen.any():
            break
        out.append(np.where(seen, path, np.nan))
        score[seen[:, None] & (np.abs(cells[None] - path[:, None]) <= 2 * k)] = 0.0
    return out


def _paved_to(light: np.ndarray, usual: float) -> np.ndarray:
    """The cell (N,) up to which there is asphalt from the middle of the road on: no strip of
    grass, as wide as no painted line is. (Bushes behind it may be as dark as a road.)"""
    v = _along(light, ALONG_M)
    wide = int(GRASS_WIDE_M / ACROSS_M)
    grass = grey_opening(np.nan_to_num(v, nan=usual), (1, wide)) > GRASS * usual
    return np.where(grass.any(axis=1), grass.argmax(axis=1), light.shape[1])


def read_side(light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(the edge line, in metres from the first cell of `light`, NaN: not seen; whether there is
    bare ground behind it). `light`: rows along the road, cells of `ACROSS_M` away from its
    middle."""
    n = len(light)
    line = np.full(n, np.nan)
    rows, last = np.arange(n)[:, None], light.shape[1] - 1
    lane = -np.arange(int(ROAD_M[0] / ACROSS_M), int(ROAD_M[1] / ACROSS_M))
    far = np.arange(int(GROUND_M[0] / ACROSS_M), int(GROUND_M[1] / ACROSS_M))

    def at(c: np.ndarray, off: np.ndarray) -> np.ndarray:
        k = np.nan_to_num(c)[:, None].astype(int) + off[None]
        got = light[rows, np.clip(k, 0, last)]
        return np.where(np.isfinite(c)[:, None] & (k >= 0) & (k <= last), got, np.nan)

    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = lines_of(light)
        inside = [np.nanmean(_along(at(c, lane), ALONG_M), axis=1) for c in found]
        usual = np.nanmedian(light[:, : int(LANE_M / ACROSS_M)])  # (right beside its middle)
        if not found or not np.isfinite(usual):
            return line, np.zeros(n, bool)
        ends = _paved_to(light, usual) + int(STEP_M / ACROSS_M)  # (right before it is one)
        found = [np.where((np.abs(road / usual - 1.0) < ROAD_EVEN) & (c < ends), c, np.nan)
                 for c, road in zip(found, inside, strict=True)]  # fmt: skip
        long = [_lengths(np.isfinite(c)) for c in found]
        least = np.minimum(0.5 * np.max(long, axis=0), LINE_SURE_M)
        for c, metres in zip(found, long, strict=True):
            # (the outermost that has a lane inside of it, but no scrap beside a long one)
            line = np.fmax(line, np.where(metres >= least, c, np.nan))
        line[np.abs(line - _usually(line)) * ACROSS_M > ASIDE_M] = np.nan
        road, ground = (np.nanmean(_along(at(line, off), GROUND_ALONG_M), axis=1)
                        for off in (lane, far))  # fmt: skip
        return line * ACROSS_M, (ground > GROUND * road) & (ground > GRAVEL)


def steps_up(heights: np.ndarray, off: np.ndarray) -> bool:
    """Whether a curb stands behind an edge line: `heights` (N, K) at the distances `off` (K,)
    from it. (A single row shows a bank or a bump as well; what most of them have is a curb.)"""
    lane = (off > -ROAD_M[1]) & (off < 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        usual = np.nanmedian(heights - np.nanmean(heights[:, lane], axis=1)[:, None], axis=0)
    k = int(round(RISE_M / (off[1] - off[0])))
    up = usual[k:] - usual[:-k]
    low = np.fmin.accumulate(np.where(off > 0.0, usual + FALL * off, np.nan))[:-k]
    with np.errstate(invalid="ignore"):
        return bool(((up > RISE) & (off[:-k] > 0.0) & (low > -FALL_MORE)).any())


def _curb_behind(scan: CurbScan, p: np.ndarray, left: np.ndarray, line: np.ndarray) -> np.ndarray:
    """(N,) whether a curb stands behind the edge `line` (metres from `p`)."""
    off = np.arange(-ROAD_M[1], RISE_FAR_M + 0.01, 0.2)
    at = p[:, None] + left[:, None] * (np.nan_to_num(line)[:, None] + off)[:, :, None]
    high = heights_along(scan, p, at)
    high[np.isnan(line)] = np.nan
    out, size = np.zeros(len(p), bool), int(0.5 * RISE_ALONG_M / ROW_M)
    for a in range(0, len(p), size):
        part = high[max(a - size // 2, 0) : a + size + size // 2]
        out[a : a + size] = steps_up(part, off)
    return out


def ends_there(line: np.ndarray, ground: np.ndarray, curb: np.ndarray) -> np.ndarray:
    """(N,) where the road ends at its edge `line` (`read`): on a side with bare `ground` behind
    it and no `curb` right beside it (metres from the same middle, NaN: none). A gutter or a bike
    lane lies between the two; what stands farther out is a bank or the sidewalk's."""
    there = np.isfinite(line)
    with np.errstate(invalid="ignore"):
        near = there & (curb - line < CURB_BESIDE_M)
    size = int(SIDE_M / ROW_M)
    many = np.maximum(uniform_filter1d(there.astype(float), size, mode="nearest"), 1e-6)
    curbs, bare = (uniform_filter1d((v & there).astype(float), size, mode="nearest") / many
                   for v in (near, ground))  # fmt: skip
    return there & (curbs < CURBS_MOST) & (bare > GROUND_LEAST)


def read(scan: CurbScan, p: np.ndarray, left: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per side of a road (`p` (N, 2): a point every `ROW_M` along it; `left`: (N, 2)) what
    `read_side` says, in metres from `p`."""
    off = np.arange(NEAR_M, FAR_M + 0.5 * ACROSS_M, ACROSS_M)
    out = []
    for sign in (1.0, -1.0):
        light = lights_along(scan, p, p[:, None] + sign * left[:, None] * off[None, :, None])
        line, ground = read_side(light)
        line += NEAR_M
        out.append((line, ground & ~_curb_behind(scan, p, sign * left, line)))
    return out
