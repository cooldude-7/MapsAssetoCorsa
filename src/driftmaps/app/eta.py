"""How long a build still takes, in plain words, learned on this computer.

Every finished build leaves one record in `<data folder>/build_times.json`: when each step
began (`marks`: [progress, seconds since the start, step label]) and the total. `Eta` follows
a running build's steps and compares them with those records: the steps still to come take
what they took before, scaled by how this build's finished steps compare with the records
(the median, so one slow download doesn't stretch everything after it) and by the map's size.
A step that counts "(photo 3 of 40)" is timed from its own measured rate. Nothing is promised
that isn't known: a first road map starts from a built-in guess and says "roughly"; a first
free roam map says "Working out the time", then a very rough figure.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path

from driftmaps.app.settings import app_version

__all__ = [
    "HISTORY_FILE",
    "Eta",
    "load_history",
    "save_record",
    "say_left",
    "say_span",
    "typical_total_s",
]

log = logging.getLogger(__name__)

HISTORY_FILE = "build_times.json"
MAX_RECORDS = 12  # builds remembered (newest last)
STUCK_AFTER_S = 180.0  # a step this far over its usual time gets the advice to restart it
SAME_FOR_ALL = 0.04  # the share of a build's time that does not grow with the map
MIN_STEP_S = 3.0  # steps shorter than this say nothing about the computer's speed
ROUGH_AFTER_S, ROUGH_AFTER_P = 60.0, 0.25  # first map: a rough figure only after this much
_COUNT_RE = re.compile(r"\((?:[a-z]+ )?(\d+) of (\d+)\)")  # "(photo 3 of 40)"
_CAME_RE = re.compile(r"\((\d+) [a-z ]*downloaded\)")  # "(120 photos downloaded)"


# A first guess for a computer that has built nothing yet: the steps of a real 7 km town
# road at normal detail with everything already downloaded, on a 4-core PC. Only the shares
# matter much: the build's own finished steps set the pace within a minute or two.
_STARTER_STEPS = (
    ("Getting elevation and shaping the road", 0.02, 3.0),
    ("Reading the aerial photo", 0.2, 34.0),
    ("Reading the lidar point clouds", 0.27, 35.0),
    ("Building side roads, junctions and roundabouts", 0.3, 225.0),
    ("Building the road and terrain", 0.34, 39.0),
    ("Adding bridges, walls and guardrails", 0.43, 5.0),
    ("Draping the aerial photo", 0.48, 27.0),
    ("Placing buildings", 0.53, 166.0),
    ("Looking at the roadside", 0.57, 8.0),
    ("Finding hydro lines, street lights and street trees", 0.57, 49.0),
    ("Adding signs, poles and lights", 0.59, 16.0),
    ("Adding fields, tracks, parking lots, bus stops and ponds", 0.63, 14.0),
    ("Parking cars", 0.64, 16.0),
    ("Putting up fences", 0.65, 85.0),
    ("Planting trees", 0.66, 39.0),
    ("Growing the verges", 0.74, 15.0),
    ("Adding the start, timing gates and AI line", 0.77, 10.0),
    ("Writing the track files", 0.82, 48.0),
    ("Checking the map", 0.91, 20.0),
)


def starter_record() -> dict:
    """The built-in first guess as a history record (kind "route", 7.2 km)."""
    marks, t = [], 0.0
    for label, progress, took in _STARTER_STEPS:
        marks.append((progress, t, label))
        t += took
    return {"kind": "route", "size": 7.2, "detail": "normal", "marks": marks, "total": t}


def base_label(step: str) -> str:
    """The step without its count: "Reading signs (photo 3 of 40)" -> "Reading signs"."""
    return str(step).split(" (")[0].strip()


def load_history(path: Path | str) -> list[dict]:
    """The usable records of the history file (a missing or damaged file is no history)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for rec in data.get("builds", []) if isinstance(data, dict) else []:
        try:
            marks = [(float(p), float(t), str(label)) for p, t, label in rec["marks"]]
            total = float(rec["total"])
        except (KeyError, TypeError, ValueError):
            continue
        if marks and total > 0:
            out.append({**rec, "marks": marks, "total": total})
    return out[-MAX_RECORDS:]


def save_record(path: Path | str, record: dict) -> None:
    """Add one finished build to the history file. Never raises: it is only a convenience."""
    path = Path(path)
    try:
        builds = [*load_history(path), record][-MAX_RECORDS:]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"builds": builds}), encoding="utf-8")
        tmp.replace(path)
    except (OSError, TypeError, ValueError) as exc:
        log.warning("could not save the build times: %s", exc)


def say_span(seconds: float) -> str:
    """ "about 12 minutes": whole minutes, coarser the further away the end is."""
    if seconds < 50:
        return "less than a minute"
    minutes = seconds / 60.0
    if minutes < 1.5:
        return "about a minute"
    if minutes < 20:
        return f"about {round(minutes)} minutes"
    if minutes < 55:
        return f"about {5 * round(minutes / 5)} minutes"
    tens = 10 * round(minutes / 10)
    hours, rest = divmod(tens, 60)
    text = "1 hour" if hours == 1 else f"{hours} hours"
    return f"about {text}{f' {rest} minutes' if rest else ''}"


def say_left(seconds: float) -> str:
    """ "about 12 minutes left"."""
    return f"{say_span(seconds)} left"


def _steps(rec: dict) -> list[tuple[str, float, float]]:
    """A record's steps in order: (label, progress at its start, seconds it took)."""
    marks = rec["marks"]
    ends = [m[1] for m in marks[1:]] + [rec["total"]]
    return [(m[2], m[0], max(0.0, end - m[1])) for m, end in zip(marks, ends, strict=True)]


def _ratio(size: float | None, rec: dict) -> float:
    """How much longer this map takes than the record's by its size (1 when either size is
    unknown): a part of the time is the same for any map."""
    try:
        other = float(rec.get("size") or 0.0)
    except (TypeError, ValueError):
        other = 0.0
    if not size or other <= 0:
        return 1.0
    return min(4.0, SAME_FOR_ALL + (1.0 - SAME_FOR_ALL) * size / other)


def _same_kind(history: list[dict], kind: str) -> list[dict]:
    return [h for h in history if h.get("kind", "route") == kind]


def typical_total_s(history: list[dict], kind: str = "route", size: float | None = None) -> float:
    """What a whole build of this kind and size took here before (0 = not known)."""
    recs = _same_kind(history, kind)[-3:]
    return statistics.median(h["total"] * _ratio(size, h) for h in recs) if recs else 0.0


class Eta:
    """The time left of one running build. `mark` is called on every progress report (any
    thread); `snapshot` gives the `/api/jobs` part: {"text", "left_s", "elapsed_s", "slow"}."""

    def __init__(
        self,
        history: list[dict] | None = None,
        *,
        kind: str = "route",
        size: float | None = None,
        detail: str = "normal",
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.kind, self.size, self.detail = kind, size, detail
        self.history = _same_kind(history or [], kind)
        # Nothing built here yet: a road starts from the built-in guess, and says so.
        self.guess = not self.history and kind == "route"
        if self.guess:
            self.history = [starter_record()]
        # Another version of the app may take much longer, or less, for the same map.
        self.older = not self.guess and bool(self.history) and not any(
            h.get("version") == app_version() for h in self.history
        )
        self._clock = clock
        self._t0 = clock()
        self._lock = threading.Lock()
        self._marks: list[tuple[float, float, str]] = []  # (progress, seconds, label)
        self._progress = 0.0
        self._count: tuple[int, float, int, int, float] | None = None  # n0, t0, n, of, t
        self._came: tuple[int, float, int, float] | None = None  # n0, t0, n, t

    def mark(self, step: str, progress: float) -> None:
        now = self._clock() - self._t0
        label = base_label(step)
        with self._lock:
            self._progress = max(self._progress, float(progress))
            if not self._marks or label != self._marks[-1][2]:
                self._marks.append((self._progress, now, label))
                self._count = self._came = None
            m = _COUNT_RE.search(step)
            if m:
                n, of = int(m.group(1)), int(m.group(2))
                n0, t0 = self._count[:2] if self._count else (n, now)
                self._count = (n0, t0, n, of, now)
            m = _CAME_RE.search(step)
            if m:
                n = int(m.group(1))
                n0, t0 = self._came[:2] if self._came else (n, now)
                self._came = (n0, t0, n, now)

    def record(self) -> dict:
        """This build for the history file (call when it has finished well)."""
        now = self._clock() - self._t0
        with self._lock:
            marks = [[round(p, 4), round(t, 1), label] for p, t, label in self._marks]
        return {
            "kind": self.kind,
            "size": self.size,
            "detail": self.detail,
            "version": app_version(),
            "marks": marks,
            "total": round(now, 1),
            "when": int(time.time()),
        }

    # -- the estimate ---------------------------------------------------------------------------

    def _expected(self) -> tuple[dict[str, float], list[tuple[str, float]]]:
        """(seconds each step is expected to take, the newest record's steps in order as
        (label, progress)) for a map of this size."""
        sums: dict[str, list[float]] = {}
        for age, rec in enumerate(reversed(self.history)):
            weight = 0.7**age * (2.0 if rec.get("detail") == self.detail else 1.0)
            weight *= 4.0 if rec.get("version") == app_version() else 1.0
            ratio = _ratio(self.size, rec)
            per: dict[str, float] = {}
            for label, _p, took in _steps(rec):
                per[label] = per.get(label, 0.0) + took * ratio
            for label, took in per.items():
                acc = sums.setdefault(label, [0.0, 0.0])
                acc[0] += weight * took
                acc[1] += weight
        expected = {label: acc[0] / acc[1] for label, acc in sums.items()}
        same = [r for r in self.history if r.get("detail") == self.detail]
        newest = (same or self.history)[-1]
        return expected, [(label, p) for label, p, _t in _steps(newest)]

    def _download_rate(self) -> str:
        """ ", about 9 photos a second" while a download counts up (the measured rate)."""
        if self._came is None:
            return ""
        n0, t0, n, t = self._came
        if n <= n0 or t - t0 < 2.0:
            return ""
        per_s = (n - n0) / (t - t0)
        rate = f"{per_s:.0f} photos a second" if per_s >= 1.5 else f"{per_s * 60:.0f} a minute"
        return f", about {rate}"

    def snapshot(self) -> dict[str, object]:
        now = self._clock() - self._t0
        with self._lock:
            marks = list(self._marks)
            progress = self._progress
            count, came = self._count, self._came
            rate = self._download_rate()
        # "note": a second, quieter line (why there is no figure yet)
        out: dict[str, object] = {"text": "Working out the time…", "left_s": None, "slow": False,
                                  "elapsed_s": int(now), "note": ""}  # fmt: skip
        if not marks:
            return out
        _p, t_step, label = marks[-1]
        in_step = now - t_step
        counted = None  # the step's own measured rate: seconds until its count is through
        if count is not None and count[2] > count[0] and count[4] > count[1]:
            n0, t0, n, of, _t = count
            counted = max(0.0, (of - n) * (count[4] - t0) / (n - n0) - (now - count[4]))
        if not self.history:
            if counted is None and (now < ROUGH_AFTER_S or progress < ROUGH_AFTER_P):
                out["note"] = (
                    "The first map on this computer teaches the app how long each step takes."
                )
                return out
            left = now * (1.0 - progress) / max(progress, 0.05)
            out["left_s"] = int(left)
            out["text"] = f"very roughly {say_span(left).removeprefix('about ')} left"
            return out
        expected, order = self._expected()
        ratios = [1.0]  # this build's finished steps against the records
        ends = [m[1] for m in marks[1:]]
        for (_mp, t0, done_label), end in zip(marks, ends, strict=False):
            usual = expected.get(done_label, 0.0)
            if usual >= MIN_STEP_S:
                ratios.append((end - t0) / usual)
        scale = min(5.0, max(0.2, statistics.median(ratios)))
        labels = [lb for lb, _p in order]
        if label in labels:
            after = labels[labels.index(label) + 1 :]
        else:  # a step the records don't have: what came after this much progress
            after = [lb for lb, p in order if p > progress + 1e-6]
        seen = {m[2] for m in marks}
        rest = scale * sum(expected.get(lb, 0.0) for lb in after if lb not in seen)
        usual = scale * expected.get(label, 0.0)
        slow = counted is None and in_step > 1.5 * usual + 20.0
        left = rest + (counted if counted is not None else max(0.0, usual - in_step))
        out["left_s"], out["slow"] = int(left), slow
        if slow and in_step > 3.0 * usual + STUCK_AFTER_S:
            out["note"] = (
                "If it stays here, press Cancel and then Continue this map: nothing it "
                "downloaded is lost."
            )
        if slow and came is not None:
            out["text"] = f"Downloading{rate}. Then {say_span(rest)} more"
        elif slow:
            out["text"] = (
                f"This step is taking longer than usual. Then {say_span(rest)} more"
                if rest >= 50
                else "This step is taking longer than usual, then it's nearly done"
            )
        else:
            out["text"] = say_left(left)
        if self.guess:  # not this computer's own times yet
            out["text"] = str(out["text"]).replace("about ", "roughly ")
            out["note"] = out["note"] or (
                "A first guess: the app learns this computer's speed from its first map."
            )
        elif self.older:
            out["text"] = str(out["text"]).replace("about ", "roughly ")
            out["note"] = out["note"] or (
                "A guess from maps an older version built: this one may be quicker or slower."
            )
        return out
