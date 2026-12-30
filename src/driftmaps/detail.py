"""The detail level of a track, and which one suits a PC.

| | normal | high | max |
|---|---|---|---|
| Houses, per 3 km of road | nearest first, 14 MB | to 400 m, 40 MB | to 500 m, 80 MB |
| Wall and roof texture | 1024 px | 2048 px | 2048 px |
| Aerial photo on the ground | as chosen | "high" | "high" |

A level is only more of what the game already draws; the options that nobody has tried in the
game (`models`, `graphics`) stay the player's own choice.

`suggest` goes by the PC's specs until a drive was measured (`csp/apps/acmg-monitor`), then by
the measurement. The limits below are ASSUMED until real reports say otherwise.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from driftmaps.geometry.buildings import BuildingOptions
from driftmaps.pc_specs import Specs

__all__ = [
    "LEVELS",
    "Drive",
    "Suggestion",
    "aerial_quality",
    "building_options",
    "suggest",
    "wall_texture_px",
]

LEVELS = ("normal", "high", "max")

_WALL_PX = {"normal": 2048, "high": 2048, "max": 2048}
_HOUSES_M = {"normal": 300.0, "high": 400.0, "max": 500.0}
_HOUSE_BYTES = {"normal": 14_000_000, "high": 40_000_000, "max": 80_000_000}
_AREA_SHARE = {"normal": 1.0, "high": 1.5, "max": 2.5}  # free roam has a bigger budget already

HIGH_VRAM_MB, HIGH_RAM_MB = 5_500, 15_000  # sold as 6 and 16 GB
MIN_SECONDS = 60.0  # a shorter drive says nothing
SMOOTH_FPS, POOR_FPS = 60.0, 45.0  # the slowest 1% of the frames
BUSY, IDLE = 90.0, 75.0  # percent of the graphics card
SPARE_MB, TIGHT_MB = 2_000.0, 700.0


def wall_texture_px(level: str) -> int:
    return _WALL_PX[level]


def aerial_quality(level: str, chosen: str = "normal") -> str:
    """The ground photo of a level; "off" stays off."""
    return "high" if level != "normal" and chosen == "normal" else chosen


def building_options(level: str, base: BuildingOptions | None = None) -> BuildingOptions | None:
    """The house limits of a level. `base`: free roam's own (scaled); None: a route."""
    if level == "normal":
        return base
    if base is None:
        o = BuildingOptions()
        budget = _HOUSE_BYTES[level]
        most = 2 * o.max_buildings
    else:
        o = base
        budget = int(o.town_budget_bytes * _AREA_SHARE[level])
        most = int(o.max_buildings * _AREA_SHARE[level])
    return dataclasses.replace(
        o, budget_bytes=budget, town_budget_bytes=budget, max_buildings=most,
        max_distance_m=max(o.max_distance_m, _HOUSES_M[level]), atlas_size=_WALL_PX[level],
    )  # fmt: skip


@dataclass(frozen=True)
class Drive:
    """One measured drive. `level`: how the track was built (None: before levels existed)."""

    seconds: float
    fps_usual: float
    fps_low: float
    level: str | None = None
    gpu_busy: float | None = None  # percent, while driving
    vram_used_mb: float | None = None  # by everything on the card
    vram_total_mb: float | None = None

    @property
    def spare_mb(self) -> float | None:
        if self.vram_used_mb is None or self.vram_total_mb is None:
            return None
        return max(0.0, self.vram_total_mb - self.vram_used_mb)

    @property
    def fps_possible(self) -> float | None:
        """Roughly what the card could reach: a frame limit or V-sync hides the rest. Only when
        the card was not already flat out."""
        if self.gpu_busy is None or self.gpu_busy < 5.0:
            return None
        return self.fps_usual / min(1.0, self.gpu_busy / 100.0)


@dataclass(frozen=True)
class Suggestion:
    level: str
    measured: bool
    why: str


def _by_specs(specs: Specs) -> Suggestion:
    if specs.vram_mb is None:
        return Suggestion("normal", False, "The app couldn't read this PC's graphics card.")
    if specs.vram_mb < HIGH_VRAM_MB:
        return Suggestion("normal", False, "Best for a graphics card with less than 6 GB.")
    if (specs.ram_mb or 0) < HIGH_RAM_MB:
        return Suggestion("normal", False, "Best for a PC with less than 16 GB of memory.")
    return Suggestion("high", False, "A good start for this PC. Measure a drive to go further.")


def suggest(specs: Specs, drive: Drive | None = None) -> Suggestion:
    if drive is None or drive.seconds < MIN_SECONDS:
        return _by_specs(specs)
    at = LEVELS.index(drive.level) if drive.level in LEVELS else 0
    here, spare = LEVELS[at], drive.spare_mb
    low = f"{drive.fps_low:.0f} FPS in the slowest moments"
    if spare is not None and spare < TIGHT_MB:
        return Suggestion(LEVELS[max(at - 1, 0)], True, "The graphics memory was nearly full.")
    if drive.fps_low < POOR_FPS:
        if at and (drive.gpu_busy is None or drive.gpu_busy >= IDLE):
            return Suggestion(LEVELS[at - 1], True, f"It dropped to {low}.")
        if drive.gpu_busy is not None and drive.gpu_busy < IDLE:
            why = f"{low}, but the graphics card had time left: the processor was the limit."
            return Suggestion(LEVELS[max(at - 1, 0)], True, why)
        return Suggestion(here, True, f"It dropped to {low}, so more detail would hurt.")
    if at == len(LEVELS) - 1:
        return Suggestion(here, True, f"Runs well at the highest level: {low}.")
    room = spare is None or spare >= SPARE_MB
    if drive.fps_low >= SMOOTH_FPS and room and drive.gpu_busy is not None:
        if drive.gpu_busy <= IDLE:
            return Suggestion(
                LEVELS[at + 1], True, f"Room for more: {low}, and the graphics card has time left."
            )
        if drive.fps_low >= 1.5 * SMOOTH_FPS:
            return Suggestion(LEVELS[at + 1], True, f"Room for more: {low}.")
    if drive.gpu_busy is None and room and drive.fps_low >= 1.5 * SMOOTH_FPS:
        return Suggestion(LEVELS[at + 1], True, f"Room for more: {low}.")
    return Suggestion(here, True, f"Fits this PC: {low}.")
