"""Graphics level of a build: off, normal or high."""

from __future__ import annotations

from dataclasses import dataclass

LEVELS = ("off", "normal", "high")


@dataclass(frozen=True)
class GraphicsOptions:
    """`level`: "off" (default: none of this can be tested outside the game), "normal" or
    "high" (longer light and grass reach, sharper maps, glow cast by shop fronts)."""

    level: str = "off"

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"graphics must be one of {', '.join(LEVELS)}, not {self.level!r}")

    @property
    def on(self) -> bool:
        return self.level != "off"

    @property
    def high(self) -> bool:
        return self.level == "high"
