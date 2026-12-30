"""The rulebook: what stands and is painted at an intersection of each type in Ontario.

`junction_type` names an intersection by what a driver meets there; `arm_rules` is the complete
set for one of its roads. The builder (`geometry.intersections`, `geometry.network`,
`geometry.signals` by way of `furniture`) and the map check ask the same table, so nothing is
checked that is not built, and nothing is built on one leg only.

It says what belongs to a control, not which control there is: that is decided before
(`intersections.decide_control`: the user's corrections, then the map, the lidar and photographed
signs, then rules). Where a photo or the map shows a crosswalk's pattern or place, that wins.

| Type | Every arm with arriving traffic | Every arm |
|---|---|---|
| signals | two heads (HTA s.124(20), OTM Book 12), a stop line; a left-turn head where two lanes
turn left (Book 12: fully protected, on heads of their own) | crosswalk (OTM Book 11 s.3.8) |
| all-way stop | stop sign, ALL WAY tab, stop line (Book 5) | crosswalk where one is known |
| minor stop, T | the minor road or stem: stop sign, stop line | crosswalk where one is known |
| yield | the mapped arm, a ramp or a turning roadway: yield sign | - |
| roundabout | `geometry.roundabouts` | - |
| none (private entrance, window street, a road that only divides) | nothing | - |

Sources: docs/research/intersections.md."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ArmRules", "JunctionType", "arm_rules", "junction_type"]


@dataclass(frozen=True)
class JunctionType:
    control: str  # "signal", "all_way", "stop", "yield" or "none"
    arms: int  # public roads that meet, ramps and turning roadways left out
    divided: bool  # one of them has a median

    @property
    def name(self) -> str:
        shape = "T" if self.arms == 3 else f"{self.arms}-way"
        return f"{shape} {self.control}{' divided' if self.divided else ''}"


@dataclass(frozen=True)
class ArmRules:
    """What one arm needs. `heads`: signal heads for its arriving traffic, besides
    `left_heads`, the left turn's own; `sign`: "stop", "yield" or None, with its ALL WAY tab."""

    heads: int = 0
    left_heads: int = 0
    crosswalk: bool = False
    stop_line: bool = False
    sign: str | None = None
    all_way: bool = False


def junction_type(x) -> JunctionType:
    """The type of an `intersections.Intersection` whose control is decided."""
    main = [a for a in x.arms if a.public and not a.link and (a.evidence or not a.window)]
    return JunctionType(x.kind, len(main), any(a.divided for a in main))


def arm_rules(arm, kind: str, left_lanes: int = 0) -> ArmRules:
    """The complete set for `arm` of an intersection of control `kind`; `left_lanes`: its lanes
    that only turn left."""
    ctrl = arm.ctrl if arm.approach else None
    signal = ctrl == "signal"
    return ArmRules(
        heads=2 if signal else 0,
        left_heads=1 if signal and left_lanes >= 2 else 0,
        crosswalk=kind == "signal" and not arm.link,
        stop_line=ctrl in ("stop", "signal"),
        sign=ctrl if ctrl in ("stop", "yield") else None,
        all_way=ctrl == "stop" and arm.all_way,
    )
