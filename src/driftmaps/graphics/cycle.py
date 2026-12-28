"""Traffic signal timing, written as CSP track conditions.

CSP can drive a material from a condition, and a condition can be an expression of the time of
day (docs: tracks/conditions). So no script is needed: a clock condition counts seconds inside
the cycle, and one lookup table per movement and colour says when that lens is lit.

A cycle serves each street in turn: its left arrows (if the street has any), then its through
lanes, each as green, amber, all red. Movements never overlap, so conflicting directions are
never green together. Opposite through lanes of one street go together, as in real life.
Clearance times are typical for 50-60 km/h streets (ASSUMED: 4 s amber, 2 s all red).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

DAY_S = 86400
AMBER_S, ALL_RED_S = 4.0, 2.0
LEFT_GREEN_S, LEFT_AMBER_S = 9.0, 3.0
STEP_S = 0.02  # a lookup table steps in this time
COLOURS = ("red", "amber", "green")


@dataclass(frozen=True)
class Movement:
    """The lanes that get green together: a street's through lanes or its left arrows."""

    street: int
    left: bool

    @property
    def tag(self) -> str:
        return f"{'ABCDEFGH'[self.street]}{'L' if self.left else 'T'}"


@dataclass(frozen=True)
class Plan:
    """`lefts[k]`: street k has left-arrow heads. `offset_s` shifts the whole cycle."""

    lefts: tuple[bool, ...]
    offset_s: float = 0.0

    @property
    def cycle_s(self) -> float:
        """60 s for one street, 90 s for two, 120 s for more: whole cycles in a day, so the
        signals don't jump at midnight."""
        return {1: 60.0, 2: 90.0}.get(len(self.lefts), 120.0)

    @property
    def key(self) -> str:
        """A short name: streets with left arrows as L, others as T, then the offset."""
        return "".join("L" if x else "T" for x in self.lefts) + f"{self.offset_s:.0f}"

    def movements(self) -> list[Movement]:
        out = []
        for k, left in enumerate(self.lefts):
            out += [Movement(k, True)] if left else []
            out.append(Movement(k, False))
        return out

    def green(self) -> dict[Movement, tuple[float, float, float]]:
        """(green starts, amber starts, red starts) of each movement, seconds in the cycle."""
        lost = sum(
            LEFT_GREEN_S + LEFT_AMBER_S + ALL_RED_S if m.left else AMBER_S + ALL_RED_S
            for m in self.movements()
        )
        through = (self.cycle_s - lost) / len(self.lefts)
        if through < 10.0:
            raise ValueError(f"{len(self.lefts)} streets do not fit a {self.cycle_s:.0f} s cycle")
        out, t = {}, 0.0
        for m in self.movements():
            g = LEFT_GREEN_S if m.left else through
            a = LEFT_AMBER_S if m.left else AMBER_S
            out[m] = (t, t + g, t + g + a)
            t += g + a + ALL_RED_S
        return out

    def table(self, m: Movement, colour: str) -> list[tuple[float, float]]:
        """The lookup points (second in the cycle -> 0 or 1) of one lens."""
        g0, a0, r0 = self.green()[m]
        c = self.cycle_s
        on = {"green": [(g0, a0)], "amber": [(a0, r0)], "red": [(r0, c), (0.0, g0)]}[colour]
        on = sorted((a, b) for a, b in on if b > a)
        level = 1.0 if on and on[0][0] <= 0 else 0.0
        pts = [(0.0, level)]
        for a, b in on:
            if a > 0:
                pts += [(a, 0.0), (a + STEP_S, 1.0)]
            if b < c:
                pts += [(b, 1.0), (b + STEP_S, 0.0)]
        pts.append((c, pts[-1][1]))
        return pts


def clock_expression(plan: Plan) -> str:
    """Seconds inside the cycle, from CSP's TIME_SMOOTH (seconds since midnight)."""
    c = f"{plan.cycle_s:.0f}"
    t = f"( TIME_SMOOTH + {plan.offset_s:.0f} )" if plan.offset_s else "TIME_SMOOTH"
    return f"{t} - {c} * floor( {t} / {c} )"


def plan_for(lefts: Sequence[bool], index: int) -> Plan:
    """The plan of junction number `index`: every other junction runs half a cycle later, so
    a street doesn't change all at once."""
    lefts = tuple(bool(x) for x in lefts)[:4]
    base = Plan(lefts)
    return Plan(lefts, base.cycle_s / 2 if index % 2 else 0.0)
