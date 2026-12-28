"""What the user says about real intersections: "this one has traffic lights".

Kept in `corrections.json` in the app's data folder and used by every later build, whatever its
route. Each is stored with its OpenStreetMap node and its place, so it still fits when the map
data is redrawn."""

from __future__ import annotations

import json
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = ["CONTROLS", "NEAR_M", "Correction", "load", "save", "with_fix", "without"]

log = logging.getLogger(__name__)

FILE = "corrections.json"
# signal: traffic lights; all_way: a stop sign on every road; none: no lights (stop signs as
# mapped, or by the rules).
CONTROLS = ("signal", "all_way", "none")
NEAR_M = 25.0  # a correction belongs to the intersection this close


@dataclass(frozen=True)
class Correction:
    lat: float
    lon: float
    control: str
    node: int = 0
    name: str = ""  # the streets, for the list in the app

    def __post_init__(self) -> None:
        if self.control not in CONTROLS:
            raise ValueError(f"control must be one of {', '.join(CONTROLS)}")
        if not (abs(self.lat) <= 90.0 and abs(self.lon) <= 180.0):
            raise ValueError("not a place on earth")

    def distance_m(self, lat: float, lon: float) -> float:
        dy = (lat - self.lat) * 111_200.0
        dx = (lon - self.lon) * 111_200.0 * math.cos(math.radians(self.lat))
        return math.hypot(dx, dy)


def load(folder: Path) -> list[Correction]:
    """The saved corrections; those that cannot be read are left out."""
    try:
        rows = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))["intersections"]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.warning("%s cannot be read: %s", FILE, e)
        return []
    out = []
    for r in rows if isinstance(rows, list) else ():
        try:
            out.append(Correction(float(r["lat"]), float(r["lon"]), str(r["control"]),
                                  int(r.get("node") or 0), str(r.get("name") or "")))  # fmt: skip
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
    return out


def save(folder: Path, fixes: Sequence[Correction]) -> None:
    path = Path(folder) / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    text = json.dumps({"version": 1, "intersections": [asdict(f) for f in fixes]}, indent=1)
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)


def without(fixes: Sequence[Correction], lat: float, lon: float) -> list[Correction]:
    """The corrections but the one at this place."""
    return [f for f in fixes if f.distance_m(lat, lon) > NEAR_M]


def with_fix(fixes: Sequence[Correction], new: Correction) -> list[Correction]:
    """`new` added, in place of an older one for the same intersection."""
    return [*without(fixes, new.lat, new.lon), new]
