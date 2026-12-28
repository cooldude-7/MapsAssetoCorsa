"""Made-up towns for the GPS tests: no real place, only a grid of invented streets."""

from __future__ import annotations

import math
import random

ACROSS = [
    "First",
    "Second",
    "Third",
    "Fourth",
    "Fifth",
    "Sixth",
    "Seventh",
    "Eighth",
    "Ninth",
    "Tenth",
]
TREES = [
    "Maple", "Birch", "Cedar", "Willow", "Aspen", "Juniper", "Hazel", "Linden", "Poplar", "Rowan",
    "Sumac", "Tamarack", "Hawthorn", "Magnolia", "Chestnut", "Mulberry", "Sycamore", "Larch",
]  # fmt: skip
KINDS = ["Street", "Avenue", "Road", "Drive", "Crescent", "Court"]


def height(x: float, z: float) -> float:
    return 12 * math.sin(x / 400) + 8 * math.cos(z / 300)


def pt(x: float, z: float) -> list[float]:
    return [round(x, 2), round(height(x, z), 2), round(z, 2)]


def street_name(i: int, vertical: bool) -> str:
    if vertical:
        return f"{ACROSS[i]} Line" if i < 10 else f"{i + 1}th Line"
    kind = KINDS[i % len(KINDS)]
    base = TREES[i % len(TREES)]
    prefix = "" if i < len(TREES) else "Old " if i < 2 * len(TREES) else "New "
    return f"{prefix}{base} {kind}"


def grid(nx: int, nz: int, step: float = 120.0, seed: int = 1, *, wobble: float = 12.0) -> dict:
    """An nx by nz town: every 6th street one-way, some blocks missing, all roads curved a bit."""
    rng = random.Random(seed)
    pos = {
        (i, j): (i * step + rng.uniform(-wobble, wobble), j * step + rng.uniform(-wobble, wobble))
        for i in range(nx)
        for j in range(nz)
    }
    nodes = [pt(*pos[i, j]) for i in range(nx) for j in range(nz)]
    number = {(i, j): i * nz + j for i in range(nx) for j in range(nz)}
    edges = []

    def add(p, q, name, cls, oneway, speed):
        (x0, z0), (x1, z1) = pos[p], pos[q]
        bend = rng.uniform(-6, 6)
        pts = []
        for k in range(7):
            t = k / 6
            off = bend * math.sin(math.pi * t)
            d = math.hypot(x1 - x0, z1 - z0)
            pts.append(
                pt(
                    x0 + t * (x1 - x0) - off * (z1 - z0) / d,
                    z0 + t * (z1 - z0) + off * (x1 - x0) / d,
                )
            )
        edges.append(
            {
                "a": number[p], "b": number[q], "name": name, "class": cls, "oneway": oneway,
                "speed_kmh": speed, "pts": pts,
            }
        )  # fmt: skip

    for i in range(nx):
        for j in range(nz):
            big = i % 5 == 0
            if j + 1 < nz and (big or rng.random() > 0.06):
                cls, speed = ("secondary", 60) if big else ("residential", 40)
                add((i, j), (i, j + 1), street_name(i, True), cls, i % 6 == 3, speed)
            big = j % 5 == 0
            if i + 1 < nx and (big or rng.random() > 0.06):
                cls, speed = ("tertiary", 50) if big else ("residential", 40)
                add((i, j), (i + 1, j), street_name(j, False), cls, j % 6 == 4, speed)
    x, z = pos[nx // 2, nz // 2]
    places = [
        {"name": "Test Arena", "kind": "sports_centre", "x": x + 40, "y": height(x, z), "z": z + 6,
         "edge": len(edges) // 2},
        {"name": "St. Example's School", "kind": "school", "x": 60, "y": 0, "z": 30, "edge": 0},
    ]  # fmt: skip
    return {"version": 1, "nodes": nodes, "edges": edges, "places": places}


def small(edges: list[tuple], nodes: list[tuple[float, float]], places=()) -> dict:
    """A hand-made network: edges (a, b, name, oneway[, mid points])."""
    out = []
    for a, b, name, oneway, *mid in edges:
        pts = [nodes[a], *(mid[0] if mid else []), nodes[b]]
        out.append(
            {
                "a": a, "b": b, "name": name, "class": "residential", "oneway": oneway,
                "speed_kmh": 40, "pts": [[x, 0.0, z] for x, z in pts],
            }
        )  # fmt: skip
    return {
        "version": 1,
        "nodes": [[x, 0.0, z] for x, z in nodes],
        "edges": out,
        "places": list(places),
    }
