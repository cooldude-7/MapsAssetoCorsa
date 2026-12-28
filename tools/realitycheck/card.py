"""The scorecard: what a reviewer saw in the photo pairs plus what `measure` counted, one
category at a time, as JSON that two rounds can be compared with. There is no overall score.

A review is a JSON file `{"reviewer": ..., "views": {"01": {"faults": [...], "na": [...],
"sidewalks": [[real, ours], ...], "lamps": [real, ours], "lanes": [real, ours]}, ...}}`.
`faults` are codes from `FAULTS` seen in our picture; `na` are codes the pair cannot show (too
dark, built since the photo, not in view). Everything not listed was judged fine.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping

# code: (category, what the reviewer looks for: ours compared with the photo)
FAULTS: dict[str, tuple[str, str]] = {
    "road_colour": ("road", "asphalt clearly darker or lighter than the real road"),
    "road_width": ("road", "paved width visibly wrong"),
    "road_ends": ("road", "a road that goes on in reality stops in view"),
    "wear": ("road", "no visible patches, sealed cracks or tyre tracks where the real road has"),
    "centre_line": ("paint", "yellow centre line missing, invented, or solid / broken / double "
                             "the wrong way round"),
    "edge_lines": ("paint", "edge, bike or parking lane lines missing or invented"),
    "crosswalk": ("paint", "crosswalk missing or in the wrong style"),
    "kerb": ("roadside", "kerb much wider, paler or rougher than the real one"),
    "median": ("roadside", "median of the wrong width or surface"),
    "shoulder": ("roadside", "gravel shoulder with the wrong stone size, colour or extent"),
    "verge": ("roadside", "smooth bare ground where there is long grass, brush or a ditch"),
    "blurry_ground": ("roadside", "smeared aerial photo visible close to the camera"),
    "grass_match": ("roadside", "boulevard grass and the lawn behind it do not match"),
    "house_shape": ("houses", "plain box: no garage wing, porch, front gables or bays"),
    "house_colour": ("houses", "wall colour not of the real street's colour family"),
    "big_building": ("houses", "large building with the wrong type or look"),
    "horizon": ("houses", "empty distance where there are houses or woods"),
    "street_trees": ("trees", "young boulevard or front-yard trees missing"),
    "tree_shape": ("trees", "trees as tall columns or bare trunks, or where none stand"),
    "lamps": ("street objects", "less than half of the street lights in view"),
    "poles": ("street objects", "utility poles or wires missing"),
    "fences": ("street objects", "fences or garden walls missing"),
    "signals": ("street objects", "signals or their poles in the wrong place or number"),
    "small_items": ("street objects", "shelters, hydrants, utility boxes missing"),
    "cars": ("life", "real cars in view, none in ours"),
}  # fmt: skip


def check_review(review: Mapping, views: list[str]) -> list[str]:
    """Problems in a review file (unknown codes, unknown or missing views)."""
    out = []
    for n, v in review["views"].items():
        if n not in views:
            out.append(f"view {n} is not in points.json")
        for code in [*v.get("faults", []), *v.get("na", [])]:
            if code not in FAULTS:
                out.append(f"view {n}: unknown code {code!r}")
        both = set(v.get("faults", [])) & set(v.get("na", []))
        if both:
            out.append(f"view {n}: both fault and n/a: {sorted(both)}")
    out += [f"view {n} was not reviewed" for n in views if n not in review["views"]]
    return out


def review_scores(review: Mapping, on_route: Collection[str] = ()) -> dict[str, dict]:
    """category -> code -> how many of the views that could show it have the fault; `on_route`
    names the views on the driven route (the others are on side roads near it), counted apart
    as [with the fault, judged]."""
    out: dict[str, dict] = {}
    views = review["views"]
    for code, (cat, text) in FAULTS.items():
        judged = [n for n, v in views.items() if code not in v.get("na", [])]
        bad = sorted(n for n in judged if code in views[n].get("faults", []))
        out.setdefault(cat, {})[code] = {
            "views_with_fault": len(bad), "views_judged": len(judged), "views": bad,
            "on_route": [sum(n in on_route for n in bad), sum(n in on_route for n in judged)],
            "definition": text, "source": "reviewer, real photo against ours",
            "independence": "independent",
        }  # fmt: skip
    sides = [s for v in views.values() for s in v.get("sidewalks", [])]
    if sides:
        out["roadside"]["sidewalk_sides"] = {
            "right": sum(bool(a) == bool(b) for a, b in sides), "judged": len(sides),
            "really_there": sum(bool(a) for a, _ in sides),
            "definition": "road sides where a sidewalk is there or not, as in the photo",
            "source": "reviewer, real photo against ours", "independence": "independent",
        }  # fmt: skip
    for key, cat, text in (("lamps", "street objects", "street lights counted in view"),
                           ("lanes", "road", "lanes in the driving direction")):  # fmt: skip
        pairs = [v[key] for v in views.values() if key in v]
        if pairs:
            out[cat][f"{key}_counted"] = {
                "real": sum(a for a, _ in pairs), "ours": sum(b for _, b in pairs),
                "views_equal": sum(a == b for a, b in pairs), "views_judged": len(pairs),
                "definition": text, "source": "reviewer, real photo against ours",
                "independence": "independent",
            }  # fmt: skip
    return out


def build(points: list[dict], review: Mapping | None, measured: Mapping | None,
          track: str, label: str) -> dict:  # fmt: skip
    card: dict = {"version": 1, "track": track, "label": label, "views": len(points),
                  "views_on_route": sum(bool(p.get("on_route")) for p in points),
                  "photo_dates": sorted({p["date"][:4] for p in points}),
                  "note": "no overall score on purpose: read each category with its sample size"}
    if review:
        card["reviewer"] = review.get("reviewer", "?")
        card["seen"] = review_scores(review, {p["n"] for p in points if p.get("on_route")})
    if measured:
        card["measured"] = {k: v for k, v in measured.items() if isinstance(v, dict)}
    return card


def _flat(d: Mapping, path: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    for k, v in d.items():
        p = f"{path}/{k}" if path else str(k)
        if isinstance(v, Mapping):
            out.update(_flat(v, p))
        elif isinstance(v, list) and k == "on_route":
            out[p] = v[0]
        elif isinstance(v, int | float) and not isinstance(v, bool):
            out[p] = v
    return out


def compare(old: Mapping, new: Mapping) -> list[str]:
    """Lines naming every number that changed between two scorecards."""
    a, b = (_flat({k: c.get(k, {}) for k in ("seen", "measured")}) for c in (old, new))
    rows = []
    for k in sorted(a.keys() | b.keys()):
        if a.get(k) != b.get(k):
            rows.append(f"{k}: {a.get(k, 'none')} -> {b.get(k, 'none')}")
    return rows
