"""The findings in plain words, for someone who drives the map and has never seen this code."""

from __future__ import annotations

# Kind of finding -> what a driver would see there. The worst come first: the list the player
# sees keeps this order.
KINDS: dict[str, str] = {
    # The road itself
    "surface_hole": "There is a hole in the road.",
    "road_covered": "Grass or a sidewalk lies over the road.",
    "terrain_over_surface": "The ground comes up through the road or its curb.",
    "terrain_in_bridge": "The ground comes up into a bridge.",
    "surface_step": "There is a small step where two road surfaces meet.",
    "surface_zfight": "Two road surfaces lie in each other and may flicker.",
    "curb_kink": "The curb at an intersection has a kink or a notch in it.",
    "curb_wobble": "The curb at an intersection swings to and fro instead of running straight.",
    "curb_off_photo": "The curb at an intersection is not where the real one is.",
    "road_ends_short": "A road goes on here in reality, and its edge was built across it.",
    "island_missing": "A real traffic island is missing here.",
    "island_not_there": "This traffic island is not there in reality.",
    "street_off_curb": "The edge of this street is not where its real curb is.",
    "street_off_line": "The edge of this road is not where its painted edge line is.",
    "street_pinch": "This street gets narrower or wider for a few metres, and no real curb does.",
    "edge_swing": "The edge of the road has a bulge or a dent here, and the real one has none.",
    "edge_step": "The edge of the road steps aside here, and the real one does not.",
    "edge_wobble": "The curb wobbles here instead of running in a straight line or a clean curve.",
    "street_gap": "A street or lane is interrupted: a piece of it has no asphalt.",
    "street_on_grass": "A street lies beside the real one, on the grass.",
    "curb_not_seen": "The real curbs of this intersection are hidden, so they are a guess.",
    # Things in the way
    "building_on_road": "A building stands on the road.",
    "tree_on_road": "A tree stands on the road.",
    "post_on_road": "A pole or a light stands on the road.",
    "prop_on_road": "An object from a park or a parking lot stands on the road.",
    "lot_on_road": "A parking lot or a sports field covers part of the road.",
    "sign_on_pavement": "A sign stands on the road.",
    "sign_too_near": "A sign stands right at the edge of the road.",
    "tree_on_sidewalk": "A tree stands on the sidewalk.",
    # Junctions
    "no_control": "A junction has no stop sign, yield sign or traffic light.",
    "minor_without_sign": "A side street of a junction has no stop or yield sign.",
    "one_arm_without_sign": "One street of a junction has no sign, and all the others do.",
    "free_arms_not_one_road": "Two streets meet at a corner and neither has to stop.",
    "stop_sign_at_signals": "A stop sign stands at a junction with traffic lights.",
    "approach_without_signal_head": "A street at traffic lights has fewer than two facing it.",
    "signals_without_crosswalk": "A junction with traffic lights is missing a crosswalk.",
    "crosswalk_only_in_photo": "The photo shows a crosswalk that the map does not have.",
    "crosswalk_not_in_photo": "The map has a crosswalk that the photo does not show.",
    "crosswalk_guessed": "The photo is unclear here: whether there is a crosswalk is a guess.",
    "signals_without_line": "A street comes to traffic lights without a stop line.",
    "stop_without_line": "A stop sign has no stop line on the road.",
    "line_without_stop": "A stop line has no stop sign.",
    "doubled_stop": "Two stop signs stand side by side for the same street.",
    "all_way_tab_missing": "An all-way stop is missing the small ALL WAY sign.",
    "stop_on_the_left": "A stop sign stands on the wrong side of the road.",
    "stop_hard_to_see": "A stop sign is turned away or stands too far from the road.",
    "stop_far_from_line": "A stop sign stands far from its stop line.",
    "line_misplaced": "A stop line is in the wrong place.",
    "crosswalk_staggered": "The two halves of a crosswalk do not line up.",
    "crosswalk_on_one_carriageway": "A crosswalk ends in the middle of the road.",
    # Painted lines
    "line_step": "A painted line stops and goes on a step to the side.",
    "line_jump": "A painted line jumps sideways.",
    "line_doubled": "Two painted lines run almost on top of each other.",
    "paint_off_pavement": "Paint lies beside the road.",
    "paint_floating": "Paint floats above the road.",
    "paint_covered": "Paint is hidden under the road.",
    "paint_on_other_road": "A line is painted across another road.",
    "paint_zfight": "Two pieces of paint lie in each other and may flicker.",
    # Signs, lights and posts
    "sign_in_building": "A sign stands inside a building.",
    "light_in_building": "A street light stands inside a building.",
    "signal_in_building": "A traffic light post stands inside a building.",
    "post_in_building": "A pole or a post stands inside a building.",
    "light_in_driveway": "A street light stands in a driveway or where its curb is lowered.",
    "sign_float_or_buried": "A sign floats above the ground or is sunk into it.",
    "sign_faces_away": "A sign faces away from the drivers it is for.",
    "sign_oneway_not_oneway": "A one-way sign stands on a two-way street.",
    "sign_oneway_short_split": "A one-way sign stands at a short piece beside a traffic island.",
    "sign_keep_right_off_median": "A keep-right sign stands beside its traffic island, not on it.",
    "sign_duplicate": "The same sign stands there twice.",
    "sign_name_wrong": "A street name sign shows the name of another street.",
    "sign_name_far": "A street name sign stands far from any junction.",
    "tree_hides_sign": "A tree hides a sign.",
    # Houses and yards
    "fence_crossing": "Two fences run through each other.",
    "fence_alone": "A piece of fence stands on its own, joined to nothing.",
    "driveway_to_shed": "A driveway leads to a garden shed.",
}


def sentence(kind: str) -> str:
    return KINDS.get(kind, f"Something looks wrong ({kind.replace('_', ' ')}).")


def place(where: dict, area: bool = False) -> str:
    """A `Ctx.where` in words. A free roam map has no start to count from: its map position."""
    if area:
        return "at " + where["ll"].replace(",", ", ")
    s = where["s"]
    away = f"{abs(s) / 1000:.1f} km" if abs(s) >= 1000 else f"{abs(s):.0f} m"
    text = f"{away} {'before' if s < 0 else 'after'} the start"
    return f"{text}, {where['off']:.0f} m off the route" if where["off"] > 30.0 else text


def headline(total: int, failed: int = 0) -> str:
    """The one line of a build."""
    if total:
        text = f"Map check: {total} thing{'s' if total != 1 else ''} to look at"
    else:
        text = "Map check: nothing to look at"
    if failed:
        text += f" ({failed} check{'s' if failed != 1 else ''} could not run)"
    return text
