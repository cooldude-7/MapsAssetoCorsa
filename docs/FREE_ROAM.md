# Free roam areas: how it works and why

A free roam map covers a square area. Every public street in it can be driven both ways, with
no main route. This note records the design decision (made before the code was written) and
the parts that carry it.

## The decision

**Main route versus side roads today.** `build.py` draws the main route as a ribbon (a lattice
along the centreline) and `geometry/network.py` draws everything else as polygons on one height
field: side roads, corners, roundabouts, medians, cul-de-sacs, sidewalks, stop bars, driveways.
What sets a side road back is not its surface but its surroundings: it is only built within
150 m of the route, its height profile is made on its own (pinned where it meets another road),
bridges are left out, and signs, lights, poles, signals, terrain, trees, houses and the aerial
photo are all planned by distance from the route.

**Options.**

1. *One long route through every street.* Rejected: streets would be driven twice, the route
   cannot pass a junction more than once, and turning at every corner is where the ribbon is
   weakest.
2. *A new mesher for whole networks.* Rejected: it would copy `network.py` while others are
   fixing it.
3. *One straight street as the "route", all others as network side roads, and every
   route-distance rule replaced by distance to any street.* **Chosen.** The surfaces, corners,
   control, markings, sidewalks and driveways all come from the existing, tested code, called
   and not copied.

**The spine** is one two-way through street that never turns at a corner, best with both ends at
the area's edge. It holds the pits and starts, and nothing else about it is special.

**Strokes.** The streets are joined into *strokes*: one street followed straight on through its
junctions (same name first, then straightest). A stroke looks like a small route, so the
furniture planner (lights, poles, wires, speed signs, signals, turn arrows, chevrons) runs once
per stroke, and every street gets what the main route gets. Each junction belongs to its most
important stroke, so nothing is planned twice.

**Heights.** Side road profiles made one at a time leave a flat spot and a bump at every
junction. In an area all strokes are solved together (one sparse least-squares problem: follow
the lidar ground, stay smooth, meet exactly at junctions, stay level across a bigger road).
The network then reads its "ground" from that solution, and `AreaHeight` replaces its height
field: the bigger road keeps its own surface through a junction and the smaller one blends
into it over 5 m, which is what the route already did for its side roads.

**The edge.** Streets are cut at the square. A concrete barrier closes each cut end, inside the
hidden walls that already run along every road (so the car cannot leave the map), and the
terrain carries on beyond them.

## Modules

| file | job |
|------|-----|
| `geo/area.py` | the square and its limits, the streets in it, strokes, the spine, what is reachable |
| `geo/named_places.py` | schools, parks, shops and other named places for the GPS |
| `area.py` | the build: options for an area, `build_track`, the surface check on the result |
| `geometry/area.py` | hooks for terrain, photo tiles, barriers, the closed AI line, map.png, nav file |
| `geometry/area_network.py` | hooks for `build_network`: heights, lines, who stops at a junction |
| `geometry/area_furniture.py` | the furniture planner once per stroke, merged |
| `geometry/surface_check.py` | drives every lane and reports gaps, steps, holes and terrain on the road |
| `town.py` | a grid of squares built one after another, and whether neighbours meet |
| `app/static/area.js` | the box tool in the app |

`data/acmg_nav.json` comes from `nav_export.py`, the same writer as for A to B maps. Hooks in
shared files are marked `# free roam`.

## Limits and budgets

- Square side 0.4 km to 2.5 km; the app warns above 4.2 km2. Everything is loaded at once.
  Bigger than one square: `drift-maps town` builds a grid of squares, each a map of its own
  (docs/OPEN_WORLD.md).
- Meshes, markings and photo tiles are cut on a 250 m grid, so tile loading can be added.
- Budgets for 2 x 2 km: 24,000 trees, 7,000 buildings (48 MB), scaled down with the area.
- Only ground inside the hidden walls is physical; the ground beyond is drawn only.
- Not built: parking aisles, private service roads, pockets that can only be reached from
  outside the square, and bridges on side streets.

## Checking a map

`python -m driftmaps.geometry.surface_check TRACK.kn5 data/acmg_nav.json` repeats the check
that every area build runs.
