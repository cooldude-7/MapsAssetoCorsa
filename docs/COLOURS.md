# Colours of the ground and the buildings

What the default maps wear, where each value comes from, and where to change it. "ASSUMED" marks
values without a measurement. All pictures are made by our own code.

## How the values were found

- **Street photos** (Mapillary, only looked at and measured, never copied into the project): the
  photos' exposure is unknown, so only ratios against the road next to an object are used. With
  the road at grey 116 a lawn is about (88, 106, 51) and a sidewalk 1.1 to 1.3 times the road.
- **The aerial photo** (the one already draped on the ground) gives each street's asphalt tone.
- **Wall colours from street photos** (`geometry/wall_photos.py`): each photo comes with where its
  camera stood and looked, so the pixels of a wall can be found. The same wall differs by about
  60 grey levels between two cameras, so brightness is measured against the road in the picture
  and evened out between drives and between photos (snow on the road made white walls grey), the
  typical wall ends at the brightness of the typical wall style, and two photos must agree. At
  most 220 photos per map, those that show the most buildings, stores first; they stay in the
  cache folder. Without a Mapillary key or a photo, a building keeps the palette below.

## Ground: `ac/surface_textures.py`, `geometry/surface_look.py`

| Surface | Mean sRGB | Tile | Note |
|---|---|---|---|
| Asphalt "new" | 101 | 16 m | bluish neutral; new or major roads |
| Asphalt "worn" | 114 | 16 m | the default |
| Asphalt "old" | 124 | 16 m | lighter and a little warmer; older residential streets |
| Shoulder | 143, 139, 124 | 4 m | fine crushed stone, ragged grass at the outer edge |
| Curb and gutter | gutter 137, face 156, edge 184, top 169 | 1 x 3 m | pale and warm, sharp steps |
| Sidewalk | 158, 154, 144 | 1.5 m | a joint every 1.5 m |

The three asphalts (2048 px) and the shoulder are always DDS files; they add about 9 MB to a track.

`ROAD_GREY` sets the three asphalt levels and is the one knob for road brightness.

**Age per street** (`street_ages`): the median tone of a street in the aerial photo against the
median of all residential streets of the map. Below 0.92 is new, above 1.03 old. Without a photo
the road class decides. The road meshes are cut along the streets' borders (`cut_mesh`): the
surface keeps its exact shape, only the material changes.

**Wear** (`wear`): colour only, no bumps. Thin sealed cracks and a few patches on worn and old
streets, away from junctions. Tyre tracks are left out: they looked painted on.

**Grass by the curb** wears the photo tile of the lawn behind it (`LawnDrape`); before that the
photo's own curb and sidewalk are painted over with the lawn around them (`lawn_fill`). Summer
grass in the photo is tinted by `SUMMER` in `geometry/aerial_ground.py`.

**Curbs** keep their shape (0.30 m gutter, 0.18 m face, 0.15 m top), because car physics and other
modules use it. They look narrower because only the face and the top are pale; the gutter is a little darker. The gutter's road edge goes
3 cm under the asphalt (`TUCK_M`): the network leaves a hairline hole there.

## Houses: `geometry/building_colours.py`

`house_palette(street, house, era, group)` returns everything one house wears: wall, stone or
brick on the front's ground floor, roof, trim, garage and door. It depends on the street's name
and the house's id only, never on the track's name, so a street looks the same on every map.

- A street draws one family. Newer areas: tan, beige or grey-brown brick, rarely grey, and never
  all red: on one street in ten, about a third of the houses are red. Older streets mix brick
  (red is common) and siding. ASSUMED shares for newer streets: tan 42 %, grey-brown 26 %,
  beige 18 %, mixed with red 10 %, grey 4 %.
- No open data has the building years here. Row houses and tall walls count as "new", streets of
  mostly low houses as "older", houses outside towns as "country" (no family).
- Houses are matched to the street their front wall faces.
- With an aerial photo, the roof colour still comes from the photo (shingles only in towns).
  Flat roofs take the nearest of white, grey or black membrane and gravel, large ones piece by
  piece (`Building.roof_parts`). Trees above a roof and shadows on it are left out.

## Large buildings

`large_use` decides what a building is: its own OSM tags, then its name, then the land it stands
on, then its size. `large_wall` picks the wall, and OSM's `building:colour` and
`building:material` win where they are filled in.

| Use | Walls |
|---|---|
| Hospital, clinic | white metal panel and glass, precast with ribbon windows, curtain wall |
| Office | precast with ribbon windows, panel and glass, curtain wall |
| School | buff or red brick with ribbon windows, some precast |
| Apartments | brick; from about six storeys light or brick walls with balconies |
| Parking garage | concrete spandrels with open levels |
| Warehouse, plaza | as before (metal panel, precast; stucco and brick) |

Storeys are 3.8 to 4.2 m high (homes 3 m, parking 3.2 m). Where only the highest point of a flat roof
is measured, the walls go up to the height that a quarter of the roof reaches, because a stair tower or
one tall wing would otherwise add floors.

An untyped building with shops in it is flats over shops only when a quarter of its roof is 11 m
up. An untyped block in a town of 350 m2 or more is flats, not a house, when half its roof is that
high, or when it is flat and 8.5 m up (`_by_roof`).

## Shop fronts and bare walls: `ac/facade_textures.py`, `geometry/facades.py`

**Rows** (`Building.row`): the map often draws a main street's block as one building. With two or
more named shops in it and its front within 14 m of the middle of the street, every shop unit
gets a wall, windows and cornice of its own, in the colour the photos show for that unit. A plaza
behind its parking lot stays one building.

Every shop unit gets one of 16 drawn fronts, never the one next to it; which one is ASSUMED.
Buildings with rooms over the shops draw from painted wood too and get a cornice, windows upstairs
and, over 40 % of the shops, an awning. The names on the sign bands are the real ones from the
map. Walls without shops carry service doors, downspouts, meters and vents, unless another
building touches them.

An untyped building is a **barn** only outside towns, with fields on at least a quarter of the
land 120 to 220 m around it, a plain rectangle of 80 to 2,000 m2 and at most 32 m deep, walls under
8.5 m, no name, and not on a campus, plaza or industrial lot (`farm_like`).

## To judge in the game

The game's own lighting decides the final look, and it can't run where these were tuned. Check
first: the road at noon and at dusk (`ROAD_GREY`), the lawn (`SUMMER`), and the concrete of curbs
and sidewalks.
