# What a random place has, and what the builder does with it

`tools/coverage.py` picks random road points in boxes of your own (kept out of the repository),
asks OpenStreetMap what stands in view of each, and says for every class of thing whether the
builder builds it. "Score" is how noticeable the class is (1 to 3) times the number of points
that have it, for what is not built; half of that for what is partly built.

## Before railways and landmarks (`geometry.landmarks`)

21 random road points, everything within 250 m (tall things: 1500 m; hydro towers: 600 m).

| class | the builder | score | points | things | suburban (4) | urban (3) | industrial (3) | rural (5) | waterfront (3) | small town (3) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mast / telecom tower | ignored | 39 | 13 | 69 | 3 | 2 | 1 | 2 | 3 | 2 |  |
| water tower, tank | ignored | 24 | 8 | 37 | 1 | 2 | 1 | 2 | 0 | 2 |  |
| river, creek | dropped | 20 | 10 | 28 | 3 | 1 | 2 | 3 | 1 | 0 | water work |
| pond, lake | partly | 7.5 | 5 | 13 | 0 | 1 | 1 | 1 | 1 | 1 | rivers and creeks are dropped |
| footpath | partly | 7 | 14 | 397 | 3 | 3 | 2 | 1 | 3 | 2 | sidewalks built, other paths photo only |
| gate, bollard, block | ignored | 7 | 7 | 40 | 2 | 2 | 2 | 0 | 1 | 0 |  |
| bench, bin, bike rack | ignored | 6 | 6 | 17 | 2 | 2 | 2 | 0 | 0 | 0 | mapped ones are not placed |
| transmission tower | partly | 6 | 4 | 14 | 0 | 2 | 0 | 1 | 1 | 0 | only within 40 m of the road |
| chimney | ignored | 6 | 2 | 7 | 0 | 2 | 0 | 0 | 0 | 0 |  |
| railway track | ignored | 6 | 2 | 5 | 0 | 2 | 0 | 0 | 0 | 0 |  |
| silo | ignored | 6 | 2 | 3 | 0 | 2 | 0 | 0 | 0 | 0 |  |
| park | partly | 5 | 10 | 29 | 3 | 2 | 2 | 0 | 2 | 1 | photo and trees |
| school | partly | 5 | 5 | 8 | 1 | 1 | 0 | 0 | 1 | 2 | no portables, flag |
| church | partly | 4.5 | 3 | 6 | 0 | 1 | 1 | 0 | 0 | 1 | a plain block, no steeple |
| other man_made | ignored | 4 | 4 | 10 | 0 | 1 | 2 | 0 | 1 | 0 |  |
| flag pole | ignored | 4 | 2 | 2 | 0 | 0 | 0 | 0 | 2 | 0 |  |
| golf course | ignored | 4 | 2 | 5 | 0 | 0 | 0 | 1 | 1 | 0 | photo only |
| substation | ignored | 4 | 2 | 3 | 0 | 0 | 0 | 0 | 2 | 0 | transformers, fence |
| other amenity | partly | 3 | 6 | 31 | 2 | 1 | 0 | 0 | 3 | 0 | its building is built |
| other natural | ignored | 3 | 3 | 8 | 0 | 2 | 1 | 0 | 0 | 0 |  |
| swimming pool | ignored | 3 | 3 | 6 | 1 | 1 | 1 | 0 | 0 | 0 | photo only |
| lake, river, harbour | ignored | 3 | 1 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | water work |
| level crossing | ignored | 3 | 1 | 2 | 0 | 1 | 0 | 0 | 0 | 0 | lights, gates, crossbucks |
| golf hole parts | ignored | 2 | 2 | 66 | 0 | 0 | 0 | 1 | 1 | 0 | greens, bunkers: photo only |
| other leisure | ignored | 2 | 2 | 5 | 0 | 1 | 1 | 0 | 0 | 0 |  |
| storage yard, quarry, site | ignored | 2 | 2 | 2 | 0 | 0 | 1 | 0 | 0 | 1 | photo only |
| transmission line | partly | 2 | 2 | 2 | 0 | 1 | 0 | 0 | 1 | 0 | only within 40 m of the road |
| floodlight mast | ignored | 2 | 1 | 12 | 0 | 1 | 0 | 0 | 0 | 0 |  |
| memorial | ignored | 2 | 1 | 1 | 0 | 1 | 0 | 0 | 0 | 0 |  |
| other power | ignored | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |  |
| road | built | 0 | 21 | 428 | 4 | 3 | 3 | 5 | 3 | 3 |  |
| building | built | 0 | 20 | 1867 | 4 | 3 | 3 | 4 | 3 | 3 |  |
| land use | built | 0 | 17 | 148 | 3 | 3 | 3 | 2 | 3 | 3 |  |
| street lamp, stop, signal | built | 0 | 14 | 231 | 3 | 3 | 3 | 0 | 3 | 2 |  |
| wood | built | 0 | 13 | 59 | 2 | 2 | 1 | 4 | 2 | 2 |  |
| parking lot | built | 0 | 9 | 27 | 2 | 2 | 1 | 0 | 3 | 1 |  |
| pitch, playground, track | built | 0 | 7 | 21 | 1 | 1 | 1 | 0 | 2 | 2 |  |
| shop, restaurant, office | built | 0 | 6 | 12 | 2 | 1 | 2 | 0 | 1 | 0 |  |
| tree row, tree | built | 0 | 6 | 127 | 1 | 3 | 1 | 0 | 1 | 0 | from the lidar |
| bus stop | built | 0 | 5 | 13 | 2 | 1 | 1 | 0 | 1 | 0 |  |
| fence, wall, hedge | built | 0 | 5 | 170 | 1 | 2 | 1 | 0 | 1 | 0 |  |
| hydrant | built | 0 | 4 | 13 | 1 | 1 | 0 | 0 | 2 | 0 |  |
| hydro pole | built | 0 | 1 | 14 | 0 | 1 | 0 | 0 | 0 | 0 |  |

## After

The same points. Now built, wherever the map has them: railway tracks, level crossings and railway
bridges, hydro towers with their wires, water towers, tanks, silos, telecom masts, chimneys, wind
turbines, floodlights, steeples, cemeteries, flag poles, substations, station platforms, benches,
bins, bike racks, picnic tables, bollards, statues, memorials and golf pins. What is left (rivers,
lakes and harbours are other work):

| class | the builder | score | points | things | suburban (4) | urban (3) | industrial (3) | rural (5) | waterfront (3) | small town (3) | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| river, creek | dropped | 20 | 10 | 28 | 3 | 1 | 2 | 3 | 1 | 0 | water work |
| pond, lake | partly | 7.5 | 5 | 13 | 0 | 1 | 1 | 1 | 1 | 1 | rivers and creeks are dropped |
| footpath | partly | 7 | 14 | 397 | 3 | 3 | 2 | 1 | 3 | 2 | sidewalks built, other paths photo only |
| park | partly | 5 | 10 | 29 | 3 | 2 | 2 | 0 | 2 | 1 | photo and trees |
| school | partly | 5 | 5 | 8 | 1 | 1 | 0 | 0 | 1 | 2 | no portables |
| other man_made | ignored | 4 | 4 | 10 | 0 | 1 | 2 | 0 | 1 | 0 |  |
| golf course | ignored | 4 | 2 | 5 | 0 | 0 | 0 | 1 | 1 | 0 | photo only |
| gate, bollard, block | partly | 3.5 | 7 | 40 | 2 | 2 | 2 | 0 | 1 | 0 | bollards only |
| bench, bin, bike rack | partly | 3 | 6 | 17 | 2 | 2 | 2 | 0 | 0 | 0 | no recycling boxes, fountains |
| other amenity | partly | 3 | 6 | 31 | 2 | 1 | 0 | 0 | 3 | 0 | its building is built |
| other natural | ignored | 3 | 3 | 8 | 0 | 2 | 1 | 0 | 0 | 0 |  |
| swimming pool | ignored | 3 | 3 | 6 | 1 | 1 | 1 | 0 | 0 | 0 | photo only |
| lake, river, harbour | ignored | 3 | 1 | 2 | 0 | 0 | 1 | 0 | 0 | 0 | water work |
| other leisure | ignored | 2 | 2 | 5 | 0 | 1 | 1 | 0 | 0 | 0 |  |
| storage yard, quarry, site | ignored | 2 | 2 | 2 | 0 | 0 | 1 | 0 | 0 | 1 | photo only |
| golf hole parts | partly | 1 | 2 | 66 | 0 | 0 | 0 | 1 | 1 | 0 | pins; greens and bunkers: photo only |
| other power | ignored | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 |  |
