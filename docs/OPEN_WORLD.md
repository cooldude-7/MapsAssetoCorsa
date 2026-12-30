# A whole town as one map: where we are

The wish: one free roam map of a whole town (about 14 x 10 km of streets), in full detail, on a
gaming laptop. This note says what works today, what was measured, what comes next, and what
only you can find out, in the game. Nothing here has been tried in the game yet.

## In short

- **Works today:** `drift-maps town` builds a town as a grid of free roam squares, one after
  another. Every square is a normal free roam map you can drive. If the build stops (crash, closed
  laptop, power cut), the same command carries on and loses one square at most.
- **Does not exist yet:** driving from one square into the next. The squares are separate maps.
  Their streets stop at a barrier near the edge, and the two sides of an edge do not line up yet
  (measured below).
- **The big unknown:** whether the game can hold the roads of a whole town at once. The numbers
  below say it will not fit unless the game loads and drops parts while you drive. That loading is
  written (`docs/tile_streaming.md`) but has never run in the game. It stays off by default.

## What was measured

Three squares around the same middle, in a town of houses, built with the normal settings. The
machine had 4 processor cores and was shared with five other jobs. So every time below is too
high, and by a different amount each time: while the 1.2 km square was built, 15 to 20 programs
wanted the 4 cores. The counts, the memory and the file sizes are exact. The seconds are not.

| | 0.5 km square | 0.8 km square | 1.2 km square |
|---|---|---|---|
| area | 0.25 km2 | 0.64 km2 | 1.44 km2 |
| streets built | 4.6 km | 11.1 km | not finished |
| buildings, trees | 479, 3,108 | 988, 6,759 | not finished |
| whole build on the clock | 502 s | 553 s | stopped by hand (see below) |
| of that: waiting for map servers | 198 s | 168 s | none (downloaded before) |
| of that: our own work | 299 s | 382 s | |
| step: aerial photo | 51 s | 118 s | 415 s on the clock |
| step: buildings | 40 s | 75 s | |
| step: side roads and junctions | 20 s | 38 s | 157 s on the clock |
| step: reading the laser scans | 7 s | 13 s | 68 s on the clock |
| step: writing the files | 129 s | 60 s | |
| memory before / after the photo step | 0.6 / 1.4 GB | 1.0 / 1.4 GB | 1.2 / 2.0 GB |
| highest memory of the whole build | 1.9 GB | 2.1 GB | at least 2.0 GB |
| map file | 58 MB | 92 MB | |

The 1.2 km square first crashed (a bug in the road reading, below). The second try was
stopped by hand in the buildings step, after 14 minutes of running: the machine was down to
3.4 GB of free memory and the other jobs had priority. It had used 330 s of processor time in
about 870 s of running, so it ran at well under half speed. "Writing the files" includes
painting the tree and wall textures again (about 40 and 20 s), which a computer normally does
once.

One clean figure, made at the end with `tools/buildtimes.py`: the 0.5 km square again, with
everything already downloaded. The whole build took **140 seconds of processor time** (192 s
on the clock): aerial photo 48, buildings 17, writing the files 17, side roads and junctions
14, fences 9, trees 7, laser scans 6, the rest 22. Up to the end of the photo step the 1.2 km
square had used 305 s where this one used 76 s: 4 times the work for 5.8 times the area.

What the numbers say:

- **Memory is not the problem.** The highest memory use grows slowly with the area:
  1.9 GB at 0.25 km2, 2.1 GB at 0.64 km2, and 2.0 GB after the photo step at 1.44 km2 (that build
  was not finished, so its highest is not known).
  A 1 km square fits easily in 32 GB. Building one square at a time keeps it there however big
  the town is.
- **Each square pays a fixed price first.** Before any real work a square asks six map servers
  for its streets, sidewalks, signs, places, buildings and land use. That took 170 to 200 seconds
  per square here, whatever its size, and once a server did not answer: that square was built
  without its parking lots and bus stops. For a town of 150 squares that is about 7 hours of
  waiting. Downloading the road data once (`drift-maps offline download`) takes away the waits
  for streets, buildings and signs (not measured here: it was not installed on this machine).
  Photos, scans and heights are already downloaded ahead by the app.
- **The work grows a little slower than the area**, as far as it was measured: up to the end
  of the photo step 76 s of processor time at 0.25 km2 and 305 s at 1.44 km2. Nothing measured
  grows faster than the area.
- **The longest step is the aerial photo** ("Draping the aerial photo": 51 and 118 seconds,
  about a third of the work at 0.64 km2). It grows about like the area. Its image work ran one
  photo tile after another; it now runs several at once. See "Made faster" below.
- **A step to watch:** "Building side roads, junctions and roundabouts".
  It took 20, 38 and 157 seconds. The last figure is from the busy machine, so it is not proof
  that the step grows faster than the area. It is the first to measure again.
- **What could not be measured:** how fast each single step grows with the area. The clock on
  a busy machine cannot tell. `tools/buildtimes.py` now records the processor time of every
  step, which a busy machine does not change. It must be run again on a quiet machine:

      python tools/buildtimes.py run a.json -- build --area LAT,LON,500m --name a --out DIR
      python tools/buildtimes.py run b.json -- build --area LAT,LON,1km --name b --out DIR
      python tools/buildtimes.py table a.json:0.25 b.json:1

- **File size:** about 105 to 135 MB per square kilometre, plus 24 MB of textures that every map
  carries.

### What the map file is made of

| part | 0.25 km2 | 0.64 km2 | can it be loaded while driving? |
|---|---|---|---|
| textures every map has (trees, walls, signs) | 23.8 MB | 23.7 MB | shared once |
| aerial photo of the ground | 10.2 MB | 16.1 MB | yes |
| things you only see (houses, trees, parked cars, paint) | 17.2 MB, 293,000 triangles | 36.0 MB, 635,000 triangles | yes |
| things the car can touch (roads, curbs, sidewalks, near ground, walls) | 6.6 MB, 130,000 triangles | 15.9 MB, 310,000 triangles | **no**: the game builds its physics once, at the start |

### The whole town, worked out from this

The town was counted earlier (the whole-town section of docs/tile_streaming.md): 153 km2, 1,100 km of
public roads, 64,000 buildings. The measured squares are dense housing with 17 km of streets
per km2; the town as a whole has 7. So the town is like 64 of our 1 km squares of work, spread
over about 150 squares of ground.

- **Build time:** a 1 km square full of streets needs about 7 minutes of processor time, plus
  3 minutes of waiting for servers the first time, plus about a minute that every square
  costs. For 150 squares and 64 squares' worth of streets that is 17 to 21 hours on a machine
  like this one. On your laptop less, but it stays a job for a night or two. That is why it
  can be continued.
- **Disk:** 105 to 135 MB per km2 of dense housing, and 24 MB of shared textures in every square:
  about 11 GB for the town as separate squares.
- **Things the car can touch:** about 0.5 million triangles per km2 of dense housing, so about
  30 million for the town. The earlier count, scaled from a route, said 43 million. Either way
  it is tens of millions, and we do not know how many the game can take at once. That is what
  the second game test below must find.
- **Things you only see:** about 1 million triangles and 80 to 110 MB per km2 of dense housing,
  with the photo. All at once that is more than a laptop graphics card holds (8 GB), so they
  must be loaded near the car and dropped behind it.

So the honest picture: the town cannot be one map that is loaded all at once. It can only work
as one map whose scenery comes and goes while you drive, with a physics part thin enough for
the game. Both must be proven in the game before more is built on them.

## Made faster

- The aerial photo step did its image work (erasing the photo's own road beside ours, filling
  lawns, summer colours) one tile at a time. It now does several tiles at once, and lets each
  fetched photo go as soon as it is done. The tiles come out the same, pixel for pixel
  (`tests/test_area_drape.py`).
  On a real 0.5 km square all 38 photo tiles came out byte for byte the same as before. The
  gain depends on free processor cores: on made-up ground with real tile sizes the step's image
  work took 44 s one at a time and 27 s on threads in one run, and no less in the next run,
  when other jobs had the cores. The price: the highest memory of that step rose from 1.9 to
  2.3 GB (several tiles are in work at once; this does not grow with the area).

Found and not fixed (other people's files):

- **Two builds of the same square are not the same.** The 0.5 km square built twice from the
  same downloaded data: the road, curbs, paint, ground, photo tiles and all textures were
  identical, but trees found in the laser scan (2,373 and 2,354), fence length (2,436 and
  2,453 m), driveway cars (51 and 58) and some building meshes differed. Something in those
  steps depends on chance or on timing. Neighbouring squares will never match in those until
  it is found, and "the output did not change" cannot be proven by counting meshes.

- `geometry/road_fit.py`, `_unbuilt`: the 1.2 km square crashed there ("index 1 is out of bounds
  for axis 0 with size 1"). A road read without any line gives `_painted` one value instead of
  one per station. Fix: `paint = np.broadcast_to(_painted(read.tracks), near.shape)`. Until it
  is fixed such a square fails; the grid marks it "failed" and goes on with the next. (The
  1.2 km numbers here were made with that one line worked round in the measuring script.)

## A town in pieces

    drift-maps town --name "My town" --corner LAT,LON --grid 3x2 --square 1km
    drift-maps town --name "My town" --area LAT,LON,LAT,LON --square 1km
    drift-maps town --name "My town" --id my_town --status

`--corner` is the south-west corner. Squares are named `r0c0` (south-west), `r0c1` (one to the
east), `r1c0` (one to the north). What comes after `--` goes to every square's build, for example
`-- --detail high --offline`. This is a command line tool; the Windows app has no button for it
yet.

- **One square at a time, each in a program of its own.** Memory never grows past one square,
  and a crash in one square cannot take the others with it. The builds run at low priority.
- **Continue.** Run the same command again. Built squares are skipped. A square that was being
  built when the run stopped is built again. Failed ones wait for `--retry-failed`.
- **What it writes.** Every square is a track folder `<id>_r0c1`. The state is in
  `<id>_town/town.json` (rewritten whole after every square), each square's log in
  `<id>_town/logs/`. A square that is stuck for three hours is stopped and counted as failed.
- **Squares it leaves out.** A square needs a two-way street about 320 m long for the start
  line and pits. A square without one (or without any street) is "left out" with the reason.
  With 1 km squares this is rare in a town; with 500 m squares it happened at once in the test.
- **Squares built without some data.** If a server did not answer, the square is built without
  that part and named in the summary. `--redo-incomplete` builds those again.
- **The grid is fixed.** The line between two squares is one number that depends only on the
  corner and the square size. Both neighbours get exactly that number, and a bigger grid later
  moves no square. The photos, scans and heights lie on their own fixed grids already, so both
  sides of an edge read the same data.
- **Size of a square.** 1 km is a good start:
  the price every square pays is paid 150 times and not 600 times, nearly every square has a
  street long enough for the start line, and memory stays near 2 to 3 GB.
  The largest square finished here was 0.8 km; 1.2 km was started and not finished.

### Do the edges meet? Not yet

Every square now writes `data/acmg_edges.json`: each street end at its edge, as a place on Earth
and a height above sea level. `drift-maps town` compares both sides of every shared edge and
prints how far apart the streets are. It only measures.

No two real neighbouring squares could be built in the time there was. Two neighbouring
600 m squares of a made-up town were (`tests/test_area.py`): all 4 street ends at the shared edge
were found on both sides, up to 3.0 m apart in plan and 0.09 m in height, the same width. So
today a car could not cross: there is a gap, a step and two barriers.

What makes them miss, in the builder as it is:

1. A street is not cut exactly on the edge line. In the 0.8 km square the 16 cut ends lay from
   1.7 m inside to 1.1 m outside it.
2. Each square works out its street heights on its own, so the same street can arrive at the
   edge at two heights.
3. Each square closes its streets with a barrier and a hidden wall, and carries its ground and
   far houses on past the edge, where the neighbour builds them again.
4. Each square has its own zero point, start line, pits and AI line.

## What is next, in this order

1. **You: the two game tests below.** They decide whether steps 3 and 4 are worth building.
2. **Seams** (can be built and tested without the game): streets cut exactly on the line; at a
   shared edge the height, slope, width and markings come from the data at that point only, so
   both sides get the same; no barrier there; ground and buildings stop at the line. The edge
   report must then say "they meet" for every edge.
3. **One map from the pieces:** all squares in one frame with one start, one set of pits and
   one GPS map, the squares' files listed together.
4. **Loading while driving** for the scenery of the squares (the tile loading that exists), and
   a physics part thin enough for the game (step 1 gives the limit).
5. Then the town, district by district.

## What you must test in the game

Nothing below has been run in the game by us. Please note the numbers; they decide the plan.

**Test 1: does loading while driving work at all?** This is the existing tile loading test,
about 15 minutes: `docs/checklists/tile_streaming.md`. Send back the first line of its window
(PASS, OK, FAIL ...) and the log file it names.

**Test 2: how much can the game hold at once?** About 20 minutes.

1. Make two free roam maps around the same place, in a part of town full of houses: in the
   app choose "Area (free roam)" and draw a box of about 1 x 1 km (the app shows the size),
   name it "World 1"; then one of about 2 x 2 km, "World 2". From a command line the same is
   `drift-maps build --area LAT,LON,1km --name "World 1" --install`, and `2km` for the other.
2. Start a practice session on "World 1" with any car. Time the loading with a phone, from the
   click on Start to the car in the pits.
3. Drive two minutes through the middle of the map. Read the frames per second: move the mouse
   to the right edge of the screen and open the game's own "Render Stats" app.
4. With the game still running press Ctrl+Shift+Esc, open "Details", find `acs.exe` and note
   its "Memory". Then open "Performance", "GPU" and note "Dedicated GPU memory".
5. Do the same on "World 2".
6. Send back for each map: loading time, frames per second, memory, GPU memory, and whether
   anything looked or drove wrong (falling through the road, missing houses, stutter).

If "World 2" loads and drives well, a town district of about 4 km2 is possible as one plain
map today, and the limit lies higher. If it does not, the limit is between the two and the
physics part must get thinner before anything bigger.

**Test 3 (only when the edges meet, later):** two neighbouring squares as one map; drive across
the edge at 60 km/h and at walking speed; no bump, no gap, no wall.
