# Tile streaming

**Status: experimental, off by default, NOT YET TESTED IN THE GAME.** The cut, the decisions and
the scripts are tested outside it (`tests/test_stream_tiles.py`). In-game steps:
[checklists/tile_streaming.md](checklists/tile_streaming.md).

A built track is cut into a main KN5 that is always loaded and small visual KN5s per square tile.
A CSP track script loads the tiles near the car and removes the ones behind it.

    drift-maps build ... --dds --stream-tiles 250

makes the normal track plus `<id>_tiles`, and a zip of each with the test app. From code:
`stream_tiles.split_kn5(kn5, buildings, TileOptions(...))` works on any KN5 our builder makes.

## Tile format (version 1)

```
<id>/<id>.kn5                      main: roads, paint, bridges, guardrails, hidden walls, physics
                                   ground, far trees and ground, dummies, and the stand-ins
<id>/extension/ext_config.ini      [SCRIPT_0] SCRIPT = acmg_tiles.lua
<id>/extension/acmg_tiles.lua      core.lua + the tile list + runtime.lua, in one file
<id>/extension/tiles/shared.kn5    the textures of the object tiles, on 1 cm triangles
<id>/extension/tiles/t_I_J_obj.kn5 buildings, near trees, furniture, signs, places; no textures
<id>/extension/tiles/t_I_J_gnd.kn5 the photo ground, with its own textures
<id>/extension/tiles/tex/*.dds     the shared textures as files (second way, below)
<id>/extension/tiles/tiles.json    the same list for tools, with sizes
```

- Tile (I, J) covers X from `I * tile_m` and Z from `J * tile_m` (AC metres; `n3` means -3).
- Things are never cut in two: each connected piece goes to the tile of its middle. So a tile's
  real bounds (`x0 z0 x1 z1`) can reach past its square, and distances use the real bounds.
- Each list entry has: `id, file, shared, low, x0, z0, x1, z1, load, unload, mb`.
- Stand-ins in main: `lo_blk_t_I_J_p<k>` (one box with a roof per building, 14 vertices, 0.3 m
  inside the real one) and `lo_gnd_t_I_J_p<k>` (ground with a point every 8 m, 0.3 m lower,
  photo at about 1.6 m per pixel). The script hides them while the real tile shows. If hiding
  fails they stay mostly out of sight.
- Tiles never contain physics. Names starting with a digit stay in main.

## Rules (csp/track-tiles/core.lua)

| Rule | Value |
|---|---|
| Load objects / ground | within 450 m / 300 m of the car, or of its path over the next 6 s (at most 400 m) |
| Unload objects / ground | beyond 600 m / 420 m. The gap stops tiles flickering in and out |
| Order | soonest reached first; tiles behind the car wait |
| At once | 2 loads, 1 tile shown per frame |
| Start, restart, teleport | 4 loads and 4 shown per frame until everything near is in (20 s at most) |
| Removing | stand-in back, tile hidden, removed at least 3 frames later, at most 4 per second |
| Failed load | tried 3 times, waiting 5 and 10 s; a load with no answer after 30 s frees its slot |

Simulated outside the game, on the test route with an assumed 0.4 s load time, no tile came late at 50, 120 or
200 km/h and at most 36 of 71 were loaded at once. Deciding takes 0.06 ms per frame for 4,500
tiles.

**If memory is not given back.** The changelog says that since CSP 0.2.3 a loaded KN5 stays until
it is removed explicitly, so the script calls `:dispose()`. It compares graphics memory at moments
with the same tiles loaded. If memory keeps growing, or `:dispose()` is missing, it switches to
hiding tiles and showing them again. Memory then stops at "every tile seen once".

## What CSP allows

"Doc" is CSP's public documentation or changelog; "SDK" is the user's own 0.2.11 SDK; "used" means
`csp/new-modes/acmg-touge/mode.lua` relies on it. ASSUMED means from memory or inference.

| Point | Basis |
|---|---|
| `[SCRIPT_...] SCRIPT = file.lua` in `extension/ext_config.ini` starts a track script | public bug report and forum post; not in the docs |
| Track scripts can manipulate the scene and load KN5s | Doc (changelog 0.1.76) |
| They can't write files or read outside their folder | Doc (Lua "Important notes") |
| They can't draw on the screen (server scripts can) | Doc (changelog 0.1.76). So an app shows and saves the results |
| They may only use the physics API if `surfaces.ini` allows it | Doc. We don't need it |
| `:loadKN5`, `:loadKN5Async`, `:loadKN5LOD`, `:loadKN5LODAsync` | SDK |
| `loadKN5LOD`'s leak and slowness were fixed in 0.2.2 | Doc |
| KN5s from one folder may share texture names since 0.2.4 | Doc |
| `ac.findNodes`, `:empty`, `ac.log`, `ac.debug`, `ac.getTrackDataFilename`, `ac.onSessionStart` | used |
| `trackRoot:yes`, `material:NAME`, `ac.findMeshes`, `ac.store`, `ac.load` | Doc |
| `:setVisible`, `:setMaterialTexture` | forum and changelog |
| `:dispose` on a scene node, `:findMeshes` on a node, `ac.getVRAMConsumption`, `os.preciseClock`, `car.velocity` | ASSUMED; the script works without them |
| `loadKN5` paths are relative to the script's folder | ASSUMED; two other spellings are tried |
| Works online, and servers don't check the tile files | ASSUMED; not needed for the test |

## Sharing textures

1. **`loadKN5LODAsync(tile, shared.kn5)`** (used): the call exists so that a small KN5 can take its
   textures from a main one. `shared.kn5` is loaded first and kept. ASSUMED that CSP then keeps one
   copy; the graphics memory line shows it.
2. **`loadKN5Async(tile)`, then `:setMaterialTexture` with the files in `tex/`**: the app's
   "Textures look wrong" button switches to it. Half the resolution, to keep the zip small.
3. If both fail: textures inside every tile. That costs about 6 MB per tile, against 0.4 MB now.

Ground tiles have their own photos, which nothing else uses. Three small grass, dirt and gravel
textures (33 KB) are repeated in each.

## CSP 0.3 has this built in

CSP 0.3.0 added "KN5 streaming (experimental)": it loads and unloads nearby meshes itself, and can
stream the visible copy of physics meshes too. It is **not** in 0.2.11. The public 0.3.0 is marked
"buggy" and 0.3.1 "untested", so don't switch only for this. If it settles, it needs no script and
no tile files, only this in the all-loaded version's `ext_config.ini` (untested):

```ini
[KN5_STREAMING_0]
FILES = <id>.kn5
MESHES = buildings?, trees_near?, furn?, signs?, places_?
```

## All of Oakville

Counted on 2026-12-28 from OpenStreetMap and the town's building layer: 153 km2, 1,100 km of public
roads (each carriageway counted), 674 km of service roads and parking aisles, 64,139 buildings,
2,114 tiles of 250 m within 150 m of a public road. The test has 17.9 km of roads (route and side
roads), 1,305 buildings and 0.92 km2 of near ground. Scaled at today's detail:

| Always loaded | In the test | Whole town |
|---|---|---|
| Roads, curbs, sidewalks, driveways, paint | 18.8 MB | 1,150 MB |
| Ground for the physics | 9.4 MB | 1,100 MB |
| Hidden walls along roads | 2.7 MB | 170 MB |
| Hidden walls around 214 (town: up to 51,000) buildings | 0.5 MB | 115 MB |
| Simple ground and its photo | 1.7 MB | 140 MB |
| Simple buildings | 0.9 MB | 45 MB |
| **Total** (with far trees and ground) | **39.8 MB** | **about 2.8 GB** |

| Streamed | In the test | Whole town |
|---|---|---|
| Buildings | 12.0 MB | 590 MB |
| Trees, furniture, signs, places | 3.8 MB | 440 MB |
| Photo ground | 13.9 MB | 1,620 MB |
| **Total on disk** | **29.7 MB** | **about 2.7 GB** |
| **Loaded at once** | **10 MB (at most 16)** | **about 35 MB** |

So about 5.5 GB on disk (2 GB zipped) at today's detail. Service roads and parking lots are not
in it.

**The limit is the physics, not the scenery.** Streaming takes the scenery from 2.7 GB down to
about 35 MB, with room for far more detail. But AC takes its physics from the track files when the session
loads, so (as far as we know) every drivable triangle must be there from the start:
697,000 in the test, about 43 million for the town. No figure for AC's real limit was found. Load
time and memory grow with that number, and 43 million is about 60 times this test. The loading
times from the test give the first real measurement. Hidden walls are a small part: 3.3 million
triangles along the roads and up to 2.1 million around buildings.

What would make the town fit, in order of gain:

1. Simpler physics copies of roads, curbs and ground, with the detailed look streamed. Curbs alone
   are 19 % of the physics triangles and the near ground 35 %.
2. No physics ground out of reach behind the walls. This alone removes only about a quarter of the
   ground triangles, as most are close to the road.
3. No walls around buildings the road walls already keep you away from.
4. Areas of town as separate tracks.

These are straight scalings of one 3 km suburban test, not a build of the town.

## Known gaps

- Nothing here has run in the game. All timing above is simulated.
- Far ground stand-ins lie 0.3 m low. Seen from close by (only if a tile is late) a pale strip
  shows between sidewalk and lawn.
- Tile versions leave the collision walls where they were, so nothing changes for driving.
- The packaged Windows app doesn't include `csp/track-tiles`; use the option from a checkout.
