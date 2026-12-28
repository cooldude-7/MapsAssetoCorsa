# CSP graphics for generated tracks

What `driftmaps.graphics` writes, and where each name comes from. Nothing here has been run in the
game (Windows only). The option is off by default: `--graphics off|normal|high`, or **Extra
graphics** in the app.

Sources, read 2026-12-28:

- CSP documentation, `https://cup.acstuff.club/docs/csp/<page>` (same text as the official wiki).
- `ac_format.md` §5 for Kunos shader properties.

`driftmaps.graphics.ini.SCHEMA` holds every allowed section and key with its page. A build checks
its own config against that list and against the names in its KN5. If the check fails, the track is
built without graphics and the build says so.

## How it is put together

- `extension/ext_config.ini` and generated DDS textures next to it.
- Extra visual meshes `gfx_*` in the KN5, with materials `dm_gfx_*`: signal lenses 4 cm in front of
  the drawn ones, lamp glasses, and lit windows 2.5 cm in front of the wall. Nothing existing is
  changed. Without the `extension` folder the windows are invisible (same picture as the wall) and
  the signal lenses are unlit.
- No Lua script.
- Ground colours stay as built. The normal maps are made from the painted textures themselves
  (`maps._GROUND`): one each for new, worn and old asphalt (16 m), shoulder, gravel, curb,
  sidewalk and plain concrete. Sealed cracks have no bumps.
- Detailed models: their windows light up like painted ones (`dm_gfx_dwin_*`, one set per level
  of detail, `gfx_parts_night.dds`), their lamps are light sources, and their walls have a
  normal map. Their storefronts and doors stay dark.
- Free roam: a lamp is a main-road lamp by its road's class, as there is no driven route.

## Sections used

| Section | Page | Used for |
|---|---|---|
| `GRASS_FX`, `GRASS_FX_CONFIGURATION_A/B`, `GRASS_FX_ADJUSTMENT_...` | tracks/grass-fx | Lawn by default; A roadside; B field |
| `EXTRA_FX` `FORCE_GRASSFX_GBUFFER_PASS` (high) | general/extra-fx-flags | Tall grass glitches |
| `LIGHT_SERIES_...` with `POSITION_n` | tracks/lights | Street lights, 24 per section |
| `CONDITION_...` | tracks/conditions | Dusk, window hours, signal clock and lenses |
| `MATERIAL_ADJUSTMENT_...` | tracks/examples, cars/multichannel-emissives | Switching `ksEmissive` |
| `SHADER_REPLACEMENT_...` | general/shader-replacements | Normal maps, reflections, `extBounceBack` |
| `SHADER_REPLACEMENT_...` `MATERIAL_FLAG_0 = 1` | tracks/miscellaneous-options | Hides tree cards seen edge-on |
| `EXTRA_FX_EMISSIVE_...` (high) | general/extra-fx-emissive | Shop fronts light the walk |
| `Material_DistantEmissive` (high) | tracks/distant-emissives | Lamps seen from far away |
| `Material_Water` | tracks/water-shader | Ponds |
| `LIGHT_POLLUTION` | tracks/miscellaneous-options | Faint sky glow, 20 lights or more |
| `RAIN_FX`, `TRACK_OCCLUDER_BOX_...` | tracks/rainfx | Puddles, wet surfaces, dry road under bridges |

Facts from those pages that shaped the config:

- Lights with a range over 15 m cast shadows unless told not to, and shadow slots are few. Every
  street light sets `SHADOWS = 0`.
- `SUN` is 0 with the sun overhead and 90 at the horizon.
- `TIME_SMOOTH` counts seconds of the day with fractions. A condition may use an expression over
  earlier conditions. That is enough for a signal cycle.
- Puddles are for roads only. Grass must be in the `ROUGH` list.
- `extBounceBack` works in only some shaders; the check refuses it elsewhere.

## Assumed, to settle in the game

| What | Value | If wrong |
|---|---|---|
| Green channel of normal maps | grows towards the image's bottom | Bumps look like dents: flip `maps.GREEN_DOWN` |
| Street light strength | 26 main road, 20 side streets, range 24 / 20 m | Too bright or dark |
| Glow of windows, lamps, signals | 4 to 7, 25, 30 | Same |
| Grass size | lawn 0.7, roadside 2.2, field 2.8 (high 3.2) | Too tall or short |
| Grass colour test | main threshold 0.25 / 0.2; CSP's formula is not documented | Bare lawns, or grass on patios |
| Puddles work with `ksPerPixelNM` | yes | No puddles on the road: drop the road's shader change |
| `LIGHT_POLLUTION` position | relative to the track origin | Glow in the wrong place |
| Specular and fresnel numbers | see `csp._surface` | Plastic look |
| Signal times | amber 4 s, all red 2 s, cycle 60 / 90 / 120 s | - |

Rain: secondary sources say rain effects come only with preview builds of CSP. Not confirmed for
0.2.11 (build 3465).

Left out: autumn and winter tints (evergreens share the tree material, so they would turn yellow),
changing pedestrian signals (a steady hand glows), grass maps drawn over the ground (the image's
orientation is not documented).

## Signals

Each street of a junction is a phase: left arrows if it has them, then through lanes; amber; all
red. Heads are found in the KN5 by their lens pictures and grouped into streets by facing (within
35°). Every other junction runs half a cycle later. Junctions with more than four streets keep
the drawn lights. `tests/test_graphics.py` reads the written config back and steps through a whole
cycle for every layout: never more than one movement off red.

## Previews

`tools/graphics_preview.py TRACK_DIR --out DIR` draws grass cover, light reach, normal maps under
a moving light, and signal timing from a built track. They are not game screenshots.
