# Your own traffic cars as parked cars (test version)

Maps come with plain parked cars. If you have the traffic car mods in
`content/cars/nohesi_traffic_<model>` (for example `nohesi_traffic_audi_a6`), the game can show some of
them instead, near you. **Nobody has tried this in the game yet.** It is off unless you turn it on.

Nothing of those mods goes into the map: the map only gets a script that looks for the folders on your own
disk. Someone without the cars, or without Custom Shaders Patch (CSP), sees the plain cars.

## Try it

1. Build a map with **More options > Park my own traffic cars (test version)** on, or
   `driftmaps build ... --traffic-cars`. When the map is installed into Assetto Corsa, the small app that
   goes with it is too. With `--zip FILE` the zip holds both: unpack it into the Assetto Corsa folder (the
   one with `acs.exe`), so that `content` and `apps` merge with yours.
2. In Content Manager: Settings, Custom Shaders Patch, Extension activated. CSP 0.2.11 or newer.
3. Drive the map alone (Practice). Stop next to a driveway with a car and wait about 20 seconds.
4. Move the mouse to the right edge, open **Parked Cars (ACMG)**. It says how many of your cars stand.
5. Look at the closest one:
   - tyres in the ground or in the air: **Up 1 cm / Down 1 cm** under *All cars*, or under *Only ...* when
     just that model is wrong;
   - standing sideways or back to front: **Turn 90**.
6. Quit, and send `Documents/Assetto Corsa/logs/acmg-parked-cars.log`, whether it worked or not. It lists
   the file names in your traffic car folders, what loaded and how long that took, and which CSP functions
   are missing. It doesn't contain your Windows user name. A screenshot of a car helps too.

To go back: build the map again with the option off, or delete `extension/acmg_cars.lua` in its folder.

## What it does

- At most 10 cars are loaded, one at a time, only within about 50 m of you. They move along as you drive.
- A plain car is hidden only when a loaded one stands in its place. Two of the same model never stand
  side by side: there the plain car stays. SUVs also stand in for minivans and pickups.
- It shows a car's second biggest file (the first is the full car). `level` in the settings changes that.
- The loaded cars are only a picture. The invisible box you can hit stays the plain car's.
- If CSP doesn't let the map's script load cars, the app tries it itself after 20 seconds.

All settings are at the top of the map's `extension/acmg_cars.lua` (`SETTINGS`): height, direction, number,
distance, and height and direction per model. In the source they are in `csp/apps/acmg-cars/settings.lua`.

## For developers

`driftmaps.traffic_cars` joins `settings.lua`, `core.lua` (decisions, no CSP), `files.lua` (finding the
folders), the parked cars' places and `runtime.lua` into the map's script. `tests/test_traffic_cars.py` runs
it and the app against a stand-in for CSP. These calls are not in this project's notes about the SDK
(docs/research, docs/tile_streaming.md), so they are checked before use and still to be confirmed in the
game: `io.scanDir`, `:setPosition`, `:setOrientation`, `:setRotation` and `cameraPosition`. Also unknown:
whether a map script may read `content/cars`, which way these models face, and where their origin is.
