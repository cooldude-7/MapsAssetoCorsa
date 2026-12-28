# Tile loading test: what to do in the game

Two versions of the same 3.1 km of road. **A** loads everything at the start, like every track
so far. **B** loads the houses, trees, signs and ground photo in 250 m squares while you drive.
If B drives as smoothly as A, a much bigger map becomes possible. About 15 minutes.

1. **Install.** Drag both zips into Content Manager and install everything it lists: two tracks
   and one small app, "ACMG Stream Test". (Or unpack both into the `assettocorsa` folder.)
2. **Drive A.** Practice, any car, `Stream test A (all loaded)`. Note roughly how many seconds it
   takes to load.
3. In the car, move the mouse to the right edge of the screen and open **ACMG Stream Test**.
4. Drive to the end at normal speed. The window says BASELINE. Leave to the menu.
5. **Drive B the same way:** `Stream test B (tiles)`. Note the loading time and open the app again.
6. **Slowly first:** about 50 km/h for a minute. Look ahead: do houses and trees appear in view?
   Are any houses white, black or see-through? If so, press **Textures look wrong** once.
7. **Then fast:** as fast as you dare to the end.
8. **Then turn around** and drive back fast. Do this twice, so tiles come and go many times.
9. **Restart the session** from the pause menu, wait 10 seconds and drive 500 m.
10. Read the first line of the window, then exit the game normally.

| First line | Meaning |
|---|---|
| **PASS** | No frame took longer than 33 ms while tiles were loading. It works. |
| **OK** | Worst frame 33 to 50 ms. Small hitches; can be tuned. |
| **FAIL** | A frame took over 50 ms, a tile came too late, or tiles did not load. It says which. |
| **UNCLEAR** | The game stutters just as much without tile loading. |
| **KEEP DRIVING** | Not enough tiles loaded and removed yet. |

**Send back:** `assettocorsa\apps\lua\acmg_stream_test\acmg_stream_log.txt` (the window shows the
full path), the two loading times, and what you saw. If that file is missing, send
`Documents\Assetto Corsa\logs\custom_shaders_patch.log` instead: our lines start with
`[acmg-stream]`.

If the window says "Waiting for the track script", wait 30 seconds: the app then runs the tiles
itself and says so.
