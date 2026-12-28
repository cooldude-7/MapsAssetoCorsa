# Trying the extra graphics

You have two copies of the same 1.3 km road in Oakville. One is plain, the other has the extra
graphics. Nothing here has been seen in the game yet, so your notes decide what stays.

## Install

1. Drag both zip files onto Content Manager and install them.
2. The tracks are called **Graphics Test OFF** and **Graphics Test ON**.
3. Use the same car, time and weather on both. Drive OFF first, then ON.

## Set the time and weather

In Content Manager, open **Drive**, pick the car and track, and find the time and weather next to
them. The exact names can differ a little between versions.

- **Time:** drag the time slider. Before about 8:00 and after 18:00 needs **Weather FX** turned on
  in Settings > Custom Shaders Patch.
- **Weather:** pick it from the weather list. Start with clear.
- **Time multiplier:** leave it at 1x. The traffic signals run on the game clock: at 0x they
  freeze, at 10x they race.

## 1. By day: 14:00, clear

| Look at | Good | Bad |
|---|---|---|
| Lawns, boulevards, and the open field on your right after the road turns right | Short grass in town, taller in the open field, same colour as the ground | Grass through roads, walks or parking lots; bare lawns; wrong colour |
| The road ahead, low sun | Fine grain, no shine | Looks like plastic, or bumps look like dents |
| Brick, siding, windows | Slight relief; glass mirrors the sky | Flickering windows, mirror walls |
| Traffic signals | Green, amber, red; the side street is red when yours is green | All dark, all lit, or stuck |
| Trees | As before | Trees missing |

## 2. At night: 22:00, then 23:45

- Street lights light the road. Going north there is a row of them. The south part has few, because
  the map data has few there.
- About two in three homes have some lit windows at 22:00. Most are dark by 23:45.
- Shop windows are bright until 22:00, then dim.
- Signs shine back at your headlights.
- Say if anything is far too bright or too dark. All brightness values are first guesses.

## 3. In rain

Pick a rain weather, if your list has one. Your patch version may not have rain effects: as far as
I can tell, they come with the paid preview versions. If there are no puddles on **any** track, it
is the patch and not this map.

- Puddles and reflections belong on the asphalt only.
- Grass and gravel should get darker, not shiny.

## 4. Frame rate

Note the frame rate at the start line on both tracks, at 14:00 and at 22:00.

## If something looks wrong

Send:

- a screenshot, with the time and weather you used;
- `Documents\Assetto Corsa\logs\custom_shaders_patch.log`;
- `Documents\Assetto Corsa\logs\log.txt` if the game closed by itself.

Copy the logs before you start the game again. It overwrites them.

**To turn the extras off:** open the track's folder in `content\tracks` and rename `extension` to
`extension_off`. The track then looks as before, except that its traffic signals and lamps are
unlit.
