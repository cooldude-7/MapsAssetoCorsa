# GPS in the game

Type a street, a corner or a place, pick it from the list, and follow the line on the road. Or teleport
there.

**Not tested in the game yet.** It was tested outside the game, with a stand-in for Custom Shaders
Patch (CSP). The function names come from CSP 0.2.11 itself, but how it looks and runs in the game
is still to be seen.

## You need

- Custom Shaders Patch 0.2.11 or newer.
- A map built with a version of Assetto Corsa Map Generator that has the GPS. Older maps have no
  road list for it: build them again.

## Install

Any one of these:

- In the map generator: click the Assetto Corsa button at the top right, then **Install GPS**.
- By hand: unpack `acmg-gps.zip` into your Assetto Corsa folder, so you get
  `assettocorsa\apps\lua\acmg-gps`.
- From the command line: `drift-maps install-gps` (`--uninstall` removes it).

It only adds that one folder. To remove it, delete the folder.

## Use

1. Start a drive on your map. Move the mouse to the right edge of the screen and open **GPS (ACMG)**.
2. Click **Where to?** and type. `third & dundas` finds a corner, `rd` works for `Road`, and small
   typing mistakes are fine. Click a result, or press Enter for the first one. Recent places show up
   when the box is empty.
3. Follow the line. White arrows show a turn coming up. The colours are for your speed, like in Forza:
   **green-blue** is fine, **yellow** means ease off, **red** means brake. If you brake too early or too
   late with it, change **Grip of your car** in the gear menu. Without **Colours show when to brake** the
   line only turns orange before a turn.
4. Or click **Teleport** beside a result: the car is put in the right lane there, a little before a
   corner.
5. The red X ends the route. If you miss a turn it finds a new way by itself.

It follows one-way roads. A map cuts through roads at its edges, so sometimes there is no legal way.
Then it goes the wrong way along a one-way road and says so. If a place isn't joined to the other
roads, the line ends at the nearest road that is.

Drag the window by its title bar and pull its corner to resize it. The line stays when you close the
window. The gear in the title bar has the line's length, brightness and position, miles, north up,
and driving on the left.

### Teleport and your maps

Custom Shaders Patch lets an app move the car only on maps that allow it. **Install GPS** switches that
on in every map of ours that is installed, and new maps get it when they are installed. No need to build
them again. A map that allows it would crash a game without Custom Shaders Patch, so the maps you share
don't have it. The map app also switches it off again if the patch or the GPS is gone. If you remove the
patch, start the map app once before you play.

It is meant for driving offline.

## If something fails

Send this file:

    Documents\Assetto Corsa\logs\acmg-gps.log

and say what you saw. If it isn't there, send `custom_shaders_patch.log` from the same folder.

Good things to check the first time:

- Does the window open, and can you type in the search box?
- Is the line on the road, not under it or floating? Is it too bright or too dim, by day and by night?
- Does teleport put you on the road, the right way round?
- Does red come at about the right moment before a corner?
- Does the frame rate drop when a route starts? Compare with the line switched off (gear).
