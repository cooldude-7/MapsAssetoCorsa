<!-- Release notes for each vX.Y.Z release: .github/workflows/windows-app.yml fills in
{{VERSION}}, {{SETUP}} and {{ZIP}}. Rewrite "What's new" for every version. Keep the guide part the same as docs/FOR_FRIENDS.md. -->
# Assetto Corsa Map Generator {{VERSION}}

**New here?** Download **{{SETUP}}** below and run it. Already have the app? Click
**Install** on the "Update available" button at the top of the app instead.

Files: **{{SETUP}}** (the installer), **{{ZIP}}** (portable copy, no install) and
**SHA256SUMS.txt** (their fingerprints).

## What's new in this version

**This is a test version.** All its automatic tests passed, but the check of every intersection on the test maps isn't
finished yet. Most intersections look right, some still have mistakes. 0.13.0 comes when that check is done, and you will have
to build your maps again for it.

**Known mistakes**

- On some main roads with a bike lane, a stretch of the road is drawn up to 2 m too wide.
- At some plaza entrances the front end of the median is missing, and the line between two lanes that go the same way is
  yellow instead of white.
- A curb can bulge a little at a driveway.

**Intersections and curbs are built from the real ones.** The app now measures them in Ontario's laser scan and the aerial
photo, instead of working them out from the map.

**Intersections**

- **Every intersection is inspected while your map is built.** The app compares each curb with the real one about every half
  metre, fixes what is off, and measures again. What it can't fix goes on the list of things to check, with its place.
- Corners, medians and islands have their real place, size and shape, also small islands between two lanes.
- **Crosswalks come from the photo:** where they are, their angle, and their colour (brick and rainbow too). The same goes for
  stop lines. No more crosswalks where there are none, as long as the photo shows the spot.
- **Stop-sign corners get their crosswalks too.** Most of them have two thin lines in front of the stop line, and the app left
  those out.
- Crosswalks that run at a slant from an island are there too, and stop lines follow the slant they really have.
- Stop lines and turn arrows stay on their own side of a raised median.
- Parking lots and plazas meet the street the way they really do.

**Streets**

- **Smooth curbs:** straight lines and clean curves, without the wobble and the little nicks.
- **One steady width** for a street, straight through its intersections. It only changes where both real edges do.
- Streets that have no curb in real life no longer get one. They end at their grass or gravel, with their painted edge line.
- Bike lanes paved in concrete beside the asphalt belong to the road now, instead of turning into sidewalk or grass.
- Small streets, turning circles and wide bends follow the scan as well.
- On an A-to-B map the street beyond the start and the finish goes on where the real one does, instead of off across the grass.
- No more thin blades of ground sticking up through the road beside driveways.
- Fixed: a long map could run out of memory and stop close to the end.

**Good to know**

- **Build your maps again** to get all this; maps you already have stay as they are.
- Where trees hide the ground from the photo and the scan, the app still has to guess.
- Outside the area of the laser scan only the photo is used, and curbs are less exact there.
- Lanes inside parking lots and drive-throughs are less exact than streets, and the building inside a drive-through loop can
  be missing.
- About one wall in four still has a clearly wrong colour. Some turn arrows are missing, and a few are painted where there are
  none.

---

Pick a real road on a map and the app turns it into a track you can drive in Assetto Corsa.

## What you need

- Windows 10 or 11.
- Assetto Corsa from Steam.
- Content Manager (recommended): the easiest way to find and drive the new tracks.
- Custom Shaders Patch: only for the "touge" race mode, the in-game GPS and the monitor. Normal tracks work without it.

## Download

1. Open https://github.com/cooldude-7/MapsAssetoCorsa/releases/latest
2. Under **Assets**, click **{{SETUP}}**.
   (`{{ZIP}}` is a portable copy that doesn't need installing. Most people want the Setup.)

## Two warnings you will probably see

The app is free and made by one person, and its .exe isn't "code-signed" (signing costs money
every year). Windows and browsers warn about any unsigned download that few people have
fetched yet. That is all these warnings mean.

- **Browser** ("isn't commonly downloaded", "uncommon", or "could be dangerous"):
  - Edge: hover over the download, click **...**, then **Keep**. If it asks again, click
    **Show more**, then **Keep anyway**.
  - Chrome: click **Keep** (or open the downloads list and click **Keep**).
- **Windows SmartScreen** ("Windows protected your PC") when you open the Setup:
  click **More info**, then **Run anyway**.

The Setup doesn't need administrator rights and doesn't ask for them.

## Checking the file (optional)

Each release lists the files' fingerprints in **SHA256SUMS.txt**. To check yours, open
PowerShell in your Downloads folder and run:

```powershell
Get-FileHash .\{{SETUP}} -Algorithm SHA256
```

(Use your file's real name.) The long code it prints must match the line for that file in
SHA256SUMS.txt (capital or small letters don't matter).

With the GitHub command line tool you can also check that GitHub itself built the file from
this project's code:

```powershell
gh attestation verify .\{{SETUP}} -R cooldude-7/MapsAssetoCorsa
```

## Privacy and safety, in plain words

- The app runs only on your PC. There is no account and no sign-in.
- It opens a page in your web browser, but that page comes from the app itself at
  `http://127.0.0.1`. Only your own computer can reach it, not other people on your network
  or the internet.
- To make a track it downloads public map data: roads from OpenStreetMap, ground heights
  (lidar) from Natural Resources Canada, building outlines from Microsoft and Ontario towns,
  street signs and poles from Mapillary, and the map pictures you see.
- Mapillary works out of the box with the app's built-in shared access. If you prefer, you
  can paste your own free Mapillary token in the settings; it stays on your PC. You can also
  switch Mapillary off.
- When it starts and while it is open, it asks GitHub whether there's a newer version (you can switch that off in the
  settings). Nothing about you or your PC is sent.
- It only writes tracks into Assetto Corsa's `content\tracks` folder, and only its own tracks.
  Its settings and downloads live in `%LOCALAPPDATA%\AssettoCorsaMapGenerator`.
- To uninstall: Windows **Settings > Apps > Installed apps > Assetto Corsa Map Generator >
  Uninstall**. It asks whether to delete your settings and downloads too. Tracks you already
  installed in Assetto Corsa stay.

## First steps

1. Open **Assetto Corsa Map Generator** from the Start menu. A black window opens (keep it
   open while you use the app) and the map page opens in your browser.
2. Check the top right says **Assetto Corsa found**. If not, click it and paste your
   `assettocorsa` folder (in Steam: right-click Assetto Corsa > Manage > Browse local files).
3. Optional, Ontario only: click **Download Ontario roads** in the same panel (about 1 GB, once)
   so roads load instantly. Or skip it and just pick a road.
4. Pick your road on the map: click the road to start on, then choose each turn.
5. Give the track a name and click **Create map**. Wait for it to finish.
6. Open Content Manager, find the track under its name, and drive.

## Updates

After the first install you never have to download it again: when a new version is out, a
button at the top says **Update available: vX.Y.Z — Install**. Click it and the app updates
and reopens by itself, keeping your settings, tracks and downloads.
