<!-- Release notes for each vX.Y.Z release: .github/workflows/windows-app.yml fills in
{{VERSION}}, {{SETUP}} and {{ZIP}}. Rewrite "What's new" for every version. Keep the guide part the same as docs/FOR_FRIENDS.md. -->
# Assetto Corsa Map Generator {{VERSION}}

**New here?** Download **{{SETUP}}** below and run it. Already have the app? Click
**Install** on the "Update available" button at the top of the app instead.

Files: **{{SETUP}}** (the installer), **{{ZIP}}** (portable copy, no install) and
**SHA256SUMS.txt** (their fingerprints).

## What's new in this version

**Real water**

- **The lake, rivers, creeks and ponds are water**, with rock, sand, walls or grass along the shore. Bridges over water are open
  underneath.
- **Harbours** have docks, boats in the water and on shore, breakwaters and lighthouses. Where each boat is moored is partly a guess.

**Downtown and plazas**

- **Main streets are paved from the curb to the shop doors.** There used to be a grass strip. Street trees stand in openings.
- **Plazas have real entrances** you can drive into, with paved lanes, planted islands, painted arrows, drive-throughs,
  accessible stalls and a sign with the shops' names. Gas stations have a price sign (the prices are made up).
- **Shops look like different shops:** each has its own front, with awnings, windows and brick or stone. The style is made
  up; the name comes from map data.
- **Buildings that vanished** because their outline touched the road are back.

**Everywhere**

- **Parks:** footpaths, squares, flower beds, swimming pools, and golf courses with greens, fairways and sand.
- **Railways** with level crossings, plus water towers, hydro towers, cemeteries, benches and bins, where the map has them.
- **House and roof colours** come from photos where there are any. Some are still wrong.
- **No more wobbly roads:** a street keeps an even width. It used to pinch where a tree or shadow hid the curb in the
  photo, and on some bridges.
- **Roads:** more turn lanes and turn arrows are found, stray yellow lines are gone, roads lie closer to where the aerial
  photo shows them, and traffic lights hang closer to their own lanes.
- **Yards:** houses under trees get their driveway, and fences the app only guessed no longer stand alone.
- **Free roam works in more places.** An area whose main roads don't meet inside it, or with no street long enough for the
  start line, is made bigger instead of refused or left almost empty. The app tells you when it does that.
- **One failed extra no longer costs you the map.** If, say, the harbour can't be made, the map is finished without it and
  the app tells you.

**Good to know**

- **Build your maps again** to get all this; maps you already have stay as they are.
- Maps are bigger files than before, up to half as big again downtown.
- Railway tracks still disappear under the sidewalk at some crossings.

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
