# Monitor and detail

Two parts that work together:

1. **Monitor (ACMG)**, a small app inside the game. It counts how long every frame takes while you drive.
2. **How it runs on this PC**, in Assetto Corsa Map Generator under "Create your map". It shows what your graphics card has left and suggests a detail level.

## Use it

1. In Assetto Corsa Map Generator, open **How it runs on this PC** and click **Install monitor**. It needs Custom Shaders Patch.
2. Keep Assetto Corsa Map Generator open. It reads the graphics card while you drive (NVIDIA cards only).
3. Drive one of your maps for at least two minutes. Monitor (ACMG) measures by itself; open it from the right edge of the screen to see the numbers.
4. Go back to the app. With Detail on **Automatic**, the next map uses the suggested level. A map you already have must be built again.

**Copy report** copies the numbers as text, to send to someone. The app itself sends nothing.

## The levels

| | Normal | High | Max |
|---|---|---|---|
| Houses | the nearest ones | up to 400 m away | up to 500 m away |
| Walls and roofs | normal | twice as sharp | twice as sharp |
| Ground photo | normal | sharper | sharper |

Before the first drive, Automatic goes by the PC: High with at least 6 GB of graphics memory and 16 GB of memory, else Normal. Max is only suggested after a measured drive.

## What the numbers mean

- **Usual**: half of the time the game ran faster than this.
- **Slowest moments**: 1 frame in 100 was slower than this. This is what you feel as stutter.
- **Graphics memory** and **Graphics card**: everything on the PC counts, not only the game.
- A frame limit or V-sync holds the FPS down. The app sees that from how busy the card is.

## Not tried in the game yet

- That the monitor starts with the game without being opened (`LAZY = NONE`). If "Not measured yet" stays, open Monitor (ACMG) once and drive again.
- Graphics memory as the game reports it. With an NVIDIA card the app does not need it.
- The limits behind the suggestions (60 FPS in the slowest moments, 2 GB of memory left). They will be set from real drives.
- AMD and Intel cards: their name and memory are read, but not how busy they are.
