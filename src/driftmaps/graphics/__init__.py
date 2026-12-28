"""Custom Shaders Patch (CSP) graphics for generated tracks: 3D grass, night lights, changing
traffic signals, wet roads and surface detail.

Everything lives in the track's `extension/` folder (`ext_config.ini` and textures) plus a few
extra visual meshes in the KN5. CSP is the only reader of that folder: without CSP, or with the
folder deleted, the track drives and looks as before. Nothing here can be tested outside the
game, so it is off by default (`GraphicsOptions.level`).

- `ini`: writing, parsing (as CSP does) and checking a config against the documented keys.
- `extract`: lamp and signal lenses and lit windows found in the finished KN5.
- `cycle`: the traffic signal timing.
- `maps`: normal, reflection and night textures, all generated.
- `csp`: puts it together (`apply_graphics`), and checks every name against the KN5.

docs/research/graphics.md lists every key with its source, and what is only assumed.
"""

from driftmaps.graphics.options import LEVELS, GraphicsOptions

__all__ = ["LEVELS", "GraphicsOptions"]
