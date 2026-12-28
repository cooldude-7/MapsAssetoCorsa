"""TEST VERSION, off by default, untested in the game: the player's own installed traffic cars in
the places of the plain parked cars (`geometry.parked_cars`).

Some players have traffic car mods in `content/cars/nohesi_traffic_<model>`. Those are other
people's work: nothing of them is read, copied or packed here. With `BuildOptions.traffic_cars`
the track only gets a script, `extension/acmg_cars.lua`, with the places of its parked cars. In the
game the script looks for those folders on the player's own disk, loads a few cars near the
player and hides the plain car where one stands. Without the folders, or without a CSP function
it needs, the plain cars stay.

The script is `csp/apps/acmg-cars`' settings, core, files and runtime in one file. The app of the
same folder writes the log, adjusts height and direction, and runs the script itself where CSP
doesn't let a track script do it. docs/TRAFFIC_CARS.md is the player's guide.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

from driftmaps.csp_apps import apps_source_dir
from driftmaps.csp_modes import _copy_mode

__all__ = ["APP_ID", "SCRIPT_FILE", "app_dir", "install_app", "pack", "script_text",
           "write_script"]  # fmt: skip

VERSION = "0.1"
APP_ID = "acmg-cars"
SCRIPT_FILE = "acmg_cars.lua"
SECTION = "[SCRIPT_1]"  # 0 is tile streaming's (driftmaps.stream_tiles)
_MODULES = (("SETTINGS", "settings.lua"), ("core", "core.lua"), ("findCars", "files.lua"))


def _source() -> Path:
    return apps_source_dir() / APP_ID


def script_text(track_id: str, spots: Sequence) -> str:
    """The whole track script. `spots`: `geometry.detail.cars.Spot`s; only those with a mesh of
    their own (`ParkedCars.single`) can be replaced."""
    from driftmaps.geometry.detail.cars import FAR_PREFIX

    rows = [
        f"{{ x = {s.x:.3f}, y = {s.y:.3f}, z = {s.z:.3f}, heading = {s.heading_deg:.2f}, "
        f"pitch = {s.pitch_deg:.2f}, roll = {s.roll_deg:.2f}, kind = '{s.kind}', "
        f"mesh = '{s.mesh}' }}"
        for s in spots
        if s.mesh and not s.mesh.startswith(FAR_PREFIX)
    ]
    folder = _source()
    parts = ["-- Made by Assetto Corsa Map Generator (driftmaps.traffic_cars). TEST VERSION.\n"]
    for name, file in _MODULES:
        text = (folder / file).read_text(encoding="utf-8")
        parts.append(f"local {name} = (function ()\n{text}end)()\n\n")
    parts.append(
        f"local PARKED = {{ version = '{VERSION}', track = '{track_id}', spots = {{\n  "
        + ",\n  ".join(rows) + "\n} }\n\n"
    )  # fmt: skip
    parts.append((folder / "runtime.lua").read_text(encoding="utf-8"))
    return "".join(parts)


def write_script(track_dir: Path, spots: Sequence) -> Path:
    """Write `extension/acmg_cars.lua` and its line in `ext_config.ini`."""
    ext = Path(track_dir) / "extension"
    ext.mkdir(parents=True, exist_ok=True)
    path = ext / SCRIPT_FILE
    path.write_text(script_text(Path(track_dir).name, spots), encoding="utf-8", newline="\n")
    ini = ext / "ext_config.ini"
    old = ini.read_text(encoding="utf-8") if ini.is_file() else ""
    if old and not old.endswith("\n"):
        old += "\n"
    ini.write_text(f"{old}{SECTION}\nSCRIPT = {SCRIPT_FILE}\n", encoding="utf-8", newline="\n")
    return path


def app_dir(ac_root: Path) -> Path:
    """`<ac_root>/apps/lua/acmg-cars`, where CSP looks for the app."""
    return Path(ac_root) / "apps" / "lua" / APP_ID


def install_app(ac_root: Path, *, force: bool = False) -> Path:
    """Copy the app into `<ac_root>/apps/lua/`; `csp_modes.ModeInstallError` when a folder this
    tool did not make is in the way (unless `force`)."""
    dest = app_dir(ac_root)
    dest.parent.mkdir(parents=True, exist_ok=True)
    return _copy_mode(_source(), dest, force=force)


def pack(track_dir: Path, zip_path: Path) -> Path:
    """Zip the track and the app as they lie in the Assetto Corsa folder (`content/tracks/<id>`,
    `apps/lua/acmg-cars`), for Content Manager or for unpacking there."""
    from driftmaps.ac.scene import zip_tracks

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(track_dir, root / "content" / "tracks" / Path(track_dir).name)
        shutil.copytree(_source(), root / "apps" / "lua" / APP_ID)
        return zip_tracks([root / "content", root / "apps"], zip_path)
