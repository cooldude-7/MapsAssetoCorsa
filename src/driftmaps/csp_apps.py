"""Install our CSP Lua apps, the in-game GPS and the monitor, into Assetto Corsa.

A CSP Lua app is a folder `<AC>/apps/lua/<id>/` with `manifest.ini` and `<id>.lua`. Ours is
`acmg-gps` in the repo's `csp/apps/` (a frozen app looks in `<bundle>/csp/apps`, or in the folder
named by `DRIFTMAPS_CSP_APPS`). It reads the `data/acmg_nav.json` of the current track, written by
`driftmaps.nav_export`; docs/GPS.md is the player's guide. `acmg-monitor` measures how smoothly a
track runs (`driftmaps.app.monitor`; docs/MONITOR.md).

It works like the Touge Battle mode (`driftmaps.csp_modes`): `install_gps(ac_root)` copies the
app over, replacing only a folder this tool installed before (its manifest names us as AUTHOR)
unless `force`. `write_gps_zip` packs the same files for installing by hand.

The GPS can also move the car. CSP lets an app do that only on tracks that say so in
`data/surfaces.ini`, in a way that crashes the game when CSP is missing. So the tracks we build
and share never say it: `sync_teleport` adds it to the installed ones while CSP and the GPS are
there, and takes it out again otherwise.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

from driftmaps.ac.scene import is_driftmaps_track
from driftmaps.csp_modes import ModeInstallError, _copy_mode, has_csp, is_ours

__all__ = [
    "ENV_APPS_DIR",
    "GPS_APP_ID",
    "ModeInstallError",
    "apps_source_dir",
    "gps_dir",
    "MONITOR_APP_ID",
    "app_dir",
    "install_app",
    "install_gps",
    "sync_teleport",
    "uninstall_gps",
    "write_gps_zip",
]

GPS_APP_ID = "acmg-gps"
MONITOR_APP_ID = "acmg-monitor"
ENV_APPS_DIR = "DRIFTMAPS_CSP_APPS"

log = logging.getLogger(__name__)

# CSP wiki, "Tracks - Enabling extended physics" and "General extended physics options".
_PITCH = re.compile(rb"(\[SURFACE_0\][^\[]*?^WAV_PITCH=)(extended-)?", re.MULTILINE)
_ALLOW = b"\n[_SCRIPTING_PHYSICS]\nALLOW_APPS=1\n"


def apps_source_dir(env: dict[str, str] | None = None) -> Path:
    """The folder holding our CSP Lua app folders (`csp/apps`)."""
    env = os.environ if env is None else env
    candidates: list[Path] = []
    if env.get(ENV_APPS_DIR, "").strip():
        candidates.append(Path(env[ENV_APPS_DIR]).expanduser())
    bundle = getattr(sys, "_MEIPASS", None)  # PyInstaller
    if bundle:
        candidates.append(Path(bundle) / "csp" / "apps")
    candidates.append(Path(__file__).resolve().parents[2] / "csp" / "apps")
    for folder in candidates:
        if (folder / GPS_APP_ID / "manifest.ini").is_file():
            return folder
    raise ModeInstallError(
        "the GPS app files were not found (looked in "
        + ", ".join(str(c) for c in candidates)
        + f"); set {ENV_APPS_DIR} to the csp/apps folder"
    )


def _source(source_dir: Path | None, app_id: str = GPS_APP_ID) -> Path:
    source = (source_dir or apps_source_dir()) / app_id
    if not (source / f"{app_id}.lua").is_file():
        raise ModeInstallError(f"{source} has no {app_id}.lua")
    return source


def app_dir(ac_root: Path, app_id: str) -> Path:
    """`<ac_root>/apps/lua/<app_id>`, where CSP looks for it."""
    return Path(ac_root) / "apps" / "lua" / app_id


def gps_dir(ac_root: Path) -> Path:
    return app_dir(ac_root, GPS_APP_ID)


def install_gps(ac_root: Path, *, force: bool = False, source_dir: Path | None = None) -> Path:
    folder = install_app(ac_root, GPS_APP_ID, force=force, source_dir=source_dir)
    sync_teleport(ac_root)
    return folder


def sync_teleport(ac_root: Path) -> int:
    """Let the GPS move the car on our installed tracks, or not any more: see the module's notes.
    Returns how many tracks changed. A file that can't be written is only logged."""
    ac_root = Path(ac_root)
    gps = gps_dir(ac_root)  # (one from before the teleport leaves the tracks alone)
    allow = (has_csp(ac_root) and (ac_root / "dwrite.dll").is_file() and is_ours(gps)
             and (gps / "src" / "jump.lua").is_file())  # fmt: skip
    changed = 0
    for ini in sorted((ac_root / "content" / "tracks").glob("*/data/surfaces.ini")):
        try:
            old = ini.read_bytes()
            new = _teleport_ini(old, allow)
            if new != old and is_driftmaps_track(ini.parents[1]):
                tmp = ini.with_name("surfaces.ini.new")
                tmp.write_bytes(new)
                os.replace(tmp, ini)
                changed += 1
        except OSError as exc:
            log.warning("could not switch teleport to %s in %s: %s", allow, ini, exc)
    return changed


def _teleport_ini(text: bytes, allow: bool) -> bytes:
    if not allow:
        return _PITCH.sub(rb"\1", text.replace(_ALLOW, b""), count=1)
    if b"[_SCRIPTING_PHYSICS]" in text or not _PITCH.search(text):
        return text
    return _PITCH.sub(rb"\1extended-", text, count=1).rstrip(b"\n") + b"\n" + _ALLOW


def install_app(
    ac_root: Path, app_id: str, *, force: bool = False, source_dir: Path | None = None
) -> Path:
    """Copy one of our apps into `<ac_root>/apps/lua/` and return its folder.

    Raises `ModeInstallError` if CSP isn't installed or the folder exists and this tool didn't
    install it (both unless `force`)."""
    ac_root = Path(ac_root)
    if not has_csp(ac_root) and not force:
        raise ModeInstallError(
            f"Custom Shaders Patch is not installed in {ac_root} (no extension folder); "
            "install CSP 0.2.11 or newer first (Content Manager: Settings > Custom Shaders Patch)"
        )
    source = _source(source_dir, app_id)
    dest = app_dir(ac_root, app_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    return _copy_mode(source, dest, force=force)


def uninstall_gps(ac_root: Path) -> Path | None:
    """Remove the GPS app if this tool installed it; returns the removed folder."""
    folder = gps_dir(ac_root)
    if folder.is_dir() and is_ours(folder):
        shutil.rmtree(folder)
        sync_teleport(ac_root)
        return folder
    return None


def write_gps_zip(path: Path, *, source_dir: Path | None = None) -> Path:
    """The app as a zip to unpack in the Assetto Corsa folder (`apps/lua/acmg-gps/...`; Content
    Manager also installs it by drag and drop). The same files always give the same zip."""
    source = _source(source_dir)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p for p in source.rglob("*") if p.is_file()):
            rel = f.relative_to(source)
            if any(part.startswith((".", "__pycache__")) for part in rel.parts):
                continue
            info = zipfile.ZipInfo(f"apps/lua/{GPS_APP_ID}/{rel.as_posix()}", (2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            z.writestr(info, f.read_bytes())
    return path
