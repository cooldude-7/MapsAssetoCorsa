"""Install our CSP Lua apps, the in-game GPS and the monitor, into Assetto Corsa.

A CSP Lua app is a folder `<AC>/apps/lua/<id>/` with `manifest.ini` and `<id>.lua`. Ours is
`acmg-gps` in the repo's `csp/apps/` (a frozen app looks in `<bundle>/csp/apps`, or in the folder
named by `DRIFTMAPS_CSP_APPS`). It reads the `data/acmg_nav.json` of the current track, written by
`driftmaps.nav_export`; docs/GPS.md is the player's guide. `acmg-monitor` measures how smoothly a
track runs (`driftmaps.app.monitor`; docs/MONITOR.md).

It works like the Touge Battle mode (`driftmaps.csp_modes`): `install_gps(ac_root)` copies the
app over, replacing only a folder this tool installed before (its manifest names us as AUTHOR)
unless `force`. `write_gps_zip` packs the same files for installing by hand.
"""

from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import Path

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
    "uninstall_gps",
    "write_gps_zip",
]

GPS_APP_ID = "acmg-gps"
MONITOR_APP_ID = "acmg-monitor"
ENV_APPS_DIR = "DRIFTMAPS_CSP_APPS"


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
    return install_app(ac_root, GPS_APP_ID, force=force, source_dir=source_dir)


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
