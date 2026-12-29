"""Installing the in-game GPS (`driftmaps.csp_apps`): only its own folder, never over someone
else's, the hand-install zip and the command line."""

from __future__ import annotations

import re
import zipfile

import pytest
from typer.testing import CliRunner

from driftmaps import csp_apps
from driftmaps.cli import app


@pytest.fixture
def ac(tmp_path):
    root = tmp_path / "assettocorsa"
    (root / "extension").mkdir(parents=True)
    return root


def test_install_replace_and_uninstall(ac):
    folder = csp_apps.install_gps(ac)
    assert folder == ac / "apps" / "lua" / "acmg-gps"
    source = csp_apps.apps_source_dir() / "acmg-gps"
    files = {p.relative_to(source) for p in source.rglob("*") if p.is_file()}
    assert {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()} == files
    (folder / "old.lua").write_text("left over", encoding="utf-8")
    csp_apps.install_gps(ac)  # an update replaces our own copy
    assert not (folder / "old.lua").exists()
    assert csp_apps.uninstall_gps(ac) == folder and not folder.exists()
    assert csp_apps.uninstall_gps(ac) is None


def test_needs_csp_and_keeps_other_peoples_folder(ac, tmp_path):
    with pytest.raises(csp_apps.ModeInstallError, match="Custom Shaders Patch"):
        csp_apps.install_gps(tmp_path)
    theirs = csp_apps.gps_dir(ac)
    theirs.mkdir(parents=True)
    (theirs / "manifest.ini").write_text("[ABOUT]\nAUTHOR = Someone\n", encoding="utf-8")
    with pytest.raises(csp_apps.ModeInstallError, match="was not installed by"):
        csp_apps.install_gps(ac)
    assert csp_apps.uninstall_gps(ac) is None and theirs.is_dir()
    csp_apps.install_gps(ac, force=True)
    assert (theirs / "acmg-gps.lua").is_file()


def test_zip_and_command_line(ac, tmp_path):
    run = CliRunner().invoke
    out = tmp_path / "acmg-gps.zip"
    assert run(app, ["install-gps", "--zip", str(out)]).exit_code == 0
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        assert all(n.startswith("apps/lua/acmg-gps/") for n in z.namelist())
        assert "apps/lua/acmg-gps/src/route.lua" in z.namelist()
    first = out.read_bytes()
    assert csp_apps.write_gps_zip(out).read_bytes() == first
    done = run(app, ["install-gps", "--ac-root", str(ac)])
    assert done.exit_code == 0 and "docs/GPS.md" in done.output
    assert run(app, ["install-gps", "--ac-root", str(tmp_path)]).exit_code == 1
    assert "removed" in run(app, ["install-gps", "--ac-root", str(ac), "--uninstall"]).output


def test_manifest_and_script_agree():
    folder = csp_apps.apps_source_dir() / "acmg-gps"
    manifest = (folder / "manifest.ini").read_text(encoding="utf-8")
    script = (folder / "acmg-gps.lua").read_text(encoding="utf-8")
    for key in ("FUNCTION_MAIN", "FUNCTION_SETTINGS", "TRANSPARENT"):
        name = re.search(rf"^{key} = (\w+)$", manifest, re.MULTILINE).group(1)
        assert f"function script.{name}(" in script
    version = re.search(r"^VERSION = (\S+)$", manifest, re.MULTILINE).group(1)
    assert f"local VERSION = '{version}'" in script and f"v{version}:" in script
    assert (folder / re.search(r"^ICON = (\S+)$", manifest, re.MULTILINE).group(1)).is_file()


def test_teleport_only_where_the_patch_is(ac):
    """Without Custom Shaders Patch a track that allows it crashes the game."""
    from driftmaps.ac.scene import MARKER_FILE
    from driftmaps.ac.track_files import write_surfaces_ini

    ours, theirs = (ac / "content" / "tracks" / n for n in ("dm_town", "someone"))
    for folder in (ours, theirs):
        write_surfaces_ini(folder / "data" / "surfaces.ini")
    (ours / MARKER_FILE).write_text("made by us", encoding="utf-8")
    ini = ours / "data" / "surfaces.ini"
    plain = ini.read_bytes()
    csp_apps.install_gps(ac)  # an extension folder, but the patch itself is switched off
    assert ini.read_bytes() == plain
    (ac / "dwrite.dll").write_bytes(b"csp")
    (csp_apps.gps_dir(ac) / "src" / "jump.lua").unlink()  # a GPS from before the teleport
    assert csp_apps.sync_teleport(ac) == 0 and ini.read_bytes() == plain
    csp_apps.install_gps(ac)
    text = ini.read_text(encoding="utf-8")
    assert text.count("WAV_PITCH=extended-0\n") == 1
    assert text.index("extended-0") < text.index("[SURFACE_1]")
    assert text.endswith("\n[_SCRIPTING_PHYSICS]\nALLOW_APPS=1\n")
    assert (theirs / "data" / "surfaces.ini").read_bytes() == plain  # not ours: left alone
    assert csp_apps.sync_teleport(ac) == 0  # nothing left to do
    (ac / "dwrite.dll").unlink()
    assert csp_apps.sync_teleport(ac) == 1 and ini.read_bytes() == plain
    (ac / "dwrite.dll").write_bytes(b"csp")
    assert csp_apps.sync_teleport(ac) == 1
    csp_apps.uninstall_gps(ac)
    assert ini.read_bytes() == plain
    assert [p.name for p in ini.parent.iterdir()] == ["surfaces.ini"]
