"""Assetto Corsa Map Generator's command line: `drift-maps ...` (or `python -m driftmaps ...`).

`drift-maps ui` starts the map app; the other commands are the same steps, one at a time."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from driftmaps.geo.router import Route

app = typer.Typer(
    help="Assetto Corsa Map Generator: turn real roads into Assetto Corsa tracks. "
    "Run `drift-maps ui` to pick a road on a map.",
    no_args_is_help=True,
    add_completion=False,
)

# Zip sizes for sending a track (MB = 1,000,000 bytes): warn from 25 MB, error from 28 MB.
ZIP_WARN_MB = 25.0
ZIP_ERROR_MB = 28.0


def check_zip_size(zip_path: Path) -> float:
    """Print the zip's size; warn at >= `ZIP_WARN_MB`, error (exit 1) at >= `ZIP_ERROR_MB`.
    Returns the size in MB."""
    mb = Path(zip_path).stat().st_size / 1e6
    typer.echo(f"zip      {zip_path} ({mb:.1f} MB)")
    if mb >= ZIP_ERROR_MB:
        typer.echo(
            f"error: {zip_path} is {mb:.1f} MB, over the {ZIP_ERROR_MB:.0f} MB limit; build with "
            "fewer trees (--scenery-density 0.5) or without buildings",
            err=True,
        )
        raise typer.Exit(1)
    if mb >= ZIP_WARN_MB:
        typer.echo(
            f"warning: {zip_path} is {mb:.1f} MB, close to the {ZIP_ERROR_MB:.0f} MB limit",
            err=True,
        )
    return mb


@app.command()
def ui(
    port: int = typer.Option(None, help="Port on 127.0.0.1 (default: 8765, or the next free one)."),
    browser: bool = typer.Option(True, help="Open the page in your web browser."),
    data_dir: Path = typer.Option(None, help="App data folder (default: the per-user app folder)."),
) -> None:
    """Start the map app: click points on a map (A to B, or a loop), get the track installed."""
    from driftmaps.app import run

    run(port=port, open_browser=browser, data_dir=data_dir)


@app.command()
def spike(
    out: Path = typer.Option(Path("out/spike"), help="Folder to write the test tracks into."),
    only: list[str] = typer.Option(
        None, help="Build only these test tracks (ids like dm_t1_minimal). Repeatable."
    ),
    zip_path: Path = typer.Option(None, "--zip", help="Also pack the tracks into this zip."),
) -> None:
    """Build the M0 in-game test tracks (see docs/checklists/M0.md)."""
    from driftmaps.spike import build_spike_tracks

    built = build_spike_tracks(out, only=only or None, zip_path=zip_path)
    for track_dir in built:
        typer.echo(f"built {track_dir}")
    if zip_path:
        typer.echo(f"zip   {zip_path}")


@app.command("kn5-dump")
def kn5_dump(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="A .kn5 file."),
    meshes: bool = typer.Option(True, help="List mesh nodes as well as dummies."),
) -> None:
    """Print the textures, materials and node tree of a KN5 file."""
    from driftmaps.ac.kn5 import dump

    typer.echo(dump(path, include_meshes=meshes))


@app.command("ai-dump")
def ai_dump(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, help="A fast_lane.ai file."),
    csv: Path = typer.Option(None, help="Also write every point and payload field to a CSV."),
) -> None:
    """Print a summary of an AI line file (point spacing, speed, widths, units)."""
    from driftmaps.ac.ai_line import dump

    typer.echo(dump(path, csv_path=csv))


@app.command("find-ac")
def find_ac() -> None:
    """Print where Assetto Corsa is installed, if it can be found."""
    from driftmaps.config import find_ac_root

    root = find_ac_root()
    if root is None:
        typer.echo("Assetto Corsa not found. Pass the folder explicitly where a command asks.")
        raise typer.Exit(1)
    typer.echo(str(root))


@app.command("install-touge")
def install_touge(
    ac_root: Path = typer.Option(
        None, "--ac-root", help="Assetto Corsa folder (default: found automatically)."
    ),
    force: bool = typer.Option(
        False,
        help="Replace a same-named mode folder this tool did not install, or install without CSP.",
    ),
    trackday_variant: bool = typer.Option(
        False,
        "--trackday-variant",
        help="Also install a Track Day based copy (to try if the Race based one misbehaves).",
    ),
    uninstall: bool = typer.Option(False, help="Remove the mode instead."),
) -> None:
    """Install the Touge Battle CSP New Mode: 1v1 against one AI car on an A to B track."""
    from driftmaps.config import find_ac_root
    from driftmaps.csp_modes import ModeInstallError, uninstall_touge
    from driftmaps.csp_modes import install_touge as install_mode

    root = ac_root if ac_root is not None else find_ac_root()
    if root is None:
        typer.echo("Assetto Corsa not found; pass --ac-root or set DRIFTMAPS_AC_ROOT.", err=True)
        raise typer.Exit(1)
    if uninstall:
        removed = uninstall_touge(root)
        for folder in removed:
            typer.echo(f"removed  {folder}")
        if not removed:
            typer.echo("Touge Battle is not installed (nothing removed).")
        return
    try:
        folders = install_mode(root, force=force, trackday_variant=trackday_variant)
    except ModeInstallError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from None
    for folder in folders:
        typer.echo(f"install  {folder}")
    typer.echo(
        "Next: in Content Manager pick an A to B track built by this tool, choose the "
        '"Touge Battle (ACMG)" mode with one opponent, and drive. Steps and what to report: '
        "docs/checklists/touge.md"
    )


@app.command("install-gps")
def install_gps(
    ac_root: Path = typer.Option(
        None, "--ac-root", help="Assetto Corsa folder (default: found automatically)."
    ),
    force: bool = typer.Option(
        False,
        help="Replace a same-named app folder this tool did not install, or install without CSP.",
    ),
    uninstall: bool = typer.Option(False, help="Remove the GPS instead."),
    zip_path: Path = typer.Option(
        None, "--zip", help="Only write a zip for installing by hand to this path."
    ),
) -> None:
    """Install the in-game GPS (a CSP app): search for a street and follow a line on the road."""
    from driftmaps import csp_apps
    from driftmaps.config import find_ac_root

    if zip_path is not None:
        typer.echo(f"wrote    {csp_apps.write_gps_zip(zip_path)}")
        return
    root = ac_root if ac_root is not None else find_ac_root()
    if root is None:
        typer.echo("Assetto Corsa not found; pass --ac-root or set DRIFTMAPS_AC_ROOT.", err=True)
        raise typer.Exit(1)
    if uninstall:
        removed = csp_apps.uninstall_gps(root)
        typer.echo(f"removed  {removed}" if removed else "The GPS is not installed.")
        return
    try:
        folder = csp_apps.install_gps(root, force=force)
    except csp_apps.ModeInstallError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from None
    typer.echo(f"install  {folder}")
    typer.echo(
        "Next: drive a track built by this version, move the mouse to the right edge of the "
        'screen and open "GPS (ACMG)" in the app bar. Guide: docs/GPS.md'
    )


# --------------------------------------------------------------------------------------------
# M1: route + build
# --------------------------------------------------------------------------------------------


def _latlon(text: str) -> tuple[float, float]:
    """Parse "LAT,LON" (decimal degrees)."""
    try:
        lat_s, lon_s = text.replace(" ", "").split(",")
        lat, lon = float(lat_s), float(lon_s)
    except ValueError:
        raise typer.BadParameter(f"expected LAT,LON in decimal degrees, got {text!r}") from None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        raise typer.BadParameter(f"{text!r} is not a valid LAT,LON")
    return lat, lon


def _municipal(enabled: bool, burlington: bool) -> tuple[str, ...]:
    """The municipal building layers to use (geo.building_sources.MUNICIPAL_SOURCES)."""
    from driftmaps.geo.building_sources import MUNICIPAL_SOURCES

    if not enabled:
        return ()
    return tuple(n for n in MUNICIPAL_SOURCES if burlington or n != "burlington")


def _pins(start: str | None, end: str | None, via: list[str] | None) -> list[tuple[float, float]]:
    if not start or not end:
        raise typer.BadParameter("give --start and --end (or --route for build)")
    return [_latlon(start), *(_latlon(v) for v in via or []), _latlon(end)]


def _route(
    pins: list[tuple[float, float]],
    cache_dir: Path | None,
    osm_json: Path | None,
    buffer_m: float,
    offline: bool,
    refresh: bool,
    loop: bool = False,
) -> Route:
    from driftmaps.geo.overpass import parse_overpass
    from driftmaps.geo.router import route_from_pins

    osm = parse_overpass(osm_json.read_bytes()) if osm_json else None
    return route_from_pins(
        pins, cache_dir, osm=osm, buffer_m=buffer_m, offline=offline, refresh=refresh, loop=loop
    )


_START = typer.Option(None, help="Start pin A as LAT,LON.")
_END = typer.Option(None, help="End pin B as LAT,LON.")
_VIA = typer.Option(None, help="Waypoint LAT,LON the route must pass, in order. Repeatable.")
_CACHE = typer.Option(
    None, help="Download cache folder (default $DRIFTMAPS_CACHE_DIR, .cache in a checkout)."
)
_OSM_JSON = typer.Option(
    None, exists=True, dir_okay=False, help="Use this saved Overpass JSON instead of fetching."
)
_BUFFER = typer.Option(1500.0, help="Road corridor half-width fetched around the pins (m).")
_OFFLINE = typer.Option(False, help="Use cached road data only; never hit the network.")
_REFRESH = typer.Option(False, help="Re-download road data even if it is cached.")
_LOOP = typer.Option(False, help="Come back to the start: a loop (circuit) instead of A to B.")


@app.command()
def route(
    start: str = _START,
    end: str = _END,
    via: list[str] = _VIA,
    out: Path = typer.Option(Path("route.json"), help="Where to write route.json."),
    reverse: bool = typer.Option(False, help="Drive the route from B to A."),
    loop: bool = _LOOP,
    cache_dir: Path = _CACHE,
    osm_json: Path = _OSM_JSON,
    buffer_m: float = _BUFFER,
    offline: bool = _OFFLINE,
    refresh: bool = _REFRESH,
) -> None:
    """Route between pins over real roads and write route.json (what `build` reads)."""
    r = _route(_pins(start, end, via), cache_dir, osm_json, buffer_m, offline, refresh, loop)
    if reverse:
        r = r.reverse()
    r.save(out)
    typer.echo(f"route  {r.length_m / 1000:.2f} km, {len(r.edges)} OSM segments -> {out}")


@app.command()
def build(
    start: str = _START,
    end: str = _END,
    via: list[str] = _VIA,
    route_json: Path = typer.Option(
        None, "--route", exists=True, dir_okay=False, help="Build from this route.json."
    ),
    area: str = typer.Option(  # free roam
        None,
        "--area",
        help="Free roam: build every street of this area instead of a route from A to B. Two "
        "corners LAT,LON,LAT,LON, or a middle and a size: LAT,LON,2km.",
    ),
    exact_area: bool = typer.Option(
        False,
        "--exact-area",
        help="Never make the area bigger to find a street long enough for the start line.",
    ),
    name: str = typer.Option(..., help="Track name shown in the game."),
    track_id: str = typer.Option(
        None, "--id", help="Track folder id (a-z, 0-9, _). Default: from the name."
    ),
    reverse: bool = typer.Option(False, help="Drive the route from B to A."),
    loop: bool = _LOOP,
    out: Path = typer.Option(Path("out/tracks"), help="Folder to write the track into."),
    zip_path: Path = typer.Option(None, "--zip", help="Also pack the track into this zip."),
    install: bool = typer.Option(
        False, help="Also copy the track into Assetto Corsa's content/tracks."
    ),
    force: bool = typer.Option(
        False,
        help="Replace an existing track folder of that id even if this tool did not make it.",
    ),
    splits: int = typer.Option(
        0, min=0, max=1, clamp=True, help="Intermediate timing splits (AC_TIME_0): 0 or 1."
    ),
    dem: str = typer.Option(
        None, help="Prefer this elevation source (e.g. glo30, hrdem-1m, 3dep-1m)."
    ),
    dem_file: Path = typer.Option(
        None, exists=True, dir_okay=False, help="Use this GeoTIFF as the only elevation source."
    ),
    dds: bool = typer.Option(False, help="Embed DDS textures instead of PNG."),
    debug_png: bool = typer.Option(True, help="Write top-down debug images to <out>/debug."),
    trees: bool = typer.Option(True, help="Trees from the lidar canopy (NRCan, Canada only)."),
    buildings: bool = typer.Option(
        True,
        help="Buildings: municipal footprints, OSM, NRCan lidar footprints and heights, then "
        "Microsoft ML footprints, merged into one building each.",
    ),
    nrcan_buildings: bool = typer.Option(
        True, help="NRCan lidar building footprints and heights (Canada; OGL-Canada)."
    ),
    municipal_buildings: bool = typer.Option(
        True,
        help="Municipal building footprints where they exist (Burlington, Milton, Oakville).",
    ),
    burlington_buildings: bool = typer.Option(
        True,
        help="City of Burlington buildings (exact outlines, eave and peak heights). Its open "
        "data terms are revocable and must travel with the track: LICENSE-DATA.txt carries "
        "their URL. --no-burlington-buildings builds without them.",
    ),
    furniture: bool = typer.Option(
        True,
        help="Signs, hydro poles, street lights and stop bars (OSM, Ontario rules, and "
        "Mapillary: $DRIFTMAPS_MAPILLARY_TOKEN, else the app's built-in access).",
    ),
    guardrails: bool = typer.Option(
        True,
        help="Guardrails from guardrails.json and OSM, plus the automatic ones (bridges keep "
        "their parapets; at-grade culverts have none). --no-guardrails: no rails at all.",
    ),
    auto_guardrails: bool = typer.Option(
        True,
        "--auto-guardrails/--no-auto-guardrails",
        help="Also put guardrails where Ontario road-design rules require one: high or steep "
        "fills and drop-offs (lidar), deep water and bridge ends inside the clear zone, cut at "
        "side roads and driveways. data/guardrails_auto.json says why each one is there.",
    ),
    bridge_approach_rails: bool = typer.Option(
        False,
        help="Also put 20 m of guardrail on both sides of each bridge approach (invented: "
        "no source says they exist).",
    ),
    scenery_density: float = typer.Option(
        1.0, min=0.0, max=2.0, help="Tree budget multiplier (0 = no trees, 1 = default cap)."
    ),
    aerial: str = typer.Option(
        "normal",
        help="Aerial photo on the ground (Ontario imagery, OGL-Ontario): off, normal or high.",
    ),
    aerial_colours: str = typer.Option(
        "summer", help="Aerial photo colours: summer (green grass) or as-is (spring photo)."
    ),
    lidar: bool = typer.Option(
        True,
        "--lidar/--no-lidar",
        help="Lidar point clouds (Ontario, OGL-Ontario): measured roofs, real trees and the "
        "ground near the road, where the survey covers the route.",
    ),
    places: bool = typer.Option(
        True,
        help="Recognized places from OSM, checked against the aerial photo: sports fields, "
        "running tracks, parking lots, bus stops, ponds and playgrounds.",
    ),
    roadside: bool = typer.Option(
        True,
        "--roadside/--no-roadside",
        help="Fences, long grass, wood edges and the tree line on the horizon, from lidar, OSM "
        "and the aerial photo.",
    ),
    models: str = typer.Option(
        "simple",
        help="Houses and street objects: simple (painted boxes) or detailed (modelled porches, "
        "garages, windows and poles; a bigger track).",
    ),
    detail: str = typer.Option(
        "normal",
        help="How many houses, and how sharp their walls and the ground photo are: normal, high "
        "or max (a bigger track).",
    ),
    parked_cars: bool = typer.Option(
        True,
        help="Plain parked cars on driveways, in parking lots and at some kerbs.",
    ),
    traffic_cars: bool = typer.Option(
        False,
        help="TEST VERSION, untested in the game: a CSP script puts your own installed traffic "
        "cars (content/cars/nohesi_traffic_...) in the plain parked cars' places near you. "
        "No car file goes into the track. Guide: docs/TRAFFIC_CARS.md.",
    ),
    graphics: str = typer.Option(
        "off",
        help="Custom Shaders Patch graphics: off, normal or high. 3D grass, street lights, lit "
        "windows, changing traffic signals, wet roads and surface detail. Not tested in the "
        "game yet; deleting the track's extension folder turns them off again.",
    ),
    stream_tiles: float = typer.Option(
        0.0,
        min=0.0,
        help="EXPERIMENTAL, untested in the game: also make <id>_tiles, the same track with its "
        "scenery in square tiles of this many metres (e.g. 250), loaded near the car by a CSP "
        "script. The normal track gets a script that measures frame times (docs/tile_streaming.md)."
        " 0: off.",
    ),
    guardrails_file: Path = typer.Option(
        None,
        exists=True,
        dir_okay=False,
        help="Guardrail spans JSON ([{side, from_m, to_m}], metres from A as driven in the "
        "route's own direction; with --reverse they are mirrored). Default: guardrails.json "
        "next to --route, if there is one.",
    ),
    cache_dir: Path = _CACHE,
    osm_json: Path = _OSM_JSON,
    buffer_m: float = _BUFFER,
    offline: bool = _OFFLINE,
    refresh: bool = _REFRESH,
) -> None:
    """Build an Assetto Corsa track folder from pins (or a route.json)."""
    from driftmaps.ac.scene import TrackFolderError, check_track_folder, install_track, zip_tracks
    from driftmaps.ac.track_files import make_track_id, validate_track_id
    from driftmaps.build import BuildOptions, build_track
    from driftmaps.geometry.aerial_ground import AerialOptions
    from driftmaps.geometry.lidar_detail import LidarOptions

    if aerial not in ("off", "normal", "high"):
        raise typer.BadParameter("--aerial must be off, normal or high")
    if aerial_colours.replace("-", "_") not in ("summer", "as_is"):
        raise typer.BadParameter("--aerial-colours must be summer or as-is")
    if models not in ("simple", "detailed"):
        raise typer.BadParameter("--models must be simple or detailed.")
    if traffic_cars and not parked_cars:
        raise typer.BadParameter("--traffic-cars needs the parked cars (no --no-parked-cars).")
    if graphics not in ("off", "normal", "high"):
        raise typer.BadParameter("--graphics must be off, normal or high")
    if stream_tiles > 0 and traffic_cars:
        raise typer.BadParameter("--stream-tiles and --traffic-cars don't go together.")
    if stream_tiles > 0 and (graphics != "off" or area):
        raise typer.BadParameter("--stream-tiles works only for a route, with --graphics off")
    from driftmaps.config import find_ac_root, tracks_dir
    from driftmaps.geo.barriers import USER_SPANS_FILE
    from driftmaps.geo.router import Route

    # Refuse to overwrite somebody else's track before any download or build work.
    tid = validate_track_id(track_id or make_track_id(name))
    targets = [out / tid]
    ac_tracks = None
    if install:
        root = find_ac_root()
        if root is None:
            typer.echo("Assetto Corsa not found; set DRIFTMAPS_AC_ROOT to install.", err=True)
            raise typer.Exit(1)
        ac_tracks = tracks_dir(root)
        targets.append(ac_tracks / tid)
    try:
        for target in targets:
            check_track_folder(target, force=force)
    except TrackFolderError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from None

    area_spec = None
    if area is not None:  # free roam (driftmaps.area)
        from driftmaps.geo.area import AreaError, parse_area

        if start or end or via or route_json is not None or loop or reverse:
            raise typer.BadParameter("--area goes without --start, --end, --via, --route, "
                                     "--loop and --reverse")  # fmt: skip
        try:
            area_spec = parse_area(area)
            warning = area_spec.check()
        except AreaError as e:
            raise typer.BadParameter(str(e)) from None
        if warning:
            typer.echo(f"warning: {warning}", err=True)
        r = None
    elif route_json is not None:
        r = Route.load(route_json)
        if guardrails_file is None and (route_json.parent / USER_SPANS_FILE).is_file():
            guardrails_file = route_json.parent / USER_SPANS_FILE
    else:
        r = _route(_pins(start, end, via), cache_dir, osm_json, buffer_m, offline, refresh, loop)
    if reverse:
        r = r.reverse()
    from driftmaps.detail import LEVELS, aerial_quality

    if detail not in LEVELS:
        raise typer.BadParameter("must be normal, high or max", param_hint="--detail")
    options = BuildOptions(
        name=name,
        track_id=track_id,
        cache_dir=cache_dir,
        splits=splits,
        elevation_prefer=dem,
        texture_format="dds" if dds else "png",
        debug_png=debug_png,
        force=force,
        trees=trees,
        buildings=buildings,
        nrcan_buildings=nrcan_buildings,
        municipal_buildings=_municipal(municipal_buildings, burlington_buildings),
        furniture=furniture,
        guardrails=guardrails,
        auto_guardrails=auto_guardrails,
        bridge_approach_rails=bridge_approach_rails,
        scenery_density=scenery_density,
        guardrails_file=guardrails_file,
        route_reversed=reverse,
        offline=offline,
        aerial=AerialOptions(
            quality=aerial_quality(detail, aerial), colours=aerial_colours.replace("-", "_")
        ),
        detail=detail,
        lidar=LidarOptions(on=lidar),
        places=places,
        roadside=roadside,
        models=models,
        parked_cars=parked_cars,
        traffic_cars=traffic_cars,
        graphics=graphics,
    )
    if dem_file is not None:
        from driftmaps.elevation.sources import local_dem_source

        source = local_dem_source(dem_file)
        options.elevation_sources = {source.name: source}
        options.elevation_chain = [source.name]
    if area_spec is not None:
        from driftmaps.area import build_area
        from driftmaps.geo.area import AreaError

        try:
            result = build_area(area_spec, out, options, **({"grow_m": 0.0} if exact_area else {}))
        except AreaError as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(1) from None
    else:
        result = build_track(r, out, options)
    typer.echo(result.summary())
    for image in result.debug_images:
        typer.echo(f"debug    {image}")
    if zip_path and traffic_cars:  # with the app, laid out like the Assetto Corsa folder
        from driftmaps import traffic_cars as tc

        tc.pack(result.track_dir, zip_path)
        check_zip_size(zip_path)
    elif zip_path:
        zip_tracks([result.track_dir], zip_path)
        check_zip_size(zip_path)
    if stream_tiles > 0:  # hook: tile streaming (stream_tiles.py)
        from driftmaps import stream_tiles as st

        st.prepare_all_loaded(result.track_dir)
        folder, sizes = st.write_tiles_track(
            result.track_dir, f"{result.track_id}_tiles", f"{name} (tiles)",
            result.scenery.buildings, st.TileOptions(tile_m=stream_tiles),
        )  # fmt: skip
        typer.echo(
            f"tiles    {len(sizes['items'])} tile files, "
            f"{(sizes['objects_bytes'] + sizes['ground_bytes']) / 1e6:.1f} MB; "
            f"always loaded {sizes['main_bytes'] / 1e6:.1f} MB -> {folder}"
        )
        for track in (result.track_dir, folder):
            typer.echo(f"pack     {st.pack_for_game(track, out / f'{track.name}.zip')}")
    if ac_tracks is not None:
        typer.echo(f"install  {install_track(result.track_dir, ac_tracks, force=force)}")
        if Path(ac_tracks).parent.name == "content":
            from driftmaps import csp_apps

            csp_apps.sync_teleport(Path(ac_tracks).parent.parent)
        if traffic_cars and Path(ac_tracks).parent.name == "content":
            from driftmaps import traffic_cars as tc

            typer.echo(f"install  {tc.install_app(Path(ac_tracks).parent.parent, force=force)}")


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def town(
    ctx: typer.Context,
    name: str = typer.Option(..., help="The town's name; each square is shown as NAME r0c1."),
    corner: str = typer.Option(
        None, help="LAT,LON of the grid's south-west corner (with --grid)."
    ),
    grid: str = typer.Option(
        None, help="COLSxROWS squares, west to east and south to north, for example 3x2."
    ),
    area: str = typer.Option(
        None, help="Instead of --corner and --grid: LAT,LON,LAT,LON, a box the grid covers."
    ),
    square: str = typer.Option("1km", help="Side of one square: 400m to 2.5km."),
    town_id: str = typer.Option(
        None, "--id", help="Folder name prefix (default: made from the name)."
    ),
    out: Path = typer.Option(Path("out/tracks"), help="Folder to write the squares into."),
    retry_failed: bool = typer.Option(False, help="Also build the squares that failed before."),
    redo_incomplete: bool = typer.Option(
        False, help="Also build again the squares that were built without some data "
        "(a server did not answer).",
    ),
    only: list[str] = typer.Option(None, help="Build only this square (r0c1). Repeatable."),
    status: bool = typer.Option(False, help="Only show what is built; build nothing."),
    min_free_gb: float = typer.Option(
        2.0, min=0.0, help="Before each square, wait until this much memory is free. 0: never."
    ),
) -> None:
    """A town in pieces: build a grid of free roam squares one after another. Every square is
    a free roam map of its own; a stopped run continues with the same command. Options after
    `--` go to each square's `build` (for example `-- --detail high --offline`).
    They are not yet joined into one map in the game: docs/OPEN_WORLD.md."""
    from driftmaps import town as tw
    from driftmaps.ac.track_files import make_track_id, validate_track_id

    tid = validate_track_id(town_id or make_track_id(name))
    try:
        if status:
            state = tw.load_state(out / f"{tid}_town")
            if state is None:
                raise tw.TownError(f"nothing has been built in {out / f'{tid}_town'} yet")
        else:
            tgrid = tw.grid_from_args(corner, grid, area, square)
            state = tw.build_town(
                tgrid, out, name=name, town_id=tid, build_args=list(ctx.args),
                retry_failed=retry_failed, redo_incomplete=redo_incomplete,
                only=only or None, min_free_gb=min_free_gb,
                say=typer.echo,
            )  # fmt: skip
    except tw.TownError as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from None
    except KeyboardInterrupt:
        raise typer.Exit(130) from None
    typer.echo(tw.summary(state))
    edges = tw.edge_summary(tw.edge_report(out, state))
    if edges:
        typer.echo(edges)
    if not status and any(r["status"] == "failed" for r in state["squares"].values()):
        raise typer.Exit(1)  # for scripts: not every square is there


# ---------------------------------------------------------------------------------------------
# Offline road data
# ---------------------------------------------------------------------------------------------

offline_app = typer.Typer(
    help="Offline road data: download a region's roads once (e.g. Ontario, ~1 GB) so road "
    "tiles, routes and builds there never wait for Overpass.",
    no_args_is_help=True,
)
app.add_typer(offline_app, name="offline")


def _offline_manager(data_dir: Path | None):
    from driftmaps.app.offline import OfflineManager
    from driftmaps.app.settings import Settings
    from driftmaps.geo import offline as region_db

    folder = Settings(data_dir).data_dir / "offline" if data_dir else region_db.offline_dir()
    return OfflineManager(folder)


def _region(region: str) -> str:
    from driftmaps.app.offline import REGIONS

    if region not in REGIONS:
        raise typer.BadParameter(f"unknown region {region!r}; known: {', '.join(REGIONS)}")
    return region


@offline_app.command("download")
def offline_download(
    region: str = typer.Option("ontario", help="Region to download."),
    source_file: Path = typer.Option(
        None, exists=True, dir_okay=False, help="Use this .osm.pbf instead of downloading."
    ),
    poly_file: Path = typer.Option(
        None, exists=True, dir_okay=False, help="With --source-file: its boundary (.poly)."
    ),
    data_dir: Path = typer.Option(None, help="App data folder (default: the app's)."),
) -> None:
    """Download a region's OSM extract (resumable) and build its offline road database."""
    import time

    from driftmaps.app.offline import Cancelled, DownloadError

    manager = _offline_manager(data_dir)
    shown = {"key": None}
    t0 = time.monotonic()

    def progress(state: str, fraction: float, text: str) -> None:
        key = (state, int(fraction * 20))
        if key != shown["key"]:
            shown["key"] = key
            typer.echo(
                f"{time.monotonic() - t0:7.0f} s  {state:<11} {fraction * 100:5.1f}%  {text}"
            )

    try:
        stats = manager.run(
            _region(region), progress=progress, source_file=source_file, poly_file=poly_file
        )
    except (DownloadError, Cancelled) as exc:
        typer.echo(f"error: {exc or 'cancelled'}", err=True)
        raise typer.Exit(1) from None
    counts = ", ".join(f"{v} {k}" for k, v in stats.counts.items())
    typer.echo(
        f"ready    {stats.path} ({stats.size_bytes / 1e6:.0f} MB, {counts}; "
        f"processed in {stats.seconds:.0f} s; data from {stats.osm_base or 'unknown date'})"
    )


@offline_app.command("status")
def offline_status(
    region: str = typer.Option("ontario", help="Region."),
    data_dir: Path = typer.Option(None, help="App data folder (default: the app's)."),
) -> None:
    """Show whether a region's offline road data is ready."""
    manager = _offline_manager(data_dir)
    st = manager.status(_region(region))
    typer.echo(f"folder   {manager.dir}")
    if st["state"] == "ready":
        counts = ", ".join(f"{v} {k}" for k, v in (st.get("counts") or {}).items())
        typer.echo(
            f"ready    {st['region_name']}: {st['size_mb']} MB, data from {st['updated']} "
            f"({counts})"
        )
    else:
        typer.echo(f"{st['state']:<8} {st['region_name']}: {st['message'] or 'not downloaded'}")


@offline_app.command("delete")
def offline_delete(
    region: str = typer.Option("ontario", help="Region."),
    data_dir: Path = typer.Option(None, help="App data folder (default: the app's)."),
) -> None:
    """Delete a region's offline road data (and any unfinished download)."""
    manager = _offline_manager(data_dir)
    manager.delete(_region(region))
    typer.echo(f"deleted  {region} offline road data from {manager.dir}")
