"""Build a real Assetto Corsa track from a route: `drift-maps build` (milestone M1).

Pipeline (PLAN §5.1-§5.5, docs/research/geo.md §1-§3, ac_format.md §2, §3, §6, §9):

1. **Route** (`driftmaps.geo`): pins -> OSM corridor -> `route.json`. The build reads only the
   `Route`; `--reverse` drives the same edges the other way.
2. **Centreline** (`geometry.road`): the OSM node polyline is projected on a transverse
   Mercator plane with its origin at the start pin A (AC X = east, Z = south), sharp corners
   are filleted, the line is extended straight by `run_up_m` before A and `run_off_m` after B,
   smoothed within `max_deviation_m` of the OSM line and resampled every 1 m.
3. **Elevation** (`driftmaps.elevation`): five DEM samples across the road at every station,
   weight 0 on bridges and tunnels (+10 m), then `road_profile` (smoothing plus hard grade and
   vertical-curvature limits). The source covering most of the road is the reference; points
   that fell through to another source are shifted by the median offset between the two, so a
   coverage gap cannot leave a step. That offset is measured on gentle terrain in the near ring
   beside the road (not on the road, where a coarse DSM is biased by cuts and trees) and
   dropped if it is over 2 m. Heights are relative to the road at A (A sits at Y = 0).
4. **Road, terrain, walls** (`geometry.road`, `.terrain`, `.walls`).
5. **Dummies and AI**: spawns 1 m above the road (M0 verified), one `AC_START_n` per pit box
   in side-by-side rows behind A, `AC_PIT_n` in pairs behind them, `AC_HOTLAP_START_0` further
   back (the run-up grows to fit them), A->B gates with `_L` on the driver's left, at most one
   `AC_TIME_0` split. Hidden walls reach `height_m` above the higher of the ground and the
   nearest road, so they hold on fills and bridges too. The AI line follows the centre of
   the driving lane (right in Canada/US/France, left in Japan/UK) from the start of the run-up
   to `ai_past_b_m` past B; the run-off road ends in the corridor's end wall.
6. **Scenery** (M2, docs/research/scenery.md §7), every part optional (`trees`, `buildings`,
   `guardrails`) and failing soft (a download error becomes a warning, never a failed build):
   - **Bridges** (`geometry.bridges`, always): deck slab, concrete parapets with hidden
     collision, abutments and piers under every OSM bridge span; an at-grade culvert (solid,
     or deck under 2 m above the ground) is just road, without parapets. The terrain under a
     deck is the real lidar ground, kept `TerrainOptions.bridge_clearance_m` below the road
     and, as a safety net, clamped under `bridges.deck_ceiling` (no terrain through a deck).
   - **Guardrails** (`geo.barriers`, `geometry.barriers`, `geometry.warrants`): the user's
     `guardrails.json` (`guardrails_file`), then OSM
     `barrier=guard_rail|jersey_barrier|wall|retaining_wall` beside the road, then (on by
     default, `auto_guardrails`) Type M steel-beam rails wherever Ontario road-design rules
     require one (docs/research/guardrails.md: high/steep fills and drop-offs measured on the
     lidar DTM, deep water and bridge ends inside the clear zone; cut at side roads and
     driveways). Water and driveways come from one more Overpass query. `data/
     guardrails_auto.json` says why each automatic span exists; guardrails.json can switch
     them off (`"auto": false`) or erase them (`"kind": "none"` spans). Rails on bridge
     approaches without a rule are invented, so only with `bridge_approach_rails`.
   - **Buildings** (`geo.buildings`, `geometry.buildings`): OSM + Microsoft footprints, lidar
     heights, outside the wall corridor.
   - **Street furniture** (`geometry.furniture`, `furniture`): signs, hydro poles and wires,
     street lights, signals, hydrants and mailboxes from Mapillary detections (with
     `mapillary_token`), OSM nodes and power lines, Ontario rules where Mapillary has no
     photos, and the route's junction control (`street_items.approach_stops`: stop signs and
     stop bars where the route stops), plus every `StreetItem` other stages added to
     `street_items`; de-duplicated and merged per 250 m cell on one procedural atlas. Nothing
     stands on the drivable surface (`geometry.clearance`: route, side roads, junctions,
     roundabouts, driveways); signs in fields and stray Mapillary poles are dropped.
   - **Trees** (`geometry.vegetation`): lidar tree tops (DSM - DTM) with NRCan land cover
     kinds, trunks kept outside the hidden walls (a car can never drive through a tree) and off
     building footprints and poles; `scenery_density` scales the tree budget.
   All of it goes into the one KN5 (tree and building atlases as DDS); the trees' and
   buildings' data sources are credited in LICENSE-DATA.txt.
7. **Files** (`ac.track_files`): surfaces (ROAD, GRASS, GRAVEL, DIRT), map, cameras, UI, credits
   (`LICENSE-DATA.txt`, `route_osm.geojson` with the OSM road, building and barrier ways used,
   `route.json`, and `guardrails.json` if one was used: its bytes are read before the old
   track folder is cleared, so a file kept inside the track folder survives a rebuild).
   A->B tracks are tagged "touge" and get `data/acmg_touge.json` (gates, grid and chase start
   for the Touge Battle CSP New Mode in `csp/new-modes/acmg-touge`, see `driftmaps.csp_modes`).
   Every track gets `data/acmg_nav.json`, the road network for the GPS app (`nav_export`).

**Loops** (a closed `Route`, PLAN §5.5 circuits): the centreline is smoothed as a closed
curve (`geometry.road.closed_centreline`, no seam at the join), the height profile is fitted
with the lap before and after it so it meets itself, and the `RoadModel` is `closed`: road,
shoulders, paint, terrain and walls run on across the join (no run-up, no run-off, no end
walls; the corridor is a ring with walls outside and inside). Timing is a lap: AC_TIME_0 on
the start/finish line at A and AC_TIME_1/2 at a third and two thirds of the lap; the grid and
the pits are behind the line in pairs like on an A->B track, the hotlap start
`HOTLAP_BEFORE_M` before it, and the AI line is closed. ui_track.json gets the "circuit" tag
(multi-lap races in Content Manager) and `run` = "clockwise" or "anticlockwise".

`build_track(route, out_dir, options)` writes `<out_dir>/<track_id>/` (replacing an existing
folder only if drift-maps made it, or with `options.force`) and returns a
`BuildResult` with the statistics the CLI prints. Same route + same DEM cache -> identical
bytes (no clocks or random numbers in the output).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import shutil
import time
import urllib.error
import warnings
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from driftmaps import detail as detail_levels
from driftmaps import mapcheck
from driftmaps.ac import surface_textures
from driftmaps.ac.ai_line import AiLine, build_ai_line
from driftmaps.ac.building_textures import building_atlas_texture
from driftmaps.ac.coords import WORLD_UP
from driftmaps.ac.furniture_textures import furniture_atlas_texture
from driftmaps.ac.kn5 import write_kn5
from driftmaps.ac.model import (
    Dummy,
    Kn5,
    Material,
    MaterialProperty,
    Mesh,
    Texture,
    TextureMapping,
)
from driftmaps.ac.roadside_textures import roadside_texture
from driftmaps.ac.rounding import round_vertices
from driftmaps.ac.saved import keep_in, saved
from driftmaps.ac.scene import (
    DECAL_FLAGS,
    HIDDEN_WALL_FLAGS,
    MARKER_FILE,
    MARKER_TEXT,
    Scene,
    check_track_folder,
    clear_track_folder,
    gate_dummies,
    ks_per_pixel,
    spawn_dummy,
    write_ai_files,
)
from driftmaps.ac.textures import (
    encode_dds,
    kn5_texture,
    solid_texture,
)
from driftmaps.ac.track_files import (
    DATA_SOURCES,
    DEFAULT_SURFACES,
    GENERATOR_NAME,
    Surface,
    UiTrack,
    cameras_along,
    make_track_id,
    render_map,
    validate_track_id,
    write_cameras_ini,
    write_crew_ini,
    write_data_license,
    write_groove_ini,
    write_lighting_ini,
    write_outline_png,
    write_preview_png,
    write_surfaces_ini,
    write_ui_track_json,
)
from driftmaps.ac.tree_textures import tree_atlas_texture
from driftmaps.corrections import Correction
from driftmaps.elevation import road_profile, sample_elevation
from driftmaps.elevation.sources import (
    ElevationSource,
    SourceInfo,
    SourceUnavailable,
    default_sources,
    region_of,
)
from driftmaps.geo.aerial import AERIAL_ATTRIBUTION, AerialSource, covers
from driftmaps.geo.attributes import (
    MAX_WIDTH_M,
    MIN_DRIVE_WIDTH_M,
    is_oneway,
    region_for,
    road_width,
)
from driftmaps.geo.barriers import (
    BarrierSpan,
    OsmBarrier,
    RoadsideFeatures,
    fetch_barriers,
    fetch_roadside,
    load_user_file,
    match_barriers,
)
from driftmaps.geo.building_sources import (
    MUNICIPAL_SOURCES,
    SourceError,
    fetch_municipal,
    fetch_nrcan,
)
from driftmaps.geo.buildings import (
    OSM_BUILDINGS_ATTRIBUTION,
    BuildingFootprints,
    Footprint,
    conflate,
    fetch_ms_buildings,
    fetch_osm_buildings,
    fetch_shops,
    fetch_use_areas,
    route_boxes,
    within_route,
)
from driftmaps.geo.landmarks import Landmarks, fetch_landmarks  # railways, towers, churches ...
from driftmaps.geo.lidar import LIDAR_ATTRIBUTION
from driftmaps.geo.mapillary import (
    MAPILLARY_ATTRIBUTION,
    MapFeature,
    MapillaryError,
    MapillaryRevoked,
    drop_stale,
    fetch_image_points,
    fetch_map_features,
    resolve_token,
    take_revoked_notice,
)
from driftmaps.geo.open_ground import OpenGround, Thing, fetch_open_ground, fetch_things
from driftmaps.geo.overpass import (
    OSM_ATTRIBUTION,
    NetworkData,
    OsmNode,
    OverpassError,
    default_cache_dir,
    fetch_network,
    load_cached,
    paved_streets,
)
from driftmaps.geo.places import Places, PlacesUnavailable, fetch_places  # recognized places
from driftmaps.geo.plaza_osm import fetch_plaza_things  # hook: geometry.plazas
from driftmaps.geo.private_roads import open_streets
from driftmaps.geo.project import LocalProjection
from driftmaps.geo.roadside_osm import RoadsideOsm, fetch_roadside_osm
from driftmaps.geo.router import Continuation, Route, route_continuations, route_text
from driftmaps.geo.sidewalks import SIDEWALK_SOURCES, fetch_sidewalks
from driftmaps.geo.splits import close_route, close_splits
from driftmaps.geo.street_features import StreetFeatures, fetch_street_features
from driftmaps.geo.street_photos import fetch_cameras, fetch_images, photo_points
from driftmaps.geo.water import OsmWater, WaterUnavailable, fetch_water
from driftmaps.geo.waterfront import ShoreFeature, WaterfrontUnavailable, fetch_waterfront
from driftmaps.geometry import harbour as harbours  # hook: docks and boats
from driftmaps.geometry import parked_cars  # hook: parked cars
from driftmaps.geometry import plazas as plaza  # hook: driving into parking lots
from driftmaps.geometry.aerial_ground import (
    DETAIL_M as AERIAL_DETAIL_M,
)
from driftmaps.geometry.aerial_ground import (
    AerialGround,
    AerialOptions,
    DrapePlan,
    EdgeFix,
    classify,
    detail_textures,
    fix_route,
    plan_drape,
    roof_styles,
    side_width_fn,
    tile_uvs,
)
from driftmaps.geometry.ai_ground import rest_on_ground
from driftmaps.geometry.area import STREET_MESHES, AreaBuild, edge_barriers  # free roam
from driftmaps.geometry.barriers import (
    ScenePiece,
    barrier_pieces,
    concrete_texture,
    plan_barriers,
    steel_texture,
)
from driftmaps.geometry.bridges import (
    DECK_WALK_M,
    BridgeOptions,
    BridgePlan,
    bridge_pieces,
    bridge_spans,
    deck_ceiling,
    deck_half_width,
    deck_walks,
    plan_bridge,
    terrain_through_deck,
)
from driftmaps.geometry.buildings import (
    Building,
    BuildingStats,
    building_scene,
    place_buildings,
)
from driftmaps.geometry.clearance import DrivableSurface
from driftmaps.geometry.clip import sturdy_overlays
from driftmaps.geometry.curb_scan import CurbScan
from driftmaps.geometry.detail.cars import pavement_height
from driftmaps.geometry.detail.palettes import palette_fn
from driftmaps.geometry.detail.scene import DetailScene, models_summary  # detailed models
from driftmaps.geometry.divided import MedianRoom
from driftmaps.geometry.drive_photo import find_drives
from driftmaps.geometry.driveway_clearance import (
    ALONG_M,
    STOP_ALONG_M,
    driveway_area,
    free_spot,
    on_driveway,
)
from driftmaps.geometry.facades import add_facades
from driftmaps.geometry.fuel_canopies import split_canopies
from driftmaps.geometry.furniture import (
    FurnitureMesh,
    FurnitureOptions,
    FurniturePlan,
    furniture_meshes,
    marking_meshes,
    onto_decks,
    parse_speed,
    plan_furniture,
    signs_seen,
    street_names,
)
from driftmaps.geometry.intersections import SignSeen
from driftmaps.geometry.landmarks import (
    LandmarksBuild,
    add_landmarks,
    mark_xz,
    plan_landmarks,
    street_rest,
    without_own,
)
from driftmaps.geometry.lanes import (
    PaintLine,
    RoadLanes,
    line_tag,
    paint_lines,
    road_lanes,
    way_lanes,
)
from driftmaps.geometry.lidar_detail import (
    LidarDetail,
    LidarOptions,
    junction_lights,
    open_curbs,
    open_lidar,
)
from driftmaps.geometry.lidar_objects import StreetObjects
from driftmaps.geometry.lidar_signals import SignalArms
from driftmaps.geometry.line_tidy import (
    clear_of_islands,
    clear_of_lines,
    keep_centre,
    tidy_lines,
)
from driftmaps.geometry.network import (
    CURB_CUT_TRANSITION_M,
    DRIVEWAY_DOOR_MARGIN_M,
    Batcher,
    ControlFix,
    NetNode,
    NetWay,
    NetworkOptions,
    PlannedItem,
    RoadNetwork,
    build_driveways,
    build_network,
    level_lots,
)
from driftmaps.geometry.network import (
    MATERIALS as NETWORK_MATERIALS,
)
from driftmaps.geometry.open_ground import (
    GroundContext,
    OpenGroundBuild,
    add_open_ground,
    plan_open_ground,
    stand_things,
    tree_pits,
)
from driftmaps.geometry.open_ground import summary as open_ground_summary
from driftmaps.geometry.paved_front import PavedFront
from driftmaps.geometry.places import (  # recognized places
    DRIVABLE_REACH_M,
    PlaceContext,
    PlaceOptions,
    PlacesBuild,
    add_places,
    area_polygons,
    drivable_corridor,
    photo_jobs,
    plan_places,
)
from driftmaps.geometry.primitives import MeshData, merge, split, to_kn5_mesh
from driftmaps.geometry.refuges import islands_of
from driftmaps.geometry.road import (
    RoadMeshes,
    RoadModel,
    build_road_meshes,
    closed_centreline,
    extend_straight,
    fillet_corners,
    road_columns,
    simplify,
    smooth_centreline,
)
from driftmaps.geometry.road_fit import PhotoRoads, RoadFit, apply_layout, merge_lines
from driftmaps.geometry.roadside import add_roadside
from driftmaps.geometry.roadside_items import small_items
from driftmaps.geometry.roadside_plan import (
    RoadsideOptions,
    RoadsideStage,
    low_points,
    roadside_summary,
    span_lines,
)
from driftmaps.geometry.roundabouts import pavers_texture
from driftmaps.geometry.seams import step_faces
from driftmaps.geometry.shores import WaterGround
from driftmaps.geometry.storefronts import add_storefronts
from driftmaps.geometry.street_items import POLE_UTILITY, StreetItem, highway_rank
from driftmaps.geometry.street_plan import plan_street_objects, street_surface, streets_of
from driftmaps.geometry.street_trees import refine_trees, sign_views, trunk_colliders
from driftmaps.geometry.streetscape import (
    RouteSection,
    SidewalkIndex,
    UrbanContext,
    route_fronts,
    route_walks,
    sidewalk_width,
    walk_area,
    walk_sides,
)
from driftmaps.geometry.surface_check import TriangleField
from driftmaps.geometry.surface_look import (
    LawnDrape,
    Street,
    SurfaceLook,
    intersection_middles,
)
from driftmaps.geometry.terrain import (
    Terrain,
    TerrainExtra,
    TerrainOptions,
    build_terrain,
    clamp_heights,
    drop_above,
    tile_keys,
)
from driftmaps.geometry.vegetation import (
    BUSH,
    CONIFER,
    CanopyFn,
    CanopySampler,
    LandcoverFn,
    LandcoverSampler,
    TreeSet,
    TreeStats,
    VegetationOptions,
    place_trees,
    tree_scene,
)
from driftmaps.geometry.wall_photos import paint_walls, pick_points, wall_colours
from driftmaps.geometry.walls import WallLines, corridor_polygon, wall_lines, wall_meshes
from driftmaps.geometry.warrants import (
    Hazard,
    WarrantOptions,
    warrant_inputs,
    warrant_spans,
)
from driftmaps.geometry.water import WaterPlan, plan_water, water_photo_jobs
from driftmaps.geometry.water_bridges import WaterDeck, open_ground, water_decks
from driftmaps.graphics import csp
from driftmaps.graphics.csp import summary as graphics_summary
from driftmaps.parallel import on_threads

__all__ = [
    "BuildOptions",
    "BuildResult",
    "TrackGeometry",
    "build_track",
    "dtm_height_fn",
    "loop_direction",
    "prepare_geometry",
    "railed_decks",
    "render_debug_png",
]

SPAWN_HEIGHT_M = 1.0  # M0 verified (dm_t1, dm_t12): cars drop onto the road
GATE_EXTRA_M = 5.0  # gate dummies this far beyond the asphalt edge (ac_format.md §2.3)
GATE_HEIGHT_M = 1.0
# Spawn grid (distances behind A): first start row, row spacing, gap between the start rows and
# the pit rows and between the pit rows and the hotlap start, and the road kept behind the
# hotlap start (before the run-up's end wall).
GRID_FIRST_M = 6.0
GRID_ROW_M = 7.0
GRID_GAP_M = 8.0
GRID_TAIL_M = 8.0
# Touge Battle mode data (csp/new-modes/acmg-touge reads data/<TOUGE_FILE>): the "chase" start
# puts the chaser this far (centre to centre) behind the leader, one car length plus a gap.
TOUGE_FILE = "acmg_touge.json"
TOUGE_CHASE_GAP_M = 10.0
MAX_SPLITS = 1  # A->B tracks: one AC_TIME split is verified; more are not
# Loops (circuits): the hotlap start this far before the start/finish line (ASSUMED: enough to
# be at speed over the line on a city block, short enough to stay on the lap's last straight),
# and how much of a lap the height profile sees before and after the join.
HOTLAP_BEFORE_M = 120.0
LOOP_PROFILE_PAD_M = 600.0
MIN_LOOP_M = 200.0
# Datum offset between DEM sources (geo.md §2): measured on gentle near-ring terrain beside the
# road. ASSUMED values; real datum differences (CGVD28/2013, EGM2008) are well under 2 m.
OFFSET_RING_M = (30.0, 60.0, 100.0, 140.0)
OFFSET_ROAD_CLEAR_M = 20.0
OFFSET_SLOPE_STEP_M = 10.0
OFFSET_MAX_SLOPE = 0.15
OFFSET_MAX_M = 2.0
M_PER_DEG = 111_320.0
BRIDGE_OFF_M = 1.5  # how far the smoothed centreline may lie from OSM's bridge
BRIDGE_WEIGHT_PAD_M = 10.0  # geo.md §2.4: zero elevation weight 10 m beyond bridges/tunnels
WIDTH_RAMP_M = 30.0  # geo.md §1.5: ramp width changes over 30 m
# ASSUMED: lodOut far enough that far terrain never pops out inside the corridor.
FAR_LOD_OUT_M = 5000.0

# DIRT: steep cut/fill batters. ASSUMED values between vanilla GRASS and our GRAVEL; no CSP
# surface type (none is documented for dirt).
DIRT_SURFACE = Surface(
    key="DIRT",
    friction=0.7,
    damping=0.02,
    wav="sand.wav",
    dirt_additive=1.0,
    is_valid_track=False,
    sin_height=0.03,
    sin_length=0.5,
    vibration_gain=0.25,
    vibration_length=0.4,
)
# KERB: concrete curbs and gutters (the urban section, medians, roundabout islands). ASSUMED
# values near vanilla ROAD: concrete grips a little less than asphalt; drivable and valid.
KERB_SURFACE = Surface(key="KERB", friction=0.93, wav="kerb.wav", is_valid_track=True)
SURFACES: tuple[Surface, ...] = (*DEFAULT_SURFACES, DIRT_SURFACE, KERB_SURFACE)

# Elevation source name -> LICENSE-DATA.txt notice key (others use the source's own text).
_LICENCE_KEYS = {
    "glo30": "copernicus",
    "3dep-1m": "usgs_3dep",
    "3dep-13": "usgs_3dep",
    "ign-rge-alti": "ign",
}
# Coarse fallback chains for far terrain (visual only), by elevation region.
_COARSE_CHAINS = {
    "CA": ("mrdem-30", "glo30"),
    "CA-border": ("mrdem-30", "3dep-13", "glo30"),
    "US": ("3dep-13", "glo30"),
    "US-border": ("3dep-13", "mrdem-30", "glo30"),
    "FR": ("glo30",),
    "WORLD": ("glo30",),
}
# Sources whose 1 m grid is (at least in places) coarser data upsampled by nearest neighbour:
# terrain heights are averaged over this footprint so the grid does not alias the steps.
# OBSERVED 2026-10-15: IGN WMS-R heights near Ollioules are flat for 3-4 m and then jump, i.e.
# 5 m RGE ALTI resampled to 1 m. The road profile is smoothed much more anyway.
_TERRAIN_FILTER_M = {"ign-rge-alti": 5.0}
_COUNTRIES = {
    "CA": "Canada",
    "CA-border": "Canada",
    "US": "United States",
    "US-border": "United States",
    "FR": "France",
}


@dataclass
class BuildOptions:
    """Everything a build can be told. Defaults are the M1 values (ASSUMED until tuned)."""

    name: str = "Map Generator track"
    track_id: str | None = None
    description: str = ""
    city: str = ""
    country: str | None = None  # None: from the elevation region (Canada, US, France)
    cache_dir: Path | None = None
    run_up_m: float = 60.0
    run_off_m: float = 250.0
    ai_past_b_m: float = 220.0  # AI keeps going this far past B, so it never brakes at the gate
    shoulder_m: float = 1.0
    verge_m: float = 4.0  # walls stand this far beyond the gravel shoulder
    max_deviation_m: float = 1.5
    smoothing_cutoff_m: float = 40.0
    max_grade: float = 0.20
    max_vertical_curvature: float = 1.0 / 150.0
    chunk_m: float = 250.0
    pits: int = 8
    splits: int = 0
    terrain: TerrainOptions = field(default_factory=TerrainOptions)
    texture_format: Literal["png", "dds"] = "png"
    elevation_sources: Mapping[str, ElevationSource] | None = None
    elevation_chain: Sequence[str] | None = None
    elevation_prefer: str | Sequence[str] | None = None
    debug_png: bool = True
    force: bool = False  # replace an existing <id> folder even if drift-maps did not make it
    # Scenery (M2). Bridges always get their structure (parapets: all but at-grade culverts).
    trees: bool = True
    buildings: bool = True
    guardrails: bool = True  # OSM barriers and guardrails.json (and the automatic ones)
    # Also rails where Ontario design rules require one (geometry.warrants; needs guardrails).
    auto_guardrails: bool = True
    warrants: WarrantOptions = field(default_factory=WarrantOptions)
    bridge_approach_rails: bool = False  # also invent rails on bridge approaches (no source)
    scenery_density: float = 1.0  # scales the tree budget (0 = no trees, 2 = twice the cap)
    guardrails_file: Path | None = None  # user spans (route metres from A); see geo.barriers
    # The route is route.json driven the other way (--reverse): guardrails.json spans, measured
    # in route.json's direction, are mirrored (left <-> right, s -> length - s).
    route_reversed: bool = False
    microsoft_buildings: bool = True  # Microsoft ML footprints where no other source has one
    nrcan_buildings: bool = True  # NRCan lidar footprints and heights (geo.building_sources)
    # Municipal footprint layers (geo.building_sources.MUNICIPAL_SOURCES) to use where they
    # cover the route. Burlington's terms are revocable and must travel with the track
    # (LICENSE-DATA.txt carries their URL); drop "burlington" to build without it.
    municipal_buildings: tuple[str, ...] = ("burlington", "milton", "oakville")
    # Municipal sidewalk lines (geo.sidewalks): Oakville's open layer; Burlington's only when
    # "burlington" is in `municipal_buildings` (the same revocable terms switch).
    municipal_sidewalks: bool = True
    # Street furniture (geometry.furniture): signs, poles and wires, lights, signals, hydrants,
    # mailboxes and the route's stop bars. Mapillary detections need a client token
    # (None: $DRIFTMAPS_MAPILLARY_TOKEN, else the built-in one, `geo.mapillary.resolve_token`);
    # `mapillary=False` (or no token at all) leaves OSM and the rules only.
    furniture: bool = True
    mapillary: bool = True
    mapillary_token: str | None = field(default=None, repr=False)
    furniture_options: FurnitureOptions = field(default_factory=FurnitureOptions)
    offline: bool = False  # scenery downloads (Overpass, Microsoft) come from the cache only
    bridge: BridgeOptions = field(default_factory=BridgeOptions)
    vegetation: VegetationOptions = field(default_factory=VegetationOptions)
    # Data hooks for tests and power users; None = the live sources (NRCan lidar + land cover,
    # Overpass, Microsoft). Factories get the build's projection (AC XZ <-> lon/lat).
    canopy_source: Callable[[LocalProjection], CanopyFn] | None = None
    landcover_source: Callable[[LocalProjection], LandcoverFn] | None = None
    osm_barriers: Sequence[OsmBarrier] | None = None
    roadside_features: RoadsideFeatures | None = None  # water, rock, driveways (warrants)
    building_footprints: Sequence[Footprint] | None = None
    street_features: StreetFeatures | None = None  # OSM furniture nodes and power lines
    mapillary_features: Sequence[MapFeature] | None = None
    mapillary_coverage: np.ndarray | None = field(default=None, repr=False)  # photos (lon, lat)
    # The road network (geometry.network): side roads, junctions, roundabouts, driveways and
    # cul-de-sacs within `network_options.radius_m`; `real_run_ends`: the run-up and run-off
    # follow the real roads beyond A and B. `osm_network`: the OSM data (None: fetched).
    network: bool = True
    real_run_ends: bool = True
    network_options: NetworkOptions = field(default_factory=NetworkOptions)
    osm_network: NetworkData | None = None
    # The aerial photo on the ground (geometry.aerial_ground; Ontario only): quality "off" |
    # "normal" | "high", summer colours or as-is, detail, roof colours, photo-measured edges.
    # `aerial_source`: a hook for tests (None: the Ontario ImageServer through the cache).
    aerial: AerialOptions = field(default_factory=AerialOptions)
    aerial_source: AerialSource | None = field(default=None, repr=False)
    # Lidar point-cloud detail (geometry.lidar_detail; Ontario only): measured roofs, trees and
    # near ground. `lidar_reader`: a hook for tests (None: the Ontario tiles through the cache).
    lidar: LidarOptions = field(default_factory=LidarOptions)
    lidar_reader: object | None = field(default=None, repr=False)
    # What the user said of real intersections (driftmaps.corrections).
    corrections: tuple[Correction, ...] = ()
    # Recognized places (geometry.places): sports fields, running tracks, parking lots, bus
    # stops, ponds, playgrounds from OSM, checked against the aerial photo. `osm_places`: the
    # OSM data (None: fetched from Overpass, failing soft).
    places: bool = True
    place_options: PlaceOptions = field(default_factory=PlaceOptions)
    osm_water: OsmWater | None = None  # hook: the water map data (geo.water)
    osm_waterfront: tuple[ShoreFeature, ...] | None = None  # hook: piers, marinas (geo.waterfront)
    osm_places: Places | None = None
    # Paths, squares, golf courses and pools (geometry.open_ground), with `places`.
    # `osm_ground`: the OSM data (None: fetched, failing soft).
    osm_ground: OpenGround | None = None
    osm_things: Sequence[Thing] | None = None  # benches, bins, picnic tables
    # Fences, long grass, wood edges, tree lines and boxes beside the road
    # (geometry.roadside). `roadside_osm`: the OSM data (None: fetched, failing soft).
    roadside: bool = True
    roadside_options: RoadsideOptions = field(default_factory=RoadsideOptions)
    roadside_osm: RoadsideOsm | None = None
    # Railways, level crossings, hydro towers, water towers, silos, masts, steeples, cemeteries
    # and flags (geometry.landmarks). `osm_landmarks`: the OSM data (None: fetched, failing soft).
    landmarks: bool = True
    osm_landmarks: Landmarks | None = None
    # Free roam (geometry.area.AreaBuild, made by `driftmaps.area.build_area`): the route is
    # only one street of an area, and every street of it is built alike. None: a normal track.
    area: AreaBuild | None = field(default=None, repr=False)
    # Buildings, street objects and parked cars (geometry.detail): "simple" (painted boxes) or
    # "detailed" (modelled houses, poles and cars; a bigger track).
    models: Literal["simple", "detailed"] = "simple"
    # How much of it all ("normal" | "high" | "max", driftmaps.detail): how many houses and how
    # sharp their walls and the ground photo are.
    detail: Literal["normal", "high", "max"] = "normal"
    # Parked cars (geometry.parked_cars) on driveways, in parking lots and at some kerbs, with
    # either kind of models.
    parked_cars: bool = True
    # TEST VERSION, untested in the game: a script that puts the player's own installed traffic
    # cars in the plain parked cars' places (driftmaps.traffic_cars).
    traffic_cars: bool = False
    # Custom Shaders Patch graphics (driftmaps.graphics): "off" | "normal" | "high". Untested
    # in the game, so off.
    graphics: str = "off"
    # Called at each major step with a short plain-English step name and the overall progress
    # (0..1), e.g. for the local app's progress bar. None: no reports.
    progress: Callable[[str, float], None] | None = field(default=None, repr=False)


@dataclass
class BuildResult:
    track_dir: Path
    track_id: str
    stats: dict[str, object]
    warnings: list[str]
    geometry: TrackGeometry | None = field(default=None, repr=False)
    debug_images: list[Path] = field(default_factory=list)
    scenery: _Scenery | None = field(default=None, repr=False)  # trees, buildings, rails, bridges
    # The warnings the player must see (the app lists them with the result), e.g. a road
    # network that could not be had; all of them are in `warnings` too.
    alerts: list[str] = field(default_factory=list)

    def summary(self) -> str:
        s = self.stats
        if s.get("closed"):
            length = f"length   {s['length_m'] / 1000:.2f} km lap, {s.get('run', '')}"
        else:
            length = (
                f"length   {s['length_m'] / 1000:.2f} km A->B ({s['road_length_m'] / 1000:.2f} "
                "km of road incl. run-up/run-off)"
            )
        lines = [
            f"track    {self.track_dir}",
            length,
            f"climb    {s['elevation_min_m']:.1f} .. {s['elevation_max_m']:.1f} m, max grade "
            f"{100 * s['max_grade']:.1f}%",
            f"DEM      {s['elevation_source']} (road coverage {s['elevation_coverage']})",
            f"KN5      {s['kn5_bytes'] / 1e6:.1f} MB, {s['mesh_count']} meshes "
            f"({s['draw_meshes']} drawn, {s['collision_meshes']} hidden), vertices "
            + ", ".join(f"{k} {v:,}" for k, v in s["vertices"].items()),
        ]
        sc = s.get("scenery") or {}
        if sc:
            tr = sc["trees"]
            lines.append(
                f"trees    {tr['total']:,} (near {tr['near']:,}, far {tr['far']:,}; deciduous "
                f"{tr['deciduous']:,}, conifer {tr['conifer']:,}, bush {tr['bush']:,}) in "
                f"{tr['meshes']} meshes"
            )
            bd = sc["buildings"]
            found = bd.get("footprints_found") or {
                "osm": bd["footprints_osm"],
                "microsoft": bd["footprints_microsoft"],
            }
            cats = ", ".join(f"{k} {v}" for k, v in sorted((bd.get("categories") or {}).items()))
            lines.append(
                f"houses   {bd['buildings']} buildings"
                + (f" ({cats})" if cats else "")
                + ", footprints found: "
                + (", ".join(f"{k} {v}" for k, v in sorted(found.items())) or "none")
                + "; heights "
                + (", ".join(f"{k} {v}" for k, v in sorted(bd["height_source"].items())) or "-")
            )
            pl = bd.get("placement") or {}
            if pl.get("found"):
                lines.append(
                    f"         placed {pl['placed']} of {pl['candidates']} in reach "
                    f"({pl['town']} in town, {pl['street_front']} street front within 60 m); "
                    f"dropped: on the road {pl['road']}, wall corridor {pl['corridor']}, "
                    f"too far {pl['far']}, size {pl['size']}, budget {pl['budget']} "
                    f"({pl.get('mesh_bytes', 0) / 1e6:.1f} of "
                    f"{pl.get('budget_bytes', 0) / 1e6:.0f} MB)"
                    + (f"; {pl['wall_photos']} walls in the colour of a street photo"
                       if pl.get("wall_photos") else "")  # fmt: skip
                )
            rails = ", ".join(f"{k} {v:.0f} m" for k, v in sorted(sc["barriers_m"].items()))
            lines.append(
                f"rails    {rails or 'none'} (OSM barriers found: {sc['osm_barriers']}, "
                f"guardrails.json spans: {sc['user_spans']}, automatic: "
                f"{sc.get('warrant_spans', 0)} spans)"
            )
            fu = sc.get("furniture") or {}
            if fu:
                by = fu["by_kind"]

                def total(prefix: str, by=by) -> int:
                    return sum(sum(v.values()) for k, v in by.items() if k.startswith(prefix))

                lines.append(
                    f"street   {total('sign:')} signs, {total('pole:')} poles "
                    f"({fu['wire_spans']} wire spans), {total('light:')} lights, "
                    f"{total('signal:')} signals, {total('marking:')} markings; Mapillary "
                    f"{fu['mapillary_used']} items, photos on "
                    f"{100 * fu['mapillary_photo_coverage']:.0f}% of the road"
                )
                st = fu.get("standard_signs") or {}
                if st:
                    lines.append(
                        "standard "
                        + ", ".join(f"{k.removeprefix('sign:')} {v}" for k, v in st.items())
                    )
                nw = s.get("network") or {}
                if nw.get("signals_from_lidar") or nw.get("controls_from_user"):
                    lines.append(
                        f"control  {nw['signals']} intersections with traffic lights, "
                        f"{nw['signals_from_lidar']} of them only seen in the lidar; "
                        f"{nw['controls_from_user']} intersections as you corrected them"
                    )
                sg = fu.get("signals") or {}
                if sg.get("junctions"):
                    lines.append(
                        f"signals  {sg['junctions']} junctions, {sg['approaches']} approaches: "
                        f"{sg['poles']} poles ({sg['median_poles']} in medians), "
                        f"{sg['heads']} heads, {sg['ped_heads']} pedestrian heads "
                        f"({sg['ped_posts']} posts); "
                        f"stop signs dropped: {sg['stops_dropped']}; "
                        f"at {', '.join(f'{v:.0f}' for v in sg.get('stations', []))} m"
                    )
            li = sc.get("lidar") or {}
            if li:  # lidar point-cloud detail (geometry.lidar_detail)
                rf, gr = li.get("roofs") or {}, li.get("ground") or {}
                lines.append(
                    f"lidar    {li.get('tiles', 0)} tiles {li.get('surveys')}, "
                    f"{li.get('points', 0):,} points, {li.get('requests', 0)} downloads "
                    f"({li.get('downloaded_mb', 0)} MB), {li.get('cached', 0)} cached, "
                    f"{li.get('seconds', 0)} s; roofs {rf.get('fitted', 0)} of {rf.get('of', 0)} "
                    f"{rf.get('shapes', {})}; trees in lidar {li.get('trees_in_lidar', 0)}"
                    + (f"; ground moved {gr.get('moved_over_30cm', 0)} of {gr.get('points', 0)} "
                       f"points > 30 cm (p95 {gr.get('p95_shift_m')} m)" if gr else "")
                )  # fmt: skip
            pl = sc.get("places") or {}
            if pl:  # recognized places (geometry.places)
                lines.append(_places_summary(pl))
            marks = sc.get("landmarks") or {}
            if marks:  # railways, towers ... (geometry.landmarks)
                got = ", ".join(f"{k} {v}" for k, v in marks.items() if k != "seconds")
                lines.append(f"marks    {got}; {marks.get('seconds', 0)} s")
            if sc.get("open_ground"):
                lines.append(open_ground_summary(sc["open_ground"]))
            if sc.get("roadside"):  # geometry.roadside
                lines.append(roadside_summary(sc["roadside"]))
            if sc.get("models"):  # detailed models (geometry.detail)
                lines.append(models_summary(sc["models"]))
            if sc.get("harbour"):  # geometry.harbour
                lines.append(harbours.summary_line(sc["harbour"]))
            if sc.get("parked_cars"):  # geometry.parked_cars
                lines.append(parked_cars.summary_line(sc["parked_cars"]))
            ae = sc.get("aerial") or {}
            if ae:
                ed = ae.get("edges") or {}
                lines.append(
                    f"aerial   {ae.get('quality')} ({ae.get('colours')}): {ae.get('tiles', 0)} "
                    f"tiles, {ae.get('texture_mb', 0)} MB textures, {ae.get('requests', 0)} "
                    f"downloads ({ae.get('downloaded_mb', 0)} MB), {ae.get('cached', 0)} cached, "
                    f"{ae.get('seconds', 0)} s"
                    + (
                        f"; roofs {ae['roofs']['changed']} of {ae['roofs']['sampled']} recoloured"
                        if ae.get("roofs")
                        else ""
                    )  # fmt: skip
                )
                if ed:
                    lines.append(
                        f"edges    route {ed['route_edge_m']} m of edge moved "
                        f"({ed['route_measured_m']} m measured), side roads "
                        f"{ed['side_pieces_fixed']} of {ed['side_pieces_measured']} pieces "
                        f"({ed['side_edge_m']} m); typical {ed['median_correction_m']} m, p90 "
                        f"{ed['p90_correction_m']} m; photo offset {ed['photo_offset_m']} m"
                        + (f" ({ed['skipped']})" if ed.get("skipped") else "")
                    )
            for b in sc["bridges"]:
                lines.append(
                    f"bridge   {b['length_m']:.0f} m at {b['from_a_m']:.0f} m from A, deck up to "
                    f"{b['max_height_m']:.1f} m above ground, {b['piers']} piers"
                    + (" (solid: culvert/embankment)" if b["solid"] else "")
                    + ("" if b["railing"] else ", no parapets (at-grade culvert)")
                )
            net = s.get("network") or {}
            if net:
                lines.append(
                    f"network  {net.get('side_roads', 0)} side roads "
                    f"({net.get('side_road_km', 0.0):.2f} km), {net.get('junctions', 0)} "
                    f"junctions, {net.get('roundabouts', 0)} roundabouts, driveways "
                    f"{net.get('driveways_osm', 0)} OSM + {net.get('driveways_inferred', 0)} "
                    f"inferred, {s.get('street_items', 0)} street items"
                )
            if sc["deck_intrusion_m"] > DECK_TOLERANCE_M:
                lines.append(f"warning  terrain {sc['deck_intrusion_m']:.2f} m into a bridge deck")
        if s.get("graphics"):
            lines.append(graphics_summary(s["graphics"]))
        if s.get("map_check"):
            lines += mapcheck.summary_lines(s["map_check"])
        lines.append(f"time     {s['build_s']:.1f} s")
        lines += [f"warning  {w}" for w in self.warnings]
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Elevation
# --------------------------------------------------------------------------------------------


class _Elevation:
    """DEM access for one build: picks the reference source and corrects the others to it."""

    def __init__(self, options: BuildOptions, lon0: float, lat0: float) -> None:
        self.cache_dir = options.cache_dir
        self.custom = options.elevation_sources is not None or options.elevation_chain is not None
        self.sources = (
            dict(options.elevation_sources) if options.elevation_sources else default_sources()
        )
        self.chain = options.elevation_chain
        self.prefer = options.elevation_prefer
        self.region = str(region_of(np.array([lon0]), np.array([lat0]))[0])
        self.primary: str | None = None
        self.offsets: dict[str, float] = {}
        self.info: dict[str, SourceInfo] = {}
        self.coverage: dict[str, float] = {}
        self._road_lonlat: tuple[np.ndarray, np.ndarray] | None = None
        self._ref: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _sample(self, lon: np.ndarray, lat: np.ndarray, chain: Sequence[str] | None = None):
        return sample_elevation(
            lon,
            lat,
            cache_dir=self.cache_dir,
            sources=self.sources,
            chain=chain if chain is not None else self.chain,
            prefer=self.prefer if chain is None else None,
        )

    def _reference(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(lon, lat, reference height) at gentle-slope terrain points of the near ring beside
        the road, where datum offsets to other sources are measured. The road itself is left
        out: a coarse DSM is biased there (cuts, valleys, trees), and that bias must not shift
        the far terrain or leave a step at the near/far seam."""
        if self._ref is None:
            lon, lat = self._road_lonlat
            lon0, lat0 = float(lon.mean()), float(lat.mean())
            kx, ky = M_PER_DEG * np.cos(np.radians(lat0)), M_PER_DEG
            road = np.stack([(lon - lon0) * kx, (lat - lat0) * ky], axis=1)
            ang = np.arange(8) * (np.pi / 4.0)
            ring = np.asarray(OFFSET_RING_M)[:, None, None] * np.stack(
                [np.cos(ang), np.sin(ang)], axis=1
            )
            centres = road[:: max(1, len(road) // 300)]
            cand = (centres[:, None, :] + ring.reshape(1, -1, 2)).reshape(-1, 2)
            cand = cand[cKDTree(road).query(cand)[0] >= OFFSET_ROAD_CLEAR_M]
            h = OFFSET_SLOPE_STEP_M
            stencil = np.array([[0.0, 0.0], [h, 0.0], [-h, 0.0], [0.0, h], [0.0, -h]])
            pts = (cand[:, None, :] + stencil[None]).reshape(-1, 2)
            z = self._sample(
                pts[:, 0] / kx + lon0, pts[:, 1] / ky + lat0, chain=[self.primary]
            ).heights.reshape(-1, 5)
            with np.errstate(invalid="ignore"):
                slope = np.hypot(z[:, 1] - z[:, 2], z[:, 3] - z[:, 4]) / (2.0 * h)
                ok = np.isfinite(z).all(axis=1) & (slope <= OFFSET_MAX_SLOPE)
            self._ref = (cand[ok, 0] / kx + lon0, cand[ok, 1] / ky + lat0, z[ok, 0])
        return self._ref

    def _offset(self, name: str) -> float:
        if name == self.primary or not name:
            return 0.0
        if name not in self.offsets:
            lon, lat, z = self._reference()
            other = self._sample(lon, lat, chain=[name]).heights if len(lon) else z
            ok = np.isfinite(other)
            offset = float(np.median(z[ok] - other[ok])) if ok.any() else 0.0
            if abs(offset) > OFFSET_MAX_M:
                warnings.warn(
                    f"elevation source {name} differs from {self.primary} by {offset:+.1f} m on "
                    "flat ground near the road; that is not a datum shift, so it is not corrected",
                    stacklevel=2,
                )
                offset = 0.0
            self.offsets[name] = offset
        return self.offsets[name]

    def _corrected(self, smp) -> np.ndarray:
        z = smp.heights.astype(np.float64).copy()
        for name in np.unique(smp.source):
            if name and name != self.primary:
                z[smp.source == name] += self._offset(str(name))
        self.info.update(smp.info)
        return z

    def road(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Heights at road sample points; the first call picks the reference source."""
        smp = self._sample(lon.ravel(), lat.ravel())
        names, counts = np.unique(smp.source[smp.valid], return_counts=True)
        if len(names) == 0:
            raise RuntimeError("no elevation data along the road (check the network or cache)")
        order = np.lexsort((names, -counts))
        self.primary = str(names[order[0]])
        total = counts.sum()
        self.coverage = {str(n): float(c) / total for n, c in zip(names, counts, strict=True)}
        self._road_lonlat = (lon.ravel(), lat.ravel())
        return self._corrected(smp).reshape(lon.shape)

    def resolution_m(self) -> float:
        """Smoothing resolution: the coarsest source covering >= 10% of the road."""
        res = [self.info[n].resolution_m for n, f in self.coverage.items() if f >= 0.1]
        return max(res) if res else self.info[self.primary].resolution_m

    def terrain(self, lon: np.ndarray, lat: np.ndarray, far: bool) -> np.ndarray:
        chain = None
        if far and not self.custom:
            chain = _COARSE_CHAINS.get(self.region, ("glo30",))
        width = 0.0 if far else _TERRAIN_FILTER_M.get(self.primary or "", 0.0)
        if width <= 0.0:
            return self._corrected(self._sample(lon, lat, chain))
        # Box filter: mean of a 3 x 3 stencil spanning `width` metres around each point.
        k = np.array([-1.0, 0.0, 1.0]) * width / 3.0
        dx, dy = (a.ravel() for a in np.meshgrid(k, k))
        m_per_deg = 111_320.0
        lon_s = lon[:, None] + dx[None, :] / (m_per_deg * np.cos(np.radians(lat[:, None])))
        lat_s = lat[:, None] + dy[None, :] / m_per_deg
        z = self._corrected(self._sample(lon_s.ravel(), lat_s.ravel(), chain))
        return np.nanmean(z.reshape(len(lon), 9), axis=1)

    @property
    def any_dsm(self) -> bool:
        return any(i.surface == "DSM" for i in self.info.values())


# --------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------


@dataclass
class TrackGeometry:
    """Everything derived from the route before meshing (in AC coordinates)."""

    route: Route
    projection: LocalProjection
    model: RoadModel
    s_a: float
    s_b: float
    z_ref: float  # absolute DEM height of Y = 0
    raw_z: np.ndarray  # (N,) median raw DEM height per station (relative to z_ref)
    lanes: np.ndarray
    oneway: np.ndarray
    tunnel: np.ndarray
    driving_side: str
    region: str
    elevation: _Elevation
    osm_polyline: np.ndarray  # (M, 3) the OSM node polyline (Y = 0), A..B
    # (N,) OSM way id per station (its tags: route.ways), clamped at the run-up/run-off.
    way_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # (N,) curbed urban section (`geometry.streetscape`); the lane layout (`geometry.lanes`)
    # and the lines painted on the route (None: the default edge and centre lines).
    urban: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    lane_layout: RoadLanes | None = None
    paint: list[PaintLine] | None = None
    photo_fit: RoadFit | None = None  # width and lines from the photo (geometry.road_fit)
    query_centre: np.ndarray | None = None  # the centre line map data is asked along
    section: RouteSection | None = None  # the urban section's sidewalks (geometry.streetscape)
    area: AreaBuild | None = None  # free roam (`BuildOptions.area`)

    @property
    def length_m(self) -> float:
        return self.s_b - self.s_a

    @property
    def near_model(self):
        """The stations "near the road" is measured from: every street of a free roam area."""
        tour = self.area.tour if self.area is not None else None
        return tour if tour is not None else self.model

    @property
    def closed(self) -> bool:
        """A loop (circuit): s_a = 0 is the start/finish line and s_b the lap length."""
        return self.model.closed


def _box_smooth(values: np.ndarray, window: int, closed: bool = False) -> np.ndarray:
    """Moving average over `window` stations; `closed`: round a loop (last value = first)."""
    if window <= 1 or len(values) < 3:
        return values.astype(float)
    pad = window // 2
    kernel = np.ones(2 * pad + 1) / (2 * pad + 1)
    if closed:
        ring = values[:-1].astype(float)
        idx = np.arange(-pad, len(ring) + pad) % len(ring)
        out = np.convolve(ring[idx], kernel, mode="valid")
        return np.append(out, out[:1])
    padded = np.pad(values.astype(float), pad, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _pad_mask(mask: np.ndarray, s: np.ndarray, pad_m: float) -> np.ndarray:
    """Grow a boolean station mask by `pad_m` metres of arc length on both sides."""
    if not mask.any():
        return mask.copy()
    on = s[mask]
    idx = np.searchsorted(on, s)
    before = np.abs(s - on[np.clip(idx - 1, 0, len(on) - 1)])
    after = np.abs(on[np.clip(idx, 0, len(on) - 1)] - s)
    return np.minimum(before, after) <= pad_m


def run_up_length_m(options: BuildOptions) -> float:
    """How far the road runs on behind A: `run_up_m`, or more to fit the grid and pits."""
    return max(options.run_up_m, grid_length_m(options.pits) + GRID_TAIL_M)


def _continued(
    xz: np.ndarray,
    param: np.ndarray,
    proj: LocalProjection,
    ends: tuple[Continuation | None, Continuation | None],
    before_m: float,
    after_m: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The OSM polyline with the real roads behind A and beyond B joined on (params below 0
    before A, above the route length after B), and how much straight run-up and run-off is
    still missing where the real road ended early."""
    parts_xz, parts_p = [xz], [param]
    missing = [before_m, after_m]
    for k, cont in enumerate(ends):
        if cont is None or len(cont.lonlat) < 2:
            continue
        en = proj.to_xy(cont.lonlat)
        c = np.stack([en[:, 0], -en[:, 1]], axis=1)
        c[0] = xz[0] if k == 0 else xz[-1]
        d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        keep = np.concatenate([[False], np.diff(d) > 1e-6])
        c, d = c[keep], d[keep]
        if not len(d):
            continue
        missing[k] = max(0.0, missing[k] - float(d[-1]))
        if k == 0:
            parts_xz.insert(0, c[::-1])
            parts_p.insert(0, -d[::-1])
        else:
            parts_xz.append(c)
            parts_p.append(param[-1] + d)
    return np.concatenate(parts_xz), np.concatenate(parts_p), missing[0], missing[1]


def _bridge_beyond(xz, param, length: float, proj: LocalProjection, ends) -> np.ndarray:
    """Which stations before A and beyond B are on a bridge of the real roads there."""
    out = np.zeros(len(xz), bool)
    for cont, on in zip(ends, (param <= 0.0, param >= length), strict=True):
        if cont is None or not cont.bridges or not on.any():
            continue
        deck = shapely.multilinestrings([proj.to_xy(ll) * [1.0, -1.0] for ll in cont.bridges])
        k = np.flatnonzero(on)
        out[k] = shapely.dwithin(deck, shapely.points(xz[k]), BRIDGE_OFF_M)
    return out


def prepare_geometry(
    route: Route,
    options: BuildOptions,
    continuations: tuple[Continuation | None, Continuation | None] = (None, None),
) -> TrackGeometry:
    """Steps 2-3 of the pipeline: centreline, attributes per station and the height profile.

    `continuations` (`geo.router.route_continuations`): the real roads behind A and beyond B;
    the run-up and run-off follow them, and go on straight only where they end early."""
    pin_a = route.pins[0]
    proj = LocalProjection(pin_a.snap_lat, pin_a.snap_lon)
    nodes = route.polyline(step_m=1e9)
    attrs = route.polyline(step_m=1.0)
    en = proj.to_xy(nodes.lonlat)
    xz = np.stack([en[:, 0], -en[:, 1]], axis=1)
    raw_length = float(nodes.s[-1])
    closed = route.closed

    if closed:  # a loop: no run-up or run-off, smoothed round the join
        xz_s, param = closed_centreline(
            xz,
            nodes.s,
            max_deviation_m=options.max_deviation_m,
            cutoff_m=options.smoothing_cutoff_m,
        )
    else:
        run_up = run_up_length_m(options)
        xz_c, p_c, up, off = _continued(xz, nodes.s, proj, continuations, run_up, options.run_off_m)
        xz_f, p_f = fillet_corners(*simplify(xz_c, p_c, 0.3))
        xz_e, p_e = extend_straight(xz_f, p_f, up, off)
        xz_s, param = smooth_centreline(
            xz_e,
            p_e,
            max_deviation_m=options.max_deviation_m,
            cutoff_m=options.smoothing_cutoff_m,
        )
    param = np.maximum.accumulate(param)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xz_s, axis=0), axis=1))])
    if closed:
        s_a, s_b = 0.0, float(s[-1])
        if s_b < MIN_LOOP_M:
            raise ValueError(
                f"the loop is only {s_b:.0f} m long; make it at least {MIN_LOOP_M:.0f} m"
            )
    else:
        s_a = float(np.interp(0.0, param, s))
        s_b = float(np.interp(raw_length, param, s))

    # Attributes per station: the OSM polyline point at that distance (clamped at the ends).
    j = np.clip(
        np.searchsorted(attrs.s, np.clip(param, 0.0, raw_length), side="right") - 1,
        0,
        len(attrs) - 1,
    )
    width = np.clip(attrs.width_m[j], MIN_DRIVE_WIDTH_M, MAX_WIDTH_M)
    width = _box_smooth(width, int(WIDTH_RAMP_M), closed)
    lanes = attrs.lanes[j]
    oneway = attrs.oneway[j]
    way_id = attrs.way_id[j]
    on_route = np.ones(len(s), bool) if closed else (param > 0) & (param < raw_length)
    bridge = attrs.bridge[j] & on_route
    if not closed:  # the run-up or the run-off can lie on a bridge too
        bridge |= _bridge_beyond(xz_s, param, raw_length, proj, continuations)
    tunnel = attrs.tunnel[j] & on_route
    if closed:
        for a in (lanes, oneway, bridge, tunnel):
            a[-1] = a[0]
    region = region_for(pin_a.snap_lat, pin_a.snap_lon)

    # Elevation: five samples across the asphalt at every station.
    if closed:
        ring = xz_s[:-1]
        tangent = np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0)
        tangent = np.vstack([tangent, tangent[:1]])
    else:
        tangent = np.gradient(xz_s, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    left = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)  # left = up x forward, in XZ
    fr = np.array([-0.5, -0.25, 0.0, 0.25, 0.5])
    lat_xz = xz_s[:, None, :] + (fr[None, :, None] * width[:, None, None]) * left[:, None, :]
    lon_s, lat_s = proj.to_lonlat(lat_xz[..., 0], -lat_xz[..., 1])
    elev = _Elevation(options, pin_a.snap_lon, pin_a.snap_lat)
    z_samples = elev.road(np.asarray(lon_s), np.asarray(lat_s))
    weights = np.where(_pad_mask(bridge | tunnel, s, BRIDGE_WEIGHT_PAD_M), 0.0, 1.0)
    profile = functools.partial(
        road_profile,
        source_resolution_m=elev.resolution_m(),
        max_grade=options.max_grade,
        max_vertical_curvature=options.max_vertical_curvature,
    )
    if closed:
        z = _closed_profile(s, z_samples, weights, profile)
    else:
        z = profile(s, z_samples, weights)
    z_ref = float(np.interp(s_a, s, z))
    raw_z = np.nanmedian(z_samples, axis=1) - z_ref

    centre = np.stack([xz_s[:, 0], z - z_ref, xz_s[:, 1]], axis=1)
    model = RoadModel(
        s=s,
        centre=centre,
        half_width=width / 2.0,
        shoulder=options.shoulder_m,
        centre_line=(lanes >= 2) & (oneway == 0),
        bridge=bridge,
        double_yellow=region == "na",
        closed=closed,
    )
    osm = np.stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]], axis=1)
    return TrackGeometry(
        route=route,
        projection=proj,
        model=model,
        s_a=s_a,
        s_b=s_b,
        z_ref=z_ref,
        raw_z=raw_z,
        lanes=lanes,
        oneway=oneway,
        tunnel=tunnel,
        driving_side=route.driving_side,
        region=region,
        elevation=elev,
        osm_polyline=osm,
        way_id=np.asarray(way_id, np.int64),
    )


def _closed_profile(
    s: np.ndarray,
    z_samples: np.ndarray,
    weights: np.ndarray,
    profile: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """`road_profile` round a loop (the last station is the first): the stations are padded
    with up to `LOOP_PROFILE_PAD_M` of the lap before and after, so the smoothing and the grade
    limits see the road go on across the join, then the tiny mismatch left between the end and
    the start is spread evenly over the lap, so the road meets itself exactly."""
    lap = float(s[-1])
    pad = min(LOOP_PROFILE_PAD_M, lap)
    before = np.flatnonzero(s[:-1] >= lap - pad)
    after = np.flatnonzero((s > 0.0) & (s <= pad))
    idx = np.r_[before, np.arange(len(s)), after]
    s_ext = np.r_[s[before] - lap, s, s[after] + lap]
    z = profile(s_ext, z_samples[idx], weights[idx])[len(before) : len(before) + len(s)]
    return z - (z[-1] - z[0]) * (s / lap)


def loop_direction(centre: np.ndarray) -> str:
    """Which way a closed centreline (N, 3) in AC coordinates (X = east, Z = south) goes
    round, seen from above with north up: "clockwise" or "anticlockwise" (sign of its area)."""
    x, north = centre[:, 0], -centre[:, 2]
    area = 0.5 * float(np.sum(x[:-1] * north[1:] - x[1:] * north[:-1]))
    area += 0.5 * float(x[-1] * north[0] - x[0] * north[-1])  # 0 when the last point is the first
    return "anticlockwise" if area > 0.0 else "clockwise"


def _terrain_height_fn(geo: TrackGeometry):
    def fn(xz: np.ndarray, far: bool) -> np.ndarray:
        lon, lat = geo.projection.to_lonlat(xz[:, 0], -xz[:, 1])
        return geo.elevation.terrain(np.asarray(lon), np.asarray(lat), far) - geo.z_ref

    return fn


def dtm_height_fn(geo: TrackGeometry) -> Callable[[np.ndarray], np.ndarray]:
    """The bare-earth DEM (the lidar DTM where there is one) under AC XZ points, as AC Y:
    the real ground, before the build cuts and fills it to meet the road."""
    fn = _terrain_height_fn(geo)
    return lambda xz: fn(np.asarray(xz, np.float64).reshape(-1, 2), False)


# --------------------------------------------------------------------------------------------
# Dummies and AI
# --------------------------------------------------------------------------------------------


def lane_offset(geo: TrackGeometry) -> np.ndarray:
    """Lateral offset (+ = left) of the driving-lane centre at every station: half the
    asphalt half-width towards the driving side on two-way roads, 0 on one-lane/one-way ones
    (smoothed over 30 m so a change of lane count never jumps)."""
    m = geo.model
    sign = -1.0 if geo.driving_side == "right" else 1.0
    raw = np.where(m.centre_line, sign * m.half_width / 2.0, 0.0)
    lay = geo.lane_layout
    if lay is not None and lay.lo is not None and len(lay) == len(m):
        # Bike, parking and turn lanes painted: the middle of the lanes that are driven.
        two = (lay.n_fwd > 0) & (lay.n_bwd > 0)
        right = geo.driving_side == "right"
        a, b = (lay.lo, lay.c_lo) if right else (lay.c_hi, lay.hi)
        c = lay.centre
        a = c if a is None else a
        b = c if b is None else b
        raw = np.where(two & m.centre_line, 0.5 * (a + b), 0.5 * (lay.lo + lay.hi))
        raw = np.where(~two & (np.asarray(geo.oneway) == 0) & ~m.centre_line, 0.0, raw)
    return _box_smooth(raw, int(WIDTH_RAMP_M), m.closed)


def _grid(pits: int) -> tuple[list[float], list[float], float]:
    """Distances behind A of the start rows (two cars each, one slot per pit box, at least
    one row), of the pit rows, and of the hotlap start."""
    start_rows = (max(2, pits) + 1) // 2
    starts = [GRID_FIRST_M + GRID_ROW_M * r for r in range(start_rows)]
    pit0 = starts[-1] + GRID_GAP_M
    pit_rows = [pit0 + GRID_ROW_M * r for r in range((pits + 1) // 2)]
    hot = (pit_rows[-1] if pit_rows else starts[-1]) + GRID_GAP_M
    return starts, pit_rows, hot


def grid_length_m(pits: int) -> float:
    """How far behind A the last spawn (the hotlap start) sits."""
    return _grid(pits)[2]


@dataclass
class _Dummies:
    nodes: list[Dummy]
    spawns: dict[str, tuple[float, float]]  # name -> (s, lateral)
    gates: dict[str, float]  # prefix -> s


def _start_lanes(geo: TrackGeometry, offs: np.ndarray, s: float) -> tuple[float, float]:
    """(driving lane, other lane) lateral offsets at `s` (`offs` = `lane_offset(geo)`); on a
    one-way/one-lane stretch two cars still sit side by side, a quarter of the asphalt width
    either side."""
    m = geo.model
    drive = m.interp(offs, s)
    if abs(drive) < 0.25:
        quarter = m.interp(m.half_width, s) / 2.0
        sign = -1.0 if geo.driving_side == "right" else 1.0
        return sign * quarter, -sign * quarter
    return drive, -drive


def _dummies(geo: TrackGeometry, options: BuildOptions) -> _Dummies:
    m = geo.model
    offs = lane_offset(geo)
    up = SPAWN_HEIGHT_M * WORLD_UP
    nodes: list[Dummy] = []
    spawns: dict[str, tuple[float, float]] = {}

    def spawn(name: str, s: float, lateral: float) -> None:
        pos, fwd, left = m.at(s)
        nodes.append(spawn_dummy(name, pos + lateral * left + up, fwd))
        spawns[name] = (s, lateral)

    def lanes_at(s: float) -> tuple[float, float]:
        return _start_lanes(geo, offs, s)

    # Grid: a start slot per pit box (at least 2), side by side in rows every 7 m from 6 m
    # behind A (the first car of a row on the driving lane), the pits in pairs behind them and
    # the hotlap start behind those (`grid_length_m`; prepare_geometry sized the run-up). On a
    # loop "behind A" is the end of the lap, and the hotlap start is HOTLAP_BEFORE_M back.
    starts, pit_rows, hot = _grid(options.pits)
    if geo.closed:
        lap = geo.length_m
        if hot + GRID_GAP_M > lap / 2:
            raise ValueError(
                f"the loop ({lap:.0f} m) is too short for {options.pits} pit boxes; make it "
                "longer or use fewer pits"
            )
        hot = max(hot, min(HOTLAP_BEFORE_M, lap / 2))
    hot_s = m.wrap(geo.s_a - hot)
    if hot_s < 3.0 and not geo.closed:
        raise ValueError("run_up_m is too short for the spawn grid; increase it or use fewer pits")
    n_starts = 2 * len(starts)
    for prefix, count, rows in (("AC_START", n_starts, starts), ("AC_PIT", options.pits, pit_rows)):
        for n in range(count):
            s = m.wrap(geo.s_a - rows[n // 2])
            d, o = lanes_at(s)
            spawn(f"{prefix}_{n}", s, d if n % 2 == 0 else o)
    spawn("AC_HOTLAP_START_0", hot_s, lanes_at(hot_s)[0])

    gates: dict[str, float]
    if geo.closed:
        # A lap: AC_TIME_0 is the start/finish line, AC_TIME_1/2 split it in thirds.
        gates = {f"AC_TIME_{k}": geo.s_a + k * geo.length_m / 3.0 for k in range(3)}
    else:
        splits = min(max(int(options.splits), 0), MAX_SPLITS)
        if splits != options.splits:
            warnings.warn(
                f"{options.splits} splits asked; A->B tracks get at most {MAX_SPLITS}",
                stacklevel=2,
            )
        gates = {"AC_AB_START": geo.s_a, "AC_AB_FINISH": geo.s_b}
        for k in range(splits):
            gates[f"AC_TIME_{k}"] = geo.s_a + (k + 1) * geo.length_m / (splits + 1)
    for prefix, s in gates.items():
        pos, fwd, left = m.at(s)
        reach = m.interp(m.half_width, s) + GATE_EXTRA_M
        nodes += gate_dummies(prefix, pos, fwd, left, reach, GATE_HEIGHT_M)
    return _Dummies(nodes, spawns, gates)


def _touge_data(geo: TrackGeometry, dummies: _Dummies, track_id: str) -> dict:
    """data/acmg_touge.json for the Touge Battle New Mode (A->B tracks only): the A and B
    gates, the side-by-side grid (`AC_START_0` on the driving lane, `AC_START_1` beside it)
    and the chase start (both on the driving lane, `TOUGE_CHASE_GAP_M` apart). Positions are
    AC world coordinates (x east, y up, z south) in metres, spawns `SPAWN_HEIGHT_M` above the
    road like the dummies."""
    m = geo.model

    def vec(v: np.ndarray, nd: int) -> list[float]:
        return [round(float(x), nd) + 0.0 for x in v]  # + 0.0: no "-0.0" in the file

    def pose(s: float, lateral: float) -> dict:
        pos, fwd, left = m.at(s)
        return {
            "position": vec(pos + lateral * left + SPAWN_HEIGHT_M * WORLD_UP, 3),
            "forward": vec(fwd, 5),
        }

    def gate(s: float) -> dict:
        pos, fwd, left = m.at(s)
        hw = m.interp(m.half_width, s)
        return {
            "centre": vec(pos, 3),
            "forward": vec(fwd, 5),
            "left": vec(left, 5),
            "half_width_m": round(hw, 2),
            "reach_m": round(hw + GATE_EXTRA_M, 2),
        }

    grid = []
    for name in ("AC_START_0", "AC_START_1"):
        s, lateral = dummies.spawns[name]
        grid.append({"name": name} | pose(s, lateral))
    s_lead = dummies.spawns["AC_START_0"][0]
    s_chase = s_lead - TOUGE_CHASE_GAP_M
    offs = lane_offset(geo)
    return {
        "format": 1,
        "about": "Touge Battle mode data (Assetto Corsa Map Generator, csp/new-modes/"
        "acmg-touge). AC world coordinates: x east, y up, z south, metres.",
        "track_id": track_id,
        "length_m": round(geo.length_m, 1),
        "driving_side": geo.driving_side,
        "start_gate": gate(geo.s_a),
        "finish_gate": gate(geo.s_b),
        "run_off_m": round(float(m.s[-1]) - geo.s_b, 1),
        "grid": grid,
        "chase": {
            "leader": pose(s_lead, _start_lanes(geo, offs, s_lead)[0]),
            "chaser": pose(s_chase, _start_lanes(geo, offs, s_chase)[0]),
        },
    }


def _nav_file(geo: TrackGeometry, osm_net, sc: _Scenery, places: Places | None, data_dir: Path):
    """data/acmg_nav.json for the GPS app (`driftmaps.nav_export`); a failure is only logged."""
    from driftmaps import nav_export

    try:
        ways = {w.id: w.tags for w in osm_net.ways} if osm_net is not None else {}
        named = nav_export.nav_places(
            geo.model, geo.s_a, geo.s_b, geo.closed, places, lambda p: _xz(geo.projection, p)
        )
        nav = nav_export.build_nav(
            geo.model, geo.way_id, {**ways, **geo.route.ways}, geo.oneway, sc.network,
            driving_side=geo.driving_side, places=named,
        )  # fmt: skip
        nav_export.write_nav(data_dir / nav_export.NAV_FILE, nav)
    except Exception:
        logging.getLogger(__name__).warning("no road network for the GPS app", exc_info=True)


def _ai_line(geo: TrackGeometry, options: BuildOptions) -> tuple[AiLine, slice]:
    m = geo.model
    if geo.closed:  # the whole lap, starting on the start/finish line
        offs = lane_offset(geo)
        hw = m.half_width
        ai = build_ai_line(
            m.centre + offs[:, None] * m.left,
            hw - offs,
            hw + offs,
            closed=True,
            surface_normals=m.up,
            with_grid=True,
        )
        return ai, slice(0, len(m))
    s_end = min(geo.s_b + options.ai_past_b_m, m.s[-1] - 5.0)
    i0 = m.index_at(2.0)
    i1 = m.index_at(s_end)
    sl = slice(i0, i1 + 1)
    offs = lane_offset(geo)[sl]
    hw = m.half_width[sl]
    pts = m.centre[sl] + offs[:, None] * m.left[sl]
    ai = build_ai_line(
        pts,
        hw - offs,
        hw + offs,
        closed=False,
        surface_normals=m.up[sl],
        start_speed_mps=0.0,
        end_speed_mps=0.0,
        with_grid=True,
    )
    return ai, sl


# --------------------------------------------------------------------------------------------
# Textures and the KN5
# --------------------------------------------------------------------------------------------


def _dirt_texture(size: int = 256):
    img = np.asarray(surface_textures.crushed_stone(size), np.float32)
    tint = np.array([1.0, 0.86, 0.68], np.float32)
    return Image.fromarray(np.clip(img * tint * 0.85, 0, 255).astype(np.uint8))


_IMAGES = {
    # The ground (ac.surface_textures): asphalt by age, shoulders, curb and gutter, concrete.
    "asphalt": lambda: surface_textures.asphalt("worn"),
    "asphalt_new": lambda: surface_textures.asphalt("new"),
    "asphalt_old": lambda: surface_textures.asphalt("old"),
    "road_tar": lambda: solid_texture((97, 96, 93), 16),  # sealed cracks
    "gravel": surface_textures.crushed_stone,
    "shoulder": surface_textures.shoulder,
    "curb": surface_textures.curb,
    "walk": surface_textures.walk,
    "concrete_flat": surface_textures.flat_concrete,
    "grass": surface_textures.lawn,
    "dirt": _dirt_texture,
    "paint_white": lambda: solid_texture((235, 235, 230), 16),
    "paint_yellow": lambda: solid_texture((235, 180, 20), 16),
    "paint_green": lambda: solid_texture((96, 160, 104), 16),
    "paint_brick": surface_textures.brick_walk,
    "paint_rainbow": surface_textures.rainbow_walk,
    "wall_hidden": lambda: solid_texture((255, 0, 255), 16),
    "concrete": concrete_texture,  # bridges, parapets, jersey barriers, walls
    "steel": steel_texture,  # W-beam guardrails, steel bridge rails
    "pavers": pavers_texture,  # roundabout truck aprons
}


def _texture_name(stem: str, ext: str) -> str:
    """The big ground textures are always DDS, like the atlases: a third of the size of the PNG,
    an eighth of the video memory, and our own mipmaps."""
    return stem + (".dds" if stem.startswith(("asphalt", "shoulder")) else ext)


@functools.cache
def _texture_data(name: str) -> bytes:
    stem = name.rsplit(".", 1)[0]
    return saved(f"ground {name}", lambda: kn5_texture(name, _IMAGES[stem](), "BC1").data)


def _texture(name: str) -> Texture:
    return Texture(name=name, data=_texture_data(name))


# The scenery atlases take seconds to paint and never change: one copy per process. Always DDS:
# the tree atlas needs its coverage-preserving alpha mips (scenery.md §4.1, §6).
TREE_ATLAS = "dm_trees.dds"
BUILDING_ATLAS = "dm_buildings.dds"


@functools.cache
def _atlas(name: str, wall_px: int = 1024) -> Texture:
    if name == TREE_ATLAS:
        return Texture(name, saved(f"trees {name}", lambda: tree_atlas_texture(name).data))
    return Texture(name, saved(f"walls {name} {wall_px}",
                               lambda: building_atlas_texture(name, wall_px).data))  # fmt: skip


def paint_ahead(cache_dir: Path | None, detail: str = "normal") -> None:
    """Paint and save the textures every track has (`ac.saved`), before a build needs them."""
    keep_in(cache_dir)
    for stem in _IMAGES:
        _texture(_texture_name(stem, ".png"))
    _atlas(TREE_ATLAS)
    _atlas(BUILDING_ATLAS, detail_levels.wall_texture_px(detail))
    roadside_texture()


FURNITURE_ATLAS = "dm_furniture.dds"  # signs, poles, lights (BC1; street names drawn per track)


def _furniture_material(name: str, texture: str, *, bright: bool, scene: Scene) -> int:
    """Index of a furniture material on the atlas (sign faces `bright`: they are retro-
    reflective in real life, so they never sink into shade)."""
    for i, mat in enumerate(scene.materials):
        if mat.name == name:
            return i
    scene.materials.append(ks_per_pixel(name, texture, bright=bright))
    return len(scene.materials) - 1


def _tiles(terrain: Terrain, select: np.ndarray, tile_m: float) -> list[np.ndarray]:
    keys = tile_keys(terrain, select, tile_m)
    idx = np.flatnonzero(select)
    if len(idx) == 0:
        return []
    k = keys[idx]
    order = np.lexsort((k[:, 1], k[:, 0]))
    idx, k = idx[order], k[order]
    bounds = np.flatnonzero(np.any(np.diff(k, axis=0) != 0, axis=1)) + 1
    return np.split(idx, bounds)


def _add_split(
    scene: Scene,
    data: MeshData | None,
    name: str,
    material: int,
    counts: dict,
    key: str,
    **flags,
) -> None:
    if data is None:
        return
    pieces = split(data)
    for p, piece in enumerate(pieces):
        scene.mesh(piece, name if len(pieces) == 1 else f"{name}_{p}", material, **flags)
        counts[key] = counts.get(key, 0) + piece.vertex_count


# The route's urban section meshes: (RoadMeshes.urban key, KN5 name prefix, material).
_URBAN_MESHES = (
    ("curb", "1KERB_c", "curb"),
    ("boulevard", "1GRASS_blvd_c", "grass"),
    ("sidewalk", "1ROAD_walk_c", "walk"),
    ("path", "1ROAD_path_c", "road"),
    ("front", "1ROAD_front_c", "walk"),
    ("apron", "1ROAD_apron_c", "concrete_flat"),
)
_NETWORK_PREFIXES = tuple(sorted({prefix for prefix, *_ in NETWORK_MATERIALS.values()}))


def _aerial_dds(tile) -> tuple[bytes, bytes | None]:
    """A tile's photo and its detail mask, compressed."""
    mask = tile.mask
    return (encode_dds(Image.fromarray(tile.rgb, "RGB"), "BC1", True),
            None if mask is None else encode_dds(
                Image.fromarray(mask[..., :3], "RGB"), "BC1", True, srgb=False))  # fmt: skip


def _aerial_material(scene: Scene, name: str, tile, detail: bool, dds: tuple) -> int:
    """The material of one aerial tile, compressed as `dds` (`_aerial_dds`): `ksMultilayer`
    (photo + masked detail) or plain
    `ksPerPixel` (`geometry.aerial_ground` module notes)."""
    tex = f"{name}.dds"
    scene.textures[tex] = Texture(tex, dds[0])
    if not (detail and tile.mask is not None):
        scene.materials.append(ks_per_pixel(name, tex))
        return len(scene.materials) - 1
    mask = f"{name}_m.dds"
    scene.textures[mask] = Texture(mask, dds[1])
    for d in ("grass", "dirt", "gravel"):
        if f"dm_detail_{d}.dds" not in scene.textures:
            scene.textures[f"dm_detail_{d}.dds"] = Texture(f"dm_detail_{d}.dds", saved(
                f"detail {d}", lambda d=d: encode_dds(detail_textures()[d], "BC1", True)
            ))  # fmt: skip
    mult = {k: tile.size / v for k, v in AERIAL_DETAIL_M.items()}
    scene.materials.append(
        Material(
            name=name,
            shader="ksMultilayer",
            properties=[
                MaterialProperty("ksAmbient", a=0.45),
                MaterialProperty("ksDiffuse", a=0.6),
                MaterialProperty("ksSpecular", a=0.05),
                MaterialProperty("ksSpecularEXP", a=10.0),
                MaterialProperty("ksEmissive", c=(0.0, 0.0, 0.0)),
                MaterialProperty("ksAlphaRef", a=0.0),
                MaterialProperty("magicMult", a=2.0),
                MaterialProperty("multR", a=mult["grass"]),
                MaterialProperty("multG", a=mult["dirt"]),
                MaterialProperty("multB", a=mult["gravel"]),
                MaterialProperty("multA", a=1.0),
            ],
            textures=[
                TextureMapping("txDiffuse", 0, tex),
                TextureMapping("txMask", 1, mask),
                TextureMapping("txDetailR", 2, "dm_detail_grass.dds"),
                TextureMapping("txDetailG", 3, "dm_detail_dirt.dds"),
                TextureMapping("txDetailB", 4, "dm_detail_gravel.dds"),
                TextureMapping("txDetailA", 5, "dm_detail_gravel.dds"),
            ],
        )
    )
    return len(scene.materials) - 1


def _drape_meshes(scene: Scene, terrain: Terrain, drape: DrapePlan, mats: dict, counts: dict):
    """The terrain as aerial photo tiles: physical near bands keep their `1GRASS_t` /
    `1DIRT_t` names by slope (physics unchanged), the far band is visual only; a tile without
    imagery keeps the painted grass or dirt. Returns tile number -> material index."""
    used: dict[int, int] = {}
    shared: dict[int, int] = {}  # free roam: one photo under two tiles, one material
    photos = {id(t.rgb): t for t in reversed(drape.tiles) if t.rgb is not None}
    packed = dict(zip(photos, on_threads(_aerial_dds, photos.values()), strict=True))
    for n, tile in enumerate(drape.tiles):
        far = tile.band == "C"
        flags = {"cast_shadows": False, "lod_out": FAR_LOD_OUT_M} if far else {}
        key = "terrain_far" if far else "terrain_near"
        mat = None
        if tile.rgb is not None:
            mat = shared.get(id(tile.rgb))
            if mat is None:
                detail = not far or tile.mask is not None
                mat = _aerial_material(scene, f"dm_aer{tile.band}{n:03d}", tile, detail,
                                       packed.pop(id(tile.rgb)))  # fmt: skip
                shared[id(tile.rgb)] = mat
            used[n] = mat
        for dirt in (False, True):
            sel = tile.triangles[terrain.dirt[tile.triangles] == dirt]
            if not len(sel):
                continue
            mask = np.zeros(len(terrain.triangles), bool)
            mask[sel] = True
            data = terrain.mesh(mask)
            if data is None:
                continue
            if mat is not None:
                data = dataclasses.replace(data, uvs=tile_uvs(tile, data.positions))
            base = ("far_dirt_t" if dirt else "far_grass_t") if far else (
                "1DIRT_t" if dirt else "1GRASS_t")  # fmt: skip
            m_id = mat if mat is not None else mats["dirt" if dirt else "grass"]
            _add_split(scene, data, f"{base}{tile.band}{n:03d}", m_id, counts, key, **flags)
    return used


def _step_faces(roads: RoadMeshes, terrain: Terrain, sc: _Scenery) -> list[ScenePiece]:
    """Vertical faces where the ground's surfaces meet at different heights
    (`geometry.seams`), batched like the road network's meshes."""
    groups: dict[str, list[MeshData]] = {"step_concrete": [], "step_grass": []}
    groups["step_concrete"] += [m for m in roads.road if m is not None]
    groups["step_grass"] += [m for m in roads.gravel if m is not None]
    for key, prefix, _ in _URBAN_MESHES:
        group = "step_grass" if prefix.startswith("1GRASS") else "step_concrete"
        groups[group] += [m for m in roads.urban.get(key, ()) if m is not None]
    for p in sc.pieces:
        if p.name.startswith(("1ROAD_", "1KERB_")):
            groups["step_concrete"].append(p.mesh)
        elif p.name.startswith(("1GRASS_", "1GRAVEL_")):
            groups["step_grass"].append(p.mesh)
    passive = [terrain.positions[terrain.triangles[terrain.near]]]
    batch = Batcher()
    for key, mesh in step_faces(groups, passive).items():
        cell = np.floor(mesh.positions[mesh.indices[::6]][:, [0, 2]] / batch.cell_m)
        quads = mesh.positions.reshape(-1, 4, 3)
        for c in np.unique(cell, axis=0):
            k = np.flatnonzero((cell == c).all(axis=1))
            v = (4 * k[:, None] + np.arange(4)).reshape(-1)
            idx = (4 * np.arange(len(k))[:, None] + [0, 1, 2, 0, 2, 3]).reshape(-1)
            batch.add(key, MeshData(quads[k].reshape(-1, 3), mesh.normals[v], mesh.uvs[v],
                                    mesh.tangents[v], idx))  # fmt: skip
    return batch.pieces()


def _assemble_kn5(
    track_id: str,
    roads: RoadMeshes,
    terrain: Terrain,
    walls: list[MeshData],
    dummies: list[Dummy],
    ext: str,
    scenery: _Scenery | None = None,
    ground: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[Kn5, dict[str, int], dict[str, object]]:
    """The track's one KN5: road, terrain, hidden walls, then the scenery (bridges, barriers,
    buildings, trees) and the dummies. Returns it with vertex counts per category and the
    tree/building statistics."""
    scene = Scene(track_id, _texture)
    mats = {
        name: scene.material(name, _texture_name(tex, ext))
        for name, tex in (
            ("road", "asphalt"),
            ("gravel", "gravel"),
            ("grass", "grass"),
            ("dirt", "dirt"),
            ("paint_white", "paint_white"),
            ("paint_yellow", "paint_yellow"),
            ("wall_hidden", "wall_hidden"),
            ("concrete", "concrete"),
            ("shoulder", "shoulder"),
            ("curb", "curb"),
            ("walk", "walk"),
            ("concrete_flat", "concrete_flat"),
        )
    }
    look = scenery.look if scenery is not None else None
    grass: list[tuple[str, MeshData | None, str]] = []  # curbside grass: after the photo tiles
    counts: dict[str, int] = {}
    for k, mesh in enumerate(roads.road):
        parts = look.road(mesh) if look is not None else [("road", "asphalt", "", mesh)]
        for mat, tex, tag, part in parts:
            mat_id = scene.material(mat, _texture_name(tex, ext))
            _add_split(scene, part, f"1ROAD_c{k:03d}{tag}", mat_id, counts, "road")
    for k, mesh in enumerate(roads.gravel):
        _add_split(scene, mesh, f"1GRAVEL_c{k:03d}", mats["shoulder"], counts, "gravel")
    for key, prefix, mat in _URBAN_MESHES:  # the urban section (geometry.streetscape)
        for k, mesh in enumerate(roads.urban.get(key, ())):
            if mat == "grass" and look is not None:
                grass.append((f"{prefix}{k:03d}", mesh, "urban"))
                continue
            _add_split(scene, mesh, f"{prefix}{k:03d}", mats[mat], counts, "urban")
    for k, (w, y) in enumerate(zip(roads.paint_white, roads.paint_yellow, strict=True)):
        _add_split(
            scene, w, f"paint_white_c{k:03d}", mats["paint_white"], counts, "paint", **DECAL_FLAGS
        )
        _add_split(
            scene, y, f"paint_yellow_c{k:03d}", mats["paint_yellow"], counts, "paint", **DECAL_FLAGS
        )
    for k, mesh in enumerate(roads.paint_green):
        if mesh is not None:
            mat_id = scene.material("paint_green", _texture_name("paint_green", ext))
            _add_split(scene, mesh, f"paint_green_c{k:03d}", mat_id, counts, "paint", **DECAL_FLAGS)
    groups = (
        ("1GRASS_t", terrain.near & ~terrain.dirt, "grass", 200.0, {}),
        ("1DIRT_t", terrain.near & terrain.dirt, "dirt", 200.0, {}),
        (
            "far_grass_t",
            ~terrain.near & ~terrain.dirt,
            "grass",
            600.0,
            {"cast_shadows": False, "lod_out": FAR_LOD_OUT_M},
        ),
        (
            "far_dirt_t",
            ~terrain.near & terrain.dirt,
            "dirt",
            600.0,
            {"cast_shadows": False, "lod_out": FAR_LOD_OUT_M},
        ),
    )
    drape = scenery.drape if scenery is not None else None
    drape_mats: dict[int, int] = {}
    if drape is not None:
        groups = ()
        drape_mats = _drape_meshes(scene, terrain, drape, mats, counts)
    for prefix, select, mat, tile_m, flags in groups:
        key = "terrain_near" if prefix[0] == "1" else "terrain_far"
        for k, tris in enumerate(_tiles(terrain, select, tile_m)):
            mask = np.zeros(len(terrain.triangles), bool)
            mask[tris] = True
            _add_split(
                scene, terrain.mesh(mask), f"{prefix}{k:03d}", mats[mat], counts, key, **flags
            )
    for k, mesh in enumerate(walls):
        _add_split(
            scene,
            mesh,
            f"1WALL_c{k:03d}",
            mats["wall_hidden"],
            counts,
            "walls",
            **HIDDEN_WALL_FLAGS,
        )
    extra: dict[str, object] = {"trees": TreeStats(), "buildings": BuildingStats()}
    if scenery is not None:
        pieces = scenery.pieces
        if look is not None:
            pieces = [q for p in pieces for q in look.pieces(p)]
        for piece in pieces:
            if piece.material == "grass" and look is not None:
                grass.append((piece.name, piece.mesh, "network"))
                continue
            if piece.name.startswith(_NETWORK_PREFIXES) or "_dw" in piece.name:
                key = "network"
            elif piece.physical:
                key = "scenery_collision"
            elif piece.name.startswith("bridge"):
                key = "bridges"
            else:
                key = "barriers"
            mat = scene.material(piece.material, _texture_name(piece.texture, ext))
            _add_split(scene, piece.mesh, piece.name, mat, counts, key, **piece.flags)
        for name, mesh, key in grass:
            for tile, part in look.lawn.split(mesh) if look.lawn is not None else [(None, mesh)]:
                photo = None if tile is None else drape_mats.get(tile)
                mat = mats["grass"] if photo is None else photo
                _add_split(scene, part, name + (f"_a{tile:03d}" if photo is not None else ""),
                           mat, counts, key)  # fmt: skip
        if scenery.buildings:
            scene.textures.setdefault(BUILDING_ATLAS, _atlas(BUILDING_ATLAS, scenery.wall_px))
            plain = scenery.buildings
            if scenery.details is not None:  # detailed models (geometry.detail)
                plain = scenery.details.plain_buildings(plain)
            stats = building_scene(scene, plain, texture_format="dds")
            add_storefronts(scene, plain)  # sign bands, rooftop units (geometry.storefronts)
            add_facades(scene, plain)  # shop fronts, awnings, bare walls (geometry.facades)
            counts["buildings"] = stats.vertices
            extra["buildings"] = stats
        if scenery.furniture_meshes:
            tex = FURNITURE_ATLAS
            scene.textures.setdefault(tex, furniture_atlas_texture(tex, scenery.furniture_names))
            fmats = {
                "furniture": _furniture_material("dm_furniture", tex, bright=False, scene=scene),
                "signs": _furniture_material("dm_signs", tex, bright=True, scene=scene),
                "hidden": mats["wall_hidden"],
            }
            for fm in scenery.furniture_meshes:
                key = "scenery_collision" if fm.material == "hidden" else "furniture"
                _add_split(scene, fm.mesh, fm.name, fmats[fm.material], counts, key, **fm.flags)
        if scenery.places is not None:  # recognized places (geometry.places)

            def add(mesh, name, material, key, **flags):
                _add_split(scene, mesh, name, material, counts, key, **flags)

            add_places(scene, scenery.places, ext, add)
        if scenery.open_ground is not None:  # paths, golf, pools (geometry.open_ground)

            def add_ground(mesh, name, material, key, **flags):
                _add_split(scene, mesh, name, material, counts, key, **flags)

            add_open_ground(scene, scenery.open_ground, ext, add_ground)
        if scenery.details is not None:  # detailed models (geometry.detail)

            def add_model(mesh, name, material, key, **flags):
                _add_split(scene, mesh, name, material, counts, key, **flags)

            scenery.details.add(scene, mats["wall_hidden"], add_model)
        if scenery.harbour is not None:  # geometry.harbour

            def add_harbour(mesh, name, material, key, **flags):
                _add_split(scene, mesh, name, material, counts, key, **flags)

            scenery.harbour.add(scene, mats["wall_hidden"], add_harbour)
        if scenery.parked is not None:  # geometry.parked_cars

            def add_car(mesh, name, material, key, **flags):
                _add_split(scene, mesh, name, material, counts, key, **flags)

            scenery.parked.add(scene, mats["wall_hidden"], add_car)
        if scenery.roadside is not None:  # fences, long grass ... (geometry.roadside)

            def add_side(mesh, name, material, key, **flags):
                _add_split(scene, mesh, name, material, counts, key, **flags)

            scenery.roadside.plan.stats |= add_roadside(
                scene, scenery.roadside.plan, mats["wall_hidden"], add_side)  # fmt: skip
        if scenery.landmarks is not None:  # railways, towers ... (geometry.landmarks)

            def add_mark(mesh, name, material, key, **flags):
                _add_split(scene, mesh, name, material, counts, key, **flags)

            add_landmarks(scene, scenery.landmarks, mats["wall_hidden"], add_mark, ext)
        if scenery.trees is not None and len(scenery.trees) and ground is not None:
            scene.textures.setdefault(TREE_ATLAS, _atlas(TREE_ATLAS))
            stats = tree_scene(scene, scenery.trees, ground, texture_format="dds")
            counts["trees"] = stats.vertices
            extra["trees"] = stats
        for name, mesh in scenery.trunk_walls:  # geometry.street_trees
            _add_split(scene, mesh, name, mats["wall_hidden"], counts, "scenery_collision",
                       is_renderable=False, cast_shadows=False)  # fmt: skip
    scene.add(*dummies)
    return scene.kn5(), counts, extra


# --------------------------------------------------------------------------------------------
# Scenery: bridges, guardrails, buildings, trees (scenery.md §7)
# --------------------------------------------------------------------------------------------

# Tree trunks stay this far outside the hidden walls' corridor (road + shoulder + verge), so a
# car can never reach a tree card, which has no collision (scenery.md §4.1).
TREE_WALL_MARGIN_M = 0.5
DECK_TOLERANCE_M = 0.05  # terrain grazing a deck by less than this is not reported
APPROACH_RAIL_M = 20.0  # opt-in rails on both sides this far before and after each bridge
BUILDINGS_AROUND_M = 300.0  # buildings drawn this close to the road (BuildingOptions)
BUILDINGS_FETCH_M = 400.0  # footprints fetched this far: the far trees keep off them too
log = logging.getLogger(__name__)
_DATA_ERRORS = (OverpassError, SourceUnavailable, OSError, urllib.error.URLError, EOFError)


@dataclass
class _Scenery:
    """What the scenery step made, for the KN5, the debug images, the stats and credits."""

    pieces: list[ScenePiece] = field(default_factory=list)  # bridges + barriers
    plans: list[BridgePlan] = field(default_factory=list)
    spans: list[BarrierSpan] = field(default_factory=list)  # roadside barriers built
    trees: TreeSet | None = None
    street: dict | None = None  # `street_plan`: its streets and surface, and counts
    trunk_walls: list[tuple[str, MeshData]] = field(default_factory=list)  # `street_trees`
    buildings: list[Building] = field(default_factory=list)
    footprints: BuildingFootprints | None = None
    building_report: dict[str, int] = field(default_factory=dict)  # place_buildings' counts
    attributions: list[str] = field(default_factory=list)
    osm_barriers: int = 0
    osm_barrier_ways: list[OsmBarrier] = field(default_factory=list)  # matched to the road
    footprints_masked: bool = False  # every fetched footprint kept trees off (tree mask)
    user_spans: int = 0
    warrant_spans: int = 0
    warrant_report: list[dict] = field(default_factory=list)  # data/guardrails_auto.json
    warrant_hazards: list[Hazard] = field(default_factory=list)
    user_file: Path | None = None
    user_bytes: bytes = b""  # the user file as read, rewritten after the folder is cleared
    deck_intrusion_m: float = 0.0
    terrain_clamped: int = 0
    terrain_dropped: int = 0  # terrain triangles removed from under bridge decks
    ground: Callable[[np.ndarray], np.ndarray] | None = field(default=None, repr=False)
    furniture: FurniturePlan | None = None
    furniture_meshes: list[FurnitureMesh] = field(default_factory=list)
    furniture_names: tuple[str, ...] = ()  # street name blades on the atlas
    street_features: StreetFeatures | None = None  # OSM nodes / lines fetched (geojson)
    network: RoadNetwork | None = field(default=None, repr=False)  # side roads, junctions ...
    street_items: list[StreetItem] = field(default_factory=list)  # signs, mailboxes ...
    drape: DrapePlan | None = field(default=None, repr=False)  # aerial photo terrain tiles
    aerial: dict[str, object] = field(default_factory=dict)  # its stats
    lidar: dict[str, object] = field(default_factory=dict)  # lidar detail stats
    places: PlacesBuild | None = field(default=None, repr=False)  # recognized places
    lot_lanes: Sequence[plaza.Lane] = field(default=(), repr=False)  # through parking lots
    water: WaterPlan = field(default_factory=WaterPlan, repr=False)  # geometry.water
    open_ground: OpenGroundBuild | None = field(default=None, repr=False)  # paths, golf, pools
    look: SurfaceLook | None = field(default=None, repr=False)  # geometry.surface_look
    details: DetailScene | None = field(default=None, repr=False)  # detailed models
    wall_px: int = 1024  # the houses' texture (driftmaps.detail)
    parked: parked_cars.ParkedCars | None = field(default=None, repr=False)
    harbour: harbours.Harbour | None = field(default=None, repr=False)  # docks and boats
    roadside: RoadsideStage | None = field(default=None, repr=False)  # geometry.roadside
    marks: Landmarks | None = field(default=None, repr=False)  # geo.landmarks
    landmarks: LandmarksBuild | None = field(default=None, repr=False)  # geometry.landmarks


def _ground_fn(terrain: Terrain, road_height: Callable[[np.ndarray], np.ndarray],
               decks: Sequence[WaterDeck] = ()):  # fmt: skip
    """The visible terrain height under XZ points; the road height where there is none, and on
    the streets' bridges over water (`decks`)."""
    over = _union_all([d.polygon.buffer(0.5) for d in decks]) if decks else None

    def ground(xz: np.ndarray) -> np.ndarray:
        h = terrain.height_at(xz)
        bad = ~np.isfinite(h)
        if over is not None:
            bad |= shapely.intersects_xy(over, np.asarray(xz, np.float64).reshape(-1, 2))
        if bad.any():
            h[bad] = road_height(np.asarray(xz, np.float64).reshape(-1, 2)[bad])
        return h

    return ground


def _route_lonlat(geo: TrackGeometry, step: int = 5, wide: bool = False) -> np.ndarray:
    """The built centreline (with run-up and run-off) as (N, 2) lon/lat, every `step` m."""
    if geo.area is not None:  # free roam: a line sweeping the whole area
        return geo.area.lonlat(wide)
    c = (geo.model.centre if geo.query_centre is None else geo.query_centre)[::step]
    lon, lat = geo.projection.to_lonlat(c[:, 0], -c[:, 2])
    return np.stack([np.asarray(lon), np.asarray(lat)], axis=1)


# --------------------------------------------------------------------------------------------
# The road network: side roads, junctions, roundabouts (geometry.network)
# --------------------------------------------------------------------------------------------


WATER_PHOTOS_S = 90.0  # longest wait for the photos of creeks and shores
WATER_FINE_M = 600.0  # water levels this near the route are read from the fine elevation data
NETWORK_MISSING_WARNING = (
    "No side roads, junctions, roundabouts or cul-de-sacs: the road data around the route "
    "could not be downloaded ({reason}). Check the internet connection (or download the "
    "region's roads in the app) and build again."
)
PLACE_PHOTOS_S = 240.0  # longest wait for the photos of fields, lots and ponds
SLOW_PHOTOS = "aerial photos were slow to download"
_ALERT_PREFIXES = (NETWORK_MISSING_WARNING[:40], "CSP graphics failed", SLOW_PHOTOS)
TILE_NETWORK_PAD_M = 40.0  # tiles are taken this much beyond the network radius


def _network_from_tiles(route: Route, options: BuildOptions) -> tuple[NetworkData | None, str]:
    """The roads around the route from the app's z14 road tiles (`app.tiles`): the cached
    ones, the rest downloaded by the tile store (its own small Overpass queries, mirrors
    raced). Tagged nodes are unknown then: rules decide turning circles and stops.
    Returns (the network or None, what went wrong)."""
    from driftmaps.app.tiles import TileStore

    line = route.polyline(step_m=5.0).lonlat
    radius = options.network_options.radius_m + TILE_NETWORK_PAD_M
    store = TileStore(Path(options.cache_dir or default_cache_dir()))
    try:
        osm, error = store.along(line, radius, offline=options.offline)
    except (*_DATA_ERRORS, ValueError) as e:
        return None, _short(e)
    if not osm.ways:
        return None, error or "no roads in the map tiles"
    proj = LocalProjection(float(line[0, 1]), float(line[0, 0]))
    path = shapely.LineString(proj.to_xy(line)) if len(line) >= 2 else shapely.Point(0, 0)
    lines = [shapely.LineString(proj.to_xy(w.lonlat)) for w in osm.ways]
    near = shapely.dwithin(path, lines, radius)
    ways = tuple(w for w, k in zip(osm.ways, near.tolist(), strict=True) if k)
    if error:  # some tiles missing: the network is partial, but better than none
        warnings.warn(f"part of the road network is missing ({error})", stacklevel=3)
    return NetworkData(ways, (), osm.osm_base, nodes_known=False), ""


def _fetch_network(route: Route, options: BuildOptions) -> NetworkData | None:
    """The OSM highways and tagged highway nodes around the route: `options.osm_network`, else
    the region database / cache / Overpass, else the app's z14 road tiles (cached or fetched
    tile by tile), else the route's own cached routing corridor. Never silently None: a
    missing network is a warning (`NETWORK_MISSING_WARNING`) the app shows."""
    if options.osm_network is not None:
        return options.osm_network
    try:
        return fetch_network(
            route.polyline(step_m=5.0).lonlat,
            around_m=options.network_options.radius_m,
            cache_dir=options.cache_dir,
            offline=options.offline,
        )
    except _DATA_ERRORS as e:
        reason = _short(e)
    net, why = _network_from_tiles(route, options)
    if net is not None:
        warnings.warn(
            f"road network from the map tiles (Overpass: {reason}); stop signs and "
            "cul-de-sacs follow the rules",
            stacklevel=2,
        )
        return net
    if route.cache_key and not route.cache_key.startswith("tiles-"):
        cached = load_cached(Path(options.cache_dir or default_cache_dir()), route.cache_key)
        if cached is not None:
            return NetworkData(cached.ways, (), cached.osm_base, nodes_known=False)
    warnings.warn(NETWORK_MISSING_WARNING.format(reason=f"{reason}; {why}"), stacklevel=2)
    return None


def _urban_context(
    geo: TrackGeometry, osm: NetworkData | None, sidewalks: Sequence[np.ndarray] = ()
) -> UrbanContext:
    """Urban or rural for the route and its side roads (`geometry.streetscape`)."""
    streets = [(_xz(geo.projection, w.lonlat), w.tags) for w in (osm.ways if osm else ())]
    return UrbanContext(streets, sidewalks)


def _route_lanes(geo: TrackGeometry, ctx: UrbanContext, osm: NetworkData | None = None) -> None:
    """The route's urban flags, lane layout and painted lines (`geometry.lanes`; North
    American roads only, elsewhere the default lines stay)."""
    m, route = geo.model, geo.route
    if len(geo.way_id) != len(m):
        geo.urban = np.zeros(len(m), bool)
        return
    tags = [route.ways.get(int(w), {}) for w in geo.way_id.tolist()]
    geo.urban = ctx.urban(m.centre[:, [0, 2]], tags, m.half_width, m.s)
    if geo.region != "na":
        return
    dirs: dict[int, int] = {}
    for e in route.edges:
        dirs.setdefault(int(e.way), int(e.dir))
    cache: dict[tuple[int, bool], object] = {}
    ways = []
    for w, t, ow in zip(geo.way_id.tolist(), tags, np.asarray(geo.oneway).tolist(), strict=True):
        key = (int(w), ow < 0)
        if key not in cache:
            wl = way_lanes(t, dirs.get(int(w), 1) > 0)
            if ow < 0:  # driving against a one-way: its lanes run towards us
                wl = dataclasses.replace(wl, forward=0, backward=wl.forward, turn_forward=(),
                                         turn_backward=wl.turn_forward)  # fmt: skip
            cache[key] = wl
        ways.append(cache[key])
    geo.lane_layout = road_lanes(m.half_width, ways, right_hand=geo.driving_side == "right")
    geo.lane_layout = apply_layout(geo.lane_layout, geo.photo_fit)
    n = len(m)
    rule = paint_lines(
        m.s, geo.lane_layout, urban=geo.urban, highway=[t.get("highway", "") for t in tags],
        centre_ok=m.centre_line, edge_ok=np.ones(n, bool), oneway=np.asarray(geo.oneway),
        lined=np.array([line_tag(t) for t in tags]),
    )  # fmt: skip
    streets = _nodes_s(geo, _lesser_ways(osm))
    lines = tidy_lines(merge_lines(rule, geo.photo_fit), m.s, m.half_width, geo.urban,
                       np.asarray(geo.oneway), _nodes_s(geo), streets)  # fmt: skip
    geo.paint = keep_centre(lines, rule, m.s, streets)


LESSER_ROADS = frozenset({"service", "track", "footway", "cycleway", "path", "pedestrian"})


def _lesser_ways(osm: NetworkData | None) -> frozenset[int]:
    """The driveways, parking lots' entrances and paths among the OSM ways."""
    ways = osm.ways if osm is not None else ()
    return frozenset(int(w.id) for w in ways if w.tags.get("highway") in LESSER_ROADS)


def _nodes_s(geo: TrackGeometry, without: frozenset[int] = frozenset()) -> np.ndarray:
    """The stations where other roads (but for the ways `without`) meet the route."""
    m, route = geo.model, geo.route
    stubs = {int(k) for k, w, _ in route.stubs if int(w) not in without}
    pts = [route.nodes[n] for n in stubs if n in route.nodes]
    if not pts:
        return np.zeros(0)
    return m.s[cKDTree(m.centre[:, [0, 2]]).query(_xz(geo.projection, np.array(pts)))[1]]


def _clear_paint(geo: TrackGeometry, net: RoadNetwork) -> None:
    """The route's lines without what the network paints itself (a turn lane's line) or
    covers (a raised median)."""
    if not geo.paint:
        return
    m = geo.model
    xz, left = m.centre[:, [0, 2]], m.left[:, [0, 2]]
    geo.paint = clear_of_lines(geo.paint, xz, left, shapely.union_all(net.turn_lines))
    geo.paint = clear_of_islands(geo.paint, m.s, xz, left, shapely.union_all(net.islands))


def _sidewalk_lines(
    geo: TrackGeometry, options: BuildOptions
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Municipal sidewalk lines (AC XZ) within the network radius of the route, those of the
    asphalt multi-use paths, and their credit lines (`geo.sidewalks`; failing soft)."""
    if not options.municipal_sidewalks or geo.region != "na":
        return [], [], []
    names = ["oakville"] + (["burlington"] if "burlington" in options.municipal_buildings else [])
    ll = _route_lonlat(geo, step=20)
    pad = (options.network_options.radius_m + 60.0) / 111_320.0
    boxes = []
    for k in range(0, len(ll), 40):  # one box per ~800 m of road
        p = ll[k : k + 41]
        lat_pad = pad
        lon_pad = pad / max(np.cos(np.radians(float(p[:, 1].mean()))), 0.2)
        boxes.append(
            (float(p[:, 0].min() - lon_pad), float(p[:, 1].min() - lat_pad),
             float(p[:, 0].max() + lon_pad), float(p[:, 1].max() + lat_pad))
        )  # fmt: skip
    lines: list[np.ndarray] = []
    paths: list[np.ndarray] = []
    credits: list[str] = []
    for name in names:
        src = SIDEWALK_SOURCES[name]
        asphalt: list[np.ndarray] = []
        try:
            got = fetch_sidewalks(src, boxes, cache_dir=options.cache_dir,
                                  offline=options.offline, paths=asphalt)  # fmt: skip
        except (SourceError, *_DATA_ERRORS) as e:
            warnings.warn(f"{src.title} unavailable ({_short(e)}); OSM and rules decide the "
                          "sidewalks", stacklevel=2)  # fmt: skip
            continue
        if got or asphalt:
            lines += [_xz(geo.projection, g) for g in got]
            paths += [_xz(geo.projection, g) for g in asphalt]
            credits.append(src.attribution)
    return lines, paths, credits


def _route_section(geo: TrackGeometry, walks: SidewalkIndex | None) -> None:
    """The route's urban section (curb, boulevard, sidewalks; `geometry.streetscape`): where
    it is urban, its shoulders become the section."""
    m, route = geo.model, geo.route
    if geo.region != "na" or len(geo.urban) != len(m) or not geo.urban.any():
        return
    urban = geo.urban & ~m.bridge  # no section on bridge decks (their rails need the edge)
    if not urban.any():
        return
    tags = [route.ways.get(int(w), {}) for w in geo.way_id.tolist()]
    dirs: dict[int, int] = {}
    for e in route.edges:
        dirs.setdefault(int(e.way), int(e.dir))
    along = np.array([dirs.get(int(w), 1) > 0 for w in geo.way_id.tolist()])
    municipal = paths = shifts = None
    walk_w = np.array([sidewalk_width(t.get("highway", "")) for t in tags])
    if walks:
        # No far probe on a divided road's median side (the other carriageway's sidewalk).
        flow = np.asarray(geo.oneway) if len(geo.oneway) == len(m) else np.zeros(len(m))
        flow = flow if geo.driving_side == "right" else -flow
        far = (flow <= 0, flow >= 0)
        municipal = walks.sides(m.centre[:, [0, 2]], m.left[:, [0, 2]], m.half_width, far)
        paths = walks.path_sides(m.centre[:, [0, 2]], m.left[:, [0, 2]], m.half_width, m.s, far)
        shifts = walks.shifts(m.centre[:, [0, 2]], m.left[:, [0, 2]], m.half_width, m.s, walk_w,
                              far)  # fmt: skip
    left, right = walk_sides(tags, along, urban, municipal, m.s)
    geo.section = RouteSection(urban, left, right, walk_w, paths, m.s, shifts)
    m.shoulder = np.where(urban, geo.section.width(), m.shoulder)
    # A deck the sidewalk reaches is wide enough to carry it across (geometry.bridges).
    for s0, s1, on_left, on_right in deck_walks(m, geo.section.walk_left, geo.section.walk_right):
        if on_left or on_right:
            deck = m.bridge & (m.s >= s0 - 1e-6) & (m.s <= s1 + 1e-6)
            m.shoulder = np.where(deck, np.maximum(m.shoulder, DECK_WALK_M), m.shoulder)


def _xz(projection: LocalProjection, lonlat: np.ndarray) -> np.ndarray:
    en = projection.to_xy(np.asarray(lonlat, np.float64).reshape(-1, 2))
    return np.stack([en[:, 0], -en[:, 1]], axis=1)


def _aerial(geo: TrackGeometry, options: BuildOptions) -> AerialGround | None:
    """The aerial photo for this build (`geometry.aerial_ground`), or None: switched off,
    outside the Ontario imagery (silently: the painted ground stays), or unavailable (with a
    warning)."""
    if not options.aerial.on:
        return None
    proj = geo.projection
    if not covers(proj.lon0, proj.lat0):
        return None
    src = options.aerial_source or AerialSource(
        Path(options.cache_dir or default_cache_dir()), offline=options.offline
    )
    ground = AerialGround(src, proj, options.aerial)
    probe = ground.sample(geo.model.centre[:1, [0, 2]])
    if not np.all(np.isfinite(probe)):
        why = src.dead or "no imagery here"
        warnings.warn(f"aerial photo unavailable ({why}); the ground keeps its painted look",
                      stacklevel=2)  # fmt: skip
        return None
    return ground


ROOM_TAPER = 0.08  # metres per metre


def _tapered(s: np.ndarray, wide: np.ndarray, narrow: np.ndarray) -> np.ndarray:
    """`narrow` half widths that go over to the `wide` ones around them without a step in the
    curb: at most `ROOM_TAPER`."""
    less, step = wide - narrow, ROOM_TAPER * np.diff(s)
    for i in range(1, len(less)):
        less[i] = max(less[i], less[i - 1] - step[i - 1])
    for i in range(len(less) - 2, -1, -1):
        less[i] = max(less[i], less[i + 1] - step[i])
    return wide - less


def _median_room(geo: TrackGeometry, osm: NetworkData) -> MedianRoom:
    """The divided roads near the route, for `MedianRoom.fit`; the route's own width fitted."""
    region = geo.elevation.region
    ways = [
        (w.tags, _xz(geo.projection, w.lonlat), is_oneway(w.tags),
         road_width(w.tags, region) / 2)
        for w in osm.ways if is_oneway(w.tags)
    ]  # fmt: skip
    room = MedianRoom(ways)
    m = geo.model
    ow = np.asarray(geo.oneway) if geo.oneway is not None else np.zeros(len(m))
    half = np.where((ow != 0) & ~m.bridge, room.fit(m.centre[:, [0, 2]], m.half_width),
                    m.half_width)  # fmt: skip
    if geo.photo_fit is not None:
        half = np.where(geo.photo_fit.measured, m.half_width, half)
    if np.any(half < m.half_width):
        half = np.where(m.bridge, half, _tapered(m.s, m.half_width, half))
        geo.model = dataclasses.replace(m, half_width=half)
    return room


def _route_edges(geo: TrackGeometry, aerial: AerialGround, fix: EdgeFix) -> None:
    """The route's width and centre from the photo where it shows the asphalt's edges
    clearly (`aerial_ground.fix_route`)."""
    m = geo.model
    fixed = np.zeros(len(m), bool)
    stubs = {int(nd) for nd, _, _ in geo.route.stubs}
    pts = [geo.route.nodes[nd] for nd in stubs if nd in geo.route.nodes]
    if pts:
        _, k = cKDTree(m.centre[:, [0, 2]]).query(_xz(geo.projection, np.array(pts)))
        fixed[k] = True
    new, shift = fix_route(aerial, m.s, m.centre[:, [0, 2]], m.left[:, [0, 2]], m.half_width,
                           m.half_width, m.bridge, fix, fixed, geo.oneway)  # fmt: skip
    if not (np.any(new != m.half_width) or np.any(shift != 0.0)):
        return
    centre = m.centre + m.left * shift[:, None]
    geo.model = RoadModel(s=m.s, centre=centre, half_width=new, shoulder=m.shoulder,
                          centre_line=m.centre_line, bridge=m.bridge,
                          double_yellow=m.double_yellow, closed=m.closed)  # fmt: skip


def _photo_roads(geo: TrackGeometry, aerial: AerialGround, osm: NetworkData | None,
                 centre0: np.ndarray, curbs: CurbScan | None = None,
                 walks: SidewalkIndex | None = None) -> PhotoRoads:  # fmt: skip
    """The roads as the aerial photo shows them (`geometry.road_fit`), the route done;
    `centre0`: its stations before the photo moved them. `curbs`: the laser scan's, `walks`: the
    surveyed sidewalks."""
    m, route = geo.model, geo.route
    photo = PhotoRoads(aerial, curbs, walks)
    lines = [_xz(geo.projection, w.lonlat) for w in (osm.ways if osm else ())
             if w.tags.get("highway") and len(w.lonlat) >= 2]  # fmt: skip
    if lines:
        photo.roads = np.concatenate([shapely.get_coordinates(shapely.segmentize(
            shapely.LineString(xz), 3.0)) for xz in lines])  # fmt: skip
    if geo.region == "na" and len(geo.way_id) == len(m):
        xz = m.centre[:, [0, 2]]
        photo.route_nodes_s = _nodes_s(geo)
        out = np.full(len(m), np.inf)
        if np.any(m.bridge):
            out = np.abs(m.s[:, None] - m.s[np.asarray(m.bridge, bool)][None, :]).min(axis=1)
        rings = [_xz(geo.projection, w.lonlat) for w in (osm.ways if osm else ())
                 if w.tags.get("junction") in ("roundabout", "circular")]  # fmt: skip
        if rings:
            out = np.minimum(out, cKDTree(np.concatenate(rings)).query(xz)[0] - 25.0)
        tags = [route.ways.get(int(w), {}) for w in geo.way_id.tolist()]
        dirs: dict[int, int] = {}
        for e in route.edges:
            dirs.setdefault(int(e.way), int(e.dir))
        photo.fit_route(geo, geo.urban, tags, [t.get("highway", "") for t in tags],
                        np.asarray(geo.oneway), out,
                        np.array([dirs.get(int(w), 1) > 0 for w in geo.way_id]))  # fmt: skip
        geo.photo_fit = photo.route_fit
    photo.route_left = m.left[:, [0, 2]]
    photo.route_move = (geo.model.centre - centre0)[:, [0, 2]]
    return photo


_ROOF_PALETTE: dict[str, dict[str, np.ndarray]] = {}


def _roof_palette(surface: str = "roof") -> dict[str, np.ndarray]:
    """Roof (or wall) style -> its mean colour in the building atlas; of a wall band only the
    end without windows, where it has one."""
    if not _ROOF_PALETTE:
        from driftmaps.ac.building_textures import STYLES, WINDOWED, band_v, building_atlas

        img = np.asarray(building_atlas(), np.float64)
        h = img.shape[0]
        for st in STYLES:
            v0, v1 = band_v(st.name)
            band = img[int(v0 * h) : int(v1 * h), :, :3]
            if st.name in WINDOWED:
                band = band[:, int(0.78 * img.shape[1]) : int(0.97 * img.shape[1])]
            _ROOF_PALETTE.setdefault(st.surface, {})[st.name] = np.median(
                band.reshape(-1, 3), axis=0)  # fmt: skip
    return _ROOF_PALETTE[surface]


def _wall_colours(geo: TrackGeometry, options: BuildOptions, sc: _Scenery) -> None:
    """Walls in the colours the street photos show (`geometry.wall_photos`); without Mapillary,
    a network or photos the buildings keep the colours of their street and kind."""
    if not options.mapillary or options.mapillary_features is not None or not sc.buildings:
        return
    token = resolve_token(options.mapillary_token)[0]
    asks = {"cache_dir": options.cache_dir, "token": token,
            "offline": options.offline or not token}  # fmt: skip
    t0 = time.perf_counter()
    try:
        points = photo_points(_route_lonlat(geo), **asks)
        if not points:
            return
        xz = _xz(geo.projection, np.array([p[1:3] for p in points]))
        cams = fetch_cameras(pick_points(points, xz, sc.buildings), **asks)
        if not cams:
            return
        at = _xz(geo.projection, np.array([(c.lon, c.lat) for c in cams]))
        got = wall_colours(sc.buildings, cams, at, lambda ps: fetch_images(ps, **asks))
        stats = paint_walls(sc.buildings, got, _roof_palette("wall"))
    except MapillaryRevoked:
        return  # `_mapillary_layer` says so
    except (MapillaryError, *_DATA_ERRORS) as e:
        log.info("no wall colours from street photos: %s", _short(e))
        return
    log.info("wall colours from street photos: %s in %.1f s", stats, time.perf_counter() - t0)
    sc.building_report["wall_photos"] = stats["measured"]
    if stats["measured"] and MAPILLARY_ATTRIBUTION not in sc.attributions:
        sc.attributions.append(MAPILLARY_ATTRIBUTION)


def _network(
    geo: TrackGeometry,
    osm: NetworkData,
    ends: tuple[Continuation | None, Continuation | None],
    options: BuildOptions,
    urban: UrbanContext | None = None,
    walks: SidewalkIndex | None = None,
    width_fix: Callable | None = None,
    crossings: Sequence[OsmNode] = (),
    seen: Sequence[SignSeen] = (),
    photo_roads: PhotoRoads | None = None,
    lights: SignalArms | None = None,
    bare: Callable | None = None,
    front: PavedFront | None = None,
    refuges: Sequence[shapely.Polygon] = (),
    curbs: CurbScan | None = None,
) -> RoadNetwork:
    """Side roads, junctions and roundabouts around the route (`geometry.network`)."""
    proj = geo.projection
    ways = [NetWay(w.id, w.nodes, _xz(proj, w.lonlat), w.tags) for w in osm.ways]
    nodes = [NetNode(n.id, _xz(proj, np.array([n.lonlat]))[0], n.tags) for n in osm.nodes]
    have = {n.id for n in nodes}
    nodes += [
        NetNode(n.id, _xz(proj, np.array([n.lonlat]))[0], n.tags)
        for n in crossings
        if n.id not in have
    ]
    route = geo.route
    route_nodes = set(route.node_path())
    route_segments = {(min(e.u, e.v), max(e.u, e.v)) for e in route.edges}
    for cont in ends:
        if cont is not None:
            route_nodes |= set(cont.nodes)
            route_segments |= {
                (min(a, b), max(a, b)) for a, b in zip(cont.nodes[:-1], cont.nodes[1:], strict=True)
            }
    highway = [route.ways.get(int(w), {}).get("highway", "") for w in geo.way_id.tolist()]
    # The real run-up and run-off can be on other roads: their class from the nearest way.
    m = geo.model
    beyond = np.flatnonzero((m.s < geo.s_a) | (m.s > geo.s_b))
    if len(beyond) and ways:
        dense = [
            (
                np.asarray(shapely.segmentize(shapely.LineString(w.xz), 2.0).coords),
                w.tags["highway"],
            )
            for w in ways
            if w.tags.get("highway") and len(w.xz) >= 2
        ]
        pts = np.concatenate([d for d, _ in dense])
        cls = [c for d, c in dense for _ in d]
        _, k = cKDTree(pts).query(m.centre[beyond][:, [0, 2]])
        for i, kk in zip(beyond.tolist(), k.tolist(), strict=True):
            highway[i] = cls[kk]
    nopt = dataclasses.replace(
        options.network_options,
        source_resolution_m=geo.elevation.resolution_m(),
        max_grade=options.max_grade,
        max_vertical_curvature=options.max_vertical_curvature,
        shoulder_m=options.shoulder_m,
        verge_m=options.verge_m,
    )
    return build_network(
        geo.model,
        ways,
        nodes,
        route_nodes=route_nodes,
        route_segments=route_segments,
        route_highway=highway or None,
        route_oneway=geo.oneway,
        dtm=dtm_height_fn(geo),
        driving_side=geo.driving_side,
        options=nopt,
        nodes_known=osm.nodes_known,
        route_way_id=geo.way_id if len(geo.way_id) == len(geo.model) else None,
        route_way_tags=route.ways,
        urban=urban,
        route_urban=geo.section.urban if geo.section is not None else None,
        route_walks=None if geo.section is None else tuple(
            w | (p > 0) for w, p in ((geo.section.walk_left, geo.section.path_left),
                                     (geo.section.walk_right, geo.section.path_right))),
        walks=walks,
        width_fix=width_fix,
        front=front,
        signs_seen=seen,
        lights=lights,
        fixes=[
            ControlFix(tuple(_xz(proj, np.array([[c.lon, c.lat]]))[0]), c.control, c.node)
            for c in options.corrections
        ],
        route_lanes=geo.lane_layout,
        photo_roads=photo_roads,
        curbs=curbs,
        route_paint=geo.paint,
        bare=bare,
        refuges=refuges,
    )


_BUSY = ("motorway", "trunk", "primary", "secondary", "tertiary")


def _busy_junctions(osm: NetworkData, projection: LocalProjection) -> np.ndarray:
    """(K, 2) XZ of the nodes where three or more pieces of road meet, one of them at least a
    collector: where traffic lights can be."""
    pieces: dict[int, int] = defaultdict(int)
    busy: dict[int, tuple[float, float]] = {}
    for w in osm.ways:
        kind = w.tags.get("highway", "").removesuffix("_link")
        for k, n in enumerate(w.nodes):
            pieces[n] += 1 if k in (0, len(w.nodes) - 1) else 2
            if kind in _BUSY:
                busy[n] = tuple(w.lonlat[k])
    at = [p for n, p in busy.items() if pieces[n] >= 3]
    return _xz(projection, np.array(at)) if at else np.zeros((0, 2))


def _off_driveways(
    items: Sequence[PlannedItem], net: RoadNetwork, mouths: Sequence[shapely.Geometry]
) -> list[PlannedItem]:
    """The planned signs, those a driveway or its apron (`mouths`) was laid under moved beside
    it (`geometry.driveway_clearance`). Signs on one post stay together."""
    lanes = driveway_area([d.polygon for d in net.driveways if d.source != "lot"], mouths,
                          CURB_CUT_TRANSITION_M)  # fmt: skip
    net.driveway_area = lanes
    if lanes.is_empty:
        return list(items)
    road = shapely.union_all([net.urban_base, net.polygons.get("asphalt")])
    shapely.prepare(lanes)
    shapely.prepare(road)
    moved: dict[tuple[float, float], tuple[float, float]] = {}
    out: list[PlannedItem] = list(items)
    # A stop sign chooses first: the street names hang on its post.
    for i in sorted(range(len(out)), key=lambda i: out[i].kind != "sign:stop"):
        it = out[i]
        if it.kind.startswith("sign:") and on_driveway(it.xz, lanes):
            key = (round(float(it.xz[0]), 2), round(float(it.xz[1]), 2))
            if key not in moved:
                reach = STOP_ALONG_M if it.kind == "sign:stop" else (ALONG_M, ALONG_M)
                moved[key] = free_spot(it.xz, it.facing, lanes, road, reach)
            out[i] = dataclasses.replace(it, xz=moved[key])
    return out


def _driveway_footprints(buildings: Sequence[Building]) -> list[tuple]:
    """What `build_driveways` infers driveways to. Not to a house with a lawn all round in the
    photo, nor to what was drawn as a shed or a pavilion, whatever its outline is tagged."""
    out = []
    for b in buildings:
        kind = "lawn" if b.drives is not None and not b.drives.strips else b.kind
        out.append((b.polygon, "shed" if b.category == "shed" else kind, _garage_fronts(b)))
    return out


def _driveways(
    net: RoadNetwork,
    m: RoadModel,
    ground: Callable[[np.ndarray], np.ndarray],
    options: BuildOptions,
    sc: _Scenery,
    roads: RoadMeshes,
    paint: list[PaintLine] | None = None,
    section: RouteSection | None = None,
    lots: plaza.PlazaPlan | None = None,
) -> RoadMeshes:
    """OSM and inferred driveways (they need the placed buildings) with their mailboxes; the
    route meshes are rebuilt when driveway mouths cut its edge lines or shoulders."""
    mouths = []
    if lots is not None:  # a parking lot's own driveways are paved with it (geometry.places)
        mine = {ln.id for ln in lots.lanes}
        net.driveway_ways = [w for w in net.driveway_ways if int(w.id) not in mine]
        mouths = [d.mouth() for d in lots.doors]
    taken = shapely.union_all([*(b.polygon.buffer(0.3) for b in sc.buildings if b.canopy is None),
                               *([lots.zone] if lots is not None else ())])  # fmt: skip
    open_to = [p for lot in net.open_lots for p in shapely.get_parts(lot.difference(taken))
               if p.area > 5.0]  # fmt: skip
    res = build_driveways(net, _driveway_footprints(sc.buildings), ground, options.network_options,
                          mouths=mouths, lots=open_to)  # fmt: skip
    net.driveways = res.driveways
    on_lots = shapely.union_all(net.open_lots).buffer(1.0)  # (the posts there stand on them)
    mouths = [q for q in res.mouths if not on_lots.contains(q)]
    net.planned_items = _off_driveways(net.planned_items, net, mouths) + res.items
    net.stats.update(res.stats)
    sc.pieces += res.pieces
    if res.masks_changed:
        return build_road_meshes(
            m, chunk_m=options.chunk_m, keep=net.masks, lines=paint, section=section
        )
    return roads


def _streets(geo: TrackGeometry, net: RoadNetwork | None) -> list[Street]:
    """Every built road as `surface_look.Street`s: the route by OSM way, then the side roads."""

    def key(tags, way: int) -> str:
        return tags.get("name") or f"way {way}"

    m, out = geo.model, []
    if len(geo.way_id) == len(m):
        cuts = np.flatnonzero(np.diff(geo.way_id)) + 1
        for a, b in zip([0, *cuts], [*cuts, len(m)], strict=True):
            tags, idx = geo.route.ways.get(int(geo.way_id[a]), {}), slice(a, min(b + 1, len(m)))
            if len(m.s[idx]) >= 2:
                out.append(Street(key(tags, int(geo.way_id[a])), m.centre[idx][:, [0, 2]],
                                  m.half_width[idx], tags.get("highway", ""),
                                  urban=bool(len(geo.urban) and geo.urban[a])))  # fmt: skip
    for sr in net.side_roads if net is not None else ():
        if len(sr.xz) >= 2:
            way = int(sr.way_ids[len(sr.way_ids) // 2]) if len(sr.way_ids) else sr.index
            out.append(Street(key(sr.tags, way), np.asarray(sr.xz, np.float64),
                              np.asarray(sr.model.half_width, np.float64), sr.highway, sr.paved,
                              bool(sr.urban is not None and np.any(sr.urban))))  # fmt: skip
    return out


def _lawn_zone(geo: TrackGeometry, net: RoadNetwork | None) -> shapely.Geometry:
    """Curbside grass and what lies between it and the lawns: boulevards, sidewalks, islands."""
    m, parts = geo.model, []
    if geo.section is not None and np.any(geo.section.urban):
        urb = np.asarray(geo.section.urban, bool)
        c, left = m.centre[:, [0, 2]], m.left[:, [0, 2]]
        for sign in (1.0, -1.0):
            a = c + sign * left * (m.half_width + 0.63)[:, None]
            b = c + sign * left * m.outer[:, None]
            quads = shapely.polygons(np.stack([a[:-1], a[1:], b[1:], b[:-1]], axis=1))
            parts += list(shapely.make_valid(quads[urb[:-1] & urb[1:]]))
    if net is not None:
        parts += [net.urban_bands[k] for k in ("boulevard", "front", "walk", "path")
                  if k in net.urban_bands]
        parts += net.islands
    return shapely.union_all(parts) if parts else shapely.Polygon()


FRONT_PHOTO_M = 0.2  # metres per pixel for the strip behind the curb (`_paved_front`)
WEAR_NEAR_M = 90.0  # sealed cracks and patches only this close to the driven road


def _surface_look(
    geo: TrackGeometry, net: RoadNetwork | None, aerial: AerialGround | None, terrain: Terrain,
    sc: _Scenery,
) -> SurfaceLook:  # fmt: skip
    """Asphalt ages, wear, edge textures and curbside grass (`geometry.surface_look`)."""
    m = geo.model
    route = corridor_polygon(m, m.outer)
    empty = shapely.Polygon()
    look = SurfaceLook.plan(
        _streets(geo, net),
        net.polygons.get("asphalt", empty) if net is not None else empty,
        sample=aerial.sample if aerial is not None else None,
        junctions=net.junction_xz if net is not None else None,
        outer=shapely.union_all([route, net.paved, net.footprint]) if net is not None else None,
        curb_base=net.urban_base if net is not None else None,
        driveways=[(f"{d.mouth[0]:.0f} {d.mouth[1]:.0f}", d.polygon) for d in net.driveways]
        if net is not None else (),
        middles=intersection_middles(net.intersections) if net is not None else (),
        near=shapely.LineString(m.centre[:, [0, 2]]).buffer(WEAR_NEAR_M, quad_segs=3)
        if geo.area is None else None,  # free roam: every street is driven
    )  # fmt: skip
    if sc.drape is not None:
        look.lawn = LawnDrape(sc.drape, terrain.points, terrain.triangles)
    return look

def _street_palette(b: Building) -> object | None:
    """A house's `building_colours.house_palette`, drawn for its street when it was placed."""
    return b.palette


# The detailed houses' colours: a function from a building to its palette (the same ones the
# plain houses wear), or None for the models' own choice. The one place to swap.
HOUSE_PALETTE_OF: Callable[[Building], object | None] | None = _street_palette

DRIVEWAY_CATEGORIES = ("house", "townhouse", "garage")
PHOTO_DRIVE_M = 6.6  # a driveway from the photo is at most this wide


def _garage_fronts(b: Building) -> tuple[tuple[np.ndarray, np.ndarray, float], ...]:
    """(centre, outward normal, width) of the garage doors of a house, townhouse row or
    garage, where its driveways start (`network.build_driveways`); a house without one gets
    a single-car width at the end of its front wall. Empty for other buildings."""
    if b.category not in DRIVEWAY_CATEGORIES or b.front_normal is None:
        return ()
    if b.drives is not None and not b.drives.strips:
        return ()  # the photo shows a lawn
    out = []
    for d in b.doors:
        if d.style.startswith("garage"):
            along = d.b - d.a
            w = float(np.linalg.norm(along))
            if w > 1e-6:
                nrm = np.array([-along[1], along[0]]) / w
                out.append((d.centre + nrm * 0.05, nrm, w))
    if b.drives is not None and len(out) <= 1 and b.category == "house":
        return _photo_front(b, out)
    if out or b.category != "house":
        return tuple(out)
    i = b.front_edge
    a, c = b.ring[i], b.ring[(i + 1) % len(b.ring)]
    length = float(np.linalg.norm(c - a))
    if length < 3.0:
        return ()
    t = (c - a) / length
    return ((a + t * min(2.3, 0.5 * length) + b.front_normal * 0.05, b.front_normal, 2.4),)


def _photo_front(b: Building, door: list) -> tuple[tuple[np.ndarray, np.ndarray, float], ...]:
    """`_garage_fronts` of a house whose driveway the photo shows: as wide as it is there, round
    its garage door if it has one."""
    n, t = b.drives.out, b.drives.along
    ring = b.ring @ t
    if door:
        mid, w = float(door[0][0] @ t), door[0][2]
        depth = float(door[0][0] @ n)
        near = [q for q in b.drives.strips if q[0] - 1.0 < mid < q[1] + 1.0]
        if not near:
            return tuple(door)
        lo, hi = near[0]
    else:
        lo, hi = max(b.drives.strips, key=lambda q: q[1] - q[0])
        mid, w = 0.5 * (lo + hi), 2.4
        depth = float(shapely.shortest_line(
            shapely.Point(t * mid + n * (float((b.ring @ n).max()) + 0.05)), b.polygon,
        ).coords[1] @ n) + 0.05  # fmt: skip
    lo, hi = max(lo, float(ring.min()) - 0.5), min(hi, float(ring.max()) + 0.5)
    lo = min(max(lo, mid - PHOTO_DRIVE_M / 2), mid - w / 2)
    hi = max(min(hi, mid + PHOTO_DRIVE_M / 2), mid + w / 2)
    wide = hi - lo - DRIVEWAY_DOOR_MARGIN_M
    return ((t * 0.5 * (lo + hi) + n * depth, n, wide),)


def _house_drives(sc: _Scenery, geo: TrackGeometry, aerial, canopy: CanopyFn | None = None):
    """A `buildings.place_buildings(drives=...)` callback, or None without a photo. `canopy`:
    where trees hide the ground from it."""
    if aerial is None:
        return None
    streets = [(geo.near_model.centre[:, [0, 2]], float(np.median(geo.near_model.half_width)))]
    if sc.network is not None:
        streets += [(np.asarray(sr.xz, np.float64), float(np.median(sr.model.half_width)))
                    for sr in sc.network.side_roads if len(sr.xz) >= 2]  # fmt: skip

    scan = sc.network.curbs if sc.network is not None else None

    def drives(buildings: Sequence[Building]) -> dict:
        fronts = [b.front_normal if b.town and b.category in ("house", "townhouse") else None
                  for b in buildings]  # fmt: skip
        try:
            return dict(find_drives([b.ring for b in buildings], fronts, streets, aerial.sample,
                                    canopy=canopy, scan=scan))  # fmt: skip
        except _DATA_ERRORS as e:
            warnings.warn(f"no driveways from the aerial photo ({_short(e)})", stacklevel=2)
            return {}

    return drives


def _terrain_extra(net: RoadNetwork | None) -> TerrainExtra | None:
    if net is None or net.footprint.is_empty:
        if net is not None and net.masks.hidden.any():
            return TerrainExtra(shapely.Polygon(), np.zeros((0, 3)), hidden=net.masks.hidden)
        return None
    stations, outer = net.terrain_stations()
    return TerrainExtra(net.footprint, net.edge_points, stations, outer, net.masks.hidden)


def _bridges(
    geo: TrackGeometry,
    terrain: Terrain,
    options: BuildOptions,
    road_height: Callable[[np.ndarray], np.ndarray],
    sc: _Scenery,
    decks: Sequence = (),
) -> Terrain:
    """Plan every OSM bridge of the route and those beside them (`decks`:
    `RoadNetwork.decks`, the opposite carriageway's), keep the terrain out of the decks
    (clamping it under `deck_ceiling` if it still pokes in) and add the bridge pieces.
    Returns the terrain."""
    bopt = options.bridge
    roads = [(m, sp) for m in (geo.model, *(d.model for d in decks)) if (sp := bridge_spans(m))]
    if not roads:
        return terrain
    ground = _ground_fn(terrain, road_height)
    plans = [
        [plan_bridge(m, s0, s1, ground, bopt, k) for k, (s0, s1) in enumerate(spans)]
        for m, spans in roads
    ]

    def ceiling(xz: np.ndarray, **kw) -> np.ndarray:
        each = [deck_ceiling(m, p, xz, bopt, **kw) for (m, _), p in zip(roads, plans, strict=True)]
        return np.min(each, axis=0)

    terrain, sc.terrain_clamped = clamp_heights(terrain, ceiling(terrain.points), options.terrain)
    # The shoulder-edge points stay put: triangles from them across a deck end go (tested
    # against the deck itself: under the deck width, the underside or the road surface).
    terrain, sc.terrain_dropped = drop_above(
        terrain,
        lambda xz: ceiling(xz, clearance_m=0.0, margin_m=0.0, side_reach_m=0.0),
        options.terrain,
        tolerance_m=0.0,
    )
    ground = _ground_fn(terrain, road_height)
    for k, (m, spans) in enumerate(roads):
        first = m is geo.model
        walks = None
        if first and geo.section is not None:  # the sidewalk goes on across the deck
            walks = (geo.section.walk_left, geo.section.walk_right)
        pieces, made = bridge_pieces(m, spans, ground, bopt, tag="" if first else f"X{k}",
                                     walks=walks)  # fmt: skip
        sc.pieces += pieces
        if first:
            sc.plans = made
        for p in made:
            # The terrain alone: where it has a hole, `ground` is the road's own surface.
            check = terrain_through_deck(m, p, terrain.height_at, bopt)
            sc.deck_intrusion_m = max(sc.deck_intrusion_m, check.max_intrusion)
    if sc.deck_intrusion_m > DECK_TOLERANCE_M:
        warnings.warn(f"terrain rises {sc.deck_intrusion_m:.2f} m into a bridge deck", stacklevel=2)
    return terrain


def railed_decks(plans: Sequence[BridgePlan]) -> list[tuple[float, float]]:
    """Station ranges of the bridge decks that have a railing (not at-grade culverts)."""
    return [(p.s0, p.s1) for p in plans if p.railing]


def _auto_rails(
    geo: TrackGeometry,
    options: BuildOptions,
    decks: Sequence[tuple[float, float]],
    erase: Sequence[BarrierSpan],
    sc: _Scenery,
) -> list[BarrierSpan]:
    """The automatic (warrant) guardrails, minus the user's `"kind": "none"` stretches."""
    features = options.roadside_features
    if features is None:
        try:
            features = fetch_roadside(
                _route_lonlat(geo), cache_dir=options.cache_dir, offline=options.offline
            )
        except _DATA_ERRORS as e:
            warnings.warn(
                f"OSM water and driveways unavailable ({_short(e)}); automatic guardrails "
                "use the lidar, bridges and the route's side roads only",
                stacklevel=2,
            )
            features = None
    m = geo.model
    inputs = warrant_inputs(
        m,
        dtm_height_fn(geo),
        geo.projection,
        geo.route,
        geo.way_id if len(geo.way_id) == len(m) else np.zeros(len(m), np.int64),
        geo.oneway,
        decks=decks,
        features=features,
        s_range=(geo.s_a, geo.s_b),
        options=options.warrants,
    )
    inputs.driving_side = geo.driving_side
    result = warrant_spans(inputs, options.warrants)
    sc.warrant_hazards = result.hazards
    spans: list[BarrierSpan] = []
    report: list[dict] = []
    for span, entry in zip(result.spans, result.report, strict=True):
        pieces = [(span.s0, span.s1)]
        for e in erase:
            if e.side == span.side:
                pieces = [
                    (a, b)
                    for p0, p1 in pieces
                    for a, b in ((p0, min(p1, e.s0)), (max(p0, e.s1), p1))
                    if b - a > 0.5
                ]
        for a, b in pieces:
            spans.append(dataclasses.replace(span, s0=a, s1=b))
            report.append(
                {**entry, "from_m": round(a - geo.s_a, 1), "to_m": round(b - geo.s_a, 1),
                 "length_m": round(b - a, 1)}
            )  # fmt: skip
    sc.warrant_report = report
    return spans


def _barriers(
    geo: TrackGeometry,
    ground: Callable[[np.ndarray], np.ndarray],
    options: BuildOptions,
    sc: _Scenery,
) -> None:
    """Roadside barriers: the user's guardrails.json, OSM ways, then (unless turned off) the
    automatic rails the design rules require (bridge approach rails only if asked for).
    Decks with a railing are skipped; culverts are plain road."""
    m = geo.model
    decks = railed_decks(sc.plans)
    osm_spans: list[BarrierSpan] = []
    if options.osm_barriers is not None:
        osm = list(options.osm_barriers)
    else:
        try:
            osm = fetch_barriers(
                _route_lonlat(geo), cache_dir=options.cache_dir, offline=options.offline
            )
        except _DATA_ERRORS as e:
            warnings.warn(f"OSM guardrails unavailable ({_short(e)}); none built", stacklevel=2)
            osm = []
    sc.osm_barriers = len(osm)
    if osm:
        osm_spans = match_barriers(osm, geo.projection, m.centre[:, [0, 2]], m.s)
        used = {sp.osm_id for sp in osm_spans}
        sc.osm_barrier_ways = [b for b in osm if b.id in used]
    user: list[BarrierSpan] = []
    erase: list[BarrierSpan] = []
    auto = options.auto_guardrails
    if options.guardrails_file is not None and Path(options.guardrails_file).is_file():
        path = Path(options.guardrails_file)
        # Read now: the file may live in the track folder that is cleared before writing.
        sc.user_bytes = path.read_bytes()
        parsed = load_user_file(
            path, s_origin=geo.s_a, reverse=options.route_reversed, length_m=geo.length_m
        )
        user, erase, auto = list(parsed.spans), list(parsed.erase), auto and parsed.auto
        sc.user_file = path
        if options.route_reversed:  # the copy sits next to the reversed route.json: say so
            data = json.loads(sc.user_bytes.decode("utf-8-sig"))
            if not isinstance(data, Mapping):
                data = {"guardrails": data}
            data = {**data, "reversed": not data.get("reversed", False)}
            sc.user_bytes = (json.dumps(data, indent=1) + "\n").encode("utf-8")
    sc.user_spans = len(user)
    warranted = _auto_rails(geo, options, decks, erase, sc) if auto else []
    approach = APPROACH_RAIL_M if options.bridge_approach_rails else 0.0
    sc.spans = plan_barriers(
        m, osm=osm_spans, user=user, bridges=decks, approach_m=approach, heuristic=warranted
    )
    sc.warrant_spans = sum(1 for sp in sc.spans if sp.source == "warrant")
    sc.pieces += barrier_pieces(m, sc.spans, ground, options.bridge.barrier, bridges=decks)


def _building_tiers(fps: Sequence[Footprint]) -> list[list[Footprint]]:
    """Footprints grouped by geometry priority (municipal, OSM, NRCan lidar, Microsoft)."""
    tiers: list[list[Footprint]] = [[], [], [], []]
    for f in fps:
        if f.source == "osm":
            tiers[1].append(f)
        elif f.source == "nrcan" or f.lidar:
            tiers[2].append(f)
        elif f.source == "microsoft":
            tiers[3].append(f)
        else:
            tiers[0].append(f)
    return tiers


def _fetch_building_sources(
    geo: TrackGeometry, options: BuildOptions
) -> tuple[list[list[Footprint]], str | None] | None:
    """Every enabled footprint source near the route (BUILDINGS_FETCH_M), as conflation
    tiers, and the OSM timestamp. A failing source is a warning; None when all failed."""
    ll = _route_lonlat(geo, wide=True)
    pad = BUILDINGS_FETCH_M
    boxes = [(w, s, e, n) for s, w, n, e in route_boxes(ll, pad + 5.0)]
    tiers: list[list[Footprint]] = [[], [], [], []]
    failed: list[str] = []
    osm_base = None
    for name in options.municipal_buildings:
        src = MUNICIPAL_SOURCES.get(name)
        if src is None:
            warnings.warn(f"unknown municipal building source {name!r}", stacklevel=3)
            continue
        try:
            tiers[0] += fetch_municipal(
                src, boxes, cache_dir=options.cache_dir, offline=options.offline
            )
        except (SourceError, *_DATA_ERRORS) as e:
            warnings.warn(f"{src.title} unavailable ({_short(e)})", stacklevel=3)
    try:
        osm, osm_base = fetch_osm_buildings(
            ll, cache_dir=options.cache_dir, around_m=pad, offline=options.offline
        )
        tiers[1] = within_route(osm, ll, pad)
    except _DATA_ERRORS as e:
        failed.append(f"OSM: {_short(e)}")
    if options.nrcan_buildings:
        try:
            tiers[2] = within_route(
                fetch_nrcan(boxes, cache_dir=options.cache_dir, offline=options.offline), ll, pad
            )
        except (SourceError, *_DATA_ERRORS) as e:
            failed.append(f"NRCan: {_short(e)}")
    if options.microsoft_buildings:
        pad_lat = pad / M_PER_DEG
        pad_lon = pad_lat / max(np.cos(np.radians(float(ll[:, 1].mean()))), 0.1)
        bbox = (
            float(ll[:, 0].min() - pad_lon),
            float(ll[:, 1].min() - pad_lat),
            float(ll[:, 0].max() + pad_lon),
            float(ll[:, 1].max() + pad_lat),
        )
        try:
            ms = fetch_ms_buildings(bbox, cache_dir=options.cache_dir, offline=options.offline)
            tiers[3] = within_route(ms, ll, pad)
        except (*_DATA_ERRORS, ValueError) as e:
            failed.append(f"Microsoft: {_short(e)}")
    if failed:
        got = any(tiers)
        warnings.warn(
            "building footprints unavailable ("
            + "; ".join(failed)
            + ")"
            + ("; using the other sources" if got else "; none built"),
            stacklevel=3,
        )
        if not got:
            return None
    return tiers, osm_base


def _buildings(
    geo: TrackGeometry,
    ground: Callable[[np.ndarray], np.ndarray],
    corridor: shapely.Geometry,
    canopy: CanopyFn | None,
    options: BuildOptions,
    track_id: str,
    sc: _Scenery,
    roof_fit: Callable[..., object] | None = None,
    aerial=None,
) -> None:
    osm_base = None
    if options.building_footprints is not None:
        tiers = _building_tiers(options.building_footprints)
    else:
        got = _fetch_building_sources(geo, options)
        if got is None:
            return
        tiers, osm_base = got
    try:
        fps, report = conflate(tiers, geo.projection, canopy)
    except _DATA_ERRORS as e:
        warnings.warn(f"lidar unavailable to check building footprints ({_short(e)})",
                      stacklevel=2)  # fmt: skip
        fps, report = conflate(tiers, geo.projection, None)
    found = {}
    for tier in tiers:
        for f in tier:
            found[f.source] = found.get(f.source, 0) + 1
    res = BuildingFootprints(
        fps,
        osm_count=report.kept.get("osm", 0),
        ms_count=report.kept.get("microsoft", 0),
        osm_base=osm_base,
        found=found,
        report=report,
        osm=list(tiers[1]),
    )
    sc.footprints = res
    roads = _building_roads(geo, options)
    local: list[np.ndarray] = []
    if sc.network is not None:  # every built street, so a house faces its own
        roads += [np.asarray(sr.xz, np.float64) for sr in sc.network.side_roads
                  if len(sr.xz) >= 2]  # fmt: skip
        local = [np.asarray(sr.xz, np.float64) for sr in sc.network.side_roads
                 if sr.highway in LOCAL_STREETS and len(sr.xz) >= 2]  # fmt: skip
    local += _local_route_runs(geo)
    areas = _use_areas(geo, options) if options.building_footprints is None else []
    shops = _shops(geo, options) if options.building_footprints is None else []
    lots: list[shapely.Geometry] = []  # parking lots: stores open on them
    with warnings.catch_warnings():  # `_places` reports a failure itself
        warnings.simplefilter("ignore")
        got_places = _places_osm(geo, options) if options.building_footprints is None else None
    for a in (got_places or Places()).areas:
        if a.kind == "parking" and len(a.outer) >= 3:
            lot = shapely.make_valid(shapely.Polygon(_xz(geo.projection, a.outer)))
            if not lot.is_empty and lot.area > 0:
                lots.append(lot)

    landcover = _landcover_fn(geo, options)
    paved = sc.network.paved if sc.network is not None else None
    footprints = split_canopies(  # hook: geometry.fuel_canopies
        res.footprints, [p for p, t in shops if t.get("amenity") == "fuel"],
        lambda ll: _xz(geo.projection, ll),
        lambda xz: np.stack(geo.projection.to_lonlat(xz[:, 0], -xz[:, 1]), axis=1),
        canopy, aerial)  # fmt: skip

    sc.wall_px = detail_levels.wall_texture_px(options.detail)

    b_opts = detail_levels.building_options(
        options.detail, geo.area.building_options() if geo.area else None)
    inside = None
    if geo.area is not None:
        # Free roam: every building of the box stands, also on a plaza far from any street
        # (the reach from the road is a route's rule).
        sp = geo.area.plan.spec
        inside = shapely.Polygon(_xz(geo.projection, np.array(
            [(sp.west, sp.south), (sp.east, sp.south), (sp.east, sp.north),
             (sp.west, sp.north)]))).buffer(30.0)  # fmt: skip

    def place(c: CanopyFn | None) -> list[Building]:
        return place_buildings(
            footprints, geo.projection, geo.near_model, ground,
            corridor=corridor, canopy=c, seed=track_id, roads=roads, landcover=landcover,
            paved=paved, report=sc.building_report, areas=areas, local_roads=local,
            roof_fit=roof_fit, options=b_opts,
            streets=[(s.key, s.xz) for s in _streets(geo, sc.network)
                     if s.highway in LOCAL_STREETS or s.highway in TOWN_STREETS],
            drives=_house_drives(sc, geo, aerial, c), shops=shops, inside=inside, lots=lots,
            lanes=None if sc.network is None else sc.network.polygons.get("asphalt"),
        )  # fmt: skip

    try:
        sc.buildings = place(canopy)
    except _DATA_ERRORS as e:
        warnings.warn(f"lidar unavailable for building heights ({_short(e)})", stacklevel=2)
        sc.buildings = place(None)
    if sc.buildings:
        lines = res.attributions_for({b.id.removesuffix(":canopy") for b in sc.buildings})
        sc.attributions += [a for a in lines if a not in sc.attributions]


LOCAL_STREETS = ("residential", "living_street", "unclassified")
TOWN_STREETS = ("tertiary", "secondary")  # houses face these too, where no local street is near


def _local_route_runs(geo: TrackGeometry) -> list[np.ndarray]:
    """The route's stretches on local streets (XZ polylines), where houses face it."""
    m = geo.model
    if len(geo.way_id) != len(m):
        return []
    local = np.array([geo.route.ways.get(int(w), {}).get("highway") in LOCAL_STREETS
                      for w in geo.way_id.tolist()])  # fmt: skip
    out = []
    edges = np.flatnonzero(np.diff(np.concatenate([[0], local.astype(np.int8), [0]])))
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a >= 2:
            out.append(m.centre[a:b, [0, 2]].copy())
    return out


def _use_areas(
    geo: TrackGeometry, options: BuildOptions
) -> list[tuple[shapely.Geometry, dict[str, str]]]:
    """OSM land use and campus polygons (AC XZ) with their tags near the route, for what a
    commercial building is for; empty when unavailable (the size rule decides)."""
    try:
        got = fetch_use_areas(_route_lonlat(geo, wide=True), cache_dir=options.cache_dir,
                              around_m=BUILDINGS_AROUND_M, offline=options.offline)  # fmt: skip
    except _DATA_ERRORS as e:
        log.info("land use for building types unavailable: %s", _short(e))
        return []
    out = []
    for ring, tags in got:
        poly = shapely.make_valid(shapely.Polygon(_xz(geo.projection, ring)))
        if not poly.is_empty and poly.area > 0:
            out.append((poly, tags))
    return out


def _shops(geo: TrackGeometry, options: BuildOptions) -> list[tuple[np.ndarray, dict[str, str]]]:
    """OSM shops, eating places and fuel stations near the route ((AC XZ point, tags)): which
    buildings are stores and what their signs say; empty when unavailable."""
    try:
        got = fetch_shops(_route_lonlat(geo, wide=True), cache_dir=options.cache_dir,
                          around_m=BUILDINGS_AROUND_M, offline=options.offline)  # fmt: skip
    except _DATA_ERRORS as e:
        log.info("shops for store buildings unavailable: %s", _short(e))
        return []
    if not got:
        return []
    xz = _xz(geo.projection, np.array([(lon, lat) for lon, lat, _ in got]))
    return [(xz[i], tags) for i, (_, _, tags) in enumerate(got)]


def _paved_front(geo: TrackGeometry, options: BuildOptions, aerial) -> PavedFront | None:
    """Where main streets are paved from the curb to the shops (`geometry.paved_front`)."""
    if geo.region != "na":
        return None
    retail = [p for p, t in _use_areas(geo, options)
              if t.get("landuse") in ("retail", "commercial") or "shop" in t]  # fmt: skip

    def photo(xz: np.ndarray) -> np.ndarray:
        try:
            aerial.prefetch(xz, FRONT_PHOTO_M)
            px = aerial.sample_at(xz, FRONT_PHOTO_M)
        except _DATA_ERRORS:
            px = np.full((len(xz), 4), np.nan)
        seen = classify(np.nan_to_num(px))
        seen[~np.isfinite(px[:, 0])] = -1  # no photo there: neither grass nor pavement
        return seen

    return PavedFront([xz for xz, _ in _shops(geo, options)],
                      shapely.union_all(retail) if retail else None,
                      photo if aerial is not None else None)  # fmt: skip


def _landcover_fn(geo: TrackGeometry, options: BuildOptions) -> LandcoverFn:
    """NRCan land cover on AC XZ points (trees: kinds; buildings: farm or town)."""
    if options.landcover_source is not None:
        return options.landcover_source(geo.projection)
    return LandcoverSampler(geo.projection, cache_dir=options.cache_dir)


def _building_roads(geo: TrackGeometry, options: BuildOptions) -> list[np.ndarray]:
    """Public roads near the route (OSM ways joining it, from the cached roadside query) as
    XZ polylines, so houses on a side road face it. Empty when unavailable."""
    features = options.roadside_features
    if features is None:
        try:
            features = fetch_roadside(_route_lonlat(geo), cache_dir=options.cache_dir,
                                      offline=True)  # fmt: skip
        except _DATA_ERRORS:
            return []
    out = []
    for f in features.access:
        if f.tags.get("highway") == "service" or len(f.lonlat) < 2:
            continue
        e, n = geo.projection.to_enu(f.lonlat[:, 0], f.lonlat[:, 1])
        out.append(np.stack([e, -n], axis=1))
    return out


def _short(e: Exception) -> str:
    text = str(e).strip().splitlines()
    return text[0][:160] if text else type(e).__name__


_NOT_FETCHED = object()


def _street_features(geo: TrackGeometry, options: BuildOptions) -> StreetFeatures | None:
    """OSM signs, poles, lights and control nodes along the route (failing soft)."""
    if options.street_features is not None:
        return options.street_features
    try:
        return fetch_street_features(
            _route_lonlat(geo), cache_dir=options.cache_dir, offline=options.offline
        )
    except _DATA_ERRORS as e:
        warnings.warn(f"OSM signs and poles unavailable ({_short(e)})", stacklevel=2)
        return None


# --------------------------------------------------------------------------------------------
# Recognized places (geometry.places)
# --------------------------------------------------------------------------------------------


def _places_osm(geo: TrackGeometry, options: BuildOptions) -> Places | None:
    """The OSM places near the route (`geo.places`; failing soft: no places)."""
    if not options.places:
        return None
    if options.osm_places is not None:
        return options.osm_places
    try:
        return fetch_places(_route_lonlat(geo), cache_dir=options.cache_dir,
                            offline=options.offline)  # fmt: skip
    except (PlacesUnavailable, *_DATA_ERRORS) as e:
        warnings.warn(f"OSM fields, parking lots and bus stops unavailable ({_short(e)})",
                      stacklevel=2)  # fmt: skip
        return None


EXTRAS_MAY_FAIL = True  # the tests switch it off, to see the errors


@contextmanager
def _extra(what: str):
    """An error in here leaves `what` out, never the whole map: without it, it is still a map."""
    try:
        yield
    except Exception as e:
        if not EXTRAS_MAY_FAIL:
            raise
        log.exception(what)
        warnings.warn(f"{what} left out ({_short(e)})", stacklevel=4)


def _water_plan(geo: TrackGeometry, options: BuildOptions, height_fn, aerial,
                places: Places | None) -> WaterPlan:  # fmt: skip
    """Where the water near the route is and how high it stands (`geometry.water`; failing
    soft: without its own map data, the ponds and lakes among the places). `height_fn` is the
    terrain's (`build_terrain`): the ground before the road is cut into it."""
    if not (options.places and options.place_options.water):
        return WaterPlan()
    osm = options.osm_water
    if osm is None and options.osm_places is None:
        try:
            osm = fetch_water(_route_lonlat(geo), cache_dir=options.cache_dir,
                              offline=options.offline)  # fmt: skip
        except (WaterUnavailable, *_DATA_ERRORS) as e:
            warnings.warn(f"OSM rivers and shores unavailable ({_short(e)}); only ponds and lakes "
                          "are built", stacklevel=2)  # fmt: skip
    if osm is None:
        osm = OsmWater(areas=tuple(a for a in (places.areas if places is not None else ())
                                   if a.kind == "water"))  # fmt: skip
    route = geo.near_model.centre[:, [0, 2]]
    tree = cKDTree(route)

    def height(xz: np.ndarray) -> np.ndarray:
        out = np.full(len(xz), np.nan)
        far = tree.query(xz)[0] > WATER_FINE_M
        for sel in (~far, far):
            if sel.any():
                out[sel] = height_fn(xz[sel], bool(far[sel][0]))
        return out

    hold = aerial.src.hold if aerial is not None else None
    if aerial is not None and aerial.prefetch_within(
            water_photo_jobs(osm, geo.projection, route), WATER_PHOTOS_S):  # fmt: skip
        aerial.src.hold = hold or "the aerial photo server is slow"  # go by the map and lidar
    try:
        water = plan_water(osm, geo.projection, height, route, aerial)
        if len(water):
            line = shapely.LineString(route).simplify(0.5)
            water.ground = WaterGround(water, line, aerial)
        return water
    finally:
        if aerial is not None:
            aerial.src.hold = hold


def _landmarks_osm(geo: TrackGeometry, options: BuildOptions) -> Landmarks | None:
    """The railways and landmarks near the route (`geo.landmarks`; failing soft)."""
    if not options.landmarks or options.osm_landmarks is not None:
        return options.osm_landmarks if options.landmarks else None
    try:
        return fetch_landmarks(_route_lonlat(geo), cache_dir=options.cache_dir,
                               offline=options.offline)  # fmt: skip
    except _DATA_ERRORS as e:
        warnings.warn(f"OSM railways and landmarks unavailable ({_short(e)})", stacklevel=2)
        return None


_STAND_LATER = {"bench", "bin", "picnic_table"}  # on the finished pavement: `_on_the_pavement`


def _landmarks(geo, terrain, ground, item_ground, centres, canopy, aerial, places, roads,
               sc) -> None:  # fmt: skip
    """Hook: build them (`geometry.landmarks`), after the buildings, before the trees."""
    net = sc.network
    paved = corridor_polygon(geo.model, geo.model.outer)
    walks = shapely.Polygon()
    if net is not None:
        paved = shapely.union(paved, net.paved) if not net.paved.is_empty else paved
        walks = shapely.union_all(list((net.urban_bands or {}).values()))
    edge = cKDTree(np.asarray(terrain.points)[:, [0, -1]])
    marks = Landmarks(
        [m for m in sc.marks.items if m.kind not in _STAND_LATER
         if m.kind in ("rail", "power_line") or edge.query(mark_xz(m, geo.projection)[0])[0] < 60],
        sc.marks.supports,
    )  # fmt: skip

    def road_y(xz: np.ndarray) -> np.ndarray:
        h = np.asarray(item_ground(xz), float).copy()
        if net is not None and net.height is not None:
            on = shapely.contains_xy(paved, xz[:, 0], xz[:, 1])
            h[on] = net.height(xz[on])
        return h

    streets = [p.mesh for p in sc.pieces if p.name.startswith(STREET_MESHES)]
    streets += [m for ms in (roads.road, roads.gravel, *roads.urban.values()) for m in ms
                if m is not None]  # fmt: skip
    whole = merge(streets) if streets else None
    pavement = TriangleField(whole.positions, whole.triangles) if whole is not None else None

    def cover(xz: np.ndarray) -> np.ndarray:
        """The finished road, curb, boulevard or sidewalk; NaN beside them."""
        if pavement is None:
            return np.full(len(xz), np.nan)
        return pavement.heights(xz, road_y(xz), 0.6, 0.6)

    lots = [d.polygon for d in net.driveways] if net is not None else []
    for a in places.areas if places is not None else ():
        if a.kind == "parking" and len(a.outer) >= 4:
            lots.append(shapely.Polygon(_xz(geo.projection, a.outer)).buffer(0))
    sc.landmarks = plan_landmarks(
        marks, geo.projection, ground=ground, road_y=road_y, paved=paved, walks=walks,
        centres=centres, buildings=[b.polygon for b in sc.buildings], lots=lots, canopy=canopy,
        photo=aerial.sample if aerial is not None else None, cover=cover,
    )  # fmt: skip


def _plaza_plan(
    geo: TrackGeometry, osm: Places, osm_net, net: RoadNetwork | None, corridor: shapely.Geometry,
    options: BuildOptions, area, near_xz: np.ndarray,
) -> plaza.PlazaPlan:  # fmt: skip
    """Hook: the plazas' lanes, entrances and drivable ground (`geometry.plazas`)."""
    lots = [p for a, p in area_polygons(osm, geo.projection)
            if a.kind == "parking" and a.tags.get("access") != "no"]  # fmt: skip
    if area is not None:
        region = shapely.box(*area.network.box).buffer(-2.0)
    else:
        region = shapely.LineString(near_xz).buffer(DRIVABLE_REACH_M)
    shapely.prepare(region)
    lots = [p for p in lots if region.intersects(p)]
    ways = [] if osm_net is None else [
        (w.id, _xz(geo.projection, w.lonlat), w.tags) for w in osm_net.ways
        if w.tags.get("highway") == "service"]  # fmt: skip
    plan = plaza.PlazaPlan(lanes=[ln for ln in plaza.plaza_lanes(ways, lots)
                                  if region.intersects(ln.line)])  # fmt: skip
    plan.zone = plaza.drive_zone(lots, plan.lanes, region, corridor)
    m = geo.model
    asphalt, plan.section = corridor_polygon(m, m.half_width), corridor_polygon(m, m.outer)
    roads = [(m.centre[:, [0, 2]], float(np.median(m.half_width)), 6)]
    if net is not None:
        empty = shapely.Polygon()
        asphalt = shapely.union(asphalt, net.polygons.get("asphalt", empty))
        plan.section = shapely.union_all([plan.section, net.paved, net.footprint])
        roads += [(sr.xz, float(np.median(sr.model.half_width)), highway_rank(sr.highway))
                  for sr in net.side_roads if len(sr.xz) >= 2]  # fmt: skip
    if geo.way_id is not None and len(geo.way_id):
        kinds = [geo.route.ways.get(int(w), {}).get("highway", "") for w in np.unique(geo.way_id)]
        roads[0] = (*roads[0][:2], max(map(highway_rank, kinds)))
    streets = [(shapely.LineString(xz), hw, rank) for xz, hw, rank in roads]
    if net is not None:
        plan.doors = [d for d in plaza.entrances(plan.lanes, asphalt, plan.section)
                      if region.contains(shapely.Point(d.edge))]  # fmt: skip

    def rank_at(p: np.ndarray) -> int:
        pt = shapely.Point(p)
        return max((r for ln, hw, r in streets if ln.distance(pt) < hw + 1.5), default=0)

    plan.door_rank = [rank_at(d.edge) for d in plan.doors]
    # The service roads the network built itself are ways in too (for the signs beside them).
    main = [shapely.buffer(ln, hw) for ln, hw, r in streets if r > 1]
    if net is not None and main:
        inner = [plaza.Lane(-1 - k, "aisle", np.asarray(sr.xz, float), sr.oneway != 0)
                 for k, sr in enumerate(net.side_roads) if sr.highway == "service"
                 and len(sr.xz) >= 2]  # fmt: skip
        big = shapely.union_all(main)
        plan.road_doors = [
            dataclasses.replace(d, back_m=6.0, width=max(d.width, 9.0))
            for d in plaza.entrances(inner, big, big)]  # fmt: skip
        plan.road_rank = [rank_at(d.edge) for d in plan.road_doors]
    try:
        got = fetch_plaza_things(_route_lonlat(geo, wide=True), cache_dir=options.cache_dir,
                                 offline=options.offline)  # fmt: skip
    except _DATA_ERRORS as e:
        log.info("details of plazas unavailable: %s", _short(e))
        got = ()
    plan.things = [(t.kind, _xz(geo.projection, t.lonlat), t.tags) for t in got]
    plan.fuel = [(p, " ".join((t.get("name") or t.get("brand") or "").split()),
                  t.get("fuel:diesel") == "yes") for p, t in _shops(geo, options)
                 if t.get("amenity") == "fuel"]  # fmt: skip
    out = [d for d, r in zip(plan.doors, plan.door_rank, strict=True) if r > 1]  # to a street
    plan.stops = plaza.stop_marks(plan.lanes, plan.points("stop"), out)
    return plan


def _lot_stop_signs(plan: plaza.PlazaPlan, ground) -> list[StreetItem]:
    marks = [s for s in plan.stops if s.sign is not None]
    if not marks:
        return []
    xz = np.array([s.sign for s in marks])
    y = np.asarray(ground(xz), np.float64)
    return [StreetItem("sign:stop", (float(p[0]), float(h), float(p[1])),
                       (float(s.facing[0]), float(s.facing[1])), "osm", ref="plaza")
            for s, p, h in zip(marks, xz, y, strict=True) if np.isfinite(h)]  # fmt: skip


def _places(
    geo, terrain, ground, osm: Places, aerial, walks, lot_ids, options, sc, tick=None,
    lots: plaza.PlazaPlan | None = None,
) -> PlacesBuild:
    """Plan the recognized places on the final terrain (`geometry.places.plan_places`)."""
    m = geo.model
    paved = corridor_polygon(m, m.outer)
    if sc.network is not None and not sc.network.paved.is_empty:
        paved = shapely.union(paved, sc.network.paved)
    surface = DrivableSurface.build(
        m, oneway=geo.oneway, net=sc.network, driving_side=geo.driving_side, section=geo.section
    )
    ctx = PlaceContext(
        projection=geo.projection, terrain=terrain, ground=ground,
        route_xz=geo.near_model.centre[:, [0, 2]],
        paved=paved, surface=surface, aerial=aerial, buildings=[b.ring for b in sc.buildings],
        walks=walks, reachable=lot_ids, water=sc.water, plaza=lots,
        stores=[plaza.Store.of(b) for b in sc.buildings if b.use or b.shops or b.canopy],
        posts=np.array([(i.position[0], i.position[2]) for i in sc.furniture.items]).reshape(-1, 2)
        if sc.furniture is not None else None,
    )  # fmt: skip
    if aerial is None:
        return plan_places(osm, ctx, options.place_options)
    late = aerial.prefetch_within(photo_jobs(osm, ctx, options.place_options), PLACE_PHOTOS_S, tick)
    before = aerial.src.hold  # set when the photos took too long already (`AerialGround`)
    if late:  # do without them rather than wait for a slow server one photo at a time
        aerial.src.hold = before or "the aerial photo server is slow"
        warnings.warn(f"{SLOW_PHOTOS}: {late} did not arrive in time, so some fields and parking "
                      "lots are plainer. The map works; build it again later for the full look.",
                      stacklevel=2)  # fmt: skip
    try:
        return plan_places(osm, ctx, options.place_options)
    finally:
        aerial.src.hold = before


def _harbour(geo, sc, ground, aerial, reachable, options, seed) -> harbours.Harbour | None:
    """The docks, boats and lighthouses near the route (`geometry.harbour`; failing soft)."""
    if not (options.places and options.place_options.water and len(sc.water)):
        return None
    features = options.osm_waterfront
    if features is None and options.osm_places is None:
        try:
            features = fetch_waterfront(_route_lonlat(geo), cache_dir=options.cache_dir,
                                        offline=options.offline)  # fmt: skip
        except (WaterfrontUnavailable, *_DATA_ERRORS) as e:
            warnings.warn(f"OSM piers and marinas unavailable ({_short(e)}); only docks "
                          "in the aerial photo near the road are built", stacklevel=2)  # fmt: skip
    m = geo.model
    # The asphalt only: in a boatyard the boats stand right up to the lanes, and in winter on
    # some of them, so those go by themselves.
    paved, lanes, top = corridor_polygon(m, m.half_width), [], ground
    if sc.network is not None:
        net, side = sc.network, sc.network.side_roads
        paved = shapely.union_all([paved] + [corridor_polygon(r.model, r.model.half_width)
                                             for r in side if r.highway != "service"])  # fmt: skip
        own = [r for r in side if r.highway == "service"]
        lanes = [shapely.LineString(r.xz) for r in own]
        around = [corridor_polygon(r.model, r.model.half_width + 2.5) for r in own]
        rest = net.polygons.get("asphalt", net.paved).difference(shapely.union_all(around))
        paved = shapely.union(paved, rest)
        if net.height is not None:
            shapely.prepare(net.paved)

            def top(xz):
                y = np.array(ground(xz), np.float64)
                on = shapely.contains_xy(net.paved, *np.asarray(xz, np.float64).T)
                if on.any():
                    y[on] = net.height(np.asarray(xz)[on])
                return y
    lots = [p.mesh for p in (sc.places.meshes if sc.places is not None else ())
            if p.name.startswith(("places_asphalt", "places_gravel", "1ROAD_places"))]  # fmt: skip
    got = harbours.plan_harbour(
        features or (), sc.water, geo.projection, pavement_height(lots, top),
        route_xz=geo.near_model.centre[:, [0, 2]], aerial=aerial,
        buildings=[b.polygon for b in sc.buildings], paved=paved, lanes=lanes, reachable=reachable,
        seed=seed,
    )  # fmt: skip
    return got or None


def _open_ground(geo, terrain, ground, aerial, corridor, options, sc) -> OpenGroundBuild | None:
    """Paths, squares, shop front pavements, golf courses and pools, on the ground the places
    leave free (`geometry.open_ground`; failing soft)."""
    osm = options.osm_ground
    if osm is None:
        try:
            osm = fetch_open_ground(_route_lonlat(geo, wide=True), cache_dir=options.cache_dir,
                                    offline=options.offline)  # fmt: skip
        except _DATA_ERRORS as e:
            warnings.warn(f"OSM paths and parks unavailable ({_short(e)})", stacklevel=2)
            osm = OpenGround()
    m, net = geo.model, sc.network
    masks = getattr(net, "masks", None)
    paved = corridor_polygon(m, m.outer)
    bands = net.urban_bands if net is not None else {}
    if net is not None and not net.paved.is_empty:
        paved = shapely.union(paved, net.paved)
        gravel = net.polygons.get("gravel")
        if gravel is not None and not gravel.is_empty:
            paved = shapely.union(paved, gravel)
    fronts = [g for g in (bands.get("front"), *route_fronts(m, masks)) if g is not None]
    taken = list(sc.places.taken) if sc.places is not None else []
    if net is not None:
        taken += [d.polygon for d in (*net.driveways, *net.decks)]
    if sc.water.ground is not None:  # the water that is drawn; footbridges cross it
        taken.append(sc.water.near)
    if sc.harbour is not None:
        taken += sc.harbour.footprints()
    if sc.landmarks is not None:  # railways, hydro towers
        taken.append(sc.landmarks.keep_clear)
    taken = [g for g in taken if g is not None and not g.is_empty]
    houses = [b.polygon for b in sc.buildings]
    if sc.footprints is not None:  # also those not drawn: the photo shows their roofs
        # (a drawn one may be cut back from the sidewalk: its outline here would leave a gap)
        drawn = shapely.STRtree(list(houses))
        for fp in sc.footprints.footprints:
            g = _footprint_polygon(fp, geo.projection)
            if g is None or g.is_empty:
                continue
            on = sum(houses[i].intersection(g).area for i in drawn.query(g, "intersects"))
            if on < 0.5 * g.area:
                houses.append(g)
    return plan_open_ground(osm, GroundContext(
        projection=geo.projection, terrain=terrain, ground=ground,
        route_xz=geo.near_model.centre[:, [0, 2]], paved=paved,
        walks=walk_area(bands, route_walks(m, geo.section, masks)),
        fronts=shapely.union_all(fronts) if fronts else None, corridor=corridor,
        buildings=[h for h in houses if h is not None and not h.is_empty], taken=taken,
        aerial=aerial, lawn_walks=net.lawn_walks if net is not None else (),
    ))  # fmt: skip


def _on_the_pavement(geo, net, roads, ground, options, sc) -> None:
    """The street trees' openings, and the mapped benches, bins and picnic tables."""
    og = sc.open_ground
    paving = [p.mesh for p in net.urban_pieces if p.name.startswith("1ROAD_fr_net")
              ] if net is not None else []  # fmt: skip
    paving += [*roads.urban.get("front", ()), *(
        g.mesh for g in og.meshes if g.material in ("concrete", "pavers", "wood"))]
    trees = sc.trees.xz if sc.trees is not None else np.zeros((0, 2))
    things = options.osm_things
    if things is None:
        try:
            things = fetch_things(_route_lonlat(geo, wide=True), cache_dir=options.cache_dir,
                                  offline=options.offline)  # fmt: skip
        except _DATA_ERRORS as e:
            log.info("no benches from OSM: %s", _short(e))
            things = ()
    solid = [b.polygon for b in sc.buildings]
    if net is not None:
        solid += [d.polygon for d in (*net.driveways, *net.decks)]
    if sc.places is not None:
        solid += sc.places.taken
    if sc.roadside is not None:
        solid += sc.roadside.plan.fence_area()
    posts = [trees, *(it.position[::2] for it in (
        *sc.street_items, *(sc.furniture.items if sc.furniture is not None else ())))]
    near = shapely.LineString(geo.near_model.centre[:, [0, 2]]).buffer(150.0, quad_segs=4)
    meshes, made = stand_things(things, geo.projection, paving, ground, og.walked, solid,
                                np.vstack([p for p in posts if len(p)] or [np.zeros((0, 2))]),
                                near)  # fmt: skip
    og.meshes += meshes
    og.built.update({k: n for k, n in made.items() if k != "left_out"})
    if made["left_out"]:
        og.skipped["bench or bin:in_the_way"] += made["left_out"]
    if len(trees):
        og.meshes += tree_pits(trees[sc.trees.height > 2.5], paving)


def _places_summary(pl: dict) -> str:
    built = pl.get("built") or {}
    kinds = ", ".join(f"{k} {v}" for k, v in built.items() if not k.startswith("photo:"))
    photo = pl.get("photo_found") or []
    props = pl.get("props") or {}
    return (
        f"places   {kinds or 'none'}; {pl.get('stalls', 0)} stalls, "
        f"{pl.get('drivable_lots', 0)} drivable lots; props "
        + (", ".join(f"{k} {v}" for k, v in props.items()) or "none")
        + (f"; photo found {len(photo)} track(s)" if photo else "")
        + (f"; skipped {pl['skipped']}" if pl.get("skipped") else "")
        + f"; {pl.get('vertices', 0):,} vertices, {pl.get('seconds', 0)} s"
    )


def _moved(feats: StreetFeatures | None, osm: NetworkData | None) -> StreetFeatures | None:
    """The street features at the nodes that `geo.splits` moved."""
    if feats is None or osm is None or osm.closing is None:
        return feats
    kind = {n.id: type(n) for n in feats.nodes}
    if not {*osm.closing.alias, *osm.closing.at} & {*kind}:
        return feats
    nodes = osm.closing.moved([OsmNode(n.id, (n.lon, n.lat), dict(n.tags)) for n in feats.nodes])
    first = next(iter(kind.values()))
    return dataclasses.replace(feats, nodes=tuple(
        first(id=n.id, lon=n.lonlat[0], lat=n.lonlat[1], tags=n.tags) for n in nodes))  # fmt: skip


def _control_nodes(feats: StreetFeatures) -> tuple[OsmNode, ...]:
    """The street features' junction control nodes as the network's tagged nodes."""
    keep = ("stop", "give_way", "traffic_signals")
    return tuple(
        OsmNode(n.id, (n.lon, n.lat), dict(n.tags))
        for n in feats.nodes
        if n.tags.get("highway") in keep
    )


def _crossing_nodes(feats: object) -> tuple[OsmNode, ...]:
    """The mapped pedestrian crossings among the street features."""
    if not isinstance(feats, StreetFeatures):
        return ()
    return tuple(
        OsmNode(n.id, (n.lon, n.lat), dict(n.tags))
        for n in feats.nodes
        if n.tags.get("highway") == "crossing"
    )


def _signal_nodes(sc: _Scenery) -> set[int]:
    """Route junctions the network controls with signals (`Junction.controls`)."""
    if sc.network is None:
        return set()
    return {int(j.node) for j in sc.network.junctions
            if any(c[-1] == "signal" for c in j.controls)}  # fmt: skip


TOWN_RADIUS_M = 150.0  # a point with TOWN_BUILDINGS town buildings this close is in a town
TOWN_BUILDINGS = 5


def _town_at(sc: _Scenery) -> Callable[[np.ndarray], bool] | None:
    """XZ -> True in a town: TOWN_BUILDINGS of the placed buildings in a town context
    (`geometry.buildings._town_context`) within TOWN_RADIUS_M. None without buildings."""
    town = [b.centroid for b in sc.buildings if b.town]
    if not sc.buildings:
        return None
    if not town:
        return lambda xz: False
    tree = cKDTree(np.array(town))

    def at(xz: np.ndarray) -> bool:
        p = np.asarray(xz, np.float64).reshape(-1)[:2]
        return len(tree.query_ball_point(p, TOWN_RADIUS_M)) >= TOWN_BUILDINGS

    return at


def _mapillary_layer(
    ll: np.ndarray, options: BuildOptions
) -> tuple[list[MapFeature], np.ndarray | None]:
    """Mapillary's detections and photo coverage along the route (`geo.mapillary`): the
    user's token, else $DRIFTMAPS_MAPILLARY_TOKEN, else the built-in one. Nothing when
    `options.mapillary` is off; on failure nothing either, with a warning (once per run for a
    revoked built-in token; none without any token, as the layer is simply off then)."""
    coverage = options.mapillary_coverage
    if options.mapillary_features is not None:
        return list(options.mapillary_features), coverage
    if not options.mapillary:
        return [], coverage
    token = resolve_token(options.mapillary_token)[0]
    try:
        mly = drop_stale(
            fetch_map_features(ll, token=token, cache_dir=options.cache_dir,
                               offline=options.offline or not token)
        )  # fmt: skip
        if coverage is None:
            coverage = fetch_image_points(
                ll, token=token, cache_dir=options.cache_dir,
                offline=options.offline or not token,
            )  # fmt: skip
        return mly, coverage
    except MapillaryRevoked as e:
        if take_revoked_notice():
            warnings.warn(str(e), stacklevel=3)
    except (MapillaryError, *_DATA_ERRORS) as e:
        if token:  # without a token the layer is simply off
            warnings.warn(f"Mapillary signs and poles unavailable ({_short(e)})", stacklevel=3)
    return [], None


def _road_points(m: RoadModel, net: RoadNetwork | None) -> np.ndarray:
    """(K, 2) centre points of the route and its paved side roads, a few metres apart."""
    parts = [m.centre[:, [0, 2]]]
    parts += [r.xz for r in (net.side_roads if net is not None else ()) if r.paved]
    return np.concatenate(parts)[::2] if parts else np.zeros((0, 2))


def _street_objects(geo: TrackGeometry, plan: FurniturePlan, surface: DrivableSurface, ways,
                    ground, sc: _Scenery, lidar: LidarDetail | None,
                    objects: StreetObjects | None) -> None:  # fmt: skip
    """Hook: `plan`'s poles, wires and street lights from the lidar and by street
    (geometry.street_plan). `surface`: what posts keep off, only up to the curb."""
    net = sc.network
    streets = streets_of(
        geo.model, ways, geo.way_id, net, geo.urban, _town_at(sc), geo.oneway, geo.section
    )
    sc.street = {"streets": streets, "surface": surface}
    sc.street["stats"] = plan_street_objects(
        plan, streets, surface, ground, objects=objects,
        covered=lidar.covered if lidar is not None else None,
        dense=lidar.dense if lidar is not None else None,
        medians=net.medians if net is not None else (),
        walks=walk_area(net.urban_bands if net is not None else None,
                        route_walks(geo.model, geo.section, getattr(net, "masks", None))),
        keep_off=net.driveway_area if net is not None else None,
        junctions=net.junction_xz if net is not None else None,
        houses=[p for p in (_footprint_polygon(fp, geo.projection) for fp in (
            sc.footprints.footprints if sc.footprints is not None else ()))
            if p is not None and not p.is_empty],
        boxes=sc.details is None,  # the detailed models make their own (detail.scene._boxes)
        hydrants=True,
    )  # fmt: skip
    models = [geo.model, *(sr.model for sr in (net.side_roads if net is not None else ()))]
    plan.items = onto_decks(plan.items, models)


def _detail_street(geo: TrackGeometry, sc: _Scenery, roads: RoadMeshes) -> None:
    """The second step of the detailed models: cars, yards and street objects."""
    m = geo.model
    net = sc.network
    paved = corridor_polygon(m, m.outer)
    walk = [*roads.urban.get("sidewalk", ()), *roads.urban.get("path", ())]
    if net is not None:
        if not net.paved.is_empty:
            paved = shapely.union(paved, net.paved)
        walk += [p.mesh for p in net.urban_pieces
                 if p.name.startswith(("1ROAD_sw_net", "1ROAD_pt_net"))]  # fmt: skip
    flat = [shapely.polygons(w.positions[:, [0, 2]][w.triangles]) for w in walk if w is not None]
    walks = shapely.union_all(np.concatenate(flat), grid_size=0.01) if flat else shapely.Polygon()
    places = [p.mesh for p in sc.places.meshes if p.name.startswith(
        ("places_asphalt", "places_gravel", "1ROAD_places", "places_water", "places_court",
         "places_track"))] if sc.places is not None else []  # fmt: skip
    ground = [shapely.polygons(w.positions[:, [0, 2]][w.triangles])
              for w in places if w is not None]  # fmt: skip
    areas = shapely.union_all(np.concatenate(ground), grid_size=0.01) if ground else None
    sc.details.plan_street(
        sc.buildings, paved=paved, sidewalks=walks,
        driveways=net.driveways if net is not None else (),
        stalls=sc.places.stall_rects if sc.places is not None else (),
        route_xz=geo.near_model.centre[:, [0, 2]], areas=areas,
        pavement=[p.mesh for p in sc.pieces if "_dw" in p.name]
        + [p.mesh for p in (sc.places.meshes if sc.places is not None else ())
           if p.name.startswith(("places_asphalt", "places_gravel", "1ROAD_places"))],
        parked=sc.parked.spots if sc.parked is not None else (),
    )  # fmt: skip


def _furniture(
    geo: TrackGeometry,
    ground: Callable[[np.ndarray], np.ndarray],
    options: BuildOptions,
    sc: _Scenery,
    street_items: Sequence[StreetItem],
    feats: object = _NOT_FETCHED,
    lidar: LidarDetail | None = None,
    objects: StreetObjects | None = None,
    mapillary: tuple[list[MapFeature], np.ndarray | None] | None = None,
) -> None:
    """Street furniture (`geometry.furniture`): fetch OSM nodes and Mapillary detections
    (each failing soft), plan every item with the other stages' `street_items`, and build the
    meshes and the route's markings."""
    ll = _route_lonlat(geo)
    osm = _street_features(geo, options) if feats is _NOT_FETCHED else feats
    osm = street_rest(osm, sc.marks)  # the big hydro lines are geometry.landmarks'
    sc.street_features = osm
    mly, coverage = mapillary if mapillary is not None else _mapillary_layer(ll, options)
    m = geo.model
    surface = DrivableSurface.build(
        m, oneway=geo.oneway, net=sc.network, driving_side=geo.driving_side, section=geo.section
    )
    if geo.area is not None and sc.network is not None:
        geo.area.furniture(geo, ground, options, sc, street_items, osm, mly, coverage,
                           _town_at(sc), _signal_nodes(sc),
                           lambda plan, surface, ways: _street_objects(
                               geo, plan, surface, ways, ground, sc, lidar, objects))  # fmt: skip
        return
    plan = plan_furniture(
        m, geo.projection, geo.route, ground, s_range=(geo.s_a, geo.s_b), way_id=geo.way_id,
        items=street_items, osm=osm, mapillary=mly, coverage=coverage, surface=surface,
        options=options.furniture_options, lanes=geo.lane_layout, urban=geo.urban,
        town_at=_town_at(sc), signal_nodes=_signal_nodes(sc), network=sc.network,
        route_oneway=geo.oneway,
    )  # fmt: skip
    bands = sc.network.urban_bands if sc.network is not None else {}
    _street_objects(geo, plan, street_surface(surface, bands), geo.route.ways, ground, sc, lidar,
                    objects)  # fmt: skip
    sc.furniture = plan
    names = street_names(plan.items, plan.signals)
    sc.furniture_names = tuple(sorted(names, key=names.get))
    way_id = geo.way_id if len(geo.way_id) == len(m) else None
    tree = cKDTree(m.centre[:, [0, 2]])

    def speed_at(xz: np.ndarray) -> int | None:
        if way_id is None:
            return None
        wid = int(way_id[tree.query(np.asarray(xz, float).reshape(2))[1]])
        return parse_speed((geo.route.ways.get(wid) or {}).get("maxspeed"))

    drawn = plan if sc.details is None else sc.details.plain_furniture(plan)  # detailed models
    sc.furniture_meshes = furniture_meshes(
        drawn, m, s_range=(geo.s_a, geo.s_b), verge_m=options.verge_m, names=names,
        speed_at=speed_at, options=options.furniture_options,
    )  # fmt: skip
    for name, mesh in marking_meshes(plan.markings, m, options.furniture_options.cell_m):
        sc.pieces.append(ScenePiece(name, "paint_white", mesh, dict(DECAL_FLAGS)))
    if plan.mapillary_used and MAPILLARY_ATTRIBUTION not in sc.attributions:
        sc.attributions.append(MAPILLARY_ATTRIBUTION)


def _driveway_area(net: RoadNetwork | None) -> shapely.Geometry | None:
    polys = [d.polygon for d in net.driveways] if net is not None else []
    return shapely.union_all(polys) if polys else None


def _street_trees(geo: TrackGeometry, ground, options, track_id: str, sc: _Scenery, exclude,
                  lidar: LidarDetail | None, objects: StreetObjects | None) -> None:  # fmt: skip
    """Hook: street trees, wood edges and trunk colliders (`geometry.street_trees`)."""
    net, surface = sc.network, (sc.street or {}).get("surface")
    if surface is None:
        surface = DrivableSurface.build(
            geo.model, oneway=geo.oneway, net=net, driving_side=geo.driving_side,
            section=geo.section,
        )
        surface = street_surface(surface, net.urban_bands if net is not None else {})
    houses = [b.polygon for b in sc.buildings]
    if sc.details is not None:  # detailed models: porches, fences, boxes on the lawn
        houses += sc.details.obstacles
    if sc.footprints is not None:
        houses += [_footprint_polygon(fp, geo.projection) for fp in sc.footprints.footprints]
    if sc.landmarks is not None:  # railways, towers (geometry.landmarks)
        houses.append(sc.landmarks.keep_clear)
    low_leaves = None
    if sc.roadside is not None:  # no tree in a fence (geometry.roadside)
        houses += sc.roadside.plan.fence_area()
        low_leaves = sc.roadside.low_leaves(lidar.covered) if lidar is not None else None
    if sc.harbour is not None:  # a mast is no tree
        houses += [*sc.harbour.footprints(), sc.harbour.yard()]
    houses = [p for p in houses if p is not None and not p.is_empty]
    walks = walk_area(net.urban_bands if net is not None else None,
                      route_walks(geo.model, geo.section, getattr(net, "masks", None)))  # fmt: skip
    if sc.open_ground is not None and not sc.open_ground.solid.is_empty:  # paths, pools
        solid = sc.open_ground.solid
        walks = solid if walks is None else shapely.union(walks, solid)
    clear = options.verge_m + TREE_WALL_MARGIN_M
    sc.trees, stats = refine_trees(
        sc.trees, (sc.street or {}).get("streets", ()), surface,
        sc.furniture.items if sc.furniture is not None else (),
        crowns=objects.crowns if objects is not None else None,
        covered=lidar.covered if lidar is not None else None,
        buildings=shapely.union_all(houses) if houses else None, walks=walks,
        driveways=_driveway_area(net), junctions=net.junction_xz if net is not None else None,
        medians=net.medians if net is not None else (), exclude=exclude, clear_m=clear,
        seed=track_id, low_leaves=low_leaves,
    )  # fmt: skip
    sc.street = {**(sc.street or {}), "trees": stats}
    for name, mesh in trunk_colliders(sc.trees, surface, ground, within_m=clear):
        sc.trunk_walls.append((name, mesh))


# --------------------------------------------------------------------------------------------
# The strip beside the road (geometry.roadside)
# --------------------------------------------------------------------------------------------


def _roadside_stage(geo, net, lidar, mly, ground, options, sc) -> list[StreetItem]:
    """Hook: read what the fences and the long grass are planned from, before the lidar drops
    its loose points. Returns the boxes and hydrants for the furniture."""
    if not options.roadside:
        return []
    osm = options.roadside_osm
    if osm is None:
        try:
            osm = fetch_roadside_osm(_route_lonlat(geo, wide=True), cache_dir=options.cache_dir,
                                     offline=options.offline)  # fmt: skip
        except _DATA_ERRORS as e:
            warnings.warn(f"OSM fences and fields unavailable ({_short(e)})", stacklevel=2)
    low = low_points(lidar, _road_points(geo.model, net)) if lidar is not None else None
    sc.roadside = RoadsideStage(low, osm, options.roadside_options)
    if not options.furniture or net is None:
        return []
    hard = shapely.union(corridor_polygon(geo.model, geo.model.outer), net.paved)
    signals = [j.xz for j in net.junctions if any(c[-1] == "signal" for c in j.controls)]
    items = small_items(
        geo.projection, ground, hard, features=(mly[0] if mly is not None else None) or (),
        nodes=osm.nodes if osm is not None else (), signals=np.array(signals).reshape(-1, 2),
        blocked=shapely.union_all([d.polygon for d in net.driveways]
                                  + [b.polygon for b in sc.buildings]),
        centre_xz=geo.model.centre[:, [0, 2]] if geo.area is None else None,
    )  # fmt: skip
    if geo.area is not None:
        box = geo.area.network
        items = [i for i in items if box.contains(np.array([i.position[0], i.position[2]]))[0]]
    return items


def _roadside_fences(geo, net, aerial, lidar, ground, options, sc) -> None:
    """Hook: the fences, before the trees."""
    prints = sc.footprints.footprints if sc.footprints is not None else ()
    barriers = span_lines(geo.model, sc.spans)
    for b in sc.osm_barrier_ways:
        e, n = geo.projection.to_enu(b.lonlat[:, 0], b.lonlat[:, 1])
        barriers.append(np.stack([e, -n], axis=1))

    def photo(xz: np.ndarray) -> np.ndarray:
        try:
            aerial.prefetch(xz, 0.1)
            return aerial.sample_at(xz, 0.1)
        except _DATA_ERRORS:
            return np.full((len(xz), 4), np.nan)

    items = sc.furniture.items if sc.furniture is not None else ()
    sc.roadside.plan_fences(
        geo, net, ground=ground, buildings=sc.buildings,
        footprints=[_footprint_polygon(f, geo.projection) for f in prints],
        driveways=_driveway_area(net), views=sign_views(items), places=sc.places,
        details=sc.details, lidar=lidar, barriers=barriers, verge_m=options.verge_m,
        photo=photo if aerial is not None else None,
        clear=sc.landmarks.keep_clear if sc.landmarks is not None else None,
    )  # fmt: skip


def _roadside_dress(geo, terrain, aerial, options, track_id: str, sc) -> None:
    """Hook: long grass, wood edges and the horizon, after the trees."""
    try:
        sc.roadside.dress(
            sc.trees, terrain=terrain, photo=aerial.sample if aerial is not None else None,
            landcover=_landcover_fn(geo, options) if options.trees else None, seed=track_id,
        )  # fmt: skip
    except _DATA_ERRORS as e:
        warnings.warn(f"no tree line on the horizon ({_short(e)})", stacklevel=2)


def _trees(
    geo: TrackGeometry,
    canopy: CanopyFn | None,
    options: BuildOptions,
    track_id: str,
    sc: _Scenery,
    crowns: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    lidar: LidarDetail | None = None,
    objects: StreetObjects | None = None,
    ground: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    density = max(0.0, float(options.scenery_density))
    if canopy is None or density <= 0.0:
        return
    vopt = options.vegetation
    vopt = dataclasses.replace(
        vopt,
        clearance_m=max(vopt.clearance_m, options.verge_m + TREE_WALL_MARGIN_M),
        max_trees=int(round(vopt.max_trees * density)),
        max_trees_per_km=vopt.max_trees_per_km * density,
    )
    landcover = _landcover_fn(geo, options)
    exclude = _tree_exclusion(geo, sc)
    try:
        sc.trees = place_trees(
            geo.near_model, canopy, landcover=landcover, exclude=exclude, seed=track_id,
            options=vopt,
            crowns=crowns,
        )
    except _DATA_ERRORS as e:
        warnings.warn(f"lidar canopy unavailable ({_short(e)}); no trees", stacklevel=2)
        return
    if ground is not None:
        _street_trees(geo, ground, options, track_id, sc, exclude, lidar, objects)
    if sc.footprints is not None and sc.footprints.footprints:
        sc.footprints_masked = True
        sc.attributions += [a for a in sc.footprints.attributions if a not in sc.attributions]
    if len(sc.trees) == 0 and region_of(
        np.array([geo.route.pins[0].snap_lon]), np.array([geo.route.pins[0].snap_lat])
    )[0] not in ("CA", "CA-border"):
        warnings.warn("no trees: lidar canopy heights exist only in Canada", stacklevel=2)
    sc.attributions += [a for a in sc.trees.attributions if a not in sc.attributions]


TREE_BUILDING_BUFFER_M = 2.0  # no tree trunk this close to any building footprint


def _footprint_polygon(fp: Footprint, projection: LocalProjection) -> shapely.Geometry | None:
    if len(fp.lonlat) < 4:
        return None
    e, n = projection.to_enu(fp.lonlat[:, 0], fp.lonlat[:, 1])
    return shapely.make_valid(shapely.Polygon(np.stack([e, -n], axis=1)))




def _tree_exclusion(geo: TrackGeometry, sc: _Scenery) -> shapely.Geometry | None:
    """Where no tree may stand: EVERY fetched building footprint, also the ones not drawn
    (in the wall corridor, too small, ...), and the drawn buildings, buffered 2 m. The lidar
    canopy sees roofs as tall flat "trees", so without this a house that is not drawn becomes
    a clump of trees. `place_trees` also masks the canopy there before looking for tree tops."""
    polys = [b.polygon for b in sc.buildings]
    if sc.footprints is not None:
        polys += [_footprint_polygon(fp, geo.projection) for fp in sc.footprints.footprints]
    if sc.network is not None and not sc.network.paved.is_empty:
        # Side roads, junctions, islands: trees stay out of their wall corridor too.
        verge = sc.network.stats.get("verge_m", 4.0)
        polys.append(
            sc.network.paved.buffer(float(verge) + TREE_WALL_MARGIN_M - TREE_BUILDING_BUFFER_M)
        )
    if sc.water.ground is not None:  # the water that is drawn
        polys.append(sc.water.near)
    if sc.details is not None:  # detailed models
        polys.append(sc.details.porches)
    if sc.open_ground is not None:  # paths and pools
        polys.append(sc.open_ground.solid)
    if sc.network is not None:  # no tree on a driveway (2 m clear, like buildings)
        polys += [d.polygon for d in (*sc.network.driveways, *sc.network.decks)]
    if sc.furniture is not None:  # no tree through a hydro pole or its wires' first metres
        polys += [shapely.Point(it.position[0], it.position[2]) for it in sc.furniture.items
                  if it.kind == POLE_UTILITY]  # fmt: skip
        # ... nor in front of a sign, as its drivers see it.
        polys.append(sign_views(sc.furniture.items))
    if sc.harbour is not None:  # a mast is no tree
        polys += [*sc.harbour.footprints(), sc.harbour.yard()]
    if sc.landmarks is not None:  # nor on a railway or in a hydro tower
        polys.append(sc.landmarks.keep_clear)
    if sc.places is not None:  # ... nor on a plaza's lane or against its signs
        polys += [g.buffer(1.0 - TREE_BUILDING_BUFFER_M) for g in sc.places.no_trees]
    polys = [p for p in polys if p is not None and not p.is_empty]
    if not polys:
        return None
    return shapely.union_all(shapely.buffer(np.array(polys), TREE_BUILDING_BUFFER_M))


def _conflation_stats(fps: BuildingFootprints | None) -> dict:
    rep = fps.report if fps is not None else None
    if rep is None:
        return {}
    return {
        "kept": dict(rep.kept),
        "same_building": rep.matched,
        "overlapping": rep.overlapping,
        "lidar_cut": rep.cut,
        "unconfirmed": rep.unconfirmed,
        "too_small": rep.small,
        "demolished": list(rep.demolished),
    }


def _scenery_stats(sc: _Scenery, geo: TrackGeometry, extra: Mapping[str, object]) -> dict:
    m = geo.model
    tree_stats: TreeStats = extra["trees"]  # type: ignore[assignment]
    bld_stats: BuildingStats = extra["buildings"]  # type: ignore[assignment]
    trees = sc.trees.counts() if sc.trees is not None else TreeSet.empty().counts()
    trees.update(meshes=tree_stats.meshes, vertices=tree_stats.vertices, built=tree_stats.trees)
    barriers: dict[str, float] = {}
    for span in sc.spans:
        key = f"{span.kind} ({span.source})"
        barriers[key] = barriers.get(key, 0.0) + span.length
    bridges = []
    for p in sc.plans:
        s = np.linspace(p.s0, p.s1, 50)
        c = np.stack([np.interp(s, m.s, m.centre[:, k]) for k in range(3)], axis=1)
        bridges.append(
            {
                "from_a_m": p.s0 - geo.s_a,
                "length_m": p.length,
                "piers": len(p.piers),
                "solid": p.solid,
                "railing": p.railing,
                "max_height_m": float(np.nanmax(c[:, 1] - sc.ground(c[:, [0, 2]]), initial=0.0)),
            }
        )
    return {
        "trees": trees,
        "buildings": {
            "buildings": bld_stats.buildings,
            "meshes": bld_stats.meshes,
            "vertices": bld_stats.vertices,
            "colliding": bld_stats.colliding,
            "height_source": dict(bld_stats.by_height_source),
            "roofs": dict(bld_stats.by_roof),
            "footprints_osm": sc.footprints.osm_count if sc.footprints else 0,
            "footprints_microsoft": sc.footprints.ms_count if sc.footprints else 0,
            "footprints_found": dict(sc.footprints.found) if sc.footprints else {},
            "conflation": _conflation_stats(sc.footprints),
            "categories": dict(bld_stats.by_category),
            "placement": dict(sc.building_report),
            "sources": dict(bld_stats.by_source),
            "doors": bld_stats.doors,
            "mesh_bytes": bld_stats.mesh_bytes,
        },
        "barriers_m": barriers,
        "osm_barriers": sc.osm_barriers,
        "user_spans": sc.user_spans,
        "warrant_spans": sc.warrant_spans,
        "bridges": bridges,
        "deck_intrusion_m": sc.deck_intrusion_m,
        "terrain_points_clamped": sc.terrain_clamped,
        "terrain_triangles_dropped": sc.terrain_dropped,
        "furniture": _furniture_stats(sc),
        "street_objects": {k: v for k, v in (sc.street or {}).items() if k in ("stats", "trees")},
        "aerial": dict(sc.aerial),
        "lidar": dict(sc.lidar),
        "places": sc.places.stats() if sc.places is not None else {},
        "landmarks": sc.landmarks.stats() if sc.landmarks is not None else {},
        "open_ground": sc.open_ground.stats() if sc.open_ground is not None else {},
        **({"models": sc.details.stats()} if sc.details is not None else {}),
        **({"parked_cars": sc.parked.summary()} if sc.parked is not None else {}),
        **({"harbour": sc.harbour.summary()} if sc.harbour is not None else {}),
        **({"roadside": sc.roadside.stats()} if sc.roadside is not None else {}),
    }


def _furniture_stats(sc: _Scenery) -> dict:
    plan = sc.furniture
    if plan is None:
        return {}
    return {
        "items": len(plan.items),
        "by_kind": {k: dict(sorted(v.items())) for k, v in sorted(plan.counts.items())},
        "wire_spans": len(plan.wires),
        "markings": len(plan.markings),
        "mapillary_used": plan.mapillary_used,
        "mapillary_photo_coverage": round(plan.covered_fraction, 3),
        "meshes": len(sc.furniture_meshes),
        "route_controls": [c for c in plan.controls if c["control"]],
        "mapillary_driveways": plan.driveways,
        "clearance": plan.clearance,
        "standard_signs": plan.standard,
        "signals": plan.signals.stats()
        | {"stops_dropped": plan.stops_under_signals, "stations": plan.signal_stations},
    }


# --------------------------------------------------------------------------------------------
# Credits
# --------------------------------------------------------------------------------------------


def _merge_notices(notices: Sequence[str]) -> list[str]:
    """One line per credit: "label: text" notices with the same text (e.g. the HRDEM licence
    for the elevation and for the tree heights) become one "label; label: text" line."""
    order: list[str] = []
    labels: dict[str, list[str]] = {}
    for notice in notices:
        label, sep, body = notice.partition(": ")
        key = body if sep else notice
        if key not in labels:
            order.append(key)
            labels[key] = []
        if sep and label not in labels[key]:
            labels[key].append(label)
    return [f"{'; '.join(labels[k])}: {k}" if labels[k] else k for k in order]


def _licence(geo: TrackGeometry, sc: _Scenery | None = None) -> tuple[list[str], list[str]]:
    """LICENSE-DATA.txt keys (`DATA_SOURCES`) and extra notices, duplicates merged."""
    keys = ["osm"]
    extra: list[str] = []
    for name, info in sorted(geo.elevation.info.items()):
        key = _LICENCE_KEYS.get(name)
        if key and key in DATA_SOURCES:
            if key not in keys:
                keys.append(key)
        else:
            extra.append(f"Elevation ({info.title}): {info.attribution}")
    if sc is not None:
        extra += sc.attributions
        osm_furniture = sc.furniture is not None and bool(
            sc.furniture.osm_nodes or sc.furniture.osm_lines
        )
        if OSM_BUILDINGS_ATTRIBUTION in extra or sc.osm_barrier_ways or osm_furniture:
            # One OSM credit for the road, the buildings, the barriers and the furniture.
            extra = [a for a in extra if a != OSM_BUILDINGS_ATTRIBUTION]
            keys[keys.index("osm")] = "osm_scenery"
    return keys, _merge_notices(extra)


_BUILDING_CREDITS = {
    "osm": "OpenStreetMap",
    "nrcan": "NRCan lidar",
    "burlington": "City of Burlington",
    "milton": "Town of Milton",
    "oakville": "Town of Oakville",
    "microsoft": "Microsoft footprints",
}


def _building_credit(sc: _Scenery) -> str:
    """The sources of the drawn buildings, as "OpenStreetMap, NRCan lidar and ..."."""
    used: set[str] = set()
    fps = {f.id: f for f in sc.footprints.footprints} if sc.footprints is not None else {}
    for b in sc.buildings:
        f = fps.get(b.id)
        for sid in (b.id, *(f.also if f is not None else ())):
            head = sid.split(":", 1)[0]
            used.add("microsoft" if head == "ms" else head)
    names = [v for k, v in _BUILDING_CREDITS.items() if k in used]
    if len(names) <= 1:
        return names[0] if names else "OpenStreetMap"
    return ", ".join(names[:-1]) + " and " + names[-1]


def _osm_ref(footprint_id: str) -> tuple[str, int] | None:
    """("way" | "relation", id) of an OSM footprint id ("osm:w1", "osm:r2.0")."""
    head, _, rest = footprint_id.partition(":")
    if head != "osm" or rest[:1] not in ("w", "r"):
        return None
    return ("way" if rest[0] == "w" else "relation"), int(rest[1:].split(".")[0])


def _lonlat_list(lonlat: np.ndarray) -> list[list[float]]:
    return [[round(float(lon), 7), round(float(lat), 7)] for lon, lat in lonlat]


def _scenery_features(sc: _Scenery) -> list[dict]:
    """route_osm.geojson features for the OSM buildings (drawn, or used to keep trees off)
    and barrier ways the build used (ODbL: the OSM data in the track is listed with it)."""
    features = []
    drawn = {b.id for b in sc.buildings}
    kept = sc.footprints.footprints if sc.footprints is not None else []
    for f in kept:  # an OSM way merged into a drawn building (its tags were used)
        if f.id in drawn:
            drawn.update(f.also)
    fps = kept
    if sc.footprints is not None and sc.footprints.osm is not None:
        fps = sc.footprints.osm
    for fp in fps:
        ref = _osm_ref(fp.id)
        if ref is None or not (fp.id in drawn or sc.footprints_masked):
            continue
        kind, oid = ref
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [_lonlat_list(fp.lonlat)]},
                "properties": {
                    f"osm_{kind}_id": oid,
                    "osm_url": f"https://www.openstreetmap.org/{kind}/{oid}",
                    "use": "building" if fp.id in drawn else "tree mask",
                    "tags": dict(sorted(fp.tags.items())),
                },
            }
        )
    plan, feats = sc.furniture, sc.street_features
    if plan is not None and feats is not None:
        used = set(plan.osm_nodes)
        for n in feats.nodes:
            if n.id in used:
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": _lonlat_list(
                            np.array([[n.lon, n.lat]]))[0]},
                        "properties": {
                            "osm_node_id": n.id,
                            "osm_url": f"https://www.openstreetmap.org/node/{n.id}",
                            "use": "street furniture",
                            "tags": dict(sorted(n.tags.items())),
                        },
                    }
                )  # fmt: skip
        lines = set(plan.osm_lines)
        for w in feats.power_lines:
            if w.id in lines:
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {"type": "LineString", "coordinates": _lonlat_list(w.lonlat)},
                        "properties": {
                            "osm_way_id": w.id,
                            "osm_url": f"https://www.openstreetmap.org/way/{w.id}",
                            "use": "power line (poles)",
                            "tags": dict(sorted(w.tags.items())),
                        },
                    }
                )
    for b in sc.osm_barrier_ways:
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": _lonlat_list(b.lonlat)},
                "properties": {
                    "osm_way_id": b.id,
                    "osm_url": f"https://www.openstreetmap.org/way/{b.id}",
                    "use": "barrier",
                    "tags": dict(sorted(b.tags.items())),
                },
            }
        )
    return features


def _geojson(geo: TrackGeometry, sc: _Scenery | None = None) -> str:
    route = geo.route
    features = []
    edges = route.edges
    start = 0
    for i in range(1, len(edges) + 1):
        if i < len(edges) and edges[i].way == edges[start].way:
            continue
        ids = [edges[start].u] + [e.v for e in edges[start:i]]
        coords = [[round(c, 7) for c in route.nodes[n]] for n in ids]
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "osm_way_id": edges[start].way,
                    "osm_url": f"https://www.openstreetmap.org/way/{edges[start].way}",
                    "tags": dict(sorted(route.ways[edges[start].way].items())),
                },
            }
        )
        start = i
    doc = {
        "type": "FeatureCollection",
        "attribution": OSM_ATTRIBUTION,
        "license": "ODbL-1.0 (https://opendatacommons.org/licenses/odbl/1-0/)",
        "osm_base": route.osm_base,
        "pins": [{"lat": p.lat, "lon": p.lon} for p in route.pins],
        "features": features + (_scenery_features(sc) if sc is not None else []),
    }
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


# --------------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------------


def build_track(route: Route, out_dir: Path, options: BuildOptions | None = None) -> BuildResult:
    """Build `<out_dir>/<track_id>/` from a route. An existing folder of that id is replaced
    if drift-maps made it (or `options.force`); otherwise `TrackFolderError` is raised before
    anything is built."""
    options = options or BuildOptions()
    sturdy_overlays()
    keep_in(options.cache_dir)
    t0 = time.perf_counter()
    track_id = validate_track_id(options.track_id or make_track_id(options.name))
    out_dir = Path(out_dir)
    track_dir = out_dir / track_id
    check_track_folder(track_dir, force=options.force)  # fail before the slow part
    notes: list[str] = []

    now: list = ["", 0.0]  # the step under way, for the photo count

    def progress(step: str, fraction: float) -> None:
        now[:] = [step, fraction]
        if options.progress is not None:
            options.progress(step, fraction)

    def photo_came(n: int) -> None:  # so that a slow download doesn't look like a frozen app
        step, fraction = now
        if not step.endswith(")"):
            options.progress(f"{step} ({n} photos downloaded)", fraction)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        progress("Getting elevation and shaping the road", 0.0)
        osm_net = None
        if options.network or (options.real_run_ends and not route.closed):
            osm_net = _fetch_network(route, options)
            if osm_net is not None:
                osm_net = dataclasses.replace(osm_net, ways=open_streets(osm_net.ways))
        if osm_net is not None and options.area is None:  # (an area plan did it already)
            osm_net = dataclasses.replace(osm_net, ways=paved_streets(
                osm_net.ways, route.polyline(step_m=5.0).lonlat,
                options.network_options.radius_m))  # fmt: skip
            pins = (route.edges[0].way, route.edges[-1].way)
            osm_net, closing = close_splits(osm_net, route.projection(), pins)
            route = close_route(route, closing)
        ends: tuple[Continuation | None, Continuation | None] = (None, None)
        if osm_net is not None and options.real_run_ends and not route.closed:
            ends = route_continuations(
                route, osm_net.ways, run_up_length_m(options), options.run_off_m
            )
        if options.area is not None:  # free roam: the spine's own ends
            ends = options.area.plan.ends
        geo = prepare_geometry(route, options, ends)
        geo.area = options.area
        walks, bike_paths, walk_credits = _sidewalk_lines(geo, options)
        urban_ctx = _urban_context(geo, osm_net, [*walks, *bike_paths])
        _route_lanes(geo, urban_ctx, osm_net)
        walk_index = SidewalkIndex(walks, bike_paths) if walks or bike_paths else None
        _route_section(geo, walk_index)
        t_aerial = time.perf_counter()
        aerial = _aerial(geo, options)
        if aerial is not None and options.progress is not None:
            aerial.src.notify = photo_came
        photo_roads: PhotoRoads | None = None
        lidar_args = {"offline": options.offline, "reader": options.lidar_reader}
        lidar_cache = Path(options.cache_dir or default_cache_dir())
        curbs = open_curbs(geo.projection, lidar_cache, options.lidar, **lidar_args)
        edge_fix = EdgeFix() if aerial is not None and options.aerial.edges else None
        if edge_fix is not None:
            progress("Reading the aerial photo", 0.2)
            centre0 = geo.model.centre
            _route_edges(geo, aerial, edge_fix)
            geo.query_centre = geo.model.centre  # (downloads stay cached as the fit improves)
            photo_roads = _photo_roads(geo, aerial, osm_net, centre0, curbs, walk_index)
            _route_lanes(geo, urban_ctx, osm_net)
            _route_section(geo, walk_index)
        t_aerial = time.perf_counter() - t_aerial
        room: MedianRoom | None = None
        if osm_net is not None and options.network:
            before = geo.model
            room = _median_room(geo, osm_net)
            if geo.model is not before:
                _route_lanes(geo, urban_ctx, osm_net)
                _route_section(geo, walk_index)
        feats: StreetFeatures | None | object = _NOT_FETCHED
        if osm_net is not None and options.network and not osm_net.nodes:
            # The tile fallback knows no tagged nodes: take the junction controls from the
            # street features (fetched once, for the furniture too), when they can be had.
            feats = _moved(_street_features(geo, options), osm_net)
            if feats is not None:
                osm_net = dataclasses.replace(osm_net, nodes=_control_nodes(feats))
        mly: tuple[list[MapFeature], np.ndarray | None] | None = None
        if osm_net is not None and options.network and options.furniture:
            # The junctions' control also goes by the photographed signs and the crossings.
            if feats is _NOT_FETCHED:
                feats = _moved(_street_features(geo, options), osm_net)
            mly = _mapillary_layer(_route_lonlat(geo), options)
        street_items: list[StreetItem] = []
        net: RoadNetwork | None = None
        lidar: LidarDetail | None = None
        lights: SignalArms | None = None
        if options.area is None:
            # Hook: lidar point clouds (geometry.lidar_detail); None = off, no coverage or failed.
            progress("Reading the lidar point clouds", 0.27)
            lidar = open_lidar(geo.model, geo.projection, lidar_cache, options.lidar,
                               **lidar_args)  # type: ignore[arg-type]  # fmt: skip
            lights = lidar.signal_arms() if lidar is not None else None
        if osm_net is not None and options.network:
            if options.area is not None:  # its lidar follows the streets the network builds
                progress("Looking for traffic lights in the lidar", 0.27)
                lights = junction_lights(_busy_junctions(osm_net, geo.projection), geo.projection,
                                         lidar_cache, options.lidar, **lidar_args)  # fmt: skip
            progress("Building side roads, junctions and roundabouts", 0.3)
            photo_fix = side_width_fn(aerial, edge_fix) if edge_fix is not None else None

            def width_fix(xz, half, shoulder, curbed):
                if photo_fix is not None:
                    half = photo_fix(xz, half, shoulder, curbed)
                return room.fit(xz, half)

            net = _network(
                geo, osm_net, ends, options, urban_ctx, walk_index, width_fix,
                crossings=_crossing_nodes(feats) if options.furniture else (),
                seen=signs_seen(mly[0], geo.projection) if mly is not None else (),
                photo_roads=photo_roads, lights=lights,
                curbs=curbs,
                bare=plaza.bare_sides(aerial) if aerial is not None else None,
                front=_paved_front(geo, options, aerial),
                refuges=() if osm_net.closing is None else islands_of(
                    osm_net.closing.splits, geo.projection, aerial),
            )  # fmt: skip
            geo.model = net.model  # heights moved onto roundabout planes
            _clear_paint(geo, net)
        m = geo.model
        area = options.area if net is not None else None  # free roam (geometry.area)
        near_model = area.make_tour(net) if area is not None else m  # "near the road" is this
        del lights
        if options.area is not None:
            progress("Reading the lidar point clouds", 0.33)
            lidar = open_lidar(near_model, geo.projection, lidar_cache, options.lidar,
                               **lidar_args)  # type: ignore[arg-type]  # fmt: skip
        terrain_fn = _terrain_height_fn(geo)
        if lidar is not None:
            terrain_fn = lidar.terrain_fn(terrain_fn, near_model)
        progress("Building the road and terrain", 0.35)
        roads = build_road_meshes(
            m,
            chunk_m=options.chunk_m,
            keep=net.masks if net else None,
            lines=geo.paint,
            section=geo.section,
        )
        sides = roads.left_outer, roads.right_outer
        if net is not None:
            sides = tuple(level_lots(net, edge) for edge in sides)
        ground_args = (
            m,
            *sides,
            terrain_fn,
            options.terrain,
            _terrain_extra(net),
        )
        if area is not None:
            ground_args = area.terrain(net, *sides, terrain_fn)
        # Hook: water (geometry.water): where it is and how high, before anything is placed.
        places_osm = _places_osm(geo, options)
        water = WaterPlan()
        with _extra("water"):
            water = _water_plan(geo, options, terrain_fn, aerial, places_osm)
        over_water: list[WaterDeck] = []
        if area is not None and len(water):  # free roam: bridges open underneath
            over_water = water_decks(net, water, area.network.low_bridges)
            ground_args = open_ground(ground_args, over_water)
        terrain = build_terrain(*ground_args, water=water.ground)
        corridor = corridor_polygon(m, m.outer + options.verge_m)
        fine_zone = None
        if net is not None and not net.paved.is_empty:
            fine_zone = corridor.buffer(1.0)  # the route's walls keep their 2 m spacing
            corridor = shapely.union(corridor, net.corridor(options.verge_m))
        # Recognized places: their OSM data; the parking lots touching the drivable corridor
        # join the hidden walls' corridor (geometry.places.drivable_corridor).
        wall_corridor, lot_ids = corridor, frozenset()
        lot_plan: plaza.PlazaPlan | None = None  # hook: geometry.plazas
        if places_osm is not None and options.place_options.drivable_lots:
            with _extra("plaza entrances and lanes"):
                plan = _plaza_plan(geo, places_osm, osm_net, net, corridor, options, area,
                                   near_model.centre[:, [0, 2]])  # fmt: skip
                terrain = plaza.ease_ground(terrain, plan)
                lot_plan = plan
            wall_corridor, lot_ids = drivable_corridor(
                places_osm, geo.projection, corridor,
                lot_plan.zone if lot_plan is not None else shapely.Polygon(),
            )  # fmt: skip
        if area is not None:  # free roam: only ground a car can reach is physical
            area.reach(terrain, wall_corridor)
        lines = wall_lines(wall_corridor, fine_zone=fine_zone)
        if net is not None:
            lines.rings += net.island_walls

        # The ground in the terrain's holes (network surfaces): never a deck's height, as a
        # road passing under a bridge is nearer the deck's centre line than its own.
        on_ground = m.centre[~np.asarray(m.bridge, bool).reshape(-1)]
        if not len(on_ground):
            on_ground = m.centre
        centres = on_ground if net is None else np.concatenate([on_ground, net.centre_points()])
        centre_tree = cKDTree(centres[:, [0, 2]])

        def road_height(xz: np.ndarray) -> np.ndarray:
            return centres[centre_tree.query(xz)[1], 1]

        # Scenery (scenery.md §7): bridges first (they may lower the terrain under a deck).
        progress("Adding bridges, walls and guardrails", 0.45)
        sc = _Scenery()
        sc.water = water
        sc.attributions += walk_credits
        terrain = _bridges(geo, terrain, options, road_height, sc,
                           [*(net.decks if net is not None else ()),
                            *(d for d in over_water if not d.spine)])  # fmt: skip
        ground = _ground_fn(terrain, road_height, over_water)
        sc.ground = ground
        if aerial is not None:
            progress("Draping the aerial photo", 0.5)
            t_part = time.perf_counter()
            paved = corridor_polygon(m, m.outer)
            if net is not None and not net.paved.is_empty:
                paved = shapely.union(paved, net.paved)
            if area is not None:
                sc.drape = area.drape(aerial, terrain, paved, _lawn_zone(geo, net))
            else:
                sc.drape = plan_drape(aerial, terrain.points, terrain.triangles, terrain.near,
                                      m.centre[:, [0, 2]], m.outer, m.s, paved,
                                      _lawn_zone(geo, net))  # fmt: skip
            if sc.drape.failed == len(sc.drape.tiles):
                warnings.warn("aerial photo unavailable for the terrain; the ground keeps its "
                              "painted look", stacklevel=1)  # fmt: skip
                sc.drape = None
            t_aerial += time.perf_counter() - t_part
        walls = wall_meshes(lines, ground, road_fn=road_height)
        if net is not None:
            sc.network = net
            sc.pieces += net.pieces
            if area is not None:
                sc.pieces += edge_barriers(net, net.height)[0]
        if options.guardrails:
            _barriers(geo, ground, options, sc)
        canopy: CanopyFn | None = None
        if options.trees or options.buildings:
            if options.canopy_source is not None:
                canopy = options.canopy_source(geo.projection)
            else:
                canopy = CanopySampler(geo.projection, cache_dir=options.cache_dir)
        sc.marks = _landmarks_osm(geo, options)
        if options.buildings:
            progress("Placing buildings", 0.55)
            _buildings(geo, ground, corridor, canopy, options, track_id, sc,
                       roof_fit=lidar.roof_fit() if lidar is not None else None,
                       aerial=aerial)
            sc.buildings = without_own(sc.buildings, sc.marks, geo.projection)
            if lot_plan is not None:  # a car gets to the stores now: they are solid
                shapely.prepare(lot_plan.zone)
                for b in sc.buildings:
                    if b.canopy is None and lot_plan.zone.intersects(b.polygon):
                        b.collide = True
            if aerial is not None and options.aerial.roofs and sc.buildings:
                t_part = time.perf_counter()
                sc.aerial["roofs"] = roof_styles(sc.buildings, aerial, _roof_palette())
                t_aerial += time.perf_counter() - t_part
            _wall_colours(geo, options, sc)
            if options.models == "detailed" and sc.buildings:  # detailed models
                progress("Modelling houses", 0.59)
                sc.details = DetailScene(track_id, ground)
                clear = corridor_polygon(m, m.outer + 0.3)
                if net is not None and not net.paved.is_empty:
                    clear = shapely.union(clear, net.corridor(2.8))
                sc.details.plan_houses(sc.buildings, keep_clear=clear, aerial=aerial,
                                       route_xz=near_model.centre[:, [0, 2]],
                                       drivable=wall_corridor,
                                       palette_of=palette_fn(HOUSE_PALETTE_OF))
        if aerial is not None:
            sc.aerial |= {
                "quality": options.aerial.quality,
                "colours": options.aerial.colours,
                "tiles": len(sc.drape.tiles) if sc.drape else 0,
                "tiles_missing": sc.drape.failed if sc.drape else 0,
                "texture_mb": round(sc.drape.texture_bytes() / 1e6, 2) if sc.drape else 0.0,
                "requests": aerial.src.requests,
                "cached": aerial.src.cached,
                "downloaded_mb": round(aerial.src.bytes / 1e6, 1),
                "seconds": round(t_aerial, 1),
            }
            if edge_fix is not None:
                sc.aerial["edges"] = edge_fix.stats()
            if sc.drape is not None or edge_fix is not None:
                sc.attributions.append(AERIAL_ATTRIBUTION)
        # Signs and posts on a raised island stand on its top, not on the terrain under it.
        item_ground = ground if net is None else net.on_islands(ground)
        if net is not None:  # driveways need the placed houses
            roads = _driveways(net, m, ground, options, sc, roads, geo.paint, geo.section,
                               lot_plan)  # fmt: skip
            street_items += net.street_items(item_ground)
            sc.pieces += net.urban_pieces  # sidewalks and curbs, with the driveways' curb cuts
            if geo.area is not None:  # free roam
                geo.area.driveways(net, sc.pieces, roads)
        sc.look = _surface_look(geo, net, aerial, terrain, sc)
        objects: StreetObjects | None = None
        progress("Looking at the roadside", 0.6)  # geometry.roadside
        street_items += _roadside_stage(geo, net, lidar, mly, item_ground, options, sc)
        if lidar is not None and (options.furniture or options.trees):
            progress("Finding hydro lines, street lights and street trees", 0.6)
            objects = lidar.street_objects(_road_points(m, net))
            if area is not None:  # free roam
                objects = area.clip_objects(objects)
        if options.furniture:
            progress("Adding signs, poles and lights", 0.62)
            if lot_plan is not None:  # stop signs on the plazas' lanes
                street_items += _lot_stop_signs(lot_plan, item_ground)
                sc.lot_lanes = lot_plan.lanes
            _furniture(geo, item_ground, options, sc, street_items, feats, lidar, objects, mly)
        if places_osm is not None or len(water):  # recognized places (geometry.places)
            step = "Adding fields, tracks, parking lots, bus stops and ponds"
            progress(step, 0.66)
            sc.places = _places(
                geo, terrain, ground, places_osm or Places(), aerial, walks, lot_ids, options, sc,
                lambda n, of: progress(f"{step} (photo {n + 1} of {of})", 0.66 + 0.01 * n / of),
                lots=lot_plan,
            )  # fmt: skip
        if sc.marks is not None:  # geometry.landmarks
            progress("Laying railway tracks, raising towers and steeples", 0.67)
            with _extra("railways and landmarks"):
                _landmarks(geo, terrain, ground, item_ground, centres[:, [0, 2]], canopy, aerial,
                           places_osm, roads, sc)  # fmt: skip
        progress("Mooring boats", 0.671)  # hook: geometry.harbour
        with _extra("docks and boats"):
            sc.harbour = _harbour(geo, sc, ground, aerial, wall_corridor, options, track_id)
        if options.places:
            progress("Laying paths and parks", 0.673)
            with _extra("paths and parks"):
                sc.open_ground = _open_ground(geo, terrain, ground, aerial, wall_corridor, options,
                                              sc)  # fmt: skip
        if options.parked_cars and net is not None:  # hook: geometry.parked_cars
            progress("Parking cars", 0.675)
            sc.parked = parked_cars.for_build(
                geo, sc, ground, wall_corridor, track_id,
                walks=[*roads.urban.get("sidewalk", ()), *roads.urban.get("path", ())],
                seen=lidar.seen_cars if lidar is not None else None,
                lap_lonlat=area.plan.loop_lonlat if area is not None else None,
                single=options.traffic_cars,
            )  # fmt: skip
        if sc.details is not None:  # detailed models (geometry.detail)
            progress("Adding fences and street objects", 0.68)
            _detail_street(geo, sc, roads)
        if sc.roadside is not None:  # geometry.roadside
            progress("Putting up fences", 0.69)
            _roadside_fences(geo, net, aerial, lidar, item_ground, options, sc)
        if options.trees:
            progress("Planting trees", 0.7)
            if lidar is None:
                _trees(geo, canopy, options, track_id, sc, ground=item_ground)
            else:
                _trees(geo, lidar.tree_canopy(canopy), options, track_id, sc, lidar.crowns(),
                       lidar, objects, item_ground)  # fmt: skip
        if sc.open_ground is not None:
            with _extra("benches and street tree openings"):
                _on_the_pavement(geo, net, roads, ground, options, sc)
        if sc.parked is not None:  # no car under a tree trunk or through a fence
            fenced = sc.roadside.plan.fence_area() if sc.roadside is not None else ()
            if sc.harbour is not None:  # nor where a boat stands
                fenced = [*fenced, *sc.harbour.footprints()]
            sc.parked.finish(sc.trees.xz if sc.trees is not None else None, fenced)
        if sc.roadside is not None:  # geometry.roadside
            progress("Growing the verges", 0.78)
            if sc.open_ground is not None:
                sc.roadside.no_grass.extend(sc.open_ground.covered)
            _roadside_dress(geo, terrain, aerial, options, track_id, sc)
        for line in getattr(canopy, "attributions", None) or []:
            if line not in sc.attributions:  # lidar used for building heights only
                sc.attributions.append(line)
        sc.street_items = street_items
        if lidar is not None:
            sc.lidar = lidar.stats(sc.buildings, sc.trees)
            sc.attributions.append(LIDAR_ATTRIBUTION)
        if aerial is not None and aerial.src.hold:
            warnings.warn(f"{SLOW_PHOTOS}: {aerial.src.hold}, so parts of the ground are plain. "
                          "Build the map again later; the photos that came are kept.",
                          stacklevel=2)  # fmt: skip
        progress("Adding the start, timing gates and AI line", 0.82)
        dummies = _dummies(geo, options)
        ai, ai_slice = _ai_line(geo, options)
        lap = area.lap(net, geo, dummies) if area is not None else None
        if lap is not None:
            ai, dummies.nodes, dummies.gates = lap
    for w in caught:
        notes.append(str(w.message))

    sc.pieces += _step_faces(roads, terrain, sc)
    progress("Writing the track files", 0.87)
    ext = ".dds" if options.texture_format == "dds" else ".png"
    kn5, counts, kn5_extra = _assemble_kn5(
        track_id, roads, terrain, walls, dummies.nodes, ext, sc, ground
    )

    clear_track_folder(track_dir, force=options.force)
    data_dir, ui_dir = track_dir / "data", track_dir / "ui"
    track_dir.mkdir(parents=True)
    (track_dir / MARKER_FILE).write_text(MARKER_TEXT, encoding="utf-8", newline="\n")
    # graphics hook: Custom Shaders Patch lights, grass, signals ... (driftmaps.graphics)
    graphics_stats = _add_graphics(kn5, geo, sc, options, track_dir, notes)
    ai, fill, stray = rest_on_ground(ai, mapcheck.Tris(kn5))  # or the game crashes on loading
    hidden = next(i for i, mat in enumerate(kn5.materials) if mat.name == "wall_hidden")
    for k, piece in enumerate(split(fill)):
        kn5.root.children.append(to_kn5_mesh(piece, f"1ROAD_ai_{k:02d}", hidden,
                                             is_renderable=False, cast_shadows=False))  # fmt: skip
    if stray:
        log.info("AI line: %d points had no road half a metre below them", stray)
    kn5_path = write_kn5(round_vertices(kn5), track_dir / f"{track_id}.kn5")
    write_ai_files(ai, track_dir)

    line = m.centre
    mean_width = float(2 * m.half_width.mean())
    write_surfaces_ini(data_dir / "surfaces.ini", SURFACES)
    streets = area.street_lines(net) if area is not None else [line]
    render_map(streets, mean_width, data_dir, track_dir, meters_per_px=1.0)
    cams = cameras_along(m.centre[ai_slice], 150.0, road_half_width_m=mean_width / 2)
    write_cameras_ini(data_dir / "cameras.ini", cams)
    write_lighting_ini(data_dir / "lighting.ini")
    write_groove_ini(data_dir / "groove.ini")
    write_crew_ini(data_dir / "crew.ini")
    if sc.details is not None:
        sc.details.write_data(data_dir)
    if sc.parked is not None:
        sc.parked.write_data(data_dir)
        if options.traffic_cars:  # test version: driftmaps.traffic_cars
            _traffic_cars(track_dir, sc, notes)

    region = geo.elevation.region
    country = options.country if options.country is not None else _COUNTRIES.get(region, "")
    keys, extra = _licence(geo, sc)
    pin_a = route.pins[0]
    dem_titles = ", ".join(geo.elevation.info[n].title for n in sorted(geo.elevation.info))
    scenery_text = ""
    if sc.trees is not None and len(sc.trees):
        scenery_text += " Trees placed from NRCan lidar."
    if sc.lidar:
        scenery_text += " Roofs, trees and ground from Ontario lidar point clouds (OGL-Ontario)."
    if sc.buildings:
        scenery_text += " Buildings from " + _building_credit(sc) + "."
    if sc.furniture is not None and sc.furniture.mapillary_used:
        scenery_text += " Signs and poles from Mapillary (mapillary.com), CC BY-SA 4.0."
    run = loop_direction(m.centre) if geo.closed else "A2B"
    what = (
        f"a {geo.length_m / 1000:.1f} km loop on real roads"
        if geo.closed
        else f"{geo.length_m / 1000:.1f} km A to B on a real road"
    )
    description = options.description or (
        f"{options.name}: {what}, generated by "
        f"{GENERATOR_NAME}. Road data (c) OpenStreetMap contributors, ODbL. "
        f"Elevation: {dem_titles}."
        f"{scenery_text} See LICENSE-DATA.txt. Not affiliated with Kunos Simulazioni."
    )
    # "circuit" lets Content Manager run multi-lap races (A->B tracks deliberately lack it).
    tags = ["circuit", "street", "drift-maps"] if geo.closed else ["A2B", "touge", "drift-maps"]
    length_m = geo.length_m
    if area is not None:
        description, tags, run, length_m = area.ui(options, net, ai, dem_titles + ".", scenery_text)
    ui = UiTrack(
        name=options.name,
        description=description,
        tags=tags,
        geotags=(round(pin_a.snap_lat, 6), round(pin_a.snap_lon, 6)),
        country=country,
        city=options.city,
        length_m=length_m,
        width=mean_width,
        pitboxes=options.pits,
        run=run,
    )
    write_ui_track_json(ui_dir / "ui_track.json", ui)
    if not geo.closed and area is None:  # the "touge" tag's New Mode reads its gates from here
        (data_dir / TOUGE_FILE).write_text(
            json.dumps(_touge_data(geo, dummies, track_id), indent=1) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    # Hook: the road network for the in-game GPS (nav_export); never worth failing a build for.
    _nav_file(geo, osm_net, sc, places_osm, data_dir)
    if area is not None:  # free roam: the same file with every named place
        area.write_files(net, geo, data_dir)
    write_preview_png(ui_dir / "preview.png", streets, title=options.name)
    write_outline_png(ui_dir / "outline.png", streets)
    write_data_license(track_dir, keys, track_name=options.name, extra_notices=extra)
    (track_dir / "route_osm.geojson").write_text(_geojson(geo, sc), encoding="utf-8", newline="\n")
    # Where the track's (0, 0) is: the route's own first point, metres from the pin's.
    saved = {**json.loads(route.to_json()), "track_origin": {
        "lat": geo.projection.lat0, "lon": geo.projection.lon0}}  # fmt: skip
    text = route_text(saved) + "\n"
    (track_dir / "route.json").write_text(text, encoding="utf-8", newline="\n")
    if sc.user_file is not None:  # bytes read before the old folder was cleared
        (track_dir / sc.user_file.name).write_bytes(sc.user_bytes)
    if sc.warrant_report or sc.warrant_hazards:  # why each automatic guardrail is there
        report = {
            "about": "Automatic guardrails (docs/research/guardrails.md), metres from A as "
            "driven. 'spans': what the rules warrant and why; 'built': what was built after "
            "guardrails.json, OSM rails and bridge decks took their share.",
            "spans": sc.warrant_report,
            "built": [
                {
                    "side": sp.side,
                    "from_m": round(sp.s0 - geo.s_a, 1),
                    "to_m": round(sp.s1 - geo.s_a, 1),
                }
                for sp in sc.spans
                if sp.source == "warrant"
            ],  # fmt: skip
        }
        (data_dir / "guardrails_auto.json").write_text(
            json.dumps(report, indent=1) + "\n", encoding="utf-8", newline="\n"
        )

    images: list[Path] = []
    if options.debug_png:
        images = render_debug_png(
            out_dir / "debug" / f"{track_id}.png", geo, roads, terrain, lines, ai, dummies,
            scenery=sc,
        )  # fmt: skip
        if sc.street_items:  # what the furniture layer gets, for checking placements
            items_path = out_dir / "debug" / f"{track_id}_street_items.json"
            items_path.write_text(
                json.dumps([dataclasses.asdict(it) for it in sc.street_items], indent=0) + "\n",
                encoding="utf-8",
                newline="\n",
            )

    progress("Checking the map", 0.97)
    map_check = mapcheck.for_build(track_dir, kn5, geo, sc)  # finds and counts, changes nothing
    z = m.centre[:, 1]
    grade = np.abs(np.diff(z) / np.diff(m.s))
    kn5_meshes = [n for n in kn5.iter_nodes() if isinstance(n, Mesh)]
    stats: dict[str, object] = {
        "length_m": geo.length_m,
        "closed": geo.closed,
        "run": run,
        "road_length_m": float(m.s[-1]),
        "elevation_source": geo.elevation.primary,
        "elevation_coverage": ", ".join(
            f"{n} {100 * f:.0f}%" for n, f in sorted(geo.elevation.coverage.items())
        ),
        "elevation_offsets_m": dict(geo.elevation.offsets),
        "elevation_resolution_m": geo.elevation.resolution_m(),
        "elevation_dsm": geo.elevation.any_dsm,
        "elevation_min_m": float(z.min()),
        "elevation_max_m": float(z.max()),
        "max_grade": float(grade.max()),
        "max_profile_deviation_m": _profile_deviation(geo, z),
        "profile_rms_vs_dem_m": float(
            np.sqrt(np.nanmean((z - geo.raw_z)[~(m.bridge | geo.tunnel)] ** 2))
        ),
        "kn5_bytes": kn5_path.stat().st_size,
        "mesh_count": len(kn5_meshes),
        "draw_meshes": sum(1 for n in kn5_meshes if n.is_renderable),
        "collision_meshes": sum(1 for n in kn5_meshes if not n.is_renderable),
        "vertices": counts,
        "vertices_total": int(sum(counts.values())),
        "scenery": _scenery_stats(sc, geo, kn5_extra),
        "triangles_terrain": int(len(terrain.triangles)),
        "wall_length_m": lines.length,
        "network": dict(sc.network.stats) if sc.network is not None else {},
        "street_items": len(sc.street_items),
        "map_check": map_check,
        "ai_points": ai.n_points,
        "build_s": time.perf_counter() - t0,
    }
    if area is not None:
        stats["area"] = area.stats(net)
        notes += area.notes
    if graphics_stats:
        stats["graphics"] = graphics_stats
    if stats["max_profile_deviation_m"] > 15.0:
        notes.append(
            f"road profile deviates {stats['max_profile_deviation_m']:.1f} m from the DEM "
            "somewhere (bad DEM, or a bridge/tunnel without tags?)"
        )
    if route.repeated_nodes():
        notes.append("the route passes the same junction twice (it crosses itself)")
    progress("Track built", 1.0)
    alerts = [n for n in notes if n.startswith(_ALERT_PREFIXES)]
    return BuildResult(track_dir, track_id, stats, notes, geo, images, sc, alerts)


def _profile_deviation(geo: TrackGeometry, z: np.ndarray) -> float:
    """How far the road lies from the ground at most, bridges and tunnels apart."""
    span = np.asarray(geo.model.bridge, bool) | np.asarray(geo.tunnel, bool)
    off = np.abs(z - geo.raw_z)[~_pad_mask(span, geo.model.s, BRIDGE_WEIGHT_PAD_M)]
    return float(np.nanmax(off)) if np.isfinite(off).any() else 0.0


def _traffic_cars(track_dir: Path, sc, notes: list) -> None:
    """The script for the player's own traffic cars; a failure costs only the script."""
    from driftmaps import traffic_cars

    try:
        traffic_cars.write_script(track_dir, sc.parked.spots)
    except Exception as e:
        log.exception("traffic cars failed")
        notes.append(f"The script for your own traffic cars could not be written ({e}).")


def _add_graphics(kn5, geo, sc, options: BuildOptions, track_dir: Path, notes: list) -> dict:
    """The CSP graphics (docs/research/graphics.md) when asked for: extra meshes in `kn5` and
    the track's `extension` folder. A failure costs only the graphics, never the track."""
    if options.graphics == "off":
        return {}
    try:
        facts = csp.facts_from_build(geo.model, sc)
        if geo.area is not None:  # free roam: no driven route, so main roads by their class
            facts.main = csp.main_roads(sc.street.get("streets", ()))
        made = csp.apply_graphics(kn5, csp.GraphicsOptions(options.graphics), facts)
        made.write(track_dir)
    except Exception as e:  # noqa: BLE001 - anything here must leave a plain track
        log.exception("graphics failed")
        shutil.rmtree(track_dir / csp.FOLDER, ignore_errors=True)
        notes.append(f"{csp.FAILED}: the track was built without them ({e})")
        return {"level": "off", "error": str(e)}
    return made.stats


# --------------------------------------------------------------------------------------------
# Debug render
# --------------------------------------------------------------------------------------------

_COLOURS = {
    "grass": np.array([86, 140, 62]),
    "dirt": np.array([150, 112, 72]),
    "far_grass": np.array([120, 150, 100]),
    "far_dirt": np.array([160, 135, 105]),
}


def render_debug_png(
    path: Path,
    geo: TrackGeometry,
    roads: RoadMeshes,
    terrain: Terrain,
    lines: WallLines,
    ai: AiLine,
    dummies: _Dummies,
    *,
    scenery: _Scenery | None = None,
    max_px: int = 2000,
) -> list[Path]:
    """Top-down debug images: `<path>` (whole terrain, north up), `<stem>_detail.png` (300 m
    around the tightest curve) and `<stem>_bridge<k>.png` (200 m around each bridge). Terrain
    coloured by material and hill-shaded; road dark grey, gravel tan, paint white/yellow, walls
    red, AI line blue, gates green/red, spawns cyan, distance from A every 250 m (black ticks
    on the driver's left). Scenery: trees as crown discs (green
    deciduous, dark green conifer, olive bush), buildings brick red, guardrails orange, bridge
    decks light grey with white parapets, brown abutments and black piers.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = geo.model
    pts = terrain.points
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    k = np.abs(np.gradient(np.unwrap(np.arctan2(m.forward[:, 2], m.forward[:, 0]))))
    i_tight = int(np.argmax(_box_smooth(k, 9)))
    c = m.centre[i_tight, [0, 2]]
    # Colour of every kept terrain triangle (material, hill-shaded), and of every Delaunay
    # simplex (white where the triangle was removed: the road hole, hull slivers).
    p = terrain.positions
    tri = terrain.triangles
    n = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    light = np.array([-0.5, 0.75, -0.45])
    shade = np.clip(n @ (light / np.linalg.norm(light)), 0.25, 1.0)[:, None]
    base = np.where(
        terrain.near[:, None],
        np.where(terrain.dirt[:, None], _COLOURS["dirt"], _COLOURS["grass"]),
        np.where(terrain.dirt[:, None], _COLOURS["far_dirt"], _COLOURS["far_grass"]),
    )
    simplex_rgb = np.full((len(terrain.kept) + 1, 3), 255.0)  # last row: outside the hull
    rgb = base * (0.35 + 0.75 * shade)
    sc = scenery or _Scenery()
    if sc.buildings or (sc.trees is not None and len(sc.trees)):
        rgb = 0.55 * rgb + 0.45 * 235.0  # paler ground so trees and buildings stand out
    whole = np.flatnonzero(terrain.kept)  # (the patches after them are not simplices)
    simplex_rgb[whole] = rgb[: len(whole)]
    out = []
    views = [
        (path, (lo, hi)),
        (path.with_name(path.stem + "_detail.png"), (c - 150.0, c + 150.0)),
    ]
    for k, plan in enumerate(sc.plans):
        bc = m.at(0.5 * (plan.s0 + plan.s1))[0][[0, 2]]
        views.append((path.with_name(f"{path.stem}_bridge{k}.png"), (bc - 100.0, bc + 100.0)))
    if sc.network is not None:
        for k, rb in enumerate(sc.network.roundabouts):
            rc = np.asarray(rb.centre)
            views.append((path.with_name(f"{path.stem}_roundabout{k}.png"), (rc - 75.0, rc + 75.0)))
        on_route = [j for j in sc.network.junctions if j.route_s is not None]
        for k, j in enumerate(on_route[:4]):
            views.append(
                (path.with_name(f"{path.stem}_junction{k}.png"), (j.xz - 45.0, j.xz + 45.0))
            )
    if sc.furniture is not None:  # the first junctions where the route stops (signs, bars)
        stops = sorted({c["s"] for c in sc.furniture.controls if c["control"]})[:4]
        for k, s in enumerate(stops):
            jc = m.at(float(s))[0][[0, 2]]
            views.append((path.with_name(f"{path.stem}_stop{k}.png"), (jc - 45.0, jc + 45.0)))
    for target, (a, b) in views:
        scale = max(float(np.max(b - a)) / max_px, 0.15)
        w, h = (np.ceil((b - a) / scale).astype(int) + 1).tolist()
        xs = a[0] + (np.arange(w) + 0.5) * scale
        zs = a[1] + (np.arange(h) + 0.5) * scale
        gx, gz = np.meshgrid(xs, zs)
        simplex = terrain.delaunay.find_simplex(np.stack([gx.ravel(), gz.ravel()], axis=1))
        img = simplex_rgb[simplex]  # -1 picks the last row
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8).reshape(h, w, 3))
        dr = ImageDraw.Draw(im)

        def px(xyz: np.ndarray, a=a, scale=scale) -> list[tuple[float, float]]:
            xyz = np.asarray(xyz).reshape(-1, xyz.shape[-1])
            xz = xyz[:, [0, 2]] if xyz.shape[1] == 3 else xyz
            return [tuple(v) for v in ((xz - a) / scale).tolist()]

        def strip(left: np.ndarray, right: np.ndarray, colour, dr=dr) -> None:
            for i in range(len(left) - 1):
                dr.polygon(
                    px(np.stack([left[i], left[i + 1], right[i + 1], right[i]])), fill=colour
                )

        _draw_scenery_under(dr, px, a, b, scale, m, sc)
        hw = m.half_width
        if sc.network is not None:
            _draw_network(dr, px, a, b, sc.network)
            shown = np.concatenate([~sc.network.masks.hidden, [True]])
        else:
            shown = np.ones(len(m), bool)
        for run in _true_runs(shown):
            strip(roads.left_outer[run], roads.right_outer[run], (196, 176, 140))
            strip((m.centre + hw[:, None] * m.left)[run], (m.centre - hw[:, None] * m.left)[run],
                  (70, 70, 74))  # fmt: skip
        edge = hw - 0.2
        for side in (1.0, -1.0):
            for run in _true_runs(shown):
                dr.line(px((m.centre + side * edge[:, None] * m.left)[run]), fill=(250, 250, 250))
        centre_colour = (250, 200, 30) if m.double_yellow else (250, 250, 250)
        on = np.flatnonzero(m.centre_line & shown)
        for run in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1):
            if len(run) > 1:
                dr.line(px(m.centre[run]), fill=centre_colour, width=1)
        _draw_scenery_over(dr, px, m, sc)
        for ring in lines.rings:
            dr.line(px(ring), fill=(220, 30, 30), width=2)
        dr.line(px(ai.positions.astype(np.float64)), fill=(40, 90, 230), width=2)
        for name, node in ((d.name, d) for d in dummies.nodes):
            pos = node.transform[3, :3].astype(np.float64)
            (x, y), r = px(pos[None, :])[0], 3
            colour = (40, 200, 230)
            if name.startswith("AC_AB_FINISH") or (geo.closed and name.startswith("AC_TIME_0")):
                colour = (230, 40, 40)  # finish (a loop's start/finish line)
            elif name.startswith("AC_AB_START") or name.startswith("AC_TIME"):
                colour = (30, 200, 60)
            dr.ellipse((x - r, y - r, x + r, y + r), fill=colour)
        # Distance from A every 250 m (to place user feedback such as guardrails.json spans).
        for d in np.arange(0.0, geo.length_m + 1.0, 250.0):
            pos, _, left = m.at(geo.s_a + float(d))
            reach = float(np.interp(geo.s_a + d, m.s, m.outer)) + 6.0
            (x0, y0), (x1, y1) = px(np.stack([pos + reach * left, pos + (reach + 4) * left]))
            dr.line((x0, y0, x1, y1), fill=(0, 0, 0), width=2)
            dr.text((x1 + 2, y1 - 5), f"{d / 1000:.2f} km", fill=(0, 0, 0))
        _legend(dr, sc)
        im.save(target, format="PNG", optimize=False)
        out.append(target)
    return out


_TREE_RGB = {CONIFER: (18, 72, 46), BUSH: (122, 140, 48)}  # anything else: deciduous
_DECIDUOUS_RGB = (46, 122, 40)
_BUILDING_RGB = (165, 62, 48)
_RAIL_RGB = (255, 150, 0)
_AUTO_RAIL_RGB = (255, 235, 0)  # automatic (warrant) guardrails
_PARAPET_RGB = (250, 250, 250)
_ABUTMENT_RGB = (125, 95, 60)


def _true_runs(mask: np.ndarray) -> list[slice]:
    """Slices of the True runs of a station mask (with one station of overlap, for strips)."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1) + 1
    return [slice(int(r[0]), int(r[-1]) + 2) for r in np.split(idx, cuts) if len(r)]


_NETWORK_RGB = {
    "gravel": (196, 176, 140),
    "asphalt": (78, 78, 82),
    "islands": (120, 170, 90),
    "driveways": (170, 150, 120),
}
_ITEM_RGB = {
    "sign:stop": (230, 20, 20),
    "sign:yield": (255, 140, 0),
    "sign:keep_right": (255, 255, 255),
    "sign:roundabout_ahead": (255, 220, 0),
    "sign:chevron_right": (255, 220, 0),
    "sign:chevron_left": (255, 220, 0),
    "mailbox": (40, 40, 200),
}


def _union_all(geoms: Sequence[shapely.Geometry]) -> shapely.Geometry:
    return shapely.union_all(np.array(geoms, dtype=object)) if geoms else shapely.Polygon()


def _draw_network(dr, px, a: np.ndarray, b: np.ndarray, net: RoadNetwork) -> None:
    """Side roads, junction mouths, roundabouts (gravel tan, asphalt grey, islands green),
    their painted markings and the planned street items (coloured dots)."""
    view = shapely.box(a[0] - 5, a[1] - 5, b[0] + 5, b[1] + 5)
    polygons = dict(net.polygons, driveways=_union_all([d.polygon for d in net.driveways]))
    for key in ("gravel", "asphalt", "islands", "driveways"):
        geom = polygons.get(key)
        if geom is None or geom.is_empty:
            continue
        for poly in shapely.get_parts(geom.intersection(view)):
            if isinstance(poly, shapely.Polygon) and poly.area > 0.01:
                dr.polygon(px(np.asarray(poly.exterior.coords)), fill=_NETWORK_RGB[key])
                for hole in poly.interiors:
                    dr.polygon(px(np.asarray(hole.coords)), fill=(150, 150, 150))
    for piece in net.pieces:
        if not piece.material.startswith("paint_"):
            continue
        colour = {"paint_white": (250, 250, 250), "paint_green": (96, 160, 104),
                  "paint_brick": (150, 104, 88), "paint_rainbow": (190, 90, 150)}.get(
            piece.material, (250, 200, 30))  # fmt: skip
        pos = piece.mesh.positions
        inside = np.all((pos[:, [0, 2]] >= a - 5) & (pos[:, [0, 2]] <= b + 5), axis=1)
        if not inside.any():
            continue
        for t in piece.mesh.triangles:
            if inside[t].any():
                dr.polygon(px(pos[t]), fill=colour)
    for it in net.planned_items:
        x, y = px(np.array([it.xz]))[0]
        dr.ellipse((x - 3, y - 3, x + 3, y + 3), fill=_ITEM_RGB.get(it.kind, (255, 0, 255)),
                   outline=(0, 0, 0))  # fmt: skip


def _span_points(m: RoadModel, lateral: np.ndarray, s0: float, s1: float) -> np.ndarray:
    pts = road_columns(m, lateral)
    sel = (m.s >= s0) & (m.s <= s1)
    return pts[sel]


def _draw_scenery_under(dr, px, a, b, scale: float, m: RoadModel, sc: _Scenery) -> None:
    """Buildings, trees and bridge decks, drawn before the road."""
    for bld in sc.buildings:
        if np.any(bld.ring.max(axis=0) < a) or np.any(bld.ring.min(axis=0) > b):
            continue
        dr.polygon(px(bld.ring), fill=_BUILDING_RGB, outline=(60, 20, 15))
    trees = sc.trees
    if trees is not None and len(trees):
        inside = np.all((trees.xz > a - 10.0) & (trees.xz < b + 10.0), axis=1)
        for i in np.flatnonzero(inside):
            (x, y), r = px(trees.xz[i])[0], max(0.8, 0.8 * float(trees.radius[i]) / scale)
            colour = _TREE_RGB.get(int(trees.kind[i]), _DECIDUOUS_RGB)
            dr.ellipse((x - r, y - r, x + r, y + r), fill=colour)
    if sc.plans:
        half = deck_half_width(m)
        lc, rc = road_columns(m, half), road_columns(m, -half)
        for plan in sc.plans:
            sel = (m.s >= plan.s0 - 4.0) & (m.s <= plan.s1 + 4.0)
            ring = np.concatenate([lc[sel], rc[sel][::-1]])
            if len(ring) >= 3:
                dr.polygon(px(ring), fill=(205, 205, 205), outline=(90, 90, 90))


def _draw_scenery_over(dr, px, m: RoadModel, sc: _Scenery) -> None:
    """Guardrails, bridge parapets, abutments and piers, drawn over the road."""
    edge = m.outer
    for span in sc.spans:
        sign = 1.0 if span.side == "left" else -1.0
        pts = _span_points(m, sign * edge, span.s0, span.s1)
        if len(pts) >= 2:
            colour = _AUTO_RAIL_RGB if span.source == "warrant" else _RAIL_RGB
            dr.line(px(pts), fill=colour, width=3)
    half = deck_half_width(m)
    for plan in sc.plans:
        for sign in (1.0, -1.0) if plan.railing else ():
            pts = _span_points(m, sign * (edge + 0.15), plan.s0, plan.s1)
            if len(pts) >= 2:
                dr.line(px(pts), fill=_PARAPET_RGB, width=3)
        blocks = [(plan.s0 - 4.0, plan.s1 + 4.0)] if plan.solid else [
            (plan.s0 - 4.0, plan.face0), (plan.face1, plan.s1 + 4.0)
        ]  # fmt: skip
        for s0, s1 in blocks:
            lc = _span_points(m, half + 0.4, s0, s1)
            rc = _span_points(m, -(half + 0.4), s0, s1)
            if len(lc) >= 2:
                dr.polygon(px(np.concatenate([lc, rc[::-1]])), outline=_ABUTMENT_RGB, width=3)
        for sp in plan.piers:
            pos, fwd, left = m.at(sp)
            w = float(np.interp(sp, m.s, half))
            quad = np.array(
                [pos + w * left + 0.6 * fwd, pos + w * left - 0.6 * fwd,
                 pos - w * left - 0.6 * fwd, pos - w * left + 0.6 * fwd]
            )  # fmt: skip
            dr.polygon(px(quad), fill=(15, 15, 15))
    _draw_furniture(dr, px, sc)


_FURNITURE_RGB = {
    "sign:stop": (220, 20, 30),
    "sign:yield": (255, 120, 120),
    "sign:speed_limit": (255, 255, 255),
    "sign:": (250, 210, 0),  # other signs (warning yellow)
    "pole:": (120, 80, 40),
    "light:": (255, 255, 160),
    "signal:": (0, 220, 120),
    "": (60, 160, 255),  # hydrants, mailboxes, ...
}


def _furniture_rgb(kind: str) -> tuple[int, int, int]:
    for prefix, rgb in _FURNITURE_RGB.items():
        if kind.startswith(prefix):
            return rgb
    return _FURNITURE_RGB[""]


def _draw_furniture(dr, px, sc: _Scenery) -> None:
    """Wires (thin dark lines), then every street item: a dot in its colour with a tick
    towards where it faces, outlined black (rule items: grey outline)."""
    plan = sc.furniture
    if plan is None:
        return
    for a, b in plan.wires:
        dr.line(px(np.stack([a, b])), fill=(40, 40, 40), width=1)
    for mesh in (p.mesh for p in sc.pieces if p.name.startswith("marks_")):
        for tri in mesh.triangles:
            dr.polygon(px(mesh.positions[tri]), fill=(255, 255, 255))
    for it in sorted(plan.items, key=lambda it: it.kind != "sign:all_way"):  # tabs below
        p = np.array([[it.position[0], it.position[2]]])
        (x, y) = px(p)[0]
        (fx, fy) = px(p + 2.5 * np.array([it.facing]))[0]
        r = 3 if it.kind.startswith("pole:") else 4
        dr.line((x, y, fx, fy), fill=(0, 0, 0), width=1)
        outline = (130, 130, 130) if it.source == "rule" else (0, 0, 0)
        dr.ellipse((x - r, y - r, x + r, y + r), fill=_furniture_rgb(it.kind), outline=outline)


def _legend(dr, sc: _Scenery) -> None:
    items = [
        ("deciduous tree", _DECIDUOUS_RGB),
        ("conifer", _TREE_RGB[CONIFER]),
        ("bush", _TREE_RGB[BUSH]),
        ("building", _BUILDING_RGB),
        ("guardrail", _RAIL_RGB),
        ("guardrail (auto)", _AUTO_RAIL_RGB),
        ("bridge parapet", _PARAPET_RGB),
        ("abutment", _ABUTMENT_RGB),
        ("pier", (15, 15, 15)),
        ("hidden wall", (220, 30, 30)),
    ]
    if sc.furniture is not None and sc.furniture.items:
        items += [
            ("stop sign", _FURNITURE_RGB["sign:stop"]),
            ("speed limit", _FURNITURE_RGB["sign:speed_limit"]),
            ("other sign", _FURNITURE_RGB["sign:"]),
            ("hydro pole", _FURNITURE_RGB["pole:"]),
            ("street light", _FURNITURE_RGB["light:"]),
        ]
    dr.rectangle((4, 4, 140, 8 + 13 * len(items)), fill=(255, 255, 255), outline=(0, 0, 0))
    for k, (label, colour) in enumerate(items):
        y = 8 + 13 * k
        dr.rectangle((8, y + 1, 18, y + 10), fill=colour, outline=(0, 0, 0))
        dr.text((24, y), label, fill=(0, 0, 0))
