"""Tile streaming (EXPERIMENTAL, off by default, untested in the game): a built track cut into an
always-loaded main KN5 and one or two small visual KN5s per square tile, which a CSP track
script loads near the car and removes behind it. Format, rules and measurements:
docs/tile_streaming.md. CLI: `build --stream-tiles 250`.

`split_kn5` works on a finished KN5, so it takes any track our builder makes:

- **main** keeps everything with physics (names starting with a digit), the dummies, roads,
  paint, bridges, guardrails, far trees and far ground, plus the simple stand-ins.
- **objects** tiles (`*_obj.kn5`): buildings, near trees, furniture, signs and recognized
  places. Their materials name textures that only the shared KN5 holds (`loadKN5LOD`).
- **ground** tiles (`*_gnd.kn5`): the aerial photo ground with its own textures. The physics
  mesh stays in main, invisible.
- **stand-ins** in main: one box with a roof per building (`lo_blk_<i>_<j>`) and a coarse
  ground with a small photo (`lo_gnd_<i>_<j>`), `LOW_SINK_M` lower so it hardly shows through
  even if the script can't hide it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import re
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from driftmaps.ac.kn5 import Kn5ValidationError, read_kn5, validate, write_kn5
from driftmaps.ac.model import Dummy, Kn5, Mesh, Texture
from driftmaps.ac.scene import clear_track_folder, ks_per_pixel, zip_tracks
from driftmaps.ac.textures import decode_dds_level, encode_dds, read_dds_info
from driftmaps.geometry.primitives import MeshData, split, to_kn5_mesh

__all__ = ["TileItem", "TileOptions", "TileSet", "low_block", "pack_for_game",
           "prepare_all_loaded", "round_vertices", "split_kn5",
           "write_tiles_track"]  # fmt: skip

VERSION = "1"
SHARED_FILE = "shared.kn5"
SCRIPT_FILE = "acmg_tiles.lua"
APP_ID = "acmg_stream_test"
OBJECT_PREFIXES = ("buildings", "trees_near", "furn", "signs", "places_")
GROUND_RE = re.compile(r"1(GRASS|DIRT)_t")
LOW_SINK_M = 0.3  # the simple ground lies this far under the real one
LOW_GRID_M = 8.0  # and has one point per square of this size
LOW_INSET_M = 0.3  # the simple buildings stay this far inside the real ones
THUMB_PX = 64  # longest side of a photo's small copy in the overview texture
BLOCK_CELL_PX = 16  # one flat colour in the stand-in buildings' texture


@dataclass(frozen=True)
class TileOptions:
    tile_m: float = 250.0
    objects_load_m: float = 450.0
    objects_unload_m: float = 600.0
    ground_load_m: float = 300.0
    ground_unload_m: float = 420.0
    detail_px: int = 128  # the grass, dirt and gravel detail repeated in every ground tile
    # Also the shared textures as files, for the script's second way; at most this wide (0: none).
    loose_texture_px: int = 512


@dataclass
class TileItem:
    """One tile KN5: its file, true bounds (x0, z0, x1, z1) and the KN5 itself."""

    id: str
    kind: str  # "objects" or "ground"
    tile: tuple[int, int]
    bounds: tuple[float, float, float, float]
    kn5: Kn5
    size: int = 0  # file bytes, once written

    @property
    def file(self) -> str:
        return f"{self.id}.kn5"


@dataclass
class TileSet:
    main: Kn5
    shared: Kn5
    items: list[TileItem]
    stats: dict[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------
# Mesh helpers
# --------------------------------------------------------------------------------------------


def _data(mesh: Mesh) -> MeshData:
    return MeshData(mesh.positions, mesh.normals, mesh.uvs, mesh.tangents, mesh.indices)


def _pick(data: MeshData, tris: np.ndarray) -> MeshData:
    used, inv = np.unique(data.triangles[tris], return_inverse=True)
    return MeshData(
        data.positions[used], data.normals[used], data.uvs[used], data.tangents[used],
        inv.reshape(-1),
    )  # fmt: skip


def _join(parts: Sequence[MeshData]) -> MeshData:
    offsets = np.cumsum([0] + [p.vertex_count for p in parts[:-1]])
    return MeshData(
        np.concatenate([p.positions for p in parts]),
        np.concatenate([p.normals for p in parts]),
        np.concatenate([p.uvs for p in parts]),
        np.concatenate([p.tangents for p in parts]),
        np.concatenate([p.indices + o for p, o in zip(parts, offsets, strict=True)]),
    )


def _tile_name(tile: tuple[int, int]) -> str:
    return "t_" + "_".join(f"n{-k}" if k < 0 else str(k) for k in tile)


def _tile_of(xz: np.ndarray, tile_m: float) -> np.ndarray:
    return np.floor(np.asarray(xz) / tile_m).astype(np.int64)


def triangle_tiles(data: MeshData, tile_m: float) -> np.ndarray:
    """(T, 2) tile of every triangle. Triangles that touch go together (one house is never cut
    in two): each connected piece goes to the tile of its middle."""
    tris = data.triangles
    keys = np.round(data.positions * 100).astype(np.int64)
    weld = np.unique(keys, axis=0, return_inverse=True)[1].reshape(-1)
    t = weld[tris]
    n = int(weld.max()) + 1
    a, b = np.r_[t[:, 0], t[:, 1]], np.r_[t[:, 1], t[:, 2]]
    piece = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), False)[1][t[:, 0]]
    xz = data.positions[tris][:, :, [0, 2]]
    count = int(piece.max()) + 1
    lo, hi = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(lo, piece, xz.min(1))
    np.maximum.at(hi, piece, xz.max(1))
    return _tile_of((lo + hi) / 2, tile_m)[piece]


def _bounds(meshes: Sequence[Mesh]) -> tuple[float, float, float, float]:
    lo = np.min([m.positions.min(0) for m in meshes], 0)
    hi = np.max([m.positions.max(0) for m in meshes], 0)
    return float(lo[0]), float(lo[2]), float(hi[0]), float(hi[2])


def _flags(mesh: Mesh) -> dict:
    keys = ("cast_shadows", "is_visible", "is_transparent", "is_renderable", "layer", "lod_in",
            "lod_out", "active")  # fmt: skip
    return {k: getattr(mesh, k) for k in keys}


def _sub_kn5(name: str, meshes: list[Mesh], source: Kn5, embed: bool) -> Kn5:
    """A KN5 with these meshes (material ids of `source`) and only the materials they use."""
    used = sorted({m.material_id for m in meshes})
    ids = {old: new for new, old in enumerate(used)}
    mats = [source.materials[i] for i in used]
    names = {t.texture_name for m in mats for t in m.textures}
    return Kn5(
        root=Dummy(name, children=[dataclasses.replace(m, material_id=ids[m.material_id])
                                   for m in meshes]),
        textures=[t for t in source.textures if t.name in names] if embed else [],
        materials=mats,
        version=source.version,
        extra=source.extra,
    )  # fmt: skip


def round_vertices(kn5: Kn5) -> Kn5:
    """Round positions to 1 mm, normals and tangents to 1/256 and UVs to 1/4096. Nobody can see
    or feel it, and the zip gets about a third smaller (the KN5 itself keeps its size)."""
    for m in kn5.iter_nodes():
        if isinstance(m, Mesh):
            for name, step in (("positions", 1024), ("normals", 256), ("tangents", 256),
                               ("uvs", 4096)):  # fmt: skip
                setattr(m, name, (np.round(getattr(m, name) * step) / step).astype(np.float32))
            m.bounding_sphere = None  # computed again when written
    return kn5


# --------------------------------------------------------------------------------------------
# Stand-ins
# --------------------------------------------------------------------------------------------


def low_block(building, colour: tuple[int, int], cells: int) -> MeshData:
    """A box with a hipped or flat roof inside a `geometry.buildings.Building`: 14 vertices,
    14 triangles or fewer. `colour`: (wall, roof) cells of the stand-in texture."""
    roof, ring = building.roof, np.asarray(building.ring, np.float64)
    x, z = ring[:, 0], ring[:, 1]
    area = abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1))) / 2
    hl, hw = float(roof.half_length), float(roof.half_width)
    # An L-shaped house fills part of its rectangle: shrink the box to the same area.
    k = math.sqrt(min(1.0, area / max(4 * hl * hw, 1e-6)))
    hl, hw = max(hl * k - LOW_INSET_M, 0.5), max(hw * k - LOW_INSET_M, 0.5)
    centre, long, short = (np.asarray(v, np.float64) for v in
                           (roof.centre, roof.long_axis, roof.short_axis))  # fmt: skip
    corners = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)], np.float64)
    xz = centre + corners[:, :1] * hl * long + corners[:, 1:] * hw * short
    y0, y1 = float(building.base_y), float(building.ground_y + building.eave_h) - 0.1
    rise = float(roof.rise) * k
    ridge = centre + np.array([[1.0], [-1.0]]) * max(hl - hw, 0.0) * long
    pos = np.array(
        [(p[0], y0, p[1]) for p in xz] + [(p[0], y1, p[1]) for p in xz] * 2
        + [(p[0], y1 + rise, p[1]) for p in ridge]
    )  # fmt: skip
    out = corners[:, :1] * long + corners[:, 1:] * short
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    side = np.column_stack([out[:, 0], np.zeros(4), out[:, 1]])
    slope = side * (0.6 if rise > 0 else 0.0) + (0, 1, 0)
    normals = np.concatenate([side, side, slope, np.tile([0.0, 1.0, 0.0], (2, 1))])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    tri = []
    for a in range(4):
        b = (a + 1) % 4
        tri += [(a, b, 4 + b), (a, 4 + b, 4 + a)]
    # Roof: eave corners 8..11, ridge 12 (towards +long) and 13.
    if rise > 0:
        tri += [(8, 9, 13), (8, 13, 12), (10, 11, 12), (10, 12, 13), (9, 10, 13), (11, 8, 12)]
    else:
        tri += [(8, 9, 10), (8, 10, 11)]
        pos, normals = pos[:12], normals[:12]
    idx = np.array(tri)
    # Counter-clockwise from outside: every face must agree with its vertex normals.
    face = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
    wrong = (face * normals[idx].sum(1)).sum(1) < 0
    idx[wrong] = idx[wrong][:, [0, 2, 1]]
    keep = np.linalg.norm(np.cross(pos[idx[:, 1]] - pos[idx[:, 0]],
                                   pos[idx[:, 2]] - pos[idx[:, 0]]), axis=1) > 1e-6  # fmt: skip
    uv = np.full((len(pos), 2), (colour[0] + 0.5) / cells)
    uv[8:, 0] = (colour[1] + 0.5) / cells
    uv[:, 1] = 0.5
    return MeshData(pos, normals, uv, np.tile([1.0, 0.0, 0.0], (len(pos), 1)),
                    idx[keep].reshape(-1))  # fmt: skip


def _style_colours() -> dict[str, np.ndarray]:
    """Building style -> its mean colour in the building atlas."""
    from driftmaps.ac.building_textures import STYLES, band_v, building_atlas

    img = np.asarray(building_atlas().convert("RGB"), np.float64)
    h = len(img)
    out = {}
    for st in STYLES:
        v0, v1 = band_v(st.name)
        out[st.name] = img[int(v0 * h) : max(int(v1 * h), int(v0 * h) + 1)].reshape(-1, 3).mean(0)
    return out


def _pow2(n: int) -> int:
    return 1 << max(2, math.ceil(math.log2(max(n, 1))))


def _blocks(buildings: Sequence, tile_m: float) -> tuple[dict, Texture | None]:
    """Stand-in buildings per tile, and their texture of flat colours."""
    if not buildings:
        return {}, None
    names = sorted({b.wall_style for b in buildings} | {b.roof_style for b in buildings})
    cells = _pow2(len(names))
    mean = _style_colours()
    img = np.full((BLOCK_CELL_PX, cells * BLOCK_CELL_PX, 3), 128, np.uint8)
    for k, name in enumerate(names):
        img[:, k * BLOCK_CELL_PX : (k + 1) * BLOCK_CELL_PX] = np.round(mean.get(name, 128))
    where = {name: k for k, name in enumerate(names)}
    out = defaultdict(list)
    for b in buildings:
        tile = tuple(_tile_of(np.asarray(b.roof.centre), tile_m).tolist())
        out[tile].append(low_block(b, (where[b.wall_style], where[b.roof_style]), cells))
    return out, Texture("dm_blocks.dds", encode_dds(Image.fromarray(img, "RGB"), "BC1", False))


def _thumb(data: bytes) -> Image.Image:
    """The first mip level of a photo at most THUMB_PX long."""
    levels = read_dds_info(data).levels
    k = next((i for i, lv in enumerate(levels) if max(lv.width, lv.height) <= THUMB_PX), -1)
    return decode_dds_level(data, k).convert("RGB")


def _overview(photos: dict[str, bytes]) -> tuple[Texture, dict[str, np.ndarray]]:
    """Every photo's small copy in one texture, and each one's (u0, v0, du, dv) in it (half a
    texel in from the edges)."""
    side = _pow2(math.ceil(math.sqrt(max(len(photos), 1)))) * THUMB_PX
    img, place = Image.new("RGB", (side, side)), {}
    for k, (name, data) in enumerate(sorted(photos.items())):
        thumb = _thumb(data)
        x, y = (k * THUMB_PX) % side, k * THUMB_PX // side * THUMB_PX
        img.paste(thumb, (x, y))
        w, h = thumb.size
        place[name] = np.array([x + 0.5, y + 0.5, w - 1, h - 1]) / side
    return Texture("dm_overview.dds", encode_dds(img, "BC1", True)), place


def _coarse(meshes: Sequence[MeshData]) -> list[MeshData | None]:
    """The meshes with their points averaged per `LOW_GRID_M` square (the same way in all of
    them, so neighbours still meet), `LOW_SINK_M` lower. Planar UVs are carried over exactly."""
    cells = [np.floor(m.positions[:, [0, 2]] / LOW_GRID_M).astype(np.int64) for m in meshes]
    _, inv = np.unique(np.concatenate(cells), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    n = np.bincount(inv).astype(float)[:, None]
    pos, nrm = np.zeros((len(n), 3)), np.zeros((len(n), 3))
    np.add.at(pos, inv, np.concatenate([m.positions for m in meshes]))
    np.add.at(nrm, inv, np.concatenate([m.normals for m in meshes]))
    pos = pos / n - (0, LOW_SINK_M, 0)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    out: list[MeshData | None] = []
    start = 0
    for m in meshes:
        ids = inv[start : start + m.vertex_count]
        start += m.vertex_count
        t = ids[m.triangles]
        t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
        t = t[np.unique(np.sort(t, 1), axis=0, return_index=True)[1]] if len(t) else t
        a, b, c = pos[t[:, 0]], pos[t[:, 1]], pos[t[:, 2]]
        t = t[np.cross(b - a, c - a)[:, 1] > 1e-3]  # nothing flat or turned over
        if not len(t):
            out.append(None)
            continue
        design = np.column_stack([m.positions[:, [0, 2]], np.ones(m.vertex_count)])
        fit = np.linalg.lstsq(design, m.uvs, rcond=None)[0]
        used, tri = np.unique(t, return_inverse=True)
        uv = np.column_stack([pos[used][:, [0, 2]], np.ones(len(used))]) @ fit
        out.append(MeshData(pos[used], nrm[used], uv, np.tile([1.0, 0, 0], (len(used), 1)),
                            tri.reshape(-1)))  # fmt: skip
    return out


def _physics_only(mesh: Mesh, material: int) -> Mesh:
    """An invisible copy for the physics: no texture coordinates (they'd only fill the zip)."""
    return dataclasses.replace(mesh, is_renderable=False, cast_shadows=False,
                               material_id=material, uvs=np.zeros_like(mesh.uvs))  # fmt: skip


def _smaller(t: Texture, px: int) -> Texture:
    """A DDS texture at most `px` wide: its larger mip levels are left out."""
    if not t.name.endswith(".dds"):
        return t
    info = read_dds_info(t.data)
    k = next((i for i, lv in enumerate(info.levels) if lv.width <= px), 0)
    if k == 0:
        return t
    fmt = "BC3" if info.format == "BC3" else "BC1"
    return Texture(t.name, encode_dds(decode_dds_level(t.data, k), fmt, True))


def _small_details(kn5: Kn5, px: int) -> Kn5:
    out = [_smaller(t, px) if t.name.startswith("dm_detail_") else t for t in kn5.textures]
    return dataclasses.replace(kn5, textures=out)


# --------------------------------------------------------------------------------------------
# The cut
# --------------------------------------------------------------------------------------------


def _shared_kn5(source: Kn5, materials: Sequence[int], at: np.ndarray) -> Kn5:
    """The KN5 whose textures the object tiles use: every material on a 1 cm triangle."""
    tri = MeshData(
        np.array([[0, 0, 0], [0, 0, 0.01], [0.01, 0, 0]]) + at, np.tile([0.0, 1, 0], (3, 1)),
        np.zeros((3, 2)), np.tile([1.0, 0, 0], (3, 1)), np.arange(3),
    )  # fmt: skip
    meshes = [to_kn5_mesh(tri, f"shared_{k}", m, cast_shadows=False)
              for k, m in enumerate(sorted(materials))]  # fmt: skip
    return _sub_kn5("shared", meshes, source, True)


def split_kn5(kn5: Kn5, buildings: Sequence = (), options: TileOptions | None = None) -> TileSet:
    """Cut a built track (module notes). `buildings`: its `Building`s, for the stand-ins."""
    opt = options or TileOptions()
    meshes = [n for n in kn5.root.children if isinstance(n, Mesh)]
    others = [n for n in kn5.root.children if not isinstance(n, Mesh)]
    photos = {t.name: t.data for t in kn5.textures if re.match(r"dm_aer[AB]\d+\.dds$", t.name)}

    def photo(mesh: Mesh) -> str | None:
        if not GROUND_RE.match(mesh.name):
            return None
        names = [t.texture_name for t in kn5.materials[mesh.material_id].textures]
        return names[0] if names and names[0] in photos else None

    stay: list[Mesh] = []
    objects: dict[tuple, dict[tuple, list[MeshData]]] = defaultdict(lambda: defaultdict(list))
    ground: dict[tuple, list[tuple[Mesh, str]]] = defaultdict(list)
    for m in meshes:
        name = photo(m)
        if name is not None:
            centre = (m.positions.min(0) + m.positions.max(0)) / 2
            tile = tuple(_tile_of(centre[[0, 2]], opt.tile_m).tolist())
            ground[tile].append((m, name))
        elif m.name.startswith(OBJECT_PREFIXES) and m.is_renderable:
            data = _data(m)
            tiles = triangle_tiles(data, opt.tile_m)
            key = (m.name.rstrip("0123456789_") or m.name, m.material_id,
                   tuple(sorted(_flags(m).items())))  # fmt: skip
            for t in np.unique(tiles, axis=0):
                part = _pick(data, np.flatnonzero((tiles == t).all(1)))
                objects[tuple(t.tolist())][key].append(part)
        else:
            stay.append(m)

    items: list[TileItem] = []
    for tile, groups in sorted(objects.items()):
        out = []
        for (base, mat, flags), parts in sorted(groups.items(), key=lambda g: str(g[0][:2])):
            for k, piece in enumerate(split(_join(parts))):
                out.append(to_kn5_mesh(piece, f"{base}_{len(out)}_{k}", mat, **dict(flags)))
        tid = f"{_tile_name(tile)}_obj"
        items.append(TileItem(tid, "objects", tile, _bounds(out), _sub_kn5(tid, out, kn5, False)))

    # The main file's own materials: the track's, plus the stand-ins'.
    materials, textures = list(kn5.materials), list(kn5.textures)

    def material(name: str, texture: Texture) -> int:
        materials.append(ks_per_pixel(name, texture.name))
        textures.append(texture)
        return len(materials) - 1

    hidden = next((i for i, m in enumerate(materials) if m.name == "wall_hidden"), None)
    place: dict[str, np.ndarray] = {}
    if ground:
        overview, place = _overview(photos)
        low_ground = material("dm_low_ground", overview)
    low: list[Mesh] = []
    small = _small_details(kn5, opt.detail_px)
    flat = [e for _, entries in sorted(ground.items()) for e in entries]
    coarse = dict(zip((m.name for m, _ in flat), _coarse([_data(m) for m, _ in flat]),
                      strict=True)) if flat else {}  # fmt: skip
    for tile, entries in sorted(ground.items()):
        tid = f"{_tile_name(tile)}_gnd"
        show, simple = [], []
        for m, name in entries:
            show.append(dataclasses.replace(m, name="gnd" + m.name[1:]))
            stay.append(_physics_only(m, m.material_id if hidden is None else hidden))
            d = coarse[m.name]
            if d is not None:
                u0, v0, du, dv = place[name]
                simple.append(
                    dataclasses.replace(d, uvs=np.clip(d.uvs, 0, 1) * (du, dv) + (u0, v0))
                )
        items.append(TileItem(tid, "ground", tile, _bounds(show), _sub_kn5(tid, show, small, True)))
        for k, piece in enumerate(split(_join(simple)) if simple else ()):
            low.append(to_kn5_mesh(piece, f"lo_gnd_{_tile_name(tile)}_p{k}", low_ground,
                                   cast_shadows=False))  # fmt: skip
    blocks, block_texture = _blocks(buildings, opt.tile_m)
    if block_texture is not None:
        low_blocks = material("dm_low_blocks", block_texture)
        for tile, parts in sorted(blocks.items()):
            for k, piece in enumerate(split(_join(parts))):
                low.append(to_kn5_mesh(piece, f"lo_blk_{_tile_name(tile)}_p{k}", low_blocks,
                                       cast_shadows=False))  # fmt: skip
    if hidden is not None:  # invisible walls need no picture
        stay = [m if m.is_renderable else _physics_only(m, hidden) for m in stay]

    source = Kn5(kn5.root, textures, materials, kn5.version, kn5.extra)
    main = _sub_kn5(kn5.root.name, stay + low, source, True)
    main.root.children.extend(others)
    names = [m.name for m in kn5.materials]
    used = {names.index(m.name) for i in items if i.kind == "objects" for m in i.kn5.materials}
    at = np.array([0.0, min((m.positions[:, 1].min() for m in meshes), default=0.0) - 5.0, 0.0])
    shared = _shared_kn5(kn5, sorted(used), at)
    stats = {"low_vertices": sum(m.vertex_count for m in low), "low_blocks": len(buildings)}
    return TileSet(main, shared, items, stats)


# --------------------------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------------------------


def _write_tile(item: TileItem, shared: Kn5, path: Path) -> int:
    """Write a tile KN5 and return its size. An object tile holds no textures; the ones it names
    must be in the shared KN5."""
    have = {t.name for t in shared.textures}
    gone = [f"{m.name}: {t.texture_name}" for m in item.kn5.materials for t in m.textures
            if item.kind == "objects" and t.texture_name not in have]  # fmt: skip
    problems = gone + [p for p in validate(item.kn5)
                       if item.kind == "ground" or "which is not embedded" not in p]  # fmt: skip
    if problems:
        raise Kn5ValidationError(problems)
    return write_kn5(item.kn5, path, check=False).stat().st_size


def lua_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "csp" / "track-tiles"


def _lua(value: object) -> str:
    """A Python value as a Lua literal (strings are our own ids and file names)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(round(value, 3))
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=True)
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_lua(v)}" for k, v in value.items()) + " }"
    return "{ " + ", ".join(_lua(v) for v in value) + " }"


def script_text(track_id: str, items: Sequence[dict], textures: Sequence[Sequence[str]]) -> str:
    """The whole track script: core.lua, the tile list and runtime.lua in one file."""
    folder = lua_dir()
    core, runtime = ((folder / n).read_text(encoding="utf-8") for n in ("core.lua", "runtime.lua"))
    rows = ",\n    ".join(_lua(i) for i in items)
    return (
        "-- Made by Assetto Corsa Map Generator (driftmaps.stream_tiles). Do not edit.\n"
        f"local core = (function ()\n{core}end)()\n\n"
        f"local TILES = {{\n  version = {_lua(VERSION)}, track = {_lua(track_id)}, "
        f"shared = {_lua(SHARED_FILE)},\n  config = {{}},\n  textures = {_lua(textures)},\n"
        f"  items = {{\n    {rows}\n  }},\n}}\n\n{runtime}"
    )


def _write_script(track_dir: Path, items: Sequence[dict], textures: Sequence) -> None:
    ext = track_dir / "extension"
    ext.mkdir(parents=True, exist_ok=True)
    (ext / SCRIPT_FILE).write_text(
        script_text(track_dir.name, items, textures), encoding="utf-8", newline="\n"
    )
    ini = ext / "ext_config.ini"
    old = ini.read_text(encoding="utf-8") if ini.is_file() else ""
    ini.write_text(old + f"[SCRIPT_0]\nSCRIPT = {SCRIPT_FILE}\n", encoding="utf-8", newline="\n")


def prepare_all_loaded(track_dir: Path) -> None:
    """Make a built track the "all loaded" side of the comparison: rounded vertices, and the
    same script with no tiles, which only measures frame times."""
    path = Path(track_dir) / f"{Path(track_dir).name}.kn5"
    write_kn5(round_vertices(read_kn5(path)), path)
    _write_script(Path(track_dir), [], [])


def write_app(ac_root: Path) -> Path:
    """The test's window and log file: `<ac_root>/apps/lua/acmg_stream_test`."""
    dest = Path(ac_root) / "apps" / "lua" / APP_ID
    shutil.copytree(lua_dir() / "app", dest, dirs_exist_ok=True)
    return dest


def pack_for_game(track_dir: Path, zip_path: Path) -> Path:
    """Zip a track with the test app as it lies in the Assetto Corsa folder
    (`content/tracks/<id>`, `apps/lua/...`)."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shutil.copytree(track_dir, root / "content" / "tracks" / Path(track_dir).name)
        write_app(root)
        return zip_tracks([root / "content", root / "apps"], zip_path)


def write_tiles_track(
    track_dir: Path,
    new_id: str,
    name: str,
    buildings: Sequence = (),
    options: TileOptions | None = None,
) -> tuple[Path, dict[str, object]]:
    """Make the tiles version of a built track next to it. Returns its folder and the sizes
    (also in `extension/tiles/tiles.json`)."""
    opt = options or TileOptions()
    track_dir = Path(track_dir)
    out = track_dir.parent / new_id
    clear_track_folder(out)  # refuses a folder we did not make
    shutil.copytree(track_dir, out, ignore=shutil.ignore_patterns("*.kn5", "extension"))
    source = read_kn5(track_dir / f"{track_dir.name}.kn5")
    tiles = split_kn5(source, buildings, opt)
    tiles.main.root.name = new_id
    folder = out / "extension" / "tiles"
    folder.mkdir(parents=True)
    main_path = write_kn5(tiles.main, out / f"{new_id}.kn5")
    shared_path = write_kn5(tiles.shared, folder / SHARED_FILE)
    rows = []
    for it in tiles.items:
        it.size = _write_tile(it, tiles.shared, folder / it.file)
        near = it.kind == "ground"
        prefix = "lo_gnd_" if near else "lo_blk_"
        rows.append({
            "id": it.id, "file": it.file, "shared": it.kind == "objects",
            "low": f"{prefix}{_tile_name(it.tile)}_p?",
            "x0": it.bounds[0], "z0": it.bounds[1], "x1": it.bounds[2], "z1": it.bounds[3],
            "load": opt.ground_load_m if near else opt.objects_load_m,
            "unload": opt.ground_unload_m if near else opt.objects_unload_m,
            "mb": it.size / 1e6,
        })  # fmt: skip
    loose: list[tuple[str, str, str]] = []  # material, slot, file
    if opt.loose_texture_px:
        (folder / "tex").mkdir()
        for t in tiles.shared.textures:
            (folder / "tex" / t.name).write_bytes(_smaller(t, opt.loose_texture_px).data)
        loose = [(m.name, t.slot_name, t.texture_name)
                 for m in tiles.shared.materials for t in m.textures]  # fmt: skip
    _write_script(out, rows, loose)
    ui_path = out / "ui" / "ui_track.json"
    if ui_path.is_file():
        ui = json.loads(ui_path.read_text(encoding="utf-8-sig"))
        ui["name"] = name
        ui_path.write_text(json.dumps(ui, indent=2) + "\n", encoding="utf-8", newline="\n")
    sizes = {
        "version": VERSION, "tile_m": opt.tile_m, "main_bytes": main_path.stat().st_size,
        "shared_bytes": shared_path.stat().st_size,
        "objects_bytes": sum(i.size for i in tiles.items if i.kind == "objects"),
        "ground_bytes": sum(i.size for i in tiles.items if i.kind == "ground"),
        **tiles.stats, "items": rows,
    }  # fmt: skip
    (folder / "tiles.json").write_text(json.dumps(sizes, indent=1) + "\n", encoding="utf-8")
    return out, sizes
