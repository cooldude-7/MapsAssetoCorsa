"""Reality check: how far is a built map from the real place?

    python tools/realitycheck/check.py views   TRACK --work DIR [--points points.json]
    python tools/realitycheck/check.py plans   TRACK --work DIR
    python tools/realitycheck/check.py measure TRACK --work DIR
    python tools/realitycheck/check.py card    TRACK --work DIR
    python tools/realitycheck/check.py compare OLD/scorecard.json NEW/scorecard.json

See docs/REALITY_CHECK.md. DIR holds street photos (CC BY-SA) and must be outside any git
checkout; nothing from it belongs in the repository.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SIZE = (960, 600)
HFOV = 78.0
QUOTA = {"intersection": 5, "house street": 5, "main road": 5, "shops": 3, "rural road": 5}


def outside_git(path: Path) -> Path:
    """Refuse a work folder inside a git checkout: street photos must not be committed."""
    path = path.resolve()
    for p in (path, *path.parents):
        if (p / ".git").exists():
            raise SystemExit(f"--work {path} is inside the git checkout {p}: use another folder")
    path.mkdir(parents=True, exist_ok=True)
    return path


class Track:
    """A built track folder: its projection, driving line and saved roads."""

    def __init__(self, folder: Path) -> None:
        from driftmaps.ac.ai_line import read_ai
        from driftmaps.geo.project import LocalProjection

        self.folder = Path(folder)
        self.route = json.loads((self.folder / "route.json").read_text(encoding="utf-8"))
        o = self.route["origin"]
        self.proj = LocalProjection(o["lat"], o["lon"])
        self.line = read_ai(self.folder / "ai" / "fast_lane.ai").positions.astype(np.float64)
        self.xy = np.column_stack([self.line[:, 0], -self.line[:, 2]])  # east, north
        self.lonlat = self.proj.from_xy(self.xy)
        self.kn5 = self.folder / f"{self.folder.name}.kn5"

    def ways(self) -> tuple:
        """The OSM roads near the route, the same query the build made (so usually cached)."""
        from driftmaps.geo.overpass import fetch_network
        from driftmaps.geo.router import Route

        route = Route.load(self.folder / "route.json")
        return fetch_network(route.polyline(step_m=5.0).lonlat).ways

    def ground_y(self, xy) -> float:
        return float(self.line[np.argmin(np.hypot(*(self.xy - xy).T)), 1])


def _save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def cmd_views(a) -> None:
    import choose
    import photos as ph
    import views

    track, work = Track(a.track), outside_git(a.work)
    lonlat = track.lonlat[:: max(1, len(track.lonlat) // 400)]
    every = ph.fetch_photos(lonlat, 100.0, work)
    roads = choose.roads_from_ways(track.ways(), track.proj)
    if a.points:  # the same cameras as an earlier round
        old = json.loads(a.points.read_text(encoding="utf-8"))
        by_id = {p.id: p for p in every}
        points = [{**q, "photo": by_id[q["id"]]} for q in old if q["id"] in by_id]
        if len(points) < len(old):
            print(f"warning: {len(old) - len(points)} earlier photos are no longer available")
    else:
        good = [p for p in every if ph.usable(p) and p.id not in a.skip]
        quota = json.loads(a.quota) if a.quota else QUOTA
        points = choose.choose(good, track.proj, roads, track.xy, quota, a.max_off)
        for i, q in enumerate(points):
            q["n"] = f"{i + 1:02d}"
        print(f"{len(every)} photos near the route, {len(good)} usable, {len(points)} chosen")
    out = work / a.name
    out.mkdir(parents=True, exist_ok=True)
    cams = []
    for q in points:
        (x, y), q["moved_m"] = choose.to_lane(np.array(q["xy"]), q["photo"].heading, roads)
        cams.append(views.camera_view((x, track.ground_y((x, y)), -y), q["photo"].heading,
                                      q["photo"].pitch, HFOV, SIZE))  # fmt: skip
    rows = []
    for q, (ours, info) in zip(points, views.render(track.folder, cams), strict=True):
        p = q["photo"]
        real, _ = ph.straighten(p, ph.download(p, work / "photos"), SIZE, HFOV)
        stem = f"{q['n']}_{q['setting'].replace(' ', '-')}"
        real.save(out / f"{stem}_real.jpg", quality=90)
        ours.save(out / f"{stem}_ours.jpg", quality=90)
        title = f"{q['n']}  {q['setting']}"
        views.side_by_side(real, ours, title, "REAL   " + p.credit, "OURS   " + a.label).save(
            out / f"{stem}_pair.jpg", quality=88
        )
        rows.append({"n": q["n"], "id": p.id, "setting": q["setting"], "road": q["road"],
                     "xy": q["xy"], "heading": round(p.heading, 1), "pitch": round(p.pitch, 1),
                     "date": p.date, "user": p.user, "url": p.url, "stem": stem,
                     "ground": info["ground"],
                     "on_route": choose.on_route(np.array(q["xy"]), p.heading, track.xy),
                     "moved_to_lane_m": round(q["moved_m"], 1)})  # fmt: skip
        print(f"  {stem}  {p.date}  {q['road']}")
    _save(out / "points.json", rows)


def aerial_square(track: Track, xy, size_m: float, px: int) -> np.ndarray:
    """(px, px, 4) R, G, B, NIR of the Ontario aerial photo around a local point, north up."""
    from driftmaps.geo.aerial import AerialSource, to_mercator
    from driftmaps.geo.overpass import default_cache_dir

    lon, lat = track.proj.from_xy(np.array([xy]))[0]
    mx, my = to_mercator(lon, lat)
    half = size_m / 2 / np.cos(np.radians(lat))
    box = (float(mx - half), float(my - half), float(mx + half), float(my + half))
    return AerialSource(default_cache_dir()).fetch(box, px, px)


def cmd_plans(a) -> None:
    import views
    from PIL import Image

    from driftmaps.geo.aerial import AerialError

    track, work = Track(a.track), outside_git(a.work)
    out = work / a.name
    out.mkdir(parents=True, exist_ok=True)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(track.xy, axis=0).T))])
    at = (np.arange(a.count) + 0.5) / a.count * s[-1]
    centres = np.column_stack([np.interp(at, s, track.xy[:, k]) for k in (0, 1)])
    cams = [views.plan_view(x, -y, a.size, 800) for x, y in centres]
    for i, (ours, _) in enumerate(views.render(track.folder, cams)):
        try:
            real = Image.fromarray(aerial_square(track, centres[i], a.size, 800)[..., :3])
        except AerialError as e:
            print(f"  plan {i + 1}: {e}")
            continue
        title = f"plan {i + 1:02d}   {at[i]:.0f} m along the line, {a.size:g} m across, north up"
        note = "REAL   Ontario GEO Imagery Data Service (Open Government Licence - Ontario)"
        views.side_by_side(real, ours, title, note, "OURS   " + a.label).save(
            out / f"plan_{i + 1:02d}.jpg", quality=88
        )
    print(f"{len(cams)} plans in {out}")


def _lidar(track: Track, grid, reach: float):
    """(ground, building mask, canopy height) grids from the Ontario lidar point cloud."""
    import shapely
    from scipy import ndimage

    from driftmaps.geo.lidar import LidarReader
    from driftmaps.geo.overpass import default_cache_dir

    line = shapely.LineString(track.line[:, [0, 2]])
    reader = LidarReader(track.proj, default_cache_dir())
    pts = reader.points([(line.buffer(reach).simplify(1.0), 3)])
    xy = np.column_stack([pts.xz[:, 0], -pts.xz[:, 1]])
    g = pts.cls == 2
    ground = grid.reduce(xy[g], pts.y[g], "min")
    idx = ndimage.distance_transform_edt(np.isnan(ground), return_distances=False,
                                         return_indices=True)  # fmt: skip
    ground = ground[tuple(idx)]
    b = pts.cls == 6
    roof = grid.reduce(xy[b], pts.y[b], "max") - ground
    veg = np.isin(pts.cls, (1, 3, 4, 5))
    high = grid.reduce(xy[veg], pts.y[veg], "max") - ground
    building = np.isfinite(roof)
    tall = (high >= 3.0) & (high < 40.0) & ~ndimage.binary_dilation(building, iterations=2)
    # Single cells are wires, poles and cars' reflections; crowns are at least 2 cells wide.
    tall = ndimage.binary_opening(ndimage.binary_closing(tall), np.ones((2, 2)))
    years = sorted({t.year for t in pts.tiles})
    return ground, building, roof, tall, f"Ontario lidar point cloud {years}"


def _corridor_photo(track: Track, grid, band: np.ndarray, px: int = 512):
    """The aerial photo on `grid` where `band` needs it, fetched in small tiles (the server
    answers large ones with HTTP 500). Missing tiles stay black: (photo, how many)."""
    from driftmaps.geo.aerial import AerialError

    photo = np.zeros((*grid.shape, 4), np.uint8)
    missing = 0
    for r in range(0, grid.shape[0], px):
        for c in range(0, grid.shape[1], px):
            part = band[r : r + px, c : c + px]
            if not part.any():
                continue
            centre = (grid.x0 + (c + px / 2) * grid.cell, grid.y1 - (r + px / 2) * grid.cell)
            try:
                tile = aerial_square(track, centre, px * grid.cell, px)
            except AerialError:
                missing += 1
                continue
            photo[r : r + px, c : c + px] = tile[: part.shape[0], : part.shape[1]]
    return photo, missing


def _our_brightness(track: Track) -> dict[str, float]:
    """Median grey level of the road and concrete textures, as stored in the KN5."""
    import io

    from PIL import Image

    from driftmaps.ac.kn5 import read_kn5

    kn5 = read_kn5(track.kn5)
    images = {t.name: t.data for t in kn5.textures}
    out = {}
    for key, mat in (("road", "road"), ("sidewalk", "concrete")):
        for m in kn5.materials:
            tex = next((t.texture_name for t in m.textures if t.slot_name == "txDiffuse"), None)
            if m.name == mat and tex in images:
                img = Image.open(io.BytesIO(images[tex])).convert("L")
                out[key] = float(np.median(np.asarray(img)))
    return out


def cmd_measure(a) -> None:
    import measure as ms
    from scipy import ndimage

    from driftmaps.ac.kn5 import read_kn5
    from driftmaps.geo import mapillary

    track, work = Track(a.track), outside_git(a.work)
    out = work / a.name
    out.mkdir(parents=True, exist_ok=True)
    tri = ms.class_triangles(read_kn5(track.kn5))
    grid = ms.Grid.around(track.xy, 125.0)
    dist = grid.distance_to(track.xy)
    mask = {k: grid.triangles(ms.plan(tri[k])) for k in tri if k not in ("tree",)}
    disc_xy, disc_r = ms.tree_discs(tri["tree"])
    ours_tree = grid.discs(disc_xy, disc_r)
    wall = ms.plan(tri["building"]).reshape(-1, 2)
    top = grid.reduce(wall, tri["building"][..., 1].ravel(), "max")
    result: dict = {"track": track.folder.name, "grid_m": grid.cell}

    ground, solid, roof, tall, src = _lidar(track, grid, 125.0)
    # Survey heights and the map's heights differ by one constant: align them on the road.
    flat = ndimage.binary_erosion(mask["road"], iterations=2)
    road_y = grid.reduce(ms.plan(tri["road"]).reshape(-1, 2), tri["road"][..., 1].ravel(), "min")
    shift = float(np.nanmedian((road_y - ground)[flat]))
    zone = (dist < 60) & ~mask["road"]
    result["buildings"] = {
        "source": src, "independence": "footprints: independent; heights: same source",
        **ms.buildings(mask["building"], top - shift, solid, roof, ground, dist),
    }  # fmt: skip
    result["trees"] = {
        "source": src, "independence": "same source",
        "within 60 m": ms.canopy(ours_tree, tall, zone),
        "street trees (within 15 m)": ms.canopy(ours_tree, tall, zone & (dist < 15)),
    }  # fmt: skip

    fine = ms.Grid.around(track.xy, 60.0, 0.5)
    near = fine.distance_to(track.xy)
    band = near < 45
    photo, missing = _corridor_photo(track, fine, band)
    have = photo.any(-1)
    fm = {k: fine.triangles(ms.plan(tri[k]))
          for k in ("road", "building", "driveway", "sidewalk", "kerb")}  # fmt: skip
    hard = ms.paved(photo) & have
    yard = ms.front_yards(fm["building"] & band, fm["road"], fm["sidewalk"] | fm["kerb"], 16)
    core = ndimage.binary_erosion(fm["road"], iterations=3) & band & have
    walk = ndimage.binary_erosion(fm["sidewalk"]) & band & have
    aerial = f"Ontario aerial photo, spring, read at 0.5 m; {missing} tiles missing"
    result["driveways"] = {"source": aerial, "independence": "independent",
                           **ms.driveways(fm["driveway"], hard, yard & band & have)}  # fmt: skip
    result["brightness"] = {
        "source": aerial, "independence": "independent for road and sidewalk",
        "real": ms.brightness(photo, {"road": core, "sidewalk": walk}),
        "ours": _our_brightness(track),
    }  # fmt: skip
    result["road_width"] = {
        "source": aerial, "independence": "same photo, measured separately",
        **_widths(track, fine, hard, fm),
    }  # fmt: skip

    feats = mapillary.drop_stale(mapillary.fetch_map_features(track.lonlat[::20], pad_m=60.0))
    kinds = {"traffic signal": "object--traffic-light", "street light": "object--street-light",
             "utility pole": "object--support--utility-pole", "stop sign": "regulatory--stop--",
             "fire hydrant": "object--fire-hydrant"}  # fmt: skip
    pos = track.proj.to_xy(np.array([(f.lon, f.lat) for f in feats]).reshape(-1, 2))
    r, c, ok = grid.rc(pos)
    close = np.zeros(len(feats), bool)
    close[ok] = dist[r[ok], c[ok]] < 30
    result["street objects"] = {
        "source": "Mapillary map features (photo recognition), 0-30 m from the route",
        "independence": "same source",
        **{k: {"seen_by_mapillary": int(sum(close[i] and f.value.startswith(v)
                                            for i, f in enumerate(feats)))}
           for k, v in kinds.items()},
        "our street lights": len(ms.posts(_vertices(track, "furn_"), 7.0, 12.0)),
    }  # fmt: skip
    _save(out / "measurements.json", result)
    print(json.dumps(result, indent=1))


def _vertices(track: Track, prefix: str) -> np.ndarray:
    """(n, 3) AC vertices of the meshes whose name starts with `prefix`."""
    from driftmaps.ac.kn5 import Mesh, read_kn5

    got = [np.asarray(m.positions, np.float64).reshape(-1, 3)
           for m in read_kn5(track.kn5).iter_nodes()
           if isinstance(m, Mesh) and m.name.startswith(prefix)]  # fmt: skip
    return np.vstack(got) if got else np.zeros((0, 3))


def _widths(track: Track, fine, hard: np.ndarray, fm: dict[str, np.ndarray]) -> dict:
    """Road widths every 10 m of the route, away from junctions, photo against map."""
    import choose
    import measure as ms

    roads = choose.roads_from_ways(track.ways(), track.proj)
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(track.xy, axis=0).T))])
    ours_hard = fm["road"] | fm["kerb"]
    real, ours, names = [], [], []
    off = np.arange(-14, 14.01, 0.5)
    for at in np.arange(20, s[-1] - 20, 10.0):
        p, q = (np.array([np.interp(v, s, track.xy[:, k]) for k in (0, 1)]) for v in (at, at + 2))
        if len(roads.junctions) and np.hypot(*(roads.junctions - p).T).min() < 35:
            continue
        u = (q - p) / max(np.hypot(*(q - p)), 1e-9)
        line = p + off[:, None] * np.array([u[1], -u[0]])
        r, c, ok = fine.rc(line)
        if not ok.all():
            continue
        a, b = ms.paved_width(hard[r, c], 0.5), ms.paved_width(ours_hard[r, c], 0.5)
        if a and b:
            real.append(sum(a))
            ours.append(sum(b))
            d = choose.segment_distance(p, roads.a, roads.b)
            d = np.where(np.isin(roads.kind(), choose.STREETS + choose.THROUGH), d, np.inf)
            names.append(roads.tags[roads.way[int(np.argmin(d))]].get("highway"))
    real, ours, names = np.array(real), np.array(ours), np.array(names)
    out = ms.widths(real, ours)
    out["by class"] = {str(k): ms.widths(real[names == k], ours[names == k])
                       for k in sorted(set(names.tolist()))}  # fmt: skip
    return out


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def cmd_card(a) -> None:
    import card
    import choose

    out = outside_git(a.work) / a.name
    points = _load(out / "points.json") or []
    route_xy = Track(a.track).xy
    for q in points:
        if "on_route" not in q:
            q["on_route"] = choose.on_route(np.array(q["xy"]), q["heading"], route_xy)
    review = _load(a.review or out / "review.json")
    if review is None:
        blank = {q["n"]: {"faults": [], "na": []} for q in points}
        _save(out / "review_blank.json", {"reviewer": "", "views": blank})
        print(f"no review yet: fill in {out / 'review_blank.json'} (codes below), save it as "
              "review.json and run this again")  # fmt: skip
        for code, (cat, text) in card.FAULTS.items():
            print(f"  {code:14s} {cat}: {text}")
    else:
        problems = card.check_review(review, [q["n"] for q in points])
        if problems:
            raise SystemExit("review.json:\n  " + "\n  ".join(problems))
    result = card.build(points, review, _load(out / "measurements.json"), a.track.name, a.label)
    _save(out / "scorecard.json", result)
    for cat, rows in (result.get("seen") or {}).items():
        for code, r in rows.items():
            if "views_with_fault" in r:
                print(f"{cat:15s} {code:15s} {r['views_with_fault']:3d} of {r['views_judged']:2d}"
                      f"   on the route {r['on_route'][0]} of {r['on_route'][1]}")  # fmt: skip
    print(out / "scorecard.json")


def cmd_compare(a) -> None:
    import card

    rows = card.compare(_load(a.old), _load(a.new))
    print("\n".join(rows) if rows else "no number changed")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("views", "plans", "measure", "card"):
        s = sub.add_parser(name)
        s.add_argument("track", type=Path)
        s.add_argument("--work", type=Path, required=True)
        s.add_argument("--name", default="round", help="sub-folder for this round")
        s.add_argument("--label", default="generated map in kn5view (not the game's lighting)")
        if name == "views":
            s.add_argument("--points", type=Path, help="points.json of an earlier round")
            s.add_argument("--max-off", type=float, default=150.0,
                           help="metres from the route; 15 keeps to the driven road")
            s.add_argument("--quota", help='JSON, e.g. {"house street": 8}')
            s.add_argument("--skip", nargs="*", default=[], help="photo ids to leave out")
        if name == "plans":
            s.add_argument("--count", type=int, default=8)
            s.add_argument("--size", type=float, default=140.0, help="metres across")
        if name == "card":
            s.add_argument("--review", type=Path, help="default: review.json in the round")
        s.set_defaults(run=globals()[f"cmd_{name}"])
    s = sub.add_parser("compare")
    s.add_argument("old", type=Path)
    s.add_argument("new", type=Path)
    s.set_defaults(run=cmd_compare)
    a = p.parse_args(argv)
    a.run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
