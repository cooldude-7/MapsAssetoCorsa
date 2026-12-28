"""The medians as built against the aerial photo: raised where the photo shows asphalt, or over
a road. Only here, not in every build (`driftmaps.mapcheck`): it needs the photo again."""

from __future__ import annotations

import numpy as np
import shapely

from driftmaps.mapcheck.surfaces import DRIVE


def _aerial(ctx):
    from driftmaps.elevation.sources import default_cache_dir
    from driftmaps.geo.aerial import AerialSource
    from driftmaps.geometry.aerial_ground import AerialGround

    src = AerialSource(default_cache_dir(), offline=True)
    return AerialGround(src, ctx.geo.projection)


def _photo_classes(ag, poly, step=0.5):
    from driftmaps.geometry.aerial_ground import classify

    g = poly.buffer(-0.5)
    if g.is_empty:
        g = poly
    x0, z0, x1, z1 = g.bounds
    xs, zs = np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step))
    p = np.stack([xs.ravel(), zs.ravel()], 1)
    p = p[shapely.contains_xy(g, p[:, 0], p[:, 1])]
    if not len(p):
        return None
    v = ag.sample_at(p, 0.3)
    ok = np.all(np.isfinite(v), 1)
    if not ok.any():
        return None
    v = np.clip(v[ok], 0, 255).astype(np.uint8)
    cls = classify(v)
    lum = (v[:, :3].astype(float) / 255) @ np.array([0.3, 0.59, 0.11])
    pave = cls == 0
    return dict(
        veg=round(float(np.mean(cls == 1)), 2),
        asphalt=round(float(np.mean(pave & (lum < 0.42))), 2),
        light=round(float(np.mean(pave & (lum >= 0.42))), 2),
    )


def medians(ctx):
    from driftmaps.geometry import divided

    net = ctx.net
    if net is None:
        return dict(name="medians", count=0, top=[])
    ag = _aerial(ctx)
    loc = ctx.locator(DRIVE)
    out = []
    for poly in net.medians:
        w = divided.median_width(poly)
        kind = divided.median_kind(poly)
        hull = shapely.get_coordinates(poly.convex_hull)
        L = (
            float(np.max(np.linalg.norm(hull[:, None] - hull[None], axis=2)))
            if len(hull) > 2
            else 0
        )
        # drivable surface inside the median (median over a road, junction or driveway)
        g = poly.buffer(-0.3)
        x0, z0, x1, z1 = poly.bounds
        xs, zs = np.meshgrid(np.arange(x0, x1, 0.5), np.arange(z0, z1, 0.5))
        p = np.stack([xs.ravel(), zs.ravel()], 1)
        p = p[shapely.contains_xy(g, p[:, 0], p[:, 1])] if not g.is_empty else p[:0]
        on_road = 0.0
        if len(p):
            z = loc.reduce(p, "max")
            on_road = float(np.mean(np.isfinite(z)))
        ph = _photo_classes(ag, poly)
        h = ctx.where(np.array(poly.representative_point().coords[0]))
        h.update(
            kind=kind,
            width=round(w, 1),
            length=round(L, 1),
            area=round(poly.area, 1),
            on_road=round(on_road, 2),
            photo=ph,
        )
        # suspicious: built raised but the photo shows asphalt inside
        h["suspect"] = (
            bool(kind != "grass" and ph is not None and ph["asphalt"] > 0.5) or on_road > 0.05
        )
        out.append(h)
    sus = [h for h in out if h["suspect"]]
    return dict(
        name="medians",
        count=len(sus),
        total=len(out),
        raised=sum(h["kind"] != "grass" for h in out),
        top=sorted(sus, key=lambda h: -h["area"])[:40],
        all=sorted(out, key=lambda h: h["s"]),
    )
