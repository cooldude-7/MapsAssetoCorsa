"""Every intersection, checked for what a driver sees: signs, stop lines, crosswalks, lines.

Measured, not taken from the plan: stop lines and crosswalks are looked for in the KN5's paint,
arm by arm, and signs in the final item list. Only which roads meet where comes from the
network. The rules are docs/research/intersections.md's."""

from __future__ import annotations

import collections

import numpy as np

from driftmaps.mapcheck.context import Ctx

STEP = 0.1  # probing distance along an arm
ACROSS = 24  # points across a leg
REACH = 42.0
WHITE = r"^paint_white|^marks_"


def _groups(ctx):
    """[(intersection, crossed roads per arm)] from the network, without any decision."""
    import shapely

    from driftmaps.geometry import network as nw
    from driftmaps.geometry.network import _connectors, _quads, _RoadsHere

    net, geo, m = ctx.net, ctx.geo, ctx.m
    if net is None or not net.junctions:
        return []
    q = _quads(net.route_columns[0], net.route_columns[1])
    wid = np.asarray(geo.way_id)
    hw = [(geo.route.ways.get(int(w)) or {}).get("highway", "") for w in wid]
    segs = {(min(e.u, e.v), max(e.u, e.v)) for e in geo.route.edges}
    ow = np.asarray(geo.oneway) if geo.oneway is not None else np.zeros(len(m), int)
    here = _RoadsHere(net.side_roads, net.carriage, m, hw, ow, q, net.masks.hidden, wid,
                      geo.route.ways, segs, {}, geo.lane_layout)  # fmt: skip
    out = []
    for x, inner in nw.group_junctions(net.junctions, here, _connectors(net.side_roads, ow, m)):
        polys = nw.crossed_roads(x.arms, inner)
        shapely.prepare(list(polys.values()))
        out.append((x, polys, inner))
    return out


SKEWS = sorted(np.tan(np.radians(np.arange(-16.0, 16.1, 2.0))), key=abs)


def _along(leg, ds):
    """`Leg.at` and `Leg.half` for many distances: points, directions away from the
    junction, unit left of the model (N, 2) and half widths (N,)."""
    m = leg.model
    s = leg.s0 + leg.sgn * np.asarray(ds, np.float64)
    at = m.s[0] + (s - m.s[0]) % m.length if m.closed else s
    i = np.clip(np.searchsorted(m.s, at, side="right") - 1, 0, len(m.s) - 2)
    t = np.clip((at - m.s[i]) / (m.s[i + 1] - m.s[i]), 0.0, 1.0)[:, None]
    p = m.centre[i] + t * (m.centre[i + 1] - m.centre[i])
    f = ((1 - t) * m.forward[i] + t * m.forward[i + 1])[:, [0, 2]]
    f /= np.maximum(np.linalg.norm(f, axis=1), 1e-9)[:, None]
    left = np.stack([f[:, 1], -f[:, 0]], 1)
    return p[:, [0, 2]], f * leg.sgn, left, np.interp(s, m.s, m.half_width)


def _probe(leg, paint):
    """White paint on the leg, on a lattice: (distances, lateral positions, hits, arriving
    lanes)."""
    ds = np.arange(0.0, min(REACH, leg.length), STEP)
    p, _, n, half = _along(leg, ds)
    lats = -half[:, None] + 2 * half[:, None] * np.linspace(0.08, 0.92, ACROSS)
    pts = p[:, None] + n[:, None] * lats[:, :, None]
    arr = np.zeros(lats.shape, bool)
    # The lanes change from station to station of the model only.
    m = leg.model
    s = leg.s0 + leg.sgn * ds
    s = m.s[0] + (s - m.s[0]) % m.length if m.closed else s
    _, first, group = np.unique(np.searchsorted(m.s, s), return_index=True, return_inverse=True)
    for g, k in enumerate(first):
        sp = leg.approach_span(float(ds[k]), True)
        if sp:
            q = lats[group == g]
            arr[group == g] = (q > sp[0] + 0.25) & (q < sp[1] - 0.25)
    hit = np.isfinite(paint.reduce(pts.reshape(-1, 2), "max")).reshape(lats.shape)
    return ds, lats, hit, arr


def _shares(lattice, skew):
    """(distances, share of the arriving lanes painted, share of the whole carriageway) along
    lines `skew` (a tangent) off square."""
    ds, lats, hit, arr = lattice
    k = np.arange(len(ds))[:, None] + np.round(lats * skew / STEP).astype(int)
    ok = (k >= 0) & (k < len(ds))
    k = np.clip(k, 0, len(ds) - 1)
    cols = np.arange(ACROSS)[None, :]
    h = hit[k, cols] & ok
    return ds, (h & arr).sum(1) / np.maximum(arr.sum(1), 1), h.mean(1)


def _runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1, strict=True))


def _crosswalk(ds, full, clear):
    for a, b in _runs(full > 0.22):
        if ds[b] - ds[a] >= 2.2 and ds[b] > clear - 3.0:
            return float(ds[a]), float(ds[b])
    lines = [0.5 * (ds[a] + ds[b]) for a, b in _runs(full > 0.8) if ds[b] - ds[a] <= 0.36]
    for u, v in zip(lines[:-1], lines[1:], strict=True):  # two lines, 2.4-3.5 m apart
        if 2.0 <= v - u <= 3.6 and v > clear - 3.0:
            return float(u), float(v)
    return None


def measure(leg, paint, clear):
    """What is painted on one leg: {"bar": d or None, "crosswalk": (d0, d1) or None,
    "skew": degrees off square of the paint}. Paint up to 16 degrees off square to the leg
    counts (a crosswalk is square to the road as a whole, not to a carriageway's bend)."""
    out = {"bar": None, "crosswalk": None, "skew": 0.0}
    if min(REACH, leg.length) <= STEP:
        return out
    lattice = _probe(leg, paint)
    for skew in SKEWS:
        ds, _, full = _shares(lattice, skew)
        cw = _crosswalk(ds, full, clear)
        if cw is not None:
            out["crosswalk"] = cw
            break
    cw = out["crosswalk"]
    if not leg.approach:
        return out
    for skew in SKEWS:
        ds, arrive, _ = _shares(lattice, skew)
        for a, b in _runs(arrive > 0.8):
            mid = 0.5 * (ds[a] + ds[b])
            if not 0.25 <= ds[b] - ds[a] + STEP <= 0.9 or mid < clear - 3.0:
                continue
            if cw is not None and cw[0] - 0.4 <= mid <= cw[1] + 0.4:
                continue
            out["bar"] = float(mid)
            out["skew"] = round(float(np.degrees(np.arctan(skew))), 0)
            return out
    return out


def _signs(leg, items, xz, reach=30.0):
    """The control signs (at `xz`) of a leg's arriving drivers: beside it, facing them."""
    ds = np.arange(0.0, min(reach, leg.length), 0.5)
    if not len(ds) or not len(items):
        return []
    pts, dirs, _, half = _along(leg, ds)
    out = []
    for i in np.flatnonzero(np.hypot(*(xz - pts[0]).T) <= reach + 12.0):
        k = int(np.argmin(np.linalg.norm(pts - xz[i], axis=1)))
        t = dirs[k]
        f = np.asarray(items[i].facing, float)
        right = float((xz[i] - pts[k]) @ np.array([t[1], -t[0]]))  # right of drivers going -t
        if abs(right) > half[k] + 9.0 or ds[k] < 1.0:
            continue
        cos = float(f @ t)
        if cos < 0.5:
            continue
        out.append(dict(kind=items[i].kind, d=float(ds[k]), right=right, cos=cos,
                        edge=abs(right) - float(half[k])))  # fmt: skip
    return out


def intersections(ctx: Ctx) -> dict[str, list[dict]]:
    if ctx.sc.furniture is None:  # built without signs and signals: nothing to compare
        return {}
    from driftmaps.geometry.intersections import _clear, road_divides
    from driftmaps.geometry.street_items import highway_rank

    paint = ctx.locator(WHITE, up_only=False)
    items = ctx.items
    control = [it for it in items if it.kind in ("sign:stop", "sign:yield", "sign:all_way")]
    control_xz = np.array([(i.position[0], i.position[2]) for i in control]).reshape(-1, 2)
    signal_items = [it for it in items if it.kind == "signal:traffic"]
    poles = ctx.sc.furniture.signals.poles
    flags = collections.defaultdict(list)
    table = collections.Counter()
    listing = []
    groups = _groups(ctx)
    centres = np.array([x.centre for x, _, _ in groups]).reshape(-1, 2)

    def own(xz, k):
        """Whether what stands at `xz` belongs to intersection `k` (the nearest one)."""
        d = np.hypot(*(centres - np.asarray(xz, float)).T)
        return d[k] < 45.0 and d[k] <= d.min() + 1e-6

    lights = np.array([(i.position[0], i.position[2]) for i in signal_items]).reshape(-1, 2)
    poles = [p for p in poles if len(lights)  # those that were kept (`clearance`)
             and np.hypot(*(lights - np.asarray(p.xz)).T).min() < 0.5]  # fmt: skip
    for number, (x, crossed, _) in enumerate(groups):
        main = [a for a in x.arms if a.public and not a.link and (a.evidence or not a.window)]
        if len(main) < 3 or road_divides(main):
            continue
        gap = 6.0 if len(x.nodes) == 1 else 35.0
        where = ctx.where(x.centre)
        rows = []
        lit = [
            it
            for it in signal_items
            if own((it.position[0], it.position[2]), number)
        ]
        for k, arm in enumerate(x.arms):
            legs = []
            for lg in arm.legs:
                clear = _clear(lg, crossed[k], gap)
                r = measure(lg, paint, clear)
                beside = _signs(lg, control, control_xz) if lg.approach else []
                r.update(clear=clear, leg=lg, signs=beside)
                legs.append(r)
            rows.append((arm, legs))
        kinds = []
        for arm, legs in rows:
            if not any(arm is a for a in main):
                continue
            ap = [r for r in legs if r["leg"].approach]
            if not ap:
                kinds.append((arm, "out"))
                continue
            sg = [s for r in ap for s in r["signs"]]
            st = {s["kind"] for s in sg}
            kinds.append((arm, "stop" if "sign:stop" in st else "yield" if "sign:yield" in st
                          else "free"))  # fmt: skip
        state = [k for _, k in kinds if k != "out"]
        n_stop = state.count("stop")
        is_signal = bool(lit) and n_stop < len(state)
        ctrl = ("signal" if is_signal else "all_way" if n_stop == len(state)
                else "none" if n_stop == 0 and "yield" not in state else "partial")  # fmt: skip
        arms_n = len(main)
        shape = "T" if arms_n == 3 else f"{arms_n}-way"
        divided = any(a.divided for a in main)
        cls = max(highway_rank(a.highway) for a in main)
        where.update(shape=shape, control=ctrl, arms=arms_n, node=x.nodes[0], divided=divided)

        def flag(name, where=where, **kw):
            flags[name].append({**where, **kw})

        same = {tuple(sorted(a.key)) for a in main}
        if ctrl == "none" and len(same) > 1:
            flag("no_control")
        if ctrl == "partial":
            free = [a for a, k in kinds if k == "free"]
            if len(free) > 2:
                flag("minor_without_sign", free=len(free))
            elif len(free) == 2 and float(free[0].direction @ free[1].direction) > -0.3:
                flag("free_arms_not_one_road")
            elif len(free) == 1 and all(k != "out" for _, k in kinds):
                flag("one_arm_without_sign")
        if is_signal and n_stop:
            flag("stop_sign_at_signals", n=n_stop)
        for arm, legs in rows:
            for r in legs:
                lg = r["leg"]
                road = f"{lg.kind}:{lg.road}"
                st = [s for s in r["signs"] if s["kind"] == "sign:stop"]
                if st and r["bar"] is None and lg.length > r["clear"] + 6.0:
                    flag("stop_without_line", road=road)
                if r["bar"] is not None and not st and not is_signal:
                    flag("line_without_stop", road=road)
                if len(st) > 1:
                    flag("doubled_stop", road=road)
                if ctrl == "all_way" and st and not any(
                    s["kind"] == "sign:all_way" for s in r["signs"]):  # fmt: skip
                    flag("all_way_tab_missing", road=road)
                for s in st[:1]:
                    if s["right"] < 0:
                        flag("stop_on_the_left", road=road)
                    elif s["cos"] < 0.9 or s["edge"] > 7.0:
                        flag("stop_hard_to_see", road=road, cos=round(s["cos"], 2),
                             edge=round(s["edge"], 1))  # fmt: skip
                    # OTM Book 5: at most 15 m from the crossing road, and not in front of the line.
                    if r["bar"] is not None and not (
                        s["d"] >= r["bar"] - 1.0 and s["d"] <= r["clear"] + 15.0
                    ):
                        flag("stop_far_from_line", road=road, m=round(s["d"] - r["bar"], 1))
                if r["bar"] is not None:
                    back = r["bar"] - max(r["clear"], r["crosswalk"][1] if r["crosswalk"] else 0)
                    if not 0.4 <= back <= 8.0:
                        flag("line_misplaced", road=road, m=round(back, 1))
                if is_signal and arm.public and not arm.link:
                    if lg.length < r["clear"] + 7.0:
                        continue
                    if r["crosswalk"] is None:
                        flag("signals_without_crosswalk", road=road)
                    if lg.approach and r["bar"] is None:
                        flag("signals_without_line", road=road)
            if arm.divided and all(r["crosswalk"] for r in legs):
                tang = [r["leg"].at(sum(r["crosswalk"]) / 2)[1] for r in legs]
                ax = tang[0] + tang[1]
                ax /= np.linalg.norm(ax)
                mids = [float((r["leg"].at(sum(r["crosswalk"]) / 2)[0] - x.centre) @ ax)
                        for r in legs]  # fmt: skip
                pq = [r["leg"].at(sum(r["crosswalk"]) / 2)[0] for r in legs]
                apart = float(np.linalg.norm(pq[0] - pq[1]))
                if abs(mids[0] - mids[1]) > max(0.6, 0.09 * apart):  # 5 degrees off square
                    flag("crosswalk_staggered", m=round(abs(mids[0] - mids[1]), 1))
            elif arm.divided and any(r["crosswalk"] for r in legs):
                flag("crosswalk_on_one_carriageway")
        if is_signal and poles:
            # by the node in its name (`sig:<node>:<arm>`): the nearest centre can be a side street
            near = [p for p in poles if p.ref.split(":")[1:2] in [[str(n)] for n in x.nodes]
                    or own(p.xz, number)]  # fmt: skip
            for arm, _ in rows:
                if arm.link or not arm.public or not arm.approach:
                    continue
                if near and not any(
                    p.axis is not None and p.heads
                    and float(np.asarray(p.axis) @ -arm.direction) > 0.8 for p in near
                ):  # fmt: skip
                    flag("approach_without_signal_head", highway=arm.highway)
        name = f"{shape} {ctrl}{' divided' if divided else ''}"
        table[name] += 1
        listing.append(
            {**where, "rank": cls, "arms": [(a.highway, sorted(a.key)[:1], k) for a, k in kinds]}
        )
    ctx.info["intersections"] = dict(checked=len(listing), groups=dict(table.most_common()),
                                     all=listing)  # fmt: skip
    return dict(sorted(flags.items()))
