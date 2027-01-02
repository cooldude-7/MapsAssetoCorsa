"""Every intersection, checked for what a driver sees: signs, stop lines, crosswalks, lines.

Measured, not taken from the plan: stop lines and crosswalks are looked for in the KN5's paint,
arm by arm, and signs in the final item list. Only which roads meet where comes from the
network. The rules are docs/research/intersections.md's."""

from __future__ import annotations

import collections

import numpy as np
import shapely

from driftmaps.mapcheck.context import Ctx
from driftmaps.mapcheck.photo_edge import built

STEP = 0.1  # probing distance along an arm
ACROSS = 24  # points across a leg
REACH = 42.0
NEXT_M = 4.0  # an intersection's own half: what is this near to it is not the last one's
WHITE = r"^paint_white|^marks_"
PAVED = r"^paint_(brick|rainbow)"  # crosswalks in one piece
LINE_FAR_M = 25.0  # what lies farther out than this past the crossing road is another's
ANY_PAINT = WHITE + r"|^paint_yellow"


def _main(x) -> list:
    """An intersection's public roads, without ramps and window streets."""
    return [a for a in x.arms if a.public and not a.link and (a.evidence or not a.window)]


def _groups(ctx):
    """[(intersection, crossed roads per arm)] from the network, without any decision."""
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
        _photo_said(x, net.intersections)
        polys = nw.crossed_roads(x.arms, inner)
        shapely.prepare(list(polys.values()))
        out.append((x, polys, inner))
    return out


def _photo_said(x, decided) -> None:
    """What the photo showed at `x` when the network was laid out."""
    for y in decided:
        if set(y.nodes) != set(x.nodes):
            continue
        for a in x.arms:
            near = [b for b in y.arms if (a.key & b.key or a.key == b.key)  # (a lane has no name)
                    and float(a.direction @ b.direction) > 0.9]
            if near:
                b = max(near, key=lambda b: float(a.direction @ b.direction))
                a.photo, a.stop_seen, a.unlined = b.photo, b.stop_seen, b.unlined
                a.stop_colour, a.lean = b.stop_colour, b.lean


SKEWS = sorted(np.tan(np.radians(np.arange(-26.0, 26.1, 2.0))), key=abs)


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


def _probe(leg, paint, straight=None, reach=REACH, islands=None, road=None):
    """White paint on the leg, on a lattice: (distances, lateral positions, hits, arriving
    lanes). `straight`: along the straight line through the leg this far out instead (the
    route's line cuts the corner where the route turns, and a carriageway bends round a
    median's nose; the street does not). `road`: what is paved, its curbs as the scan has them:
    lines end there, also where the map's road is wider."""
    ds = np.arange(0.0, min(reach, leg.length), STEP)
    p, t, n, half = _along(leg, ds)
    if straight is not None:
        p0, t0, n0, h0 = _along(leg, [min(straight, leg.length)])
        p = p0 + t0 * (ds - min(straight, leg.length))[:, None]
        t = np.repeat(t0, len(ds), 0)
        n, half = np.repeat(n0, len(ds), 0), np.repeat(h0, len(ds))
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
    if islands is not None:  # no lane, and no line, on an island
        arr &= ~shapely.contains_xy(islands, pts[..., 0], pts[..., 1])
    if road is not None:
        on = arr & shapely.contains_xy(road, pts[..., 0], pts[..., 1])
        arr = np.where(on.sum(1, keepdims=True) > 0.5 * arr.sum(1, keepdims=True), on, arr)
    hit = np.isfinite(paint.reduce(pts.reshape(-1, 2), "max")).reshape(lats.shape)
    return ds, lats, hit, arr, (p, t)


def _shares(lattice, skew):
    """(distances, share of the arriving lanes painted, share of the whole carriageway) along
    lines `skew` (a tangent) off square."""
    ds, lats, hit, arr, _ = lattice
    k = np.arange(len(ds))[:, None] + np.round(lats * skew / STEP).astype(int)
    ok = (k >= 0) & (k < len(ds))
    k = np.clip(k, 0, len(ds) - 1)
    cols = np.arange(ACROSS)[None, :]
    h = hit[k, cols] & ok
    on = h & arr
    share = on.sum(1) / np.maximum(arr.sum(1), 1)
    return ds, np.where(_no_lane_left(on, arr, lats), 1.0, share), h.mean(1)


NO_LANE_M, LINE_LEAST_M = 2.8, 2.0


def _no_lane_left(on, arr, lats):
    """(rows,) where one painted line (`on`) leaves no room for a lane beside it on either side
    of the arriving lanes `arr`: the painted centre line, or a corner built out, may lie nearer
    than the lanes of the model reach."""
    wide = (lats[:, -1] - lats[:, 0]) / (ACROSS - 1)
    a, b = arr.argmax(1), ACROSS - 1 - arr[:, ::-1].argmax(1)
    u, v = on.argmax(1), ACROSS - 1 - on[:, ::-1].argmax(1)
    whole = on.any(1) & (on.sum(1) == v - u + 1) & ((v - u + 1) * wide > LINE_LEAST_M)
    return whole & ((u - a) * wide < NO_LANE_M) & ((b - v) * wide < NO_LANE_M)


def _runs(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1, strict=True))


def _crosswalk(ds, full, clear):
    for a, b in _runs(full > 0.22):
        if ds[b] - ds[a] >= 2.2 and ds[b] > clear - 3.0:
            return float(ds[a]), float(ds[b])
    lines = [0.5 * (ds[a] + ds[b]) for a, b in _runs(full > 0.6) if ds[b] - ds[a] <= 0.36]
    for u, v in zip(lines[:-1], lines[1:], strict=True):  # two lines, 2.4-3.5 m apart
        if 2.0 <= v - u <= 3.6 and v > clear - 3.0:
            return float(u), float(v)
    return None


def measure(leg, paint, clear, reach=REACH, islands=None, road=None, lean=0.0):
    """What is painted on one leg: {"bar": d or None, "crosswalk": (d0, d1) or None,
    "skew": degrees off square of the paint, "middle": the
    crosswalk's (XZ, direction)}. Paint up to 26 degrees off square to the leg
    counts (a crosswalk is square to the road as a whole, not to a carriageway's bend); where
    the route turns, to the straight street past the bend. `lean`: how slanted the photo shows
    the paint (a tangent): one that lies more aslant than that counts there."""
    skews = _skews(lean)
    out = {"bar": None, "crosswalk": None, "skew": 0.0}
    if min(reach, leg.length) <= STEP:
        return out
    out = _read(leg, _probe(leg, paint, reach=reach, islands=islands, road=road), clear, skews)
    if (leg.kind == "side" and not leg.oneway
            or out["crosswalk"] and (out["bar"] or not leg.approach)):  # fmt: skip
        return out
    for far in (clear + 6.0, clear + 14.0):
        more = _read(leg, _probe(leg, paint, far, reach, islands, road), clear, skews)
        if bool(more["crosswalk"]) + bool(more["bar"]) > bool(out["crosswalk"]) + bool(out["bar"]):
            out = more
    return out


def _skews(lean: float) -> list[float]:
    if abs(lean) <= abs(SKEWS[-1]):
        return SKEWS
    beside = np.array([0.0, -0.035, 0.035, -0.07, 0.07])
    return [*SKEWS, *(lean + beside), *(-lean - beside)]  # (the leg may run the other way)


def _read(leg, lattice, clear, skews):
    out = {"bar": None, "crosswalk": None, "skew": 0.0}
    for skew in skews:
        ds, _, full = _shares(lattice, skew)
        cw = _crosswalk(ds, full, clear)
        if cw is not None:
            out["crosswalk"] = cw
            k = int(np.clip(round(sum(cw) / 2 / STEP), 0, len(ds) - 1))
            out["middle"] = lattice[4][0][k], lattice[4][1][k]  # (XZ, direction)
            break
    if not leg.approach:
        return out
    for skew in skews:
        ds, arrive, full = _shares(lattice, skew)
        # The crosswalk as it lies along this line: looked at square, a slanted one is so deep
        # that it reaches over its stop line.
        cw = out["crosswalk"] and (_crosswalk(ds, full, clear) or out["crosswalk"])
        for a, b in _runs(arrive > 0.8):
            mid = 0.5 * (ds[a] + ds[b])
            if not 0.25 <= ds[b] - ds[a] + STEP <= 0.9 or not -3.0 < mid - clear < LINE_FAR_M:
                continue
            if cw is not None and cw[0] - 0.4 <= mid <= cw[1] + 0.4:
                continue
            out["bar"] = float(mid)
            out["ends"] = cw and cw[1]  # (the crosswalk, measured along the same slant)
            out["skew"] = round(float(np.degrees(np.arctan(skew))), 0)
            return out
    return out


def _signs(leg, items, xz, reach=30.0, road=None, nodes=None):
    """The control signs (at `xz`) of a leg's arriving drivers: beside it, facing them. Where a
    wide corner has moved the curb away from the lane, beside what is paved (`road`).
    A sign the network put at another intersection than that of the junctions `nodes` is not
    theirs."""
    ds = np.arange(0.0, min(reach, leg.length), 0.5)
    if not len(ds) or not len(items):
        return []
    pts, dirs, _, half = _along(leg, ds)
    out = []
    for i in np.flatnonzero(np.hypot(*(xz - pts[0]).T) <= reach + 12.0):
        whose = str(getattr(items[i], "ref", "") or "").partition("junction:")[2]
        if nodes is not None and whose.isdigit() and int(whose) not in nodes:
            continue
        k = int(np.argmin(np.linalg.norm(pts - xz[i], axis=1)))
        t = dirs[k]
        f = np.asarray(items[i].facing, float)
        right = float((xz[i] - pts[k]) @ np.array([t[1], -t[0]]))  # right of drivers going -t
        edge = abs(right) - float(half[k])
        if road is not None and edge < 12.0:
            edge = min(edge, max(float(road.distance(shapely.Point(xz[i]))) - 0.25, 0.0))
        if edge > 9.0 or ds[k] < 1.0:
            continue
        cos = float(f @ t)
        if cos < 0.5:
            continue
        out.append(dict(kind=items[i].kind, d=float(ds[k]), right=right, cos=cos, edge=edge))
    return out


ONE_CROSSING_M = 6.0


def _one_crossing(x, every) -> tuple:
    """The junction nodes of `x` and of those so near that it is one crossing with them (two
    streets that meet a third a little apart): a sign at one of them is for all of it."""
    return tuple(n for y in every if np.hypot(*(np.asarray(y.centre) - x.centre)) < ONE_CROSSING_M
                 for n in y.nodes)  # fmt: skip


def _until_next(leg, own, others) -> float:
    """How far along the route's leg the next intersection's paint and signs can begin."""
    if leg.kind == "side":
        return np.inf
    ds = [(s - leg.s0) * leg.sgn for n, s in others if n not in own]
    return min((d for d in ds if d > 0.0), default=np.inf) - NEXT_M


def _node(ref: str) -> int | None:
    """The junction node in a signal pole's name, None without one."""
    parts = (ref or "").split(":")
    return int(parts[1]) if len(parts) > 2 and parts[0] == "sig" and parts[1].isdigit() else None


def _heads(poles, items) -> list[tuple[int | None, np.ndarray, np.ndarray]]:
    """(junction node, XZ, travel direction of its drivers) of every signal head on the poles
    that stand in the end (`clearance` can move or drop one)."""
    from driftmaps.geometry.signals import head_places

    at = {it.ref: np.array([it.position[0], it.position[2]]) for it in items}
    return [(_node(p.ref), h, t) for p in poles if p.ref in at
            for h, t in head_places(p, at[p.ref])]  # fmt: skip


def intersections(ctx: Ctx) -> dict[str, list[dict]]:
    if ctx.sc.furniture is None:  # built without signs and signals: nothing to compare
        return {}
    from driftmaps.geometry.intersections import _clear, road_divides
    from driftmaps.geometry.junction_rules import arm_rules
    from driftmaps.geometry.street_items import highway_rank

    paint = ctx.locator(WHITE, up_only=False)
    islands = shapely.union_all(list(getattr(ctx.net, "islands", None) or [])).buffer(0.3)
    shapely.prepare(islands)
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

    heads = _heads(poles, signal_items)
    on_route = [j for j in ctx.net.junctions if j.route_s is not None] if groups else []
    at = {j.node: j.route_s for j in on_route}
    others = [(n, at[n]) for x, _, _ in groups if len(_main(x)) >= 3 for n in x.nodes if n in at]
    for number, (x, crossed, _) in enumerate(groups):
        main = _main(x)
        if len(main) < 3 or road_divides(main):
            continue
        gap = 6.0 if len(x.nodes) == 1 else 35.0
        theirs = _one_crossing(x, [g[0] for g in groups])
        where = ctx.where(x.centre)
        rows = []
        road = None
        if getattr(ctx.net, "route_columns", ()):
            road = built(ctx.net, x.centre, REACH + 45.0).buffer(-0.25)
            shapely.prepare(road)
        # A pole's name says whose it is (`sig:<node>:<arm>`): a corner of a big intersection
        # can be nearer to the next street's.
        lit = [it for it in signal_items if _node(it.ref) in x.nodes
               or _node(it.ref) is None and own((it.position[0], it.position[2]), number)]
        for k, arm in enumerate(x.arms):
            legs = []
            lean = float(arm.lean[0]) if arm.photo == "seen" else 0.0
            yellow = arm.stop_colour == "yellow"  # (at the exit of a lot)
            lines = ctx.locator(ANY_PAINT, up_only=False) if yellow else paint
            for lg in arm.legs:
                clear = _clear(lg, crossed[k], gap)
                reach = _until_next(lg, x.nodes, others)
                r = measure(lg, lines, clear, min(REACH, reach), islands, road, lean)
                if r["crosswalk"] is None and arm.photo == "seen":
                    paved = ctx.locator(PAVED, up_only=False)
                    whole = measure(lg, paved, clear, min(REACH, reach), islands, road,
                                    lean)
                    r.update({k: whole[k] for k in ("crosswalk", "middle") if k in whole})
                beside = []
                if lg.approach:
                    beside = _signs(lg, control, control_xz, min(30.0, reach), road, theirs)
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
            elif (len(free) == 2 and float(free[0].direction @ free[1].direction) > -0.3
                  and not free[0].key & free[1].key):  # (one street may bend here)  # fmt: skip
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
                if st and r["bar"] is None and not arm.unlined and lg.length > r["clear"] + 6.0:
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
                    back = r["bar"] - max(r["clear"], r.get("ends") or 0.0)
                    if back < 0.4 or back > 8.0 and not arm.stop_seen:
                        flag("line_misplaced", road=road, m=round(back, 1))
                if (not is_signal and arm.photo == "seen" and r["crosswalk"] is None
                        and lg.length > r["clear"] + 7.0):  # fmt: skip
                    flag("crosswalk_only_in_photo", road=road)
                if is_signal and arm.public and not arm.link:
                    if lg.length < r["clear"] + 7.0:
                        continue
                    if r["crosswalk"] is None and arm.photo == "seen":
                        flag("crosswalk_only_in_photo", road=road)
                    elif r["crosswalk"] is not None and arm.photo == "none":
                        flag("crosswalk_not_in_photo", road=road)
                    elif arm.photo is None and arm_rules(arm, "signal").crosswalk:
                        flag("signals_without_crosswalk" if r["crosswalk"] is None
                             else "crosswalk_guessed", road=road)  # fmt: skip
                    if lg.approach and r["bar"] is None:
                        flag("signals_without_line", road=road)
            if arm.divided and all(r["crosswalk"] for r in legs):
                # (the route's line may still turn into the street there)
                tang = [r["middle"][1] if r["leg"].kind == "side" else
                        r["leg"].at(min(sum(r["crosswalk"]) / 2 + 10.0, r["leg"].length))[1]
                        for r in legs]  # fmt: skip
                ax = tang[0] + tang[1]
                ax /= np.linalg.norm(ax)
                pq = [r["middle"][0] for r in legs]
                lean = arm.lean[0] if arm.photo == "seen" else 0.0  # (as the real one lies)
                slant = ax - lean * np.array([-ax[1], ax[0]])
                mids = [float((q - x.centre) @ slant) for q in pq]
                apart = float(np.linalg.norm(pq[0] - pq[1]))
                if abs(mids[0] - mids[1]) > max(0.6, 0.09 * apart):  # 5 degrees off square
                    flag("crosswalk_staggered", m=round(abs(mids[0] - mids[1]), 1))
            elif arm.divided and any(r["crosswalk"] for r in legs):
                flag("crosswalk_on_one_carriageway")
        mine = [h for h in heads if h[0] in x.nodes]
        for arm, legs in rows if is_signal and mine else ():
            if arm.link or not arm.public or not arm.approach:
                continue
            arm.ctrl = "signal"  # (as built: what stands there says so)
            axis = arm.axis if arm.axis is not None else arm.direction
            # OTM Book 12: 12 m past the stop line, which is 2 m and more before the crossing.
            line = max(
                float((r["leg"].at(r["bar"] or r["clear"])[0] - x.centre) @ axis)
                - (11.0 if r["bar"] else 8.0)
                for r in legs if r["leg"].approach
            )  # fmt: skip
            ahead = [h for _, h, t in mine if float(t @ -axis) > 0.8
                     and float((h - x.centre) @ axis) < line]  # fmt: skip
            if len(ahead) < arm_rules(arm, "signal").heads:
                flag("approach_without_signal_head", highway=arm.highway, heads=len(ahead))
        name = f"{shape} {ctrl}{' divided' if divided else ''}"
        table[name] += 1
        listing.append(
            {**where, "rank": cls, "arms": [(a.highway, sorted(a.key)[:1], k) for a, k in kinds]}
        )
    ctx.info["intersections"] = dict(checked=len(listing), groups=dict(table.most_common()),
                                     all=listing)  # fmt: skip
    return dict(sorted(flags.items()))
