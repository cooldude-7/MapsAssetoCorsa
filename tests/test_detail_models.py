"""Detailed models (geometry.detail): houses on synthetic footprints, street objects, cars."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pytest
import shapely
from detail_fixtures import (
    BARN,
    BAYED,
    BUNGALOW,
    ELL,
    GARAGE,
    HEXAGON,
    RECT,
    ROW,
    SHED,
    SPLIT,
    TEE,
    building,
    flat_ground,
)

from driftmaps.ac.model_textures import BANDS, swatch_uv
from driftmaps.geometry.detail import cars as C
from driftmaps.geometry.detail import checks as K
from driftmaps.geometry.detail import houses as H
from driftmaps.geometry.detail import others as O
from driftmaps.geometry.detail import street as T
from driftmaps.geometry.detail.kit import Kit
from driftmaps.geometry.detail.palettes import material, palette_fn, style_of
from driftmaps.geometry.detail.roofs import RoofShape, rect_part
from driftmaps.geometry.detail.scene import DetailScene
from driftmaps.geometry.primitives import MeshData
from driftmaps.geometry.street_items import LIGHT_STREET, POLE_UTILITY, StreetItem

STYLE = H.PALETTES["brick00"][0]
SUR = H.Surroundings(flat_ground())
SHAPES = dict(rect=RECT, ell=ELL, tee=TEE, bayed=BAYED, bungalow=BUNGALOW, split=SPLIT)


def plan(pts, style=STYLE, sur=SUR, seed=0, **kw):
    return H.plan_house(building(pts, **kw), style, sur, seed)


@pytest.mark.parametrize("ridge", [(1.0, 0.0), (0.0, 1.0)])
@pytest.mark.parametrize("roof", ["gabled", "hipped"])
@pytest.mark.parametrize("name", sorted(SHAPES))
def test_houses_are_closed_and_face_outwards(name, roof, ridge):
    p = plan(SHAPES[name], roof=roof, ridge=ridge, ident=name)
    assert p is not None
    assert K.house_problems(p) == []


@pytest.mark.parametrize("group", sorted(H.PALETTES))
def test_every_palette_builds(group):
    for k, style in enumerate(H.PALETTES[group]):
        p = plan(ELL, style, seed=k, ident=f"{group}{k}")
        assert K.house_problems(p) == []


def test_the_house_keeps_its_footprint_height_and_ridge():
    p = plan(ELL, turn=27.0, at=(40.0, -15.0))
    world = shapely.Polygon([p.world(q) for q in p.outline.ring])
    b = building(ELL, turn=27.0, at=(40.0, -15.0))
    assert world.symmetric_difference(b.polygon).area < 0.02 * b.area_m2
    assert p.eave == pytest.approx(b.eave_h, abs=0.6)


def test_the_garage_is_recessed_faces_the_street_and_is_told_to_the_driveways():
    p = plan(ELL)
    (edge, door), *rest = p.garages()
    assert not rest and edge.facing == "front"
    assert edge.a[1] == pytest.approx(max(q[1] for q in p.outline.ring))  # the part in front
    (d,) = H.garage_doors(p)
    n = np.array([-(d.b - d.a)[1], (d.b - d.a)[0]]) / np.hypot(*(d.b - d.a))
    assert n @ (0.0, 1.0) > 0.99
    # Its face stands inside the wall.
    pts, _, _ = K.triangles(H.build_house(p).level(0))
    mid = np.array([edge.frame.at(0.5 * (door.x0 + door.x1), 1.0, 0.0)])[0]
    flat = np.abs(np.ptp(pts[:, :, 2], axis=1)) < 1e-6
    around = (pts[:, :, 0].min(axis=1) < mid[0]) & (pts[:, :, 0].max(axis=1) > mid[0])
    around &= (pts[:, :, 1].min(axis=1) < 1.0) & (pts[:, :, 1].max(axis=1) > 1.0)
    assert pts[flat & around][:, :, 2].max() < mid[2] - 0.05


def test_a_porch_has_posts_and_a_door_and_stays_out_of_what_is_kept_clear():
    p = plan(ELL)
    assert len(p.porches) == 1
    assert any(o.kind == "door" for e in p.edges for o in e.openings)
    assert p.porches[0].depth > 1.6
    # A sidewalk close to the door: a shallower porch, or none.
    walk = shapely.box(6.3, 12.9, 60.0, 14.0)
    q = plan(ELL, sur=H.Surroundings(flat_ground(), clear=lambda poly: not poly.intersects(walk)))
    for porch in q.porches:
        f = porch.edge.frame
        x0, x1, d = porch.x0, porch.x1, porch.depth
        ring = [q.world(H.xz2(f, *v)) for v in ((x0, 0.05), (x1, 0.05), (x1, d), (x0, d))]
        assert shapely.Polygon(ring).intersection(walk).area < 0.05


def test_a_row_of_townhouses_repeats_its_units():
    p = plan(ROW, category="townhouse")
    assert p.units >= 3
    front = [e for e in p.edges if e.facing == "front"]
    doors = [o for e in front for o in e.openings if o.kind == "door" and o.x1 - o.x0 > 0.6]
    assert len(doors) == p.units
    assert K.house_problems(p) == []


LONG_ROW = [(0, 0), (37, 0), (37, 18), (0, 18)]


def test_a_long_house_in_town_becomes_a_row_with_projecting_entrances():
    style = H.PALETTES["estate"][0]
    p = plan(LONG_ROW, style, roof="gabled", rise=3.4, eave=5.9)
    assert p.units == 5 and len(p.towers) == 5 and len(p.garages()) == 5
    arches = [(e, o) for e in p.edges for o in e.openings if o.kind == "arch"]
    assert len(arches) == 5
    front = max(z for _, z in LONG_ROW) - 9.0
    assert all(e.a[1] == pytest.approx(front + H.TOWER_OUT_M, abs=0.02) for e, _ in arches)
    assert all(e.a[1] == pytest.approx(front, abs=0.02) for e, _ in p.garages())
    assert K.house_problems(p) == []
    # Out in the country the same building stays one house, and without room nothing is added.
    assert plan(LONG_ROW, style, town=False, eave=5.9).units == 1
    tight = H.Surroundings(flat_ground(), clear=lambda poly: False)
    assert plan(LONG_ROW, style, sur=tight, eave=5.9).towers == []


def test_a_row_faces_a_street_with_its_long_side():
    end_on = dict(front=(1.0, 0.0), eave=5.9)  # the nearest road passes the end of the row
    street = {(0.0, -1.0): 7.0, (0.0, 1.0): math.inf}
    sur = H.Surroundings(flat_ground(), street=lambda p, n: street.get(
        tuple(np.round(n, 3) + 0.0), 3.0))  # fmt: skip
    p = plan(LONG_ROW, sur=sur, **end_on)
    d = p.world(p.front) - p.world((0.0, 0.0))
    assert d == pytest.approx([0.0, -1.0], abs=1e-6)


def test_a_palette_chosen_elsewhere_is_used():
    houses = [building(ELL, ident=f"h{i}", at=(16.0 * i, 0.0)) for i in range(9)]
    own = H.PALETTES["modern"][1]
    pick = {"h0": "estate", "h1": own}
    styles = H.street_styles(houses, "s", lambda b: pick.get(b.id))
    assert styles["h0"] in H.PALETTES["estate"] and styles["h1"] is own
    plain = H.street_styles(houses, "s")
    assert set(styles) == set(plain) == {b.id for b in houses}


def test_neighbours_differ_but_a_house_never_changes():
    a, b = plan(ELL, ident="a"), plan(ELL, ident="a")
    pa, _, _ = K.triangles(H.build_house(a).level(0))
    pb, _, _ = K.triangles(H.build_house(b).level(0))
    assert np.array_equal(pa, pb)
    looks = {tuple(sorted((o.kind, round(o.x0, 2)) for e in plan(ELL, ident=f"n{i}", seed=i).edges
                          for o in e.openings)) for i in range(8)}  # fmt: skip
    assert len(looks) > 1
    street = [building(ELL, ident=f"h{i}", at=(16.0 * i, 0.0)) for i in range(12)]
    styles = H.street_styles(street, "s")
    assert 2 <= len(set(styles.values())) <= 8


def test_awkward_footprints_fall_back():
    ring = [(12 * math.cos(t), 12 * math.sin(t)) for t in np.linspace(0, 2 * np.pi, 24)[:-1]]
    for pts in (ring, [(0, 0), (20, 0), (0, 14)], [(0, 0), (30, 0), (30, 1.2), (0, 1.2)]):
        p = plan(pts)
        assert p is None or K.house_problems(p) == []
    p = plan(HEXAGON)
    assert p is None or K.house_problems(p) == []


@pytest.mark.parametrize(("pts", "category", "kw"), [
    (BARN, "barn", dict(eave=4.6, rise=3.6)),
    (GARAGE, "garage", dict(eave=2.7, rise=1.6, ridge=(0.0, 1.0))),
    (SHED, "shed", dict(eave=2.4, roof="flat")),
])  # fmt: skip
def test_outbuildings(pts, category, kw):
    made = O.build_outbuilding(building(pts, category=category, roof=kw.pop("roof", "gabled"),
                                        **kw), "s")  # fmt: skip
    assert made is not None
    assert K.kit_problems(made[0]) == []


def test_flat_roofs_get_a_parapet_and_units_inside_the_outline():
    b = building([(0, 0), (60, 0), (60, 30), (0, 30)], roof="flat", category="commercial",
                 eave=6.0)  # fmt: skip
    kit = O.flat_roof_kit(b, "s")
    p, n, _ = K.triangles(kit)
    found = K.kit_problems(kit)  # the units stand on the plain model's roof
    assert [t for t in found if "touching" not in t] == []
    assert p[:, :, 1].max() > 6.3
    high = p[p[:, :, 1].min(axis=1) > 6.5]
    assert b.polygon.contains(shapely.multipoints(high.reshape(-1, 3)[:, [0, 2]]))


def test_loading_docks_only_where_goods_come_in():
    tops = {}
    for use in ("industrial", "office", "parking"):
        b = building([(0, 0), (60, 0), (60, 30), (0, 30)], roof="flat", category="commercial",
                     eave=6.0)  # fmt: skip
        b.use, b.ground_style, b.front_edge = use, None, 0
        p, _, _ = K.triangles(O.flat_roof_kit(b, "s"))
        tops[use] = ((p[:, :, 1].min(axis=1) < 1.3).any(), p[:, :, 1].max() > 6.6)
    assert tops == {"industrial": (True, True), "office": (False, True), "parking": (False, False)}


def test_street_objects_stand_on_the_ground_and_face_outwards():
    base, to = (3.0, 50.0, -4.0), np.array([0.6, 0.8])
    makers = {
        "pole": lambda k: T.utility_pole(k, base, to, transformer=True),
        "light": lambda k: T.led_light(k, base, to),
        "low pole": lambda k: T.utility_pole(k, base, to, 7.5),
        "tall pole": lambda k: T.utility_pole(k, base, to, 18.0),
        "long arm": lambda k: T.led_light(k, base, to, False, 10.5, 3.8),
        "double": lambda k: T.led_light(k, base, to, False, 10.5, 3.4, True),
        "lantern": lambda k: T.lantern_light(k, base, to, 6.0, 1.2),
        "post": lambda k: T.lantern_light(k, base, to, 4.5, 0.0),
        "hydrant": lambda k: T.hydrant(k, base, to),
        "mailbox": lambda k: T.rural_mailbox(k, base, to),
        "boxes": lambda k: T.community_mailbox(k, base, to),
        "transformer": lambda k: T.pad_transformer(k, base, to),
        "bin": lambda k: T.bin_cart(k, base, to, "bin_blue"),
        "cabinet": lambda k: T.signal_cabinet(k, base, to),
    }
    for name, make in makers.items():
        kit = Kit()
        make(kit)
        assert K.kit_problems(kit, overlap_m2=0.01) == [], name
        p, _, _ = K.triangles(kit)
        assert 49.0 < p[:, :, 1].min() < 50.01, name
        assert np.abs(p[:, :, [0, 2]] - (3.0, -4.0)).max() < 4.0, name


def test_wires_hang_between_the_poles():
    a, b = Kit(), Kit()
    pa = T.utility_pole(a, (0.0, 10.0, 0.0), (1.0, 0.0))
    pb = T.utility_pole(b, (45.0, 12.0, 0.0), (1.0, 0.0))
    assert len(pa) == len(pb) == 5
    kit = Kit()
    T.wire(kit, pa[0], pb[0])
    p, _, _ = K.triangles(kit)
    ends = np.array([pa[0], pb[0]])
    assert p[:, :, 0].min() == pytest.approx(ends[0][0], abs=0.05)
    assert p[:, :, 0].max() == pytest.approx(ends[1][0], abs=0.05)
    mid = p[np.abs(p[:, :, 0] - 22.5) < 3.0][:, 1]
    assert 0.3 < ends[:, 1].mean() - mid.min() < 1.6


@pytest.mark.parametrize("kind", sorted(C.KINDS))
def test_cars_are_closed_low_poly_and_fit_their_room(kind):
    kit = C.build_car(kind, "car_red")
    assert K.kit_problems(kit, overlap_m2=0.01) == []
    assert kit.triangles <= 340
    p, _, _ = K.triangles(kit)
    size = np.ptp(p, axis=(0, 1))
    length, width = C.ROOM[kind]
    assert size[2] <= length and size[0] <= width + 0.15 and 1.3 < size[1] < 2.1
    assert p[:, :, 1].min() == pytest.approx(0.0, abs=0.02)


def test_heading_zero_faces_north_and_turns_clockwise():
    assert C.heading_of(np.array([0.0, -1.0])) == pytest.approx(0.0)
    assert C.heading_of(np.array([1.0, 0.0])) == pytest.approx(90.0)
    kit = C.build_car("pickup", "car_red")  # the box is at the back
    cab = max(K.triangles(kit)[0].reshape(-1, 3).tolist(), key=lambda q: q[1])
    assert cab[2] < 0.3


# --------------------------------------------------------------------------------------------
# A made-up street
# --------------------------------------------------------------------------------------------


class Drive:
    def __init__(self, polygon):
        self.polygon = polygon


@pytest.fixture(scope="module")
def street():
    """Forty houses on both sides of a straight road along x, with a lot at its end."""
    houses = []
    for i in range(20):
        houses.append(building(ELL, ident=f"n{i}", at=(18.0 * i, -32.0)))
        houses.append(building(ELL, ident=f"s{i}", at=(18.0 * i + 12.0, 32.0), turn=180.0))
    road = shapely.box(-40.0, -4.5, 420.0, 4.5)
    walks = shapely.union_all([shapely.box(-40.0, z, 420.0, z + 1.5) for z in (-8.0, 6.5)])
    route = np.column_stack([np.arange(-30.0, 410.0, 2.0), np.zeros(220)])
    scene = DetailScene("street", flat_ground())
    scene.plan_houses(houses, keep_clear=shapely.union(road, walks), route_xz=route)
    plain = scene.plain_buildings(houses)
    drives = []
    for p in scene.houses.values():
        for d in p.b.doors:
            across = (d.b - d.a) / np.hypot(*(d.b - d.a))
            n = np.array([-across[1], across[0]])
            w = 0.5 * np.hypot(*(d.b - d.a)) + 0.4
            far = abs(d.centre[1]) - 4.5
            ring = [d.centre + across * s * w + n * t
                    for s, t in ((-1, 0), (1, 0), (1, far), (-1, far))]  # fmt: skip
            drives.append(Drive(shapely.Polygon(ring)))
    stalls = [shapely.Polygon([(380 + 2.7 * i, 12), (380 + 2.7 * i, 17.5), (382.7 + 2.7 * i, 17.5),
                               (382.7 + 2.7 * i, 12)]) for i in range(30)]  # fmt: skip
    scene.plan_street(houses, paved=road, sidewalks=walks, driveways=drives, stalls=stalls,
                      route_xz=route)  # fmt: skip
    return dict(scene=scene, houses=houses, plain=plain, road=road, walks=walks, drives=drives,
                stalls=stalls)  # fmt: skip


def test_the_street_is_furnished(street):
    s = street["scene"]
    assert len(s.houses) == 40
    assert s.counts["parked driveway"] > 5 and s.counts["parked lot"] > 0
    assert s.counts["fence metres"] and s.counts["shrub rows"] and s.counts["transformers"]
    # Each designed house is drawn once: its plain mesh is empty.
    assert all(b.mesh is not None and b.mesh.triangle_count == 0 for b in street["plain"])


def test_nothing_stands_on_the_road_the_sidewalk_or_in_a_house(street):
    s = street["scene"]
    keep = shapely.union(street["road"], street["walks"])
    walls = shapely.union_all([b.polygon for b in street["houses"]])
    for m in s.meshes:
        xz = m.mesh.positions[:, [0, 2]]
        low = m.mesh.positions[:, 1] < 100.0 + 2.2
        on = shapely.contains_xy(keep.buffer(-0.02), xz[low, 0], xz[low, 1])
        assert not on.any(), m.name
        if m.name.startswith(("models_street", C.MESH_PREFIX)):
            inside = shapely.contains_xy(walls.buffer(-0.12), xz[:, 0], xz[:, 1])
            assert not inside.any(), m.name


def test_no_trim_sticks_out_of_a_higher_gable_wall():
    big = rect_part(-6, -5, 6, 5, 3.0, 0.7, "sn")
    small = rect_part(-1.5, 0, 1.5, 5, 3.0, 0.7, "sn", kind="gable")  # its front in big's wall
    kit = Kit()
    RoofShape([big, small]).emit(kit, "shingle_grey", "white")
    pos = np.array([p for part in kit.pos.values() for p in part])
    out = pos[(pos[:, 2] > 5.05) & (np.abs(pos[:, 0]) < 3.0)]  # in front of the wall
    assert len(out) and np.all(out[:, 1] > big.height(3.0, 5.0) - 0.2)  # only big's own rake
    # Standing on its own it keeps its overhang.
    kit = Kit()
    RoofShape([small]).emit(kit, "shingle_grey", "white")
    assert max(p[2] for part in kit.pos.values() for p in part) == pytest.approx(5.3)


def test_cars_stand_on_the_pavement_not_in_it():
    x, z = [0.0, 10.0, 10.0, 0.0], [0.0, 0.0, 10.0, 10.0]
    slab = MeshData(np.array([x, [100.2, 100.2, 100.4, 100.4], z]).T, np.zeros((4, 3)),
                    np.zeros((4, 2)), np.zeros((4, 3)), np.array([0, 2, 1, 0, 3, 2]))  # fmt: skip
    deck = replace(slab, positions=slab.positions + [0.0, 5.0, 0.0])
    on = C.pavement_height([slab, deck], flat_ground())
    assert on(np.array([[5.0, 5.0], [2.0, 0.5], [20.0, 5.0]])) == pytest.approx(
        [100.3, 100.21, 100.0])  # fmt: skip
    assert C.pavement_height([], flat_ground())(np.array([1.0, 2.0])) == pytest.approx([100.0])


def test_parked_json_matches_the_meshes(street):
    s = street["scene"]
    data = C.parked_json(s.cars)
    assert data["version"] == 1 and data["cars"]
    groups = {m.name: m for m in s.meshes if m.name.startswith(C.MESH_PREFIX)}
    assert {c["mesh"] for c in data["cars"]} == set(groups)
    room = [d.polygon for d in street["drives"]] + street["stalls"]
    for name, m in groups.items():
        cars = [c for c in data["cars"] if c["mesh"] == name]
        q = m.mesh.positions
        # Every corner of the mesh belongs to one of its cars, and every car has its corners.
        owners = np.zeros(len(q), int)
        for c in cars:
            spot = C.room_polygon(np.array([c["x"], c["z"]]), c["heading_deg"], c["kind"])
            assert any(r.buffer(0.35).contains(spot) for r in room)
            own = shapely.contains_xy(spot.buffer(0.1), q[:, 0], q[:, 2])
            owners += own
            assert own.sum() == C.car_mesh(next(s for s in street["scene"].cars if
                                                (round(s.x, 3), round(s.z, 3)) == (c["x"], c["z"])
                                                )).vertex_count  # fmt: skip
            assert q[own][:, 1].min() == pytest.approx(c["y"], abs=0.05)
        assert np.all(owners == 1)
        box = next(w for w in s.meshes if w.name == name.replace(C.MESH_PREFIX, C.WALL_PREFIX))
        assert box.flags["is_renderable"] is False
        lo, hi = box.mesh.positions.min(axis=0), box.mesh.positions.max(axis=0)
        assert np.all(lo <= q.min(axis=0) + 0.35) and np.all(hi >= q.max(axis=0) - 0.35)


def test_levels_of_detail_share_their_switching_distance(street):
    by = {m.name: m for m in street["scene"].meshes}
    near = [m for n, m in by.items() if n.startswith("models_near")]
    far = [m for n, m in by.items() if n.startswith("models_far")]
    assert near and far
    outs = {round(m.flags["lod_out"], 1) for m in near}
    assert {round(m.flags["lod_in"], 1) for m in far} <= outs | {0.0}


@dataclass(frozen=True)
class _Palette:  # what a chooser of street colours hands over
    wall: str = "brick_tan"
    ground: str = "stone_tan"
    roof: str = "shingle_brown"
    trim: str = "cream"
    garage: str = "almond"
    door: str = "brown"
    era: str = "new"
    family: str = "tan"


def test_a_street_palette_becomes_a_house_style():
    s = style_of(_Palette())
    assert (s.front, s.front_upper, s.side) == ("stone_light", "brick_tan", "brick_tan")
    assert (s.era, s.tower, s.garage, s.door, s.trim) == (
        "estate", "stone_light", "almond", "wood", "cream")  # fmt: skip
    dark = style_of(_Palette(wall="brick_charcoal", ground="", trim="black", family="grey"))
    assert dark.front == "brick_charcoal" and dark.frame == "black" and not dark.tower
    # Names this atlas does not hold become the closest it has.
    assert material("brick_new_one") == "brick_tan" and material("glass_wall") == "stucco"
    odd = style_of(_Palette(wall="stone_x", trim="pink", garage="pink", door="pink", era="older"))
    assert K.house_problems(plan(ELL, odd)) == []


def test_every_plain_house_colour_has_a_detailed_material():
    from driftmaps.ac.building_textures import STYLES

    assert all(material(s.name) in BANDS for s in STYLES)
    for name in ("brick_red", "brick_brown", "brick_buff", "stone", "siding_grey"):
        assert material(name) == name


def test_every_street_colour_is_in_the_detailed_atlas_by_its_own_name():
    """The colour helper's palettes, whole: only the light ledgestone has another name here."""
    from driftmaps.ac.building_textures import _BRICK
    from driftmaps.ac.model_textures import (
        DOOR_DESIGNS,
        GARAGE_DESIGNS,
        HOUSE_W,
        SWATCHES,
        house_atlas,
    )
    from driftmaps.geometry.building_colours import _COUNTRY, _DOORS, FAMILIES, house_palette

    atlas = np.asarray(house_atlas(), float)
    for fam in (*FAMILIES.values(), _COUNTRY):
        names = {n for n, _ in (*fam.walls, *fam.grounds) if n}
        assert {n for n in names if material(n) != n} <= {"stone_tan"}
        assert {n for n, _ in fam.roofs} <= BANDS.keys()
        assert {n for n, _ in fam.trims} <= SWATCHES.keys()
        assert {n for n, _ in fam.garages} <= set(GARAGE_DESIGNS)
    assert {"wood" if n == "brown" else n for n, _ in _DOORS} <= set(DOOR_DESIGNS)
    for name, rgb in _BRICK.items():  # and the same colour as on a plain house
        y, h, _ = BANDS[name]
        mean = atlas[y : y + h].reshape(h * HOUSE_W, 3).mean(axis=0)
        assert np.abs(mean - rgb).max() < 22, name
    for k in range(40):
        s = style_of(house_palette(f"Street {k}", f"h{k}", ("new", "older", "country")[k % 3]))
        assert K.house_problems(plan(ELL, s, seed=k)) == []


@dataclass
class _Plan:
    items: list
    wires: list
    signals: object = field(default_factory=lambda: type("S", (), {"poles": []})())


def test_measured_poles_and_lamps_keep_their_height_and_style():
    def item(kind, x, z, ref, text="", facing=(0.0, 1.0)):
        return StreetItem(kind, (x, 100.0, z), facing, "lidar", text, ref)

    heights = (7.5, 11.0, 18.0)
    poles = [item(POLE_UTILITY, 45.0 * i, -9.0, f"pole:{h}") for i, h in enumerate(heights)]
    lamps = [item(LIGHT_STREET, 20.0, -8.0, "lamp:lantern:6.0:1.2"),
             item(LIGHT_STREET, 60.0, 0.0, "lamp:double:11.0:3.4"),
             item(LIGHT_STREET, 45.0, -9.0, "lamp:cobra:8.2:2.4", "on_pole")]  # fmt: skip
    wires = [np.array([poles[i].position, poles[i + 1].position]) for i in range(2)]
    scene = DetailScene("lamps", flat_ground())
    left = scene.plain_furniture(_Plan([*poles, *lamps], wires))
    assert left.items == [] and left.wires == []  # nothing is drawn twice
    scene.plan_street([], paved=shapely.box(-20, -4, 120, 4), sidewalks=shapely.Polygon(),
                      driveways=[], stalls=[], route_xz=np.zeros((1, 2)))  # fmt: skip
    assert scene.counts["hydro poles"] == 3 and scene.counts["wire spans"] == 2
    p = np.concatenate([m.mesh.positions for m in scene.meshes if m.name.startswith("models_pol")])

    def top(x, z, r=0.5):
        near = np.hypot(p[:, 0] - x, p[:, 2] - z) < r
        return p[near, 1].max() - 100.0

    assert [top(45.0 * i, -9.0, 0.2) for i in range(3)] == pytest.approx(heights, abs=0.3)
    assert top(20.0, -8.0, 1.0) == pytest.approx(6.5, abs=0.1)  # the top of its crook
    u, v = swatch_uv("led")
    uv = np.concatenate([m.mesh.uvs for m in scene.meshes if m.name.startswith("models_pol")])
    lens = p[np.hypot(*(uv - (u, v)).T) < 1e-6]
    assert len(lens) == 4 * 4  # one lens per head: lantern, two of the double arm, on the pole
    double = np.abs(lens[np.abs(lens[:, 0] - 60.0) < 1, 2])  # as far out as measured
    assert len(double) == 8 and np.abs(double - 3.4).max() < 0.4


def test_the_palette_hook_is_one_function():
    houses = [building(ELL, ident=f"h{i}", at=(16.0 * i, 0.0)) for i in range(4)]
    fn = palette_fn(lambda b: _Palette() if b.id != "h3" else None)
    styles = H.street_styles(houses, "s", fn)
    assert all(styles[f"h{i}"] == style_of(_Palette()) for i in range(3)) and styles["h3"]
    assert palette_fn(None) is None
