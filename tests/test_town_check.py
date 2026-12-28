"""The map check on a small real piece of a town: no more faults than when it was recorded."""

from __future__ import annotations

import socket

import pytest
import town_piece

from driftmaps import build
from driftmaps.ac.kn5 import Texture
from driftmaps.ac.textures import kn5_texture, solid_texture

# What the map check found in this piece when it was recorded (2026-12-28). Any other kind: none.
LIMITS = {
    "surface_step": 22,  # the edges of gravel yards and lots
    "paint_on_other_road": 1,
    "light_in_driveway": 4,
    "fence_crossing": 1,
    "fence_alone": 1,
}


@pytest.fixture(scope="module")
def town(tmp_path_factory):
    """The built piece. Its pictures are blank: painting them takes as long as all the rest,
    and no check looks at them."""
    blank = kn5_texture("blank.dds", solid_texture((128, 128, 128), 16), "BC1", mipmaps=True).data
    tmp = tmp_path_factory.mktemp("town")

    def blocked(*args, **kwargs):
        raise OSError("the town test must not use the network")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(build, "_texture_data", lambda name: blank)
        mp.setattr(build, "_atlas", lambda name, wall_px=0: Texture(name=name, data=blank))
        mp.setattr(socket, "create_connection", blocked)
        return build.build_track(town_piece.route(), tmp / "out", town_piece.options(tmp / "cache"))


def test_the_piece_has_what_the_checks_look_at(town):
    """Few faults must not come from little being built."""
    net, sc = town.scenery.network, town.scenery
    assert town.stats["map_check"]["failed"] == []
    assert [len(x.arms) for x in net.intersections if x.kind == "signal"] == [4]
    assert net.medians and any(x.kind == "stop" for x in net.intersections)
    kinds = [i.kind for i in sc.furniture.items]
    assert sum(k.startswith("light:") for k in kinds) >= 30
    assert sum(k.startswith("sign:") for k in kinds) >= 15
    assert len(sc.furniture.signals.poles) >= 4 and len(sc.buildings) >= 150
    assert len(net.driveways) >= 60 and len(sc.roadside.plan.fences) >= 5
    assert town.stats["scenery"]["lidar"]["points"] > 200_000


def test_no_more_faults_than_when_it_was_recorded(town):
    """Fewer is fine: then lower the limit, so the fault cannot come back."""
    check = town.stats["map_check"]
    worse = [
        f"{e['kind']}: {e['count']}, at most {LIMITS.get(e['kind'], 0)} before. {e['text']} "
        f"({'; '.join(e['places'])})"
        for e in check["list"]
        if e["count"] > LIMITS.get(e["kind"], 0)
    ]
    assert not worse, "the map got worse:\n" + "\n".join(worse)
