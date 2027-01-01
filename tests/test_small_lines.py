"""The yellow centre line of a small street, seen in the laser's light and in the photo."""

from __future__ import annotations

import numpy as np

from driftmaps.geometry.lanes import PaintLine
from driftmaps.geometry.road_fit import SEEN_ROLE, RoadFit, merge_lines
from driftmaps.geometry.small_lines import ACROSS, COL_M, ROW_M, centre_line


def _street(n: int, stripes, seed: int = 3):
    """Asphalt with `stripes` (from row, to row, offset, light, yellow)."""
    rng = np.random.default_rng(seed)
    light = 0.6 + rng.normal(0, 0.03, (n, len(ACROSS)))
    rgb = np.full((n, len(ACROSS), 3), 120.0) + rng.normal(0, 3.0, (n, len(ACROSS), 3))
    for a, b, off, bright, yellow in stripes:
        on = np.abs(ACROSS - off) < 0.13
        light[a:b, on] += bright
        rgb[a:b, on, :2] += yellow
    return light, rgb


def test_a_short_centre_line_at_the_mouth_of_a_street_is_found():
    off, on = centre_line(*_street(200, [(2, 28, -0.3, 0.15, 14.0)]))
    assert abs(on.sum() * ROW_M - 13.0) < 3.0 and on[4:26].all() and not on[34:].any()
    assert np.abs(off[4:26] + 0.3).max() < 1.5 * COL_M


def test_no_line_where_only_one_of_the_two_shows_it():
    # (dead grass in a crack; a concrete seam; a white line; nothing at all)
    for stripe in ((2, 150, 0.4, 0.0, 14.0), (2, 150, 0.4, 0.15, 0.0), (0, 0, 0, 0, 0)):
        assert not centre_line(*_street(200, [stripe]))[1].any()
    # A dab of paint is no line; the scan's hole neither.
    assert not centre_line(*_street(200, [(50, 58, 0.0, 0.15, 14.0)]))[1].any()
    light, rgb = _street(200, [(2, 150, 0.0, 0.15, 14.0)])
    assert not centre_line(np.full_like(light, np.nan), rgb)[1].any()


def test_a_car_on_the_line_does_not_cut_it():
    light, rgb = _street(200, [(10, 160, 0.2, 0.15, 14.0)])
    light[70:80], rgb[70:80] = np.nan, 40.0
    on = centre_line(light, rgb)[1]
    assert on[14:156].all()


def test_the_seen_line_is_painted_though_the_photo_says_nothing_of_the_street():
    n = 50
    no, keep = np.zeros(n, bool), np.arange(n - 1) < 20
    fit = RoadFit(np.full(n, 3.8), np.zeros(n), no, no.copy(),
                  [PaintLine("yellow", np.full(n, -0.3), 0.12, keep, SEEN_ROLE)])  # fmt: skip
    rule = [PaintLine("yellow", np.zeros(n), 0.12, np.ones(n - 1, bool), "centre")]
    got = merge_lines(rule, fit)
    seen = [p for p in got if p.offset[0] < -0.2]
    assert len(seen) == 1 and (seen[0].keep == keep).all() and seen[0].role == "centre"
    assert all(not (p.keep & keep).any() for p in got if p is not seen[0])  # never two
    assert merge_lines([], fit.flipped())[0].offset[0] == 0.3


def test_light_along_a_long_street_is_read_in_pieces():
    from driftmaps.geometry.street_curbs import PIECE_M, lights_along

    asked = []

    class Scan:
        def patch(self, centre, half_m, along=None):
            asked.append(half_m)

            class Patch:
                def lights(self, xz):
                    return np.asarray(xz)[..., 0]

            return Patch()

    p = np.stack([np.arange(0.0, 4000.0, 0.5), np.zeros(8000)], axis=1)
    at = p[:, None] + np.linspace(-9, 9, 7)[None, :, None] * np.array([0.0, 1.0])
    assert np.allclose(lights_along(Scan(), p, at), at[..., 0])
    assert max(asked) < PIECE_M
