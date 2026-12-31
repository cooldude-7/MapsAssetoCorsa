"""Crosswalks on turn lanes the map does not have: past a corner island, up to the curb."""

from types import SimpleNamespace

import numpy as np
import shapely

from driftmaps.geometry import lane_walks

ISLAND = shapely.Polygon([(10, 10), (20, 11), (11, 20)])
# The road's surface goes 5 m past the island's long side.
ROAD = shapely.Polygon([(-40, -40), (40, -40), (40, -2), (-2, 40), (-40, 40)])
STRIPES = [(200, 60, 60), (220, 130, 60), (220, 200, 70), (70, 160, 80), (60, 90, 190),
           (120, 60, 160)]  # fmt: skip


def photo(walk_at):
    """Asphalt with a rainbow crosswalk square to the lane, `walk_at` metres along it."""
    along, out = np.array([-1.0, 1.0]) / np.sqrt(2), np.array([1.0, 1.0]) / np.sqrt(2)

    def sample(q):
        px = np.tile([105.0, 104, 102, 95], (len(q), 1))
        a, b = (q - [15.5, 15.5]) @ along - walk_at, (q - [15.5, 15.5]) @ out
        on = (np.abs(a) < 1.5) & (b > 0.0) & (b < 6.0)
        k = np.clip(((a + 1.5) / 0.5).astype(int), 0, 5)
        px[on, :3] = np.array(STRIPES, float)[k[on]]
        return px

    return sample


def signal(walks=()):
    return SimpleNamespace(kind="signal", centre=np.zeros(2), lane_walks=list(walks))


def test_the_lane_past_a_corner_island():
    line, half = lane_walks.lane_past(ISLAND, ROAD, np.zeros(2))
    curb = shapely.LineString([(40, -2), (-2, 40)])
    gap = shapely.LineString([(20, 11), (11, 20)]).distance(curb)
    assert abs(2 * half - gap) < 0.4
    assert (line.sum(axis=1) > 31).all()  # on the side away from the intersection


def test_a_rainbow_crosswalk_there():
    x = signal()
    found = lane_walks.find_beside([x], [ISLAND], ROAD, photo(1.0))
    assert [a.crosswalk for _, a in found] == ["rainbow"]
    at = found[0][1].origin
    assert abs((at - [15.5, 15.5]) @ np.array([-1, 1]) / np.sqrt(2) - 1.0) < 0.5
    # Not a second time where the map's own lane had it, and none that the photo does not show.
    assert not lane_walks.find_beside([signal([found[0][1]])], [ISLAND], ROAD, photo(1.0))
    assert not lane_walks.find_beside([x], [ISLAND], ROAD, photo(99.0))


def test_a_median_has_no_lane_past_it():
    median = shapely.box(-1, 10, 1, 40)
    assert not lane_walks.find_beside([signal()], [median], ROAD, photo(1.0))


def test_a_mapped_crosswalk_that_the_photo_does_not_have():
    def asphalt(q):
        return np.tile([105.0, 104, 102, 95], (len(q), 1)) + np.random.default_rng(2).normal(
            0, 2.0, (len(q), 4))  # fmt: skip

    def painted(q):
        px = asphalt(q)
        px[np.abs(np.abs(q[:, 1] - 2.0) - 1.4) < 0.12, :3] = 215.0
        return px

    way = np.array([0.0, 1.0])
    assert lane_walks.none_there(np.zeros(2), way, 4.0, asphalt)
    assert not lane_walks.none_there(np.zeros(2), way, 4.0, painted)
    assert not lane_walks.none_there(np.zeros(2), way, 4.0, lambda q: np.full((len(q), 4), np.nan))
