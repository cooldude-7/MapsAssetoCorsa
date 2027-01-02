"""The time left of a build (app.eta): learned from earlier builds on this computer, plain
words, nothing promised that isn't known. Made-up steps and times, a hand-moved clock."""

from __future__ import annotations

import json

from driftmaps.app import eta
from driftmaps.app.jobs import Job
from driftmaps.app.settings import app_version


class Clock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


def record(scale=1.0, size=5.0, kind="route", detail="normal"):
    marks = [[0.0, 0.0, "Get ready"], [0.1, 60.0, "Download"], [0.4, 120.0, "Shape"],
             [0.8, 420.0, "Write"]]  # fmt: skip
    return {
        "version": app_version(), "kind": kind,
        "size": size,
        "detail": detail,
        "marks": [[p, t * scale, label] for p, t, label in marks],
        "total": 600.0 * scale,
    }


def test_say_left_is_plain_and_never_falsely_exact():
    assert eta.say_left(20) == "less than a minute left"
    assert eta.say_left(70) == "about a minute left"
    assert eta.say_left(12 * 60 + 10) == "about 12 minutes left"
    assert eta.say_left(33 * 60) == "about 35 minutes left"
    assert eta.say_left(83 * 60) == "about 1 hour 20 minutes left"
    assert eta.say_left(120 * 60) == "about 2 hours left"


def test_first_free_roam_map_says_it_is_working_out_the_time_then_a_rough_figure():
    clock = Clock()
    e = eta.Eta([], kind="area", clock=clock)
    e.mark("Get ready", 0.0)
    clock.t += 30
    snap = e.snapshot()
    assert snap["text"] == "Working out the time…" and snap["left_s"] is None
    assert "first map on this computer" in snap["note"]
    assert snap["elapsed_s"] == 30
    e.mark("Shape", 0.5)
    clock.t += 270  # 300 s for half the bar
    snap = e.snapshot()
    assert snap["text"] == "very roughly 5 minutes left"


def test_first_road_map_starts_from_the_built_in_guess_and_says_so():
    clock = Clock()
    e = eta.Eta([], size=7.2, clock=clock)
    e.mark("Getting elevation and shaping the road", 0.02)
    snap = e.snapshot()
    assert snap["text"] == "roughly 14 minutes left" and "first guess" in snap["note"]
    # This computer is twice as fast: after two real steps the guess follows it.
    clock.t += 1.5
    e.mark("Reading the aerial photo", 0.2)
    clock.t += 17
    e.mark("Reading the lidar point clouds", 0.27)
    clock.t += 17.5
    e.mark("Building side roads, junctions and roundabouts", 0.3)
    assert e.snapshot()["text"] == "roughly 7 minutes left"
    short = eta.Eta([], size=1.8, clock=clock)  # a quarter of the road
    short.mark("Getting elevation and shaping the road", 0.02)
    assert short.snapshot()["text"] == "roughly 4 minutes left"


def test_time_left_follows_the_recorded_steps():
    clock = Clock()
    e = eta.Eta([record()], size=5.0, clock=clock)
    e.mark("Get ready", 0.0)
    assert e.snapshot()["text"] == "about 10 minutes left"
    clock.t += 60
    e.mark("Download", 0.1)
    clock.t += 60
    e.mark("Shape", 0.4)
    clock.t += 100  # 200 s of Shape and 180 s of Write to go
    snap = e.snapshot()
    assert 370 <= snap["left_s"] <= 390 and snap["text"] == "about 6 minutes left"
    assert snap["slow"] is False


def test_a_slower_build_and_a_longer_road_stretch_what_is_left():
    clock = Clock()
    e = eta.Eta([record()], size=5.0, clock=clock)
    e.mark("Get ready", 0.0)
    clock.t += 120  # twice as slow as the record
    e.mark("Download", 0.1)
    clock.t += 120
    e.mark("Shape", 0.4)
    assert e.snapshot()["text"] == "about 16 minutes left"  # (300 + 180) x 2
    long = eta.Eta([record()], size=10.0, clock=clock)
    long.mark("Get ready", 0.0)
    assert long.snapshot()["text"] == "about 20 minutes left"


def test_a_short_map_after_long_ones_is_not_given_a_quarter_of_their_time():
    clock = Clock()
    e = eta.Eta([record(scale=10.0, size=11.3)], size=1.0, clock=clock)  # that took 100 minutes
    e.mark("Get ready", 0.0)
    assert 9 * 60 < e.snapshot()["left_s"] < 15 * 60


def test_times_of_an_older_version_are_called_a_guess():
    clock, old = Clock(), record() | {"version": "0.9.0"}
    e = eta.Eta([old], size=5.0, clock=clock)
    e.mark("Get ready", 0.0)
    snap = e.snapshot()
    assert snap["text"] == "roughly 10 minutes left" and "older version" in snap["note"]
    # One map of this version, and that counts most.
    e = eta.Eta([old, record(scale=2.0), old], size=5.0, clock=clock)
    e.mark("Get ready", 0.0)
    assert e.snapshot()["left_s"] > 14 * 60 and "about" in e.snapshot()["text"]


def test_one_slow_download_does_not_stretch_the_rest():
    clock = Clock()
    e = eta.Eta([record()], size=5.0, clock=clock)
    e.mark("Get ready", 0.0)
    clock.t += 60
    e.mark("Download (3 photos downloaded)", 0.1)
    clock.t += 300
    e.mark("Download (303 photos downloaded)", 0.1)
    snap = e.snapshot()
    assert snap["slow"] is True and snap["left_s"] is not None
    assert snap["text"] == "Downloading, about 60 a minute. Then about 8 minutes more"
    clock.t += 300  # 600 s where the record took 60
    e.mark("Shape", 0.4)
    assert e.snapshot()["text"] == "about 8 minutes left"  # median of (1, 1, 10) = 1


def test_a_counted_step_uses_its_own_measured_rate():
    clock = Clock()
    e = eta.Eta([record()], size=5.0, clock=clock)
    e.mark("Shape (photo 1 of 41)", 0.4)
    clock.t += 20
    e.mark("Shape (photo 11 of 41)", 0.45)  # 2 s a photo, 30 to go, then Write (180 s)
    assert 235 <= e.snapshot()["left_s"] <= 245


def test_a_stuck_step_says_so_instead_of_counting_down():
    clock = Clock()
    e = eta.Eta([record()], size=5.0, clock=clock)
    e.mark("Write", 0.8)
    clock.t += 900
    snap = e.snapshot()
    assert snap["slow"] and snap["text"].startswith("This step is taking longer than usual")
    assert "press Cancel and then Continue this map" in snap["note"]  # what to do about it


def test_history_file_round_trip_and_damage(tmp_path):
    path = tmp_path / "data" / eta.HISTORY_FILE
    assert eta.load_history(path) == []
    clock = Clock()
    e = eta.Eta([], size=3.0, clock=clock)
    e.mark("Get ready", 0.0)
    clock.t += 50
    e.mark("Shape (photo 1 of 2)", 0.5)
    e.mark("Shape (photo 2 of 2)", 0.6)
    clock.t += 50
    eta.save_record(path, e.record())
    (rec,) = eta.load_history(path)
    assert rec["total"] == 100.0 and [m[2] for m in rec["marks"]] == ["Get ready", "Shape"]
    assert eta.typical_total_s([rec], "route", 6.0) == 196.0
    assert eta.typical_total_s([rec], "area") == 0.0
    for _ in range(30):
        eta.save_record(path, e.record())
    assert len(json.loads(path.read_text())["builds"]) == eta.MAX_RECORDS
    path.write_text("{not json")
    assert eta.load_history(path) == []
    eta.save_record(path, e.record())  # a damaged file is replaced
    assert len(eta.load_history(path)) == 1


def test_other_kinds_of_build_are_not_compared():
    e = eta.Eta([record(kind="route")], kind="area", clock=Clock())
    e.mark("Get ready", 0.0)
    assert e.snapshot()["left_s"] is None  # a road's times say nothing about a free roam square
    e = eta.Eta([record(kind="area")], kind="route", clock=Clock())
    e.mark("Get ready", 0.0)
    assert e.snapshot()["text"].startswith("roughly")  # the built-in guess, not the square's


def test_job_snapshot_carries_the_time_left_only_while_running():
    job = Job(id="1", request=None)
    assert job.snapshot()["eta"] is None
    job.eta = eta.Eta([record()], size=5.0, clock=Clock())
    job.state = "running"
    job.update("Get ready", 0.0)
    assert job.snapshot()["eta"]["text"] == "about 10 minutes left"
    job.state = "done"
    assert job.snapshot()["eta"] is None
