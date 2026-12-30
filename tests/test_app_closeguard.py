"""Closing the app's window during a build (app.closeguard): a windowless copy takes over,
asks, continues the cut-off map and says how it went. The Windows parts (the console hook and
the message boxes) are stood in for; made-up names."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from driftmaps.app import closeguard
from driftmaps.app.jobs import BuildRequest, BuildRunner, JobQueue
from driftmaps.app.server import ApiError
from driftmaps.app.unfinished import Unfinished


def test_the_copy_runs_the_same_app_on_the_same_data_folder():
    cmd = closeguard.child_command("D:/maps", 8765, frozen=True, executable="C:/acmg/App.exe")
    assert cmd == ["C:/acmg/App.exe", "--no-browser", "--data-dir", "D:/maps", "--port", "8765"]
    cmd = closeguard.child_command("/d", frozen=False, executable="/py")
    assert cmd == ["/py", "-m", "driftmaps.app", "--no-browser", "--data-dir", "/d"]


def test_the_mark_of_the_copy_is_read_once():
    env = {closeguard.ENV_BACKGROUND: "1"}
    assert closeguard.is_background(env) is True
    assert env == {} and closeguard.is_background(env) is False  # nothing inherits it


def test_closing_the_window_hands_over_only_during_a_build(tmp_path):
    gate = threading.Event()
    q = JobQueue(lambda job: gate.wait(10) and {})
    app = SimpleNamespace(jobs=q, settings=SimpleNamespace(data_dir=tmp_path), port=8770)
    spawned = []
    try:
        assert closeguard.on_close(app, spawn=spawned.append) is False and spawned == []
        q.submit(BuildRequest(route_id="r", route=None, name="Cedar Run", track_id="dm_cedar_run"))
        assert closeguard.on_close(app, spawn=lambda *a: spawned.append(a) or True) is True
        assert spawned == [(tmp_path, 8770)]  # the same data folder and the same port
    finally:
        gate.set()
        q.close(5)


def test_waiting_for_the_closed_app_to_go():
    answers = iter([True, True, False])
    assert closeguard.wait_for_old(lambda: next(answers), sleep=lambda s: None) is True
    assert closeguard.wait_for_old(lambda: True, timeout_s=0.0, sleep=lambda s: None) is False


def test_the_question_names_the_map_and_says_what_starts_again():
    note = {"track_id": "dm_cedar_run", "name": "Cedar Run", "progress": 0.63, "body": {}}
    text = closeguard.question([note], "about 12 minutes")
    assert '"Cedar Run": 63% done' in text and "Keep making it in the background?" in text
    assert "building steps start again (a map like this took about 12 minutes here)" in text
    assert "everything it downloaded is kept" in text and "offers to continue" in text
    assert "(and 1 more)" in closeguard.question([note, note])


class FakeApp:
    """The parts of `server.App` the windowless copy uses, with a builder that can fail."""

    def __init__(self, tmp_path, fail=False):
        self.settings = SimpleNamespace(data_dir=tmp_path)
        self.unfinished = Unfinished(tmp_path / "unfinished")
        self.built: list[str] = []
        self.last_call = 0.0

        def runner(job):
            if fail:
                raise RuntimeError("no disk")
            self.built.append(job.request.track_id)
            self.unfinished.done(job.request.track_id)
            return {"installed_to": "C:/ac/tracks/x"}

        self.jobs = JobQueue(runner)

    def continue_build(self, track_id):
        note = self.unfinished.get(track_id)
        if note is None:
            raise ApiError(404, "gone")
        job = self.jobs.submit(
            BuildRequest(route_id="r", route=None, name=note["name"], track_id=track_id)
        )
        return {"job_id": job.id}


def cut_off(app, track_id="dm_cedar_run", name="Cedar Run"):
    app.unfinished.begin(track_id, name, {"route_id": "r", "name": name})
    app.unfinished.progress(track_id, 0.63, "Planting trees")


def test_yes_keeps_building_and_says_when_the_map_is_ready(tmp_path):
    app = FakeApp(tmp_path)
    cut_off(app)
    asked, told, stopped = [], [], []
    try:
        closeguard.background(
            app, lambda: stopped.append(1), ask=lambda t: asked.append(t) or True,
            tell=told.append, sleep=lambda s: time.sleep(0.01),
        )  # fmt: skip
    finally:
        app.jobs.close(5)
    assert len(asked) == 1 and '"Cedar Run": 63% done' in asked[0]
    assert app.built == ["dm_cedar_run"] and stopped == [1]
    assert told == ['"Cedar Run" is ready. It is installed: look for it in Content Manager.']


def test_continued_from_the_page_while_the_question_was_open_is_the_same_build(tmp_path):
    app = FakeApp(tmp_path)
    cut_off(app)
    gate = threading.Event()
    app.jobs.runner = lambda job: gate.wait(10) and app.unfinished.done("dm_cedar_run") or {}
    real = app.continue_build
    told, stopped = [], []

    def ask(text):  # the user clicks Continue on the page first, then Yes here
        real("dm_cedar_run")
        app.continue_build = lambda track_id: (_ for _ in ()).throw(ApiError(409, "already"))
        threading.Timer(0.2, gate.set).start()
        return True

    try:
        closeguard.background(
            app, lambda: stopped.append(1), ask=ask, tell=told.append,
            sleep=lambda s: time.sleep(0.01),
        )  # fmt: skip
    finally:
        gate.set()
        app.jobs.close(5)
    assert stopped == [1] and told == ['"Cedar Run" is ready. It is in My tracks.']


def test_no_stops_and_the_map_is_offered_again_next_time(tmp_path):
    app = FakeApp(tmp_path)
    cut_off(app)
    told, stopped = [], []
    try:
        closeguard.background(app, lambda: stopped.append(1), ask=lambda t: False, tell=told.append)
    finally:
        app.jobs.close(5)
    assert app.built == [] and told == [] and stopped == [1]
    assert app.unfinished.get("dm_cedar_run")["state"] == "stopped"


def test_a_failure_in_the_background_is_told_and_nothing_left_means_no_question(tmp_path):
    app = FakeApp(tmp_path, fail=True)
    cut_off(app)
    told, stopped, asked = [], [], []
    try:
        closeguard.background(
            app, lambda: stopped.append(1), ask=lambda t: True, tell=told.append,
            sleep=lambda s: time.sleep(0.01),
        )  # fmt: skip
        assert stopped == [1] and "failed" in told[0] and "Open the app to continue" in told[0]
        app.unfinished.done("dm_cedar_run")
        closeguard.background(app, lambda: stopped.append(2), ask=asked.append, tell=told.append)
        assert stopped == [1, 2] and asked == []  # nothing was cut off: it just closes
    finally:
        app.jobs.close(5)


def test_while_the_page_is_open_it_serves_on_and_shows_the_result_there(tmp_path):
    app = FakeApp(tmp_path)
    cut_off(app)
    app.last_call = time.monotonic()  # the page was opened again and is polling
    told, stopped = [], []
    try:
        closeguard.background(
            app, lambda: stopped.append(1), ask=lambda t: True, tell=told.append,
            idle_s=0.2, sleep=lambda s: time.sleep(0.01),
        )  # fmt: skip
    finally:
        app.jobs.close(5)
    assert told == [] and stopped == [1] and app.built == ["dm_cedar_run"]


def test_runner_keeps_its_note_when_cut_off_and_clears_it_when_built(tmp_path):
    notes = Unfinished(tmp_path / "unfinished")
    settings = SimpleNamespace(
        data_dir=tmp_path, output_dir=tmp_path / "out", cache_dir=tmp_path / "c",
        tracks_dir=lambda: None, mapillary_token=lambda: None, use_mapillary=False,
    )  # fmt: skip
    seen = []

    def build(route, out_dir, options):
        options.progress("Planting trees", 0.7)
        seen.append(notes.get("dm_birch_line"))
        track = out_dir / options.track_id
        track.mkdir(parents=True)
        return SimpleNamespace(track_dir=track, track_id=options.track_id, stats={})

    q = JobQueue(BuildRunner(settings, build, notes))
    try:
        body = {"route_id": "r", "name": "Birch Line", "install": False, "mapillary_token": "x"}
        req = BuildRequest(route_id="r", route=None, name="Birch Line", track_id="dm_birch_line")
        req.install, req.body = False, body
        job = q.submit(req)
        end = time.monotonic() + 10
        while job.snapshot()["state"] not in ("done", "error"):
            assert time.monotonic() < end
            time.sleep(0.01)
    finally:
        q.close(5)
    assert job.snapshot()["state"] == "done", job.snapshot()
    (mid,) = seen
    assert mid["state"] == "running" and mid["step"] == "Planting trees" and mid["progress"] > 0.5
    assert "mapillary_token" not in mid["body"]  # only what the builder was asked for
    assert notes.get("dm_birch_line") is None and notes.all() == []
