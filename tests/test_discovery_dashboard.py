"""Exercise the authenticated Live Play API and checkpoint JobQueue lifecycle."""
from contextlib import closing, contextmanager
import json
import threading

from cvplay import app_live
from cvplay.app_service import Application, Server
from cvplay.storage import Recording
from test_app_service import request
from test_app_training import call, wait


@contextmanager
def native_server(root):
    app = Application(root, enable_native=True)
    with Server(app) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()
            app.close()


def setup(monkeypatch, runner):
    monkeypatch.setattr(app_live, "supported", lambda: True)
    monkeypatch.setattr(app_live, "FOCUS_DELAY", 0)
    monkeypatch.setattr(app_live, "window_identity", lambda hwnd: (12, 34))
    monkeypatch.setattr(app_live, "run_native_hybrid", runner)


def profile(server):
    return call(server, "POST", "profiles", {"label": "Window", "game": "windows",
                "capabilities": {"keys": ["a"], "extended": [], "buttons": []}})["id"]


def start_for(ident):
    return dict(profile=ident, mode="explore", seconds=3, window=dict(hwnd="5", tid=12, pid=34),
                authorize=True, catalog=[])


def path_for(ident, checkpoint):
    return f"profiles/{ident}/discovery-checkpoints/{checkpoint}"


def complete_recording(profile, *args, **kwargs):
    recording = Recording(profile.root)
    recording.event("session_end", steps=2, terminal=False, stop="deadline")
    return dict(actions=2, session=recording.id, stop="deadline", watchdog_stop=False, http_requests=0,
                exploration=dict(actions=2, observed_states=3, unique_actions=1))


def test_checkpoint_restart_requires_fresh_authorization_and_revision(tmp_path, monkeypatch):
    calls = []

    def runner(profile, *args, **kwargs):
        calls.append(kwargs)
        return complete_recording(profile)

    setup(monkeypatch, runner)
    with native_server(tmp_path) as server:
        ident = profile(server)
        body = start_for(ident)
        job = call(server, "POST", "live/start", body | {"discovery_checkpoint": {"slices": 2},
                                                         "remember_controls": True})
        reservation = job["discovery_checkpoint"]
        assert reservation["used"] == dict(actions=32, wall_ms=3000, model_calls=0, retries=0)
        row = wait(server, job["id"])
        assert row["state"] == "complete", row
        pause = row["result"]["discovery_checkpoint"]
        assert pause["status"] == "paused" and pause["revision"] > reservation["revision"]
        assert pause["evidence"] == [row["result"]["session"]]
        assert pause["progress"]["screens_discovered"] == 3 and not pause["progress"]["screens_verified"]
        assert pause["requires_fresh_authorization"] and calls[0]["remember_controls"]
        path = path_for(ident, pause["job"])
        assert request(server, "GET", "/api/v1/" + path, auth=False)[0] == 401
    with native_server(tmp_path) as server:
        assert not server.app.jobs.list() and len(calls) == 1
        visible = call(server, "GET", f"profiles/{ident}/discovery-checkpoints")
        assert [row["job"] for row in visible["checkpoints"]] == [pause["job"]]
        assert visible["checkpoints"][0]["recordings"] == 1
        snapshot = call(server, "GET", path)
        assert not server.app.jobs.list() and snapshot["evidence"] == pause["evidence"]
        resume = body | {"discovery_checkpoint": {"job": pause["job"], "revision": pause["revision"]}}
        assert request(server, "POST", "/api/v1/live/start", resume | {"authorize": False})[0] == 400
        assert request(server, "POST", "/api/v1/live/start", resume | {"seconds": 2})[0] == 400
        assert request(server, "POST", "/api/v1/live/start", resume | {
            "window": {"hwnd": "6", "tid": 12, "pid": 34}})[0] == 400
        assert request(server, "POST", "/api/v1/live/start", resume | {"capture_region": [.1, .1, .9, .9]})[0] == 400
        stale = resume | {"discovery_checkpoint": {"job": pause["job"], "revision": pause["revision"] - 1}}
        assert request(server, "POST", "/api/v1/live/start", stale)[0] == 409
        other = profile(server)
        assert request(server, "GET", "/api/v1/" + path_for(other, pause["job"]))[0] == 404
        assert not server.app.jobs.list() and len(calls) == 1
        task = call(server, "POST", "live/start", resume)
        result = wait(server, task["id"])
        assert result["state"] == "complete", result
        final = call(server, "GET", path)
        assert final["status"] == "completed" and len(final["evidence"]) == 2
        assert final["progress"]["screens_discovered"] == 3 and final["used"]["actions"] == 64
        assert "remember_controls" not in calls[1] and calls[1]["expected_identity"] == (12, 34)
        assert calls[1]["model"] is None and not calls[1]["authorize_model"]
        terminal = resume | {"discovery_checkpoint": {"job": pause["job"], "revision": final["revision"]}}
        assert request(server, "POST", "/api/v1/live/start", terminal)[0] == 400


def test_stopping_spends_reservation_without_retaining_evidence(tmp_path, monkeypatch):
    entered = threading.Event()

    def runner(profile, *args, **kwargs):
        entered.set()
        assert kwargs["stop_event"].wait(5)
        return complete_recording(profile) | {"stop": "cancelled"}

    setup(monkeypatch, runner)
    with native_server(tmp_path) as server:
        ident = profile(server)
        start = start_for(ident) | {"discovery_checkpoint": {"slices": 2}}
        task = call(server, "POST", "live/start", start)
        assert entered.wait(5)
        call(server, "POST", "jobs/" + task["id"] + "/cancel", {})
        result = wait(server, task["id"])
        assert result["state"] == "cancelled", result
        pause = call(server, "GET", path_for(ident, task["discovery_checkpoint"]["job"]))
        assert pause["status"] == "paused" and pause["used"]["actions"] == 32
        assert not pause["evidence"] and not any(pause["progress"].values())


def test_error_and_corrupt_snapshot_fail_closed_and_opt_out_is_default(tmp_path, monkeypatch):
    calls = []

    def runner(profile, *args, **kwargs):
        calls.append(kwargs)
        raise OSError("private path which should not be exposed")

    setup(monkeypatch, runner)
    with native_server(tmp_path) as server:
        ident = profile(server)
        start = start_for(ident)
        task = call(server, "POST", "live/start", start)
        assert "discovery_checkpoint" not in task
        assert wait(server, task["id"])["state"] == "failed"
        assert request(server, "POST", "/api/v1/live/start", start | {"discovery_checkpoint": {"slices": True}})[0] == 400
        task = call(server, "POST", "live/start", start | {"discovery_checkpoint": {"slices": 3}})
        row = wait(server, task["id"])
        assert row["state"] == "failed" and "private path" not in json.dumps(row)
        path = path_for(ident, task["discovery_checkpoint"]["job"])
        pause = call(server, "GET", path)
        assert pause["status"] == "paused" and not pause["evidence"]
        _, stored = server.app.profiles.open(ident)
        with closing(stored.connect()) as db, db:
            db.execute("UPDATE discovery_checkpoints_v1 SET payload='null' WHERE job=?", (pause["job"],))
        assert request(server, "GET", "/api/v1/" + path)[0] == 400
        assert call(server, "GET", f"profiles/{ident}/discovery-checkpoints") == dict(checkpoints=[], invalid=1)
        assert request(server, "POST", "/api/v1/live/start", start | {
            "discovery_checkpoint": {"job": pause["job"], "revision": pause["revision"]}})[0] == 400
        assert len(calls) == 2


def test_watchdog_stop_does_not_save_a_finished_recording(tmp_path, monkeypatch):
    def runner(profile, *args, **kwargs):
        return complete_recording(profile) | {"watchdog_stop": True}

    setup(monkeypatch, runner)
    with native_server(tmp_path) as server:
        ident = profile(server)
        body = start_for(ident) | {"discovery_checkpoint": {"slices": 1}}
        assert request(server, "POST", "/api/v1/live/start", body | {"mode": "preview"})[0] == 400
        task = call(server, "POST", "live/start", body)
        result = wait(server, task["id"])
        assert result["state"] == "cancelled", result
        snapshot = call(server, "GET", path_for(ident, task["discovery_checkpoint"]["job"]))
        assert snapshot["status"] == "cancelled" and not snapshot["evidence"]
        assert snapshot["used"]["actions"] == snapshot["limits"]["actions"] == 32


def test_full_idle_history_rejects_create_and_resume_without_spending(tmp_path, monkeypatch):
    from cvplay import app_service

    calls = []

    def runner(profile, *args, **kwargs):
        calls.append(kwargs)
        return complete_recording(profile)

    # Fill the real queue with one completed run; no workers remain active.
    monkeypatch.setattr(app_service, "MAX_JOBS", 1)
    setup(monkeypatch, runner)
    with native_server(tmp_path) as server:
        ident = profile(server)
        body = start_for(ident)
        root = f"profiles/{ident}/discovery-checkpoints"
        task = call(server, "POST", "live/start", body | {"discovery_checkpoint": {"slices": 2}})
        assert wait(server, task["id"])["state"] == "complete"
        job = task["discovery_checkpoint"]["job"]
        snapshot = call(server, "GET", path_for(ident, job))
        before = call(server, "GET", root)
        assert before["checkpoints"][0]["job"] == job
        assert snapshot["status"] == "paused" and snapshot["used"]["actions"] == 32
        assert server.app.jobs.active is None and len(calls) == 1

        # A new checkpoint is not created and an old checkpoint is not charged.
        for request_body in (
            body | {"discovery_checkpoint": {"slices": 2}},
            body | {"discovery_checkpoint": {"job": job, "revision": snapshot["revision"]}},
        ):
            assert request(server, "POST", "/api/v1/live/start", request_body)[0] == 409
        assert call(server, "GET", root) == before
        assert call(server, "GET", path_for(ident, job)) == snapshot
        assert len(calls) == 1 and len(server.app.jobs.list()) == 1


def test_cancel_is_rejected_while_completion_is_persisting(tmp_path, monkeypatch):
    from cvplay import app_discovery

    entered, release = threading.Event(), threading.Event()
    real_save = app_discovery.ExplorationCheckpoint._save

    def hold_save(self, status, progress=None, evidence=()):
        entered.set()
        assert release.wait(5)
        return real_save(self, status, progress, evidence)

    setup(monkeypatch, complete_recording)
    monkeypatch.setattr(app_discovery.ExplorationCheckpoint, "_save", hold_save)
    with native_server(tmp_path) as server:
        ident = profile(server)
        body = start_for(ident) | {"discovery_checkpoint": {"slices": 2}}
        task = call(server, "POST", "live/start", body)
        try:
            assert entered.wait(5)
            # Inspection and cancel must still respond while persistence is
            # blocked, and no new cancellation can conflict with the commit.
            row = call(server, "GET", "jobs/" + task["id"])
            assert row["state"] == "running"
            assert request(server, "POST", "/api/v1/jobs/" + task["id"] + "/cancel", {})[0] == 409
            assert row["progress"]["stage"] == "finishing" and row["cancellable"] is False
        finally:
            release.set()
        row = wait(server, task["id"])
        checkpoint = call(server, "GET", path_for(ident, task["discovery_checkpoint"]["job"]))
        assert row["state"] == "complete" and not row["cancel_requested"]
        assert checkpoint["evidence"] == [row["result"]["session"]] and checkpoint["status"] == "paused"


def test_terminal_write_failure_does_not_commit_evidence_separately(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def hold_runner(profile, *args, **kwargs):
        entered.set()
        assert release.wait(5)
        return complete_recording(profile, *args, **kwargs)

    setup(monkeypatch, hold_runner)
    with native_server(tmp_path) as server:
        ident = profile(server)
        body = start_for(ident) | {"discovery_checkpoint": {"slices": 1}}
        task = call(server, "POST", "live/start", body)
        reserve = task["discovery_checkpoint"]
        try:
            assert entered.wait(5)
            _, stored = server.app.profiles.open(ident)
            with closing(stored.connect()) as db, db:
                db.execute("""
                    CREATE TRIGGER reject_terminal_checkpoint
                    BEFORE UPDATE ON discovery_checkpoints_v1
                    WHEN instr(NEW.payload, '"status":"completed"') > 0
                    BEGIN SELECT RAISE(ABORT,'simulated final checkpoint write failure'); END
                """)
        finally:
            release.set()
        row = wait(server, task["id"])
        assert row["state"] == "failed"
        snapshot = call(server, "GET", path_for(ident, reserve["job"]))
        assert snapshot["status"] == "open" and snapshot["revision"] == reserve["revision"]
        assert not snapshot["evidence"] and not any(snapshot["progress"].values())
        assert snapshot["used"]["actions"] == snapshot["limits"]["actions"] == 32
