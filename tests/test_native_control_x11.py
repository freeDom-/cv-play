"""Native movement, ledger and application restart regressions on Xvfb."""
from contextlib import contextmanager
from io import BytesIO
import json
import os
from queue import Empty, Queue
import re
import selectors
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from cvplay import app_discovery
from cvplay.discovery_evidence import import_recording
from cvplay.discovery_states import index_session
from cvplay.storage import Profile
from native_x11_game_fixture import fixture
from test_app_native_x11 import native_server,create_profile
from test_app_service import request
from test_app_training import call,wait

pytestmark=pytest.mark.skipif(sys.platform!="linux" or os.environ.get("CVPLAY_X11_TEST")!="1",
                              reason="requires explicitly selected disposable Xvfb display")


@pytest.fixture(autouse=True)
def isolated_countdown(monkeypatch):
    from cvplay import app_live
    monkeypatch.setattr(app_live,"FOCUS_DELAY",0)


def inspect(server,ident,region=None):
    return call(server,"POST","profiles/"+ident+"/native-controls",{"capture_region":region})


def exploration(server,game,ident,*,remember=True,seconds=3):
    row=next(row for row in call(server,"GET","live/targets/linux-x11") if row["xid"]==str(game.window))
    target={key:row[key] for key in ("xid","pid","process_start_ticks")}
    body=dict(profile=ident,mode="explore",seconds=seconds,window=target,
              authorize=True,catalog=[],exploration_options={"stagnation_limit":4,"settle_ms":150})
    if remember:
        body["remember_controls"]=True
    return call(server,"POST","live/start",body)


def test_capture_only_preview_sees_transient_motion(tmp_path, monkeypatch):
    """Same X11 window; endpoints miss a visible out-and-back excursion."""
    from PIL import Image
    from cvplay import app_live
    from cvplay.perception import LocalPerception
    from cvplay.temporal import ObservationHistory, changes

    samples = Queue(maxsize=1)
    barrier = threading.Lock()
    pending = None

    def expect(marker_x):
        nonlocal pending
        with barrier:
            assert pending is None
            # For a repaint, this is set only after the fixture's XSync.
            pending = marker_x, time.monotonic()

    def wait_sample(label):
        try:
            return samples.get(timeout=5)
        except Empty:
            pytest.fail(f"No authorized preview capture at {label} position")

    class SampledPreview(app_live.Preview):
        def __call__(self, obs, actions):
            nonlocal pending
            assert actions == 0
            with barrier:
                request = pending
            if request is not None and obs.captured_at >= request[1]:
                with Image.open(BytesIO(obs.png)) as frame:
                    assert frame.mode == "RGB" and frame.size == (320, 240)
                    other_x = 172 if request[0] == 92 else 92
                    marker = frame.getpixel((request[0], 112))
                    other = frame.getpixel((other_x, 112))
                if marker == (171, 205, 239) and other == (32, 48, 64):
                    with barrier:
                        if pending is request:
                            pending = None
                            samples.put_nowait(obs)
            # Exercise the real preview and its normal JPEG throttling too;
            # only our disposable test observer sees the original captures.
            super().__call__(obs, actions)

    monkeypatch.setattr(app_live, "Preview", SampledPreview)
    with fixture("movement") as game, native_server(tmp_path) as server:
        profile = create_profile(server)
        selected = next(row for row in call(server, "GET", "live/targets/linux-x11")
                        if row["xid"] == str(game.window))
        target = {key: selected[key] for key in ("xid", "pid", "process_start_ticks")}
        body = dict(profile=profile["id"], mode="preview", seconds=3,
                    window=target, authorize=True, catalog=[])
        root = tmp_path / "profiles" / profile["id"]
        assert request(server, "POST", "/api/v1/live/start", body | {"authorize": False})[0] == 400
        wrong = target | {"process_start_ticks": str(int(target["process_start_ticks"]) + 1)}
        assert request(server, "POST", "/api/v1/live/start", body | {"window": wrong})[0] == 400
        assert not list((root / "sessions").glob("*"))
        assert samples.empty() and game.snapshot()["received"] == []

        expect(92)
        ident = call(server, "POST", "live/start", body)["id"]
        frames = [wait_sample("initial")]
        game.command("motion-away")
        expect(172)
        frames.append(wait_sample("away"))
        game.command("motion-return")
        expect(92)
        frames.append(wait_sample("returned"))
        row = wait(server, ident)
        assert row["state"] == "complete", row
        report = row["result"]
        assert report["actions"] == report["http_requests"] == 0
        assert not report["native_delivery_verified"] and not report["promotion"]
        assert row["progress"]["preview_jpeg"]
        assert game.snapshot() == dict(stage=0, position=80, received=[])
        assert game.input_event_count() == 0  # presses AND releases

        start = frames[0].captured_at
        offsets = [obs.captured_at - start for obs in frames]
        assert offsets[0] == 0 and offsets[0] < offsets[1] < offsets[2]
        assert frames[0].geometry == frames[1].geometry == frames[2].geometry == tuple(report["capture"]["geometry"])
        assert frames[0].digest == frames[2].digest != frames[1].digest
        detector = LocalPerception()
        history = ObservationHistory(limit=3)
        motion = [history.append(offset, detector.perceive(obs))
                  for offset, obs in zip(offsets, frames)]
        assert motion[0] is None
        assert [d["moved"][0]["delta"] for d in motion[1:]] == [[.25, 0.], [-.25, 0.]]
        assert all(d["frame_changed"] and len(d["moved"]) == 1 for d in motion[1:])
        endpoints = changes(history.samples[0].scene, history.samples[-1].scene)
        assert not endpoints["frame_changed"] and endpoints["moved"] == []

        # Existing preview retention is unchanged: no extra PNGs, temporal
        # records, dispatch records, or evidence writes from the test observer.
        trace = root / "sessions" / report["session"]
        assert {file.name for file in trace.iterdir()} == {frames[0].digest + ".png", "events.jsonl"}
        events = [json.loads(line) for line in (trace / "events.jsonl").read_text().splitlines()]
        initial, = [event for event in events if event["event"] == "initial_observation"]
        assert initial["frame"] == frames[0].digest + ".png"
        assert not any(event["event"] in {"temporal_sample", "action_request", "native_dispatch",
                                          "action_result"} for event in events)
        assert events[-1]["event"] == "session_end" and events[-1]["steps"] == 0


def test_native_control_memory_restart_and_scope(tmp_path):
    exercise_control_memory(tmp_path)


def exercise_control_memory(tmp_path,*,managed=False):
    with fixture("movement",managed=managed) as game:
        assert (game.frame is not None)==managed
        with native_server(tmp_path) as server:
            ident=create_profile(server,keys=("a","w"))["id"]
            empty=inspect(server,ident)
            assert empty["matching_sessions"]==empty["profile_sessions"]==0
            assert empty["eligible_keys"]==[]
            row=wait(server,exploration(server,game,ident)["id"])
            assert row["state"]=="complete",json.dumps(row,indent=2)
            result=row["result"]
            if managed:
                assert result["capture"]["frame_xid"]==str(game.frame),row
            assert result["control_observations"]["persistence"]=="committed"
            assert result["control_observations"]["matching_prior_sessions"]==0
            assert result["reward"] is None and not result["promotion"]
            first=inspect(server,ident)
            assert first["matching_sessions"]==first["profile_sessions"]==1
            assert first["observations"]["w"][1]>=2
            assert first["observations"]["a"][1]==0
            assert first["eligible_keys"]==["w"]
            assert len(game.snapshot()["received"])==result["actions"]
            scope=inspect(server,ident,[.1,.1,.9,.9])
            assert scope["matching_sessions"]==0 and scope["profile_sessions"]==1
            assert scope["observations"]=={}
            # The terminal log records eligibility; actual commit is verified
            # from the ledger, not inferred from a job result.
            profile_root=tmp_path/"profiles"/ident
            rows=[json.loads(line) for line in (profile_root/"sessions"/result["session"]/"events.jsonl").read_text().splitlines()]
            assert rows[-1]["event"]=="session_end"
            assert rows[-1]["control_observations"]["commit_eligible"]
            imported=import_recording(profile_root,result["session"],"native-movement")
            assert imported["scope"]["environment"]=="linux-x11"
            assert imported["actions"]==result["actions"]
            assert imported["control_ledger_link"] and not imported["promotion"]
            assert import_recording(profile_root,result["session"],"native-movement")["status"]=="already_imported"
        game.command("reset")
        # New Application/JobQueue instance, same profile and real native target.
        with native_server(tmp_path) as server:
            assert inspect(server,ident)==first
            row=wait(server,exploration(server,game,ident)["id"])
            assert row["state"]=="complete",json.dumps(row,indent=2)
            result=row["result"]
            assert result["control_observations"]["prior"]==first["observations"]
            assert result["control_observations"]["matching_prior_sessions"]==1
            assert result["control_observations"]["prior_eligible_keys"]==["w"]
            assert result["exploration"]["prior_supported_taps"]>0
            assert result["control_observations"]["persistence"]=="committed"
            second=inspect(server,ident)
            assert second["matching_sessions"]==2
            assert second["observations"]["w"][1]>first["observations"]["w"][1]
            game.command("reset")
            row=wait(server,exploration(server,game,ident,remember=False,seconds=2)["id"])
            assert row["state"]=="complete",json.dumps(row,indent=2)
            assert "control_observations" not in row["result"]
            assert row["result"]["exploration"]["prior_supported_taps"]==0
            assert inspect(server,ident)==second
            game.command("reset")
            job=exploration(server,game,ident,seconds=30)
            until=time.monotonic()+5
            while not game.snapshot()["received"] and time.monotonic()<until:
                time.sleep(.02)
            assert game.snapshot()["received"]
            call(server,"POST","jobs/"+job["id"]+"/cancel",{})
            row=wait(server,job["id"])
            assert row["state"] in ("cancelled","failed"),json.dumps(row,indent=2)
            if row["state"]=="failed":
                assert row["failure"]["error_type"]=="InterruptedError",json.dumps(row,indent=2)
            assert inspect(server,ident)==second
        profile=Profile(profile_root)
        assert not profile.history() and profile.champion()==(None,[])


@contextmanager
def _dashboard_process(root, cap):
    # Use the production CLI, workspace lease and loopback HTTP. The disposable
    # fixture already owns focus, and this test only reduces the action ceiling.
    bootstrap = """
import sys
from cvplay import app_discovery, app_live, cli
app_discovery.MAX_ACTIONS = int(sys.argv[2])
app_live.FOCUS_DELAY = 0
cli.main(["serve", "--workspace", sys.argv[1], "--port", "0", "--enable-native"])
"""
    command = [sys.executable, "-c", bootstrap, str(root), str(cap)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        completed = False
        try:
            # The CLI writes one short, flushed line after binding the port.
            # No reserved-port handoff, sleep, or public listener is needed.
            with selectors.DefaultSelector() as ready:
                ready.register(process.stdout, selectors.EVENT_READ)
                assert ready.select(timeout=15), "Dashboard process did not announce its loopback address"
            line = process.stdout.readline()
            announced = re.fullmatch(r"Open (http://127\.0\.0\.1:(\d+))/#token=([A-Za-z0-9_-]+)\n", line)
            assert announced, "Dashboard process did not announce a valid loopback URL"
            origin, port, token = announced.groups()
            yield SimpleNamespace(origin=origin, server_port=int(port), token=token, pid=process.pid)
            completed = True
        finally:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
                    raise
            if completed:
                assert process.returncode == 0, "Dashboard process did not exit cleanly"


@pytest.mark.parametrize("separate_process", [False, True], ids=["application-reopen", "process-restart"])
def test_discovery_checkpoint_paired_movement_fixture(tmp_path, monkeypatch, separate_process):
    # All three arms stop at the action cap, not by running down the clock.
    # This reduces the existing fixture allowance; no capture/input is mocked.
    cap, seconds = 4, 5
    monkeypatch.setattr(app_discovery, "MAX_ACTIONS", cap)

    def serve():
        return _dashboard_process(tmp_path, cap) if separate_process else native_server(tmp_path)

    def start_body(server, game, profile_id):
        row = next(r for r in call(server, "GET", "live/targets/linux-x11")
                   if r["xid"] == str(game.window))
        return dict(profile=profile_id, mode="explore", seconds=seconds,
                    window={key: row[key] for key in ("xid", "pid", "process_start_ticks")},
                    authorize=True, catalog=[], remember_controls=True,
                    exploration_options={"stagnation_limit": 4, "settle_ms": 150})

    def run_arm(server, game, body, checkpoint):
        job = call(server, "POST", "live/start", body | {"discovery_checkpoint": checkpoint})
        row = wait(server, job["id"])
        assert row["state"] == "complete", row
        report = row["result"]
        assert report["stop"] == "action budget" and report["actions"] == cap, row
        assert report["control_observations"]["persistence"] == "committed", row
        assert report["http_requests"] == 0 and not report["promotion"] and report["reward"] is None
        received = game.snapshot()
        assert len(received["received"]) == cap and all(e[0] == "key" for e in received["received"])
        assert received["position"] == 220  # Four fixture-observed w presses from position 80.

        root = tmp_path / "profiles" / body["profile"]
        session = report["session"]
        trace = root / "sessions" / session
        events = [json.loads(line) for line in (trace / "events.jsonl").read_text().splitlines()]
        initial, = [e for e in events if e["event"] == "initial_observation"]
        target, = [e["target_window"] for e in events if e["event"] == "native_target"]
        asks = [e for e in events if e["event"] == "action_request"]
        effects = [e for e in events if e["event"] == "action_result"]
        end = events[-1]
        assert end["event"] == "session_end" and end["steps"] == len(asks) == len(effects) == cap
        assert [e["step"] for e in asks] == [e["step"] for e in effects] == list(range(cap))
        assert asks[0]["before"] == initial["frame"]
        assert all(e["action"] == {"kind": "tap", "key": "w"} for e in asks)
        assert all(before["before"] != after["after"] for before, after in zip(asks, effects))
        assert end["http_requests"] == 0 and end["elapsed_seconds"] > 0
        imported = import_recording(root, session, "xvfb-checkpoint-movement")
        assert imported["source_session"] == session and imported["control_ledger_link"]
        assert imported["status"] == "imported" and imported["actions"] == cap
        indexed = index_session(root, session)
        assert indexed["status"] == "indexed"
        assert index_session(root, session)["status"] == "already_indexed"
        probes = [(e["before"], e["key"]) for e in asks]
        costs = dict(session=session, actions=cap, repeated_probes=len(probes) - len(set(probes)),
                     model_requests=end["http_requests"], elapsed_ms=round(end["elapsed_seconds"] * 1000),
                     fixture_goal_reached=True)
        return dict(report=report, anchor=(initial["frame"], target, indexed["scope"]),
                    probes=probes, costs=costs)

    with fixture("movement") as game:
        with serve() as server:
            first_pid = getattr(server, "pid", os.getpid())
            old_token = server.token
            assert (first_pid != os.getpid()) is separate_process
            warm = create_profile(server, keys=("w",))["id"]
            body = start_body(server, game, warm)
            assert int(body["window"]["pid"]) == os.getpid()  # Fixture belongs to the test, not the dashboard.
            first = run_arm(server, game, body, {"slices": 2})
            pause = first["report"]["discovery_checkpoint"]
            path = f"profiles/{warm}/discovery-checkpoints/{pause['job']}"
            assert pause["status"] == "paused" and pause["evidence"] == [first["costs"]["session"]]
            assert pause["used"] == dict(actions=cap, wall_ms=seconds * 1000, model_calls=0, retries=0)
            assert first["report"]["control_observations"]["matching_prior_sessions"] == 0

        # The window remains alive on the same X server across both dashboard lifetimes.
        game.command("reset")
        with serve() as server:
            second_pid = getattr(server, "pid", os.getpid())
            assert (first_pid != second_pid) is separate_process
            assert (second_pid != os.getpid()) is separate_process
            assert request(server, "GET", "/api/v1/jobs",
                           headers={"Authorization": "Bearer " + old_token})[0] == 401
            assert not call(server, "GET", "jobs") and not game.snapshot()["received"]
            snapshots = call(server, "GET", f"profiles/{warm}/discovery-checkpoints")
            assert [r["job"] for r in snapshots["checkpoints"]] == [pause["job"]]
            assert call(server, "GET", path) | {"profile": warm} == pause
            resumed_body = start_body(server, game, warm)
            assert resumed_body == body
            select = {"job": pause["job"], "revision": pause["revision"]}
            start = "/api/v1/live/start"
            resume = resumed_body | {"discovery_checkpoint": select}
            assert request(server, "POST", start, resume | {"authorize": False})[0] == 400
            assert request(server, "POST", start, resume | {"capture_region": [.1, .1, .9, .9]})[0] == 400
            wrong = select | {"revision": pause["revision"] - 1}
            assert request(server, "POST", start, resume | {"discovery_checkpoint": wrong})[0] == 409
            assert not call(server, "GET", "jobs") and not game.snapshot()["received"]
            assert call(server, "GET", path) | {"profile": warm} == pause

            resumed = run_arm(server, game, resumed_body, select)
            final = call(server, "GET", path)
            assert final["status"] == "completed" and final["revision"] > pause["revision"]
            assert final["evidence"] == [first["costs"]["session"], resumed["costs"]["session"]]
            assert final["used"] == dict(actions=2 * cap, wall_ms=2 * seconds * 1000, model_calls=0, retries=0)
            assert resumed["report"]["control_observations"]["matching_prior_sessions"] == 1
            assert resumed["report"]["exploration"]["prior_supported_taps"] > 0

            game.command("reset")
            scratch = create_profile(server, keys=("w",))["id"]
            scratch_body = start_body(server, game, scratch)
            assert scratch != warm and scratch_body == body | {"profile": scratch}
            cold = run_arm(server, game, scratch_body, {"slices": 1})
            assert cold["report"]["control_observations"]["matching_prior_sessions"] == 0
            assert cold["report"]["exploration"]["prior_supported_taps"] == 0
            assert cold["report"]["discovery_checkpoint"]["evidence"] == [cold["costs"]["session"]]
            assert call(server, "GET", path) == final

    # Same exact starting frame, live target, and indexed capture/action scope.
    assert first["anchor"] == resumed["anchor"] == cold["anchor"]
    assert len({arm["costs"]["session"] for arm in (first, resumed, cold)}) == 3
    first_probes = set(first["probes"])
    arms = {label: arm["costs"] | {"retested_first_probes": sum(probe in first_probes for probe in arm["probes"])}
            for label, arm in (("resumed", resumed), ("scratch", cold))}
    print("NATIVE_DISCOVERY_FIXTURE " + json.dumps(
        dict(source="built_in_isolated_xvfb_fixture", application_recreated=True, os_process_restart=separate_process,
             native_game_delivery_verified=False, first=first["costs"], **arms), sort_keys=True))
