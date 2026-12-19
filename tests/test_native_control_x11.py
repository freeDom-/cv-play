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



def test_native_explore_focus_loss_after_delivered_tap_never_commits(tmp_path, monkeypatch):
    """A real, non-cancellation X11 failure cannot commit a partial control trace."""
    from contextlib import closing
    import sqlite3

    from PIL import Image
    from Xlib import X, display
    from cvplay import app_live

    keycode = _matched_xvfb_keycodes(("w",))["w"]
    assert keycode
    monkeypatch.setattr(app_discovery, "MAX_ACTIONS", 4)
    armed, fault_applied = threading.Event(), threading.Event()
    decoy_title = "Disposable focus fault decoy, not an authorized target"

    def ledger_rows(profile_root):
        uri = (profile_root / "knowledge.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            return db.execute("SELECT * FROM native_control_observations ORDER BY session").fetchall()

    class FocusFaultPreview(app_live.Preview):
        def __call__(self, obs, actions):
            super().__call__(obs, actions)
            if not armed.is_set() or actions != 1 or fault_applied.is_set():
                return
            # This owner-thread barrier is after the first real postcapture;
            # verify a fixture-side receipt and its pixels before stealing focus.
            assert game.snapshot() == dict(stage=0, position=115, received=[("key", keycode)])
            with Image.open(BytesIO(obs.png)) as frame:
                assert frame.size == (320, 240) and frame.mode == "RGB"
                assert frame.getpixel((92, 112)) == (32, 48, 64)
                assert frame.getpixel((127, 112)) == (171, 205, 239)
            # Use a separate X connection; never share the test owner's display
            # handle with the worker or send a key to the decoy.
            with closing(display.Display()) as fault:
                selected = fault.create_resource_object("window", decoy.id)
                selected.set_input_focus(X.RevertToParent, X.CurrentTime)
                fault.sync()
                assert fault.get_input_focus().focus.id == decoy.id
            fault_applied.set()

    monkeypatch.setattr(app_live, "Preview", FocusFaultPreview)
    with fixture("movement") as game, native_server(tmp_path) as server, closing(display.Display()) as conn:
        ident = create_profile(server, keys=("a", "w"))["id"]
        root = tmp_path / "profiles" / ident
        warm = wait(server, exploration(server, game, ident, seconds=10)["id"])
        assert warm["state"] == "complete", warm
        assert warm["result"]["control_observations"]["persistence"] == "committed"
        before = inspect(server, ident)
        assert before["matching_sessions"] == before["profile_sessions"] == 1
        assert before["eligible_keys"] == ["w"]
        saved = ledger_rows(root)
        assert len(saved) == 1

        game.command("reset")
        input_count = game.input_event_count()
        screen = conn.screen()
        input_events = (X.KeyPress, X.KeyRelease, X.ButtonPress, X.ButtonRelease)
        mask = X.KeyPressMask | X.KeyReleaseMask | X.ButtonPressMask | X.ButtonReleaseMask
        decoy = screen.root.create_window(420, 50, 80, 80, 0, screen.root_depth, X.InputOutput,
                                         X.CopyFromParent, background_pixel=0x304050, event_mask=mask)
        decoy.set_wm_name(decoy_title)
        decoy.map()  # Disjoint from the target; only the later focus change is the fault.
        conn.sync()
        try:
            assert conn.get_input_focus().focus.id == game.window
            armed.set()
            row = wait(server, exploration(server, game, ident, seconds=10)["id"])
            assert fault_applied.is_set()
            assert row["state"] == "failed", row
            problem = row["failure"]
            assert problem["error_type"] == "RuntimeError" and problem["error_code"] == "focus_lost"
            assert problem["diagnostic"] == "The authorized game is no longer the visible foreground window."
            assert problem["stage"] in ("capture", "recapture")
            assert problem["stop"] == "error" and problem["actions"] == 1 and problem["http_requests"] == 0
            assert problem["terminal_record_written"] and not problem["recording_complete"]
            assert not problem["native_delivery_verified"] and not problem["game_learning_verified"]
            assert problem["session"] != warm["result"]["session"]
            trace = root / "sessions" / problem["session"]
            log = (trace / "events.jsonl").read_text()
            assert decoy_title not in log and decoy_title not in json.dumps(problem)
            events = [json.loads(line) for line in log.splitlines()]
            assert events[-1]["event"] == "session_error" and events[-1]["error_code"] == "focus_lost"
            assert not events[-1]["recording_complete"]
            assert not any(event["event"] == "session_end" for event in events)
            loaded, = (event for event in events if event["event"] == "control_observations_loaded")
            assert loaded["matching_sessions"] == 1 and loaded["eligible_keys"] == ["w"]
            asked, = (event for event in events if event["event"] == "action_request")
            dispatched, = (event for event in events if event["event"] == "native_dispatch")
            effect, = (event for event in events if event["event"] == "action_result")
            assert asked["key"] == "w" and asked["step"] == dispatched["step"] == effect["step"] == 0
            assert dispatched["accepted_events"] == 2 and dispatched["completed"]
            assert not dispatched["game_delivery_verified"]
            assert _movement_png(trace, asked["before"])[0] == 80
            assert _movement_png(trace, effect["after"])[0] == 115
            assert game.snapshot() == dict(stage=0, position=115, received=[("key", keycode)])
            assert game.input_event_count() - input_count == 2
            conn.sync()
            while conn.pending_events():
                assert conn.next_event().type not in input_events
            assert inspect(server, ident) == before and ledger_rows(root) == saved
        finally:
            decoy.destroy()
            conn.sync()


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


def _matched_xvfb_keycodes(keys):
    """Use only the authenticated xvfb-run child for this input test."""
    from pathlib import Path
    from Xlib import XK, display

    match = re.fullmatch(r":([0-9]{1,5})", os.environ.get("DISPLAY", ""))
    auth = Path(os.environ.get("XAUTHORITY", ""))
    if (match is None or not auth.is_absolute() or auth.name != "Xauthority"
            or not auth.parent.name.startswith("xvfb-run.") or os.environ.get("WAYLAND_DISPLAY")):
        pytest.skip("This comparison requires the owned, authenticated xvfb-run display")
    try:
        private = auth.parent.stat()
        pid = int(Path(f"/tmp/.X{match[1]}-lock").read_text())
        proc = Path("/proc") / str(pid)
        exe = (proc / "exe").resolve(strict=True)
        args = (proc / "cmdline").read_bytes().split(b"\0")
        proc_fields = dict(line.split(":",1) for line in (proc/"status").read_text().splitlines() if ":" in line)
        owns_xvfb = (private.st_uid == auth.stat().st_uid == os.getuid()
                     and private.st_mode & 0o777 == 0o700 and int(proc_fields["PPid"]) == os.getppid()
                     and exe.name == "Xvfb" and f":{match[1]}".encode() in args
                     and b"-nolisten" in args and args[args.index(b"-nolisten")+1] == b"tcp"
                     and b"-auth" in args and args[args.index(b"-auth")+1] == os.fsencode(auth))
    except (OSError, ValueError, KeyError, IndexError):
        owns_xvfb = False
    if not owns_xvfb:
        pytest.skip("No matching isolated Xvfb process owned by this test launcher")
    conn = display.Display()
    try:
        screen = conn.screen()
        assert (screen.width_in_pixels, screen.height_in_pixels) == (1024, 768)
        assert not screen.root.query_tree().children
        return {key: conn.keysym_to_keycode(XK.string_to_keysym(key)) for key in keys}
    finally:
        conn.close()


def _movement_png(folder, name):
    from hashlib import sha256
    from PIL import Image

    assert re.fullmatch(r"[a-f0-9]{64}\.png", name)
    with (folder / name).open("rb") as stream:
        png = stream.read(1024 * 1024 + 1)
    assert 0 < len(png) <= 1024 * 1024 and sha256(png).hexdigest() == name[:-4]
    positions, marker, background = (80, 115, 150, 185, 220), (171, 205, 239), (32, 48, 64)
    with Image.open(BytesIO(png)) as image:
        assert image.mode == "RGB" and image.size == (320, 240)
        colors = [image.getpixel((x + 12, 112)) for x in positions]
        assert colors.count(marker) == 1 and colors.count(background) == 4
        x = positions[colors.index(marker)]
        assert [image.getpixel(point) for point in ((x, 100), (x + 23, 123), (x - 1, 112), (x + 24, 112))] == [
            marker, marker, background, background]
        return x, image.tobytes()


@pytest.mark.parametrize("order", [("resumed", "scratch"), ("scratch", "resumed")], ids=["warm-first", "cold-first"])
def test_discovery_checkpoint_paired_no_effect_fixture(tmp_path, capsys, order):
    """Report a predeclared goal prefix; never confuse it with stopped-at-goal costs."""
    from contextlib import closing
    import sqlite3

    cap, seconds, settle_ms, goal = 4, 5, 150, 185
    keys = ("a", "w")  # The fixture receives both; only w redraws the marker 35 px to the right.
    codes = _matched_xvfb_keycodes(keys)
    assert len(set(codes.values())) == 2 and all(codes.values())

    def body(server, game, profile):
        row = next(r for r in call(server, "GET", "live/targets/linux-x11") if r["xid"] == str(game.window))
        target = {key: row[key] for key in ("xid", "pid", "process_start_ticks")}
        assert int(target["pid"]) == os.getpid()
        return dict(profile=profile, mode="explore", seconds=seconds, window=target, authorize=True, catalog=[],
                    remember_controls=True, exploration_options={"stagnation_limit":4,"settle_ms":settle_ms})

    def receipts(profile):
        profile_root = tmp_path / "profiles" / profile
        uri = (profile_root / "knowledge.sqlite3").as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            return dict(db.execute("SELECT session, summary FROM native_control_observations"))

    def run(server, game, params, checkpoint, prior):
        assert game.snapshot() == dict(stage=0, position=80, received=[])
        before_count = game.input_event_count()
        previous_ledger = inspect(server, params["profile"])
        assert previous_ledger["profile_sessions"] == previous_ledger["matching_sessions"] == prior
        assert previous_ledger["eligible_keys"] == (["w"] if prior else [])
        job = call(server, "POST", "live/start", params | {"discovery_checkpoint": checkpoint})
        row = wait(server, job["id"])
        if row["state"] != "complete":
            return dict(outcome="unknown", censored=True, stop=row["state"],
                        fixture_keypresses=len(game.snapshot()["received"]))
        report = row["result"]
        if report["watchdog_stop"] or report["stop"] != "action budget":
            return dict(outcome="unknown", censored=True, stop=report["stop"], actions_total=report["actions"],
                        fixture_keypresses=len(game.snapshot()["received"]))
        scope = report["control_observations"]
        assert scope["matching_prior_sessions"] == prior and scope["persistence"] == "committed"
        assert bool(report["exploration"]["prior_supported_taps"]) == bool(prior)
        assert report["http_requests"] == 0 and report["reward"] is None and not report["promotion"]
        folder = tmp_path / "profiles" / params["profile"] / "sessions" / report["session"]
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
        initial, = (e["frame"] for e in events if e["event"] == "initial_observation")
        native_target, = (e["target_window"] for e in events if e["event"] == "native_target")
        asks = [e for e in events if e["event"] == "action_request"]
        effects = [e for e in events if e["event"] == "action_result"]
        end = events[-1]
        assert end["event"] == "session_end" and end["http_requests"] == 0
        assert end["steps"] == len(asks) == len(effects) == report["actions"] <= cap
        assert not any(e["event"] in {"action_skipped", "session_error"} for e in events)
        seen = game.snapshot()
        assert seen["received"] == [("key", codes[a["key"]]) for a in asks]
        assert game.input_event_count() - before_count == 2 * len(asks)
        previous, (x, rgb) = initial, _movement_png(folder, initial)
        assert x == 80
        full, prefix, reached = [], [], False
        for step, (ask, effect) in enumerate(zip(asks, effects, strict=True)):
            key = ask["key"]
            assert ask["step"] == effect["step"] == step and ask["before"] == previous
            assert key in keys and ask["action"] == {"kind": "tap", "key": key}
            assert ask["source"] == "exploration" and effect["reward"] is None and not effect["terminal"]
            y, after_rgb = _movement_png(folder, effect["after"])
            unchanged = previous == effect["after"]
            assert unchanged == (rgb == after_rgb) == (key == "a")
            assert y == x + 35 * (key == "w")
            if not reached:
                prefix.append((previous, key, unchanged))
            full.append((previous, key))
            reached |= y == goal
            previous, x, rgb = effect["after"], y, after_rgb
        assert x == seen["position"]
        assert len(asks) == cap
        return dict(outcome="success" if reached else "failure", censored=False,
                    stop=report["stop"], actions=[key for _,key in full], actions_total=len(full),
                    actions_to_goal=len(prefix) if reached else None, within_arm_exact_repeats=len(full)-len(set(full)),
                    model_requests=0, elapsed_ms=round(end["elapsed_seconds"]*1000),
                    prefix=prefix if reached else None, anchor=(initial,native_target,report["capture"]["geometry"]),
                    session=report["session"], checkpoint=report["discovery_checkpoint"],
                    ledger=inspect(server, params["profile"]))

    def measure(game):
        with _dashboard_process(tmp_path, cap) as server:
            warm = create_profile(server, keys=keys)["id"]
            start_body = body(server, game, warm)
            old_pid, old_token = server.pid, server.token
            first = run(server, game, start_body, {"slices":2}, 0)
            arms = {"first":first}
            if first["censored"] or first["outcome"] != "success":
                return arms
            pause = first["checkpoint"]
            assert pause["status"] == "paused" and pause["evidence"] == [first["session"]]
            assert first["ledger"]["profile_sessions"] == 1
            first_receipt = receipts(warm)
            assert set(first_receipt) == {first["session"]}
            url = f"profiles/{warm}/discovery-checkpoints/{pause['job']}"
            selection = {"job":pause["job"],"revision":pause["revision"]}

        game.command("reset")
        with _dashboard_process(tmp_path, cap) as server:
            assert server.pid != old_pid
            assert request(server,"GET","/api/v1/jobs",
                           headers={"Authorization":"Bearer "+old_token})[0] == 401
            assert call(server,"GET",url)|{"profile":warm} == pause
            assert body(server,game,warm) == start_body
            assert inspect(server,warm) == first["ledger"] and receipts(warm) == first_receipt
            denied = start_body | {"authorize":False,"discovery_checkpoint":selection}
            assert request(server,"POST","/api/v1/live/start",denied)[0] == 400
            assert not call(server,"GET","jobs") and not game.snapshot()["received"]
            for label in order:
                game.command("reset")
                if label == "resumed":
                    arms[label] = run(server,game,start_body,selection,1)
                    if not arms[label]["censored"]:
                        final = call(server,"GET",url)
                        assert final["status"] == "completed" and final["evidence"] == [
                            first["session"], arms[label]["session"]]
                        assert arms[label]["ledger"]["profile_sessions"] == 2
                        observed = receipts(warm)
                        assert set(observed) == {first["session"], arms[label]["session"]}
                        assert observed[first["session"]] == first_receipt[first["session"]]
                else:
                    cold = create_profile(server,keys=keys)["id"]
                    scratch_body = body(server,game,cold)
                    assert cold != warm and scratch_body == start_body|{"profile":cold}
                    arms[label] = run(server,game,scratch_body,{"slices":1},0)
                    if not arms[label]["censored"]:
                        assert arms[label]["checkpoint"]["evidence"] == [arms[label]["session"]]
                        assert arms[label]["ledger"]["profile_sessions"] == 1
                        assert set(receipts(cold)) == {arms[label]["session"]}
        return arms

    with fixture("movement") as game:
        arms = measure(game)
    known = [row for row in arms.values() if "anchor" in row]
    assert all(row["anchor"] == arms["first"]["anchor"] for row in known)
    assert len({row["session"] for row in known}) == len(known)
    complete = len(arms) == 3 and all(not row["censored"] and row["outcome"] == "success" for row in arms.values())
    first_prefix = arms["first"].get("prefix") or []
    all_reference = {pair[:2] for pair in first_prefix}
    no_effect = {pair[:2] for pair in first_prefix if pair[2]}
    comparisons = {}
    if complete:
        for label in order:
            prefix = arms[label]["prefix"]
            comparisons[label] = dict(
                first_exact_repeats=sum(pair[:2] in all_reference for pair in prefix),
                first_no_effect_repeats=sum(pair[:2] in no_effect and pair[2] for pair in prefix))
    n = comparisons.get("scratch", {}).get("first_no_effect_repeats")
    reduction = 100 * (n - comparisons["resumed"]["first_no_effect_repeats"]) / n if n else None
    private = {"prefix", "anchor", "session", "checkpoint", "ledger"}
    public = {label:{k:v for k,v in row.items() if k not in private} for label,row in arms.items()}
    for missing in {"first", "resumed", "scratch"} - public.keys():
        public[missing] = {"outcome":"not_run", "censored":True}
    with capsys.disabled():
        print("NATIVE_PAIRED_NO_EFFECT_FIXTURE " + json.dumps(dict(
            source="built_in_isolated_xvfb_fixture", order=order, visible_goal_x=goal, cap=cap,
            arms=public, observation_complete=complete, first_no_effect_reference=len(no_effect) if first_prefix else None,
            goal_prefix_comparison=comparisons, no_effect_reduction_percent=reduction,
            native_game_delivery_verified=False, promotion=False), sort_keys=True))
    assert complete, "Incomplete owned-fixture comparison; see arm statuses above"
