"""A matched control probe runs through the actual native worker call path."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import ctypes
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import threading
import time
import unittest
from unittest.mock import patch

from PIL import Image

from cvplay import cli, native_hybrid, windows, win_input
from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Observation
from cvplay.hybrid import DispatchInterrupted
from cvplay.paired_control_sampling import SamplingAborted, Schedule
from cvplay.visual_exploration import VisualExplorer
from cvplay.windows_control_probe import WindowsControlProbe
from test_actions import fake_windows


class Clock:
    def __init__(self):
        self.now = 12.0
        self.hook = None

    def advance(self, seconds):
        self.now += seconds
        if self.hook is not None:
            self.hook()


class Profile:
    root = Path("/fixture-cv-play-profile")

    def __init__(self):
        self.environment = None

    def check_environment(self, environment):
        if self.environment is not None and self.environment != environment:
            raise ValueError("Wrong backend")

    def bind_environment(self, environment):
        self.check_environment(environment)
        self.environment = environment


class Watchdog:
    def __init__(self, _timeout_ms=None, **_kwargs):
        self.stop_file = Path("/fixture-watchdog-stop")
        self.requested = False

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def pulse(self):
        pass

    def stopped(self):
        return self.requested

    def request_stop(self):
        self.requested = True


class Fixture:
    def __init__(self):
        self.clock = Clock()
        self.stopped = threading.Event()
        self.env = fake_windows()
        self.env.allowed_keys = ("a",)
        self.env.action_capabilities = ActionCapabilities(("a",))
        self.env._capture_only = False
        self.env._capture_region = None
        self.env._lease = 1
        self.env._window_identity = (100, 200)
        self.env._key_event = windows.WindowsGame._key_event.__get__(self.env)
        self.env._mouse_event = windows.WindowsGame._mouse_event.__get__(self.env)
        self.env._wait.side_effect = lambda duration, **_kwargs: self.clock.advance(duration)
        self.env.user.SendInput.side_effect = self.send
        self.env.observe = self.observe
        self.env.close = self.close
        self.closed = False
        self.captures = []
        self.native_events = 0
        self.input_flags = []
        self.changed = False
        self.events = []
        self.frames = {}
        self.log_hook = None
        self.profile = Profile()
        self.red = Observation.from_image(Image.new("RGB", (20, 20), "red"))
        self.green = Observation.from_image(Image.new("RGB", (20, 20), "green"))

    def send(self, _count, pinput, _size):
        self.input_flags.append(ctypes.cast(pinput, ctypes.POINTER(win_input.Input)).contents.ki.dwFlags)
        self.native_events += 1
        self.changed = True
        self.clock.advance(.003)
        return 1

    def observe(self):
        stamp = self.clock.now
        self.env._observed_at = stamp
        self.env._observed_region = self.env._geometry
        obs = replace(self.green if self.changed else self.red, geometry=self.env._geometry, captured_at=stamp)
        self.captures.append((self.native_events, obs.digest))
        self.clock.advance(.002)
        return obs

    def close(self):
        self.closed = True

    def recording(self, *_args, **_kwargs):
        fixture = self

        class Recording:
            id = "a"*32

            def frame(self, obs):
                name = obs.digest + ".png"
                fixture.frames[name] = obs
                return name

            def event(self, kind, **fields):
                fixture.events.append(dict(event=kind, **fields))
                if fixture.log_hook is not None:
                    fixture.log_hook(kind)

        return Recording()

    def run(self, *, probe=True, **kwargs):
        caps = self.env.action_capabilities
        options = dict(goal="fixture", authorize=True, max_actions=1, max_requests=0,
                       max_age_ms=1000, seconds=2, expected_identity=(100, 200),
                       local_policy=VisualExplorer(caps), stop_event=self.stopped)
        if probe:
            options["paired_control_probe"] = WindowsControlProbe("fixture", Schedule((90,135)), 34)
        options.update(kwargs)
        with self.mock_native():
            return native_hybrid.run_native_hybrid(self.profile, 1, caps, (), **options)

    @contextmanager
    def mock_native(self):
        with (patch.object(native_hybrid, "supported", lambda: True),
              patch.object(native_hybrid, "Watchdog", Watchdog),
              patch.object(native_hybrid, "Recording", self.recording),
              patch.object(windows, "WindowsGame", lambda *_a, **_k: self.env),
              patch.object(time, "monotonic", lambda: self.clock.now),
              patch.object(time, "sleep", self.clock.advance)):
            yield

    def paired(self):
        return [event for event in self.events if event["event"] == "paired_control_probe"]


class TestWindowsControlProbe(unittest.TestCase):
    def test_existing_worker_sends_one_original_action_and_pins_pair_lineage(self):
        fixture = Fixture()
        result = fixture.run()
        assert result["actions"] == 1 and fixture.native_events == 2 and fixture.closed
        assert result["paired_control_probe"] == "recorded"
        assert not result["promotion"] and not result["game_learning_verified"]
        request, = [e for e in fixture.events if e["event"] == "action_request"]
        pair, = fixture.paired()
        assert pair["session"] == result["session"] and pair["step"] == request["step"] == 0
        assert pair["action"] == request["action"] == {"kind": "tap", "key": "a"}
        assert pair["active"]["pre_frame"] == pair["passive"]["pre_frame"] == request["before"]
        assert pair["scope"]["action_capabilities"] == fixture.env.action_capabilities.describe()
        assert pair["scope"]["capture_size"] == (200, 100)
        assert not pair["operator_absence_verified"] and not pair["ledger_eligible"]
        assert pair["active"]["input_generation"] == 1 and pair["passive"]["input_generation"] == 0
        assert all(fixture.frames[row["frame"]].digest == fixture.red.digest for row in pair["passive"]["samples"])
        assert all(fixture.frames[row["frame"]].digest == fixture.green.digest for row in pair["active"]["samples"])
        assert fixture.events[-1]["event"] == "session_end"

    def test_stop_in_passive_wait_never_dispatches_or_records_pair(self):
        fixture = Fixture()
        fixture.clock.hook = lambda: fixture.stopped.set() if fixture.clock.now >= 12.025 else None
        result = fixture.run()
        assert result["stop"] == "cancelled" and not fixture.paired()
        assert fixture.native_events == 0 and not [e for e in fixture.events if e["event"] == "action_request"]

    def test_stop_after_release_does_not_emit_partial_pair(self):
        fixture = Fixture()
        fixture.clock.hook = lambda: fixture.stopped.set() if fixture.native_events == 2 else None
        result = fixture.run()
        assert result["stop"] == "cancelled" and not fixture.paired()
        assert result["actions"] == 1 and fixture.native_events == 2

    def test_changing_visual_context_withholds_pending_action(self):
        fixture = Fixture()
        fixture.clock.hook = lambda: setattr(fixture, "changed", True) if fixture.clock.now >= 12.08 else None
        result = fixture.run()
        assert result["actions"] == 0 and fixture.native_events == 0 and not fixture.paired()
        assert result["stop"] == "paired control probe withheld action"

    def test_unrelated_broker_input_after_anchor_prevents_candidate_dispatch(self):
        fixture = Fixture()

        def unrelated(kind):
            if kind == "action_request":
                fixture.env.act(Action("a"))

        fixture.log_hook = unrelated
        with self.assertRaisesRegex(SamplingAborted, "input changed before dispatch"):
            fixture.run()
        assert fixture.native_events == 2 and not fixture.paired() and fixture.closed
        assert not [e for e in fixture.events if e["event"] == "action_result"]
        assert fixture.events[-1]["event"] == "session_error"

    def test_other_modes_have_no_authority_and_opt_out_emits_no_pair(self):
        fixture = Fixture()
        with self.assertRaisesRegex(ValueError, "requires one authorized Windows tap"):
            fixture.run(max_actions=2)
        with self.assertRaisesRegex(ValueError, "requires one authorized Windows tap"):
            fixture.run(session_mode="play")
        assert fixture.native_events == 0
        result = fixture.run(probe=False)
        assert result["actions"] == 1 and "paired_control_probe" not in result and not fixture.paired()

    def test_unrelated_broker_input_during_sham_is_not_a_passive_control(self):
        fixture = Fixture()

        def unrelated_native_input():
            if fixture.clock.now >= 12.025:
                fixture.clock.hook = None
                fixture.env.act(Action("a"))  # Fault injection, never a sampler action.

        fixture.clock.hook = unrelated_native_input
        result = fixture.run()
        assert fixture.native_events == 2  # Only the injected action reached SendInput.
        assert result["actions"] == 0 and not fixture.paired()
        assert not [e for e in fixture.events if e["event"] == "action_request"]

    def test_deadline_during_late_scope_lookup_withholds_original_action(self):
        fixture = Fixture()
        check = fixture.profile.check_environment

        def delayed(environment):
            check(environment)
            fixture.clock.advance(3)

        def inject_delay(kind):
            if kind == "action_request":
                fixture.profile.check_environment = delayed

        fixture.log_hook = inject_delay
        with self.assertRaisesRegex(SamplingAborted, "scope or input changed before dispatch"):
            fixture.run()
        assert not fixture.paired() and fixture.native_events == 0 and fixture.closed

    def test_expiry_or_cancel_inside_broker_track_never_sends_fresh_events(self):
        for reason in ("deadline", "cancelled", "proposal_age"):
            with self.subTest(reason=reason):
                fixture = Fixture()
                guards_after_request = 0

                def delayed_guard(*_args):
                    nonlocal guards_after_request
                    guards_after_request += 1
                    # First call is explicit scheduler revalidation. The
                    # second runs inside source.track, after scheduler admission.
                    if guards_after_request == 2:
                        if reason == "cancelled":
                            fixture.stopped.set()
                        else:
                            fixture.clock.advance(.2)

                def arm_delay(kind):
                    if kind == "action_request":
                        fixture.env._check_capture_area.side_effect = delayed_guard

                fixture.log_hook = arm_delay
                with self.assertRaises(DispatchInterrupted) as raised:
                    fixture.run(seconds=.3 if reason == "deadline" else 2,
                                max_age_ms=250 if reason == "proposal_age" else 1000)
                assert raised.exception.reason == reason
                assert fixture.input_flags == [] and fixture.closed and not fixture.paired()
                skip, = [e for e in fixture.events if e["event"] == "action_skipped"]
                assert skip["dispatch_refusal"] == reason
                assert fixture.events[-1]["event"] == "session_error"

    def test_attempted_press_still_gets_one_owned_release_after_stop_or_deadline(self):
        for reason in ("deadline", "cancelled"):
            with self.subTest(reason=reason):
                fixture = Fixture()

                def wait(_duration, **_kwargs):
                    if reason == "deadline":
                        fixture.clock.advance(.3)
                    else:
                        fixture.stopped.set()

                fixture.env._wait.side_effect = wait
                result = fixture.run(seconds=.3)
                assert result["stop"] == reason and result["actions"] == 1
                assert fixture.input_flags == [0, 2] and not fixture.paired()

    def test_stop_or_deadline_during_pair_append_is_linked_and_invalidates_record(self):
        for reason in ("cancelled", "deadline"):
            with self.subTest(reason=reason):
                fixture = Fixture()

                def interrupted_append(kind):
                    if kind == "paired_control_probe":
                        if reason == "cancelled":
                            fixture.stopped.set()
                        else:
                            fixture.clock.advance(3)

                fixture.log_hook = interrupted_append
                self.assert_invalidated(fixture, reason)

    def test_cancel_during_environment_cleanup_before_terminal_report_invalidates_pair(self):
        fixture = Fixture()
        close = fixture.env.close

        def stop_after_scheduler():
            close()
            fixture.stopped.set()

        fixture.env.close = stop_after_scheduler
        self.assert_invalidated(fixture, "cancelled")

    def assert_invalidated(self, fixture, reason):
        result = fixture.run()
        assert result["stop"] == reason and result["actions"] == 1
        assert result["paired_control_probe"] == "invalidated"
        pair, = fixture.paired()
        invalidation, = [e for e in fixture.events if e["event"] == "paired_control_probe_invalidated"]
        assert invalidation["reason"] == reason and not invalidation["ledger_eligible"]
        assert pair["requires_successful_session_end"] and not pair["ledger_eligible"]
        assert (invalidation["session"], invalidation["step"]) == (pair["session"], pair["step"])
        assert fixture.events[-1]["event"] == "session_end"
        assert fixture.events[-1]["paired_control_probe"] == "invalidated"


class TestWindowsControlProbeCLI(unittest.TestCase):
    def command(self, *, opt_in=True, authorize=True, settle=True):
        args = ["--profile", "/fixture-cv-play-profile", "visual-explore-live", "--hwnd", "1",
                "--keys", "a", "--max-actions", "1", "--seconds", "2"]
        if settle:
            args += ["--settle-ms", "0"]
        if authorize:
            args += ["--authorize"]
        if opt_in:
            args += ["--paired-control-probe", "fixture"]
        return args

    def test_explicit_opt_in_uses_the_real_cli_worker_and_ordinary_tap(self):
        for opt_in in (False, True):
            with self.subTest(opt_in=opt_in):
                fixture, stdout = Fixture(), StringIO()
                with (fixture.mock_native(), redirect_stdout(stdout),
                      patch.object(cli, "Profile", return_value=fixture.profile),
                      patch.object(windows, "window_identity", return_value=(100, 200)) as identify):
                    cli.main(self.command(opt_in=opt_in))
                assert identify.call_count == 2  # Before and after the focus countdown.
                report = json.loads(stdout.getvalue().split("\n", 1)[1])
                assert report["actions"] == 1 and report["http_requests"] == 0
                assert fixture.input_flags == [0, 2] and fixture.closed
                assert "control_observations" not in report and not report["native_delivery_verified"]
                if opt_in:
                    pair, = fixture.paired()
                    assert pair["scope"]["game"] == "fixture" and pair["action"] == {"kind": "tap", "key": "a"}
                    assert pair["offsets_ms"] == (90, 135) and not pair["ledger_eligible"]
                    assert pair["broker_idle_only"] and not pair["operator_absence_verified"]
                    assert report["paired_control_probe"] == fixture.events[-1]["paired_control_probe"] == "recorded"
                else:
                    assert not fixture.paired() and "paired_control_probe" not in report

    def test_unsafe_cli_shapes_are_rejected_before_target_or_profile_access(self):
        cases = [
            (self.command(authorize=False), "--authorize"),
            (self.command(settle=False), "--settle-ms 0"),
            (self.command() + ["--max-actions", "2"], "--max-actions 1"),
            (self.command() + ["--keys", "a,s"], "requires one key"),
            (self.command() + ["--allow-holds"], "--allow-holds"),
            (self.command() + ["--remember-controls"], "--remember-controls"),
            (self.command() + ["--backend", "linux-x11"], "only on native Windows"),
            (self.command() + ["--paired-control-probe", "../bad"], "Invalid bounded Windows paired-control probe"),
        ]
        for argv, message in cases:
            with self.subTest(message=message):
                fixture, stderr = Fixture(), StringIO()
                with (fixture.mock_native(), redirect_stderr(stderr),
                      patch.object(cli, "Profile") as profile,
                      patch.object(windows, "window_identity") as identify):
                    with self.assertRaises(SystemExit) as stopped:
                        cli.main(argv)
                assert stopped.exception.code == 2 and message in stderr.getvalue()
                identify.assert_not_called()
                profile.assert_not_called()
                assert not fixture.captures and not fixture.input_flags

    def test_changed_window_identity_after_countdown_never_dispatches_probe(self):
        fixture, stderr = Fixture(), StringIO()
        with (fixture.mock_native(), redirect_stdout(StringIO()), redirect_stderr(stderr),
              patch.object(cli, "Profile", return_value=fixture.profile),
              patch.object(windows, "window_identity", side_effect=[(100, 200), (100, 201)])):
            with self.assertRaises(SystemExit) as stopped:
                cli.main(self.command())
        assert stopped.exception.code == 2 and "Authorized window identity changed" in stderr.getvalue()
        assert not fixture.captures and not fixture.input_flags and not fixture.events
