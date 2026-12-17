"""Exercise the production Windows broker seam with a checked mock transport."""
from dataclasses import replace
import threading
import time
import unittest

from PIL import Image

from cvplay.actions import ExtendedAction
from cvplay.core import Action, Observation
from cvplay.paired_control_sampling import PairedSampler, Schedule, match_windows
from cvplay.windows import WindowsGame
from test_actions import fake_windows


def enabled_environment():
    env = fake_windows()
    env._capture_only = False
    env._capture_region = None
    env._observed_region = env._geometry
    env._observed_at = time.monotonic()
    env._lease = 1
    env._window_identity = (100, 200)
    env._key_event = WindowsGame._key_event.__get__(env)
    env._mouse_event = WindowsGame._mouse_event.__get__(env)
    env.user.SendInput.return_value = 1
    profile_scope = ["a"*64, 3]
    source = env.bind_control_receipts(game="fixture", profile="a"*64, revision=profile_scope[1],
                                       current_profile_scope=lambda: tuple(profile_scope), opt_in=True)
    return env, source, profile_scope


class TestWindowsControlReceipts(unittest.TestCase):
    def test_only_opt_in_live_owner_can_enable_once(self):
        env = fake_windows()
        with self.assertRaisesRegex(ValueError, "existing supervised"):
            env.bind_control_receipts(game="fixture", profile="a"*64, revision=1,
                                      current_profile_scope=lambda: ('a'*64, 1))
        env, source, _ = enabled_environment()
        with self.assertRaises(ValueError):
            env.bind_control_receipts(game="fixture", profile="a"*64, revision=3,
                                      current_profile_scope=lambda: ('a'*64, 3), opt_in=True)
        assert source.gate().idle and source.gate().input_generation == 0
        assert source.take_release_receipt() is None
        env.user.SendInput.assert_not_called()

    def test_timestamp_records_accepted_keyup_and_receipt_is_single_use(self):
        env, source, _ = enabled_environment()
        now = [5.0]
        source._clock = lambda: now[0]
        timestamps = []

        def send(*args):
            now[0] += .006
            timestamps.append(now[0])
            assert not source.gate().idle
            return 1

        env.user.SendInput.side_effect = send
        env.act(Action("a"))
        receipt = source.take_release_receipt()
        assert receipt.scope == source.scope and receipt.input_generation == 1
        assert receipt.started_at == 5.0 and receipt.released_at == timestamps[-1]
        assert receipt.action == Action("a") and len(timestamps) == 2
        assert source.gate().idle and source.take_release_receipt() is None
        assert env.dispatch_diagnostics()["game_delivery_verified"] is False

    def test_acknowledged_click_has_receipt_and_pointer_move_does_not(self):
        env, source, _ = enabled_environment()
        click = ExtendedAction.parse({"kind": "click", "point": [.5, .5], "button": "left"})
        env.act(click)
        assert source.take_release_receipt().action == click
        env.act(ExtendedAction.parse({"kind": "move", "point": [.5, .5]}))
        assert source.gate().idle and source.gate().input_generation == 2
        assert source.take_release_receipt() is None

    def test_failed_release_or_failed_allowlist_check_cannot_leave_receipt(self):
        env, source, _ = enabled_environment()
        env.act(Action("a"))
        env.user.SendInput.side_effect = [1, 0]
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            env.act(Action("a"))
        assert source.take_release_receipt() is None
        assert source.gate().stopped and source.gate().input_generation == 2
        env, source, _ = enabled_environment()
        with self.assertRaisesRegex(ValueError, "allowlist"):
            env.act(Action("q"))
        assert source.take_release_receipt() is None
        assert source.gate().stopped and source.gate().input_generation == 1
        env.user.SendInput.assert_not_called()

    def test_scope_and_stop_fail_closed_without_rebinding(self):
        for fault in ("revision", "profile", "geometry", "held", "stop"):
            with self.subTest(fault=fault):
                env, source, profile_scope = enabled_environment()
                env.act(Action("a"))
                if fault == "revision":
                    profile_scope[1] += 1
                elif fault == "profile":
                    profile_scope[0] = "d"*64
                elif fault == "geometry":
                    env._client_geometry.return_value = (0, 0, 200, 200)
                elif fault == "held":
                    env.user.GetAsyncKeyState.return_value = 0x8000
                else:
                    env._check.side_effect = InterruptedError("operator stop")
                assert source.take_release_receipt() is None and source.gate().stopped
                # Restoring current metadata must not restore sampling authority.
                profile_scope[:] = ["a"*64, 3]
                env._client_geometry.return_value = env._geometry
                env._check.side_effect = None
                env.user.GetAsyncKeyState.return_value = 0
                with self.assertRaisesRegex(RuntimeError, "scope is stopped"):
                    env.act(Action("a"))
                assert env.user.SendInput.call_count == 2

    def test_wrong_thread_has_no_gate_or_action_authority(self):
        env, source, _ = enabled_environment()
        errors = []

        def background():
            for callback in (source.gate, lambda: env.act(Action("a"))):
                try:
                    callback()
                except RuntimeError as err:
                    errors.append(str(err))

        worker = threading.Thread(target=background)
        worker.start()
        worker.join(timeout=2)
        assert len(errors) == 2 and all("owner thread" in err for err in errors)
        assert source.gate().input_generation == 0
        env.user.SendInput.assert_not_called()

    def test_sampler_consumes_real_broker_generation_release_and_passive_idle(self):
        env, source, _ = enabled_environment()
        now = [20.0]
        source._clock = lambda: now[0]
        png = Observation.from_image(Image.new("RGB", (20, 20), "red"))
        after = Observation.from_image(Image.new("RGB", (20, 20), "green"))
        moved = [False]

        def advance(duration):
            now[0] += duration

        def observe():
            stamp = now[0]
            advance(.002)
            return replace(after if moved[0] else png, captured_at=stamp, geometry=env._geometry)

        def send(*args):
            advance(.006)
            moved[0] = True
            return 1

        env.user.SendInput.side_effect = send
        sampler = PairedSampler(observe, source.gate, opt_in=True, clock=lambda: now[0], wait=advance)
        schedule = Schedule((70, 125))
        start = sampler.anchor(source.scope, "b"*64)
        env.act(Action("a"))
        active = sampler.active(start, schedule, source.take_release_receipt())
        moved[0] = False  # Restore an independent, same-context fixture.
        passive = sampler.passive(sampler.anchor(source.scope, "b"*64), schedule, sham_release_ms=14)
        assert match_windows(active, passive) == (active, passive)
        assert len(active.samples) == 2 and all(s.frame == after.digest for s in active.samples)
        assert len(passive.samples) == 2 and all(s.frame == png.digest for s in passive.samples)
        assert env.user.SendInput.call_count == 2 and source.gate().input_generation == 1
