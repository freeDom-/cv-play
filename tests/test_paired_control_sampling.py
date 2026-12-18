from dataclasses import replace
import unittest
from unittest.mock import patch

from PIL import Image

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Action, Observation
from cvplay.paired_control_sampling import (
    ObservationGate, PairedSampler, ReleaseReceipt, SamplingAborted, SamplingScope,
    Schedule, match_windows,
)


def pixels(color):
    return Observation.from_image(Image.new("RGB", (20, 20), color)).png


class Clock:
    def __init__(self):
        self.now = 12.0
        self.on_wait = None

    def __call__(self):
        return self.now

    def step(self, seconds):
        self.now += seconds
        if self.on_wait is not None:
            action, self.on_wait = self.on_wait, None
            action()


class Source:
    def __init__(self):
        self.clock = Clock()
        self.scope = SamplingScope("windows", "fixture", "a"*64, "b"*64, 4, "png-v1",
                                   ActionCapabilities(("a",), ("hold",)), (5, 5, 25, 25))
        self.state = ObservationGate(self.scope, 8, True)
        self.before = pixels("red")
        self.after = pixels("green")
        self.changed = False
        self.lag = 0.002
        self.on_observe = None
        self.sampler = PairedSampler(self.observe, self.gate, opt_in=True,
                                     clock=self.clock, wait=self.clock.step)
        self.schedule = Schedule((125, 185))
        self.history = "c"*64

    def gate(self):
        return self.state

    def observe(self):
        if self.on_observe is not None:
            return self.on_observe()
        self.clock.step(self.lag)
        return Observation(self.after if self.changed else self.before, self.clock.now,
                           self.state.scope.geometry)

    def anchor(self):
        return self.sampler.anchor(self.scope, self.history)

    def dispatch_outside_sampler(self, key="a", duration=.03):
        started = self.clock.now
        self.clock.step(duration)
        self.state = replace(self.state, input_generation=self.state.input_generation+1)
        self.changed = True
        action = Action(key) if duration <= .03 else ExtendedAction("hold", keys=(key,), duration_ms=round(duration*1000))
        return ReleaseReceipt(self.scope, self.state.input_generation, action, started, self.clock.now)


class TestPairedControlSampling(unittest.TestCase):
    def test_explicit_opt_in_and_bounded_schedule(self):
        src = Source()
        with self.assertRaisesRegex(ValueError, "opt-in"):
            PairedSampler(src.observe, src.gate)
        for offsets in ((0, 60), (50, 50), (100, 5010), (50, 60), [50, 100]):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                Schedule(offsets)
        with self.assertRaises(ValueError):
            Schedule((50, 100), tolerance_ms=41)

    def test_separate_arms_use_measured_capture_times(self):
        src = Source()
        passive = src.sampler.passive(src.anchor(), src.schedule, sham_release_ms=32)
        assert not src.changed and src.state.input_generation == 8
        anchor = src.anchor()
        receipt = src.dispatch_outside_sampler()
        src.lag = .007
        active = src.sampler.active(anchor, src.schedule, receipt)
        assert match_windows(active, passive) == (active, passive)
        assert all(t.frame == passive.anchor.frame for t in passive.samples)
        assert all(t.frame != active.anchor.frame for t in active.samples)
        assert passive.boundary_at != active.boundary_at
        assert active.boundary_at == receipt.released_at
        assert [round(t.elapsed_ms) for t in passive.samples] == [127, 187]
        assert [round(t.elapsed_ms) for t in active.samples] == [132, 192]
        assert all(t.frame == t.observation.digest for t in active.samples)

    def test_passive_interrupts_for_input_scope_and_stop_while_waiting(self):
        for changed, reason in (
            ({"input_generation": 9}, "Input occurred"),
            ({"stopped": True}, "stopped"),
            ({"idle": False}, "not idle"),
        ):
            with self.subTest(changed=changed):
                src = Source()
                anchor = src.anchor()
                src.clock.on_wait = lambda: setattr(src, "state", replace(src.state, **changed))
                with self.assertRaisesRegex(SamplingAborted, reason):
                    src.sampler.passive(anchor, src.schedule, sham_release_ms=32)
        src = Source()
        anchor = src.anchor()
        src.clock.on_wait = lambda: setattr(src, "state", replace(src.state, scope=replace(src.scope, revision=5)))
        with self.assertRaisesRegex(SamplingAborted, "scope or revision"):
            src.sampler.passive(anchor, src.schedule, sham_release_ms=32)

    def test_mid_capture_change_cannot_release_partial_window(self):
        src = Source()
        anchor = src.anchor()

        def during_capture():
            src.state = replace(src.state, scope=replace(src.scope, target="d"*64))
            return Observation(src.before, src.clock.now, src.scope.geometry)

        src.on_observe = during_capture
        with self.assertRaisesRegex(SamplingAborted, "scope or revision"):
            src.sampler.passive(anchor, src.schedule, sham_release_ms=32)

    def test_stale_frame_or_wrong_geometry_aborts(self):
        for delta, geometry in ((-.001, (5, 5, 25, 25)), (.001, (5, 5, 26, 25))):
            with self.subTest(delta=delta, geometry=geometry):
                src = Source()
                anchor = src.anchor()

                def capture():
                    stamp = src.clock.now+delta
                    src.clock.step(.02)
                    return Observation(src.before, stamp, geometry)

                src.on_observe = capture
                with self.assertRaisesRegex(SamplingAborted, "stale or outside"):
                    src.sampler.passive(anchor, src.schedule, sham_release_ms=32)

    def test_missed_deadline_and_frozen_clock_aborts(self):
        src = Source()
        anchor = src.anchor()
        src.lag = .030
        with self.assertRaisesRegex(SamplingAborted, "missed its scheduled"):
            src.sampler.passive(anchor, src.schedule, sham_release_ms=32)
        src = Source()
        sampler = PairedSampler(src.observe, src.gate, opt_in=True,
                                clock=src.clock, wait=lambda _: None)
        with self.assertRaisesRegex(SamplingAborted, "did not advance"):
            sampler.passive(sampler.anchor(src.scope, src.history), src.schedule, sham_release_ms=32)

    def test_active_requires_fresh_authorized_release_and_exact_generation(self):
        src = Source()
        anchor = src.anchor()
        receipt = src.dispatch_outside_sampler()
        with self.assertRaisesRegex(SamplingAborted, "No matching"):
            src.sampler.active(anchor, src.schedule, replace(receipt, input_generation=10))
        with self.assertRaisesRegex(SamplingAborted, "not time-aligned"):
            src.sampler.active(anchor, src.schedule, replace(receipt, started_at=anchor.ready_at-1))
        with self.assertRaisesRegex(ValueError, "allowlist"):
            src.sampler.active(anchor, src.schedule, replace(receipt, action=Action("s")))
        src.state = replace(src.state, input_generation=10)
        with self.assertRaisesRegex(SamplingAborted, "Input occurred"):
            src.sampler.active(anchor, src.schedule, receipt)

    def test_pair_refuses_shared_anchor_unknown_context_and_timing(self):
        src = Source()
        passive = src.sampler.passive(src.anchor(), src.schedule, sham_release_ms=32)
        anchor = src.anchor()
        active = src.sampler.active(anchor, src.schedule, src.dispatch_outside_sampler())
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            match_windows(replace(active, anchor=passive.anchor), passive)
        src = Source()
        passive = src.sampler.passive(src.anchor(), src.schedule, sham_release_ms=32)
        src.history = "d"*64
        anchor = src.anchor()
        active = src.sampler.active(anchor, src.schedule, src.dispatch_outside_sampler())
        with self.assertRaisesRegex(ValueError, "scope, context or schedule"):
            match_windows(active, passive)
        other = Source()
        with self.assertRaisesRegex(ValueError, "pre-trial anchor"):
            other.sampler.passive(anchor, other.schedule, sham_release_ms=32)

    def test_capture_size_is_native_crop_not_png_dimensions(self):
        src = Source()
        assert src.scope.capture_size == (20, 20)
        assert replace(src.scope, geometry=(0, 0, 1920, 1080), region=(.25, .25, .75, .75)).capture_size == (960, 540)

    def test_slow_capture_and_retained_frame_budget_abort(self):
        src = Source()
        anchor = src.anchor()
        src.lag = .2
        with self.assertRaisesRegex(SamplingAborted, "stale or outside"):
            src.sampler.passive(anchor, src.schedule, sham_release_ms=32)
        src = Source()
        anchor = src.anchor()
        with patch("cvplay.paired_control_sampling._MAX_WINDOW_BYTES", len(src.before)*2):
            with self.assertRaisesRegex(SamplingAborted, "frame budget"):
                src.sampler.passive(anchor, src.schedule, sham_release_ms=32)

    def test_long_hold_and_passive_visit_same_animation_phase(self):
        src = Source()
        schedule = Schedule((560, 620))
        animation_zero = src.clock.now

        def animated():
            stamp = src.clock.now
            src.clock.step(.002)
            return Observation(src.after if stamp-animation_zero >= .3 else src.before,
                               stamp, src.scope.geometry)

        src.on_observe = animated
        anchor = src.anchor()
        receipt = src.dispatch_outside_sampler(duration=.5)
        active = src.sampler.active(anchor, schedule, receipt)
        animation_zero = src.clock.now
        baseline = src.anchor()
        unmatched = src.sampler.passive(baseline, schedule, sham_release_ms=30)
        with self.assertRaisesRegex(ValueError, "elapsed time"):
            match_windows(active, unmatched)
        animation_zero = src.clock.now
        baseline = src.anchor()
        matched = src.sampler.passive(baseline, schedule, sham_release_ms=502)
        assert match_windows(active, matched) == (active, matched)
        assert [s.frame for s in active.samples] == [s.frame for s in matched.samples]
        assert [round(s.elapsed_ms) for s in matched.samples] == [560, 620]

    def test_native_pre_grab_timestamp_does_not_hide_slow_acquisition(self):
        src = Source()
        anchor = src.anchor()

        def slow_native_grab():
            stamp = src.clock.now
            src.clock.step(.100)
            return Observation(src.before, stamp, src.scope.geometry)

        src.on_observe = slow_native_grab
        with self.assertRaisesRegex(SamplingAborted, "acquisition missed"):
            src.sampler.passive(anchor, src.schedule, sham_release_ms=32)

    def test_release_relative_drift_cannot_compose_two_tolerances(self):
        src = Source()
        passive = src.sampler.passive(src.anchor(), src.schedule, sham_release_ms=47)
        anchor = src.anchor()
        receipt = src.dispatch_outside_sampler()

        def jitter(duration):
            src.clock.step(duration)
            elapsed = src.clock.now-anchor.capture_started_at
            if any(abs(elapsed-value/1000) < 1e-8 for value in src.schedule.offsets_ms):
                src.clock.step(.015)

        src.sampler._wait = jitter
        active = src.sampler.active(anchor, src.schedule, receipt)
        # Each anchor-relative sample and boundary independently differs by
        # only 15ms, but their opposite drift shifts post-release samples 30ms.
        with self.assertRaisesRegex(ValueError, "elapsed time"):
            match_windows(active, passive)
