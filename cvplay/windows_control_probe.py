"""One opt-in control pair on an existing authorized Windows exploration run."""
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import re
import time

from .actions import action_dict
from .paired_control_sampling import PairedSampler, SamplingAborted, Schedule, match_windows
from .storage import canonical


@dataclass(frozen=True)
class WindowsControlProbe:
    game: str
    schedule: Schedule
    sham_release_ms: int

    def __post_init__(self):
        if (type(self.game) is not str or re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", self.game) is None
                or type(self.schedule) is not Schedule or self.schedule.offsets_ms[-1] > 750
                or type(self.sham_release_ms) is not int or not 1 <= self.sham_release_ms <= 300
                or self.sham_release_ms+25 > self.schedule.offsets_ms[0]):
            raise ValueError("Invalid bounded Windows paired-control probe")


class FirstWindowsControlProbe:
    """Collect descriptive evidence without ever invoking or authorizing input."""

    def __init__(self, env, profile, config):
        self._env = env
        self._profile = profile
        self._config = config
        self._source = self._sampler = self._stopping = None
        self._anchor = self._passive = self._pair = None
        self._admission = self._written_step = self._deadline = None
        self.status = "not_attempted"

    def _gate(self):
        if self._stopping():
            raise SamplingAborted("Paired control probe stopped or exceeded the session deadline")
        return self._source.gate()

    @contextmanager
    def check_dispatch(self, admission):
        self._admission = admission
        try:
            yield
        finally:
            self._admission = None

    def _check_new_input(self):
        if self._admission is not None:
            self._admission()
        elif self._stopping():
            raise SamplingAborted("Paired control probe authorization expired")

    def prepare(self, before, lineage, stopping, deadline):
        """Collect passive first, then acquire the exact existing action anchor."""
        if self.status != "not_attempted":
            raise RuntimeError("The paired-control probe is single use")
        self.status = "not_collected"
        if type(lineage) is not str or re.fullmatch(r"[a-f0-9]{64}", lineage) is None:
            raise SamplingAborted("Missing exact initial observation lineage")
        self._stopping, self._deadline = stopping, deadline
        if stopping():
            raise SamplingAborted("Paired control probe stopped before binding")
        profile_path = self._profile.root.resolve()
        profile_id = sha256(str(profile_path).encode("utf-8")).hexdigest()

        def current_profile_scope():
            # This worker has one immutable authority/configuration revision.
            # Recheck the existing profile backend; all native guards still apply.
            if stopping() or self._profile.root.resolve() != profile_path:
                raise SamplingAborted("Paired control probe authorization expired")
            self._profile.check_environment("windows")
            if stopping():
                raise SamplingAborted("Paired control probe authorization expired")
            return profile_id, 0

        self._source = self._env.bind_control_receipts(game=self._config.game, profile=profile_id,
                                                      revision=0, current_profile_scope=current_profile_scope,
                                                      before_new_input=self._check_new_input, opt_in=True)
        self._sampler = PairedSampler(self._env.observe, self._gate, opt_in=True,
                                      clock=time.monotonic, wait=time.sleep)
        context = sha256(canonical(("windows-first-local-action-v1", lineage)).encode()).hexdigest()
        passive_anchor = self._sampler.anchor(self._source.scope, context)
        if passive_anchor.gate.input_generation != 0 or passive_anchor.frame != before.digest:
            raise SamplingAborted("First passive anchor differs from the authorized view")
        self._passive = self._sampler.passive(passive_anchor, self._config.schedule,
                                             sham_release_ms=self._config.sham_release_ms)
        self._anchor = self._sampler.anchor(self._source.scope, context)
        if self._anchor.gate.input_generation != 0 or self._anchor.frame != before.digest:
            raise SamplingAborted("Action anchor changed after the passive window")
        return self._anchor.observation

    def verify_before_dispatch(self):
        gate = self._gate()
        if (not gate.idle or gate.stopped or gate.scope != self._anchor.gate.scope
                or gate.input_generation != self._passive.generation):
            raise SamplingAborted("Paired control scope or input changed before dispatch")

    def finish(self, action):
        """Consume the exact single release from the normal scheduler action."""
        self._gate()
        release = self._source.take_release_receipt()
        if release is None or release.action != action:
            raise SamplingAborted("No matching existing broker release for the paired sample")
        active = self._sampler.active(self._anchor, self._config.schedule, release)
        try:
            self._pair = match_windows(active, self._passive)
        except ValueError as exc:
            raise SamplingAborted("Control windows did not match in time and context") from exc

    def record(self, recording, step):
        """Append one tentative pair after the normal action_result exists."""
        if self._pair is None:
            return
        active, passive = self._pair

        def bounded(arm):
            origin = arm.anchor.capture_started_at

            def ms(when):
                return (when-origin)*1000

            return dict(
                input_generation=arm.generation, pre_frame=recording.frame(arm.anchor.observation),
                anchor_capture_ms=[0, ms(arm.anchor.capture_finished_at)],
                boundary_elapsed_ms=ms(arm.boundary_at),
                samples=[dict(frame=recording.frame(sample.observation), measured_ms=sample.elapsed_ms,
                              acquisition_ms=[ms(sample.capture_started_at), ms(sample.capture_finished_at)])
                         for sample in arm.samples],
            )

        try:
            current = self._gate()
            if not current.idle or current.stopped or current.input_generation != active.generation:
                return
            active_event, passive_event = bounded(active), bounded(passive)
            current = self._gate()
            if not current.idle or current.stopped or current.input_generation != active.generation:
                return
        except SamplingAborted:
            return
        scope = active.anchor.gate.scope
        recording.event(
            "paired_control_probe", version=1, session=recording.id, step=step,
            action=action_dict(active.release.action), anchor_history=active.anchor.history,
            scope=dict(environment=scope.environment, game=scope.game, profile=scope.profile, target=scope.target,
                       revision=scope.revision, encoder=scope.encoder, geometry=scope.geometry, region=scope.region,
                       capture_size=scope.capture_size, action_capabilities=scope.capabilities.describe()),
            offsets_ms=active.schedule.offsets_ms, tolerance_ms=active.schedule.tolerance_ms,
            sham_release_ms=self._config.sham_release_ms, active=active_event, passive=passive_event,
            broker_idle_only=True, operator_absence_verified=False, ledger_eligible=False,
            requires_successful_session_end=True,
        )
        self._written_step = step
        self.status = "recorded"
        self._pair = self._passive = self._anchor = None

    def check_recording_stop(self, recording, *, cancelled):
        reason = "cancelled" if cancelled else (
            "deadline" if self._deadline is not None and time.monotonic() >= self._deadline else None
        )
        if reason and self._written_step is not None and self.status == "recorded":
            self.status = "invalidated"
            recording.event("paired_control_probe_invalidated", version=1, session=recording.id,
                            step=self._written_step, reason=reason, ledger_eligible=False)
        return reason
