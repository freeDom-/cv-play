"""Bounded observation-only producer for paired contextual control evidence."""
from dataclasses import dataclass, field
import math
import re
import time

from .actions import ActionCapabilities, ExtendedAction
from .capture_region import region_geometry, validate_region
from .core import Action, MAX_FRAME_BYTES, Observation
from .native_backend import get_native_backend


_HEX = re.compile(r"[a-f0-9]{64}")
_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_MAX_CAPTURE_AGE = 0.125
_MAX_ANCHOR_AGE = 0.250
_MAX_ACTION_DURATION = 1.500
_POLL = 0.020
_MIN_SETTLE = 0.025
_EPSILON = 1e-8
_MAX_WINDOW_BYTES = 32 * 1024 * 1024


def _valid(value, pattern):
    return type(value) is str and pattern.fullmatch(value) is not None


def _stamp(value):
    return type(value) in (float, int) and 0 <= value <= 10**12 and math.isfinite(value)


class SamplingAborted(RuntimeError):
    """No complete window can be returned from this capture attempt."""


@dataclass(frozen=True)
class SamplingScope:
    environment: str
    game: str
    target: str
    profile: str
    revision: int
    encoder: str
    capabilities: ActionCapabilities
    geometry: tuple[int, int, int, int]
    region: tuple[float, float, float, float] | None = None

    def __post_init__(self):
        get_native_backend(self.environment)
        if (not _valid(self.target, _HEX) or not _valid(self.profile, _HEX)
                or not _valid(self.game, _ID) or not _valid(self.encoder, _ID)
                or type(self.revision) is not int or not 0 <= self.revision < 2**63
                or type(self.capabilities) is not ActionCapabilities):
            raise ValueError("Invalid control sampling scope")
        if (type(self.geometry) is not tuple or len(self.geometry) != 4
                or any(type(n) is not int or abs(n) > 10**6 for n in self.geometry)
                or self.geometry[2] <= self.geometry[0] or self.geometry[3] <= self.geometry[1]):
            raise ValueError("Invalid control sampling geometry")
        object.__setattr__(self, "region", validate_region(self.region))
        region_geometry(self.geometry, self.region)

    @property
    def capture_size(self):
        left, top, right, bottom = region_geometry(self.geometry, self.region)
        return right-left, bottom-top


@dataclass(frozen=True)
class ObservationGate:
    """Trusted scheduler snapshot, not an input authorization."""

    scope: SamplingScope
    input_generation: int
    idle: bool
    stopped: bool = False

    def __post_init__(self):
        if (type(self.scope) is not SamplingScope or type(self.input_generation) is not int
                or not 0 <= self.input_generation < 2**63 or type(self.idle) is not bool
                or type(self.stopped) is not bool):
            raise ValueError("Invalid control sampling gate")


@dataclass(frozen=True)
class Schedule:
    offsets_ms: tuple[int, ...]
    tolerance_ms: int = 20

    def __post_init__(self):
        # Offsets are measured from the pre-observation acquisition start.
        if (type(self.offsets_ms) is not tuple or not 2 <= len(self.offsets_ms) <= 8
                or any(type(n) is not int or not 25 <= n <= 5000 for n in self.offsets_ms)
                or any(a >= b for a, b in zip(self.offsets_ms, self.offsets_ms[1:]))
                or type(self.tolerance_ms) is not int or not 1 <= self.tolerance_ms <= 40
                or any(b-a <= self.tolerance_ms for a, b in zip(self.offsets_ms, self.offsets_ms[1:]))):
            raise ValueError("Invalid paired-control sampling schedule")


@dataclass(frozen=True)
class ReleaseReceipt:
    """Trusted broker's measured timestamps for a single finished action."""

    scope: SamplingScope
    input_generation: int
    action: Action | ExtendedAction
    started_at: float
    released_at: float


@dataclass(frozen=True)
class Anchor:
    gate: ObservationGate
    history: str
    frame: str
    capture_started_at: float
    capture_finished_at: float
    ready_at: float
    observation: Observation = field(repr=False)
    sampler: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class TimedSample:
    frame: str
    capture_started_at: float
    capture_finished_at: float
    elapsed_ms: float
    observation: Observation = field(repr=False)


@dataclass(frozen=True)
class Window:
    arm: str
    anchor: Anchor
    schedule: Schedule
    generation: int
    boundary_at: float
    completed_at: float
    samples: tuple[TimedSample, ...]
    release: ReleaseReceipt | None


class PairedSampler:
    """Use an already scoped, trusted capture source and broker snapshot.

    This class cannot capture outside the supplied callback and has no dispatch
    callback, stop reset, model, persistence or promotion path.
    """

    def __init__(self, observe, gate, *, opt_in=False, clock=time.monotonic, wait=time.sleep):
        if opt_in is not True:
            raise ValueError("Paired control sampling requires explicit opt-in")
        if not all(callable(func) for func in (observe, gate, clock, wait)):
            raise ValueError("Expected trusted sampling callbacks")
        self._observe, self._gate, self._clock, self._wait = observe, gate, clock, wait
        self._last = -1
        self._identity = object()

    def _now(self):
        value = self._clock()
        if not _stamp(value) or value < self._last:
            raise SamplingAborted("Sampling clock is invalid or went backwards")
        self._last = value
        return value

    def _check(self, scope, generation=None):
        state = self._gate()
        if type(state) is not ObservationGate or state.stopped or not state.idle:
            raise SamplingAborted("Capture stopped or broker not idle")
        if state.scope != scope:
            raise SamplingAborted("Capture scope or revision changed")
        if generation is not None and state.input_generation != generation:
            raise SamplingAborted("Input occurred outside the declared action")
        return state

    def _observe_checked(self, scope, generation):
        self._check(scope, generation)
        started = self._now()
        obs = self._observe()
        finished = self._now()
        self._check(scope, generation)
        now = self._now()
        if (type(obs) is not Observation or type(obs.png) is not bytes
                or not 1 <= len(obs.png) <= MAX_FRAME_BYTES or obs.geometry != scope.geometry
                or not _stamp(obs.captured_at) or not started <= obs.captured_at <= finished
                or now-started > _MAX_CAPTURE_AGE):
            raise SamplingAborted("Observation is stale or outside the verified geometry")
        return obs, started, finished, now

    def anchor(self, scope, history):
        """Take a fresh pre-trial frame while the trusted broker is idle."""
        if type(scope) is not SamplingScope or not _valid(history, _HEX):
            raise ValueError("Expected a verified sampling scope and exact history")
        state = self._check(scope)
        obs, started, finished, ready = self._observe_checked(scope, state.input_generation)
        return Anchor(state, history, obs.digest, started, finished, ready, obs, self._identity)

    def passive(self, anchor, schedule, *, sham_release_ms):
        """Wait without any dispatch through the declared sham release boundary."""
        self._arguments(anchor, schedule)
        if (type(sham_release_ms) not in (int, float)
                or not math.isfinite(sham_release_ms) or not 0 <= sham_release_ms <= 2000):
            raise ValueError("Invalid passive sham release timing")
        scope, generation = anchor.gate.scope, anchor.gate.input_generation
        self._check(scope, generation)
        started = self._now()
        due = anchor.capture_started_at+sham_release_ms/1000
        if not anchor.ready_at <= started <= anchor.ready_at+_MAX_ANCHOR_AGE or started > due+_EPSILON:
            raise SamplingAborted("Passive anchor or sham interval was missed")
        first_slot = anchor.capture_started_at+schedule.offsets_ms[0]/1000
        if due+_MIN_SETTLE > first_slot+_EPSILON:
            raise SamplingAborted("Sham release leaves insufficient settle time")
        boundary = self._wait_until(scope, generation, due,
                                    min(due+schedule.tolerance_ms/1000, first_slot-_MIN_SETTLE))
        return self._sample(anchor, schedule, boundary, generation, release=None)

    def active(self, anchor, schedule, receipt):
        """Observe after a separately authorized and released broker action."""
        self._arguments(anchor, schedule)
        scope = anchor.gate.scope
        expected = anchor.gate.input_generation+1
        if (type(receipt) is not ReleaseReceipt or receipt.scope != scope
                or type(receipt.input_generation) is not int or receipt.input_generation != expected
                or not _stamp(receipt.started_at) or not _stamp(receipt.released_at)):
            raise SamplingAborted("No matching verified action release")
        scope.capabilities.authorize(receipt.action)
        now = self._now()
        if (not anchor.ready_at <= receipt.started_at <= anchor.ready_at+_MAX_ANCHOR_AGE
                or not receipt.started_at <= receipt.released_at <= now
                or receipt.released_at-receipt.started_at > _MAX_ACTION_DURATION):
            raise SamplingAborted("Action release is stale or not time-aligned")
        return self._sample(anchor, schedule, receipt.released_at, expected, release=receipt)

    def _arguments(self, anchor, schedule):
        if (type(anchor) is not Anchor or type(schedule) is not Schedule
                or anchor.sampler is not self._identity):
            raise ValueError("Expected a pre-trial anchor and a bounded schedule")

    def _wait_until(self, scope, generation, due, latest):
        while True:
            self._check(scope, generation)
            now = self._now()
            if now > latest+_EPSILON:
                raise SamplingAborted("Missed control sample deadline")
            if now >= due:
                return now
            self._wait(min(_POLL, due-now))
            if self._now() <= now:
                raise SamplingAborted("Sampling clock did not advance")

    def _sample(self, anchor, schedule, boundary, generation, release):
        scope = anchor.gate.scope
        samples = []
        origin = anchor.capture_started_at
        previous = boundary
        remaining_bytes = _MAX_WINDOW_BYTES-len(anchor.observation.png)
        if boundary+_MIN_SETTLE > origin+schedule.offsets_ms[0]/1000+_EPSILON:
            raise SamplingAborted("Release leaves insufficient settle time")
        for offset in schedule.offsets_ms:
            due = origin+offset/1000
            latest = due+schedule.tolerance_ms/1000
            self._wait_until(scope, generation, due, latest)
            obs, started, finished, _ = self._observe_checked(scope, generation)
            if not due <= started <= finished <= latest+_EPSILON or started <= previous:
                raise SamplingAborted("Capture acquisition missed its scheduled window")
            remaining_bytes -= len(obs.png)
            if remaining_bytes < 0:
                raise SamplingAborted("Control sampling frame budget exceeded")
            samples.append(TimedSample(obs.digest, started, finished, (obs.captured_at-origin)*1000, obs))
            previous = finished
        self._check(scope, generation)
        completed = self._now()
        return Window("active" if release is not None else "passive", anchor, schedule,
                      generation, boundary, completed, tuple(samples), release)


def _elapsed_bracket(anchor, started, finished):
    return ((started-anchor.capture_finished_at)*1000, (finished-anchor.capture_started_at)*1000)


def _same_phase(left, right, tolerance):
    # The true pixel acquisition time is only known to be within its bracket.
    # Require a match for the furthest possible pair, not just the midpoints.
    return max(abs(left[0]-right[1]), abs(left[1]-right[0])) <= tolerance+_EPSILON


def match_windows(active, passive):
    """Return a descriptive pair only for separate, measured matching windows."""
    if (type(active) is not Window or type(passive) is not Window
            or active.arm != "active" or type(active.release) is not ReleaseReceipt
            or passive.arm != "passive" or passive.release is not None):
        raise ValueError("Expected one released action and one explicit passive window")
    if (active.anchor.sampler is not passive.anchor.sampler
            or active.anchor.gate.scope != passive.anchor.gate.scope
            or active.anchor.frame != passive.anchor.frame or active.anchor.history != passive.anchor.history
            or active.schedule != passive.schedule):
        raise ValueError("Control windows do not match in scope, context or schedule")
    first, second = sorted((active, passive), key=lambda w: w.anchor.capture_started_at)
    if first.completed_at > second.anchor.capture_started_at:
        raise ValueError("Control windows must use separate, non-overlapping observations")
    tolerance = active.schedule.tolerance_ms
    if (len(active.samples) != len(active.schedule.offsets_ms)
            or len(passive.samples) != len(passive.schedule.offsets_ms)
            or first.generation > second.anchor.gate.input_generation
            or not _same_phase(_elapsed_bracket(active.anchor, active.boundary_at, active.boundary_at),
                               _elapsed_bracket(passive.anchor, passive.boundary_at, passive.boundary_at),
                               tolerance)
            or any(not _same_phase(
                _elapsed_bracket(active.anchor, a.capture_started_at, a.capture_finished_at),
                _elapsed_bracket(passive.anchor, b.capture_started_at, b.capture_finished_at), tolerance)
                   for a, b in zip(active.samples, passive.samples))
            or any(not _same_phase(
                ((a.capture_started_at-active.boundary_at)*1000,
                 (a.capture_finished_at-active.boundary_at)*1000),
                ((b.capture_started_at-passive.boundary_at)*1000,
                 (b.capture_finished_at-passive.boundary_at)*1000), tolerance)
                   for a, b in zip(active.samples, passive.samples))):
        raise ValueError("Control windows do not match in input generation or elapsed time")
    return active, passive
