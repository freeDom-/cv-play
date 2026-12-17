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
        # The offsets mirror the settled-control ledger's bounded schedule.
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
    captured_at: float
    ready_at: float
    observation: Observation = field(repr=False)
    sampler: object = field(repr=False, compare=False)


@dataclass(frozen=True)
class TimedSample:
    frame: str
    captured_at: float
    elapsed_ms: float
    observation: Observation = field(repr=False)


@dataclass(frozen=True)
class Window:
    arm: str
    anchor: Anchor
    schedule: Schedule
    generation: int
    started_at: float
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
        self._check(scope, generation)
        now = self._now()
        if (type(obs) is not Observation or type(obs.png) is not bytes
                or not 1 <= len(obs.png) <= MAX_FRAME_BYTES or obs.geometry != scope.geometry
                or not _stamp(obs.captured_at) or not started <= obs.captured_at <= now
                or now-started > _MAX_CAPTURE_AGE):
            raise SamplingAborted("Observation is stale or outside the verified geometry")
        return obs, now

    def anchor(self, scope, history):
        """Take a fresh pre-trial frame while the trusted broker is idle."""
        if type(scope) is not SamplingScope or not _valid(history, _HEX):
            raise ValueError("Expected a verified sampling scope and exact history")
        state = self._check(scope)
        obs, ready = self._observe_checked(scope, state.input_generation)
        return Anchor(state, history, obs.digest, obs.captured_at, ready, obs, self._identity)

    def passive(self, anchor, schedule):
        """Open an explicit no-action window at the same idle input generation."""
        self._arguments(anchor, schedule)
        scope, generation = anchor.gate.scope, anchor.gate.input_generation
        self._check(scope, generation)
        start = self._now()
        if not anchor.ready_at <= start <= anchor.ready_at+_MAX_ANCHOR_AGE:
            raise SamplingAborted("Passive anchor is no longer fresh")
        return self._sample(anchor, schedule, start, generation, release=None)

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

    def _sample(self, anchor, schedule, start, generation, release):
        scope = anchor.gate.scope
        samples = []
        previous = start
        remaining_bytes = _MAX_WINDOW_BYTES-len(anchor.observation.png)
        for offset in schedule.offsets_ms:
            due = start+offset/1000
            latest = due+schedule.tolerance_ms/1000
            while True:
                self._check(scope, generation)
                now = self._now()
                if now > latest+_EPSILON:
                    raise SamplingAborted("Missed control sample deadline")
                if now >= due:
                    break
                self._wait(min(_POLL, due-now))
                if self._now() <= now:
                    raise SamplingAborted("Sampling clock did not advance")
            obs, _ = self._observe_checked(scope, generation)
            captured = obs.captured_at
            if not due <= captured <= latest+_EPSILON or captured <= previous:
                raise SamplingAborted("Capture timestamp missed its scheduled window")
            remaining_bytes -= len(obs.png)
            if remaining_bytes < 0:
                raise SamplingAborted("Control sampling frame budget exceeded")
            samples.append(TimedSample(obs.digest, captured, (captured-start)*1000, obs))
            previous = captured
        self._check(scope, generation)
        completed = self._now()
        return Window("active" if release is not None else "passive", anchor, schedule,
                      generation, start, completed, tuple(samples), release)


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
    first, second = sorted((active, passive), key=lambda w: w.anchor.captured_at)
    if first.completed_at >= second.anchor.captured_at:
        raise ValueError("Control windows must use separate, non-overlapping observations")
    if (len(active.samples) != len(active.schedule.offsets_ms)
            or len(passive.samples) != len(passive.schedule.offsets_ms)
            or first.generation > second.anchor.gate.input_generation
            or any(abs(a.elapsed_ms-b.elapsed_ms) > active.schedule.tolerance_ms+_EPSILON
                   for a, b in zip(active.samples, passive.samples))):
        raise ValueError("Control windows do not match in input generation or elapsed time")
    return active, passive
