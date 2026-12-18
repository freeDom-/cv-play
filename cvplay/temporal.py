"""Bounded observation histories and descriptive action/visual associations."""
from collections import Counter, deque
from dataclasses import dataclass
from io import BytesIO
import json
import math
import re
from pathlib import Path

from PIL import Image

from .core import MAX_FRAME_BYTES, Observation
from .perception import LocalPerception, Scene

MAX_HISTORY = 128
MAX_EVENTS = 8192
MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_DATA_BYTES = 128 * 1024 * 1024
MAX_STEPS = 256
ID = re.compile(r"[0-9a-f]{32}")
FRAME = re.compile(r"[0-9a-f]{64}\.png")


def _time(value):
    if type(value) not in (int, float) or not 0 <= value <= 10**12 or not math.isfinite(value):
        raise ValueError("Invalid temporal timestamp")
    return float(value)


@dataclass(frozen=True)
class Sample:
    elapsed: float
    scene: Scene


def _unique(scene):
    counts = Counter((obj.label, obj.color) for obj in scene.objects)
    return {(obj.label, obj.color): obj for obj in scene.objects
            if obj.confidence >= .5 and counts[(obj.label, obj.color)] == 1}


def changes(before, after, *, motion_threshold=.035):
    """Match only unique confident descriptors; unmatched objects are uncertain."""
    if before.backend != after.backend:
        raise ValueError("Cannot compare different perception backends")
    if type(motion_threshold) not in (int, float) or not .001 <= motion_threshold <= .5:
        raise ValueError("Invalid movement threshold")
    a, b = _unique(before), _unique(after)
    moved = []
    for key in a.keys() & b.keys():
        old, new = a[key], b[key]
        if abs(old.area - new.area) > .08:
            continue
        dx, dy = new.point[0] - old.point[0], new.point[1] - old.point[1]
        if math.hypot(dx, dy) >= motion_threshold:
            moved.append(dict(label=old.label, color=old.color, delta=[round(dx, 6), round(dy, 6)]))
    moved.sort(key=lambda m: (m["label"], m["color"] or ()))
    return dict(frame_changed=before.frame != after.frame, moved=moved,
                new_descriptors=len(b.keys()-a.keys()), lost_descriptors=len(a.keys()-b.keys()),
                uncertain_before=len(before.objects)-len(a), uncertain_after=len(after.objects)-len(b))


class ObservationHistory:
    """A rolling scene history; motion is descriptive, not causal evidence."""
    def __init__(self, limit=MAX_HISTORY):
        if type(limit) is not int or not 2 <= limit <= MAX_HISTORY:
            raise ValueError("Invalid history limit")
        self._samples = deque(maxlen=limit)

    @property
    def samples(self):
        return tuple(self._samples)

    def append(self, elapsed, scene):
        elapsed = _time(elapsed)
        if not isinstance(scene, Scene):
            raise ValueError("Expected validated scene")
        previous = self._samples[-1] if self._samples else None
        if previous and elapsed < previous.elapsed:
            raise ValueError("Observation timestamps out of order")
        delta = changes(previous.scene, scene) if previous else None
        self._samples.append(Sample(elapsed, scene))
        return delta


def describe_effect(before, samples):
    """Summarize changes relative to the action's preceding frame.

    A change that disappears in the sampled window is transient, not proof of
    animation. A delayed or persistent change is not proof of causation.
    """
    if not isinstance(samples, (list, tuple)) or not 1 <= len(samples) <= 5:
        raise ValueError("Expected one immediate and up to four passive samples")
    diffs = [changes(before, sample) for sample in samples]
    changed = [d["frame_changed"] for d in diffs]
    if not any(changed):
        status = "unchanged"
    elif not changed[-1]:
        status = "transient"
    elif not changed[0]:
        status = "delayed"
    elif all(changed):
        status = "changed_through_window"
    else:
        status = "intermittent"
    return dict(status=status, samples=diffs, causal=False)


def _events_from_stream(fp, *, on_event=None, object_pairs_hook=None):
    consumed = 0
    for index in range(MAX_EVENTS+1):
        line = fp.readline(min(256*1024, MAX_LOG_BYTES-consumed)+1)
        if not line:
            return
        consumed += len(line)
        if index == MAX_EVENTS or consumed > MAX_LOG_BYTES or len(line) > 256*1024:
            raise ValueError("Temporal recording exceeds event budget")
        if on_event is not None:
            on_event()
        event = json.loads(line, object_pairs_hook=object_pairs_hook)
        if not isinstance(event, dict) or not isinstance(event.get("event"), str):
            raise ValueError("Invalid temporal event")
        yield event


def _events(path, *, object_pairs_hook=None):
    with path.open("rb") as fp:
        yield from _events_from_stream(fp, object_pairs_hook=object_pairs_hook)


def _unique_timing_fields(pairs):
    """Reject duplicate reserved metadata, without altering legacy keys."""
    event = {}
    for key, value in pairs:
        if key in ("host_call_clock", "host_call_intervals_us", "host_call_timing_eligible") and key in event:
            raise ValueError("Invalid host-call timing")
        event[key] = value
    return event


def analyze_temporal(root, session):
    """Read verified recording frames locally; never mutate source profile."""
    if not isinstance(session, str) or not ID.fullmatch(session):
        raise ValueError("Invalid session identifier")
    directory = Path(root) / "sessions" / session
    detector = LocalPerception()
    history = ObservationHistory()
    budget = MAX_DATA_BYTES
    cache = {}

    def scene(name):
        nonlocal budget
        if not isinstance(name, str) or not FRAME.fullmatch(name):
            raise ValueError("Invalid recorded frame name")
        if name not in cache:
            path = directory / name
            limit = min(MAX_FRAME_BYTES, budget)
            with path.open("rb") as fp:
                data = fp.read(limit+1)
            if len(data) > limit:
                raise ValueError("Temporal recording exceeds frame byte budget")
            budget -= len(data)
            obs = Observation(data, 0)
            if obs.digest + ".png" != name:
                raise ValueError("Temporal recording frame hash mismatch")
            with Image.open(BytesIO(data)) as im:
                if im.format != "PNG" or not 1 <= im.width <= 1280 or not 1 <= im.height <= 960:
                    raise ValueError("Invalid recorded image")
            cache[name] = detector.perceive(obs)
        return cache[name]

    rows = []
    pending = None
    active = None
    last_elapsed = -1
    last_kind = None
    initialized = False
    terminal = False
    ended = False
    host_clock = None
    host_limit_us = None
    host_timings = {}
    last_host_offset = -1
    interrupted = False
    host_timing_eligible = None

    def finish():
        nonlocal active
        if active is not None:
            row, before, samples = active
            row.update(describe_effect(before, samples))
            rows.append(row)
            active = None

    for event in _events(directory / "events.jsonl", object_pairs_hook=_unique_timing_fields):
        kind = event["event"]
        elapsed = _time(event.get("elapsed"))
        if elapsed < last_elapsed:
            raise ValueError("Recording timestamps out of order")
        last_elapsed, last_kind = elapsed, kind
        if ended:
            raise ValueError("Events after recording end")
        if kind in ("session_end", "session_error"):
            ended = True
            interrupted = (kind == "session_error" or event.get("watchdog_stop") is True or
                           event.get("stop") in ("cancelled", "interrupted"))
        if "host_call_clock" in event:
            from .host_call_timing import CLOCK
            seconds = event.get("seconds")
            if (kind != "configuration" or host_clock is not None or initialized or
                    event["host_call_clock"] != CLOCK or event.get("mode") != "hybrid" or
                    event.get("session_mode") != "explore" or type(seconds) not in (float, int) or
                    not .1 <= seconds <= 30):
                raise ValueError("Invalid host-call timing")
            host_clock = CLOCK
            host_limit_us = int(seconds*1_000_000)
        if "host_call_intervals_us" in event and (kind != "action_result" or host_clock is None):
            raise ValueError("Invalid host-call timing")
        if "host_call_timing_eligible" in event:
            eligible = event["host_call_timing_eligible"]
            if (kind != "session_end" or host_clock is None or host_timing_eligible is not None or
                    type(eligible) is not bool or type(event.get("watchdog_stop")) is not bool or
                    type(event.get("stop")) is not str):
                raise ValueError("Invalid host-call timing")
            host_timing_eligible = eligible
        if kind == "initial_observation":
            if initialized or pending is not None or rows:
                raise ValueError("Duplicate or misplaced initial observation")
            initialized = True
            terminal = event.get("terminal", False)
            if type(terminal) is not bool:
                raise ValueError("Invalid terminal flag")
            history.append(elapsed, scene(event["frame"]))
        elif kind == "action_request":
            finish()
            if not initialized or terminal or pending is not None or len(rows) >= MAX_STEPS:
                raise ValueError("Invalid or oversized temporal action sequence")
            if type(event.get("step")) is not int or event["step"] != len(rows):
                raise ValueError("Unexpected action step")
            if not isinstance(event.get("key"), str) or len(event["key"]) > 1024:
                raise ValueError("Invalid recorded action")
            pending = event
        elif kind == "action_result":
            if pending is None or type(event.get("step")) is not int or event["step"] != pending["step"]:
                raise ValueError("Unpaired action result")
            before = scene(pending["before"])
            after = scene(event["after"])
            history.append(pending["elapsed"], before)
            history.append(elapsed, after)
            source = event.get("reward_source", "native")
            if source not in ("native", "visual_proxy"):
                raise ValueError("Invalid recorded reward source")
            reward = event.get("reward")
            if reward is not None and (type(reward) not in (int,float) or
                                       not -1e100 <= reward <= 1e100):
                raise ValueError("Invalid recorded reward")
            terminal = event.get("terminal", False)
            if type(terminal) is not bool:
                raise ValueError("Invalid terminal flag")
            row = dict(step=pending["step"], key=pending["key"], reward=reward,
                       reward_source=source, terminal=terminal, request_elapsed=pending["elapsed"],
                       sample_elapsed=[elapsed-pending["elapsed"]])
            if "host_call_intervals_us" in event:
                from .host_call_timing import validate_brackets
                sampled = validate_brackets(event["host_call_intervals_us"])
                if sampled["recapture"][0] < last_host_offset or sampled["post_capture"][1] > host_limit_us:
                    raise ValueError("Invalid host-call timing")
                last_host_offset = sampled["post_capture"][1]
                host_timings[row["step"]] = sampled
            active = (row, before, [after])
            pending = None
        elif kind == "temporal_sample":
            if (active is None or terminal or type(event.get("step")) is not int or
                    event["step"] != active[0]["step"] or len(active[2]) >= 5):
                raise ValueError("Unpaired or oversized passive sample")
            after = scene(event["frame"])
            history.append(elapsed, after)
            active[2].append(after)
            active[0]["sample_elapsed"].append(elapsed-active[0]["request_elapsed"])
    finish()
    report = dict(schema_version=1, session=session, complete=initialized and last_kind == "session_end" and pending is None,
                  transitions=rows, counts=dict(Counter(row["status"] for row in rows)),
                  history_size=len(history.samples), frame_bytes=MAX_DATA_BYTES-budget,
                  causal=False, promotion=False)
    if host_clock is not None:
        if interrupted or not report["complete"] or host_timing_eligible is not True:
            host_timings.clear()
        for row in rows:
            sampled = host_timings.get(row["step"])
            if sampled is not None:
                row["host_call_intervals_us"] = sampled
                row["pre_return_to_dispatch_entry_us"] = sampled["dispatch"][0]-sampled["recapture"][1]
                row["dispatch_return_to_post_entry_us"] = sampled["post_capture"][0]-sampled["dispatch"][1]
        report["host_call_timing"] = dict(clock=host_clock, timed_transitions=len(host_timings),
            status="available" if host_timings else "unavailable", clock_attested=False,
            presentation_timing_verified=False, game_delivery_verified=False, causal=False)
    return report
