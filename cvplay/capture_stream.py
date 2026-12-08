"""Bounded observation-only streaming; never transfers input authority."""
from dataclasses import dataclass
import math
import threading
import time

from .core import MAX_FRAME_BYTES, Observation


@dataclass(frozen=True)
class Frame:
    sequence: int
    observation: Observation
    digest: str
    published_at: float


class LatestFrame:
    """Single-slot mailbox. Slow readers skip old frames rather than queueing.

    Identical captures refresh timestamps and sequence; digest equality is
    diagnostic, never permission to reuse a decision on an old observation.
    """
    def __init__(self):
        self._condition = threading.Condition()
        self._frame = None
        self._closed = False
        self._failure = None
        self._duplicates = 0
        self._discarded = False

    def publish(self, observation):
        if (not isinstance(observation, Observation) or
                type(observation.png) is not bytes or
                not 0 < len(observation.png) <= MAX_FRAME_BYTES or
                type(observation.captured_at) not in (int, float) or
                not math.isfinite(observation.captured_at) or observation.captured_at < 0):
            raise ValueError("Invalid streamed observation")
        digest = observation.digest
        with self._condition:
            now = time.monotonic()
            if self._closed:
                raise RuntimeError("Frame mailbox closed")
            previous = self._frame
            if (observation.captured_at > now or
                    (previous and observation.captured_at < previous.observation.captured_at)):
                raise ValueError("Invalid capture timestamp order")
            if previous and digest == previous.digest and observation.geometry == previous.observation.geometry:
                self._duplicates += 1
            self._frame = Frame(1 if previous is None else previous.sequence + 1,
                                observation, digest, now)
            self._condition.notify_all()
            return self._frame

    def close(self, failure=None):
        with self._condition:
            if not self._closed:
                self._closed = True
                self._failure = failure
                self._condition.notify_all()

    def discard(self):
        """Latch cancellation for consumers without hiding a later worker failure."""
        with self._condition:
            self._discarded = True
            self._condition.notify_all()

    def read(self, after=0, *, timeout=0.1, max_age_ms=1000):
        """Return a newer fresh frame, or None on timeout/normal closure."""
        if (type(after) is not int or after < 0 or
                type(timeout) not in (float, int) or not 0 <= timeout <= 5 or
                type(max_age_ms) is not int or not 1 <= max_age_ms <= 5000):
            raise ValueError("Invalid frame read limits")
        deadline = time.monotonic() + timeout
        with self._condition:
            while True:
                if self._failure is not None:
                    raise RuntimeError("Capture worker failed") from self._failure
                if self._discarded:
                    return None
                frame = self._frame
                now = time.monotonic()
                if (frame is not None and frame.sequence > after and
                        0 <= now - frame.observation.captured_at <= max_age_ms / 1000):
                    return frame
                remaining = deadline - now
                if self._closed or remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def stats(self):
        with self._condition:
            return dict(captures=0 if self._frame is None else self._frame.sequence,
                        duplicate_frames=self._duplicates, retained_frames=int(self._frame is not None),
                        closed=self._closed, failed=self._failure is not None)


class CaptureStream:
    """Construct, observe and close a capture source on one worker thread.

    The factory is trusted and must return an observation-only or offline source.
    Do not share a live input adapter with this worker. Python cannot interrupt
    a blocked native capture; stop reports a timeout instead of claiming closure.
    """
    def __init__(self, factory, *, interval_ms=50, max_frames=200, seconds=10):
        if (not callable(factory) or type(interval_ms) is not int or not 10 <= interval_ms <= 1000 or
                type(max_frames) is not int or not 1 <= max_frames <= 2000 or
                type(seconds) not in (int, float) or not .1 <= seconds <= 120):
            raise ValueError("Invalid capture stream limits")
        self._factory = factory
        self._interval = interval_ms / 1000
        self._max_frames = max_frames
        self._seconds = seconds
        self.frames = LatestFrame()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._capture_count = 0
        self._capture_total = 0.0
        self._capture_max = 0.0

    def start(self):
        with self._lock:
            if self._thread is not None or self._stop.is_set():
                raise RuntimeError("Capture stream is single use")
            self._thread = threading.Thread(target=self._run, name="cv-play-capture", daemon=True)
            self._thread.start()
        return self

    def _run(self):
        source = None
        failure = None
        try:
            deadline = time.monotonic() + self._seconds
            source = self._factory()
            for index in range(self._max_frames):
                before = time.monotonic()
                if self._stop.is_set() or before >= deadline:
                    break
                observation = source.observe()
                elapsed = time.monotonic() - before
                if self._stop.is_set() or time.monotonic() >= deadline:
                    break
                self.frames.publish(observation)
                with self._lock:
                    self._capture_count += 1
                    self._capture_total += elapsed
                    self._capture_max = max(self._capture_max, elapsed)
                if index + 1 < self._max_frames:
                    self._stop.wait(max(0, min(self._interval - elapsed, deadline - time.monotonic())))
        except BaseException as exc:
            failure = exc
        finally:
            if source is not None:
                try:
                    source.close()
                except BaseException as exc:
                    if failure is None:
                        failure = exc
            self.frames.close(failure)

    def stop(self, timeout=2):
        if type(timeout) not in (int, float) or not 0 <= timeout <= 5:
            raise ValueError("Invalid shutdown timeout")
        with self._lock:
            self._stop.set()
            self.frames.discard()
            thread = self._thread
        if thread is None:
            self.frames.close()
        else:
            thread.join(timeout)
            if thread.is_alive():
                raise TimeoutError("Capture worker did not stop; source may still be open")

    def stats(self):
        with self._lock:
            count = self._capture_count
            latency = None if not count else dict(mean=self._capture_total * 1000 / count,
                                                   maximum=self._capture_max * 1000)
        return self.frames.stats() | dict(capture_ms=latency)


def capture_demo(*, interval_ms=50, max_frames=20, seconds=10, consumer_ms=0):
    """Measure a real clock-driven fixture without dispatching any actions."""
    from .realtime_game import RealtimeHurdles
    if type(consumer_ms) is not int or not 0 <= consumer_ms <= 1000:
        raise ValueError("Invalid consumer delay")
    stream = CaptureStream(RealtimeHurdles, interval_ms=interval_ms,
                           max_frames=max_frames, seconds=seconds)
    started = time.monotonic()
    consumed = sequence = skipped = 0
    age_sum = age_max = 0.0
    stream.start()
    try:
        while True:
            frame = stream.frames.read(sequence, timeout=.1)
            if frame is None:
                if stream.frames.stats()["closed"]:
                    break
                if time.monotonic() - started > seconds + 2:
                    raise TimeoutError("Capture source did not finish")
                continue
            age = (time.monotonic() - frame.observation.captured_at) * 1000
            skipped += frame.sequence - sequence - 1
            sequence = frame.sequence
            consumed += 1
            age_sum += age
            age_max = max(age_max, age)
            if consumer_ms:
                time.sleep(consumer_ms / 1000)
    finally:
        stream.stop()
    elapsed = time.monotonic() - started
    stats = stream.stats()
    if stats["failed"]:
        raise RuntimeError("Capture worker failed")
    return stats | dict(consumed=consumed, skipped=skipped,
                        unconsumed_tail=stats["captures"]-sequence,
                        elapsed_seconds=elapsed, captures_per_second=stats["captures"]/elapsed,
                        consumer_age_ms=None if not consumed else dict(mean=age_sum/consumed, maximum=age_max),
                        actions=0, model_calls=0)
