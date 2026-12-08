import threading
import time
from dataclasses import replace

import pytest
from PIL import Image

from cvplay.capture_stream import CaptureStream, LatestFrame, capture_demo
from cvplay.core import Observation


def observation():
    return Observation.from_image(Image.new("RGB", (4, 4), "red"))


def test_latest_slot_and_duplicate_freshness():
    slot = LatestFrame()
    obs = observation()
    first = slot.publish(obs)
    second = slot.publish(replace(obs, captured_at=time.monotonic()))
    assert second.sequence == 2 and second.digest == first.digest
    assert slot.read(0, timeout=0) == second
    assert slot.read(2, timeout=0) is None
    assert slot.stats()["retained_frames"] == 1
    assert slot.stats()["duplicate_frames"] == 1
    with pytest.raises(ValueError, match="timestamp"):
        slot.publish(replace(obs, captured_at=second.observation.captured_at-1))
    with pytest.raises(ValueError, match="timestamp"):
        slot.publish(replace(obs, captured_at=time.monotonic()+1))
    slot.close()
    with pytest.raises(RuntimeError, match="closed"):
        slot.publish(observation())


def test_stale_and_geometry():
    slot = LatestFrame()
    obs = replace(observation(), captured_at=time.monotonic()-2)
    slot.publish(obs)
    assert slot.read(timeout=0, max_age_ms=100) is None
    slot.publish(replace(obs, captured_at=time.monotonic(), geometry=(0, 0, 4, 4)))
    assert slot.stats()["duplicate_frames"] == 0
    assert slot.read(timeout=0).sequence == 2


def test_worker_owns_source_and_closes():
    calls = []
    class Source:
        def __init__(self):
            calls.append(("open", threading.get_ident()))
        def observe(self):
            calls.append(("capture", threading.get_ident()))
            return observation()
        def close(self):
            calls.append(("close", threading.get_ident()))
    stream = CaptureStream(Source, interval_ms=10, max_frames=3).start()
    seq = 0
    deadline = time.monotonic()+5
    while not stream.frames.stats()["closed"] and time.monotonic()<deadline:
        frame = stream.frames.read(seq, timeout=.1)
        if frame:
            seq = frame.sequence
    stream.stop()
    assert [kind for kind, _ in calls] == ["open", "capture", "capture", "capture", "close"]
    assert len({ident for _, ident in calls}) == 1
    assert calls[0][1] != threading.get_ident()
    assert stream.stats()["captures"] == 3
    assert stream.stats()["capture_ms"]["maximum"] >= 0
    with pytest.raises(RuntimeError, match="single use"):
        stream.start()


def test_failure_and_close_error_propagate():
    class Source:
        def observe(self):
            raise ValueError("capture failed")
        def close(self):
            pass
    stream = CaptureStream(Source).start()
    with pytest.raises(RuntimeError, match="worker failed") as info:
        stream.frames.read(timeout=2)
    assert isinstance(info.value.__cause__, ValueError)
    stream.stop()
    assert stream.stats()["failed"]
    class CloseFailure:
        def observe(self):
            return observation()
        def close(self):
            raise OSError("close failed")
    stream = CaptureStream(CloseFailure, max_frames=1).start()
    # Wait for the worker failure rather than assume the frame wins the race.
    deadline = time.monotonic()+5
    while not stream.frames.stats()["closed"] and time.monotonic()<deadline:
        time.sleep(.01)
    with pytest.raises(RuntimeError, match="worker failed"):
        stream.frames.read(timeout=0)
    stream.stop()


def test_blocked_capture_shutdown_is_not_reported_as_success():
    entered, release, closed = (threading.Event() for _ in range(3))
    class Source:
        def observe(self):
            entered.set()
            release.wait(5)
            return observation()
        def close(self):
            closed.set()
    stream = CaptureStream(Source).start()
    try:
        assert entered.wait(2)
        with pytest.raises(TimeoutError, match="still be open"):
            stream.stop(timeout=0)
        assert not closed.is_set()
    finally:
        release.set()
        stream.stop()
    assert closed.is_set()
    assert stream.stats()["captures"] == 0


def test_demo_accounting_and_cli(capsys):
    import json
    from cvplay.cli import main
    main(["capture-demo", "--frames", "4", "--interval-ms", "10",
          "--consumer-ms", "25"])
    report = json.loads(capsys.readouterr().out)
    assert report["captures"] == 4
    assert report["consumed"] + report["skipped"] + report["unconsumed_tail"] == 4
    assert report["retained_frames"] == 1 and report["closed"]
    assert report["actions"] == report["model_calls"] == 0


@pytest.mark.parametrize("kwargs", [{"seconds": float("nan")}, {"max_frames": True},
                                    {"interval_ms": 0}])
def test_limits(kwargs):
    with pytest.raises(ValueError):
        CaptureStream(lambda: None, **kwargs)


def test_discard_invalidates_pending_frame_without_hiding_failure():
    slot = LatestFrame()
    slot.publish(observation())
    slot.discard()
    assert slot.read(timeout=0) is None
    slot.close(ValueError("failed after stop"))
    with pytest.raises(RuntimeError, match="worker failed"):
        slot.read(timeout=0)
