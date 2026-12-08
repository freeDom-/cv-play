import time
import pytest
from cvplay.watchdog import Watchdog, watchdog_demo


def test_independent_lost_heartbeat():
    report=watchdog_demo(timeout_ms=300)
    assert report["stop_latched"]
    assert not report["input_dispatched"] and not report["input_cleanup_verified"]


def test_heartbeat_and_explicit_stop():
    with Watchdog(timeout_ms=1500) as monitor:
        path=monitor.stop_file
        for _ in range(3):
            monitor.pulse()
            time.sleep(.03)
        assert not monitor.stopped() and not path.exists()
        monitor.request_stop()
        assert monitor.stopped()
        with pytest.raises(InterruptedError):
            monitor.pulse()
    assert not path.parent.exists()


def test_monitor_death_fails_closed():
    with Watchdog(timeout_ms=1500) as monitor:
        monitor.process.terminate()
        monitor.process.join(3)
        assert not monitor.process.is_alive()
        assert monitor.stopped() and monitor.stop_file.exists()


@pytest.mark.parametrize("value",[0,True,10001])
def test_limits(value):
    with pytest.raises(ValueError):
        Watchdog(timeout_ms=value)
