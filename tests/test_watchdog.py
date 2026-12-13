import time
import pytest
from cvplay.watchdog import Watchdog, watchdog_demo


def test_independent_lost_heartbeat():
    # Exercise a real spawned monitor without requiring the CI owner thread
    # to be scheduled within a subsecond startup window.
    report=watchdog_demo(timeout_ms=1500)
    assert report["timeout_ms"]==1500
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


def test_heartbeat_owner_and_idempotent_close():
    import threading
    errors=[]
    with Watchdog(timeout_ms=1500) as monitor:
        def other():
            try:
                monitor.pulse()
            except RuntimeError as exc:
                errors.append(str(exc))
        thread=threading.Thread(target=other)
        thread.start()
        thread.join()
        assert errors==["Heartbeat must come from the session owner"]
    monitor.close()
    assert monitor.stopped()


def test_windows_sharing_violation_retry_is_bounded():
    from cvplay.watchdog import _retry_io
    calls=[]
    def transient():
        calls.append(1)
        if len(calls)<3:
            error=PermissionError("sharing violation")
            error.winerror=32
            raise error
        return "heartbeat"
    assert _retry_io(transient,time.monotonic()+.2)=="heartbeat"
    assert len(calls)==3
    def permanent():
        error=PermissionError("sharing violation")
        error.winerror=32
        raise error
    with pytest.raises(PermissionError):
        _retry_io(permanent,time.monotonic())
    with pytest.raises(PermissionError):
        _retry_io(lambda: (_ for _ in ()).throw(PermissionError("other error")),time.monotonic()+.2)


def test_windows_crt_eacces_without_winerror(monkeypatch):
    import errno
    from cvplay import watchdog
    calls=[]
    def transient():
        calls.append(1)
        if len(calls)==1:
            raise PermissionError(errno.EACCES,"temporary CRT sharing denial")
        return "heartbeat"
    monkeypatch.setattr(watchdog,"_WINDOWS",True)
    assert watchdog._retry_io(transient,time.monotonic()+.2)=="heartbeat"
    assert len(calls)==2
    calls.clear()
    monkeypatch.setattr(watchdog,"_WINDOWS",False)
    with pytest.raises(PermissionError):
        watchdog._retry_io(transient,time.monotonic()+.2)
    assert len(calls)==1
