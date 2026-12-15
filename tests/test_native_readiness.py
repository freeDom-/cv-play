import json
import subprocess
from types import SimpleNamespace

import pytest

from cvplay import native_readiness as readiness


def test_non_linux_does_not_start_worker(monkeypatch):
    monkeypatch.setattr(readiness.sys,"platform","win32")
    def unexpected(*args,**kwargs):
        pytest.fail("No X11 worker should be started")
    monkeypatch.setattr(readiness.subprocess,"run",unexpected)
    assert readiness.check()==readiness.report("platform")


@pytest.mark.parametrize("stdout,returncode,code",[
    ("ready\n",0,"ready"),("dependency\n",0,"dependency"),
    ("configuration\n",0,"configuration"),("xtest\n",0,"xtest"),
    ("private display details",0,"connection"),("ready",1,"connection"),
])
def test_worker_result_is_bounded_and_allowlisted(monkeypatch,stdout,returncode,code):
    monkeypatch.setattr(readiness.sys,"platform","linux")
    def run(command,**kwargs):
        assert command==[readiness.sys.executable,"-m","cvplay.native_readiness"]
        assert kwargs["timeout"]==5 and kwargs["capture_output"]
        return SimpleNamespace(stdout=stdout,returncode=returncode)
    monkeypatch.setattr(readiness.subprocess,"run",run)
    row=readiness.check()
    assert row==readiness.report(code)
    assert "private display details" not in json.dumps(row)
    assert not any(row[key] for key in ("capture_tested","input_tested","target_verified","input_authorized"))


def test_worker_timeout_is_not_readiness(monkeypatch):
    monkeypatch.setattr(readiness.sys,"platform","linux")
    def run(*args,**kwargs):
        raise subprocess.TimeoutExpired("probe",5)
    monkeypatch.setattr(readiness.subprocess,"run",run)
    assert readiness.check()==readiness.report("timeout")


def test_wayland_refusal_before_x11_import(monkeypatch):
    monkeypatch.setattr(readiness.sys,"platform","linux")
    monkeypatch.setenv("WAYLAND_DISPLAY","wayland-0")
    assert readiness.probe_code()=="session"


def test_disabled_dashboard_does_not_probe(tmp_path,monkeypatch):
    from cvplay.app_service import Application
    def unexpected():
        pytest.fail("Disabled native dashboard must not open display")
    monkeypatch.setattr(readiness,"check",unexpected)
    app=Application(tmp_path,enable_native=False)
    try:
        assert app.api("GET",["live","readiness","linux-x11"],None)==readiness.report("disabled")
    finally:
        app.close()
