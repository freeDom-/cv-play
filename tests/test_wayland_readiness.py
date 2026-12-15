from types import SimpleNamespace
import json
import subprocess

import pytest

from cvplay import wayland_readiness as probe


@pytest.fixture
def local(monkeypatch):
    monkeypatch.setattr(probe.sys,"platform","linux")
    monkeypatch.setenv("WAYLAND_DISPLAY","wayland-0")
    monkeypatch.setenv("XDG_SESSION_TYPE","wayland")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS","unix:path=/private/test-bus")
    monkeypatch.setattr(probe.shutil,"which",lambda name:"/usr/bin/gdbus")


def assert_no_authority(row):
    assert row["backend"]=="linux-wayland"
    for field in ("backend_registered","ready","session_created","consent_requested",
                  "permission_granted","capture_tested","input_tested","target_verified",
                  "input_authorized"):
        assert row[field] is False


def test_capability_report_only(local,monkeypatch):
    calls=[]
    values=[6,3,7,2,3]
    def run(command,**kwargs):
        calls.append(command)
        assert 0<kwargs["timeout"]<=probe.TOTAL_SECONDS
        return SimpleNamespace(returncode=0,stdout=f"(<uint32 {values[len(calls)-1]}>,)",
                               stderr="private bus path")
    monkeypatch.setattr(probe.subprocess,"run",run)
    row=probe.check()
    assert row["code"]=="reported"
    assert all(row["advertised"].values())
    assert row["portal_properties"]["screencast_version"]==6
    assert row["portal_properties"]["remote_desktop_version"]==2
    assert len(calls)==len(probe.FIELDS)
    for command,(_,interface,prop) in zip(calls,probe.FIELDS):
        assert command==["/usr/bin/gdbus","call","--session","--dest",probe.DEST,
                         "--object-path",probe.OBJECT,"--method",
                         "org.freedesktop.DBus.Properties.Get","--timeout","2",
                         "org.freedesktop.portal."+interface,prop]
    assert "private" not in json.dumps(row)
    assert_no_authority(row)


def test_partial_portal_and_unsupported_device_types(local,monkeypatch):
    responses=iter(["(<uint32 1>,)","(<uint32 1>,)",None,"(<uint32 1>,)","(<uint32 4>,)"])
    def run(*args,**kwargs):
        value=next(responses)
        return SimpleNamespace(returncode=int(value is None),stdout=value or "",
                               stderr="not supported")
    monkeypatch.setattr(probe.subprocess,"run",run)
    row=probe.check()
    assert row["code"]=="partial"
    assert row["advertised"]==dict(window_capture=False,monitor_capture=True,
                                   keyboard=False,pointer=False,eis_version_candidate=False)
    assert_no_authority(row)


@pytest.mark.parametrize("stdout",["(<int32 1>,)","(<uint32 4294967296>,)",
    "(<uint32 1>,) extra","<uint32 1>","x"*129,"(<uint32 -1>,)"])
def test_malformed_property_never_grants_authority(local,monkeypatch,stdout):
    monkeypatch.setattr(probe.subprocess,"run",
                        lambda *a,**k:SimpleNamespace(returncode=0,stdout=stdout))
    row=probe.check()
    assert row["code"]=="unavailable"
    assert set(row["property_status"].values())=={"invalid_response"}
    assert not any(row["advertised"].values())
    assert_no_authority(row)


def test_shared_deadline(local,monkeypatch):
    clock=[100.]
    calls=[]
    monkeypatch.setattr(probe.time,"monotonic",lambda:clock[0])
    def run(*args,**kwargs):
        calls.append(kwargs["timeout"])
        clock[0]+=2
        if kwargs["timeout"]<2:
            raise subprocess.TimeoutExpired("private",kwargs["timeout"])
        return SimpleNamespace(returncode=0,stdout="(<uint32 2>,)")
    monkeypatch.setattr(probe.subprocess,"run",run)
    row=probe.check()
    assert calls==[5.,3.,1.]
    assert row["code"]=="timeout"
    assert_no_authority(row)


@pytest.mark.parametrize("key,value,code",[
    ("WAYLAND_DISPLAY","","session"),
    ("XDG_SESSION_TYPE","x11","session"),
    ("DBUS_SESSION_BUS_ADDRESS","","session_bus"),
    ("DBUS_SESSION_BUS_ADDRESS","tcp:host=localhost,port=1234","session_bus"),
    ("DBUS_SESSION_BUS_ADDRESS","unix:path=/test;tcp:host=localhost","session_bus"),
])
def test_bad_environment_no_process(local,monkeypatch,key,value,code):
    monkeypatch.setenv(key,value)
    monkeypatch.setattr(probe.subprocess,"run",lambda *a,**k:pytest.fail("Unexpected subprocess"))
    row=probe.check()
    assert row["code"]==code
    assert_no_authority(row)


def test_missing_dependency_no_process(local,monkeypatch):
    monkeypatch.setattr(probe.shutil,"which",lambda name:None)
    monkeypatch.setattr(probe.subprocess,"run",lambda *a,**k:pytest.fail("Unexpected subprocess"))
    row=probe.check()
    assert row["code"]=="dependency"
    assert_no_authority(row)


def test_wayland_not_registered():
    from cvplay.native_backend import get_native_backend,NATIVE_ENVIRONMENTS
    assert "linux-wayland" not in NATIVE_ENVIRONMENTS
    with pytest.raises(ValueError,match="Unsupported native backend"):
        get_native_backend("linux-wayland")
