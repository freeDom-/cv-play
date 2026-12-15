import asyncio

import pytest

from cvplay import wayland_consent as consent


def test_no_implicit_consent(monkeypatch):
    monkeypatch.setattr(consent.sys,"platform","linux")
    monkeypatch.setenv("WAYLAND_DISPLAY","wayland-0")
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS","unix:path=/not-used")
    for value in (False,1,"true",None):
        row=consent.run(authorize=value)
        assert row["code"]=="authorization"
        assert not row["session_active"] and not row["input_authorized"]
        assert not row["capture_tested"] and not row["backend_registered"]


@pytest.mark.parametrize("seconds",[0,61,True,float("nan"),float("inf"),"30"])
def test_invalid_budget(seconds):
    with pytest.raises(ValueError,match="Invalid consent budget"):
        consent.run(authorize=True,seconds=seconds)


@pytest.mark.parametrize("platform,session,address,expected",[
    ("win32","wayland","unix:path=/test","platform"),
    ("linux","x11","unix:path=/test","session"),
    ("linux","wayland","","session_bus"),
    ("linux","wayland","tcp:host=localhost","session_bus"),
    ("linux","wayland","unix:path=/test;unix:path=/other","session_bus"),
])
def test_preflight_refusal(monkeypatch,platform,session,address,expected):
    monkeypatch.setattr(consent.sys,"platform",platform)
    monkeypatch.setenv("WAYLAND_DISPLAY","wayland-0")
    monkeypatch.setenv("XDG_SESSION_TYPE",session)
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS",address)
    row=consent.run(authorize=True)
    assert row["status"]=="refused" and row["code"]==expected
    assert row["stream"] is None and not row["input_authorized"]


def test_cli_requires_explicit_authorization():
    from cvplay.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["wayland-session-check"])
    assert exc.value.code==2


def test_cli_reports_result_and_exit_code(monkeypatch,capsys):
    from cvplay.cli import main
    def run(**kwargs):
        assert kwargs=={"authorize":True,"seconds":5}
        return consent.refusal("denied")
    monkeypatch.setattr(consent,"run",run)
    assert main(["wayland-session-check","--authorize","--seconds","5"])==1
    import json
    assert json.loads(capsys.readouterr().out)["code"]=="denied"


def test_interrupted_terminal_never_claims_closed_session(monkeypatch):
    def interrupted(coro):
        coro.close()
        raise KeyboardInterrupt
    monkeypatch.setattr(consent.asyncio,"run",interrupted)
    row=consent.run(authorize=True)
    assert row["code"]=="cancelled" and row["session_active"] is None
    assert not row["cleanup_confirmed"] and not row["input_authorized"]
