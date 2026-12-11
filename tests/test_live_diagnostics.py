import json
from cvplay.live_diagnostics import failure,context,record_failure
from cvplay.storage import Recording
from cvplay.models import ModelRequestError
from cvplay.core import Action,Skill
from cvplay.actions import ActionCapabilities
from cvplay import native_hybrid
from test_native_hybrid import mocked_native,Game


def test_sanitized_errors_and_context(tmp_path):
    recording=Recording(tmp_path)
    try:
        raise RuntimeError("private key=SECRET path=C:/private")
    except RuntimeError as exc:
        row=record_failure(recording,exc,stage="capture",context=context(environment="windows",
            workflow="dashboard",mode="play",network_authorized=False))
    assert row["error_code"]=="unexpected_failure"
    assert row["stage"]=="capture" and not row["recording_complete"]
    assert row["terminal_record_written"]
    data=(recording.path/"events.jsonl").read_text()
    assert "SECRET" not in data and "C:/private" not in data
    assert json.loads(data.splitlines()[-1])["event"]=="session_error"
    assert failure(ModelRequestError("secret",status=401))["diagnostic"]=="Model request failed (HTTP 401)"


def test_native_capture_failure_preserves_terminal_diagnostics(tmp_path,mocked_native,monkeypatch):
    from cvplay import windows
    from cvplay.storage import Profile
    import pytest
    class Blank(Game):
        def observe(self):
            raise RuntimeError("Native capture is suspect blank; use capture-only preview and verify the target")
        def capture_diagnostics(self):
            return {"quality":{"suspect":True,"reason":"uniform"}}
    monkeypatch.setattr(windows,"WindowsGame",Blank)
    with pytest.raises(RuntimeError,match="suspect blank") as error:
        native_hybrid.run_native_hybrid(Profile(tmp_path),1,ActionCapabilities(("a",)),
            [Skill(.5,.5,(255,0,0),0,Action("a"))],goal="test",authorize=True)
    row=error.value._cvplay_session_failure
    assert row["stage"]=="capture" and row["error_code"]=="capture_blank"
    assert row["capture"]["quality"]["suspect"] and row["actions"]==0
    assert Blank.instances[-1].closed
    events=[json.loads(line) for line in (tmp_path/"sessions"/row["session"]/"events.jsonl").read_text().splitlines()]
    assert events[1]["event"]=="session_context" and events[1]["schema_version"]==2
    assert events[-1]["event"]=="session_error" and not events[-1]["recording_complete"]


def test_terminal_error_reserve(tmp_path):
    import pytest
    recording=Recording(tmp_path,max_bytes=1200,terminal_reserve=800)
    with pytest.raises(RuntimeError,match="quota"):
        recording.event("large",payload="x"*500)
    row=record_failure(recording,RuntimeError("Session recording quota exceeded"),stage="recording")
    assert row["terminal_record_written"] and row["error_code"]=="recording_quota"
    assert recording.used<=recording.max_bytes


def test_cleanup_preserves_primary_failure():
    import pytest
    from cvplay.hybrid import run_hybrid
    from test_hybrid import Game as HybridGame
    class Broken(HybridGame):
        def observe(self):
            raise RuntimeError("Client capture area may be obstructed")
        def close(self):
            raise OSError("private cleanup payload")
    with pytest.raises(RuntimeError,match="obstructed") as error:
        run_hybrid(Broken(),[],lambda obs:None,seconds=1)
    row=failure(error.value)
    assert row["stage"]=="capture" and row["error_code"]=="capture_obstructed"
    assert row["cleanup_errors"]==[{"stage":"environment_cleanup","error_type":"OSError"}]
    assert "private cleanup payload" not in json.dumps(row)


def test_cleanup_failure_inside_outer_except_is_not_suppressed():
    import pytest
    from cvplay.hybrid import run_hybrid
    from test_hybrid import Game as HybridGame
    class Broken(HybridGame):
        def close(self):
            raise OSError("cleanup")
    try:
        raise ValueError("unrelated caller exception")
    except ValueError:
        with pytest.raises(OSError,match="cleanup") as error:
            run_hybrid(Broken(),[],lambda obs:None,seconds=.1,max_requests=0)
    assert failure(error.value)["stage"]=="environment_cleanup"
