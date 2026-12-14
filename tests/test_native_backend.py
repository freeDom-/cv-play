import json

import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Skill
from cvplay.native_backend import get_native_backend
from cvplay.native_control_memory import ControlMemory
from cvplay.native_hybrid import run_native_hybrid
from cvplay.storage import Profile, canonical
from test_native_hybrid import Game, mocked_native


def test_windows_target_contract():
    backend=get_native_backend("windows")
    assert backend.valid_identity((1,2))
    assert not backend.valid_identity((True,2))
    assert not backend.valid_identity((1,2,3))
    assert backend.target_metadata(10,(1,2))=={"hwnd":"10","tid":1,"pid":2}
    assert backend.target_metadata(10)=={"hwnd":"10","tid":None,"pid":None}
    with pytest.raises(ValueError):
        backend.target_metadata(10,(1,0))


@pytest.mark.parametrize("name",["linux","cvplay.windows","windows.exe",None])
def test_unregistered_backend_fails_closed(tmp_path,name):
    with pytest.raises(ValueError,match="Unsupported native backend"):
        run_native_hybrid(Profile(tmp_path),1,ActionCapabilities(("a",)),(),
                          goal="test",authorize=True,environment=name)
    assert not (tmp_path/"sessions").exists()


def test_explicit_windows_backend_keeps_profile_and_recording_compatible(tmp_path,mocked_native):
    profile=Profile(tmp_path)
    caps=ActionCapabilities(("a",))
    result=run_native_hybrid(profile,1,caps,[Skill(.5,.5,(255,0,0),0,Action("a"))],
        goal="test",authorize=True,max_actions=1,max_age_ms=1000,environment="windows")
    assert result["actions"]==1 and Game.instances[-1].closed
    profile.check_environment("windows")
    with pytest.raises(ValueError,match="different environment"):
        profile.check_environment("linux-x11")
    events=[json.loads(line) for line in (tmp_path/"sessions"/result["session"]/"events.jsonl").read_text().splitlines()]
    context=next(row for row in events if row["event"]=="session_context")
    assert context["environment"]=="windows"
    assert context["target_window"]=={"hwnd":"1","tid":None,"pid":None}
    memory=ControlMemory(profile,caps,None)
    assert memory.scope==canonical(dict(version=1,state="native-pooled-v1",
                         capabilities=caps.describe(),capture_region=None))
