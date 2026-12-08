import json
from pathlib import Path
import pytest
from PIL import Image

from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Decision, Observation, Outcome, Skill
from cvplay.storage import Profile
from cvplay import native_hybrid


class Monitor:
    def __init__(self,timeout_ms):
        self.stop_file=Path("mock-stop")
        self.pulses=0
        self.closed=False
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.closed=True
    def pulse(self):
        self.pulses+=1
    def stopped(self):
        return False


class Game:
    instances=[]
    def __init__(self,hwnd,keys,extended=(),buttons=(),stop_file=None):
        self.allowed_keys=keys
        self.action_capabilities=ActionCapabilities(keys,extended,buttons)
        self.closed=False
        self.actions=[]
        assert stop_file==Path("mock-stop")
        self.instances.append(self)
    def observe(self):
        return Observation.from_image(Image.new("RGB",(4,4),"red"))
    def act(self,action):
        self.actions.append(action)
        return Outcome()
    def close(self):
        self.closed=True


@pytest.fixture
def mocked_native(monkeypatch):
    from cvplay import windows
    monkeypatch.setattr(native_hybrid,"supported",lambda:True)
    monkeypatch.setattr(native_hybrid,"Watchdog",Monitor)
    monkeypatch.setattr(windows,"WindowsGame",Game)
    Game.instances.clear()


def test_local_catalog_recording_without_model(tmp_path,mocked_native):
    profile=Profile(tmp_path)
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    result=native_hybrid.run_native_hybrid(profile,1,ActionCapabilities(("a",)),[skill],
        goal="test",authorize=True,max_actions=1,max_age_ms=1000)
    assert result["actions"]==1 and result["local_actions"]==1
    assert result["reward"] is None and not result["game_learning_verified"]
    assert result["http_requests"]==0 and Game.instances[-1].closed
    events=[json.loads(line) for line in (tmp_path/"sessions"/result["session"]/"events.jsonl").read_text().splitlines()]
    assert events[-1]["event"]=="session_end"
    assert next(e for e in events if e["event"]=="action_result")["reward"] is None


def test_model_requires_separate_authorization(tmp_path,mocked_native):
    profile=Profile(tmp_path)
    caps=ActionCapabilities(("a",))
    class Model:
        calls=0
        def decide(self,obs,keys,history,goal):
            self.calls+=1
            return Decision(Action("a"))
    model=Model()
    with pytest.raises(ValueError,match="authorizations"):
        native_hybrid.run_native_hybrid(profile,1,caps,[],goal="test",authorize=True,model=model)
    assert not Game.instances and model.calls==0
    report=native_hybrid.run_native_hybrid(profile,1,caps,[],goal="test",authorize=True,
        model=model,authorize_model=True,max_actions=1,max_age_ms=1000)
    assert report["reasoning_actions"]==1 and report["http_requests"]==1
    assert Game.instances[-1].closed


def test_reject_unauthorized_window_and_unsupported(tmp_path,monkeypatch):
    profile=Profile(tmp_path)
    caps=ActionCapabilities(("a",))
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    with pytest.raises(ValueError,match="authorizations"):
        native_hybrid.run_native_hybrid(profile,1,caps,[skill],goal="test")
    monkeypatch.setattr(native_hybrid,"supported",lambda:False)
    with pytest.raises(RuntimeError,match="Native Windows"):
        native_hybrid.run_native_hybrid(profile,1,caps,[skill],goal="test",authorize=True)
