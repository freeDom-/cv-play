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


def test_recording_delay_cannot_dispatch(tmp_path,mocked_native,monkeypatch):
    import time
    from cvplay.storage import Recording
    original=Recording.event
    def delayed(self,kind,**kwargs):
        original(self,kind,**kwargs)
        if kind=="action_request":
            time.sleep(.15)
    monkeypatch.setattr(Recording,"event",delayed)
    profile=Profile(tmp_path)
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    with pytest.raises(InterruptedError,match="stale before dispatch"):
        native_hybrid.run_native_hybrid(profile,1,ActionCapabilities(("a",)),[skill],
            goal="test",authorize=True,max_age_ms=100,max_actions=1,seconds=2)
    assert not Game.instances[-1].actions and Game.instances[-1].closed
    session=next((tmp_path/"sessions").iterdir())
    events=[json.loads(line) for line in (session/"events.jsonl").read_text().splitlines()]
    assert events[-1]["event"]=="session_error"
    assert not any(e["event"]=="action_result" for e in events)


def test_visual_objective_remains_diagnostic(tmp_path,mocked_native):
    from cvplay.objectives import VisualObjective
    profile=Profile(tmp_path)
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    result=native_hybrid.run_native_hybrid(profile,1,ActionCapabilities(("a",)),[skill],
        goal="test",authorize=True,max_actions=1,max_age_ms=1000,
        objective=VisualObjective((skill,),skill))
    events=[json.loads(line) for line in (tmp_path/"sessions"/result["session"]/"events.jsonl").read_text().splitlines()]
    proxy=next(e for e in events if e["event"]=="objective_diagnostic")
    assert proxy["terminal"] and not proxy["native_evidence"]
    assert result["reward"] is None and not result["terminal"]


def test_key_only_native_exploration_requires_window_identity(tmp_path,mocked_native,monkeypatch):
    from cvplay import windows
    from cvplay.visual_exploration import VisualExplorer
    class IdentityGame(Game):
        def __init__(self,*args,expected_identity=None,**kwargs):
            assert expected_identity==(12,34)
            super().__init__(*args,**kwargs)
    monkeypatch.setattr(windows,"WindowsGame",IdentityGame)
    profile=Profile(tmp_path)
    caps=ActionCapabilities(("a",))
    with pytest.raises(ValueError,match="identity"):
        native_hybrid.run_native_hybrid(profile,1,caps,(),goal="test",authorize=True,
            max_requests=0,local_policy=VisualExplorer(caps))
    result=native_hybrid.run_native_hybrid(profile,1,caps,(),goal="test",authorize=True,
            max_requests=0,expected_identity=(12,34),local_policy=VisualExplorer(caps),
            max_actions=1,seconds=1,max_age_ms=1000)
    assert result["actions"]==1 and result["reward"] is None
    assert not result["game_learning_verified"] and not result["network_authorized"]


def test_native_admission_is_recorded_separately_from_reward(tmp_path,mocked_native,monkeypatch):
    from cvplay import windows
    class Admitted(Game):
        def dispatch_diagnostics(self):
            return dict(backend="sendinput",attempted_events=2,accepted_events=2,rejected_events=0,
                        cursor_verified_moves=0,completed=True,game_delivery_verified=False)
    monkeypatch.setattr(windows,"WindowsGame",Admitted)
    report=native_hybrid.run_native_hybrid(Profile(tmp_path),1,ActionCapabilities(("a",)),
        [Skill(.5,.5,(255,0,0),0,Action("a"))],goal="test",authorize=True,max_actions=1,max_age_ms=1000)
    assert report["native_dispatch"]["accepted_events"]==2
    assert report["reward"] is None and not report["native_delivery_verified"]
    events=[json.loads(line) for line in (tmp_path/"sessions"/report["session"]/"events.jsonl").read_text().splitlines()]
    dispatch=next(e for e in events if e["event"]=="native_dispatch")
    assert dispatch["step"]==0 and dispatch["completed"] and not dispatch["game_delivery_verified"]


def test_deadline_crossed_during_recording_refuses_dispatch(tmp_path,mocked_native,monkeypatch):
    import time
    from types import SimpleNamespace
    from cvplay import hybrid
    from cvplay.storage import Recording
    offset=[0.]
    monkeypatch.setattr(hybrid,"time",SimpleNamespace(
        monotonic=lambda:time.monotonic()+offset[0],sleep=time.sleep))
    original=Recording.event
    def delayed(self,kind,**kwargs):
        original(self,kind,**kwargs)
        if kind=="action_request":
            offset[0]+=10.
    monkeypatch.setattr(Recording,"event",delayed)
    with pytest.raises(hybrid.DispatchInterrupted) as error:
        native_hybrid.run_native_hybrid(Profile(tmp_path),1,ActionCapabilities(("a",)),
            [Skill(.5,.5,(255,0,0),0,Action("a"))],goal="test",authorize=True,
            seconds=2,max_age_ms=1000,max_actions=1)
    assert error.value.reason=="deadline"
    row=error.value._cvplay_session_failure
    assert row["stop"]=="deadline before dispatch" and row["dispatch_refusal"]=="deadline"
    assert row["http_requests"]==row["model_decisions"]==row["actions"]==0
    assert not row["recording_complete"] and row["terminal_record_written"]
    assert Game.instances[-1].closed and not Game.instances[-1].actions
    events=[json.loads(line) for line in (tmp_path/"sessions"/row["session"]/"events.jsonl").read_text().splitlines()]
    assert events[-2]["event"]=="action_skipped" and events[-2]["dispatch_refusal"]=="deadline"
    assert events[-1]["event"]=="session_error"
    assert not any(e["event"]=="action_result" for e in events)
