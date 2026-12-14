import json

import pytest
from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation, Outcome, Action
from cvplay.native_control_memory import ControlMemory
from cvplay.native_hybrid import run_native_hybrid
from cvplay.storage import Profile, Recording
from cvplay.visual_exploration import VisualExplorer
from cvplay import windows
from test_native_hybrid import mocked_native, Game


CAPS=ActionCapabilities(("a","w"))


def test_control_memory_scopes_and_idempotence(tmp_path):
    profile=Profile(tmp_path)
    memory=ControlMemory(profile,CAPS,None)
    assert memory.load()=={}
    assert memory.commit("a"*32,{"w":(2,2)})=="committed"
    assert memory.commit("a"*32,{"w":(2,2)})=="already_committed"
    assert memory.load()=={"w":(2,2)}
    assert ControlMemory(profile,CAPS,(.1,.1,.9,.9)).load()=={}
    assert ControlMemory(profile,ActionCapabilities(("w",)),None).load()=={}
    with pytest.raises(ValueError,match="different evidence"):
        memory.commit("a"*32,{"w":(2,1)})
    with pytest.raises(ValueError,match="Invalid native control"):
        memory.commit("b"*32,{"s":(1,1)})
    with pytest.raises(ValueError,match="counts"):
        memory.commit("b"*32,{"w":(1,2)})
    assert profile.champion()==(None,[]) and not profile.history()


class Moving(Game):
    def __init__(self,*args,expected_identity=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.position=80

    def observe(self):
        image=Image.new("RGB",(160,120),"black")
        ImageDraw.Draw(image).rectangle((self.position,40,self.position+10,50),fill="white")
        return Observation.from_image(image)

    def act(self,action):
        self.actions.append(action)
        if action==Action("w"):
            self.position+=15
        return Outcome()


def explore(profile,remember,actions):
    return run_native_hybrid(profile,1,CAPS,(),goal="test",authorize=True,
        local_policy=VisualExplorer(CAPS,adaptive=True),max_requests=0,
        expected_identity=(1,2),seconds=3,interval_ms=10,max_actions=actions,
        max_age_ms=1000,remember_controls=remember)


def test_native_session_reuses_prior_only_when_opted_in(tmp_path,mocked_native,monkeypatch):
    monkeypatch.setattr(windows,"WindowsGame",Moving)
    profile=Profile(tmp_path)
    memory=ControlMemory(profile,CAPS,None)
    first=explore(profile,True,3)
    assert Moving.instances[-1].actions==[Action("a"),Action("w"),Action("w")]
    assert first["control_observations"]["persistence"]=="committed"
    assert memory.load()=={"a":(1,0),"w":(2,2)}
    second=explore(profile,True,1)
    assert Moving.instances[-1].actions==[Action("w")]
    assert second["exploration"]["prior_supported_taps"]==1
    assert second["reward"] is None and not second["promotion"]
    assert memory.load()=={"a":(1,0),"w":(3,3)}
    third=explore(profile,False,1)
    assert Moving.instances[-1].actions==[Action("a")]
    assert "control_observations" not in third
    assert memory.load()=={"a":(1,0),"w":(3,3)}
    assert profile.champion()==(None,[]) and not profile.history()


def test_failed_terminal_record_never_commits_observations(tmp_path,mocked_native,monkeypatch):
    monkeypatch.setattr(windows,"WindowsGame",Moving)
    original=Recording.event
    def fail_end(self,kind,**fields):
        if kind=="session_end":
            raise OSError("test terminal write failure")
        return original(self,kind,**fields)
    monkeypatch.setattr(Recording,"event",fail_end)
    profile=Profile(tmp_path)
    with pytest.raises(OSError):
        explore(profile,True,3)
    assert ControlMemory(profile,CAPS,None).load()=={}
    assert Moving.instances[-1].closed


def test_control_inspection_counts_and_crop_mismatch(tmp_path):
    profile=Profile(tmp_path)
    memory=ControlMemory(profile,CAPS,None)
    assert memory.inspect()["matching_sessions"]==0
    assert memory.commit("a"*32,{"w":(2,2),"a":(1,0)})=="committed"
    status=memory.inspect()
    assert status["matching_sessions"]==status["profile_sessions"]==1
    assert status["eligible_keys"]==["w"]
    assert status["capacity_remaining"]==255
    assert status["observations"]=={"a":(1,0),"w":(2,2)}
    assert not status["causal"] and not status["reward_inferred"] and not status["promotion"]
    crop=ControlMemory(profile,CAPS,(.1,.1,.9,.9)).inspect()
    assert crop["matching_sessions"]==0 and crop["profile_sessions"]==1
    assert not crop["observations"] and not crop["eligible_keys"]


def test_persistence_failure_is_reported_without_invalidating_recording(tmp_path,mocked_native,monkeypatch):
    import sqlite3
    monkeypatch.setattr(windows,"WindowsGame",Moving)
    def failed_commit(*args,**kwargs):
        raise sqlite3.OperationalError("private database detail")
    monkeypatch.setattr(ControlMemory,"commit",failed_commit)
    profile=Profile(tmp_path)
    report=explore(profile,True,3)
    assert report["control_observations"]["commit_eligible"]
    assert report["control_observations"]["persistence"]=="failed"
    assert report["control_observations"]["persistence_error"]=="database"
    assert "private database detail" not in json.dumps(report)
    events=[json.loads(line) for line in (profile.root/"sessions"/report["session"]/"events.jsonl").read_text().splitlines()]
    assert events[-1]["event"]=="session_end"
    assert not ControlMemory(profile,CAPS,None).load()
