from dataclasses import replace
import json

import pytest
from PIL import Image

from cvplay.core import Action, Observation, Outcome, Skill
from cvplay.reactive import run_reactive, load_catalog
from cvplay.realtime_game import RealtimeHurdles
from cvplay.storage import Profile


class Clock:
    def __init__(self):
        self.now = 10.0
    def __call__(self):
        return self.now
    def sleep(self,seconds):
        self.now += seconds


def test_continuously_animated_fixture(tmp_path):
    clock = Clock()
    env = RealtimeHurdles(clock=clock)
    before = env.observe()
    clock.sleep(.2)
    assert env.observe().digest != before.digest
    env.reset(0)
    # Test-only fixed visual skill; no hidden simulator state is supplied to the scheduler.
    skill = Skill(70/239,105/159,(220,40,40),0,Action("a"))
    result = run_reactive(env,Profile(tmp_path),[skill],seconds=8,interval_ms=40,
                          _clock=clock,_sleep=clock.sleep)
    assert result["terminal"] and result["reward"] == 3
    assert result["actions"] == 3 and result["changed_frames"] > 3
    assert result["model_calls"] == 0 and not result["promotion"]
    assert result["capture_to_dispatch_ms"]["maximum"] <= 100


class Changing:
    allowed_keys = ("a",)
    def __init__(self,clock,*,stale=False):
        self.clock=clock
        self.stale=stale
        self.captures=0
        self.actions=0
        self.closed=False
    def observe(self):
        self.captures+=1
        image=Image.new("RGB",(32,32),"red" if self.captures%2 else "blue")
        return replace(Observation.from_image(image),captured_at=self.clock()-1 if self.stale else self.clock())
    def act(self,action):
        self.actions+=1
        return Outcome(1,True)
    def close(self):
        self.closed=True


def test_changing_frames_are_not_dispatched(tmp_path):
    clock=Clock()
    env=Changing(clock)
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    result=run_reactive(env,Profile(tmp_path),[skill],seconds=.3,interval_ms=50,
                        _clock=clock,_sleep=clock.sleep)
    assert env.closed and env.actions==0
    assert result["changed_skips"]>0 and result["actions"]==0


def test_stale_frames_are_not_dispatched(tmp_path):
    clock=Clock()
    env=Changing(clock,stale=True)
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    result=run_reactive(env,Profile(tmp_path),[skill],seconds=.3,
                        _clock=clock,_sleep=clock.sleep)
    assert env.closed and env.actions==0 and result["stale_skips"]>0


def test_cancel_before_capture_and_scope_validation(tmp_path):
    clock=Clock()
    env=Changing(clock)
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    result=run_reactive(env,Profile(tmp_path),[skill],cancelled=lambda:True,
                        _clock=clock,_sleep=clock.sleep)
    assert result["stop"]=="cancelled" and env.captures==0 and env.closed
    env=Changing(clock)
    with pytest.raises(ValueError):
        run_reactive(env,Profile(tmp_path),[Skill(.5,.5,(255,0,0),0,Action("b"))])
    assert env.closed and env.actions==0


def test_catalog_validation(tmp_path):
    path=tmp_path/"skills.json"
    skill=Skill(.5,.5,(255,0,0),0,Action("a"))
    path.write_text(json.dumps({"schema_version":1,"skills":[skill.to_dict()]}))
    assert load_catalog(path)==[skill]
    path.write_text('{"schema_version":1,"schema_version":1,"skills":[]}')
    with pytest.raises(ValueError):
        load_catalog(path)
