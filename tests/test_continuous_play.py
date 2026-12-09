import json
from PIL import Image
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation, Outcome
from cvplay.storage import Profile
from cvplay import continuous_play as continuous


class Tiny:
    allowed_keys=("a",)
    action_capabilities=ActionCapabilities(allowed_keys)
    resets=[]
    closed=0
    def reset(self,seed):
        type(self).resets.append(seed)
        self.step=0
    def observe(self):
        return Observation.from_image(Image.new("RGB",(48,48),(50+self.step*50,0,0)))
    def act(self,action):
        self.step+=1
        return Outcome(1.,True)
    def close(self):
        type(self).closed+=1


@pytest.fixture
def registered(monkeypatch):
    Tiny.resets=[]
    Tiny.closed=0
    monkeypatch.setattr(continuous,"environments",lambda:{"tiny":Tiny})
    return Tiny


def test_native_terminal_reset_with_shared_action_budget(tmp_path,registered):
    profile=Profile(tmp_path)
    result=continuous.run(profile,"tiny",authorize=True,seconds=5,episodes=4,actions=2)
    assert result["actions"]==2 and result["stop"]=="action budget"
    assert registered.resets==[60000,60001] and registered.closed==2
    assert len(result["episodes"])==2 and not result["automatic_promotion"]
    assert len({r["session"] for r in result["episodes"]})==2
    for row in result["episodes"]:
        path=tmp_path/"sessions"/row["session"]/"events.jsonl"
        events=[json.loads(line) for line in path.read_text().splitlines()]
        assert events[-1]["event"]=="session_end" and events[-1]["terminal"] is True


def test_stop_prevents_second_reset(tmp_path,registered):
    profile=Profile(tmp_path)
    result=continuous.run(profile,"tiny",authorize=True,seconds=5,episodes=4,
                          cancelled=lambda:registered.closed>0)
    assert result["stop"]=="cancelled" and len(registered.resets)==1


def test_nonterminal_stop_does_not_restart(tmp_path,monkeypatch,registered):
    class Stagnant(Tiny):
        def act(self,action):
            return Outcome(0.,False)
    monkeypatch.setattr(continuous,"environments",lambda:{"tiny":Stagnant})
    result=continuous.run(Profile(tmp_path),"tiny",authorize=True,seconds=5,episodes=4)
    assert result["stop"]=="nonterminal or uncertain episode stop"
    assert len(result["episodes"])==1 and not result["episodes"][0]["terminal"]
    assert len(Stagnant.resets)==1


def test_authorization_and_native_exclusion(tmp_path,registered):
    profile=Profile(tmp_path)
    with pytest.raises(ValueError,match="authorization"):
        continuous.run(profile,"tiny")
    with pytest.raises(ValueError,match="offline"):
        continuous.run(profile,"windows",authorize=True)
    with pytest.raises(ValueError,match="budget"):
        continuous.run(profile,"tiny",authorize=True,episodes=9)
    assert not registered.resets
