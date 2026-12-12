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


def test_unknown_final_reward_prevents_reset(tmp_path,monkeypatch,registered):
    from cvplay.core import Outcome
    class Unknown(Tiny):
        allowed_keys=("a","s")
        action_capabilities=ActionCapabilities(allowed_keys)
        def act(self,action):
            self.step+=1
            return Outcome(1.,False) if self.step==1 else Outcome(None,True)
    monkeypatch.setattr(continuous,"environments",lambda:{"tiny":Unknown})
    result=continuous.run(Profile(tmp_path),"tiny",authorize=True,seconds=5,episodes=4)
    assert len(result["episodes"])==1
    assert result["episodes"][0]["terminal"]
    assert result["episodes"][0]["reward"]==1.
    assert not result["episodes"][0]["verified_native_terminal"]
    assert result["stop"]=="nonterminal or uncertain episode stop"


def test_cancel_before_dispatch_closes_without_reset(tmp_path,registered):
    result=continuous.run(Profile(tmp_path),"tiny",authorize=True,
                          cancelled=lambda:True)
    assert result["stop"]=="cancelled" and not registered.resets
    assert result["actions"]==0 and registered.closed==0


def test_storage_loss_after_first_episode_preserves_recording(tmp_path,registered):
    counts=[]
    def admission(remaining):
        counts.append(remaining)
        if remaining==2:
            raise ValueError("Insufficient free space for Live Play recording budget and reserve")
    with pytest.raises(ValueError,match="Insufficient free space") as error:
        continuous.run(Profile(tmp_path),"tiny",authorize=True,seconds=5,episodes=3,admission=admission)
    assert counts==[3,2]
    assert registered.resets==[60000] and registered.closed==1
    details=error.value._cvplay_live_progress
    assert details["actions"]==1 and details["remaining_recordings"]==2
    assert details["recording_complete"] is True
    assert len(details["completed_sessions"])==1
    path=tmp_path/"sessions"/details["completed_sessions"][0]/"events.jsonl"
    assert json.loads(path.read_text().splitlines()[-1])["event"]=="session_end"
    assert len(list((tmp_path/"sessions").iterdir()))==1


def test_cancellation_during_refused_admission_precedes_capture(tmp_path,registered):
    cancelled=False
    def admission(remaining):
        nonlocal cancelled
        cancelled=True
        raise ValueError("Insufficient free space")
    result=continuous.run(Profile(tmp_path),"tiny",authorize=True,
        cancelled=lambda:cancelled,admission=admission)
    assert result["stop"]=="cancelled" and not registered.resets
    assert result["actions"]==0 and not (tmp_path/"sessions").exists()
