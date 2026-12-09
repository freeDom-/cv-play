import json
from PIL import Image
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation, Outcome
from cvplay.hybrid import run_hybrid
from cvplay.recorded_objectives import scan
from cvplay.storage import Recording, Profile
from cvplay.visual_exploration import VisualExplorer


class Static:
    allowed_keys=("a","s","d")
    action_capabilities=ActionCapabilities(allowed_keys)
    def __init__(self):
        self.actions=[]
        self.closed=False
    def observe(self):
        return Observation.from_image(Image.new("RGB",(80,60),(50,70,90)))
    def act(self,action):
        self.actions.append(action.key)
        return Outcome()
    def close(self):
        self.closed=True


def test_visual_exploration_tries_unseen_actions_and_stops(tmp_path):
    env=Static()
    policy=VisualExplorer(env.action_capabilities)
    profile=Profile(tmp_path)
    recording=Recording(profile.root)
    result=run_hybrid(env,(),lambda obs:pytest.fail("Unexpected remote proposal"),
                      seconds=2,interval_ms=10,max_age_ms=1000,max_actions=12,max_requests=0,
                      recording=recording,local_policy=policy)
    recording.event("session_end",steps=result["actions"],**result)
    assert env.closed and env.actions==["a","s","d"]
    assert result["actions"]==3 and result["reasoning_requests"]==0
    assert result["reward"] is None and not result["promotion"]
    assert result["exploration"]["coarse_state_changes"]==0
    assert not result["exploration"]["automatic_restart"]
    events=[json.loads(line) for line in (recording.path/"events.jsonl").read_text().splitlines()]
    effects=[e for e in events if e["event"]=="visual_effect"]
    assert len(effects)==3 and all(not e["native_evidence"] and not e["reward_inferred"] for e in effects)
    assert scan(profile.root,[recording.id])["dataset"]["samples"]==3
    assert profile.champion()==(None,[]) and not profile.history()


def test_cancel_does_not_dispatch(tmp_path):
    env=Static()
    policy=VisualExplorer(env.action_capabilities)
    recording=Recording(tmp_path)
    result=run_hybrid(env,(),lambda obs:None,seconds=1,interval_ms=10,
                      max_requests=0,recording=recording,local_policy=policy,
                      cancelled=lambda:True)
    assert not env.actions and env.closed and result["exploration"]["actions"]==0


def test_reject_remote_and_unrecorded_exploration(tmp_path):
    env=Static()
    with pytest.raises(ValueError,match="exploration"):
        run_hybrid(env,(),lambda obs:None,max_requests=0,local_policy=VisualExplorer(env.action_capabilities))
    assert env.closed and not env.actions
    env=Static()
    with pytest.raises(ValueError,match="exploration"):
        run_hybrid(env,(),lambda obs:None,max_requests=1,recording=Recording(tmp_path),
                   local_policy=VisualExplorer(env.action_capabilities))
    assert env.closed and not env.actions


def test_changed_frame_never_dispatches_stale_exploration(tmp_path):
    class Changing(Static):
        captures=0
        def observe(self):
            self.captures+=1
            color=(200,0,0) if self.captures%2 else (0,0,200)
            return Observation.from_image(Image.new("RGB",(80,60),color))
    env=Changing()
    policy=VisualExplorer(env.action_capabilities)
    result=run_hybrid(env,(),lambda obs:None,seconds=.2,interval_ms=10,
                      max_age_ms=1000,max_requests=0,recording=Recording(tmp_path),
                      local_policy=policy)
    assert env.closed and not env.actions and policy.actions==0
    assert result["stale_skips"]>0


def test_cancellation_after_recorded_request_blocks_dispatch(tmp_path):
    env=Static()
    policy=VisualExplorer(env.action_capabilities)
    recording=Recording(tmp_path)
    cancelled=False
    original=recording.event
    def event(kind,**kwargs):
        nonlocal cancelled
        original(kind,**kwargs)
        if kind=="action_request":
            cancelled=True
    recording.event=event
    with pytest.raises(InterruptedError,match="cancelled or stale"):
        run_hybrid(env,(),lambda obs:None,seconds=2,interval_ms=10,
                   max_age_ms=1000,max_requests=0,recording=recording,
                   local_policy=policy,cancelled=lambda:cancelled)
    assert env.closed and not env.actions and policy.actions==0


def test_cancelled_policy_cannot_be_reused(tmp_path):
    env=Static()
    policy=VisualExplorer(env.action_capabilities)
    run_hybrid(env,(),lambda obs:None,seconds=1,max_requests=0,
               recording=Recording(tmp_path),local_policy=policy,cancelled=lambda:True)
    with pytest.raises(ValueError,match="exploration"):
        run_hybrid(Static(),(),lambda obs:None,seconds=1,max_requests=0,
                   recording=Recording(tmp_path),local_policy=policy)
