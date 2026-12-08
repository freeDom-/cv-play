import threading
import time
from dataclasses import replace

import pytest
from PIL import Image

from cvplay.core import Action, Observation, Outcome, Skill
from cvplay.hybrid import run_hybrid


class Game:
    allowed_keys = ("a","b")
    def __init__(self, changing=False):
        self.owner = threading.get_ident()
        self.count = 0
        self.actions = []
        self.closed = False
        self.changing = changing
    def observe(self):
        assert threading.get_ident() == self.owner
        self.count += 1
        color = "red" if not self.changing or self.count%2 else "blue"
        return Observation.from_image(Image.new("RGB",(4,4),color))
    def act(self,action):
        assert threading.get_ident() == self.owner
        self.actions.append(action)
        return Outcome(1,True)
    def close(self):
        assert threading.get_ident() == self.owner
        self.closed = True


def test_reasoning_only_off_owner_thread():
    env = Game()
    def decide(obs):
        assert threading.get_ident() != env.owner
        assert obs.pixel(.5,.5) == (255,0,0)
        return Action("a")
    result = run_hybrid(env,[],decide,seconds=2,interval_ms=10,max_age_ms=500)
    assert result["terminal"] and result["reasoning_actions"] == 1
    assert env.actions == [Action("a")] and env.closed


def test_local_policy_does_not_wait_for_reasoning():
    env = Game()
    skill = Skill(.5,.5,(255,0,0),0,Action("a"))
    def unexpected(obs):
        pytest.fail("No reasoning request needed")
    result = run_hybrid(env,[skill],unexpected,seconds=1,max_age_ms=500)
    assert result["local_actions"] == 1 and result["reasoning_requests"] == 0


def test_changing_frames_reject_local_actions():
    env = Game(changing=True)
    skill = Skill(.5,.5,(255,0,0),0,Action("a"))
    result = run_hybrid(env,[skill],lambda obs:None,seconds=.2,interval_ms=10,max_requests=0)
    assert result["stale_skips"] > 0 and not env.actions and env.closed


def test_stale_reasoning_and_request_budget():
    env = Game()
    def slow(obs):
        time.sleep(.08)
        return Action("a")
    result = run_hybrid(env,[],slow,seconds=.4,interval_ms=10,max_age_ms=30,max_requests=1)
    assert result["reasoning_requests"] == 1
    assert result["stale_skips"] == 1 and not env.actions


def test_unauthorized_reasoning_fails_closed():
    env = Game()
    with pytest.raises(ValueError,match="allowlist"):
        run_hybrid(env,[],lambda obs:Action("c"),seconds=2,interval_ms=10,max_age_ms=500)
    assert not env.actions and env.closed


def test_cancel_before_any_capture():
    env = Game()
    result = run_hybrid(env,[],lambda obs:Action("a"),cancelled=lambda:True)
    assert result["stop"] == "cancelled"
    assert env.count == 0 and not env.actions and env.closed


def test_worker_failure_is_reported_and_environment_closed():
    env = Game()
    def fail(obs):
        raise OSError("reasoning failed")
    with pytest.raises(RuntimeError, match="Reasoning worker failed"):
        run_hybrid(env,[],fail,seconds=.5,interval_ms=10)
    assert env.closed and not env.actions
