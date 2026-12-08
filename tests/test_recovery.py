from PIL import Image
import pytest
from cvplay.actions import ActionCapabilities
from cvplay.core import Action, Observation, Outcome, Skill
from cvplay.plans import Plan, PlanStep
from cvplay.hierarchy import Hierarchy, Subgoal, HierarchyRunner
from cvplay.recovery import RecoveryRunner, run_recovery
from cvplay.storage import Profile
from cvplay.engine import run_episode


def frame(color):
    return Observation.from_image(Image.new("RGB",(32,32),color))


def step(color,key,expect="positive_reward"):
    return PlanStep(Skill(.5,.5,frame(color).pixel(.5,.5),0,Action(key)),expect)


def plan():
    return Hierarchy("recover",(Subgoal("finish",(
        Plan("original",(step("red","a","screen_changed"),step("blue","b"))),
        Plan("alternative",(step("green","c"),)),
    )),))


class ChangedGame:
    allowed_keys = ("a","b","c")
    def reset(self,seed):
        self.color = "red"
        self.actions = []
    def observe(self):
        return frame(self.color)
    def act(self,action):
        self.actions.append(action.key)
        if action.key == "a":
            self.color = "green"
            return Outcome(0,False)
        if action.key == "c" and self.color == "green":
            self.color = "white"
            return Outcome(1,True)
        return Outcome(-1,True)
    def close(self):
        pass


def test_recovery_completes_after_unexpected_state(tmp_path):
    profile = Profile(tmp_path)
    env = ChangedGame()
    env.reset(0)
    baseline = run_episode(env,profile,None,"finish",plan=plan(),max_steps=4)
    assert baseline.steps == 1 and not baseline.plan_completed
    result = run_recovery(profile,"changed",ChangedGame,"finish",plan(),max_steps=4)
    assert result.terminal and result.reward == 1 and result.plan_completed
    assert result.steps == 2


def test_negative_outcome_never_recovered():
    caps = ActionCapabilities(("a","b","c"))
    runner = RecoveryRunner(plan(),caps)
    before,after = frame("red"),frame("green")
    action = runner.propose(before,caps)
    runner.advance(before,action,after,Outcome(-1,False),"native")
    assert runner.propose(after,caps) is None
    assert "negative" in runner.reason


def test_zero_recovery_budget():
    caps = ActionCapabilities(("a","b","c"))
    runner = RecoveryRunner(plan(),caps,max_recoveries=0)
    before,after = frame("red"),frame("green")
    action = runner.propose(before,caps)
    runner.advance(before,action,after,Outcome(0,False),"native")
    assert runner.propose(after,caps) is None
    assert "budget" in runner.reason


def test_ambiguous_alternatives_stop():
    caps = ActionCapabilities(("a","b","c"))
    p = Hierarchy("ambiguous",(Subgoal("finish",(
        Plan("one",(step("red","a"),)),Plan("two",(step("red","b"),)))),))
    runner = RecoveryRunner(p,caps)
    assert runner.propose(frame("red"),caps) is None
    assert "ambiguous" in runner.reason


def test_unknown_failure_stops():
    caps = ActionCapabilities(("a","b","c"))
    p = Hierarchy("test",(Subgoal("finish",(
        Plan("one",(step("red","a"),)),Plan("two",(step("green","c"),)))),))
    runner = RecoveryRunner(p,caps)
    before,after = frame("red"),frame("green")
    action = runner.propose(before,caps)
    runner.advance(before,action,after,Outcome(None,False),"native")
    assert runner.propose(after,caps) is None
    assert "unknown" in runner.reason


def test_unknown_screen_change_does_not_allow_recovery():
    caps = ActionCapabilities(("a","b","c"))
    runner = RecoveryRunner(plan(),caps)
    before,after = frame("red"),frame("green")
    action = runner.propose(before,caps)
    runner.advance(before,action,after,Outcome(None,False),"native")
    assert runner.propose(after,caps) is None
    assert "unknown" in runner.reason


def test_repeated_frame_action_stops():
    caps = ActionCapabilities(("a","b","c"))
    p = Hierarchy("repeat",(Subgoal("finish",(
        Plan("one",(step("red","a"),step("red","a"))),)),))
    runner = RecoveryRunner(p,caps)
    obs = frame("red")
    action = runner.propose(obs,caps)
    runner.advance(obs,action,obs,Outcome(1,False),"native")
    assert runner.propose(obs,caps) is None
    assert "loop" in runner.reason


def test_invalid_budget_before_binding(tmp_path):
    profile = Profile(tmp_path)
    with pytest.raises(ValueError,match="recovery budget"):
        run_recovery(profile,"changed",ChangedGame,"finish",plan(),max_recoveries=True)
    profile.check_environment("other")


def test_paired_recovery_benchmark(tmp_path):
    from cvplay.recovery import benchmark_recovery
    profile = Profile(tmp_path)
    report = benchmark_recovery(profile,"changed",ChangedGame,"finish",plan(),max_steps=4)
    assert report["meets_reference_gate"]
    assert report["candidate"] == 1 and report["baseline"] == 0
    assert all(p["recoveries"] == 1 for p in report["pairs"])
    assert report["promotion"] is False
    assert profile.champion() == (None,[])
    assert not (tmp_path/"sessions").exists()
