from contextlib import closing
import json
import sqlite3
import threading
from unittest.mock import Mock

import pytest

from cvplay.analysis import analyze_session
from cvplay.core import Action, Outcome, Skill
from cvplay.demo import DemoGame, ExplorationModel
from cvplay.engine import run_episode, train_iteration
from cvplay.objectives import VisualObjective
from cvplay.storage import Profile
from cvplay.windows import WindowsGame


def test_objective_proxy_provenance(tmp_path):
    def cue(rgb):
        return {"x": .5, "y": .5, "rgb": list(rgb), "tolerance": 0}
    path = tmp_path / "objective.json"
    path.write_text(json.dumps({"progress": [cue(DemoGame.colors[1])], "terminal": cue(DemoGame.colors[1])}))
    objective = VisualObjective.load(path)
    class Unknown(DemoGame):
        def act(self, action):
            super().act(action)
            return Outcome()
    class Policy:
        def decide(self, obs, allowed_keys, history, goal):
            from cvplay.core import Decision
            return Decision(Action("s"), "test cue", Skill(.5, .5, DemoGame.colors[0], 0, Action("s")))
    p = Profile(tmp_path / "profile")
    result = run_episode(Unknown(), p, Policy(), "goal", learn=True, objective=objective)
    assert result.reward == 1 and result.terminal and result.steps == 1
    assert p.history()[0]["reward_source"] == "visual_proxy"
    assert p.hypotheses()[0]["positive"] == 1
    assert not p.candidates()
    report = analyze_session(p.root, result.session)
    assert report["reward_sources"] == {"visual_proxy": {"positive": 1}}
    assert any(item["type"] == "validate_visual_objective" for item in report["improvements"])
    assert objective.assess(Unknown().observe(), Unknown().observe(), Outcome(5, True)) == Outcome(5, True)
    env = Unknown(); env.reset(1)
    initial = run_episode(env, p, None, "goal", objective=objective)
    assert initial.steps == 0 and initial.terminal
    report = analyze_session(p.root, initial.session)
    assert report["terminal"] and report["complete_recording"]
    assert list((p.root / "sessions" / initial.session).glob("*.png"))
    path.write_text(json.dumps({"progress": [cue((0,0,0))]*2, "terminal": cue((0,0,0))}))
    with pytest.raises(ValueError, match="Duplicate"):
        VisualObjective.load(path)


def test_mixed_rewards_cannot_promote(tmp_path):
    class Mixed(DemoGame):
        def reset(self, seed):
            super().reset(seed)
            self.eval = seed >= 10001
        def act(self, action):
            outcome = super().act(action)
            if self.eval and self.completed == 2:
                return Outcome(None, outcome.terminal)
            return outcome
    p = Profile(tmp_path)
    with pytest.raises(ValueError, match="observable objective rewards"):
        train_iteration(Mixed, p, ExplorationModel(), "discover", episodes=4)
    assert p.champion() == (None, [])
    with pytest.raises(ValueError, match="overlap"):
        train_iteration(DemoGame, p, ExplorationModel(), "discover", seed=10000)


def test_cleanup_on_setup_and_reset_failure(tmp_path):
    class Broken(DemoGame):
        closed = False
        def close(self):
            self.closed = True
    p = Profile(tmp_path)
    env = Broken()
    with pytest.raises(ValueError):
        run_episode(env, p, None, "goal", max_steps=0)
    assert env.closed
    def fail(seed):
        raise RuntimeError("reset")
    env = Broken(); env.reset = fail
    with pytest.raises(RuntimeError, match="reset"):
        train_iteration(lambda: env, p, ExplorationModel(), "goal")
    assert env.closed


def test_promotion_lease_and_nonfinite(tmp_path):
    p = Profile(tmp_path)
    skills = [Skill(.5,.5,(0,0,0),0,Action("a"))]
    assert p.promote(skills, 1, 0, expected_version=None) == 1
    with pytest.raises(RuntimeError, match="changed"):
        p.promote(skills, 2, 1, expected_version=None)
    with pytest.raises(ValueError):
        p.promote(skills, float("nan"), 1)
    assert p.champion()[0] == 1


def test_old_profile_migration_and_hypotheses(tmp_path):
    with closing(sqlite3.connect(tmp_path / "knowledge.sqlite3")) as db, db:
        db.execute("CREATE TABLE evidence(session TEXT,step INTEGER,before_hash TEXT,after_hash TEXT,key TEXT,hypothesis TEXT,reward REAL,skill TEXT,PRIMARY KEY(session,step))")
        db.execute("INSERT INTO evidence VALUES ('s',0,'b','a','a','test',1,NULL)")
    p = Profile(tmp_path)
    assert p.history()[0]["reward_source"] == "native"
    p.record("s",1,"b","a","a","test",-1,None)
    p.record("s",2,"b","a","a","test",None,None)
    assert p.hypotheses()[0]["status"] == "mixed"
    assert p.hypotheses()[0]["unknown"] == 1


def test_windows_stop_latches_after_release():
    env = WindowsGame.__new__(WindowsGame)
    env._stopped = threading.Event()
    env._closed = threading.Event()
    env.user = Mock()
    env.user.GetAsyncKeyState.return_value = 0x8000
    env._watch_stop()
    env.user.GetAsyncKeyState.return_value = 0
    with pytest.raises(InterruptedError, match="stopped"):
        env._check()
    env.user.GetAsyncKeyState.side_effect = OSError("poll failure")
    env._stopped.clear()
    env._watch_stop()
    assert env._stopped.is_set()
