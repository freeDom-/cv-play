import sqlite3

import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Outcome
from cvplay.engine import run_episode
from cvplay.exploration_memory import PersistentExplorer
from cvplay.markers import MarkerPuzzle
from cvplay.moving import MovingPuzzle
from cvplay.storage import Profile


def test_adaptive_trials_survive_restart(tmp_path):
    profile = Profile(tmp_path)
    caps = MarkerPuzzle.action_capabilities
    model = PersistentExplorer(profile, "markers", "adaptive", caps)
    env = MarkerPuzzle()
    obs = env.observe()
    first = model.decide_action(obs, caps, [], "")
    result = run_episode(env, profile, model, "goal", learn=True, max_steps=1)
    assert result.reward == -1
    restarted = PersistentExplorer(Profile(tmp_path), "markers", "adaptive", caps)
    assert restarted.decide_action(obs, caps, [], "").action != first.action
    with pytest.raises(ValueError, match="scope"):
        restarted.decide_action(obs, ActionCapabilities(("space",)), [], "")


def test_relative_success_survives_relocated_restart(tmp_path):
    profile = Profile(tmp_path)
    caps = MovingPuzzle.action_capabilities
    model = PersistentExplorer(profile, "moving", "relative", caps)
    env = MovingPuzzle()
    run_episode(env, profile, model, "goal", learn=True, max_steps=12)
    restored = PersistentExplorer(Profile(tmp_path), "moving", "relative", caps)
    assert restored.model.relative_attempts == model.model.relative_attempts
    env.reset(29)
    decision = restored.decide_action(env.observe(), caps, [], "")
    assert decision.skill is not None
    assert decision.skill.resolve(env.observe()) == decision.action


def test_evidence_and_memory_are_one_transaction(tmp_path):
    profile = Profile(tmp_path)
    caps = MarkerPuzzle.action_capabilities
    model = PersistentExplorer(profile, "markers", "adaptive", caps)
    obs = MarkerPuzzle().observe()
    action = model.decide_action(obs, caps, [], "").action
    update = model.memory_update(obs, action, Outcome(-1), "native")
    profile.record("test", 0, obs.digest, obs.digest, action.key, "", -1, None)
    with pytest.raises(sqlite3.IntegrityError):
        profile.record("test", 0, obs.digest, obs.digest, action.key, "", -1, None, exploration=update)
    assert PersistentExplorer(profile, "markers", "adaptive", caps).model.attempts == {}
    profile.record("test", 1, obs.digest, obs.digest, action.key, "", -1, None, exploration=update)
    assert PersistentExplorer(profile, "markers", "adaptive", caps).model.attempts


def test_proxy_is_remembered_but_not_qualified(tmp_path):
    profile = Profile(tmp_path)
    caps = MarkerPuzzle.action_capabilities
    model = PersistentExplorer(profile, "markers", "adaptive", caps)
    obs = MarkerPuzzle().observe()
    action = model.decide_action(obs, caps, [], "").action
    update = model.memory_update(obs, action, Outcome(10), "visual_proxy")
    profile.record("test", 0, obs.digest, obs.digest, action.key, "", 10, None,
                   reward_source="visual_proxy", exploration=update)
    restored = PersistentExplorer(profile, "markers", "adaptive", caps)
    assert next(iter(restored.model.attempts.values()))[action] is None
    assert restored.decide_action(obs, caps, [], "").action != action
    assert not profile.candidates()
