from cvplay.actions import ActionCapabilities
from cvplay.core import Outcome
from cvplay.discovery import RelativeActionModel
from cvplay.engine import run_episode, train_iteration
from cvplay.moving import MovingPuzzle
from cvplay.relative import RelativeSkill
from cvplay.storage import Profile


def test_relative_memory_reuses_outcomes_on_relocated_layouts():
    env = MovingPuzzle()
    model = RelativeActionModel()
    caps = env.action_capabilities
    first = env.observe()
    decision = model.decide_action(first, caps, [], "")
    assert isinstance(decision.skill, RelativeSkill)
    model.observe_action_outcome(first, decision.action, Outcome(-1), "native")
    env.reset(15)
    second = env.observe()
    assert second.digest != first.digest
    next_decision = model.decide_action(second, caps, [], "")
    assert next_decision.skill != decision.skill
    assert isinstance(next_decision.skill, RelativeSkill)
    model.observe_action_outcome(second, next_decision.action, Outcome(1), "native")
    env.reset(16)
    third = model.decide_action(env.observe(), caps, [], "")
    assert third.skill == next_decision.skill
    assert third.action == third.skill.resolve(env.observe())


def test_randomized_dynamic_reference_learning_and_frozen_holdout(tmp_path):
    profile = Profile(tmp_path)
    result = train_iteration(MovingPuzzle, profile, RelativeActionModel(), "goal",
                             episodes=8, max_steps=40)
    assert result["promoted"] == 1 and result["candidate_score"] == 2
    assert result["coverage"]["shared_initial_frames"] == 0
    version, skills = profile.champion()
    assert len(skills) == 2 and all(isinstance(s, RelativeSkill) for s in skills)
    for seed in range(500, 530):
        env = MovingPuzzle()
        env.reset(seed)
        replay = run_episode(env, profile, None, "goal", skills=skills, version=version)
        assert replay.terminal and replay.reward == 2 and replay.steps == 2
        assert replay.model_calls == replay.http_requests == replay.tool_calls == 0


def test_relative_proxy_and_scope_cannot_authorize_replay():
    env = MovingPuzzle()
    model = RelativeActionModel()
    obs = env.observe()
    first = model.decide_action(obs, env.action_capabilities, [], "")
    model.observe_action_outcome(obs, first.action, Outcome(10), "visual_proxy")
    env.reset(27)
    next_obs = env.observe()
    second = model.decide_action(next_obs, env.action_capabilities, [], "")
    assert second.skill != first.skill
    model.observe_action_outcome(next_obs, second.action, Outcome(1), "native")
    env.reset(28)
    restricted = ActionCapabilities((), ("click",), ("right",))
    decision = model.decide_action(env.observe(), restricted, [], "")
    assert decision.action is None or decision.action.button == "right"
