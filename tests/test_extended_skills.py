import json
from unittest.mock import Mock

import pytest

from cvplay.actions import ActionCapabilities, ExtendedAction, action_dict
from cvplay.core import Action, Decision, ExtendedSkill, Skill, matching_skills, compact_skills, Outcome
from cvplay.demo import ActionExplorationModel
from cvplay.engine import run_episode, train_iteration
from cvplay.experiments import Experiment, ExperimentStore
from cvplay.models import OpenAIModel
from cvplay.storage import Profile
from cvplay.targets import TargetPuzzle

CAPS = TargetPuzzle.action_capabilities
CLICK = {"kind": "click", "point": [.25, .25], "button": "left"}
HOLD = {"kind": "hold", "keys": ["space"], "duration_ms": 250}
DRAG = {"kind": "drag", "point": [.25, .5], "end": [.75, .5], "button": "left", "duration_ms": 250}


def raw_skill(action=CLICK, rgb=TargetPuzzle.colors[0]):
    return {"schema_version": 3, "all": [{"x": .5, "y": .5, "rgb": list(rgb), "tolerance": 0}],
            "action": action}


def test_skill_schema_and_composite_roundtrip():
    raw = raw_skill()
    raw["all"].append(dict(raw["all"][0], x=.75))
    skill = Skill.parse(raw)
    assert isinstance(skill, ExtendedSkill)
    assert skill.to_dict() == raw
    assert skill.matches(TargetPuzzle().observe())
    assert matching_skills(TargetPuzzle().observe(), [skill]) == [skill]
    simple = Skill.parse(raw_skill())
    assert compact_skills([skill, simple]) == [simple]
    legacy = Skill(.5, .5, (1, 2, 3), 0, Action("space"))
    assert Skill.parse(legacy.to_dict()) == legacy
    with pytest.raises(ValueError, match="legacy"):
        Skill(.5, .5, (1, 2, 3), 0, ExtendedAction.parse(CLICK))


@pytest.mark.parametrize("raw", [
    raw_skill() | {"schema_version": 3.0},
    raw_skill() | {"all": []},
    raw_skill() | {"all": raw_skill()["all"] * 17},
    raw_skill() | {"action": HOLD | {"duration_ms": 1001}},
    raw_skill() | {"action": {"kind": "tap", "key": "space"}},
    raw_skill() | {"key": "space"},
])
def test_invalid_extended_skill(raw):
    with pytest.raises(ValueError):
        Skill.parse(raw)


def test_model_decision_must_match_action_and_scope(monkeypatch):
    model = OpenAIModel("http://localhost:8080/v1", "test")
    chat = Mock(return_value={"action": CLICK, "skill": raw_skill()})
    monkeypatch.setattr(model, "_chat", chat)
    result = model.decide_action(TargetPuzzle().observe(), CAPS, [], "goal")
    assert result.skill.action == result.action == ExtendedAction.parse(CLICK)
    assert "schema_version: 3" in chat.call_args.args[2]
    for raw in ({"action": HOLD, "skill": raw_skill()},
                {"action": None, "skill": raw_skill()},
                {"action": CLICK | {"button": "right"}, "skill": raw_skill(CLICK | {"button": "right"})}):
        with pytest.raises(ValueError):
            CAPS.parse_decision(raw)
    with pytest.raises(ValueError):
        Decision.parse({"key": "space", "skill": raw_skill()}, CAPS.keys)


def test_persistent_evidence_and_native_qualification(tmp_path):
    profile = Profile(tmp_path)
    skill = Skill.parse(raw_skill())
    model = Mock()
    model.decide_action.return_value = Decision(skill.action, "click", skill)
    result = run_episode(TargetPuzzle(), profile, model, "goal", learn=True, max_steps=1)
    assert result.reward == 1
    assert Profile(tmp_path).candidates() == [skill]
    model.observe_action_outcome.assert_called_once()
    profile.record("proxy", 0, "a", "b", skill.action.key, "", -1, skill, reward_source="visual_proxy")
    assert profile.candidates() == [skill]
    profile.record("negative", 0, "a", "b", skill.action.key, "", -1, skill)
    assert not profile.candidates()
    for reward, source in ((None, "native"), (1, "visual_proxy")):
        other = Profile(tmp_path / str(reward))
        other.record("test", 0, "a", "b", skill.action.key, "", reward, skill, reward_source=source)
        assert not other.candidates()


def test_mismatched_cue_not_learned(tmp_path):
    model = Mock()
    skill = Skill.parse(raw_skill(rgb=(0, 0, 0)))
    model.decide_action.return_value = Decision(skill.action, "", skill)
    profile = Profile(tmp_path)
    assert run_episode(TargetPuzzle(), profile, model, "goal", learn=True, max_steps=1).reward == 1
    assert not profile.candidates()


def test_scope_and_conflicting_actions(tmp_path):
    skill = Skill.parse(raw_skill())
    other = Skill.parse(raw_skill(HOLD))
    assert run_episode(TargetPuzzle(), Profile(tmp_path / "conflict"), None, "goal", skills=[skill, other]).steps == 0

    class Restricted(TargetPuzzle):
        action_capabilities = ActionCapabilities(CAPS.keys, ("hold",))
        def act(self, action):
            pytest.fail("unauthorized skill must not dispatch")

    assert run_episode(Restricted(), Profile(tmp_path / "restricted"), None, "goal", skills=[skill]).steps == 0


def test_offline_extended_training_restart_and_rollback(tmp_path):
    profile = Profile(tmp_path)
    model = ActionExplorationModel()
    result = train_iteration(TargetPuzzle, profile, model, "Discover targets", episodes=6)
    assert result["promoted"] == 1 and result["candidate_score"] == 3
    assert result["candidate_skills"] == 3
    version, skills = Profile(tmp_path).champion()
    assert {s.action.kind for s in skills} == {"click", "hold", "drag"}
    for seed in range(3):
        env = TargetPuzzle()
        env.reset(seed)
        replay = run_episode(env, profile, None, "play", skills=skills, version=version)
        assert replay.terminal and replay.reward == 3 and replay.steps == 3
        assert replay.model_calls == replay.tool_calls == replay.http_requests == 0
    assert train_iteration(TargetPuzzle, profile, model, "Discover targets", episodes=3)["promoted"] is None
    other = profile.promote([skills[0]], 4, 3, expected_version=version)
    restored = profile.rollback(version, expected_version=other)
    assert Profile(tmp_path).champion() == (restored, skills)


def test_extended_experiment_and_cli(tmp_path, capsys):
    from cvplay.cli import main
    path = tmp_path / "targets"
    prefix = ["--profile", str(path)]
    main(prefix + ["train-demo", "--game", "targets", "--offline", "--iterations", "1", "--episodes", "6"])
    assert json.loads(capsys.readouterr().out)["promoted"] == 1
    main(prefix + ["play-demo", "--game", "targets", "--seed", "2"])
    assert json.loads(capsys.readouterr().out)["reward"] == 3
    main(prefix + ["experiment-propose", "--game", "targets"])
    ids = json.loads(capsys.readouterr().out)
    assert len(ids) == 3
    main(prefix + ["experiment-run", ids[0], "--game", "targets", "--limit", "3"])
    trial = json.loads(capsys.readouterr().out)
    assert trial["counts"] == {"supported": 1, "contradicted": 0, "inconclusive": 2}
    assert Skill.parse(trial["spec"]["skill"]).to_dict() == trial["spec"]["skill"]
    # Rejected unauthorized queued action must never reach an environment.
    spec = Experiment("targets", "test", Skill.parse(raw_skill(CLICK | {"button": "right"})), "positive_reward", 20001, 3)
    manifest = tmp_path / "bad.json"
    manifest.write_text(json.dumps(spec.describe()))
    with pytest.raises(SystemExit):
        main(prefix + ["experiment-queue", str(manifest)])


def test_structured_action_history_survives_restart(tmp_path):
    profile = Profile(tmp_path)
    action = ExtendedAction.parse(CLICK)
    model = Mock()
    model.decide_action.return_value = Decision(action, "click")
    run_episode(TargetPuzzle(), profile, model, "goal", learn=True, max_steps=1)
    profile.record("tap", 0, "a", "b", "space", "", -1, None)
    profile.record("opaque", 0, "a", "b", "action-v2:invalid", "", None, None)
    entries = Profile(tmp_path).history()
    assert entries[0]["key"] == action.key
    assert entries[0]["action"] == CLICK
    assert entries[1]["action"] == {"kind": "tap", "key": "space"}
    assert entries[2]["key"] == "action-v2:invalid"
    assert "action" not in entries[2]
    next_model = Mock()
    next_model.decide_action.return_value = Decision(None)
    run_episode(TargetPuzzle(), Profile(tmp_path), next_model, "goal", learn=True)
    assert next_model.decide_action.call_args.args[2] == entries


def test_experiment_proposals_skip_out_of_scope_candidates(tmp_path, capsys):
    from cvplay.cli import main
    profile = Profile(tmp_path)
    profile.bind_environment("targets")
    good = Skill.parse(raw_skill())
    bad = Skill.parse(raw_skill(CLICK | {"button": "right"}))
    for index, skill in enumerate((good, bad)):
        profile.record("test", index, "a", "b", skill.action.key, "", 1, skill)
    assert len(profile.candidates()) == 2
    main(["--profile", str(tmp_path), "experiment-propose", "--game", "targets"])
    ids = json.loads(capsys.readouterr().out)
    assert len(ids) == 1
    assert ExperimentStore(profile).get(ids[0])["spec"]["skill"] == good.to_dict()
