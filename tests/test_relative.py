import json
from unittest.mock import Mock

import pytest
from PIL import Image, ImageDraw

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.anchor_game import AnchorPuzzle
from cvplay.core import Action, Decision, Observation, Skill, matching_skills, compact_skills
from cvplay.discovery import RelativeActionModel
from cvplay.engine import run_episode, train_iteration
from cvplay.relative import Anchor, Region, RelativeSkill, regions
from cvplay.storage import Profile


def frame(*rectangles):
    image = Image.new("RGB", (320, 240), (24, 48, 80))
    draw = ImageDraw.Draw(image)
    for bounds, color in rectangles:
        draw.rectangle(bounds, fill=color)
    return Observation.from_image(image)


YELLOW = (240, 216, 32)
CYAN = (32, 216, 240)
LEFT = ((22, 145, 58, 181), YELLOW)
RIGHT = ((258, 27, 290, 59), YELLOW)
DEST = ((258, 27, 290, 59), CYAN)
CAPS = ActionCapabilities((), ("click", "drag"), ("left",))


def click_skill():
    return RelativeSkill(Anchor((7, 6, 1)), ExtendedAction.parse({"kind": "click", "point": [0, 0], "button": "left"}))


def test_relative_roundtrip_and_relocation():
    skill = click_skill()
    assert Skill.parse(skill.to_dict()) == skill
    left, right = skill.resolve(frame(LEFT)), skill.resolve(frame(RIGHT))
    assert left.point != right.point
    assert left.point[0] < .2 and right.point[0] > .8
    assert skill.resolve(frame()) is None
    assert skill.resolve(frame(LEFT, RIGHT)) is None
    assert RelativeSkill.from_action(frame(LEFT), left) == skill
    assert matching_skills(frame(LEFT), [skill]) == [skill]
    assert compact_skills([skill, skill]) == [skill]


def test_relative_drag_requires_both_unique_anchors():
    skill = RelativeSkill(Anchor((7, 6, 1)),
                          ExtendedAction.parse(dict(kind="drag", point=[0, 0], end=[1, 1],
                                                    button="left", duration_ms=250)), Anchor((1, 6, 7)))
    assert Skill.parse(skill.to_dict()) == skill
    action = skill.resolve(frame(LEFT, DEST))
    assert action.point[0] < .2 < action.end[0]
    assert RelativeSkill.from_action(frame(LEFT, DEST), action) == skill
    assert skill.resolve(frame(LEFT)) is None


@pytest.mark.parametrize("changes", [
    {"schema_version": 4.0},
    {"target": {"color": [True, 6, 1], "min_cells": 3, "max_cells": 384}},
    {"target": {"color": [7, 6, 1], "min_cells": 0, "max_cells": 384}},
    {"action": {"kind": "click", "button": "left", "point": [0, 0]}},
    {"action": {"kind": "hold", "keys": ["a"], "duration_ms": 250}},
])
def test_invalid_relative_schema(changes):
    with pytest.raises(ValueError):
        Skill.parse(click_skill().to_dict() | changes)


def test_model_relative_proposal_must_resolve_to_executed_action():
    obs = frame(LEFT)
    skill = click_skill()
    action = skill.resolve(obs)
    raw = {"action": action.to_dict(), "skill": skill.to_dict()}
    assert CAPS.parse_decision(raw, obs).skill == skill
    for other in (frame(RIGHT), frame(LEFT, RIGHT), None):
        with pytest.raises(ValueError):
            CAPS.parse_decision(raw, other)
    with pytest.raises(ValueError):
        CAPS.parse_decision({"action": None, "skill": skill.to_dict()}, obs)


def test_frozen_relative_skill_dispatch_and_scope(tmp_path):
    profile = Profile(tmp_path)
    skill = click_skill()
    env = AnchorPuzzle()
    env.reset(42)
    action = skill.resolve(env.observe())
    assert action != skill.action
    result = run_episode(env, profile, None, "goal", skills=[skill])
    assert result.terminal and result.reward == 1 and result.model_calls == 0
    events = [json.loads(l) for l in (tmp_path / "sessions" / result.session / "events.jsonl").read_text().splitlines()]
    assert next(e for e in events if e["event"] == "action_request")["action"] == action.to_dict()
    class Restricted(AnchorPuzzle):
        action_capabilities = ActionCapabilities((), ("click",), ("right",))
        def act(self, action):
            pytest.fail("Unauthorized relative skill dispatched")
    assert run_episode(Restricted(), profile, None, "goal", skills=[skill]).steps == 0


def test_train_and_replay_at_unseen_positions(tmp_path):
    profile = Profile(tmp_path)
    result = train_iteration(AnchorPuzzle, profile, RelativeActionModel(), "goal", episodes=4)
    assert result["promoted"] == 1 and result["candidate_score"] == 1
    assert result["coverage"]["shared_initial_frames"] == 0
    version, skills = Profile(tmp_path).champion()
    assert skills == [click_skill()]
    for seed in range(50, 60):
        env = AnchorPuzzle()
        env.reset(seed)
        replay = run_episode(env, profile, None, "goal", skills=skills, version=version)
        assert replay.terminal and replay.steps == 1 and replay.model_calls == 0


def test_mismatched_relative_evidence_is_not_stored(tmp_path):
    env = AnchorPuzzle()
    skill = click_skill()
    model = Mock()
    model.decide_action.return_value = Decision(skill.action, "wrong point", skill)
    profile = Profile(tmp_path)
    assert run_episode(env, profile, model, "goal", learn=True, max_steps=1).reward == -1
    assert not profile.candidates()


def test_anchor_cli_training_and_experiment(tmp_path, capsys):
    from cvplay.cli import main
    prefix = ["--profile", str(tmp_path)]
    main(prefix + ["train-demo", "--game", "anchors", "--offline", "--iterations", "1", "--episodes", "4"])
    assert json.loads(capsys.readouterr().out)["promoted"] == 1
    main(prefix + ["play-demo", "--game", "anchors", "--seed", "48"])
    assert json.loads(capsys.readouterr().out)["terminal"]
    main(prefix + ["experiment-propose", "--game", "anchors"])
    ids = json.loads(capsys.readouterr().out)
    assert len(ids) == 1
    main(prefix + ["experiment-run", ids[0], "--game", "anchors", "--limit", "3"])
    assert json.loads(capsys.readouterr().out)["counts"]["supported"] == 3


def test_mixed_skill_order_and_exact_relative_duplicates():
    relative = click_skill()
    fixed = Skill(.5, .5, (24, 48, 80), 0, Action("a"))
    assert matching_skills(frame(LEFT), [relative, fixed]) == [relative, fixed]
    assert compact_skills([relative, fixed, relative]) == [relative, fixed]


def test_invalid_original_pixel_still_counts_for_anchor_ambiguity():
    anchor = Anchor((7, 6, 1))
    valid = Region(anchor.color, 9, (.25, .25))
    invalid = Region(anchor.color, 9, (.75, .75), False)
    assert anchor.locate([invalid]) is None
    assert anchor.locate([valid, invalid]) is None
    assert anchor.locate([valid]) == valid.point
