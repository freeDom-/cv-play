from PIL import Image, ImageDraw
import pytest

from cvplay.actions import ActionCapabilities, ExtendedAction
from cvplay.core import Observation, Outcome
from cvplay.relative import regions
from cvplay.relational_learning import (
    RelationalPolicy, action_identity, scene_descriptor, scene_state,
    learn_values, restore_values, snapshot,
)
from cvplay.qualification_v2 import train_comparison, evaluate_comparison


def scene(offset):
    image = Image.new("RGB", (320, 240), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    draw.rectangle((30+offset, 40, 69+offset, 79), fill=(240, 32, 32))
    draw.rectangle((130+offset, 100, 169+offset, 139), fill=(32, 224, 32))
    return Observation.from_image(image)


def test_relative_state_and_click_identity():
    a, b = scene(0), scene(40)
    ra, rb = regions(a), regions(b)
    assert scene_descriptor(ra) == scene_descriptor(rb)
    assert scene_state(a, ra, 0) == scene_state(b, rb, 0)
    assert scene_state(a, ra, 0) != scene_state(a, ra, 1)
    red_a = next(r for r in ra if r.color == (7, 1, 1))
    red_b = next(r for r in rb if r.color == (7, 1, 1))
    def click(region):
        return ExtendedAction.parse(dict(kind="click", point=region.point, button="left"))
    assert action_identity(a, click(red_a), ra) == action_identity(b, click(red_b), rb)


def test_source_prior_cannot_be_frozen_or_supply_target_value():
    obs = scene(0)
    state = scene_state(obs, regions(obs), 0)
    caps = ActionCapabilities(("a", "s"))
    source = {(state, "s"): (4., 4)}
    with pytest.raises(ValueError):
        RelationalPolicy({}, 1, source=source)
    values = {}
    model = RelationalPolicy(values, 1, training=True, source=source)
    chosen = model.decide(obs, caps.keys, [], "").action
    assert chosen.key == "s" and model.source_proposals == 1
    assert not values
    model.observe_outcome(obs, chosen, Outcome(-1, True), "native")
    assert learn_values(values, model.trials)
    assert values[state, "s"] == (-1., 1)
    assert source[state, "s"] == (4., 4)
    other = RelationalPolicy(values, 1, training=True, source=source)
    other.decide(obs, caps.keys, [], "")
    assert other.source_proposals == 0
    assert restore_values(snapshot(values)) == values


def test_transfer_comparison_replays_native_target_only(tmp_path):
    root = tmp_path / "compare"
    report = train_comparison(root, games=("racing",),
                              algorithms=("relational-v1", "relational-transfer-v1"),
                              episodes=2, steps=3, repetitions=1)
    arms = report["games"]["racing"]["algorithms"]
    assert arms["relational-v1"][0]["relational"]["source"] is None
    transfer = arms["relational-transfer-v1"][0]
    source = transfer["relational"]["source"]
    assert source["game"] != "racing"
    assert len(source["training"]) == len(transfer["training"]) == 2
    assert transfer["relational"]["source_authority"] == "candidate-only"
    assert evaluate_comparison(root, report["artifact"])["holdout_evaluated"]


def test_source_negative_feedback_blocks_incomplete_episode_and_frozen_abstains():
    obs = scene(0)
    state = scene_state(obs, regions(obs), 0)
    caps = ActionCapabilities(("a", "s"))
    source = {(state, "s"): (4., 4)}
    blocked = set()
    a = RelationalPolicy({}, 1, training=True, source=source, source_blocked=blocked)
    decision = a.decide(obs, caps.keys, [], "")
    a.observe_outcome(obs, decision.action, Outcome(-1, False), "native")
    assert blocked == {(state, "s")}
    assert not learn_values({}, a.trials)
    b = RelationalPolicy({}, 1, training=True, source=source, source_blocked=blocked)
    b.decide(obs, caps.keys, [], "")
    assert not b.source_proposals
    assert RelationalPolicy({}, 1).decide(obs, caps.keys, [], "").action is None


def test_progress_does_not_forget_older_episode_feedback():
    obs = scene(0)
    model = RelationalPolicy({}, 1, training=True)
    history = []
    for step in range(25):
        decision = model.decide(obs, ("a", "s"), history[-20:], "")
        reward = 1 if step == 0 else 0
        model.observe_outcome(obs, decision.action, Outcome(reward, False), "native")
        history.append(dict(before=obs.digest, key=decision.action.key,
                            reward=reward, reward_source="native"))
    assert model.progress == 1
