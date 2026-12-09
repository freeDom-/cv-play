from contextlib import closing
from PIL import Image
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation, Outcome
from cvplay.demo import DemoGame
from cvplay.engine import run_episode
from cvplay.novelty import NoveltyExplorer, fingerprint
from cvplay.qualification_v2 import train_comparison, evaluate_comparison
from cvplay.storage import Profile


def test_quantized_fingerprint():
    def obs(color):
        return Observation.from_image(Image.new("RGB", (80, 60), color))
    assert fingerprint(obs((64, 64, 64))) == fingerprint(obs((65, 66, 67)))
    assert fingerprint(obs((64, 64, 64))) != fingerprint(obs((128, 64, 64)))


def test_persistent_novelty_and_native_provenance(tmp_path):
    profile = Profile(tmp_path / "profile")
    caps = ActionCapabilities(DemoGame.allowed_keys)
    model = NoveltyExplorer(profile, "demo", caps)
    game = DemoGame()
    obs = game.observe()
    first = model.decide(obs, caps.keys, [], "").action
    update = model.memory_update(obs, first, Outcome(1), "visual_proxy")
    with closing(profile.connect()) as db, db:
        update.write(db)
    model.observe_outcome(obs, first, Outcome(1), "visual_proxy")
    reopened = NoveltyExplorer(profile, "demo", caps)
    assert reopened.diagnostics()["visits"] == 1
    assert reopened.visits[fingerprint(obs)][first] == (1, 0)
    assert reopened.decide(obs, caps.keys, [], "").action != first
    with closing(profile.connect()) as db, db, pytest.raises(RuntimeError, match="changed"):
        update.write(db)
    with pytest.raises(ValueError):
        reopened.decide(obs, ("a",), [], "")
    game.close()


def test_episode_commits_visits(tmp_path):
    profile = Profile(tmp_path / "profile")
    caps = ActionCapabilities(DemoGame.allowed_keys)
    model = NoveltyExplorer(profile, "demo", caps)
    result = run_episode(DemoGame(), profile, model, "learn",
                         learn=True, mode="train", max_steps=6,
                         expected_capabilities=caps, refresh_unchanged=True)
    reopened = NoveltyExplorer(profile, "demo", caps)
    assert reopened.diagnostics() == model.diagnostics()
    assert reopened.diagnostics()["visits"] == result.steps
    assert sum(p for b in reopened.visits.values() for _, p in b.values()) <= result.steps


def test_novelty_comparison_replays(tmp_path):
    root = tmp_path / "compare"
    result = train_comparison(root, games=("racing",),
                              algorithms=("adaptive-v1", "relative-v1", "novelty-v1"),
                              episodes=2, steps=3, repetitions=1)
    row = result["games"]["racing"]["algorithms"]["novelty-v1"][0]
    assert row["novelty"]["visits"] == sum(r["steps"] for r in row["training"])
    assert not result["holdout_evaluated"]
    assert evaluate_comparison(root, result["artifact"])["holdout_evaluated"]


def test_exploitation_is_periodic_and_loop_bounded(tmp_path):
    profile = Profile(tmp_path / "profile")
    caps = ActionCapabilities(DemoGame.allowed_keys)
    model = NoveltyExplorer(profile, "demo", caps)
    game = DemoGame()
    obs = game.observe()
    first = model.decide(obs, caps.keys, [], "").action
    for action, reward in ((first, 1), (model.decide(obs, caps.keys, [], "").action, 1)):
        # Record two successful visits, simulating a repeated useful action.
        with closing(profile.connect()) as db, db:
            model.memory_update(obs, action, Outcome(reward), "native").write(db)
        model.observe_outcome(obs, action, Outcome(reward), "native")
    assert model.decide(obs, caps.keys, [], "").action == first
    history = [dict(before=obs.digest, key=first.key)] * 2
    assert model.decide(obs, caps.keys, history, "").action != first
    game.close()
