import json
from contextlib import closing

import pytest

from cvplay.cli import main
from cvplay.demo import DemoGame, ExplorationModel
from cvplay.core import Outcome
from cvplay.engine import run_episode, train_iteration
from cvplay.experiments import Experiment, ExperimentStore
from cvplay.puzzle import GatePuzzle
from cvplay.storage import Profile


def spec(**changes):
    return Experiment.parse(dict(environment="stages", hypothesis="red responds to s",
                                 skill={"x": .5, "y": .5, "rgb": [220,40,40], "tolerance": 0, "key": "s"},
                                 expected="positive_reward", seed=20001, trials=3) | changes)


def test_persistent_experiment_and_no_promotion(tmp_path):
    profile = Profile(tmp_path)
    store = ExperimentStore(profile)
    ident = store.enqueue(spec())
    assert store.enqueue(spec()) == ident
    assert store.run_one(ident, "stages", DemoGame)
    store = ExperimentStore(Profile(tmp_path))
    assert store.get(ident)["state"] == "queued"
    with pytest.raises(ValueError, match="mismatch"):
        store.run_one(ident, "gates", GatePuzzle)
    assert store.run_one(ident, "stages", DemoGame)
    assert store.run_one(ident, "stages", DemoGame)
    assert not store.run_one(ident, "stages", DemoGame)
    result = store.get(ident)
    assert result["state"] == "complete"
    assert result["counts"] == {"supported": 1, "contradicted": 0, "inconclusive": 2}
    assert [r["number"] for r in result["results"]] == [0,1,2]
    assert profile.history() == [] and profile.champion() == (None, [])


def test_recovery_and_exclusive_claim(tmp_path):
    store = ExperimentStore(Profile(tmp_path))
    ident = store.enqueue(spec())
    with closing(store.connect()) as db, db:
        db.execute("UPDATE experiments SET state='running',token='old' WHERE id=?", (ident,))
    with pytest.raises(RuntimeError, match="claimed"):
        store.run_one(ident, "stages", DemoGame)
    store.recover(ident)
    assert store.get(ident)["state"] == "paused"
    def failure():
        raise OSError("test")
    with pytest.raises(OSError):
        store.run_one(ident, "stages", failure)
    assert store.get(ident)["error"] == "OSError"
    assert store.run_one(ident, "stages", DemoGame)
    assert store.get(ident)["results"][0]["number"] == 0


def test_unknown_reward_and_contradiction(tmp_path):
    class Unknown(DemoGame):
        def act(self, action):
            super().act(action)
            return Outcome()
    store = ExperimentStore(Profile(tmp_path))
    for factory, expected, verdict in [(Unknown, "positive_reward", "inconclusive"),
                                       (Unknown, "screen_changed", "supported"),
                                       (DemoGame, "nonpositive_reward", "contradicted")]:
        ident = store.enqueue(spec(seed=20001, trials=1, expected=expected))
        store.run_one(ident, "stages", factory)
        assert store.get(ident)["results"][0]["verdict"] == verdict


@pytest.mark.parametrize("changes", [{"trials": True}, {"trials": 101}, {"seed": 10000}, {"expected": "anything"}, {"environment": "../game"}])
def test_invalid_experiment(changes):
    with pytest.raises(ValueError):
        spec(**changes)


def test_second_game_and_proposal(tmp_path):
    profile = Profile(tmp_path)
    result = train_iteration(GatePuzzle, profile, ExplorationModel(), "Open gates", episodes=8)
    assert result["candidate_score"] == 4 and result["promoted"] == 1
    version, skills = Profile(tmp_path).champion()
    assert len(skills) == 4 and all((s.x,s.y) != (.5,.5) for s in skills)
    for seed in range(4):
        env = GatePuzzle(); env.reset(seed)
        episode = run_episode(env, profile, None, "Open gates", skills=skills, version=version)
        assert episode.terminal and episode.reward == 4 and episode.model_calls == 0
    store = ExperimentStore(profile)
    ids = store.propose("gates")
    assert len(ids) == 4 and store.propose("gates") == ids
    assert all(store.get(i)["state"] == "queued" for i in ids)


def test_cli_profile_binding(tmp_path, capsys):
    profile = str(tmp_path / "p")
    main(["--profile", profile, "train-demo", "--game", "gates", "--episodes", "8", "--iterations", "1"])
    capsys.readouterr()
    main(["--profile", profile, "experiment-propose", "--game", "gates"])
    ids = json.loads(capsys.readouterr().out)
    main(["--profile", profile, "experiment-run", ids[0], "--game", "gates", "--limit", "2"])
    assert len(json.loads(capsys.readouterr().out)["results"]) == 2
    with pytest.raises(ValueError, match="different environment"):
        main(["--profile", profile, "play-demo"])
