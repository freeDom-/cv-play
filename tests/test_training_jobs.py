import json
from contextlib import closing

import pytest

from cvplay.anchor_game import AnchorPuzzle
from cvplay.demo import DemoGame
from cvplay.storage import Profile
from cvplay.training import TrainingJobs, TrainingSpec


def spec(**changes):
    return TrainingSpec.parse(dict(environment="stages", goal="Complete stages", explorer="adaptive",
                                   iterations=2, episodes=4, max_steps=20, allow_efficient_ties=False) | changes)


def test_job_checkpoint_restart_and_seed_reservation(tmp_path):
    store = TrainingJobs(Profile(tmp_path))
    ident = store.create(spec(), DemoGame)
    assert store.run_one(ident, "stages", DemoGame)
    first = store.get(ident)
    assert first["completed"] == 1 and first["state"] == "queued"
    store.request(ident, "pause")
    restarted = TrainingJobs(Profile(tmp_path))
    assert restarted.get(ident)["state"] == "paused"
    assert restarted.run_one(ident, "stages", DemoGame)
    result = restarted.get(ident)
    assert result["state"] == "complete" and result["completed"] == 2
    assert set(result["results"][0]["training_seeds"]).isdisjoint(result["results"][1]["training_seeds"])
    assert not restarted.run_one(ident, "stages", DemoGame)


def test_running_claim_pause_cancel_and_recover(tmp_path, monkeypatch):
    store = TrainingJobs(Profile(tmp_path))
    ident = store.create(spec(iterations=3), DemoGame)
    other = store.create(spec(), DemoGame)
    def pause(*args, **kwargs):
        with pytest.raises(RuntimeError, match="claimed"):
            store.run_one(other, "stages", DemoGame)
        store.request(ident, "pause")
        return {"training_seeds": [0]}
    monkeypatch.setattr("cvplay.training.train_iteration", pause)
    assert store.run_one(ident, "stages", DemoGame)
    assert store.get(ident)["state"] == "paused"
    def cancel(*args, **kwargs):
        store.request(ident, "cancel")
        with pytest.raises(ValueError, match="Cancellation"):
            store.request(ident, "pause")
        return {"training_seeds": [1]}
    monkeypatch.setattr("cvplay.training.train_iteration", cancel)
    assert store.run_one(ident, "stages", DemoGame)
    assert store.get(ident)["state"] == "cancelled"
    with closing(store.connect()) as db, db:
        db.execute("UPDATE jobs SET state='running',token='abandoned' WHERE id=?", (other,))
    store.recover(other)
    assert store.get(other)["state"] == "paused"
    assert store.get(other)["completed"] == 0


def test_job_failure_preserves_completed_checkpoints(tmp_path, monkeypatch):
    store = TrainingJobs(Profile(tmp_path))
    ident = store.create(spec(), DemoGame)
    assert store.run_one(ident, "stages", DemoGame)
    def failure(*args, **kwargs):
        raise OSError("private failure")
    monkeypatch.setattr("cvplay.training.train_iteration", failure)
    with pytest.raises(OSError):
        store.run_one(ident, "stages", DemoGame)
    result = store.get(ident)
    assert result["state"] == "paused" and result["completed"] == 1
    assert result["error"] == "OSError"
    with pytest.raises(ValueError, match="scope mismatch"):
        store.run_one(ident, "stages", AnchorPuzzle)


def test_training_cli(tmp_path, capsys):
    from cvplay.cli import main
    prefix = ["--profile", str(tmp_path)]
    main(prefix + ["training-create", "--game", "anchors", "--iterations", "2", "--episodes", "2"])
    ident = capsys.readouterr().out.strip()
    main(prefix + ["training-run", ident, "--game", "anchors", "--limit", "2"])
    result = json.loads(capsys.readouterr().out)
    assert result["state"] == "complete" and result["completed"] == 2
    assert result["results"][0]["promoted"] == 1


def test_pause_between_iterations_is_not_implicitly_resumed(tmp_path):
    store = TrainingJobs(Profile(tmp_path))
    ident = store.create(spec(), DemoGame)
    store.request(ident, "pause")
    assert not store.run_one(ident, "stages", DemoGame, resume=False)
    assert store.get(ident)["completed"] == 0
    assert store.get(ident)["state"] == "paused"
    assert store.run_one(ident, "stages", DemoGame, resume=True)


def test_job_spec_rejects_unbounded_goal():
    with pytest.raises(ValueError, match="goal"):
        spec(goal=" "*1001 + "goal")
