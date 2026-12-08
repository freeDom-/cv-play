from contextlib import closing
import pytest

torch=pytest.importorskip("torch")

from cvplay.actions import ExtendedAction
from cvplay.actor_benchmark import ActorChallenge
from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.demonstrations import DemonstrationStore,record_demonstration
from cvplay.imitation import train_imitation,evaluate_imitation
from cvplay.neural_benchmark import NeuralChain
from cvplay.neural_training import ReadOnlyNeuralProfile
from cvplay.storage import Profile


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def operator_actions(game,seed):
    # Test-only operator oracle. The recorder and student receive actions and
    # actual rendered frames, never these private simulator fields.
    if game=="neural-chain":
        env=NeuralChain()
        env.reset(seed)
        return [env.allowed_keys[env.first],env.allowed_keys[1-env.first]]
    env=ActorChallenge()
    env.reset(seed)
    return [dict(kind="click",point=[(.25,.75)[env.side],.5],button="left"),
            dict(kind="hold",keys=["a"],duration_ms=env.duration)]


@pytest.mark.parametrize("game",["neural-chain","actor-challenge"])
def test_imitation_from_reserved_operator_demonstrations(tmp_path,game):
    root=tmp_path/game
    profile=Profile(root)
    for split in ("train","development"):
        for seed in SPLIT_SEEDS[split]:
            record=record_demonstration(profile,game,split=split,seed=seed,
                                        operator_actions=operator_actions(game,seed))
            assert record["source"]=="operator-sequence"
    store=DemonstrationStore(profile,game)
    assert len(store.records())==16
    result=train_imitation(profile,game,epochs=80,seed=0)
    metrics=result["training"]["metrics"]
    assert metrics["training_examples"]==16 and metrics["development_examples"]==16
    assert metrics["training_accuracy"]==1 and metrics["development_accuracy"]>=.875
    assert not metrics["development_used_for_updates"]
    assert not (set(result["training"]["training_sessions"])&set(result["training"]["development_sessions"]))
    with closing(profile.connect()) as db:
        before=db.execute("SELECT COUNT(*) FROM evidence").fetchone()
    report=evaluate_imitation(root,game,result["checkpoint"])
    assert report["split_isolation_verified"] and not report["teacher_training_history_verified"]
    assert report["summary"]["candidate"]["mean_reward"]>0
    assert report["summary"]["candidate"]["mean_reward"]>report["summary"]["initial"]["mean_reward"]
    assert report["summary"]["candidate"]["http_requests"]==0 and not report["promotion"]
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM evidence").fetchone()==before
    teacher=Profile(tmp_path/(game+"-teacher-data"))
    seed=SPLIT_SEEDS["train"][0]
    record=record_demonstration(teacher,game,split="train",seed=seed,teacher_root=root,
                                teacher_checkpoint=result["checkpoint"])
    assert record["source"]=="frozen-agent" and record["source_id"]==result["checkpoint"]
    assert len(DemonstrationStore(ReadOnlyNeuralProfile(teacher.root),game).records())==1


def test_rejects_bad_split_failed_and_corrupted_demonstrations(tmp_path):
    root=tmp_path/"demos"
    profile=Profile(root)
    with pytest.raises(ValueError):
        record_demonstration(profile,"neural-chain",split="train",seed=SPLIT_SEEDS["holdout"][0],operator_actions=["a","s"])
    seed=SPLIT_SEEDS["train"][0]
    actions=operator_actions("neural-chain",seed)
    with pytest.raises(ValueError):
        record_demonstration(profile,"neural-chain",split="train",seed=seed,operator_actions=["s" if actions[0]=="a" else "a"])
    good=record_demonstration(profile,"neural-chain",split="train",seed=seed,operator_actions=actions)
    dev=SPLIT_SEEDS["development"][0]
    record_demonstration(profile,"neural-chain",split="development",seed=dev,operator_actions=operator_actions("neural-chain",dev))
    store=DemonstrationStore(profile,"neural-chain")
    assert len(store.records())==2
    path=root/"sessions"/good["session"]/(good["initial_frame"]+".png")
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="checksum"):
        train_imitation(profile,"neural-chain",epochs=1)


def test_operator_provenance_and_aggregate_admission(tmp_path,monkeypatch):
    from cvplay import demonstrations
    from cvplay.storage import canonical
    import json
    profile=Profile(tmp_path)
    game="actor-challenge"
    seed=SPLIT_SEEDS["train"][0]
    actions=operator_actions(game,seed)
    with pytest.raises(ValueError,match="sequence"):
        record_demonstration(profile,game,split="train",seed=seed,operator_actions=actions+["a"])
    good=record_demonstration(profile,game,split="train",seed=seed,operator_actions=actions)
    store=DemonstrationStore(profile,game)
    with closing(store.connect()) as db:
        used=db.execute("SELECT SUM(bytes) FROM demonstrations").fetchone()[0]
    monkeypatch.setattr(demonstrations,"MAX_DATA_BYTES",used)
    with pytest.raises(ValueError,match="budget"):
        record_demonstration(profile,game,split="train",seed=seed,operator_actions=actions)
    with closing(store.connect(write=True)) as db,db:
        record=dict(good,source_id="0"*64)
        db.execute("UPDATE demonstrations SET record=? WHERE session=?",(canonical(record),good["session"]))
    with pytest.raises(ValueError,match="scope or split"):
        train_imitation(profile,game,epochs=1)
