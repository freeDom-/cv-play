import pytest
torch=pytest.importorskip("torch")

from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.dqn import DQNTrainer
from cvplay.neural_benchmark import NeuralChain
from cvplay.reasoning_artifacts import ReasoningArtifacts
from cvplay.tuning import CONFIGS,train_tuning,evaluate_tuning


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_tuning_selects_on_development_then_evaluates_frozen_holdout(tmp_path,monkeypatch):
    reset=NeuralChain.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(NeuralChain,"reset",track)
    root=tmp_path/"tuning"
    result=train_tuning(root,workers=2,seed=0)
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])
    assert [r["config"] for r in result["candidates"]]==list(CONFIGS)
    assert len({r["checkpoint"] for r in result["candidates"]})==4
    assert result["accepted"] and not result["holdout_evaluated"] and not result["promotion"]
    selected=result["selected_checkpoint"]
    chosen=next(r for r in result["candidates"] if r["checkpoint"]==selected)
    assert chosen["development"]["summary"]["candidate"]["mean_reward"]>chosen["development"]["summary"]["initial"]["mean_reward"]
    seen.clear()
    evaluated=evaluate_tuning(root,result["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])|set(SPLIT_SEEDS["holdout"])
    assert evaluated["selected_checkpoint"]==selected and evaluated["validated"] and not evaluated["promotion"]
    assert evaluated["holdout_initial_frame_overlap"]==0
    store=ReasoningArtifacts(root)
    payload=store.load("tuning-v1",result["artifact"])
    payload["selected_checkpoint"]=None
    bad=store.save("tuning-v1",payload)
    with pytest.raises(ValueError,match="selection"):
        evaluate_tuning(root,bad)


def test_dqn_learning_rate_is_bounded():
    from cvplay.algorithms import create_algorithm
    policy=create_algorithm("neural-v1",keys=("a","s"),seed=0)
    with pytest.raises(ValueError):
        DQNTrainer(policy,learning_rate=.1)
    trainer=DQNTrainer(policy,learning_rate=.001)
    assert trainer.optimizer.param_groups[0]["lr"]==.001


def test_invalid_worker_count_and_update_budget(tmp_path):
    from cvplay.tuning import _validate_metrics
    path=tmp_path/"invalid"
    with pytest.raises(ValueError,match="worker count"):
        train_tuning(path,workers=5)
    assert not path.exists()
    with pytest.raises(ValueError,match="optimizer-step"):
        _validate_metrics(dict(updates=1,initial_loss=1.,final_loss=1.),CONFIGS[-1])
