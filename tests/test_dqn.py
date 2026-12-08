from contextlib import closing
import pytest

torch=pytest.importorskip("torch")

from cvplay.algorithms import create_algorithm
from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.dqn import DQNTrainer,bellman_targets,train_dqn,evaluate_dqn,TARGET_INTERVAL
from cvplay.neural_benchmark import NeuralChain
from cvplay.replay import Transition
from cvplay.storage import Profile


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_native_terminal_vs_truncation():
    rewards=torch.tensor([1.,0.,-1.])
    terminal=torch.tensor([True,False,True])
    future=torch.tensor([9.,2.,9.])
    assert bellman_targets(rewards,terminal,future,.5).tolist()==[1.,1.,-1.]
    with pytest.raises(ValueError):
        bellman_targets(rewards,terminal.float(),future)


def test_dqn_rejects_proxy_reward_before_update():
    env=NeuralChain()
    env.reset(SPLIT_SEEDS["train"][0])
    frame=env.observe().png
    policy=create_algorithm("neural-v1",keys=env.allowed_keys,seed=0)
    trainer=DQNTrainer(policy)
    before=policy.export_state()
    for reward,source in ((1,"visual_proxy"),(None,"native")):
        transition=Transition("a"*32,0,frame,frame,"a",reward,source,True)
        with pytest.raises(ValueError):
            trainer.update([transition])
    assert trainer.updates==0 and policy.export_state()==before


def test_reserved_dqn_learns_delayed_native_reward(tmp_path,monkeypatch):
    reset=NeuralChain.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(NeuralChain,"reset",track)
    root=tmp_path/"dqn"
    report=train_dqn(root,episodes=80,seed=0)
    assert set(seen)==set(SPLIT_SEEDS["train"])
    assert report["training"]["updates"]==320 and not report["holdout_evaluated"]
    assert report["training"]["final_loss"] is not None
    profile=Profile(root)
    with closing(profile.connect()) as db:
        evidence=db.execute("SELECT COUNT(*) FROM evidence").fetchone()
    seen.clear()
    evaluated=evaluate_dqn(root,report["checkpoint"])
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert evaluated["split_isolation_verified"] and evaluated["initial_frame_overlap"]==0
    assert evaluated["summary"]["candidate"]["mean_reward"]==1
    assert evaluated["summary"]["candidate"]["mean_reward"]>evaluated["summary"]["initial"]["mean_reward"]
    assert evaluated["summary"]["candidate"]["http_requests"]==0
    assert not evaluated["promotion"]
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM evidence").fetchone()==evidence
    with pytest.raises(FileExistsError):
        train_dqn(root,episodes=8)
    profile.set_setting("dqn_manifest",{})
    with pytest.raises(ValueError,match="manifest"):
        evaluate_dqn(root,report["checkpoint"])


def test_target_network_sync_interval():
    env=NeuralChain()
    env.reset(SPLIT_SEEDS["train"][0])
    frame=env.observe().png
    policy=create_algorithm("neural-v1",keys=env.allowed_keys,seed=5)
    trainer=DQNTrainer(policy)
    original=trainer.target.export_state()
    transition=Transition("a"*32,0,frame,frame,"a",1,"native",True)
    for _ in range(TARGET_INTERVAL-1):
        trainer.update([transition])
    assert trainer.target.export_state()==original
    assert policy.export_state()!=original
    trainer.update([transition])
    assert trainer.target.export_state()==policy.export_state()
