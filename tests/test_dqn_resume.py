import json
import random
from hashlib import sha256
import pytest

torch=pytest.importorskip("torch")

from cvplay.algorithms import create_algorithm
from cvplay.dqn import DQNTrainer,TARGET_INTERVAL
from cvplay.dqn_resume import checkpoint,restore
from cvplay.neural_benchmark import NeuralChain
from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.replay import Transition
from cvplay.storage import canonical


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def setup():
    env=NeuralChain()
    env.reset(SPLIT_SEEDS["train"][0])
    frame=env.observe().png
    policy=create_algorithm("neural-v1",keys=env.allowed_keys,seed=5)
    trainer=DQNTrainer(policy)
    rows=[Transition("a"*32,0,frame,frame,key,reward,"native",True)
          for key,reward in zip(env.allowed_keys,(1,-1,0))]
    env.close()
    return trainer,random.Random(11),rows


def test_exact_resume_across_target_sync():
    trainer,rng,rows=setup()
    for _ in range(TARGET_INTERVAL-1):
        trainer.update(rng.sample(rows,2))
    ident,data=checkpoint(trainer,rng)
    resumed,other=restore(ident,data,expected_keys=trainer.policy.keys)
    assert resumed.target.export_state()==trainer.target.export_state()
    for _ in range(TARGET_INTERVAL+2):
        a,b=rng.sample(rows,2),other.sample(rows,2)
        assert a==b
        assert trainer.update(a)==resumed.update(b)
    assert checkpoint(trainer,rng)==checkpoint(resumed,other)


def test_empty_optimizer_and_tampering():
    trainer,rng,rows=setup()
    ident,data=checkpoint(trainer,rng)
    resumed,other=restore(ident,data,expected_keys=trainer.policy.keys)
    assert checkpoint(resumed,other)==(ident,data)
    with pytest.raises(ValueError,match="checksum"):
        restore(ident,data+b" ",expected_keys=trainer.policy.keys)
    trainer.update(rows[:1])
    ident,data=checkpoint(trainer,rng)
    payload=json.loads(data)
    next(iter(payload["adam"].values()))["variance"][0]=-1
    bad=canonical(payload).encode()
    with pytest.raises(ValueError,match="optimizer tensor"):
        restore(sha256(bad).hexdigest(),bad,expected_keys=trainer.policy.keys)


def test_durable_compare_and_swap(tmp_path):
    from cvplay.dqn_resume import ResumeStore
    trainer,rng,rows=setup()
    store=ResumeStore(tmp_path)
    dataset="a"*64
    ident=store.save(trainer,rng,dataset=dataset,cursor=0)
    _,resumed,other=ResumeStore(tmp_path).load(dataset=dataset,expected_keys=trainer.policy.keys)
    assert checkpoint(trainer,rng)==checkpoint(resumed,other)
    resumed.update(other.sample(rows,2))
    with pytest.raises(RuntimeError,match="changed"):
        store.save(resumed,other,dataset=dataset,cursor=1)
    next_id=store.save(resumed,other,dataset=dataset,cursor=1,expected=ident)
    assert next_id!=ident
    with pytest.raises(ValueError,match="dataset"):
        store.load(dataset="b"*64,expected_keys=trainer.policy.keys)
