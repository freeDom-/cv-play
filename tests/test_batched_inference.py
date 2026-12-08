import json
import pytest

torch=pytest.importorskip("torch")

from cvplay.algorithms import create_algorithm
from cvplay.batched_inference import infer_batch,collect_batched,benchmark_batched
from cvplay.neural_benchmark import NeuralChain
from cvplay.neural_training import NeuralCheckpoints,state_digest
from cvplay.parallel import CAPS,GAME
from cvplay.storage import Profile


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def checkpoint(root):
    profile=Profile(root)
    profile.bind_environment(GAME)
    policy=create_algorithm("neural-v1",keys=CAPS.keys,seed=7)
    ident=NeuralCheckpoints(profile,GAME).save(policy,dict(method="test-initial"))
    return policy,ident


def test_batch_matches_individual_decisions(tmp_path):
    policy,_=checkpoint(tmp_path)
    env=NeuralChain()
    frames=[]
    for seed in range(100,104):
        env.reset(seed)
        frames.append(env.observe())
    assert infer_batch(policy,[o.png for o in frames])==[policy.decide(o,CAPS.keys,[],"").action.key for o in frames]
    with pytest.raises(ValueError):
        infer_batch(policy,[b"bad"])
    with pytest.raises(ValueError):
        infer_batch(policy,[frames[0].png]*5)
    policy.network.train()
    with pytest.raises(ValueError,match="frozen"):
        infer_batch(policy,[frames[0].png])


def test_real_spawned_batched_workers_and_equivalence(tmp_path):
    source=tmp_path/"source"
    policy,ident=checkpoint(source)
    root=tmp_path/"batch"
    report=collect_batched(root,source,ident,workers=2,episodes=4,batch_size=2)
    assert report==json.loads((root/"manifest.json").read_text())
    assert report["model_sha256"]==state_digest(policy)
    assert report["inference_frames"]==sum(len(r["transitions"]) for r in report["episodes"])
    assert report["inference_calls"]==len(report["batch_sizes"])
    assert all(1<=n<=2 for n in report["batch_sizes"])
    assert not report["promotion"]
    compared=benchmark_batched(source,ident,workers=2,episodes=4,batch_size=2)
    assert compared["equivalent"] and compared["speedup"]>0
    assert compared["single"]["mean_batch_size"]==1
    assert compared["batched"]["inference_frames"]==compared["single"]["inference_frames"]
    assert state_digest(NeuralCheckpoints(Profile(source),GAME).load(ident)[0])==state_digest(policy)


def test_batched_rejects_bad_scope_and_deadline(tmp_path):
    source=tmp_path/"source"
    _,ident=checkpoint(source)
    with pytest.raises(ValueError):
        collect_batched(tmp_path/"invalid",source,ident,workers=2,batch_size=3)
    with pytest.raises(ValueError):
        collect_batched(source/"nested",source,ident)
    root=tmp_path/"timeout"
    with pytest.raises((TimeoutError,RuntimeError)):
        collect_batched(root,source,ident,workers=2,episodes=2,timeout=.001)
    assert not (root/"manifest.json").exists()


def test_request_validation_and_aggregate_budget(monkeypatch):
    from cvplay import batched_inference as batch
    expected={0:(0,100,0),2:(2,102,0)}
    batch.validate_request((0,0,b"x"),expected,{},0)
    for value in ((2,0,b"x"),(0,1,b"x"),(False,0,b"x"),(0,0,b"")):
        with pytest.raises(ValueError,match="request"):
            batch.validate_request(value,expected,{},0)
    monkeypatch.setattr(batch,"MAX_QUEUED_BYTES",3)
    with pytest.raises(ValueError,match="request"):
        batch.validate_request((0,0,b"xx"),expected,{},2)
