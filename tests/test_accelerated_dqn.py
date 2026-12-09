from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

torch=pytest.importorskip("torch")

from cvplay.accelerated_dqn import AcceleratedTrainer,train,validate_precision
from cvplay.algorithms import create_algorithm
from cvplay.dqn import DQNTrainer
from cvplay.neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile
from cvplay.parallel import CAPS,GAME
from cvplay.replay import Transition


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def batch():
    data=BytesIO()
    Image.new("RGB",(48,48),(10,20,30)).save(data,format="PNG")
    png=data.getvalue()
    return [Transition("a"*32,0,png,png,CAPS.keys[0],1.,"native",True)]


def test_fp32_matches_legacy_and_rejects_proxy():
    a=create_algorithm("neural-v1",keys=CAPS.keys,seed=7)
    b=create_algorithm("neural-v1",keys=CAPS.keys,seed=7)
    legacy=DQNTrainer(a)
    fast=AcceleratedTrainer(b)
    rows=batch()
    for _ in range(8):
        assert fast.update(rows)["loss"]==legacy.update(rows)
    assert a.export_state()==b.export_state()
    assert fast.base.target.export_state()==legacy.target.export_state()
    assert fast.diagnostics()["optimizer_steps"]==8
    with pytest.raises(ValueError):
        fast.update([replace(rows[0],reward_source="visual_proxy")])
    assert fast.diagnostics()["optimizer_steps"]==8


def test_cpu_mixed_precision_and_unavailable_cuda_fail_closed(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match="CUDA"):
        train(tmp_path/"cpu",device="cpu",precision="fp16")
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(ValueError,match="CUDA"):
        train(tmp_path/"gpu",device="cuda")
    assert not (tmp_path/"cpu").exists() and not (tmp_path/"gpu").exists()


def test_real_batched_training_and_numeric_checkpoint(tmp_path,monkeypatch):
    from cvplay import resources
    monkeypatch.setattr(resources,"discover",lambda **kwargs:dict(cpu_slots=4,available_mib=4096,cuda_probed=False,cuda=None))
    root=tmp_path/"run"
    result=train(root,episodes=4,workers=2,batch_size=2,seed=7)
    meta=result["training"]
    assert meta["optimizer"]["optimizer_steps"]==8
    assert meta["replay_transitions"]==sum(r["transitions"] for r in meta["reports"])
    assert all(r["inference_frames"]==r["transitions"] for r in meta["reports"])
    assert not result["cuda_executed"] and not result["holdout_evaluated"]
    assert not result["promotion"]
    _,loaded=NeuralCheckpoints(ReadOnlyNeuralProfile(root),GAME).load(result["checkpoint"])
    assert loaded==meta


@pytest.mark.skipif(not torch.cuda.is_available(),reason="Actual CUDA device unavailable")
@pytest.mark.parametrize("precision",["fp32","fp16","bf16"])
def test_actual_cuda_update(precision):
    if precision=="bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("Device lacks BF16")
    policy=create_algorithm("neural-v1",keys=CAPS.keys,seed=7,device="cuda")
    trainer=AcceleratedTrainer(policy,precision=precision)
    for _ in range(8):
        trainer.update(batch())
    assert trainer.base.updates>0
    assert all(p.dtype==torch.float32 and p.device.type=="cuda" for p in policy.network.parameters())


def test_fully_exploratory_batch_seed_independent_of_worker_count(tmp_path):
    from cvplay.batched_inference import collect_training_batch
    from cvplay.parallel import _comparable
    policy=create_algorithm("neural-v1",keys=CAPS.keys,seed=8)
    policy.network.requires_grad_(False).eval()
    a=collect_training_batch(tmp_path/"serial",policy,workers=1,episodes=2,
                             batch_size=1,seed=17,offset=0,epsilon=1.)
    b=collect_training_batch(tmp_path/"batch",policy,workers=2,episodes=2,
                             batch_size=2,seed=17,offset=0,epsilon=1.)
    assert _comparable(a)==_comparable(b)
