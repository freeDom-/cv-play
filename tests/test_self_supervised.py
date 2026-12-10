import pytest
torch=pytest.importorskip("torch")

from cvplay import self_supervised as ssl
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_duplicate_contrastive():
    z=torch.ones(3,32,requires_grad=True)
    x=torch.zeros(3,3,24,24)
    loss=ssl._contrastive(z,z,x)
    assert loss.item()==0
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_matched_encoder_experiment(tmp_path):
    root=tmp_path/"encoder"
    trained=ssl.train(root,pretrain_episodes=2,episodes=2,steps=4,
                      pretrain_updates=2,updates=4)
    scope=trained["scope"]
    seeds=[set(scope[k]) for k in ("pretrain_seeds","training_seeds")]
    seeds+=list(map(set,scope["seeds"].values()))
    assert sum(map(len,seeds))==len(set.union(*seeds))
    assert not trained["encoder_checkpoint"]["reward_used"]
    assert trained["encoder_checkpoint"]["sampled_examples"]==32
    assert len(trained["encoder_checkpoint"]["parameters"])>0
    assert not trained["holdout_evaluated"]
    with pytest.raises(ValueError,match="authorization"):
        ssl.evaluate(root,trained["artifact"])
    result=ssl.evaluate(root,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    for stage in result["stages"]:
        assert all(m["optimizer_steps"]==stage["step"] for m in stage["metrics"].values())
        assert set(stage["holdout"]["summary"])==set(ssl.ARMS)
    payload=ReasoningArtifacts(root).load(ssl.KIND,trained["artifact"])
    payload["encoder_checkpoint"]["sha256"]="0"*64
    invalid=ReasoningArtifacts(root).save(ssl.KIND,payload)
    with pytest.raises(ValueError,match="reconstruction"):
        ssl.evaluate(root,invalid,authorize=True)


@pytest.mark.parametrize("pre,updates",[(True,4),(1,4),(2,65)])
def test_bounds(pre,updates):
    with pytest.raises(ValueError):
        ssl.scope("stages",pre,2,4,updates,4,7)


def test_scope_mutation_does_not_change_seed_protocol():
    first=ssl.scope("stages",2,2,4,2,4,7)
    first["seeds"]["holdout"].clear()
    assert len(ssl.scope("stages",2,2,4,2,4,7)["seeds"]["holdout"])==4


def test_invalid_pretraining_frame_fails_before_weight_change():
    from cvplay.neural import NeuralPolicy
    policy=NeuralPolicy(("a","b"),7)
    initial=policy.export_state()
    with pytest.raises(ValueError):
        ssl.pretrain(policy,[(b"invalid","a",b"invalid")],updates=1,seed=8)
    assert policy.export_state()==initial
