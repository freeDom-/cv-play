import pytest
torch=pytest.importorskip("torch")

from cvplay import visual_robustness as robust
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_views():
    x=torch.linspace(0,1,3*24*24).reshape(3,24,24)
    original=x.clone()
    for name in robust.TRAIN_VIEWS:
        y=robust.view(x,name)
        assert y.shape==x.shape and torch.isfinite(y).all()
        assert 0<=y.min()<=y.max()<=1
        assert torch.equal(x,original)
        if name!="identity":
            assert not torch.equal(y,x)
    with pytest.raises(ValueError):
        robust.view(x,"palette-cycle")


def test_matched_real_experiment(tmp_path):
    root=tmp_path/"experiment"
    trained=robust.train(root,episodes=3,steps=8,updates=4)
    for arm in ("plain","augmented"):
        row=trained["metrics"][arm]
        assert row["optimizer_steps"]==4
        assert row["sampled_transitions"]==64
        assert sum(row["views"].values())==64
    assert trained["metrics"]["plain"]["views"]["identity"]==64
    assert trained["metrics"]["augmented"]["views"]["identity"]<64
    assert not trained["holdout_evaluated"]
    with pytest.raises(ValueError,match="authorization"):
        robust.evaluate(root,trained["artifact"])
    result=robust.evaluate(root,trained["artifact"],authorize=True)
    assert set(result["results"])==set(robust.VARIANTS)
    assert result["holdout_evaluated"] and not result["promotion"]
    for variant, report in result["results"].items():
        assert set(report["summary"])==set(robust.ARMS)
        assert all(r["episodes"]==4 for r in report["summary"].values())
        assert all(0<=v<=4 for v in report["greedy_agreement"].values())
    assert result["results"]["identity"]["greedy_agreement"]=={"augmented":4,"plain":4,"initial":4}
    payload=ReasoningArtifacts(root).load(robust.KIND,trained["artifact"])
    payload["metrics"]["plain"]["optimizer_steps"]=999
    invalid=ReasoningArtifacts(root).save(robust.KIND,payload)
    with pytest.raises(ValueError,match="reconstruction"):
        robust.evaluate(root,invalid,authorize=True)


@pytest.mark.parametrize("episodes,steps,updates",[(True,8,4),(2,65,4),(2,8,65),(1,8,4)])
def test_budget(episodes,steps,updates):
    with pytest.raises(ValueError):
        robust.scope("stages",episodes,steps,updates,7)
