import pytest
torch=pytest.importorskip("torch")

from cvplay import advanced_dqn as adv
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_projection_terminal_and_truncation():
    support=torch.tensor([-1.,0.,1.])
    p=torch.tensor([[0.,0.,1.],[0.,0.,1.],[.2,.3,.5]])
    projected,clipped=adv.project(p,torch.tensor([0.,0.,2.]),torch.tensor([0.,.5,0.]),support)
    assert torch.allclose(projected,torch.tensor([[0.,1.,0.],[0.,.5,.5],[0.,0.,1.]]))
    assert clipped==pytest.approx(1.)


def test_noisy_evaluation_is_deterministic():
    p=adv.AdvancedPolicy(("a","b"),7,"noisy")
    x=torch.zeros(1,3,24,24)
    p.network.train()
    rng=torch.Generator().manual_seed(7)
    p.network.resample(rng)
    first=p.network(x)
    p.network.resample(rng)
    second=p.network(x)
    assert not torch.equal(first,second)
    p.network.eval()
    first=p.network(x)
    p.network.resample(rng)
    assert torch.equal(first,p.network(x))


def test_matched_ablations(tmp_path):
    root=tmp_path/"advanced"
    trained=adv.train(root,episodes=2,steps=4,updates=2)
    assert set(trained["metrics"])==set(adv.LEARNED)
    assert all(m["optimizer_steps"]==2 and m["sampled_transitions"]==32
               for m in trained["metrics"].values())
    with pytest.raises(ValueError,match="authorization"):
        adv.evaluate(root,trained["artifact"])
    result=adv.evaluate(root,trained["artifact"],authorize=True)
    assert set(result["holdout"]["summary"])==set(adv.ARMS)
    assert result["holdout_evaluated"] and not result["promotion"]
    stored=ReasoningArtifacts(root).load(adv.KIND,trained["artifact"])
    stored["metrics"]["double"]["optimizer_steps"]=99
    bad=ReasoningArtifacts(root).save(adv.KIND,stored)
    with pytest.raises(ValueError,match="reconstruction"):
        adv.evaluate(root,bad,authorize=True)


def test_invalid_advanced_batch_fails_before_updates():
    p=adv.AdvancedPolicy(("a","b"),7,"double")
    trainer=adv.Trainer(p)
    before=p.export_state()
    for batch in ([],[(None,1.)],[(None,float("nan"))],[None]):
        with pytest.raises(ValueError):
            trainer.update(batch)
    assert trainer.updates==0 and p.export_state()==before


def test_projection_rejects_non_normalized_rows():
    with pytest.raises(ValueError):
        adv.project(torch.tensor([[0.,0.,.5]]),torch.tensor([0.]),
                    torch.tensor([1.]),torch.tensor([-1.,0.,1.]))
