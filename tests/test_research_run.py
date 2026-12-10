import pytest
torch=pytest.importorskip("torch")

from cvplay import research_run as research


@pytest.fixture(autouse=True)
def threads(monkeypatch):
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(research,"admission",lambda spec,memory_mib=None:{"device":"cpu"})
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_durable_multi_seed(tmp_path):
    run=research.ResearchRun.create(tmp_path/"run",game="stages",algorithm="double",
                                    checkpoints=[2,3],steps=4,updates=1,
                                    repetitions=2,evaluation_episodes=4,seed=7)
    assert run.overview()["state"]=="created"
    assert run.advance(cancelled=lambda:True)["cancelled"]
    assert run.advance()["completed"]==1
    run=research.ResearchRun(run.root)
    assert run.advance()["state"]=="ready"
    result=run.advance(holdout=True)
    assert result["state"]=="complete" and not result["promotion"]
    assert len(result["aggregate"])==2
    assert all(len(s["paired_return_deltas"])==2 for s in result["aggregate"])
    with pytest.raises(ValueError):
        run.advance(holdout=True)


def test_extended_scope_and_split():
    spec=research.scope("stages","double",[256,1024],512,1,10,50,7)
    all_seeds=[set(research._seeds(spec,i,s)) for i in range(10)
               for s in ("train","development","holdout")]
    assert len(set.union(*all_seeds))==sum(map(len,all_seeds))
    assert spec["max_training_actions"]==1024*512*10
    with pytest.raises(ValueError):
        research.scope("stages","double",[1025],512,1,10,50,7)
