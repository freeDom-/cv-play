import pytest
torch=pytest.importorskip("torch")
from cvplay import extended_reference as ext
from cvplay import qualification_v2 as qual
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads(monkeypatch):
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(ext,"admission",lambda spec,memory_mib=None:{"device":"cpu"})
    try:
        yield
    finally:
        torch.set_num_threads(old)


def test_fresh_independent_split_widths_and_limits():
    spec=ext.scope(("racing",),8,12,2,4)
    blocks=[set(qual._seeds(spec,split,i)) for split in ("train","development","holdout") for i in range(2)]
    assert [len(b) for b in blocks]==[8,8,4,4,4,4]
    assert len(set.union(*blocks))==sum(map(len,blocks))
    old=qual.scope(("racing",),("credit-v1",),2,4,2)
    assert len(qual._seeds(old,"train",1))==2
    with pytest.raises(ValueError,match="budget"):
        ext.scope(tuple(qual.GAMES),32,40,3,8)


def test_extended_reference_native_search_and_cost(tmp_path):
    root=tmp_path/"reference"
    trained=ext.train(root,games=("racing",),episodes=8,steps=12,repetitions=2)
    assert not trained["holdout_evaluated"]
    assert trained["games"]["racing"]["cost"]["optimizer_steps"]>0
    result=ext.evaluate(root,trained["artifact"],authorize=True)
    assert result["total_games"]==1 and not result["promotion"]
    assert result["qualification_scope"]=="public-reference-only"
    with pytest.raises(ValueError,match="authorization"):
        ext.evaluate(root,trained["artifact"])
    store=ReasoningArtifacts(root)
    payload=store.load(ext.KIND,trained["artifact"])
    payload["games"]["racing"]["selected"]="invalid"
    bad=store.save(ext.KIND,payload)
    with pytest.raises(ValueError,match="evidence differs"):
        ext.evaluate(root,bad,authorize=True)


def test_invalid_cost_rejected_before_reconstruction(tmp_path,monkeypatch):
    root=tmp_path/"reference"
    trained=ext.train(root,games=("racing",),episodes=8,steps=12,repetitions=2)
    store=ReasoningArtifacts(root)
    payload=store.load(ext.KIND,trained["artifact"])
    payload["games"]["racing"]["cost"]["training_actions"]=10**9
    bad=store.save(ext.KIND,payload)
    monkeypatch.setattr(ext.learning_search,"_build",lambda *_:pytest.fail("Invalid cost reconstructed"))
    with pytest.raises(ValueError,match="budget"):
        ext.evaluate(root,bad,authorize=True)
