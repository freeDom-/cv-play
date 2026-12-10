import pytest
torch=pytest.importorskip("torch")
from cvplay import dueling_validation as d
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def test_matched_multi_seed_and_reconstruction(tmp_path,monkeypatch):
    calls=[]
    original=d._evaluate
    def track(spec,policies,split,variant,root,**kwargs):
        calls.append(split)
        return original(spec,policies,split,variant,root,**kwargs)
    monkeypatch.setattr(d,"_evaluate",track)
    root=tmp_path/"experiment"
    trained=d.train(root,games=("stages","platformer"),episodes=2,steps=3,updates=2,seeds=(7,8))
    assert calls==["development"]*4
    calls.clear()
    result=d.evaluate(root,trained["artifact"],authorize=True)
    assert calls==["development"]*4+["holdout"]*4
    assert result["holdout_evaluated"] and not result["promotion"]
    for game in result["games"].values():
        assert len(game["repetitions"])==2
        assert all(r["optimizer_steps"]==2 for r in game["repetitions"])
        assert len(game["paired"]["double"]["deltas"])==2
        assert len(game["paired"]["double"]["positive_terminal_deltas"])==2
        assert all(len(set(r["initial_encoder_sha256"].values()))==1 for r in game["repetitions"])
        assert all(r["sampled_transitions"]==2*16 for r in game["repetitions"])
    with pytest.raises(ValueError,match="authorization"):
        d.evaluate(root,trained["artifact"])


def test_tampered_later_repetition_blocks_all_holdout(tmp_path,monkeypatch):
    root=tmp_path/"experiment"
    trained=d.train(root,games=("stages",),episodes=2,steps=2,updates=1,seeds=(7,8))
    store=ReasoningArtifacts(root)
    payload=store.load(d.KIND,trained["artifact"])
    payload["games"]["stages"][1]["sampling_sha256"]="0"*64
    bad=store.save(d.KIND,payload)
    original=d._evaluate
    def guard(spec,policies,split,variant,root,**kwargs):
        assert split!="holdout"
        return original(spec,policies,split,variant,root,**kwargs)
    monkeypatch.setattr(d,"_evaluate",guard)
    with pytest.raises(ValueError,match="evidence differs"):
        d.evaluate(root,bad,authorize=True)


def test_scope_and_seed_separation():
    spec=d.scope(("stages",),8,16,32,(7,8,9))
    seeds=[set(rep["training_seeds"]) for rep in spec["experiments"]["stages"]]
    seeds += [set(rep["seeds"][s]) for rep in spec["experiments"]["stages"] for s in ("development","holdout")]
    assert len(set.union(*seeds))==sum(map(len,seeds))
    with pytest.raises(ValueError):
        d.scope(("stages",),8,16,32,(7,7))
