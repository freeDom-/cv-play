import itertools
import pytest
torch=pytest.importorskip("torch")
from cvplay import palette_learning as p


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


def test_all_global_permutations_preserve_canonical_spatial_channels():
    frame=torch.rand((3,24,24),generator=torch.Generator().manual_seed(7))
    expected=p.canonical_rgb(frame)
    for order in itertools.permutations(range(3)):
        assert torch.equal(expected,p.canonical_rgb(frame[list(order)]))
    assert any(torch.equal(expected,frame[list(order)]) for order in itertools.permutations(range(3)))
    tie=frame.clone()
    tie[1]=tie[0].flip(0)
    tie[2]=tie[0]
    for order in itertools.permutations(range(3)):
        assert torch.equal(p.canonical_rgb(tie),p.canonical_rgb(tie[list(order)]))
    with pytest.raises(ValueError):
        p.canonical_rgb(torch.ones(3,24,24)*2)


def test_matched_palette_native_evaluation(tmp_path):
    root=tmp_path/"palette"
    trained=p.train(root,game="stages",episodes=2,steps=3,updates=2,seeds=(7,8))
    assert not trained["holdout_evaluated"]
    result=p.evaluate(root,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    for row in result["repetitions"]:
        assert row["variants"]["palette-cycle"]["action_trace_agreement"]["canonical"]==4
        assert all(m["updates"]==2 and m["sampled"]==32 for m in row["metrics"].values())
        assert row["metrics"]["canonical"]["canonical_pairs"]==32
        assert sum(row["metrics"]["canonical"]["views"])==0
    with pytest.raises(ValueError,match="authorization"):
        p.evaluate(root,trained["artifact"])


def test_reconstruction_before_holdout(tmp_path,monkeypatch):
    from cvplay.reasoning_artifacts import ReasoningArtifacts
    root=tmp_path/"palette"
    trained=p.train(root,episodes=2,steps=2,updates=1,seeds=(7,8))
    store=ReasoningArtifacts(root)
    payload=store.load(p.KIND,trained["artifact"])
    payload["repetitions"][1]["initial_sha256"]="0"*64
    bad=store.save(p.KIND,payload)
    original=p._evaluate
    def guard(spec,policies,split,variant,root,**kwargs):
        assert split!="holdout"
        return original(spec,policies,split,variant,root,**kwargs)
    monkeypatch.setattr(p,"_evaluate",guard)
    with pytest.raises(ValueError,match="evidence differs"):
        p.evaluate(root,bad,authorize=True)


def test_frozen_policy_logits_invariant_and_input_unchanged():
    frame=torch.rand((3,24,24),generator=torch.Generator().manual_seed(9))
    original=frame.clone()
    model=p.PalettePolicy(("a","s"),7)
    state=model.export_state()
    with torch.inference_mode():
        expected=model.logits(frame.unsqueeze(0))
        for order in itertools.permutations(range(3)):
            assert torch.equal(expected,model.logits(frame[list(order)].unsqueeze(0)))
    assert torch.equal(frame,original)
    assert model.export_state()==state
