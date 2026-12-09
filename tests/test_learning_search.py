import pytest
from cvplay import learning_search as search
from cvplay.qualification_v2 import SEEDS as V2
from cvplay.unified_learning import SEEDS as V3
from cvplay.external_comparison import SEEDS as EXT
from cvplay.reasoning_artifacts import ReasoningArtifacts


def test_fresh_scope_and_explicit_external_authorization():
    seeds=set().union(*search.SEEDS.values())
    assert not seeds&set().union(*V2.values(),*V3.values(),*EXT.values())
    spec=search.scope(("racing",),4,6,2,False,False,False)
    assert len(spec["configurations"])==5
    assert all(len(s)==8 for s in spec["seeds"].values())
    with pytest.raises(ValueError,match="authorization"):
        search.scope(("external-taxi",),4,6,1,False,True,False)
    with pytest.raises(ValueError):
        search.scope(("racing",),True,6,1,False,False,False)


def test_search_replays_all_candidates_before_holdout(tmp_path,monkeypatch):
    calls=[]
    real=search._evaluate
    def traced(name,frozen,spec,repetition,split,**kwargs):
        calls.append((name,split))
        return real(name,frozen,spec,repetition,split,**kwargs)
    monkeypatch.setattr(search,"_evaluate",traced)
    root=tmp_path/"search"
    trained=search.train(root,games=("racing","strategy"),episodes=4,steps=3)
    assert not trained["holdout_evaluated"]
    assert all(split=="development" for _,split in calls)
    assert len(calls)==10
    calls.clear()
    result=search.evaluate(root,trained["artifact"])
    assert calls[:10].count(("racing","development"))==5
    assert calls[:10].count(("strategy","development"))==5
    assert calls[10:]==[("racing","holdout"),("strategy","holdout")]
    assert result["total_games"]==2 and not result["promotion"]
    assert all(row["cost"]["training_actions"]>0 for row in result["games"].values())


def test_tampered_config_or_evidence_blocks_holdout(tmp_path,monkeypatch):
    root=tmp_path/"search"
    report=search.train(root,games=("racing",),episodes=4,steps=2)
    store=ReasoningArtifacts(root)
    payload=store.load(search.KIND,report["artifact"])
    payload["games"]["racing"]["selected"]="c99"
    bad=store.save(search.KIND,payload)
    real=search._evaluate
    def traced(name,frozen,spec,repetition,split,**kwargs):
        assert split!="holdout"
        return real(name,frozen,spec,repetition,split,**kwargs)
    monkeypatch.setattr(search,"_evaluate",traced)
    with pytest.raises(ValueError,match="evidence differs"):
        search.evaluate(root,bad)


def test_neural_grid_actual_training(tmp_path):
    torch=pytest.importorskip("torch")
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root=tmp_path/"search"
        report=search.train(root,games=("racing",),episodes=4,steps=2,neural=True)
        assert len(report["scope"]["configurations"])==12
        assert report["games"]["racing"]["cost"]["optimizer_steps"]>0
        result=search.evaluate(root,report["artifact"])
        assert result["holdout_evaluated"] and not result["promotion"]
    finally:
        torch.set_num_threads(previous)


def test_incomplete_candidates_do_not_gain_ranking_advantage(tmp_path,monkeypatch):
    real=search._evaluate
    def incomplete(name,frozen,spec,repetition,split,**kwargs):
        report=real(name,frozen,spec,repetition,split,**kwargs)
        if split=="development":
            row=report["results"]["candidate"][0]
            row.update(terminal=False,steps=0,reward=None)
        return report
    monkeypatch.setattr(search,"_evaluate",incomplete)
    root=tmp_path/"search"
    trained=search.train(root,games=("racing",),episodes=4,steps=2)
    assert trained["games"]["racing"]["selected"] is None
    evaluated=search.evaluate(root,trained["artifact"])
    assert not evaluated["holdout_evaluated"]
    assert evaluated["games"]["racing"]["selection_reason"]=="no-complete-supported-candidate"


def test_paired_training_frame_mismatch_fails(tmp_path,monkeypatch):
    real=search._fit
    def altered(name,algorithm,spec,repetition,**kwargs):
        frozen,row=real(name,algorithm,spec,repetition,**kwargs)
        if algorithm=="td-control-v1":
            row["training"][0]["initial_frame"]="0"*64
        return frozen,row
    monkeypatch.setattr(search,"_fit",altered)
    with pytest.raises(ValueError,match="paired training"):
        search.train(tmp_path/"search",games=("racing",),episodes=4,steps=2)
