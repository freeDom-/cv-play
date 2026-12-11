import pytest
torch=pytest.importorskip("torch")

from cvplay import causal_replication as cr,causal_context as ctx
from cvplay.reasoning_artifacts import ReasoningArtifacts
from test_causal_context import threads


def test_fresh_repetition_scope():
    spec=cr.scope("stages",4,16,8,2)
    a,b=spec["experiments"]
    assert a["seed"]==31 and b["seed"]==32
    original=ctx.scope("stages",4,16,8,7)
    for x,y in ((a,b),(a,original),(b,original)):
        assert not set(x["training_seeds"]) & set(y["training_seeds"])
        for split in ("development","holdout"):
            assert not set(x["seeds"][split]) & set(y["seeds"][split])
    assert spec["max_total_optimizer_steps"]==128
    with pytest.raises(ValueError):
        cr.scope("stages",4,16,8,True)


def test_all_repetition_reconstruction_and_matched_holdout(tmp_path,monkeypatch):
    root=tmp_path/"replication"
    result=cr.train(root,episodes=2,steps=4,updates=1,repetitions=2)
    assert not result["holdout_evaluated"]
    with pytest.raises(ValueError,match="authorization"):
        cr.evaluate(root,result["artifact"])
    report=cr.evaluate(root,result["artifact"],authorize=True)
    assert report["holdout_evaluated"] and not report["promotion"]
    assert report["cost"]["reconstruction_included"]
    assert report["cost"]["optimizer_steps"]==16
    assert report["cost"]["total_actions"]<=report["scope"]["max_total_actions"]
    for row in report["repetitions"]:
        stage=row["stages"][0]
        assert set(stage["own_initial_delta"])==set(ctx.LEARNERS)
        assert set(stage["own_initial_success_delta"])==set(ctx.LEARNERS)
        assert all(v in (-1,0,1) for values in stage["own_initial_success_delta"].values() for v in values)
        assert all(len(v)==4 for v in stage["own_initial_delta"].values())
    assert all(m["episodes"]==8 for m in report["aggregate"][0]["arms"].values())
    stored=ReasoningArtifacts(root).load(cr.KIND,result["artifact"])
    stored["repetitions"][1]["stages"][0]["sampling_sha256"]="0"*64
    invalid=ReasoningArtifacts(root).save(cr.KIND,stored)
    def forbidden(*args,**kwargs):
        raise AssertionError("Holdout started before all repetitions reconstructed")
    monkeypatch.setattr(cr,"_holdout",forbidden)
    with pytest.raises(ValueError,match="evidence differs"):
        cr.evaluate(root,invalid,authorize=True)
