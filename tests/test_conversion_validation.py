import pytest
torch=pytest.importorskip("torch")

from cvplay import conversion_validation as cv,hybrid_conversion as hc
from cvplay.reasoning_artifacts import ReasoningArtifacts
from test_causal_context import threads

BODY=dict(games=["stages"],episodes=2,steps=4,updates=1,repetitions=2)


def test_independent_scope_and_resource_ceiling():
    spec=cv.scope(**BODY)
    assert spec["model_seeds"]==[41,42] and spec["seed_bands"]==[1,2]
    assert spec["max_total_actions"]==2*4*(2*2+3*len(hc.ARMS)*4)
    assert spec["max_total_optimizer_steps"]==16
    assert spec["max_total_auxiliary_samples"]==64
    a,b=(hc.scope("stages",2,4,1,s,r) for s,r in zip(spec["model_seeds"],spec["seed_bands"]))
    original=hc.scope("stages",2,4,1,7)
    for x,y in ((a,b),(a,original),(b,original)):
        assert not set(x["training_seeds"]) & set(y["training_seeds"])
        for split in ("development","holdout"):
            assert not set(x["seeds"][split]) & set(y["seeds"][split])
    with pytest.raises(ValueError):
        cv.scope(**(BODY|dict(games=["stages","stages"])))
    with pytest.raises(ValueError):
        cv.scope(**(BODY|dict(repetitions=True)))


def test_all_run_reconstruction_and_native_costs(tmp_path,monkeypatch):
    root=tmp_path/"conversion"
    run=cv.train(root,**BODY)
    assert not run["holdout_evaluated"]
    with pytest.raises(ValueError,match="authorization"):
        cv.evaluate(root,run["artifact"])
    result=cv.evaluate(root,run["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    cost=result["cost"]
    assert cost["reconstruction_included"]
    assert cost["optimizer_steps"]==2*run["cost"]["optimizer_steps"]
    assert cost["primary_samples"]==16*cost["optimizer_steps"]
    assert cost["auxiliary_samples"]==2*run["cost"]["auxiliary_samples"]
    assert cost["total_actions"]<=result["scope"]["max_total_actions"]
    for row in result["repetitions"]:
        stage=row["stages"][0]
        assert len(stage["per_seed"]["hybrid"])==4
        assert len(stage["paired_success_delta"]["hybrid"])==4
    a=result["aggregate"]["stages"][0]["arms"]
    assert all(v["episodes"]==8 for v in a.values())
    assert 0<=a["clone-success"]["trained_repetitions"]<=2
    stored=ReasoningArtifacts(root).load(cv.KIND,run["artifact"])
    stored["repetitions"][1]["artifact"]="0"*64
    invalid=ReasoningArtifacts(root).save(cv.KIND,stored)
    def forbidden(*args,**kwargs):
        raise AssertionError("Holdout started before all repetitions reconstructed")
    monkeypatch.setattr(hc,"_holdout",forbidden)
    with pytest.raises(ValueError,match="Unknown"):
        cv.evaluate(root,invalid,authorize=True)
