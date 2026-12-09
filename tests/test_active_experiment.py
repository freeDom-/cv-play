import pytest
torch=pytest.importorskip("torch")

from cvplay import active_experiment as exp
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_scope_and_matched_budgets():
    spec=exp.scope(("stages","platformer"),(4,8),4,2,7)
    train={s for stage in spec["stages"] for s in stage["seeds"]}
    dev=set(spec["seeds"]["development"])
    holdout=set(spec["seeds"]["holdout"])
    assert not train&dev and not train&holdout and not dev&holdout
    for invalid in ((8,4),(1,65),(True,8)):
        with pytest.raises(ValueError):
            exp.scope(("stages",),invalid,4,2,7)


def test_actual_matched_curves(tmp_path):
    root=tmp_path/"curve"
    trained=exp.train(root,games=("stages",),horizons=(4,8),episodes=2,updates=2)
    for i,stage in enumerate(trained["games"]["stages"]["stages"]):
        a,b=[stage["metrics"][arm] for arm in exp.LEARNED]
        assert a["optimizer_steps"]==b["optimizer_steps"]==4*(i+1)
        assert a["sampled_transitions"]==b["sampled_transitions"]==64*(i+1)
        assert a["action_rng_sha256"]==b["action_rng_sha256"]
        assert a["collection"]["actions"]==a["replay_transitions"]
        assert b["collection"]["actions"]==b["replay_transitions"]
        assert not a["collection"]["intrinsic_reward"]
    assert not trained["holdout_evaluated"]
    result=exp.evaluate(root,trained["artifact"])
    assert result["holdout_evaluated"] and not result["promotion"]
    assert len(result["games"]["stages"])==2
    assert set(result["games"]["stages"][1]["holdout"]["summary"])==set(exp.ARMS)


def test_all_replayed_before_holdout(tmp_path,monkeypatch):
    root=tmp_path/"curve"
    trained=exp.train(root,games=("stages","gates"),horizons=(2,3),episodes=2,updates=1)
    store=ReasoningArtifacts(root)
    payload=store.load(exp.KIND,trained["artifact"])
    payload["games"]["gates"]["stages"][1]["metrics"]["guided"]["policy_sha256"]="0"*64
    bad=store.save(exp.KIND,payload)
    real=exp._evaluate
    def guard(game,policies,spec,split,path,**kwargs):
        assert split!="holdout"
        return real(game,policies,spec,split,path,**kwargs)
    monkeypatch.setattr(exp,"_evaluate",guard)
    with pytest.raises(ValueError,match="evidence differs"):
        exp.evaluate(root,bad)


def test_scope_runtime_tampering_blocks_reconstruction(tmp_path,monkeypatch):
    root=tmp_path/"curve"
    root.mkdir()
    spec=exp.scope(("stages",),(2,3),2,1,7)
    spec["runtime"]["replay"]["device"]="cuda"
    ident=ReasoningArtifacts(root).save(exp.KIND,dict(scope=spec,games={},holdout_evaluated=False,promotion=False))
    monkeypatch.setattr(exp,"_build",lambda *a:pytest.fail("Invalid scope reconstructed"))
    with pytest.raises(ValueError,match="scope or runtime"):
        exp.evaluate(root,ident)
