import pytest
torch=pytest.importorskip("torch")

from cvplay import longitudinal as long
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_progressive_budget_and_disjoint_public_seeds():
    spec=long.scope(("stages","gates"),(4,8,16),4,2,7)
    assert [s["horizon"] for s in spec["stages"]]==[4,8,16]
    train={seed for s in spec["stages"] for seed in s["seeds"]}
    dev=set(spec["evaluation_seeds"]["development"])
    holdout=set(spec["evaluation_seeds"]["holdout"])
    assert len(train)==12 and not train&dev and not train&holdout and not dev&holdout
    for invalid in ((8,4),(8,8),(True,8),(1,65)):
        with pytest.raises(ValueError):
            long.scope(("stages",),invalid,4,2,7)


def test_real_continual_curve_and_fresh_control(tmp_path):
    root=tmp_path/"curve"
    trained=long.train(root,games=("stages",),horizons=(4,8),episodes=2,updates=2)
    assert not trained["holdout_evaluated"]
    stages=trained["games"]["stages"]["stages"]
    assert stages[0]["continual"]==stages[0]["fresh"]
    assert stages[1]["continual"]["optimizer_steps"]==4
    assert stages[1]["fresh"]["optimizer_steps"]==2
    assert stages[1]["continual"]["replay_transitions"]>stages[1]["fresh"]["replay_transitions"]
    result=long.evaluate(root,trained["artifact"])
    assert result["holdout_evaluated"] and not result["promotion"]
    assert not result["qualification_claim"]
    assert len(result["games"]["stages"])==2
    final=long.summary(result)["games"]["stages"][1]
    assert final["continual_updates"]==final["fresh_total_updates"]==4
    assert final["fresh_updates"]==2


def test_reconstruct_all_games_before_any_holdout(tmp_path,monkeypatch):
    root=tmp_path/"curve"
    calls=[]
    real=long._evaluate
    def trace(game,policies,spec,split,path):
        calls.append((game,split))
        return real(game,policies,spec,split,path)
    monkeypatch.setattr(long,"_evaluate",trace)
    trained=long.train(root,games=("stages","gates"),horizons=(2,3),episodes=2,updates=1)
    assert all(split=="development" for _,split in calls)
    calls.clear()
    long.evaluate(root,trained["artifact"])
    assert calls[:4]==[("stages","development")]*2+[("gates","development")]*2
    assert all(split=="holdout" for _,split in calls[4:])
    store=ReasoningArtifacts(root)
    payload=store.load(long.KIND,trained["artifact"])
    payload["games"]["gates"]["stages"][1]["continual"]["policy_sha256"]="0"*64
    bad=store.save(long.KIND,payload)
    calls.clear()
    with pytest.raises(ValueError,match="evidence differs"):
        long.evaluate(root,bad)
    assert all(split=="development" for _,split in calls)


def test_invalid_artifact_scope_fails_before_reconstruction(tmp_path,monkeypatch):
    root=tmp_path/"curve"
    root.mkdir()
    spec=long.scope(("stages",),(2,3),2,1,7)
    spec["stages"][0]={}
    ident=ReasoningArtifacts(root).save(long.KIND,dict(scope=spec,games={},holdout_evaluated=False,promotion=False))
    monkeypatch.setattr(long,"_build",lambda *a:pytest.fail("Invalid artifact reconstructed"))
    with pytest.raises(ValueError,match="Invalid frozen"):
        long.evaluate(root,ident)
