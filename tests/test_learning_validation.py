import pytest
torch=pytest.importorskip("torch")

from cvplay import learning_validation as lv,adaptive_exploration as ae
from cvplay.reasoning_artifacts import ReasoningArtifacts

BODY=dict(games=["platformer"],episodes=8,steps=4,updates=1,repetitions=2)


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_all_repetition_reconstruction_before_holdout(tmp_path,monkeypatch):
    root=tmp_path/"validation"
    run=lv.train(root,**BODY)
    a,b=run["repetitions"]
    assert a["seed_band"]==1 and b["seed_band"]==2
    assert not set(a["training_seeds"]) & set(b["training_seeds"])
    for split in ("development","holdout"):
        assert not set(a["evaluation_seeds"][split]) & set(b["evaluation_seeds"][split])
    with pytest.raises(ValueError,match="authorization"):
        lv.evaluate(root,run["artifact"])
    result=lv.evaluate(root,run["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    assert set(result["aggregate"])=={"platformer"}
    for row in result["repetitions"]:
        for stage in row["stages"]:
            assert len(stage["per_seed"]["uniform"])==4
    for stage in result["aggregate"]["platformer"]:
        assert all(m["episodes"]==8 and len(m["repetition_means"])==2
                   for m in stage["arms"].values())
    cost=result["cost"]
    assert cost["reconstruction_included"]
    assert cost["optimizer_steps"]==2*run["cost"]["optimizer_steps"]
    assert cost["total_actions"]<=result["scope"]["max_total_actions"]
    stored=ReasoningArtifacts(root).load(lv.KIND,run["artifact"])
    stored["repetitions"][1]["artifact"]="0"*64
    invalid=ReasoningArtifacts(root).save(lv.KIND,stored)
    def forbidden(*args,**kwargs):
        raise AssertionError("Holdout started before all repetitions reconstructed")
    monkeypatch.setattr(ae,"_holdout",forbidden)
    with pytest.raises(ValueError,match="Unknown"):
        lv.evaluate(root,invalid,authorize=True)


@pytest.mark.parametrize("changes",[
    dict(games=["platformer","platformer"]),dict(games=["unknown"]),
    dict(repetitions=True),dict(repetitions=1),
    dict(games=["platformer","workshop"],repetitions=3,episodes=32,steps=64)])
def test_scope_rejects_excessive_or_invalid_runs(changes):
    with pytest.raises(ValueError):
        lv.scope(**(BODY|changes))


def test_cost_ceiling_includes_reconstruction_and_all_frozen_controls():
    spec=lv.scope(**BODY)
    assert spec["max_total_actions"]==2*4*(2*3*8+3*2*5*4)
    assert spec["max_total_optimizer_steps"]==2*2*3*8


def test_aggregate_keeps_game_rewards_separate():
    spec=lv.scope(**(BODY|dict(games=["platformer","workshop"])))
    rows=[]
    for game,values in (("platformer",[-1,1]),("workshop",[10,20])):
        for value in values:
            rows.append(dict(game=game,stages=[dict(episodes=8,holdout={
                a:dict(mean_reward=value,positive_terminals=0,episodes=4) for a in ae.ARMS})]))
    result=lv._aggregate(spec,rows)
    assert result["platformer"][0]["arms"]["uniform"]["mean_of_repetition_means"]==0
    assert result["workshop"][0]["arms"]["uniform"]["mean_of_repetition_means"]==15
    with pytest.raises(ValueError,match="scope"):
        lv._aggregate(spec,rows[:-1])
