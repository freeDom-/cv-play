import pytest
torch=pytest.importorskip("torch")

from cvplay import transfer_validation as tv
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


BODY=dict(games=["platformer"],episodes=2,steps=4,updates=1,repetitions=2)


def test_all_repetition_transfer_holdout(tmp_path,monkeypatch):
    root=tmp_path/"transfer"
    trained=tv.train(root,**BODY)
    a,b=trained["repetitions"]
    assert a["game"]==b["game"]=="platformer"
    assert not set(a["target_training_seeds"]) & set(b["target_training_seeds"])
    for game in tv.SOURCES:
        assert not set(a["source_training_seeds"][game]) & set(b["source_training_seeds"][game])
        assert not set(a["source_development_seeds"][game]) & set(b["source_development_seeds"][game])
    with pytest.raises(ValueError,match="authorization"):
        tv.evaluate(root,trained["artifact"])
    result=tv.evaluate(root,trained["artifact"],authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    for row in result["repetitions"]:
        stage=row["stages"][0]
        assert set(stage["variants"])==set(tv.VARIANTS)
        assert all(len(v["per_seed"]["scratch"])==4 for v in stage["variants"].values())
    stored=ReasoningArtifacts(root).load(tv.KIND,trained["artifact"])
    stored["repetitions"][1]["target_artifact"]="0"*64
    invalid=ReasoningArtifacts(root).save(tv.KIND,stored)
    def forbidden(*args,**kwargs):
        raise AssertionError("Holdout started before all repetitions reconstructed")
    monkeypatch.setattr(tv,"_variant_report",forbidden)
    with pytest.raises(ValueError,match="Unknown"):
        tv.evaluate(root,invalid,authorize=True)


@pytest.mark.parametrize("changes",[
    dict(games=["stages"]),dict(games=["platformer","platformer"]),
    dict(repetitions=True),dict(repetitions=1),
    dict(games=["platformer","workshop"],repetitions=3,episodes=8,steps=32,updates=16)])
def test_scope_rejects_invalid_or_excessive_runs(changes):
    with pytest.raises(ValueError):
        tv.scope(**(BODY|changes))


def test_optimizer_admission_includes_reconstruction():
    spec=tv.scope(**BODY)
    # Three source fits plus two target fits of each of four learned arms.
    assert spec["max_total_optimizer_steps"]==22
    assert spec["max_total_actions"]<=tv.MAX_ACTIONS
