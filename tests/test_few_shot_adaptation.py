import pytest
torch=pytest.importorskip("torch")

from cvplay import few_shot_adaptation as adapt
from cvplay import multisource_encoder as multi
from cvplay.reasoning_artifacts import ReasoningArtifacts


@pytest.fixture(autouse=True)
def threads():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_matched_adaptation_and_holdout(tmp_path):
    source=tmp_path/"bank"
    bank=multi.train(source,episodes=2,steps=4,updates=2)
    root=tmp_path/"adaptation"
    trained=adapt.train(root,source,bank["artifact"],episodes=2,steps=4,updates=2)
    assert not trained["holdout_evaluated"]
    assert trained["scope"]["game"]=="platformer"
    initial=trained["initial_encoders"]
    assert initial["frozen-transfer"]==initial["finetuned-transfer"]==bank["checkpoint"]["sha256"]
    assert initial["scratch"]==initial["frozen-random"]==trained["initial_encoder_sha256"]
    for stage in trained["stages"]:
        metrics=stage["metrics"]
        assert set(metrics)==set(adapt.LEARNERS)
        assert all(m["updates"]==stage["updates"] and m["sampled"]==16*stage["updates"]
                   for m in metrics.values())
        assert metrics["frozen-transfer"]["encoder_sha256"]==initial["frozen-transfer"]
        assert metrics["frozen-random"]["encoder_sha256"]==initial["frozen-random"]
        assert metrics["scratch"]["trainable_parameters"]>metrics["frozen-random"]["trainable_parameters"]
    with pytest.raises(ValueError,match="authorization"):
        adapt.evaluate(root,trained["artifact"],source)
    result=adapt.evaluate(root,trained["artifact"],source,authorize=True)
    assert result["holdout_evaluated"] and not result["promotion"]
    for stage in result["stages"]:
        assert len(stage["paired_reward_delta"]["frozen-transfer"])==4
        assert set(stage["holdout"]["results"])==set(adapt.ARMS)
    stored=ReasoningArtifacts(root).load(adapt.KIND,trained["artifact"])
    stored["stages"][0]["sampling_sha256"]="0"*64
    invalid=ReasoningArtifacts(root).save(adapt.KIND,stored)
    with pytest.raises(ValueError,match="evidence differs"):
        adapt.evaluate(root,invalid,source,authorize=True)


def test_rebuild_failure_precedes_target_access(tmp_path,monkeypatch):
    source=tmp_path/"bank"
    bank=multi.train(source,episodes=2,steps=4,updates=1)
    def fail(*args,**kwargs):
        raise AssertionError("target collection occurred")
    monkeypatch.setattr(adapt,"_collect",fail)
    root=tmp_path/"adaptation"
    with pytest.raises(ValueError,match="Unknown"):
        adapt.train(root,source,"0"*64,episodes=2,steps=4,updates=1)
    assert not root.exists()
    with pytest.raises(ValueError,match="separate"):
        adapt.train(source/"nested",source,bank["artifact"])


def test_adaptation_repetition_seed_bands(tmp_path):
    source=tmp_path/"bank"
    bank=multi.train(source,episodes=2,steps=4,updates=1)
    scopes=[adapt.scope(bank,bank["artifact"],2,4,1,7,i) for i in range(3)]
    for i,a in enumerate(scopes):
        for b in scopes[i+1:]:
            assert not set(a["training_seeds"]) & set(b["training_seeds"])
            for split in ("development","holdout"):
                assert not set(a["seeds"][split]) & set(b["seeds"][split])
    with pytest.raises(ValueError,match="repetition"):
        adapt.scope(bank,bank["artifact"],2,4,1,7,True)
