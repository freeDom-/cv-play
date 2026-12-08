from contextlib import closing
import pytest

from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.reasoning_game import ReasoningRelay
from cvplay.reasoning_data import Sample
from cvplay.reasoning_artifacts import ReasoningArtifacts
from cvplay.world_model import WorldModel,train_world,evaluate_world,load_world,decode_features


def test_world_model_predicts_real_reserved_transitions(tmp_path,monkeypatch):
    reset=ReasoningRelay.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(ReasoningRelay,"reset",track)
    root=tmp_path/"world"
    report=train_world(root)
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])
    assert report["accepted"] and not report["holdout_evaluated"]
    assert report["development"]["joint_accuracy"]==1 and report["development"]["coverage"]==1
    assert len(report["rows"])==4
    model,payload=load_world(root,report["artifact"])
    start=decode_features(payload["start_states"][0])
    first=model.predict(start,"a")
    assert first.consequence.reward==0 and not first.consequence.terminal
    assert first.describe()["reward_source"]=="predicted"
    next_=model.predict(first.consequence.state,"s")
    assert next_.consequence.reward==1 and next_.consequence.terminal
    assert model.predict(next_.consequence.state,"s").consequence is None
    with pytest.raises(ValueError):
        model.predict(start,"f12")
    seen.clear()
    evaluation=evaluate_world(root,report["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert evaluation["validated"] and evaluation["holdout_frame_overlap"]==0
    assert evaluation["metrics"]["coverage"]==evaluation["metrics"]["joint_accuracy"]==1
    assert evaluation["confidence_accuracy_gap"]==0
    store=ReasoningArtifacts(root)
    altered=store.load("world-v1",report["artifact"])
    altered["training"]["mean_confidence"]=.9
    tampered=store.save("world-v1",altered)
    with pytest.raises(ValueError,match="frozen counts"):
        load_world(root,tampered)
    assert not evaluation["promotion"] and not evaluation["native_authority"]
    with closing(ReasoningArtifacts(root).connect(True)) as db,db:
        db.execute("UPDATE artifacts SET data=data||' ' WHERE id=?",(report["artifact"],))
    with pytest.raises(ValueError,match="corrupted"):
        load_world(root,report["artifact"])


def test_unknown_low_support_and_conflicting_outcomes_abstain():
    before=(("region",(16,16,16),1),)
    after=(("region",(48,48,48),1),)
    def row(seed,reward):
        return Sample(seed,("a",),0,before,after,"a"*64,"b"*64,"a",reward,True)
    model=WorldModel.fit([row(100,1),row(101,1)])
    assert model.predict(before,"a").consequence is None
    model=WorldModel.fit([row(100,1),row(101,-1),row(102,1),row(103,-1)])
    estimate=model.predict(before,"a")
    assert estimate.consequence is None and estimate.confidence==.5 and estimate.support==4
    assert sum(item["probability"] for item in estimate.describe()["distribution"])==1
    assert model.predict(before,"s").support==0
    assert model.predict((),"a").consequence is None
    rows=model.describe()
    rows[0]["outcomes"][0]["outcome"]["reward"]=float("nan")
    with pytest.raises(ValueError):
        WorldModel(rows)


def test_world_rejects_repeated_and_heldout_training_samples():
    from dataclasses import replace
    state=(("region",(16,16,16),1),)
    sample=Sample(100,("a",),0,state,state,"a"*64,"b"*64,"a",0,True)
    with pytest.raises(ValueError,match="repeated"):
        WorldModel.fit([sample,sample])
    with pytest.raises(ValueError,match="training sample"):
        WorldModel.fit([replace(sample,seed=SPLIT_SEEDS["holdout"][0])])
