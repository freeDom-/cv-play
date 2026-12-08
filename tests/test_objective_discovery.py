from contextlib import closing
import pytest

from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.reasoning_game import ReasoningRelay
from cvplay.reasoning_data import Sample
from cvplay.reasoning_artifacts import ReasoningArtifacts
from cvplay.objective_discovery import discover_objectives,evaluate_objectives,select_cues,qualifies


def test_discovery_and_frozen_holdout(tmp_path,monkeypatch):
    reset=ReasoningRelay.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(ReasoningRelay,"reset",track)
    root=tmp_path/"reasoning"
    report=discover_objectives(root)
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])
    assert not report["holdout_evaluated"] and not report["promotion"]
    assert all(r["accepted"] and r["confidence_score"]==1 for r in report["objectives"])
    assert report["train_samples"]==32 and report["development_samples"]==32
    assert not set(report["train_frames"])&set(report["development_frames"])
    seen.clear()
    evaluation=evaluate_objectives(root,report["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert len(evaluation["results"])==3 and evaluation["holdout_frame_overlap"]==0
    assert all(r["validated"] and r["metrics"]["balanced_accuracy"]==1 for r in evaluation["results"])
    assert not evaluation["native_authority"] and not evaluation["causal"]
    store=ReasoningArtifacts(root)
    with closing(store.connect(True)) as db,db:
        db.execute("UPDATE artifacts SET data=data||' ' WHERE id=?",(report["artifact"],))
    with pytest.raises(ValueError,match="corrupted"):
        evaluate_objectives(root,report["artifact"])


def test_spurious_train_cue_rejected_by_development():
    cue=("region",(240,16,16),1)
    def row(seed,positive,visible):
        return Sample(seed,("a","s"),0,(),(cue,) if visible else (),"a"*64,"b"*64,"a",1 if positive else -1,True)
    train=[row(i,i<4,i<4) for i in range(8)]
    development=[row(i,i<4,i>=4) for i in range(8)]
    result=select_cues(train,development,"positive_reward")
    assert qualifies(result["training"])
    assert not result["accepted"] and result["development"]["precision"]==0


def test_artifact_kind_and_scope_validation(tmp_path):
    store=ReasoningArtifacts(tmp_path)
    ident=store.save("objective-v1",{"scope":"incorrect"})
    with pytest.raises(ValueError,match="scope"):
        evaluate_objectives(tmp_path,ident)
    with pytest.raises(ValueError,match="kind"):
        store.load("world-v1",ident)


def test_metrics_tamper_even_with_recomputed_artifact_id(tmp_path,monkeypatch):
    from cvplay import objective_discovery as discovery
    root=tmp_path/"reasoning"
    report=discover_objectives(root)
    store=ReasoningArtifacts(root)
    payload=store.load("objective-v1",report["artifact"])
    payload["objectives"][0]["training"]["precision"]=.99
    bad=store.save("objective-v1",payload)
    monkeypatch.setattr(discovery,"collect_split",lambda _:pytest.fail("Invalid artifact reached holdout"))
    with pytest.raises(ValueError,match="metrics"):
        evaluate_objectives(root,bad)
