import pytest
from cvplay.anchor_game import AnchorPuzzle
from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.discovery import RelativeActionModel
from cvplay.engine import train_iteration
from cvplay.knowledge_library import export_champion
from cvplay.transfer_game import TransferChallenge
from cvplay.storage import Profile
from cvplay.transfer import train_transfer,evaluate_transfer


def test_native_cross_game_transfer(tmp_path,monkeypatch):
    source=Profile(tmp_path/"anchor")
    source.bind_environment("anchors")
    report=train_iteration(AnchorPuzzle,source,RelativeActionModel(),"Locate target",episodes=8,max_steps=4,seed=10)
    assert report["promoted"] is not None
    root=tmp_path/"library"
    export_champion(source.root,root,"anchors",report["promoted"])
    reset=TransferChallenge.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(TransferChallenge,"reset",track)
    result=train_transfer(tmp_path/"target",root)
    assert set(seen)==set(SPLIT_SEEDS["train"])|set(SPLIT_SEEDS["development"])
    assert result["train"]["summary"]["candidate"]["positive"]==8
    assert result["train"]["summary"]["candidate"]["mean_reward"]>result["train"]["summary"]["scratch"]["mean_reward"]
    assert result["accepted"] and not result["holdout_evaluated"]
    seen.clear()
    evaluated=evaluate_transfer(tmp_path/"target",result["artifact"])
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert evaluated["validated"] and not evaluated["promotion"] and not evaluated["full_game_completed"]
    assert evaluated["evaluation"]["summary"]["candidate"]["positive"]==8

    from cvplay.reasoning_artifacts import ReasoningArtifacts
    store=ReasoningArtifacts(tmp_path/"target")
    modified=store.load("transfer-v1",result["artifact"])
    modified["train"]["summary"]["candidate"]["positive"]=0
    bad=store.save("transfer-v1",modified)
    with pytest.raises(ValueError,match="summary"):
        evaluate_transfer(tmp_path/"target",bad)
