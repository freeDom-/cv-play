import pytest
from cvplay.anchor_game import AnchorPuzzle
from cvplay.live_learning import LearningLedger
from cvplay.live_learning_run import run
from cvplay.live_learning_evaluation import evaluate,HOLDOUT_SEEDS
from cvplay.live_learning_replication import plan,replicate
from cvplay.storage import Profile


def test_replication_plan_is_fixed_and_disjoint():
    rows=plan()
    assert len(rows)==6 and {r["game"] for r in rows}=={"moving","anchors","markers"}
    all_seeds=[s for r in rows for k in ("train_seeds","holdout_seeds") for s in r[k]]
    assert len(all_seeds)==60 and len(set(all_seeds))==60
    assert set(all_seeds).isdisjoint(HOLDOUT_SEEDS)
    assert 300000000 not in all_seeds


def test_replication_authorization_and_fresh_workspace(tmp_path):
    root=tmp_path/"new"
    with pytest.raises(ValueError,match="authorization"):
        replicate(root,authorize_learning=True)
    assert not root.exists()
    with pytest.raises(ValueError,match="new workspace"):
        replicate(tmp_path,authorize_learning=True,authorize_evaluation=True)


def test_independent_anchor_learning_and_holdout(tmp_path):
    p=Profile(tmp_path)
    seed=310100000
    trained=run(p,"anchors",authorize=True,authorize_learning=True,seconds=10,episodes=3,
                actions=32,initial_seed=seed)
    assert trained["episodes"][0]["seed"]==seed
    assert trained["learning_after"]["trials"]>0
    ledger=LearningLedger(p,"anchors",AnchorPuzzle.action_capabilities)
    before=ledger.snapshot()
    with pytest.raises(ValueError,match="fresh ledger"):
        ledger.reserve(1,initial_seed=seed+100)
    for invalid in ((700000000,700000001),(710100000,710100000),[710100000,710100001]):
        with pytest.raises(ValueError,match="independent holdout seeds"):
            evaluate(p,"anchors",authorize=True,episodes=2,holdout_seeds=invalid)
    report=evaluate(p,"anchors",authorize=True,episodes=2,steps=8,holdout_seeds=(710100000,710100001))
    assert report["holdout_seeds"]==[710100000,710100001]
    assert report["completed_pairs"]==2 and report["holdout_evaluated"]
    assert ledger.snapshot()==before and not report["automatic_promotion"]
