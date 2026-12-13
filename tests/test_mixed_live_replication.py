import pytest
from cvplay.mixed_live_replication import compare,plan
from cvplay.live_learning_replication import plan as prior_plan
from cvplay.live_learning_run import run
from cvplay.live_learning_evaluation import evaluate
from cvplay.storage import Profile


def test_matched_seed_plan_is_new_and_only_reused_across_variants():
    rows=plan()
    assert len(rows)==12
    seed_sets=[]
    for a,b in zip(rows[::2],rows[1::2]):
        assert a["variant"]=="relative-v1" and b["variant"]=="mixed-v2"
        for field in ("game","repetition","train_seeds","holdout_seeds"):
            assert a[field]==b[field]
        seed_sets.extend(a["train_seeds"]+a["holdout_seeds"])
    assert len(seed_sets)==60 and len(set(seed_sets))==60
    assert set(seed_sets).isdisjoint(s for row in prior_plan()
        for field in ("train_seeds","holdout_seeds") for s in row[field])


def test_matched_replication_requires_both_authorizations_and_new_workspace(tmp_path):
    with pytest.raises(ValueError,match="authorization"):
        compare(tmp_path/"new",authorize_learning=True)
    assert not (tmp_path/"new").exists()
    with pytest.raises(ValueError,match="new workspace"):
        compare(tmp_path,authorize_learning=True,authorize_evaluation=True)


def test_matched_variant_seed_admission_on_separate_profiles(tmp_path):
    reports=[]
    for variant in ("relative-v1","mixed-v2"):
        p=Profile(tmp_path/variant)
        result=run(p,"anchors",authorize=True,authorize_learning=True,variant=variant,
                   seconds=10,episodes=2,actions=16,initial_seed=330900000)
        assert result["episodes"][0]["seed"]==330900000
        report=evaluate(p,"anchors",authorize=True,variant=variant,
                        episodes=1,steps=8,holdout_seeds=(730900000,))
        assert report["completed_pairs"]==1 and not report["learning_mutated"]
        reports.append(report)
    assert reports[0]["results"]["frozen"][0]["initial_frame"]==reports[1]["results"]["frozen"][0]["initial_frame"]
