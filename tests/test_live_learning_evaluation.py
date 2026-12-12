import json
from cvplay.live_learning_run import run
from cvplay.live_learning_evaluation import evaluate,HOLDOUT_SEEDS
from cvplay.storage import Profile
from cvplay.live_learning import LearningLedger
from cvplay.moving import MovingPuzzle


def test_frozen_moving_holdout_measures_generalization_and_no_learning(tmp_path):
    profile=Profile(tmp_path)
    trained=run(profile,"moving",authorize=True,authorize_learning=True,seconds=30,episodes=6,actions=96)
    assert trained["learning_after"]["qualified_rules"]>=2
    before=LearningLedger(profile,"moving",MovingPuzzle.action_capabilities).rows()
    result=evaluate(Profile(tmp_path),"moving",authorize=True,episodes=8,steps=24)
    assert result["holdout_evaluated"] and result["completed_pairs"]==8
    assert set(e["seed"] for e in trained["episodes"]).isdisjoint(HOLDOUT_SEEDS)
    assert result["moving_acceptance_passed"],result["metrics"]
    assert result["metrics"]["frozen"]["positive_rate"]>result["metrics"]["exploration"]["positive_rate"]
    assert LearningLedger(profile,"moving",MovingPuzzle.action_capabilities).rows()==before
    assert profile.champion()==(None,[]) and not profile.history()
    assert all(a["initial_frame"]==b["initial_frame"] for a,b in zip(result["results"]["exploration"],result["results"]["frozen"]))
    print("LIVE_LEARNING_HOLDOUT "+json.dumps({k:result[k] for k in ("training","metrics","completed_pairs","moving_acceptance_passed","paired_reward_deltas")},sort_keys=True))
