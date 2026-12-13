import pytest
from cvplay.actions import ActionCapabilities
from cvplay.core import Observation,Outcome
from cvplay.live_learning import LearningLedger,RegionLearner
from cvplay.live_learning_run import run
from cvplay.live_learning_evaluation import evaluate,MIXED_HOLDOUT_SEEDS
from cvplay.markers import MarkerPuzzle
from cvplay.storage import Profile
from PIL import Image


def test_mixed_policy_can_propose_keyboard_without_pointer_anchor():
    obs=Observation.from_image(Image.new("RGB",(320,240),"black"))
    caps=ActionCapabilities(("a",),("click","hold"),("left",))
    policy=RegionLearner(caps,variant="mixed-v2")
    action=policy.propose(obs,caps)
    assert action is not None
    caps.authorize(action)
    policy.observe(obs,action,obs,Outcome(1,False))
    assert policy.pending and policy.report()["policy"]=="mixed-reward-v2"
    assert policy.causal.previous_positive in ("tap","hold")


def test_persistent_mixed_scope_and_frozen_evaluation_are_isolated(tmp_path):
    profile=Profile(tmp_path)
    game="markers"
    caps=MarkerPuzzle.action_capabilities
    report=run(profile,game,authorize=True,authorize_learning=True,seconds=15,
               episodes=2,actions=32,initial_seed=320000002,variant="mixed-v2")
    assert report["learning_variant"]=="mixed-v2"
    assert report["learning_after"]["trials"]>0
    mixed=LearningLedger(profile,game,caps,read_only=True,variant="mixed-v2")
    legacy=LearningLedger(profile,game,caps,read_only=True)
    before=mixed.snapshot()
    assert legacy.rows()==() and before[0]
    with pytest.raises(ValueError,match="independent holdout seeds"):
        evaluate(profile,game,authorize=True,episodes=1,variant="mixed-v2",holdout_seeds=(710100000,))
    result=evaluate(profile,game,authorize=True,episodes=1,steps=8,variant="mixed-v2")
    assert result["holdout_seeds"]==list(MIXED_HOLDOUT_SEEDS[:1])
    assert result["completed_pairs"]==1 and not result["automatic_promotion"]
    assert mixed.snapshot()==before and legacy.rows()==()
    assert profile.champion()==(None,[])
