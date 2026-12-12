from PIL import Image,ImageDraw
from cvplay.actions import ActionCapabilities,ExtendedAction
from cvplay.core import Observation,Outcome
from cvplay.live_learning import candidates,RegionLearner,LearningLedger,MIN_POSITIVE
from cvplay.moving import MovingPuzzle
from cvplay.storage import Profile


def test_region_proposals_follow_relocated_objects_without_game_labels():
    caps=MovingPuzzle.action_capabilities
    env=MovingPuzzle()
    a=env.observe()
    env.reset(19)
    b=env.observe()
    c1,p1=candidates(a,caps)
    c2,p2=candidates(b,caps)
    assert c1==c2 and dict(p1).keys()==dict(p2).keys()
    assert dict(p1)!=dict(p2)
    assert all(action.kind in ("click","drag") for _,action in p1)


def test_reward_counts_qualify_only_repeated_nonconflicting_evidence():
    env=MovingPuzzle()
    obs=env.observe()
    context,pool=candidates(obs,env.action_capabilities)
    rule,action=pool[0]
    assert RegionLearner(env.action_capabilities,[(context,rule,1)],frozen=True).propose(obs,env.action_capabilities) is None
    good=[(context,rule,1)]*MIN_POSITIVE
    assert RegionLearner(env.action_capabilities,good,frozen=True).propose(obs,env.action_capabilities)==action
    assert RegionLearner(env.action_capabilities,good+[(context,rule,-1)],frozen=True).propose(obs,env.action_capabilities) is None


def test_seed_reservation_persists_without_promoting(tmp_path):
    p=Profile(tmp_path)
    ledger=LearningLedger(p,"moving",MovingPuzzle.action_capabilities)
    assert ledger.reserve(2)==300000000
    reopened=LearningLedger(Profile(tmp_path),"moving",MovingPuzzle.action_capabilities)
    assert reopened.reserve(1)==300000002
    assert reopened.summary()["trials"]==0 and p.champion()==(None,[])
