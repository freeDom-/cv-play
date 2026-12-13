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
    assert RegionLearner(env.action_capabilities,[(context,rule,1,300000000)],frozen=True).propose(obs,env.action_capabilities) is None
    duplicate=[(context,rule,1,300000000)]*MIN_POSITIVE
    assert RegionLearner(env.action_capabilities,duplicate,frozen=True).propose(obs,env.action_capabilities) is None
    good=[(context,rule,1,300000000+i) for i in range(MIN_POSITIVE)]
    assert RegionLearner(env.action_capabilities,good,frozen=True).propose(obs,env.action_capabilities)==action
    assert RegionLearner(env.action_capabilities,good+[(context,rule,-1,300000010)],frozen=True).propose(obs,env.action_capabilities) is None


def test_seed_reservation_persists_without_promoting(tmp_path):
    p=Profile(tmp_path)
    ledger=LearningLedger(p,"moving",MovingPuzzle.action_capabilities)
    assert ledger.reserve(2)==300000000
    reopened=LearningLedger(Profile(tmp_path),"moving",MovingPuzzle.action_capabilities)
    assert reopened.reserve(1)==300000002
    assert reopened.summary()["trials"]==0 and p.champion()==(None,[])


def test_ledger_validates_recorded_relative_rule_and_cancellation(tmp_path):
    import pytest
    from cvplay.actions import action_dict
    from cvplay.storage import Recording
    profile=Profile(tmp_path)
    env=MovingPuzzle()
    caps=env.action_capabilities
    ledger=LearningLedger(profile,"moving",caps)
    seed=ledger.reserve(1)
    env.reset(seed)
    policy=ledger.learner()
    policy.start()
    before=env.observe()
    action=policy.propose(before,caps)
    outcome=env.act(action)
    after=env.observe()
    policy.observe(before,action,after,outcome)
    rec=Recording(tmp_path)
    rec.event("session_context",environment="moving",seed=seed,learning_authorized=True,mode="learn")
    rec.event("configuration",exploration="relative-reward-v1",learning=True,action_capabilities=caps.describe(),max_requests=0)
    rec.event("initial_observation",frame=rec.frame(before),terminal=False)
    rec.event("action_request",step=0,key=action.key,action=action_dict(action),before=rec.frame(before))
    rec.event("action_result",step=0,after=rec.frame(after),reward=outcome.reward,reward_source="native",terminal=outcome.terminal)
    report=dict(actions=1,stop="action budget",reward=outcome.reward,terminal=outcome.terminal)
    rec.event("session_end",steps=1,**report)
    with pytest.raises(InterruptedError):
        ledger.commit(rec.id,seed,policy,report,cancelled=lambda:True)
    assert ledger.summary()["trials"]==0
    original=policy.pending[0]
    alternative=next(rule for rule,a in candidates(before,caps)[1] if a!=action)
    policy.pending[0]=(*original[:4],alternative,*original[5:])
    with pytest.raises(ValueError,match="visual action"):
        ledger.commit(rec.id,seed,policy,report)
    assert ledger.summary()["trials"]==0
    policy.pending[0]=original
    assert ledger.commit(rec.id,seed,policy,report)["trials"]==1
    with pytest.raises(ValueError,match="already committed"):
        ledger.commit(rec.id,seed,policy,report)
    assert ledger.summary()["trials"]==1


def test_read_only_empty_ledger_does_not_create_tables(tmp_path):
    import pytest
    from contextlib import closing
    profile=Profile(tmp_path)
    ledger=LearningLedger(profile,"moving",MovingPuzzle.action_capabilities,read_only=True)
    assert ledger.snapshot()[0]==() and ledger.summary()["trials"]==0
    with pytest.raises(ValueError,match="read-only"):
        ledger.reserve(1)
    with closing(profile.connect()) as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='live_learning_episodes'").fetchone() is None



def test_candidate_diagnostics_distinguish_abstention_without_changing_pool(monkeypatch):
    from cvplay import live_learning
    from cvplay.relative import Region
    env=MovingPuzzle()
    obs=env.observe()
    caps=env.action_capabilities
    cases=[
        ((), "no_visible_region"),
        ((Region((1,2,3),4,(.2,.2)),Region((1,2,3),4,(.8,.8))), "ambiguous_regions"),
        ((Region((1,2,3),4,(.2,.2),False),), "invalid_region_samples"),
        (tuple(Region((1,2,3),4,(.2,.2)) for _ in range(live_learning.MAX_REGIONS+1)), "region_limit"),
    ]
    for visible,code in cases:
        monkeypatch.setattr(live_learning,"regions",lambda obs:visible)
        context,pool,diagnostic=live_learning.candidate_diagnostics(obs,caps)
        assert not pool and candidates(obs,caps)==(context,pool)
        assert diagnostic["reason_code"]==code
        policy=RegionLearner(caps)
        assert policy.propose(obs,caps) is None
        report=policy.report()
        assert report["abstention_code"]==code
        assert report["stop_reason"]=="no unambiguous relative proposal"
        assert report["proposal_diagnostics"]==diagnostic
        assert policy.propose(obs,caps) is None and not policy.pending


def test_frozen_diagnostics_distinguish_unqualified_from_ambiguous():
    env=MovingPuzzle()
    obs=env.observe()
    caps=env.action_capabilities
    context,pool=candidates(obs,caps)
    rule,action=pool[0]
    policy=RegionLearner(caps,[(context,rule,1,300000000)],frozen=True)
    assert policy.propose(obs,caps) is None
    report=policy.report()
    assert report["abstention_code"]=="no_qualified_rule"
    assert report["proposal_diagnostics"]["candidate_count"]==len(pool)
    assert report["proposal_diagnostics"]["positive_nonconflicting_candidates"]==1
    assert report["proposal_diagnostics"]["qualified_candidates"]==0
    assert report["actions"]==0 and report["staged_trials"]==0
    qualified=RegionLearner(caps,[(context,rule,1,300000000+i) for i in range(MIN_POSITIVE)],frozen=True)
    assert qualified.propose(obs,caps)==action
    assert qualified.report()["abstention_code"] is None



def test_candidate_diagnostics_distinguish_unsupported_family_and_drag_anchors(monkeypatch):
    from cvplay import live_learning
    from cvplay.relative import Region
    obs=MovingPuzzle().observe()
    monkeypatch.setattr(live_learning,"regions",
                        lambda obs:(Region((1,2,3),4,(.2,.2)),))
    keyboard=ActionCapabilities(("a",),("hold",))
    _,pool,diagnostic=live_learning.candidate_diagnostics(obs,keyboard)
    assert not pool and diagnostic["reason_code"]=="unsupported_action_family"
    assert diagnostic["unsupported_action_kinds"]==["hold","tap"]
    drag=ActionCapabilities(("a",),("drag","hold"),("left",))
    _,pool,diagnostic=live_learning.candidate_diagnostics(obs,drag)
    assert not pool and diagnostic["reason_code"]=="insufficient_distinct_drag_anchors"
    assert diagnostic["unique_valid_regions"]==1
    assert diagnostic["unsupported_action_kinds"]==["hold","tap"]
    click=ActionCapabilities(("a",),("click","hold"),("left",))
    _,pool,diagnostic=live_learning.candidate_diagnostics(obs,click)
    assert len(pool)==1 and diagnostic["reason_code"] is None
    click.authorize(pool[0][1])
