from dataclasses import replace
from io import BytesIO

from PIL import Image
import pytest

from cvplay.actions import ActionCapabilities
from cvplay.core import Observation
from cvplay.model_based_rl import Learner, visual_state
from cvplay.replay import Transition


def frame(color):
    data=BytesIO()
    Image.new("RGB",(48,48),color).save(data,format="PNG")
    return data.getvalue()


def collect(learner,seed,terminal=True):
    f=[frame(color) for color in ((255,0,0),(0,255,0),(0,0,255))]
    model=learner.episode(seed,training=True)
    rows,history=[],[]
    for i in range(2):
        obs=Observation(f[i],0.)
        choice=model.decide(obs,learner.caps.keys,history,"")
        rows.append(Transition("a"*32,i,f[i],f[i+1],choice.action.key,float(i),"native",terminal and i==1))
        history.append(dict(before=obs.digest,key=choice.action.key,after=Observation(f[i+1],0.).digest))
    return model,rows


def test_supported_native_model_plans_but_control_does_not():
    caps=ActionCapabilities(("a",))
    a= Learner(caps,planning=True)
    b= Learner(caps,planning=False)
    for i in range(3):
        for learner in (a,b):
            model,rows=collect(learner,i)
            learner.update(model,rows,step_budget=2)
        assert a.values==b.values
        assert a.outcomes==b.outcomes
    assert a.diagnostics()["supported_edges"]==2
    assert a.diagnostics()["planned_edges"]==2
    assert b.diagnostics()["planned_edges"]==0
    first=visual_state(rows[0].before)
    assert a.plans[first,"a"]==pytest.approx(.95)
    assert a.plans[first,"a"]>a.values[first,"a"]
    before=a.snapshot()
    policy=a.episode(9)
    obs=Observation(rows[0].before,0.)
    assert policy.decide(obs,caps.keys,[],"").action.key=="a"
    assert a.snapshot()==before


def test_incomplete_trajectory_native_td_and_stale_rejection():
    learner=Learner(ActionCapabilities(("a","s")),planning=True)
    model,rows=collect(learner,3,False)
    with pytest.raises(ValueError,match="Incomplete"):
        learner.update(model,rows,step_budget=3)
    with pytest.raises(ValueError):
        learner.update(model,[replace(rows[0],reward_source="visual_proxy"),rows[1]],step_budget=2)
    assert not learner.values
    learner.update(model,rows,step_budget=2)
    assert learner.observations==2 and learner.updates==1
    assert not learner.plans
    with pytest.raises(ValueError,match="stale"):
        learner.update(model,rows,step_budget=2)


def test_conflicting_model_outcomes_abstain():
    learner=Learner(ActionCapabilities(("a",)),planning=True)
    for i in range(4):
        model,rows=collect(learner,i)
        rows[-1]=replace(rows[-1],reward=float(i%2))
        learner.update(model,rows,step_budget=2)
    state=visual_state(rows[-1].before)
    assert learner.estimate(state,"a") is None
    assert (state,"a") not in learner.plans


def test_model_based_comparison(tmp_path):
    from cvplay.qualification_v2 import train_comparison,evaluate_comparison
    root=tmp_path/"comparison"
    trained=train_comparison(root,games=("racing",),algorithms=("model-based-v1","td-control-v1"),
                             episodes=2,steps=4,repetitions=1)
    for name in ("model-based-v1","td-control-v1"):
        row=trained["games"]["racing"]["algorithms"][name][0]
        assert row["updates"]==2
        assert row["model_based"]["observed_transitions"]==sum(r["steps"] for r in row["training"])
        assert not row["model_based"]["predicted_native_authority"]
    evaluated=evaluate_comparison(root,trained["artifact"])
    assert evaluated["holdout_evaluated"] and not evaluated["promotion"]


def test_repeated_loop_in_one_episode_cannot_establish_support():
    learner=Learner(ActionCapabilities(("a",)),planning=True)
    model=learner.episode(2,training=True)
    png=frame((255,0,0))
    obs=Observation(png,0.)
    rows,history=[],[]
    for i in range(4):
        action=model.decide(obs,learner.caps.keys,history,"").action
        rows.append(Transition("a"*32,i,png,png,action.key,0.,"native",False))
        history.append(dict(before=obs.digest,key=action.key,after=obs.digest))
    learner.update(model,rows,step_budget=4)
    state=visual_state(png)
    assert learner.episode_support[state,"a"]==1
    assert learner.estimate(state,"a") is None
    assert learner.snapshot()["plans"]==[]


def test_frozen_plan_digest_includes_derived_scores():
    learner=Learner(ActionCapabilities(("a",)),planning=True)
    for i in range(3):
        model,rows=collect(learner,i)
        learner.update(model,rows,step_budget=2)
    before=learner.snapshot()
    pair=next(iter(learner.plans))
    learner.plans[pair]+=1.
    assert learner.snapshot()!=before
