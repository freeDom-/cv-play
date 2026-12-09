from dataclasses import replace
from io import BytesIO
import random

from PIL import Image
import pytest

torch=pytest.importorskip("torch")

from cvplay.actions import ActionCapabilities
from cvplay.actor_critic import ActorCriticPolicy
from cvplay.core import Observation
from cvplay.ppo import Collector,PPOTrainer,advantages,clipped_objective
from cvplay.replay import Transition


def test_native_terminal_vs_budget_bootstrap():
    rewards=torch.tensor([1.,2.])
    values=torch.tensor([.5,1.])
    end=torch.tensor([False,True])
    a,t=advantages(rewards,values,end,torch.tensor(9.),gamma=.5,lam=1.)
    assert a.tolist()==[1.5,1.] and t.tolist()==[2.,2.]
    end[-1]=False
    a,t=advantages(rewards,values,end,torch.tensor(4.),gamma=.5,lam=1.)
    assert a.tolist()==[2.5,3.] and t.tolist()==[3.,4.]
    with pytest.raises(ValueError):
        advantages(rewards,values,torch.tensor([True,False]),torch.tensor(0.))


def test_clipped_surrogate_positive_and_negative():
    ratio=torch.tensor([1.5,.5])
    loss=clipped_objective(ratio.log(),torch.zeros(2),torch.tensor([1.,-1.]))
    assert loss.item()==pytest.approx(-.2)
    assert clipped_objective(torch.zeros(2),torch.zeros(2),torch.tensor([1.,1.])).item()==-1.


def collect(policy,terminal=False):
    png=[]
    for color in ((255,0,0),(0,255,0),(0,0,255)):
        data=BytesIO()
        Image.new("RGB",(48,48),color).save(data,format="PNG")
        png.append(data.getvalue())
    collector=Collector(policy,random.Random(9))
    rows,history=[],[]
    for i in range(2):
        obs=Observation(png[i],0.)
        decision=collector.decide(obs,policy.capabilities.keys,history,"")
        rows.append(Transition("a"*32,i,png[i],png[i+1],decision.action.key,1.,"native",terminal and i==1))
        history.append(dict(before=obs.digest,key=decision.action.key,after=Observation(png[i+1],0.).digest))
    return collector,rows


def test_ppo_updates_incomplete_native_episode_and_rejects_reuse():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        p=ActorCriticPolicy(ActionCapabilities(("a","s")),8)
        trainer=PPOTrainer(p)
        initial=p.export_state()
        sampler,rows=collect(p)
        with pytest.raises(ValueError,match="budget"):
            trainer.update(sampler,rows,step_budget=3)
        tampered=[replace(rows[0],reward_source="visual_proxy"),rows[1]]
        with pytest.raises(ValueError):
            trainer.update(sampler,tampered,step_budget=2)
        original=sampler.samples[0]
        sampler.samples[0]=replace(original,logp=original.logp-.5)
        with pytest.raises(ValueError,match="behavior policy"):
            trainer.update(sampler,rows,step_budget=2)
        sampler.samples[0]=replace(original,probabilities=(.5,.5))
        if original.probabilities!=(.5,.5):
            with pytest.raises(ValueError,match="behavior policy"):
                trainer.update(sampler,rows,step_budget=2)
        sampler.samples[0]=original
        assert trainer.update(sampler,rows,step_budget=2)["bootstrapped"]
        assert trainer.diagnostics()["last_behavior_kl"]>=0
        assert p.export_state()!=initial
        assert trainer.diagnostics()["optimizer_steps"]==3
        with pytest.raises(ValueError,match="stale"):
            trainer.update(sampler,rows,step_budget=2)
        fresh,rows=collect(p,True)
        assert not trainer.update(fresh,rows,step_budget=4)["bootstrapped"]
        assert trainer.diagnostics()["native_terminal"]==1
        assert trainer.diagnostics()["truncated"]==1
    finally:
        torch.set_num_threads(previous)


def test_ppo_reference_comparison(tmp_path):
    from cvplay.qualification_v2 import train_comparison,evaluate_comparison
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root=tmp_path/"comparison"
        trained=train_comparison(root,games=("racing",),algorithms=("actor-critic-v1","ppo-v1"),
                                 episodes=2,steps=4,repetitions=1)
        ppo=trained["games"]["racing"]["algorithms"]["ppo-v1"][0]
        assert ppo["updates"]==2
        assert ppo["ppo"]["optimizer_steps"]==6
        assert ppo["ppo"]["truncated"]+ppo["ppo"]["native_terminal"]==2
        assert evaluate_comparison(root,trained["artifact"])["holdout_evaluated"]
    finally:
        torch.set_num_threads(previous)


def test_single_step_native_credit_not_normalized_away():
    reward=torch.tensor([1.])
    advantage,target=advantages(reward,torch.tensor([0.]),torch.tensor([True]),torch.tensor(0.))
    logp=torch.tensor([-.7],requires_grad=True)
    clipped_objective(logp,logp.detach(),advantage).backward()
    assert advantage.item()==1. and target.item()==1.
    assert logp.grad.item()==pytest.approx(-1.)
