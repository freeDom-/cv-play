from contextlib import closing
import random

import pytest

torch=pytest.importorskip("torch")

from cvplay.actions import ActionCapabilities
from cvplay.actor_benchmark import ActorChallenge
from cvplay.actor_critic import action_catalog,ActorTrial,SamplingActor,trajectory_returns,ActorCriticTrainer,generalized_advantages
from cvplay.actor_training import train_actor,evaluate_actor
from cvplay.algorithms import create_algorithm
from cvplay.benchmark_games import SPLIT_SEEDS
from cvplay.core import Outcome
from cvplay.neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile
from cvplay.storage import Profile


@pytest.fixture(autouse=True)
def single_cpu_thread():
    previous=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def test_parameterized_catalog_and_native_feedback():
    caps=ActionCapabilities(("a","s"),("hold","chord","move","click","scroll","drag"),("left",))
    actions=action_catalog(caps)
    assert actions==action_catalog(caps)
    assert len(actions)==len(set(actions))
    for action in actions:
        caps.authorize(action)
    assert {getattr(a,"kind","tap") for a in actions}=={"tap","hold","chord","move","click","scroll","drag"}
    env=ActorChallenge()
    env.reset(SPLIT_SEEDS["train"][0])
    obs=env.observe()
    policy=create_algorithm("actor-critic-v1",capabilities=env.action_capabilities,seed=1)
    sample=SamplingActor(policy,random.Random(1))
    action=sample.decide_action(obs,env.action_capabilities,[],"").action
    with pytest.raises(ValueError):
        sample.observe_action_outcome(obs,action,Outcome(1,True),"visual_proxy")
    assert not sample.trials
    sample.observe_action_outcome(obs,action,Outcome(1,True),"native")
    assert trajectory_returns(sample.trials)==[1.]
    with pytest.raises(ValueError):
        sample.decide_action(obs,env.action_capabilities,[],"")
    with pytest.raises(ValueError):
        trajectory_returns([ActorTrial(obs.png,0,1,True,"visual_proxy",0)])
    trainer=ActorCriticTrainer(policy)
    trainer.update([sample.trials])
    with pytest.raises(ValueError,match="stale"):
        trainer.update([sample.trials])
    with pytest.raises(ValueError):
        trajectory_returns([ActorTrial(obs.png,0,1,False,"native",0)])
    with pytest.raises(ValueError):
        policy.decide_action(obs,caps,[],"")


def test_actor_learns_authorized_click_and_hold(tmp_path,monkeypatch):
    reset=ActorChallenge.reset
    seen=[]
    def track(self,seed):
        seen.append(seed)
        return reset(self,seed)
    monkeypatch.setattr(ActorChallenge,"reset",track)
    root=tmp_path/"actor"
    training=train_actor(root,episodes=512,seed=0)
    assert set(seen)==set(SPLIT_SEEDS["train"])
    assert training["training"]["updates"]==128
    assert not training["holdout_evaluated"]
    profile=Profile(root)
    with closing(profile.connect()) as db:
        evidence=db.execute("SELECT COUNT(*) FROM evidence").fetchone()
    seen.clear()
    result=evaluate_actor(root,training["checkpoint"])
    assert set(seen)==set(SPLIT_SEEDS["holdout"])
    assert result["split_isolation_verified"] and result["initial_frame_overlap"]==0
    candidate=result["summary"]["candidate"]
    assert candidate["mean_reward"]>0
    assert candidate["mean_reward"]>result["summary"]["initial"]["mean_reward"]
    assert candidate["mean_reward"]>result["summary"]["random"]["mean_reward"]
    assert candidate["http_requests"]==0 and not result["promotion"]
    policy,_=NeuralCheckpoints(ReadOnlyNeuralProfile(root),"actor-challenge").load(training["checkpoint"])
    assert policy.capabilities==ActorChallenge.action_capabilities
    assert result["scope"]["catalog"]==policy.catalog()
    with closing(profile.connect()) as db:
        assert db.execute("SELECT COUNT(*) FROM evidence").fetchone()==evidence
    with pytest.raises(FileExistsError):
        train_actor(root,episodes=16)
    profile.set_setting("actor_manifest",{})
    with pytest.raises(ValueError,match="manifest"):
        evaluate_actor(root,training["checkpoint"])


def test_actor_aggregate_rollout_limit(monkeypatch):
    from cvplay import actor_critic
    env=ActorChallenge()
    env.reset(SPLIT_SEEDS["train"][0])
    obs=env.observe()
    policy=create_algorithm("actor-critic-v1",capabilities=env.action_capabilities,seed=1)
    trainer=ActorCriticTrainer(policy)
    trial=ActorTrial(obs.png,0,1,True,"native",0)
    monkeypatch.setattr(actor_critic,"MAX_ROLLOUT_BYTES",len(obs.png))
    with pytest.raises(ValueError,match="byte budget"):
        trainer.update([[trial],[trial]])
    assert trainer.updates==0


def test_generalized_advantages_reset_at_each_terminal():
    r=torch.tensor([0.,1.,-1.])
    v=torch.zeros(3)
    result=generalized_advantages(r,v,[2,1])
    assert result.tolist()==pytest.approx([.95*.8,1.,-1.])
