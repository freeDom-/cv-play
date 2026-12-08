"""Bounded parameterized-action actor-critic; no direct input or game state."""
from dataclasses import dataclass
from itertools import combinations
import math
import random

import torch
from torch import nn

from .actions import ActionCapabilities, ExtendedAction, action_dict
from .core import Action, Decision
from .neural import VisualEncoder, encode_png, validate_seed, resolve_device, export_parameters, restore_parameters

MAX_ACTIONS=128
POINTS=tuple((x,y) for y in (.25,.5,.75) for x in (.25,.5,.75))
DURATIONS=(250,500,750)
GAMMA=.95
GAE_LAMBDA=.8
EXPLORATION=.4
ENTROPY_WEIGHT=.03
MAX_TRAJECTORIES=8
MAX_STEPS=64
MAX_ROLLOUT_BYTES=32*1024*1024


def action_catalog(caps):
    """Finite versioned parameter bins. Unsupported or excessive scopes fail closed."""
    if not isinstance(caps,ActionCapabilities) or len(caps.keys)>8:
        raise ValueError("Invalid actor action capabilities")
    actions=[Action(key) for key in caps.keys]
    def add(kind,**params):
        if kind in caps.extended:
            actions.append(ExtendedAction.parse(dict(kind=kind,**params)))
    for key in caps.keys:
        for duration in DURATIONS:
            add("hold",keys=[key],duration_ms=duration)
    for keys in combinations(caps.keys,2):
        for duration in (250,750):
            add("chord",keys=keys,duration_ms=duration)
    for point in POINTS:
        add("move",point=point)
        for ticks in (-1,1):
            add("scroll",point=point,ticks=ticks)
        for button in caps.buttons:
            add("click",point=point,button=button)
    for button in caps.buttons:
        for start,end in (((.25,.5),(.75,.5)),((.75,.5),(.25,.5)),
                          ((.5,.25),(.5,.75)),((.5,.75),(.5,.25))):
            add("drag",point=start,end=end,button=button,duration_ms=250)
    if not 1<=len(actions)<=MAX_ACTIONS or len(set(actions))!=len(actions):
        raise ValueError("Actor action catalog exceeds budget")
    for action in actions:
        caps.authorize(action)
    return tuple(actions)


class ActorCriticNetwork(nn.Module):
    def __init__(self,count):
        super().__init__()
        self.encoder=VisualEncoder()
        self.actor=nn.Linear(32,count,device="cpu",dtype=torch.float32)
        self.critic=nn.Linear(32,1,device="cpu",dtype=torch.float32)

    def forward(self,frames):
        features=self.encoder(frames)
        return self.actor(features),self.critic(features).squeeze(1)


class ActorCriticPolicy:
    def __init__(self,capabilities,seed,*,device="cpu"):
        self.capabilities=capabilities
        self.actions=action_catalog(capabilities)
        self.seed=validate_seed(seed)
        self.device=resolve_device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.network=ActorCriticNetwork(len(self.actions))
        self.network.to(self.device).eval()
        self.generation=0

    def catalog(self):
        return [action_dict(a) for a in self.actions]

    def _scores(self,obs):
        with torch.inference_mode():
            logits,value=self.network(encode_png(obs.png).unsqueeze(0).to(self.device))
            if not torch.isfinite(logits).all().item() or not torch.isfinite(value).all().item():
                raise ValueError("Nonfinite actor output")
            return logits.squeeze(0).cpu()

    def decide_action(self,obs,capabilities,history,goal):
        if capabilities!=self.capabilities:
            raise ValueError("Actor action scope differs")
        return Decision(self.actions[self._scores(obs).argmax().item()],"Frozen actor-critic policy")

    def decide(self,obs,allowed_keys,history,goal):
        return self.decide_action(obs,ActionCapabilities(tuple(allowed_keys)),history,goal)

    def observe_outcome(self,obs,action,outcome,reward_source):
        return None

    observe_action_outcome=observe_outcome

    def export_state(self):
        return export_parameters(self.network)

    def restore_state(self,state):
        restore_parameters(self.network,state,self.device)
        self.generation+=1


@dataclass(frozen=True)
class ActorTrial:
    png: bytes
    action: int
    reward: float
    terminal: bool
    source: str
    generation: int


class SamplingActor:
    """One complete on-policy episode, retaining only actual native feedback."""
    def __init__(self,policy,rng):
        self.policy=policy
        self.rng=rng
        self.trials=[]
        self.pending=None
        self.generation=policy.generation
        self.bytes=0

    def decide_action(self,obs,capabilities,history,goal):
        if (capabilities!=self.policy.capabilities or self.pending is not None or len(self.trials)>=MAX_STEPS or
                self.generation!=self.policy.generation or self.trials and self.trials[-1].terminal):
            raise ValueError("Invalid actor sampling scope or state")
        scores=self.policy._scores(obs)
        probs=((1-EXPLORATION)*scores.softmax(0)+EXPLORATION/len(self.policy.actions)).tolist()
        index=self.rng.choices(range(len(probs)),weights=probs,k=1)[0]
        self.pending=(obs.digest,index)
        return Decision(self.policy.actions[index],"Sampled parameterized action")

    def decide(self,obs,allowed_keys,history,goal):
        return self.decide_action(obs,ActionCapabilities(tuple(allowed_keys)),history,goal)

    def observe_outcome(self,obs,action,outcome,reward_source):
        if (self.generation!=self.policy.generation or self.pending is None or self.pending[0]!=obs.digest or
                self.policy.actions[self.pending[1]]!=action or reward_source!="native" or
                type(outcome.reward) not in (int,float) or not -1e6<=outcome.reward<=1e6 or type(outcome.terminal) is not bool):
            raise ValueError("Invalid actor native feedback")
        if self.bytes+len(obs.png)>MAX_ROLLOUT_BYTES:
            raise ValueError("Actor trajectory byte budget exceeded")
        self.bytes+=len(obs.png)
        self.trials.append(ActorTrial(obs.png,self.pending[1],outcome.reward,outcome.terminal,reward_source,self.generation))
        self.pending=None

    observe_action_outcome=observe_outcome


def trajectory_returns(trials):
    if (not isinstance(trials,(list,tuple)) or not 1<=len(trials)<=MAX_STEPS or
            any(not isinstance(t,ActorTrial) or type(t.reward) not in (int,float) or not -1e6<=t.reward<=1e6 or
                type(t.terminal) is not bool or t.source!="native" or type(t.generation) is not int or t.generation<0 for t in trials) or
            not trials[-1].terminal or any(t.terminal for t in trials[:-1])):
        raise ValueError("Actor update requires a complete native trajectory")
    future=0.
    values=[]
    for trial in reversed(trials):
        future=trial.reward+GAMMA*future
        values.append(future)
    return list(reversed(values))


def generalized_advantages(rewards,values,lengths):
    if (rewards.ndim!=1 or values.shape!=rewards.shape or not isinstance(lengths,(list,tuple)) or
            not lengths or any(type(n) is not int or n<1 for n in lengths) or sum(lengths)!=len(rewards) or
            not torch.isfinite(rewards).all().item() or not torch.isfinite(values).all().item()):
        raise ValueError("Invalid actor advantage batch")
    result=[]
    start=0
    for length in lengths:
        r=rewards[start:start+length]
        v=values[start:start+length]
        future=v.new_zeros(())
        seq=[]
        for i in reversed(range(length)):
            delta=r[i]+GAMMA*(v[i+1] if i+1<length else v.new_zeros(()))-v[i]
            future=delta+GAMMA*GAE_LAMBDA*future
            seq.append(future)
        result.extend(reversed(seq))
        start+=length
    return torch.stack(result)


class ActorCriticTrainer:
    def __init__(self,policy,*,positive_aux=0.):
        if type(positive_aux) not in (int,float) or not 0<=positive_aux<=2:
            raise ValueError("Invalid native-positive auxiliary weight")
        self.policy=policy
        self.positive_aux=positive_aux
        self.optimizer=torch.optim.Adam(policy.network.parameters(),lr=.003)
        self.updates=0

    def update(self,trajectories):
        if not isinstance(trajectories,(list,tuple)) or not 1<=len(trajectories)<=MAX_TRAJECTORIES:
            raise ValueError("Invalid actor batch")
        frames,actions,rewards,lengths=[],[],[],[]
        total_bytes=0
        for trajectory in trajectories:
            trajectory_returns(trajectory)  # Validate complete native trajectory.
            lengths.append(len(trajectory))
            for trial in trajectory:
                if (type(trial.action) is not int or not 0<=trial.action<len(self.policy.actions) or
                        trial.generation!=self.policy.generation or not isinstance(trial.png,bytes)):
                    raise ValueError("Invalid or stale on-policy trial")
                total_bytes+=len(trial.png)
                if total_bytes>MAX_ROLLOUT_BYTES:
                    raise ValueError("Actor batch byte budget exceeded")
                frames.append(encode_png(trial.png))
                actions.append(trial.action)
                rewards.append(trial.reward)
        device=self.policy.device
        x=torch.stack(frames).to(device)
        a=torch.tensor(actions,dtype=torch.long,device=device)
        rewards=torch.tensor(rewards,dtype=torch.float32,device=device)
        net=self.policy.network
        net.train()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            logits,values=net(x)
            # Match the collection distribution exactly; keep exploration even
            # when the categorical actor becomes overconfident.
            probs=(1-EXPLORATION)*logits.softmax(1)+EXPLORATION/len(self.policy.actions)
            logp=probs.log()
            chosen=logp.gather(1,a.unsqueeze(1)).squeeze(1)
            with torch.no_grad():
                advantage=generalized_advantages(rewards,values.detach(),lengths)
                targets=advantage+values.detach()
                normalized=(advantage-advantage.mean())/(advantage.std(unbiased=False)+1e-6)
            actor=-(chosen*normalized).mean()
            critic=nn.functional.smooth_l1_loss(values,targets)
            entropy=-(probs*logp).sum(1).mean()
            positive=rewards>0
            auxiliary=(nn.functional.cross_entropy(logits[positive],a[positive])
                       if self.positive_aux and positive.any().item() else logits.new_zeros(()))
            loss=actor+.5*critic-ENTROPY_WEIGHT*entropy+self.positive_aux*auxiliary
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite actor-critic loss")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
            self.updates+=1
            self.policy.generation+=1
            return dict(actor_loss=actor.detach().item(),critic_loss=critic.detach().item(),
                        entropy=entropy.detach().item(),native_positive_auxiliary_loss=auxiliary.detach().item(),samples=len(frames))
        finally:
            net.eval()
