"""Bounded clipped PPO with native terminal-aware trajectory bootstrapping.

The collection distribution is exactly the actor-v1 mixture. No fabricated
reward, game-state input or learning during frozen evaluation. One rollout
is consumed once; incomplete step-budget prefixes are valid training data.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
import random

import torch
from torch import nn

from .actor_critic import (ActorCriticPolicy, GAMMA, GAE_LAMBDA, EXPLORATION,
                           ENTROPY_WEIGHT, MAX_STEPS, MAX_ROLLOUT_BYTES)
from .actions import ActionCapabilities
from .core import Decision
from .long_horizon import _sequence
from .neural import encode_png

CLIP = .2
EPOCHS = 3


def distribution(logits):
    return (1-EXPLORATION)*logits.softmax(-1)+EXPLORATION/logits.shape[-1]


def advantages(rewards, values, terminal, final_value, *, gamma=GAMMA, lam=GAE_LAMBDA):
    """GAE over a single native trajectory prefix with explicit end semantics."""
    if (rewards.ndim != 1 or not 1 <= rewards.numel() <= MAX_STEPS
            or values.shape != rewards.shape or terminal.shape != rewards.shape
            or terminal.dtype != torch.bool or final_value.ndim != 0
            or any(t.device != rewards.device for t in (values,terminal,final_value))
            or terminal[:-1].any().item()
            or any(not torch.isfinite(t).all().item() for t in (rewards,values,final_value))
            or any(type(v) not in (int,float) or not 0 <= v <= 1 for v in (gamma,lam))):
        raise ValueError("Invalid PPO advantage trajectory")
    with torch.no_grad():
        future = rewards.new_zeros(())
        result = []
        next_value = final_value
        for i in reversed(range(len(rewards))):
            mask = (~terminal[i]).to(rewards.dtype)
            delta = rewards[i] + gamma*mask*next_value - values[i]
            future = delta + gamma*lam*mask*future
            result.append(future)
            next_value = values[i]
        result = torch.stack(tuple(reversed(result)))
        targets = result+values
        if not torch.isfinite(result).all().item() or not torch.isfinite(targets).all().item():
            raise ValueError("Nonfinite PPO advantages")
        return result,targets


def clipped_objective(logp, old_logp, advantage):
    if (logp.shape != old_logp.shape or logp.shape != advantage.shape or logp.ndim != 1
            or logp.numel() == 0
            or any(not torch.isfinite(t).all().item() for t in (logp,old_logp,advantage))):
        raise ValueError("Invalid PPO ratio batch")
    ratio = (logp-old_logp.detach()).exp()
    if not torch.isfinite(ratio).all().item():
        raise ValueError("Nonfinite PPO ratio")
    return -torch.minimum(ratio*advantage.detach(),ratio.clamp(1-CLIP,1+CLIP)*advantage.detach()).mean()


@dataclass(frozen=True)
class DecisionSample:
    digest: str
    index: int
    logp: float
    value: float
    probabilities: tuple


class Collector:
    """One explicit episode; reward and final observation come from recorded evidence."""
    def __init__(self, policy, rng):
        if type(policy) is not ActorCriticPolicy or type(rng) is not random.Random:
            raise ValueError("Invalid PPO collection scope")
        self.policy,self.rng = policy,rng
        self.generation = policy.generation
        self.samples = []
        self.consumed = False

    def decide_action(self,obs,caps,history,goal):
        if (self.consumed or self.generation != self.policy.generation
                or caps != self.policy.capabilities or len(self.samples) >= MAX_STEPS):
            raise ValueError("Invalid PPO collection state")
        if self.samples:
            previous = self.samples[-1]
            if not history or (history[-1].get("before"),history[-1].get("key"),history[-1].get("after")) != (
                    previous.digest,self.policy.actions[previous.index].key,obs.digest):
                raise ValueError("PPO decision history differs")
        with torch.inference_mode():
            logits,value = self.policy.network(encode_png(obs.png).unsqueeze(0).to(self.policy.device))
            if not torch.isfinite(logits).all().item() or not torch.isfinite(value).all().item():
                raise ValueError("Nonfinite PPO collection output")
            probs = distribution(logits).squeeze(0).cpu()
            index = self.rng.choices(range(len(probs)),weights=probs.tolist(),k=1)[0]
            logp = float(probs[index].log().item())
        self.samples.append(DecisionSample(obs.digest,index,logp,float(value.item()),tuple(probs.tolist())))
        return Decision(self.policy.actions[index],"Sampled on-policy PPO action")

    def decide(self,obs,allowed_keys,history,goal):
        return self.decide_action(obs,ActionCapabilities(tuple(allowed_keys)),history,goal)


class PPOTrainer:
    def __init__(self, policy, *, learning_rate=.003):
        if type(policy) is not ActorCriticPolicy or type(learning_rate) not in (int,float) or not 0 < learning_rate <= .01:
            raise ValueError("Invalid PPO trainer")
        self.policy=policy
        self.optimizer=torch.optim.Adam(policy.network.parameters(),lr=learning_rate)
        self.rollouts=0
        self.updates=0
        self.truncated=0
        self.native_terminal=0
        self.last_behavior_kl=None

    def update(self,collector,rows,*,step_budget):
        if (type(collector) is not Collector or collector.policy is not self.policy
                or collector.consumed or collector.generation != self.policy.generation
                or type(step_budget) is not int or not 1 <= step_budget <= MAX_STEPS):
            raise ValueError("Invalid or stale PPO rollout")
        _sequence(rows)
        if (rows[0].step != 0 or len(rows) != len(collector.samples) or len(rows) > step_budget
                or (not rows[-1].terminal and len(rows) != step_budget)):
            raise ValueError("PPO rollout does not match explicit action budget")
        if sum(len(r.before)+len(r.after) for r in rows)>MAX_ROLLOUT_BYTES:
            raise ValueError("PPO rollout byte budget exceeded")
        frames,indices,rewards,ends,old_logp,old_values,old_probs=[],[],[],[],[],[],[]
        for row,sample in zip(rows,collector.samples):
            if (type(sample) is not DecisionSample or type(sample.index) is not int
                    or not 0 <= sample.index < len(self.policy.actions)
                    or sample.digest != sha256(row.before).hexdigest()
                    or self.policy.actions[sample.index].key != row.action
                    or type(sample.logp) is not float or not math.isfinite(sample.logp)
                    or type(sample.value) is not float or not math.isfinite(sample.value)
                    or type(sample.probabilities) is not tuple
                    or len(sample.probabilities) != len(self.policy.actions)
                    or any(type(v) is not float or not 0 < v <= 1 for v in sample.probabilities)
                    or not math.isclose(sum(sample.probabilities),1.,abs_tol=1e-5)):
                raise ValueError("PPO sample differs from recorded native action")
            frames.append(encode_png(row.before))
            indices.append(sample.index)
            rewards.append(row.reward)
            ends.append(row.terminal)
            old_logp.append(sample.logp)
            old_values.append(sample.value)
            old_probs.append(sample.probabilities)
        device=self.policy.device
        x=torch.stack(frames).to(device)
        a=torch.tensor(indices,dtype=torch.long,device=device)
        r=torch.tensor(rewards,dtype=torch.float32,device=device)
        terminal=torch.tensor(ends,dtype=torch.bool,device=device)
        old=torch.tensor(old_logp,dtype=torch.float32,device=device)
        values=torch.tensor(old_values,dtype=torch.float32,device=device)
        behavior=torch.tensor(old_probs,dtype=torch.float32,device=device)
        net=self.policy.network
        with torch.no_grad():
            logits,actual_values=net(x)
            actual_probs=distribution(logits)
            actual_logp=actual_probs.log().gather(1,a.unsqueeze(1)).squeeze(1)
            if (not torch.allclose(actual_probs,behavior,atol=1e-5,rtol=1e-5)
                    or not torch.allclose(actual_logp,old,atol=1e-5,rtol=1e-5)
                    or not torch.allclose(actual_values,values,atol=1e-5,rtol=1e-5)):
                raise ValueError("PPO behavior policy differs from collection")
            if rows[-1].terminal:
                bootstrap=values.new_zeros(())
            else:
                _,final=net(encode_png(rows[-1].after).unsqueeze(0).to(device))
                bootstrap=final.squeeze(0)
            advantage,targets=advantages(r,values,terminal,bootstrap)
            deviation=advantage.std(unbiased=False)
            if deviation.item()>1e-6 and len(rows)>1:
                advantage=(advantage-advantage.mean())/(deviation+1e-6)
        # Invalidate the rollout before the first optimizer step, including
        # on a partial optimizer failure. A new collection is required.
        collector.consumed=True
        self.policy.generation+=1
        net.train()
        try:
            for _ in range(EPOCHS):
                logits,current=net(x)
                probs=distribution(logits)
                logp=probs.log()
                chosen=logp.gather(1,a.unsqueeze(1)).squeeze(1)
                actor=clipped_objective(chosen,old,advantage)
                critic=nn.functional.smooth_l1_loss(current,targets)
                entropy=-(probs*logp).sum(1).mean()
                loss=actor+.5*critic-ENTROPY_WEIGHT*entropy
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                self.optimizer.step()
                self.updates+=1
            with torch.no_grad():
                final_logits,final_values=net(x)
                current_probs=distribution(final_logits)
                kl=(behavior*(behavior.log()-current_probs.log())).sum(1).mean()
                if not torch.isfinite(kl).item() or not torch.isfinite(final_values).all().item():
                    raise ValueError("Nonfinite updated PPO policy")
                self.last_behavior_kl=max(0.,float(kl.item()))
            self.rollouts+=1
            self.native_terminal+=int(rows[-1].terminal)
            self.truncated+=int(not rows[-1].terminal)
            return dict(loss=float(loss.detach().item()),samples=len(rows),
                        bootstrapped=not rows[-1].terminal,optimizer_steps=EPOCHS)
        finally:
            net.eval()

    def diagnostics(self):
        return dict(rollouts=self.rollouts,native_terminal=self.native_terminal,
                    truncated=self.truncated,optimizer_steps=self.updates,
                    epochs=EPOCHS,clip=CLIP,exploration=EXPLORATION,
                    last_behavior_kl=self.last_behavior_kl)
