"""Bounded three-frame visual DQN and equal-architecture single-frame control.

Episode histories are local and chronological. No simulator state or future
frames enter action selection. Existing single-frame checkpoint formats
are unchanged; the comparison stores reproducible numeric policy digests.
"""
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
import random

import torch
from torch import nn

from .actions import ActionCapabilities
from .core import Action, Decision, MAX_FRAME_BYTES
from .dqn import BATCH, TARGET_INTERVAL, bellman_targets
from .long_horizon import _native, _sequence
from .replay import Transition
from .neural import encode_png, validate_keys, validate_seed, resolve_device, export_parameters, restore_parameters

STACK = 3
ALGORITHMS = ("temporal-dqn-v1", "temporal-control-v1")


def _frame_bytes(png):
    if type(png) is not bytes or not 1 <= len(png) <= MAX_FRAME_BYTES:
        raise ValueError("Invalid temporal frame bytes")
    return png


def initial_stack(png):
    return (_frame_bytes(png),) * STACK


def shift_stack(stack, png):
    if type(stack) is not tuple or len(stack) != STACK:
        raise ValueError("Invalid temporal stack")
    for frame in stack:
        _frame_bytes(frame)
    return (*stack[1:], _frame_bytes(png))


def encode_stack(stack, temporal):
    if type(temporal) is not bool or type(stack) is not tuple or len(stack) != STACK:
        raise ValueError("Invalid temporal representation")
    for frame in stack:
        _frame_bytes(frame)
    if not temporal:
        # Same network, parameter count and initialization as temporal arm.
        frame = encode_png(stack[-1])
        return torch.cat((frame,) * STACK)
    cache = {}
    for png in stack:
        if png not in cache:
            cache[png] = encode_png(png)
    return torch.cat(tuple(cache[png] for png in stack))


@dataclass(frozen=True)
class TemporalTransition:
    before: tuple
    native: Transition

    def __post_init__(self):
        _native(self.native)
        if (type(self.before) is not tuple or len(self.before) != STACK
                or self.before[-1] != self.native.before):
            raise ValueError("Temporal stack does not match native observation")
        for png in self.before:
            _frame_bytes(png)

    @property
    def after(self):
        return shift_stack(self.before, self.native.after)


def episode_transitions(rows):
    """Build causal stacks from a single verified, complete recorded prefix."""
    _sequence(rows)
    if rows[0].step != 0:
        raise ValueError("Temporal replay must start at episode step zero")
    stack = initial_stack(rows[0].before)
    result = []
    for row in rows:
        item = TemporalTransition(stack, row)
        result.append(item)
        stack = item.after
    return tuple(result)


class TemporalNetwork(nn.Module):
    def __init__(self, actions):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3*STACK,8,3,stride=2,padding=1,device="cpu",dtype=torch.float32),nn.ReLU(),
            nn.Conv2d(8,16,3,stride=2,padding=1,device="cpu",dtype=torch.float32),nn.ReLU(),
            nn.Flatten(),nn.Linear(16*6*6,32,device="cpu",dtype=torch.float32),nn.ReLU(),
            nn.Linear(32,actions,device="cpu",dtype=torch.float32))

    def forward(self, frames):
        return self.layers(frames)


class TemporalPolicy:
    def __init__(self, keys, seed, *, temporal=True, device="cpu"):
        if type(temporal) is not bool:
            raise ValueError("Invalid temporal policy representation")
        self.temporal = temporal
        self.keys = validate_keys(keys)
        self.seed = validate_seed(seed)
        self.device = resolve_device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.network = TemporalNetwork(len(self.keys))
        self.network.to(self.device).eval()

    def export_state(self):
        return export_parameters(self.network)

    def restore_state(self, state):
        restore_parameters(self.network,state,self.device)

    def episode(self, *, rng=None, epsilon=0.):
        return EpisodePolicy(self,rng=rng,epsilon=epsilon)


class EpisodePolicy:
    """Fresh decision context per rollout, including epsilon-random actions."""
    def __init__(self, policy, *, rng=None, epsilon=0.):
        if (type(epsilon) not in (int,float) or not 0 <= epsilon <= 1
                or (rng is not None and type(rng) is not random.Random)
                or (epsilon and rng is None)):
            raise ValueError("Invalid temporal exploration")
        self.policy,self.rng,self.epsilon = policy,rng,epsilon
        self.stack = None
        self.actions = 0
        self.previous = None
        self.audit = []

    def decide(self, obs, allowed_keys, history, goal):
        if tuple(allowed_keys) != self.policy.keys:
            raise ValueError("Temporal DQN action scope differs")
        if self.actions >= 1000:
            raise ValueError("Temporal episode action budget exceeded")
        if self.previous is not None:
            if not history:
                raise ValueError("Missing temporal decision history")
            last = history[-1]
            if ((last.get("before"),last.get("key")) != self.previous
                    or last.get("after") != obs.digest):
                raise ValueError("Temporal decision history differs")
        self.stack = initial_stack(obs.png) if self.stack is None else shift_stack(self.stack,obs.png)
        if self.epsilon and self.rng.random() < self.epsilon:
            key = self.rng.choice(self.policy.keys)
            reason = "Seeded temporal DQN exploration"
        else:
            with torch.inference_mode():
                scores = self.policy.network(encode_stack(self.stack,self.policy.temporal).unsqueeze(0).to(self.policy.device))
                if not torch.isfinite(scores).all().item():
                    raise ValueError("Nonfinite temporal neural output")
                key = self.policy.keys[scores.argmax(1).item()]
            reason = "Frozen causal visual stack"
        self.actions += 1
        self.previous = (obs.digest,key)
        self.audit.append((tuple(sha256(png).hexdigest() for png in self.stack),key))
        return Decision(Action(key),reason)

    def decide_action(self,obs,caps,history,goal):
        if caps != ActionCapabilities(self.policy.keys):
            raise ValueError("Temporal DQN requires key-only capabilities")
        return self.decide(obs,caps.keys,history,goal)


class TemporalTrainer:
    def __init__(self, policy, *, learning_rate=.003):
        if type(policy) is not TemporalPolicy or type(learning_rate) not in (float,int) or not 0 < learning_rate <= .01:
            raise ValueError("Invalid temporal DQN trainer")
        self.policy = policy
        self.target = TemporalPolicy(policy.keys,policy.seed,temporal=policy.temporal,device=str(policy.device))
        self.target.network.load_state_dict(policy.network.state_dict())
        self.target.network.requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(policy.network.parameters(),lr=learning_rate)
        self.updates = 0

    def update(self, items):
        if type(items) not in (tuple,list) or not 1 <= len(items) <= BATCH:
            raise ValueError("Invalid temporal replay batch")
        before,after,actions,rewards,terminal = [],[],[],[],[]
        for item in items:
            if type(item) is not TemporalTransition or item.native.action not in self.policy.keys:
                raise ValueError("Invalid native temporal replay item")
            before.append(encode_stack(item.before,self.policy.temporal))
            after.append(encode_stack(item.after,self.policy.temporal))
            actions.append(self.policy.keys.index(item.native.action))
            rewards.append(item.native.reward)
            terminal.append(item.native.terminal)
        device = self.policy.device
        x,y = torch.stack(before).to(device),torch.stack(after).to(device)
        a = torch.tensor(actions,dtype=torch.long,device=device)
        r = torch.tensor(rewards,dtype=torch.float32,device=device)
        done = torch.tensor(terminal,dtype=torch.bool,device=device)
        self.policy.network.train()
        try:
            with torch.no_grad():
                target = bellman_targets(r,done,self.target.network(y).max(1).values)
            self.optimizer.zero_grad(set_to_none=True)
            estimate = self.policy.network(x).gather(1,a.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(estimate,target)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite temporal DQN loss")
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.network.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
            if self.updates % TARGET_INTERVAL == 0:
                self.target.network.load_state_dict(self.policy.network.state_dict())
            return float(loss.detach().item())
        finally:
            self.policy.network.eval()
