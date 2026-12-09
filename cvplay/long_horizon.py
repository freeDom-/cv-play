"""Native multi-step credit and deterministic reward-prioritized replay.

Windows retain original transitions rather than inventing native rewards.
A step-budget truncation bootstraps; a native terminal never does.
"""
from dataclasses import dataclass
import math
import random

from .core import MAX_FRAME_BYTES
from .replay import Transition, MAX_EPISODE_STEPS, MAX_TRANSITIONS, SESSION

MAX_HORIZON = 8
MAX_BATCH = 16
GAMMA = .95


def _native(t):
    if (not isinstance(t, Transition) or type(t.step) is not int or t.step < 0
            or t.reward_source != "native" or type(t.reward) not in (int, float)
            or not -1e6 <= t.reward <= 1e6 or type(t.terminal) is not bool
            or type(t.session) is not str or SESSION.fullmatch(t.session) is None
            or type(t.before) is not bytes or type(t.after) is not bytes
            or not 1 <= len(t.before) <= MAX_FRAME_BYTES
            or not 1 <= len(t.after) <= MAX_FRAME_BYTES):
        raise ValueError("Invalid native sequence transition")


def _sequence(rows):
    if not isinstance(rows, (tuple, list)) or not 1 <= len(rows) <= MAX_EPISODE_STEPS:
        raise ValueError("Invalid sequence length")
    for index, row in enumerate(rows):
        _native(row)
        if index:
            previous = rows[index - 1]
            if (previous.terminal or row.session != previous.session
                    or row.step != previous.step + 1 or row.before != previous.after):
                raise ValueError("Noncontiguous native sequence")


@dataclass(frozen=True)
class Window:
    transitions: tuple

    def __post_init__(self):
        if type(self.transitions) is not tuple or not 1 <= len(self.transitions) <= MAX_HORIZON:
            raise ValueError("Invalid replay window")
        _sequence(self.transitions)

    @property
    def first(self):
        return self.transitions[0]

    @property
    def last(self):
        return self.transitions[-1]

    def target_parts(self, gamma=GAMMA):
        if type(gamma) not in (int, float) or not 0 <= gamma <= 1:
            raise ValueError("Invalid discount")
        discounted = sum(gamma ** i * t.reward for i, t in enumerate(self.transitions))
        bootstrap = 0. if self.last.terminal else gamma ** len(self.transitions)
        return discounted, bootstrap


def episode_windows(rows, *, horizon=3):
    """Use only the supplied single episode; shorten at terminal or truncation."""
    if type(horizon) is not int or not 1 <= horizon <= MAX_HORIZON:
        raise ValueError("Invalid replay horizon")
    _sequence(rows)
    if rows[0].step != 0:
        raise ValueError("Replay episode must begin at step zero")
    return tuple(Window(tuple(rows[i:i + horizon])) for i in range(len(rows)))


def prioritized_sample(windows, rng, count, *, alpha=.6, beta=.4):
    """Seeded sampling with replacement and normalized importance weights.

    Priority is observed absolute discounted native reward plus one, not TD error.
    alpha=0 is uniform; beta=1 provides full relative importance correction.
    """
    if (not isinstance(windows, (tuple, list)) or not 1 <= len(windows) <= MAX_TRANSITIONS
            or any(not isinstance(w, Window) for w in windows)
            or type(rng) is not random.Random or type(count) is not int
            or not 1 <= count <= MAX_BATCH
            or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in (alpha, beta))):
        raise ValueError("Invalid prioritized replay settings")
    priorities = [(1 + sum(GAMMA ** i * abs(t.reward)
                           for i, t in enumerate(w.transitions))) ** alpha for w in windows]
    total = sum(priorities)
    probabilities = [p / total for p in priorities]
    minimum = min(probabilities)
    indices = rng.choices(range(len(windows)), weights=priorities, k=count)
    return tuple((windows[i], (minimum / probabilities[i]) ** beta) for i in indices)


def update_windows(trainer, batch):
    """One explicit DQN optimizer step with variable native horizon.

    Existing DQNTrainer architecture, target sync, optimizer and numeric
    checkpoint format are unchanged. Identical windows and RNG are required
    for exact continuation, as for the original one-step trainer.
    """
    import torch
    from torch import nn
    from .dqn import DQNTrainer, TARGET_INTERVAL
    from .neural import encode_png

    if type(trainer) is not DQNTrainer or not isinstance(batch, (tuple, list)) or not 1 <= len(batch) <= MAX_BATCH:
        raise ValueError("Invalid multi-step DQN batch")
    before, after, actions, rewards, bootstrap, weights = [], [], [], [], [], []
    for item in batch:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError("Invalid weighted window")
        window, weight = item
        if (not isinstance(window, Window) or type(weight) not in (float, int)
                or not math.isfinite(weight) or not 0 < weight <= 1
                or any(t.action not in trainer.policy.keys for t in window.transitions)):
            raise ValueError("Invalid multi-step DQN window")
        before.append(encode_png(window.first.before))
        after.append(encode_png(window.last.after))
        actions.append(trainer.policy.keys.index(window.first.action))
        reward, factor = window.target_parts()
        rewards.append(reward)
        bootstrap.append(factor)
        weights.append(weight)
    device = trainer.policy.device
    x, y = torch.stack(before).to(device), torch.stack(after).to(device)
    a = torch.tensor(actions, dtype=torch.long, device=device)
    r, discount, importance = (torch.tensor(v, dtype=torch.float32, device=device)
                               for v in (rewards, bootstrap, weights))
    trainer.policy.network.train()
    try:
        with torch.no_grad():
            future = trainer.target.network(y).max(1).values
            if not torch.isfinite(future).all().item():
                raise ValueError("Nonfinite multi-step bootstrap")
            target = r + discount * future
        trainer.optimizer.zero_grad(set_to_none=True)
        estimate = trainer.policy.network(x).gather(1, a.unsqueeze(1)).squeeze(1)
        loss = (nn.functional.smooth_l1_loss(estimate, target, reduction="none") * importance).mean()
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite multi-step DQN loss")
        loss.backward()
        nn.utils.clip_grad_norm_(trainer.policy.network.parameters(), 1., error_if_nonfinite=True)
        trainer.optimizer.step()
        trainer.updates += 1
        if trainer.updates % TARGET_INTERVAL == 0:
            trainer.target.network.load_state_dict(trainer.policy.network.state_dict())
        return float(loss.detach().item())
    finally:
        trainer.policy.network.eval()
