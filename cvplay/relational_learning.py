"""Object-relative visual state and action abstractions for native credit learning.

A source policy may suggest a target training action, but never contributes
target values, native evidence, or frozen evaluation authority.
"""
from collections import Counter
from hashlib import sha256
import math
import random

from .actions import ActionCapabilities
from .core import Decision
from .credit import Trial, action_pool, returns, MAX_STEPS
from .relative import RelativeSkill, regions
from .storage import canonical

MAX_OBJECTS = 12
MAX_VALUES = 4096
MAX_PROGRESS = 2


def scene_descriptor(visible):
    """Bounded color inventory, area bands and relative geometry.

    Global translation does not affect the descriptor. Duplicate colors
    contribute counts but not ambiguous pairwise relations.
    """
    visible = tuple(r for r in visible if r.valid)[:MAX_OBJECTS]
    counts = Counter(r.color for r in visible)
    inventory = sorted((list(color), count) for color, count in counts.items())
    unique = sorted((r for r in visible if counts[r.color] == 1), key=lambda r: r.color)
    areas = [(list(r.color), min(7, r.cells // 12)) for r in unique]
    relations = []
    for i, first in enumerate(unique):
        for second in unique[i + 1:]:
            delta = [b - a for a, b in zip(first.point, second.point)]
            direction = [0 if abs(v) < .08 else 1 if v > 0 else -1 for v in delta]
            distance = min(3, int(math.dist(first.point, second.point) * 4))
            relations.append((list(first.color), list(second.color), direction, distance))
    return dict(inventory=inventory, areas=areas, relations=relations)


def scene_state(obs, visible, progress):
    if type(progress) is not int or not 0 <= progress <= MAX_PROGRESS:
        raise ValueError("Invalid relational progress")
    return sha256(canonical(dict(scene=scene_descriptor(visible), progress=progress)).encode()).hexdigest()


def action_identity(obs, action, visible):
    relative = RelativeSkill.from_action(obs, action, visible=visible)
    if relative is not None:
        return "relative:" + canonical(relative.to_dict())
    return action.key


def learn_values(values, trials):
    estimates = returns(trials) if trials else None
    if estimates is None:
        return False
    for key, value in estimates:
        if key not in values and len(values) >= MAX_VALUES:
            continue
        total, count = values.get(key, (0., 0))
        values[key] = (total + value, count + 1)
    return True


def snapshot(values):
    return [[state, action, total, count] for (state, action), (total, count)
            in sorted(values.items())]


def restore_values(raw):
    if type(raw) is not list or len(raw) > MAX_VALUES:
        raise ValueError("Invalid relational value table")
    values = {}
    for row in raw:
        if type(row) is not list or len(row) != 4:
            raise ValueError("Invalid relational value row")
        state, action, total, count = row
        Trial(state, action, total, "native", False)
        key = (state, action)
        if (key in values or type(total) not in (int, float) or not math.isfinite(total)
                or type(count) is not int or not 1 <= count <= 100000):
            raise ValueError("Invalid relational value identity")
        values[key] = (total, count)
    if snapshot(values) != raw:
        raise ValueError("Noncanonical relational values")
    return values


class RelationalPolicy:
    """Episode-local two-level policy: progress context then visual action.

    Progress is the bounded count of preceding positive native feedback,
    not a discovered semantic objective. Unknown/proxy feedback never
    advances it. The state may alias; frozen native evaluation is mandatory.
    """
    def __init__(self, values, seed, *, training=False, source=None, source_blocked=None):
        self.values = values
        self.training = training
        if source is not None and not training:
            raise ValueError("Source priors are training-only")
        self.source = {} if source is None else source
        self.source_blocked = set() if source_blocked is None else source_blocked
        self.progress = 0
        self.previous_action = None
        self.rng = random.Random(seed)
        self.visits = Counter()
        self.pending = None
        self.steps = 0
        self.trials = []
        self.native_audit = []
        self.source_proposals = 0

    def decide(self, obs, allowed_keys, history, goal):
        return self.decide_action(obs, ActionCapabilities(tuple(allowed_keys)), history, goal)

    def decide_action(self, obs, caps, history, goal):
        if self.training and self.pending is not None:
            raise RuntimeError("Missing relational feedback")
        if self.steps >= MAX_STEPS:
            return Decision(None, "Relational episode budget exhausted")
        # Training history may contain earlier episodes, and the engine
        # supplies at most 20 rows. Track progress incrementally from the
        # preceding action in this policy instance, not a sliding total.
        if self.previous_action is not None:
            if not history:
                raise ValueError("Missing relational action history")
            row = history[-1]
            if (row.get("before"), row.get("key")) != self.previous_action:
                raise ValueError("Relational action history differs")
            if (row.get("reward_source") == "native" and
                    type(row.get("reward")) in (int, float) and row["reward"] > 0):
                self.progress = min(MAX_PROGRESS, self.progress + 1)
        visible = regions(obs)
        state = scene_state(obs, visible, self.progress)
        pool = {}
        for action in action_pool(obs, caps):
            caps.authorize(action)
            identity = action_identity(obs, action, visible)
            pool.setdefault(identity, action)
        if not pool:
            return Decision(None, "No authorized relational proposal")
        keys = tuple(pool)
        if not self.training:
            keys = tuple(a for a in keys if self.values.get((state, a), (0., 0))[0] > 0)
            if not keys:
                return Decision(None, "No positive native value for relational context")
        def estimate(identity):
            total, count = self.values.get((state, identity), (0., 0))
            return total / count if count else 0.
        def score(identity):
            key = (state, identity)
            return estimate(identity) - .25 * self.visits[key]
        hint = None
        if self.training:
            # Positive source value can propose a trial only before target
            # evidence or local visits for this action. It cannot change a
            # target value, suppress a target-negative result or grant input.
            hints = [identity for identity in keys
                     if (state, identity) not in self.values and
                     (state, identity) not in self.source_blocked and
                     not self.visits[state, identity] and
                     self.source.get((state, identity), (0., 0))[0] > 0]
            if hints:
                hint = max(hints, key=lambda a: self.source[state, a][0] / self.source[state, a][1])
        if hint is not None:
            chosen = hint
            self.source_proposals += 1
        elif self.training and self.rng.random() < .35:
            least = min(self.visits[state, a] for a in keys)
            chosen = self.rng.choice([a for a in keys if self.visits[state, a] == least])
        else:
            best = max(map(score, keys))
            chosen = self.rng.choice([a for a in keys if score(a) == best])
        self.visits[state, chosen] += 1
        action = pool[chosen]
        self.steps += 1
        self.previous_action = (obs.digest, action.key)
        if self.training:
            self.pending = (obs.digest, action.key, state, chosen)
        return Decision(action, "Candidate-only source prior" if hint is not None else
                        "Relational visual context and native return")

    def observe_outcome(self, obs, action, outcome, reward_source):
        if not self.training or self.pending is None:
            raise RuntimeError("Unexpected relational feedback")
        digest, key, state, identity = self.pending
        if (digest, key) != (obs.digest, action.key):
            raise ValueError("Relational proposal differs from executed action")
        self.pending = None
        if (reward_source == "native" and outcome.reward is not None and outcome.reward < 0
                and (state, identity) in self.source):
            self.source_blocked.add((state, identity))
        self.native_audit.append((digest, key, outcome.reward, outcome.terminal, reward_source))
        self.trials.append(Trial(state, identity, outcome.reward, reward_source, outcome.terminal))

    observe_action_outcome = observe_outcome
