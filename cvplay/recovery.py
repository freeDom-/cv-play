"""Bounded recovery among catalog-constrained alternative plans.

An unsuccessful action is never silently counted as a completed subgoal.
Recovery requires a fresh, uniquely applicable, untried alternative.
"""
from .hierarchy import Hierarchy, HierarchyRunner, MAX_EXECUTED_STEPS
from .plans import PlanRunner

MAX_RECOVERIES = 8


class RecoveryRunner(HierarchyRunner):
    def __init__(self, plan, caps, *, max_recoveries=3):
        super().__init__(plan, caps)
        if type(max_recoveries) is not int or not 0 <= max_recoveries <= MAX_RECOVERIES:
            raise ValueError("Invalid recovery budget")
        self.max_recoveries = max_recoveries
        self.recoveries = 0
        self.executed = 0
        self.attempted = set()
        self.seen = set()
        self.events = []

    def _abandon(self, reason):
        if self.recoveries >= self.max_recoveries:
            self.reason = "recovery budget exhausted: " + reason
            return False
        self.recoveries += 1
        self.events.append(dict(subgoal=self.subgoal_index, alternative=self.active.plan.name,
                                reason=reason, executed=self.executed))
        self.active = None
        return True

    def propose(self, obs, caps):
        if caps != self.capabilities:
            raise ValueError("Recovery capability scope changed")
        if self.reason or self.complete:
            return None
        if self.executed >= MAX_EXECUTED_STEPS:
            self.reason = "recovery action budget exhausted"
            return None
        if self.active is not None:
            action = self.active.propose(obs, caps)
            if action is not None:
                return self._guard(obs, action)
            if not self._abandon(self.active.reason or "precondition failed"):
                return None
        matches = []
        for alternative in self.plan.subgoals[self.subgoal_index].alternatives:
            if alternative.name in self.attempted:
                continue
            runner = PlanRunner(alternative, caps)
            action = runner.propose(obs, caps)
            if action is not None:
                matches.append((runner,action))
        if len(matches) != 1:
            self.reason = "ambiguous recovery alternatives" if matches else "no untried applicable alternative"
            return None
        self.active, action = matches[0]
        self.attempted.add(self.active.plan.name)
        return self._guard(obs, action)

    def _guard(self, obs, action):
        key = (self.subgoal_index, obs.digest, obs.geometry, action.key)
        if key in self.seen:
            self.reason = "recovery loop detected"
            return None
        self.seen.add(key)
        return action

    def advance(self, before, action, after, outcome, reward_source):
        if self.reason or self.complete or self.active is None:
            raise RuntimeError("Recovery is not awaiting an outcome")
        old = self.active.index
        self.active.advance(before, action, after, outcome, reward_source)
        self.executed += 1
        self.index += self.active.index-old
        if self.active.reason:
            if outcome.terminal:
                self.reason = self.active.reason
            elif reward_source != "native" or outcome.reward is None:
                self.reason = "unknown or proxy outcome; recovery refused"
            elif outcome.reward < 0:
                self.reason = "negative native outcome; recovery refused"
            else:
                self._abandon(self.active.reason)
        elif self.active.complete:
            self.subgoal_index += 1
            self.active = None
            self.attempted.clear()
        if self.executed >= MAX_EXECUTED_STEPS and not self.complete:
            self.reason = self.reason or "recovery action budget exhausted"

    def context(self):
        return dict(super().context(), recoveries=self.recoveries,
                    executed_actions=self.executed)

    def progress(self):
        return dict(recoveries=self.recoveries, executed_actions=self.executed,
                    recovery_events=list(self.events))


def run_recovery(profile, environment, factory, goal, plan, *, seed=0, max_steps=32, max_recoveries=3):
    from .actions import capabilities_for
    from .engine import run_episode
    if type(seed) is not int or not 0 <= seed <= 10**9:
        raise ValueError("Invalid recovery seed")
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_EXECUTED_STEPS:
        raise ValueError("Invalid recovery action budget")
    caps = capabilities_for(factory)
    plan = Hierarchy.parse(plan.to_dict())
    plan.validate_scope(caps)
    profile.check_environment(environment)
    profile.bind_environment(environment)
    env = factory()
    try:
        env.reset(seed)
    except BaseException:
        env.close()
        raise
    return run_episode(env, profile, None, goal, plan=plan, recovery_budget=max_recoveries,
                       max_steps=max_steps, mode="recovery-play", expected_capabilities=caps)
