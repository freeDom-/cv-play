"""Bounded composition of declarative skills; every step is re-observed."""
from dataclasses import dataclass
import json

from .actions import capabilities_for
from .core import Skill
from .relative import RelativeSkill

MAX_PLAN_STEPS = 16


@dataclass(frozen=True)
class PlanStep:
    skill: Skill | RelativeSkill
    expect: str

    def __post_init__(self):
        if not isinstance(self.skill, (Skill, RelativeSkill)) or self.expect not in ("positive_reward", "screen_changed"):
            raise ValueError("Invalid plan step")

    def to_dict(self):
        return dict(skill=self.skill.to_dict(), expect=self.expect)


@dataclass(frozen=True)
class Plan:
    name: str
    steps: tuple[PlanStep, ...]

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 100:
            raise ValueError("Invalid plan name")
        if (type(self.steps) is not tuple or not 1 <= len(self.steps) <= MAX_PLAN_STEPS or
                any(not isinstance(s, PlanStep) for s in self.steps)):
            raise ValueError("Invalid plan steps")

    def to_dict(self):
        return dict(schema_version=1, name=self.name, steps=[s.to_dict() for s in self.steps])

    @classmethod
    def parse(cls, raw):
        if (not isinstance(raw, dict) or set(raw) != {"schema_version", "name", "steps"}
                or type(raw["schema_version"]) is not int or raw["schema_version"] != 1
                or not isinstance(raw["steps"], list) or not 1 <= len(raw["steps"]) <= MAX_PLAN_STEPS):
            raise ValueError("Invalid plan schema")
        steps = []
        for step in raw["steps"]:
            if not isinstance(step, dict) or set(step) != {"skill", "expect"}:
                raise ValueError("Invalid plan step fields")
            steps.append(PlanStep(Skill.parse(step["skill"]), step["expect"]))
        return cls(raw["name"], tuple(steps))

    @classmethod
    def load(cls, path):
        with path.open("rb") as fp:
            raw = fp.read(65537)
        if len(raw) > 65536:
            raise ValueError("Plan exceeds size limit")
        def unique(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError("Duplicate plan JSON field")
                result[key] = value
            return result
        return cls.parse(json.loads(raw.decode("utf-8"), object_pairs_hook=unique))

    def validate_scope(self, caps):
        for step in self.steps:
            caps.authorize(step.skill.action)


class PlanRunner:
    """Ephemeral cursor for one episode, never executes an input directly."""
    def __init__(self, plan, caps):
        self.plan = Plan.parse(plan.to_dict())
        self.plan.validate_scope(caps)
        self.index = 0
        self.reason = None
        self.pending = None

    @property
    def complete(self):
        return self.index == len(self.plan.steps) and self.reason is None

    def propose(self, obs, caps):
        if self.reason or self.complete:
            return None
        if self.pending is not None:
            raise RuntimeError("Plan step is awaiting an outcome")
        skill = self.plan.steps[self.index].skill
        action = (skill.resolve(obs) if isinstance(skill, RelativeSkill)
                  else skill.action if skill.matches(obs) else None)
        if action is None:
            self.reason = "plan precondition not met"
            return None
        caps.authorize(action)
        self.pending = (obs.digest, obs.geometry, action)
        return action

    def advance(self, before, action, after, outcome, reward_source):
        if self.reason or self.complete or self.pending is None:
            raise RuntimeError("Plan is not awaiting an outcome")
        if self.pending != (before.digest, before.geometry, action):
            raise RuntimeError("Plan outcome does not match pending action and observation")
        self.pending = None
        expected = self.plan.steps[self.index].expect
        if outcome.reward is not None and outcome.reward < 0:
            satisfied = False
        elif expected == "positive_reward":
            satisfied = reward_source == "native" and outcome.reward is not None and outcome.reward > 0
        else:
            satisfied = before.digest != after.digest
        if satisfied:
            self.index += 1
        else:
            self.reason = "plan postcondition not met"


def benchmark_plan(profile, environment, factory, goal, plan, *, max_steps=30):
    """Compare a frozen plan against the frozen champion without promotion."""
    from .engine import EVALUATION_SEEDS, run_episode
    if type(max_steps) is not int or not 1 <= max_steps <= 1000:
        raise ValueError("Invalid plan benchmark step limit")
    from .hierarchy import Hierarchy
    plan = Hierarchy.parse(plan.to_dict()) if isinstance(plan, Hierarchy) else Plan.parse(plan.to_dict())
    caps = capabilities_for(factory)
    plan.validate_scope(caps)
    profile.check_environment(environment)
    seeds = profile.evaluation_seeds(EVALUATION_SEEDS)
    profile.bind_environment(environment)
    version, champion = profile.champion()
    pairs = []
    for index, seed in enumerate(seeds):
        arms = {}
        order = ("baseline", "candidate") if index % 2 == 0 else ("candidate", "baseline")
        for arm in order:
            env = factory()
            try:
                env.reset(seed)
            except BaseException:
                env.close()
                raise
            arms[arm] = run_episode(env, profile, None, goal, max_steps=max_steps,
                                    mode="plan-benchmark", expected_capabilities=caps,
                                    skills=champion if arm == "baseline" else None,
                                    version=version if arm == "baseline" else None,
                                    plan=plan if arm == "candidate" else None)
        old, new = arms["baseline"], arms["candidate"]
        if old.initial_frame != new.initial_frame or old.unknown_rewards or new.unknown_rewards:
            raise ValueError("Plan benchmark requires paired initial frames and known native rewards")
        pairs.append(dict(seed=seed, baseline=old.reward or 0, candidate=new.reward or 0,
                          terminal=new.terminal, complete=new.plan_completed,
                          baseline_session=old.session, candidate_session=new.session))
    baseline = sum(p["baseline"] for p in pairs)/len(pairs)
    candidate = sum(p["candidate"] for p in pairs)/len(pairs)
    no_regression = all(p["candidate"] >= p["baseline"] for p in pairs)
    complete = all(p["terminal"] and p["complete"] for p in pairs)
    return dict(baseline=baseline, candidate_score=candidate, pairs=pairs, no_regression=no_regression,
                baseline_version=version, capabilities=caps.describe(), seeds=list(seeds),
                all_complete=complete, meets_reference_gate=candidate > baseline and no_regression and complete)
