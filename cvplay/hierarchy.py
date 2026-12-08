"""Bounded hierarchical gameplay plans: subgoals and observation-selected alternatives."""
from dataclasses import dataclass
import json

from .core import Skill
from .plans import Plan, PlanRunner, PlanStep, MAX_PLAN_STEPS

MAX_SUBGOALS = 8
MAX_ALTERNATIVES = 4
MAX_TOTAL_STEPS = 64
MAX_EXECUTED_STEPS = 32
MAX_CATALOG = 100
MAX_SPEC_BYTES = 65536


def _name(value):
    if not isinstance(value,str) or not value.strip() or len(value)>100:
        raise ValueError("Invalid hierarchy name")


@dataclass(frozen=True)
class Subgoal:
    name: str
    alternatives: tuple[Plan,...]

    def __post_init__(self):
        _name(self.name)
        if (type(self.alternatives) is not tuple or not 1<=len(self.alternatives)<=MAX_ALTERNATIVES
                or any(not isinstance(p,Plan) for p in self.alternatives)
                or len({p.name for p in self.alternatives})!=len(self.alternatives)):
            raise ValueError("Invalid subgoal alternatives")

    def to_dict(self):
        return dict(name=self.name,alternatives=[p.to_dict() for p in self.alternatives])


@dataclass(frozen=True)
class Hierarchy:
    name: str
    subgoals: tuple[Subgoal,...]

    def __post_init__(self):
        _name(self.name)
        if (type(self.subgoals) is not tuple or not 1<=len(self.subgoals)<=MAX_SUBGOALS
                or any(not isinstance(g,Subgoal) for g in self.subgoals)
                or len({g.name for g in self.subgoals})!=len(self.subgoals)):
            raise ValueError("Invalid hierarchy subgoals")
        if (sum(len(p.steps) for g in self.subgoals for p in g.alternatives)>MAX_TOTAL_STEPS
                or sum(max(len(p.steps) for p in g.alternatives) for g in self.subgoals)>MAX_EXECUTED_STEPS):
            raise ValueError("Hierarchy exceeds action budget")
        if len(json.dumps(self.to_dict(),indent=2).encode("utf-8"))+1>MAX_SPEC_BYTES:
            raise ValueError("Expanded hierarchy exceeds file size limit")

    def to_dict(self):
        return dict(schema_version=1,name=self.name,subgoals=[g.to_dict() for g in self.subgoals])

    @classmethod
    def _structure(cls,raw):
        if (not isinstance(raw,dict) or set(raw)!={"schema_version","name","subgoals"}
                or type(raw["schema_version"]) is not int or raw["schema_version"]!=1
                or not isinstance(raw["subgoals"],list) or not 1<=len(raw["subgoals"])<=MAX_SUBGOALS):
            raise ValueError("Invalid hierarchy schema")
        _name(raw["name"])
        for g in raw["subgoals"]:
            if (not isinstance(g,dict) or set(g)!={"name","alternatives"}
                    or not isinstance(g["alternatives"],list) or not 1<=len(g["alternatives"])<=MAX_ALTERNATIVES):
                raise ValueError("Invalid hierarchy subgoal")
            _name(g["name"])

    @classmethod
    def parse(cls,raw):
        cls._structure(raw)
        return cls(raw["name"],tuple(Subgoal(g["name"],tuple(Plan.parse(p) for p in g["alternatives"]))
                                     for g in raw["subgoals"]))

    @classmethod
    def load(cls,path):
        with path.open("rb") as fp:
            data=fp.read(MAX_SPEC_BYTES+1)
        if len(data)>MAX_SPEC_BYTES:
            raise ValueError("Hierarchy exceeds file size limit")
        def unique(pairs):
            obj={}
            for key,value in pairs:
                if key in obj:
                    raise ValueError("Duplicate hierarchy JSON field")
                obj[key]=value
            return obj
        return cls.parse(json.loads(data.decode("utf-8"),object_pairs_hook=unique))

    def validate_scope(self,caps):
        for goal in self.subgoals:
            for alternative in goal.alternatives:
                alternative.validate_scope(caps)

    @classmethod
    def from_catalog(cls,raw,catalog,caps):
        """Resolve zero-based references, never accept model-authored action definitions."""
        cls._structure(raw)
        catalog=freeze_catalog(catalog,caps)
        goals=[]
        for g in raw["subgoals"]:
            alternatives=[]
            for p in g["alternatives"]:
                if (not isinstance(p,dict) or set(p)!={"name","steps"}
                        or not isinstance(p["steps"],list) or not 1<=len(p["steps"])<=MAX_PLAN_STEPS):
                    raise ValueError("Invalid catalog plan")
                steps=[]
                for s in p["steps"]:
                    if (not isinstance(s,dict) or set(s)!={"skill_index","expect"}
                            or type(s["skill_index"]) is not int or not 0<=s["skill_index"]<len(catalog)):
                        raise ValueError("Invalid catalog skill reference")
                    steps.append(PlanStep(catalog[s["skill_index"]],s["expect"]))
                alternatives.append(Plan(p["name"],tuple(steps)))
            goals.append(Subgoal(g["name"],tuple(alternatives)))
        result=cls(raw["name"],tuple(goals))
        result.validate_scope(caps)
        return result


def freeze_catalog(skills,caps):
    if not isinstance(skills,(list,tuple)) or not 1<=len(skills)<=MAX_CATALOG:
        raise ValueError("Expected 1–100 catalog skills")
    frozen=tuple(Skill.parse(s.to_dict()) for s in skills)
    for skill in frozen:
        caps.authorize(skill.action)
    return frozen


class HierarchyRunner:
    """Choose one unambiguous alternative at each subgoal boundary.

    Once an alternative starts, failure stops execution. No blind fallback
    after input, recursion, loops, or direct game access.
    """
    def __init__(self,plan,caps):
        self.plan=Hierarchy.parse(plan.to_dict())
        self.plan.validate_scope(caps)
        self.capabilities=caps
        self.index=0
        self.subgoal_index=0
        self.active=None
        self.reason=None

    @property
    def complete(self):
        return self.subgoal_index==len(self.plan.subgoals) and self.reason is None

    def propose(self,obs,caps):
        if caps!=self.capabilities:
            raise ValueError("Hierarchy capability scope changed")
        if self.reason or self.complete:
            return None
        if self.active is not None:
            action=self.active.propose(obs,caps)
            if action is None:
                self.reason=self.active.reason
            return action
        matches=[]
        for alternative in self.plan.subgoals[self.subgoal_index].alternatives:
            candidate=PlanRunner(alternative,caps)
            action=candidate.propose(obs,caps)
            if action is not None:
                matches.append((candidate,action))
        if len(matches)!=1:
            self.reason="ambiguous subgoal alternatives" if matches else "no applicable subgoal alternative"
            return None
        self.active,action=matches[0]
        return action

    def advance(self,before,action,after,outcome,reward_source):
        if self.reason or self.complete or self.active is None:
            raise RuntimeError("Hierarchy is not awaiting an outcome")
        old=self.active.index
        self.active.advance(before,action,after,outcome,reward_source)
        self.index+=self.active.index-old
        if self.active.reason:
            self.reason=self.active.reason
        elif self.active.complete:
            self.subgoal_index+=1
            self.active=None

    def context(self):
        if self.active is None or self.complete:
            return {}
        return dict(subgoal=self.plan.subgoals[self.subgoal_index].name,alternative=self.active.plan.name)
