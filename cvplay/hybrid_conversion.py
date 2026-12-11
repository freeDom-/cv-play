"""Native DQN plus successful-action auxiliary supervision.

This is a fixed objective comparison, not a demonstration of Q calibration.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from torch import nn

from . import causal_context as ctx,success_conversion as sc
from .dqn import BATCH
from .reasoning_artifacts import ReasoningArtifacts
from .storage import canonical

KIND="hybrid-success-conversion-v1"
LEARNERS=sc.LEARNERS+("hybrid",)
ARMS=LEARNERS+("initial","random")
AUXILIARY_WEIGHT=.25


class HybridTrainer(ctx.Trainer):
    def __init__(self,policy):
        super().__init__(policy)
        self._auxiliary=None
        self.auxiliary_samples=0

    def _loss(self,estimate,target):
        base=super()._loss(estimate,target)
        if self._auxiliary is None:
            return base
        x,h,labels=self._auxiliary
        return base+AUXILIARY_WEIGHT*nn.functional.cross_entropy(self.policy.network(x,h),labels)

    def update(self,items,positive_items):
        if type(positive_items) not in (tuple,list) or len(positive_items)>BATCH:
            raise ValueError("Invalid hybrid auxiliary batch")
        # Caller supplies only verified successful corpus examples. With no
        # success the original DQN update executes without any extra loss.
        self._auxiliary=sc.batch_inputs(self.policy,positive_items) if positive_items else None
        try:
            loss=super().update(items)
            self.auxiliary_samples+=len(positive_items)
            return loss
        finally:
            self._auxiliary=None


def scope(game,episodes,steps,updates,seed,repetition=0):
    spec=sc.scope(game,episodes,steps,updates,seed,repetition)
    offset=repetition*128
    spec.update(training_seeds=list(range(270000+offset,270000+offset+episodes)),
        seeds={"development":list(range(100270000+offset,100270004+offset)),
               "holdout":list(range(200270000+offset,200270004+offset))},
        arms=list(ARMS),auxiliary_weight=AUXILIARY_WEIGHT,
        auxiliary_sampling="matched-success-clone-indices",selection="none")
    return spec


def _build(spec,root):
    if spec.get("auxiliary_weight")!=AUXILIARY_WEIGHT or spec.get("auxiliary_sampling")!="matched-success-clone-indices":
        raise ValueError("Hybrid objective scope differs")
    return sc._build(spec,root,hybrid_trainer=HybridTrainer)


def train(root,*,game="stages",episodes=8,steps=24,updates=16,seed=7,repetition=0):
    spec=scope(game,episodes,steps,updates,seed,repetition)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-hybrid-conversion-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def rebuild(root,ident,scratch):
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seed","repetition")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid hybrid conversion artifact scope")
    spec=scope(*(old[k] for k in fields))
    if canonical(old)!=canonical(spec):
        raise ValueError("Hybrid conversion scope differs")
    actual,frozen=_build(spec,scratch)
    if canonical(actual)!=canonical(stored):
        raise ValueError("Hybrid conversion training/development evidence differs")
    return actual,frozen


def _holdout(actual,frozen,scratch):
    stages=sc._holdout(actual,frozen,scratch)
    for stage in stages:
        rows=stage["holdout"]["results"]
        success=lambda r:int(r["terminal"] and r["reward"]>0)
        stage["paired_success_delta"]={a:[success(x)-success(y) for x,y in zip(rows[a],rows["dqn"])]
                                      for a in LEARNERS if a!="dqn"}
    return stages


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit hybrid holdout authorization required")
    with TemporaryDirectory(prefix="cv-play-hybrid-conversion-eval-") as directory:
        scratch=Path(directory)
        actual,frozen=rebuild(root,ident,scratch/"reconstruct")
        stages=_holdout(actual,frozen,scratch)
    return dict(artifact=ident,scope=actual["scope"],corpus=actual["corpus"],
                replay_bytes=actual["replay_bytes"],stages=stages,
                holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    result=sc.summary(report)
    for stage,original in zip(result["stages"],report["stages"]):
        stage["paired_success_delta"]=original["paired_success_delta"]
    return result
