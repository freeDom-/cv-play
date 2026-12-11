"""Matched offline learning objectives from verified native trajectories.

The successful subset describes observed behavior, not optimal actions.
All learners share one collected corpus and one causal representation.
"""
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch import nn

from . import causal_context as ctx
from .actions import capabilities_for
from .dqn import BATCH
from .neural_training import GAMES,state_digest
from .reasoning_artifacts import ReasoningArtifacts
from .semantic_memory import digest
from .storage import canonical
from .success_corpus import Corpus
from .success_replay import _episodes
from .visual_robustness import scope as base_scope,_collect

KIND="success-conversion-v1"
LEARNERS=("dqn","clone-all","clone-success")
ARMS=LEARNERS+("initial","random")


def scope(game,episodes,steps,updates,seed,repetition=0):
    if type(repetition) is not int or not 0<=repetition<=3:
        raise ValueError("Invalid conversion repetition")
    spec=base_scope(game,episodes,steps,updates,seed)
    offset=repetition*128
    spec.update(training_seeds=list(range(250000+offset,250000+offset+episodes)),
        seeds={"development":list(range(100250000+offset,100250004+offset)),
               "holdout":list(range(200250000+offset,200250004+offset))},
        repetition=repetition,arms=list(ARMS),training_views=["identity"],
        holdout_variants=["identity"],representation="actions",
        checkpoints=sorted({1,max(1,updates//2),updates}),
        collection="shared-seeded-random",selection="none")
    return spec


def batch_inputs(policy,items):
    if not isinstance(policy,ctx.Policy) or type(items) not in (list,tuple) or not 1<=len(items)<=BATCH:
        raise ValueError("Invalid conversion batch")
    frames,history,labels=[],[],[]
    for item in items:
        if type(item) is not ctx.Item or item.native.action not in policy.keys:
            raise ValueError("Invalid conversion label scope")
        x,h=ctx.inputs(item.context,policy.keys,policy.representation)
        frames.append(x)
        history.append(h)
        labels.append(policy.keys.index(item.native.action))
    return torch.stack(frames),torch.stack(history),torch.tensor(labels,dtype=torch.long,device="cpu")


class CloneTrainer:
    def __init__(self,policy):
        if type(policy) is not ctx.Policy:
            raise ValueError("Invalid clone policy")
        self.policy=policy
        self.optimizer=torch.optim.Adam(policy.network.parameters(),lr=.003)
        self.updates=0

    def update(self,items):
        x,h,y=batch_inputs(self.policy,items)
        self.policy.network.train()
        try:
            self.optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(self.policy.network(x,h),y)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite clone loss")
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.network.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
            self.updates+=1
            return float(loss.detach().item())
        finally:
            self.policy.network.eval()


def datasets(corpus):
    if type(corpus) is not Corpus:
        raise ValueError("Invalid conversion corpus")
    all_items,positive=[],[]
    for trajectory in corpus.trajectories:
        items=ctx.episode_items(trajectory.rows)
        start=len(all_items)
        all_items.extend(items)
        if trajectory.positive:
            positive.extend(range(start,len(all_items)))
    return tuple(all_items),tuple(positive)


def _accuracy(policy,items):
    if not items:
        return None
    correct=0
    with torch.inference_mode():
        for i in range(0,len(items),BATCH):
            x,h,y=batch_inputs(policy,items[i:i+BATCH])
            scores=policy.network(x,h)
            if not torch.isfinite(scores).all().item():
                raise ValueError("Nonfinite conversion label scores")
            correct+=int((scores.argmax(1)==y).sum().item())
    return correct/len(items)


def _build(spec,root,*,hybrid_trainer=None):
    learners=LEARNERS+(("hybrid",) if hybrid_trainer is not None else ())
    arms=learners+("initial","random")
    if spec["arms"]!=list(arms):
        raise ValueError("Conversion learner scope differs")
    rows,records,size=_collect(spec,root/"source")
    caps=capabilities_for(GAMES[spec["game"]][0])
    if caps.describe()!=spec["capabilities"]:
        raise ValueError("Conversion native capabilities differ")
    corpus=Corpus(_episodes(rows),caps)
    items,positive=datasets(corpus)
    positives=tuple(items[i] for i in positive)
    positive_set=set(positive)
    policies={a:ctx.Policy(caps.keys,spec["seed"],spec["representation"])
              for a in arms if a!="random"}
    initial=state_digest(policies["initial"])
    if any(state_digest(p)!=initial for p in policies.values()):
        raise ValueError("Conversion initial weights differ")
    trainers={"dqn":ctx.Trainer(policies["dqn"]),
              "clone-all":CloneTrainer(policies["clone-all"]),
              "clone-success":CloneTrainer(policies["clone-success"])}
    if hybrid_trainer is not None:
        trainers["hybrid"]=hybrid_trainer(policies["hybrid"])
    sampled={a:[] for a in learners}
    auxiliary=[]
    rng=random.Random(spec["seed"])
    stages,frozen=[],[]
    controls=None
    for step in range(1,spec["updates"]+1):
        draws=[rng.random() for _ in range(BATCH)]
        all_ids=[int(x*len(items)) for x in draws]
        success_ids=[positive[int(x*len(positive))] for x in draws] if positive else []
        for a,t in trainers.items():
            indices=success_ids if a=="clone-success" else all_ids
            # Empty positive evidence is explicit; never relabel failed data.
            if indices:
                batch=[items[i] for i in indices]
                if a=="hybrid":
                    t.update(batch,[items[i] for i in success_ids])
                    auxiliary.extend(success_ids)
                else:
                    t.update(batch)
                sampled[a].extend(indices)
        if step not in spec["checkpoints"]:
            continue
        snapshots={}
        for a,p in policies.items():
            copy=ctx.Policy(caps.keys,spec["seed"],p.representation)
            copy.restore_state(p.export_state())
            copy.network.requires_grad_(False).eval()
            snapshots[a]=copy
        metrics={}
        for a,t in trainers.items():
            expected=0 if a=="clone-success" and not positive else step
            if t.updates!=expected or len(sampled[a])!=expected*BATCH:
                raise ValueError("Conversion optimizer budget differs")
            metrics[a]=dict(updates=t.updates,sampled=len(sampled[a]),
                sampled_positive=sum(i in positive_set for i in sampled[a]),
                sampling_sha256=digest(sampled[a]),policy_sha256=state_digest(t.policy),
                success_label_accuracy=_accuracy(snapshots[a],positives),
                all_label_accuracy=_accuracy(snapshots[a],items),
                parameters=sum(p.numel() for p in t.policy.network.parameters()),
                skipped_no_success=expected==0)
        if (sampled["dqn"]!=sampled["clone-all"]
                or len({m["parameters"] for m in metrics.values()})!=1):
            raise ValueError("Matched conversion samples or parameters differ")
        if hybrid_trainer is not None:
            hybrid=metrics["hybrid"]
            hybrid.update(aux_sampled=len(auxiliary),aux_sampling_sha256=digest(auxiliary),
                          aux_weight=spec["auxiliary_weight"])
            if (trainers["hybrid"].auxiliary_samples!=len(auxiliary)
                    or sampled["hybrid"]!=sampled["dqn"] or auxiliary!=sampled["clone-success"]
                    or len(auxiliary)!=(step*BATCH if positive else 0)):
                raise ValueError("Hybrid matched sample budget differs")
            if not positive and hybrid["policy_sha256"]!=metrics["dqn"]["policy_sha256"]:
                raise ValueError("Empty-success hybrid differs from DQN")
        if not positive and state_digest(policies["clone-success"])!=initial:
            raise ValueError("Empty-success policy changed")
        development=ctx._evaluate(spec,snapshots,"development",root/f"dev-{step}",arms=arms)
        if not positive and development["results"]["clone-success"]!=development["results"]["initial"]:
            raise ValueError("Empty-success development control differs")
        if hybrid_trainer is not None and not positive and development["results"]["hybrid"]!=development["results"]["dqn"]:
            raise ValueError("Empty-success hybrid development differs")
        current={a:development["results"][a] for a in ("initial","random")}
        if controls is not None and current!=controls:
            raise ValueError("Conversion frozen controls differ")
        controls=current
        stages.append(dict(updates=step,metrics=metrics,development=development))
        frozen.append(snapshots)
    return dict(scope=spec,training=records,corpus=corpus.summary(),replay_bytes=size,
                initial_sha256=initial,stages=stages,holdout_evaluated=False,
                promotion=False),frozen


def train(root,*,game="stages",episodes=8,steps=24,updates=16,seed=7,repetition=0):
    spec=scope(game,episodes,steps,updates,seed,repetition)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-success-conversion-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def rebuild(root,ident,scratch):
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seed","repetition")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid conversion artifact scope")
    spec=scope(*(old[k] for k in fields))
    if canonical(old)!=canonical(spec):
        raise ValueError("Conversion scope differs")
    actual,frozen=_build(spec,scratch)
    if canonical(actual)!=canonical(stored):
        raise ValueError("Conversion training/development evidence differs")
    return actual,frozen


def _holdout(actual,frozen,scratch):
    spec=actual["scope"]
    arms=tuple(spec["arms"])
    learners=tuple(a for a in arms if a not in ("initial","random"))
    if len(actual["stages"])!=len(frozen) or [s["updates"] for s in actual["stages"]]!=spec["checkpoints"]:
        raise ValueError("Conversion checkpoint scope differs")
    frames={r["initial_frame"] for r in actual["training"]}
    stages=[]
    controls=None
    for stage,policies in zip(actual["stages"],frozen):
        holdout=ctx._evaluate(spec,policies,"holdout",scratch/f"holdout-{stage['updates']}",arms=arms)
        if not actual["corpus"]["positive_labels"] and holdout["results"]["clone-success"]!=holdout["results"]["initial"]:
            raise ValueError("Empty-success holdout control differs")
        if "hybrid" in learners and not actual["corpus"]["positive_labels"] and holdout["results"]["hybrid"]!=holdout["results"]["dqn"]:
            raise ValueError("Empty-success hybrid holdout differs")
        if any([r["seed"] for r in rows]!=spec["seeds"]["holdout"] for rows in holdout["results"].values()):
            raise ValueError("Conversion holdout seeds differ")
        current={a:holdout["results"][a] for a in ("initial","random")}
        if controls is not None and current!=controls:
            raise ValueError("Conversion frozen holdout controls differ")
        controls=current
        paired={a:[x["reward"]-y["reward"] for x,y in
                   zip(holdout["results"][a],holdout["results"]["dqn"])]
                for a in learners if a!="dqn"}
        held={r["initial_frame"] for r in holdout["results"]["random"]}
        dev={r["initial_frame"] for r in stage["development"]["results"]["random"]}
        stages.append(dict(stage,holdout=holdout,paired_reward_delta=paired,
                           train_overlap=len(held&frames),development_overlap=len(held&dev)))
    return stages


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit conversion holdout authorization required")
    with TemporaryDirectory(prefix="cv-play-conversion-eval-") as directory:
        scratch=Path(directory)
        actual,frozen=rebuild(root,ident,scratch/"reconstruct")
        stages=_holdout(actual,frozen,scratch)
    return dict(artifact=ident,scope=actual["scope"],corpus=actual["corpus"],
                replay_bytes=actual["replay_bytes"],stages=stages,
                holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    return dict(scope=report["scope"],corpus=report["corpus"],replay_bytes=report["replay_bytes"],
                stages=[dict(updates=s["updates"],metrics=s["metrics"],
                             holdout=s["holdout"]["summary"],paired_reward_delta=s["paired_reward_delta"],
                             train_overlap=s["train_overlap"],development_overlap=s["development_overlap"])
                        for s in report["stages"]],holdout_evaluated=True,promotion=False)
