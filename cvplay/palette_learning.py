"""Global RGB-channel canonicalization versus paired color augmentation.

Canonicalization reorders entire channels, not pixels, so spatial structure
and relationships within each channel remain intact. It cannot recognize
arbitrary recoloring or semantic object identity. Only neural inputs change.
"""
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch

from .actions import capabilities_for
from .dqn import DQNTrainer,BATCH
from .neural import NeuralPolicy,encode_png
from .neural_training import GAMES,state_digest
from .reasoning_artifacts import ReasoningArtifacts
from .semantic_memory import digest
from .storage import canonical
from .transfer_probe import VARIANTS
from .visual_robustness import scope as base_scope,_collect,_evaluate

KIND="palette-learning-v1"
ARMS=("canonical","augmented","plain","initial","random")
# The heldout cyclic rotation is not one of these training transforms.
VIEWS=((0,1,2),(1,0,2),(2,1,0),(0,2,1))
TRACE_FIELDS=("seed","reward","terminal","steps","unknown_rewards","http_requests","native_action_trace_sha256")


def canonical_rgb(frame):
    if (not isinstance(frame,torch.Tensor) or frame.shape!=(3,24,24)
            or frame.device.type!="cpu" or frame.dtype!=torch.float32
            or not torch.isfinite(frame).all().item()
            or (frame<0).any().item() or (frame>1).any().item()):
        raise ValueError("Invalid palette encoder input")
    # Total ordering by channel brightness and lexicographic spatial values.
    # Identical keys imply identical channels, so ties cannot break invariance.
    order=sorted(range(3),key=lambda c:(float(frame[c].sum(dtype=torch.float64)),tuple(frame[c].reshape(-1).tolist())))
    return frame[order]


class PalettePolicy(NeuralPolicy):
    def logits(self,frames):
        if frames.ndim!=4 or not 1<=len(frames)<=32:
            raise ValueError("Invalid palette inference batch")
        return super().logits(torch.stack([canonical_rgb(f) for f in frames]))


class PaletteTrainer(DQNTrainer):
    def __init__(self,policy,arm,seed):
        if arm not in ARMS[:3]:
            raise ValueError("Invalid palette training arm")
        super().__init__(policy)
        self.arm=arm
        self.rng=random.Random(seed)
        self.views=[0]*len(VIEWS)
        self.canonical_pairs=0

    def _encode_pair(self,t):
        i=self.rng.randrange(len(VIEWS))
        a,b=encode_png(t.before),encode_png(t.after)
        if self.arm=="canonical":
            self.canonical_pairs+=1
            return canonical_rgb(a),canonical_rgb(b)
        if self.arm=="plain":
            i=0
        self.views[i]+=1
        return a[list(VIEWS[i])],b[list(VIEWS[i])]


def scope(game,episodes,steps,updates,seeds):
    if (type(seeds) not in (tuple,list) or not 2<=len(seeds)<=4
            or any(type(s) is not int or not 0<=s<10**9 for s in seeds)
            or len(set(seeds))!=len(seeds)):
        raise ValueError("Invalid palette repetition seeds")
    reps=[]
    for i,seed in enumerate(seeds):
        spec=base_scope(game,episodes,steps,updates,seed)
        spec.update(training_seeds=list(range(160000+i*128,160000+i*128+episodes)),
                    seeds={k:list(range(b+i*128,b+i*128+4)) for k,b in
                           (("development",100160000),("holdout",200160000))},
                    arms=list(ARMS),training_views=[list(v) for v in VIEWS])
        reps.append(spec)
    return dict(schema_version=1,game=game,episodes=episodes,steps=steps,updates=updates,
                seeds=list(seeds),experiments=reps,representation="global-channel-order-v1",
                selection="none",holdout_variants=list(VARIANTS))


def _build_one(spec,root):
    rows,records,size=_collect(spec,root/"source")
    keys=capabilities_for(GAMES[spec["game"]][0]).keys
    policies={a:(PalettePolicy if a=="canonical" else NeuralPolicy)(keys,spec["seed"])
              for a in ARMS if a!="random"}
    if len({state_digest(p) for p in policies.values()})!=1:
        raise ValueError("Palette initial weights differ")
    initial=state_digest(policies["initial"])
    trainers={a:PaletteTrainer(policies[a],a,spec["seed"]+1) for a in ARMS[:3]}
    rng=random.Random(spec["seed"])
    for _ in range(spec["updates"]):
        batch=[rows[rng.randrange(len(rows))] for _ in range(BATCH)]
        for t in trainers.values():
            t.update(batch)
    if len({t.rng.getstate() for t in trainers.values()})!=1:
        raise ValueError("Palette augmentation RNG budgets differ")
    for p in policies.values():
        p.network.requires_grad_(False).eval()
    metrics={a:dict(updates=t.updates,sampled=t.updates*BATCH,views=t.views,
                    canonical_pairs=t.canonical_pairs,
                    policy_sha256=state_digest(t.policy)) for a,t in trainers.items()}
    if any(m["updates"]!=spec["updates"] or sum(m["views"])+m["canonical_pairs"]!=m["sampled"] for m in metrics.values()):
        raise ValueError("Palette optimizer budgets differ")
    return dict(training=records,replay_transitions=len(rows),replay_bytes=size,
                initial_sha256=initial,metrics=metrics,
                development=_evaluate(spec,policies,"development","identity",root/"development",arms=ARMS)),policies


def _build(spec,root):
    records,groups=[],[]
    for i,rep in enumerate(spec["experiments"]):
        record,group=_build_one(rep,root/str(i))
        records.append(record)
        groups.append(group)
    return dict(scope=spec,repetitions=records,holdout_evaluated=False,promotion=False),groups


def train(root,*,game="stages",episodes=8,steps=16,updates=32,seeds=(7,8,9)):
    spec=scope(game,episodes,steps,updates,seeds)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-palette-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def _trace(report,arm):
    return [tuple(row[k] for k in TRACE_FIELDS) for row in report["results"][arm]]


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit palette holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seeds")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid palette scope")
    spec=scope(*(old[k] for k in fields))
    if spec!=old:
        raise ValueError("Palette scope or runtime differs")
    output=[]
    with TemporaryDirectory(prefix="cv-play-palette-eval-") as directory:
        scratch=Path(directory)
        actual,groups=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Palette training/development evidence differs")
        for i,rep in enumerate(spec["experiments"]):
            record=actual["repetitions"][i]
            variants={}
            for v in VARIANTS:
                report=_evaluate(rep,groups[i],"holdout",v,scratch/"holdout"/str(i)/v,arms=ARMS)
                if v!="identity" and _trace(report,"random")!=_trace(variants["identity"],"random"):
                    raise ValueError("Palette variation changed native random trace")
                if v=="palette-cycle" and _trace(report,"canonical")!=_trace(variants["identity"],"canonical"):
                    raise ValueError("Canonical palette action trace differs")
                frames={r["initial_frame"] for r in report["results"]["random"]}
                report.update(train_overlap=len(frames&{r["initial_frame"] for r in record["training"]}),
                              development_overlap=len(frames&{r["initial_frame"] for r in record["development"]["results"]["random"]}),
                              action_trace_agreement={a:sum(x==y for x,y in zip(_trace(report,a),
                                  _trace(variants["identity"],a))) if v!="identity" else len(report["results"][a])
                                  for a in ARMS})
                variants[v]=report
            output.append(dict(seed=rep["seed"],metrics=record["metrics"],
                               replay_transitions=record["replay_transitions"],variants=variants))
    return dict(artifact=ident,scope=spec,repetitions=output,holdout_evaluated=True,promotion=False,
                qualification_claim=False,arbitrary_recoloring_claim=False)


def summary(report):
    return dict(game=report["scope"]["game"],seeds=report["scope"]["seeds"],
                episodes=report["scope"]["episodes"],steps=report["scope"]["steps"],updates=report["scope"]["updates"],
                repetitions=[dict(seed=r["seed"],metrics=r["metrics"],replay_transitions=r["replay_transitions"],
                    variants={v:{k:x[k] for k in ("summary","train_overlap","development_overlap","action_trace_agreement")}
                              for v,x in r["variants"].items()}) for r in report["repetitions"]],
                holdout_evaluated=report["holdout_evaluated"],promotion=False)
