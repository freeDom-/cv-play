"""Matched foreground-relative visual representation experiment.

Only model inputs change. Foreground regions are pixel-contrast hypotheses,
not identified semantic objects. Native recordings and control authority
remain unchanged.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch

from .actions import capabilities_for
from .dqn import DQNTrainer,BATCH
from .neural import NeuralPolicy,encode_png,validate_seed
from .neural_training import GAMES,state_digest
from .palette_learning import canonical_rgb,_trace
from .reasoning_artifacts import ReasoningArtifacts
from .storage import canonical
from .replay import Transition,MAX_TRANSITIONS,MAX_BYTES
from .transfer_probe import VARIANTS
from .visual_robustness import scope as base_scope,_collect,_evaluate

KIND="foreground-relative-v1"
ARMS=("relative","canonical","plain","initial","initial-relative","initial-canonical","random")
REPRESENTATIONS=("relative","canonical","plain")


def relative_frame(frame):
    """Three maps: border contrast, local edges, foreground-relative distance.

    Integer color distances preserve global RGB permutations exactly.
    Background is estimated by the per-channel median of border pixels;
    the contrast-weighted centroid is an anchor, not a game object.
    """
    if (not isinstance(frame,torch.Tensor) or frame.shape!=(3,24,24)
            or frame.device.type!="cpu" or frame.dtype!=torch.float32
            or not torch.isfinite(frame).all().item()
            or (frame<0).any().item() or (frame>1).any().item()):
        raise ValueError("Invalid relative encoder input")
    q=(frame*255).round().to(torch.int32)
    border=torch.cat((q[:,0,:],q[:,-1,:],q[:,1:-1,0],q[:,1:-1,-1]),dim=1)
    background=border.median(dim=1).values
    foreground=(q-background[:,None,None]).abs().sum(0)
    dx=(q[:,:,1:]-q[:,:,:-1]).abs().sum(0)
    dy=(q[:,1:,:]-q[:,:-1,:]).abs().sum(0)
    edges=torch.zeros_like(foreground)
    edges[:,1:]=torch.maximum(edges[:,1:],dx)
    edges[:,:-1]=torch.maximum(edges[:,:-1],dx)
    edges[1:,:]=torch.maximum(edges[1:,:],dy)
    edges[:-1,:]=torch.maximum(edges[:-1,:],dy)
    coord=torch.arange(24,device="cpu",dtype=torch.int64)
    mass=int(foreground.sum().item())
    if mass:
        weights=foreground.to(torch.int64)
        # Exact integer moments until final division; no channel-order
        # dependent floating point reduction.
        cy=(weights*coord[:,None]).sum().item()/mass
        cx=(weights*coord[None,:]).sum().item()/mass
        xy=coord.to(torch.float32)
        distance=((xy[:,None]-cy).abs()+(xy[None,:]-cx).abs())/46
    else:
        distance=torch.zeros((24,24),dtype=torch.float32,device="cpu")
    return torch.stack((foreground.float()/765,edges.float()/765,distance))


def representation(frame,kind):
    if kind=="relative":
        return relative_frame(frame)
    if kind=="canonical":
        return canonical_rgb(frame)
    if kind=="plain":
        return frame
    raise ValueError("Unknown relative representation")


class RelativePolicy(NeuralPolicy):
    def __init__(self,keys,seed,kind):
        if kind not in REPRESENTATIONS:
            raise ValueError("Unknown relative policy input")
        super().__init__(keys,seed,device="cpu")
        self.kind=kind

    def logits(self,frames):
        if frames.ndim!=4 or not 1<=len(frames)<=32:
            raise ValueError("Invalid relative inference batch")
        return super().logits(torch.stack([representation(f,self.kind) for f in frames]))


class RelativeTrainer(DQNTrainer):
    def _encode_pair(self,t):
        return tuple(representation(encode_png(png),self.policy.kind)
                     for png in (t.before,t.after))


def _digest_tensor(tensor):
    # Canonical numeric encoding avoids a NumPy dependency or native byte order.
    return sha256(canonical(tensor.reshape(-1).tolist()).encode()).hexdigest()


def collisions(rows):
    """Training-only empirical alias diagnostics, not hidden state labels."""
    if (type(rows) not in (list,tuple) or not 1<=len(rows)<=MAX_TRANSITIONS
            or any(not isinstance(t,Transition) or t.reward_source!="native" or t.reward is None
                   or type(t.reward) not in (int,float) or not -1e6<=t.reward<=1e6
                   or type(t.terminal) is not bool for t in rows)
            or sum(len(t.before)+len(t.after) for t in rows)>MAX_BYTES):
        raise ValueError("Invalid native alias diagnostic input")
    cache={}
    rgb_states={a:defaultdict(set) for a in REPRESENTATIONS}
    states={a:defaultdict(set) for a in REPRESENTATIONS}
    outcomes={a:defaultdict(set) for a in REPRESENTATIONS}
    rewards={a:defaultdict(set) for a in REPRESENTATIONS}
    exact=set()
    def features(png):
        raw=sha256(png).hexdigest()
        if raw not in cache:
            frame=encode_png(png)
            cache[raw]={a:_digest_tensor(representation(frame,a)) for a in REPRESENTATIONS}
        return raw,cache[raw]
    for t in rows:
        before,x=features(t.before)
        _,y=features(t.after)
        exact.add(before)
        for a in REPRESENTATIONS:
            states[a][x[a]].add(before)
            rgb_states[a][x[a]].add(x["plain"])
            k=(x[a],t.action)
            rewards[a][k].add((t.reward,t.terminal))
            outcomes[a][k].add((t.reward,t.terminal,y[a]))
    return dict(raw_before_frames=len(exact),representations={
        a:dict(distinct_states=len(states[a]),aliased_states=sum(len(v)>1 for v in states[a].values()),
               additional_rgb_alias_groups=sum(len(v)>1 for v in rgb_states[a].values()),
               distinct_state_actions=len(outcomes[a]),
               conflicting_reward_terminal=sum(len(v)>1 for v in rewards[a].values()),
               conflicting_successor_outcomes=sum(len(v)>1 for v in outcomes[a].values()))
        for a in REPRESENTATIONS})


def scope(game,episodes,steps,updates,seeds):
    if (type(seeds) not in (list,tuple) or not 2<=len(seeds)<=3
            or any(type(s) is not int or not 0<=s<=10**9 for s in seeds)
            or len(set(seeds))!=len(seeds)):
        raise ValueError("Invalid relative repetition seeds")
    reps=[]
    for i,seed in enumerate(seeds):
        validate_seed(seed)
        spec=base_scope(game,episodes,steps,updates,seed)
        spec.update(training_seeds=list(range(180000+i*128,180000+i*128+episodes)),
                    seeds={k:list(range(b+i*128,b+i*128+4)) for k,b in
                           (("development",100180000),("holdout",200180000))},
                    arms=list(ARMS),training_views=["identity"])
        reps.append(spec)
    return dict(schema_version=1,game=game,episodes=episodes,steps=steps,updates=updates,
                seeds=list(seeds),experiments=reps,representation="border-edge-centroid-v1",
                selection="none",holdout_variants=list(VARIANTS))


def _build(spec,root):
    records,groups=[],[]
    for i,rep in enumerate(spec["experiments"]):
        scratch=root/str(i)
        rows,training,size=_collect(rep,scratch/"source")
        keys=capabilities_for(GAMES[rep["game"]][0]).keys
        inputs={"initial":"plain","initial-relative":"relative","initial-canonical":"canonical"}
        policies={a:RelativePolicy(keys,rep["seed"],inputs.get(a,a))
                  for a in ARMS if a!="random"}
        initial=state_digest(policies["initial"])
        if any(state_digest(p)!=initial for p in policies.values()):
            raise ValueError("Relative initial parameters differ")
        trainers={a:RelativeTrainer(policies[a]) for a in REPRESENTATIONS}
        rng=random.Random(rep["seed"])
        for _ in range(rep["updates"]):
            batch=[rows[rng.randrange(len(rows))] for _ in range(BATCH)]
            for t in trainers.values():
                t.update(batch)
        for p in policies.values():
            p.network.requires_grad_(False).eval()
        metrics={a:dict(updates=t.updates,sampled=t.updates*BATCH,
                        policy_sha256=state_digest(t.policy)) for a,t in trainers.items()}
        if any(m["updates"]!=rep["updates"] for m in metrics.values()):
            raise ValueError("Relative matched budgets differ")
        records.append(dict(training=training,replay_transitions=len(rows),replay_bytes=size,
                            initial_sha256=initial,metrics=metrics,collisions=collisions(rows),
                            development=_evaluate(rep,policies,"development","identity",scratch/"development",arms=ARMS)))
        groups.append(policies)
    return dict(scope=spec,repetitions=records,holdout_evaluated=False,promotion=False),groups


def train(root,*,game="stages",episodes=8,steps=16,updates=32,seeds=(7,8)):
    spec=scope(game,episodes,steps,updates,seeds)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-relative-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit relative holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seeds")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid relative scope")
    spec=scope(*(old[k] for k in fields))
    if spec!=old:
        raise ValueError("Relative scope or runtime differs")
    output=[]
    with TemporaryDirectory(prefix="cv-play-relative-eval-") as directory:
        scratch=Path(directory)
        actual,groups=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Relative training/development evidence differs")
        for i,rep in enumerate(spec["experiments"]):
            record=actual["repetitions"][i]
            variants={}
            for v in VARIANTS:
                report=_evaluate(rep,groups[i],"holdout",v,scratch/"holdout"/str(i)/v,arms=ARMS)
                if v!="identity" and _trace(report,"random")!=_trace(variants["identity"],"random"):
                    raise ValueError("Relative variation changed random native trace")
                if v=="palette-cycle" and any(_trace(report,a)!=_trace(variants["identity"],a)
                                              for a in ("relative","canonical","initial-relative","initial-canonical")):
                    raise ValueError("Permutation-invariant policy trace differs")
                frames={r["initial_frame"] for r in report["results"]["random"]}
                report.update(train_overlap=len(frames&{r["initial_frame"] for r in record["training"]}),
                              development_overlap=len(frames&{r["initial_frame"] for r in record["development"]["results"]["random"]}),
                              action_trace_agreement={a:sum(x==y for x,y in zip(_trace(report,a),
                                  _trace(variants["identity"],a))) if v!="identity" else len(report["results"][a])
                                  for a in ARMS})
                variants[v]=report
            output.append(dict(seed=rep["seed"],metrics=record["metrics"],
                               replay_transitions=record["replay_transitions"],replay_bytes=record["replay_bytes"],
                               collisions=record["collisions"],variants=variants))
    return dict(artifact=ident,scope=spec,repetitions=output,holdout_evaluated=True,promotion=False,
                qualification_claim=False,semantic_object_claim=False)


def summary(report):
    return dict(scope=report["scope"],repetitions=[dict(seed=r["seed"],metrics=r["metrics"],
                replay_transitions=r["replay_transitions"],replay_bytes=r["replay_bytes"],
                collisions=r["collisions"],variants={v:{k:x[k] for k in
                    ("summary","train_overlap","development_overlap","action_trace_agreement")}
                    for v,x in r["variants"].items()}) for r in report["repetitions"]],
                holdout_evaluated=report["holdout_evaluated"],promotion=False)
