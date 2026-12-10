"""Reward-blind visual pretraining and matched downstream DQN curves.

Pretraining consumes pixels and recorded action labels only. The downstream
comparison uses separate native trajectories and the same minibatches.
"""
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from .actions import capabilities_for
from .algorithms import create_algorithm
from .dqn import DQNTrainer, BATCH
from .neural import ENCODER, encode_png, export_parameters, restore_parameters, validate_seed
from .neural_training import GAMES, state_digest
from .reasoning_artifacts import ReasoningArtifacts
from .replay import MAX_BYTES, MAX_TRANSITIONS
from .core import MAX_FRAME_BYTES
from .semantic_memory import digest
from .storage import canonical
from .visual_robustness import scope as base_scope, _collect, _evaluate, view

KIND="self-supervised-encoder-v1"
ARMS=("pretrained","scratch","initial","random")
SEEDS={"development":list(range(100120000,100120004)),
       "holdout":list(range(200120000,200120004))}
# No palette permutation here: color may be part of the actual mechanics.
VIEWS=("identity","dim","bright","shift")


def scope(game, pretrain_episodes, episodes, steps, pretrain_updates, updates, seed):
    spec=base_scope(game,episodes,steps,updates,seed)
    if (type(pretrain_episodes) is not int or not 2<=pretrain_episodes<=16
            or type(pretrain_updates) is not int or not 1<=pretrain_updates<=64
            or (pretrain_episodes+episodes)*steps>MAX_TRANSITIONS):
        raise ValueError("Invalid self-supervised experiment budget")
    spec.update(pretrain_episodes=pretrain_episodes,pretrain_updates=pretrain_updates,
                pretrain_seeds=list(range(120000,120000+pretrain_episodes)),
                training_seeds=list(range(121000,121000+episodes)),
                seeds={k:list(v) for k,v in SEEDS.items()},training_views=list(VIEWS),holdout_variants=["identity"],
                encoder=ENCODER,objective="contrastive-temporal-pixel-inverse-v1",
                arms=list(ARMS),checkpoints=sorted({max(1,updates//2),updates}))
    return spec


def _contrastive(z, other, x):
    # Duplicate encoded observations are not negatives, including repeated
    # samples and different original images that resize to the same tensor.
    flat=x.flatten(1)
    duplicate=(flat[:,None,:]==flat[None,:,:]).all(dim=2)
    duplicate.fill_diagonal_(False)
    logits=F.normalize(z,dim=1)@F.normalize(other,dim=1).T/.2
    labels=torch.arange(len(x),device=x.device)
    return (F.cross_entropy(logits.masked_fill(duplicate,-torch.inf),labels)
            +F.cross_entropy(logits.T.masked_fill(duplicate,-torch.inf),labels))*.5


def pretrain(policy, examples, *, updates, seed):
    """Examples are (before PNG, action key, after PNG), never reward labels."""
    validate_seed(seed)
    if (str(policy.device)!="cpu" or type(updates) is not int or not 1<=updates<=64
            or not isinstance(examples,(list,tuple)) or not 1<=len(examples)<=MAX_TRANSITIONS
            or any(not isinstance(e,tuple) or len(e)!=3 or e[1] not in policy.keys
                   or any(type(png) is not bytes or not 1<=len(png)<=MAX_FRAME_BYTES
                          for png in (e[0],e[2])) for e in examples)
            or sum(len(e[0])+len(e[2]) for e in examples)>MAX_BYTES):
        raise ValueError("Invalid self-supervised input")
    # Validate every frame before any optimizer step, including unsampled rows.
    inputs=[(encode_png(x),key,encode_png(y)) for x,key,y in examples]
    encoder=policy.network.encoder
    n=len(policy.keys)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        predictor=nn.Sequential(nn.Linear(32+n,64,device="cpu",dtype=torch.float32),nn.ReLU(),
                                nn.Linear(64,3*6*6,device="cpu",dtype=torch.float32))
        inverse=nn.Linear(64,n,device="cpu",dtype=torch.float32)
    parameters=list(encoder.parameters())+list(predictor.parameters())+list(inverse.parameters())
    optimizer=torch.optim.Adam(parameters,lr=.003)
    rng=random.Random(seed)
    losses=[]
    encoder.train()
    try:
        for _ in range(updates):
            batch=[inputs[rng.randrange(len(inputs))] for _ in range(BATCH)]
            x=torch.stack([e[0] for e in batch])
            y=torch.stack([e[2] for e in batch])
            augmented=torch.stack([view(v,rng.choice(VIEWS)) for v in x])
            a=torch.tensor([policy.keys.index(e[1]) for e in batch],dtype=torch.long)
            z,zy=encoder(x),encoder(y)
            contrast=_contrastive(z,encoder(augmented),x)
            predicted=predictor(torch.cat((z,F.one_hot(a,n).float()),dim=1))
            temporal=F.mse_loss(predicted,F.adaptive_avg_pool2d(y,(6,6)).flatten(1))
            action=F.cross_entropy(inverse(torch.cat((z,zy),dim=1)),a)
            loss=contrast+temporal+action
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite self-supervised loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append([float(v.detach().item()) for v in (contrast,temporal,action)])
    finally:
        encoder.eval()
    state=export_parameters(encoder)
    return dict(schema_version=1,encoder=ENCODER,parameters=state,
                sha256=digest(state),updates=updates,sampled_examples=updates*BATCH,
                first_losses=losses[0],last_losses=losses[-1],reward_used=False)


def _build(spec,root):
    caps=capabilities_for(GAMES[spec["game"]][0])
    prior,prior_rows,prior_bytes=_collect(dict(spec,training_seeds=spec["pretrain_seeds"]),root/"pretrain")
    dataset,rows,used=_collect(spec,root/"downstream")
    if prior_bytes+used>MAX_BYTES or len(prior)+len(dataset)>MAX_TRANSITIONS:
        raise ValueError("Combined representation replay exceeds bounds")
    policies={a:create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
              for a in ARMS if a!="random"}
    initial=state_digest(policies["initial"])
    if any(state_digest(p)!=initial for p in policies.values()):
        raise ValueError("Initial representation weights differ")
    head=export_parameters(policies["pretrained"].network.head)
    checkpoint=pretrain(policies["pretrained"],[(t.before,t.action,t.after) for t in prior],
                        updates=spec["pretrain_updates"],seed=(spec["seed"]+1)%1000000001)
    if export_parameters(policies["pretrained"].network.head)!=head:
        raise ValueError("Pretraining changed the Q head")
    # Verify numeric encoder round-trip before initializing target networks.
    restore_parameters(policies["pretrained"].network.encoder,checkpoint["parameters"],"cpu")
    if digest(export_parameters(policies["pretrained"].network.encoder))!=checkpoint["sha256"]:
        raise ValueError("Encoder checkpoint roundtrip differs")
    trainers={a:DQNTrainer(policies[a]) for a in ("pretrained","scratch")}
    rng=random.Random(spec["seed"])
    stages,frozen=[],[]
    controls=None
    for step in range(1,spec["updates"]+1):
        batch=[dataset[rng.randrange(len(dataset))] for _ in range(BATCH)]
        for t in trainers.values():
            t.update(batch)
        if step not in spec["checkpoints"]:
            continue
        snapshot={}
        for arm,p in policies.items():
            copy=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
            copy.restore_state(p.export_state())
            copy.network.requires_grad_(False).eval()
            snapshot[arm]=copy
        metrics={a:dict(optimizer_steps=t.updates,sampled_transitions=t.updates*BATCH,
                        policy_sha256=state_digest(snapshot[a])) for a,t in trainers.items()}
        if any(m["optimizer_steps"]!=step for m in metrics.values()):
            raise ValueError("Downstream update counts differ")
        development=_evaluate(spec,snapshot,"development","identity",root/f"dev-{step}",arms=ARMS)
        current={a:development["results"][a] for a in ("initial","random")}
        if controls is not None and current!=controls:
            raise ValueError("Frozen development controls differ")
        controls=current
        stages.append(dict(step=step,metrics=metrics,development=development))
        frozen.append(snapshot)
    return dict(scope=spec,pretraining=prior_rows,training=rows,pretraining_bytes=prior_bytes,
                pretraining_transitions=len(prior),replay_bytes=used,replay_transitions=len(dataset),
                initial_sha256=initial,encoder_checkpoint=checkpoint,stages=stages,
                holdout_evaluated=False,promotion=False),frozen


def train(root, *, game="stages",pretrain_episodes=8,episodes=8,steps=16,
          pretrain_updates=32,updates=32,seed=7):
    spec=scope(game,pretrain_episodes,episodes,steps,pretrain_updates,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-encoder-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit representation holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","pretrain_episodes","episodes","steps","pretrain_updates","updates","seed")
    if not isinstance(old,dict) or not set(fields)<=old.keys():
        raise ValueError("Invalid representation scope")
    spec=scope(*(old[k] for k in fields))
    if spec!=old:
        raise ValueError("Representation scope or runtime differs")
    reports=[]
    with TemporaryDirectory(prefix="cv-play-encoder-eval-") as directory:
        scratch=Path(directory)
        actual,frozen=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Representation training/development reconstruction differs")
        pre_frames={r["initial_frame"] for r in stored["pretraining"]}
        train_frames={r["initial_frame"] for r in stored["training"]}
        controls=None
        for stage,policies in zip(stored["stages"],frozen):
            holdout=_evaluate(spec,policies,"holdout","identity",scratch/f"holdout-{stage['step']}",arms=ARMS)
            current={a:holdout["results"][a] for a in ("initial","random")}
            if controls is not None and current!=controls:
                raise ValueError("Frozen holdout controls differ")
            controls=current
            frames={r["initial_frame"] for r in holdout["results"]["random"]}
            dev={r["initial_frame"] for r in stage["development"]["results"]["random"]}
            reports.append(dict(stage,holdout=holdout,pretrain_holdout_overlap=len(pre_frames&frames),
                                train_holdout_overlap=len(train_frames&frames),
                                development_holdout_overlap=len(dev&frames),
                                pretrain_train_overlap=len(pre_frames&train_frames)))
    return dict(artifact=ident,scope=spec,stages=reports,
                pretraining_transitions=stored["pretraining_transitions"],
                replay_transitions=stored["replay_transitions"],
                pretraining_bytes=stored["pretraining_bytes"],replay_bytes=stored["replay_bytes"],
                encoder={k:v for k,v in stored["encoder_checkpoint"].items() if k!="parameters"},
                holdout_evaluated=True,promotion=False,qualification_claim=False)
