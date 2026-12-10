"""Source-only, balanced multi-game visual encoder pretraining.

Game-local auxiliary action heads never cross control vocabularies.
Only numeric encoder parameters can be transferred; no target game is
instantiated, evaluated, or used to select a source representation here.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from .actions import capabilities_for
from .dqn import BATCH
from .neural import ENCODER,VisualEncoder,encode_png,export_parameters,restore_parameters,validate_seed
from .neural_training import GAMES
from .reasoning_artifacts import ReasoningArtifacts
from .relative_learning import representation
from .replay import MAX_BYTES,MAX_TRANSITIONS
from .self_supervised import _contrastive
from .semantic_memory import digest
from .storage import canonical
from .visual_robustness import GAMES_ALLOWED,scope as base_scope,_collect,view

KIND="multisource-encoder-v1"
VIEWS=("identity","dim","bright","shift")
PER_SOURCE=BATCH//2


def scope(sources,target,episodes,steps,updates,seed,kind,repetition=0):
    validate_seed(seed)
    if type(repetition) is not int or not 0<=repetition<=2:
        raise ValueError("Invalid source repetition")
    offset=repetition*512
    if (type(sources) not in (list,tuple) or len(sources)!=2
            or any(type(g) is not str or g not in GAMES_ALLOWED for g in sources)
            or len(set(sources))!=2 or type(target) is not str
            or target not in GAMES_ALLOWED or target in sources
            or type(kind) is not str or kind not in ("plain","relative")
            or type(episodes) is not int or not 2<=episodes<=16
            or type(steps) is not int or not 1<=steps<=64
            or type(updates) is not int or not 1<=updates<=64
            or 2*(episodes+2)*steps>MAX_TRANSITIONS):
        raise ValueError("Invalid multi-source encoder scope")
    specs={}
    for i,game in enumerate(sorted(sources)):
        spec=base_scope(game,episodes,steps,updates,seed)
        spec.update(training_seeds=list(range(190000+offset+i*128,190000+offset+i*128+episodes)),
                    development_collection_seeds=list(range(100190000+offset+i*128,100190002+offset+i*128)))
        specs[game]=spec
    return dict(schema_version=1,sources=sorted(sources),reserved_target=target,
                source_specs=specs,episodes=episodes,steps=steps,updates=updates,seed=seed,
                repetition=repetition,
                encoder=ENCODER,input_representation=kind,objective="balanced-game-local-temporal-inverse-v1",
                views=list(VIEWS),batch=BATCH,source_samples_per_update=PER_SOURCE,
                reward_used=False,target_actions=0,target_updates=0,selection="none")


def new_encoder(seed):
    validate_seed(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return VisualEncoder().eval()


def _prepare(rows,keys):
    # Reward and terminal values are not provided to the optimizer.
    return [(encode_png(t.before),keys.index(t.action),encode_png(t.after)) for t in rows]


def _transform(frames,kind):
    return torch.stack([representation(f,kind) for f in frames])


def _fit(spec,datasets):
    encoder=new_encoder(spec["seed"])
    initial=digest(export_parameters(encoder))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed((spec["seed"]+1)%1000000001)
        predictors=nn.ModuleDict()
        inverses=nn.ModuleDict()
        for game in spec["sources"]:
            n=len(capabilities_for(GAMES[game][0]).keys)
            predictors[game]=nn.Sequential(nn.Linear(32+n,64,device="cpu",dtype=torch.float32),nn.ReLU(),
                                           nn.Linear(64,3*6*6,device="cpu",dtype=torch.float32))
            inverses[game]=nn.Linear(64,n,device="cpu",dtype=torch.float32)
    params=list(encoder.parameters())+list(predictors.parameters())+list(inverses.parameters())
    optimizer=torch.optim.Adam(params,lr=.003)
    rng=random.Random(spec["seed"])
    sample_counts=Counter()
    first,last={},{}
    transcript=sha256()
    kind=spec["input_representation"]
    encoder.train()
    try:
        for step in range(spec["updates"]):
            optimizer.zero_grad(set_to_none=True)
            losses=[]
            for game in spec["sources"]:
                rows=datasets[game]
                indices=[rng.randrange(len(rows)) for _ in range(PER_SOURCE)]
                views=[rng.choice(VIEWS) for _ in indices]
                transcript.update(canonical([game,indices,views]).encode()+b"\n")
                sample_counts[game]+=len(indices)
                batch=[rows[i] for i in indices]
                x=_transform([e[0] for e in batch],kind)
                y=_transform([e[2] for e in batch],kind)
                augmented=_transform([view(e[0],v) for e,v in zip(batch,views)],kind)
                a=torch.tensor([e[1] for e in batch],dtype=torch.long,device="cpu")
                n=inverses[game].out_features
                z,zy=encoder(x),encoder(y)
                contrast=_contrastive(z,encoder(augmented),x)
                prediction=predictors[game](torch.cat((z,F.one_hot(a,n).float()),dim=1))
                temporal=F.mse_loss(prediction,F.adaptive_avg_pool2d(y,(6,6)).flatten(1))
                inverse=F.cross_entropy(inverses[game](torch.cat((z,zy),dim=1)),a)
                vals=[float(v.detach().item()) for v in (contrast,temporal,inverse)]
                if step==0:
                    first[game]=vals
                last[game]=vals
                losses.append(contrast+temporal+inverse)
            loss=torch.stack(losses).mean()
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite multi-source encoder loss")
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
    finally:
        encoder.eval()
    if any(sample_counts[g]!=spec["updates"]*PER_SOURCE for g in spec["sources"]):
        raise ValueError("Multi-source balance differs")
    state=export_parameters(encoder)
    return dict(schema_version=1,encoder=ENCODER,input_representation=kind,parameters=state,
                sha256=digest(state),initial_sha256=initial,optimizer_steps=spec["updates"],
                samples=dict(sample_counts),sampling_sha256=transcript.hexdigest(),
                first_losses=first,last_losses=last,reward_used=False),encoder


def _probe(encoder,rows,kind):
    """Frozen reward-blind source development diagnostics, not skill scores."""
    exact={}
    for x,_,y in rows:
        key=digest(x.flatten().tolist())
        exact.setdefault(key,(x,y))
    # Deterministic bounded sample, no selection by reward.
    pairs=list(exact.values())[:32]
    with torch.inference_mode():
        x=_transform([a for a,_ in pairs],kind)
        y=_transform([b for _,b in pairs],kind)
        v=_transform([view(a,"dim") for a,_ in pairs],kind)
        z=encoder(x)
        norm=F.normalize(z,dim=1)
        positive=F.cosine_similarity(z,encoder(v),dim=1)
        temporal=F.cosine_similarity(z,encoder(y),dim=1)
        similarity=norm@norm.T
        mask=~torch.eye(len(pairs),dtype=torch.bool,device="cpu")
        return dict(distinct_resized_rgb_inputs=len(exact),probed_inputs=len(pairs),
                    zero_embeddings=int((z.norm(dim=1)==0).sum().item()),
                    mean_embedding_std=float(z.std(dim=0,unbiased=False).mean().item()),
                    augmentation_cosine=float(positive.mean().item()),
                    temporal_cosine=float(temporal.mean().item()),
                    distinct_input_cosine=float(similarity[mask].mean().item()) if mask.any().item() else None)


def _build(spec,root):
    training,development,records={}, {}, {}
    total_rows=total_bytes=0
    for game in spec["sources"]:
        source=spec["source_specs"][game]
        keys=capabilities_for(GAMES[game][0]).keys
        rows,train_rows,size=_collect(source,root/game/"train")
        dev,dev_rows,dev_size=_collect(dict(source,training_seeds=source["development_collection_seeds"]),
                                      root/game/"development")
        total_rows+=len(rows)+len(dev)
        total_bytes+=size+dev_size
        if total_rows>MAX_TRANSITIONS or total_bytes>MAX_BYTES:
            raise ValueError("Combined multi-source replay exceeds bounds")
        training[game]=_prepare(rows,keys)
        development[game]=_prepare(dev,keys)
        records[game]=dict(training=train_rows,development=dev_rows,training_transitions=len(rows),
                           development_transitions=len(dev),training_bytes=size,development_bytes=dev_size,
                           initial_frame_overlap=len({r["initial_frame"] for r in train_rows}&
                                                     {r["initial_frame"] for r in dev_rows}))
    checkpoint,encoder=_fit(spec,training)
    initial=new_encoder(spec["seed"])
    before=digest(export_parameters(encoder))
    probes={game:dict(pretrained=_probe(encoder,development[game],spec["input_representation"]),
                      initial=_probe(initial,development[game],spec["input_representation"]))
            for game in spec["sources"]}
    if before!=digest(export_parameters(encoder)) or before!=checkpoint["sha256"]:
        raise ValueError("Frozen source encoder changed")
    restore_parameters(encoder,checkpoint["parameters"],"cpu")
    if digest(export_parameters(encoder))!=before:
        raise ValueError("Multi-source numeric checkpoint differs")
    return dict(scope=spec,sources=records,checkpoint=checkpoint,development_probes=probes,
                target_accessed=False,target_actions=0,target_updates=0,promotion=False),encoder


def train(root,*,sources=("stages","gates"),target="platformer",episodes=4,steps=16,
          updates=16,seed=7,kind="plain",repetition=0):
    spec=scope(sources,target,episodes,steps,updates,seed,kind,repetition)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-multisource-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def rebuild(root,ident):
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("sources","reserved_target","episodes","steps","updates","seed","input_representation")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid multi-source artifact scope")
    spec=scope(*(old[k] for k in fields),repetition=old.get("repetition",0))
    # Existing source-only artifacts without repetition used the zero band.
    if "repetition" not in old:
        spec.pop("repetition")
    if spec!=old:
        raise ValueError("Multi-source encoder scope or runtime differs")
    with TemporaryDirectory(prefix="cv-play-multisource-rebuild-") as directory:
        actual,encoder=_build(spec,Path(directory))
    if canonical(actual)!=canonical(stored):
        raise ValueError("Multi-source encoder evidence differs")
    return stored,encoder.requires_grad_(False).eval()


def summary(report):
    return dict(scope=report["scope"],sources={g:{k:v for k,v in r.items() if k not in
                ("training","development")} for g,r in report["sources"].items()},
                checkpoint={k:v for k,v in report["checkpoint"].items() if k!="parameters"},
                development_probes=report["development_probes"],target_accessed=False,promotion=False)
