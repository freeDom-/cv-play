"""Supervised behavior cloning from verified reserved demonstration sessions."""
from hashlib import sha256
import random

import torch
from torch import nn
from PIL import __version__ as pillow_version

from .demonstrations import DemonstrationStore,GAMES_ALLOWED,MAX_EXAMPLES,MAX_DATA_BYTES
from .neural import encode_png,validate_seed,resolve_device
from .neural_training import NeuralCheckpoints,ReadOnlyNeuralProfile,new_policy,evaluate_neural,state_digest
from .storage import canonical

MAX_EPOCHS=100
BATCH=16


def _logits(policy,x):
    result=policy.network(x)
    return result[0] if isinstance(result,tuple) else result


def _data(policy,examples):
    count=len(policy.actions) if hasattr(policy,"actions") else len(policy.keys)
    if not isinstance(examples,list) or not 1<=len(examples)<=MAX_EXAMPLES:
        raise ValueError("Invalid imitation example count")
    frames,labels=[],[]
    for png,label in examples:
        if type(label) is not int or not 0<=label<count:
            raise ValueError("Invalid imitation action label")
        frames.append(encode_png(png))
        labels.append(label)
    return torch.stack(frames).to(policy.device),torch.tensor(labels,dtype=torch.long,device=policy.device)


def _accuracy(policy,data):
    x,y=data
    with torch.inference_mode():
        scores=_logits(policy,x)
        if not torch.isfinite(scores).all().item():
            raise ValueError("Nonfinite imitation output")
        return float((scores.argmax(1)==y).float().mean().item())


def fit_behavior(policy,train,development,*,seed=0,epochs=40):
    validate_seed(seed)
    if type(epochs) is not int or not 1<=epochs<=MAX_EPOCHS:
        raise ValueError("Invalid imitation epochs")
    if (not isinstance(train,list) or not isinstance(development,list) or
            len(train)+len(development)>MAX_EXAMPLES or any(not isinstance(item,tuple) or len(item)!=2 or not isinstance(item[0],bytes) for item in train+development) or
            sum(len(item[0]) for item in train+development)>MAX_DATA_BYTES):
        raise ValueError("Imitation dataset exceeds limits")
    training=_data(policy,train)
    validation=_data(policy,development)
    x,y=training
    optimizer=torch.optim.Adam(policy.network.parameters(),lr=.003)
    rng=random.Random(seed)
    losses=[]
    policy.network.train()
    try:
        for _ in range(epochs):
            order=list(range(len(train)))
            rng.shuffle(order)
            for offset in range(0,len(order),BATCH):
                ids=torch.tensor(order[offset:offset+BATCH],dtype=torch.long,device=policy.device)
                optimizer.zero_grad(set_to_none=True)
                loss=nn.functional.cross_entropy(_logits(policy,x[ids]),y[ids])
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite imitation loss")
                loss.backward()
                nn.utils.clip_grad_norm_(policy.network.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                if hasattr(policy,"generation"):
                    policy.generation+=1
                losses.append(float(loss.detach().item()))
    finally:
        policy.network.eval()
    return dict(training_examples=len(train),development_examples=len(development),epochs=epochs,
                updates=len(losses),initial_batch_loss=losses[0],final_batch_loss=losses[-1],
                training_accuracy=_accuracy(policy,training),development_accuracy=_accuracy(policy,validation),
                development_used_for_updates=False)


def dataset_digest(records,data):
    manifest=dict(records=records,examples={split:[[sha256(png).hexdigest(),label] for png,label in rows]
                                           for split,rows in data.items()})
    return sha256(canonical(manifest).encode()).hexdigest()


def train_imitation(profile,game,*,seed=0,epochs=40,device="cpu"):
    validate_seed(seed)
    resolve_device(device)
    if type(epochs) is not int or not 1<=epochs<=MAX_EPOCHS:
        raise ValueError("Invalid imitation epochs")
    store=DemonstrationStore(profile,game)
    policy=new_policy(store.scope,store.caps,seed,device)
    records,data=store.dataset(policy)
    initial=state_digest(policy)
    metrics=fit_behavior(policy,data["train"],data["development"],seed=seed,epochs=epochs)
    train_frames={sha256(png).hexdigest() for png,_ in data["train"]}
    dev_frames={sha256(png).hexdigest() for png,_ in data["development"]}
    training=dict(method="imitation-v1",seed=seed,device=device,initial_state_sha256=initial,
                  torch_version=str(torch.__version__),pillow_version=pillow_version,
                  training_sessions=[r["session"] for r in records if r["split"]=="train"],
                  development_sessions=[r["session"] for r in records if r["split"]=="development"],
                  source_counts={source:sum(r["source"]==source for r in records)
                                 for source in ("operator-sequence","frozen-agent")},
                  dataset_sha256=dataset_digest(records,data),metrics=metrics,
                  training_development_frame_overlap=len(train_frames&dev_frames),
                  teacher_training_history_verified=False)
    ident=NeuralCheckpoints(profile,game).save(policy,training)
    return dict(checkpoint=ident,scope=store.scope,training=training,promotion=False,holdout_evaluated=False)


def evaluate_imitation(root,game,ident,*,split="holdout",device="cpu"):
    if game not in GAMES_ALLOWED or split not in ("development","holdout"):
        raise ValueError("Invalid imitation evaluation scope")
    profile=ReadOnlyNeuralProfile(root)
    policy,training=NeuralCheckpoints(profile,game).load(ident,device=device)
    train=training.get("training_sessions")
    development=training.get("development_sessions")
    if (training.get("method")!="imitation-v1" or not isinstance(train,list) or not isinstance(development,list)
            or not train or not development or any(not isinstance(s,str) for s in train+development)
            or set(train)&set(development)):
        raise ValueError("Invalid imitation checkpoint training manifest")
    store=DemonstrationStore(profile,game)
    records,data=store.dataset(policy,selected=train+development)
    if (train!=[r["session"] for r in records if r["split"]=="train"] or
            development!=[r["session"] for r in records if r["split"]=="development"] or
            training.get("dataset_sha256")!=dataset_digest(records,data)):
        raise ValueError("Imitation dataset differs from frozen checkpoint")
    report=evaluate_neural(profile,game,ident,split=split,max_steps=GAMES_ALLOWED[game],device=device)
    return dict(report,split_isolation_verified=True,teacher_training_history_verified=False,public_holdout=True)
