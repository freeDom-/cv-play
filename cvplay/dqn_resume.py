"""Numeric DQN optimizer checkpoints at completed update boundaries.

CPU-only exact continuation within a pinned runtime and identical subsequent
native replay batches. Never loads pickle or executable optimizer objects.
"""
from hashlib import sha256
import json
import math
import random

import torch

from .algorithms import create_algorithm
from .dqn import DQNTrainer
from .neural import validate_seed
from .storage import canonical

MAX_BYTES=8*1024*1024
MAX_UPDATES=1000000


def _runtime():
    return dict(torch=str(torch.__version__),threads=torch.get_num_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled(),device="cpu")


def _moments(trainer):
    result={}
    for name,param in trainer.policy.network.named_parameters():
        state=trainer.optimizer.state.get(param,{})
        if not state:
            if trainer.updates:
                raise ValueError("Missing Adam state")
            continue
        if set(state)!={"step","exp_avg","exp_avg_sq"}:
            raise ValueError("Unexpected Adam state")
        step=state["step"].item()
        if step!=trainer.updates:
            raise ValueError("Adam update counter differs")
        result[name]=dict(step=trainer.updates,mean=state["exp_avg"].detach().cpu().reshape(-1).tolist(),
                          variance=state["exp_avg_sq"].detach().cpu().reshape(-1).tolist())
    return result


def _learning_rate(trainer):
    groups=trainer.optimizer.param_groups
    if len(groups)!=1:
        raise ValueError("Expected one Adam parameter group")
    group=groups[0]
    lr=group["lr"]
    if type(lr) not in (int,float) or not 0<lr<=.01:
        raise ValueError("Invalid Adam learning rate")
    if (group["betas"]!=(.9,.999) or group["eps"]!=1e-8 or group["weight_decay"]!=0 or
            group["amsgrad"] or group.get("maximize") or group.get("capturable") or
            group.get("differentiable") or group.get("fused") or group.get("foreach") or
            group.get("decoupled_weight_decay")):
        raise ValueError("Unsupported Adam settings")
    if list(map(id,group["params"]))!=list(map(id,trainer.policy.network.parameters())):
        raise ValueError("Adam parameter identity differs")
    return lr


def checkpoint(trainer,rng):
    if (type(trainer) is not DQNTrainer or str(trainer.policy.device)!="cpu" or
            type(rng) is not random.Random or type(trainer.updates) is not int or
            not 0<=trainer.updates<=MAX_UPDATES):
        raise ValueError("Unsupported recoverable trainer")
    state=rng.getstate()
    payload=dict(schema_version=1,runtime=_runtime(),keys=list(trainer.policy.keys),
                 seed=trainer.policy.seed,updates=trainer.updates,lr=_learning_rate(trainer),
                 policy=trainer.policy.export_state(),target=trainer.target.export_state(),
                 adam=_moments(trainer),rng=list(state))
    data=canonical(payload).encode()
    if len(data)>MAX_BYTES:
        raise ValueError("Optimizer checkpoint exceeds budget")
    return sha256(data).hexdigest(),data


def _vector(raw,param,*,nonnegative=False):
    if (not isinstance(raw,list) or len(raw)!=param.numel() or
            any(type(v) not in (int,float) or not (-1e6<=v<=1e6) or
                (nonnegative and v<0) for v in raw)):
        raise ValueError("Invalid optimizer tensor")
    return torch.tensor(raw,dtype=param.dtype,device="cpu").reshape(param.shape)


def restore(ident,data,*,expected_keys):
    if (type(data) is not bytes or not 0<len(data)<=MAX_BYTES or
            type(ident) is not str or sha256(data).hexdigest()!=ident):
        raise ValueError("Optimizer checkpoint checksum or size differs")
    payload=json.loads(data)
    if (not isinstance(payload,dict) or set(payload)!={"schema_version","runtime","keys","seed","updates","lr","policy","target","adam","rng"} or
            canonical(payload).encode()!=data or type(payload["schema_version"]) is not int or payload["schema_version"]!=1 or
            payload["runtime"]!=_runtime() or payload["keys"]!=list(expected_keys)):
        raise ValueError("Optimizer checkpoint scope or runtime differs")
    updates=payload["updates"]
    if type(updates) is not int or not 0<=updates<=MAX_UPDATES:
        raise ValueError("Invalid update counter")
    policy=create_algorithm("neural-v1",keys=tuple(expected_keys),seed=validate_seed(payload["seed"]),device="cpu")
    trainer=DQNTrainer(policy,learning_rate=payload["lr"])
    policy.restore_state(payload["policy"])
    trainer.target.restore_state(payload["target"])
    params=dict(policy.network.named_parameters())
    adam=payload["adam"]
    if not isinstance(adam,dict) or set(adam)!=(set(params) if updates else set()):
        raise ValueError("Adam parameter names differ")
    for name,raw in adam.items():
        param=params[name]
        if (not isinstance(raw,dict) or set(raw)!={"step","mean","variance"} or
                type(raw["step"]) is not int or raw["step"]!=updates):
            raise ValueError("Invalid Adam step")
        trainer.optimizer.state[param]=dict(step=torch.tensor(float(updates),dtype=torch.float32,device="cpu"),
            exp_avg=_vector(raw["mean"],param),exp_avg_sq=_vector(raw["variance"],param,nonnegative=True))
    trainer.updates=updates
    state=payload["rng"]
    if (not isinstance(state,list) or len(state)!=3 or state[0]!=3 or
            not isinstance(state[1],list) or len(state[1])!=625 or
            any(type(v) is not int or not 0<=v<=2**32-1 for v in state[1]) or
            not 0<=state[1][-1]<=624 or
            (state[2] is not None and (type(state[2]) not in (int,float) or not math.isfinite(state[2])))):
        raise ValueError("Invalid sampling RNG state")
    rng=random.Random()
    rng.setstate((3,tuple(state[1]),state[2]))
    if checkpoint(trainer,rng)!=(ident,data):
        raise ValueError("Optimizer checkpoint roundtrip differs")
    return trainer,rng
