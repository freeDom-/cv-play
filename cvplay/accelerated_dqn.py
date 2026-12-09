"""Explicit-device batched DQN training on the registered neural-chain fixture.

The existing isolated spawned workers collect native transitions. Only the
owner process performs neural inference and optimizer updates. CUDA mixed
precision is opt-in; CPU never silently replaces requested CUDA.
"""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
import math
import random
import time

import torch
from torch import nn
from PIL import __version__ as pillow_version

from . import resources
from .algorithms import create_algorithm
from .batched_inference import collect_training_batch
from .benchmark_games import SPLIT_SEEDS
from .dqn import DQNTrainer,BATCH,TARGET_INTERVAL,bellman_targets
from .long_horizon import _native
from .neural import validate_seed,resolve_device,encode_png
from .neural_training import NeuralCheckpoints,state_digest
from .parallel import GAME,CAPS,MAX_EPISODES,MAX_WORKERS,_ReadOnlyProfile,_episode_path
from .replay import _episode
from .storage import Profile,canonical

PRECISIONS=("fp32","fp16","bf16")
UPDATES_PER_GROUP=4
REPLAY_BYTES=32*1024*1024


def validate_precision(device,precision):
    if device not in ("cpu","cuda") or precision not in PRECISIONS or device=="cpu" and precision!="fp32":
        raise ValueError("Mixed precision requires an explicit CUDA device")
    resolve_device(device)
    if device=="cuda" and precision=="bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("Requested CUDA BF16 is unavailable; no fallback")


class AcceleratedTrainer:
    """FP32 master weights; CUDA autocast only for forward passes."""
    def __init__(self,policy,*,precision="fp32",learning_rate=.003):
        validate_precision(str(policy.device),precision)
        self.base=DQNTrainer(policy,learning_rate=learning_rate)
        self.policy=policy
        self.precision=precision
        self.scaler=torch.amp.GradScaler("cuda",enabled=precision=="fp16")
        self.attempts=0
        self.skipped=0

    def _autocast(self):
        if self.precision=="fp32":
            return nullcontext()
        dtype=torch.float16 if self.precision=="fp16" else torch.bfloat16
        return torch.autocast(device_type="cuda",dtype=dtype)

    def update(self,rows):
        if type(rows) not in (tuple,list) or not 1<=len(rows)<=BATCH:
            raise ValueError("Invalid accelerated native batch")
        for t in rows:
            _native(t)
            if t.action not in self.policy.keys:
                raise ValueError("Accelerated replay action outside scope")
        if sum(len(t.before)+len(t.after) for t in rows)>REPLAY_BYTES:
            raise ValueError("Accelerated replay batch exceeds byte budget")
        x=torch.stack([encode_png(t.before) for t in rows]).to(self.policy.device)
        y=torch.stack([encode_png(t.after) for t in rows]).to(self.policy.device)
        a=torch.tensor([self.policy.keys.index(t.action) for t in rows],dtype=torch.long,device=self.policy.device)
        r=torch.tensor([t.reward for t in rows],dtype=torch.float32,device=self.policy.device)
        done=torch.tensor([t.terminal for t in rows],dtype=torch.bool,device=self.policy.device)
        net=self.policy.network
        net.train()
        self.attempts+=1
        try:
            with torch.no_grad(), self._autocast():
                future=self.base.target.network(y).max(1).values
            target=bellman_targets(r,done,future.float())
            self.base.optimizer.zero_grad(set_to_none=True)
            with self._autocast():
                estimate=net(x).gather(1,a.unsqueeze(1)).squeeze(1)
            loss=nn.functional.smooth_l1_loss(estimate.float(),target)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite accelerated loss")
            self.scaler.scale(loss).backward()
            if any(p.grad is None for p in net.parameters()):
                raise ValueError("Missing accelerated gradient")
            self.scaler.unscale_(self.base.optimizer)
            finite=all(torch.isfinite(p.grad).all().item() for p in net.parameters())
            if not finite:
                if self.precision!="fp16":
                    raise ValueError("Nonfinite accelerated gradients")
                # GradScaler has recorded the nonfinite gradients at unscale;
                # the step is skipped and scale reduced. No target sync.
                self.scaler.step(self.base.optimizer)
                self.scaler.update()
                self.skipped+=1
                return dict(loss=float(loss.detach().item()),updated=False)
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            self.scaler.step(self.base.optimizer)
            self.scaler.update()
            self.base.updates+=1
            if self.base.updates%TARGET_INTERVAL==0:
                self.base.target.network.load_state_dict(net.state_dict())
            return dict(loss=float(loss.detach().item()),updated=True)
        finally:
            net.eval()

    def diagnostics(self):
        return dict(precision=self.precision,attempted_steps=self.attempts,
                    optimizer_steps=self.base.updates,skipped_steps=self.skipped,
                    master_dtype="float32",inference_precision="fp32")


def _batch_rows(path,report):
    result=[]
    for row in report["episodes"]:
        scope,items,_=_episode(_ReadOnlyProfile(_episode_path(path,row["index"])),row["session"])
        if (scope["environment"]!=GAME or scope["capabilities"]!=CAPS.describe()
                or [t.describe() for t in items]!=row["transitions"]):
            raise ValueError("Accelerated rollout recording changed after verification")
        result.extend(items)
    return result


def train(root,*,episodes=16,workers=2,batch_size=2,seed=0,device="cpu",precision="fp32",gpu_mib=512):
    validate_seed(seed)
    if (type(episodes) is not int or not 2<=episodes<=MAX_EPISODES
            or type(workers) is not int or not 1<=workers<=MAX_WORKERS or episodes%workers
            or type(batch_size) is not int or not 1<=batch_size<=workers):
        raise ValueError("Invalid accelerated collection budget")
    validate_precision(device,precision)
    allocation=resources.plan(resources.discover(cuda=device=="cuda"),episodes=episodes,
                              workers=workers,device=device,gpu_mib=gpu_mib)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    profile=Profile(root)
    profile.bind_environment(GAME)
    policy=create_algorithm("neural-v1",keys=CAPS.keys,seed=seed,device=device)
    initial=state_digest(policy)
    trainer=AcceleratedTrainer(policy,precision=precision)
    rng=random.Random(seed)
    replay=[]
    used=0
    reports=[]
    started=time.monotonic()
    for offset in range(0,episodes,workers):
        frozen=create_algorithm("neural-v1",keys=CAPS.keys,seed=seed,device=device)
        frozen.restore_state(policy.export_state())
        frozen.network.requires_grad_(False).eval()
        epsilon=max(.05,1-offset/max(1,episodes*.7))
        path=root/f"rollout-{offset:04d}"
        collected=collect_training_batch(path,frozen,workers=workers,episodes=workers,
                                         batch_size=batch_size,seed=rng.randrange(10**9),
                                         offset=offset,epsilon=epsilon)
        if collected["model_sha256"]!=state_digest(policy):
            raise ValueError("Training policy changed during batched collection")
        del frozen
        items=_batch_rows(path,collected)
        used+=sum(len(t.before)+len(t.after) for t in items)
        if not items or used>REPLAY_BYTES:
            raise ValueError("Accelerated replay exceeds evidence budget")
        replay.extend(items)
        metrics=[trainer.update(rng.sample(replay,min(BATCH,len(replay))))
                 for _ in range(UPDATES_PER_GROUP)]
        reports.append(dict(offset=offset,model_sha256=collected["model_sha256"],
                            recording_sha256=sha256(canonical([t.describe() for t in items]).encode()).hexdigest(),
                            epsilon=epsilon,training_seed=collected["training_seed"],
                            native_returns=[r["reward"] for r in collected["episodes"]],
                            transitions=len(items),inference_calls=collected["inference_calls"],
                            inference_frames=collected["inference_frames"],
                            mean_batch_size=collected["mean_batch_size"],metrics=metrics))
    if not trainer.base.updates:
        raise ValueError("No successful accelerated optimizer update")
    training=dict(method="accelerated-dqn-v1",seed=seed,device=device,precision=precision,
                  torch_version=str(torch.__version__),pillow_version=pillow_version,
                  initial_state_sha256=initial,training_seeds=list(SPLIT_SEEDS["train"]),
                  episodes=episodes,max_steps=2,workers=workers,batch_size=batch_size,
                  allocation=allocation,replay_transitions=len(replay),
                  replay_bytes=used,reports=reports,optimizer=trainer.diagnostics(),
                  native_only=True,holdout_evaluated=False,
                  exact_reproducibility_claim=False)
    ident=NeuralCheckpoints(profile,GAME).save(policy,training)
    return dict(checkpoint=ident,training=training,seconds=time.monotonic()-started,
                cuda_executed=device=="cuda",promotion=False,holdout_evaluated=False,
                hard_memory_limit=False)
