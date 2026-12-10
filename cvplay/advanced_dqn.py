"""Bounded incremental DQN ablations over shared verified native replay.

Distributional support clipping is reported, not hidden. Noisy heads are
a training-noise ablation here: collection is fixed, not noisy exploration.
"""
from pathlib import Path
import random
import math
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from .actions import capabilities_for
from .algorithms import create_algorithm
from .dqn import DQNTrainer, BATCH, TARGET_INTERVAL
from .long_horizon import Window, episode_windows, prioritized_sample
from .neural import NeuralPolicy, VisualEncoder, encode_png
from .neural_training import GAMES, state_digest
from .reasoning_artifacts import ReasoningArtifacts
from .storage import canonical
from .visual_robustness import scope as base_scope, _collect, _evaluate

KIND="advanced-dqn-ablations-v1"
LEARNED=("plain","double","dueling","categorical","multistep","prioritized","noisy")
ARMS=LEARNED+("initial","random")
SEEDS={"development":tuple(range(100130000,100130004)),
       "holdout":tuple(range(200130000,200130004))}
ATOMS=101
LOW,HIGH=-32.,32.


def project(probabilities,reward,discount,support):
    """Categorical Bellman projection, including exact-bin and terminal cases."""
    if (len(probabilities.shape)!=2 or not len(probabilities) or reward.shape!=(len(probabilities),)
            or discount.shape!=reward.shape or support.ndim!=1
            or len(support)<2 or probabilities.shape[1]!=len(support)
            or not torch.isfinite(probabilities).all().item()
            or (probabilities<0).any().item()
            or not torch.allclose(probabilities.sum(1),torch.ones_like(reward),atol=1e-5)
            or not torch.isfinite(reward).all().item()
            or not torch.isfinite(discount).all().item()
            or ((discount<0)|(discount>1)).any().item()
            or not torch.isfinite(support).all().item()):
        raise ValueError("Invalid categorical target")
    delta=(support[-1]-support[0])/(len(support)-1)
    if delta<=0 or not torch.allclose(support[1:]-support[:-1],delta.expand(len(support)-1),atol=1e-5):
        raise ValueError("Invalid categorical support")
    raw=reward[:,None]+discount[:,None]*support
    clipped=((raw<support[0])|(raw>support[-1]))*probabilities
    position=((raw.clamp(support[0],support[-1])-support[0])/delta).clamp(0,len(support)-1)
    lo,hi=position.floor().long(),position.ceil().long()
    result=torch.zeros_like(probabilities)
    result.scatter_add_(1,lo,probabilities*(hi-position+(lo==hi)))
    result.scatter_add_(1,hi,probabilities*(position-lo))
    if not torch.allclose(result.sum(1),torch.ones_like(reward),atol=1e-5):
        raise ValueError("Categorical mass not preserved")
    return result,float(clipped.sum().item())


class NoisyLinear(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__()
        self.mean=nn.Linear(inputs,outputs,device="cpu",dtype=torch.float32)
        self.sigma=nn.Parameter(torch.full_like(self.mean.weight,.017))
        self.bias_sigma=nn.Parameter(torch.full_like(self.mean.bias,.017))
        self.noise=None

    def resample(self,rng):
        self.noise=(torch.randn(self.mean.weight.shape,generator=rng,device="cpu",dtype=torch.float32),
                    torch.randn(self.mean.bias.shape,generator=rng,device="cpu",dtype=torch.float32))

    def forward(self,x):
        if not self.training or self.noise is None:
            return self.mean(x)
        w,b=self.noise
        return F.linear(x,self.mean.weight+self.sigma*w,self.mean.bias+self.bias_sigma*b)


class Dueling(nn.Module):
    def __init__(self,actions,*,categorical,noisy):
        super().__init__()
        self.encoder=VisualEncoder()
        self.actions=actions
        self.atoms=ATOMS if categorical else 1
        self.categorical=categorical
        head=NoisyLinear if noisy else lambda i,o:nn.Linear(i,o,device="cpu",dtype=torch.float32)
        self.value=head(32,self.atoms)
        self.advantage=head(32,actions*self.atoms)
        # Fixed, non-persistent constant; numeric policy weights never include noise.
        self.register_buffer("support",torch.linspace(LOW,HIGH,ATOMS,device="cpu",dtype=torch.float32),
                             persistent=False)

    def raw(self,x):
        z=self.encoder(x)
        v=self.value(z).reshape(-1,1,self.atoms)
        a=self.advantage(z).reshape(-1,self.actions,self.atoms)
        return v+a-a.mean(1,keepdim=True)

    def forward(self,x):
        logits=self.raw(x)
        if self.categorical:
            return (logits.softmax(-1)*self.support).sum(-1)
        return logits.squeeze(-1)

    def resample(self,rng):
        for head in (self.value,self.advantage):
            if isinstance(head,NoisyLinear):
                head.resample(rng)


class AdvancedPolicy(NeuralPolicy):
    def __init__(self,keys,seed,arm):
        if arm not in LEARNED:
            raise ValueError("Unknown advanced DQN arm")
        super().__init__(keys,seed,device="cpu")
        self.arm=arm
        if arm not in ("plain","double"):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.network=Dueling(len(self.keys),categorical=arm!="dueling",noisy=arm=="noisy")
            self.network.eval()


class Trainer:
    def __init__(self,policy):
        if type(policy) is not AdvancedPolicy or policy.arm=="plain":
            raise ValueError("Advanced trainer requires a non-plain advanced policy")
        self.policy=policy
        self.arm=policy.arm
        self.target=AdvancedPolicy(policy.keys,policy.seed,self.arm)
        self.target.network.load_state_dict(policy.network.state_dict())
        self.target.network.requires_grad_(False).eval()
        self.optimizer=torch.optim.Adam(policy.network.parameters(),lr=.003)
        self.rng=torch.Generator(device="cpu").manual_seed(policy.seed+2)
        self.updates=0
        self.clipped_mass=0.
        self.native_window_steps=0

    def update(self,batch):
        if not isinstance(batch,(list,tuple)) or not 1<=len(batch)<=BATCH:
            raise ValueError("Invalid advanced replay batch size")
        x,y,a,r,d,w=[],[],[],[],[],[]
        native_steps=0
        for item in batch:
            if not isinstance(item,(list,tuple)) or len(item)!=2:
                raise ValueError("Invalid advanced replay item")
            window,weight=item
            if (not isinstance(window,Window) or type(weight) not in (int,float)
                    or not math.isfinite(weight) or not 0<weight<=1
                    or any(t.action not in self.policy.keys for t in window.transitions)):
                raise ValueError("Invalid advanced replay batch")
            native_steps+=len(window.transitions)
            x.append(encode_png(window.first.before))
            y.append(encode_png(window.last.after))
            a.append(self.policy.keys.index(window.first.action))
            reward,discount=window.target_parts()
            r.append(reward)
            d.append(discount)
            w.append(weight)
        x,y=torch.stack(x),torch.stack(y)
        a=torch.tensor(a,dtype=torch.long)
        r,d,w=(torch.tensor(v,dtype=torch.float32) for v in (r,d,w))
        online,target=self.policy.network,self.target.network
        indices=torch.arange(len(a),device="cpu")
        online.eval()
        clipped=0.
        with torch.no_grad():
            # Double DQN uses online selection and frozen target evaluation.
            next_values=online(y)
            if not torch.isfinite(next_values).all().item():
                raise ValueError("Nonfinite online action selection")
            chosen=next_values.argmax(1)
            if self.arm in ("double","dueling"):
                next_target=target(y)[indices,chosen]
                if not torch.isfinite(next_target).all().item():
                    raise ValueError("Nonfinite target values")
                expected=r+d*next_target
            else:
                probs=target.raw(y)[indices,chosen].softmax(-1)
                expected,clipped=project(probs,r,d,target.support)
        online.train()
        if self.arm=="noisy":
            online.resample(self.rng)
        try:
            self.optimizer.zero_grad(set_to_none=True)
            if self.arm in ("double","dueling"):
                loss=F.smooth_l1_loss(online(x)[indices,a],expected,reduction="none")
            else:
                loss=-(expected*online.raw(x)[indices,a].log_softmax(-1)).sum(1)
            loss=(loss*w).mean()
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite advanced DQN loss")
            loss.backward()
            nn.utils.clip_grad_norm_(online.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
            self.updates+=1
            self.clipped_mass+=clipped
            self.native_window_steps+=native_steps
            if self.updates%TARGET_INTERVAL==0:
                target.load_state_dict(online.state_dict())
        finally:
            online.eval()


def scope(game,episodes,steps,updates,seed):
    spec=base_scope(game,episodes,steps,updates,seed)
    spec.update(training_seeds=list(range(130000,130000+episodes)),
                seeds={k:list(v) for k,v in SEEDS.items()},training_views=["identity"],
                holdout_variants=["identity"],arms=list(ARMS),categorical_support=[LOW,HIGH,ATOMS],
                ablations="incremental-not-factorial",noisy_collection=False)
    return spec


def _build(spec,root):
    caps=capabilities_for(GAMES[spec["game"]][0])
    rows,records,used=_collect(spec,root/"source")
    episodes=[]
    for row in rows:
        if not episodes or row.session!=episodes[-1][0].session:
            episodes.append([])
        episodes[-1].append(row)
    one=tuple(w for episode in episodes for w in episode_windows(episode,horizon=1))
    multi=tuple(w for episode in episodes for w in episode_windows(episode,horizon=3))
    if len(one)!=len(rows) or len(multi)!=len(rows):
        raise ValueError("Replay window count differs")
    policies={a:AdvancedPolicy(caps.keys,spec["seed"],a) for a in LEARNED}
    policies["initial"]=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
    if any(state_digest(policies[a])!=state_digest(policies["initial"]) for a in ("plain","double")):
        raise ValueError("Plain and double initialization differs")
    trainers={a:(DQNTrainer(policies[a]) if a=="plain" else Trainer(policies[a])) for a in LEARNED}
    rng=random.Random(spec["seed"])
    priority_rng=random.Random(spec["seed"])
    for _ in range(spec["updates"]):
        indices=[rng.randrange(len(rows)) for _ in range(BATCH)]
        uniform=[(one[i],1.) for i in indices]
        long=[(multi[i],1.) for i in indices]
        prioritized=prioritized_sample(multi,priority_rng,BATCH)
        trainers["plain"].update([rows[i] for i in indices])
        for a in ("double","dueling","categorical"):
            trainers[a].update(uniform)
        trainers["multistep"].update(long)
        for a in ("prioritized","noisy"):
            trainers[a].update(prioritized)
    for p in policies.values():
        p.network.requires_grad_(False).eval()
    metrics={a:dict(optimizer_steps=t.updates,sampled_transitions=t.updates*BATCH,
                    policy_sha256=state_digest(policies[a]),
                    clipped_probability_mass=getattr(t,"clipped_mass",0.),
                    native_window_steps=getattr(t,"native_window_steps",t.updates*BATCH))
             for a,t in trainers.items()}
    if (any(m["optimizer_steps"]!=spec["updates"] for m in metrics.values())
            or metrics["prioritized"]["native_window_steps"]!=metrics["noisy"]["native_window_steps"]
            or any(metrics[a]["native_window_steps"]!=spec["updates"]*BATCH for a in LEARNED[:4])):
        raise ValueError("Advanced ablation optimizer counts differ")
    development=_evaluate(spec,policies,"development","identity",root/"development",arms=ARMS)
    return dict(scope=spec,training=records,replay_transitions=len(rows),replay_bytes=used,
                metrics=metrics,development=development,holdout_evaluated=False,promotion=False),policies


def train(root,*,game="stages",episodes=8,steps=16,updates=32,seed=7):
    spec=scope(game,episodes,steps,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-advanced-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit advanced DQN holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seed")
    if not isinstance(old,dict) or not set(fields)<=old.keys():
        raise ValueError("Invalid advanced scope")
    spec=scope(*(old[k] for k in fields))
    if spec!=old:
        raise ValueError("Advanced scope or runtime differs")
    with TemporaryDirectory(prefix="cv-play-advanced-eval-") as directory:
        scratch=Path(directory)
        actual,policies=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Advanced training/development reconstruction differs")
        holdout=_evaluate(spec,policies,"holdout","identity",scratch/"holdout",arms=ARMS)
    frames={r["initial_frame"] for r in holdout["results"]["random"]}
    train_frames={r["initial_frame"] for r in stored["training"]}
    dev_frames={r["initial_frame"] for r in stored["development"]["results"]["random"]}
    return dict(artifact=ident,scope=spec,metrics=stored["metrics"],development=stored["development"],
                holdout=holdout,train_holdout_overlap=len(train_frames&frames),
                development_holdout_overlap=len(dev_frames&frames),
                replay_transitions=stored["replay_transitions"],replay_bytes=stored["replay_bytes"],
                holdout_evaluated=True,promotion=False,qualification_claim=False)
