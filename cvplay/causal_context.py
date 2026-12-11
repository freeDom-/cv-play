"""Matched causal frame/action histories for native DQN.

All four representations have identical architecture and initial parameters.
Only completed preceding actions enter the observation context. No future
frame, reward, reset identity, or simulator state enters policy inputs.
"""
from dataclasses import dataclass
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from torch import nn

from .actions import ActionCapabilities
from .benchmarks import RandomBaseline
from .core import Action,Decision
from .dqn import BATCH,TARGET_INTERVAL,bellman_targets
from .long_horizon import _native,_sequence
from .longitudinal import _complete,_summary
from .neural import validate_keys,validate_seed,export_parameters,restore_parameters
from .neural_training import GAMES,state_digest
from .qualification_v2 import _run
from .reasoning_artifacts import ReasoningArtifacts
from .semantic_memory import digest
from .storage import Profile,canonical
from .success_replay import _episodes
from .temporal_dqn import STACK,initial_stack,shift_stack,encode_stack
from .visual_robustness import scope as base_scope,_collect

KIND="causal-action-context-v1"
REPRESENTATIONS={"single":(False,False),"frames":(True,False),
                 "actions":(False,True),"frames-actions":(True,True)}
LEARNERS=tuple(REPRESENTATIONS)
ARMS=LEARNERS+tuple("initial-"+a for a in LEARNERS)+("random",)


@dataclass(frozen=True)
class Context:
    frames:tuple
    actions:tuple

    def __post_init__(self):
        if (type(self.frames) is not tuple or len(self.frames)!=STACK
                or type(self.actions) is not tuple or len(self.actions)>STACK-1
                or any(type(a) is not str for a in self.actions)):
            raise ValueError("Invalid causal context")
        # Validate frame byte bounds without decoding or admitting future frames.
        shift_stack(self.frames,self.frames[-1])

    @classmethod
    def initial(cls,png):
        return cls(initial_stack(png),())

    def advance(self,action,png):
        if type(action) is not str:
            raise ValueError("Invalid causal action")
        return Context(shift_stack(self.frames,png),(*self.actions,action)[-(STACK-1):])


@dataclass(frozen=True)
class Item:
    context:Context
    native:object

    def __post_init__(self):
        _native(self.native)
        if not isinstance(self.context,Context) or self.context.frames[-1]!=self.native.before:
            raise ValueError("Causal context differs from native observation")

    @property
    def after(self):
        return self.context.advance(self.native.action,self.native.after)


def episode_items(rows):
    _sequence(rows)
    if rows[0].step!=0:
        raise ValueError("Causal replay must begin at step zero")
    context=Context.initial(rows[0].before)
    items=[]
    for row in rows:
        item=Item(context,row)
        items.append(item)
        context=item.after
    return tuple(items)


def inputs(context,keys,representation):
    if (type(representation) is not str or representation not in REPRESENTATIONS
            or not isinstance(context,Context)):
        raise ValueError("Invalid causal representation")
    frame_history,action_history=REPRESENTATIONS[representation]
    frames=encode_stack(context.frames,frame_history)
    actions=torch.zeros((STACK-1,len(keys)),dtype=torch.float32,device="cpu")
    for slot,key in enumerate(context.actions,start=STACK-1-len(context.actions)):
        if key not in keys:
            raise ValueError("Causal action outside policy scope")
        if action_history:
            actions[slot,keys.index(key)]=1.
    return frames,actions.flatten()


class Network(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder=nn.Sequential(
            nn.Conv2d(3*STACK,8,3,stride=2,padding=1,device="cpu",dtype=torch.float32),nn.ReLU(),
            nn.Conv2d(8,16,3,stride=2,padding=1,device="cpu",dtype=torch.float32),nn.ReLU(),
            nn.Flatten(),nn.Linear(16*6*6,32,device="cpu",dtype=torch.float32),nn.ReLU())
        self.head=nn.Linear(32+(STACK-1)*n,n,device="cpu",dtype=torch.float32)

    def forward(self,frames,actions):
        return self.head(torch.cat((self.encoder(frames),actions),dim=1))


class Policy:
    def __init__(self,keys,seed,representation):
        self.keys=validate_keys(keys)
        self.seed=validate_seed(seed)
        if type(representation) is not str or representation not in REPRESENTATIONS:
            raise ValueError("Invalid causal representation")
        self.representation=representation
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.network=Network(len(self.keys)).float().eval()

    def export_state(self):
        return export_parameters(self.network)

    def restore_state(self,state):
        restore_parameters(self.network,state,"cpu")

    def episode(self):
        return EpisodePolicy(self)


class EpisodePolicy:
    def __init__(self,policy):
        self.policy=policy
        self.context=None
        self.previous=None
        self.actions=0

    def decide(self,obs,allowed_keys,history,goal):
        if tuple(allowed_keys)!=self.policy.keys or self.actions>=1000:
            raise ValueError("Causal episode scope differs")
        if self.previous is None:
            self.context=Context.initial(obs.png)
        else:
            if not history:
                raise ValueError("Missing causal action history")
            last=history[-1]
            if ((last.get("before"),last.get("key"))!=self.previous
                    or last.get("after")!=obs.digest):
                raise ValueError("Causal action history differs")
            self.context=self.context.advance(self.previous[1],obs.png)
        frames,actions=inputs(self.context,self.policy.keys,self.policy.representation)
        with torch.inference_mode():
            scores=self.policy.network(frames.unsqueeze(0),actions.unsqueeze(0))
            if not torch.isfinite(scores).all().item():
                raise ValueError("Nonfinite causal policy scores")
            key=self.policy.keys[scores.argmax(1).item()]
        self.previous=(obs.digest,key)
        self.actions+=1
        return Decision(Action(key),"Frozen causal observation/action context")

    def decide_action(self,obs,caps,history,goal):
        if caps!=ActionCapabilities(self.policy.keys):
            raise ValueError("Causal policy requires exact key-only capabilities")
        return self.decide(obs,caps.keys,history,goal)


class Trainer:
    def __init__(self,policy):
        if type(policy) is not Policy:
            raise ValueError("Invalid causal trainer")
        self.policy=policy
        self.target=Policy(policy.keys,policy.seed,policy.representation)
        self.target.restore_state(policy.export_state())
        self.target.network.requires_grad_(False).eval()
        self.optimizer=torch.optim.Adam(policy.network.parameters(),lr=.003)
        self.updates=0

    def _loss(self,estimate,target):
        return nn.functional.smooth_l1_loss(estimate,target)

    def update(self,items):
        if type(items) not in (tuple,list) or not 1<=len(items)<=BATCH:
            raise ValueError("Invalid causal training batch")
        before,after,actions,rewards,terminal=[],[],[],[],[]
        for item in items:
            if type(item) is not Item or item.native.action not in self.policy.keys:
                raise ValueError("Invalid causal training item")
            before.append(inputs(item.context,self.policy.keys,self.policy.representation))
            after.append(inputs(item.after,self.policy.keys,self.policy.representation))
            actions.append(self.policy.keys.index(item.native.action))
            rewards.append(item.native.reward)
            terminal.append(item.native.terminal)
        x,h=(torch.stack(t) for t in zip(*before))
        y,j=(torch.stack(t) for t in zip(*after))
        a=torch.tensor(actions,dtype=torch.long,device="cpu")
        r=torch.tensor(rewards,dtype=torch.float32,device="cpu")
        done=torch.tensor(terminal,dtype=torch.bool,device="cpu")
        self.policy.network.train()
        try:
            with torch.no_grad():
                target=bellman_targets(r,done,self.target.network(y,j).max(1).values)
            self.optimizer.zero_grad(set_to_none=True)
            estimate=self.policy.network(x,h).gather(1,a.unsqueeze(1)).squeeze(1)
            loss=self._loss(estimate,target)
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite causal loss")
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.network.parameters(),1.,error_if_nonfinite=True)
            self.optimizer.step()
            self.updates+=1
            if self.updates%TARGET_INTERVAL==0:
                self.target.network.load_state_dict(self.policy.network.state_dict())
            return float(loss.detach().item())
        finally:
            self.policy.network.eval()


def scope(game,episodes,steps,updates,seed):
    spec=base_scope(game,episodes,steps,updates,seed)
    spec.update(training_seeds=list(range(230000,230000+episodes)),
        seeds={"development":list(range(100230000,100230004)),
               "holdout":list(range(200230000,200230004))},
        arms=list(ARMS),training_views=["identity"],holdout_variants=["identity"],
        checkpoints=sorted({1,max(1,updates//2),updates}),frame_stack=STACK,
        action_history=STACK-1,selection="none")
    return spec


def _evaluate(spec,policies,split,root,*,arms=ARMS):
    if (split not in ("development","holdout") or type(arms) is not tuple
            or len(set(arms))!=len(arms) or "random" not in arms
            or set(policies)!=set(arms)-{"random"}):
        raise ValueError("Invalid causal evaluation scope")
    from .actions import capabilities_for
    factory,goal=GAMES[spec["game"]]
    caps=capabilities_for(factory)
    if caps.describe()!=spec["capabilities"] or any(p.keys!=caps.keys for p in policies.values()):
        raise ValueError("Causal evaluation capabilities differ")
    before={a:state_digest(p) for a,p in policies.items()}
    rows={a:[] for a in arms}
    for i,seed in enumerate(spec["seeds"][split]):
        for arm in arms[i%len(arms):]+arms[:i%len(arms)]:
            model=RandomBaseline(seed) if arm=="random" else policies[arm].episode()
            row,_,audit=_run(factory,goal,Profile(root/f"{i}-{arm}"),seed,
                              spec["steps"],model=model)
            if not _complete(row,spec["steps"]):
                raise ValueError("Incomplete causal native evaluation")
            row["native_action_trace_sha256"]=digest([list(item[1:]) for item in audit])
            rows[arm].append(row)
        if len({v[-1]["initial_frame"] for v in rows.values()})!=1:
            raise ValueError("Paired causal initial observations differ")
    if before!={a:state_digest(p) for a,p in policies.items()}:
        raise ValueError("Frozen causal policy changed")
    return dict(results=rows,summary={a:_summary(v) for a,v in rows.items()})


def _build(spec,root):
    rows,records,size=_collect(spec,root/"source")
    dataset=[item for ep in _episodes(rows) for item in episode_items(ep)]
    keys=tuple(spec["capabilities"]["keys"])
    policies={a:Policy(keys,spec["seed"],a.removeprefix("initial-"))
              for a in ARMS if a!="random"}
    initial=state_digest(policies["single"])
    if any(state_digest(p)!=initial for p in policies.values()):
        raise ValueError("Causal initial parameters differ")
    trainers={a:Trainer(policies[a]) for a in LEARNERS}
    rng=random.Random(spec["seed"])
    stages,frozen,transcript=[],[],[]
    controls=None
    for step in range(1,spec["updates"]+1):
        indices=[rng.randrange(len(dataset)) for _ in range(BATCH)]
        transcript.append(indices)
        for t in trainers.values():
            t.update([dataset[i] for i in indices])
        if step not in spec["checkpoints"]:
            continue
        snapshots={}
        for a,p in policies.items():
            copy=Policy(keys,spec["seed"],p.representation)
            copy.restore_state(p.export_state())
            copy.network.requires_grad_(False).eval()
            snapshots[a]=copy
        metrics={a:dict(updates=t.updates,sampled=t.updates*BATCH,
                         policy_sha256=state_digest(t.policy),
                         parameters=sum(p.numel() for p in t.policy.network.parameters()))
                 for a,t in trainers.items()}
        if (len({m["parameters"] for m in metrics.values()})!=1
                or any(m["updates"]!=step or m["sampled"]!=step*BATCH for m in metrics.values())):
            raise ValueError("Causal parameter or optimizer budgets differ")
        development=_evaluate(spec,snapshots,"development",root/f"dev-{step}")
        current={a:development["results"][a] for a in ARMS if a not in LEARNERS}
        if controls is not None and current!=controls:
            raise ValueError("Frozen causal controls differ")
        controls=current
        stages.append(dict(updates=step,metrics=metrics,
                           sampling_sha256=digest(transcript),development=development))
        frozen.append(snapshots)
    return dict(scope=spec,training=records,replay_transitions=len(rows),replay_bytes=size,
                initial_sha256=initial,stages=stages,holdout_evaluated=False,
                promotion=False),frozen


def train(root,*,game="platformer",episodes=8,steps=24,updates=16,seed=7):
    spec=scope(game,episodes,steps,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-causal-train-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit causal holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seed")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid causal artifact scope")
    spec=scope(*(old[k] for k in fields))
    if canonical(old)!=canonical(spec):
        raise ValueError("Causal runtime or scope differs")
    output=[]
    with TemporaryDirectory(prefix="cv-play-causal-eval-") as directory:
        scratch=Path(directory)
        actual,frozen=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Causal training/development evidence differs")
        train_frames={r["initial_frame"] for r in actual["training"]}
        controls=None
        for stage,policies in zip(actual["stages"],frozen):
            holdout=_evaluate(spec,policies,"holdout",scratch/f"holdout-{stage['updates']}")
            current={a:holdout["results"][a] for a in ARMS if a not in LEARNERS}
            if controls is not None and current!=controls:
                raise ValueError("Frozen causal holdout controls differ")
            controls=current
            paired={a:[x["reward"]-y["reward"] for x,y in
                        zip(holdout["results"][a],holdout["results"]["single"])]
                    for a in LEARNERS if a!="single"}
            frames={r["initial_frame"] for r in holdout["results"]["random"]}
            dev={r["initial_frame"] for r in stage["development"]["results"]["random"]}
            output.append(dict(stage,holdout=holdout,paired_reward_delta=paired,
                               train_overlap=len(frames&train_frames),
                               development_overlap=len(frames&dev)))
    return dict(artifact=ident,scope=spec,replay_transitions=stored["replay_transitions"],
                replay_bytes=stored["replay_bytes"],stages=output,
                holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    return dict(scope=report["scope"],replay_transitions=report["replay_transitions"],
                replay_bytes=report["replay_bytes"],
                stages=[dict(updates=s["updates"],metrics=s["metrics"],holdout=s["holdout"]["summary"],
                             paired_reward_delta=s["paired_reward_delta"],train_overlap=s["train_overlap"],
                             development_overlap=s["development_overlap"]) for s in report["stages"]],
                holdout_evaluated=True,promotion=False)
