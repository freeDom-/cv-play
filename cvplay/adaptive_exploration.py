"""Longer-budget native learning with adaptive exploration, matched controls.

Only completed target-training episodes inform the adaptive epsilon schedule.
No simulator state, synthetic reward, development feedback or holdout feedback.
"""
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .actions import capabilities_for
from .active_collection import CollectionLedger
from .algorithms import create_algorithm
from .continual_dqn import _read_session
from .dqn import DQNTrainer,BATCH
from .long_horizon import episode_windows,update_windows
from .longitudinal import _complete
from .neural_training import GAMES,state_digest
from .qualification_v2 import _run
from .reasoning_artifacts import ReasoningArtifacts
from .replay import MAX_TRANSITIONS,MAX_BYTES
from .semantic_memory import ReadOnlySource,digest
from .storage import Profile,canonical
from .strategic_learning import FrontierLedger
from .visual_robustness import scope as base_scope,_evaluate

KIND="adaptive-exploration-v1"
LEARNERS=("uniform","frontier","adaptive-frontier")
ARMS=LEARNERS+("initial","random")
HORIZON=3
LOOKBACK=4
MAX_ACTIONS=2048


def epsilon(index,episodes,successes,*,adaptive):
    if (type(index) is not int or type(episodes) is not int or not 1<=episodes<=48
            or not 0<=index<episodes or type(successes) not in (tuple,list)
            or len(successes)!=index or any(type(v) is not bool for v in successes)
            or type(adaptive) is not bool):
        raise ValueError("Invalid completed-episode exploration history")
    scheduled=max(.1,1-index/max(1,episodes*.7))
    if not adaptive or index<LOOKBACK:
        return scheduled
    # Retain exploration when the most recent completed training episodes
    # lack positive native terminals; never inspect development or holdout.
    rate=sum(successes[-LOOKBACK:])/LOOKBACK
    return max(scheduled,.1+.65*(1-rate))


def scope(game,episodes,steps,updates,seed,repetition=0):
    if (type(episodes) is not int or not 8<=episodes<=48
            or type(steps) is not int or not 4<=steps<=64
            or type(updates) is not int or not 1<=updates<=4
            or episodes*steps>MAX_ACTIONS
            or type(repetition) is not int or not 0<=repetition<=3):
        raise ValueError("Invalid adaptive exploration budget")
    spec=base_scope(game,min(episodes,16),steps,updates,seed)
    offset=repetition*128
    spec.update(episodes=episodes,training_seeds=list(range(240000+offset,240000+offset+episodes)),
        seeds={"development":list(range(100240000+offset,100240004+offset)),
               "holdout":list(range(200240000+offset,200240004+offset))},
        repetition=repetition,arms=list(ARMS),training_views=["identity"],
        holdout_variants=["identity"],collection="paired-native-online",
        horizon=HORIZON,lookback=LOOKBACK,updates_per_episode=updates,
        checkpoints=sorted({4,episodes//2,episodes}),
        max_actions_per_arm=episodes*steps,max_replay_bytes_per_arm=MAX_BYTES,
        selection="none")
    return spec


class Arm:
    def __init__(self,caps,seed,name):
        if name not in LEARNERS:
            raise ValueError("Invalid exploration arm")
        self.name=name
        self.policy=create_algorithm("neural-v1",keys=caps.keys,seed=seed,device="cpu")
        self.trainer=DQNTrainer(self.policy)
        self.ledger=CollectionLedger(caps,guided=False) if name=="uniform" else FrontierLedger(caps)
        self.windows=[]
        self.bytes=0
        self.sample_rng=random.Random(seed)
        self.action_rng=random.Random(seed+1)
        self.successes=[]
        self.native_window_steps=0

    def collect(self,profile,spec,seed,index):
        value=epsilon(index,spec["episodes"],self.successes,
                      adaptive=self.name=="adaptive-frontier")
        factory,goal=GAMES[spec["game"]]
        actor=self.ledger.episode(self.policy,self.action_rng.randrange(10**9),value)
        row,batch,_=_run(factory,goal,profile,seed,spec["steps"],
                         model=actor,learn=True,transitions=True)
        if not _complete(row,spec["steps"]) or len(batch)!=row["steps"]:
            raise ValueError("Incomplete adaptive native trajectory")
        actual,_,verified=_read_session(ReadOnlySource(profile.root),batch[0].session)
        if actual["environment"]!=spec["game"] or verified!=batch:
            raise ValueError("Adaptive replay differs from native evidence")
        extra=sum(len(t.before)+len(t.after)+len(t.action)+256 for t in batch)
        if self.bytes+extra>MAX_BYTES or len(self.windows)+len(batch)>MAX_TRANSITIONS:
            raise ValueError("Adaptive replay budget exceeded")
        windows=episode_windows(batch,horizon=HORIZON)
        collection=self.ledger.commit(actor,batch,step_budget=spec["steps"])
        self.windows.extend(windows)
        self.bytes+=extra
        success=batch[-1].terminal and sum(t.reward for t in batch)>0
        if success!=(row["terminal"] and row["reward"]>0):
            raise ValueError("Adaptive episode success differs from native return")
        self.successes.append(success)
        for _ in range(spec["updates_per_episode"]):
            indices=[int(self.sample_rng.random()*len(self.windows)) for _ in range(BATCH)]
            chosen=[self.windows[i] for i in indices]
            self.native_window_steps+=sum(len(w.transitions) for w in chosen)
            update_windows(self.trainer,[(w,1.) for w in chosen])
        return dict(row,epsilon=value,positive_terminal=success,collection=collection,
                    trajectory_sha256=digest([{k:v for k,v in t.describe().items()
                                               if k!="session"} for t in batch]))

    def metrics(self):
        return dict(optimizer_steps=self.trainer.updates,
                    sampled_windows=self.trainer.updates*BATCH,
                    native_window_steps=self.native_window_steps,
                    replay_transitions=len(self.windows),replay_bytes=self.bytes,
                    policy_sha256=state_digest(self.policy),
                    action_rng_sha256=digest(self.action_rng.getstate()),
                    sample_rng_sha256=digest(self.sample_rng.getstate()),
                    positive_training_terminals=sum(self.successes),
                    collection=self.ledger.diagnostics())


def _build(spec,root):
    caps=capabilities_for(GAMES[spec["game"]][0])
    arms={a:Arm(caps,spec["seed"],a) for a in LEARNERS}
    initial=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
    initial_sha=state_digest(initial)
    if any(state_digest(a.policy)!=initial_sha for a in arms.values()):
        raise ValueError("Adaptive initial weights differ")
    profiles={a:Profile(root/a) for a in LEARNERS}
    for p in profiles.values():
        p.bind_environment(spec["game"])
    rows={a:[] for a in LEARNERS}
    stages,frozen=[],[]
    controls=None
    for i,seed in enumerate(spec["training_seeds"]):
        for a in LEARNERS:
            rows[a].append(arms[a].collect(profiles[a],spec,seed,i))
        if len({rows[a][-1]["initial_frame"] for a in LEARNERS})!=1:
            raise ValueError("Adaptive paired initial observations differ")
        n=i+1
        if n not in spec["checkpoints"]:
            continue
        metrics={a:arm.metrics() for a,arm in arms.items()}
        expected=n*spec["updates_per_episode"]
        if (any(m["optimizer_steps"]!=expected or m["sampled_windows"]!=expected*BATCH
                 or not expected*BATCH<=m["native_window_steps"]<=expected*BATCH*HORIZON
                 for m in metrics.values())
                or len({m["sample_rng_sha256"] for m in metrics.values()})!=1
                or len({m["action_rng_sha256"] for m in metrics.values()})!=1):
            raise ValueError("Adaptive optimizer or RNG budgets differ")
        policies={}
        for a,p in {**{a:arm.policy for a,arm in arms.items()},"initial":initial}.items():
            copy=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
            copy.restore_state(p.export_state())
            copy.network.requires_grad_(False).eval()
            policies[a]=copy
        development=_evaluate(spec,policies,"development","identity",root/f"dev-{n}",arms=ARMS)
        current={a:development["results"][a] for a in ("initial","random")}
        if controls is not None and current!=controls:
            raise ValueError("Frozen adaptive development controls differ")
        controls=current
        stages.append(dict(episodes=n,metrics=metrics,development=development))
        frozen.append(policies)
    return dict(scope=spec,training=rows,initial_sha256=initial_sha,stages=stages,
                holdout_evaluated=False,promotion=False),frozen


def train(root,*,game="platformer",episodes=24,steps=32,updates=2,seed=7,repetition=0):
    spec=scope(game,episodes,steps,updates,seed,repetition)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-adaptive-exploration-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def rebuild(root,ident,scratch):
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seed","repetition")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid adaptive artifact scope")
    spec=scope(*(old[k] for k in fields))
    if canonical(old)!=canonical(spec):
        raise ValueError("Adaptive runtime or scope differs")
    actual,frozen=_build(spec,scratch)
    if canonical(actual)!=canonical(stored):
        raise ValueError("Adaptive training/development evidence differs")
    return actual,frozen


def _holdout(actual,frozen,scratch):
    spec=actual["scope"]
    frames_by_arm={a:{r["initial_frame"] for r in actual["training"][a]} for a in LEARNERS}
    stages=[]
    controls=None
    for stage,policies in zip(actual["stages"],frozen):
        holdout=_evaluate(spec,policies,"holdout","identity",
                          scratch/f"holdout-{stage['episodes']}",arms=ARMS)
        current={a:holdout["results"][a] for a in ("initial","random")}
        if controls is not None and current!=controls:
            raise ValueError("Frozen adaptive holdout controls differ")
        controls=current
        frames={r["initial_frame"] for r in holdout["results"]["random"]}
        dev={r["initial_frame"] for r in stage["development"]["results"]["random"]}
        paired={a:[x["reward"]-y["reward"] for x,y in
                    zip(holdout["results"][a],holdout["results"]["uniform"])]
                for a in LEARNERS if a!="uniform"}
        paired["adaptive-minus-frontier"]=[x["reward"]-y["reward"] for x,y in
            zip(holdout["results"]["adaptive-frontier"],holdout["results"]["frontier"])]
        stages.append(dict(stage,holdout=holdout,paired_reward_delta=paired,
                           train_overlap={a:len(frames&f) for a,f in frames_by_arm.items()},
                           development_overlap=len(frames&dev)))
    return stages


def evaluate(root,ident,*,authorize=False):
    if authorize is not True:
        raise ValueError("Explicit adaptive holdout authorization required")
    with TemporaryDirectory(prefix="cv-play-adaptive-eval-") as directory:
        scratch=Path(directory)
        actual,frozen=rebuild(root,ident,scratch/"reconstruct")
        stages=_holdout(actual,frozen,scratch)
    return dict(artifact=ident,scope=actual["scope"],stages=stages,
                holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    return dict(scope=report["scope"],
                stages=[dict(episodes=s["episodes"],metrics=s["metrics"],holdout=s["holdout"]["summary"],
                             paired_reward_delta=s["paired_reward_delta"],train_overlap=s["train_overlap"],
                             development_overlap=s["development_overlap"]) for s in report["stages"]],
                holdout_evaluated=True,promotion=False)
