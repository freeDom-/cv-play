"""Matched native trajectory replay with an explicit positive-terminal mixture.

Success is observed episode return, not synthetic reward or an action label.
The mixture intentionally changes sampling, not Bellman targets.
"""
from collections import defaultdict
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from .experience_diagnostics import analyze
from .long_horizon import _sequence, episode_windows
from .replay import MAX_TRANSITIONS, MAX_BYTES
from .semantic_memory import digest

HORIZON=3
SUCCESS_MIX=.5
LEARNERS=("uniform","success-aware")
ARMS=LEARNERS+("initial","random")
KIND="success-aware-replay-v1"


class TrajectoryPool:
    def __init__(self,episodes):
        if type(episodes) not in (list,tuple) or not 1<=len(episodes)<=128:
            raise ValueError("Invalid replay episodes")
        self.windows=[]
        self.success_groups=[]
        self.positive_indices=set()
        seen=set()
        sessions=set()
        used=0
        for rows in episodes:
            _sequence(rows)
            session=rows[0].session
            if rows[0].step!=0 or session in sessions:
                raise ValueError("Duplicate or incomplete replay episode")
            sessions.add(session)
            used+=sum(len(t.before)+len(t.after)+len(t.action)+256 for t in rows)
            if len(self.windows)+len(rows)>MAX_TRANSITIONS or used>MAX_BYTES:
                raise ValueError("Trajectory replay budget exceeded")
            indices=tuple(range(len(self.windows),len(self.windows)+len(rows)))
            self.windows.extend(episode_windows(rows,horizon=HORIZON))
            if rows[-1].terminal and sum(t.reward for t in rows)>0:
                self.positive_indices.update(indices)
                identity=digest([{k:v for k,v in t.describe().items() if k!="session"} for t in rows])
                if identity not in seen:
                    self.success_groups.append(indices)
                    seen.add(identity)
        self.bytes=used
        self.windows=tuple(self.windows)
        self.success_groups=tuple(self.success_groups)
        self.positive_indices=frozenset(self.positive_indices)

    def sample(self,rng,count,*,aware):
        if type(rng) is not random.Random or type(count) is not int or not 1<=count<=16 or type(aware) is not bool:
            raise ValueError("Invalid trajectory replay sampling")
        indices=[]
        for _ in range(count):
            branch=rng.random()
            group=rng.random()
            offset=rng.random()
            if aware and self.success_groups and branch<SUCCESS_MIX:
                candidates=self.success_groups[int(group*len(self.success_groups))]
                index=candidates[int(offset*len(candidates))]
            else:
                index=int(offset*len(self.windows))
            indices.append(index)
        return tuple(indices)

    def distribution(self,*,aware):
        if type(aware) is not bool:
            raise ValueError("Invalid replay distribution")
        mix=SUCCESS_MIX if aware and self.success_groups else 0.
        values=[(1.-mix)/len(self.windows)]*len(self.windows)
        if mix:
            for group in self.success_groups:
                for index in group:
                    values[index]+=mix/len(self.success_groups)/len(group)
        return tuple(values)


def _episodes(rows):
    groups=[]
    for row in rows:
        if not groups or groups[-1][0].session!=row.session:
            groups.append([])
        groups[-1].append(row)
    return groups


def scope(game,episodes,steps,updates,seed):
    from .visual_robustness import scope as base_scope
    spec=base_scope(game,episodes,steps,updates,seed)
    spec.update(training_seeds=list(range(220000,220000+episodes)),
        seeds={"development":list(range(100220000,100220004)),
               "holdout":list(range(200220000,200220004))},
        arms=list(ARMS),training_views=["identity"],holdout_variants=["identity"],
        checkpoints=sorted({1,max(1,updates//2),updates}),
        horizon=HORIZON,success_mixture=SUCCESS_MIX,
        sampling="uniform-all-plus-uniform-distinct-positive-trajectory",
        importance_correction=False,selection="none")
    return spec


def _build(spec,root):
    from .actions import capabilities_for
    from .algorithms import create_algorithm
    from .dqn import DQNTrainer,BATCH
    from .long_horizon import update_windows
    from .neural_training import GAMES,state_digest
    from .visual_robustness import _collect,_evaluate

    rows,records,size=_collect(spec,root/"source")
    episodes=_episodes(rows)
    caps=capabilities_for(GAMES[spec["game"]][0])
    pool=TrajectoryPool(episodes)
    # Session UUIDs are generated per execution; omit them from reproducible
    # diagnostics while retaining content hashes and record order.
    diagnostics=analyze(episodes,caps)
    for row in diagnostics["episode_records"]:
        row.pop("session")
    policies={a:create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
              for a in ARMS if a!="random"}
    initial=state_digest(policies["initial"])
    if any(state_digest(p)!=initial for p in policies.values()):
        raise ValueError("Replay initial weights differ")
    trainers={a:DQNTrainer(policies[a]) for a in LEARNERS}
    rngs={a:random.Random(spec["seed"]) for a in LEARNERS}
    counts={a:dict(positive_windows=0,native_window_steps=0) for a in LEARNERS}
    transcripts={a:[] for a in LEARNERS}
    stages=[]
    frozen=[]
    controls=None
    for step in range(1,spec["updates"]+1):
        for a,t in trainers.items():
            indices=pool.sample(rngs[a],BATCH,aware=a=="success-aware")
            transcripts[a].append(indices)
            counts[a]["positive_windows"]+=sum(i in pool.positive_indices for i in indices)
            counts[a]["native_window_steps"]+=sum(len(pool.windows[i].transitions) for i in indices)
            update_windows(t,[(pool.windows[i],1.) for i in indices])
        if rngs["uniform"].getstate()!=rngs["success-aware"].getstate():
            raise ValueError("Replay RNG budgets differ")
        if not pool.success_groups and transcripts["uniform"]!=transcripts["success-aware"]:
            raise ValueError("Zero-success replay control differs")
        if step not in spec["checkpoints"]:
            continue
        snapshots={}
        for a,p in policies.items():
            copy=create_algorithm("neural-v1",keys=caps.keys,seed=spec["seed"],device="cpu")
            copy.restore_state(p.export_state())
            copy.network.requires_grad_(False).eval()
            snapshots[a]=copy
        metrics={a:dict(counts[a],updates=t.updates,sampled=t.updates*BATCH,
                sampling_sha256=digest(transcripts[a]),policy_sha256=state_digest(t.policy),
                expected_positive_fraction=sum(prob for i,prob in enumerate(pool.distribution(aware=a=="success-aware"))
                                               if i in pool.positive_indices))
                for a,t in trainers.items()}
        if not pool.success_groups and metrics["uniform"]!=metrics["success-aware"]:
            raise ValueError("Zero-success learned controls differ")
        development=_evaluate(spec,snapshots,"development","identity",root/f"dev-{step}",arms=ARMS)
        current={a:development["results"][a] for a in ("initial","random")}
        if controls is not None and current!=controls:
            raise ValueError("Replay fixed controls differ")
        controls=current
        stages.append(dict(updates=step,metrics=metrics,development=development))
        frozen.append(snapshots)
    return dict(scope=spec,training=records,diagnostics=diagnostics,
                replay_transitions=len(rows),replay_bytes=size,
                initial_sha256=initial,stages=stages,holdout_evaluated=False,
                promotion=False),frozen


def train(root,*,game="stages",episodes=8,steps=24,updates=32,seed=7):
    from .reasoning_artifacts import ReasoningArtifacts
    spec=scope(game,episodes,steps,updates,seed)
    root=Path(root)
    root.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="cv-play-success-replay-") as directory:
        payload,_=_build(spec,Path(directory))
    ident=ReasoningArtifacts(root).save(KIND,payload)
    return dict(artifact=ident,**payload)


def evaluate(root,ident,*,authorize=False):
    from .reasoning_artifacts import ReasoningArtifacts
    from .storage import canonical
    from .visual_robustness import _evaluate
    if authorize is not True:
        raise ValueError("Explicit trajectory holdout authorization required")
    stored=ReasoningArtifacts(root).load(KIND,ident)
    old=stored.get("scope")
    fields=("game","episodes","steps","updates","seed")
    if type(old) is not dict or not set(fields)<=old.keys():
        raise ValueError("Invalid trajectory replay scope")
    spec=scope(*(old[k] for k in fields))
    if canonical(spec)!=canonical(old):
        raise ValueError("Trajectory replay scope differs")
    stages=[]
    with TemporaryDirectory(prefix="cv-play-success-holdout-") as directory:
        scratch=Path(directory)
        actual,frozen=_build(spec,scratch/"reconstruct")
        if canonical(actual)!=canonical(stored):
            raise ValueError("Trajectory replay evidence differs")
        train_frames={r["initial_frame"] for r in stored["training"]}
        controls=None
        for stage,policies in zip(stored["stages"],frozen):
            holdout=_evaluate(spec,policies,"holdout","identity",scratch/f"holdout-{stage['updates']}",arms=ARMS)
            current={a:holdout["results"][a] for a in ("initial","random")}
            if controls is not None and controls!=current:
                raise ValueError("Replay frozen holdout controls differ")
            controls=current
            frames={r["initial_frame"] for r in holdout["results"]["random"]}
            dev={r["initial_frame"] for r in stage["development"]["results"]["random"]}
            paired=[a["reward"]-b["reward"] for a,b in
                    zip(holdout["results"]["success-aware"],holdout["results"]["uniform"])]
            stages.append(dict(stage,holdout=holdout,paired_reward_delta=paired,
                               train_overlap=len(frames&train_frames),
                               development_overlap=len(frames&dev)))
    return dict(artifact=ident,scope=spec,diagnostics=stored["diagnostics"],
                replay_transitions=stored["replay_transitions"],replay_bytes=stored["replay_bytes"],
                stages=stages,holdout_evaluated=True,promotion=False,qualification_claim=False)


def summary(report):
    return dict(scope=report["scope"],diagnostics=report["diagnostics"],
                replay_transitions=report["replay_transitions"],replay_bytes=report["replay_bytes"],
                stages=[dict(updates=s["updates"],metrics=s["metrics"],holdout=s["holdout"]["summary"],
                             paired_reward_delta=s["paired_reward_delta"],train_overlap=s["train_overlap"],
                             development_overlap=s["development_overlap"]) for s in report["stages"]],
                holdout_evaluated=True,promotion=False)
